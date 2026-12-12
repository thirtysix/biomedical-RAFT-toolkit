#!/usr/bin/env python3
"""v5 mined corpus: join papers, mined questions, BM25 hits and judge labels into one set of records.

The corpus is the durable product; v5 training rows are derived from it, not the other way round.
It is written to be useful outside this project (RAG fine-tuning, abstention benchmarks, retriever
and reranker training, claim verification), so it keeps what v5 itself does not need: all four
question types, provenance, paper metadata, the top-20 hits with scores, both retrieval views.

Inputs (DIR = one mining run, e.g. data/processed/v5_mined/main):
  abstracts.jsonl                 05_sample_abstracts.py / 05b_merge_strata.py
  mined.jsonl                     python -m bioevals.mine (bio-evals repo)
  hits.jsonl, hits_other.jsonl    06_mined_build.py (yes/no; other types, optional)
  judge_inputs_src_nosrc.jsonl    02_judge_inputs.from_hits (yes/no only); item id = "<qid>:<view>"
  judge_<name>.jsonl              one file per judge model: judge.py (vLLM) or judge_api.py (API)

Outputs (DIR/corpus):
  questions.jsonl   one record per question (schema below); no passage text
  passages.jsonl    every chunk a question's hits point at: {pmid, chunk_index, section, title, pub_year, text}
  papers.jsonl      the mined papers: metadata, and the abstract text the miner read
  stats.json

Passage and abstract text sit in their own files on purpose: NLM does not hold copyright on abstracts
and publishers may, so a public release can ship questions.jsonl alone (ids, questions, labels, short
quotes) with a script that rebuilds the other two from PubMed.

questions.jsonl record:
  qid            "<source pmid>:<k>", k = position in that paper's mined list
  question, type (yesno | factoid | list | summary), exact_answer, answer, status
  source         {pmid, quote, quote_found, quote_start (char offset in the abstract, -1 if not exact), section}
  split          train | validation | test, by source paper (sha256 of the PMID), so no paper spans two splits
  retrieval      {retriever, k, source_rank, hits: [{rank, pmid, chunk_index, section, score, is_source}]}
  judgements     yes/no questions only; per view "as_retrieved" and "source_removed":
                 {docs: [[pmid, chunk_index], ...] in the order shown (D1..D5),
                  labels: {<judge>: {label (yes | no | mixed | related | none; null = no parsable output),
                                     evidence: [pmid, chunk_index] or null, evidence_quote,
                                     evidence_quote_verbatim}},
                  target: yes | no | abstain when every judge gives the same one of those three
                          (abstain = related or none), else null,
                  target_agrees_with_intended: target equals the miner's intended yes/no (null when the
                          target is abstain or null; absent for open questions)}
                 as_retrieved is absent when it equals source_removed (no source chunk in the top 5:
                 then "as_retrieved_same_as": "source_removed").
                 A judge label can differ from the intended answer for a good reason (the documents
                 shown support another answer than the source paper) or a bad one (the judge read a
                 finding about another entity): see stats.json for the rates.
"""
import argparse
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location("ji", HERE / "02_judge_inputs.py")
ji = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ji)

RETRIEVER = ("bm25, Elasticsearch index pubmed_chunks (PubMed abstracts in section-aware chunks); "
             "multi_match best_fields on text^3, title^2, mesh_terms; min_score 1.0; no PMID dedup")


LABELS = ("yes", "no", "mixed", "related", "none")
TARGET = {"yes": "yes", "no": "no", "related": "abstain", "none": "abstain"}  # mixed and null: no target


def split_of(pmid, val=0.05, test=0.05):
    u = int(hashlib.sha256(str(pmid).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if u < test else "validation" if u < test + val else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data/processed/v5_mined/main"))
    ap.add_argument("--judges", nargs="*", default=["Qwen/Qwen3-32B-FP8=judge_Qwen3-32B-FP8.jsonl",
                                                    "Qwen/Qwen4-35B-A3B=judge_qwen4-35b-a3b.jsonl"],
                    help="model=file (file inside DIR); missing files are skipped")
    a = ap.parse_args()
    d = Path(a.dir)
    out = d / "corpus"
    out.mkdir(exist_ok=True)

    papers = {json.loads(l)["id"]: json.loads(l) for l in open(d / "abstracts.jsonl")}
    mined = {}
    for l in open(d / "mined.jsonl"):
        r = json.loads(l)
        if not r.get("error"):
            mined[str(r["id"])] = r

    judges = {}
    for spec_ in a.judges:
        model, fname = spec_.rsplit("=", 1)
        if (d / fname).exists():
            judges[model] = {}
            for l in open(d / fname):
                j = json.loads(l)
                if j.get("parsed") and not j.get("error") and j.get("docs_answer") in LABELS:
                    judges[model][j["jid"]] = j
    items = {}
    if (d / "judge_inputs_src_nosrc.jsonl").exists():
        for l in open(d / "judge_inputs_src_nosrc.jsonl"):
            r = json.loads(l)
            items[r["jid"]] = {k: r[k] for k in ("qid", "pmids", "chunk_index", "doc_ids")}

    def view(qid, variant):
        it = items.get(f"{qid}:{variant}")
        if it is None:
            return None
        assert it["qid"] == qid
        ref = dict(zip(it["doc_ids"], zip(it["pmids"], it["chunk_index"])))
        labels = {}
        for model, out_ in judges.items():
            j = out_.get(f"{qid}:{variant}")
            if j is None:  # not judged, or no parsable output: recorded, never replaced by another view
                labels[model] = {"label": None}
                continue
            ev = ref.get(j.get("evidence_doc") or "")
            labels[model] = {"label": j["docs_answer"], "evidence": list(ev) if ev else None,
                             "evidence_quote": j.get("evidence_quote", ""),
                             "evidence_quote_verbatim": bool(j.get("quote_ok"))}
        t = {TARGET.get(x["label"]) for x in labels.values()}
        return {"docs": [list(ref[x]) for x in it["doc_ids"]], "labels": labels,
                "target": t.pop() if labels and len(t) == 1 else None}

    passages, n = {}, Counter()
    used_papers = set()
    with open(out / "questions.jsonl", "w") as fq:
        for name in ("hits.jsonl", "hits_other.jsonl"):
            if not (d / name).exists():
                continue
            for l in open(d / name):
                h = json.loads(l)
                pmid, k = h["qid"].rsplit(":", 1)
                q = mined[pmid]["questions"][int(k)]
                assert q["question"].strip() == h["question"], h["qid"]
                paper = papers[pmid]
                quote = q.get("quote", "")
                rec = {"qid": h["qid"], "question": h["question"], "type": h["type"],
                       "exact_answer": h["exact_answer"], "answer": q.get("answer", ""), "status": h["status"],
                       "source": {"pmid": pmid, "quote": quote, "quote_found": h["quote_found"],
                                  "quote_start": paper["text"].find(quote) if quote else -1,
                                  "section": q.get("section", "")},
                       "split": split_of(pmid)}
                hits = []
                for rank, x in enumerate(h["hits"], 1):
                    key = (str(x["pmid"]), x["chunk_index"])
                    passages.setdefault(key, {"pmid": key[0], "chunk_index": key[1], "section": x.get("section"),
                                              "title": x.get("title"), "pub_year": x.get("pub_year"),
                                              "text": x["text"]})
                    hits.append({"rank": rank, "pmid": key[0], "chunk_index": key[1], "section": x.get("section"),
                                 "score": round(x["score"], 3), "is_source": key[0] == pmid})
                rec["retrieval"] = {"retriever": RETRIEVER, "k": len(hits),
                                    "source_rank": next((x["rank"] for x in hits if x["is_source"]), None),
                                    "hits": hits}
                if h["type"] == "yesno" and name == "hits.jsonl":
                    src, nos = view(h["qid"], "src"), view(h["qid"], "nosrc")
                    jd = {}
                    if nos:
                        jd["source_removed"] = nos
                    if src:
                        jd["as_retrieved"] = src
                    elif nos:
                        jd["as_retrieved_same_as"] = "source_removed"
                    if jd:
                        rec["judgements"] = jd
                        for v in ("as_retrieved", "source_removed"):
                            x = jd.get(v) or (jd.get("source_removed") if v == "as_retrieved" else None)
                            if not x:
                                continue
                            for model, lab in x["labels"].items():
                                n[f"{v}:{model}:{lab['label']}"] += 1
                            n[f"{v}:target:{x['target']}"] += 1
                            if v in jd and h["final_decision"]:
                                t = x["target"]
                                x["target_agrees_with_intended"] = t == h["final_decision"] if t in ("yes", "no") else None
                                n[f"{v}:target_vs_intended_{h['final_decision']}:{t}"] += 1
                    else:
                        n["yesno_unjudged"] += 1
                n[f"type:{h['type']}"] += 1
                n[f"split:{rec['split']}"] += 1
                used_papers.add(pmid)
                fq.write(json.dumps(rec) + "\n")
    with open(out / "passages.jsonl", "w") as f:
        for key in sorted(passages):
            f.write(json.dumps(passages[key]) + "\n")
    with open(out / "papers.jsonl", "w") as f:
        for pmid in sorted(used_papers):
            p, m = papers[pmid], mined[pmid]
            call = m.get("_call", {})
            f.write(json.dumps({
                "pmid": pmid, "split": split_of(pmid), "stratum": p.get("stratum"), "title": p.get("title"),
                "pub_year": p.get("pub_year"), "pub_types": p.get("pub_types"), "journal": p.get("journal"),
                "doi": p.get("doi"), "mesh_terms": p.get("mesh_terms"), "mesh_major": p.get("mesh_major"),
                "sections": p.get("sections"), "summary": m.get("summary", ""), "n_questions": len(m.get("questions", [])),
                "generator": {"model": call.get("served_model") or call.get("model"), "params": call.get("params"),
                              "style_examples": m.get("_examples", [])},
                "abstract": p["text"]}) + "\n")
    stats = {"questions": sum(v for k, v in n.items() if k.startswith("type:")), "papers": len(used_papers),
             "passages": len(passages), "judges": {"models": list(judges), "prompt": ji.PROMPT_VERSION, "thinking": False, "temperature": 0},
             "counts": dict(sorted(n.items()))}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
