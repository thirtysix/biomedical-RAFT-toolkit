#!/usr/bin/env python3
"""Assemble the public benchmark package (no abstract text): questions, labels, passage references with offsets.

Rows: the 600-row frozen test sample of the mined test split (labels 16_testsplit_labels.py) and the 500 labelled
PubMedQA real-retrieval rows (the 750 blind-read rows minus the BioASQ gate, which cannot ship).
Labels, both sets, one rule: GLM-5.3 and Kimi K3.1 Pro read every row; where they differ, a Claude reader's label
joins them and the majority decides (mined rows: a Claude agent read only those rows; PubMedQA rows: the Claude
readers had read every row earlier, one or two per row; two that split count as their majority()).
Offsets index into rehydrate.build_abstract() of the efetch record; every passage is checked by SHA-256, and every
prompt rendered from local text must equal, byte for byte, the prompt the arms were run on.

  01_build_benchmark.py  -> hf_release/benchmark/data/{questions.jsonl,passages.jsonl}, build_report.json
                            efetch cache: data/processed/v5_release/efetch_cache (gitignored)
"""
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "hf_release/benchmark"
ER = ROOT / "evaluation_results"
sys.path.insert(0, str(PKG))
import rehydrate as rh  # noqa: E402


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


lab16 = load_module("lab16", ROOT / "scripts/evaluation/v5/16_testsplit_labels.py")
bs = load_module("bs", ROOT / "scripts/evaluation/v5/12_baseline_score.py")
DOC = re.compile(r"\[D\d+\] (.*?)(?=\n\n\[D\d+\] |\n\nQuestion: )", re.S)
READERS = ("glm-5.3", "kimi-k3.1-pro")
b = lambda l: "none" if l == "none" else "answers"  # noqa: E731


def mined_rows():
    D = ROOT / "data/processed/v5_benchmark"
    key = json.load(open(D / "key.json"))["rows"]
    items = {r["jid"]: r for r in map(json.loads, open(D / "items.jsonl"))}
    prompts = {r["jid"]: r["messages"] for r in map(json.loads, open(D / "inputs.jsonl"))}
    rows = []
    for L in map(json.loads, open(ER / "v5/benchmark/labels.jsonl")):
        j, k, it = L["jid"], key[L["jid"]], items[L["jid"]]
        docs = [{"doc_id": d["id"], "pmid": str(p), "chunk_index": int(c), "_text": d["text"]}
                for d, (p, c) in zip(it["documents"], k["docs"])]
        assert len(docs) == len(k["docs"])
        rows.append({
            "id": j, "set": "mined", "question": it["question"], "view": L["view"],
            "source_pmid": k["qid"].split(":")[0], "source_rank": L["source_rank"],
            "docs": docs, "label": L["label"], "settled": L["label"] != "none", "votes": L["votes"],
            "readers_agree": L["readers_agree"], "weight": L["weight"], "stratum": L["stratum"].replace("|None", "|judges_split"),
            "intended_answer": L["intended"], "training_judges": L["judges"], "training_target": L["judge_target"],
            "copies_5_words": L["copies_5_words"], "_messages": prompts[j]})
    return rows


def pqa_rows():
    sets, _, _, _ = bs.load()
    S = sets["pqa"]
    need = set(S["rows"])
    hits, meta = {}, {}
    for l in open(ROOT / "data/processed/v4_retrieval/test_hits.jsonl"):
        h = json.loads(l)
        if h["idx"] in need:
            hits[h["idx"]] = h
    for l in open(ROOT / "data/processed/v4_retrieval/test/meta.jsonl"):
        m = json.loads(l)
        if m["idx"] in need:
            meta[m["idx"]] = m
    prompts = {int(r["jid"].split(":")[1]): r["messages"] for r in map(json.loads, open(ROOT / "data/processed/v5_baseline/inputs.jsonl"))
               if r["jid"].startswith("pqa:")}
    rd = {r: {x["jid"]: x["label"] for x in map(json.loads, open(ER / f"v5/readers/{r}.jsonl")) if x.get("label")} for r in READERS}
    judge = {int(r["jid"].split(":")[0]): r["docs_answer"] for r in map(json.loads, open(ER / "v5/test_judge/judge.jsonl"))
             if r.get("docs_answer") in ("yes", "no", "mixed", "related", "none")}  # as in 12_baseline_score.load()
    rows, split_claude = [], 0
    for i in sorted(need):
        texts = DOC.findall(prompts[i][1]["content"])
        docs = []
        for n, t in enumerate(texts):
            c = [h for h in hits[i]["hits"] if h["text"] == t and str(h["pmid"]) == meta[i]["pmids"][n]]
            assert len(c) == 1, (i, n)
            docs.append({"doc_id": f"D{n + 1}", "pmid": str(c[0]["pmid"]), "chunk_index": int(c[0]["chunk_index"]), "_text": t})
        votes = {r: rd[r][f"pqa:{i}"] for r in READERS}
        claude = S["rows"][i]
        if len(claude) == 2 and claude[0] != claude[1]:
            split_claude += 1
        cv = lab16.majority(claude) if len(claude) == 2 else claude[0]
        agree = votes[READERS[0]] == votes[READERS[1]]
        label = votes[READERS[0]] if agree else lab16.majority(list(votes.values()) + [cv])
        votes["claude"] = claude if len(claude) > 1 else claude[0]
        h = hits[i]
        rows.append({
            "id": f"pubmedqa:{meta[i]['pubid']}", "set": "pubmedqa", "question": h["question"], "view": "as_retrieved",
            "source_pmid": meta[i]["pubid"], "source_rank": next((k + 1 for k, d in enumerate(docs) if d["pmid"] == meta[i]["pubid"]), None),
            "docs": docs, "label": label, "settled": label != "none", "votes": votes, "readers_agree": agree,
            "weight": S["w"][i], "stratum": "judge_answerable" if judge[i] in ("yes", "no", "mixed") else "judge_unanswerable",
            "pubmedqa_decision": meta[i]["final_decision"], "_messages": prompts[i], "_idx": i})
    return rows, split_claude


def main():
    mined = mined_rows()
    pqa, split_claude = pqa_rows()
    rows = mined + pqa
    assert len({r["id"] for r in rows}) == len(rows) == 1100

    # 1. local texts render to the exact prompts the arms saw
    for r in rows:
        m = r["_messages"]
        assert m[0]["content"] == rh.SYSTEM_PROMPT, r["id"]
        assert m[1]["content"] == rh.render_user(r["question"], [(d["doc_id"], d["_text"]) for d in r["docs"]]), r["id"]

    # 2. offsets into the rebuilt efetch abstract
    chunks = {}
    for r in rows:
        for d in r["docs"]:
            k = (d["pmid"], d["chunk_index"])
            assert chunks.setdefault(k, d["_text"]) == d["_text"], k
    abstracts = rh.fetch([p for p, _ in chunks], ROOT / "data/processed/v5_release/efetch_cache")
    passages, st = [], Counter()
    for (p, c), t in sorted(chunks.items(), key=lambda x: (int(x[0][0]), x[0][1])):
        a = abstracts.get(p)
        if a is None:
            st["pmid not returned"] += 1
            s = -1
        elif not a:
            st["no abstract in record"] += 1
            s = -1
        else:
            s = a.find(t)
            st["found" if s >= 0 else "text changed since snapshot"] += 1
        pre = ""
        m = re.match(r"[A-Z][A-Za-z ,'&/-]{1,40}: ", t)
        if s < 0 and a and m and a.find(t[m.end():]) >= 0:  # PubMed dropped a section label since the snapshot
            pre, s = m.group(0), a.find(t[m.end():])
            st["text changed since snapshot"] -= 1
            st["found after restoring a dropped label"] += 1
        rec = {"pmid": p, "chunk_index": c, "start": s if s >= 0 else None,
               "end": s + len(t) - len(pre) if s >= 0 else None, "length": len(t), "sha256": rh.sha(t)}
        if pre:
            rec["prefix"] = pre
        passages.append(rec)
    found = {(x["pmid"], x["chunk_index"]) for x in passages if x["start"] is not None}
    rows_ok = sum(all((d["pmid"], d["chunk_index"]) in found for d in r["docs"]) for r in rows)
    by_set = defaultdict(lambda: [0, 0])
    for r in rows:
        by_set[r["set"]][0] += 1
        by_set[r["set"]][1] += all((d["pmid"], d["chunk_index"]) in found for d in r["docs"])

    D = PKG / "data"
    D.mkdir(parents=True, exist_ok=True)
    with open(D / "questions.jsonl", "w") as f:
        for r in rows:
            out = {k: v for k, v in r.items() if not k.startswith("_")}
            out["docs"] = [{k: v for k, v in d.items() if not k.startswith("_")} for d in r["docs"]]
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    with open(D / "passages.jsonl", "w") as f:
        for p in passages:
            f.write(json.dumps(p) + "\n")
    rep = {"rows": len(rows), "passages": len(passages), "pmids": len({p for p, _ in chunks}), "passage_status": dict(st),
           "rows_recoverable_from_pubmed_today": rows_ok, "by_set": {k: {"rows": v[0], "recoverable": v[1]} for k, v in by_set.items()},
           "pqa_rows_where_two_claude_readers_split": split_claude,
           "labels": {s: dict(Counter(r["label"] for r in rows if r["set"] == s)) for s in ("mined", "pubmedqa")}}
    (ROOT / "data/processed/v5_release").mkdir(parents=True, exist_ok=True)
    (ROOT / "data/processed/v5_release/build_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    # the internal idx of each PubMedQA row, for checking the scorer against the earlier reports
    json.dump({r["id"]: r["_idx"] for r in pqa}, open(ROOT / "data/processed/v5_release/pqa_id_to_idx.json", "w"))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
