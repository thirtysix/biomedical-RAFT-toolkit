#!/usr/bin/env python3
"""v5 data, step 2: answerability-judge inputs for the BM25 hits of step 1.

Each train question gives up to two candidate rows, each with the top K chunks in rank order:
  src   : the top K as retrieved, only when a chunk of the source paper is among them. The
          retrieved source chunks may be background or methods only (judge sample, v4 retrieval
          NOTES: 10 of 40), so these need a label too: a "none" here is an abstention row.
  nosrc : the top K after removing every chunk of the source paper. Other papers often answer,
          so only rows the judge calls "none" become abstention rows (answerable ones are dropped).

--asis gives one item per row with the top K as retrieved: used to judge the v4 retrieval TEST rows, so
v4 and base outputs on them can be scored against what the documents actually support.

--validation instead turns the 100 blind items (evaluation_results/v4/retrieval/judge/blind.jsonl,
labelled by an independent agent in labels.jsonl) into judge inputs, so the judge can be scored
against those labels before the full run.

Output: one JSON line per item, generate-style: {"jid", "idx", "variant", "messages", ...}.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
K = 5

PROMPT_VERSION = "v2-related"  # v1 (no "related" class): judge_val/*_nothink.jsonl from job 3837153
JUDGE_SYSTEM = """You check whether retrieved biomedical documents answer a yes/no research question. Use ONLY the documents, never outside knowledge.

A document answers the question only if it states a FINDING that settles it: a result or conclusion, or a finding presented as established (including the authors' earlier work), about the same population, exposure or intervention, and outcome that the question asks about.
These do NOT answer it:
- aims, purposes, objectives, hypotheses or questions ("we aimed to determine whether ...")
- methods, study design, or a description of what was measured
- general background that does not report whether the specific claim holds
- findings about a different population, condition, intervention or outcome

Reply with ONE JSON object and nothing else, keys in this order:
{"evidence_doc": "<Dn of the document with the most relevant finding, or empty>", "evidence_quote": "<that one sentence copied exactly from the document, or empty>", "docs_answer": "<yes | no | mixed | related | none>"}

docs_answer:
- "yes" or "no": a finding settles the question as asked, that way
- "mixed": findings on the question as asked conflict, or clearly fall in between
- "related": no finding settles the question as asked, but a document reports a finding on a closely related question: the same exposure or intervention in a different population, condition, model or setting, or a related outcome
- "none": no document reports any finding bearing on the question; they only give aims, methods or background, or concern other topics (then evidence_doc and evidence_quote are empty)"""


def user_turn(question, docs):
    body = "\n\n".join(f"[{d['id']}] {d['text']}" for d in docs)
    return f"Documents:\n{body}\n\nQuestion: {question}"


def item(jid, question, docs, **extra):
    return {"jid": jid, **extra, "doc_ids": [d["id"] for d in docs],
            "messages": [{"role": "system", "content": JUDGE_SYSTEM},
                         {"role": "user", "content": user_turn(question, docs)}]}


def from_hits(path, fout, asis=False):
    n = {"src": 0, "nosrc": 0, "nosrc_short": 0, "asis": 0}
    for line in open(path):
        r = json.loads(line)
        hits = r["hits"]
        src_pmids = set(r.get("pubids") or [r["pubid"]])  # BioASQ rows list several expert PMIDs
        # Mined rows: a chunk under another PMID that holds the miner's quote word for word (the same abstract
        # indexed twice, an erratum) is the source too, or "source removed" still shows the source sentence.
        quote = (r.get("quote") or "").strip() if "qid" in r else ""

        def is_src(h):
            return str(h["pmid"]) in src_pmids or (len(quote) >= 40 and quote in h["text"])

        # Mined rows carry a stable question id (pmid:k); the jid is built from it so judge output can never
        # be attached to another question when the hit file is rebuilt in a different order.
        base = r.get("qid", r["idx"])
        variants = {}
        top = hits[:K]
        if asis:  # the top K exactly as the evaluated models saw them (v4 retrieval test, train layout)
            variants["asis"] = top
            hits = []
        if not asis and any(is_src(h) for h in top):
            variants["src"] = top
        other = [h for h in hits if not is_src(h)][:K]
        if asis:
            pass
        elif len(other) == K:
            variants["nosrc"] = other
        else:
            n["nosrc_short"] += 1
        for v, hs in variants.items():
            docs = [{"id": f"D{i+1}", "text": h["text"]} for i, h in enumerate(hs)]
            fout.write(json.dumps(item(
                f"{base}:{v}", r["question"], docs, idx=r["idx"], variant=v, **({"qid": r["qid"]} if "qid" in r else {}),
                gold=r["final_decision"], pmids=[str(h["pmid"]) for h in hs],
                chunk_index=[h.get("chunk_index") for h in hs], sections=[h.get("section") for h in hs],
                source_ids=[f"D{i+1}" for i, h in enumerate(hs) if is_src(h)])) + "\n")
            n[v] += 1
    return n


def from_blind(path, fout):
    n = 0
    for line in open(path):
        b = json.loads(line)
        fout.write(json.dumps(item(f"val:{b['item']}", b["question"], b["documents"],
                                   idx=b["item"], variant="val")) + "\n")
        n += 1
    return {"val": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hits", default=str(ROOT / "data/processed/v5_retrieval/train20k_hits.jsonl"))
    ap.add_argument("--validation", action="store_true")
    ap.add_argument("--asis", action="store_true", help="one item per row: top K as retrieved (for judging eval rows)")
    ap.add_argument("--blind", default=str(ROOT / "evaluation_results/v4/retrieval/judge/blind.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Instruct-2507",
                    help="for the length check only (Qwen3 models share the tokenizer)")
    ap.add_argument("--max_prompt_tokens", type=int, default=7000)
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        n = from_blind(a.blind, f) if a.validation else from_hits(a.hits, f, asis=a.asis)
    print(json.dumps(n))

    # vLLM 0.29 hangs on a prompt over max_model_len (gotcha 2026-12-09): check lengths here.
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    lens = []
    for line in open(a.out):
        r = json.loads(line)
        lens.append(len(tok.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=True)))
    lens.sort()
    over = sum(x > a.max_prompt_tokens for x in lens)
    print(json.dumps({"prompts": len(lens), "median_tokens": lens[len(lens) // 2], "max_tokens": lens[-1],
                      "total_tokens": sum(lens), f"over_{a.max_prompt_tokens}": over}))
    if over:
        raise SystemExit("prompts over the limit: trim before staging")


if __name__ == "__main__":
    main()
