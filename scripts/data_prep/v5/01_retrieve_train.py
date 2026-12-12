#!/usr/bin/env python3
"""v5 data, step 1: BM25-retrieve chunks for a sample of PubMedQA TRAIN questions.

Same query as scripts/evaluation/retrieval/01_retrieve.py (the deployed runner's BM25 query),
sent in _msearch batches. Each output line keeps the train idx, the question's source pubid
(matched by question text, and by oracle text when the row has an oracle), the gold decision and
the top K hits, so step 2 can build rows with the source paper kept (answerable) or removed
(no-source, needs an answerability label because other papers often do answer).

Sample: unique questions, seeded, with gold "no" raised to --frac_no as in the v4 training sample.
Resumable: idx already in --out are skipped.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import requests
from datasets import load_from_disk

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/evaluation/retrieval"))
from importlib import import_module  # noqa: E402

pubid_index = import_module("01_retrieve").pubid_index

SOURCE = ["pmid", "chunk_index", "section", "text", "pub_year", "journal", "title"]


def query_body(question, k):
    return {
        "query": {"bool": {"must": [{"multi_match": {
            "query": question, "fields": ["text^3", "title^2", "mesh_terms"], "type": "best_fields"}}],
            "filter": []}},
        "size": k, "min_score": 1.0, "_source": SOURCE,
    }


def msearch(url, questions, k):
    lines = []
    for q in questions:
        lines.append(json.dumps({"index": "pubmed_chunks"}))
        lines.append(json.dumps(query_body(q, k)))
    r = requests.post(f"{url}/_msearch", data="\n".join(lines) + "\n",
                      headers={"Content-Type": "application/x-ndjson"}, timeout=300)
    r.raise_for_status()
    out = []
    for resp in r.json()["responses"]:
        if "error" in resp:
            raise RuntimeError(resp["error"])
        out.append([dict(h["_source"], score=h["_score"]) for h in resp["hits"]["hits"]])
    return out


def sample_rows(train, n, frac_no, seed):
    src, dec, q = train["source"], train["final_decision"], train["question"]
    seen, no_rows, other = set(), [], []
    for i in range(len(train)):
        if src[i] != "pubmedqa" or q[i] in seen:
            continue
        seen.add(q[i])
        (no_rows if dec[i] == "no" else other).append(i)
    rng = random.Random(seed)
    rng.shuffle(no_rows)
    rng.shuffle(other)
    n_no = min(len(no_rows), round(n * frac_no))
    rows = no_rows[:n_no] + other[:n - n_no]
    rng.shuffle(rows)
    return rows, {"unique_questions": len(seen), "eligible_no": len(no_rows), "eligible_other": len(other),
                  "n_no": n_no, "n_other": n - n_no}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "data/processed/raft_final_v4/train"))
    ap.add_argument("--raw", default=str(ROOT / "data/raw/pubmedqa"))
    ap.add_argument("--es", default="http://127.0.0.1:9200")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--frac_no", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--out", default=str(ROOT / "data/processed/v5_retrieval/train20k_hits.jsonl"))
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    train = load_from_disk(args.train)
    rows, stats = sample_rows(train, args.n, args.frac_no, args.seed)
    meta = dict(vars(args), **stats)
    json.dump(dict(meta, idx=rows), open(out.with_suffix(".sample.json"), "w"))
    print(json.dumps(meta), flush=True)

    done = set()
    if out.exists():
        done = {json.loads(line)["idx"] for line in open(out)}
    pq = pubid_index(Path(args.raw))

    todo, unmatched, ambiguous = [], 0, 0
    for i in rows:
        if i in done:
            continue
        ex = train[i]
        cands = pq.get(ex["question"], [])
        if ex["has_oracle"]:
            oracle = next(d["text"] for d in ex["documents"] if d["is_oracle"])
            cands = [c for c in cands if c[1] == oracle]
        pubids = {c[0] for c in cands}
        if len(pubids) != 1:
            unmatched += not pubids
            ambiguous += len(pubids) > 1
            continue
        todo.append({"idx": i, "question": ex["question"], "pubid": pubids.pop(),
                     "final_decision": ex["final_decision"], "has_oracle_v4": ex["has_oracle"]})
    print(f"already done {len(done)}; to retrieve {len(todo)}; unmatched {unmatched}; ambiguous {ambiguous}",
          flush=True)

    n = 0
    with open(out, "a") as fo:
        for b in range(0, len(todo), args.batch):
            batch = todo[b:b + args.batch]
            for rec, hits in zip(batch, msearch(args.es, [r["question"] for r in batch], args.k)):
                fo.write(json.dumps(dict(rec, hits=hits)) + "\n")
            fo.flush()
            n += len(batch)
            if n % 500 < args.batch:
                print(n, flush=True)
    print(f"wrote {n}")


if __name__ == "__main__":
    main()
