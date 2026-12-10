#!/usr/bin/env python3
"""Real-retrieval eval, step 1: run the deployed runner's BM25 query for each test question.

Query copied from PubMed_RAG_runner_FT_model_git/src/lib/search/elasticsearch-search.ts
(multi_match text^3, title^2, mesh_terms, best_fields, min_score 1.0, index pubmed_chunks, no
PMID dedup). The runner keeps the top 5 chunks; we store the top K so the rank of the
question's source paper (PubMedQA pubid) can be reported too.

Output: one JSON line per question with the test idx, source pubid, gold decision and the hits.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import requests
from datasets import load_from_disk

ROOT = Path(__file__).resolve().parents[3]


def pubid_index(raw_dir: Path):
    """question -> list of (pubid, joined contexts, final_decision) from pqa_labeled + pqa_artificial."""
    idx = defaultdict(list)
    for sub in ("pqa_labeled", "pqa_artificial"):
        for split in load_from_disk(str(raw_dir / sub)).values():
            for ex in split:
                idx[ex["question"]].append(
                    (str(ex["pubid"]), " ".join(ex["context"]["contexts"]), ex["final_decision"]))
    return idx


def es_search(url, question, k):
    body = {
        "query": {"bool": {"must": [{"multi_match": {
            "query": question, "fields": ["text^3", "title^2", "mesh_terms"], "type": "best_fields"}}],
            "filter": []}},
        "size": k, "min_score": 1.0,
        "_source": ["pmid", "chunk_index", "section", "text", "pub_year", "journal", "title"],
    }
    r = requests.post(f"{url}/pubmed_chunks/_search", json=body, timeout=60)
    r.raise_for_status()
    return [dict(h["_source"], score=h["_score"]) for h in r.json()["hits"]["hits"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=str(ROOT / "data/processed/raft_final_v4/test"))
    ap.add_argument("--subset", default=str(ROOT / "evaluation_results/v4_inputs/subset1k_idx.json"))
    ap.add_argument("--raw", default=str(ROOT / "data/raw/pubmedqa"))
    ap.add_argument("--es", default="http://127.0.0.1:9200")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    test = load_from_disk(args.test)
    rows = json.load(open(args.subset)) if args.subset else range(len(test))
    pq = pubid_index(Path(args.raw))

    n = unmatched = ambiguous = 0
    with open(args.out, "w") as fo:
        for i in rows:
            ex = test[i]
            if ex["source"] != "pubmedqa":
                continue
            cands = pq.get(ex["question"], [])
            if ex["has_oracle"]:
                oracle = next(d["text"] for d in ex["documents"] if d["is_oracle"])
                cands = [c for c in cands if c[1] == oracle]
            pubids = {c[0] for c in cands}
            if not pubids:
                unmatched += 1
                continue
            if len(pubids) > 1:
                ambiguous += 1
                continue
            hits = es_search(args.es, ex["question"], args.k)
            fo.write(json.dumps({
                "idx": i, "question": ex["question"], "pubid": pubids.pop(),
                "final_decision": ex["final_decision"], "has_oracle_v4": ex["has_oracle"],
                "hits": hits}) + "\n")
            n += 1
            if n % 100 == 0:
                print(n, flush=True)
    print(f"wrote {n}; unmatched {unmatched}; ambiguous pubid {ambiguous}")


if __name__ == "__main__":
    main()
