#!/usr/bin/env python3
"""v5 mined questions, step 1: sample abstracts from the local PubMed index for question mining.

A seeded random draw of papers from pubmed_chunks (first chunks only, then all chunks of each drawn
PMID joined in order = the abstract). Papers behind PubMedQA (any subset) or listed as a BioASQ
document are left out, so mined questions cannot restate a benchmark item. The title is NOT put in
the text the miner reads: PubMedQA questions are rewritten titles, and that echo is the shortcut v5
has to avoid.

Also writes the style-example pool for the miner: BioASQ questions from the v4 TRAIN split only
(never validation/test), a fixed number per type. Any later re-split must keep these in train.

Outputs (OUT):
  abstracts.jsonl        {"id": pmid, "text": abstract, "title", "pub_year", "pub_types", "sections", "n_chunks"}
  bioasq_examples.jsonl  {"id", "type", "question"}
"""
import argparse
import json
import random
import re
from pathlib import Path

import requests
from datasets import load_from_disk

ROOT = Path(__file__).resolve().parents[3]


def benchmark_pmids(raw: Path):
    ids = set()
    for sub in ("pqa_labeled", "pqa_artificial", "pqa_unlabeled"):
        for split in load_from_disk(str(raw / "pubmedqa" / sub)).values():
            ids.update(str(x) for x in split["pubid"])
    n_pqa = len(ids)
    for q in json.load(open(raw / "bioasq/BioASQ-training14b/trainining14b.json"))["questions"]:
        ids.update(re.sub(r"\D", "", u.rsplit("/", 1)[-1]) for u in q.get("documents", []))
    return ids, n_pqa


def draw(es, n, seed, year_from, pub_types=None):
    flt = [{"term": {"chunk_index": 0}}, {"range": {"pub_year": {"gte": year_from}}}]
    if pub_types:
        flt.append({"terms": {"pub_types": pub_types}})
    body = {"size": n, "_source": ["pmid"],
            "query": {"function_score": {
                "query": {"bool": {"filter": flt,
                                   "must_not": [{"term": {"is_retracted": True}}]}},
                "random_score": {"seed": seed, "field": "_seq_no"}, "boost_mode": "replace"}}}
    r = requests.post(f"{es}/pubmed_chunks/_search", json=body, timeout=600)
    r.raise_for_status()
    return [str(h["_source"]["pmid"]) for h in r.json()["hits"]["hits"]]


def chunks(es, pmids):
    out = {}
    for i in range(0, len(pmids), 50):
        body = {"size": 2000, "query": {"terms": {"pmid": pmids[i:i + 50]}},
                "_source": ["pmid", "chunk_index", "section", "text", "title", "pub_year", "pub_types",
                            "journal", "doi", "mesh_terms", "mesh_major"]}
        r = requests.post(f"{es}/pubmed_chunks/_search", json=body, timeout=120)
        r.raise_for_status()
        for h in r.json()["hits"]["hits"]:
            out.setdefault(str(h["_source"]["pmid"]), []).append(h["_source"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--year_from", type=int, default=1990)
    ap.add_argument("--min_chars", type=int, default=600, help="shorter abstracts carry too little to ask about")
    ap.add_argument("--pub_types", help="comma list: only papers with one of these PubMed publication types")
    ap.add_argument("--stratum", default="random", help="label stored with each abstract")
    ap.add_argument("--exclude", nargs="*", default=[], help="abstracts.jsonl files whose PMIDs are left out")
    ap.add_argument("--examples_per_type", type=int, default=15, help="0: do not write the style-example pool")
    ap.add_argument("--es", default="http://127.0.0.1:9200")
    ap.add_argument("--raw", default=str(ROOT / "data/raw"))
    ap.add_argument("--data", default=str(ROOT / "data/processed/raft_final_v4"))
    ap.add_argument("--out", default=str(ROOT / "data/processed/v5_mined/pilot"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    skip, n_pqa = benchmark_pmids(Path(a.raw))
    print(f"benchmark PMIDs left out: {len(skip)} ({n_pqa} PubMedQA)")
    for f in a.exclude:
        skip.update(json.loads(l)["id"] for l in open(f))
    n_draw = min(10000, max(400, int(a.n * 1.6)))  # one ES page (max_result_window 10,000)
    pmids = draw(a.es, n_draw, a.seed, a.year_from, a.pub_types.split(",") if a.pub_types else None)
    by = chunks(a.es, pmids)
    kept, why = [], {"benchmark": 0, "short": 0, "gap": 0}
    for p in pmids:
        cs = sorted(by.get(p, []), key=lambda c: c["chunk_index"])
        text = " ".join(c["text"].strip() for c in cs)
        if p in skip:
            why["benchmark"] += 1
        elif [c["chunk_index"] for c in cs] != list(range(len(cs))):
            why["gap"] += 1
        elif len(text) < a.min_chars:
            why["short"] += 1
        else:
            kept.append({"id": p, "text": text, "stratum": a.stratum, "seed": a.seed,
                         "title": cs[0].get("title"), "pub_year": cs[0].get("pub_year"),
                         "pub_types": cs[0].get("pub_types"), "journal": cs[0].get("journal"),
                         "doi": cs[0].get("doi"), "mesh_terms": cs[0].get("mesh_terms"),
                         "mesh_major": cs[0].get("mesh_major"), "sections": [c.get("section") for c in cs],
                         "chunk_chars": [len(c["text"].strip()) for c in cs], "n_chunks": len(cs)})
        if len(kept) == a.n:
            break
    if len(kept) < a.n:
        raise SystemExit(f"only {len(kept)} of {a.n} abstracts: draw more (several seeds)")
    with open(out / "abstracts.jsonl", "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    lens = sorted(len(r["text"]) for r in kept)
    print(json.dumps({"drawn": len(pmids), "kept": len(kept), "dropped": why,
                      "chars_median": lens[len(lens) // 2], "chars_max": lens[-1],
                      "structured": sum(any(r["sections"]) for r in kept)}))

    if not a.examples_per_type:
        return
    # style examples: BioASQ train questions only
    raw = {q["body"].strip(): q for q in
           json.load(open(Path(a.raw) / "bioasq/BioASQ-training14b/trainining14b.json"))["questions"]}
    d = load_from_disk(a.data)
    held = {q.strip() for s in ("validation", "test")
            for q, src in zip(d[s]["question"], d[s]["source"]) if src == "bioasq"}
    train = sorted({q.strip() for q, src in zip(d["train"]["question"], d["train"]["source"])
                    if src == "bioasq"} - held)
    rng = random.Random(a.seed)
    rng.shuffle(train)
    n_by, ex = {}, []
    for q in train:
        t = raw[q]["type"] if q in raw else None
        if t and n_by.get(t, 0) < a.examples_per_type and len(q) <= 160:
            n_by[t] = n_by.get(t, 0) + 1
            ex.append({"id": raw[q]["id"], "type": t, "question": q})
    with open(out / "bioasq_examples.jsonl", "w") as f:
        for e in ex:
            f.write(json.dumps(e) + "\n")
    print(f"style examples: {n_by}")


if __name__ == "__main__":
    main()
