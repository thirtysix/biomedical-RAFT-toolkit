#!/usr/bin/env python3
"""v5 mined questions, step 2: BM25 hits and answerability-judge inputs for mined questions.

Input: the output of `python -m bioevals.mine` (bio-evals repo) on abstracts.jsonl from step 1: per
paper a list of questions with type, exact_answer, status and a quote checked against the abstract.

Retrieval is the deployed runner's BM25 query on the question alone (same body as
evaluation/retrieval/01_retrieve.py), so the source paper comes back or not as it would for a user.
Hits use the schema of v5_retrieval/train20k_hits.jsonl ("pubid" = source PMID, "final_decision" =
the miner's intended yes/no, empty for open questions), plus "qid" = "<pmid>:<k>", the question's
position in its paper's mined list: stable across runs and files.

--types yesno (default) writes hits.jsonl and the judge inputs (the judge prompt is for yes/no
questions): --variants src_nosrc gives src (top 5 as retrieved, when the source paper is in it) and
nosrc (top 5 after removing the source paper); as retrieved = src if present, else nosrc.
--types factoid,list,summary writes hits_other.jsonl only (kept for the corpus; not judged yet).
Retrieval resumes: questions already in the hits file are skipped.
"""
import argparse
import importlib.util
import json
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ji = mod("ji", HERE / "02_judge_inputs.py")
rt = mod("rt", ROOT / "scripts/evaluation/retrieval/01_retrieve.py")


def questions(mined, types):
    qs, seen, n = [], set(), Counter()
    for line in open(mined):
        r = json.loads(line)
        if r.get("error"):
            n["paper_error"] += 1
            continue
        for k, q in enumerate(r.get("questions", [])):
            n["questions"] += 1
            text = (q.get("question") or "").strip()
            if q.get("type") not in types or not text:
                continue
            if text.lower() in seen:
                n["duplicate"] += 1
                continue
            seen.add(text.lower())
            ans = str(q.get("exact_answer") or "").strip()
            status = q.get("status")
            answered = status in ("answered", "partly_answered")
            if q["type"] == "yesno":
                ans = ans.lower()
                if answered and ans not in ("yes", "no"):
                    n["answered_without_yes_no"] += 1
                    continue
                if not answered:
                    ans = ""
            qs.append({"qid": f"{r['id']}:{k}", "question": text, "type": q["type"], "pubid": str(r["id"]),
                       "final_decision": ans if q["type"] == "yesno" else "", "exact_answer": ans,
                       "status": status, "quote": q.get("quote", ""), "quote_found": bool(q.get("quote_found")),
                       "stratum": r.get("stratum")})
    n["kept"] = len(qs)
    return qs, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mined", default=str(ROOT / "data/processed/v5_mined/pilot/mined.jsonl"))
    ap.add_argument("--es", default="http://127.0.0.1:9200")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--types", default="yesno")
    ap.add_argument("--variants", choices=("asis", "src_nosrc"), default="src_nosrc")
    ap.add_argument("--out", default=str(ROOT / "data/processed/v5_mined/pilot"))
    a = ap.parse_args()
    out = Path(a.out)
    types = set(a.types.split(","))
    yesno = types == {"yesno"}
    hits_path = out / ("hits.jsonl" if yesno else "hits_other.jsonl")

    qs, n = questions(a.mined, types)
    print(json.dumps(n), json.dumps(Counter(f"{x['type']}:{x['status']}:{x['final_decision']}" for x in qs)))

    done = [json.loads(l)["qid"] for l in open(hits_path)] if hits_path.exists() else []
    if done != [x["qid"] for x in qs[:len(done)]]:
        raise SystemExit(f"{hits_path} does not match the first {len(done)} questions: move it away to rebuild")
    t0 = time.time()
    with open(hits_path, "a") as f:
        for i, x in enumerate(qs):
            if i < len(done):
                continue
            f.write(json.dumps(dict(x, idx=i, hits=rt.es_search(a.es, x["question"], a.k))) + "\n")
            if (i + 1) % 1000 == 0:
                f.flush()
                print(f"{i + 1}/{len(qs)} {time.time() - t0:.0f}s", flush=True)

    rows = [json.loads(l) for l in open(hits_path)]
    rank = [next((k + 1 for k, h in enumerate(r["hits"]) if str(h["pmid"]) == r["pubid"]), None) for r in rows]
    m = len(rows)
    print(json.dumps({"n": m, "source_top1": round(sum(x == 1 for x in rank) / m, 3),
                      "source_top5": round(sum(x is not None and x <= 5 for x in rank) / m, 3),
                      f"source_top{a.k}": round(sum(x is not None for x in rank) / m, 3),
                      "fewer_than_5_hits": sum(len(r["hits"]) < 5 for r in rows)}))
    if yesno:
        name = "judge_inputs.jsonl" if a.variants == "asis" else "judge_inputs_src_nosrc.jsonl"
        with open(out / name, "w") as f:
            print(json.dumps(ji.from_hits(hits_path, f, asis=a.variants == "asis")))


if __name__ == "__main__":
    main()
