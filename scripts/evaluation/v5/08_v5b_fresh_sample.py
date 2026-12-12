#!/usr/bin/env python3
"""v5b verdict: a fresh blind-reader sample of PubMedQA real-retrieval rows nobody has read.

Rule (runs/v5/NOTES.md, "Design and verdict rule", fixed before the V2 set was built): 300 rows drawn after the
training job, with the strata of the first 200-row sample (half judge none/related, half judge answerable, weighted
back by stratum size), two model readers, 100 rows shared. The 200 rows already read are left out.
Items are the question and the top-5 chunks in retrieval order (D1..D5), as in the first sample.

Output (--out): blind_<k>.jsonl per reader, INSTRUCTIONS.txt, key.json {items: {"<reader>:<item>": idx}, strata,
stratum_of, shared}.
"""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

ap = argparse.ArgumentParser()
ap.add_argument("--hits", default=str(ROOT / "data/processed/v4_retrieval/test_hits.jsonl"))
ap.add_argument("--judge", default=str(ROOT / "evaluation_results/v5/test_judge/judge.jsonl"))
ap.add_argument("--read", default=str(ROOT / "evaluation_results/v5/pubmedqa_retrieval/hand/key.json"))
ap.add_argument("--instructions", default=str(ROOT / "evaluation_results/v5b/v2_audit/INSTRUCTIONS.txt"))
ap.add_argument("--out", default=str(ROOT / "evaluation_results/v5b/verdict"))
ap.add_argument("--per_stratum", type=int, default=150)
ap.add_argument("--shared_per_stratum", type=int, default=50)
ap.add_argument("--seed", type=int, default=41)
a = ap.parse_args()

judge = {int(r["jid"].split(":")[0]): r["docs_answer"] for r in map(json.loads, open(a.judge))
         if r.get("docs_answer") in ("yes", "no", "mixed", "related", "none")}
st = {q: ("pos" if j in ("yes", "no", "mixed") else "neg") for q, j in judge.items()}
read = set(json.load(open(a.read))["items"].values())
hits = {}
for l in open(a.hits):
    r = json.loads(l)
    if r["idx"] in judge:
        hits[r["idx"]] = r
rng = random.Random(a.seed)
parts, shared, stratum_of = [[], []], [], {}
for s in ("neg", "pos"):
    pool = sorted(q for q in judge if st[q] == s and q not in read and q in hits)
    got = rng.sample(pool, a.per_stratum)
    print(f"{s}: {len(pool)} unread rows, taken {len(got)}")
    sh, rest = got[:a.shared_per_stratum], got[a.shared_per_stratum:]
    shared += sh
    half = len(rest) // 2
    parts[0] += sh + rest[:half]
    parts[1] += sh + rest[half:]
    stratum_of.update({q: s for q in got})
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
key = {"seed": a.seed, "items": {}, "strata": {s: sum(v == s for v in st.values()) for s in ("neg", "pos")},
       "stratum_of": {str(q): s for q, s in stratum_of.items()}, "shared": sorted(shared)}
for k, part in enumerate(parts, 1):
    random.Random(f"{a.seed}:reader{k}").shuffle(part)
    with open(out / f"blind_{k}.jsonl", "w") as f:
        for i, q in enumerate(part):
            h = hits[q]
            f.write(json.dumps({"item": i, "question": h["question"], "documents": [
                {"id": f"D{j + 1}", "text": x["text"]} for j, x in enumerate(h["hits"][:5])]}, ensure_ascii=False) + "\n")
            key["items"][f"{k}:{i}"] = q
    print(f"reader {k}: {len(part)} items")
(out / "INSTRUCTIONS.txt").write_text(open(a.instructions).read().replace("180 items", "the items"))
json.dump(key, open(out / "key.json", "w"), indent=1)
print("strata sizes:", key["strata"], "shared:", len(shared))
