"""Yes/no(/maybe) accuracy on a v4 audit set whose test/ carries its own gold final_decision (e.g. expert =
pqa_labeled labels). Same decision extractor as eval11k answer_accuracy.py. 2026-12-09."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from datasets import load_from_disk
sys.path.insert(0, str(Path(__file__).parent / "eval11k"))
from answer_accuracy import extract_decision
ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--arms", default="base,v4"); a = ap.parse_args()
d = load_from_disk(f"data/processed/v4_audit/{a.set}/test")
rows = [i for i in range(len(d)) if d[i]["has_oracle"] and d[i]["final_decision"] in ("yes", "no", "maybe")]
gold = [d[i]["final_decision"] for i in rows]
rng = np.random.default_rng(0); R = {"n": len(rows), "gold": {g: gold.count(g) for g in ("yes", "no", "maybe")}}
for arm in a.arms.split(","):
    P = {json.loads(l)["idx"]: json.loads(l)["response"] for l in open(f"evaluation_results/v4/audit/raw/{a.set}/{arm}.jsonl")}
    dec = [extract_decision(P.get(i, "")) for i in rows]
    def stats(ix):
        rec = {g: np.mean([dec[k] == g for k in ix if gold[k] == g]) for g in ("yes", "no") if any(gold[k] == g for k in ix)}
        rec3 = {g: np.mean([dec[k] == g for k in ix if gold[k] == g]) for g in ("yes", "no", "maybe") if any(gold[k] == g for k in ix)}
        return np.mean(list(rec.values())), np.mean(list(rec3.values())), rec3
    b2, b3, rec = stats(range(len(rows)))
    boots = [stats(rng.integers(0, len(rows), len(rows)))[0] for _ in range(1000)]
    R[arm] = {"balanced_yes_no": round(100 * b2, 1), "ci": [round(100 * x, 1) for x in np.percentile(boots, [2.5, 97.5])],
              "balanced_3class": round(100 * b3, 1), "recall": {k: round(100 * v, 1) for k, v in rec.items()},
              "stated": {k: dec.count(k) for k in ("yes", "no", "maybe", None)}}
print(json.dumps(R, indent=1, default=str))
Path(f"evaluation_results/v4/audit/scored/{a.set}").mkdir(parents=True, exist_ok=True)
json.dump(R, open(f"evaluation_results/v4/audit/scored/{a.set}/yesno.json", "w"), indent=1, default=str)
