"""Export eval11k prompts and the fixed 1,000-question subset.

Writes, under evaluation_results/eval11k_inputs/ (default):
  test_prompts.jsonl    one line per test row: idx, has_oracle, source, messages[:-1]
  val_smoke_prompts.jsonl  50 validation rows for the pipeline smoke test
  subset1k_idx.json     sorted test row indices of the 1,000 subset
  fingerprint.json      md5 of the test arrow file and of test_prompts.jsonl

Subset rule: proportional stratified sample over (has_oracle, source) with
numpy.random.default_rng(42); counts by largest remainder so they sum to 1,000.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from datasets import load_from_disk

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/processed/raft_final")
ap.add_argument("--out", default="evaluation_results/eval11k_inputs")
ap.add_argument("--n_subset", type=int, default=1000)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
test = load_from_disk(f"{a.data}/test")
val = load_from_disk(f"{a.data}/validation")


def dump(ds, path, idxs):
    with open(path, "w") as f:
        for i in idxs:
            r = ds[int(i)]
            assert r["messages"][-1]["role"] == "assistant"
            f.write(json.dumps({"idx": int(i), "has_oracle": r["has_oracle"], "source": r["source"],
                                "messages": r["messages"][:-1]}) + "\n")


dump(test, out / "test_prompts.jsonl", range(len(test)))
rng_v = np.random.default_rng(a.seed)
dump(val, out / "val_smoke_prompts.jsonl", sorted(rng_v.choice(len(val), 50, replace=False)))

strata = {}
for i, (h, s) in enumerate(zip(test["has_oracle"], test["source"])):
    strata.setdefault((h, s), []).append(i)
keys = sorted(strata, key=str)
raw = {k: a.n_subset * len(strata[k]) / len(test) for k in keys}
cnt = {k: int(np.floor(raw[k])) for k in keys}
for k in sorted(keys, key=lambda k: raw[k] - cnt[k], reverse=True)[: a.n_subset - sum(cnt.values())]:
    cnt[k] += 1
rng = np.random.default_rng(a.seed)
subset = []
for k in keys:
    subset += [int(x) for x in rng.choice(strata[k], cnt[k], replace=False)]
subset.sort()
json.dump(subset, open(out / "subset1k_idx.json", "w"))


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


fp = {
    "test_arrow_md5": md5(next(Path(f"{a.data}/test").glob("*.arrow"))),
    "test_prompts_md5": md5(out / "test_prompts.jsonl"),
    "subset1k_idx_md5": md5(out / "subset1k_idx.json"),
    "n_test": len(test),
    "subset_counts": {f"{k[0]}|{k[1]}": cnt[k] for k in keys},
}
json.dump(fp, open(out / "fingerprint.json", "w"), indent=1)
print(json.dumps(fp, indent=1))
