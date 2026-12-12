#!/usr/bin/env python3
"""Pick the v5 epoch on held-out MINED rows, never on the BioASQ gate.

Rule, fixed before training: the epoch with the highest balanced 3-class accuracy (mean recall of yes, no
and abstain against the row's target) on the validation rows of the mined corpus (papers no training row
comes from); ties go to the earlier epoch. The gate is generated only for the picked epoch.

Usage: select_epoch.py --val val.jsonl --gen "gen/val_e*.jsonl" --out pick.json
"""
import argparse
import glob
import json
import re

ap = argparse.ArgumentParser()
ap.add_argument("--val", required=True)
ap.add_argument("--gen", required=True, help="glob; the epoch is read from _e<k>.jsonl")
ap.add_argument("--out", required=True)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.val)]


def cls(resp):
    t = resp.lstrip()
    return "yes" if t.startswith("Yes.") else "no" if t.startswith("No.") else \
        "abstain" if t.startswith("I cannot answer") else "other"


res = {}
for path in sorted(glob.glob(a.gen)):
    e = int(re.search(r"_e(\d+)\.jsonl$", path).group(1))
    gen = {r["idx"]: r["response"] for r in map(json.loads, open(path))}
    assert len(gen) == len(rows), (path, len(gen), len(rows))
    rec, n, cite, other = {}, {}, [], 0
    for i, r in enumerate(rows):
        p = cls(gen[i])
        other += p == "other"
        n[r["target"]] = n.get(r["target"], 0) + 1
        rec[r["target"]] = rec.get(r["target"], 0) + (p == r["target"])
        if r["target"] != "abstain" and p == r["target"]:
            cite.append(f"[{r['evidence_id']}]" in gen[i])
    recall = {t: rec[t] / n[t] for t in n}
    res[e] = {"balanced_accuracy": sum(recall.values()) / len(recall), "recall": recall,
              "off_template": other, "right_decision_cites_target_doc": sum(cite) / max(len(cite), 1)}
    print(e, json.dumps(res[e]))
pick = max(sorted(res), key=lambda e: res[e]["balanced_accuracy"])
json.dump({"pick": pick, "epochs": res}, open(a.out, "w"), indent=1)
print("PICK", pick)
