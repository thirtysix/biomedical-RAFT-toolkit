#!/usr/bin/env python3
"""Tabulate the surface features a model can see against the target, per split.

Written 2026-12-09 after the v3 leak (oracle always D1; oracle rows 5 docs, no-oracle 4).
A clean dataset should show, for every feature here, no usable signal:

  has_oracle   predicted from doc count, total/max/min/mean doc length, label set
               (cross-validated AUC of a small gradient-boosted model; 0.5 = no signal)
  oracle       label (D1..Dn) and list position, each against uniform given n;
               P(oracle is the longest / shortest doc) against 1/n

Run it on raft_final_v3 first: it must flag the leak there (doc count AUC 1.0, oracle D1
100%), or it cannot be trusted to clear v4.

Usage:
  venv/bin/python scripts/data_prep/audit_surface_features.py --data data/processed/raft_final_v4 [--split test]
"""
import argparse
import json
from collections import Counter

import numpy as np
from datasets import load_from_disk
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--split", nargs="*", default=None)
ap.add_argument("--max_rows", type=int, default=50000, help="per split, random sample for the AUCs")
ap.add_argument("--out", default=None, help="write the report as JSON here")
a = ap.parse_args()

dd = load_from_disk(a.data)
report = {}
for split in a.split or list(dd.keys()):
    ds = dd[split].select_columns(["documents", "has_oracle", "source"])
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(ds))[: a.max_rows]
    rows = ds.select(sorted(idx.tolist()))
    docs = rows["documents"]
    y = np.array(rows["has_oracle"], dtype=int)
    n = np.array([len(d) for d in docs])
    lens = [np.array([len(x["text"]) for x in d]) for d in docs]
    X_count = n[:, None]
    X_len = np.array([[l.sum(), l.max(), l.min(), l.mean()] for l in lens])
    X_all = np.hstack([X_count, X_len])

    def auc(X):
        m = HistGradientBoostingClassifier(max_iter=100)
        return float(cross_val_score(m, X, y, cv=5, scoring="roc_auc").mean())

    r = {"rows_sampled": int(len(y)), "has_oracle_rate": float(y.mean())}
    r["doc_count_by_has_oracle"] = {str(bool(h)): dict(sorted(Counter(n[y == h].tolist()).items())) for h in (1, 0)}
    r["auc_has_oracle"] = {"doc_count": auc(X_count), "lengths": auc(X_len), "count+lengths": auc(X_all)}

    # Oracle label and position, against uniform given n.
    lab_dev, pos_dev, longest, shortest, exp_1n = [], [], 0, 0, 0.0
    lab_counts = Counter()
    k = 0
    for d, l in zip(docs, lens):
        o = [j for j, x in enumerate(d) if x["is_oracle"]]
        if not o:
            continue
        j = o[0]
        lab = int(d[j]["id"][1:])
        lab_counts[(len(d), lab)] += 1
        k += 1
        longest += int(l[j] == l.max())
        shortest += int(l[j] == l.min())
        exp_1n += 1 / len(d)
        lab_dev.append(lab == 1)
        pos_dev.append(j == 0)
    r["oracle_rows"] = k
    r["P(oracle label D1)"] = float(np.mean(lab_dev)) if k else None
    r["P(oracle first in list)"] = float(np.mean(pos_dev)) if k else None
    r["expected_1_over_n"] = exp_1n / k if k else None
    r["P(oracle longest doc)"] = longest / k if k else None
    r["P(oracle shortest doc)"] = shortest / k if k else None
    # Labels must be D1..Dn in list order (v4) or at least a permutation of 1..n.
    r["labels_in_list_order"] = float(np.mean([[int(x["id"][1:]) for x in d] == list(range(1, len(d) + 1)) for d in docs]))
    r["oracle_label_by_n"] = {str(nn): {f"D{lb}": c for (n2, lb), c in sorted(lab_counts.items()) if n2 == nn}
                              for nn in sorted({n2 for n2, _ in lab_counts})}
    report[split] = r
    print(f"\n== {split} ==")
    print(json.dumps(r, indent=1))

if a.out:
    with open(a.out, "w") as f:
        json.dump({"data": a.data, "splits": report}, f, indent=2)
