#!/usr/bin/env python3
"""Pre-publication audit of v4 on the existing outputs (local, no GPU). 2026-12-09.

Looks for v3-style hidden problems the headline metrics cannot show:
  1. contamination: test questions / oracle texts that also occur in train (as oracle or distractor)
  2. lexical baseline: does question-word overlap alone find the oracle and decide has_oracle?
  3. breakdowns of correct_behaviour and yes/no by doc count, oracle position, source, PubMedQA subset
  4. answer prior: stated yes/no rates vs gold

Usage: venv/bin/python scripts/evaluation/v4_audit.py --out evaluation_results/v4/audit
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "data_prep"))
sys.path.insert(0, str(ROOT / "scripts" / "evaluation" / "eval11k"))
from raft_targets import _content_words  # noqa: E402
from answer_accuracy import extract_decision  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "data/processed/raft_final_v4"))
ap.add_argument("--raw", default=str(ROOT / "evaluation_results/v4/raw/v4test"))
ap.add_argument("--scored", default=str(ROOT / "evaluation_results/v4/scored/v4test/per_question_scores.jsonl"))
ap.add_argument("--pqa_raw", default=str(ROOT / "data/raw/pubmedqa"))
ap.add_argument("--out", default=str(ROOT / "evaluation_results/v4/audit"))
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
R = {}

dd = load_from_disk(a.data)
test = dd["test"].to_list()
train_cols = dd["train"].select_columns(["question", "documents", "has_oracle", "final_decision"])


def norm(q):
    return re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()


# 1. Contamination
train_q = Counter(norm(q) for q in train_cols["question"])
train_oracle, train_distr = set(), set()
train_q_by_oracle = {}
for docs, q in zip(train_cols["documents"], train_cols["question"]):
    for d in docs:
        if d["is_oracle"]:
            train_oracle.add(d["text"])
            train_q_by_oracle[d["text"]] = q
        else:
            train_distr.add(d["text"])
flags = []
for i, r in enumerate(test):
    orc = next((d["text"] for d in r["documents"] if d["is_oracle"]), None)
    flags.append({
        "q_in_train": norm(r["question"]) in train_q,
        "oracle_is_train_oracle": orc is not None and orc in train_oracle,
        "oracle_is_train_distractor": orc is not None and orc in train_distr,
        "any_doc_is_train_oracle": any(d["text"] in train_oracle for d in r["documents"]),
    })
R["contamination"] = {k: int(sum(f[k] for f in flags)) for k in flags[0]}
R["contamination"]["test_rows"] = len(test)

# Load predictions and per-question scores
preds = {}
for arm in ("base", "v4"):
    preds[arm] = {}
    for line in open(Path(a.raw) / f"{arm}.jsonl"):
        p = json.loads(line)
        preds[arm][p["idx"]] = p["response"]
scores = defaultdict(dict)
for line in open(a.scored):
    s = json.loads(line)
    scores[s["arm"]][s["idx"]] = s
cb_key = "correct_behaviour"


def cb(arm, i):
    v = scores[arm][i].get(cb_key)
    return None if v is None else float(v)


def summarise(idxs, label):
    o = {"n": len(idxs)}
    for arm in ("base", "v4"):
        v = [cb(arm, i) for i in idxs if cb(arm, i) is not None]
        o[f"{arm}_cb"] = round(100 * float(np.mean(v)), 1) if v else None
        yn = [i for i in idxs if test[i]["has_oracle"] and test[i]["final_decision"] in ("yes", "no")]
        if yn:
            rec = {}
            for g in ("yes", "no"):
                gi = [i for i in yn if test[i]["final_decision"] == g]
                if gi:
                    rec[g] = np.mean([extract_decision(preds[arm].get(i, "")) == g for i in gi])
            o[f"{arm}_bal"] = round(100 * float(np.mean(list(rec.values()))), 1) if len(rec) == 2 else None
            o["n_gold_no"] = sum(test[i]["final_decision"] == "no" for i in yn)
    return o


# contamination split scores
clean = [i for i, f in enumerate(flags) if not any(f.values())]
dirty = [i for i, f in enumerate(flags) if f["q_in_train"] or f["oracle_is_train_oracle"]]
R["by_contamination"] = {"clean": summarise(clean, "clean"), "q_or_oracle_seen": summarise(dirty, "dirty")}

# 2. Lexical baseline
ov_max, ov_or_rank1, y = [], [], []
for r in test:
    q = _content_words(r["question"])
    ovs = [len(q & _content_words(d["text"])) / max(len(q), 1) for d in r["documents"]]
    ov_max.append(max(ovs))
    y.append(int(r["has_oracle"]))
    if r["has_oracle"]:
        j = next(k for k, d in enumerate(r["documents"]) if d["is_oracle"])
        ov_or_rank1.append(int(ovs[j] == max(ovs)))
R["lexical_baseline"] = {
    "auc_has_oracle_from_max_overlap": round(float(roc_auc_score(y, ov_max)), 4),
    "oracle_is_max_overlap_doc": round(float(np.mean(ov_or_rank1)), 4),
}
# best threshold accuracy on correct-behaviour-like decision (answer iff max overlap > t)
ts = np.quantile(ov_max, np.linspace(0.01, 0.99, 99))
acc = [(np.mean((np.array(ov_max) > t) == np.array(y)), float(t)) for t in ts]
R["lexical_baseline"]["best_threshold_has_oracle_acc"] = round(100 * max(acc)[0], 1)
R["lexical_baseline"]["threshold"] = round(max(acc)[1], 3)

# 3. Breakdowns
by = defaultdict(lambda: defaultdict(list))
for i, r in enumerate(test):
    n = len(r["documents"])
    by["n_docs"][n].append(i)
    by["source"][r["source"]].append(i)
    if r["has_oracle"]:
        pos = next(k for k, d in enumerate(r["documents"]) if d["is_oracle"]) + 1
        by["oracle_label"][pos].append(i)
# PubMedQA subset (labeled = expert labels; artificial = heuristic)
labeled_q = set()
try:
    ds = load_from_disk(str(Path(a.pqa_raw) / "pqa_labeled"))
    for split in ds.values():
        labeled_q.update(norm(q) for q in split["question"])
except Exception as e:  # noqa: BLE001
    R["pqa_labeled_error"] = repr(e)
for i, r in enumerate(test):
    if r["source"] == "pubmedqa":
        by["pqa_subset"]["labeled" if norm(r["question"]) in labeled_q else "artificial"].append(i)
R["breakdowns"] = {k: {str(kk): summarise(v, kk) for kk, v in sorted(d.items())} for k, d in by.items()}

# 4. Answer prior
yn = [i for i, r in enumerate(test) if r["has_oracle"] and r["final_decision"] in ("yes", "no", "maybe")]
R["answer_prior"] = {"gold": dict(Counter(test[i]["final_decision"] for i in yn))}
for arm in ("base", "v4"):
    R["answer_prior"][arm] = dict(Counter(extract_decision(preds[arm].get(i, "")) for i in yn))

json.dump(R, open(out / "audit.json", "w"), indent=1, default=str)
print(json.dumps(R, indent=1, default=str))
