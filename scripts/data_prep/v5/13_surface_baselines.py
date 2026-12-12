#!/usr/bin/env python3
"""Surface baselines on v5 training rows: what can be predicted without reading the documents' findings.

Fixed before training (runs/v5/NOTES.md, 2026-12-11): on the FINAL mix,
  answer vs abstain from question-document word overlap alone, and
  yes vs no from the question alone (TF-IDF),
must be no higher than the same figures on the BioASQ train-side rows (expert questions, real retrieval).

Per row set (all rows, mined, BioASQ, each view):
  answer vs abstain   AUC of max question-chunk overlap; cross-validated AUC of a small boosted model on
                      overlap statistics, on document count + lengths, and of TF-IDF on the question alone
  yes vs no           cross-validated AUC of TF-IDF on the question alone; of overlap/length features
  evidence document   how often it is the chunk with the highest overlap (chance = mean 1/n), the longest
                      chunk, and its position
Cross-validation folds are grouped by source paper (mined) or question (BioASQ), so two views of one
question never sit on both sides.

Controls: --null permutes the targets within the set (every AUC must come out ~0.5); running on the
unbalanced candidate file (12_build_rows.py --all) must show the source-view signal the mix removes.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("raft_targets", ROOT / "scripts/data_prep/raft_targets.py")
rtg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rtg)
cw = rtg._content_words


def features(r):
    user = r["messages"][1]["content"]
    body = user[len("Documents:\n"):].rsplit("\n\nQuestion: ", 1)[0]
    docs = []
    for i in range(r["n_docs"], 0, -1):  # split from the last label backwards: chunk text may hold "[D6]"
        body, t = body.rsplit(f"[D{i}] ", 1)
        docs.append(t.strip())
    docs.reverse()
    qw = cw(r["question"])
    ov = np.array([len(qw & cw(t)) / max(len(qw), 1) for t in docs])
    ln = np.array([len(t) for t in docs])
    s = np.sort(ov)[::-1]
    return {"ov": ov, "len": ln,
            "x_ov": [s[0], s[1], s[0] - s[1], ov.mean(), len(qw)],
            "x_len": [len(docs), ln.sum(), ln.max(), ln.min(), ln.mean(), len(r["question"])]}


def cv_auc(model, X, y, groups):
    if len(set(y)) < 2 or min(np.bincount(y)) < 10:
        return None
    k = min(5, len(set(groups)))
    p = cross_val_predict(model, X, y, groups=groups, cv=GroupKFold(k), method="predict_proba")[:, 1]
    return round(float(roc_auc_score(y, p)), 3)


def tfidf():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(C=3.0, max_iter=2000))


def report(rows, feats, rng=None):
    tgt = np.array([r["target"] for r in rows])
    if rng is not None:
        tgt = rng.permutation(tgt)
    groups = np.array([r["qid"].rsplit(":", 1)[0] if r["origin"] == "mined" else r["qid"] for r in rows])
    q = np.array([r["question"] for r in rows], dtype=object)
    Xo = np.array([f["x_ov"] for f in feats])
    Xl = np.array([f["x_len"] for f in feats])
    o = {"n": len(rows), "targets": {t: int((tgt == t).sum()) for t in ("yes", "no", "abstain")}}
    y = (tgt != "abstain").astype(int)
    gbm = lambda: HistGradientBoostingClassifier(max_iter=100)  # noqa: E731
    if 0 < y.sum() < len(y):
        o["answer_vs_abstain"] = {
            "auc_max_overlap": round(float(roc_auc_score(y, Xo[:, 0])), 3),
            "cv_auc_overlap_features": cv_auc(gbm(), Xo, y, groups),
            "cv_auc_count_and_lengths": cv_auc(gbm(), Xl, y, groups),
            "cv_auc_question_tfidf": cv_auc(tfidf(), q, y, groups)}
    a = tgt != "abstain"
    if a.sum():
        ya = (tgt[a] == "no").astype(int)
        o["yes_vs_no"] = {
            "cv_auc_question_tfidf": cv_auc(tfidf(), q[a], ya, groups[a]),
            "cv_auc_overlap_features": cv_auc(gbm(), Xo[a], ya, groups[a]),
            "cv_auc_count_and_lengths": cv_auc(gbm(), Xl[a], ya, groups[a])}
        if rng is None:  # evidence position is a property of the row, not of the (permuted) target
            ev = [(int(r["evidence_id"][1:]) - 1, f) for r, f in zip(rows, feats) if r["evidence_id"]]
            o["evidence_doc"] = {
                "is_max_overlap_doc": round(float(np.mean([f["ov"][i] == f["ov"].max() for i, f in ev])), 3),
                "is_longest_doc": round(float(np.mean([f["len"][i] == f["len"].max() for i, f in ev])), 3),
                "chance_1_over_n": round(float(np.mean([1 / len(f["ov"]) for _, f in ev])), 3),
                "is_D1": round(float(np.mean([i == 0 for i, _ in ev])), 3)}
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=str(ROOT / "data/processed/raft_v5/train.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--null", action="store_true", help="also run every set with permuted targets")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.rows)]
    feats = [features(r) for r in rows]
    sets = {"all": lambda r: True, "mined": lambda r: r["origin"] == "mined",
            "bioasq": lambda r: r["origin"] == "bioasq",
            "view_src": lambda r: r["view"] == "src", "view_nosrc": lambda r: r["view"] == "nosrc"}
    res = {}
    for name, keep in sets.items():
        idx = [i for i, r in enumerate(rows) if keep(r)]
        if not idx:
            continue
        sub, sf = [rows[i] for i in idx], [feats[i] for i in idx]
        res[name] = report(sub, sf)
        if a.null:
            res[name + " (targets permuted)"] = report(sub, sf, np.random.default_rng(0))
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps({"rows": a.rows, "sets": res}, indent=1))


if __name__ == "__main__":
    main()
