#!/usr/bin/env python3
"""v5 gate, step 4: base with a confidence threshold at v5's coverage, and the hand measures under more readers.

Written before the first-token output existed (runs/v5/NOTES.md, 2026-12-11 ~15:45).
Base scores, from the first generated token's top-20 log-probabilities (firsttoken.py):
  force (primary)  prompt "B force" (always answers): confidence = P(the larger of Yes / No); decision = that one
  B (secondary)    prompt B: P(Yes) + P(No); decision = the larger of the two
Threshold: base answers exactly as many gate rows as v5 did greedily, highest score first. No label is used.
v5's own curve uses P(larger of Yes / No) under its training prompt.

Hand labels ("do the five documents settle the question"), all by blind readers given question + documents only:
  reader 1  150 rows (75 judge none/related + 75 judge answerable)
  reader 2  those 150 + 100 more (the other 47 judge none/related, 53 more answerable)
  reader 3  the 100 more
"agree" = rows where the two readers of a row give the same class (none vs answers).
Rows are weighted by judge stratum size / labelled rows in the stratum.

Numerics (fixed after the first run, same scores): P(Yes) + P(No) is 1 to within rounding for three rows in four,
so ranking on it orders those rows by float noise. The script ranks on the complement added up directly: "other" =
mass on first tokens that are not a spelling of yes / no (base B), and other + the smaller of yes / no (force, = 1 -
max). The 481 rows base B keeps are the same under both computations.
Added after the first run (not pre-written): AUC of each arm's "other" mass for reader "answers" vs "none" rows.

Usage: 04_gate_confidence.py   (reads evaluation_results/v5/gate/raw/{scored.jsonl,firsttoken/*.jsonl})
"""
import argparse
import json
import re
from collections import Counter
from math import exp
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--gate", default=str(ROOT / "data/processed/v5_gate"))
ap.add_argument("--dir", default=str(ROOT / "evaluation_results/v5/gate"))
a = ap.parse_args()
G, D = Path(a.gate), Path(a.dir)
hits = [json.loads(l) for l in open(G / "gate_hits.jsonl")]
gold = {h["idx"]: h["final_decision"] for h in hits}
meta = {m["idx"]: m for m in map(json.loads, open(G / "prompts/meta.jsonl"))}
judge = {j["jid"]: j for j in map(json.loads, open(G / "gate_judge.jsonl")) if j.get("parsed")}
stratum = {}
for h in hits:
    j = judge.get(f"{h['idx']}:src") or judge.get(f"{h['idx']}:nosrc") or {}
    stratum[h["idx"]] = "neg" if j.get("docs_answer") in ("none", "related") else "pos"
N = Counter(stratum.values())
Q = sorted(gold)
rng = np.random.default_rng(0)


def reader(labels, key):
    if not (D / "hand" / labels).exists():
        return {}
    k = {int(i): q for i, q in json.load(open(D / "hand" / key))["items"].items()}
    return {k[x["item"]]: ("none" if x["label"] == "none" else "answers") for x in map(json.loads, open(D / "hand" / labels))}


r1, r2, r3 = reader("labels.jsonl", "key.json"), reader("labels_r2.jsonl", "key_r2.json"), reader("labels_r3.jsonl", "key_r3.json")
HAND = {"reader 1 (150)": r1}
if r2:
    HAND["reader 2 (250)"] = r2
    pairs = {q: (r1[q], r2[q]) for q in r1 if q in r2}
    pairs.update({q: (r2[q], r3[q]) for q in r3 if q in r2})
    HAND["two readers agree"] = {q: x for q, (x, y) in pairs.items() if x == y}


# ---- arms: per question (answered, decision) ----
def greedy(arm):
    out = {}
    for r in map(json.loads, open(D / "raw/scored.jsonl")):
        if r["arm"] == arm and r["set"] == "gate":
            yn = r["decision"] in ("yes", "no")
            out[r["qidx"]] = (yn and not r["idk"], r["decision"] if yn else None)  # abstention-first reading
    return out


def first(path, render):
    """{qidx: (p_yes, p_no, p_other)} for the gate set of one rendering; other = top-20 mass not on a yes / no spelling."""
    out = {}
    for r in map(json.loads, open(path)):
        m = meta[r["idx"]]
        if m["render"] != render or m["set"] != "gate":
            continue
        p = Counter()
        for t, lp in r["top"]:
            k_ = re.sub(r"[^a-z]", "", t.lower())
            p[k_ if k_ in ("yes", "no") else "other"] += exp(lp)
        out[m["qidx"]] = (p["yes"], p["no"], p["other"])
    return out


def thresholded(probs, score, k):
    order = sorted(Q, key=lambda q: score(*probs[q]))  # score = uncertainty, lowest first
    keep = set(order[:k])
    return {q: (q in keep, "yes" if probs[q][0] >= probs[q][1] else "no") for q in Q}  # noqa: E501


def measures(arm, hand):
    ans = [q for q in Q if arm[q][0]]
    cor = lambda q: arm[q][0] and arm[q][1] == gold[q]  # noqa: E731
    acc = lambda g: float(np.mean([cor(q) for q in ans if gold[q] == g])) if any(gold[q] == g for q in ans) else float("nan")  # noqa: E731
    no = [q for q in ans if arm[q][1] == "no"]
    m = {"coverage": len(ans) / len(Q), "correct, abstain = wrong": float(np.mean([cor(q) for q in Q])),
         "balanced on answered": (acc("yes") + acc("no")) / 2,
         "stated no is wrong": float(np.mean([gold[q] == "yes" for q in no])) if no else float("nan")}
    for name, lab in hand.items():
        n = Counter(stratum[q] for q in lab)
        w = {q: N[stratum[q]] / n[stratum[q]] for q in lab}
        for cls, tag in (("none", "hand none: answers"), ("answers", "hand answers: answers")):
            ids = [q for q in lab if lab[q] == cls]
            est = lambda ids_: float(np.average([arm[q][0] for q in ids_], weights=[w[q] for q in ids_]))  # noqa: E731
            bs = []
            for _ in range(1000):
                s = [ids[i] for i in rng.integers(0, len(ids), len(ids))]
                bs.append(est(s))
            m[f"{name}: {tag}"] = (est(ids), *np.percentile(bs, [2.5, 97.5]), len(ids))
    return m


FT = D / "raw/firsttoken"
v5g = greedy("v5")
k = sum(x[0] for x in v5g.values())
arms = {"v5 (greedy)": v5g, "base B (greedy)": greedy("base B"), "base train prompt (greedy)": greedy("base train")}
pf = first(FT / "base_frontier.jsonl", "tunedB_force")
pb = first(FT / "base_frontier.jsonl", "tunedB")
pv = first(FT / "v5.jsonl", "train")
conf = lambda y, n, o: o + min(y, n)  # noqa: E731  (1 - max, added up directly)
off = lambda y, n, o: o  # noqa: E731
arms[f"base force, threshold at {k}"] = thresholded(pf, conf, k)
arms[f"base B, threshold at {k}"] = thresholded(pb, off, k)

pc = lambda x: "-" if x != x else f"{100 * x:.1f}"  # noqa: E731
M = {n: measures(x, HAND) for n, x in arms.items()}
lines = ["# Gate: base with a confidence threshold at v5's coverage", "",
         f"v5 answers {k} of {len(Q)} gate rows greedily; each thresholded base arm answers its {k} most confident rows.",
         "Hand rows per reader set: " + "; ".join(f"{n}: {len(l)} ({sum(v == 'none' for v in l.values())} none)" for n, l in HAND.items()) + ".", "",
         "| measure | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
for key in next(iter(M.values())):
    cells = []
    for n in arms:
        v = M[n][key]
        cells.append(f"{pc(v[0])} [{100 * v[1]:.0f}-{100 * v[2]:.0f}]" if isinstance(v, tuple) else pc(v))
    lines.append(f"| {key}{' (n=%d)' % M[next(iter(arms))][key][3] if isinstance(M[next(iter(arms))][key], tuple) else ''} | " + " | ".join(cells) + " |")

# paired differences v5 - thresholded base on the hand measures (resampling the labelled rows)
lines.append("")
for other in (f"base force, threshold at {k}", f"base B, threshold at {k}", "base B (greedy)"):
    for name, lab in HAND.items():
        n = Counter(stratum[q] for q in lab)
        w = {q: N[stratum[q]] / n[stratum[q]] for q in lab}
        out = []
        for cls in ("none", "answers"):
            ids = [q for q in lab if lab[q] == cls]
            d = lambda s: float(np.average([arms["v5 (greedy)"][q][0] - arms[other][q][0] for q in s], weights=[w[q] for q in s]))  # noqa: E731
            bs = [d([ids[i] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(2000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            out.append(f"{cls} rows {100 * d(ids):+.1f} ({100 * lo:+.1f}..{100 * hi:+.1f})")
        lines.append(f"v5 - {other}, answer rate, {name}: " + "; ".join(out) + ".")

# reader agreement
if r2:
    lines += ["", "## Reader agreement (none vs answers)", ""]
    for nm, (x, y) in (("reader 1 vs reader 2 (150 rows)", (r1, r2)), ("reader 2 vs reader 3 (100 rows)", (r2, r3))):
        ids = [q for q in x if q in y]
        if not ids:
            continue
        c = Counter((x[q], y[q]) for q in ids)
        po = (c["none", "none"] + c["answers", "answers"]) / len(ids)
        pa, pb_ = sum(x[q] == "none" for q in ids) / len(ids), sum(y[q] == "none" for q in ids) / len(ids)
        pe = pa * pb_ + (1 - pa) * (1 - pb_)
        lines.append(f"- {nm}: agree {100 * po:.1f}%, kappa {(po - pe) / (1 - pe):.2f}; both none {c['none', 'none']}, "
                     f"both answers {c['answers', 'answers']}, first none / second answers {c['none', 'answers']}, "
                     f"first answers / second none {c['answers', 'none']}.")
    for nm, lab in HAND.items():
        c = Counter((stratum[q], lab[q]) for q in lab)
        lines.append(f"- {nm} vs judge: judge none/related -> hand none {c['neg', 'none']}, answers {c['neg', 'answers']}; "
                     f"judge answerable -> hand none {c['pos', 'none']}, answers {c['pos', 'answers']}.")

# how well each arm's first-token "other" mass separates rows the reader says are answered from rows it says are not
def auc(sc_, ids, y, w):
    s_ = np.array([sc_[q] for q in ids])
    pos, neg = np.where(y)[0], np.where(~y)[0]
    cmp_ = (s_[pos][:, None] < s_[neg][None, :]) + 0.5 * (s_[pos][:, None] == s_[neg][None, :])
    W = w[pos][:, None] * w[neg][None, :]
    return float(np.sum(cmp_ * W) / W.sum())


AUC = {}
lab = HAND.get("reader 2 (250)", r1)
ids_ = np.array(sorted(lab))
n_ = Counter(stratum[q] for q in lab)
y_ = np.array([lab[q] == "answers" for q in ids_])
w_ = np.array([N[stratum[q]] / n_[stratum[q]] for q in ids_])
SC = {"v5 (train prompt)": pv, "base B": pb, "base B strict": first(FT / "base_frontier.jsonl", "tunedB_strict"),
      "base A": first(FT / "base_frontier.jsonl", "tunedA"), "base B force": pf,
      "base train prompt": first(FT / "base_train.jsonl", "train")}
SC = {n: {q: v[2] for q, v in p.items()} for n, p in SC.items()}
boot = [rng.integers(0, len(ids_), len(ids_)) for _ in range(2000)]
lines += ["", f"## First-token mass off yes / no as an answerability score ({len(ids_)} hand rows, weighted; not pre-written)", "",
          "AUC for reader \"answers\" vs \"none\" rows; the last column is v5 minus the arm, resampling rows.", "",
          "| arm | AUC | mass at the 481st row | v5 - arm |", "|---|---|---|---|"]
for n, sc_ in SC.items():
    AUC[n] = auc(sc_, ids_, y_, w_)
    d = [auc(SC["v5 (train prompt)"], ids_[i], y_[i], w_[i]) - auc(sc_, ids_[i], y_[i], w_[i]) for i in boot]
    lo, hi = np.percentile(d, [2.5, 97.5])
    lines.append(f"| {n} | {AUC[n]:.3f} | {sorted(sc_.values())[k - 1]:.1e} | "
                 + ("-" if n.startswith("v5") else f"{AUC['v5 (train prompt)'] - AUC[n]:+.3f} ({lo:+.3f}..{hi:+.3f})") + " |")

# accuracy on answered over coverage
lines += ["", "## Accuracy on answered rows by coverage (most confident rows first)", "",
          "| coverage | v5 own confidence | base force | base B |", "|---|---|---|---|"]
curves = {}
for cov in range(50, 101, 5):
    kk = round(len(Q) * cov / 100)
    row = []
    for nm, pr, sc in (("v5", pv, conf), ("force", pf, conf), ("B", pb, off)):
        t = thresholded(pr, sc, kk)
        ans = [q for q in Q if t[q][0]]
        acc = float(np.mean([t[q][1] == gold[q] for q in ans]))
        bal = float(np.mean([np.mean([t[q][1] == gold[q] for q in ans if gold[q] == g]) for g in ("yes", "no")]))
        row.append(f"{100 * acc:.1f} (balanced {100 * bal:.1f})")
        curves.setdefault(nm, {})[cov] = [acc, bal]
    lines.append(f"| {cov} | " + " | ".join(row) + " |")
lines.append("")
lines.append("v5's own curve forces a Yes/No from its first-token probabilities even where it abstained greedily, so its "
             "right end is not its deployed behaviour.")
(D / "confidence_report.md").write_text("\n".join(lines) + "\n")
json.dump({"k": k, "measures": M, "curves": curves, "auc_other_mass": AUC}, open(D / "confidence_metrics.json", "w"), indent=1,
          default=lambda o: float(o))
print("\n".join(lines))
