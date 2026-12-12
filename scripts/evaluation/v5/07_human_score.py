#!/usr/bin/env python3
"""v5, step 7: score a person's labels against the model readers' (sheet from 06_human_sheet.py).

Written before any human label exists. Reads evaluation_results/v5/human/{labels_human.jsonl,key.json}.

What is reported, and how it will be read (fixed here):
- PRIMARY: agreement on none vs answered (yes / no / mixed count as answered), per cell of the design (set x the
  model reader's call), because the sheet is half "none" by construction and the population is not.
  * P(person says none | reader said none) is the precision of the reader's "none" rows, the rows that carry every
    "answers when the documents do not settle it" figure.
  * P(person says answered | reader said answered) likewise for the other rows.
  Each with a Wilson 95% interval. n is 10 per cell and 20 per reader call per pooled set, so the intervals are wide:
  20/20 still leaves a lower bound near 84%.
- Reading: the reader's labels stand as a reference if the person agrees on at least 17 of 20 in BOTH reader calls
  (pooled over the two sets). Between 14 and 16 in either: usable with the disagreement rate stated next to every
  figure. 13 or fewer in either: the hand measures need human labels before any public claim.
- Also: raw agreement and Cohen's kappa over the 40 (design-balanced, so not a population figure), 4-class agreement
  on rows both call answered, the same split by the reader's own confidence flag, and every disagreement listed with
  both notes.
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
H = ROOT / "evaluation_results" / "v5" / "human"


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, 100 * (c - h)), min(100.0, 100 * (c + h))


def two(x):
    return "none" if x == "none" else "answers"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(H / "labels_human.jsonl"))
    ap.add_argument("--key", default=str(H / "key.json"))
    ap.add_argument("--out", default=str(H / "report.md"))
    a = ap.parse_args()
    key = {int(i): v for i, v in json.load(open(a.key))["items"].items()}
    lab = {}
    for line in open(a.labels):
        if line.strip():
            x = json.loads(line)
            assert x["label"] in ("yes", "no", "mixed", "none"), x
            lab[int(x["item"])] = x
    missing = sorted(set(key) - set(lab))
    rows = [(i, key[i], lab[i]) for i in sorted(lab) if i in key]
    L = [f"# Person vs model reader: do the documents settle the question? ({len(rows)} of {len(key)} items labelled)", ""]
    if missing:
        L += [f"Unlabelled items (sheet numbers): {', '.join(str(i + 1) for i in missing)}.", ""]

    def line(name, sel):
        n = len(sel)
        k = sum(two(h["label"]) == two(k_["reader_label"]) for _, k_, h in sel)
        lo, hi = wilson(k, n)
        return f"| {name} | {k} / {n} | {100 * k / n:.0f} | {lo:.0f}-{hi:.0f} |" if n else f"| {name} | 0 / 0 | | |"

    L += ["## Agreement on none vs answered", "", "| rows | person agrees | % | Wilson 95% |", "|---|---|---|---|"]
    verdict = []
    for cell, text in (("none", "reader said none"), ("answers", "reader said answered")):
        sel = [r for r in rows if r[1]["cell"] == cell]
        L.append(line(f"**{text}, both sets**", sel))
        verdict.append(sum(two(h["label"]) == cell for _, _, h in sel))
        for s in ("gate", "pubmedqa"):
            L.append(line(f"{text}, {s}", [r for r in sel if r[1]["set"] == s]))
        for c in ("high", "low"):
            L.append(line(f"{text}, reader confidence {c}", [r for r in sel if r[1]["reader_confidence"] == c]))
    if not missing:
        worst = min(verdict)
        reading = ("the reader's labels stand as a reference" if worst >= 17 else
                   "usable with the disagreement rate stated next to every figure" if worst >= 14 else
                   "the hand measures need human labels before any public claim")
        L += ["", f"**Reading by the rule written beforehand:** {verdict[0]} of 20 and {verdict[1]} of 20: {reading}."]
    n = len(rows)
    po = sum(two(h["label"]) == two(k["reader_label"]) for _, k, h in rows) / n
    ph, pr = (Counter(two(h["label"]) for _, _, h in rows), Counter(two(k["reader_label"]) for _, k, _ in rows))
    pe = sum(ph[c] * pr[c] for c in ("none", "answers")) / n / n
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    both = [(k, h) for _, k, h in rows if two(h["label"]) == "answers" and k["cell"] == "answers"]
    same = sum(h["label"] == k["reader_label"] for k, h in both)
    L += ["", f"Over all {n} labelled rows (half \"none\" by design, so not a population rate): agreement "
              f"{100 * po:.0f}%, Cohen's kappa {kappa:.2f}. Where both say answered, the same yes / no / mixed label "
              f"on {same} of {len(both)}. Person marked {sum(h.get('confidence') == 'low' for _, _, h in rows)} rows unsure.",
          "", "## Disagreements", ""]
    dis = [(i, k, h) for i, k, h in rows if two(h["label"]) != two(k["reader_label"]) or h["label"] != k["reader_label"]]
    if not dis:
        L.append("None.")
    for i, k, h in dis:
        kind = "none vs answered" if two(h["label"]) != two(k["reader_label"]) else "direction only"
        L.append(f"- sheet item {i + 1} ({k['set']} row {k['source_row']}; {kind}): person **{h['label']}**"
                 f" ({h.get('confidence', '')}; {h.get('evidence_doc') or 'no doc'}) \"{h.get('note', '')}\" | reader "
                 f"**{k['reader_label']}** ({k['reader_confidence']}; {k['reader_evidence_doc'] or 'no doc'}) \"{k['reader_note']}\"")
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
