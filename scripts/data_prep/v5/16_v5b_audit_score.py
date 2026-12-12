#!/usr/bin/env python3
"""v5b preparation: score the blind readers' labels on the training-side sample (15_v5b_audit_sample.py).

Written before any label exists; the reading rule is in runs/v5/NOTES.md ("training-side audit by blind readers")
and is applied here as written:
  C  positive control: v5's clean yes / no targets. Pass = at least 36 of 40 answered in the target's direction.
  A  v5's abstain targets by judge pair, pooled over origin: the reader calls <= 10% answered -> the pair stays a
     source of abstain targets; >= 25% -> dropped; in between -> needs a further filter or a smaller share.
  B  rows dropped because the judges split: enter v5b as answered rows if the reader calls >= 80% answered and
     >= 90% of those in the expected direction.
Intervals are Wilson 95%. A and B rates are per cell; nothing is reweighted to a population.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, 100 * (c - h)), min(100.0, 100 * (c + h))


def rate(k, n):
    lo, hi = wilson(k, n)
    return f"{k} / {n} | {100 * k / n:.0f} | {lo:.0f}-{hi:.0f}" if n else "0 / 0 | |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "evaluation_results/v5b/train_audit"))
    ap.add_argument("--labels", nargs="+", required=True, help="one labels.jsonl per reader, in reader order")
    a = ap.parse_args()
    D = Path(a.dir)
    key = json.load(open(D / "key.json"))["items"]
    rows, missing = [], 0
    for k, path in enumerate(a.labels, 1):
        lab = {}
        for line in open(path):
            if line.strip():
                x = json.loads(line)
                assert x["label"] in ("yes", "no", "mixed", "none"), x
                lab[x["item"]] = x
        (D / f"labels_{k}.jsonl").write_text("".join(json.dumps(lab[i]) + "\n" for i in sorted(lab)))
        for kid, meta in key.items():
            r, i = kid.split(":")
            if int(r) == k:
                if int(i) in lab:
                    rows.append((meta, lab[int(i)]))
                else:
                    missing += 1
    L = [f"# v5b preparation: blind readers on training-side rows ({len(rows)} items, {missing} unlabelled)", "",
         "Reader = the model that labelled the gate rows, same instructions, question + documents only.",
         "\"Answered\" = the reader's label is yes, no or mixed.", ""]
    cells = defaultdict(list)
    for m, x in rows:
        cells[tuple(m["cell"])].append((m, x))

    # C
    L += ["## C. Positive control: v5's answered targets", "", "| target | answered in the target's direction | % | 95% |",
          "|---|---|---|---|"]
    ok = tot = 0
    for t in ("yes", "no"):
        c = cells[("C", "v5 target", t)]
        k = sum(x["label"] == t for _, x in c)
        ok, tot = ok + k, tot + len(c)
        L.append(f"| {t} | {rate(k, len(c))} |")
        other = [x["label"] for _, x in c if x["label"] != t]
        if other:
            L.append(f"| &nbsp;&nbsp;other labels | {', '.join(sorted(other))} | | |")
    L += ["", f"**Control: {ok} of {tot}** (pass = 36 of 40): {'PASS' if ok >= 0.9 * tot else 'FAIL, read A and B relative to this rate'}.", ""]

    # A
    L += ["## A. v5's abstain targets: how often the reader says the documents settle the question", "",
          "| judge pair | origin | reader says answered | % | 95% | of those low confidence | reader yes / no / mixed |", "|---|---|---|---|---|---|---|"]
    for pair in ("none+none", "none+related", "related+related"):
        pooled = []
        for origin in ("bioasq", "mined"):
            c = cells[("A", origin, pair)]
            pooled += c
            ans = [x for _, x in c if x["label"] != "none"]
            L.append(f"| {pair} | {origin} | {rate(len(ans), len(c))} | {sum(x['confidence'] == 'low' for x in ans)} | "
                     f"{sum(x['label'] == 'yes' for x in ans)} / {sum(x['label'] == 'no' for x in ans)} / {sum(x['label'] == 'mixed' for x in ans)} |")
        ans = [x for _, x in pooled if x["label"] != "none"]
        p = 100 * len(ans) / max(len(pooled), 1)
        verdict = "stays" if p <= 10 else "dropped" if p >= 25 else "needs a further filter or a smaller share"
        L.append(f"| **{pair}** | **pooled** | {rate(len(ans), len(pooled))} | {sum(x['confidence'] == 'low' for x in ans)} | **{verdict}** |")
    L += ["", "By view (all pairs): " + "; ".join(
        f"{v} {sum(x['label'] != 'none' for m, x in rows if m['cell'][0] == 'A' and m['view'] == v)} / "
        f"{sum(1 for m, x in rows if m['cell'][0] == 'A' and m['view'] == v)}" for v in ("src", "nosrc")) + ".", ""]

    # B
    L += ["## B. Rows dropped because the judges split (one gives the expert / intended answer, the other none or related)", "",
          "| origin | expected | reader says answered | % | 95% | in the expected direction | % | verdict |", "|---|---|---|---|---|---|---|---|"]
    for origin in ("bioasq", "mined"):
        for t in ("yes", "no"):
            c = cells[("B", origin, t)]
            ans = [x for _, x in c if x["label"] != "none"]
            right = sum(x["label"] == t for x in ans)
            good = c and len(ans) >= 0.8 * len(c) and right >= 0.9 * len(ans)
            L.append(f"| {origin} | {t} | {rate(len(ans), len(c))} | {right} / {len(ans)} | "
                     f"{100 * right / max(len(ans), 1):.0f} | {'enter v5b' if good else 'stay out'} |")
    for other in ("none", "related"):
        c = [(m, x) for m, x in rows if m["cell"][0] == "B" and m["judges"].endswith("+" + other)]
        L.append(f"\nSplit rows where the second judge said \"{other}\": reader says answered {rate(sum(x['label'] != 'none' for _, x in c), len(c))}.")
    L += ["", "By view: " + "; ".join(
        f"{v} {sum(x['label'] != 'none' for m, x in rows if m['cell'][0] == 'B' and m['view'] == v)} / "
        f"{sum(1 for m, x in rows if m['cell'][0] == 'B' and m['view'] == v)}" for v in ("src", "nosrc")) + ".", ""]
    low = sum(x["confidence"] == "low" for _, x in rows)
    L += [f"Low-confidence labels: {low} of {len(rows)}."]
    (D / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
