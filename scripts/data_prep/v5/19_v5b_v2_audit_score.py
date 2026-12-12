#!/usr/bin/env python3
"""v5b V2: score the blind readers on the extra-judge classes (18_v5b_v2_audit_sample.py).

Written before any reader label exists; applies the rule in runs/v5/NOTES.md ("V2 rule") as written:
  Control, per reader: at least 90% of the clean yes / no targets answered in the target's direction (36 of 40 when
      pooled) and at most 10% of the none+none abstain targets called answered (2 of 20 pooled).
  ALL-yes, ALL-no: enters v5b as answered rows if the reader calls >= 80% answered and >= 90% of those in the
      intended direction.
  ZERO: enters as abstain rows if <= 10% answered; otherwise stays out.
  rest: reported, never used.
  Reader effect: on the 80 shared rows, if the two readers' answered rates differ by more than 15 points, answered
      cells are read from the stricter reader (lower answered rate in that cell) and ZERO from the more lenient one
      (higher answered rate); otherwise each cell is read on both readers' labels pooled (a shared row counts once
      per reader).
"Answered" = label yes, no or mixed. Intervals are Wilson 95%.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CELLS = ("ALL-yes", "ALL-no", "ZERO", "rest")


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, 100 * (c - h)), min(100.0, 100 * (c + h))


def rate(k, n):
    lo, hi = wilson(k, n)
    return f"{k} / {n} | {100 * k / n:.0f} | {lo:.0f}-{hi:.0f}" if n else "0 / 0 | |"


def answered(x):
    return x["label"] != "none"


def verdict(cell, rows):
    n = len(rows)
    ans = [(m, x) for m, x in rows if answered(x)]
    if cell.startswith("ALL"):
        right = sum(x["label"] == m["intended"] for m, x in ans)
        return "enters as answered rows" if n and len(ans) >= 0.8 * n and right >= 0.9 * len(ans) else "stays out"
    if cell == "ZERO":
        return "enters as abstain rows" if n and len(ans) <= 0.1 * n else "stays out"
    return "not used"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "evaluation_results/v5b/v2_audit"))
    ap.add_argument("--labels", nargs=2, required=True, help="labels.jsonl of reader 1 and of reader 2")
    a = ap.parse_args()
    D = Path(a.dir)
    key = json.load(open(D / "key.json"))["items"]
    by_reader, missing = {1: [], 2: []}, 0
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
                    by_reader[k].append((meta, lab[int(i)]))
                else:
                    missing += 1
    rows = by_reader[1] + by_reader[2]
    L = [f"# v5b V2: blind readers on the extra-judge classes of mined judge-split rows ({len(rows)} labels, {missing} missing)", "",
         "Classes by two extra judges (Gemma-4-31B, GLM-5.3-Flash): ALL = both give the miner's intended answer; ZERO =",
         "neither answers; rest = anything else. \"Answered\" = the reader's label is yes, no or mixed.", ""]

    # control
    L += ["## Control: v5 training rows", "", "| reader | clean yes/no targets, answered in the target's direction | % | 95% | none+none abstain targets called answered | % | 95% | |",
          "|---|---|---|---|---|---|---|---|"]
    ctrl_ok = True
    for k in (1, 2, "pooled"):
        R = rows if k == "pooled" else by_reader[k]
        c = [(m, x) for m, x in R if m["cell"] in ("C-yes", "C-no")]
        ab = [(m, x) for m, x in R if m["cell"] == "C-abstain"]
        good = sum(x["label"] == m["intended"] for m, x in c)
        bad = sum(answered(x) for _, x in ab)
        ok = bool(c) and good >= 0.9 * len(c) and bad <= 0.1 * len(ab)
        if k != "pooled":
            ctrl_ok &= ok
        L.append(f"| {k} | {rate(good, len(c))} | {rate(bad, len(ab))} | {'pass' if ok else 'FAIL'} |")
    L += ["", f"**Control: {'PASS' if ctrl_ok else 'FAIL: read the cells relative to the control rates'}.**", ""]

    # reader effect on shared rows
    sh = {k: {m["rid"]: x for m, x in by_reader[k] if m["shared"]} for k in (1, 2)}
    common = sorted(set(sh[1]) & set(sh[2]))
    r1 = sum(answered(sh[1][r]) for r in common)
    r2 = sum(answered(sh[2][r]) for r in common)
    same = sum(sh[1][r]["label"] == sh[2][r]["label"] for r in common)
    same_ans = sum(answered(sh[1][r]) == answered(sh[2][r]) for r in common)
    gap = 100 * abs(r1 - r2) / max(len(common), 1)
    strict = gap > 15
    L += ["## Reader effect on the shared rows", "",
          f"{len(common)} shared rows: reader 1 calls {r1} answered, reader 2 {r2} (difference {gap:.0f} points); same label "
          f"on {same}, same answered / not answered on {same_ans}.",
          f"Rule: {'difference above 15 points, so each cell is read from the stricter reader' if strict else 'difference within 15 points, so cells are read on both readers pooled'}.", ""]
    cellmeta = {m["rid"]: m["cell"] for m, _ in rows if m["shared"]}
    L += ["| cell (shared rows) | n | reader 1 answered | reader 2 answered | both | neither |", "|---|---|---|---|---|---|"]
    for cell in CELLS:
        rr = [r for r in common if cellmeta[r] == cell]
        a1 = {r for r in rr if answered(sh[1][r])}
        a2 = {r for r in rr if answered(sh[2][r])}
        L.append(f"| {cell} | {len(rr)} | {len(a1)} | {len(a2)} | {len(a1 & a2)} | {len(rr) - len(a1 | a2)} |")
    L.append("")

    # cells
    L += ["## Cells", "", "| cell | read on | reader says answered | % | 95% | in the intended direction | % | of answered, low confidence | verdict |",
          "|---|---|---|---|---|---|---|---|---|"]
    final = {}
    for cell in CELLS:
        per = {}
        for k in (1, 2, "pooled"):
            R = rows if k == "pooled" else by_reader[k]
            per[k] = [(m, x) for m, x in R if m["cell"] == cell]
        if strict:
            ar = {k: sum(answered(x) for _, x in per[k]) / max(len(per[k]), 1) for k in (1, 2)}
            pick = (max if cell == "ZERO" else min)((1, 2), key=lambda k: ar[k])
        else:
            pick = "pooled"
        for k in (1, 2, "pooled"):
            c = per[k]
            ans = [(m, x) for m, x in c if answered(x)]
            right = sum(x["label"] == m["intended"] for m, x in ans)
            low = sum(x.get("confidence") == "low" for _, x in ans)
            v = verdict(cell, c)
            if k == pick:
                final[cell] = v
            L.append(f"| {cell} | {'**' if k == pick else ''}reader {k}{'**' if k == pick else ''} | {rate(len(ans), len(c))} | "
                     f"{right} / {len(ans)} | {100 * right / max(len(ans), 1):.0f} | {low} | {v if k == pick else '(' + v + ')'} |")
    L += ["", "Verdicts by the rule: " + "; ".join(f"{c}: {v}" for c, v in final.items()) + ".", ""]
    by_view = defaultdict(lambda: [0, 0])
    for m, x in rows:
        if m["cell"] in CELLS:
            by_view[(m["cell"], m["view"])][0] += answered(x)
            by_view[(m["cell"], m["view"])][1] += 1
    L += ["By view (pooled): " + "; ".join(f"{c} {v} {k} / {n}" for (c, v), (k, n) in sorted(by_view.items())) + ".",
          f"Low-confidence labels: {sum(x.get('confidence') == 'low' for _, x in rows)} of {len(rows)}."]
    (D / "report.md").write_text("\n".join(L) + "\n")
    (D / "verdicts.json").write_text(json.dumps({"control_pass": ctrl_ok, "strict": strict, "shared_gap": gap, "verdicts": final}, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
