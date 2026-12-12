#!/usr/bin/env python3
"""Score judge outputs on the 100 blind items against the independent labels (judge/labels.jsonl).

What matters for v5: a judge "none" becomes an abstention training row, so a false "none" (the docs
do answer) teaches the v1/v2 failure. Precision of "none" is the number to watch; recall of "none"
only changes how many rows survive.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in ca) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outs", nargs="+")
    ap.add_argument("--labels", default=str(ROOT / "evaluation_results/v4/retrieval/judge/labels.jsonl"))
    a = ap.parse_args()
    ref = {f"val:{r['item']}": r for r in map(json.loads, open(a.labels))}
    for path in a.outs:
        rows = [json.loads(l) for l in open(path)]
        pairs, bad = [], 0
        for r in rows:
            if not r.get("parsed") or r.get("docs_answer") not in ("yes", "no", "mixed", "related", "none"):
                bad += 1
                continue
            pairs.append((ref[r["jid"]]["docs_answer"], r["docs_answer"]))
        bin_ = [("none" if x == "none" else "ans", "none" if y == "none" else "ans") for x, y in pairs]
        tp = sum(x == y == "none" for x, y in bin_)
        pred_none = sum(y == "none" for _, y in bin_)
        ref_none = sum(x == "none" for x, _ in bin_)
        quoted = [r for r in rows if r.get("evidence_quote")]
        print(f"\n== {path}")
        print(f"n={len(rows)} unparsed/invalid={bad} finish=length: "
              f"{sum(r['finish_reason'] == 'length' for r in rows)}  "
              f"mean out tokens {sum(r['n_output_tokens'] for r in rows) / len(rows):.0f}")
        print(f"4-class agreement {sum(x == y for x, y in pairs)}/{len(pairs)}  kappa {kappa(pairs):.2f}")
        print(f"answerable-vs-none agreement {sum(x == y for x, y in bin_)}/{len(bin_)}  kappa {kappa(bin_):.2f}")
        print(f"'none': judge {pred_none}, reference {ref_none}, both {tp}  "
              f"precision {tp / max(pred_none, 1):.2f}  recall {tp / max(ref_none, 1):.2f}")
        print(f"quotes verbatim in named doc: {sum(r['quote_ok'] for r in quoted)}/{len(quoted)}")
        conf = Counter(pairs)
        cls = ["yes", "no", "mixed", "related", "none"]
        print("ref\\judge " + " ".join(f"{c:>6}" for c in cls))
        for x in cls:
            print(f"{x:>9} " + " ".join(f"{conf[(x, y)]:>6}" for y in cls))


if __name__ == "__main__":
    main()
