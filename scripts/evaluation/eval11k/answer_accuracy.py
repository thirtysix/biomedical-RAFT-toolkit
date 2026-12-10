#!/usr/bin/env python3
"""Answer accuracy for yes/no questions (POST-HOC, not in the eval11k pre-registration).

correct_behaviour (pre-registered) checks only answer-vs-abstain and citations; it does not
check whether the answer is right. This scores the stated decision against the gold label
(PubMedQA final_decision, BioASQ yes/no exact answer) on rows whose oracle is present.

Decision extraction (rule-based, quote spans removed first):
  - response opens with yes / no (after markdown, "Answer:", "Based on ...," lead-ins), or
  - the first sentence says "the answer is yes/no", or
  - the response opens with a mixed-evidence phrase -> "maybe".
  Anything else -> not stated (counted wrong in balanced accuracy).

The test split is ~92% "yes", so plain accuracy flatters a yes-biased model. The headline
number is balanced accuracy = mean of recall on gold-yes and recall on gold-no.

Gold labels come from the v3 dataset (08_rewrite_targets.py output), whose test rows are the
eval11k test rows in the same order; the script checks that the questions match.

Usage:
  venv/bin/python scripts/evaluation/eval11k/answer_accuracy.py \
      --pred_dir evaluation_results/eval11k/raw/greedy \
      --gold data/processed/raft_final_v3/test \
      --out evaluation_results/eval11k/answer_accuracy
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from datasets import load_from_disk

QUOTE_SPAN = re.compile(r"##begin_quote##.*?(?:##end_quote##|$)", re.S | re.I)
_LEAD = re.compile(
    r"^(?:[\s*_#>\-]|answer\s*:|short answer\s*:|final answer\s*:|"
    r"based on (?:the )?(?:provided |available )?(?:documents?|research|evidence|findings)[^,.]{0,60},)+",
    re.I)
_OPEN = re.compile(r"^(yes|no)\b", re.I)
_ANSWER_IS = re.compile(r"\bthe answer is\s*\**\s*(yes|no)\b", re.I)
_MIXED = re.compile(r"^(?:the evidence is (?:mixed|inconclusive|unclear)|maybe\b|it is unclear|"
                    r"the (?:findings|results) are (?:mixed|inconclusive))", re.I)
_SENT_END = re.compile(r"(?<=[.!?])\s")


def extract_decision(resp: str) -> str | None:
    text = QUOTE_SPAN.sub(" ", resp or "").strip()
    # Fine-tuned arms often open with a stray <tool_call> tag (eval11k NOTES).
    text = re.sub(r"^(?:\s*</?tool_call>)+\s*", "", text)
    body = _LEAD.sub("", text).lstrip()
    m = _OPEN.match(body)
    if m:
        return m.group(1).lower()
    if _MIXED.match(body):
        return "maybe"
    first = _SENT_END.split(text, maxsplit=1)[0]
    m = _ANSWER_IS.search(first)
    if m:
        return m.group(1).lower()
    return None


def summarise(golds, preds, rng, n_boot=1000):
    golds = np.array(golds)
    preds = np.array([p if p else "" for p in preds])
    correct = golds == preds
    stated = preds != ""
    yes, no = golds == "yes", golds == "no"

    def bal(idx):
        g, c = golds[idx], correct[idx]
        ry = c[g == "yes"].mean() if (g == "yes").any() else np.nan
        rn = c[g == "no"].mean() if (g == "no").any() else np.nan
        return (ry + rn) / 2

    n = len(golds)
    boots = [bal(rng.integers(0, n, n)) for _ in range(n_boot)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {
        "n": int(n), "n_yes": int(yes.sum()), "n_no": int(no.sum()),
        "n_maybe": int((golds == "maybe").sum()),
        "decision_stated": float(stated.mean()),
        "accuracy": float(correct.mean()),
        "accuracy_when_stated": float(correct[stated].mean()) if stated.any() else None,
        "recall_yes": float(correct[yes].mean()),
        "recall_no": float(correct[no].mean()),
        "balanced_accuracy": float(bal(np.arange(n))),
        "balanced_accuracy_ci": [float(lo), float(hi)],
        "said_yes": float((preds == "yes").mean()),
        "said_no": float((preds == "no").mean()),
        "said_maybe": float((preds == "maybe").mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--gold", default="data/processed/raft_final_v3/test")
    ap.add_argument("--orig", default="data/processed/raft_final/test",
                    help="the eval11k test split, to check row order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset", default=None, help="json list of row indices")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    gold_ds = load_from_disk(a.gold)
    orig = load_from_disk(a.orig)
    assert len(gold_ds) == len(orig) and gold_ds["question"] == orig["question"], \
        "gold rows are not the eval11k test rows in order"
    keep = set(json.load(open(a.subset))) if a.subset else None
    rows = [i for i, r in enumerate(gold_ds)
            if r["has_oracle"] and r["final_decision"] in ("yes", "no", "maybe")
            and (keep is None or i in keep)]
    golds = [gold_ds[i]["final_decision"] for i in rows]
    sources = [gold_ds[i]["source"] for i in rows]

    rng = np.random.default_rng(a.seed)
    results, examples = {}, {}
    for f in sorted(Path(a.pred_dir).glob("*.jsonl")):
        arm = f.stem
        preds = {}
        for line in open(f):
            p = json.loads(line)
            preds[p["idx"]] = p["response"]
        dec = [extract_decision(preds.get(i, "")) for i in rows]
        results[arm] = {"all": summarise(golds, dec, rng)}
        for src in sorted(set(sources)):
            idx = [k for k, s in enumerate(sources) if s == src]
            results[arm][src] = summarise([golds[k] for k in idx], [dec[k] for k in idx], rng)
        unstated = [rows[k] for k, d in enumerate(dec) if d is None][:5]
        examples[arm] = [{"idx": i, "response": preds.get(i, "")[:300]} for i in unstated]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"post_hoc": True, "pred_dir": a.pred_dir, "results": results,
               "unstated_examples": examples}, open(out / "answer_accuracy.json", "w"), indent=1)

    arms = list(results)
    lines = ["# Answer accuracy (post-hoc, NOT pre-registered)\n",
             f"Oracle-present yes/no/maybe rows: {results[arms[0]]['all']['n']} "
             f"(gold yes {results[arms[0]]['all']['n_yes']}, no {results[arms[0]]['all']['n_no']}, "
             f"maybe {results[arms[0]]['all']['n_maybe']}). Predictions: `{a.pred_dir}`.\n",
             "Balanced accuracy = mean of recall on gold-yes and gold-no; an unstated decision "
             "counts as wrong. 95% bootstrap CI over questions.\n",
             "| metric | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    keys = ["balanced_accuracy", "recall_yes", "recall_no", "decision_stated", "accuracy",
            "accuracy_when_stated", "said_yes", "said_no", "said_maybe"]
    for k in keys:
        cells = []
        for arm in arms:
            v = results[arm]["all"][k]
            c = f"{100 * v:.1f}" if v is not None else "-"
            if k == "balanced_accuracy":
                lo, hi = results[arm]["all"]["balanced_accuracy_ci"]
                c += f" ({100 * lo:.1f}-{100 * hi:.1f})"
            cells.append(c)
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    for src in sorted(set(sources)):
        lines.append(f"\n**{src} only** (n={results[arms[0]][src]['n']}): balanced accuracy " +
                     ", ".join(f"{arm} {100 * results[arm][src]['balanced_accuracy']:.1f}" for arm in arms))
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
