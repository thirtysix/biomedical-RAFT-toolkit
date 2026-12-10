#!/usr/bin/env python3
"""Rewrite the assistant targets of an existing RAFT dataset with the v3 targets
(scripts/data_prep/raft_targets.py), keeping every row's documents, oracle ids and split.

Keeping the rows fixed matters: the eval11k test split (data/processed/raft_final/test)
is the held-out set the retrain will be compared on, so a retrain must not re-split.

Each row is joined back to its raw source by question text (and, when the oracle is
present, by oracle document text == " ".join(contexts)) to recover final_decision and
the PubMedQA section labels, which the v1/v2 pipeline dropped.

Adds columns: final_decision ("yes"/"no"/"maybe", "" if none), question_type,
target_version. Writes a sample of targets to <output>/samples.md for reading.

Usage:
  venv/bin/python scripts/data_prep/08_rewrite_targets.py \
      --input data/processed/raft_final --output data/processed/raft_final_v3
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from datasets import DatasetDict, load_from_disk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from raft_targets import (  # noqa: E402
    TARGET_VERSION,
    best_ideal_answer,
    bioasq_oracle_target,
    check_target,
    no_oracle_target,
    pubmedqa_oracle_target,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "evaluation" / "eval11k"))
from metrics import is_idk  # noqa: E402  (the scored IDK detector)


def load_pubmedqa(raw_dir: Path):
    index = defaultdict(list)
    for sub in ("pqa_labeled", "pqa_artificial"):
        ds = load_from_disk(str(raw_dir / sub))
        for split in ds.values():
            for ex in split:
                ctx = ex["context"]
                index[ex["question"]].append({
                    "contexts": list(ctx["contexts"]),
                    "labels": list(ctx.get("labels") or []),
                    "long_answer": ex["long_answer"],
                    "final_decision": ex["final_decision"],
                    "subset": sub,
                })
    return index


def load_bioasq(path: Path, raw_json: Path):
    """Processed BioASQ rows (contexts, type, exact answer), with every ideal answer from the
    raw training file: 03 kept only the first, which is sometimes snippets glued together."""
    ideals = defaultdict(list)
    for q in json.load(open(raw_json))["questions"]:
        ia = q.get("ideal_answer") or []
        ideals[q["body"]].extend([ia] if isinstance(ia, str) else ia)
    index = defaultdict(list)
    for ex in json.load(open(path)):
        ex = dict(ex)
        ex["ideal_answers"] = ideals.get(ex["question"]) or [ex["long_answer"]]
        index[ex["question"]].append(ex)
    return index


def match(cands, oracle_text, key_fn):
    if oracle_text is not None:
        hits = [c for c in cands if key_fn(c) == oracle_text]
        return hits[0] if hits else None
    if not cands:
        return None
    decisions = {c.get("final_decision", c.get("answer", "")) for c in cands}
    return cands[0] if len(decisions) == 1 else None


def rewrite_row(row, pqa, bioasq, with_conclusion, stats):
    docs = row["documents"]
    oracle_ids = row["oracle_ids"]
    oracle_text = None
    if row["has_oracle"]:
        oracle_text = next(d["text"] for d in docs if d["id"] == oracle_ids[0])
    distractor_ids = [d["id"] for d in docs if not d["is_oracle"]]
    src = row["source"]
    decision, qtype = "", ""

    if src == "pubmedqa":
        rec = match(pqa.get(row["question"], []), oracle_text, lambda c: " ".join(c["contexts"]))
        if rec:
            decision, qtype = rec["final_decision"], "yesno"
        if row["has_oracle"]:
            if rec is None:
                stats["unmatched"] += 1
                return None
            answer = pubmedqa_oracle_target(row["question"], rec["final_decision"],
                                            rec["long_answer"], rec["contexts"], rec["labels"],
                                            oracle_ids[0], with_conclusion=with_conclusion)
        else:
            answer = no_oracle_target(distractor_ids)
    elif src == "bioasq":
        rec = match(bioasq.get(row["question"], []), oracle_text, lambda c: " ".join(c["contexts"]))
        if rec:
            qtype = rec["type"]
            if qtype == "yesno" and rec["answer"].lower() in ("yes", "no"):
                decision = rec["answer"].lower()
        if row["has_oracle"]:
            if rec is None:
                stats["unmatched"] += 1
                return None
            answer = bioasq_oracle_target(row["question"], rec["type"], rec["answer"],
                                          best_ideal_answer(rec["ideal_answers"]),
                                          rec["contexts"], oracle_ids[0])
        else:
            answer = no_oracle_target(distractor_ids)
    else:
        stats[f"skipped_source_{src}"] += 1
        return None

    problems = check_target(answer, row["has_oracle"], oracle_text,
                            decision if src == "pubmedqa" else None)
    idk = is_idk(answer)
    if row["has_oracle"] and idk:
        problems.append("oracle target reads as IDK")
    if not row["has_oracle"] and not idk:
        problems.append("no-oracle target not detected as IDK")
    for p in problems:
        stats[f"problem: {p}"] += 1
    if problems:
        return None

    messages = [dict(m) for m in row["messages"]]
    assert messages[-1]["role"] == "assistant"
    messages[-1]["content"] = answer
    out = dict(row)
    out.update(answer=answer, messages=messages, final_decision=decision,
               question_type=qtype, target_version=TARGET_VERSION)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--pubmedqa_raw", default=str(ROOT / "data/raw/pubmedqa"))
    ap.add_argument("--bioasq_raw", default=str(ROOT / "data/raw/bioasq/bioasq_processed.json"))
    ap.add_argument("--bioasq_json", default=str(ROOT / "data/raw/bioasq/BioASQ-training14b/trainining14b.json"))
    ap.add_argument("--with_conclusion", action="store_true",
                    help="append the first sentence of PubMedQA's conclusion after the decision "
                         "(off by default: the conclusion is not in the documents)")
    ap.add_argument("--max_rows", type=int, default=None, help="per split, for a quick look")
    ap.add_argument("--n_samples", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("Loading raw sources...")
    pqa = load_pubmedqa(Path(args.pubmedqa_raw))
    bioasq = load_bioasq(Path(args.bioasq_raw), Path(args.bioasq_json))
    ds = load_from_disk(args.input)

    out_splits, report = {}, {}
    for split, data in ds.items():
        if args.max_rows:
            data = data.select(range(min(args.max_rows, len(data))))
        stats = Counter()
        rows = []
        for row in data:
            new = rewrite_row(row, pqa, bioasq, args.with_conclusion, stats)
            if new is not None:
                rows.append(new)
                stats[f"kept {new['source']} {'oracle' if new['has_oracle'] else 'no_oracle'}"] += 1
                if new["has_oracle"] and new["final_decision"]:
                    stats[f"decision {new['source']} {new['final_decision']}"] += 1
        stats["in"] = len(data)
        stats["out"] = len(rows)
        report[split] = dict(sorted(stats.items()))
        print(f"\n{split}: {len(rows)}/{len(data)} kept")
        for k, v in sorted(stats.items()):
            print(f"  {k}: {v}")
        out_splits[split] = data.from_list(rows)

    out = Path(args.output)
    DatasetDict(out_splits).save_to_disk(str(out))
    (out / "rewrite_report.json").write_text(json.dumps(
        {"input": args.input, "target_version": TARGET_VERSION,
         "with_conclusion": args.with_conclusion, "splits": report}, indent=2))

    rng = random.Random(args.seed)
    train = out_splits.get("train") or next(iter(out_splits.values()))
    idx = rng.sample(range(len(train)), min(args.n_samples, len(train)))
    lines = [f"# v3 target samples from {args.input} (seed {args.seed})\n"]
    for i in idx:
        r = train[i]
        lines.append(f"## {i} | {r['source']} | oracle={r['has_oracle']} | "
                     f"decision={r['final_decision'] or '-'}\n")
        lines.append(f"**Q:** {r['question']}\n")
        if r["has_oracle"] and r["source"] == "pubmedqa":
            lines.append(f"**Conclusion (not in docs):** {r['original_answer']}\n")
        lines.append("**Target:**\n```\n" + r["answer"] + "\n```\n")
    (out / "samples.md").write_text("\n".join(lines))
    print(f"\nSaved to {out} (samples.md, rewrite_report.json)")


if __name__ == "__main__":
    main()
