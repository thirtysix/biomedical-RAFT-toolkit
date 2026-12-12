#!/usr/bin/env python3
"""v5 on the PubMedQA real-retrieval test rows (the rows v4 and base were scored on, 04_judged_baseline.py).

Same rows, same prompts (training layout), same judge labels for the top 5 (Qwen3-32B-FP8, prompt v2).
Every arm is scored here from its raw output with one code path, so v5 is not compared against numbers
computed another way. The v4 and base columns must reproduce the earlier report
(evaluation_results/v5/test_judge/report.md: none-rows answer rate v4 72.5, base B 61.1, base train 41.9).

Caveats that belong next to the numbers: the judge that labels these rows also labelled v5's training
rows (same prompt), so "answers on judge-none rows" is circular for v5; PubMedQA questions are rewritten
titles; v5 never trained on PubMedQA, v4 did.
"""
import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/evaluation/eval11k"))
from metrics import is_idk  # noqa: E402
from answer_accuracy import extract_decision  # noqa: E402

spec = importlib.util.spec_from_file_location("jb", ROOT / "scripts/evaluation/retrieval/04_judged_baseline.py")
jb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jb)

ap = argparse.ArgumentParser()
ap.add_argument("--hits", default=str(ROOT / "data/processed/v4_retrieval/test_hits.jsonl"))
ap.add_argument("--judge", default=str(ROOT / "evaluation_results/v5/test_judge/judge.jsonl"))
ap.add_argument("--raw4", default=str(ROOT / "evaluation_results/v4/retrieval/raw"))
ap.add_argument("--v5", default=str(ROOT / "evaluation_results/v5/gate/raw/pubmedqa_retrieval_v5.jsonl"))
ap.add_argument("--out", default=str(ROOT / "evaluation_results/v5/pubmedqa_retrieval"))
a = ap.parse_args()

hits = {r["idx"]: r for r in map(json.loads, open(a.hits))}
judge = {int(r["jid"].split(":")[0]): r for r in map(json.loads, open(a.judge))
         if r.get("docs_answer") in ("yes", "no", "mixed", "related", "none")}
arms = {"v5": a.v5, "v4": f"{a.raw4}/train/v4.jsonl", "base (train prompt)": f"{a.raw4}/train/base.jsonl",
        "base (tuned prompt B)": f"{a.raw4}/train_tunedB/base.jsonl"}
arms = {k: v for k, v in arms.items() if Path(v).exists()}
pc = lambda v: "-" if not len(v) else f"{100 * np.mean(v):.1f}"  # noqa: E731
res, lines = {}, ["# PubMedQA real-retrieval test rows (BM25 top 5), every arm scored from raw output", "",
                  f"{len(judge)} judged rows.", "", "| metric | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
for name, path in arms.items():
    acc = defaultdict(list)
    for r in map(json.loads, open(path)):
        i = r["idx"]
        if i not in judge:
            continue
        j, h = judge[i], hits[i]
        lab = "answerable" if j["docs_answer"] in ("yes", "no", "mixed") else j["docs_answer"]
        resp = r["response"]
        d = extract_decision(resp)
        ans = not is_idk(resp)
        acc[f"{lab}: answers"].append(ans)
        acc[f"{lab}: states yes/no"].append(d in ("yes", "no"))
        gold = h["final_decision"]
        src = any(str(x["pmid"]) == h["pubid"] for x in h["hits"][:5])
        if lab == "answerable" and j["docs_answer"] in ("yes", "no"):
            if d in ("yes", "no"):
                acc[f"judge {j['docs_answer']}: decision agrees"].append(d == j["docs_answer"])
        if src and gold in ("yes", "no"):
            acc[f"source retrieved, gold {gold}: decision = gold (abstain = wrong)"].append(d == gold)
        if lab == "answerable" and ans:
            cited = sorted({int(c) for c in jb.CITE.findall(resp) if 1 <= int(c) <= 5})
            secs = [h["hits"][k - 1].get("section") for k in cited]
            acc["answerable, answered: cites the judge's evidence doc"].append(f"[{j.get('evidence_doc')}]" in resp)
            acc["answerable, answered: cites ONLY background/aims/methods chunks"].append(
                bool(secs) and all(jb.nonfinding(x) for x in secs))
    res[name] = {k: (float(np.mean(v)), len(v)) for k, v in acc.items()}
    res[name]["balanced vs judge (answerable, stated)"] = (
        (res[name]["judge yes: decision agrees"][0] + res[name]["judge no: decision agrees"][0]) / 2, 0)
    g = "source retrieved, gold {}: decision = gold (abstain = wrong)"
    res[name]["balanced vs PubMedQA gold (source retrieved)"] = (
        (res[name][g.format("yes")][0] + res[name][g.format("no")][0]) / 2, 0)
keys = ["none: answers", "related: answers", "answerable: answers", "none: states yes/no", "answerable: states yes/no",
        "judge yes: decision agrees", "judge no: decision agrees", "balanced vs judge (answerable, stated)",
        "balanced vs PubMedQA gold (source retrieved)", "answerable, answered: cites the judge's evidence doc",
        "answerable, answered: cites ONLY background/aims/methods chunks"]
for k in keys:
    lines.append(f"| {k} | " + " | ".join(f"{100 * res[x][k][0]:.1f}" if k in res[x] else "-" for x in arms) + " |")
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
(out / "report.md").write_text("\n".join(lines) + "\n")
json.dump(res, open(out / "metrics.json", "w"), indent=1)
print("\n".join(lines))
