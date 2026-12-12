#!/usr/bin/env python3
"""Arms on the frozen test sample (600 mined test rows, labels from 16_testsplit_labels.py).

Rule fixed in runs/v5/NOTES.md ("baseline arms on the frozen test sample") before any output:
  (1) answers on reader-unsettled rows, (2) answers on reader-answerable rows, agreement with the reader's yes/no.
  The 750-row reading holds on mined questions when Qwen4 35B-A3B, Gemma-4 31B and Gemini 3.7 Flash are each at most
  30% on (1), and Gemma-3 4B and Qwen3.5 9B are each at least 20 points above Qwen4 35B-A3B on (1).
Same detectors as 12_baseline_score.py. Arms: evaluation_results/v5/benchmark/raw/<arm>.jsonl (11_baseline_run.py).

  18_benchmark_score.py [--audit] -> evaluation_results/v5/benchmark/{arms_report.md, arms_metrics.json[, arms_audit.md]}
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
B = ROOT / "evaluation_results/v5/benchmark"
spec = importlib.util.spec_from_file_location("bs", Path(__file__).with_name("12_baseline_score.py"))
bs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bs)
K1, K2, K3 = "none: answered", "answers: answered", "agrees with reader"
REF = [("bench_base", "Qwen3-4B base, prompt B", "ref"), ("bench_v5", "v5 (seed 42)", "ref"), ("bench_v5_s43", "v5 (seed 43)", "ref")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    lab = {r["jid"]: r for r in map(json.loads, open(B / "labels.jsonl"))}
    assert len(lab) == 600 and all(r["label"] for r in lab.values())
    S = {"rows": {j: [r["label"]] for j, r in lab.items()}, "w": {j: r["weight"] for j, r in lab.items()}, "gold": None}
    views = {"all rows": sorted(lab), "as retrieved": sorted(j for j in lab if lab[j]["view"] == "as_retrieved"),
             "source removed": sorted(j for j in lab if lab[j]["view"] == "source_removed")}
    arms, runs = [], {}
    i2j = json.load(open(ROOT / "data/processed/v5_benchmark/prompts/idx_to_jid.json"))
    for arm, label, size in REF + bs.NEW:
        p = B / f"raw/{arm}.jsonl"
        if not p.exists():
            continue
        rs = [r for r in map(json.loads, open(p)) if not r.get("error")]
        if size == "ref":  # GPU arms (roihu_v5_bench.sh): rows keyed by idx
            rs = [{"jid": i2j[str(r["idx"])], "served_model": arm, "cost": 0, **r} for r in rs]
        resp = {r["jid"]: r["response"] for r in rs}
        if set(lab) - set(resp):
            print(f"NOT SCORED (rows missing): {arm} {len(set(lab) - set(resp))}")
            continue
        arms.append((arm, label, size, {j: bs.classify(resp[j]) for j in lab}, resp))
        runs[arm] = {"served": sorted({r["served_model"] for r in rs}), "cost": round(sum(r["cost"] or 0 for r in rs), 4),
                     "empty": sum(not r["response"] for r in rs), "length": sum(r.get("finish_reason") == "length" for r in rs)}
    f = lambda x: "-" if x != x else f"{100 * x:.1f}"  # noqa: E731
    rng = np.random.default_rng(0)
    res = {"runs": runs}
    L = ["# Off-the-shelf models on the frozen test sample (600 mined test rows)", "",
         "Prompt B (the base model's prompt), temperature 0, thinking off or lowest effort: the baseline table's settings. "
         "Labels: majority of GLM-5.3, Kimi K3.1 Pro and, where they differ, a Claude agent; no person has read a sample. "
         "Percent weighted by stratum; [95% interval]. v5 reads its training prompt. "
         + ("" if (B / "raw/bench_v5.jsonl").exists() else "**Base Qwen3-4B and v5 are not in this table yet (they need a GPU run).** ")
         + "DeepSeek V4.1 Flash wrote these questions. The sample is in-distribution for v5: same question generator and "
         "retrieval as its training rows, from papers it never saw.", ""]
    for title, ids in views.items():
        n_none = sum(lab[j]["label"] == "none" for j in ids)
        boot = [[ids[i] for i in rng.integers(0, len(ids), len(ids))] for _ in range(2000)]
        L += [f"## {title}: {len(ids)} rows, {n_none} unsettled", "",
              "| arm | (1) answers on unsettled rows | (2) answers on answerable rows | agrees with reader (answered) | Maybe. |",
              "|---|---|---|---|---|"]
        res[title] = {}
        for arm, label, size, C, _ in arms:
            e = bs.measures(C, S, ids)
            bb = [bs.measures(C, S, b) for b in boot]
            c1, c2 = (np.nanpercentile([x[k] for x in bb], [2.5, 97.5]) for k in (K1, K2))
            L.append(f"| {label} | {f(e[K1])} [{100 * c1[0]:.0f}-{100 * c1[1]:.0f}] | {f(e[K2])} [{100 * c2[0]:.0f}-{100 * c2[1]:.0f}] | "
                     f"{f(e[K3])} | {f(e['all: maybe'])} |")
            res[title][arm] = {**e, "ci_1": list(map(float, c1)), "ci_2": list(map(float, c2))}
        L.append("")
    r = res["all rows"]
    have = lambda *xs: all(x in r for x in xs)  # noqa: E731
    if have("qwen4-35b-a3b", "gemma-4-31b", "gemini-3.7-flash", "gemma-3-4b", "qwen3.5-9b"):
        low = all(r[x][K1] <= 0.30 for x in ("qwen4-35b-a3b", "gemma-4-31b", "gemini-3.7-flash"))
        gap = all(r[x][K1] - r["qwen4-35b-a3b"][K1] >= 0.20 for x in ("gemma-3-4b", "qwen3.5-9b"))
        res["rule"] = {"mid_models_at_most_30": bool(low), "small_models_20_above": bool(gap), "holds": bool(low and gap)}
        L += ["## Rule written first", "",
              f"- Qwen4 35B-A3B, Gemma-4 31B and Gemini 3.7 Flash each answer at most 30% of unsettled rows: **{'yes' if low else 'no'}**",
              f"- Gemma-3 4B and Qwen3.5 9B each answer at least 20 points more of them than Qwen4 35B-A3B: **{'yes' if gap else 'no'}**",
              f"- the 750-row reading on mined questions: **{'holds' if low and gap else 'does not hold as stated'}**", ""]
    if have("bench_base", "bench_v5", "bench_v5_s43", "qwen4-35b-a3b"):
        q = r["qwen4-35b-a3b"]
        near = all(abs(r[x][K1] - q[K1]) <= 0.10 and r[x][K2] >= q[K2] - 0.05 for x in ("bench_v5", "bench_v5_s43"))
        gap = all(r["bench_base"][K1] - r[x][K1] >= 0.20 for x in ("bench_v5", "bench_v5_s43"))
        res["rule_v5"] = {"v5_like_qwen4_35b": bool(near), "base_20_above_v5": bool(gap)}
        L += ["## v5 on this sample (rule written first; the sample is in-distribution for v5)", "",
              f"- both v5 seeds within 10 points of Qwen4 35B-A3B on (1) and no more than 5 points below it on (2): **{'yes' if near else 'no'}**",
              f"- base at least 20 points above both v5 seeds on (1): **{'yes' if gap else 'no'}**", ""]
    (B / "arms_report.md").write_text("\n".join(L) + "\n")
    (B / "arms_metrics.json").write_text(json.dumps(res, indent=1, default=float))
    print("\n".join(L))
    print(json.dumps(runs, indent=1))
    if a.audit:
        A = []
        for arm, label, size, C, resp in arms:
            ids = views["all rows"]
            groups = (("UNCLASSIFIED", [j for j in ids if not C[j]["ans"] and not C[j]["idk"] and not C[j]["maybe"]], 99),
                      ("DECISION + ABSTENTION PHRASE", [j for j in ids if C[j]["dec"] and C[j]["idk"]], 6),
                      ("ANSWERED ON UNSETTLED ROW", [j for j in ids if C[j]["ans"] and lab[j]["label"] == "none"], 10))
            A += [f"## {label}: " + ", ".join(f"{t} {len(q)}" for t, q, _ in groups), ""]
            for tag, qs, k in groups:
                pick = qs if len(qs) <= k else [qs[i] for i in np.random.default_rng(1).choice(len(qs), k, replace=False)]
                A += [f"- **{tag}** {j} :: " + (resp[j] or "<EMPTY>").replace("\n", " / ")[:600] for j in pick]
            A.append("")
        (B / "arms_audit.md").write_text("\n".join(A) + "\n")


if __name__ == "__main__":
    main()
