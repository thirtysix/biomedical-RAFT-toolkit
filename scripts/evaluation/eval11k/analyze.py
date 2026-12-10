"""Score eval11k predictions and write metrics with bootstrap CIs and paired tests.

Frozen with PREREGISTRATION.md. Usage:
  python scripts/evaluation/eval11k/analyze.py --pred_dir evaluation_results/eval11k/raw/greedy \
      --out evaluation_results/eval11k/greedy [--subset evaluation_results/eval11k_inputs/subset1k_idx.json]
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from rouge_score import rouge_scorer
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).parent))
from metrics import score_response  # noqa: E402

ARMS = ["base", "v1", "v2", "v2end"]
PRIMARY_PAIRS = [("v2", "base"), ("v2", "v1"), ("v1", "base")]
B = 10_000

# name: (kind, numerator field, denominator field or None, stratum)
# kind "mean": mean of a per-question value; "ratio": sum(num)/sum(den) over questions.
METRICS = {
    "correct_behaviour":     ("mean", "correct_behaviour", None, "all"),
    "correct_behaviour_oracle": ("mean", "correct_behaviour", None, "oracle"),
    "correct_behaviour_no_oracle": ("mean", "correct_behaviour", None, "no_oracle"),
    "false_idk_rate":        ("mean", "idk", None, "oracle"),
    "idk_recall":            ("mean", "idk", None, "no_oracle"),
    "idk_precision_true":    ("ratio", "idk_and_no_oracle", "idk", "all"),
    "citation_presence":     ("mean", "has_citation", None, "oracle"),
    "citation_presence_all": ("mean", "has_citation", None, "all"),
    "citation_validity":     ("ratio", "n_cites_valid", "n_cites", "all"),
    "oracle_identification": ("mean", "cites_oracle", None, "oracle"),
    "distractor_citation":   ("mean", "cites_distractor", None, "oracle"),
    "quote_presence":        ("mean", "has_quote", None, "oracle"),
    "quote_accuracy":        ("ratio", "n_quotes_exact", "n_quotes", "all"),
    "quote_accuracy_fuzzy":  ("ratio", "n_quotes_fuzzy", "n_quotes", "all"),
    "quote_from_oracle":     ("mean", "quote_from_oracle", None, "oracle"),
    "quote_then_idk":        ("mean", "quote_then_idk", None, "oracle"),
    "non_english":           ("mean", "non_english", None, "all"),
    "truncated":             ("mean", "truncated", None, "all"),
    "rouge1":                ("mean", "rouge1", None, "all"),
    "rouge2":                ("mean", "rouge2", None, "all"),
    "rougeL":                ("mean", "rougeL", None, "all"),
    "rougeL_oracle":         ("mean", "rougeL", None, "oracle"),
    "rougeL_no_oracle":      ("mean", "rougeL", None, "no_oracle"),
}
# Pass marks: README targets of biomedical-RAFT-toolkit (README.md:592-611), then
# MODEL_EVALUATION.md band and runs/v2_filtered_2048/config.yaml expected_improvements.
PASS = {
    "citation_validity": (">", 0.95), "quote_accuracy": (">", 0.85),
    "oracle_identification": (">", 0.80), "idk_recall": (">", 0.70),
    "rouge1": (">", 0.40), "rougeL": (">", 0.35),
    "false_idk_rate": ("<", 0.10), "citation_presence": (">", 0.60),
    "quote_then_idk": ("<", 0.10), "non_english": ("<", 0.01),
}
BINARY = ["correct_behaviour", "idk", "has_citation", "cites_oracle", "has_quote",
          "quote_then_idk", "non_english", "truncated"]


def load_scores(pred_file, rows, keep):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    preds = {}
    for line in open(pred_file):
        p = json.loads(line)
        preds[p["idx"]] = p
    missing = [i for i in keep if i not in preds]
    out = []
    for i in keep:
        p = preds.get(i, {"response": "", "finish_reason": "missing"})
        s = score_response(p["response"], rows[i], p.get("finish_reason"))
        r = scorer.score(rows[i]["answer"], p["response"])
        s.update(idx=i, rouge1=r["rouge1"].fmeasure, rouge2=r["rouge2"].fmeasure,
                 rougeL=r["rougeL"].fmeasure, idk_and_no_oracle=s["idk"] and not s["has_oracle"],
                 n_output_tokens=p.get("n_output_tokens"))
        out.append(s)
    return out, missing


def col(scores, f):
    return np.array([float(s[f]) for s in scores])


def boot_counts(n, rng, chunk):
    return rng.multinomial(n, np.full(n, 1.0 / n), size=chunk).astype(np.float32)


def bootstrap(arms_scores, strata_idx, seed=42, chunk=500):
    """Stratified bootstrap (resample within oracle / no-oracle), same resamples for every
    arm, so arm differences are paired. Returns {metric: {arm: samples}}."""
    rng = np.random.default_rng(seed)
    out = {m: {a: [] for a in arms_scores} for m in METRICS}
    for start in range(0, B, chunk):
        c = min(chunk, B - start)
        W = {k: boot_counts(len(ix), rng, c) for k, ix in strata_idx.items()}
        for a, sc in arms_scores.items():
            for m, (kind, num, den, stratum) in METRICS.items():
                parts = ["oracle", "no_oracle"] if stratum == "all" else [stratum]
                N = sum(W[k] @ col(sc, num)[strata_idx[k]] for k in parts)
                D = (sum(W[k] @ col(sc, den)[strata_idx[k]] for k in parts) if den
                     else sum(W[k].sum(1) for k in parts))
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[m][a].append(N / D)
    return {m: {a: np.concatenate(v) for a, v in d.items()} for m, d in out.items()}


def point(sc, strata_idx, m):
    kind, num, den, stratum = METRICS[m]
    ix = np.concatenate([strata_idx[k] for k in (["oracle", "no_oracle"] if stratum == "all" else [stratum])])
    n = col(sc, num)[ix].sum()
    d = col(sc, den)[ix].sum() if den else len(ix)
    return float(n / d) if d else float("nan"), int(d)


def ci(x):
    x = x[~np.isnan(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [None, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/processed/raft_final/test")
    ap.add_argument("--subset", default=None)
    a = ap.parse_args()

    ds = load_from_disk(a.data)
    rows = {i: ds[i] for i in range(len(ds))}
    keep = sorted(json.load(open(a.subset))) if a.subset else list(range(len(ds)))
    arms = [x for x in ARMS if (Path(a.pred_dir) / f"{x}.jsonl").exists()]
    scores, missing = {}, {}
    for arm in arms:
        scores[arm], missing[arm] = load_scores(Path(a.pred_dir) / f"{arm}.jsonl", rows, keep)
        print(arm, "scored", len(scores[arm]), "missing", len(missing[arm]), flush=True)
    ho = np.array([rows[i]["has_oracle"] for i in keep])
    strata_idx = {"oracle": np.where(ho)[0], "no_oracle": np.where(~ho)[0]}

    boots = bootstrap(scores, strata_idx)
    res = {"n_questions": len(keep), "n_oracle": int(ho.sum()), "n_no_oracle": int((~ho).sum()),
           "missing": {k: len(v) for k, v in missing.items()}, "arms": {}, "paired": {}, "mcnemar": {},
           "by_source": {}, "pass": {}}
    for arm in arms:
        res["arms"][arm] = {}
        for m in METRICS:
            v, d = point(scores[arm], strata_idx, m)
            res["arms"][arm][m] = {"value": v, "denominator": d, "ci95": ci(boots[m][arm])}
        for m, (op, mark) in PASS.items():
            v = res["arms"][arm][m]["value"]
            lo, hi = res["arms"][arm][m]["ci95"]
            ok = (v > mark if op == ">" else v < mark) if not np.isnan(v) else False
            clear = (lo is not None) and ((lo > mark) if op == ">" else (hi < mark))
            res["pass"].setdefault(arm, {})[m] = {"mark": f"{op}{mark}", "value": v,
                                                  "pass": bool(ok), "clear_pass": bool(clear and ok)}
        # secondary: per source x oracle point estimates
        for src in ("pubmedqa", "bioasq"):
            for h in (True, False):
                sel = [s for s in scores[arm] if s["source"] == src and s["has_oracle"] == h]
                if sel:
                    res["by_source"].setdefault(arm, {})[f"{src}|{'oracle' if h else 'no_oracle'}"] = {
                        "n": len(sel),
                        "correct_behaviour": float(np.mean([s["correct_behaviour"] for s in sel])),
                        "idk": float(np.mean([s["idk"] for s in sel])),
                        "cites_oracle": float(np.mean([s["cites_oracle"] for s in sel])) if h else None}
    pairs = [(x, y) for x, y in PRIMARY_PAIRS + [("v2end", "v2"), ("v2end", "base"), ("v2end", "v1")]
             if x in arms and y in arms]
    pairs += [(x, y) for x, y in combinations(arms, 2) if (x, y) not in pairs and (y, x) not in pairs]
    for x, y in pairs:
        key = f"{x}-{y}"
        res["paired"][key] = {}
        for m in METRICS:
            dlt = boots[m][x] - boots[m][y]
            res["paired"][key][m] = {"diff": res["arms"][x][m]["value"] - res["arms"][y][m]["value"],
                                     "ci95": ci(dlt)}
        res["mcnemar"][key] = {}
        for f in BINARY:
            for st, ix in [("all", np.arange(len(keep)))] + list(strata_idx.items()):
                ax, ay = col(scores[x], f)[ix].astype(bool), col(scores[y], f)[ix].astype(bool)
                b, c = int((ax & ~ay).sum()), int((~ax & ay).sum())
                p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
                res["mcnemar"][key][f"{f}|{st}"] = {"x_only": b, "y_only": c, "p": float(p)}
    res["primary_pairs"] = [f"{x}-{y}" for x, y in PRIMARY_PAIRS if x in arms and y in arms]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "metrics.json", "w"), indent=1)
    with open(out / "per_question_scores.jsonl", "w") as f:
        for arm in arms:
            for s in scores[arm]:
                f.write(json.dumps({"arm": arm, **s}) + "\n")
    write_report(res, arms, out / "report.md")
    print("wrote", out)


def fmt(v, ci_):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    lo, hi = ci_
    return f"{100*v:.1f} ({100*lo:.1f}–{100*hi:.1f})" if lo is not None else f"{100*v:.1f}"


def write_report(res, arms, path):
    L = [f"# eval11k report\n", f"Questions: {res['n_questions']} ({res['n_oracle']} with oracle, "
         f"{res['n_no_oracle']} without). Missing predictions: {res['missing']}.\n",
         "Values are % with 95% stratified-bootstrap CIs (ROUGE ×100).\n",
         "| metric | stratum | " + " | ".join(arms) + " |", "|---|---|" + "---|" * len(arms)]
    for m, (_, _, _, st) in METRICS.items():
        L.append(f"| {m} | {st} | " + " | ".join(fmt(res['arms'][a][m]['value'], res['arms'][a][m]['ci95'])
                                                for a in arms) + " |")
    L += ["\n## Pass marks (pre-registered)\n", "| metric | mark | " + " | ".join(arms) + " |",
          "|---|---|" + "---|" * len(arms)]
    for m in PASS:
        cells = []
        for a in arms:
            p = res["pass"][a][m]
            if np.isnan(p["value"]):
                cells.append("n/a (no quotes or citations): fail")
                continue
            cells.append(f"{100*p['value']:.1f} " + ("clear pass" if p["clear_pass"] else "pass" if p["pass"] else "fail"))
        L.append(f"| {m} | {res['pass'][arms[0]][m]['mark']} | " + " | ".join(cells) + " |")
    L += ["\n## Paired differences (percentage points, 95% CI)\n"]
    for key in res["paired"]:
        tag = " (primary)" if key in res["primary_pairs"] else ""
        L.append(f"\n### {key}{tag}\n\n| metric | diff |\n|---|---|")
        for m, d in res["paired"][key].items():
            lo, hi = d["ci95"]
            L.append(f"| {m} | {100*d['diff']:+.1f} ({100*lo:+.1f} to {100*hi:+.1f}) |" if lo is not None
                     else f"| {m} | n/a |")
    Path(path).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
