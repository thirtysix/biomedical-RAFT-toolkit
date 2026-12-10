#!/usr/bin/env python3
"""Real-retrieval eval, step 3: score base and v4 generations per rendering.

Rows split by whether a chunk of the question's source paper is in the top 5 (has_source):
  has_source : correct_behaviour (eval11k metric: not IDK and cites a source chunk), false IDK,
               yes/no vs gold (balanced accuracy; gold = PubMedQA final_decision, heuristic labels).
  no source  : no gold answer exists (another paper may answer), so only rates are reported:
               answers (not IDK), and of those how many state yes/no.
Quote fidelity (exact rule) is checked against the text the model actually saw.

Usage: 03_score.py --hits HITS --meta META --gen_dir DIR --out OUT
  where DIR/<render>/<arm>.jsonl are generate.py outputs.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval11k"))
from metrics import score_response  # noqa: E402
from answer_accuracy import extract_decision, summarise  # noqa: E402

spec = importlib.util.spec_from_file_location("bp", HERE / "02_build_prompts.py")
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)

ARMS = ("base", "v4")


def load_jsonl(p):
    return {r["idx"]: r for r in map(json.loads, open(p))}


def boot_diff(a, b, rng, n=2000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), [float(x) for x in np.percentile(bs, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hits", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--gen_dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    hits = load_jsonl(args.hits)
    meta = load_jsonl(args.meta)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    report, lines = {}, ["# v4 real-retrieval eval (BM25 top-5 chunks)", ""]

    for render in bp.RENDERS:
        # base-tuned prompts (02 BASE_ONLY) are base-only runs; their v4 counterpart is v4 on its own
        # (training) prompt with the same documents, i.e. the train rendering.
        src_of = lambda a: "train" if (render in bp.BASE_ONLY and a == "v4") else render  # noqa: E731
        gens = {a: load_jsonl(Path(args.gen_dir) / src_of(a) / f"{a}.jsonl")
                for a in ARMS if (Path(args.gen_dir) / src_of(a) / f"{a}.jsonl").exists()}
        if len(gens) < 2:
            continue
        idxs = sorted(set.intersection(*(set(g) for g in gens.values())) & set(meta))
        per = {a: [] for a in gens}
        for i in idxs:
            m, h = meta[i], hits[i]["hits"][:bp.K]
            docs = [{"id": f"D{k+1}", "text": bp.render(x, render)} for k, x in enumerate(h)]
            row = {"documents": docs, "oracle_ids": m["source_ids"], "has_oracle": m["has_source"],
                   "source": "pubmedqa", "messages": [{"content": ""}, {"content": ""}]}
            for a, g in gens.items():
                s = score_response(g[i]["response"], row, g[i].get("finish_reason"))
                s.update(idx=i, gold=m["final_decision"], decision=extract_decision(g[i]["response"]))
                per[a].append(s)
        with open(out / f"{render}_scored.jsonl", "w") as f:
            for a in per:
                for s in per[a]:
                    f.write(json.dumps(dict(s, arm=a)) + "\n")

        rep = {}
        for a, S in per.items():
            src = [s for s in S if s["has_oracle"]]
            nos = [s for s in S if not s["has_oracle"]]
            nq = sum(s["n_quotes"] for s in S)
            rep[a] = {
                "n": len(S), "n_has_source": len(src), "n_no_source": len(nos),
                "src_correct_behaviour": np.mean([s["correct_behaviour"] for s in src]),
                "src_false_idk": np.mean([s["idk"] for s in src]),
                "src_cites_source": np.mean([s["cites_oracle"] for s in src]),
                "src_cites_nonsource": np.mean([s["cites_distractor"] for s in src]),
                "src_yesno": summarise([s["gold"] for s in src], [s["decision"] for s in src], rng),
                "nosrc_answers": np.mean([not s["idk"] for s in nos]) if nos else None,
                "nosrc_states_yesno": np.mean([s["decision"] in ("yes", "no") for s in nos]) if nos else None,
                "quote_rate": np.mean([s["has_quote"] for s in S]),
                "quote_exact": (sum(s["n_quotes_exact"] for s in S) / nq) if nq else None,
                "has_citation": np.mean([s["has_citation"] for s in S]),
                "truncated": np.mean([s["truncated"] for s in S]),
            }
        src_b = [s["correct_behaviour"] for s in per["base"] if s["has_oracle"]]
        src_v = [s["correct_behaviour"] for s in per["v4"] if s["has_oracle"]]
        rep["paired_src_correct_behaviour_v4_minus_base"] = boot_diff(src_b, src_v, rng)
        report[render] = rep

        pc = lambda x: "-" if x is None else f"{100*x:.1f}"  # noqa: E731
        d, ci = rep["paired_src_correct_behaviour_v4_minus_base"]
        lines += [f"## Rendering: {render}" + (" (base on its own tuned prompt; v4 on its training prompt)"
                                                if render in bp.BASE_ONLY else ""), "",
                  f"n = {rep['base']['n']} (source in top 5: {rep['base']['n_has_source']}, not: {rep['base']['n_no_source']})", "",
                  "| metric | base | v4 |", "|---|---|---|"]
        rows = [("source present: correct_behaviour", "src_correct_behaviour"),
                ("source present: false IDK", "src_false_idk"),
                ("source present: cites a source chunk", "src_cites_source"),
                ("source present: cites a non-source chunk", "src_cites_nonsource"),
                ("no source: answers (not IDK)", "nosrc_answers"),
                ("no source: states yes/no", "nosrc_states_yesno"),
                ("has a quote", "quote_rate"), ("quotes exact (of all quotes)", "quote_exact"),
                ("has a citation", "has_citation"), ("truncated", "truncated")]
        lines += [f"| {lab} | {pc(rep['base'][k])} | {pc(rep['v4'][k])} |" for lab, k in rows]
        for lab, k in [("balanced yes/no", "balanced_accuracy"), ("recall no", "recall_no"),
                       ("recall yes", "recall_yes"), ("accuracy when stated", "accuracy_when_stated"),
                       ("decision stated", "decision_stated")]:
            lines.append(f"| source present: {lab} | {pc(rep['base']['src_yesno'][k])} | {pc(rep['v4']['src_yesno'][k])} |")
        yb, yv = rep["base"]["src_yesno"], rep["v4"]["src_yesno"]
        lines += ["", f"Paired correct_behaviour (source present) v4 - base: {100*d:+.1f} "
                      f"(95% CI {100*ci[0]:+.1f}..{100*ci[1]:+.1f}). Balanced yes/no CI: base "
                      f"{pc(yb['balanced_accuracy_ci'][0])}-{pc(yb['balanced_accuracy_ci'][1])}, v4 "
                      f"{pc(yv['balanced_accuracy_ci'][0])}-{pc(yv['balanced_accuracy_ci'][1])}; gold no = {yb['n_no']}.", ""]

    json.dump(report, open(out / "metrics.json", "w"), indent=1, default=float)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
