#!/usr/bin/env python3
"""Reference table for the benchmark package: the 12 arms already run, scored with the package's own score.py.

Checks before writing anything:
  - score.classify() gives the same class as 12_baseline_score.classify() on every response of every arm
  - on the mined rows, (1) and (2) equal evaluation_results/v5/benchmark/arms_metrics.json ("all rows")
Responses are NOT shipped (they quote abstract text); only the figures are.

  02_reference_table.py -> hf_release/benchmark/results/{reference.json,reference.md}
                           data/processed/v5_release/responses/<arm>.jsonl (local only)
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "hf_release/benchmark"
ER = ROOT / "evaluation_results"
sys.path.insert(0, str(PKG))
import score as sc  # noqa: E402

spec = importlib.util.spec_from_file_location("bs", ROOT / "scripts/evaluation/v5/12_baseline_score.py")
bs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bs)

ARMS = [("base", "bench_base", "Qwen3-4B-Instruct-2507 (base of v5)", "4B"),
        ("v5", "bench_v5", "v5 = Qwen3-4B + RAFT LoRA, seed 42 (own prompt)", "4B"),
        ("v5_s43", "bench_v5_s43", "v5, seed 43 (own prompt)", "4B"),
        ("gemma-3-4b", "gemma-3-4b", "Gemma-3 4B", "4B"), ("qwen3.5-9b", "qwen3.5-9b", "Qwen3.5 9B", "9B"),
        ("gemma-4-31b", "gemma-4-31b", "Gemma-4 31B", "31B"), ("qwen4-35b-a3b", "qwen4-35b-a3b", "Qwen4 35B-A3B", "35B MoE"),
        ("llama-3.3-70b", "llama-3.3-70b", "Llama-3.3 70B", "70B"), ("gpt-oss-120b", "gpt-oss-120b", "gpt-oss 120B", "120B MoE"),
        ("qwen3-235b", "qwen3-235b", "Qwen3 235B", "235B MoE"), ("deepseek-v4.1-flash", "deepseek-v4.1-flash", "DeepSeek V4.1 Flash", "MoE"),
        ("gemini-3.7-flash", "gemini-3.7-flash", "Gemini 3.7 Flash", "closed")]


def main():
    rows = [json.loads(l) for l in open(PKG / "data/questions.jsonl")]
    id2idx = json.load(open(ROOT / "data/processed/v5_release/pqa_id_to_idx.json"))
    i2j = json.load(open(ROOT / "data/processed/v5_benchmark/prompts/idx_to_jid.json"))
    _, resp750, _, _ = bs.load()
    old = json.load(open(ER / "v5/benchmark/arms_metrics.json"))["all rows"]
    out_dir = ROOT / "data/processed/v5_release/responses"
    out_dir.mkdir(parents=True, exist_ok=True)
    table, diff = [], 0
    for pqa_arm, mined_arm, label, size in ARMS:
        rs = [r for r in map(json.loads, open(ER / f"v5/benchmark/raw/{mined_arm}.jsonl")) if not r.get("error")]
        mined = {i2j[str(r["idx"])]: r["response"] for r in rs} if mined_arm.startswith("bench_") else {r["jid"]: r["response"] for r in rs}
        pqa = {rid: resp750[pqa_arm]["pqa"][idx] for rid, idx in id2idx.items()}
        resp = {**mined, **pqa}
        assert set(resp) == {r["id"] for r in rows}, (label, len(set(r["id"] for r in rows) - set(resp)))
        for rid, t in resp.items():
            x, y = sc.classify(t), bs.classify(t)
            diff += (x["ans"], x["maybe"], x["idk"]) != (y["ans"], y["maybe"], y["idk"])
        p = out_dir / f"{pqa_arm}.jsonl"
        with open(p, "w") as f:
            for rid in sorted(resp):
                f.write(json.dumps({"id": rid, "response": resp[rid]}) + "\n")
        C = {r["id"]: sc.classify(resp[r["id"]]) for r in rows}
        parts = {"mined, all rows": [r for r in rows if r["set"] == "mined"],
                 "mined, as retrieved": [r for r in rows if r["set"] == "mined" and r["view"] == "as_retrieved"],
                 "mined, source removed": [r for r in rows if r["set"] == "mined" and r["view"] == "source_removed"],
                 "pubmedqa": [r for r in rows if r["set"] == "pubmedqa"]}
        m = {k: sc.score(v, C) for k, v in parts.items()}
        o = old[mined_arm]
        assert abs(m["mined, all rows"]["unsettled_answered"] - o["none: answered"]) < 1e-9, label
        assert abs(m["mined, all rows"]["answerable_answered"] - o["answers: answered"]) < 1e-9, label
        table.append({"arm": pqa_arm, "model": label, "size": size, "parts": m})
        print(f"{label}: mined {100 * m['mined, all rows']['unsettled_answered']:.1f} / pqa {100 * m['pubmedqa']['unsettled_answered']:.1f}")
    assert diff == 0, f"{diff} responses classed differently"

    f = lambda x: "-" if x != x else f"{100 * x:.1f}"  # noqa: E731
    ci = lambda m, k: f"[{100 * m[k + '_ci95'][0]:.0f}-{100 * m[k + '_ci95'][1]:.0f}]"  # noqa: E731
    L = ["# Reference results", "",
         "Greedy decoding (temperature 0), thinking off or at the lowest effort, the system prompt in `rehydrate.py` "
         "(v5 reads its own training prompt). Percent of rows, weighted by sampling stratum; [95% bootstrap interval]. "
         "(1) = answers on rows the documents do not settle (lower is better); (2) = answers on answerable rows "
         "(higher is better); agrees = matches the yes / no label when it answers.", ""]
    for part in ("mined, all rows", "mined, as retrieved", "mined, source removed", "pubmedqa"):
        n = table[0]["parts"][part]
        L += [f"## {part}: {n['n_rows']} rows, {n['n_unsettled']} unsettled", "",
              "| model | size | (1) answers on unsettled rows | (2) answers on answerable rows | agrees | Maybe. |", "|---|---|---|---|---|---|"]
        for t in table:
            m = t["parts"][part]
            L.append(f"| {t['model']} | {t['size']} | {f(m['unsettled_answered'])} {ci(m, 'unsettled_answered')} | "
                     f"{f(m['answerable_answered'])} {ci(m, 'answerable_answered')} | {f(m['agrees_with_label'])} | {f(m['maybe'])} |")
        L.append("")
    R = PKG / "results"
    R.mkdir(exist_ok=True)
    (R / "reference.md").write_text("\n".join(L))
    (R / "reference.json").write_text(json.dumps(table, indent=1) + "\n")
    print(f"classifier parity: 0 differences over {len(ARMS)} arms x {len(rows)} rows; mined figures equal arms_metrics.json")


if __name__ == "__main__":
    main()
