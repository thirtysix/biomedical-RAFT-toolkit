#!/usr/bin/env python3
"""Prompts for the frozen test sample, in the layout the baseline table used (prompt B, the base model's prompt).

  17_benchmark_inputs.py -> data/processed/v5_benchmark/inputs.jsonl  {jid, messages}
Check built in: the same renderer applied to the 750 blind-read items must reproduce
data/processed/v5_baseline/inputs.jsonl exactly, so the test sample is asked in the same words.
Run the arms with 11_baseline_run.py --inputs <that file> --out_dir evaluation_results/v5/benchmark/raw.
Also writes data/processed/v5_benchmark/prompts/{train,base}.jsonl + idx_to_jid.json for the GPU arms (v5, base).
"""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P = ROOT / "data/processed"


def user(r):
    body = "\n\n".join(f"[{d['id']}] {d['text']}" for d in r["documents"])
    return f"Documents:\n{body}\n\nQuestion: {r['question']}"


def main():
    base = {r["jid"]: r["messages"] for r in map(json.loads, open(P / "v5_baseline/inputs.jsonl"))}
    systems = {m[0]["content"] for m in base.values()}
    assert len(systems) == 1
    system = systems.pop()
    old = [json.loads(l) for l in open(P / "v5_readers/items.jsonl")]
    same = sum(user(r) == base[r["jid"]][1]["content"] for r in old)
    print(f"renderer reproduces {same} of {len(old)} baseline prompts")
    assert same == len(old) == len(base)
    n = chars = 0
    with open(P / "v5_benchmark/inputs.jsonl", "w") as f:
        for r in map(json.loads, open(P / "v5_benchmark/items.jsonl")):
            m = [{"role": "system", "content": system}, {"role": "user", "content": user(r)}]
            f.write(json.dumps({"jid": r["jid"], "messages": m}) + "\n")
            n += 1
            chars += len(system) + len(m[1]["content"])
    print(f"{n} prompts, {chars / 1e6:.2f}M chars -> {P / 'v5_benchmark/inputs.jsonl'}")
    # the same rows for the GPU arms, in the gate's prompt-file layout: v5 reads its training prompt, base reads prompt B
    spec = importlib.util.spec_from_file_location("bp", ROOT / "scripts/evaluation/retrieval/02_build_prompts.py")
    bp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bp)
    assert bp.TUNED_B == system
    out = P / "v5_benchmark/prompts"
    out.mkdir(exist_ok=True)
    items = [json.loads(l) for l in open(P / "v5_benchmark/items.jsonl")]
    for name, sysm in (("train", bp.SYSTEM), ("base", bp.TUNED_B)):
        with open(out / f"{name}.jsonl", "w") as f:
            for i, r in enumerate(items):
                f.write(json.dumps({"idx": i, "source": "mined_test", "has_oracle": r["jid"].endswith(":as_retrieved"),
                                    "messages": [{"role": "system", "content": sysm}, {"role": "user", "content": user(r)}]}) + "\n")
    json.dump({str(i): r["jid"] for i, r in enumerate(items)}, open(out / "idx_to_jid.json", "w"))
    print(f"GPU prompt files (train = v5's prompt, base = prompt B) and idx_to_jid.json -> {out}")


if __name__ == "__main__":
    main()
