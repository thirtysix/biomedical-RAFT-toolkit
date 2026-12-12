#!/usr/bin/env python3
"""Inputs for the off-the-shelf baseline table: the 750 blind-read rows, rendered with tuned prompt B.

Rows: the gate's 250 labelled rows (BioASQ; hand/labels_r2) and the 500 labelled PubMedQA real-retrieval rows
(v5/pubmedqa_retrieval/hand: 200; v5b/verdict: 300). Messages are copied from the prompt files base Qwen3-4B was
run on, so every arm reads byte-identical prompts. Design and reading rule: runs/v5/NOTES.md, "baseline table".

  10_baseline_inputs.py  ->  data/processed/v5_baseline/inputs.jsonl   ({jid: "gate:<qidx>" | "pqa:<idx>", messages})
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ER = ROOT / "evaluation_results"
OUT = ROOT / "data/processed/v5_baseline/inputs.jsonl"


def labelled():
    gate = set(json.load(open(ER / "v5/gate/hand/key_r2.json"))["items"].values())
    pqa = set(json.load(open(ER / "v5/pubmedqa_retrieval/hand/key.json"))["items"].values())
    fresh = set(json.load(open(ER / "v5b/verdict/key.json"))["items"].values())
    assert not pqa & fresh, "the fresh sample was drawn from unread rows"
    return gate, pqa | fresh


def main():
    gate, pqa = labelled()
    P = ROOT / "data/processed/v5_gate/prompts"
    own = {m["idx"]: m["qidx"] for m in map(json.loads, open(P / "meta.jsonl"))
           if m["render"] == "tunedB" and m["set"] == "gate" and m["qidx"] in gate}
    rows = []
    for r in map(json.loads, open(P / "base_frontier.jsonl")):
        if int(r["idx"]) in own:
            rows.append({"jid": f"gate:{own[int(r['idx'])]}", "messages": r["messages"]})
    assert len(rows) == len(gate) == 250, (len(rows), len(gate))
    n = len(rows)
    for r in map(json.loads, open(ROOT / "data/processed/v4_retrieval/test/train_tunedB/prompts.jsonl")):
        if int(r["idx"]) in pqa:
            rows.append({"jid": f"pqa:{int(r['idx'])}", "messages": r["messages"]})
    assert len(rows) - n == len(pqa) == 500, (len(rows) - n, len(pqa))
    assert len({r["jid"] for r in rows}) == 750
    assert len({r["messages"][0]["content"] for r in rows}) == 1, "one system prompt (B) for every row"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    chars = sum(len(m["content"]) for r in rows for m in r["messages"])
    print(f"{len(rows)} rows -> {OUT}; {chars / 1e6:.2f}M chars (~{chars / 4e6:.2f}M tokens)")


if __name__ == "__main__":
    main()
