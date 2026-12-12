#!/usr/bin/env python3
"""v5 gate: re-split the BioASQ yes/no questions so the held-out gate is large enough to detect a gain.

The v4 split left 141 yes/no questions untrained (CI about +-8 points). v5 trains from base and can
draw training questions from mined data, so more expert questions can be held out. All 1,541 yes/no
questions of training14b are split into GATE (default 600) and TRAIN:
  - the 141 questions held out from v4 stay in the gate (results on them stay comparable with v4);
  - the miner's style examples (bioasq_examples.jsonl) stay in train;
  - near-duplicate questions (BioASQ rewords questions across years; token Jaccard >= --dup) form one
    group and go to the same side;
  - the rest is drawn at random, stratified on the expert answer, to the gate size.
v4 trained on the gate questions it did not hold out: flagged `seen_by_v4`, so v4 is only comparable
on the 141.

Then BM25 (the deployed runner's query) for the gate, hits in the train20k schema with `pubids` = the
expert-listed PMIDs, and judge inputs: src (top 5 as retrieved, when a listed paper is among them) and
nosrc (top 5 after removing every listed paper). as-retrieved = src if present, else nosrc.

Outputs (OUT): split.json, {gate,train}_hits.jsonl, {gate,train}_judge_inputs.jsonl (existing hits are kept)
"""
import argparse
import importlib.util
import json
import random
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def toks(s):
    return frozenset(re.sub(r"\W+", " ", s.lower()).split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data/raw/bioasq/BioASQ-training14b/trainining14b.json"))
    ap.add_argument("--v4_held", default=str(ROOT / "data/processed/v4_bioasq/hits.jsonl"))
    ap.add_argument("--examples", default=str(ROOT / "data/processed/v5_mined/pilot/bioasq_examples.jsonl"))
    ap.add_argument("--gate", type=int, default=600)
    ap.add_argument("--dup", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--es", default="http://127.0.0.1:9200")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--no_retrieval", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "data/processed/v5_gate"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    yn = [q for q in json.load(open(a.raw))["questions"] if q["type"] == "yesno"]
    by_body = {q["body"].strip(): q for q in yn}
    assert len(by_body) == len(yn)
    held = {json.loads(l)["question"].strip() for l in open(a.v4_held)}
    assert held <= set(by_body), "v4 held-out questions missing from the raw file"
    pinned_train = {e["question"].strip() for e in map(json.loads, open(a.examples)) if e["type"] == "yesno"}
    assert not (pinned_train & held)

    # near-duplicate groups (union-find over pairs with Jaccard >= dup)
    bodies = sorted(by_body)
    T = [toks(b) for b in bodies]
    parent = list(range(len(bodies)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    pairs = []
    for i in range(len(bodies)):
        for j in range(i + 1, len(bodies)):
            jac = len(T[i] & T[j]) / len(T[i] | T[j])
            if jac >= a.dup:
                pairs.append((round(jac, 2), bodies[i], bodies[j]))
                parent[find(i)] = find(j)
    groups = {}
    for i, b in enumerate(bodies):
        groups.setdefault(find(i), []).append(b)
    groups = list(groups.values())

    gate, train, pool = [], [], []
    conflict = 0
    for g in groups:
        h, p = any(b in held for b in g), any(b in pinned_train for b in g)
        if h and p:  # a style example reworded from a v4 held-out question: keep the held one in the gate
            conflict += 1
            gate += [b for b in g if b not in pinned_train]
            train += [b for b in g if b in pinned_train]
        elif h:
            gate += g
        elif p:
            train += g
        else:
            pool.append(g)
    rng = random.Random(a.seed)
    rng.shuffle(pool)
    # stratified fill: take groups while the gate's answer mix stays at the overall "no" share
    n_no_all = sum(q["exact_answer"].strip().lower() == "no" for q in yn)
    want_no = round(a.gate * n_no_all / len(yn))
    ans = lambda b: by_body[b]["exact_answer"].strip().lower()  # noqa: E731
    have = Counter(ans(b) for b in gate)
    want = {"no": want_no, "yes": a.gate - want_no}
    for g in pool:
        c = Counter(ans(b) for b in g)
        if len(gate) < a.gate and all(have[k] + c[k] <= want[k] for k in c):
            gate += g
            have += c
        else:
            train += g
    assert len(gate) + len(train) == len(yn) and not (set(gate) & set(train))

    rec = lambda b: {"id": by_body[b]["id"], "question": b, "gold": ans(b),  # noqa: E731
                     "seen_by_v4": b not in held}
    split = {"seed": a.seed, "dup_jaccard": a.dup, "gate": [rec(b) for b in sorted(gate)],
             "train": [rec(b) for b in sorted(train)]}
    (out / "split.json").write_text(json.dumps(split, indent=1))
    g = split["gate"]
    print(json.dumps({"yesno": len(yn), "gate": len(g), "gate_yes": sum(x["gold"] == "yes" for x in g),
                      "gate_no": sum(x["gold"] == "no" for x in g),
                      "gate_unseen_by_v4": sum(not x["seen_by_v4"] for x in g), "train": len(split["train"]),
                      "train_no": sum(x["gold"] == "no" for x in split["train"]),
                      "dup_pairs": len(pairs), "dup_groups": sum(len(x) > 1 for x in groups),
                      "held_vs_example_conflicts": conflict}))
    for p in sorted(pairs, reverse=True)[:8]:
        print("  dup", p)
    # leak check the other way: nearest train question for each gate question
    tt = [(b, toks(b)) for b in train]
    worst = sorted(((max((len(toks(b) & u) / len(toks(b) | u), tb) for tb, u in tt)), b) for b in gate)[-5:]
    for (jac, tb), b in worst:
        print(f"  nearest train {jac:.2f} | {b} | {tb}")
    assert all(jac < a.dup for (jac, _), _ in worst)

    if a.no_retrieval:
        return
    rt = mod("rt", ROOT / "scripts/evaluation/retrieval/01_retrieve.py")
    ji = mod("ji", HERE / "02_judge_inputs.py")
    # gate: the held-out test. train: used to choose the judge model and for v5 training rows, never for scoring.
    for side in ("gate", "train"):
        hp = out / f"{side}_hits.jsonl"
        if not hp.exists():
            with open(hp, "w") as f:
                for i, x in enumerate(split[side]):
                    q = by_body[x["question"]]
                    pmids = sorted({re.sub(r"\D", "", u.rsplit("/", 1)[-1]) for u in q["documents"]})
                    f.write(json.dumps({"idx": i, "id": x["id"], "question": x["question"],
                                        "final_decision": x["gold"], "pubids": pmids, "seen_by_v4": x["seen_by_v4"],
                                        "hits": rt.es_search(a.es, x["question"], a.k)}) + "\n")
        with open(out / f"{side}_judge_inputs.jsonl", "w") as f:
            print(side, json.dumps(ji.from_hits(hp, f)))
        rows = [json.loads(l) for l in open(hp)]
        rank = [next((k + 1 for k, h in enumerate(r["hits"]) if str(h["pmid"]) in set(r["pubids"])), None)
                for r in rows]
        print(side, json.dumps({"n": len(rows), "expert_doc_top1": round(sum(x == 1 for x in rank) / len(rows), 3),
                                "expert_doc_top5": round(sum(x is not None and x <= 5 for x in rank) / len(rows), 3),
                                f"expert_doc_top{a.k}": round(sum(x is not None for x in rank) / len(rows), 3)}))


if __name__ == "__main__":
    main()
