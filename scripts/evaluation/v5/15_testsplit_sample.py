#!/usr/bin/env python3
"""Frozen public test sample: 600 yes/no rows of the mined TEST split for blind readers.

Design fixed in runs/v5/NOTES.md ("frozen public test sample") before drawing. Strata = view x the two training
judges' target; a question is used once; scarce cells first. Items show the question and the five chunks in retrieval
order and nothing else.

  15_testsplit_sample.py -> data/processed/v5_benchmark/{items.jsonl, key.json}
     items: {jid: "mined:<qid>:<view>", question, documents: [{id: D1.., text}]}
     key:   per jid: stratum, weight, intended, judge labels, source rank, copies_5_words, doc refs
"""
import importlib.util
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "data/processed/v5_mined/main/corpus"
OUT = ROOT / "data/processed/v5_benchmark"
QUOTA = {("as_retrieved", "yes"): 90, ("as_retrieved", "no"): 70, ("as_retrieved", "abstain"): 50, ("as_retrieved", "None"): 60,
         ("source_removed", "yes"): 90, ("source_removed", "no"): 60, ("source_removed", "abstain"): 100, ("source_removed", "None"): 80}
spec = importlib.util.spec_from_file_location("tp", ROOT / "scripts/data_prep/v5/11_training_pool.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)


def main():
    papers = {p["pmid"]: p for p in map(json.loads, open(D / "papers.jsonl")) if p["split"] == "test"}
    cells, info = defaultdict(list), {}
    for q in map(json.loads, open(D / "questions.jsonl")):
        if q["split"] != "test" or q["type"] != "yesno":
            continue
        for view in ("as_retrieved", "source_removed"):
            v = (q.get("judgements") or {}).get(view)
            if not isinstance(v, dict):  # as_retrieved_same_as: the source is not in the top 5
                continue
            jid = f"mined:{q['qid']}:{view}"
            cells[view, str(v["target"])].append(jid)
            pm = str(q["source"]["pmid"])
            info[jid] = {"qid": q["qid"], "view": view, "question": q["question"], "docs": v["docs"],
                         "intended": q.get("exact_answer") or None, "judge_target": v["target"],
                         "judges": {m: x.get("label") for m, x in v["labels"].items()},
                         "source_rank": q["retrieval"].get("source_rank"),
                         "copies_5_words": bool(tp.grams(q["question"]) & tp.grams(papers[pm]["abstract"])) if pm in papers else None}
    rng = random.Random(2026)
    used, picked = set(), {}
    for cell in sorted(QUOTA, key=lambda c: len(cells[c])):  # scarce cells first
        pool = sorted(j for j in cells[cell] if info[j]["qid"] not in used)
        got = rng.sample(pool, QUOTA[cell])
        for j in got:
            used.add(info[j]["qid"])
            picked[j] = {"stratum": f"{cell[0]}|{cell[1]}", "weight": len(cells[cell]) / QUOTA[cell]}
        print(f"{cell}: {len(cells[cell])} rows, {len(pool)} with an unused question, drawn {len(got)}")
    need = {tuple(d) for j in picked for d in info[j]["docs"]}
    text = {}
    for p in map(json.loads, open(D / "passages.jsonl")):
        k = (p["pmid"], p["chunk_index"])
        if k in need:
            text[k] = p["text"]
    assert need <= set(text), len(need - set(text))
    order = sorted(picked)
    rng.shuffle(order)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "items.jsonl", "w") as f:
        for j in order:
            docs = [{"id": f"D{i + 1}", "text": text[tuple(d)]} for i, d in enumerate(info[j]["docs"])]
            f.write(json.dumps({"jid": j, "question": info[j]["question"], "documents": docs}) + "\n")
    key = {j: {**picked[j], **{k: info[j][k] for k in ("qid", "view", "intended", "judge_target", "judges", "source_rank",
                                                      "copies_5_words", "docs")}} for j in order}
    json.dump({"seed": 2026, "quota": {f"{a}|{b}": n for (a, b), n in QUOTA.items()},
               "cell_sizes": {f"{a}|{b}": len(v) for (a, b), v in cells.items()}, "rows": key}, open(OUT / "key.json", "w"), indent=1)
    nd = [len(info[j]["docs"]) for j in order]
    print(f"{len(order)} items -> {OUT}; docs per row {min(nd)}-{max(nd)}; copies 5 words: "
          f"{sum(bool(key[j]['copies_5_words']) for j in order)}")


if __name__ == "__main__":
    main()
