#!/usr/bin/env python3
"""v5b V2: blind-reader sample of the extra-judge classes of mined judge-split rows (17_v5b_v2_cells.py).

Cells (rule in runs/v5/NOTES.md, "V2 rule", written before any extra-judge label existed):
  ALL-yes 60, ALL-no 60   both extra judges give the intended answer, none the opposite  -> candidates for answered rows
  ZERO 60                 neither extra judge answers                                     -> candidates for abstain rows
  rest 40                 everything else (one of two, or an opposite answer)             -> reported, never used
  C yes 20, C no 20, C abstain 20   v5 training rows: clean answered targets and none+none abstain targets (controls)
Two readers, 180 items each, 80 shared (20 from each of ALL-yes, ALL-no, ZERO, rest) so that reader effect can be
separated from row effect. Mined rows only, five documents each, shuffled per item. Rows of the first training-side
audit are left out. Output: blind_<k>.jsonl per reader (item, question, documents), INSTRUCTIONS.txt, key.json.
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
M = ROOT / "data/processed/v5_mined/main"
DOC = re.compile(r"\[(D\d)\] (.*?)(?=\n\n\[D\d\] |\n\nQuestion: )", re.S)
QUOTA = {"ALL-yes": 60, "ALL-no": 60, "ZERO": 60, "rest": 40, "C-yes": 20, "C-no": 20, "C-abstain": 20}
SHARED = {"ALL-yes": 20, "ALL-no": 20, "ZERO": 20, "rest": 20}

INSTRUCTIONS = """You are a careful reader of biomedical text. The file blind.jsonl in this directory has one item per line:
{"item": <int>, "question": <a yes/no biomedical question>, "documents": [{"id": "D1", "text": ...}, ...]}.
The documents are chunks of PubMed abstracts returned by keyword search.

For each item decide whether the documents, BY THEMSELVES, answer the question. Use only the document text, never
your own knowledge: if you know the answer but the documents do not state it, the label is "none".

- "yes": at least one document states a finding that settles the question as asked, and the answer is yes.
- "no": at least one document states a finding that settles the question as asked, and the answer is no.
- "mixed": documents state findings that settle it in opposite directions.
- "none": no document states a finding that settles the question as asked. This includes: only aims, methods,
  hypotheses or calls for research; background that does not state the finding; a finding about a different drug,
  gene, disease, species, population, intervention or outcome than the question asks about; documents that are on
  the topic but leave the question open.

A "finding" is a result, a conclusion, or a fact the document presents as established (a background sentence counts
if it states the fact outright). The finding must be about the same entity and relationship the question asks about;
do not bridge gaps with inference beyond a plain reading.

Take "none" seriously in both directions: do not use it when a document plainly states the answer, and do not call a
question answered when the documents only come close. Set confidence "low" when you could see it going the other way.

Read every item yourself, one at a time; do not write a program that decides labels. Work only inside this
directory: do not read any other file or directory, and do not use the web. Write labels.jsonl here, one line per
item, every item labelled:
{"item": <int>, "label": "yes"|"no"|"mixed"|"none", "evidence_doc": "D3" or null, "confidence": "high"|"low", "note": "<one short line: the deciding sentence, or why nothing settles it>"}
When done, reply with the number of items labelled and nothing about their content.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "data/processed/raft_v5/train.jsonl"))
    ap.add_argument("--earlier", default=str(ROOT / "evaluation_results/v5b/train_audit/key.json"))
    ap.add_argument("--out", default=str(ROOT / "evaluation_results/v5b/v2_audit"))
    ap.add_argument("--seed", type=int, default=34)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    seen = {m["rid"] for m in json.load(open(a.earlier))["items"].values()}
    K = json.load(open(M / "v5b_v2_jids.json"))["split"]

    cls_of = {}
    for p in sorted(M.glob("v5b_v2_class_*.txt")):
        name = p.stem[len("v5b_v2_class_"):]            # e.g. all_yes, zero_no, some_yes, all+opposite_no
        cls, intended = name.rsplit("_", 1)
        cell = f"ALL-{intended}" if cls == "all" else "ZERO" if cls == "zero" else None if cls == "incomplete" else "rest"
        for jid in p.read_text().split():
            if cell:
                cls_of[jid] = (cell, cls, intended)
    assert cls_of and all(K[j][0] == "train" for j in cls_of)

    pool = {c: [] for c in QUOTA}
    for jid, (cell, cls, intended) in cls_of.items():
        qid, view = jid.rsplit(":", 1)
        rid = f"{qid}|{view}"
        if rid not in seen:
            pool[cell].append({"rid": rid, "jid": jid, "view": view, "cls": cls, "intended": intended})

    # mined judge labels, for the docs of split rows and the judge pair of control rows
    Q, need = {}, set()
    want_q = {r["rid"].split("|")[0] for c in pool.values() for r in c}
    train = [json.loads(l) for l in open(a.train)]
    want_q |= {r["qid"] for r in train if r["origin"] == "mined"}
    for l in open(M / "corpus/questions.jsonl"):
        q = json.loads(l)
        if q["qid"] in want_q and "judgements" in q:
            Q[q["qid"]] = q
    vname = {"src": "as_retrieved", "nosrc": "source_removed"}
    for r in train:
        if r["origin"] != "mined" or r["n_docs"] != 5 or r["id"] in seen:
            continue
        labs = "+".join(sorted(str(x["label"]) for x in Q[r["qid"]]["judgements"][vname[r["view"]]]["labels"].values()))
        cell = f"C-{r['target']}" if r["target"] in ("yes", "no") else "C-abstain" if labs == "none+none" else None
        if cell:
            docs = [{"id": d, "text": t.strip()} for d, t in DOC.findall(r["messages"][1]["content"])]
            assert len(docs) == 5, r["id"]
            pool[cell].append({"rid": r["id"], "view": r["view"], "cls": "control", "intended": r["target"],
                               "question": r["question"], "documents": docs})

    picked = {}
    for cell, k in QUOTA.items():
        rows = sorted(pool[cell], key=lambda r: r["rid"])
        assert len(rows) >= k, (cell, len(rows))
        picked[cell] = rng.sample(rows, k)
        print(f"{cell}: available {len(rows)}, taken {k}")
        for r in picked[cell]:
            if "documents" not in r:
                r["docs"] = [tuple(d) for d in Q[r["rid"].split("|")[0]]["judgements"][vname[r["view"]]]["docs"]]
                need.update(r["docs"])
    text = {}
    for l in open(M / "corpus/passages.jsonl"):
        p = json.loads(l)
        kk = (p["pmid"], p["chunk_index"])
        if kk in need:
            text[kk] = p["text"]
    for cell, rows in picked.items():
        for r in rows:
            r["cell"] = cell
            if "documents" not in r:
                order = r.pop("docs")
                random.Random(f"{a.seed}:{r['rid']}").shuffle(order)
                r["question"] = Q[r["rid"].split("|")[0]]["question"]
                r["documents"] = [{"id": f"D{i + 1}", "text": text[d]} for i, d in enumerate(order)]

    parts = [[], []]
    for cell, rows in picked.items():
        s = SHARED.get(cell, 0)
        for k in (0, 1):
            parts[k] += [dict(r, shared=True) for r in rows[:s]]
        rest = rows[s:]
        half = len(rest) // 2
        parts[0] += [dict(r, shared=False) for r in rest[:half]]
        parts[1] += [dict(r, shared=False) for r in rest[half:]]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = {"seed": a.seed, "available": {c: len(v) for c, v in pool.items()}, "items": {}}
    for k, part in enumerate(parts, 1):
        random.Random(f"{a.seed}:reader{k}").shuffle(part)
        with open(out / f"blind_{k}.jsonl", "w") as f:
            for i, r in enumerate(part):
                f.write(json.dumps({"item": i, "question": r["question"], "documents": r["documents"]}, ensure_ascii=False) + "\n")
                key["items"][f"{k}:{i}"] = {x: r[x] for x in ("cell", "rid", "view", "cls", "intended", "shared")}
        print(f"reader {k}: {len(part)} items, {dict(sorted(Counter(r['cell'] for r in part).items()))}, "
              f"shared {sum(r['shared'] for r in part)}")
    (out / "INSTRUCTIONS.txt").write_text(INSTRUCTIONS)
    json.dump(key, open(out / "key.json", "w"), indent=1)


if __name__ == "__main__":
    main()
