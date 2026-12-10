"""Leak test inputs: break the two shortcuts in the eval11k test prompts.

The data has two giveaways (found 2026-12-08): the oracle document is always labelled D1,
and oracle rows always carry 5 documents, no-oracle rows 4. This writes two perturbed copies
of the test split (every row; generation uses --subset subset1k_idx.json):

  relabel       same documents in the same list order; labels D1..Dn re-drawn per row so that
                the oracle is never D1 (no-oracle rows: uniform random labels).
  relabel_swap  as relabel, after swapping the counts: oracle rows lose one random distractor
                (4 docs), no-oracle rows gain one distractor taken from another test row
                (5 docs, inserted at a random list position).

Per condition, under --out:
  <cond>/test/            datasets.save_to_disk copy with documents, oracle_ids and messages
                          rewritten (pass to analyze.py / score_arms.py as --data)
  <cond>_prompts.jsonl    idx, has_oracle, source, messages[:-1] (generate.py --prompts)
  <cond>_maps.jsonl       idx, old->new label map, dropped/added doc (audit trail)

The system prompt ("Cite sources using document IDs like [D1], [D2], etc.") is left as is:
D1 still exists in every row, just not as the oracle. The assistant target's [Dn] labels are
remapped too (only ROUGE reads it); a label of a dropped document is left unchanged.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from datasets import Dataset, load_from_disk

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/processed/raft_final/test")
ap.add_argument("--out", default="data/processed/leak_test")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

ds = load_from_disk(a.data)
rows = [ds[i] for i in range(len(ds))]


def user_msg(docs, question):
    body = "\n\n".join(f"[{d['id']}] {d['text']}" for d in docs)
    return f"Documents:\n{body}\n\nQuestion: {question}"


# Preconditions: the user turn is exactly rebuilt from documents, and the leak is as described.
for r in rows:
    assert r["messages"][1]["role"] == "user" and r["messages"][1]["content"] == user_msg(r["documents"], r["question"]), r["question"]
    n = len(r["documents"])
    assert (r["has_oracle"], n, r["oracle_ids"]) in ((True, 5, ["D1"]), (False, 4, [])), (r["has_oracle"], n, r["oracle_ids"])
    assert [d["is_oracle"] for d in r["documents"]].count(True) == (1 if r["has_oracle"] else 0)
print(f"{len(rows)} rows: user turns rebuild exactly; oracle rows 5 docs with oracle D1, no-oracle rows 4 docs")

donor_pool = [(i, d["text"]) for i, r in enumerate(rows) for d in r["documents"] if not d["is_oracle"]]
ID_RE = re.compile(r"\bD(\d+)\b")


def relabel(docs, has_oracle, rng):
    n = len(docs)
    if has_oracle:
        k = next(j for j, d in enumerate(docs) if d["is_oracle"])
        labels = [None] * n
        labels[k] = int(rng.integers(2, n + 1))
        rest = [x for x in range(1, n + 1) if x != labels[k]]
        rng.shuffle(rest)
        for j in range(n):
            if j != k:
                labels[j] = rest.pop()
    else:
        labels = [int(x) for x in rng.permutation(np.arange(1, n + 1))]
    return [{"id": f"D{l}", "is_oracle": d["is_oracle"], "text": d["text"]} for d, l in zip(docs, labels)]


def perturb(r, i, swap, rng):
    docs = [dict(d) for d in r["documents"]]
    dropped = added = None
    if swap:
        if r["has_oracle"]:
            j = int(rng.choice([j for j, d in enumerate(docs) if not d["is_oracle"]]))
            dropped = docs.pop(j)["id"]
        else:
            texts = {d["text"] for d in docs}
            while True:
                di, text = donor_pool[int(rng.integers(len(donor_pool)))]
                if di != i and text not in texts and rows[di]["question"] != r["question"]:
                    break
            pos = int(rng.integers(len(docs) + 1))
            docs.insert(pos, {"id": "ADDED", "is_oracle": False, "text": text})
            added = {"donor_idx": di, "pos": pos}
    new = relabel(docs, r["has_oracle"], rng)
    m = {o["id"]: n["id"] for o, n in zip(docs, new) if o["id"] != "ADDED"}
    msgs = [dict(x) for x in r["messages"]]
    msgs[1]["content"] = user_msg(new, r["question"])
    msgs[2]["content"] = ID_RE.sub(lambda mm: m.get(mm.group(0), mm.group(0)), msgs[2]["content"])
    out = dict(r, documents=new, oracle_ids=[d["id"] for d in new if d["is_oracle"]], messages=msgs)
    return out, {"idx": i, "map": m, "dropped": dropped, "added": added,
                 "labels_in_order": [d["id"] for d in new], "oracle_ids": out["oracle_ids"]}


root = Path(a.out)
for cond, swap in (("relabel", False), ("relabel_swap", True)):
    rng = np.random.default_rng(a.seed)
    outs, maps = zip(*(perturb(r, i, swap, rng) for i, r in enumerate(rows)))
    # Postconditions: oracle never D1; counts as intended; user turn names exactly the documents.
    for o in outs:
        n = len(o["documents"])
        assert sorted(int(d["id"][1:]) for d in o["documents"]) == list(range(1, n + 1))
        assert "D1" not in o["oracle_ids"]
        assert n == ((4 if o["has_oracle"] else 5) if swap else (5 if o["has_oracle"] else 4))
        assert re.findall(r"^\[(D\d+)\] ", o["messages"][1]["content"], re.M) == [d["id"] for d in o["documents"]]
    Dataset.from_list(list(outs), features=ds.features).save_to_disk(str(root / cond / "test"))
    with open(root / f"{cond}_prompts.jsonl", "w") as f:
        for i, o in enumerate(outs):
            f.write(json.dumps({"idx": i, "has_oracle": o["has_oracle"], "source": o["source"],
                                "messages": o["messages"][:-1]}) + "\n")
    with open(root / f"{cond}_maps.jsonl", "w") as f:
        for m in maps:
            f.write(json.dumps(m) + "\n")
    lab = np.array([int(o["oracle_ids"][0][1:]) for o in outs if o["has_oracle"]])
    print(cond, "oracle label counts", {f"D{k}": int((lab == k).sum()) for k in sorted(set(lab))},
          "doc counts", {h: sorted({len(o["documents"]) for o in outs if o["has_oracle"] == h}) for h in (True, False)})
