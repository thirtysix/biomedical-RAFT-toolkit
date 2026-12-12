#!/usr/bin/env python3
"""v5b preparation: a blind-reader sample of TRAINING-side rows (no gate rows), to measure before changing anything:

  A. v5's abstain targets (both judges said none or related): how many do the documents in fact settle?
     Cells: origin (bioasq, mined) x judge pair (none+none, none+related, related+related).
  B. rows v5 dropped because the judges split: one judge gives the expert / intended answer with a verbatim quote,
     the other says none or related. Are they answerable (then v5b can train on them as answered rows)?
     Cells: origin x the answer (yes, no).
  C. controls: v5's answered targets (yes, no), so the reader cannot assume every item is an abstention candidate
     and so that its agreement with clean targets is known.

B uses the same filters as the v5 pool (train split, no gate contact, no 5-word copy for with-source rows).
Documents are shuffled per item. Output: blind_<k>.jsonl per reader (item, question, documents) and key.json.
"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
DOC = re.compile(r"\[(D\d)\] (.*?)(?=\n\n\[D\d\] |\n\nQuestion: )", re.S)
NEG = ("none", "related")


def grams(text, n=5):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def take(rng, rows, k):
    rows = sorted(rows, key=lambda r: r["rid"])
    return rng.sample(rows, min(k, len(rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mined", default=str(ROOT / "data/processed/v5_mined/main"))
    ap.add_argument("--gate", default=str(ROOT / "data/processed/v5_gate"))
    ap.add_argument("--qwen4_bioasq", default=str(ROOT / "data/processed/v5_bakeoff/qwen4-35b-a3b.jsonl"))
    ap.add_argument("--train", default=str(ROOT / "data/processed/raft_v5/train.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "evaluation_results/v5b/train_audit"))
    ap.add_argument("--readers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=21)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    M, G = Path(a.mined), Path(a.gate)

    # ---- judge labels: mined from the corpus, BioASQ train side from the two judge files
    mined_q, pair_of = {}, {}
    for l in open(M / "corpus/questions.jsonl"):
        q = json.loads(l)
        if q["type"] == "yesno" and "judgements" in q and q["split"] == "train":
            mined_q[q["qid"]] = q
    papers = {}
    for l in open(M / "corpus/papers.jsonl"):
        p = json.loads(l)
        papers[p["pmid"]] = p
    hits, hid = {}, {}
    for l in open(G / "train_hits.jsonl"):
        h = json.loads(l)
        hits[h["idx"]] = h
        hid[h["id"]] = h["idx"]
    bj = [{j["jid"]: j for j in map(json.loads, open(p)) if j.get("parsed")}
          for p in (G / "train_judge.jsonl", Path(a.qwen4_bioasq))]
    binp = {it["jid"]: it for it in map(json.loads, open(G / "train_judge_inputs.jsonl"))}
    gate_pmids, gate_chunks = set(), set()
    for l in open(G / "gate_hits.jsonl"):
        g = json.loads(l)
        gate_pmids.update(str(x) for x in g["pubids"])
        gate_chunks.update((str(h["pmid"]), h["chunk_index"]) for h in g["hits"][:5])

    cells = defaultdict(list)
    # ---- A and C: rows of the v5 training set, documents as trained
    for l in open(a.train):
        r = json.loads(l)
        user = r["messages"][1]["content"]
        docs = [{"id": d, "text": t.strip()} for d, t in DOC.findall(user)]
        assert len(docs) == r["n_docs"], r["id"]
        if r["origin"] == "mined":
            v = mined_q[r["qid"]]["judgements"]["as_retrieved" if r["view"] == "src" else "source_removed"]
            labs = sorted(str(x["label"]) for x in v["labels"].values())
        else:
            jid = f"{hid[r['qid'].split(':', 1)[1]]}:{r['view']}"
            labs = sorted(j[jid]["docs_answer"] for j in bj)
        row = {"rid": r["id"], "origin": r["origin"], "view": r["view"], "target": r["target"],
               "judges": "+".join(labs), "question": r["question"], "documents": docs}
        if r["target"] == "abstain":
            cells[("A", r["origin"], "+".join(labs))].append(row)
        else:
            cells[("C", "v5 target", r["target"])].append(row)

    # ---- B: judges split, the answering judge gives the expert / intended answer with a verbatim quote
    need, bmined = set(), []
    for q in mined_q.values():
        pm = q["source"]["pmid"]
        for view, k in (("as_retrieved", "src"), ("source_removed", "nosrc")):
            v = q["judgements"].get(view)
            if not v or v["target"] is not None:
                continue
            L = list(v["labels"].values())
            if len(L) != 2 or any(x["label"] is None for x in L):
                continue
            ans = [x for x in L if x["label"] in ("yes", "no")]
            neg = [x for x in L if x["label"] in NEG]
            if len(ans) != 1 or len(neg) != 1 or ans[0]["label"] != q["exact_answer"] or not ans[0].get("evidence_quote_verbatim"):
                continue
            docs = [tuple(d) for d in v["docs"]]
            if any(d in gate_chunks or d[0] in gate_pmids for d in docs):
                continue
            if k == "src" and grams(q["question"]) & grams(papers[pm]["abstract"]):
                continue
            bmined.append((q, k, docs, ans[0]["label"], neg[0]["label"]))
            need.update(docs)
    text = {}
    for l in open(M / "corpus/passages.jsonl"):
        p = json.loads(l)
        kk = (p["pmid"], p["chunk_index"])
        if kk in need:
            text[kk] = p["text"]
    for q, k, docs, lab, other in bmined:
        order = docs[:]
        random.Random(f"{a.seed}:{q['qid']}:{k}").shuffle(order)
        cells[("B", "mined", lab)].append({
            "rid": f"{q['qid']}|{k}", "origin": "mined", "view": k, "target": None, "judges": f"{lab}+{other}",
            "question": q["question"], "documents": [{"id": f"D{i + 1}", "text": text[d]} for i, d in enumerate(order)]})
    for jid, it in binp.items():
        h = hits[it["idx"]]
        if set(map(str, h["pubids"])) & gate_pmids:
            continue
        js = [j.get(jid) for j in bj]
        if any(j is None for j in js):
            continue
        ans = [j for j in js if j["docs_answer"] in ("yes", "no")]
        neg = [j for j in js if j["docs_answer"] in NEG]
        if len(ans) != 1 or len(neg) != 1 or ans[0]["docs_answer"] != it["gold"]:
            continue
        docs = [(str(p), c) for p, c in zip(it["pmids"], it["chunk_index"])]
        if any(d in gate_chunks or d[0] in gate_pmids for d in docs):
            continue
        by = {(str(x["pmid"]), x["chunk_index"]): x["text"] for x in h["hits"]}
        ref = dict(zip(it["doc_ids"], docs))
        d = ref.get(ans[0].get("evidence_doc") or "")
        if not d or ans[0].get("evidence_quote", "").strip() not in by[d]:
            continue
        order = docs[:]
        random.Random(f"{a.seed}:{jid}").shuffle(order)
        cells[("B", "bioasq", it["gold"])].append({
            "rid": f"bioasq:{h['id']}|{it['variant']}", "origin": "bioasq", "view": it["variant"], "target": None,
            "judges": f"{it['gold']}+{neg[0]['docs_answer']}", "question": h["question"],
            "documents": [{"id": f"D{i + 1}", "text": by[x]} for i, x in enumerate(order)]})

    quota = {("A", "bioasq", "none+none"): 34, ("A", "bioasq", "none+related"): 26, ("A", "bioasq", "related+related"): 30,
             ("A", "mined", "none+none"): 60, ("A", "mined", "none+related"): 40, ("A", "mined", "related+related"): 20,
             ("B", "bioasq", "yes"): 30, ("B", "bioasq", "no"): 20, ("B", "mined", "yes"): 50, ("B", "mined", "no"): 50,
             ("C", "v5 target", "yes"): 20, ("C", "v5 target", "no"): 20}
    picked = []
    for cell, k in quota.items():
        got = take(rng, cells[cell], k)
        print(f"{cell}: available {len(cells[cell])}, taken {len(got)}")
        picked += [dict(r, cell=list(cell)) for r in got]
    rng.shuffle(picked)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = {"seed": a.seed, "available": {"|".join(c): len(v) for c, v in sorted(cells.items())}, "items": {}}
    per = -(-len(picked) // a.readers)
    for k in range(a.readers):
        part = picked[k * per:(k + 1) * per]
        with open(out / f"blind_{k + 1}.jsonl", "w") as f:
            for i, r in enumerate(part):
                f.write(json.dumps({"item": i, "question": r["question"], "documents": r["documents"]}, ensure_ascii=False) + "\n")
                key["items"][f"{k + 1}:{i}"] = {x: r[x] for x in ("cell", "rid", "origin", "view", "target", "judges")}
        print(f"reader {k + 1}: {len(part)} items, cells {dict(Counter(r['cell'][0] for r in part))}")
    json.dump(key, open(out / "key.json", "w"), indent=1)
    print("available:", key["available"])


if __name__ == "__main__":
    main()
