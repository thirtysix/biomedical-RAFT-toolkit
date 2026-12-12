#!/usr/bin/env python3
"""v5 training pool: apply the filters fixed on 2026-12-11 (runs/v5/NOTES.md) to the mined corpus and count
what survives each one. Output is a pool of candidate rows (one per question and view), not the training
file: the label mix, the cap on source rows and the document shuffle are applied by the row builder.

Filters, in order, per (question, view):
  1. train split of the corpus (by source paper)
  2. every judge gave a label and they agree on a target: yes | no | abstain (related or none)
  3. a yes/no target equals the miner's intended answer (a judge answering against the miner after the
     source is removed has mostly read a finding about another entity)
  4. no contact with the gate: none of the 5 documents is a top-5 chunk of a gate question or a chunk of a
     paper the BioASQ experts listed for a gate question
  5. as-retrieved rows only: the question does not copy 5 or more consecutive words of the abstract
Pool rows: {qid, view, target, intended, docs, evidence, evidence_quote, has_source, stratum, question}
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TOK = re.compile(r"[a-z0-9]+")


def grams(text, n=5):
    t = TOK.findall(text.lower())
    return {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data/processed/v5_mined/main"))
    ap.add_argument("--gate_hits", default=str(ROOT / "data/processed/v5_gate/gate_hits.jsonl"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--v5b", action="store_true",
                    help="also keep rows where the judges split (marked split: true); writes pool_<split>_v5b.jsonl")
    a = ap.parse_args()
    c = Path(a.dir) / "corpus"
    papers = {}
    for l in open(c / "papers.jsonl"):
        p = json.loads(l)
        papers[p["pmid"]] = p
    gate_chunks, gate_pmids = set(), set()
    for l in open(a.gate_hits):
        g = json.loads(l)
        gate_pmids.update(str(x) for x in g["pubids"])
        gate_chunks.update((str(h["pmid"]), h["chunk_index"]) for h in g["hits"][:5])

    n, pool, gcache = Counter(), [], {}
    for l in open(c / "questions.jsonl"):
        q = json.loads(l)
        if q["type"] != "yesno" or "judgements" not in q:
            continue
        pm = q["source"]["pmid"]
        intended = q["exact_answer"] if q["exact_answer"] in ("yes", "no") else None
        for view in ("as_retrieved", "source_removed"):
            v = q["judgements"].get(view)
            if not v:
                continue
            k = "src" if view == "as_retrieved" else "nosrc"
            n[f"{k} 0 all"] += 1
            if q["split"] != a.split:
                continue
            n[f"{k} 1 {a.split} split"] += 1
            labs = sorted(str(x["label"]) for x in v["labels"].values())
            split_ev = None
            if any(x["label"] is None for x in v["labels"].values()) or v["target"] is None:
                # v5b (--v5b): the judges split, one gives the intended answer with a verbatim quote, the other
                # says none or related. v5 dropped these; kept here, marked "split", for 12 to use or not.
                ans = [x for x in v["labels"].values() if x["label"] in ("yes", "no")]
                neg = [x for x in v["labels"].values() if x["label"] in ("none", "related")]
                if (a.v5b and len(v["labels"]) == 2 and len(ans) == 1 and len(neg) == 1
                        and ans[0]["label"] == intended and ans[0].get("evidence_quote_verbatim")):
                    split_ev = ans[0]
                    n[f"{k} 2b judges split, one gives the intended answer"] += 1
                else:
                    n[f"{k} x judges differ, mixed or unparsed"] += 1
                    continue
            else:
                n[f"{k} 2 judges agree on a target"] += 1
            t = split_ev["label"] if split_ev else v["target"]
            if t in ("yes", "no") and t != intended:
                n[f"{k} x target {t} against intended {intended}"] += 1
                continue
            n[f"{k} 3 yes/no equals intended"] += 1
            docs = [tuple(d) for d in v["docs"]]
            if any(d in gate_chunks or d[0] in gate_pmids for d in docs):
                n[f"{k} x gate contact"] += 1
                continue
            n[f"{k} 4 no gate contact"] += 1
            if k == "src":
                if pm not in gcache:
                    gcache = {pm: grams(papers[pm]["abstract"])}
                if grams(q["question"]) & gcache[pm]:
                    n[f"{k} x question copies 5+ words"] += 1
                    continue
                n[f"{k} 5 no 5-word copy"] += 1
            # evidence: first judge whose quote is verbatim (the judges agree on the target, not always on the sentence)
            ev = split_ev or next((x for x in v["labels"].values() if x.get("evidence_quote_verbatim")), None)
            if t in ("yes", "no") and ev is None:
                n[f"{k} x no verbatim evidence quote"] += 1
                continue
            n[f"{k} pool:{t}" + (" (split)" if split_ev else "")] += 1
            pool.append({"qid": q["qid"], "view": k, "target": t, "intended": intended, "docs": v["docs"],
                         "judges": "+".join(labs), "split": bool(split_ev),
                         "evidence": ev["evidence"] if ev and t != "abstain" else None,
                         "evidence_quote": ev["evidence_quote"] if ev and t != "abstain" else "",
                         "has_source": any(d[0] == pm for d in docs), "stratum": papers[pm].get("stratum"),
                         "question": q["question"]})
    tag = f"{a.split}_v5b" if a.v5b else a.split
    out = Path(a.dir) / f"pool_{tag}.jsonl"
    with open(out, "w") as f:
        for r in pool:
            f.write(json.dumps(r) + "\n")
    for key in sorted(n):
        print(f"{key:55s} {n[key]:>7}")
    tot = Counter(r["target"] for r in pool)
    ans = tot["yes"] + tot["no"]
    print(f"\npool {len(pool)} rows from {len({r['qid'] for r in pool})} questions; "
          f"'no' share of answered {100 * tot['no'] / max(ans, 1):.1f}%; abstain share {100 * tot['abstain'] / max(len(pool), 1):.1f}%")
    print("by view and stratum:", dict(sorted(Counter(f"{r['view']}:{r['stratum']}:{r['target']}" for r in pool).items())))
    (Path(a.dir) / f"pool_{tag}_funnel.json").write_text(json.dumps(dict(sorted(n.items())), indent=1))


if __name__ == "__main__":
    main()
