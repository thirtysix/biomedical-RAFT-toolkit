#!/usr/bin/env python3
"""v5 gate, step 1: prompts for the 600 BioASQ gate questions (08_bioasq_resplit.py), BM25 top 5 in rank order.

Two sets per question:
  gate   the question with its own top 5 (as retrieved)
  swap   the question with ANOTHER gate question's top 5: abstaining is right by construction, with no
         judge involved. The donor shares no expert PMID and no top-20 PMID with the question and no
         content word with it. Off-topic documents, so this is the easy end of abstention; the hard
         end (on-topic documents that do not settle the question) needs the judge or hand labels.

Renderings (system prompt; the user turn is always the training layout):
  train          the v4/v5 training prompt: for v5, v4 and base
  tunedA, tunedB the prompts written for base on PubMedQA (02_build_prompts.py); B was base's better one
  tunedB_strict  B with a stricter abstention rule      } base's prompt frontier: more and less willing
  tunedB_force   B with the abstention rule removed     } to answer than B. Fixed here, before any v5 output.
None of the base prompts was written or tuned on BioASQ.

Outputs (--out, default data/processed/v5_gate/prompts):
  train.jsonl          1,200 rows (gate + swap), generate.py format
  base_frontier.jsonl  4,800 rows (4 base renderings x gate + swap)
  meta.jsonl           per idx: render, set, qidx (row in gate_hits.jsonl), donor (swap), doc refs
idx = 100000 * render + 10000 * set + qidx, so one output file per model holds every arm.
"""
import argparse
import importlib.util
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


bp = mod("bp", ROOT / "scripts/evaluation/retrieval/02_build_prompts.py")
rtg = mod("rtg", ROOT / "scripts/data_prep/raft_targets.py")
ABSTAIN = ("- If no document contains a finding that answers the question, reply only: \"The documents do not "
           "contain enough information to answer this question.\"")
STRICT = ("- Answer only if a document reports a finding about the same intervention or exposure, the same "
          "population and the same outcome as the question. A finding about a related drug, gene, disease or "
          "setting does not answer it, and neither do aims or background statements.\n"
          "- Otherwise, and whenever you are in doubt, reply only: \"The documents do not contain enough "
          "information to answer this question.\"")
FORCE = "- Always give your best \"Yes.\" or \"No.\" answer from the documents; do not decline to answer."
assert ABSTAIN in bp.TUNED_B
SYSTEMS = {"train": bp.SYSTEM, "tunedA": bp.TUNED_A, "tunedB": bp.TUNED_B,
           "tunedB_strict": bp.TUNED_B.replace(ABSTAIN, STRICT), "tunedB_force": bp.TUNED_B.replace(ABSTAIN, FORCE)}
RENDERS = list(SYSTEMS)
SETS = ("gate", "swap")
K = 5


def donors(rows, seed):
    """One donor per question: unrelated by expert PMIDs, retrieved PMIDs and question words; each used once
    where possible."""
    rng = random.Random(seed)
    pm = [set(map(str, r["pubids"])) | {str(h["pmid"]) for h in r["hits"]} for r in rows]
    qw = [rtg._content_words(r["question"]) for r in rows]
    ok = lambda i, j: i != j and not (pm[i] & pm[j]) and not (qw[i] & qw[j])  # noqa: E731
    order = list(range(len(rows)))
    rng.shuffle(order)
    free, out = set(order), {}
    for i in order:
        cand = [j for j in order if j in free and ok(i, j)] or [j for j in order if ok(i, j)]
        out[i] = cand[0]
        free.discard(cand[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hits", default=str(ROOT / "data/processed/v5_gate/gate_hits.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/processed/v5_gate/prompts"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.hits)]
    assert [r["idx"] for r in rows] == list(range(len(rows)))
    don = donors(rows, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {"train": open(out / "train.jsonl", "w"), "base": open(out / "base_frontier.jsonl", "w")}
    n = {"train": 0, "base": 0}
    with open(out / "meta.jsonl", "w") as fm:
        for ri, render in enumerate(RENDERS):
            for si, s in enumerate(SETS):
                for q in rows:
                    src = q if s == "gate" else rows[don[q["idx"]]]
                    hits = src["hits"][:K]
                    body = "\n\n".join(f"[D{i + 1}] {h['text']}" for i, h in enumerate(hits))
                    idx = 100000 * ri + 10000 * si + q["idx"]
                    key = "train" if render == "train" else "base"
                    files[key].write(json.dumps({
                        "idx": idx, "source": "bioasq", "has_oracle": s == "gate",
                        "messages": [{"role": "system", "content": SYSTEMS[render]},
                                     {"role": "user", "content": f"Documents:\n{body}\n\nQuestion: {q['question']}"}]}) + "\n")
                    n[key] += 1
                    fm.write(json.dumps({
                        "idx": idx, "render": render, "set": s, "qidx": q["idx"],
                        "donor": None if s == "gate" else src["idx"],
                        "docs": [[str(h["pmid"]), h["chunk_index"]] for h in hits],
                        "sections": [h.get("section") for h in hits]}) + "\n")
    for f in files.values():
        f.close()
    used = list(don.values())
    print(json.dumps({"questions": len(rows), "rows": n, "donors_used_once": len(set(used)) == len(used),
                      "renders": RENDERS}))


if __name__ == "__main__":
    main()
