#!/usr/bin/env python3
"""Real-retrieval eval, step 2: turn BM25 hits into prompts in generate.py's format.

Top 5 chunks in rank order become D1..D5 (the runner keeps 5, no PMID dedup). Three renderings,
same system prompt (the training one, which serve_api_gguf.py also uses in RAFT format):
  train  : "[Dn] <chunk text>"                                   (training layout)
  deploy : "[Dn] Title: <title> (<year>)\nContent: <text[:500]>"  (raft-local.ts convertToRAFTDocuments)
  deploy_notitle : "[Dn] Content: <text[:500]>"  (the 500-char cut alone: PubMedQA questions are
           rewritten titles, so a shown title states the answer; median question-title overlap 0.93)
  train_tunedA / train_tunedB : the train layout with a system prompt written for BASE (eval-traps #11:
           base on v4's training prompt is not a fair comparator for yes/no). A asks for an opening
           "Yes."/"No."/"Maybe." and a fixed abstention sentence; B adds a worked format example.
           Run for base only; 03_score.py compares them with v4 on the train rendering.

Writes <outdir>/<render>/prompts.jsonl and <outdir>/meta.jsonl (per idx: which Dn come from the
question's source paper, their sections, gold decision).
"""
import argparse
import json
from pathlib import Path

SYSTEM = ("You are a biomedical research assistant. Answer questions based ONLY on the provided documents. "
          "Cite sources using document IDs like [D1], [D2], etc. Use ##begin_quote## and ##end_quote## to mark "
          "verbatim quotes from documents. If the documents don't contain enough information to answer the "
          "question, clearly state that.")
TUNED_A = ("You are a biomedical research assistant. Answer the yes/no research question using ONLY the "
           "provided documents.\n"
           "- Begin your answer with exactly one word: \"Yes.\", \"No.\" or \"Maybe.\" (use \"Maybe.\" only when the "
           "documents give mixed evidence).\n"
           "- Then explain in 2-4 sentences, citing documents by ID like [D1], [D2], and quoting the key finding "
           "verbatim between ##begin_quote## and ##end_quote##.\n"
           "- Base the decision on what the studies found (results, conclusions), not on their aims or background.\n"
           "- If no document contains a finding that answers the question, reply only: \"The documents do not "
           "contain enough information to answer this question.\"")
TUNED_B = TUNED_A + (
    "\n\nExample of the expected format:\n"
    "No. In the trial reported in [D2], ##begin_quote##mortality did not differ between the two groups "
    "(12% vs 13%, p=0.71)##end_quote##, so the intervention did not reduce mortality.")
SYSTEMS = {"train": SYSTEM, "deploy": SYSTEM, "deploy_notitle": SYSTEM,
           "train_tunedA": TUNED_A, "train_tunedB": TUNED_B}
K = 5
RENDERS = ("train", "deploy", "deploy_notitle", "train_tunedA", "train_tunedB")
BASE_ONLY = ("train_tunedA", "train_tunedB")   # v4 counterpart for scoring: train


def render(hit, how):
    if how.startswith("train"):
        return hit["text"]
    if how == "deploy_notitle":
        return f"Content: {hit['text'][:500]}"
    year = hit.get("pub_year") or "n.d."
    return f"Title: {hit.get('title') or 'N/A'} ({year})\nContent: {hit['text'][:500]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hits", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    out = Path(args.outdir)
    files = {h: open(out / h / "prompts.jsonl", "w") for h in RENDERS
             if (out / h).mkdir(parents=True, exist_ok=True) or True}
    with open(out / "meta.jsonl", "w") as fm:
        for line in open(args.hits):
            r = json.loads(line)
            hits = r["hits"][:K]
            src = [f"D{i+1}" for i, h in enumerate(hits) if str(h["pmid"]) == r["pubid"]]
            fm.write(json.dumps({
                "idx": r["idx"], "pubid": r["pubid"], "final_decision": r["final_decision"],
                "source_ids": src, "has_source": bool(src),
                "doc_ids": [f"D{i+1}" for i in range(len(hits))],
                "pmids": [str(h["pmid"]) for h in hits],
                "sections": [h.get("section") for h in hits]}) + "\n")
            for how, f in files.items():
                body = "\n\n".join(f"[D{i+1}] {render(h, how)}" for i, h in enumerate(hits))
                f.write(json.dumps({
                    "idx": r["idx"], "has_oracle": bool(src), "source": "pubmedqa",
                    "messages": [{"role": "system", "content": SYSTEMS[how]},
                                 {"role": "user", "content": f"Documents:\n{body}\n\nQuestion: {r['question']}"}]}) + "\n")
    for f in files.values():
        f.close()


if __name__ == "__main__":
    main()
