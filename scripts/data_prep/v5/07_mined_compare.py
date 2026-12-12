#!/usr/bin/env python3
"""v5 mined questions, step 3: do mined questions behave like expert questions under real retrieval?

Question sets, each as (judge inputs with src/nosrc variants, judge outputs) from 02_judge_inputs.py +
judge.py, all with the same retriever (BM25, top 5), judge model and judge prompt:
  mined_*        questions mined from PubMed abstracts (one directory per pilot, --mined name=dir)
  bioasq_gate    the 600 expert-written yes/no questions of the v5 gate (the target)
  pubmedqa       20k PubMedQA train questions (title-shaped: the known-bad reference)
The comparison can fail: mined questions that echo their source the way PubMedQA questions do land on
the pubmedqa column.

Views per set:
  as retrieved   the top 5 a user would get (src item when the source paper is in the top 5, else nosrc)
  source removed the top 5 after dropping every chunk of the source paper(s): do OTHER papers answer it?
                 A question only its own paper can answer is not a literature question.
"Source" = the paper the question was mined from / the PubMedQA paper / any expert-listed BioASQ paper
(lists are not exhaustive, so BioASQ's source figures are lower bounds on "a known answering paper").

Overlap is the v4 audit's measure, |content words of question & chunk| / |content words of question|.
(The first version of this script, asis inputs for 141 BioASQ + the PubMedQA test rows: commit bca3c3f.)
"""
import argparse
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("raft_targets", ROOT / "scripts/data_prep/raft_targets.py")
rtg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rtg)
cw = rtg._content_words

DOC = re.compile(r"\[(D\d+)\] (.*?)(?=\n\n\[D\d+\] |\n\nQuestion: )", re.S)
REFS = {
    "bioasq_gate": ("data/processed/v5_gate/gate_judge_inputs.jsonl", "data/processed/v5_gate/gate_judge.jsonl"),
    "pubmedqa": ("data/processed/v5_judge/train20k.jsonl", "data/processed/v5_judge/Qwen3-32B-FP8_v2_nothink.jsonl"),
}
ANSWERED = ("yes", "no", "mixed")


def load(inputs, outputs):
    """{idx: {variant: row}}"""
    judged = {}
    for l in open(ROOT / outputs):
        j = json.loads(l)
        if j.get("parsed"):
            judged[j["jid"]] = j
    out = {}
    for l in open(ROOT / inputs):
        r = json.loads(l)
        if r["jid"] not in judged:
            continue
        user = r["messages"][1]["content"]
        docs = dict(DOC.findall(user))
        if not docs:
            continue
        q = user.rsplit("\n\nQuestion: ", 1)[1]
        qw = cw(q)
        ov = {d: len(qw & cw(t)) / max(len(qw), 1) for d, t in docs.items()}
        out.setdefault(r["idx"], {})[r["variant"]] = {
            "q": q, "gold": r.get("gold") or "", "src": set(r.get("source_ids") or []), "ov": ov,
            "judge": judged[r["jid"]]["docs_answer"], "ev": judged[r["jid"]].get("evidence_doc", "")}
    return out


def pct(x, n):
    return round(100 * x / n, 1) if n else None


def summarise(rows):
    n = len(rows)
    o = {"n": n}
    wl = sorted(len(r["q"].split()) for r in rows)
    o["question_words_median"] = wl[n // 2]
    o["source_in_top5_pct"] = pct(sum(bool(r["src"]) for r in rows), n)
    jc = Counter(r["judge"] for r in rows)
    for c in ("yes", "no", "related", "none"):
        o[f"judge_{c}_pct"] = pct(jc[c], n)
    y = np.array([r["judge"] in ANSWERED for r in rows])
    o["judge_answerable_pct"] = pct(int(y.sum()), n)
    lab = [r for r in rows if r["gold"] in ("yes", "no")]
    o["label_yes_pct"] = pct(sum(r["gold"] == "yes" for r in lab), len(lab))
    both = [r for r in lab if r["judge"] in ("yes", "no")]
    o["judge_agrees_with_label_pct"] = pct(sum(r["judge"] == r["gold"] for r in both), len(both))
    for g in ("yes", "no"):
        gg = [r for r in both if r["gold"] == g]
        o[f"judge_agrees_label_{g}_pct"] = pct(sum(r["judge"] == g for r in gg), len(gg))
    ans = [r for r in rows if r["judge"] in ANSWERED]
    o["answer_from_source_pct_of_answerable"] = pct(sum(r["ev"] in r["src"] for r in ans), len(ans))
    mx = np.array([max(r["ov"].values()) for r in rows])
    so = [max(r["ov"][d] for d in r["src"]) for r in rows if r["src"]]
    no = [max((v for d, v in r["ov"].items() if d not in r["src"]), default=np.nan) for r in rows]
    o["overlap_best_source_chunk_median"] = round(float(np.median(so)), 3) if so else None
    o["overlap_best_other_chunk_median"] = round(float(np.nanmedian(no)), 3)
    o["auc_answerable_from_max_overlap"] = round(float(roc_auc_score(y, mx)), 3) if 0 < y.sum() < n else None
    return o


def table(res, view, cols):
    keys = list(res[cols[0]][view])
    print(f"\n### {view}\n| metric | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
    for k in keys:
        print(f"| {k} | " + " | ".join(str(res[c][view].get(k)) for c in cols) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mined", nargs="+", default=["mined_random=data/processed/v5_mined/pilot_short",
                                                   "mined_review=data/processed/v5_mined/pilot_review"],
                    help="name=dir; dir holds judge_inputs_src_nosrc.jsonl and judge_src_nosrc.jsonl")
    ap.add_argument("--out", default=str(ROOT / "data/processed/v5_mined/compare_src_nosrc.json"))
    a = ap.parse_args()
    sets = {}
    for m in a.mined:
        name, d = m.split("=")
        sets[name] = (f"{d}/judge_inputs_src_nosrc.jsonl", f"{d}/judge_src_nosrc.jsonl")
    sets.update(REFS)
    res = {}
    for name, (i, o) in sets.items():
        by = load(i, o)
        asis = [v.get("src") or v.get("nosrc") for v in by.values()]
        nosrc = [v["nosrc"] for v in by.values() if "nosrc" in v]
        had = [v["nosrc"] for v in by.values() if "nosrc" in v and "src" in v]
        res[name] = {"as retrieved": summarise([r for r in asis if r]),
                     "source removed": summarise(nosrc),
                     "source removed, questions whose source was in the top 5": summarise(had)}
    cols = list(sets)
    for view in res[cols[0]]:
        table(res, view, cols)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
