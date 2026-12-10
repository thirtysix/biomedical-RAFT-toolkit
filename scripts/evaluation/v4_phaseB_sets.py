#!/usr/bin/env python3
"""v4 audit phase B: three counterfactual test sets (2026-12-09). See evaluation_results/v4/audit/NOTES.md.

"Unseen" = a document text that never occurs in the 30k rows v4 trained on (runs/v4/data/train_30000.npz).
Pool of unseen texts: every PubMedQA context (pqa_labeled + pqa_artificial + pqa_unlabeled, joined as in 02)
and every document text in raft_final_v4, minus texts in the training sample. All pool texts have the same
style as the test documents (PubMedQA abstracts without the conclusion section).

  novel     subset1k rows; every distractor replaced by an unseen doc from the question's BM25 top-200 whose
            question-word overlap is closest to the replaced doc's. Labels, positions, oracle, targets
            unchanged. Tests the familiarity shortcut (92% of test distractors were seen in training).
  hard_neg  500 no-oracle + 500 oracle test rows; distractors = the most question-similar unseen docs (BM25
            rank order), skipping: >70% head-word overlap with any oracle text of this question (02/04 rule),
            and PubMedQA contexts whose own question is near-identical to this one (content-word Jaccard >= 0.5),
            which could genuinely answer it. Tests whether abstention is more than a lexical threshold.
  expert    every pqa_labeled question (expert labels) that is NOT in the 30k training sample, in its v4 layout
            (train-split rows outside the sample, validation, test). Gold = pqa_labeled final_decision.

Per set under --out/<set>/: test/ (datasets.save_to_disk; score_arms.py --data), prompts.jsonl
(generate.py --prompts; idx = row in test/), meta.jsonl (source split + row, swaps), summary.json.
"""
import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import Dataset, load_from_disk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "data_prep"))
from raft_targets import _content_words  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "data/processed/raft_final_v4"))
ap.add_argument("--sample", default=str(ROOT / "runs/v4/data/train_30000.npz"))
ap.add_argument("--subset", default=str(ROOT / "evaluation_results/eval11k_inputs/subset1k_idx.json"))
ap.add_argument("--pqa_raw", default=str(ROOT / "data/raw/pubmedqa"))
ap.add_argument("--out", default=str(ROOT / "data/processed/v4_audit"))
ap.add_argument("--top_k", type=int, default=200)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--sets", default="novel,hard_neg,expert")
ap.add_argument("--hard_max_chars", type=int, default=2400,
                help="hard_neg candidates longer than this are skipped (original distractors: p99 2,362 chars). "
                     "Without it BM25's top hits skew long (p99 6,708) and 2 prompts passed vLLM's 8,192 limit (job 3805486)")
a = ap.parse_args()
rng = random.Random(a.seed)
out = Path(a.out)


def norm(q):
    return re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()


def head(t):
    return set(t.lower().split()[:50])


def too_close(t, heads):
    w = head(t)
    return any(len(h & w) / max(len(h), 1) > 0.7 for h in heads)


def user_msg(docs, question):
    body = "\n\n".join(f"[{d['id']}] {d['text']}" for d in docs)
    return f"Documents:\n{body}\n\nQuestion: {question}"


def ov(q, t):
    return len(q & _content_words(t)) / max(len(q), 1)


dd = load_from_disk(a.data)
idx = np.load(a.sample)["row_idx"]
sample_rows = set(int(i) for i in idx)
train = dd["train"]
seen = set()
for docs in train.select(sorted(sample_rows))["documents"]:
    seen.update(d["text"] for d in docs)
print(f"seen texts in 30k sample: {len(seen)}")

# Raw PubMedQA contexts -> their questions (and expert labels)
ctx_q = defaultdict(set)
q_oracles = defaultdict(set)
expert = {}
for sub in ("pqa_labeled", "pqa_artificial", "pqa_unlabeled"):
    p = Path(a.pqa_raw) / sub
    if not p.exists():
        continue
    for split in load_from_disk(str(p)).values():
        for ex in split:
            t = " ".join(ex["context"]["contexts"])
            ctx_q[t].add(ex["question"])
            q_oracles[norm(ex["question"])].add(t)
            if sub == "pqa_labeled":
                expert[norm(ex["question"])] = ex["final_decision"]
pool = set(ctx_q)
for s in dd.values():
    for docs in s["documents"]:
        pool.update(d["text"] for d in docs)
pool = [t for t in pool if t not in seen and t.strip()]
print(f"unseen pool: {len(pool)} texts")

import bm25s  # noqa: E402
import Stemmer  # noqa: E402
stem = Stemmer.Stemmer("english")
bm = bm25s.BM25()
bm.index(bm25s.tokenize(pool, stemmer=stem, show_progress=False), show_progress=False)

test = dd["test"].to_list()
sub1k = json.load(open(a.subset))
no_or = [i for i, r in enumerate(test) if not r["has_oracle"]]
yes_or = [i for i, r in enumerate(test) if r["has_oracle"]]
hard_idx = sorted(rng.sample(no_or, 500) + rng.sample(yes_or, 500))
need = sorted(set(sub1k) | set(hard_idx))
res, _ = bm.retrieve(bm25s.tokenize([test[i]["question"] for i in need], stemmer=stem, show_progress=False),
                     k=a.top_k, n_threads=a.threads, show_progress=False)
hits = dict(zip(need, res))


def candidates(i, max_chars=None):
    r = test[i]
    q = _content_words(r["question"])
    heads = [head(t) for t in q_oracles.get(norm(r["question"]), set())]
    heads += [head(d["text"]) for d in r["documents"] if d["is_oracle"]]
    have = {d["text"] for d in r["documents"]}
    outc = []
    for k in hits[i].tolist():
        t = pool[k]
        if t in have or too_close(t, heads) or (max_chars and len(t) > max_chars):
            continue
        qs = ctx_q.get(t, ())
        if any(len(q & _content_words(x)) / max(len(q | _content_words(x)), 1) >= 0.5 for x in qs):
            continue
        outc.append((t, ov(q, t)))
    return outc


def rebuild(r, docs):
    msgs = [dict(m) for m in r["messages"]]
    msgs[1]["content"] = user_msg(docs, r["question"])
    return dict(r, documents=docs, messages=msgs)


def save(name, rows, metas, summary):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(rows, features=dd["test"].features).save_to_disk(str(d / "test"))
    with open(d / "prompts.jsonl", "w") as f:
        for j, r in enumerate(rows):
            f.write(json.dumps({"idx": j, "has_oracle": r["has_oracle"], "source": r["source"],
                                "messages": r["messages"][:-1]}) + "\n")
    with open(d / "meta.jsonl", "w") as f:
        for m in metas:
            f.write(json.dumps(m) + "\n")
    (d / "summary.json").write_text(json.dumps(summary, indent=1))
    print(name, json.dumps(summary))


def overlap_stats(rows):
    o = [ov(_content_words(r["question"]), d["text"]) for r in rows for d in r["documents"] if not d["is_oracle"]]
    return round(float(np.mean(o)), 4)


# novel
SETS = a.sets.split(",")
rows, metas, short = [], [], 0
for i in (sub1k if "novel" in SETS else []):
    r = test[i]
    q = _content_words(r["question"])
    cands = candidates(i)
    docs = []
    for d in r["documents"]:
        if d["is_oracle"]:
            docs.append(dict(d))
            continue
        target = ov(q, d["text"])
        if not cands:
            short += 1
            docs.append(dict(d))
            continue
        j = min(range(len(cands)), key=lambda c: abs(cands[c][1] - target))
        t, _o = cands.pop(j)
        docs.append({"id": d["id"], "is_oracle": False, "text": t})
    rows.append(rebuild(r, docs))
    metas.append({"set": "novel", "test_idx": i})
orig_rows = [test[i] for i in sub1k]
if "novel" in SETS:
  save("novel", rows, metas, {"rows": len(rows), "distractors_not_replaced": short,
                            "distractors_seen_in_training": sum(d["text"] in seen for r in rows for d in r["documents"] if not d["is_oracle"]),
                            "mean_q_overlap_distractors_new": overlap_stats(rows),
                            "mean_q_overlap_distractors_orig": overlap_stats(orig_rows)})

# hard_neg
rows, metas, short = [], [], 0
for i in (hard_idx if "hard_neg" in SETS else []):
    r = test[i]
    cands = candidates(i, a.hard_max_chars)
    docs = []
    for d in r["documents"]:
        if d["is_oracle"]:
            docs.append(dict(d))
        elif cands:
            docs.append({"id": d["id"], "is_oracle": False, "text": cands.pop(0)[0]})
        else:
            short += 1
            docs.append(dict(d))
    rows.append(rebuild(r, docs))
    metas.append({"set": "hard_neg", "test_idx": i})
orig_rows = [test[i] for i in hard_idx]


def lex_auc(rs):
    from sklearn.metrics import roc_auc_score
    y = [int(r["has_oracle"]) for r in rs]
    s = [max(ov(_content_words(r["question"]), d["text"]) for d in r["documents"]) for r in rs]
    return round(float(roc_auc_score(y, s)), 4)


if "hard_neg" in SETS:
  save("hard_neg", rows, metas, {"rows": len(rows), "no_oracle": 500, "distractors_not_replaced": short,
                               "mean_q_overlap_distractors_new": overlap_stats(rows),
                               "mean_q_overlap_distractors_orig": overlap_stats(orig_rows),
                               "lexical_auc_has_oracle_new": lex_auc(rows),
                               "lexical_auc_has_oracle_orig": lex_auc(orig_rows)})

# expert
rows, metas = [], []
for split in (("train", "validation", "test") if "expert" in SETS else ()):
    s = dd[split]
    qs = s["question"]
    for j, q in enumerate(qs):
        if norm(q) not in expert or (split == "train" and j in sample_rows):
            continue
        r = s[j]
        r = dict(r, final_decision=expert[norm(q)])
        rows.append(r)
        metas.append({"set": "expert", "split": split, "row": j, "gold": expert[norm(q)]})
if "expert" in SETS:
  lab = [m["gold"] for m, r in zip(metas, rows) if r["has_oracle"]]
  save("expert", rows, metas, {"rows": len(rows), "has_oracle": sum(r["has_oracle"] for r in rows),
                             "gold_among_oracle_rows": {g: lab.count(g) for g in ("yes", "no", "maybe")}})
