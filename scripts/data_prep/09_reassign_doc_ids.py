#!/usr/bin/env python3
"""v4 data: remove the doc-ID and doc-count giveaways from an existing RAFT dataset,
keeping every row's question, split, oracle and target wording.

The v3 data leaked has_oracle and the oracle's identity (found 2026-12-08, confirmed by
the leak test 2026-12-09, commit 641bc38): 02/04_convert_* assigned D1..Dn before
random.shuffle(documents) and never reassigned them, so the oracle was always D1, and
oracle rows always had 5 documents (oracle + 4 distractors), no-oracle rows 4. v3 main30k
learned "answer iff D1 is relevant" and scored 20.0 once the oracle was not D1.

Per row (seeded by split and row index):
  1. draw n ~ uniform{3,4,5,6} independent of has_oracle;
  2. keep n - has_oracle distractors: a random subset of the row's 4 BM25 distractors, or
     all 4 plus the next BM25 hits for the question from the pool the v3 distractors came
     from (every document text in the dataset; skip >70% word overlap with the question's
     oracle text, as 02/04 did, and texts already in the row);
  3. shuffle the list, then label D1..Dn in list order;
  4. rebuild the user turn; oracle targets get the oracle's new label, no-oracle targets
     are rewritten with the new label list (raft_targets.no_oracle_target).

Rows are rewritten in place rather than rebuilt through 02-06 so the test split keeps the
10,895 eval11k questions (a rebuild redraws the oracle coin, distractors and splits).

Usage:
  OMP_NUM_THREADS=8 venv/bin/python scripts/data_prep/09_reassign_doc_ids.py \
      --input data/processed/raft_final_v3 --output data/processed/raft_final_v4
Then: scripts/data_prep/audit_surface_features.py --data data/processed/raft_final_v4
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from datasets import DatasetDict, load_from_disk

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from raft_targets import _content_words, check_target, no_oracle_target  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts" / "evaluation" / "eval11k"))
from metrics import is_idk  # noqa: E402

_spec = importlib.util.spec_from_file_location("rewrite08", HERE / "08_rewrite_targets.py")
rewrite08 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rewrite08)

DATA_VERSION = "v4"
SPLIT_IDS = {"train": 0, "validation": 1, "test": 2}
CITE_RE = re.compile(r"\[(D\d+)\]")
N_MIN, N_MAX, N_BASE_DISTRACTORS = 3, 6, 4


QUOTE_SPAN = re.compile(r"(##begin_quote##.*?##end_quote##)", re.S)


def citations(answer):
    """[Dn] citations outside quotes (a quote can hold e.g. "[D6]-hydroquinone")."""
    return set(CITE_RE.findall(QUOTE_SPAN.sub("", answer)))


def remap_citation(answer, old, new):
    """Replace [old] with [new] outside quotes; quotes stay verbatim."""
    parts = QUOTE_SPAN.split(answer)
    return "".join(p if k % 2 else p.replace(f"[{old}]", f"[{new}]") for k, p in enumerate(parts))


def user_msg(docs, question):
    body = "\n\n".join(f"[{d['id']}] {d['text']}" for d in docs)
    return f"Documents:\n{body}\n\nQuestion: {question}"


def head_words(text):
    return set(text.lower().split()[:50])


def too_close(text, oracle_heads):
    w = head_words(text)
    return any(len(o & w) / max(len(o), 1) > 0.7 for o in oracle_heads)


def plan_row(row, split, i, seed):
    """Draw n and the distractor subset; return (n, kept_distractors, extra_needed)."""
    rng = random.Random(f"{seed}-{split}-{i}")
    n = rng.randint(N_MIN, N_MAX)
    dist = [d for d in row["documents"] if not d["is_oracle"]]
    assert len(dist) == N_BASE_DISTRACTORS, (split, i, len(dist))
    k = n - int(row["has_oracle"])
    if k <= len(dist):
        return n, rng.sample(dist, k), 0, rng
    return n, list(dist), k - len(dist), rng


def oracle_texts_for(row, pqa, bioasq):
    """Every source text that could be this question's oracle (for the overlap filter)."""
    if row["has_oracle"]:
        return [d["text"] for d in row["documents"] if d["is_oracle"]]
    src = pqa if row["source"] == "pubmedqa" else bioasq
    return [" ".join(c["contexts"]) for c in src.get(row["question"], [])]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", default=str(ROOT / "data/processed/raft_final_v3"))
    ap.add_argument("--output", default=str(ROOT / "data/processed/raft_final_v4"))
    ap.add_argument("--pubmedqa_raw", default=str(ROOT / "data/raw/pubmedqa"))
    ap.add_argument("--bioasq_raw", default=str(ROOT / "data/raw/bioasq/bioasq_processed.json"))
    ap.add_argument("--bioasq_json", default=str(ROOT / "data/raw/bioasq/BioASQ-training14b/trainining14b.json"))
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--top_k", type=int, default=200)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max_rows", type=int, default=None, help="per split, for a quick look")
    a = ap.parse_args()

    ds = load_from_disk(a.input)
    if a.max_rows:
        ds = DatasetDict({s: d.select(range(min(a.max_rows, len(d)))) for s, d in ds.items()})

    # Pass 1: preconditions and plans.
    plans, requests = {}, []
    stats = defaultdict(Counter)
    for split, data in ds.items():
        rows = data.to_list()
        for i, r in enumerate(rows):
            assert r["messages"][1]["content"] == user_msg(r["documents"], r["question"]), (split, i)
            assert r["messages"][2]["content"] == r["answer"], (split, i)
            if r["has_oracle"]:
                cites = citations(r["answer"])
                assert cites == set(r["oracle_ids"]) and len(r["oracle_ids"]) == 1, (split, i, cites)
            n, kept, extra, rng = plan_row(r, split, i, a.seed)
            plans[(split, i)] = [r, n, kept, extra, rng]
            if extra:
                requests.append((split, i))
            stats[split][f"extra_needed_{extra}"] += 1
        print(f"{split}: {len(rows)} rows, {sum(1 for s, _ in requests if s == split)} need extra distractors")

    # Pass 2: extra distractors, by BM25 on the question, from the same pool the v3
    # distractors came from. 02/04 fell back to "within-dataset retrieval" (no index at build
    # time): 921 of 1,200 sampled v3 test distractors are another row's oracle text, 32 are in
    # data/distractor_index. So the pool is every distinct document text in the dataset.
    # Train rows never get a validation/test oracle text as an added distractor.
    if requests:
        import bm25s
        import Stemmer
        t0 = time.time()
        print("Loading raw sources (oracle texts for no-oracle rows)...")
        pqa = rewrite08.load_pubmedqa(Path(a.pubmedqa_raw))
        bioasq = rewrite08.load_bioasq(Path(a.bioasq_raw), Path(a.bioasq_json))
        pool, held_out_oracles = {}, set()
        for split, data in ds.items():
            for docs in data["documents"]:
                for d in docs:
                    pool.setdefault(d["text"], len(pool))
                    if split != "train" and d["is_oracle"]:
                        held_out_oracles.add(d["text"])
        pool = list(pool)
        print(f"pool: {len(pool)} distinct texts; building bm25s index ({time.time() - t0:.0f}s)")
        stemmer = Stemmer.Stemmer("english")
        bm25 = bm25s.BM25()
        bm25.index(bm25s.tokenize(pool, stemmer=stemmer, show_progress=False), show_progress=False)
        queries = [plans[k][0]["question"] for k in requests]
        results, _ = bm25.retrieve(bm25s.tokenize(queries, stemmer=stemmer, show_progress=False),
                                   k=a.top_k, n_threads=a.threads, show_progress=False)
        print(f"retrieved for {len(requests)} rows ({time.time() - t0:.0f}s)")
        for (split, i), hits in zip(requests, results):
            r, n, kept, extra, rng = plans[(split, i)]
            heads = [head_words(t) for t in oracle_texts_for(r, pqa, bioasq)]
            if not heads:
                stats[split]["no_oracle_text_found"] += 1
            have = {d["text"] for d in r["documents"]}
            q = _content_words(r["question"])
            ov = lambda t: len(q & _content_words(t)) / max(len(q), 1)  # noqa: E731
            cands, seen_existing = [], 0
            for rank, idx in enumerate(hits.tolist()):
                text = pool[idx]
                if text in have:
                    seen_existing += 1
                    continue
                if too_close(text, heads) or (split == "train" and text in held_out_oracles):
                    continue
                cands.append((rank, text, ov(text)))
            # Match relatedness: the v3 distractors are less related to the question than top
            # BM25 hits (mean question-word overlap 0.24 vs 0.31 on a trial), and no-oracle rows
            # get more additions, so top hits would make "a very related non-oracle document"
            # a has_oracle feature. Each added doc copies the overlap of one of the row's own
            # original distractors, drawn at random; ties go to the better BM25 rank.
            originals = [ov(d["text"]) for d in r["documents"] if not d["is_oracle"]]
            got, ranks = [], []
            for _ in range(extra):
                if not cands:
                    break
                target = rng.choice(originals)
                j = min(range(len(cands)), key=lambda c: (abs(cands[c][2] - target), cands[c][0]))
                rank, text, _o = cands.pop(j)
                got.append({"id": "NEW", "is_oracle": False, "text": text})
                ranks.append(rank)
            stats[split][f"existing_docs_in_top{a.top_k}_{seen_existing}"] += 1
            for rk in ranks:
                stats[split][f"added_rank_{'<10' if rk < 10 else '10-29' if rk < 30 else '30+'}"] += 1
            if len(got) < extra:
                stats[split]["short_of_extra"] += 1
                plans[(split, i)][1] = n - (extra - len(got))  # fall back to a smaller n
            plans[(split, i)][2] = kept + got
            plans[(split, i)].append({d["text"] for d in got})
        del bm25

    # Pass 3: shuffle, relabel in list order, rewrite turns and targets, check.
    out = {}
    for split, data in ds.items():
        new_rows = []
        overlap = defaultdict(list)  # question-word overlap of kept vs added distractors
        for i in range(len(data)):
            r, n, kept, extra, rng = plans[(split, i)][:5]
            added = plans[(split, i)][5] if len(plans[(split, i)]) > 5 else set()
            q = _content_words(r["question"])
            for d in kept:
                w = _content_words(d["text"])
                overlap["added" if d["text"] in added else "original"].append(len(q & w) / max(len(q), 1))
            docs = [dict(d) for d in kept]
            if r["has_oracle"]:
                docs.append(dict(next(d for d in r["documents"] if d["is_oracle"])))
            assert len(docs) == n, (split, i, len(docs), n)
            rng.shuffle(docs)
            old_oracle = r["oracle_ids"][0] if r["has_oracle"] else None
            for j, d in enumerate(docs, 1):
                d["id"] = f"D{j}"
            oracle_ids = [d["id"] for d in docs if d["is_oracle"]]
            if r["has_oracle"]:
                answer = remap_citation(r["answer"], old_oracle, oracle_ids[0])
                oracle_text = docs[int(oracle_ids[0][1:]) - 1]["text"]
            else:
                answer = no_oracle_target([d["id"] for d in docs])
                oracle_text = None
            problems = check_target(answer, r["has_oracle"], oracle_text,
                                    r["final_decision"] if r["source"] == "pubmedqa" else None)
            if r["has_oracle"]:
                if citations(answer) != set(oracle_ids):
                    problems.append("citation is not the new oracle label")
                if is_idk(answer):
                    problems.append("oracle target reads as IDK")
            elif not is_idk(answer):
                problems.append("no-oracle target not detected as IDK")
            assert not problems, (split, i, problems)
            msgs = [dict(m) for m in r["messages"]]
            msgs[1]["content"] = user_msg(docs, r["question"])
            msgs[2]["content"] = answer
            assert re.findall(r"^\[(D\d+)\] ", msgs[1]["content"], re.M) == [d["id"] for d in docs]
            new_rows.append(dict(r, documents=docs, oracle_ids=oracle_ids, answer=answer,
                                 messages=msgs, data_version=DATA_VERSION))
            stats[split][f"n={len(docs)} {'oracle' if r['has_oracle'] else 'no_oracle'}"] += 1
        out[split] = data.from_list(new_rows)
        for kind, v in overlap.items():
            stats[split][f"question_overlap_mean_{kind}_distractors"] = round(float(np.mean(v)), 4)
            stats[split][f"question_overlap_median_{kind}_distractors"] = round(float(np.median(v)), 4)
        if overlap.get("added"):
            # P(added overlap > original overlap), ties half: 0.5 = indistinguishable.
            ad, orig = np.array(overlap["added"]), np.array(overlap["original"])
            from scipy.stats import rankdata
            rk = rankdata(np.concatenate([ad, orig]))
            u = rk[: len(ad)].sum() - len(ad) * (len(ad) + 1) / 2
            stats[split]["auc_added_vs_original_overlap"] = round(float(u / (len(ad) * len(orig))), 4)
        print(f"\n{split}:")
        for k, v in sorted(stats[split].items()):
            print(f"  {k}: {v}")

    outp = Path(a.output)
    DatasetDict(out).save_to_disk(str(outp))
    (outp / "reassign_report.json").write_text(json.dumps(
        {"input": a.input, "data_version": DATA_VERSION, "seed": a.seed, "top_k": a.top_k,
         "n_range": [N_MIN, N_MAX], "splits": {s: dict(sorted(c.items())) for s, c in stats.items()}},
        indent=2))
    print(f"\nSaved to {outp}")


if __name__ == "__main__":
    main()
