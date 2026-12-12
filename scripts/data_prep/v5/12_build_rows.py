#!/usr/bin/env python3
"""v5 training rows: mined pool (11_training_pool.py) + BioASQ train-side rows -> chat rows with targets.

Decisions fixed on 2026-12-11 before any training (runs/v5/NOTES.md), implemented here:
  - target = yes | no | abstain, from two judges that agree; a yes/no target equals the miner's intended
    answer (mined) or the expert gold (BioASQ)
  - BioASQ train questions sharing an expert PMID with a gate question are dropped; rows showing a gate
    top-5 chunk or a chunk of a gate expert paper are dropped (mined: in 11; BioASQ: here, stricter than
    the written decision, which named mined rows only)
  - documents are shuffled per row and labelled D1..Dn after the shuffle
  - the label mix is set on purpose: "no" = --frac_no of answered rows, abstain = --frac_abstain of all
  - source rows are capped: the share of as-retrieved-with-source rows is the same (--src_share) for
    yes, no and abstain, so "a chunk echoes the question" does not predict the target
Added after the first surface check (2026-12-11, NOTES): mined yes and no rows are matched on how well the
question's wording alone predicts "no". The miner writes many "no" questions as "Is X fully understood?"
(answer: "remains poorly understood"); a question-only TF-IDF model reached AUC 0.78 on the unmatched mix
(0.71 at BioASQ's sample size, equal to BioASQ's own) and that cue does not hold on BioASQ (transfer AUC 0.54). Per view, questions are binned by the deciles of
the out-of-fold P(no) of the "no" rows; each bin keeps yes:no at the set's ratio, so a bin with few "yes"
questions gives up its surplus "no" rows (--no_match turns this off).
Also not in the written decisions, independent of the target by construction: the document count is 5
(what the judges saw) or, for 30% of rows, 3-4 after dropping documents other than the evidence document.
Dropping cannot make an abstain row answerable or remove the evidence.

Targets: "Yes./No. The findings in [Dk] (do not) support this." + the judge's verbatim evidence quote
from Dk; abstain = the v4 no-oracle sentence. The quote is checked to be a substring of Dk's text.

Outputs (--out): train.jsonl, manifest.json (quotas, funnel, tabulations).
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from raft_targets import no_oracle_target  # noqa: E402

SYSTEM = ("You are a biomedical research assistant. Answer questions based ONLY on the provided documents. "
          "Cite sources using document IDs like [D1], [D2], etc. Use ##begin_quote## and ##end_quote## to mark "
          "verbatim quotes from documents. If the documents don't contain enough information to answer the "
          "question, clearly state that.")
OPENER = {"yes": "Yes. The findings in [{d}] support this.", "no": "No. The findings in [{d}] do not support this."}
TARGET = {"yes": "yes", "no": "no", "related": "abstain", "none": "abstain"}
DOC_COUNTS = ((5, 0.70), (4, 0.15), (3, 0.15))
WS = re.compile(r"\s+")


def exact_quote(quote, text):
    """The quote as it stands in the text, or None. Judges sometimes normalise whitespace."""
    q = quote.strip()
    if q and q in text:
        return q
    pat = r"\s+".join(re.escape(w) for w in WS.split(q) if w)
    m = re.search(pat, text) if pat else None
    return m.group(0) if m else None


def mined_pool(path, passages_path, n):
    rows = [json.loads(l) for l in open(path)]
    need = {tuple(d) for r in rows for d in r["docs"]}
    text = {}
    for l in open(passages_path):
        p = json.loads(l)
        k = (p["pmid"], p["chunk_index"])
        if k in need:
            text[k] = p["text"]
    out = []
    for r in rows:
        docs = [tuple(d) for d in r["docs"]]
        n[f"mined {r['view']} 0 pool"] += 1
        out.append({"origin": "mined", "qid": r["qid"], "group": r["qid"].split(":")[0], "view": r["view"],
                    "target": r["target"], "question": r["question"], "docs": docs,
                    "texts": [text[d] for d in docs],
                    "evidence": tuple(r["evidence"]) if r["evidence"] else None, "quote": r["evidence_quote"],
                    "judges": r.get("judges"), "split": bool(r.get("split"))})
    return out


def bioasq_pool(gdir, qwen4_path, n, split_rows=False):
    gdir = Path(gdir)
    hits = {}
    for l in open(gdir / "train_hits.jsonl"):
        r = json.loads(l)
        hits[r["idx"]] = r
    gate_pmids, gate_chunks = set(), set()
    for l in open(gdir / "gate_hits.jsonl"):
        g = json.loads(l)
        gate_pmids.update(str(x) for x in g["pubids"])
        gate_chunks.update((str(h["pmid"]), h["chunk_index"]) for h in g["hits"][:5])
    judges = []
    for p in (gdir / "train_judge.jsonl", Path(qwen4_path)):  # order = whose quote is tried first
        judges.append({j["jid"]: j for j in map(json.loads, open(p)) if j.get("parsed")})
    out = []
    for l in open(gdir / "train_judge_inputs.jsonl"):
        it = json.loads(l)
        k = it["variant"]
        h = hits[it["idx"]]
        n[f"bioasq {k} 0 all"] += 1
        if set(map(str, h["pubids"])) & gate_pmids:
            n[f"bioasq {k} x expert PMID shared with a gate question"] += 1
            continue
        js = [j.get(it["jid"]) for j in judges]
        ts = {TARGET.get(j["docs_answer"]) if j else None for j in js}
        t = ts.pop() if len(ts) == 1 else None
        pair = "+".join(sorted(str(j["docs_answer"]) if j else "None" for j in js))
        split = False
        if t is None and split_rows and all(js):
            # v5b: one judge gives the expert answer, the other says none or related; evidence from the former
            ans = [j for j in js if j["docs_answer"] in ("yes", "no")]
            neg = [j for j in js if j["docs_answer"] in ("none", "related")]
            if len(ans) == 1 and len(neg) == 1 and ans[0]["docs_answer"] == it["gold"]:
                t, split, js = it["gold"], True, ans
        if t is None:
            n[f"bioasq {k} x judges differ, mixed or unparsed"] += 1
            continue
        if t in ("yes", "no") and t != it["gold"]:
            n[f"bioasq {k} x target {t} against gold {it['gold']}"] += 1
            continue
        docs = [(str(p), c) for p, c in zip(it["pmids"], it["chunk_index"])]
        if any(d in gate_chunks or d[0] in gate_pmids for d in docs):
            n[f"bioasq {k} x gate contact"] += 1
            continue
        by = {(str(x["pmid"]), x["chunk_index"]): x["text"] for x in h["hits"]}
        ref = dict(zip(it["doc_ids"], docs))
        ev, quote = None, ""
        if t != "abstain":
            for j in js:
                d = ref.get(j.get("evidence_doc") or "")
                if d and exact_quote(j.get("evidence_quote", ""), by[d]):
                    ev, quote = d, j["evidence_quote"]
                    break
            if ev is None:
                n[f"bioasq {k} x no verbatim evidence quote"] += 1
                continue
        n[f"bioasq {k} 1 pool" + (" (split)" if split else "")] += 1
        out.append({"origin": "bioasq", "qid": f"bioasq:{h['id']}", "group": h["id"], "view": k, "target": t,
                    "question": h["question"], "docs": docs, "texts": [by[d] for d in docs],
                    "evidence": ev, "quote": quote, "judges": pair, "split": split})
    return out


def quotas(avail, fixed, s, p_no, p_abs):
    """Cell sizes (target, view) for the whole set. avail = rows to choose from (mined), fixed = rows
    always kept (BioASQ). Largest set in which "no" is p_no of answered rows, abstain is p_abs of all
    rows and the src share is s for every target."""
    share = {"src": s, "nosrc": 1 - s}
    n_no = min((avail["no", v] + fixed["no", v]) / share[v] for v in share)
    tot = {"no": n_no, "yes": n_no * (1 - p_no) / p_no}
    tot["abstain"] = (tot["no"] + tot["yes"]) * p_abs / (1 - p_abs)
    # shrink everything if another cell runs out first
    f = min(1.0, *((avail[t, v] + fixed[t, v]) / (tot[t] * share[v]) for t in tot for v in share))
    cells = {(t, v): int(tot[t] * f * share[v]) for t in tot for v in share}
    for c, k in cells.items():
        assert fixed[c] <= k <= fixed[c] + avail[c], (c, k, fixed[c], avail[c])
    return cells


def question_scores(rows):
    """Out-of-fold P(no) from the question text alone (folds grouped by source paper).
    Common words only (min_df 30) and strong regularisation, on purpose: matching on the fine-grained
    model that 13_surface_baselines.py uses selects on its noise and that model then reads AUC 0.42 on
    the matched rows (below chance: rows that resemble another paper's "no" questions are kept as "yes").
    Matched on this coarse model, the fine model reads 0.55."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=30, sublinear_tf=True),
                      LogisticRegression(C=0.3, max_iter=2000))
    return cross_val_predict(m, [r["question"] for r in rows], [r["target"] == "no" for r in rows],
                             groups=[r["group"] for r in rows], cv=GroupKFold(5), method="predict_proba")[:, 1]


def question_scores_for(fit_rows, rows):
    """P(no) from the question text for `rows`, from the same model fitted on all of `fit_rows` (which do not
    contain them), so they can be placed in the wording bins of the matched set."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=30, sublinear_tf=True),
                      LogisticRegression(C=0.3, max_iter=2000))
    m.fit([r["question"] for r in fit_rows], [r["target"] == "no" for r in fit_rows])
    return m.predict_proba([r["question"] for r in rows])[:, 1]


def bin_rows(yes, no, ratio, nbins=10, extra=None):
    """Bins by the deciles of the no rows' score. Per bin: (yes rows, no rows, no rows that can be kept
    with `ratio` yes rows each)."""
    s = sorted(r["qscore"] for r in no)
    edges = [s[len(s) * i // nbins] for i in range(1, nbins)]
    which = lambda r: sum(r["qscore"] >= e for e in edges)  # noqa: E731
    bins = [{"yes": [], "no": []} for _ in range(nbins)]
    for t, rows in (("yes", yes), ("no", no)):
        for r in rows:
            bins[which(r)][t].append(r)
    for b in bins:
        b["keep_no"] = min(len(b["no"]), int(len(b["yes"]) / ratio))
        b["extra"] = []
    for r in extra or ():
        bins[which(r)]["extra"].append(r)
    return bins


def take_matched(bins, k_yes, k_no, seed, share=0.0):
    """k_no no rows and k_yes yes rows, both spread over the bins in proportion to keep_no. Bins may hold
    "extra" yes rows (v5b: judge-split rows of an audited class): they take at most `share` of a bin's yes
    rows, in place of the last of the rows the bin would have given."""
    tot = sum(b["keep_no"] for b in bins)
    out = []
    for t, k in (("no", k_no), ("yes", k_yes)):
        want = [k * b["keep_no"] / tot for b in bins]
        cnt = [int(w) for w in want]
        for i in sorted(range(len(bins)), key=lambda i: want[i] - cnt[i], reverse=True)[: k - sum(cnt)]:
            cnt[i] += 1
        for i, (b, c) in enumerate(zip(bins, cnt)):
            assert c <= len(b[t]), (t, i, c, len(b[t]))
            got = spread(b[t], random.Random(f"{seed}:{t}:{i}"))
            ex = spread(b["extra"], random.Random(f"{seed}:x:{t}:{i}"))[: int(share * c)] if t == "yes" else []
            out += ex + got[: c - len(ex)]
    return out


def spread(rows, rng):
    """Shuffle, then order so each paper/question group gives its first row before any gives a second."""
    rng.shuffle(rows)
    seen = Counter()
    keyed = []
    for i, r in enumerate(rows):
        keyed.append((seen[r["group"]], i, r))
        seen[r["group"]] += 1
    return [r for _, _, r in sorted(keyed, key=lambda x: x[:2])]


def render(r, rng, n):
    docs = list(zip(r["docs"], r["texts"]))
    k = rng.choices([c for c, _ in DOC_COUNTS], [w for _, w in DOC_COUNTS])[0]
    if k < len(docs):
        keep = [d for d in docs if d[0] == r["evidence"]]
        rest = [d for d in docs if d[0] != r["evidence"]]
        rng.shuffle(rest)
        docs = keep + rest[: k - len(keep)]
    rng.shuffle(docs)
    ids = [f"D{i + 1}" for i in range(len(docs))]
    if r["target"] == "abstain":
        answer, ev_id, quote = no_oracle_target(ids), None, ""
    else:
        pos = [i for i, d in enumerate(docs) if d[0] == r["evidence"]]
        assert len(pos) == 1, (r["qid"], pos)
        ev_id = ids[pos[0]]
        quote = exact_quote(r["quote"], docs[pos[0]][1])
        if quote is None:
            n[f"{r['origin']} x quote not in the evidence text"] += 1
            return None
        answer = f"{OPENER[r['target']].format(d=ev_id)}\n\n##begin_quote## {quote} ##end_quote## [{ev_id}]"
    body = "\n\n".join(f"[{i}] {t}" for i, (_, t) in zip(ids, docs))
    return {"id": f"{r['qid']}|{r['view']}", "origin": r["origin"], "qid": r["qid"], "view": r["view"],
            "target": r["target"], "question": r["question"], "n_docs": len(docs),
            "doc_refs": [list(d[0]) for d in docs], "evidence_id": ev_id, "quote": quote,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"Documents:\n{body}\n\nQuestion: {r['question']}"},
                         {"role": "assistant", "content": answer}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data/processed/v5_mined/main"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--gate_dir", default=str(ROOT / "data/processed/v5_gate"))
    ap.add_argument("--qwen4_bioasq", default=str(ROOT / "data/processed/v5_bakeoff/qwen4-35b-a3b.jsonl"))
    ap.add_argument("--no_bioasq", action="store_true", help="validation rows: mined only")
    ap.add_argument("--no_match", action="store_true", help="do not match yes and no rows on question wording")
    ap.add_argument("--all", action="store_true",
                    help="write every candidate row, no quotas (the unbalanced set the surface checks must flag)")
    ap.add_argument("--out", default=str(ROOT / "data/processed/raft_v5"))
    ap.add_argument("--name", default="train")
    ap.add_argument("--src_share", type=float, default=0.5)
    ap.add_argument("--frac_no", type=float, default=0.27)
    ap.add_argument("--frac_abstain", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    # v5b options; the defaults reproduce the v5 set byte for byte
    ap.add_argument("--pool_tag", default=None, help="pool_<tag>.jsonl from 11 (v5b: <split>_v5b); default <split>")
    ap.add_argument("--abstain_pairs", default="none+none,none+related,related+related",
                    help="judge pairs that may give an abstain target")
    ap.add_argument("--abstain_pair_cap", default="",
                    help="pair:share,... = at most this share of the abstain rows of a cell from that pair")
    ap.add_argument("--prefer_rows", default=None,
                    help="an earlier set (jsonl): abstain rows that are in it are taken first, so the new set "
                         "differs from it only where a filter removed a row")
    ap.add_argument("--split_rows", choices=("drop", "answered", "classes"), default="drop",
                    help="rows where one judge gives the expert / intended answer and the other none or related; "
                         "classes = mined rows listed in --split_answered / --split_abstain only")
    ap.add_argument("--split_answered", default="", help="jid files (comma): split rows that enter as answered rows")
    ap.add_argument("--split_abstain", default="", help="jid files (comma): split rows that enter as abstain rows")
    ap.add_argument("--split_share", type=float, default=0.15,
                    help="classes: at most this share of a mined cell (of a wording bin, for yes rows) is split rows")
    a = ap.parse_args()
    n = Counter()
    d = Path(a.dir)
    pairs_ok = set(a.abstain_pairs.split(","))
    jids = lambda files: {j for f in files.split(",") if f for j in open(f).read().split()}  # noqa: E731
    split_ans, split_abs = jids(a.split_answered), jids(a.split_abstain)
    assert not split_ans & split_abs
    classes = a.split_rows == "classes"
    prefer = {json.loads(l)["id"] for l in open(a.prefer_rows)} if a.prefer_rows else set()
    v5b = a.pool_tag is not None or a.split_rows != "drop" or len(pairs_ok) < 3 or bool(a.abstain_pair_cap)
    mined = mined_pool(d / f"pool_{a.pool_tag or a.split}.jsonl", d / "corpus/passages.jsonl", n)
    bio = [] if a.no_bioasq else bioasq_pool(a.gate_dir, a.qwen4_bioasq, n, a.split_rows == "answered")

    # render every candidate first (a quote that is not in the text drops the row), then fill the cells
    cand, extra = defaultdict(list), defaultdict(list)  # extra: split rows of an audited class (classes mode)
    for i, r in enumerate(mined + bio):
        if r["split"] and classes:
            jid = f"{r['qid']}:{r['view']}"
            if r["origin"] == "mined" and jid in split_abs:
                r = dict(r, target="abstain", evidence=None, quote="", judges="split-zero")
            elif not (r["origin"] == "mined" and jid in split_ans and r["target"] == "yes"):
                n[f"{r['origin']} {r['view']} x split row (class not used)"] += 1
                continue
        elif r["split"] and a.split_rows != "answered":
            n[f"{r['origin']} {r['view']} x split row (not used)"] += 1
            continue
        if (r["target"] == "abstain" and r["judges"] is not None and r["judges"] not in pairs_ok
                and r["judges"] != "split-zero"):
            n[f"{r['origin']} {r['view']} x abstain from judge pair {r['judges']}"] += 1
            continue
        row = render(r, random.Random(f"{a.seed}:{r['qid']}:{r['view']}"), n)
        if row:
            if v5b:
                row["judges"], row["split"] = r["judges"], r["split"]
            row["group"] = r["group"]
            (extra if classes and r["split"] else cand)[r["origin"], r["target"], r["view"]].append(row)
    cells_all = [(t, v) for t in ("yes", "no", "abstain") for v in ("src", "nosrc")]
    avail = {c: len(cand["mined", c[0], c[1]]) for c in cells_all}
    bins = {}
    if not (a.no_match or a.all):
        ans = [r for c in cells_all if c[0] != "abstain" for r in cand["mined", c[0], c[1]]]
        for r, s in zip(ans, question_scores(ans)):
            r["qscore"] = float(s)
        ex = [r for v in ("src", "nosrc") for r in extra["mined", "yes", v]]
        if ex:
            for r, s in zip(ex, question_scores_for(ans, ex)):
                r["qscore"] = float(s)
        for v in ("src", "nosrc"):
            bins[v] = bin_rows(cand["mined", "yes", v], cand["mined", "no", v], (1 - a.frac_no) / a.frac_no,
                               extra=extra["mined", "yes", v])
            avail["no", v] = sum(b["keep_no"] for b in bins[v])
    fixed = {c: len(cand["bioasq", c[0], c[1]]) for c in cells_all}
    cells = ({c: avail[c] + fixed[c] for c in cells_all} if a.all
             else quotas(avail, fixed, a.src_share, a.frac_no, a.frac_abstain))
    rows = []
    for j, c in enumerate(cells_all):
        take = cells[c] - fixed[c]
        rows += cand["bioasq", c[0], c[1]]
        if bins and c[0] != "abstain":
            continue
        got = spread(cand["mined", c[0], c[1]], random.Random(f"{a.seed}:cell:{j}"))
        if c[0] == "abstain" and a.prefer_rows:
            got = [r for r in got if r["id"] in prefer] + [r for r in got if r["id"] not in prefer]
        if c[0] == "abstain" and a.abstain_pair_cap:
            cap = {p: int(float(x) * take) for p, x in (y.split(":") for y in a.abstain_pair_cap.split(","))}
            used, kept = Counter(), []
            for r in got:
                if r["judges"] in cap and used[r["judges"]] >= cap[r["judges"]]:
                    continue
                used[r["judges"]] += 1
                kept.append(r)
            got = kept
            assert len(got) >= take, (c, len(got), take)
        ex = (spread(extra["mined", c[0], c[1]], random.Random(f"{a.seed}:x:cell:{j}"))[: int(a.split_share * take)]
              if c[0] == "abstain" else [])
        rows += ex + got[: take - len(ex)]
    for v, b in bins.items():
        rows += take_matched(b, cells["yes", v] - fixed["yes", v], cells["no", v] - fixed["no", v], f"{a.seed}:{v}",
                             a.split_share if classes else 0.0)
    random.Random(f"{a.seed}:order").shuffle(rows)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.name}.jsonl"
    with open(path, "w") as f:
        for r in rows:
            r.pop("group")
            r.pop("qscore", None)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tab = lambda key: dict(sorted(Counter(key(r) for r in rows).items()))  # noqa: E731
    ans = [r for r in rows if r["target"] != "abstain"]
    pos = Counter((r["n_docs"], r["evidence_id"]) for r in ans)
    man = {
        "name": a.name, "rows": len(rows), "seed": a.seed, "split": a.split,
        "src_share": a.src_share, "frac_no": a.frac_no, "frac_abstain": a.frac_abstain,
        "matched_on_question_wording": bool(bins),
        "question_bins": {v: [{"yes": len(x["yes"]), "no": len(x["no"]), "no_kept_at_most": x["keep_no"]}
                              for x in b] for v, b in bins.items()},
        "cells_available_mined": {f"{t}:{v}": k for (t, v), k in avail.items()},
        "cells_bioasq": {f"{t}:{v}": k for (t, v), k in fixed.items()},
        "cells_used": {f"{t}:{v}": k for (t, v), k in cells.items()},
        "funnel": dict(sorted(n.items())),
        "by_target": tab(lambda r: r["target"]),
        "by_origin_target": tab(lambda r: f"{r['origin']}:{r['target']}"),
        "by_target_view": tab(lambda r: f"{r['target']}:{r['view']}"),
        **({"abstain_pairs": sorted(pairs_ok), "abstain_pair_cap": a.abstain_pair_cap, "split_rows": a.split_rows,
            **({"split_share": a.split_share, "split_answered": len(split_ans), "split_abstain": len(split_abs),
                "split_rows_available": {f"{t}:{v}": len(extra["mined", t, v]) for t in ("yes", "abstain")
                                         for v in ("src", "nosrc")}} if classes else {}),
            "by_target_judges": tab(lambda r: f"{r['target']}:{r['judges']}"),
            "by_origin_target_split": tab(lambda r: f"{r['origin']}:{r['target']}:{'split' if r['split'] else 'agreed'}")}
           if v5b else {}),
        "by_target_ndocs": tab(lambda r: f"{r['target']}:{r['n_docs']}"),
        "evidence_position_by_ndocs": {str(k): [pos[k, f"D{i + 1}"] for i in range(k)] for k in (3, 4, 5)},
        "no_share_of_answered": round(sum(r["target"] == "no" for r in ans) / max(len(ans), 1), 4),
        "abstain_share": round(1 - len(ans) / max(len(rows), 1), 4),
        "distinct_questions": len({r["qid"] for r in rows}),
        "distinct_mined_papers": len({r["qid"].split(":")[0] for r in rows if r["origin"] == "mined"}),
        "quote_chars_p50_p95_max": (lambda q: [q[len(q) // 2], q[int(len(q) * 0.95)], q[-1]])(
            sorted(len(r["quote"]) for r in ans)) if ans else None,
        "md5": hashlib.md5(path.read_bytes()).hexdigest(),
    }
    (out / f"{a.name}_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
