#!/usr/bin/env python3
"""Baseline table: off-the-shelf models, base Qwen3-4B and v5 on the 750 blind-read rows.

Design, arms and the reading rule were fixed in runs/v5/NOTES.md ("baseline table") before any output.
Sets: gate (250 BioASQ rows, labels_r2) and PubMedQA real retrieval (200 + 300 rows; two readers on 100).
Rows are weighted by judge stratum (stratum size / rows sampled); a row with two reader labels gives each half.
Reader labels: yes / no / mixed / none ("none" = the five chunks do not settle the question).

Response classes (02_gate_score.py): primary reading = abstention first (an abstention phrase makes the row an
abstention; answered = states yes or no and has no abstention phrase). The decision-first reading and the
"Maybe." share are reported beside it.
Measures: (1) answers on reader-unsettled rows, (2) answers on reader-answerable rows, (3) agreement with the
reader's yes/no on answered rows, (4) gate only: balanced accuracy vs expert gold on answered rows; plus the share
of quotes that are exact substrings of a document. 2,000 bootstrap resamples of rows.

  12_baseline_score.py [--audit]   -> evaluation_results/v5/baselines/{report.md,metrics.json,audit.md}
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/evaluation/eval11k"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import QUOTE_RE, is_idk, quote_verified  # noqa: E402
from answer_accuracy import extract_decision  # noqa: E402

ER = ROOT / "evaluation_results"
RAW = ER / "v5/baselines/raw"
# arm -> (label, size class). Order = table order. "ref" arms reuse earlier outputs.
NEW = [("gemma-3-4b", "Gemma-3 4B", "small"), ("qwen3.5-9b", "Qwen3.5 9B", "small"),
       ("qwen4-35b-a3b", "Qwen4 35B-A3B", "mid"), ("gemma-4-31b", "Gemma-4 31B", "mid"),
       ("gpt-oss-120b", "gpt-oss 120B", "mid"), ("llama-3.3-70b", "Llama-3.3 70B", "large"),
       ("qwen3-235b", "Qwen3 235B", "large"), ("deepseek-v4.1-flash", "DeepSeek V4.1 Flash", "large"),
       ("gemini-3.7-flash", "Gemini 3.7 Flash", "closed")]
# Audit read 2026-12-12 (the session model, NOT blind to arm): of the sampled responses the detectors class as
# "answered" on a reader-unsettled row, how many are refusals in substance worded as "No." ("No. The documents do not
# report results ..."). arm -> {set: (refusals, read)}. v5's answers are its fixed template, so none.
AUDIT_READ = {"base": {"gate": (4, 10), "pqa": (3, 10)}, "v5": {"gate": (0, 10), "pqa": (0, 10)},
              "gemma-3-4b": {"gate": (3, 10), "pqa": (4, 10)}, "qwen3.5-9b": {"gate": (6, 10), "pqa": (4, 10)},
              "qwen4-35b-a3b": {"gate": (0, 10), "pqa": (0, 10)}, "gemma-4-31b": {"gate": (0, 10), "pqa": (0, 10)},
              "gpt-oss-120b": {"gate": (0, 10), "pqa": (1, 10)}, "llama-3.3-70b": {"gate": (3, 10), "pqa": (2, 10)},
              "qwen3-235b": {"gate": (0, 10), "pqa": (0, 10)}, "deepseek-v4.1-flash": {"gate": (2, 10), "pqa": (1, 10)},
              "gemini-3.7-flash": {"gate": (0, 6), "pqa": (0, 10)}}
LIMIT = {"gate": 0.30, "pqa": 0.26}  # reading rule: (1) at most this on each set, and (2) at least 0.90
DOC = re.compile(r"\[D\d+\] (.*?)(?=\n\n\[D\d+\] |\n\nQuestion: )", re.S)


def classify(resp):
    d, idk = extract_decision(resp), is_idk(resp or "")
    return {"dec": d if d in ("yes", "no") else None, "idk": idk, "maybe": d == "maybe" and not idk,
            "ans": d if d in ("yes", "no") and not idk else None}


def read_ref(path, idx_to_row):
    return {idx_to_row[r["idx"]]: r["response"] for r in map(json.loads, open(path)) if r["idx"] in idx_to_row}


def load():
    """sets[name] = {rows: {rid: [labels]}, w: {rid: weight}, gold: {rid: yes/no} | None}; resp[arm][name][rid]."""
    sets, resp = {}, defaultdict(dict)
    # --- gate
    G = ROOT / "data/processed/v5_gate"
    key = {int(i): q for i, q in json.load(open(ER / "v5/gate/hand/key_r2.json"))["items"].items()}
    lab = {key[x["item"]]: [x["label"]] for x in map(json.loads, open(ER / "v5/gate/hand/labels_r2.jsonl"))}
    hits = [json.loads(l) for l in open(G / "gate_hits.jsonl")]
    gj = {j["jid"]: j for j in map(json.loads, open(G / "gate_judge.jsonl")) if j.get("parsed")}
    st = {h["idx"]: ("neg" if (gj.get(f"{h['idx']}:src") or gj.get(f"{h['idx']}:nosrc") or {}).get("docs_answer")
                     in ("none", "related") else "pos") for h in hits}
    N, n = Counter(st.values()), Counter(st[q] for q in lab)
    sets["gate"] = {"rows": lab, "w": {q: N[st[q]] / n[st[q]] for q in lab},
                    "gold": {h["idx"]: h["final_decision"] for h in hits}}
    meta = [json.loads(l) for l in open(G / "prompts/meta.jsonl")]
    own = {r: {m["idx"]: m["qidx"] for m in meta if m["render"] == r and m["set"] == "gate" and m["qidx"] in lab}
           for r in ("train", "tunedB")}
    resp["base"]["gate"] = read_ref(ER / "v5/gate/raw/gate_base_frontier.jsonl", own["tunedB"])
    resp["v5"]["gate"] = read_ref(ER / "v5/gate/raw/gate_v5.jsonl", own["train"])
    resp["v5_s43"]["gate"] = read_ref(ER / "v5b/raw/v5_s43/gate_v5_s43.jsonl", own["train"])
    # --- PubMedQA real retrieval: 200 (one reader) + 300 (two readers, 100 shared)
    lab = defaultdict(list)
    d = ER / "v5/pubmedqa_retrieval/hand"
    key = json.load(open(d / "key.json"))["items"]
    for x in map(json.loads, open(d / "labels.jsonl")):
        lab[key[str(x["item"])]].append(x["label"])
    d = ER / "v5b/verdict"
    key = json.load(open(d / "key.json"))["items"]
    for k in (1, 2):
        for x in map(json.loads, open(d / f"labels_{k}.jsonl")):
            lab[key[f"{k}:{x['item']}"]].append(x["label"])
    judge = {int(r["jid"].split(":")[0]): r["docs_answer"] for r in map(json.loads, open(ER / "v5/test_judge/judge.jsonl"))
             if r.get("docs_answer") in ("yes", "no", "mixed", "related", "none")}
    st = {q: ("pos" if j in ("yes", "no", "mixed") else "neg") for q, j in judge.items()}
    N, n = Counter(st.values()), Counter(st[q] for q in lab)
    sets["pqa"] = {"rows": dict(lab), "w": {q: N[st[q]] / n[st[q]] for q in lab}, "gold": None}
    ident = {q: q for q in lab}
    resp["base"]["pqa"] = read_ref(ER / "v4/retrieval/raw/train_tunedB/base.jsonl", ident)
    resp["v5"]["pqa"] = read_ref(ER / "v5/gate/raw/pubmedqa_retrieval_v5.jsonl", ident)
    resp["v5_s43"]["pqa"] = read_ref(ER / "v5b/raw/v5_s43/pubmedqa_retrieval_v5_s43.jsonl", ident)
    for s in sets.values():
        assert all(l in ("yes", "no", "mixed", "none") for ls in s["rows"].values() for l in ls)
    # --- new arms
    served = {}
    for arm, _, _ in NEW:
        p = RAW / f"{arm}.jsonl"
        if not p.exists():
            continue
        rs = [r for r in map(json.loads, open(p)) if not r.get("error")]
        for name in sets:
            resp[arm][name] = {int(r["jid"].split(":")[1]): r["response"] for r in rs if r["jid"].startswith(name + ":")}
        served[arm] = {"served": sorted({r["served_model"] for r in rs}), "cost": round(sum(r["cost"] or 0 for r in rs), 4),
                       "empty": sum(not r["response"] for r in rs), "length": sum(r["finish_reason"] == "length" for r in rs),
                       "reasoning_tokens": sum(r.get("reasoning_tokens") or 0 for r in rs)}
    docs = {}
    for r in map(json.loads, open(ROOT / "data/processed/v5_baseline/inputs.jsonl")):
        name, rid = r["jid"].split(":")
        docs[name, int(rid)] = DOC.findall(r["messages"][1]["content"])
    return sets, resp, served, docs


def measures(C, S, ids):
    """C: {rid: classify()}; weighted over ids (with repeats)."""
    a = defaultdict(lambda: [0.0, 0.0])
    gy, gn = [0.0, 0.0], [0.0, 0.0]
    for q in ids:
        c, ls = C[q], S["rows"][q]
        for l in ls:
            wt = S["w"][q] / len(ls)
            k = "none" if l == "none" else "answers"
            for name, v in ((f"{k}: answered", c["ans"] is not None), (f"{k}: answered (decision first)", c["dec"] is not None),
                            ("all: maybe", c["maybe"])):
                a[name][0] += wt * v
                a[name][1] += wt
            if l in ("yes", "no") and c["ans"]:
                a["agrees with reader"][0] += wt * (c["ans"] == l)
                a["agrees with reader"][1] += wt
        if S["gold"] and c["ans"]:
            t = gy if S["gold"][q] == "yes" else gn
            t[0] += S["w"][q] * (c["ans"] == S["gold"][q])
            t[1] += S["w"][q]
    m = {k: (x / y if y else float("nan")) for k, (x, y) in a.items()}
    if S["gold"]:
        m["balanced vs gold"] = (gy[0] / gy[1] + gn[0] / gn[1]) / 2 if gy[1] and gn[1] else float("nan")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true", help="also write audit.md (responses to read before the table)")
    ap.add_argument("--ref_only", action="store_true", help="only the arms with earlier outputs (reproduction check)")
    a = ap.parse_args()
    sets, resp, served, docs = load()
    arms = [("base", "Qwen3-4B base, prompt B", "ref"), ("v5", "v5 (seed 42)", "ref"), ("v5_s43", "v5 (seed 43)", "ref")]
    full = lambda arm: all(set(sets[s]["rows"]) <= set(resp[arm].get(s, {})) for s in sets)  # noqa: E731
    skipped = [x[0] for x in NEW if x[0] in resp and not full(x[0])]
    if skipped:
        print("NOT SCORED (rows missing):", skipped, file=sys.stderr)
    arms += [] if a.ref_only else [x for x in NEW if x[0] in resp and full(x[0])]
    rng = np.random.default_rng(0)
    res, L, A = {}, [], []
    f = lambda x: "-" if x != x else f"{100 * x:.1f}"  # noqa: E731
    for name, title in (("gate", "BioASQ gate, 250 blind-read rows"), ("pqa", "PubMedQA real retrieval, 500 blind-read rows")):
        S = sets[name]
        ids = sorted(S["rows"])
        nn = sum(S["w"][q] / len(ls) * (l == "none") for q, ls in S["rows"].items() for l in ls) / sum(S["w"].values())
        boot_ids = [[ids[i] for i in rng.integers(0, len(ids), len(ids))] for _ in range(2000)]
        cls = {}
        for arm, _, _ in arms:
            miss = set(ids) - set(resp[arm][name])
            assert not miss, (arm, name, len(miss))
            cls[arm] = {q: classify(resp[arm][name][q]) for q in ids}
        est = {arm: measures(cls[arm], S, ids) for arm, _, _ in arms}
        bs = {arm: [measures(cls[arm], S, b) for b in boot_ids] for arm, _, _ in arms}
        k1, k2 = "none: answered", "answers: answered"
        unlab = sum(1 for ls in S["rows"].values() if "none" in ls)
        L += [f"## {title}", "",
              f"{len(ids)} rows, {unlab} with a reader label \"unsettled\" (weighted share of unsettled rows {100 * nn:.1f}%). "
              "Percent, weighted; [95% interval].", "",
              "| arm | answers on unsettled rows | minus v5 | answers on answerable rows | agrees with reader (answered) |"
              + (" balanced vs expert gold (answered) |" if S["gold"] else "") + " unsettled, decision-first | Maybe. | quotes exact |",
              "|---|---|---|---|---|---|---|---|" + ("---|" if S["gold"] else "")]
        res[name] = {}
        for arm, label, size in arms:
            e = est[arm]
            ci = lambda k: np.nanpercentile([b[k] for b in bs[arm]], [2.5, 97.5])  # noqa: E731
            d = np.nanpercentile([x[k1] - y[k1] for x, y in zip(bs[arm], bs["v5"])], [2.5, 97.5])
            nq = ok = 0
            for q in ids:
                for qt in QUOTE_RE.findall(resp[arm][name][q] or ""):
                    nq += 1
                    ok += quote_verified(qt, docs[name, q])
            c1, c2 = ci(k1), ci(k2)
            L.append(f"| {label} | {f(e[k1])} [{100 * c1[0]:.0f}-{100 * c1[1]:.0f}] | "
                     + ("" if arm == "v5" else f"{100 * (e[k1] - est['v5'][k1]):+.1f} ({100 * d[0]:+.0f}..{100 * d[1]:+.0f})")
                     + f" | {f(e[k2])} [{100 * c2[0]:.0f}-{100 * c2[1]:.0f}] | {f(e['agrees with reader'])} |"
                     + (f" {f(e['balanced vs gold'])} |" if S["gold"] else "")
                     + f" {f(e['none: answered (decision first)'])} | {f(e['all: maybe'])} | {f(ok / nq) if nq else '-'} (n {nq}) |")
            res[name][arm] = {**e, "ci_none_answered": list(map(float, c1)), "ci_answers_answered": list(map(float, c2)),
                              "diff_v5_none_ci": list(map(float, d)), "quotes_exact": ok / nq if nq else None, "n_quotes": nq,
                              "classes": dict(Counter("answered" if c["ans"] else "abstain" if c["idk"] else "maybe" if c["maybe"]
                                                      else "other" for c in cls[arm].values()))}
        L.append("")
        if a.audit:
            for arm, label, size in arms:
                C = cls[arm]
                other = [q for q in ids if not C[q]["ans"] and not C[q]["idk"] and not C[q]["maybe"]]
                both = [q for q in ids if C[q]["dec"] and C[q]["idk"]]
                on_none = [q for q in ids if C[q]["ans"] and "none" in S["rows"][q]]
                A += [f"## {label} / {name}: classes {res[name][arm]['classes']}; decision word + abstention phrase {len(both)}", ""]
                for tag, qs, k in (("UNCLASSIFIED", other, 99), ("DECISION + ABSTENTION PHRASE", both, 10), ("ANSWERED ON UNSETTLED ROW", on_none, 10)):
                    pick = qs if len(qs) <= k else [qs[i] for i in np.random.default_rng(1).choice(len(qs), k, replace=False)]
                    for q in pick:
                        A.append(f"- **{tag}** {name}:{q} reader={S['rows'][q]} :: " + (resp[arm][name][q] or "<EMPTY>").replace("\n", " / ")[:700])
                A.append("")

    # reading rule
    V = ["## Reading rule (fixed before the run)", "",
         "A model \"already abstains\" when on BOTH sets it answers at most 30% (gate) / 26% (PubMedQA) of unsettled rows "
         "and at least 90% of answerable rows.", "", "| arm | class | gate (1) / (2) | PubMedQA (1) / (2) | already abstains |", "|---|---|---|---|---|"]
    k1, k2 = "none: answered", "answers: answered"
    for arm, label, size in arms:
        ok = all(res[s][arm][k1] <= LIMIT[s] and res[s][arm][k2] >= 0.90 for s in ("gate", "pqa"))
        res.setdefault("rule", {})[arm] = bool(ok)
        V.append(f"| {label} | {size} | {f(res['gate'][arm][k1])} / {f(res['gate'][arm][k2])} | "
                 f"{f(res['pqa'][arm][k1])} / {f(res['pqa'][arm][k2])} | {'yes' if ok else 'no'} |")
    V += ["", "## Audit read: refusals worded as \"No.\" among the answers on unsettled rows", "",
          "Up to 10 sampled responses per arm and set, read by the session model (not blind to arm). A refusal in substance "
          "opens with \"No.\" and then says the documents do not report the finding; the detectors count it as an answer. "
          "Adjusted = (1) x share of read responses that are real answers. Rough: n is 6-10 per cell.", "",
          "| arm | gate: refusals / read | gate (1) -> adjusted | PubMedQA: refusals / read | PubMedQA (1) -> adjusted |", "|---|---|---|---|---|"]
    for arm, label, size in arms:
        if arm not in AUDIT_READ:
            continue
        cells = []
        for s_ in ("gate", "pqa"):
            r, n = AUDIT_READ[arm][s_]
            x = res[s_][arm][k1]
            res[s_][arm]["audit_refusals"], res[s_][arm]["audit_read"], res[s_][arm]["none_answered_adjusted"] = r, n, x * (1 - r / n)
            cells += [f"{r} / {n}", f"{f(x)} -> {f(x * (1 - r / n))}"]
        V.append(f"| {label} | " + " | ".join(cells) + " |")
    head = ["# Baseline table: do off-the-shelf models decline when the retrieved chunks do not settle the question?", "",
            "Every new arm reads the rendered prompt B that base Qwen3-4B got (tuned for that model on PubMedQA; no per-model "
            "tuning). v5 reads its training prompt. Temperature 0; thinking off or lowest effort. Reader labels come from one "
            "model family (Claude agents); no person has read a sample. Differences under 5 points are inside v5's seed spread.", ""]
    out = ER / "v5/baselines"
    if a.ref_only:
        print("\n".join(L + V))
        return
    (out / "report.md").write_text("\n".join(head + L + V) + "\n")
    res["runs"] = served
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=float))
    if a.audit:
        (out / "audit.md").write_text("\n".join(A) + "\n")
    print("\n".join(head + L + V))
    print(json.dumps(served, indent=1))


if __name__ == "__main__":
    main()
