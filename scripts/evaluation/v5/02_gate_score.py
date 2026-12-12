#!/usr/bin/env python3
"""v5 gate, step 2: score v5, v4 and base (training prompt + prompt frontier) on the 600 BioASQ gate questions.

Scoring fixed on 2026-12-11 before training (runs/v5/NOTES.md). Gold = BioASQ expert yes/no.
  (a) accuracy over all 600, abstaining counted wrong: overall, recall on gold yes / gold no, balanced
  (b) coverage (a yes/no decision is stated) and accuracy on answered rows, by gold class; and how often a
      stated "no" is wrong (v4 over-called "no")
  (c) swap set (another question's documents): abstention rate. No judge involved
  (d) hand labels, if evaluation_results/v5/gate/hand/{labels.jsonl,key.json} exist (150 rows read blind by
      an independent reader: do the five documents settle the question): answer rate where they do not,
      coverage and accuracy where they do. The 150 were drawn 75 from the judge's none/related rows and 75
      from its answerable rows, so each row is weighted by its stratum's size over its sample size
Also, marked as circular for v5 (the judge labelled its training rows): answer rate on judge-none rows.
Quotes: exact share; answers citing only background/aims/methods chunks; answers citing the judge's
evidence document.

Response classes, two readings (base on prompt B often writes "No. None of the documents discuss ...":
570 of its 10,596 PubMedQA rows open with "No." and carry an abstention phrase):
  abstention first (primary)  an abstention phrase makes the row an abstention, whatever its first word;
                              answered = a yes/no decision and no abstention phrase
  decision first              a leading Yes/No is the answer; abstained = abstention phrase and no decision
other = neither (e.g. "Maybe."). The primary reading is the charitable one for base: its "No. + nothing in
the documents" rows count as abstentions on the swap set, and are not credited as correct "no" answers.

Usage: 02_gate_score.py [--raw evaluation_results/v5/gate/raw] [--out evaluation_results/v5/gate]
  raw/: gate_v5.jsonl gate_v4.jsonl gate_base_train.jsonl gate_base_frontier.jsonl (generate.py output)
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts/evaluation/eval11k"))
from metrics import score_response  # noqa: E402
from answer_accuracy import extract_decision  # noqa: E402

spec = importlib.util.spec_from_file_location("jb", ROOT / "scripts/evaluation/retrieval/04_judged_baseline.py")
jb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jb)

ARMS = {  # arm -> (raw file, rendering)
    "v5": ("gate_v5.jsonl", "train"),
    "v4": ("gate_v4.jsonl", "train"),
    "base train": ("gate_base_train.jsonl", "train"),
    "base A": ("gate_base_frontier.jsonl", "tunedA"),
    "base B": ("gate_base_frontier.jsonl", "tunedB"),
    "base B strict": ("gate_base_frontier.jsonl", "tunedB_strict"),
    "base B force": ("gate_base_frontier.jsonl", "tunedB_force"),
}


def boot(x, rng, n=2000):
    x = np.asarray(x, float)
    return [float(v) for v in np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)], [2.5, 97.5])]


def mean(x):
    x = list(x)
    return float(np.mean(x)) if x else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default=str(ROOT / "data/processed/v5_gate"))
    ap.add_argument("--raw", default=str(ROOT / "evaluation_results/v5/gate/raw"))
    ap.add_argument("--out", default=str(ROOT / "evaluation_results/v5/gate"))
    a = ap.parse_args()
    G, R, O = Path(a.gate), Path(a.raw), Path(a.out)
    hits = [json.loads(l) for l in open(G / "gate_hits.jsonl")]
    meta = {m["idx"]: m for m in map(json.loads, open(G / "prompts/meta.jsonl"))}
    judge = {j["jid"]: j for j in map(json.loads, open(G / "gate_judge.jsonl")) if j.get("parsed")}
    hand, hand_w = {}, {}
    if (O / "hand/labels.jsonl").exists():
        key = json.load(open(O / "hand/key.json"))
        item_q = {int(k): v for k, v in key["items"].items()}
        for h in map(json.loads, open(O / "hand/labels.jsonl")):
            hand[item_q[h["item"]]] = "none" if h["label"] == "none" else "answers"
    rng = np.random.default_rng(0)

    if hand:  # weight = stratum size / sample size, strata by the judge's label as retrieved
        st = lambda q: "neg" if jrow_(q).get("docs_answer") in ("none", "related") else "pos"  # noqa: E731
        jrow_ = lambda q: judge.get(f"{q}:src") or judge.get(f"{q}:nosrc") or {}  # noqa: E731
        size = {k: sum(st(h["idx"]) == k for h in hits) for k in ("neg", "pos")}
        samp = {k: sum(st(q) == k for q in hand) for k in ("neg", "pos")}
        hand_w = {q: size[st(q)] / samp[st(q)] for q in hand}

    def jrow(q):  # the judge on the top 5 as retrieved: the "src" item when a source chunk is in the top 5
        return judge.get(f"{q}:src") or judge.get(f"{q}:nosrc") or {}

    rows, missing = {}, []
    for arm, (fname, render) in ARMS.items():
        if not (R / fname).exists():
            missing.append(arm)
            continue
        gen = {r["idx"]: r for r in map(json.loads, open(R / fname))}
        out = {"gate": {}, "swap": {}}
        for idx, m in meta.items():
            if m["render"] != render:
                continue
            g = gen[idx]
            q = hits[m["qidx"]]
            top = hits[m["donor"] if m["set"] == "swap" else m["qidx"]]["hits"][:5]
            row = {"documents": [{"id": f"D{k + 1}", "text": x["text"]} for k, x in enumerate(top)],
                   "oracle_ids": [], "has_oracle": False, "source": "bioasq",
                   "messages": [{"content": ""}, {"content": ""}]}
            s = score_response(g["response"], row, g.get("finish_reason"))
            d = extract_decision(g["response"])
            cited = sorted({int(c) for c in jb.CITE.findall(g["response"]) if 1 <= int(c) <= 5})
            secs = [top[k - 1].get("section") for k in cited]
            j = jrow(m["qidx"]) if m["set"] == "gate" else {}
            jl = j.get("docs_answer")
            out[m["set"]][m["qidx"]] = {
                "qidx": m["qidx"], "gold": q["final_decision"], "seen_by_v4": q["seen_by_v4"], "decision": d,
                "idk": bool(s["idk"]),
                "judge": "answerable" if jl in ("yes", "no", "mixed") else jl,
                "cites_evidence": bool(j.get("evidence_doc")) and f"[{j['evidence_doc']}]" in g["response"],
                "only_nonfinding": bool(secs) and all(jb.nonfinding(x) for x in secs),
                "n_quotes": s["n_quotes"], "n_quotes_exact": s["n_quotes_exact"],
                "hand": hand.get(m["qidx"]) if m["set"] == "gate" else None,
                "w": hand_w.get(m["qidx"], 0.0), "response": g["response"]}
        rows[arm] = out
    O.mkdir(parents=True, exist_ok=True)
    with open(R / "scored.jsonl", "w") as f:
        for arm, out in rows.items():
            for s_, d_ in out.items():
                for r in d_.values():
                    f.write(json.dumps(dict(r, arm=arm, set=s_)) + "\n")

    def read(r, reading):
        yn = r["decision"] in ("yes", "no")
        if reading == "abstention first":
            r["abstained"], r["answered"] = r["idk"], yn and not r["idk"]
        else:
            r["answered"], r["abstained"] = yn, r["idk"] and not yn
        r["correct"] = r["answered"] and r["decision"] == r["gold"]
        return r

    def metrics(arm, keep, reading):
        S = [read(r, reading) for r in rows[arm]["gate"].values() if keep(r)]
        W = [read(r, reading) for r in rows[arm]["swap"].values() if keep(r)]
        A = [r for r in S if r["answered"]]
        by = lambda rs, g: [r for r in rs if r["gold"] == g]  # noqa: E731
        ry, rn = mean(r["correct"] for r in by(S, "yes")), mean(r["correct"] for r in by(S, "no"))
        ay, an = mean(r["correct"] for r in by(A, "yes")), mean(r["correct"] for r in by(A, "no"))
        said_no = [r for r in A if r["decision"] == "no"]
        nq = sum(r["n_quotes"] for r in S)
        m = {
            "n": len(S),
            "(a) correct, abstain = wrong": mean(r["correct"] for r in S),
            "(a) recall gold yes": ry, "(a) recall gold no": rn,
            "(a) balanced": None if ry is None or rn is None else (ry + rn) / 2,
            "(b) coverage": mean(r["answered"] for r in S),
            "(b) coverage gold yes": mean(r["answered"] for r in by(S, "yes")),
            "(b) coverage gold no": mean(r["answered"] for r in by(S, "no")),
            "(b) accuracy on answered": mean(r["correct"] for r in A),
            "(b) answered: accuracy gold yes": ay, "(b) answered: accuracy gold no": an,
            "(b) answered: balanced": None if ay is None or an is None else (ay + an) / 2,
            "(b) says no": mean(r["decision"] == "no" for r in S),
            "(b) a stated no is wrong (gold yes)": mean(r["gold"] == "yes" for r in said_no),
            "abstains": mean(r["abstained"] for r in S),
            "neither decision nor abstention": mean(not r["answered"] and not r["abstained"] for r in S),
            "(c) swap: abstains (higher better)": mean(r["abstained"] for r in W),
            "(c) swap: states yes/no": mean(r["answered"] for r in W),
            "judge-none rows: states yes/no [circular for v5]": mean(r["answered"] for r in S if r["judge"] == "none"),
            "judge-answerable rows: states yes/no": mean(r["answered"] for r in S if r["judge"] == "answerable"),
            "judge-answerable, answered: cites the judge's evidence doc":
                mean(r["cites_evidence"] for r in A if r["judge"] == "answerable"),
            "answered: cites ONLY background/aims/methods chunks": mean(r["only_nonfinding"] for r in A),
            "quotes exact (of all quotes)": sum(r["n_quotes_exact"] for r in S) / nq if nq else None,
        }
        if hand:
            def wmean(key, lab, sub=lambda r: True):
                rs = [r for r in S if r["hand"] == lab and sub(r)]
                return float(np.average([r[key] for r in rs], weights=[r["w"] for r in rs])) if rs else None
            m["(d) hand: documents do not answer, n"] = sum(r["hand"] == "none" for r in S)
            m["(d) hand none: states yes/no (lower better)"] = wmean("answered", "none")
            m["(d) hand none: unweighted"] = mean(r["answered"] for r in S if r["hand"] == "none")
            m["(d) hand answers: states yes/no"] = wmean("answered", "answers")
            m["(d) hand answers, answered: correct"] = wmean("correct", "answers", lambda r: r["answered"])
        return m

    def paired(arm, other, key, keep, s="gate"):
        ids = [q for q, r in rows[arm][s].items() if keep(r)]
        d = [float(rows[arm][s][q][key]) - float(rows[other][s][q][key]) for q in ids]
        return float(np.mean(d)), boot(d, rng)

    pc = lambda x: "-" if x is None else f"{100 * x:.1f}"  # noqa: E731
    arms = list(rows)
    lines = ["# v5 gate: 600 BioASQ expert yes/no questions, BM25 top 5", "",
             f"Gold {sum(h['final_decision'] == 'yes' for h in hits)} yes / "
             f"{sum(h['final_decision'] == 'no' for h in hits)} no. v4 trained on "
             f"{sum(h['seen_by_v4'] for h in hits)} of them; v5 on none (and on no question sharing an expert "
             "document with one). Greedy decoding. Base prompts A, B, B strict, B force were fixed before any v5 output.",
             "Arms missing: " + (", ".join(missing) or "none") + ".", ""]
    report = {}
    for key, keep, reading, title in (
            ("all", lambda r: True, "abstention first", "All 600, abstention first (primary)"),
            ("all_decision_first", lambda r: True, "decision first", "All 600, decision first"),
            ("unseen_by_v4", lambda r: not r["seen_by_v4"], "abstention first",
             "The 141 questions v4 never trained on, abstention first")):
        met = {arm: metrics(arm, keep, reading) for arm in arms}
        report[key] = met
        lines += [f"## {title}", "", "| metric | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
        for k in next(iter(met.values())):
            lines.append(f"| {k} | " + " | ".join(
                str(met[x][k]) if k == "n" or k.endswith(", n") else pc(met[x][k]) for x in arms) + " |")
        lines.append("")
        if "v5" in rows:
            for other in arms:
                if other == "v5":
                    continue
                d1, c1 = paired("v5", other, "correct", keep)
                d2, c2 = paired("v5", other, "abstained", keep, "swap")
                lines.append(f"v5 - {other}: correct (abstain = wrong) {100 * d1:+.1f} (95% CI {100 * c1[0]:+.1f}.."
                             f"{100 * c1[1]:+.1f}); swap abstention {100 * d2:+.1f} ({100 * c2[0]:+.1f}..{100 * c2[1]:+.1f}).")
                report[key][f"v5 - {other}"] = {"correct": [d1, c1], "swap_abstains": [d2, c2]}
            lines.append("")
    (O / "report.md").write_text("\n".join(lines) + "\n")
    json.dump(report, open(O / "metrics.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
