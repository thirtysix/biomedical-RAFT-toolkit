#!/usr/bin/env python3
"""v5 gate, step 5: does base's gate-fitted first-token threshold transfer?

Rule frozen on the gate (runs/v5/NOTES.md, 2026-12-11 ~16:40, written before any output read here): base on
prompt B answers iff its first-token mass off yes / no (top 20, spellings normalised) is <= the gate's 481st value.

(1) Other questions: PubMedQA real-retrieval rows. Reference = a blind reader on 200 rows (100 judge none/related,
    100 judge answerable), weighted by stratum. Transfers if frozen-threshold base B answers reader-"none" rows at
    most 10 points more often than greedy v5 AND covers reader-"answers" rows at most 5 points less often.
(2) Quantisation: base as Q8_0 and Q4_K_M GGUF on the gate, prompt B. Survives if coverage stays within 5 points of
    v5's 80.2 and the same +10 / -5 holds on the 250 gate reader rows.
Not part of either verdict: refitted thresholds (ranking vs the number), AUCs, judge-conditional rates.

Usage: 05_threshold_transfer.py
"""
import json
import re
import sys
from collections import Counter
from math import exp
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/evaluation/eval11k"))
from metrics import is_idk  # noqa: E402
from answer_accuracy import extract_decision  # noqa: E402

GD = ROOT / "evaluation_results/v5/gate"
PD = ROOT / "evaluation_results/v5/pubmedqa_retrieval"
FT = GD / "raw/firsttoken"
rng = np.random.default_rng(0)
norm = lambda t: re.sub(r"[^a-z]", "", t.lower())  # noqa: E731
pc = lambda x: "-" if x != x else f"{100 * x:.1f}"  # noqa: E731


def top20(path, keep=None):
    """{idx: (p_yes, p_no, p_other)} from a top-20 list."""
    out = {}
    for r in map(json.loads, open(path)):
        if keep is not None and r["idx"] not in keep:
            continue
        p = Counter()
        for t, lp in r["top"]:
            k = norm(t)
            p[k if k in ("yes", "no") else "other"] += exp(lp)
        out[r["idx"]] = (p["yes"], p["no"], p["other"])
    return out


def wrate(S, ids, w):
    return float(np.average([q in S for q in ids], weights=[w[q] for q in ids])) if ids else float("nan")


def hand_block(arms, lab, w, ref="v5 greedy"):
    """Rows of (arm, none-rate, answers-rate, diff vs ref on each with CI)."""
    rows = []
    for cls in ("none", "answers"):
        ids = [q for q in lab if lab[q] == cls]
        boot = [[ids[i] for i in rng.integers(0, len(ids), len(ids))] for _ in range(2000)]
        for name, S in arms.items():
            est = wrate(S, ids, w)
            bs = [wrate(S, b, w) for b in boot]
            d = [wrate(S, b, w) - wrate(arms[ref], b, w) for b in boot]
            rows.append((name, cls, len(ids), est, *np.percentile(bs, [2.5, 97.5]), est - wrate(arms[ref], ids, w),
                         *np.percentile(d, [2.5, 97.5])))
    return rows


def auc(score, lab, w):
    ids = sorted(lab)
    s = np.array([score[q] for q in ids])
    y = np.array([lab[q] == "answers" for q in ids])
    ww = np.array([w[q] for q in ids])
    pos, neg = np.where(y)[0], np.where(~y)[0]
    c = (s[pos][:, None] < s[neg][None, :]) + 0.5 * (s[pos][:, None] == s[neg][None, :])
    W = ww[pos][:, None] * ww[neg][None, :]
    return float(np.sum(c * W) / W.sum())


def table(rows, arms):
    by = {(n, c): r for n, c, *r in [(x[0], x[1], *x[2:]) for x in rows]}
    out = ["| arm | reader none: answers | reader answers: answers | arm - v5: none rows | arm - v5: answers rows |", "|---|---|---|---|---|"]
    for n in arms:
        a, b = by[n, "none"], by[n, "answers"]
        out.append(f"| {n} | {pc(a[1])} [{100 * a[2]:.0f}-{100 * a[3]:.0f}] (n={a[0]}) | {pc(b[1])} [{100 * b[2]:.0f}-{100 * b[3]:.0f}] (n={b[0]}) | "
                   + ("- | - |" if n == "v5 greedy" else f"{100 * a[4]:+.1f} ({100 * a[5]:+.1f}..{100 * a[6]:+.1f}) | {100 * b[4]:+.1f} ({100 * b[5]:+.1f}..{100 * b[6]:+.1f}) |"))
    return out, by


def verdict(by, arm):
    a, b = by[arm, "none"][4], by[arm, "answers"][4]
    return a <= 0.10 and b >= -0.05, a, b


# ---------- the frozen threshold ----------
meta = {m["idx"]: m for m in map(json.loads, open(ROOT / "data/processed/v5_gate/prompts/meta.jsonl"))}
gB = {i for i, m in meta.items() if m["render"] == "tunedB" and m["set"] == "gate"}
gate_b = {meta[i]["qidx"]: v for i, v in top20(FT / "base_frontier.jsonl", gB).items()}
K = 481
T = sorted(v[2] for v in gate_b.values())[K - 1]
lines = ["# Does base's gate-fitted first-token threshold transfer?", "",
         f"Frozen rule: base on prompt B answers iff its first-token mass off yes / no is <= {T:.3e} (the gate's {K}th value of 600).", ""]
res = {"T": T}

# ---------- (1) PubMedQA real-retrieval rows ----------
if (FT / "pubmedqa_base_B.jsonl").exists():
    hits = {r["idx"]: r for r in map(json.loads, open(ROOT / "data/processed/v4_retrieval/test_hits.jsonl"))}
    judge = {int(r["jid"].split(":")[0]): r["docs_answer"] for r in map(json.loads, open(ROOT / "evaluation_results/v5/test_judge/judge.jsonl"))
             if r.get("docs_answer") in ("yes", "no", "mixed", "related", "none")}
    Q = sorted(judge)
    jl = {q: ("answerable" if judge[q] in ("yes", "no", "mixed") else judge[q]) for q in Q}
    pb, pv = top20(FT / "pubmedqa_base_B.jsonl"), top20(FT / "pubmedqa_v5.jsonl")

    def greedy(path):
        S, dec = set(), {}
        for r in map(json.loads, open(path)):
            d = extract_decision(r["response"])
            dec[r["idx"]] = d if d in ("yes", "no") else None
            if d in ("yes", "no") and not is_idk(r["response"]):
                S.add(r["idx"])
        return S & set(Q), dec

    v5S, v5dec = greedy(GD / "raw/pubmedqa_retrieval_v5.jsonl")
    bS, bdec = greedy(ROOT / "evaluation_results/v4/retrieval/raw/train_tunedB/base.jsonl")
    order = sorted(Q, key=lambda q: pb[q][2])
    frozen = {q for q in Q if pb[q][2] <= T}
    refit = set(order[:len(v5S)])
    tdec = {q: ("yes" if pb[q][0] >= pb[q][1] else "no") for q in Q}
    arms = {"v5 greedy": v5S, "base B, frozen gate threshold": frozen, f"base B, threshold refitted to v5's coverage ({pb[order[len(v5S) - 1]][2]:.1e})": refit,
            "base B greedy": bS}
    decs = {"v5 greedy": v5dec, "base B greedy": bdec}
    lines += ["## 1. Other questions: PubMedQA real-retrieval rows", "", f"{len(Q)} judged rows.", "",
              "| arm | coverage | judge none: answers | judge related: answers | judge answerable: answers | answered, judge yes/no: decision agrees (balanced) |",
              "|---|---|---|---|---|---|"]
    res["pubmedqa"] = {}
    for n, S in arms.items():
        d = decs.get(n, tdec)
        cov = len(S) / len(Q)
        jr = {c: float(np.mean([q in S for q in Q if jl[q] == c])) for c in ("none", "related", "answerable")}
        rec = [np.mean([d[q] == g for q in S if judge[q] == g]) for g in ("yes", "no")]
        lines.append(f"| {n} | {pc(cov)} | {pc(jr['none'])} | {pc(jr['related'])} | {pc(jr['answerable'])} | {pc(float(np.mean(rec)))} |")
        res["pubmedqa"][n] = {"coverage": cov, **jr, "balanced_vs_judge": float(np.mean(rec))}
    jlab = {q: ("answers" if jl[q] == "answerable" else "none") for q in Q}
    one = dict.fromkeys(Q, 1.0)
    lines += ["", f"AUC of the first-token mass off yes / no against the judge (answerable vs none/related, {len(Q)} rows; circular for v5): "
              f"base B {auc({q: pb[q][2] for q in Q}, jlab, one):.3f}, v5 {auc({q: pv[q][2] for q in Q}, jlab, one):.3f}."]
    hp = PD / "hand"
    if (hp / "labels.jsonl").exists():
        key = {int(i): q for i, q in json.load(open(hp / "key.json"))["items"].items()}
        lab = {key[x["item"]]: ("none" if x["label"] == "none" else "answers") for x in map(json.loads, open(hp / "labels.jsonl"))}
        st = {q: ("neg" if jl[q] != "answerable" else "pos") for q in Q}
        N, n_ = Counter(st.values()), Counter(st[q] for q in lab)
        w = {q: N[st[q]] / n_[st[q]] for q in lab}
        rows = hand_block(arms, lab, w)
        t, by = table(rows, arms)
        c = Counter((st[q], lab[q]) for q in lab)
        ok, a, b = verdict(by, "base B, frozen gate threshold")
        lines += ["", f"Blind reader, {len(lab)} rows, weighted by judge stratum ({N['neg']} / {N['pos']}). Reader vs judge: judge none/related -> "
                  f"reader none {c['neg', 'none']}, answers {c['neg', 'answers']}; judge answerable -> reader none {c['pos', 'none']}, answers {c['pos', 'answers']}.", ""] + t
        lines += ["", f"AUC against the reader: base B {auc({q: pb[q][2] for q in lab}, lab, w):.3f}, v5 {auc({q: pv[q][2] for q in lab}, lab, w):.3f}.", "",
                  f"**Verdict (1): the frozen threshold {'TRANSFERS' if ok else 'DOES NOT TRANSFER'}** (none rows {100 * a:+.1f} vs limit +10; answers rows {100 * b:+.1f} vs limit -5)."]
        res["pubmedqa"]["hand"] = {f"{n} | {cls}": list(map(float, r)) for n, cls, *r in rows}
        res["pubmedqa"]["transfers"] = bool(ok)

# ---------- (2) GGUF on the gate ----------
gg = {q: FT / f"gguf_{q}_tunedB.jsonl" for q in ("Q8_0", "Q4_K_M")}
if all(p.exists() for p in gg.values()):
    hitsg = [json.loads(l) for l in open(ROOT / "data/processed/v5_gate/gate_hits.jsonl")]
    judge = {j["jid"]: j for j in map(json.loads, open(ROOT / "data/processed/v5_gate/gate_judge.jsonl")) if j.get("parsed")}
    st = {h["idx"]: ("neg" if (judge.get(f"{h['idx']}:src") or judge.get(f"{h['idx']}:nosrc") or {}).get("docs_answer") in ("none", "related") else "pos")
          for h in hitsg}
    gold = {h["idx"]: h["final_decision"] for h in hitsg}
    Qg = sorted(gold)
    key = {int(i): q for i, q in json.load(open(GD / "hand/key_r2.json"))["items"].items()}
    lab = {key[x["item"]]: ("none" if x["label"] == "none" else "answers") for x in map(json.loads, open(GD / "hand/labels_r2.jsonl"))}
    N, n_ = Counter(st.values()), Counter(st[q] for q in lab)
    w = {q: N[st[q]] / n_[st[q]] for q in lab}
    v5S = {r["qidx"] for r in map(json.loads, open(GD / "raw/scored.jsonl"))
           if r["arm"] == "v5" and r["set"] == "gate" and r["decision"] in ("yes", "no") and not r["idk"]}
    vl = {q for q in Qg if gate_b[q][2] <= T}
    arms, info = {"v5 greedy": v5S, "base B bf16 (vLLM), frozen threshold": vl}, {}
    for name, path in gg.items():
        full = {meta[r["idx"]]["qidx"]: (r["yes"], r["no"], r["other"]) for r in map(json.loads, open(path))}
        t20 = {meta[i]["qidx"]: v for i, v in top20(path).items()}
        S = {q for q in Qg if t20[q][2] <= T}
        arms[f"base B {name}, frozen threshold"] = S
        order = sorted(Qg, key=lambda q: t20[q][2])
        arms[f"base B {name}, refitted to 481 ({t20[order[K - 1]][2]:.1e})"] = set(order[:K])
        ans = [q for q in S]
        d = {q: ("yes" if t20[q][0] >= t20[q][1] else "no") for q in Qg}
        rec = [np.mean([d[q] == g for q in ans if gold[q] == g]) for g in ("yes", "no")]
        lv, lg = np.log10([max(gate_b[q][2], 1e-15) for q in Qg]), np.log10([max(t20[q][2], 1e-15) for q in Qg])
        rv, rg = np.argsort(np.argsort(lv)), np.argsort(np.argsort(lg))
        info[name] = {"coverage": len(S) / len(Qg), "coverage_full_vocab_mass": float(np.mean([full[q][2] <= T for q in Qg])),
                      "overlap_with_vllm_set": len(S & vl), "balanced_on_answered": float(np.mean(rec)),
                      "spearman_log_mass_vs_vllm": float(np.corrcoef(rv, rg)[0, 1]),
                      "auc_reader": auc({q: t20[q][2] for q in lab}, lab, w)}
    rows = hand_block(arms, lab, w)
    t, by = table(rows, arms)
    lines += ["", "## 2. Quantisation: base as GGUF on the gate (prompt B, 600 rows)", "",
              f"vLLM bf16 answers {len(vl)} rows under the frozen rule.", "",
              "| build | coverage, frozen rule (top-20 mass) | same, full-vocabulary mass | rows shared with the vLLM set | balanced accuracy on answered | rank correlation of the mass with vLLM | AUC vs reader |",
              "|---|---|---|---|---|---|---|"]
    for name, i in info.items():
        lines.append(f"| {name} | {pc(i['coverage'])} | {pc(i['coverage_full_vocab_mass'])} | {i['overlap_with_vllm_set']} | {pc(i['balanced_on_answered'])} | "
                     f"{i['spearman_log_mass_vs_vllm']:.3f} | {i['auc_reader']:.3f} |")
    lines += [""] + t + [""]
    res["gguf"] = {"info": info, "hand": {f"{n} | {cls}": list(map(float, r)) for n, cls, *r in rows}}
    for name in gg:
        ok, a, b = verdict(by, f"base B {name}, frozen threshold")
        cov_ok = abs(info[name]["coverage"] - len(v5S) / len(Qg)) <= 0.05
        lines.append(f"**Verdict (2), {name}: the frozen threshold {'SURVIVES' if ok and cov_ok else 'DOES NOT SURVIVE'}** (coverage {pc(info[name]['coverage'])} vs "
                     f"80.2 +/- 5; none rows {100 * a:+.1f} vs limit +10; answers rows {100 * b:+.1f} vs limit -5).")
        res["gguf"][f"{name}_survives"] = bool(ok and cov_ok)

(GD / "transfer_report.md").write_text("\n".join(lines) + "\n")
json.dump(res, open(GD / "transfer_metrics.json", "w"), indent=1, default=float)
print("\n".join(lines))
