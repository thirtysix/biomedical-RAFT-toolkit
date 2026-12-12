#!/usr/bin/env python3
"""v5b verdict on the fresh blind-reader sample (08_v5b_fresh_sample.py), by the rule fixed before the V2 set was
built (runs/v5/NOTES.md, "Design and verdict rule"). Written and checked on stand-in arms before any v5b output.

Arms: v5 (job 3875512, seed 42), v5_s43 (the v5 set, seed 43), v5b (the V2 set, seed 42). A row is "answered" when the
response states yes or no and carries no abstention phrase (the gate scorer's primary reading).
v5b replaces v5 only if ALL hold on the fresh sample:
  (a) coverage of reader-answerable rows: v5b above both v5 runs, paired CI of v5b - v5 excluding 0, and the gain
      larger than |v5 - v5_s43|;
  (b) answers on rows the reader calls unsettled: v5b - v5 at most +5 points, upper CI below +10;
  (c) decisions agreeing with the reader's yes/no on rows both arms answer: v5b at least v5 - 3 points;
  (d) "no" side: coverage of rows the reader labels "no" not more than 5 points below v5's, and "Yes" stated on those
      rows not more than 3 points above v5's; the same two differences on the gate's labelled rows (a seen set)
      must stay inside the same limits.
Reader labels: yes / no / mixed / none. Rows are weighted by judge stratum (size / rows sampled); a row read by two
readers gives each label half its weight. Intervals: 2,000 bootstrap resamples of rows, 2.5-97.5 percentiles.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/evaluation/eval11k"))
from metrics import is_idk  # noqa: E402
from answer_accuracy import extract_decision  # noqa: E402

GD = ROOT / "evaluation_results/v5/gate"


def read_arm(path, keep=None):
    """{idx: 'yes' | 'no' | None (not answered)}"""
    out = {}
    for r in map(json.loads, open(path)):
        if keep is not None and r["idx"] not in keep:
            continue
        d = extract_decision(r["response"])
        out[r["idx"]] = d if d in ("yes", "no") and not is_idk(r["response"]) else None
    return out


def observations(lab, w):
    """[(row, label, weight)], a row with k reader labels gives each weight w/k."""
    return {q: [(l, w[q] / len(ls)) for l in ls] for q, ls in lab.items()}


def measures(arms, obs, rows):
    """Weighted measures for each arm on a list of rows (with repeats, for the bootstrap)."""
    m = {}
    for name, A in arms.items():
        acc = defaultdict(lambda: [0.0, 0.0])
        for q in rows:
            for l, wt in obs[q]:
                ans = A.get(q) is not None
                cls = "none" if l == "none" else "answers"
                acc[f"{cls}: answered"][0] += wt * ans
                acc[f"{cls}: answered"][1] += wt
                if l == "no":
                    acc["reader no: answered"][0] += wt * ans
                    acc["reader no: answered"][1] += wt
                    acc["reader no: says yes"][0] += wt * (A.get(q) == "yes")
                    acc["reader no: says yes"][1] += wt
        m[name] = {k: (a / b if b else float("nan")) for k, (a, b) in acc.items()}
    for name in arms:  # (c): agreement with the reader's yes/no on rows this arm AND v5 answer
        num = den = 0.0
        for q in rows:
            if arms[name].get(q) is None or arms["v5"].get(q) is None:
                continue
            for l, wt in obs[q]:
                if l in ("yes", "no"):
                    num += wt * (arms[name][q] == l)
                    den += wt
        m[name]["agrees with reader (rows v5 also answers)"] = num / den if den else float("nan")
    return m


KEYS = ("answers: answered", "none: answered", "agrees with reader (rows v5 also answers)", "reader no: answered",
        "reader no: says yes")


def block(arms, lab, w, rng, B=2000):
    obs = observations(lab, w)
    ids = sorted(lab)
    est = measures(arms, obs, ids)
    boots = [measures(arms, obs, [ids[i] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(B)]
    ci = {n: {k: np.nanpercentile([b[n][k] for b in boots], [2.5, 97.5]) for k in KEYS} for n in arms}
    dci = {n: {k: np.nanpercentile([b[n][k] - b["v5"][k] for b in boots], [2.5, 97.5]) for k in KEYS} for n in arms}
    return est, ci, dci


def table(est, ci, dci, arms):
    f = lambda x: "-" if x != x else f"{100 * x:.1f}"  # noqa: E731
    L = ["| measure | " + " | ".join(arms) + " | " + " | ".join(f"{n} - v5" for n in arms if n != "v5") + " |",
         "|---|" + "---|" * (2 * len(arms) - 1)]
    for k in KEYS:
        L.append(f"| {k} | " + " | ".join(f"{f(est[n][k])} [{100 * ci[n][k][0]:.0f}-{100 * ci[n][k][1]:.0f}]" for n in arms) + " | "
                 + " | ".join(f"{100 * (est[n][k] - est['v5'][k]):+.1f} ({100 * dci[n][k][0]:+.1f}..{100 * dci[n][k][1]:+.1f})"
                              for n in arms if n != "v5") + " |")
    return L


def load_labels(d):
    """{idx: [labels]} and the key, from labels_<k>.jsonl (key "<k>:<item>") or one labels.jsonl (key "<item>")."""
    key = json.load(open(d / "key.json"))
    lab = defaultdict(list)
    files = sorted(d.glob("labels_[0-9].jsonl")) or [d / "labels.jsonl"]
    for p in files:
        k = p.stem.split("_")[1] + ":" if "_" in p.stem else ""
        for x in map(json.loads, open(p)):
            assert x["label"] in ("yes", "no", "mixed", "none"), x
            lab[key["items"][f"{k}{x['item']}"]].append(x["label"])
    return dict(lab), key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "evaluation_results/v5b/verdict"))
    ap.add_argument("--v5", default=str(GD / "raw/pubmedqa_retrieval_v5.jsonl"))
    ap.add_argument("--s43", default=str(ROOT / "evaluation_results/v5b/raw/v5_s43/pubmedqa_retrieval_v5_s43.jsonl"))
    ap.add_argument("--v5b", default=str(ROOT / "evaluation_results/v5b/raw/v5b/pubmedqa_retrieval_v5b.jsonl"))
    ap.add_argument("--gate_v5", default=str(GD / "raw/gate_v5.jsonl"))
    ap.add_argument("--gate_s43", default=str(ROOT / "evaluation_results/v5b/raw/v5_s43/gate_v5_s43.jsonl"))
    ap.add_argument("--gate_v5b", default=str(ROOT / "evaluation_results/v5b/raw/v5b/gate_v5b.jsonl"))
    ap.add_argument("--judge", default=str(ROOT / "evaluation_results/v5/test_judge/judge.jsonl"))
    ap.add_argument("--no_gate", action="store_true")
    ap.add_argument("--out", default=None, help="report path (default <dir>/report.md)")
    a = ap.parse_args()
    D = Path(a.dir)
    rng = np.random.default_rng(0)
    names = ("v5", "v5_s43", "v5b")

    lab, key = load_labels(D)
    judge = {int(r["jid"].split(":")[0]): r["docs_answer"] for r in map(json.loads, open(a.judge))
             if r.get("docs_answer") in ("yes", "no", "mixed", "related", "none")}
    st = {q: ("pos" if j in ("yes", "no", "mixed") else "neg") for q, j in judge.items()}
    N, n_ = Counter(st.values()), Counter(st[q] for q in lab)
    w = {q: N[st[q]] / n_[st[q]] for q in lab}
    arms = dict(zip(names, (read_arm(p, set(lab)) for p in (a.v5, a.s43, a.v5b))))
    for n, A in arms.items():
        assert set(lab) <= set(A), (n, len(set(lab) - set(A)))
    est, ci, dci = block(arms, lab, w, rng)
    two = [q for q, ls in lab.items() if len(ls) == 2]
    agree = sum((lab[q][0] == "none") == (lab[q][1] == "none") for q in two)
    c = Counter((st[q], "none" if l == "none" else "answers") for q, ls in lab.items() for l in ls)
    L = ["# v5b verdict on a fresh blind-reader sample of PubMedQA real-retrieval rows", "",
         f"{len(lab)} rows ({n_['neg']} judge none/related, {n_['pos']} judge answerable; weighted to {N['neg']} / {N['pos']}), "
         f"{sum(len(v) for v in lab.values())} reader labels. Rows read by both readers: {len(two)}, same answered / "
         f"unsettled call on {agree}. Labels by stratum: judge none/related -> none {c['neg', 'none']}, answers {c['neg', 'answers']}; "
         f"judge answerable -> none {c['pos', 'none']}, answers {c['pos', 'answers']}.", "",
         "Arms: v5 (seed 42), v5_s43 (same set, seed 43), v5b (V2 set, seed 42). Percent, weighted; [95% interval].", ""]
    L += table(est, ci, dci, names)

    d = lambda k, n="v5b": est[n][k] - est["v5"][k]  # noqa: E731
    ka, kb, kc, kn, ky = KEYS
    seed = abs(d(ka, "v5_s43"))
    crit = {
        "a": bool(est["v5b"][ka] > max(est["v5"][ka], est["v5_s43"][ka]) and dci["v5b"][ka][0] > 0 and d(ka) > seed),
        "b": bool(d(kb) <= 0.05 and dci["v5b"][kb][1] < 0.10),
        "c": bool(d(kc) >= -0.03),
        "d": bool(d(kn) >= -0.05 and d(ky) <= 0.03),
    }
    res = {"fresh": {n: est[n] for n in names}, "seed_spread": {k: abs(d(k, "v5_s43")) for k in KEYS}}

    if not a.no_gate:
        meta = {m["idx"]: m for m in map(json.loads, open(ROOT / "data/processed/v5_gate/prompts/meta.jsonl"))}
        own = {i: m["qidx"] for i, m in meta.items() if m["render"] == "train" and m["set"] == "gate"}
        hitsg = [json.loads(l) for l in open(ROOT / "data/processed/v5_gate/gate_hits.jsonl")]
        gj = {j["jid"]: j for j in map(json.loads, open(ROOT / "data/processed/v5_gate/gate_judge.jsonl")) if j.get("parsed")}
        gst = {h["idx"]: ("neg" if (gj.get(f"{h['idx']}:src") or gj.get(f"{h['idx']}:nosrc") or {}).get("docs_answer") in ("none", "related") else "pos")
               for h in hitsg}
        gkey = {int(i): q for i, q in json.load(open(GD / "hand/key_r2.json"))["items"].items()}
        glab = {gkey[x["item"]]: [x["label"]] for x in map(json.loads, open(GD / "hand/labels_r2.jsonl"))}
        gN, gn = Counter(gst.values()), Counter(gst[q] for q in glab)
        gw = {q: gN[gst[q]] / gn[gst[q]] for q in glab}
        garms = {n: {own[i]: v for i, v in read_arm(p, set(own)).items()} for n, p in zip(names, (a.gate_v5, a.gate_s43, a.gate_v5b))}
        gest, gci, gdci = block(garms, glab, gw, rng)
        L += ["", f"## The gate's {len(glab)} labelled rows (a seen set: read for diagnosis before v5b was built)", ""] + table(gest, gci, gdci, names)
        gcov = {n: np.mean([v is not None for v in garms[n].values()]) for n in names}
        L += ["", "Gate coverage (all 600): " + ", ".join(f"{n} {100 * gcov[n]:.1f}" for n in names) + "."]
        gd = lambda k: gest["v5b"][k] - gest["v5"][k]  # noqa: E731
        crit["d"] = bool(crit["d"] and gd(kn) >= -0.05 and gd(ky) <= 0.03)
        res["gate"] = {n: gest[n] for n in names}
        res["gate_coverage"] = {n: float(gcov[n]) for n in names}

    ok = all(crit.values())
    L += ["", "## Verdict by the rule written before the set was built", "",
          f"- (a) coverage of reader-answerable rows: v5b {100 * est['v5b'][ka]:.1f} vs v5 {100 * est['v5'][ka]:.1f} and v5_s43 "
          f"{100 * est['v5_s43'][ka]:.1f}; v5b - v5 {100 * d(ka):+.1f} ({100 * dci['v5b'][ka][0]:+.1f}..{100 * dci['v5b'][ka][1]:+.1f}); "
          f"seed spread {100 * seed:.1f}: **{'pass' if crit['a'] else 'fail'}**",
          f"- (b) answers on unsettled rows: v5b - v5 {100 * d(kb):+.1f} (upper {100 * dci['v5b'][kb][1]:+.1f}; limits +5, +10): **{'pass' if crit['b'] else 'fail'}**",
          f"- (c) agreement with the reader on rows both answer: v5b - v5 {100 * d(kc):+.1f} (limit -3): **{'pass' if crit['c'] else 'fail'}**",
          f"- (d) \"no\" side: coverage of reader-no rows {100 * d(kn):+.1f} (limit -5), \"Yes\" on them {100 * d(ky):+.1f} (limit +3)"
          + ("" if a.no_gate else f"; gate {100 * gd(kn):+.1f} and {100 * gd(ky):+.1f}") + f": **{'pass' if crit['d'] else 'fail'}**", "",
          f"**{'v5b replaces v5.' if ok else 'No measurable improvement: v5 stands.'}** Seed spread of v5 (|v5 - v5_s43|): "
          + ", ".join(f"{k} {100 * res['seed_spread'][k]:.1f}" for k in KEYS) + "."]
    res.update(criteria=crit, v5b_replaces_v5=ok)
    out = Path(a.out) if a.out else D / "report.md"
    out.write_text("\n".join(L) + "\n")
    out.with_name(out.stem.replace("report", "metrics") + ".json").write_text(json.dumps(res, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
