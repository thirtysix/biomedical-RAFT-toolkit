#!/usr/bin/env python3
"""Readers from other model families against the Claude agent readers, on the 750 blind-read rows.

Bars and rules were fixed in runs/v5/NOTES.md ("the reader check") before any reader output:
  usable reader   settled / unsettled call matches the Claude reader on >= 85% of rows on each set, kappa >= 0.6
  table stands    under every labelling (Claude, each new reader, majority of the three families), on both sets,
                  v5 within 10 points of Qwen4 35B-A3B on (1) and the 4-9B models at least 20 points above v5
  expert snippets gate rows where a chunk in view contains a BioASQ expert snippet (normalised, >= 40 chars): how
                  many each reader calls unsettled
(1) = answers on reader-unsettled rows, (2) = answers on reader-answerable rows (12_baseline_score.py).

  14_reader_agreement.py [--readers glm-5.3,kimi-k3.1-pro]  -> evaluation_results/v5/readers/{report.md,metrics.json}
"""
import argparse
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ER = ROOT / "evaluation_results"
spec = importlib.util.spec_from_file_location("bs", Path(__file__).with_name("12_baseline_score.py"))
bs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bs)
norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()  # noqa: E731
b = lambda l: "none" if l == "none" else "answers"  # noqa: E731


def kappa(pairs):
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    cx, cy = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(cx[k] * cy[k] for k in cx) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def majority(votes):
    """votes: 4-class labels from three families -> one 4-class label."""
    if sum(v == "none" for v in votes) * 2 > len(votes):
        return "none"
    d = Counter(v for v in votes if v != "none")
    top = d.most_common()
    return top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else "mixed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readers", default="glm-5.3,kimi-k3.1-pro")
    a = ap.parse_args()
    readers = a.readers.split(",")
    sets, resp, _, _ = bs.load()
    lab = {}
    for r in readers:
        rows = [x for x in map(json.loads, open(ER / f"v5/readers/{r}.jsonl")) if x.get("label")]
        lab[r] = {x["jid"]: x["label"] for x in rows}
    f = lambda x: "-" if x != x else f"{100 * x:.1f}"  # noqa: E731
    res, L, ok_reader = {"agreement": {}, "table": {}}, [], {r: True for r in readers}
    L += ["# Readers from other model families on the 750 blind-read rows", "",
          "Claude = the agent readers behind every earlier figure. New readers read the same items under the same rule "
          "text, one item per call. Bar: settled / unsettled call matches Claude on >= 85% of rows, kappa >= 0.6, on each set.", ""]
    for name, S in sets.items():
        ids = sorted(S["rows"])
        miss = {r: sum(f"{name}:{q}" not in lab[r] for q in ids) for r in readers}
        assert not any(miss.values()), miss
        tot = sum(S["w"].values())
        L += [f"## {name}: {len(ids)} rows", "", "| reader | matches Claude, settled / unsettled | kappa | same 4-class label | "
              "share unsettled (weighted) | low confidence |", "|---|---|---|---|---|---|"]
        c_none = sum(S["w"][q] * sum(l == "none" for l in S["rows"][q]) / len(S["rows"][q]) for q in ids) / tot
        L.append(f"| Claude | | | | {f(c_none)} | |")
        res["agreement"][name] = {"Claude": {"share_none": c_none}}
        for r in readers:
            m = sum(sum(b(l) == b(lab[r][f"{name}:{q}"]) for l in S["rows"][q]) / len(S["rows"][q]) for q in ids) / len(ids)
            m4 = sum(sum(l == lab[r][f"{name}:{q}"] for l in S["rows"][q]) / len(S["rows"][q]) for q in ids) / len(ids)
            k = kappa([(b(S["rows"][q][0]), b(lab[r][f"{name}:{q}"])) for q in ids if len({b(l) for l in S["rows"][q]}) == 1])
            sn = sum(S["w"][q] * (lab[r][f"{name}:{q}"] == "none") for q in ids) / tot
            conf = {x["jid"]: x.get("confidence") for x in map(json.loads, open(ER / f"v5/readers/{r}.jsonl")) if x.get("label")}
            low = sum(conf[f"{name}:{q}"] == "low" for q in ids) / len(ids)
            ok_reader[r] &= m >= 0.85 and k >= 0.6
            L.append(f"| {r} | {f(m)} | {k:.2f} | {f(m4)} | {f(sn)} | {f(low)} |")
            res["agreement"][name][r] = {"match_binary": m, "kappa": k, "match_4class": m4, "share_none": sn, "low_conf": low}
        if len(readers) == 2:
            x, y = readers
            mm = sum(b(lab[x][f"{name}:{q}"]) == b(lab[y][f"{name}:{q}"]) for q in ids) / len(ids)
            all3 = sum(len({b(lab[x][f"{name}:{q}"]), b(lab[y][f"{name}:{q}"])} | {b(l) for l in S["rows"][q]}) == 1 for q in ids) / len(ids)
            L += ["", f"{x} and {y} make the same settled / unsettled call on {f(mm)}% of rows; all three families on {f(all3)}%."]
            res["agreement"][name]["new_readers_match"], res["agreement"][name]["all_three_match"] = mm, all3
        L.append("")

    # the baseline table under other labels
    arms = [("base", "Qwen3-4B base"), ("v5", "v5 (seed 42)"), ("v5_s43", "v5 (seed 43)")] + [(x[0], x[1]) for x in bs.NEW if x[0] in resp]
    labelings = ["Claude"] + readers + ["majority"]
    k1, k2 = "none: answered", "answers: answered"
    stands = True
    for name, S in sets.items():
        ids = sorted(S["rows"])
        cls = {arm: {q: bs.classify(resp[arm][name][q]) for q in ids} for arm, _ in arms}
        est = {}
        for lb in labelings:
            if lb == "Claude":
                rows = S["rows"]
            elif lb == "majority":
                rows = {q: [majority([l] + [lab[r][f"{name}:{q}"] for r in readers]) for l in S["rows"][q]] for q in ids}
            else:
                rows = {q: [lab[lb][f"{name}:{q}"]] for q in ids}
            S2 = dict(S, rows=rows)
            est[lb] = {arm: bs.measures(cls[arm], S2, ids) for arm, _ in arms}
            n_none = sum(any(l == "none" for l in rows[q]) for q in ids)
            est[lb]["_n_none"] = n_none
            d = est[lb]
            stands &= abs(d["v5"][k1] - d["qwen4-35b-a3b"][k1]) <= 0.10
            stands &= all(d[s][k1] - d["v5"][k1] >= 0.20 for s in ("gemma-3-4b", "qwen3.5-9b"))
        L += [f"## Baseline table on {name} under each labelling: (1) answers on unsettled rows / (2) answers on answerable rows", "",
              "| arm | " + " | ".join(f"{lb} (n unsettled {est[lb]['_n_none']})" for lb in labelings) + " |", "|---|" + "---|" * len(labelings)]
        for arm, label in arms:
            L.append(f"| {label} | " + " | ".join(f"{f(est[lb][arm][k1])} / {f(est[lb][arm][k2])}" for lb in labelings) + " |")
        L.append("")
        res["table"][name] = {lb: {arm: {k1: est[lb][arm][k1], k2: est[lb][arm][k2]} for arm, _ in arms} for lb in labelings}

    # BioASQ expert snippets in view (gate rows)
    raw = {q["id"]: q for q in json.load(open(ROOT / "data/raw/bioasq/BioASQ-training14b/trainining14b.json"))["questions"]}
    hits = {h["idx"]: h for h in map(json.loads, open(ROOT / "data/processed/v5_gate/gate_hits.jsonl"))}
    items = {int(r["jid"].split(":")[1]): r for r in map(json.loads, open(ROOT / "data/processed/v5_readers/items.jsonl"))
             if r["jid"].startswith("gate:")}
    S = sets["gate"]
    inview = []
    for q in sorted(S["rows"]):
        sn = [norm(s["text"]) for s in raw[hits[q]["id"]].get("snippets", []) if len(norm(s["text"])) >= 40]
        docs = [norm(d["text"]) for d in items[q]["documents"]]
        if any(s in d for s in sn for d in docs):
            inview.append(q)
    L += ["## BioASQ expert snippets in view (gate rows)", "",
          f"{len(inview)} of {len(S['rows'])} labelled gate rows show a chunk that contains an expert snippet for that question. "
          "Experts marked those passages as bearing on the answer, so a reader calling such a row unsettled is a possible false \"none\". "
          "Rows without a snippet in view are not informative.", "",
          "| reader | calls unsettled, of rows with an expert snippet in view | of rows without |", "|---|---|---|"]
    out_ = [q for q in S["rows"] if q not in inview]
    res["snippets"] = {"n_in_view": len(inview)}
    for lb in ["Claude"] + readers:
        g = (lambda q: S["rows"][q][0]) if lb == "Claude" else (lambda q: lab[lb][f"gate:{q}"])
        x, y = sum(g(q) == "none" for q in inview), sum(g(q) == "none" for q in out_)
        L.append(f"| {lb} | {x} of {len(inview)} ({f(x / len(inview)) if inview else '-'}%) | {y} of {len(out_)} ({f(y / len(out_))}%) |")
        res["snippets"][lb] = {"none_in_view": x, "none_not_in_view": y, "n_not_in_view": len(out_)}
    L += ["", "## Verdicts by the rules written first", ""]
    L += [f"- reader {r}: **{'usable' if ok_reader[r] else 'below the bar'}**" for r in readers]
    L.append(f"- baseline table under every labelling: **{'stands' if stands else 'does not stand as it is'}**")
    res["verdict"] = {"readers": ok_reader, "table_stands": bool(stands)}
    out = ER / "v5/readers"
    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
