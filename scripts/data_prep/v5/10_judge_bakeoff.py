#!/usr/bin/env python3
"""Compare answerability-judge models on questions with an answer nobody on our side wrote.

Set A, BioASQ TRAIN yes/no questions (941; the gate is not touched): BM25 top 5, two items per
question (src = as retrieved with an expert-listed paper in the top 5; nosrc = listed papers removed).
The expert's yes/no is the reference. A judge can disagree with it for a good reason (the documents
shown support another answer), so the reference is not a ceiling of 100, and the same holds for
every judge: compare judges on identical items.
  correct      label == expert gold, of ALL items in the view (a "none"/"related" counts against)
  agreement    label == expert gold, of items where the judge said yes or no
  answered     share with yes/no/mixed
Set B, the 100 blind items labelled by an independent agent (evaluation_results/v4/retrieval/judge):
precision and recall of "none". Weak evidence for ranking against the incumbent: the judge prompt
(v2) was revised after reading the incumbent's errors on these same items, so they favour it. (The
second audit set, v5/judge_audit, was stratified on the incumbent's own labels and is not used.)
Reading the table: "correct" and the nosrc columns reward answering (a "none" counts against, and
after the expert papers are removed a yes/no that matches gold may rest on other papers or on what
the model already knows), so a judge that over-answers looks better there. Read them beside the
"answered" share, and prefer agreement on src rows.
Also: verbatim quotes, parse failures, pairwise agreement, and a majority vote of the listed judges.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
B = ROOT / "data/processed/v5_bakeoff"
ANS = ("yes", "no", "mixed")


def load(path):
    out = {}
    for l in open(path):
        j = json.loads(l)
        if not j.get("error"):
            out[j["jid"]] = j
    return out


def pct(x, n):
    return round(100 * x / n, 1) if n else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("judges", nargs="+", help="name=path of a judge output (judge.py or judge_api.py)")
    ap.add_argument("--inputs", default=str(B / "inputs.jsonl"))
    ap.add_argument("--blind", default=str(ROOT / "evaluation_results/v4/retrieval/judge/labels.jsonl"))
    ap.add_argument("--vote", nargs="*", default=[], help="judge names for a majority-vote row (odd number)")
    ap.add_argument("--out", default=str(B / "bakeoff.json"))
    a = ap.parse_args()
    items = {}
    for l in open(a.inputs):
        r = json.loads(l)
        items[r["jid"]] = {"variant": r["variant"], "gold": r.get("gold") or ""}
    blind = {f"val:{r['item']}": r["docs_answer"] for r in map(json.loads, open(a.blind))}
    J = {}
    for spec in a.judges:
        name, path = spec.split("=")
        J[name] = load(path)
    lab = {n: {jid: (j.get("docs_answer") if j.get("parsed") else "unparsed") for jid, j in d.items()}
           for n, d in J.items()}
    if a.vote:
        v = {}
        for jid in items:
            c = Counter(lab[n].get(jid) for n in a.vote if lab[n].get(jid))
            if c:
                top, k = c.most_common(1)[0]
                v[jid] = top if k > len(a.vote) / 2 else "split"
        lab["vote(" + "+".join(a.vote) + ")"] = v
    # only items every judge has, so the comparison is on identical rows
    real = [n for n in lab if not n.startswith("vote(")]
    common = [jid for jid in items if all(jid in lab[n] for n in real)]
    res = {"n_common": len(common), "judges": {}}
    for n, L in lab.items():
        o = {}
        for view in ("src", "nosrc"):
            rows = [jid for jid in common if items[jid]["variant"] == view and jid in L]
            for g in ("all", "yes", "no"):
                rr = [jid for jid in rows if g == "all" or items[jid]["gold"] == g]
                said = [jid for jid in rr if L[jid] in ("yes", "no")]
                o[f"{view}_{g}"] = {"n": len(rr),
                                    "correct": pct(sum(L[jid] == items[jid]["gold"] for jid in rr), len(rr)),
                                    "agreement": pct(sum(L[jid] == items[jid]["gold"] for jid in said), len(said)),
                                    "answered": pct(sum(L[jid] in ANS for jid in rr), len(rr))}
        vb = [jid for jid in common if jid in blind and jid in L]
        pn = [jid for jid in vb if L[jid] == "none"]
        rn = [jid for jid in vb if blind[jid] == "none"]
        tp = sum(blind[jid] == "none" for jid in pn)
        o["blind"] = {"n": len(vb), "none_said": len(pn), "none_precision": pct(tp, len(pn)),
                      "none_recall": pct(tp, len(rn)),
                      "four_class_agreement": pct(sum(L[jid] == blind[jid] for jid in vb), len(vb))}
        if n in J:
            d = [J[n][jid] for jid in common]
            q = [j for j in d if j.get("evidence_quote")]
            o["meta"] = {"unparsed": sum(not j.get("parsed") for j in d),
                         "quotes_verbatim": pct(sum(bool(j.get("quote_ok")) for j in q), len(q)),
                         "cost_usd": round(sum(j.get("cost") or 0 for j in d), 3),
                         "out_tokens_mean": round(sum(j.get("n_output_tokens") or 0 for j in d) / max(len(d), 1)),
                         "labels": dict(Counter(L[jid] for jid in common))}
        res["judges"][n] = o
    names = list(lab)
    print(f"items every judge has: {len(common)}")
    hdr = ["judge", "src correct", "src agree", "src no: correct", "src no: agree", "src yes: correct",
           "src answered", "nosrc agree", "nosrc no: agree", "nosrc answered", "blind none P / R (n said)",
           "verbatim", "unparsed", "$"]
    print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    for n in names:
        o = res["judges"][n]
        m = o.get("meta", {})
        print("| " + " | ".join(str(x) for x in [
            n, o["src_all"]["correct"], o["src_all"]["agreement"], o["src_no"]["correct"], o["src_no"]["agreement"],
            o["src_yes"]["correct"], o["src_all"]["answered"], o["nosrc_all"]["agreement"], o["nosrc_no"]["agreement"],
            o["nosrc_all"]["answered"],
            f"{o['blind']['none_precision']} / {o['blind']['none_recall']} ({o['blind']['none_said']})",
            m.get("quotes_verbatim"), m.get("unparsed"), m.get("cost_usd")]) + " |")
    print(f"\nsrc items: {res['judges'][names[0]]['src_all']['n']} "
          f"(gold no {res['judges'][names[0]]['src_no']['n']}); nosrc items: {res['judges'][names[0]]['nosrc_all']['n']}")
    print("\npairwise label agreement on src items (5 classes):")
    src = [jid for jid in common if items[jid]["variant"] == "src"]
    for i, x in enumerate(real):
        print(f"  {x:22s} " + " ".join(f"{pct(sum(lab[x][j] == lab[y][j] for j in src), len(src)):5}" for y in real[:i + 1]))
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
