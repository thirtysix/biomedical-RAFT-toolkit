#!/usr/bin/env python3
"""v5 step 2 check: summarise the full judge run, run the positive control, draw a blind audit sample.

Positive control (labels known without the judge): src rows whose retrieved source chunks include a
RESULTS or CONCLUSIONS section should come back answerable, and with yes/no agreeing with gold. A
judge that calls many of those "none" would be manufacturing abstention rows.

Audit sample: nosrc rows stratified by judge label (none / related / answered), shuffled, judge label
hidden, so an independent reader labels docs_answer cold. Precision of "none" on this sample is the
number that decides whether the abstention rows are clean enough.
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FINDING_SECTIONS = {"RESULTS", "RESULT", "CONCLUSIONS", "CONCLUSION", "FINDINGS"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=str(ROOT / "data/processed/v5_judge/train20k.jsonl"))
    ap.add_argument("--judged", default=str(ROOT / "data/processed/v5_judge/Qwen3-32B-FP8_v2_nothink.jsonl"))
    ap.add_argument("--audit_dir", default=str(ROOT / "evaluation_results/v5/judge_audit"))
    ap.add_argument("--n_none", type=int, default=50)
    ap.add_argument("--n_related", type=int, default=25)
    ap.add_argument("--n_answered", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    inp = {r["jid"]: r for r in map(json.loads, open(a.inputs))}
    jud = {r["jid"]: r for r in map(json.loads, open(a.judged))}
    print(f"inputs {len(inp)}, judged {len(jud)}, missing {len(set(inp) - set(jud))}")
    bad = [j for j, r in jud.items() if not r.get("parsed") or r.get("docs_answer") not in
           ("yes", "no", "mixed", "related", "none")]
    print(f"unparsed/invalid {len(bad)}; finish=length {sum(r['finish_reason'] == 'length' for r in jud.values())}")
    quoted = [r for r in jud.values() if r.get("evidence_quote")]
    print(f"quotes verbatim in named doc {sum(r['quote_ok'] for r in quoted)}/{len(quoted)}")

    by = defaultdict(Counter)
    for j, r in jud.items():
        if j in inp:
            by[inp[j]["variant"]][r.get("docs_answer")] += 1
    for v, c in by.items():
        n = sum(c.values())
        print(f"{v:6} n={n}  " + "  ".join(f"{k} {c[k]} ({100 * c[k] / n:.1f}%)" for k in
                                         ("yes", "no", "mixed", "related", "none")))
    # gold-no share among nosrc "none" (the abstention pool should not be skewed by gold label)
    for v in ("nosrc", "src"):
        c = Counter((inp[j]["gold"], r.get("docs_answer")) for j, r in jud.items()
                    if j in inp and inp[j]["variant"] == v)
        print(f"{v} judge-none share by gold: " + "  ".join(
            f"{g} {c[(g, 'none')]}/{sum(n for (gg, _), n in c.items() if gg == g)}" for g in ("yes", "no", "maybe")))

    # positive control
    pc = Counter()
    for j, r in jud.items():
        x = inp.get(j)
        if not x or x["variant"] != "src":
            continue
        secs = {(x["sections"][int(d[1:]) - 1] or "").upper() for d in x["source_ids"]}
        if not secs & FINDING_SECTIONS:
            continue
        ans = r.get("docs_answer")
        pc["n"] += 1
        pc[ans] += 1
        if x["gold"] in ("yes", "no") and ans in ("yes", "no"):
            pc["yn_both"] += 1
            pc["yn_agree"] += ans == x["gold"]
        if ans in ("yes", "no", "mixed") and r.get("evidence_doc") in x["source_ids"]:
            pc["evidence_from_source"] += 1
    n = max(pc["n"], 1)
    print(f"\nPOSITIVE CONTROL: src rows with a RESULTS/CONCLUSIONS source chunk: {pc['n']}")
    print(f"  none {pc['none']} ({100 * pc['none'] / n:.1f}%), related {pc['related']} ({100 * pc['related'] / n:.1f}%)")
    print(f"  yes/no agrees with gold {pc['yn_agree']}/{pc['yn_both']} "
          f"({100 * pc['yn_agree'] / max(pc['yn_both'], 1):.1f}%); evidence from a source chunk "
          f"{pc['evidence_from_source']}")

    # blind audit sample (nosrc only: these become abstention rows or are dropped)
    rng = random.Random(a.seed)
    pools = defaultdict(list)
    for j, r in jud.items():
        x = inp.get(j)
        if x and x["variant"] == "nosrc":
            lab = r.get("docs_answer")
            pools["answered" if lab in ("yes", "no", "mixed") else lab].append(j)
    pick = []
    for k, n_k in (("none", a.n_none), ("related", a.n_related), ("answered", a.n_answered)):
        pick += [(k, j) for j in rng.sample(sorted(pools[k]), min(n_k, len(pools[k])))]
    rng.shuffle(pick)
    out = Path(a.audit_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "blind.jsonl", "w") as fb:
        for i, (_, j) in enumerate(pick):
            user = inp[j]["messages"][1]["content"]
            fb.write(json.dumps({"item": i, "prompt": user}) + "\n")
    json.dump([{"item": i, "jid": j, "stratum": k, "judge": jud[j].get("docs_answer"),
                "gold": inp[j]["gold"]} for i, (k, j) in enumerate(pick)],
              open(out / "key.json", "w"), indent=0)
    print(f"\naudit sample: {len(pick)} items -> {out}/blind.jsonl (key.json holds judge labels)")


if __name__ == "__main__":
    main()
