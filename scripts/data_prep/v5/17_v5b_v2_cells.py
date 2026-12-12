#!/usr/bin/env python3
"""v5b V2: join extra judges' labels to the mined judge-split rows and to the control rows, and count cells.

Split rows (11_training_pool.py --v5b, `split: true`): the two v5 judges disagreed, one gave the miner's intended
answer with a verbatim quote, the other said none or related. Each extra judge (judge_api.py output) is read as
  intended | opposite | mixed | none | related | unparsed | missing
and a row is classed: all (every extra judge gives the intended answer), zero (every extra judge says none or
related), some (anything else; "+opposite" when a judge gives the other answer).
Control rows (the two v5 judges agreed): the same counts, so each extra judge's rate of answering on rows already
settled as answered or as abstain is known before its vote on split rows is trusted.

Writes v5b_v2_cells.json and, per class, a jid list for the audit sampler. No row enters training from here: the
rule for that is in runs/v5/NOTES.md ("V2 rule") and needs the blind-reader audit of the classes.

  17_v5b_v2_cells.py gemma=.../judge_gemma-4-31b_v5b.jsonl glm=.../judge_glm-5.3-flash_v5b.jsonl
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
M = ROOT / "data/processed/v5_mined/main"


def load(path):
    out = {}
    for l in open(path):
        j = json.loads(l)
        if not j.get("error"):
            out[j["jid"]] = j
    return out


def reading(j, intended):
    if j is None:
        return "missing"
    if not j.get("parsed"):
        return "unparsed"
    a = j.get("docs_answer")
    if a in ("yes", "no"):
        return "intended" if a == intended else "opposite"
    return a if a in ("mixed", "none", "related") else "unparsed"


def pct(k, n):
    return round(100 * k / n, 1) if n else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("judges", nargs="+", help="name=path of an extra judge's output")
    ap.add_argument("--jids", default=str(M / "v5b_v2_jids.json"))
    ap.add_argument("--out", default=str(M / "v5b_v2_cells.json"))
    a = ap.parse_args()
    J = {}
    for spec in a.judges:
        name, path = spec.split("=", 1)
        J[name] = load(path)
    names = list(J)
    K = json.load(open(a.jids))

    res = {"judges": names, "split": {}, "control": {}}
    lists = defaultdict(list)
    cells = defaultdict(Counter)
    for jid, (split, target, view) in K["split"].items():
        rd = [reading(J[n].get(jid), target) for n in names]
        if "missing" in rd:
            cls = "incomplete"
        else:
            # zero = no extra judge answers at all (a "mixed" or unparsed reading is not an abstention)
            k = rd.count("intended")
            cls = ("all" if k == len(names) else "zero" if all(r in ("none", "related") for r in rd) else "some")
            if "opposite" in rd:
                cls += "+opposite"
        for key in ((split, target, view), (split, target, "both views"), (split, "yes+no", "both views")):
            cells[key][cls] += 1
            for n, r in zip(names, rd):
                cells[key][f"{n}:{r}"] += 1
        if split == "train":
            lists[f"{cls}_{target}"].append(jid)
    for key in sorted(cells):
        c = cells[key]
        n = sum(v for k, v in c.items() if ":" not in k)
        res["split"]["|".join(key)] = {"n": n, **{k: v for k, v in sorted(c.items())},
                                       "all_pct": pct(c["all"], n), "zero_pct": pct(c["zero"], n)}

    ctrl = defaultdict(Counter)
    for jid, (pair, view) in K["control"].items():
        agreed = pair.split("+")[0] if pair in ("yes+yes", "no+no") else None
        rd = [reading(J[n].get(jid), agreed) for n in names]
        c = ctrl[(pair, view)]
        c["n"] += 1
        for n, r in zip(names, rd):
            c[f"{n}:{r}"] += 1
            c[f"{n}:answers"] += r in ("intended", "opposite", "mixed")
        c["all answer"] += all(r in ("intended", "opposite", "mixed") for r in rd)
        c["all agreed answer"] += all(r == "intended" for r in rd)
        c["incomplete"] += "missing" in rd
    for key in sorted(ctrl):
        res["control"]["|".join(key)] = dict(sorted(ctrl[key].items()))

    Path(a.out).write_text(json.dumps(res, indent=1))
    for cls, jids in lists.items():
        (M / f"v5b_v2_class_{cls}.txt").write_text("".join(j + "\n" for j in sorted(jids)))

    print(f"judges: {names}\n\nSplit rows, by how many extra judges give the intended answer")
    print("| split | intended | view | n | all | some | zero | with an opposite | incomplete |\n|---|---|---|---|---|---|---|---|---|")
    for key in sorted(cells):
        c = cells[key]
        n = sum(v for k, v in c.items() if ":" not in k)
        opp = sum(v for k, v in c.items() if k.endswith("+opposite"))
        print(f"| {' | '.join(key)} | {n} | {c['all']} ({pct(c['all'], n)}%) | {c['some']} | {c['zero']} ({pct(c['zero'], n)}%) "
              f"| {opp} | {c['incomplete']} |")
    print("\nControl rows (the v5 judges agreed)")
    print("| v5 pair | view | n | " + " | ".join(f"{n} answers" for n in names) + " | all answer | all give the agreed answer |")
    print("|---|---|---|" + "---|" * (len(names) + 2))
    for key in sorted(ctrl):
        c = ctrl[key]
        print(f"| {key[0]} | {key[1]} | {c['n']} | " + " | ".join(str(c[f'{n}:answers']) for n in names)
              + f" | {c['all answer']} | {c['all agreed answer'] if key[0] in ('yes+yes', 'no+no') else ''} |")
    print("\nclass lists (train split):", {k: len(v) for k, v in sorted(lists.items())})


if __name__ == "__main__":
    main()
