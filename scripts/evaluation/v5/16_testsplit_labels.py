#!/usr/bin/env python3
"""Labels for the frozen public test sample (15_testsplit_sample.py): two model-family readers, a Claude agent on the
rows where they disagree, majority. Rule fixed in runs/v5/NOTES.md ("the reader check", "frozen public test sample").

Disagreement = the two readers differ on settled / unsettled, or both say settled with different yes / no / mixed.
  --stage <dir>   write the disagreement rows for the third reader: blind.jsonl (items renumbered, shuffled),
                  INSTRUCTIONS.txt; the key goes to evaluation_results/v5/benchmark/third_key_<batch>.json, not into <dir>
  --final         read <third>/labels.jsonl if given, write labels.jsonl + report.md + metrics.json
Readers' files: evaluation_results/v5/benchmark/readers/<reader>.jsonl (13_reader_run.py --items ... --out ...).
"""
import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
B = ROOT / "evaluation_results/v5/benchmark"
SRC = ROOT / "data/processed/v5_benchmark"
b = lambda l: "none" if l == "none" else "answers"  # noqa: E731


def majority(votes):
    if sum(v == "none" for v in votes) * 2 > len(votes):
        return "none"
    top = Counter(v for v in votes if v != "none").most_common()
    return top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else "mixed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readers", default="glm-5.3,kimi-k3.1-pro")
    ap.add_argument("--stage")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--third", help="directories holding the third reader's labels.jsonl, comma-separated, in batch order")
    ap.add_argument("--batch", type=int, default=1, help="stage: batch number; rows staged in earlier batches are left out")
    ap.add_argument("--partial", action="store_true", help="final: report on the rows read so far")
    a = ap.parse_args()
    readers = a.readers.split(",")
    items = {r["jid"]: r for r in map(json.loads, open(SRC / "items.jsonl"))}
    key = json.load(open(SRC / "key.json"))["rows"]
    lab = {r: {x["jid"]: x for x in map(json.loads, open(B / f"readers/{r}.jsonl")) if x.get("label")} for r in readers}
    x, y = readers
    unread = sorted(j for j in items if j not in lab[x] or j not in lab[y])
    if unread:
        print(f"NOT READ by both readers yet: {len(unread)} rows (left out below)")
        assert not a.final or a.partial, "--final needs every row read (or --partial for an interim report)"
        items = {j: v for j, v in items.items() if j not in unread}
    dis = sorted(j for j in items if lab[x][j]["label"] != lab[y][j]["label"])
    dis_bin = [j for j in dis if b(lab[x][j]["label"]) != b(lab[y][j]["label"])]
    print(f"{len(items)} rows; readers differ on {len(dis)} ({len(dis_bin)} on settled / unsettled)")

    if a.stage:
        d = Path(a.stage)
        d.mkdir(parents=True, exist_ok=True)
        earlier = {j for n in range(1, a.batch) for j in json.load(open(B / f"third_key_{n}.json"))["items"].values()}
        order = [j for j in dis if j not in earlier]
        random.Random(7 + a.batch).shuffle(order)
        with open(d / "blind.jsonl", "w") as f:
            for i, j in enumerate(order):
                f.write(json.dumps({"item": i, "question": items[j]["question"], "documents": items[j]["documents"]}) + "\n")
        shutil.copy(ROOT / "evaluation_results/v5b/verdict/INSTRUCTIONS.txt", d / "INSTRUCTIONS.txt")
        B.mkdir(parents=True, exist_ok=True)
        json.dump({"items": {str(i): j for i, j in enumerate(order)}}, open(B / f"third_key_{a.batch}.json", "w"))
        print(f"staged {len(order)} rows in {d}; key in {B / f'third_key_{a.batch}.json'}")
        return
    if not a.final:
        return

    third = {}
    if a.third:
        for n, d in enumerate(a.third.split(","), 1):
            k = json.load(open(B / f"third_key_{n}.json"))["items"]
            for r in map(json.loads, open(Path(d) / "labels.jsonl")):
                assert r["label"] in ("yes", "no", "mixed", "none"), r
                third[k[str(r["item"])]] = r
        assert set(dis) <= set(third), len(set(dis) - set(third))
    rows = []
    for j in items:
        votes = {r: lab[r][j]["label"] for r in readers}
        if j in third:
            votes["claude-agent"] = third[j]["label"]
        final = lab[x][j]["label"] if j not in dis else (majority(list(votes.values())) if j in third else None)
        rows.append({"jid": j, "label": final, "votes": votes, "readers_agree": j not in dis,
                     "low_confidence": any(lab[r][j].get("confidence") == "low" for r in readers), **{k_: key[j][k_] for k_ in
                     ("stratum", "weight", "view", "intended", "judge_target", "judges", "source_rank", "copies_5_words")}})
    with open(B / "labels.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    done = [r for r in rows if r["label"]]
    W = lambda rs: sum(r["weight"] for r in rs)  # noqa: E731
    f_ = lambda v: f"{100 * v:.1f}"  # noqa: E731
    L = ["# Frozen public test sample: reader labels", "",
         f"{len(rows)} yes/no rows of the mined test split (15_testsplit_sample.py), read by {x} and {y}; the "
         f"{len(dis)} rows where they differ ({len(dis_bin)} on settled / unsettled) "
         + ("went to a Claude agent as third reader, label = majority." if third else "are NOT yet labelled.")
         + " Percent weighted by stratum size / rows drawn.", ""]
    res = {"n": len(rows), "readers_differ": len(dis), "readers_differ_binary": len(dis_bin)}
    for title, part in (("all rows", done), ("as retrieved (source chunk in view)", [r for r in done if r["view"] == "as_retrieved"]),
                        ("source removed", [r for r in done if r["view"] == "source_removed"])):
        c = defaultdict(float)
        for r in part:
            c[r["label"]] += r["weight"]
        L.append(f"- **{title}** (n {len(part)}): " + ", ".join(f"{k} {f_(c[k] / W(part))}" for k in ("yes", "no", "mixed", "none")))
        res[title] = {k: c[k] / W(part) for k in ("yes", "no", "mixed", "none")}
    L += ["", "## Reader label against the two training judges' target (rows, unweighted)", "",
          "| judges' target | n | readers: unsettled | readers: same yes/no as intended | readers: opposite | readers: mixed | the two readers differed |",
          "|---|---|---|---|---|---|---|"]
    res["by_stratum"] = {}
    for st in sorted({r["stratum"] for r in rows}):
        part = [r for r in done if r["stratum"] == st]
        allp = [r for r in rows if r["stratum"] == st]
        n = len(part)
        none = sum(r["label"] == "none" for r in part)
        same = sum(r["label"] in ("yes", "no") and r["label"] == r["intended"] for r in part)
        opp = sum(r["label"] in ("yes", "no") and r["intended"] in ("yes", "no") and r["label"] != r["intended"] for r in part)
        mixed = sum(r["label"] == "mixed" for r in part)
        dd = sum(not r["readers_agree"] for r in allp)
        L.append(f"| {st} | {n} | {none} ({f_(none / n)}) | {same} ({f_(same / n)}) | {opp} | {mixed} | {dd} of {len(allp)} |")
        res["by_stratum"][st] = {"n": n, "none": none, "same_as_intended": same, "opposite": opp, "mixed": mixed, "readers_differ": dd}
    low = sum(r["low_confidence"] for r in rows)
    L += ["", f"Rows either reader marked low confidence: {low} of {len(rows)}. "
          f"Questions copying 5+ consecutive abstract words: {sum(bool(r['copies_5_words']) for r in rows)}."]
    if third:
        t = Counter((b(lab[x][j]["label"]) == b(third[j]["label"]), b(lab[y][j]["label"]) == b(third[j]["label"])) for j in dis_bin)
        L.append(f"On the {len(dis_bin)} settled / unsettled disagreements the third reader sided with {x} on {t[True, False]} and with {y} on {t[False, True]}.")
        res["third_sided"] = {x: t[True, False], y: t[False, True]}
    (B / "report.md").write_text("\n".join(L) + "\n")
    (B / "metrics.json").write_text(json.dumps(res, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
