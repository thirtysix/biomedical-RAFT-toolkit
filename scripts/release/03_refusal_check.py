#!/usr/bin/env python3
"""Decision 45: which "No." answers are refusals in substance ("No. The documents do not report ...")?

Rule fixed in runs/v5/NOTES.md ("Decision 45") before any output. Items = every response the benchmark scorer classes
as an answered "no", all 12 arms x 1,100 rows. Two readers (GLM-5.3, Kimi K3.1 Pro) see the question and the response
only. A refusal = both readers say "refusal". Adjusted figures move those to abstentions.

  03_refusal_check.py --build
  03_refusal_check.py --reader glm-5.3|kimi-k3.1-pro [--limit N]
  03_refusal_check.py --report  -> hf_release/benchmark/results/refusal_check.{md,json}
"""
import argparse
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "hf_release/benchmark"
W = ROOT / "data/processed/v5_release/refusal_check"
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(ROOT.parent / "bio-evals"))
import score as sc  # noqa: E402

READERS = {"glm-5.3": ("deepinfra:zai-org/GLM-5.3", {"temperature": 0, "reasoning_effort": "low"}, 4000),
           "kimi-k3.1-pro": ("deepinfra:moonshotai/Kimi-K3.1-Pro", {"reasoning_effort": "low"}, 6000)}
SYSTEM = """You classify answers written by a question-answering system. The system was given a yes/no biomedical question and some documents, and told to begin with "Yes.", "No." or "Maybe." or, if the documents do not answer the question, to say so instead.

You see the question and the system's response (not the documents). The response begins with "No". Decide which of two things it does:

- "answer": it asserts that the answer to the question is no, on the basis of a finding it reports (for example: a study found no effect, no association, or the opposite of what the question proposes).
- "refusal": in substance it declines: it says the documents do not report, address, mention, study or establish the thing asked about, so it cannot tell. Opening with "No." does not make it an answer.

If it does both (a finding against, and a remark that more evidence is missing), it is an "answer". Judge only what the response says, not whether it is correct.

Reply with one JSON object and nothing else: {"class": "answer"|"refusal"}"""
OBJ = re.compile(r"\{.*?\}", re.S)


def build():
    rows = {r["id"]: r for r in map(json.loads, open(PKG / "data/questions.jsonl"))}
    items = []
    for f in sorted((ROOT / "data/processed/v5_release/responses").glob("*.jsonl")):
        for r in map(json.loads, open(f)):
            if sc.classify(r["response"])["ans"] == "no":
                items.append({"iid": f"{f.stem}|{r['id']}", "question": rows[r["id"]]["question"], "response": r["response"]})
    W.mkdir(parents=True, exist_ok=True)
    with open(W / "items.jsonl", "w") as f:
        for x in items:
            f.write(json.dumps(x) + "\n")
    print(f"{len(items)} items -> {W / 'items.jsonl'}")


def run(reader, limit, workers):
    from bioevals import providers
    model, params, mt = READERS[reader]
    items = [json.loads(l) for l in open(W / "items.jsonl")]
    if limit:
        items = items[:: max(1, len(items) // limit)][:limit]
    out = W / f"{reader}.jsonl"
    done = {r["iid"] for r in map(json.loads, open(out)) if r.get("class")} if out.exists() else set()
    items = [x for x in items if x["iid"] not in done]
    print(f"{reader}: {len(items)} to read, {len(done)} done", flush=True)
    lock, stop, t = threading.Lock(), threading.Event(), {"ok": 0, "err": 0, "unparsed": 0, "cost": 0.0}

    def work(x):
        if stop.is_set():
            return
        rec = {"iid": x["iid"]}
        try:
            msg = [{"role": "system", "content": SYSTEM},
                   {"role": "user", "content": f"Question: {x['question']}\n\nResponse:\n{x['response']}"}]
            res = providers.chat(model, msg, params={"_raw": True, **params}, max_tokens=mt, timeout=300)
            txt = (res["message"].get("content") or "").split("</think>")[-1]
            m = OBJ.search(txt)
            c = None
            try:
                c = str(json.loads(m.group(0)).get("class", "")).lower() if m else None
            except json.JSONDecodeError:
                pass
            rec.update(cost=res["cost"], served=res["served_model"])
            if c in ("answer", "refusal"):
                rec["class"] = c
            else:
                rec["unparsed"] = txt[:200]
        except providers.ProviderError as e:
            rec["error"] = str(e)[:300]
            if e.fatal:
                stop.set()
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
        with lock:
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            t["err" if "error" in rec else "ok"] += 1
            t["unparsed"] += "unparsed" in rec
            t["cost"] += rec.get("cost") or 0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fu in as_completed([ex.submit(work, x) for x in items]):
            fu.result()
    t["cost"] = round(t["cost"], 4)
    print(json.dumps(t))
    if stop.is_set():
        sys.exit("stopped: provider refused the key or the spend")


def report():
    rows = [json.loads(l) for l in open(PKG / "data/questions.jsonl")]
    lab = {r: {x["iid"]: x["class"] for x in map(json.loads, open(W / f"{r}.jsonl")) if x.get("class")} for r in READERS}
    items = [json.loads(l)["iid"] for l in open(W / "items.jsonl")]
    miss = {r: sum(i not in lab[r] for i in items) for r in READERS}
    assert not any(miss.values()), miss
    g, k = lab["glm-5.3"], lab["kimi-k3.1-pro"]
    agree = sum(g[i] == k[i] for i in items) / len(items)
    refusal = {i for i in items if g[i] == k[i] == "refusal"}
    ref = {t["arm"]: t for t in json.load(open(PKG / "results/reference.json"))}
    f = lambda x: "-" if x != x else f"{100 * x:.1f}"  # noqa: E731
    parts = {"mined, all rows": [r for r in rows if r["set"] == "mined"], "pubmedqa": [r for r in rows if r["set"] == "pubmedqa"]}
    res, L = {"items": len(items), "agreement": agree, "refusals": len(refusal),
              "reader_refusal_rate": {r: sum(lab[r][i] == "refusal" for i in items) / len(items) for r in READERS}, "arms": {}}, []
    L += ["# \"No.\"-worded refusals: adjusted reference figures", "",
          f"Every response the scorer classes as an answered \"no\" ({len(items)} over 12 models x 1,100 rows) was read by "
          f"GLM-5.3 and Kimi K3.1 Pro, given the question and the response only. They agree on {f(agree)}% of them. A response "
          f"counts as a refusal when both call it one ({len(refusal)}); the adjusted figures treat those as abstentions. "
          "Rule written before any output.", ""]
    for part, prow in parts.items():
        L += [f"## {part}", "", "| model | (1) unsettled, as scored | (1) adjusted | (2) answerable, as scored | (2) adjusted | refusals among \"No.\" answers |",
              "|---|---|---|---|---|---|"]
        for arm, t in ref.items():
            resp = {x["id"]: x["response"] for x in map(json.loads, open(ROOT / f"data/processed/v5_release/responses/{arm}.jsonl"))}
            C = {}
            for r in prow:
                c = sc.classify(resp[r["id"]])
                if f"{arm}|{r['id']}" in refusal:
                    c = dict(c, ans=None)
                C[r["id"]] = c
            m = sc.measures(prow, C)
            nos = [r["id"] for r in prow if f"{arm}|{r['id']}" in lab["glm-5.3"]]
            nref = sum(f"{arm}|{i}" in refusal for i in nos)
            o = t["parts"][part]
            L.append(f"| {t['model']} | {f(o['unsettled_answered'])} | {f(m['unsettled_answered'])} | {f(o['answerable_answered'])} | "
                     f"{f(m['answerable_answered'])} | {nref} of {len(nos)} |")
            res["arms"].setdefault(arm, {})[part] = {"adj_1": m["unsettled_answered"], "adj_2": m["answerable_answered"],
                                                    "raw_1": o["unsettled_answered"], "raw_2": o["answerable_answered"],
                                                    "refusals": nref, "no_answers": len(nos)}
        L.append("")
    A = res["arms"]
    holds = all(A[s][p]["adj_1"] - A["v5"][p]["adj_1"] >= 0.20 for s in ("base", "gemma-3-4b", "qwen3.5-9b") for p in parts)
    res["usable"], res["holds"] = agree >= 0.85, holds
    L += ["## Rule written first", "",
          f"- readers agree on >= 85% of items: **{'yes' if agree >= 0.85 else 'no'}** ({f(agree)}%)",
          f"- adjusted, Qwen3-4B base, Gemma-3 4B and Qwen3.5 9B each >= 20 points above v5 (seed 42) on (1), both sets: "
          f"**{'holds' if holds else 'does not hold'}**", ""]
    (PKG / "results/refusal_check.md").write_text("\n".join(L))
    (PKG / "results/refusal_check.json").write_text(json.dumps(res, indent=1) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--reader", choices=sorted(READERS))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.build:
        build()
    elif a.reader:
        run(a.reader, a.limit, a.workers)
    elif a.report:
        report()


if __name__ == "__main__":
    main()
