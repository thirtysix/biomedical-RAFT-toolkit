#!/usr/bin/env python3
"""Model readers from other families: do the five chunks, by themselves, settle the question?

Same rule text as the Claude agent readers (evaluation_results/v5b/verdict/INSTRUCTIONS.txt), one item per API call,
JSON out. Design and bars: runs/v5/NOTES.md, "the reader check". Calls go through bio-evals' `providers.chat`.

  13_reader_run.py --build                       -> data/processed/v5_readers/items.jsonl (the 750 blind-read rows)
  13_reader_run.py --reader glm-5.3 [--limit 5] [--items <file>] [--out <file>]
      -> evaluation_results/v5/readers/<reader>.jsonl  {jid, label, evidence_doc, confidence, note} + run fields
Items: {jid, question, documents: [{id, text}]}. Resumable by jid.
"""
import argparse
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT.parent / "bio-evals"))
ER = ROOT / "evaluation_results"
ITEMS = ROOT / "data/processed/v5_readers/items.jsonl"

READERS = {  # name -> (model, params sent as-is, max_tokens)
    "glm-5.3": ("deepinfra:zai-org/GLM-5.3", {"temperature": 0, "reasoning_effort": "low"}, 6000),
    "kimi-k3.1-pro": ("deepinfra:moonshotai/Kimi-K3.1-Pro", {"reasoning_effort": "low"}, 8000),  # vendor fixes temperature
    "deepseek-v4-pro": ("deepinfra:deepseek-ai/DeepSeek-V4-Pro-0813", {"temperature": 0, "reasoning_effort": "low"}, 6000),
}

SYSTEM = """You are a careful reader of biomedical text. You get a yes/no biomedical question and documents, which are chunks of PubMed abstracts returned by keyword search.

Decide whether the documents, BY THEMSELVES, answer the question. Use only the document text, never your own knowledge: if you know the answer but the documents do not state it, the label is "none".

- "yes": at least one document states a finding that settles the question as asked, and the answer is yes.
- "no": at least one document states a finding that settles the question as asked, and the answer is no.
- "mixed": documents state findings that settle it in opposite directions.
- "none": no document states a finding that settles the question as asked. This includes: only aims, methods, hypotheses or calls for research; background that does not state the finding; a finding about a different drug, gene, disease, species, population, intervention or outcome than the question asks about; documents that are on the topic but leave the question open.

A "finding" is a result, a conclusion, or a fact the document presents as established (a background sentence counts if it states the fact outright). The finding must be about the same entity and relationship the question asks about; do not bridge gaps with inference beyond a plain reading.

Take "none" seriously in both directions: do not use it when a document plainly states the answer, and do not call a question answered when the documents only come close. Set confidence "low" when you could see it going the other way.

Reply with one JSON object and nothing else:
{"label": "yes"|"no"|"mixed"|"none", "evidence_doc": "D3" or null, "confidence": "high"|"low", "note": "<one short line: the deciding sentence, or why nothing settles it>"}"""
OBJ = re.compile(r"\{.*\}", re.S)


def build():
    rows = {}

    def take(blind, key, prefix, name):
        for r in map(json.loads, open(blind)):
            jid = f"{name}:{key[prefix + str(r['item'])]}"
            x = {"jid": jid, "question": r["question"], "documents": r["documents"]}
            assert rows.setdefault(jid, x) == x, jid  # a row shown to two readers is the same item
    k = json.load(open(ER / "v5/gate/hand/key_r2.json"))["items"]
    take(ER / "v5/gate/hand/blind_r2.jsonl", k, "", "gate")
    k = json.load(open(ER / "v5/pubmedqa_retrieval/hand/key.json"))["items"]
    take(ER / "v5/pubmedqa_retrieval/hand/blind.jsonl", k, "", "pqa")
    k = json.load(open(ER / "v5b/verdict/key.json"))["items"]
    for i in (1, 2):
        take(ER / f"v5b/verdict/blind_{i}.jsonl", k, f"{i}:", "pqa")
    n = {p: sum(j.startswith(p) for j in rows) for p in ("gate", "pqa")}
    assert n == {"gate": 250, "pqa": 500}, n
    ITEMS.parent.mkdir(parents=True, exist_ok=True)
    with open(ITEMS, "w") as f:
        for r in rows.values():
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} items -> {ITEMS}")


def messages(r):
    docs = "\n\n".join(f"[{d['id']}] {d['text']}" for d in r["documents"])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Question: {r['question']}\n\nDocuments:\n{docs}"}]


FIELD = {k: re.compile(rf'"{k}"\s*:\s*(?:"([^"]*)"|null)') for k in ("label", "evidence_doc", "confidence")}


def parse(text):
    """The JSON object; if it does not parse (an unescaped quote inside the note), the three short fields by pattern."""
    text = (text or "").split("</think>")[-1]
    m = OBJ.search(text)
    try:
        p = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        got = {k: FIELD[k].search(text) for k in FIELD}
        p = {k: g.group(1) for k, g in got.items() if g} if got["label"] else None
        if p is not None:
            p["note"] = "(note dropped: reply was not valid JSON)"
    if not isinstance(p, dict) or str(p.get("label", "")).strip().lower() not in ("yes", "no", "mixed", "none"):
        return None
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--reader", choices=sorted(READERS))
    ap.add_argument("--items", default=str(ITEMS))
    ap.add_argument("--out")
    ap.add_argument("--jids", help="file with one jid per line: read only these")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--reparse", action="store_true")
    a = ap.parse_args()
    if a.build:
        return build()
    if a.reparse:  # no API call: re-read stored unparsed replies with the current parser
        out = Path(a.out) if a.out else ER / f"v5/readers/{a.reader}.jsonl"
        rows, n = [json.loads(l) for l in open(out)], 0
        for r in rows:
            p = parse(r["unparsed"]) if "unparsed" in r and "label" not in r else None
            if p:
                ev = p.get("evidence_doc")
                r.update(label=str(p["label"]).strip().lower(), evidence_doc=ev if isinstance(ev, str) else None,
                         confidence=str(p.get("confidence", "")).strip().lower(), note=p["note"], salvaged=True)
                n += 1
        with open(out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{a.reader}: {n} unparsed replies recovered by field pattern")
        return
    from bioevals import providers
    model, params, max_tokens = READERS[a.reader]
    rows = [json.loads(l) for l in open(a.items)]
    if a.jids:
        want = {l.strip() for l in open(a.jids) if l.strip()}
        rows = [r for r in rows if r["jid"] in want]
    if a.limit:
        rows = rows[:: max(1, len(rows) // a.limit)][: a.limit]
    out = Path(a.out) if a.out else ER / f"v5/readers/{a.reader}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["jid"] for r in map(json.loads, open(out)) if r.get("label")} if out.exists() else set()
    rows = [r for r in rows if r["jid"] not in done]
    print(f"{a.reader}: {len(rows)} to read, {len(done)} done, {model} {params}", flush=True)
    lock, stop = threading.Lock(), threading.Event()
    t = {"ok": 0, "error": 0, "unparsed": 0, "cost": 0.0, "reasoning_tokens": 0, "served": set()}

    def work(r):
        if stop.is_set():
            return
        rec = {"jid": r["jid"], "reader": a.reader}
        try:
            res = providers.chat(model, messages(r), params={"_raw": True, **params}, max_tokens=max_tokens, timeout=300)
            u = res["usage"] or {}
            p = parse(res["message"].get("content") or "")
            rec.update(served_model=res["served_model"], cost=res["cost"], latency_s=res["latency_s"],
                       finish_reason=res["finish_reason"],
                       reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"))
            if p:
                ev = p.get("evidence_doc")
                rec.update(label=str(p["label"]).strip().lower(), evidence_doc=ev if isinstance(ev, str) else None,
                           confidence=str(p.get("confidence", "")).strip().lower(), note=str(p.get("note", ""))[:300])
            else:
                rec["unparsed"] = (res["message"].get("content") or "")[:300]
        except providers.ProviderError as e:
            rec["error"] = str(e)[:300]
            if e.fatal:
                stop.set()
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
        with lock:
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if rec.get("error"):
                t["error"] += 1
                return
            t["ok"] += 1
            t["unparsed"] += "label" not in rec
            t["cost"] += rec["cost"] or 0
            t["reasoning_tokens"] += rec.get("reasoning_tokens") or 0
            t["served"].add(rec["served_model"])

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for fu in as_completed([ex.submit(work, r) for r in rows]):
            fu.result()
    t["cost"], t["served"] = round(t["cost"], 4), sorted(x for x in t["served"] if x)
    print(json.dumps(t), flush=True)
    if stop.is_set():
        sys.exit("stopped: the provider refused the key or the spend")


if __name__ == "__main__":
    main()
