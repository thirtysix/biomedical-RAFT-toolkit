#!/usr/bin/env python3
"""Answerability judge through an OpenAI-compatible API (DeepInfra), for comparing judge models.

Same inputs (02_judge_inputs.py), same messages and same output fields as judge.py (the vLLM judge
on Roihu), so 10_judge_bakeoff.py and 09_corpus.py read either. Calls go through bio-evals'
`providers.chat` (key handling, retries, 402 = stop). Greedy; thinking off where the model allows
it, otherwise at its lowest effort (CANDIDATES below says which). Threaded and resumable by jid.

  judge_api.py --candidate qwen4-35b-a3b --inputs data/processed/v5_bakeoff/inputs.jsonl \
      --out data/processed/v5_bakeoff/qwen4-35b-a3b.jsonl [--limit 3]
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
from bioevals import providers  # noqa: E402

# name -> (model, params sent as-is (_raw), max_tokens). temperature 0 everywhere: a judge should not sample.
CANDIDATES = {
    "qwen3-32b": ("deepinfra:Qwen/Qwen3-32B", {"temperature": 0, "enable_thinking": False}, 400),
    "qwen4-35b-a3b": ("deepinfra:Qwen/Qwen4-35B-A3B", {"temperature": 0, "enable_thinking": False}, 400),
    "qwen4-35b-a3b-think": ("deepinfra:Qwen/Qwen4-35B-A3B", {"temperature": 0, "reasoning_effort": "low"}, 6000),
    "qwen3-235b": ("deepinfra:Qwen/Qwen3-235B-A22B-Instruct-2507", {"temperature": 0}, 400),
    "gemma-4-31b": ("deepinfra:google/gemma-4-31B-it", {"temperature": 0}, 400),
    "gpt-oss-120b": ("deepinfra:openai/gpt-oss-120b", {"temperature": 0, "reasoning_effort": "low"}, 4000),
    "glm-5.3-flash": ("deepinfra:zai-org/GLM-5.3-Flash", {"temperature": 0, "reasoning_effort": "low"}, 4000),
    "nemotron-3-super": ("deepinfra:nvidia/NVIDIA-Nemotron-3-Super-120B-A12B", {"temperature": 0}, 4000),
    "glm-5.3": ("deepinfra:zai-org/GLM-5.3", {"temperature": 0, "reasoning_effort": "low"}, 6000),
}
OBJ = re.compile(r"\{.*\}", re.S)


def parse(text):
    m = OBJ.search((text or "").split("</think>")[-1])
    if not m:
        return None
    try:
        p = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return p if isinstance(p, dict) and "docs_answer" in p else None  # an empty object is not a judgement


def doc_text(r, did):
    user = r["messages"][1]["content"]
    m = re.search(rf"\[{re.escape(did)}\] (.*?)(?=\n\n\[D\d+\] |\n\nQuestion: )", user, re.S)
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True, choices=sorted(CANDIDATES))
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jids", help="file with one jid per line: judge only these")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    model, params, max_tokens = CANDIDATES[a.candidate]

    rows = [json.loads(l) for l in open(a.inputs)]
    if a.jids:
        want = {l.strip() for l in open(a.jids) if l.strip()}
        rows = [r for r in rows if r["jid"] in want]
    if a.limit:
        rows = rows[: a.limit]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["jid"] for l in open(out) if not json.loads(l).get("error")} if out.exists() else set()
    rows = [r for r in rows if r["jid"] not in done]
    print(f"{a.candidate}: {len(rows)} to judge, {len(done)} done, {model} {params}", flush=True)

    lock, stop = threading.Lock(), threading.Event()
    t = {"ok": 0, "error": 0, "unparsed": 0, "cost": 0.0, "prompt_tokens": 0, "completion_tokens": 0,
         "reasoning_tokens": 0}

    def work(r):
        if stop.is_set():
            return
        rec = {"jid": r["jid"], "judge": a.candidate}
        try:
            res = providers.chat(model, r["messages"], params={"_raw": True, **params}, max_tokens=max_tokens,
                                 timeout=180)
            text = res["message"].get("content") or ""
            u = res["usage"] or {}
            p = parse(text)
            rec.update(finish_reason=res["finish_reason"], n_output_tokens=u.get("completion_tokens"),
                       parsed=p is not None, raw=text, cost=res["cost"], latency_s=res["latency_s"],
                       prompt_tokens=u.get("prompt_tokens"),
                       reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"))
            if p:
                ans = str(p.get("docs_answer", "")).strip().lower()
                did = str(p.get("evidence_doc", "")).strip().strip("[]")
                quote = str(p.get("evidence_quote", "")).strip()
                txt = doc_text(r, did) if did else None
                rec.update(docs_answer=ans, evidence_doc=did, evidence_quote=quote,
                           quote_ok=bool(quote) and txt is not None and quote in txt)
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
            else:
                t["ok"] += 1
                t["unparsed"] += not rec["parsed"]
                t["cost"] += rec["cost"] or 0
                for k in ("prompt_tokens", "reasoning_tokens"):
                    t[k] += rec.get(k) or 0
                t["completion_tokens"] += rec.get("n_output_tokens") or 0

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for f in as_completed([ex.submit(work, r) for r in rows]):
            f.result()
    t["cost"] = round(t["cost"], 4)
    print(json.dumps(t), flush=True)
    if stop.is_set():
        sys.exit("stopped: the provider refused the key or the spend")


if __name__ == "__main__":
    main()
