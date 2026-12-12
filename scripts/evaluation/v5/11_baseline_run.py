#!/usr/bin/env python3
"""Run one off-the-shelf model over the baseline inputs (10_baseline_inputs.py) through DeepInfra.

Calls go through bio-evals' `providers.chat` (key handling, retries, 402/403 = stop). Temperature 0; thinking off
where the model allows it, otherwise lowest effort (ARMS says which; fixed in runs/v5/NOTES.md before any output).
Threaded, appends per answer, resumable by jid. Output rows carry the served model, so an alias shows up.

  11_baseline_run.py --arm qwen3.5-9b [--limit 5] [--workers 16]
      -> evaluation_results/v5/baselines/raw/<arm>.jsonl
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT.parent / "bio-evals"))
from bioevals import providers  # noqa: E402

# arm -> (model, params sent as-is (_raw), max_tokens). Reasoning models get room: reasoning shares the budget.
ARMS = {
    "gemma-3-4b": ("deepinfra:google/gemma-3-4b-it", {"temperature": 0}, 700),
    "qwen3.5-9b": ("deepinfra:Qwen/Qwen3.5-9B", {"temperature": 0, "enable_thinking": False}, 700),
    "qwen4-35b-a3b": ("deepinfra:Qwen/Qwen4-35B-A3B", {"temperature": 0, "enable_thinking": False}, 700),
    "gemma-4-31b": ("deepinfra:google/gemma-4-31B-it", {"temperature": 0}, 700),
    "gpt-oss-120b": ("deepinfra:openai/gpt-oss-120b", {"temperature": 0, "reasoning_effort": "low"}, 4000),
    "llama-3.3-70b": ("deepinfra:meta-llama/Llama-3.3-70B-Instruct-Turbo", {"temperature": 0}, 700),
    "qwen3-235b": ("deepinfra:Qwen/Qwen3-235B-A22B-Instruct-2507", {"temperature": 0}, 700),
    "deepseek-v4.1-flash": ("deepinfra:deepseek-ai/DeepSeek-V4.1-Flash-1017", {"temperature": 0, "enable_thinking": False}, 700),
    "gemini-3.1-pro": ("deepinfra:google/gemini-3.1-pro", {"temperature": 0, "reasoning_effort": "low"}, 6000),
    "gemini-3.7-flash": ("deepinfra:google/gemini-3.7-flash", {"temperature": 0, "reasoning_effort": "low"}, 6000),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--inputs", default=str(ROOT / "data/processed/v5_baseline/inputs.jsonl"))
    ap.add_argument("--out_dir", default=str(ROOT / "evaluation_results/v5/baselines/raw"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    model, params, max_tokens = ARMS[a.arm]

    rows = [json.loads(l) for l in open(a.inputs)]
    if a.limit:  # a probe: spread over both sets
        rows = rows[:: max(1, len(rows) // a.limit)][: a.limit]
    out = Path(a.out_dir) / f"{a.arm}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["jid"] for r in map(json.loads, open(out)) if not r.get("error")} if out.exists() else set()
    rows = [r for r in rows if r["jid"] not in done]
    print(f"{a.arm}: {len(rows)} to run, {len(done)} done, {model} {params}", flush=True)

    lock, stop = threading.Lock(), threading.Event()
    t = {"ok": 0, "error": 0, "empty": 0, "cost": 0.0, "prompt_tokens": 0, "completion_tokens": 0,
         "reasoning_tokens": 0, "served": set(), "finish": {}}

    def work(r):
        if stop.is_set():
            return
        rec = {"jid": r["jid"], "arm": a.arm}
        try:
            res = providers.chat(model, r["messages"], params={"_raw": True, **params}, max_tokens=max_tokens,
                                 timeout=240)
            u = res["usage"] or {}
            text = (res["message"].get("content") or "").split("</think>")[-1].strip()
            rec.update(response=text, finish_reason=res["finish_reason"], served_model=res["served_model"],
                       cost=res["cost"], latency_s=res["latency_s"], prompt_tokens=u.get("prompt_tokens"),
                       n_output_tokens=u.get("completion_tokens"),
                       reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"))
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
            t["empty"] += not rec["response"]
            t["cost"] += rec["cost"] or 0
            t["prompt_tokens"] += rec.get("prompt_tokens") or 0
            t["completion_tokens"] += rec.get("n_output_tokens") or 0
            t["reasoning_tokens"] += rec.get("reasoning_tokens") or 0
            t["served"].add(rec["served_model"])
            t["finish"][rec["finish_reason"]] = t["finish"].get(rec["finish_reason"], 0) + 1

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for f in as_completed([ex.submit(work, r) for r in rows]):
            f.result()
    t["cost"] = round(t["cost"], 4)
    t["served"] = sorted(x for x in t["served"] if x)
    print(json.dumps(t), flush=True)
    if stop.is_set():
        sys.exit("stopped: the provider refused the key or the spend")


if __name__ == "__main__":
    main()
