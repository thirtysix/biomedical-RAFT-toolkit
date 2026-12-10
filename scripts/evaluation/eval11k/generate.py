"""Generate responses for one arm with vLLM (Roihu GH200, python-vllm/0.29.0).

Prompt = messages[:-1] (stored training system + user turn) rendered with the BASE
tokenizer's chat template, add_generation_prompt=True. Decoding is fixed by
PREREGISTRATION.md: --decoding greedy (primary) or qwen (sensitivity, subset only).
Resumable: rows whose idx is already in --out are skipped.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Instruct-2507")
ap.add_argument("--arm", required=True)
ap.add_argument("--prompts", required=True)
ap.add_argument("--subset", default=None, help="json list of idx to keep")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--decoding", choices=["greedy", "qwen"], default="greedy")
ap.add_argument("--max_tokens", type=int, default=512)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", required=True)
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.prompts)]
if a.subset:
    keep = set(json.load(open(a.subset)))
    rows = [r for r in rows if r["idx"] in keep]
if a.limit:
    rows = rows[: a.limit]
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
done = set()
if out.exists():
    done = {json.loads(l)["idx"] for l in open(out)}
rows = [r for r in rows if r["idx"] not in done]
print(f"{a.arm}: {len(rows)} to generate, {len(done)} already done", flush=True)
if not rows:
    raise SystemExit(0)

tok = AutoTokenizer.from_pretrained(a.tokenizer)
prompts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in rows]

if a.decoding == "greedy":
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, seed=a.seed)
else:  # Qwen3-4B-Instruct-2507 model-card recommendation
    sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, max_tokens=a.max_tokens, seed=a.seed)

llm = LLM(model=a.model, tokenizer=a.tokenizer, dtype="bfloat16", max_model_len=8192,
          seed=a.seed, gpu_memory_utilization=0.85, enable_prefix_caching=True)
t0 = time.time()
res = llm.generate(prompts, sp)
dt = time.time() - t0
n_in = sum(len(o.prompt_token_ids) for o in res)
n_out = sum(len(o.outputs[0].token_ids) for o in res)
with open(out, "a") as f:
    for r, o in zip(rows, res):
        c = o.outputs[0]
        f.write(json.dumps({"idx": r["idx"], "arm": a.arm, "decoding": a.decoding,
                            "response": c.text, "finish_reason": c.finish_reason,
                            "n_prompt_tokens": len(o.prompt_token_ids),
                            "n_output_tokens": len(c.token_ids)}) + "\n")
print(json.dumps({"arm": a.arm, "decoding": a.decoding, "n": len(rows), "seconds": round(dt, 1),
                  "prompt_tokens": n_in, "output_tokens": n_out,
                  "out_tok_per_s": round(n_out / dt, 1)}), flush=True)
# vLLM 0.29 on Roihu left the engine-core process alive after generate() and the
# interpreter never exited (smoke job 3674956 hung 47 min). Output is flushed above.
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
