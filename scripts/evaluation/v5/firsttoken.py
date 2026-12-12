"""First generated token with its top-20 log-probabilities, per prompt (vLLM, Roihu).

Used for a confidence threshold: the probability the model puts on opening with "Yes" or "No".
Same prompt rendering as eval11k/generate.py (base tokenizer chat template, generation prompt added).
"""
import argparse
import json
import os
import sys
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Instruct-2507")
ap.add_argument("--prompts", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.prompts)]
tok = AutoTokenizer.from_pretrained(a.tokenizer)
prompts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in rows]
llm = LLM(model=a.model, tokenizer=a.tokenizer, dtype="bfloat16", max_model_len=8192, seed=42,
          gpu_memory_utilization=0.85, enable_prefix_caching=True)
res = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1, logprobs=20, seed=42))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "w") as f:
    for r, o in zip(rows, res):
        lp = o.outputs[0].logprobs[0]
        top = sorted(((v.decoded_token, v.logprob) for v in lp.values()), key=lambda x: -x[1])
        f.write(json.dumps({"idx": r["idx"], "first": o.outputs[0].text, "top": top}) + "\n")
print("wrote", a.out, len(rows), flush=True)
sys.stdout.flush()
os._exit(0)
