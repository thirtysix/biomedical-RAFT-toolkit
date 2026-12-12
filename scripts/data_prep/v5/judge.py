"""Answerability judge with vLLM (Roihu GH200, python-vllm/0.29.0). Inputs from 02_judge_inputs.py.

Greedy. --thinking turns on Qwen3's thinking mode (chat-template enable_thinking); the JSON is
parsed from the text after </think>. Resumable by jid. Writes the raw text plus the parsed
fields and, when the quote is not verbatim in the named document, quote_ok=false.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--inputs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--thinking", action="store_true")
ap.add_argument("--max_tokens", type=int, default=None)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--chunk", type=int, default=4000, help="write after every chunk, so a timeout keeps the work done")
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.inputs)]
if a.limit:
    rows = rows[: a.limit]
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
done = {json.loads(l)["jid"] for l in open(out)} if out.exists() else set()
rows = [r for r in rows if r["jid"] not in done]
print(f"{len(rows)} to judge, {len(done)} already done, thinking={a.thinking}", flush=True)
if not rows:
    raise SystemExit(0)

tok = AutoTokenizer.from_pretrained(a.model)
prompts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=a.thinking) for r in rows]
max_tokens = a.max_tokens or (6000 if a.thinking else 400)
sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=42)
llm = LLM(model=a.model, max_model_len=8192 + (6000 if a.thinking else 0), seed=42,
          gpu_memory_utilization=0.90, enable_prefix_caching=True)

OBJ = re.compile(r"\{.*\}", re.S)


def parse(text):
    body = text.split("</think>")[-1]
    m = OBJ.search(body)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def doc_text(r, did):
    user = r["messages"][1]["content"]
    m = re.search(rf"\[{re.escape(did)}\] (.*?)(?=\n\n\[D\d+\] |\n\nQuestion: )", user, re.S)
    return m.group(1) if m else None


n_out = 0
t0 = time.time()
for start in range(0, len(rows), a.chunk):
  res = llm.generate(prompts[start:start + a.chunk], sp)
  with open(out, "a") as f:
    for r, o in zip(rows[start:start + a.chunk], res):
        c = o.outputs[0]
        n_out += len(c.token_ids)
        p = parse(c.text)
        rec = {"jid": r["jid"], "finish_reason": c.finish_reason, "n_output_tokens": len(c.token_ids),
               "parsed": p is not None, "raw": c.text}
        if p:
            ans = str(p.get("docs_answer", "")).strip().lower()
            did = str(p.get("evidence_doc", "")).strip().strip("[]")
            quote = str(p.get("evidence_quote", "")).strip()
            txt = doc_text(r, did) if did else None
            rec.update(docs_answer=ans, evidence_doc=did, evidence_quote=quote,
                       quote_ok=bool(quote) and txt is not None and quote in txt)
        f.write(json.dumps(rec) + "\n")
  print(f"chunk done: {start + len(res)}/{len(rows)} in {time.time() - t0:.0f}s", flush=True)
dt = time.time() - t0
print(json.dumps({"n": len(rows), "seconds": round(dt, 1), "output_tokens": n_out,
                  "out_tok_per_s": round(n_out / dt, 1)}), flush=True)
# vLLM 0.29 on Roihu leaves the engine core alive and the interpreter never exits (job 3674956).
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
