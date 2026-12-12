"""First-token probabilities from a GGUF build of the base model (llama-cpp-python), gate prompts of one rendering.

Same prompt text as firsttoken.py (HF chat template, generation prompt added). Writes per prompt: mass on yes / no /
other spellings from the full-vocabulary softmax, and the top 20 tokens (to compare with the vLLM top-20 numbers).
Usage: venv/bin/python firsttoken_gguf.py --gguf X.gguf --out Y.jsonl [--render tunedB] [--gpu_layers -1]
"""
import argparse
import json
import re
from pathlib import Path

import llama_cpp
import numpy as np
from llama_cpp import Llama
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--gguf", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--prompts", default=str(ROOT / "data/processed/v5_gate/prompts/base_frontier.jsonl"))
ap.add_argument("--meta", default=str(ROOT / "data/processed/v5_gate/prompts/meta.jsonl"))
ap.add_argument("--render", default="tunedB")
ap.add_argument("--gpu_layers", type=int, default=-1)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
meta = {m["idx"]: m for m in map(json.loads, open(a.meta))}
rows = [r for r in map(json.loads, open(a.prompts)) if meta[r["idx"]]["render"] == a.render and meta[r["idx"]]["set"] == "gate"]
rows = rows[:a.limit] if a.limit else rows
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
llm = Llama(model_path=a.gguf, n_gpu_layers=a.gpu_layers, n_ctx=4096, n_batch=1024, n_threads=a.threads, verbose=False)
V = llm.n_vocab()
norm = lambda t: re.sub(r"[^a-z]", "", t.lower())  # noqa: E731
text = [llm.detokenize([i], special=True).decode("utf-8", "replace") for i in range(V)]
kind = np.array([{"yes": 1, "no": 2}.get(norm(t), 0) for t in text])
print("vocab", V, "yes spellings", int((kind == 1).sum()), "no spellings", int((kind == 2).sum()), flush=True)
mism = 0
with open(a.out, "w") as f:
    for n, r in enumerate(rows):
        s = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
        ids = llm.tokenize(s.encode(), add_bos=False, special=True)
        mism += ids != tok(s, add_special_tokens=False)["input_ids"]
        llm.reset()
        llm.eval(ids)
        z = np.ctypeslib.as_array(llama_cpp.llama_get_logits_ith(llm.ctx, -1), shape=(V,)).astype(np.float64)
        assert z.std() > 0, "no logits"
        lp = z - z.max()
        lp -= np.log(np.exp(lp).sum())
        p = np.exp(lp)
        top = np.argsort(-lp)[:20]
        f.write(json.dumps({"idx": r["idx"], "yes": float(p[kind == 1].sum()), "no": float(p[kind == 2].sum()),
                            "other": float(p[kind == 0].sum()), "top": [[text[i], float(lp[i])] for i in top]}) + "\n")
        if n % 100 == 0:
            print(n, len(ids), flush=True)
print("wrote", a.out, len(rows), "prompts whose llama.cpp token ids differ from the HF tokenizer's:", mism)
