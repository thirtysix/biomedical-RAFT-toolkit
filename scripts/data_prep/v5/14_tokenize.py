#!/usr/bin/env python3
"""Tokenize v5 chat rows (12_build_rows.py) into the npz that train_lora.py reads.

Same encoding as scripts/training/roihu_v3/prepare_data.py: the base tokenizer's chat template; tokens of
all rows concatenated, offsets, and plen = prompt length (system + user + "<|im_start|>assistant\\n").
Labels are positions plen .. len-2. Rows keep the builder's order (already shuffled); rows longer than
--max_len are dropped and counted.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"

ap = argparse.ArgumentParser()
ap.add_argument("--rows", required=True)
ap.add_argument("--out", required=True, help="npz path; a .json manifest is written next to it")
ap.add_argument("--max_len", type=int, default=3072)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(TOKENIZER)
rows = [json.loads(l) for l in open(a.rows)]
toks, plen, kept, mismatch, too_long = [], [], [], 0, 0
for i, r in enumerate(rows):
    msgs = r["messages"]
    full = tok.apply_chat_template(msgs, tokenize=False)
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    assert full.startswith(prompt)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    f = tok(full, add_special_tokens=False)["input_ids"]
    assert f[: len(p)] == p and f[-2] == 151645 and tok.decode(f[-1:]) == "\n"
    mismatch += tok.decode(f[len(p): -2]) != msgs[-1]["content"]
    if len(f) > a.max_len:
        too_long += 1
        continue
    toks.append(np.asarray(f, dtype=np.int32))
    plen.append(len(p))
    kept.append(i)
lens = np.array([len(t) for t in toks], dtype=np.int64)
plen = np.array(plen, dtype=np.int32)
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
np.savez(out, tokens=np.concatenate(toks), offsets=np.concatenate([[0], np.cumsum(lens)]), plen=plen,
         row_idx=np.array(kept, dtype=np.int32))
from collections import Counter  # noqa: E402
man = {"rows_in": len(rows), "rows": len(kept), "dropped_over_max_len": too_long, "max_len": a.max_len,
       "label_decode_mismatches": int(mismatch), "tokenizer": TOKENIZER, "source": a.rows,
       "source_md5": hashlib.md5(Path(a.rows).read_bytes()).hexdigest(),
       "targets": dict(Counter(rows[i]["target"] for i in kept)),
       "tokens_total": int(lens.sum()), "tokens_trained": int((lens - plen - 1).sum()),
       "len_p50_p95_max": np.percentile(lens, [50, 95, 100]).astype(int).tolist(),
       "npz_md5": hashlib.md5(out.read_bytes()).hexdigest()}
out.with_suffix(".json").write_text(json.dumps(man, indent=1))
print(json.dumps(man, indent=1))
