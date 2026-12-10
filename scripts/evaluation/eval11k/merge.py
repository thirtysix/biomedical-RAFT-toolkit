"""Merge a LoRA adapter into the bf16 base and save it, with the BASE tokenizer.

Every arm uses the base model's tokenizer and chat template, so the prompt text is
identical across arms. Runs on Roihu inside the python-vllm module (peft 0.21).
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

out = Path(a.out)
if (out / "merge_done.json").exists():
    print("already merged:", out)
    raise SystemExit(0)

cfg = json.load(open(Path(a.adapter) / "adapter_config.json"))
md5 = hashlib.md5(open(Path(a.adapter) / "adapter_model.safetensors", "rb").read()).hexdigest()
print("adapter", a.adapter, "md5", md5, "r", cfg.get("r"), "alpha", cfg.get("lora_alpha"),
      "rslora", cfg.get("use_rslora"), "trained on", cfg.get("base_model_name_or_path"))

base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map="cuda")
model = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
model.save_pretrained(out, safe_serialization=True)
AutoTokenizer.from_pretrained(a.base).save_pretrained(out)
json.dump({"adapter": a.adapter, "adapter_md5": md5, "base": a.base, "adapter_config": cfg},
          open(out / "merge_done.json", "w"), indent=1)
print("merged ->", out)
