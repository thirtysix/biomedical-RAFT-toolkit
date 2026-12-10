"""Expert set (789 pqa_labeled questions v4 never trained on) with base's tuned system prompt B
(02_build_prompts.py TUNED_B, chosen on the retrieval test before this run; eval-traps #11).
Only the system message changes; documents and question are byte-identical to the expert prompts. 2026-12-10."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/evaluation/retrieval"))
import importlib; bp = importlib.import_module("02_build_prompts")
src = ROOT / "data/processed/v4_audit/expert/prompts.jsonl"
dst = ROOT / "data/processed/v4_audit/expert_tunedB/prompts.jsonl"
dst.parent.mkdir(parents=True, exist_ok=True)
n = 0
with open(dst, "w") as f:
    for line in open(src):
        r = json.loads(line)
        assert r["messages"][0]["role"] == "system" and r["messages"][0]["content"] == bp.SYSTEM
        r["messages"][0]["content"] = bp.TUNED_B
        f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
print(n, "->", dst)
