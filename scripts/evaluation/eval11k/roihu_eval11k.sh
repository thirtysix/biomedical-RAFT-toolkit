#!/bin/bash
#SBATCH --account=project_XXXXXXX
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=02:30:00
#SBATCH --job-name=raft_eval11k
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Usage: sbatch --export=ALL,MODE=smoke roihu_eval11k.sh   (50 validation rows per arm)
#        sbatch --export=ALL,MODE=main  roihu_eval11k.sh   (full test greedy + 1k subset qwen-sampled)

export CSC_ENV_INIT_NON_INTERACTIVE=yes
source /etc/profile.d/zz-csc-env.sh
module load python-vllm/0.29.0
set -uo pipefail

W=/scratch/project_XXXXXXX/raft_eval11k
cd "$W" || exit 1
export HF_HOME=$W/hf
export TOKENIZERS_PARALLELISM=false
MODE=${MODE:-smoke}
S=$W/scripts
fail=0

BASE=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-4B-Instruct-2507'))") || exit 1
echo "BASE=$BASE (revision $(basename "$BASE"))"

declare -A ADAPTER=(
  [v1]=$W/adapters/v1_ckpt3000
  [v2]=$W/adapters/v2_ckpt11000
  [v2end]=$W/adapters/v2_ckpt12500
)
declare -A MODEL=([base]=$BASE)
for arm in v1 v2 v2end; do
  python3 -u $S/merge.py --base "$BASE" --adapter "${ADAPTER[$arm]}" --out "$W/merged/$arm" || { echo "MERGE FAILED $arm"; exit 1; }
  MODEL[$arm]=$W/merged/$arm
done

gen() {  # arm prompts out [extra args]; GEN_TIMEOUT guards against a hung vLLM exit
  local arm=$1 prompts=$2 out=$3; shift 3
  timeout --signal=KILL "${GEN_TIMEOUT:-60m}" python3 -u $S/generate.py --model "${MODEL[$arm]}" --tokenizer "$BASE" --arm "$arm" \
    --prompts "$prompts" --out "$out" "$@" || { echo "GEN FAILED $arm $out"; fail=1; }
  # A vLLM engine-core child can outlive its parent and keep the GPU memory; this job
  # runs only our vLLM processes, so clear any leftovers before the next arm loads.
  pkill -9 -u "$USER" -f EngineCore 2>/dev/null; sleep 5
}

if [ "$MODE" = smoke ]; then
  GEN_TIMEOUT=10m
  for arm in base v1 v2 v2end; do
    gen $arm $W/inputs/val_smoke_prompts.jsonl $W/out/smoke/$arm.jsonl --limit 50
  done
  # Gate for the dependent main job: 50 non-empty rows per arm, and each merged arm
  # differs from base on most rows (i.e. the adapter merge took effect).
  python3 - <<'PY' || fail=1
import json
d = {a: {json.loads(l)["idx"]: json.loads(l)["response"] for l in open(f"out/smoke/{a}.jsonl")}
     for a in ["base", "v1", "v2", "v2end"]}
for a, r in d.items():
    ne = sum(bool(x.strip()) for x in r.values())
    print(a, "rows", len(r), "non-empty", ne)
    assert len(r) == 50 and ne >= 45, a
for a in ["v1", "v2", "v2end"]:
    diff = sum(d[a][i] != d["base"][i] for i in d["base"])
    print(a, "differs from base on", diff, "of 50")
    assert diff >= 25, a
print("SMOKE GATE OK")
PY
elif [ "$MODE" = main ]; then
  GEN_TIMEOUT=45m
  for arm in base v1 v2 v2end; do
    gen $arm $W/inputs/test_prompts.jsonl $W/out/greedy/$arm.jsonl --decoding greedy
  done
  GEN_TIMEOUT=15m
  for arm in base v1 v2 v2end; do
    gen $arm $W/inputs/test_prompts.jsonl $W/out/qwen_subset1k/$arm.jsonl --decoding qwen \
      --subset $W/inputs/subset1k_idx.json
  done
else
  echo "unknown MODE=$MODE"; exit 1
fi
for f in $W/out/*/*.jsonl; do echo "$(wc -l < "$f") $f"; done
exit $fail
