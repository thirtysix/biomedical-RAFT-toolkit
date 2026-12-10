#!/bin/bash
#SBATCH --account=project_XXXXXXX
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=00:30:00
#SBATCH --job-name=raft_v4_audit
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# v4 audit phase B: v4 (merged) and base, greedy, on the novel / hard_neg / expert sets built by
# scripts/evaluation/v4_phaseB_sets.py. Submit ON roihu-gpu from /scratch/project_XXXXXXX/raft_v4:
#   sbatch scripts/roihu_v4_audit.sh   (finished sets are skipped)
# GEN_TIMEOUT 8m: on a too-long prompt vLLM raises and then hangs until killed (job 3805486 lost 2 x 20 min).
export CSC_ENV_INIT_NON_INTERACTIVE=yes
source /etc/profile.d/zz-csc-env.sh
module load python-vllm/0.29.0
set -uo pipefail
W=/scratch/project_XXXXXXX/raft_v4
E=/scratch/project_XXXXXXX/raft_eval11k
cd "$W" || exit 1
export HF_HOME=$E/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
BASE=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-4B-Instruct-2507'))") || exit 1
declare -A MODEL=([base]=$BASE [v4]=$W/out/main30k/merged)
[ -f "${MODEL[v4]}/config.json" ] || { echo "v4 merged model missing"; exit 1; }
for s in novel hard_neg expert; do [ -s $W/inputs/audit/$s/prompts.jsonl ] || { echo "MISSING $s"; exit 1; }; done
fail=0
for arm in v4 base; do
  for s in novel hard_neg expert; do
    o=$W/out/audit/$s/$arm.jsonl; mkdir -p $(dirname $o)
    [ -s "$o" ] && { echo "exists, skip $o"; continue; }
    timeout --signal=KILL ${GEN_TIMEOUT:-8m} python3 -u $E/scripts/generate.py --model "${MODEL[$arm]}" --tokenizer "$BASE" --arm $arm \
      --prompts $W/inputs/audit/$s/prompts.jsonl --out $o --decoding greedy || { echo "GEN FAILED $s $arm"; fail=1; }
    pkill -9 -u "$USER" -f EngineCore 2>/dev/null; sleep 5
  done
done
for f in $W/out/audit/*/*.jsonl; do echo "$(wc -l < "$f") $f"; done
exit $fail
