#!/bin/bash
#SBATCH --account=project_XXXXXXX
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=00:20:00
#SBATCH --job-name=raft_v4_expert_basetuned
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Base on its tuned prompt B, greedy, expert set (789 pqa_labeled questions; built by
# scripts/evaluation/v4_expert_basetuned.py). Fair comparator for v4's expert-label numbers (eval-traps #11);
# v4 is not rerun. Submit ON roihu-gpu from /scratch/project_XXXXXXX/raft_v4:
#   sbatch scripts/roihu_v4_expert_basetuned.sh
export CSC_ENV_INIT_NON_INTERACTIVE=yes
source /etc/profile.d/zz-csc-env.sh
module load python-vllm/0.29.0
set -uo pipefail
W=/scratch/project_XXXXXXX/raft_v4
E=/scratch/project_XXXXXXX/raft_eval11k
cd "$W" || exit 1
export HF_HOME=$E/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
BASE=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-4B-Instruct-2507'))") || exit 1
p=$W/inputs/audit/expert_tunedB/prompts.jsonl; [ -s $p ] || { echo "MISSING $p"; exit 1; }
o=$W/out/audit/expert/base_tunedB.jsonl; mkdir -p $(dirname $o)
timeout --signal=KILL ${GEN_TIMEOUT:-8m} python3 -u $E/scripts/generate.py --model "$BASE" --tokenizer "$BASE" --arm base_tunedB \
  --prompts $p --out $o --decoding greedy || { echo "GEN FAILED"; exit 1; }
pkill -9 -u "$USER" -f EngineCore 2>/dev/null
echo "$(wc -l < $o) $o"
