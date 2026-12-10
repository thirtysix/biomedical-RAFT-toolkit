#!/bin/bash
#SBATCH --account=project_XXXXXXX
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=00:45:00
#SBATCH --job-name=raft_leak
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Leak test: base and v3 main30k, greedy, subset1k, on the perturbed prompts from
# perturb_ids.py (relabel = oracle never D1; relabel_swap = also oracle rows 4 docs, no-oracle 5).
# Submit from /scratch/project_XXXXXXX/raft_eval11k:  sbatch scripts/roihu_leak_test.sh

export CSC_ENV_INIT_NON_INTERACTIVE=yes
source /etc/profile.d/zz-csc-env.sh
module load python-vllm/0.29.0
set -uo pipefail

W=/scratch/project_XXXXXXX/raft_eval11k
cd "$W" || exit 1
export HF_HOME=$W/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
S=$W/scripts
fail=0

BASE=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-4B-Instruct-2507'))") || exit 1
echo "BASE=$BASE"
declare -A MODEL=([base]=$BASE [main30k]=/scratch/project_XXXXXXX/raft_v3/out/main30k/merged)
[ -f "${MODEL[main30k]}/config.json" ] || { echo "main30k merged model missing"; exit 1; }

for cond in relabel relabel_swap; do
  for arm in base main30k; do
    timeout --signal=KILL 15m python3 -u $S/generate.py --model "${MODEL[$arm]}" --tokenizer "$BASE" --arm "$arm" \
      --prompts $W/inputs/leak_test/${cond}_prompts.jsonl --out $W/out/leak_test/$cond/$arm.jsonl \
      --decoding greedy --subset $W/inputs/subset1k_idx.json || { echo "GEN FAILED $cond $arm"; fail=1; }
    pkill -9 -u "$USER" -f EngineCore 2>/dev/null; sleep 5
  done
done
for f in $W/out/leak_test/*/*.jsonl; do echo "$(wc -l < "$f") $f"; done
exit $fail
