#!/bin/bash
#SBATCH --account=project_XXXXXXX
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=00:40:00
#SBATCH --job-name=raft_v4_basetuned
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Base on its own tuned prompts (train layout; 02_build_prompts.py train_tunedA / train_tunedB), greedy,
# full retrieval test. The fair comparator for v4's yes/no numbers (eval-traps #11). v4 is not rerun:
# 03_score.py pairs these with out/retrieval/train/v4.jsonl. Submit ON roihu-gpu from
# /scratch/project_XXXXXXX/raft_v4:  sbatch scripts/roihu_v4_retrieval_basetuned.sh
export CSC_ENV_INIT_NON_INTERACTIVE=yes
source /etc/profile.d/zz-csc-env.sh
module load python-vllm/0.29.0
set -uo pipefail
W=/scratch/project_XXXXXXX/raft_v4
E=/scratch/project_XXXXXXX/raft_eval11k
cd "$W" || exit 1
export HF_HOME=$E/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
BASE=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-4B-Instruct-2507'))") || exit 1
fail=0
for s in train_tunedA train_tunedB; do
  p=$W/inputs/retrieval/$s/prompts.jsonl; [ -s $p ] || { echo "MISSING $s"; exit 1; }
  o=$W/out/retrieval/$s/base.jsonl; mkdir -p $(dirname $o)
  timeout --signal=KILL ${GEN_TIMEOUT:-12m} python3 -u $E/scripts/generate.py --model "$BASE" --tokenizer "$BASE" --arm base \
    --prompts $p --out $o --decoding greedy || { echo "GEN FAILED $s"; fail=1; }
  pkill -9 -u "$USER" -f EngineCore 2>/dev/null; sleep 5
done
for f in $W/out/retrieval/train_tuned*/base.jsonl; do echo "$(wc -l < "$f") $f"; done
exit $fail
