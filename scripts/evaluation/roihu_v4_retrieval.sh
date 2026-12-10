#!/bin/bash
#SBATCH --account=project_XXXXXXX
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=01:00:00
#SBATCH --job-name=raft_v4_retr
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# v4 real-retrieval eval: v4 (merged) and base, greedy, on BM25 top-5 chunk prompts in two renderings
# (train / deploy) built by scripts/evaluation/retrieval/02_build_prompts.py. Submit ON roihu-gpu from
# /scratch/project_XXXXXXX/raft_v4:  sbatch scripts/roihu_v4_retrieval.sh   (generate.py resumes by idx: rows already in an output are skipped)
# GEN_TIMEOUT: on a too-long prompt vLLM raises and then hangs until killed (job 3805486).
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
for s in train deploy deploy_notitle; do [ -s $W/inputs/retrieval/$s/prompts.jsonl ] || { echo "MISSING $s"; exit 1; }; done
fail=0
for arm in v4 base; do
  for s in train deploy deploy_notitle; do
    o=$W/out/retrieval/$s/$arm.jsonl; mkdir -p $(dirname $o)
    timeout --signal=KILL ${GEN_TIMEOUT:-12m} python3 -u $E/scripts/generate.py --model "${MODEL[$arm]}" --tokenizer "$BASE" --arm $arm \
      --prompts $W/inputs/retrieval/$s/prompts.jsonl --out $o --decoding greedy || { echo "GEN FAILED $s $arm"; fail=1; }
    pkill -9 -u "$USER" -f EngineCore 2>/dev/null; sleep 5
  done
done
for f in $W/out/retrieval/*/*.jsonl; do echo "$(wc -l < "$f") $f"; done
exit $fail
