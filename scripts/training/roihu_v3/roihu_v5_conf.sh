#!/bin/bash
#SBATCH --account=project_XXXXXXX
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=00:25:00
#SBATCH --job-name=raft_v5_conf
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# First-token probabilities on the gate prompts: base on its prompt frontier (4,800 rows) and on the training
# prompt, v5 (picked adapter, merged here and deleted again) on the training prompt. For a confidence threshold
# that puts base at v5's coverage. Submit ON roihu-gpu from /scratch/project_XXXXXXX/raft_v5.
export CSC_ENV_INIT_NON_INTERACTIVE=yes
source /etc/profile.d/zz-csc-env.sh
module load python-vllm/0.29.0
set -uo pipefail
W=/scratch/project_XXXXXXX/raft_v5
E=/scratch/project_XXXXXXX/raft_eval11k
cd "$W" || exit 1
export HF_HOME=$E/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
BASE=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-4B-Instruct-2507'))") || exit 1
R=$W/out/main
M=$R/merged_v5
O=$R/firsttoken
fail=0
ft() {  # model prompts out
  [ -s "$3" ] && { echo "exists, skip $3"; return 0; }
  timeout --signal=KILL 8m python3 -u $W/scripts/firsttoken.py --model "$1" --tokenizer "$BASE" --prompts "$2" --out "$3" \
    || { echo "FAILED $3"; fail=1; }
  pkill -9 -u "$USER" -f EngineCore 2>/dev/null; sleep 5
}
ft "$BASE" $W/inputs/gate/base_frontier.jsonl $O/base_frontier.jsonl
ft "$BASE" $W/inputs/gate/train.jsonl $O/base_train.jsonl
[ -f $M/config.json ] || python3 -u $E/scripts/merge.py --base "$BASE" --adapter $R/adapter --out $M || { echo "MERGE FAILED"; exit 1; }
ft $M $W/inputs/gate/train.jsonl $O/v5.jsonl
[ $fail = 0 ] && rm -rf $M
wc -l $O/*.jsonl
exit $fail
