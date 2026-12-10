#!/bin/bash
#SBATCH --account=project_XXXXXXX
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --job-name=raft_v3
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# v3 retrain on Roihu GH200. Submit from /scratch/project_XXXXXXX/raft_v3:
#   sbatch -p gputest   -t 00:15:00 --export=ALL,MODE=check roihu_v3.sh
#   sbatch -p gpumedium -t 01:00:00 --export=ALL,MODE=run,RUN=pilot5k,DATA=train_5000,EVAL=subset roihu_v3.sh
#   sbatch -p gpumedium -t 03:00:00 --export=ALL,MODE=run,RUN=main30k,DATA=train_30000,EVAL=full roihu_v3.sh
# Optional: MAXTOK (token budget per micro-batch; overrides BS), BS, GA, CKPT=1.
# Check 3716122: bs4 = 78 GB peak of 95 at ~8k-token batches, so use MAXTOK=8192 GA=4 (~16 rows/step).
# run = train (python-pytorch) -> merge -> vLLM generate (python-vllm) -> output gate.

export CSC_ENV_INIT_NON_INTERACTIVE=yes
source /etc/profile.d/zz-csc-env.sh
set -uo pipefail

W=/scratch/project_XXXXXXX/raft_v3
E=/scratch/project_XXXXXXX/raft_eval11k
cd "$W" || exit 1
export HF_HOME=$E/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # variable batch shapes: less fragmentation
MODE=${MODE:-check}
S=$W/scripts

module load python-pytorch/2.13
BASE=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-4B-Instruct-2507'))") || exit 1
echo "BASE=$BASE"

if [ "$MODE" = check ]; then
  python3 -u $S/train_lora.py --mode check --model "$BASE" --data $W/data/train_5000.npz --out $W/out/check
  exit $?
fi

[ "$MODE" = run ] || { echo "unknown MODE=$MODE"; exit 1; }
RUN=${RUN:?} DATA=${DATA:?} EVAL=${EVAL:-subset}
R=$W/out/$RUN
CK=""; [ "${CKPT:-0}" = 1 ] && CK="--ckpt"
if [ ! -f $R/adapter/adapter_model.safetensors ]; then
  python3 -u $S/train_lora.py --mode train --model "$BASE" --data $W/data/$DATA.npz \
    --val $W/data/tok_validation.npz --out $R --bs ${BS:-4} --max_tokens ${MAXTOK:-0} --grad_accum ${GA:-2} $CK \
    || { echo "TRAIN FAILED"; exit 1; }
fi

module purge
module load python-vllm/0.29.0
python3 -u $E/scripts/merge.py --base "$BASE" --adapter $R/adapter --out $R/merged || { echo "MERGE FAILED"; exit 1; }

gen() {  # out [extra args]
  local o=$1; shift
  timeout --signal=KILL "${GEN_TIMEOUT:-45m}" python3 -u $E/scripts/generate.py --model $R/merged --tokenizer "$BASE" \
    --arm $RUN --prompts $E/inputs/test_prompts.jsonl --out $o "$@" || { echo "GEN FAILED $o"; return 1; }
  pkill -9 -u "$USER" -f EngineCore 2>/dev/null; sleep 5
}
fail=0
if [ "$EVAL" = subset ]; then
  gen $R/gen/greedy_subset1k.jsonl --decoding greedy --subset $E/inputs/subset1k_idx.json || fail=1
else
  gen $R/gen/greedy.jsonl --decoding greedy || fail=1
  GEN_TIMEOUT=15m gen $R/gen/qwen_subset1k.jsonl --decoding qwen --subset $E/inputs/subset1k_idx.json || fail=1
fi

# Gate: every row answered, and none of v2's "<tool_call>" openers.
python3 - "$R"/gen/*.jsonl <<'PY' || fail=1
import json, sys
for p in sys.argv[1:]:
    r = [json.loads(l) for l in open(p)]
    empty = sum(not x["response"].strip() for x in r)
    tool = sum("tool_call>" in x["response"][:20] for x in r)
    first = sum(x["response"].lstrip().startswith(("Yes.", "No.", "The evidence is mixed", "I cannot answer")) for x in r)
    print(p, "rows", len(r), "empty", empty, "tool_call opener", tool, "v3-style opener", first)
    assert empty <= 0.01 * len(r) and tool <= 0.01 * len(r), p
print("GATE OK")
PY
exit $fail
