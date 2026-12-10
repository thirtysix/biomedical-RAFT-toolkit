#!/bin/bash
#SBATCH --account=project_XXXXXXX
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --job-name=raft_v4
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# v4 retrain (v3 recipe on raft_final_v4: doc labels after the shuffle, 3-6 docs independent of
# has_oracle). Submit ON roihu-gpu (ARM login; from roihu-cpu, --export=ALL carries the x86 module
# env and the amd64 pytorch container fails in 2 s, job 3800699), from /scratch/project_XXXXXXX/raft_v4,
# pointing at the synced script itself
# (a stale top-level copy once cost a failed v3 job):
#   sbatch -p gpumedium -t 03:30:00 --export=ALL,RUN=main30k,DATA=train_30000,MAXTOK=8192,GA=4 scripts/roihu_v4.sh
# train (python-pytorch) -> merge -> vLLM generate (python-vllm) -> output gate. Generation, all greedy:
#   v4 arm: v4 test full (10,895); subset1k of the v3 original, relabel and relabel_swap prompts
#   base:   v4 test full (base already has the other three from eval11k and leak test 3784998)

export CSC_ENV_INIT_NON_INTERACTIVE=yes
source /etc/profile.d/zz-csc-env.sh
set -uo pipefail

W=/scratch/project_XXXXXXX/raft_v4
E=/scratch/project_XXXXXXX/raft_eval11k
cd "$W" || exit 1
export HF_HOME=$E/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=$W/scripts
RUN=${RUN:?} DATA=${DATA:?}
R=$W/out/$RUN
for f in $W/data/$DATA.npz $W/data/tok_validation.npz $W/inputs/v4_test_prompts.jsonl \
         $E/inputs/test_prompts.jsonl $E/inputs/subset1k_idx.json \
         $E/inputs/leak_test/relabel_prompts.jsonl $E/inputs/leak_test/relabel_swap_prompts.jsonl; do
  [ -f "$f" ] || { echo "MISSING $f"; exit 1; }
done

module load python-pytorch/2.13
BASE=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-4B-Instruct-2507'))") || exit 1
echo "BASE=$BASE"

CK=""; [ "${CKPT:-0}" = 1 ] && CK="--ckpt"
if [ ! -f $R/adapter/adapter_model.safetensors ]; then
  python3 -u $S/train_lora.py --mode train --model "$BASE" --data $W/data/$DATA.npz \
    --val $W/data/tok_validation.npz --out $R --bs ${BS:-4} --max_tokens ${MAXTOK:-0} --grad_accum ${GA:-2} $CK \
    || { echo "TRAIN FAILED"; exit 1; }
fi

module purge
module load python-vllm/0.29.0
[ -f $R/merged/config.json ] || python3 -u $E/scripts/merge.py --base "$BASE" --adapter $R/adapter --out $R/merged \
  || { echo "MERGE FAILED"; exit 1; }

gen() {  # model arm prompts out [extra args]
  local m=$1 arm=$2 p=$3 o=$4; shift 4
  [ -s "$o" ] && { echo "exists, skip $o"; return 0; }
  timeout --signal=KILL "${GEN_TIMEOUT:-45m}" python3 -u $E/scripts/generate.py --model "$m" --tokenizer "$BASE" \
    --arm "$arm" --prompts "$p" --out "$o" --decoding greedy "$@" || { echo "GEN FAILED $o"; return 1; }
  pkill -9 -u "$USER" -f EngineCore 2>/dev/null; sleep 5
}
fail=0
G=$R/gen
gen $R/merged $RUN $W/inputs/v4_test_prompts.jsonl $G/v4test_greedy.jsonl || fail=1
for cond in original relabel relabel_swap; do
  p=$E/inputs/leak_test/${cond}_prompts.jsonl; [ $cond = original ] && p=$E/inputs/test_prompts.jsonl
  GEN_TIMEOUT=15m gen $R/merged $RUN $p $G/${cond}_greedy_subset1k.jsonl --subset $E/inputs/subset1k_idx.json || fail=1
done
gen "$BASE" base $W/inputs/v4_test_prompts.jsonl $W/out/base/v4test_greedy.jsonl || fail=1

# Gate: every row answered, and none of v2's "<tool_call>" openers.
python3 - $G/*.jsonl $W/out/base/v4test_greedy.jsonl <<'PY' || fail=1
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
