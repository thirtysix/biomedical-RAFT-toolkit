#!/bin/bash
#SBATCH --account=project_XXXXXXX
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --job-name=raft_v5b
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# v5b: two arms in one job, as roihu_v5.sh without the base and v4 generations (job 3875512's are the comparators):
#   v5b     the V2 set (data/train_v5b.npz: V1 + audited borderline rows), seed 42 (the v5 seed)
#   v5_s43  the v5 set (data/train_v5.npz), seed 43: how far v5's numbers move with the seed
# Both pick their epoch by the v5 rule on the SAME v5 validation rows, then generate the gate, the PubMedQA
# real-retrieval rows and the v4 test subset.
# Submit ON roihu-gpu from /scratch/project_XXXXXXX/raft_v5 (see roihu_v4.sh for why):
#   sbatch -p gpumedium -t 01:30:00 scripts/roihu_v5b.sh
# Staged: data/{train_v5b,train_v5,tok_validation}.npz, inputs/{val.jsonl,val_prompts.jsonl},
#         inputs/gate/train.jsonl, scripts/{train_lora.py,select_epoch.py}
export CSC_ENV_INIT_NON_INTERACTIVE=yes
source /etc/profile.d/zz-csc-env.sh
set -uo pipefail

W=/scratch/project_XXXXXXX/raft_v5
V4=/scratch/project_XXXXXXX/raft_v4
E=/scratch/project_XXXXXXX/raft_eval11k
cd "$W" || exit 1
export HF_HOME=$E/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=$W/scripts
EPOCHS=${EPOCHS:-3}
ARMS=${ARMS:-"v5b:train_v5b:42 v5_s43:train_v5:43"}
PQA=$V4/inputs/retrieval/train/prompts.jsonl
for f in $W/data/train_v5b.npz $W/data/train_v5.npz $W/data/tok_validation.npz $W/inputs/val.jsonl \
         $W/inputs/val_prompts.jsonl $W/inputs/gate/train.jsonl $PQA $V4/inputs/v4_test_prompts.jsonl \
         $E/inputs/subset1k_idx.json $S/train_lora.py $S/select_epoch.py $E/scripts/merge.py $E/scripts/generate.py; do
  [ -f "$f" ] || { echo "MISSING $f"; exit 1; }
done

module load python-pytorch/2.13
BASE=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-4B-Instruct-2507'))") || exit 1
echo "BASE=$BASE"
for spec in $ARMS; do
  IFS=: read -r TAG DATA SEED <<< "$spec"
  R=$W/out/$TAG
  if [ ! -f $R/adapter/adapter_model.safetensors ]; then
    python3 -u $S/train_lora.py --mode train --model "$BASE" --data $W/data/$DATA.npz \
      --val $W/data/tok_validation.npz --out $R --max_tokens ${MAXTOK:-8192} --grad_accum ${GA:-2} \
      --epochs $EPOCHS --save_epochs --seed $SEED || { echo "TRAIN FAILED $TAG"; exit 1; }
  fi
done

module purge
module load python-vllm/0.29.0
fail=0
merge() {  # adapter out
  [ -f $2/config.json ] || python3 -u $E/scripts/merge.py --base "$BASE" --adapter $1 --out $2 || { echo "MERGE FAILED $1"; exit 1; }
}
gen() {  # model arm prompts out [extra args]
  local m=$1 arm=$2 p=$3 o=$4; shift 4
  [ -s "$o" ] && { echo "exists, skip $o"; return 0; }
  timeout --signal=KILL "${GEN_TIMEOUT:-15m}" python3 -u $E/scripts/generate.py --model "$m" --tokenizer "$BASE" \
    --arm "$arm" --prompts "$p" --out "$o" --decoding greedy "$@" || { echo "GEN FAILED $o"; fail=1; }
  pkill -9 -u "$USER" -f EngineCore 2>/dev/null; sleep 5
}

for spec in $ARMS; do
  IFS=: read -r TAG DATA SEED <<< "$spec"
  R=$W/out/$TAG
  G=$R/gen
  # 1. epoch choice on held-out mined rows (not the gate)
  for e in $(seq 1 $EPOCHS); do
    merge $R/adapter_e$e $R/merged_e$e
    gen $R/merged_e$e ${TAG}_e$e $W/inputs/val_prompts.jsonl $G/val_e$e.jsonl
  done
  python3 $S/select_epoch.py --val $W/inputs/val.jsonl --gen "$G/val_e*.jsonl" --out $R/pick.json || exit 1
  P=$(python3 -c "import json; print(json.load(open('$R/pick.json'))['pick'])")
  echo "PICKED EPOCH $P for $TAG"
  for e in $(seq 1 $EPOCHS); do [ $e = $P ] || rm -rf $R/merged_e$e; done

  # 2. picked epoch: gate (own documents + swapped), PubMedQA real-retrieval test rows, v4 test subset
  gen $R/merged_e$P $TAG $W/inputs/gate/train.jsonl $G/gate_$TAG.jsonl
  gen $R/merged_e$P $TAG $PQA $G/pubmedqa_retrieval_$TAG.jsonl
  gen $R/merged_e$P $TAG $V4/inputs/v4_test_prompts.jsonl $G/v4test_subset1k_$TAG.jsonl --subset $E/inputs/subset1k_idx.json

  python3 - $G/*.jsonl <<'PY' || fail=1
import json, sys
for p in sys.argv[1:]:
    r = [json.loads(l) for l in open(p)]
    empty = sum(not x["response"].strip() for x in r)
    trunc = sum(x.get("finish_reason") == "length" for x in r)
    print(p, "rows", len(r), "empty", empty, "truncated", trunc)
    assert empty <= 0.01 * len(r), p
print("GATE OK")
PY
  [ $fail = 0 ] && rm -rf $R/merged_e$P
done
exit $fail
