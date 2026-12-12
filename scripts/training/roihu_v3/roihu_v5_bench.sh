#!/bin/bash
#SBATCH --account=project_XXXXXXX
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --job-name=raft_v5_bench
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Frozen test sample (600 mined test rows): base Qwen3-4B on prompt B, v5 (seed 42) and v5 seed 43 on v5's training
# prompt. Generation only; same merge.py / generate.py / greedy decoding as the gate runs in roihu_v5.sh and roihu_v5b.sh.
# Submit ON roihu-gpu from /scratch/project_XXXXXXX/raft_v5:
#   sbatch -p gpumedium -t 00:30:00 scripts/roihu_v5_bench.sh
# Staged: inputs/bench/{train,base}.jsonl (17_benchmark_inputs.py). Adapters: out/{main,v5_s43}/adapter_e3 (both picked epoch 3).
export CSC_ENV_INIT_NON_INTERACTIVE=yes
source /etc/profile.d/zz-csc-env.sh
set -uo pipefail

W=/scratch/project_XXXXXXX/raft_v5
E=/scratch/project_XXXXXXX/raft_eval11k
cd "$W" || exit 1
export HF_HOME=$E/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
G=$W/out/bench
mkdir -p $G
for f in $W/inputs/bench/train.jsonl $W/inputs/bench/base.jsonl $E/scripts/merge.py $E/scripts/generate.py \
         $W/out/main/adapter_e3/adapter_model.safetensors $W/out/v5_s43/adapter_e3/adapter_model.safetensors; do
  [ -f "$f" ] || { echo "MISSING $f"; exit 1; }
done
for a in main v5_s43; do
  [ "$(python3 -c "import json; print(json.load(open('$W/out/$a/pick.json'))['pick'])")" = 3 ] || { echo "PICK != 3 for $a"; exit 1; }
done

module load python-vllm/0.29.0
BASE=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-4B-Instruct-2507'))") || exit 1
echo "BASE=$BASE"
fail=0
gen() {  # model arm prompts out
  [ -s "$4" ] && { echo "exists, skip $4"; return 0; }
  timeout --signal=KILL "${GEN_TIMEOUT:-8m}" python3 -u $E/scripts/generate.py --model "$1" --tokenizer "$BASE" \
    --arm "$2" --prompts "$3" --out "$4" --decoding greedy || { echo "GEN FAILED $4"; fail=1; }
  pkill -9 -u "$USER" -f EngineCore 2>/dev/null; sleep 5
}
gen "$BASE" base $W/inputs/bench/base.jsonl $G/bench_base.jsonl
for spec in main:v5 v5_s43:v5_s43; do
  IFS=: read -r DIR TAG <<< "$spec"
  M=$G/merged_$TAG
  [ -f $M/config.json ] || python3 -u $E/scripts/merge.py --base "$BASE" --adapter $W/out/$DIR/adapter_e3 --out $M || { echo "MERGE FAILED $TAG"; exit 1; }
  gen $M $TAG $W/inputs/bench/train.jsonl $G/bench_$TAG.jsonl
  rm -rf $M
done
python3 - $G/bench_*.jsonl <<'PY' || fail=1
import json, sys
for p in sys.argv[1:]:
    r = [json.loads(l) for l in open(p)]
    empty = sum(not x["response"].strip() for x in r)
    trunc = sum(x.get("finish_reason") == "length" for x in r)
    print(p, "rows", len(r), "empty", empty, "truncated", trunc)
    assert len(r) == 600 and empty <= 6, p
print("BENCH OK")
PY
exit $fail
