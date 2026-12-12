#!/bin/bash
#SBATCH --account=project_XXXXXXX
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=00:45:00
#SBATCH --job-name=raft_v5_judge
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# v5 answerability judge (02_judge_inputs.py -> judge.py). MODE=val: the 100 blind items, thinking off
# and on, to score against the independent labels. MODE=full: all train candidates, THINK=0|1.
# Submit ON roihu-gpu from /scratch/project_XXXXXXX/raft_v5:
#   sbatch --export=ALL,MODE=val scripts/roihu_v5_judge.sh
#   sbatch --time=02:00:00 --export=ALL,MODE=full,THINK=0 scripts/roihu_v5_judge.sh
export CSC_ENV_INIT_NON_INTERACTIVE=yes
source /etc/profile.d/zz-csc-env.sh
module load python-vllm/0.29.0
set -uo pipefail
W=/scratch/project_XXXXXXX/raft_v5
E=/scratch/project_XXXXXXX/raft_eval11k
JUDGE=${JUDGE:-Qwen/Qwen3-32B-FP8}
cd "$W" || exit 1
export HF_HOME=$E/hf TOKENIZERS_PARALLELISM=false
M=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('$JUDGE'))") || exit 1
export HF_HUB_OFFLINE=1
tag=$(basename "$JUDGE")
fail=0
run() {  # inputs out [--thinking]
  timeout --signal=KILL "${GEN_TIMEOUT:-30m}" python3 -u $W/scripts/judge.py --model "$M" --inputs "$1" --out "$2" "${@:3}" \
    || { echo "JUDGE FAILED $2"; fail=1; }
  pkill -9 -u "$USER" -f EngineCore 2>/dev/null; sleep 5
}
case ${MODE:-val} in
  val)  run $W/inputs/val100.jsonl $W/out/val/${tag}_nothink.jsonl
        run $W/inputs/val100.jsonl $W/out/val/${tag}_think.jsonl --thinking ;;
  test) run $W/inputs/test_asis.jsonl $W/out/test/${tag}_v2_nothink.jsonl ;;   # v4 retrieval test rows as retrieved
  val2) run $W/inputs/val100_v2.jsonl $W/out/val/${tag}_v2_nothink.jsonl ;;   # prompt v2 ("related" class)
  file) run "$W/$IN" "$W/$OUT" ;;   # any judge-input file: --export=ALL,MODE=file,IN=inputs/x.jsonl,OUT=out/x/judge.jsonl
  multi) for p in ${PAIRS//+/ }; do run "$W/${p%%:*}" "$W/${p##*:}"; done ;;   # PAIRS=in1:out1+in2:out2 (paths under $W)
  full) if [ "${THINK:-0}" = 1 ]; then run $W/inputs/train20k.jsonl $W/out/full/${tag}_think.jsonl --thinking
        else run $W/inputs/train20k.jsonl $W/out/full/${tag}_v2_nothink.jsonl; fi ;;   # inputs built with prompt v2
esac
wc -l $W/out/*/*.jsonl
exit $fail
