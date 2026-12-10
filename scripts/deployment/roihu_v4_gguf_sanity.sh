#!/bin/bash
#SBATCH --account=project_XXXXXXX
#SBATCH --partition=small
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=raft_v4_gguf_sanity
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Re-run only the sanity step of roihu_v4_gguf.sh (prompts already rendered in out/gguf/sanity/).
set -eo pipefail
W=/scratch/project_XXXXXXX/raft_v4; L=$W/llama.cpp; O=$W/out/gguf; S=$O/sanity
cd $L
for q in Q4_K_M Q8_0; do
  for f in $S/p*.txt; do
    k=$(basename $f .txt); k=${k#p}
    build/bin/llama-completion -m $O/pubmed-raft-qwen3-4b-v4-$q.gguf -f $f -n 300 --temp 0 -t 8 -c 8192 -no-cnv \
      --no-display-prompt --no-warmup 2> $S/err_${q}_$k.txt > $S/out_${q}_$k.txt || { echo "completion failed $q $k"; tail -5 $S/err_${q}_$k.txt; }
  done
done
export CSC_ENV_INIT_NON_INTERACTIVE=yes; source /etc/profile.d/zz-csc-env.sh; module load python-pytorch/2.13
python - "$S" <<'P'
import sys, glob, difflib
S = sys.argv[1]
for q in ("Q4_K_M", "Q8_0"):
    for ref in sorted(glob.glob(f"{S}/ref*.txt")):
        k = ref[len(S) + 4:-4]
        a = open(ref).read().strip(); b = open(f"{S}/out_{q}_{k}.txt").read().replace("<|im_end|>", "").replace("[end of text]", "").strip()
        r = difflib.SequenceMatcher(None, a, b).ratio()
        print(f"--- {q} {k}: similarity {r:.3f}, same first line: {a.splitlines()[0] == (b.splitlines() or [''])[0]}")
        print("vLLM:", a[:200].replace("\n", " | ")); print("GGUF:", b[:200].replace("\n", " | "))
P
