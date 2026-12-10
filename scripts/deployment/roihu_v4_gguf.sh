#!/bin/bash
#SBATCH --account=project_XXXXXXX
#SBATCH --partition=small
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --job-name=raft_v4_gguf
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# v4 merged model -> GGUF bf16 -> Q8_0 + Q4_K_M, then a greedy sanity check of Q4_K_M against v4's vLLM outputs on
# 4 test prompts (inputs/gguf_sanity.json). CPU job: submit ON roihu-cpu from /scratch/project_XXXXXXX/raft_v4
# after cloning llama.cpp there on the login node (compute nodes have no internet):
#   sbatch scripts/roihu_v4_gguf.sh
set -euo pipefail
W=/scratch/project_XXXXXXX/raft_v4
L=$W/llama.cpp
M=$W/out/main30k/merged
O=$W/out/gguf
N=pubmed-raft-qwen3-4b-v4
mkdir -p $O
cd $L
# GGML_NATIVE=OFF: system binutils cannot assemble -march=native (AVX-VNNI) on Zen 5
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF >/dev/null
cmake --build build -j 8 --target llama-quantize llama-completion 2>&1 | tail -2

export CSC_ENV_INIT_NON_INTERACTIVE=yes
set +u   # the CSC profile script reads unset variables (PS1)
source /etc/profile.d/zz-csc-env.sh
module load python-pytorch/2.13
set -u
python convert_hf_to_gguf.py $M --outtype bf16 --outfile $O/$N-bf16.gguf 2>&1 | tail -3
for q in Q8_0 Q4_K_M; do
  build/bin/llama-quantize $O/$N-bf16.gguf $O/$N-$q.gguf $q 8 2>&1 | tail -2
done
ls -la $O

# sanity: render prompts with the model's own chat template, greedy, compare with vLLM bf16 outputs
S=$O/sanity; mkdir -p $S
python - "$M" "$W/inputs/gguf_sanity.json" "$S" <<'E'
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
for k, r in enumerate(json.load(open(sys.argv[2]))):
    open(f"{sys.argv[3]}/p{k}.txt", "w").write(tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True))
    open(f"{sys.argv[3]}/ref{k}.txt", "w").write(r["v4_vllm"])
E
for f in $S/p*.txt; do
  k=$(basename $f .txt); k=${k#p}
  build/bin/llama-completion -m $O/$N-Q4_K_M.gguf -f $f -n 300 --temp 0 -t 8 -c 8192 -no-cnv --no-display-prompt \
    --no-warmup 2> $S/err$k.txt > $S/out$k.txt || echo "completion failed $k"
done
python - "$S" <<'E'
import sys, glob, os, difflib
S = sys.argv[1]
for ref in sorted(glob.glob(f"{S}/ref*.txt")):
    k = ref[len(S) + 4:-4]
    a = open(ref).read().strip(); b = open(f"{S}/out{k}.txt").read().replace("<|im_end|>", "").strip()
    r = difflib.SequenceMatcher(None, a, b).ratio()
    print(f"--- {k}: similarity {r:.3f}, same first line: {a.splitlines()[0] == (b.splitlines() or [''])[0]}")
    print("vLLM:", a[:160].replace("\n", " | ")); print("Q4  :", b[:160].replace("\n", " | "))
E
rm -f $O/$N-bf16.gguf
echo DONE
