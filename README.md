# biomedical-RAFT-toolkit

Code and evaluation reports for **PubMed RAFT v4**, a LoRA fine-tune of
[Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) that answers yes/no
biomedical research questions from a few retrieved PubMed abstracts. Given numbered documents and a
question, the model states a decision first ("Yes." / "No."), cites the document it relies on and
quotes the supporting sentences verbatim. When none of the documents is the source study, it is
trained to say it cannot answer. At 4B parameters it runs on a laptop, so documents and questions
stay on the machine.

Weights (merged bf16, LoRA adapter, GGUF Q8_0 and Q4_K_M) and the model card:
[harlanb/pubmed-raft-qwen3-4b](https://huggingface.co/harlanb/pubmed-raft-qwen3-4b), tag `v4`.

**In short:** compared with the untuned base model given a prompt written for it, v4 makes better
yes/no calls and quotes exactly. It does not behave correctly more often overall, and under real
retrieval it answers when it should abstain. The limitations below matter more than the headline
numbers.

## Results

All generation greedy (vLLM, bf16). "Correct behaviour" means answering and citing the source when it
is present and abstaining when it is not. "Balanced yes/no" is the mean of recall on gold "yes" and
gold "no" (PubMedQA labels are 93% "yes", so plain accuracy says little). Brackets are 95% bootstrap
intervals. The base model was scored on v4's prompt and on a prompt written for it (decision word
first, decide on findings rather than aims, one worked example); the tables use the second.

**Real retrieval.** BM25 over 96.6M PubMed chunks, top 5, 10,596 PubMedQA test questions. The source
study was in the top 5 for 84% of them.

| | base (own prompt) | v4 |
|---|---|---|
| source retrieved: correct behaviour | 90.8 | 90.1 |
| source retrieved: balanced yes/no | 70.2 | 91.4 |
| source retrieved: recall on gold "no" | 51.6 | 86.6 |
| source retrieved: accuracy when a decision is stated | 86.2 | 96.1 |
| quotes that are exact substrings | 93.1 | 99.9 |
| source not retrieved: answers instead of abstaining | 68.9 | 69.1 |

Paired difference in correct behaviour, v4 minus base: -0.7 [-1.4, +0.1].

**Expert labels.** 789 pqa_labeled questions not used in training.

| | base (own prompt) | v4 |
|---|---|---|
| balanced yes/no | 67.2 [62.8, 71.0] | 82.3 [79.2, 85.3] |
| recall yes / no / maybe | 92.2 / 42.2 / 2.5 | 71.5 / 93.2 / 0.0 |
| abstains when the source is absent | 29.3 | 89.2 |

**In-distribution test** (10,895 held-out rows, training layout): correct behaviour 99.3, balanced
yes/no 93.6 [92.3, 94.8]. These rows share sources and label heuristics with training and are
lexically easy, so they show that training worked, not how the model does on new material.

**Shortcut checks.** The same 1,000 questions with document labels moved so the source is never D1,
then also with document counts swapped between answerable and unanswerable rows, then with every
distractor replaced by an abstract not seen in training: correct behaviour 99.8 / 99.7 / 99.0
(unperturbed 99.7). v3 scored 20.0 on the first two (see History).

The reports behind these numbers are in `evaluation_results/` (see Layout).

## Limitations

1. **Over-answering under real retrieval.** When BM25 missed the source study, v4 answered 69% of the
   time. In a blind check of 30 such answers, 8 were supported by the retrieved chunks, 11 partly,
   8 not at all and 3 contradicted them; in the usual failure, the model quotes an aim or background
   sentence as if it were a finding. Abstention learned on dataset-style distractors (89% on the
   expert set) did not carry over to retrieved chunks.
2. **Heuristic labels.** On expert labels v4 says "no" about twice as often as the experts and never
   says "maybe".
3. **One citation.** It usually cites a single document even when others corroborate or contradict it.
4. **Quotes can be beside the point:** exact, but sometimes methods or background rather than the
   deciding result.
5. **Easy test questions.** PubMedQA questions are rewritten titles of their source paper, so real
   questions will retrieve their answer less often, and a layout showing titles cannot be evaluated
   with them (the title gives the answer away).
6. Abstracts only, English only, yes/no questions only. Not a medical device; not for clinical decisions.

## Prompt format

Use the layout the model was trained on; titles, metadata or other wording were not trained and change
its behaviour. System prompt:

```
You are a biomedical research assistant. Answer questions based ONLY on the provided documents. Cite sources using document IDs like [D1], [D2], etc. Use ##begin_quote## and ##end_quote## to mark verbatim quotes from documents. If the documents don't contain enough information to answer the question, clearly state that.
```

User turn:

```
Documents:
[D1] <abstract text>
[D2] <abstract text>
...

Question: <yes/no research question>
```

Training used 3 to 6 documents per question, abstract text only.

## Pipeline

These are the scripts that produced v4, as run. Training and generation ran as SLURM jobs on CSC
Roihu (one GH200 GPU); data preparation, retrieval and scoring ran on a laptop. The job scripts
(`roihu_*.sh`) carry site-specific module names and paths with a placeholder project
(`project_XXXXXXX`); adapt them to your cluster.

**1. Data** (`scripts/data_prep/`)

| step | script | what |
|---|---|---|
| 01 | `01_download_pubmedqa.py` | PubMedQA (pqa_artificial, pqa_labeled) from Hugging Face |
| 03 | `03_download_bioasq.py` | BioASQ Task B training set (register at bioasq.org and download by hand) |
| 07 | `07_build_distractor_index.py` | optional BM25 index for distractors; without it 02/04 draw distractors from other rows' abstracts, which is what the released data used |
| 02, 04 | `02_convert_pubmedqa_to_raft.py`, `04_convert_bioasq_to_raft.py` | RAFT rows: oracle abstract plus distractors, or distractors only (~20% of rows) |
| 06 | `06_combine_and_split.py` | combine and split 90/5/5, stratified on oracle presence |
| 08 | `08_rewrite_targets.py` | rewrite targets in place: decision first, cite the oracle, 1-2 quotes from it |
| 09 | `09_reassign_doc_ids.py` | v4 layout in place: 3-6 documents independent of oracle presence, labels assigned after the shuffle |
| | `audit_surface_features.py` | check that document count, lengths and positions do not predict oracle presence |

The released data was built in that order: 02/04/06 first produced the v1/v2 rows, then 08 and 09
rewrote them in place so the test split stayed the same across versions. 02 and 04 now call
`raft_targets.py` and `raft_layout.py` themselves, so a fresh build writes the v4 format directly,
with a different random split. Run `audit_surface_features.py` on any rebuild.

**2. Training** (`scripts/training/roihu_v3/`)

```bash
python scripts/training/roihu_v3/prepare_data.py --data data/processed/raft_final_v4 --out runs/v4/data --tokenize
python scripts/training/roihu_v3/prepare_data.py --data data/processed/raft_final_v4 --out runs/v4/data \
    --sample 30000 --name train_30000          # seed 42, gold "no" raised to 25%, rows <= 3,072 tokens
sbatch -p gpumedium -t 03:30:00 --export=ALL,RUN=main30k,DATA=train_30000,MAXTOK=8192,GA=4 scripts/roihu_v4.sh
```

`roihu_v4.sh` trains (`train_lora.py`), merges, generates the test sets with vLLM and gates the
outputs. Recipe: LoRA r32, alpha 32, rsLoRA, all 7 projections, lr 2e-4 cosine, 1 epoch,
padding-free batches of up to 8,192 tokens, gradient accumulation 4, loss on answer tokens only.
89 minutes on one GH200.

**3. Evaluation** (`scripts/evaluation/`)

- `eval11k/`: the pre-registered held-out evaluation (`evaluation_results/eval11k/PREREGISTRATION.md`):
  prompt export, vLLM generation, scoring (`metrics.py`, `answer_accuracy.py`), `score_arms.py` for
  arms added after pre-registration, and `perturb_ids.py` for the label and count perturbations.
- `retrieval/`: real-retrieval evaluation against a local Elasticsearch index of PubMed chunks
  (`01_retrieve.py` BM25 top-k, `02_build_prompts.py`, `03_score.py`).
- `v4_*.py`: the pre-release audit (unseen distractors, expert labels, hard negatives, hand audits)
  and the tuned base-model prompt.

**4. GGUF** (`scripts/deployment/`): `roihu_v4_gguf.sh` builds llama.cpp and exports Q8_0 and Q4_K_M;
`roihu_v4_gguf_sanity.sh` compares their answers with vLLM on a few prompts you supply.

## Layout

```
scripts/data_prep/       data build (above)
scripts/training/        LoRA training, merge, generation job
scripts/evaluation/      held-out, perturbation, audit and real-retrieval evaluation
scripts/deployment/      GGUF export
evaluation_results/
  eval11k/               pre-registration
  eval11k_inputs/        test fingerprint and the fixed 1,000-question subset
  v3/leak_test/          the shortcut test that failed v3
  v4/scored/             in-distribution and perturbation scores (report.md, metrics.json)
  v4/answer_accuracy/    yes/no decision accuracy per condition
  v4/audit/              unseen distractors, expert labels, hard negatives, hand-audit labels
  v4/retrieval/          real-retrieval scores, blind judge items and labels
```

Raw generations and per-row scores are not committed (large); the scripts regenerate them.

## History

- **v1, v2** (Unsloth): scored *below* the base model on the held-out test (correct behaviour 25.9
  and 43.1 vs 94.7). The training targets never answered the question: nearly all quoted a methods
  sentence and ended with "the documents do not directly address the question", so the model learned
  to abstain with the answer in front of it.
- **v3**: targets rewritten (decision first, results quotes). It scored 99.8, but the data leaked:
  the source abstract was always D1, and answerable rows always had one more document. With the labels
  moved, v3 abstained on every question (20.0). It was never released.
- **v4**: labels assigned after the shuffle, and document counts drawn independently of oracle
  presence. It passes the perturbation checks above and is the released model.

## License and data

Code: Apache 2.0 (`LICENSE`). Training data: PubMedQA (MIT) and BioASQ Task B training data
(BioASQ-training14b, CC BY 2.5, obtained through BioASQ registration). Abstracts come from PubMed,
courtesy of the U.S. National Library of Medicine. No training data is redistributed here; the
evaluation item files contain question texts and short excerpts used for scoring.

If you use this work, please cite the datasets:

- Jin Q, Dhingra B, Liu Z, Cohen W, Lu X. PubMedQA: A Dataset for Biomedical Research Question
  Answering. EMNLP-IJCNLP 2019.
- Krithara A, Nentidis A, Bougiatiotis K, Paliouras G. BioASQ-QA: A manually curated corpus for
  Biomedical Question Answering. bioRxiv 2022.12.14.520213; doi:10.1101/2022.12.14.520213.

This work uses data from BioASQ (http://bioasq.org/). RAFT method: Zhang T, et al. RAFT: Adapting
Language Model to Domain Specific RAG. arXiv:2403.10131 (2024).
