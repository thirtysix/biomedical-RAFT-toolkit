# biomedical-RAFT-toolkit

Code and evaluation reports for **PubMed RAFT v5**, a LoRA fine-tune of
[Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) that answers yes/no biomedical
research questions from five retrieved PubMed abstract chunks, and says so when the chunks do not settle the
question. It states a decision first ("Yes." / "No."), cites the document it relies on and quotes the deciding
sentence verbatim. At 4B parameters it runs on a laptop, so documents and questions stay on the machine.

- Adapter and model card: [harlanb/pubmed-raft-qwen3-4b-v5](https://huggingface.co/harlanb/pubmed-raft-qwen3-4b-v5)
- Benchmark (1,100 rows, a rehydration script instead of abstract text, a scorer, results for twelve models):
  [harlanb/pubmed-rag-abstention-benchmark](https://huggingface.co/datasets/harlanb/pubmed-rag-abstention-benchmark)

**In short:** when the retrieved chunks do not settle the question, v5 answers about 8 to 20% of the time,
depending on the question set; its untuned base answers 60 to 68% (44 to 50% when its refusals worded "No. The documents do not
report ..." count as abstentions). Current untuned models of 31 to 35B
parameters do about as well as v5, and a closed model does better. v5 answers fewer questions overall, and some
of the ones it declines were answerable. The model card has the full evaluation and its limitations.

## v5 results

Percent of rows where the model states yes or no, first where the chunks do not settle the question (lower is
better), then where they do. Labels come from model readers of three families; no person has read a sample.

| | BioASQ expert questions (250) | PubMedQA, real retrieval (500) | generated questions, test split (600) |
|---|---|---|---|
| v5, two seeds | 19-20 / 93-94 | 8-16 / 94 | 20 / 94 |
| Qwen3-4B base (prompt written for it) | 60 / 99 | 66-68 / 100 | 60 / 99 |
| Qwen4 35B-A3B, untuned | 21 / 92 | 15-16 / 93-94 | 24 / 93 |

The range for v5 on PubMedQA spans two seeds and two labellings. The generated questions come from the same
writer and retriever as v5's training rows, so that set is in-distribution for v5. Reports:
`evaluation_results/v5/` and `evaluation_results/v5b/`.

## v5 pipeline

As run. GPU jobs ran on CSC Roihu (one GH200; `roihu_v5*.sh`, placeholder project `project_XXXXXXX`); the rest
on a laptop with a local Elasticsearch index of PubMed abstract chunks (BM25) and hosted models through
DeepInfra. Docstrings refer to design notes (`runs/v5/NOTES.md`) that are not published.

- `scripts/data_prep/v5/`: retrieval and judging of training candidates (01-04, `judge.py`, `judge_api.py`);
  sampling PubMed abstracts and writing questions from them (05-08; question writing used an unpublished tool,
  `bio-evals`, with DeepSeek V4.1 Flash); the question corpus (09); judge comparison (10); training rows with
  wording-matched yes/no and both retrieval views (11-12); surface-feature checks (13); tokenising (14); the v5b
  variant and its audits (15-19).
- `scripts/training/roihu_v3/`: `train_lora.py` and the v5 jobs (`roihu_v5.sh` train + generate,
  `roihu_v5b.sh`, `roihu_v5_conf*.sh` first-token probabilities, `roihu_v5_bench.sh` benchmark generation).
- `scripts/evaluation/v5/`: the BioASQ gate (01-02), PubMedQA real retrieval (03), the base-model confidence
  threshold and its transfer test (04-05), blind reading and the v5b verdict (06-09), the off-the-shelf table
  (10-12), readers from other model families (13-14), the frozen test sample (15-18), `select_epoch.py`.
- `scripts/release/` and `hf_release/benchmark/`: building the benchmark package, its reference table and the
  check of "No."-worded refusals; `rehydrate.py` and `score.py` are the scripts shipped with the dataset.

## Earlier version: v4 (weights not released)

v4 is the model the sections below describe. On 141 BioASQ expert questions its yes/no advantage did not carry
over (it over-called "no"), so it was not released; v5 replaced it.

### v4 results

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

### v4 limitations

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

## Prompt format (v4 and v5)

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

Training used 3 to 6 documents per question for v4, 3 to 5 for v5, abstract text only.

## v4 pipeline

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
scripts/deployment/      GGUF export (v4)
scripts/release/         benchmark package build
hf_release/benchmark/    rehydrate.py and score.py as shipped with the dataset
evaluation_results/
  eval11k/               pre-registration
  eval11k_inputs/        test fingerprint and the fixed 1,000-question subset
  v3/leak_test/          the shortcut test that failed v3
  v4/scored/             in-distribution and perturbation scores (report.md, metrics.json)
  v4/answer_accuracy/    yes/no decision accuracy per condition
  v4/audit/              unseen distractors, expert labels, hard negatives, hand-audit labels
  v4/retrieval/          real-retrieval scores, blind judge items and labels
  v5/                    BioASQ gate, off-the-shelf table, readers, frozen test sample (report.md files)
  v5b/verdict/           the v5b decision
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
  presence. It passes the perturbation checks above, but on BioASQ expert questions the tuned base model beat
  it on yes/no calls, so it was not released.
- **v5**: real BM25 retrieval for every row, targets agreed by two judge models, written questions plus BioASQ
  training questions, abstention rows where nothing settles the question. Released as an adapter.
- **v5b**: added borderline rows labelled by two more judges; no measurable improvement, not released.

## License and data

Code: Apache 2.0 (`LICENSE`). v5 training questions were written by DeepSeek V4.1 Flash from PubMed abstracts.
Training data: PubMedQA (MIT, v1-v4) and BioASQ Task B training data
(BioASQ-training14b, CC BY 2.5, obtained through BioASQ registration). Abstracts come from PubMed,
courtesy of the U.S. National Library of Medicine. No training data is redistributed here; the
evaluation item files contain question texts and short excerpts used for scoring.

If you use this work, please cite the datasets:

- Jin Q, Dhingra B, Liu Z, Cohen W, Lu X. PubMedQA: A Dataset for Biomedical Research Question
  Answering. EMNLP-IJCNLP 2019.
- Krithara A, Nentidis A, Bougiatiotis K, Paliouras G. BioASQ-QA: A manually curated corpus for
  Biomedical Question Answering. Scientific Data 10, 2023.
- Tsatsaronis G, et al. An overview of the BIOASQ large-scale biomedical semantic indexing and question
  answering competition. BMC Bioinformatics 16, 2015.

This work uses data from BioASQ (http://bioasq.org/). RAFT method: Zhang T, et al. RAFT: Adapting
Language Model to Domain Specific RAG. arXiv:2403.10131 (2024).
