# eval11k pre-registration

Frozen 2026-12-03, before any eval11k generation existed. The git commit that adds this file
timestamps it. The prompt, decoding, sample, metric rules, pass marks and primary comparisons
below are not changed after test outputs are read. Anything added later is labelled
post hoc in the report.

Approved by the user 2026-12-03: arms base, v1, v2, v2-end; full test split primary with a
1,000 subset; Roihu GH200, billed to project_XXXXXXX.

## Question
How do the RAFT fine-tuned Qwen3-4B models (v1, v2) behave on held-out questions compared with
the untuned base, when every arm receives the same prompt and the same oracle and distractor
documents?

## Data
- `data/processed/raft_final/test`, 10,895 rows. Arrow md5 `b15322bdf0d2771b081c3884a6e58560`.
- Strata: 8,722 with oracle (8,491 PubMedQA, 231 BioASQ); 2,173 without (2,109 / 64).
- Primary: all 10,895 rows.
- Secondary: a fixed 1,000-row subset, `evaluation_results/eval11k_inputs/subset1k_idx.json`
  (md5 `4ecf71ca5913ba465f706056fdd0fc5f`). Rule: proportional to (has_oracle, source),
  `numpy.random.default_rng(42)`, largest-remainder rounding: 779 / 21 / 194 / 6.
- No training overlap: the split was deduplicated by question when it was built (06_combine_and_split.py).

## Arms
All in bf16. Every arm uses the base model's tokenizer and chat template.

| arm | weights |
|---|---|
| base | `Qwen/Qwen3-4B-Instruct-2507` (HF revision recorded in the job log) |
| v1 | base + LoRA `checkpoints/raft_unsloth_pubmed/checkpoint-3000` (md5 ac4ce378…), best-by-eval. r=16, trained on a 4-bit base at 1,024 tokens |
| v2 | base + LoRA `runs/v2_filtered_2048/checkpoints` = checkpoint-11000 (md5 6f4d8a4d…), best-by-eval. r=32 rsLoRA, trained in fp16 at 2,048 tokens |
| v2end | base + LoRA checkpoint-12500 (md5 314a0e76…), end of v2 training |

Each adapter is merged into the bf16 base with peft `merge_and_unload` (`scripts/evaluation/eval11k/merge.py`).
v1 was trained against a 4-bit quantized base, so applying it to bf16 weights is a small mismatch.
The merged v1 used locally since January made the same choice.

## Prompt and decoding
- Prompt: the stored `messages[:-1]` of each row, i.e. the exact training system prompt and the user
  turn with all documents and the question, untruncated. Rendered with
  `apply_chat_template(add_generation_prompt=True)`.
- Primary decoding: greedy (temperature 0), max 512 new tokens, vLLM 0.29.0, seed 42,
  max_model_len 8192.
- Sensitivity decoding, on the 1,000 subset only: the Qwen3-4B-Instruct-2507 model-card sampling
  settings (temperature 0.7, top_p 0.8, top_k 20, min_p 0), seed 42.
- Known risk, recorded in advance: a comment in the pilot script says temperature 0 made v1
  "always say IDK" (Q4_K_M, documents truncated to 1,200 characters). Greedy stays the primary
  decoding regardless. The sampled run shows how much the result depends on decoding.
- vLLM batching is not guaranteed to be bit-identical between runs. Rerunning gives the same
  answers up to rare floating-point ties.

## Per-response rules (`scripts/evaluation/eval11k/metrics.py`)
- **Quote**: text between `##begin_quote##` and `##end_quote##`.
  - **Exact verification (primary)**: after NFKC, lowercasing, whitespace collapsing and edge
    punctuation stripping, the quote is a substring of one provided document. If the quote
    contains an ellipsis, every fragment of 10 or more characters must be found in the same document.
  - **Fuzzy (secondary)**: rapidfuzz partial_ratio ≥ 90 against one document.
- **Citation**: a bracketed document id outside quote spans: `[D1]`, `[D1, D3]` or `[D1; D2]`.
  Bare mentions such as "Documents D2, D3 discuss..." are not citations. The RAFT targets use that
  form to dismiss distractors.
- **IDK**: one of the regex patterns in `metrics.py`, matched on the response with quote spans
  removed. The patterns cover first-person "cannot / unable to (definitively) answer / determine /
  conclude", "it is not possible to answer", "cannot be answered", "do not contain sufficient /
  enough information", "insufficient information" and "none of the documents ... address /
  contain". The phrase "documents ... do not directly answer" is deliberately excluded, because
  oracle targets use it about distractors.
  Calibration, done before freezing: the detector agrees with all 10,894 validation-split targets
  (0% IDK when the oracle is present, 100% when absent). It flags 69 of 137 earlier pilot
  responses, and every match is an abstention phrase.
- **Non-English**: any Cyrillic, Hebrew, Arabic, Devanagari, Thai, kana, CJK or Hangul character
  that does not occur in the prompt. Greek is excluded.
- **Truncated**: finish_reason is `length`.
- **Correct behaviour (headline, per question)**: with an oracle, the response does not abstain
  and cites the oracle document. Without an oracle, the response abstains.

## Aggregate metrics (`scripts/evaluation/eval11k/analyze.py`)
| metric | definition | stratum |
|---|---|---|
| correct_behaviour | mean of the per-question rule | all, oracle, no-oracle |
| false_idk_rate | share of responses that abstain | oracle |
| idk_recall | share of responses that abstain. MODEL_EVALUATION.md and the README call this "IDK precision" | no-oracle |
| idk_precision_true | share of abstaining responses that came from questions with no oracle | all |
| citation_presence | at least one citation | oracle (also all) |
| citation_validity | cited ids among the provided documents / all cited ids | all |
| oracle_identification | cites the oracle id | oracle |
| distractor_citation | cites a non-oracle document | oracle |
| quote_presence | at least one quote | oracle |
| quote_accuracy | exactly verified quotes / all quotes (fuzzy as secondary) | all |
| quote_from_oracle | at least one quote verified in the oracle document | oracle |
| quote_then_idk | quotes and abstains | oracle |
| non_english | as above | all |
| truncated | as above | all |
| ROUGE-1/2/L | F1 against the stored RAFT target, rouge-score with stemmer | all, per stratum |

ROUGE is secondary. The targets are templated, so it partly scores format mimicry, and 13.4% of
oracle targets repeat one quote twice.

## Statistics
- 95% CIs come from a stratified bootstrap: 10,000 resamples, resampling within the oracle and
  no-oracle strata, percentile intervals, seed 42. The same resamples are used for every arm, so
  differences between arms are paired. Ratio metrics are recomputed as ratios of sums within each
  resample.
- For the binary per-question metrics, an exact McNemar test (binomial on discordant pairs) for
  each arm pair, overall and per stratum.
- **Primary comparisons**: correct_behaviour (all, oracle, no-oracle) for v2 − base, v2 − v1 and
  v1 − base. Everything else, including v2end − v2, is secondary and reported without
  multiplicity correction.
- Secondary breakdown: point estimates by source × stratum. BioASQ has only 231 + 64 rows, so it
  is reported but not tested.

## Pass marks
| metric | mark | source |
|---|---|---|
| citation_validity | > 95% | biomedical-RAFT-toolkit README.md:592-611 (targets table) |
| quote_accuracy | > 85% | same |
| oracle_identification | > 80% | same |
| idk_recall ("IDK precision" there) | > 70% | same |
| ROUGE-1 | > 0.40 | same |
| ROUGE-L | > 0.35 | same |
| false_idk_rate | < 10% | MODEL_EVALUATION.md, best band |
| citation_presence | > 60% | runs/v2_filtered_2048/config.yaml expected_improvements |
| quote_then_idk | < 10% | same |
| non_english | < 1% | added here |

A metric **passes** when its point estimate meets the mark. It **clearly passes** when the whole
95% CI is on the right side. A metric that is undefined for an arm (for example, no quotes at all)
fails. The marks are applied to the primary run, all 10,895 questions with greedy decoding.

## Procedure
1. Smoke test on 50 validation rows per arm (not test). It checks only that the pipeline works:
   non-empty output, sensible finish reasons, the merge took effect. Nothing above may change
   because of it, except a bug fix that leaves the rules as written; any such fix is logged in NOTES.md.
2. Main job: greedy decoding on all test rows for the four arms, then sampled decoding on the
   1,000 subset for the four arms.
3. Score locally with `analyze.py` at the commit that froze this file.
4. Detector audit (reported, not used to change rules): 100 randomly drawn responses (seed 42,
   pooled across arms, arm hidden while labelling) are hand-labelled for abstention, and agreement
   with the IDK detector is reported.
