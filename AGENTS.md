# AGENTS.md

Orientation for AI coding agents (and humans) arriving at this repo.

## What this is
The pipeline behind PubMed RAFT v4: RAFT training data from PubMedQA and BioASQ, LoRA training of
Qwen3-4B-Instruct-2507, and the evaluation that decided what the model can and cannot claim. README.md
has the results, the pipeline order and the history.

## Conventions
- Answers cite documents as `[D1]`, `[D2]` and quote evidence between `##begin_quote##` and
  `##end_quote##`. Targets (`raft_targets.py`), scoring (`eval11k/metrics.py`) and the model all depend
  on these markers. Parse citations outside quotes only: a quote can contain "[D6]" (deuterium).
- Document labels are assigned after the shuffle and document counts are independent of oracle
  presence (`raft_layout.py`). Any change to data building must keep `audit_surface_features.py`
  at chance (AUC ~0.5).
- `eval11k/analyze.py` is frozen with PREREGISTRATION.md; score new arms with `score_arms.py`.

## Gotchas
- A near-perfect score on a fixed-label test set is a warning sign: v3 scored 99.8 and fell to 20.0
  when only the labels moved. Run `perturb_ids.py` conditions on every new model.
- PubMedQA questions are rewritten titles of their source paper: never show titles in an evaluation
  layout.
- vLLM hangs after a prompt longer than max_model_len; count prompt tokens before generating.
