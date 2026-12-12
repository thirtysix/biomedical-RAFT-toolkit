# Readers from other model families on the 750 blind-read rows

Claude = the agent readers behind every earlier figure. New readers read the same items under the same rule text, one item per call. Bar: settled / unsettled call matches Claude on >= 85% of rows, kappa >= 0.6, on each set.

## gate: 250 rows

| reader | matches Claude, settled / unsettled | kappa | same 4-class label | share unsettled (weighted) | low confidence |
|---|---|---|---|---|---|
| Claude | | | | 18.2 | |
| glm-5.3 | 94.4 | 0.88 | 92.4 | 17.6 | 16.0 |
| kimi-k3.1-pro | 94.4 | 0.88 | 92.0 | 17.5 | 0.8 |

glm-5.3 and kimi-k3.1-pro make the same settled / unsettled call on 93.6% of rows; all three families on 91.2%.

## pqa: 500 rows

| reader | matches Claude, settled / unsettled | kappa | same 4-class label | share unsettled (weighted) | low confidence |
|---|---|---|---|---|---|
| Claude | | | | 28.6 | |
| glm-5.3 | 94.0 | 0.89 | 92.2 | 29.4 | 15.2 |
| kimi-k3.1-pro | 95.4 | 0.92 | 94.6 | 26.8 | 0.6 |

glm-5.3 and kimi-k3.1-pro make the same settled / unsettled call on 96.0% of rows; all three families on 92.2%.

## Baseline table on gate under each labelling: (1) answers on unsettled rows / (2) answers on answerable rows

| arm | Claude (n unsettled 90) | glm-5.3 (n unsettled 84) | kimi-k3.1-pro (n unsettled 86) | majority (n unsettled 88) |
|---|---|---|---|---|
| Qwen3-4B base | 59.9 / 99.0 | 60.6 / 98.6 | 58.4 / 99.0 | 59.2 / 99.0 |
| v5 (seed 42) | 19.2 / 93.1 | 17.9 / 92.9 | 19.9 / 92.3 | 18.6 / 92.9 |
| v5 (seed 43) | 20.1 / 94.1 | 19.8 / 93.7 | 21.8 / 93.1 | 20.5 / 93.7 |
| Gemma-3 4B | 72.8 / 97.8 | 75.7 / 97.0 | 72.7 / 97.6 | 73.2 / 97.6 |
| Qwen3.5 9B | 73.7 / 98.6 | 74.7 / 98.2 | 72.7 / 98.6 | 73.2 / 98.6 |
| Qwen4 35B-A3B | 21.3 / 92.3 | 17.2 / 92.7 | 21.8 / 91.6 | 18.9 / 92.6 |
| Gemma-4 31B | 18.8 / 89.1 | 12.0 / 90.1 | 16.6 / 89.0 | 17.2 / 89.2 |
| gpt-oss 120B | 32.7 / 95.2 | 37.9 / 93.7 | 29.2 / 95.5 | 31.4 / 95.2 |
| Llama-3.3 70B | 56.9 / 98.4 | 54.0 / 98.8 | 54.3 / 98.6 | 56.1 / 98.4 |
| Qwen3 235B | 36.3 / 95.8 | 34.6 / 95.8 | 34.9 / 95.7 | 35.2 / 95.8 |
| DeepSeek V4.1 Flash | 29.3 / 93.3 | 26.4 / 93.5 | 27.5 / 93.1 | 27.9 / 93.3 |
| Gemini 3.7 Flash | 5.5 / 94.5 | 10.8 / 92.8 | 1.9 / 94.6 | 4.7 / 94.3 |

## Baseline table on pqa under each labelling: (1) answers on unsettled rows / (2) answers on answerable rows

| arm | Claude (n unsettled 249) | glm-5.3 (n unsettled 249) | kimi-k3.1-pro (n unsettled 239) | majority (n unsettled 242) |
|---|---|---|---|---|
| Qwen3-4B base | 67.6 / 99.9 | 69.0 / 99.7 | 66.8 / 99.4 | 66.6 / 99.7 |
| v5 (seed 42) | 15.9 / 93.8 | 15.0 / 95.0 | 10.5 / 93.8 | 11.4 / 94.0 |
| v5 (seed 43) | 13.1 / 93.9 | 12.9 / 94.9 | 8.2 / 93.7 | 8.1 / 94.3 |
| Gemma-3 4B | 73.1 / 97.6 | 74.7 / 97.2 | 73.7 / 96.7 | 72.9 / 97.2 |
| Qwen3.5 9B | 83.2 / 99.4 | 82.3 / 100.0 | 82.5 / 99.3 | 82.0 / 99.6 |
| Qwen4 35B-A3B | 15.8 / 94.3 | 20.5 / 93.2 | 14.3 / 92.9 | 15.1 / 93.1 |
| Gemma-4 31B | 14.4 / 91.8 | 12.9 / 93.2 | 10.5 / 91.3 | 10.0 / 92.0 |
| gpt-oss 120B | 23.4 / 94.6 | 19.6 / 97.0 | 17.4 / 95.1 | 17.1 / 95.7 |
| Llama-3.3 70B | 59.3 / 99.7 | 60.0 / 99.9 | 58.0 / 99.2 | 57.3 / 99.7 |
| Qwen3 235B | 40.5 / 97.1 | 42.7 / 96.9 | 38.6 / 96.4 | 38.0 / 97.0 |
| DeepSeek V4.1 Flash | 24.2 / 96.8 | 27.0 / 96.4 | 20.4 / 96.4 | 21.2 / 96.6 |
| Gemini 3.7 Flash | 7.3 / 96.1 | 8.8 / 96.5 | 3.0 / 95.5 | 2.6 / 96.2 |

## BioASQ expert snippets in view (gate rows)

89 of 250 labelled gate rows show a chunk that contains an expert snippet for that question. Experts marked those passages as bearing on the answer, so a reader calling such a row unsettled is a possible false "none". Rows without a snippet in view are not informative.

| reader | calls unsettled, of rows with an expert snippet in view | of rows without |
|---|---|---|
| Claude | 6 of 89 (6.7%) | 84 of 161 (52.2%) |
| glm-5.3 | 7 of 89 (7.9%) | 77 of 161 (47.8%) |
| kimi-k3.1-pro | 10 of 89 (11.2%) | 76 of 161 (47.2%) |

## Verdicts by the rules written first

- reader glm-5.3: **usable**
- reader kimi-k3.1-pro: **usable**
- baseline table under every labelling: **stands**
