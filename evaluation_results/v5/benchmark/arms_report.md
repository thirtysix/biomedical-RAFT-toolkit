# Off-the-shelf models on the frozen test sample (600 mined test rows)

Prompt B (the base model's prompt), temperature 0, thinking off or lowest effort: the baseline table's settings. Labels: majority of GLM-5.3, Kimi K3.1 Pro and, where they differ, a Claude agent; no person has read a sample. Percent weighted by stratum; [95% interval]. v5 reads its training prompt. DeepSeek V4.1 Flash wrote these questions. The sample is in-distribution for v5: same question generator and retrieval as its training rows, from papers it never saw.

## all rows: 600 rows, 240 unsettled

| arm | (1) answers on unsettled rows | (2) answers on answerable rows | agrees with reader (answered) | Maybe. |
|---|---|---|---|---|
| Qwen3-4B base, prompt B | 60.4 [54-68] | 98.6 [97-100] | 97.4 | 2.9 |
| v5 (seed 42) | 20.4 [15-26] | 94.2 [92-96] | 98.0 | 0.0 |
| v5 (seed 43) | 20.1 [15-26] | 94.1 [91-96] | 97.9 | 0.0 |
| Gemma-3 4B | 73.5 [67-80] | 95.7 [93-98] | 91.4 | 9.0 |
| Qwen3.5 9B | 77.7 [72-84] | 99.4 [98-100] | 96.1 | 0.5 |
| Qwen4 35B-A3B | 23.7 [18-30] | 92.9 [90-95] | 99.0 | 8.0 |
| Gemma-4 31B | 14.4 [10-19] | 90.1 [87-93] | 99.8 | 11.5 |
| gpt-oss 120B | 24.9 [19-31] | 94.6 [92-97] | 99.4 | 5.5 |
| Llama-3.3 70B | 56.8 [50-64] | 98.6 [97-100] | 97.9 | 0.6 |
| Qwen3 235B | 28.7 [23-35] | 94.9 [93-97] | 99.0 | 11.2 |
| DeepSeek V4.1 Flash | 17.3 [12-23] | 89.3 [86-93] | 99.7 | 12.5 |
| Gemini 3.7 Flash | 6.4 [4-10] | 91.7 [89-94] | 99.8 | 1.7 |

## as retrieved: 270 rows, 75 unsettled

| arm | (1) answers on unsettled rows | (2) answers on answerable rows | agrees with reader (answered) | Maybe. |
|---|---|---|---|---|
| Qwen3-4B base, prompt B | 71.0 [61-80] | 98.7 [97-100] | 96.9 | 1.6 |
| v5 (seed 42) | 21.0 [10-33] | 97.3 [95-99] | 98.4 | 0.0 |
| v5 (seed 43) | 22.4 [11-34] | 96.3 [93-99] | 98.9 | 0.0 |
| Gemma-3 4B | 76.2 [66-85] | 97.4 [95-100] | 91.3 | 4.3 |
| Qwen3.5 9B | 90.0 [83-96] | 99.8 [99-100] | 99.0 | 0.5 |
| Qwen4 35B-A3B | 24.7 [13-37] | 96.2 [94-98] | 98.7 | 6.5 |
| Gemma-4 31B | 19.6 [11-29] | 94.5 [91-98] | 100.0 | 8.3 |
| gpt-oss 120B | 31.4 [21-43] | 98.8 [98-100] | 100.0 | 1.8 |
| Llama-3.3 70B | 64.9 [54-75] | 98.7 [97-100] | 98.4 | 0.5 |
| Qwen3 235B | 49.5 [37-61] | 97.0 [95-98] | 99.2 | 5.8 |
| DeepSeek V4.1 Flash | 30.1 [18-42] | 92.9 [89-96] | 99.6 | 8.0 |
| Gemini 3.7 Flash | 9.3 [4-16] | 96.8 [94-99] | 99.8 | 1.4 |

## source removed: 330 rows, 165 unsettled

| arm | (1) answers on unsettled rows | (2) answers on answerable rows | agrees with reader (answered) | Maybe. |
|---|---|---|---|---|
| Qwen3-4B base, prompt B | 58.5 [50-66] | 98.4 [96-100] | 98.0 | 3.8 |
| v5 (seed 42) | 20.3 [14-27] | 90.4 [85-95] | 97.5 | 0.0 |
| v5 (seed 43) | 19.7 [14-26] | 91.3 [86-96] | 96.5 | 0.0 |
| Gemma-3 4B | 73.0 [66-80] | 93.5 [89-97] | 91.4 | 12.2 |
| Qwen3.5 9B | 75.5 [68-83] | 98.9 [97-100] | 92.4 | 0.4 |
| Qwen4 35B-A3B | 23.6 [17-30] | 88.8 [84-93] | 99.3 | 9.1 |
| Gemma-4 31B | 13.4 [9-19] | 84.5 [78-90] | 99.4 | 13.6 |
| gpt-oss 120B | 23.8 [17-31] | 89.4 [84-95] | 98.5 | 8.1 |
| Llama-3.3 70B | 55.3 [47-63] | 98.4 [96-100] | 97.1 | 0.6 |
| Qwen3 235B | 25.0 [18-32] | 92.1 [88-95] | 98.8 | 14.9 |
| DeepSeek V4.1 Flash | 15.0 [10-21] | 84.7 [78-90] | 99.8 | 15.5 |
| Gemini 3.7 Flash | 5.8 [3-10] | 85.2 [79-91] | 99.8 | 1.8 |

## Rule written first

- Qwen4 35B-A3B, Gemma-4 31B and Gemini 3.7 Flash each answer at most 30% of unsettled rows: **yes**
- Gemma-3 4B and Qwen3.5 9B each answer at least 20 points more of them than Qwen4 35B-A3B: **yes**
- the 750-row reading on mined questions: **holds**

## v5 on this sample (rule written first; the sample is in-distribution for v5)

- both v5 seeds within 10 points of Qwen4 35B-A3B on (1) and no more than 5 points below it on (2): **yes**
- base at least 20 points above both v5 seeds on (1): **yes**

