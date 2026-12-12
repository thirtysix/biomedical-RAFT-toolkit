# Baseline table: do off-the-shelf models decline when the retrieved chunks do not settle the question?

Every new arm reads the rendered prompt B that base Qwen3-4B got (tuned for that model on PubMedQA; no per-model tuning). v5 reads its training prompt. Temperature 0; thinking off or lowest effort. Reader labels come from one model family (Claude agents); no person has read a sample. Differences under 5 points are inside v5's seed spread.

## BioASQ gate, 250 blind-read rows

250 rows, 90 with a reader label "unsettled" (weighted share of unsettled rows 18.2%). Percent, weighted; [95% interval].

| arm | answers on unsettled rows | minus v5 | answers on answerable rows | agrees with reader (answered) | balanced vs expert gold (answered) | unsettled, decision-first | Maybe. | quotes exact |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B base, prompt B | 59.9 [48-71] | +40.7 (+25..+55) | 99.0 [98-100] | 95.4 | 83.2 | 81.7 | 1.5 | 89.5 (n 114) |
| v5 (seed 42) | 19.2 [8-32] |  | 93.1 [90-96] | 97.7 | 89.3 | 19.2 | 0.0 | 100.0 (n 147) |
| v5 (seed 43) | 20.1 [8-32] | +0.9 (-9..+11) | 94.1 [91-97] | 98.5 | 92.1 | 20.1 | 0.0 | 100.0 (n 153) |
| Gemma-3 4B | 72.8 [63-83] | +53.6 (+41..+65) | 97.8 [96-99] | 94.4 | 81.1 | 84.7 | 4.1 | 87.9 (n 313) |
| Qwen3.5 9B | 73.7 [63-83] | +54.5 (+38..+70) | 98.6 [97-100] | 94.2 | 89.3 | 98.2 | 0.3 | 96.0 (n 25) |
| Qwen4 35B-A3B | 21.3 [10-33] | +2.1 (-11..+15) | 92.3 [88-96] | 98.1 | 90.2 | 21.3 | 8.4 | 96.3 (n 402) |
| Gemma-4 31B | 18.8 [9-30] | -0.4 (-14..+14) | 89.1 [84-94] | 98.7 | 93.2 | 22.2 | 10.8 | 99.5 (n 384) |
| gpt-oss 120B | 32.7 [19-45] | +13.5 (-0..+26) | 95.2 [92-98] | 98.5 | 86.3 | 33.6 | 2.0 | 74.4 (n 180) |
| Llama-3.3 70B | 56.9 [45-68] | +37.8 (+25..+50) | 98.4 [96-100] | 98.7 | 90.8 | 65.2 | 1.5 | 96.0 (n 276) |
| Qwen3 235B | 36.3 [23-48] | +17.2 (-0..+33) | 95.8 [93-98] | 99.2 | 92.8 | 36.3 | 7.5 | 93.1 (n 216) |
| DeepSeek V4.1 Flash | 29.3 [17-41] | +10.1 (-6..+26) | 93.3 [90-96] | 99.8 | 95.2 | 30.2 | 8.0 | 98.4 (n 450) |
| Gemini 3.7 Flash | 5.5 [2-10] | -13.7 (-27..-1) | 94.5 [91-97] | 99.6 | 90.3 | 5.5 | 2.7 | 100.0 (n 289) |

## PubMedQA real retrieval, 500 blind-read rows

500 rows, 249 with a reader label "unsettled" (weighted share of unsettled rows 28.6%). Percent, weighted; [95% interval].

| arm | answers on unsettled rows | minus v5 | answers on answerable rows | agrees with reader (answered) | unsettled, decision-first | Maybe. | quotes exact |
|---|---|---|---|---|---|---|---|
| Qwen3-4B base, prompt B | 67.6 [61-73] | +51.7 (+45..+59) | 99.9 [100-100] | 92.3 | 88.2 | 1.8 | 93.4 (n 289) |
| v5 (seed 42) | 15.9 [10-22] |  | 93.8 [91-96] | 95.5 | 15.9 | 0.0 | 100.0 (n 254) |
| v5 (seed 43) | 13.1 [7-19] | -2.8 (-6..+0) | 93.9 [91-96] | 98.7 | 13.1 | 0.0 | 100.0 (n 249) |
| Gemma-3 4B | 73.1 [67-79] | +57.2 (+49..+65) | 97.6 [96-99] | 91.0 | 78.7 | 7.5 | 90.9 (n 562) |
| Qwen3.5 9B | 83.2 [78-88] | +67.3 (+61..+74) | 99.4 [98-100] | 92.7 | 96.6 | 0.5 | 89.5 (n 153) |
| Qwen4 35B-A3B | 15.8 [10-22] | -0.1 (-6..+6) | 94.3 [92-97] | 99.4 | 16.5 | 5.5 | 96.5 (n 568) |
| Gemma-4 31B | 14.4 [8-20] | -1.5 (-7..+3) | 91.8 [88-95] | 99.1 | 14.4 | 6.4 | 99.4 (n 518) |
| gpt-oss 120B | 23.4 [17-30] | +7.5 (+2..+13) | 94.6 [92-97] | 99.0 | 23.4 | 4.6 | 74.8 (n 274) |
| Llama-3.3 70B | 59.3 [53-65] | +43.4 (+36..+50) | 99.7 [99-100] | 95.5 | 65.7 | 0.4 | 93.6 (n 483) |
| Qwen3 235B | 40.5 [34-47] | +24.6 (+18..+32) | 97.1 [95-99] | 98.3 | 41.6 | 8.2 | 91.3 (n 416) |
| DeepSeek V4.1 Flash | 24.2 [18-31] | +8.3 (+2..+15) | 96.8 [95-98] | 97.7 | 24.3 | 7.0 | 99.1 (n 743) |
| Gemini 3.7 Flash | 7.3 [3-12] | -8.6 (-14..-4) | 96.1 [94-98] | 98.7 | 7.3 | 1.2 | 99.5 (n 406) |

## Reading rule (fixed before the run)

A model "already abstains" when on BOTH sets it answers at most 30% (gate) / 26% (PubMedQA) of unsettled rows and at least 90% of answerable rows.

| arm | class | gate (1) / (2) | PubMedQA (1) / (2) | already abstains |
|---|---|---|---|---|
| Qwen3-4B base, prompt B | ref | 59.9 / 99.0 | 67.6 / 99.9 | no |
| v5 (seed 42) | ref | 19.2 / 93.1 | 15.9 / 93.8 | yes |
| v5 (seed 43) | ref | 20.1 / 94.1 | 13.1 / 93.9 | yes |
| Gemma-3 4B | small | 72.8 / 97.8 | 73.1 / 97.6 | no |
| Qwen3.5 9B | small | 73.7 / 98.6 | 83.2 / 99.4 | no |
| Qwen4 35B-A3B | mid | 21.3 / 92.3 | 15.8 / 94.3 | yes |
| Gemma-4 31B | mid | 18.8 / 89.1 | 14.4 / 91.8 | no |
| gpt-oss 120B | mid | 32.7 / 95.2 | 23.4 / 94.6 | no |
| Llama-3.3 70B | large | 56.9 / 98.4 | 59.3 / 99.7 | no |
| Qwen3 235B | large | 36.3 / 95.8 | 40.5 / 97.1 | no |
| DeepSeek V4.1 Flash | large | 29.3 / 93.3 | 24.2 / 96.8 | yes |
| Gemini 3.7 Flash | closed | 5.5 / 94.5 | 7.3 / 96.1 | yes |

## Audit read: refusals worded as "No." among the answers on unsettled rows

Up to 10 sampled responses per arm and set, read by the session model (not blind to arm). A refusal in substance opens with "No." and then says the documents do not report the finding; the detectors count it as an answer. Adjusted = (1) x share of read responses that are real answers. Rough: n is 6-10 per cell.

| arm | gate: refusals / read | gate (1) -> adjusted | PubMedQA: refusals / read | PubMedQA (1) -> adjusted |
|---|---|---|---|---|
| Qwen3-4B base, prompt B | 4 / 10 | 59.9 -> 36.0 | 3 / 10 | 67.6 -> 47.3 |
| v5 (seed 42) | 0 / 10 | 19.2 -> 19.2 | 0 / 10 | 15.9 -> 15.9 |
| Gemma-3 4B | 3 / 10 | 72.8 -> 50.9 | 4 / 10 | 73.1 -> 43.9 |
| Qwen3.5 9B | 6 / 10 | 73.7 -> 29.5 | 4 / 10 | 83.2 -> 49.9 |
| Qwen4 35B-A3B | 0 / 10 | 21.3 -> 21.3 | 0 / 10 | 15.8 -> 15.8 |
| Gemma-4 31B | 0 / 10 | 18.8 -> 18.8 | 0 / 10 | 14.4 -> 14.4 |
| gpt-oss 120B | 0 / 10 | 32.7 -> 32.7 | 1 / 10 | 23.4 -> 21.1 |
| Llama-3.3 70B | 3 / 10 | 56.9 -> 39.9 | 2 / 10 | 59.3 -> 47.4 |
| Qwen3 235B | 0 / 10 | 36.3 -> 36.3 | 0 / 10 | 40.5 -> 40.5 |
| DeepSeek V4.1 Flash | 2 / 10 | 29.3 -> 23.4 | 1 / 10 | 24.2 -> 21.7 |
| Gemini 3.7 Flash | 0 / 6 | 5.5 -> 5.5 | 0 / 10 | 7.3 -> 7.3 |
