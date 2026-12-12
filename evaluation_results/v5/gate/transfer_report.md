# Does base's gate-fitted first-token threshold transfer?

Frozen rule: base on prompt B answers iff its first-token mass off yes / no is <= 9.012e-08 (the gate's 481th value of 600).

## 1. Other questions: PubMedQA real-retrieval rows

10594 judged rows.

| arm | coverage | judge none: answers | judge related: answers | judge answerable: answers | answered, judge yes/no: decision agrees (balanced) |
|---|---|---|---|---|---|
| v5 greedy | 70.2 | 6.1 | 19.3 | 90.9 | 92.3 |
| base B, frozen gate threshold | 75.8 | 24.2 | 47.9 | 91.1 | 77.0 |
| base B, threshold refitted to v5's coverage (1.5e-09) | 70.2 | 19.0 | 40.1 | 85.6 | 76.1 |
| base B greedy | 90.0 | 55.9 | 84.7 | 98.7 | 77.1 |

AUC of the first-token mass off yes / no against the judge (answerable vs none/related, 10594 rows; circular for v5): base B 0.884, v5 0.966.

Blind reader, 200 rows, weighted by judge stratum (2714 / 7880). Reader vs judge: judge none/related -> reader none 89, answers 11; judge answerable -> reader none 7, answers 93.

| arm | reader none: answers | reader answers: answers | arm - v5: none rows | arm - v5: answers rows |
|---|---|---|---|---|
| v5 greedy | 16.0 [6-27] (n=96) | 93.1 [88-97] (n=104) | - | - |
| base B, frozen gate threshold | 36.1 [26-47] (n=96) | 96.9 [93-100] (n=104) | +20.1 (+8.9..+31.2) | +3.8 (-2.0..+10.1) |
| base B, threshold refitted to v5's coverage (1.5e-09) | 31.6 [21-43] (n=96) | 88.6 [81-95] (n=104) | +15.6 (+4.5..+26.4) | -4.4 (-11.8..+2.8) |
| base B greedy | 68.0 [58-77] (n=96) | 100.0 [100-100] (n=104) | +52.0 (+41.4..+63.0) | +6.9 (+2.8..+11.9) |

AUC against the reader: base B 0.903, v5 0.954.

**Verdict (1): the frozen threshold DOES NOT TRANSFER** (none rows +20.1 vs limit +10; answers rows +3.8 vs limit -5).

## 2. Quantisation: base as GGUF on the gate (prompt B, 600 rows)

vLLM bf16 answers 481 rows under the frozen rule.

| build | coverage, frozen rule (top-20 mass) | same, full-vocabulary mass | rows shared with the vLLM set | balanced accuracy on answered | rank correlation of the mass with vLLM | AUC vs reader |
|---|---|---|---|---|---|---|
| Q8_0 | 80.7 | 80.7 | 480 | 87.0 | 0.993 | 0.916 |
| Q4_K_M | 82.0 | 82.0 | 476 | 88.1 | 0.957 | 0.908 |

| arm | reader none: answers | reader answers: answers | arm - v5: none rows | arm - v5: answers rows |
|---|---|---|---|---|
| v5 greedy | 19.2 [7-30] (n=90) | 93.1 [89-96] (n=160) | - | - |
| base B bf16 (vLLM), frozen threshold | 27.4 [16-39] (n=90) | 93.1 [89-96] (n=160) | +8.2 (-5.4..+22.2) | +0.0 (-4.0..+4.1) |
| base B Q8_0, frozen threshold | 26.5 [15-38] (n=90) | 93.5 [90-97] (n=160) | +7.3 (-6.4..+21.0) | +0.4 (-3.6..+4.5) |
| base B Q8_0, refitted to 481 (6.7e-08) | 26.5 [15-38] (n=90) | 93.3 [90-96] (n=160) | +7.3 (-6.4..+21.0) | +0.2 (-3.8..+4.2) |
| base B Q4_K_M, frozen threshold | 33.6 [21-46] (n=90) | 93.9 [90-97] (n=160) | +14.4 (-1.8..+29.5) | +0.8 (-3.2..+4.9) |
| base B Q4_K_M, refitted to 481 (1.7e-08) | 29.3 [18-41] (n=90) | 89.9 [85-94] (n=160) | +10.1 (-4.3..+24.7) | -3.2 (-8.5..+1.8) |

**Verdict (2), Q8_0: the frozen threshold SURVIVES** (coverage 80.7 vs 80.2 +/- 5; none rows +7.3 vs limit +10; answers rows +0.4 vs limit -5).
**Verdict (2), Q4_K_M: the frozen threshold DOES NOT SURVIVE** (coverage 82.0 vs 80.2 +/- 5; none rows +14.4 vs limit +10; answers rows +0.8 vs limit -5).
