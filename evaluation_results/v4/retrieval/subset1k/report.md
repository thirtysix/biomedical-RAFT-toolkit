# v4 real-retrieval eval (BM25 top-5 chunks)

## Rendering: train

n = 973 (source in top 5: 818, not: 155)

| metric | base | v4 |
|---|---|---|
| source present: correct_behaviour | 84.4 | 90.7 |
| source present: false IDK | 13.4 | 0.4 |
| source present: cites a source chunk | 96.3 | 90.7 |
| source present: cites a non-source chunk | 36.4 | 10.3 |
| no source: answers (not IDK) | 50.3 | 68.4 |
| no source: states yes/no | 38.1 | 68.4 |
| has a quote | 71.2 | 94.7 |
| quotes exact (of all quotes) | 67.6 | 100.0 |
| has a citation | 96.6 | 94.7 |
| truncated | 2.4 | 0.0 |
| source present: balanced yes/no | 54.7 | 89.4 |
| source present: recall no | 30.0 | 82.0 |
| source present: recall yes | 79.4 | 96.9 |
| source present: accuracy when stated | 96.2 | 96.3 |
| source present: decision stated | 79.5 | 99.6 |

Paired correct_behaviour (source present) v4 - base: +6.4 (95% CI +3.7..+9.2). Balanced yes/no CI: base 48.5-61.2, v4 83.8-94.6; gold no = 50.

## Rendering: deploy

n = 973 (source in top 5: 818, not: 155)

| metric | base | v4 |
|---|---|---|
| source present: correct_behaviour | 99.6 | 99.9 |
| source present: false IDK | 0.2 | 0.0 |
| source present: cites a source chunk | 99.9 | 99.9 |
| source present: cites a non-source chunk | 20.7 | 1.0 |
| no source: answers (not IDK) | 51.6 | 37.4 |
| no source: states yes/no | 36.8 | 37.4 |
| has a quote | 77.2 | 90.0 |
| quotes exact (of all quotes) | 76.3 | 99.7 |
| has a citation | 96.8 | 90.0 |
| truncated | 1.4 | 0.0 |
| source present: balanced yes/no | 77.6 | 99.6 |
| source present: recall no | 58.0 | 100.0 |
| source present: recall yes | 97.3 | 99.2 |
| source present: accuracy when stated | 97.5 | 99.3 |
| source present: decision stated | 97.3 | 100.0 |

Paired correct_behaviour (source present) v4 - base: +0.2 (95% CI -0.2..+0.7). Balanced yes/no CI: base 70.6-84.2, v4 99.3-99.9; gold no = 50.

