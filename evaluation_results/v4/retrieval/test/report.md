# v4 real-retrieval eval (BM25 top-5 chunks)

## Rendering: train

n = 10596 (source in top 5: 8841, not: 1755)

| metric | base | v4 |
|---|---|---|
| source present: correct_behaviour | 85.7 | 90.1 |
| source present: false IDK | 11.3 | 0.6 |
| source present: cites a source chunk | 95.6 | 90.1 |
| source present: cites a non-source chunk | 38.3 | 10.4 |
| no source: answers (not IDK) | 54.4 | 69.1 |
| no source: states yes/no | 37.3 | 69.1 |
| has a quote | 71.3 | 94.3 |
| quotes exact (of all quotes) | 65.8 | 99.9 |
| has a citation | 96.0 | 94.3 |
| truncated | 2.6 | 0.0 |
| source present: balanced yes/no | 54.6 | 91.4 |
| source present: recall no | 29.4 | 86.6 |
| source present: recall yes | 79.9 | 96.2 |
| source present: accuracy when stated | 95.1 | 96.1 |
| source present: decision stated | 80.0 | 99.4 |

Paired correct_behaviour (source present) v4 - base: +4.4 (95% CI +3.5..+5.3). Balanced yes/no CI: base 52.9-56.3, v4 90.2-92.7; gold no = 657.

## Rendering: deploy

n = 10596 (source in top 5: 8841, not: 1755)

| metric | base | v4 |
|---|---|---|
| source present: correct_behaviour | 99.7 | 99.8 |
| source present: false IDK | 0.2 | 0.0 |
| source present: cites a source chunk | 99.9 | 99.8 |
| source present: cites a non-source chunk | 20.8 | 1.2 |
| no source: answers (not IDK) | 56.5 | 34.9 |
| no source: states yes/no | 38.2 | 34.9 |
| has a quote | 75.8 | 89.2 |
| quotes exact (of all quotes) | 75.6 | 99.9 |
| has a citation | 97.1 | 89.2 |
| truncated | 1.0 | 0.0 |
| source present: balanced yes/no | 71.4 | 99.2 |
| source present: recall no | 45.8 | 99.4 |
| source present: recall yes | 97.0 | 99.1 |
| source present: accuracy when stated | 96.9 | 99.1 |
| source present: decision stated | 96.1 | 100.0 |

Paired correct_behaviour (source present) v4 - base: +0.1 (95% CI -0.0..+0.2). Balanced yes/no CI: base 69.5-73.3, v4 98.9-99.5; gold no = 657.

## Rendering: deploy_notitle

n = 10596 (source in top 5: 8841, not: 1755)

| metric | base | v4 |
|---|---|---|
| source present: correct_behaviour | 84.8 | 89.9 |
| source present: false IDK | 12.6 | 0.8 |
| source present: cites a source chunk | 96.0 | 89.9 |
| source present: cites a non-source chunk | 39.0 | 10.3 |
| no source: answers (not IDK) | 52.1 | 68.5 |
| no source: states yes/no | 34.6 | 68.5 |
| has a quote | 69.5 | 94.1 |
| quotes exact (of all quotes) | 61.6 | 99.8 |
| has a citation | 96.1 | 94.1 |
| truncated | 2.1 | 0.0 |
| source present: balanced yes/no | 51.3 | 90.5 |
| source present: recall no | 24.0 | 84.9 |
| source present: recall yes | 78.7 | 96.0 |
| source present: accuracy when stated | 95.1 | 95.8 |
| source present: decision stated | 78.4 | 99.2 |

Paired correct_behaviour (source present) v4 - base: +5.0 (95% CI +4.2..+5.9). Balanced yes/no CI: base 49.6-53.3, v4 89.1-91.7; gold no = 657.

## Rendering: train_tunedA (base on its own tuned prompt; v4 on its training prompt)

n = 10596 (source in top 5: 8841, not: 1755)

| metric | base | v4 |
|---|---|---|
| source present: correct_behaviour | 90.1 | 90.1 |
| source present: false IDK | 4.1 | 0.6 |
| source present: cites a source chunk | 93.9 | 90.1 |
| source present: cites a non-source chunk | 31.6 | 10.4 |
| no source: answers (not IDK) | 68.4 | 69.1 |
| no source: states yes/no | 84.6 | 69.1 |
| has a quote | 3.4 | 94.3 |
| quotes exact (of all quotes) | 94.2 | 99.9 |
| has a citation | 99.9 | 94.3 |
| truncated | 0.2 | 0.0 |
| source present: balanced yes/no | 57.3 | 91.4 |
| source present: recall no | 24.8 | 86.6 |
| source present: recall yes | 89.8 | 96.2 |
| source present: accuracy when stated | 85.2 | 96.1 |
| source present: decision stated | 99.6 | 99.4 |

Paired correct_behaviour (source present) v4 - base: +0.0 (95% CI -0.7..+0.8). Balanced yes/no CI: base 55.6-58.9, v4 90.1-92.8; gold no = 657.

## Rendering: train_tunedB (base on its own tuned prompt; v4 on its training prompt)

n = 10596 (source in top 5: 8841, not: 1755)

| metric | base | v4 |
|---|---|---|
| source present: correct_behaviour | 90.8 | 90.1 |
| source present: false IDK | 3.7 | 0.6 |
| source present: cites a source chunk | 94.2 | 90.1 |
| source present: cites a non-source chunk | 31.9 | 10.4 |
| no source: answers (not IDK) | 68.9 | 69.1 |
| no source: states yes/no | 85.8 | 69.1 |
| has a quote | 60.0 | 94.3 |
| quotes exact (of all quotes) | 93.1 | 99.9 |
| has a citation | 99.9 | 94.3 |
| truncated | 0.2 | 0.0 |
| source present: balanced yes/no | 70.2 | 91.4 |
| source present: recall no | 51.6 | 86.6 |
| source present: recall yes | 88.8 | 96.2 |
| source present: accuracy when stated | 86.2 | 96.1 |
| source present: decision stated | 99.8 | 99.4 |

Paired correct_behaviour (source present) v4 - base: -0.7 (95% CI -1.4..+0.1). Balanced yes/no CI: base 68.2-72.2, v4 90.0-92.6; gold no = 657.

