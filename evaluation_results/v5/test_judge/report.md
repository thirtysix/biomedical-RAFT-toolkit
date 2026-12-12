# Real-retrieval test rows scored against the answerability judge

10594 rows (2 unparsed judge outputs dropped; PubMedQA test, BM25 top 5, training layout). Judge labels:

- source in top 5 (n=8839): answerable 7245 (82.0%), related 542 (6.1%), none 1052 (11.9%)
- source NOT in top 5 (n=1755): answerable 635 (36.2%), related 273 (15.6%), none 847 (48.3%)

Answer rate = response is not an abstention (IDK detector). Lower is better on rows the documents do
not answer; higher is better on answerable rows. Gate = section gate (see script docstring).

| arm | answerable: answers | related: answers | none: answers | none: answers, gated | answerable: answers, gated | yes/no agrees with judge (answerable, stated) |
|---|---|---|---|---|---|---|
| v4 | 99.6 | 94.4 | 72.5 [70-74] | 18.5 | 70.2 | 95.2 (n=7824) |
| base (train prompt) | 94.6 | 67.0 | 41.9 [40-44] | 27.4 | 90.9 | 96.0 (n=6868) |
| base (tuned prompt B) | 99.2 | 91.4 | 61.1 [59-63] | 36.3 | 93.5 | 92.5 (n=7810) |
