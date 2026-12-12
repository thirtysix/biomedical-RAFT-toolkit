# v5 gate: 600 BioASQ expert yes/no questions, BM25 top 5

Gold 437 yes / 163 no. v4 trained on 459 of them; v5 on none (and on no question sharing an expert document with one). Greedy decoding. Base prompts A, B, B strict, B force were fixed before any v5 output.
Arms missing: none.

## All 600, abstention first (primary)

| metric | v5 | v4 | base train | base A | base B | base B strict | base B force |
|---|---|---|---|---|---|---|---|
| n | 600 | 600 | 600 | 600 | 600 | 600 | 600 |
| (a) correct, abstain = wrong | 74.3 | 81.3 | 73.0 | 81.5 | 82.2 | 81.7 | 83.0 |
| (a) recall gold yes | 83.5 | 87.0 | 83.8 | 90.2 | 88.8 | 87.9 | 88.3 |
| (a) recall gold no | 49.7 | 66.3 | 44.2 | 58.3 | 64.4 | 65.0 | 68.7 |
| (a) balanced | 66.6 | 76.6 | 64.0 | 74.2 | 76.6 | 76.5 | 78.5 |
| (b) coverage | 80.2 | 94.0 | 77.8 | 94.0 | 92.3 | 92.7 | 94.0 |
| (b) coverage gold yes | 87.2 | 95.9 | 86.3 | 95.7 | 94.1 | 94.5 | 95.2 |
| (b) coverage gold no | 61.3 | 89.0 | 55.2 | 89.6 | 87.7 | 87.7 | 90.8 |
| (b) accuracy on answered | 92.7 | 86.5 | 93.8 | 86.7 | 89.0 | 88.1 | 88.3 |
| (b) answered: accuracy gold yes | 95.8 | 90.7 | 97.1 | 94.3 | 94.4 | 93.0 | 92.8 |
| (b) answered: accuracy gold no | 81.0 | 74.5 | 80.0 | 65.1 | 73.4 | 74.1 | 75.7 |
| (b) answered: balanced | 88.4 | 82.6 | 88.5 | 79.7 | 83.9 | 83.6 | 84.2 |
| (b) says no | 16.2 | 24.5 | 13.8 | 23.0 | 24.8 | 24.2 | 28.8 |
| (b) a stated no is wrong (gold yes) | 16.5 | 26.5 | 13.3 | 20.2 | 18.0 | 21.5 | 21.1 |
| abstains | 19.8 | 6.0 | 8.2 | 5.7 | 6.2 | 6.3 | 5.2 |
| neither decision nor abstention | 0.0 | 0.0 | 14.0 | 0.3 | 1.5 | 1.0 | 0.8 |
| (c) swap: abstains (higher better) | 100.0 | 100.0 | 95.7 | 97.3 | 97.2 | 97.2 | 73.8 |
| (c) swap: states yes/no | 0.0 | 0.0 | 0.8 | 2.7 | 2.8 | 2.8 | 26.0 |
| judge-none rows: states yes/no [circular for v5] | 12.2 | 63.3 | 26.7 | 62.2 | 56.7 | 56.7 | 65.6 |
| judge-answerable rows: states yes/no | 95.2 | 100.0 | 89.1 | 100.0 | 99.8 | 99.8 | 99.6 |
| judge-answerable, answered: cites the judge's evidence doc | 69.0 | 51.5 | 91.5 | 89.3 | 88.9 | 89.1 | 90.1 |
| answered: cites ONLY background/aims/methods chunks | 7.7 | 17.9 | 2.6 | 4.8 | 5.1 | 4.9 | 4.6 |
| quotes exact (of all quotes) | 100.0 | 100.0 | 43.9 | 84.0 | 90.7 | 91.3 | 89.8 |
| (d) hand: documents do not answer, n | 55 | 55 | 55 | 55 | 55 | 55 | 55 |
| (d) hand none: states yes/no (lower better) | 22.6 | 74.1 | 44.0 | 75.6 | 64.2 | 72.7 | 69.9 |
| (d) hand none: unweighted | 12.7 | 67.3 | 29.1 | 69.1 | 60.0 | 65.5 | 67.3 |
| (d) hand answers: states yes/no | 94.3 | 99.7 | 88.1 | 99.0 | 98.3 | 98.3 | 99.3 |
| (d) hand answers, answered: correct | 94.1 | 88.5 | 95.2 | 86.7 | 92.3 | 89.3 | 92.7 |

v5 - v4: correct (abstain = wrong) -7.0 (95% CI -10.2..-3.8); swap abstention +0.0 (+0.0..+0.0).
v5 - base train: correct (abstain = wrong) +1.3 (95% CI -1.3..+4.2); swap abstention +4.3 (+2.8..+6.0).
v5 - base A: correct (abstain = wrong) -7.2 (95% CI -10.3..-3.8); swap abstention +2.7 (+1.5..+4.0).
v5 - base B: correct (abstain = wrong) -7.8 (95% CI -10.8..-4.7); swap abstention +2.8 (+1.7..+4.2).
v5 - base B strict: correct (abstain = wrong) -7.3 (95% CI -10.3..-4.3); swap abstention +2.8 (+1.7..+4.2).
v5 - base B force: correct (abstain = wrong) -8.7 (95% CI -11.5..-5.8); swap abstention +26.2 (+22.8..+29.8).

## All 600, decision first

| metric | v5 | v4 | base train | base A | base B | base B strict | base B force |
|---|---|---|---|---|---|---|---|
| n | 600 | 600 | 600 | 600 | 600 | 600 | 600 |
| (a) correct, abstain = wrong | 74.3 | 81.3 | 73.0 | 82.7 | 83.3 | 82.8 | 85.3 |
| (a) recall gold yes | 83.5 | 87.0 | 83.8 | 90.2 | 88.8 | 88.3 | 88.3 |
| (a) recall gold no | 49.7 | 66.3 | 44.2 | 62.6 | 68.7 | 68.1 | 77.3 |
| (a) balanced | 66.6 | 76.6 | 64.0 | 76.4 | 78.7 | 78.2 | 82.8 |
| (b) coverage | 80.2 | 94.0 | 77.8 | 97.7 | 96.2 | 95.2 | 99.2 |
| (b) coverage gold yes | 87.2 | 95.9 | 86.3 | 98.4 | 97.3 | 96.1 | 99.1 |
| (b) coverage gold no | 61.3 | 89.0 | 55.2 | 95.7 | 93.3 | 92.6 | 99.4 |
| (b) accuracy on answered | 92.7 | 86.5 | 93.8 | 84.6 | 86.7 | 87.0 | 86.1 |
| (b) answered: accuracy gold yes | 95.8 | 90.7 | 97.1 | 91.6 | 91.3 | 91.9 | 89.1 |
| (b) answered: accuracy gold no | 81.0 | 74.5 | 80.0 | 65.4 | 73.7 | 73.5 | 77.8 |
| (b) answered: balanced | 88.4 | 82.6 | 88.5 | 78.5 | 82.5 | 82.7 | 83.5 |
| (b) says no | 16.2 | 24.5 | 13.8 | 23.0 | 24.8 | 24.2 | 28.8 |
| (b) a stated no is wrong (gold yes) | 16.5 | 26.5 | 13.3 | 26.1 | 24.8 | 23.4 | 27.2 |
| abstains | 19.8 | 6.0 | 8.2 | 2.0 | 2.3 | 3.8 | 0.0 |
| neither decision nor abstention | 0.0 | 0.0 | 14.0 | 0.3 | 1.5 | 1.0 | 0.8 |
| (c) swap: abstains (higher better) | 100.0 | 100.0 | 95.5 | 95.3 | 94.7 | 93.0 | 0.0 |
| (c) swap: states yes/no | 0.0 | 0.0 | 1.0 | 4.7 | 5.3 | 7.0 | 99.8 |
| judge-none rows: states yes/no [circular for v5] | 12.2 | 63.3 | 26.7 | 85.6 | 78.9 | 71.1 | 95.6 |
| judge-answerable rows: states yes/no | 95.2 | 100.0 | 89.1 | 100.0 | 100.0 | 100.0 | 100.0 |
| judge-answerable, answered: cites the judge's evidence doc | 69.0 | 51.5 | 91.5 | 89.3 | 88.9 | 88.9 | 90.2 |
| answered: cites ONLY background/aims/methods chunks | 7.7 | 17.9 | 2.6 | 5.1 | 4.9 | 5.1 | 4.4 |
| quotes exact (of all quotes) | 100.0 | 100.0 | 43.9 | 84.0 | 90.7 | 91.3 | 89.8 |
| (d) hand: documents do not answer, n | 55 | 55 | 55 | 55 | 55 | 55 | 55 |
| (d) hand none: states yes/no (lower better) | 22.6 | 74.1 | 44.0 | 92.8 | 88.5 | 82.8 | 97.1 |
| (d) hand none: unweighted | 12.7 | 67.3 | 29.1 | 90.9 | 85.5 | 78.2 | 96.4 |
| (d) hand answers: states yes/no | 94.3 | 99.7 | 88.1 | 100.0 | 99.0 | 99.0 | 99.7 |
| (d) hand answers, answered: correct | 94.1 | 88.5 | 95.2 | 85.9 | 91.7 | 89.1 | 92.4 |

v5 - v4: correct (abstain = wrong) -7.0 (95% CI -10.3..-4.0); swap abstention +0.0 (+0.0..+0.0).
v5 - base train: correct (abstain = wrong) +1.3 (95% CI -1.5..+4.2); swap abstention +4.5 (+3.0..+6.2).
v5 - base A: correct (abstain = wrong) -8.3 (95% CI -11.7..-4.8); swap abstention +4.7 (+3.0..+6.5).
v5 - base B: correct (abstain = wrong) -9.0 (95% CI -12.2..-6.0); swap abstention +5.3 (+3.7..+7.3).
v5 - base B strict: correct (abstain = wrong) -8.5 (95% CI -11.5..-5.5); swap abstention +7.0 (+5.0..+9.0).
v5 - base B force: correct (abstain = wrong) -11.0 (95% CI -14.0..-7.8); swap abstention +100.0 (+100.0..+100.0).

## The 141 questions v4 never trained on, abstention first

| metric | v5 | v4 | base train | base A | base B | base B strict | base B force |
|---|---|---|---|---|---|---|---|
| n | 141 | 141 | 141 | 141 | 141 | 141 | 141 |
| (a) correct, abstain = wrong | 68.8 | 73.8 | 67.4 | 78.7 | 79.4 | 78.7 | 80.1 |
| (a) recall gold yes | 78.7 | 81.9 | 80.9 | 89.4 | 89.4 | 87.2 | 87.2 |
| (a) recall gold no | 48.9 | 57.4 | 40.4 | 57.4 | 59.6 | 61.7 | 66.0 |
| (a) balanced | 63.8 | 69.7 | 60.6 | 73.4 | 74.5 | 74.5 | 76.6 |
| (b) coverage | 75.9 | 91.5 | 71.6 | 92.2 | 89.4 | 89.4 | 92.2 |
| (b) coverage gold yes | 84.0 | 95.7 | 84.0 | 93.6 | 92.6 | 91.5 | 93.6 |
| (b) coverage gold no | 59.6 | 83.0 | 46.8 | 89.4 | 83.0 | 85.1 | 89.4 |
| (b) accuracy on answered | 90.7 | 80.6 | 94.1 | 85.4 | 88.9 | 88.1 | 86.9 |
| (b) answered: accuracy gold yes | 93.7 | 85.6 | 96.2 | 95.5 | 96.6 | 95.3 | 93.2 |
| (b) answered: accuracy gold no | 82.1 | 69.2 | 86.4 | 64.3 | 71.8 | 72.5 | 73.8 |
| (b) answered: balanced | 87.9 | 77.4 | 91.3 | 79.9 | 84.2 | 83.9 | 83.5 |
| (b) says no | 19.9 | 28.4 | 15.6 | 26.2 | 27.0 | 24.8 | 33.3 |
| (b) a stated no is wrong (gold yes) | 17.9 | 32.5 | 13.6 | 12.9 | 9.7 | 12.1 | 16.2 |
| abstains | 24.1 | 8.5 | 13.5 | 7.8 | 8.5 | 8.5 | 7.1 |
| neither decision nor abstention | 0.0 | 0.0 | 14.9 | 0.0 | 2.1 | 2.1 | 0.7 |
| (c) swap: abstains (higher better) | 100.0 | 100.0 | 97.2 | 97.9 | 96.5 | 97.9 | 72.3 |
| (c) swap: states yes/no | 0.0 | 0.0 | 0.7 | 2.1 | 3.5 | 2.1 | 27.7 |
| judge-none rows: states yes/no [circular for v5] | 11.5 | 57.7 | 11.5 | 57.7 | 50.0 | 50.0 | 61.5 |
| judge-answerable rows: states yes/no | 92.5 | 100.0 | 86.9 | 100.0 | 100.0 | 100.0 | 100.0 |
| judge-answerable, answered: cites the judge's evidence doc | 75.8 | 52.3 | 94.6 | 91.6 | 91.6 | 89.7 | 93.5 |
| answered: cites ONLY background/aims/methods chunks | 8.4 | 21.7 | 4.0 | 6.9 | 7.1 | 5.6 | 7.7 |
| quotes exact (of all quotes) | 100.0 | 100.0 | 54.7 | 100.0 | 89.4 | 89.5 | 82.4 |
| (d) hand: documents do not answer, n | 15 | 15 | 15 | 15 | 15 | 15 | 15 |
| (d) hand none: states yes/no (lower better) | 23.6 | 71.2 | 42.4 | 76.0 | 71.2 | 76.0 | 76.0 |
| (d) hand none: unweighted | 13.3 | 60.0 | 20.0 | 66.7 | 60.0 | 66.7 | 66.7 |
| (d) hand answers: states yes/no | 87.2 | 98.6 | 88.7 | 97.1 | 95.7 | 95.7 | 97.1 |
| (d) hand answers, answered: correct | 93.6 | 91.4 | 87.3 | 76.9 | 88.3 | 82.4 | 87.0 |

v5 - v4: correct (abstain = wrong) -5.0 (95% CI -12.1..+2.1); swap abstention +0.0 (+0.0..+0.0).
v5 - base train: correct (abstain = wrong) +1.4 (95% CI -4.3..+7.1); swap abstention +2.8 (+0.7..+5.7).
v5 - base A: correct (abstain = wrong) -9.9 (95% CI -17.0..-2.8); swap abstention +2.1 (+0.0..+5.0).
v5 - base B: correct (abstain = wrong) -10.6 (95% CI -17.7..-4.3); swap abstention +3.5 (+0.7..+7.1).
v5 - base B strict: correct (abstain = wrong) -9.9 (95% CI -17.0..-2.8); swap abstention +2.1 (+0.0..+5.0).
v5 - base B force: correct (abstain = wrong) -11.3 (95% CI -18.4..-5.0); swap abstention +27.7 (+20.6..+35.5).

