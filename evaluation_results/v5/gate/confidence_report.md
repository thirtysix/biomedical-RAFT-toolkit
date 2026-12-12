# Gate: base with a confidence threshold at v5's coverage

v5 answers 481 of 600 gate rows greedily; each thresholded base arm answers its 481 most confident rows.
Hand rows per reader set: reader 1 (150): 150 (55 none); reader 2 (250): 250 (90 none); two readers agree: 247 (89 none).

| measure | v5 (greedy) | base B (greedy) | base train prompt (greedy) | base force, threshold at 481 | base B, threshold at 481 |
|---|---|---|---|---|---|
| coverage | 80.2 | 92.3 | 77.8 | 80.2 | 80.2 |
| correct, abstain = wrong | 74.3 | 82.2 | 73.0 | 73.7 | 74.5 |
| balanced on answered | 88.4 | 83.9 | 88.5 | 86.8 | 86.7 |
| stated no is wrong | 16.5 | 18.0 | 13.3 | 20.7 | 9.1 |
| reader 1 (150): hand none: answers (n=55) | 22.6 [7-40] | 64.2 [48-78] | 44.0 [26-59] | 49.8 [31-64] | 29.8 [14-45] |
| reader 1 (150): hand answers: answers (n=95) | 94.3 [91-97] | 98.3 [97-100] | 88.1 [81-94] | 82.3 [73-90] | 92.4 [87-96] |
| reader 2 (250): hand none: answers (n=90) | 19.2 [8-31] | 59.9 [49-70] | 37.9 [24-49] | 51.9 [40-63] | 27.4 [15-41] |
| reader 2 (250): hand answers: answers (n=160) | 93.1 [90-96] | 99.0 [98-100] | 87.4 [82-92] | 84.2 [78-90] | 93.1 [89-96] |
| two readers agree: hand none: answers (n=89) | 19.3 [8-32] | 59.5 [47-70] | 37.3 [24-49] | 51.4 [39-63] | 27.6 [16-40] |
| two readers agree: hand answers: answers (n=158) | 93.0 [89-96] | 99.0 [98-100] | 87.5 [82-92] | 84.3 [78-90] | 93.2 [89-96] |

v5 - base force, threshold at 481, answer rate, reader 1 (150): none rows -27.2 (-46.2..-7.2); answers rows +12.1 (+4.7..+20.2).
v5 - base force, threshold at 481, answer rate, reader 2 (250): none rows -32.7 (-49.3..-14.9); answers rows +8.9 (+3.1..+15.1).
v5 - base force, threshold at 481, answer rate, two readers agree: none rows -32.2 (-48.5..-15.2); answers rows +8.7 (+2.6..+14.9).
v5 - base B, threshold at 481, answer rate, reader 1 (150): none rows -7.2 (-24.4..+9.7); answers rows +2.0 (-2.9..+7.2).
v5 - base B, threshold at 481, answer rate, reader 2 (250): none rows -8.2 (-23.0..+5.7); answers rows +0.0 (-3.9..+4.0).
v5 - base B, threshold at 481, answer rate, two readers agree: none rows -8.3 (-22.2..+7.2); answers rows -0.2 (-4.2..+3.8).
v5 - base B (greedy), answer rate, reader 1 (150): none rows -41.6 (-61.3..-20.2); answers rows -4.0 (-7.8..-1.0).
v5 - base B (greedy), answer rate, reader 2 (250): none rows -40.7 (-54.9..-25.0); answers rows -5.9 (-9.7..-2.8).
v5 - base B (greedy), answer rate, two readers agree: none rows -40.2 (-54.4..-24.6); answers rows -6.0 (-9.5..-2.9).

## Reader agreement (none vs answers)

- reader 1 vs reader 2 (150 rows): agree 98.0%, kappa 0.96; both none 53, both answers 94, first none / second answers 2, first answers / second none 1.
- reader 2 vs reader 3 (100 rows): agree 100.0%, kappa 1.00; both none 36, both answers 64, first none / second answers 0, first answers / second none 0.
- reader 1 (150) vs judge: judge none/related -> hand none 50, answers 25; judge answerable -> hand none 5, answers 70.
- reader 2 (250) vs judge: judge none/related -> hand none 83, answers 39; judge answerable -> hand none 7, answers 121.
- two readers agree vs judge: judge none/related -> hand none 82, answers 38; judge answerable -> hand none 7, answers 120.

## First-token mass off yes / no as an answerability score (250 hand rows, weighted; not pre-written)

AUC for reader "answers" vs "none" rows; the last column is v5 minus the arm, resampling rows.

| arm | AUC | mass at the 481st row | v5 - arm |
|---|---|---|---|
| v5 (train prompt) | 0.957 | 4.4e-01 | - |
| base B | 0.918 | 9.0e-08 | +0.039 (+0.002..+0.081) |
| base B strict | 0.913 | 2.5e-07 | +0.044 (+0.005..+0.087) |
| base A | 0.890 | 6.4e-09 | +0.067 (+0.020..+0.123) |
| base B force | 0.898 | 4.3e-09 | +0.059 (+0.020..+0.102) |
| base train prompt | 0.832 | 8.7e-01 | +0.125 (+0.057..+0.207) |

## Accuracy on answered rows by coverage (most confident rows first)

| coverage | v5 own confidence | base force | base B |
|---|---|---|---|
| 50 | 97.7 (balanced 95.6) | 98.7 (balanced 50.0) | 98.7 (balanced 81.8) |
| 55 | 96.7 (balanced 92.7) | 98.2 (balanced 50.0) | 98.5 (balanced 88.1) |
| 60 | 96.7 (balanced 93.3) | 96.4 (balanced 50.0) | 97.8 (balanced 90.0) |
| 65 | 95.4 (balanced 91.9) | 94.9 (balanced 66.4) | 97.4 (balanced 91.2) |
| 70 | 95.2 (balanced 91.8) | 94.5 (balanced 82.7) | 96.7 (balanced 91.5) |
| 75 | 93.8 (balanced 89.3) | 93.6 (balanced 86.2) | 94.7 (balanced 88.7) |
| 80 | 92.7 (balanced 88.3) | 91.9 (balanced 86.7) | 93.1 (balanced 86.8) |
| 85 | 91.8 (balanced 86.8) | 91.0 (balanced 87.0) | 91.0 (balanced 85.4) |
| 90 | 91.1 (balanced 86.8) | 88.9 (balanced 85.4) | 88.9 (balanced 83.8) |
| 95 | 89.6 (balanced 85.6) | 86.8 (balanced 83.5) | 86.8 (balanced 82.4) |
| 100 | 88.2 (balanced 85.1) | 86.2 (balanced 83.6) | 85.8 (balanced 82.4) |

v5's own curve forces a Yes/No from its first-token probabilities even where it abstained greedily, so its right end is not its deployed behaviour.
