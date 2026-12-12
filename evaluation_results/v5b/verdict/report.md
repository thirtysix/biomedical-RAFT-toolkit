# v5b verdict on a fresh blind-reader sample of PubMedQA real-retrieval rows

300 rows (150 judge none/related, 150 judge answerable; weighted to 2714 / 7880), 400 reader labels. Rows read by both readers: 100, same answered / unsettled call on 94. Labels by stratum: judge none/related -> none 184, answers 16; judge answerable -> none 15, answers 185.

Arms: v5 (seed 42), v5_s43 (same set, seed 43), v5b (V2 set, seed 42). Percent, weighted; [95% interval].

| measure | v5 | v5_s43 | v5b | v5_s43 - v5 | v5b - v5 |
|---|---|---|---|---|---|
| answers: answered | 94.2 [91-97] | 94.9 [91-98] | 95.6 [92-98] | +0.7 (-1.5..+3.2) | +1.4 (-2.1..+5.0) |
| none: answered | 15.8 [9-24] | 10.6 [4-18] | 13.5 [7-22] | -5.2 (-10.6..-1.1) | -2.3 (-9.0..+4.4) |
| agrees with reader (rows v5 also answers) | 95.5 [92-99] | 98.5 [96-100] | 97.7 [95-100] | +3.0 (+0.7..+6.4) | +2.2 (-0.0..+5.0) |
| reader no: answered | 100.0 [100-100] | 100.0 [100-100] | 100.0 [100-100] | +0.0 (+0.0..+0.0) | +0.0 (+0.0..+0.0) |
| reader no: says yes | 8.8 [0-32] | 0.0 [0-0] | 0.0 [0-0] | -8.8 (-31.5..+0.0) | -8.8 (-31.5..+0.0) |

## The gate's 250 labelled rows (a seen set: read for diagnosis before v5b was built)

| measure | v5 | v5_s43 | v5b | v5_s43 - v5 | v5b - v5 |
|---|---|---|---|---|---|
| answers: answered | 93.1 [89-96] | 94.1 [91-97] | 94.9 [92-97] | +1.0 (-1.3..+3.3) | +1.8 (-0.9..+4.8) |
| none: answered | 19.2 [8-32] | 20.1 [9-32] | 21.9 [11-35] | +0.9 (-9.3..+10.5) | +2.7 (+0.0..+6.2) |
| agrees with reader (rows v5 also answers) | 97.7 [95-100] | 98.5 [97-100] | 98.5 [96-100] | +0.8 (-0.0..+2.6) | +0.8 (-0.5..+2.8) |
| reader no: answered | 92.1 [85-97] | 95.0 [90-99] | 88.4 [78-96] | +3.0 (+0.0..+7.6) | -3.7 (-13.2..+3.2) |
| reader no: says yes | 9.4 [1-21] | 5.7 [0-15] | 5.7 [0-15] | -3.7 (-12.3..+0.0) | -3.7 (-12.7..+2.0) |

Gate coverage (all 600): v5 80.2, v5_s43 80.8, v5b 82.3.

## Verdict by the rule written before the set was built

- (a) coverage of reader-answerable rows: v5b 95.6 vs v5 94.2 and v5_s43 94.9; v5b - v5 +1.4 (-2.1..+5.0); seed spread 0.7: **fail**
- (b) answers on unsettled rows: v5b - v5 -2.3 (upper +4.4; limits +5, +10): **pass**
- (c) agreement with the reader on rows both answer: v5b - v5 +2.2 (limit -3): **pass**
- (d) "no" side: coverage of reader-no rows +0.0 (limit -5), "Yes" on them -8.8 (limit +3); gate -3.7 and -3.7: **pass**

**No measurable improvement: v5 stands.** Seed spread of v5 (|v5 - v5_s43|): answers: answered 0.7, none: answered 5.2, agrees with reader (rows v5 also answers) 3.0, reader no: answered 0.0, reader no: says yes 8.8.
