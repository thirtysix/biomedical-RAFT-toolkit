# Frozen public test sample: reader labels

600 yes/no rows of the mined test split (15_testsplit_sample.py), read by glm-5.3 and kimi-k3.1-pro; the 75 rows where they differ (56 on settled / unsettled) went to a Claude agent as third reader, label = majority. Percent weighted by stratum size / rows drawn.

- **all rows** (n 600): yes 53.1, no 7.4, mixed 1.9, none 37.6
- **as retrieved (source chunk in view)** (n 270): yes 73.0, no 11.3, mixed 1.5, none 14.2
- **source removed** (n 330): yes 39.4, no 4.7, mixed 2.2, none 53.7

## Reader label against the two training judges' target (rows, unweighted)

| judges' target | n | readers: unsettled | readers: same yes/no as intended | readers: opposite | readers: mixed | the two readers differed |
|---|---|---|---|---|---|---|
| as_retrieved|None | 60 | 24 (40.0) | 29 (48.3) | 0 | 2 | 14 of 60 |
| as_retrieved|abstain | 50 | 48 (96.0) | 2 (4.0) | 0 | 0 | 4 of 50 |
| as_retrieved|no | 70 | 2 (2.9) | 61 (87.1) | 5 | 2 | 11 of 70 |
| as_retrieved|yes | 90 | 1 (1.1) | 87 (96.7) | 0 | 1 | 1 of 90 |
| source_removed|None | 80 | 53 (66.2) | 17 (21.2) | 4 | 5 | 23 of 80 |
| source_removed|abstain | 100 | 94 (94.0) | 5 (5.0) | 0 | 1 | 10 of 100 |
| source_removed|no | 60 | 12 (20.0) | 36 (60.0) | 7 | 3 | 7 of 60 |
| source_removed|yes | 90 | 6 (6.7) | 77 (85.6) | 2 | 1 | 5 of 90 |

Rows either reader marked low confidence: 140 of 600. Questions copying 5+ consecutive abstract words: 239.
On the 56 settled / unsettled disagreements the third reader sided with glm-5.3 on 28 and with kimi-k3.1-pro on 28.
