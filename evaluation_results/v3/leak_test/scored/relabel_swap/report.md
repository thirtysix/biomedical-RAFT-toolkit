# eval11k report

Questions: 1000 (800 with oracle, 200 without). Missing predictions: {'base': 0, 'main30k': 0}.

Values are % with 95% stratified-bootstrap CIs (ROUGE ×100).

| metric | stratum | base | main30k |
|---|---|---|---|
| correct_behaviour | all | 95.7 (94.4–96.9) | 20.0 (20.0–20.0) |
| correct_behaviour_oracle | oracle | 96.5 (95.1–97.8) | 0.0 (0.0–0.0) |
| correct_behaviour_no_oracle | no_oracle | 92.5 (88.5–96.0) | 100.0 (100.0–100.0) |
| false_idk_rate | oracle | 3.4 (2.2–4.6) | 99.6 (99.1–100.0) |
| idk_recall | no_oracle | 92.5 (88.5–96.0) | 100.0 (100.0–100.0) |
| idk_precision_true | all | 87.3 (83.2–91.3) | 20.1 (20.0–20.1) |
| citation_presence | oracle | 99.8 (99.4–100.0) | 0.4 (0.0–0.9) |
| citation_presence_all | all | 83.0 (82.0–84.1) | 0.3 (0.0–0.7) |
| citation_validity | all | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) |
| oracle_identification | oracle | 99.6 (99.1–100.0) | 0.0 (0.0–0.0) |
| distractor_citation | oracle | 2.6 (1.6–3.8) | 0.4 (0.0–0.9) |
| quote_presence | oracle | 76.6 (73.6–79.5) | 0.4 (0.0–0.9) |
| quote_accuracy | all | 85.3 (82.6–87.9) | 100.0 (100.0–100.0) |
| quote_accuracy_fuzzy | all | 92.9 (91.1–94.7) | 100.0 (100.0–100.0) |
| quote_from_oracle | oracle | 67.6 (64.4–70.9) | 0.1 (0.0–0.4) |
| quote_then_idk | oracle | 0.4 (0.0–0.9) | 0.0 (0.0–0.0) |
| non_english | all | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| truncated | all | 3.3 (2.2–4.5) | 0.0 (0.0–0.0) |
| rouge1 | all | 32.8 (32.2–33.4) | 35.5 (35.1–35.9) |
| rouge2 | all | 18.0 (17.4–18.7) | 14.9 (14.7–15.2) |
| rougeL | all | 23.3 (22.7–23.8) | 28.7 (28.4–29.0) |
| rougeL_oracle | oracle | 20.5 (19.9–21.2) | 24.1 (23.7–24.5) |
| rougeL_no_oracle | no_oracle | 34.1 (33.0–35.1) | 47.4 (47.0–47.7) |

## Pass marks (pre-registered)

| metric | mark | base | main30k |
|---|---|---|---|
| citation_validity | >0.95 | 100.0 clear pass | 100.0 clear pass |
| quote_accuracy | >0.85 | 85.3 pass | 100.0 clear pass |
| oracle_identification | >0.8 | 99.6 clear pass | 0.0 fail |
| idk_recall | >0.7 | 92.5 clear pass | 100.0 clear pass |
| rouge1 | >0.4 | 32.8 fail | 35.5 fail |
| rougeL | >0.35 | 23.3 fail | 28.7 fail |
| false_idk_rate | <0.1 | 3.4 clear pass | 99.6 fail |
| citation_presence | >0.6 | 99.8 clear pass | 0.4 fail |
| quote_then_idk | <0.1 | 0.4 clear pass | 0.0 clear pass |
| non_english | <0.01 | 0.0 clear pass | 0.0 clear pass |

## Paired differences (percentage points, 95% CI)


### main30k-base (primary)

| metric | diff |
|---|---|
| correct_behaviour | -75.7 (-76.9 to -74.4) |
| correct_behaviour_oracle | -96.5 (-97.8 to -95.1) |
| correct_behaviour_no_oracle | +7.5 (+4.0 to +11.5) |
| false_idk_rate | +96.2 (+94.9 to +97.5) |
| idk_recall | +7.5 (+4.0 to +11.5) |
| idk_precision_true | -67.2 (-71.2 to -63.1) |
| citation_presence | -99.4 (-99.9 to -98.8) |
| citation_presence_all | -82.7 (-83.8 to -81.6) |
| citation_validity | +0.0 (+0.0 to +0.0) |
| oracle_identification | -99.6 (-100.0 to -99.1) |
| distractor_citation | -2.2 (-3.4 to -1.2) |
| quote_presence | -76.2 (-79.1 to -73.2) |
| quote_accuracy | +14.7 (+12.1 to +17.4) |
| quote_accuracy_fuzzy | +7.1 (+5.3 to +8.9) |
| quote_from_oracle | -67.5 (-70.8 to -64.2) |
| quote_then_idk | -0.4 (-0.9 to +0.0) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | -3.3 (-4.5 to -2.2) |
| rouge1 | +2.7 (+1.8 to +3.6) |
| rouge2 | -3.1 (-3.8 to -2.3) |
| rougeL | +5.5 (+4.7 to +6.3) |
| rougeL_oracle | +3.5 (+2.6 to +4.4) |
| rougeL_no_oracle | +13.3 (+12.2 to +14.5) |
