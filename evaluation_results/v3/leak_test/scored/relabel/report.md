# eval11k report

Questions: 1000 (800 with oracle, 200 without). Missing predictions: {'base': 0, 'main30k': 0}.

Values are % with 95% stratified-bootstrap CIs (ROUGE ×100).

| metric | stratum | base | main30k |
|---|---|---|---|
| correct_behaviour | all | 94.6 (93.2–96.0) | 20.0 (20.0–20.0) |
| correct_behaviour_oracle | oracle | 95.0 (93.4–96.5) | 0.0 (0.0–0.0) |
| correct_behaviour_no_oracle | no_oracle | 93.0 (89.5–96.5) | 100.0 (100.0–100.0) |
| false_idk_rate | oracle | 3.5 (2.2–4.9) | 100.0 (100.0–100.0) |
| idk_recall | no_oracle | 93.0 (89.5–96.5) | 100.0 (100.0–100.0) |
| idk_precision_true | all | 86.9 (82.7–91.0) | 20.0 (20.0–20.0) |
| citation_presence | oracle | 98.4 (97.5–99.1) | 0.0 (0.0–0.0) |
| citation_presence_all | all | 82.5 (81.2–83.8) | 0.0 (0.0–0.0) |
| citation_validity | all | 100.0 (100.0–100.0) | n/a |
| oracle_identification | oracle | 98.4 (97.5–99.1) | 0.0 (0.0–0.0) |
| distractor_citation | oracle | 2.2 (1.2–3.4) | 0.0 (0.0–0.0) |
| quote_presence | oracle | 79.8 (77.0–82.5) | 0.0 (0.0–0.0) |
| quote_accuracy | all | 85.3 (82.4–88.0) | n/a |
| quote_accuracy_fuzzy | all | 92.6 (90.7–94.4) | n/a |
| quote_from_oracle | oracle | 70.6 (67.5–73.8) | 0.0 (0.0–0.0) |
| quote_then_idk | oracle | 0.2 (0.0–0.6) | 0.0 (0.0–0.0) |
| non_english | all | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| truncated | all | 4.2 (3.0–5.5) | 0.0 (0.0–0.0) |
| rouge1 | all | 32.7 (32.0–33.3) | 35.6 (35.2–36.0) |
| rouge2 | all | 18.0 (17.4–18.7) | 15.0 (14.8–15.2) |
| rougeL | all | 23.1 (22.5–23.7) | 28.8 (28.4–29.1) |
| rougeL_oracle | oracle | 20.6 (20.0–21.3) | 24.1 (23.7–24.5) |
| rougeL_no_oracle | no_oracle | 33.0 (32.0–34.1) | 47.4 (47.1–47.8) |

## Pass marks (pre-registered)

| metric | mark | base | main30k |
|---|---|---|---|
| citation_validity | >0.95 | 100.0 clear pass | n/a (no quotes or citations): fail |
| quote_accuracy | >0.85 | 85.3 pass | n/a (no quotes or citations): fail |
| oracle_identification | >0.8 | 98.4 clear pass | 0.0 fail |
| idk_recall | >0.7 | 93.0 clear pass | 100.0 clear pass |
| rouge1 | >0.4 | 32.7 fail | 35.6 fail |
| rougeL | >0.35 | 23.1 fail | 28.8 fail |
| false_idk_rate | <0.1 | 3.5 clear pass | 100.0 fail |
| citation_presence | >0.6 | 98.4 clear pass | 0.0 fail |
| quote_then_idk | <0.1 | 0.2 clear pass | 0.0 clear pass |
| non_english | <0.01 | 0.0 clear pass | 0.0 clear pass |

## Paired differences (percentage points, 95% CI)


### main30k-base (primary)

| metric | diff |
|---|---|
| correct_behaviour | -74.6 (-76.0 to -73.2) |
| correct_behaviour_oracle | -95.0 (-96.5 to -93.4) |
| correct_behaviour_no_oracle | +7.0 (+3.5 to +10.5) |
| false_idk_rate | +96.5 (+95.1 to +97.8) |
| idk_recall | +7.0 (+3.5 to +10.5) |
| idk_precision_true | -66.9 (-71.0 to -62.7) |
| citation_presence | -98.4 (-99.1 to -97.5) |
| citation_presence_all | -82.5 (-83.8 to -81.2) |
| citation_validity | n/a |
| oracle_identification | -98.4 (-99.1 to -97.5) |
| distractor_citation | -2.2 (-3.4 to -1.2) |
| quote_presence | -79.8 (-82.5 to -77.0) |
| quote_accuracy | n/a |
| quote_accuracy_fuzzy | n/a |
| quote_from_oracle | -70.6 (-73.8 to -67.5) |
| quote_then_idk | -0.2 (-0.6 to +0.0) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | -4.2 (-5.5 to -3.0) |
| rouge1 | +2.9 (+2.1 to +3.9) |
| rouge2 | -3.1 (-3.8 to -2.3) |
| rougeL | +5.7 (+4.9 to +6.5) |
| rougeL_oracle | +3.5 (+2.6 to +4.4) |
| rougeL_no_oracle | +14.4 (+13.2 to +15.6) |
