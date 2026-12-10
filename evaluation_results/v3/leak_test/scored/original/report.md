# eval11k report

Questions: 1000 (800 with oracle, 200 without). Missing predictions: {'base': 0, 'main30k': 0}.

Values are % with 95% stratified-bootstrap CIs (ROUGE ×100).

| metric | stratum | base | main30k |
|---|---|---|---|
| correct_behaviour | all | 94.7 (93.3–96.0) | 100.0 (100.0–100.0) |
| correct_behaviour_oracle | oracle | 94.9 (93.2–96.4) | 100.0 (100.0–100.0) |
| correct_behaviour_no_oracle | no_oracle | 94.0 (90.5–97.0) | 100.0 (100.0–100.0) |
| false_idk_rate | oracle | 4.4 (3.0–5.9) | 0.0 (0.0–0.0) |
| idk_recall | no_oracle | 94.0 (90.5–97.0) | 100.0 (100.0–100.0) |
| idk_precision_true | all | 84.3 (80.1–88.6) | 100.0 (100.0–100.0) |
| citation_presence | oracle | 98.9 (98.1–99.6) | 100.0 (100.0–100.0) |
| citation_presence_all | all | 83.3 (82.1–84.6) | 80.0 (80.0–80.0) |
| citation_validity | all | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) |
| oracle_identification | oracle | 98.9 (98.1–99.6) | 100.0 (100.0–100.0) |
| distractor_citation | oracle | 2.5 (1.5–3.6) | 0.0 (0.0–0.0) |
| quote_presence | oracle | 79.5 (76.5–82.2) | 100.0 (100.0–100.0) |
| quote_accuracy | all | 86.3 (83.8–88.8) | 99.9 (99.7–100.0) |
| quote_accuracy_fuzzy | all | 93.1 (91.3–94.7) | 99.9 (99.8–100.0) |
| quote_from_oracle | oracle | 71.2 (68.1–74.4) | 99.9 (99.6–100.0) |
| quote_then_idk | oracle | 0.4 (0.0–0.9) | 0.0 (0.0–0.0) |
| non_english | all | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| truncated | all | 3.8 (2.6–5.0) | 0.0 (0.0–0.0) |
| rouge1 | all | 32.9 (32.3–33.5) | 41.7 (40.8–42.6) |
| rouge2 | all | 18.2 (17.5–18.8) | 25.0 (23.8–26.1) |
| rougeL | all | 23.2 (22.7–23.8) | 34.9 (34.0–35.8) |
| rougeL_oracle | oracle | 20.6 (20.0–21.3) | 31.7 (30.6–32.9) |
| rougeL_no_oracle | no_oracle | 33.6 (32.6–34.6) | 47.4 (47.1–47.8) |

## Pass marks (pre-registered)

| metric | mark | base | main30k |
|---|---|---|---|
| citation_validity | >0.95 | 100.0 clear pass | 100.0 clear pass |
| quote_accuracy | >0.85 | 86.3 pass | 99.9 clear pass |
| oracle_identification | >0.8 | 98.9 clear pass | 100.0 clear pass |
| idk_recall | >0.7 | 94.0 clear pass | 100.0 clear pass |
| rouge1 | >0.4 | 32.9 fail | 41.7 clear pass |
| rougeL | >0.35 | 23.2 fail | 34.9 fail |
| false_idk_rate | <0.1 | 4.4 clear pass | 0.0 clear pass |
| citation_presence | >0.6 | 98.9 clear pass | 100.0 clear pass |
| quote_then_idk | <0.1 | 0.4 clear pass | 0.0 clear pass |
| non_english | <0.01 | 0.0 clear pass | 0.0 clear pass |

## Paired differences (percentage points, 95% CI)


### main30k-base (primary)

| metric | diff |
|---|---|
| correct_behaviour | +5.3 (+4.0 to +6.7) |
| correct_behaviour_oracle | +5.1 (+3.6 to +6.8) |
| correct_behaviour_no_oracle | +6.0 (+3.0 to +9.5) |
| false_idk_rate | -4.4 (-5.9 to -3.0) |
| idk_recall | +6.0 (+3.0 to +9.5) |
| idk_precision_true | +15.7 (+11.4 to +19.9) |
| citation_presence | +1.1 (+0.4 to +1.9) |
| citation_presence_all | -3.3 (-4.6 to -2.1) |
| citation_validity | +0.0 (+0.0 to +0.0) |
| oracle_identification | +1.1 (+0.4 to +1.9) |
| distractor_citation | -2.5 (-3.6 to -1.5) |
| quote_presence | +20.5 (+17.8 to +23.5) |
| quote_accuracy | +13.6 (+11.1 to +16.1) |
| quote_accuracy_fuzzy | +6.8 (+5.2 to +8.6) |
| quote_from_oracle | +28.6 (+25.5 to +31.8) |
| quote_then_idk | -0.4 (-0.9 to +0.0) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | -3.8 (-5.0 to -2.6) |
| rouge1 | +8.8 (+8.0 to +9.5) |
| rouge2 | +6.8 (+6.0 to +7.7) |
| rougeL | +11.6 (+10.9 to +12.4) |
| rougeL_oracle | +11.1 (+10.2 to +11.9) |
| rougeL_no_oracle | +13.8 (+12.7 to +15.0) |
