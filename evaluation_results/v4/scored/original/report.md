# eval11k report

Questions: 1000 (800 with oracle, 200 without). Missing predictions: {'base': 0, 'v3': 0, 'v4': 0}.

Values are % with 95% stratified-bootstrap CIs (ROUGE ×100).

| metric | stratum | base | v3 | v4 |
|---|---|---|---|---|
| correct_behaviour | all | 94.7 (93.3–96.0) | 100.0 (100.0–100.0) | 99.7 (99.3–100.0) |
| correct_behaviour_oracle | oracle | 94.9 (93.2–96.4) | 100.0 (100.0–100.0) | 99.8 (99.4–100.0) |
| correct_behaviour_no_oracle | no_oracle | 94.0 (90.5–97.0) | 100.0 (100.0–100.0) | 99.5 (98.5–100.0) |
| false_idk_rate | oracle | 4.4 (3.0–5.9) | 0.0 (0.0–0.0) | 0.2 (0.0–0.6) |
| idk_recall | no_oracle | 94.0 (90.5–97.0) | 100.0 (100.0–100.0) | 99.5 (98.5–100.0) |
| idk_precision_true | all | 84.3 (80.1–88.6) | 100.0 (100.0–100.0) | 99.0 (97.5–100.0) |
| citation_presence | oracle | 98.9 (98.1–99.6) | 100.0 (100.0–100.0) | 99.8 (99.4–100.0) |
| citation_presence_all | all | 83.3 (82.1–84.6) | 80.0 (80.0–80.0) | 79.9 (79.5–80.2) |
| citation_validity | all | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) |
| oracle_identification | oracle | 98.9 (98.1–99.6) | 100.0 (100.0–100.0) | 99.8 (99.4–100.0) |
| distractor_citation | oracle | 2.5 (1.5–3.6) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| quote_presence | oracle | 79.5 (76.5–82.2) | 100.0 (100.0–100.0) | 99.8 (99.4–100.0) |
| quote_accuracy | all | 86.3 (83.8–88.8) | 99.9 (99.7–100.0) | 99.8 (99.5–100.0) |
| quote_accuracy_fuzzy | all | 93.1 (91.3–94.7) | 99.9 (99.8–100.0) | 99.9 (99.8–100.0) |
| quote_from_oracle | oracle | 71.2 (68.1–74.4) | 99.9 (99.6–100.0) | 99.8 (99.4–100.0) |
| quote_then_idk | oracle | 0.4 (0.0–0.9) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| non_english | all | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| truncated | all | 3.8 (2.6–5.0) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| rouge1 | all | 32.9 (32.3–33.5) | 41.7 (40.8–42.6) | 41.8 (40.9–42.7) |
| rouge2 | all | 18.2 (17.5–18.8) | 25.0 (23.8–26.1) | 25.1 (23.9–26.2) |
| rougeL | all | 23.2 (22.7–23.8) | 34.9 (34.0–35.8) | 35.0 (34.1–36.0) |
| rougeL_oracle | oracle | 20.6 (20.0–21.3) | 31.7 (30.6–32.9) | 31.9 (30.8–33.1) |
| rougeL_no_oracle | no_oracle | 33.6 (32.6–34.6) | 47.4 (47.1–47.8) | 47.3 (46.8–47.8) |

## Pass marks (pre-registered)

| metric | mark | base | v3 | v4 |
|---|---|---|---|---|
| citation_validity | >0.95 | 100.0 clear pass | 100.0 clear pass | 100.0 clear pass |
| quote_accuracy | >0.85 | 86.3 pass | 99.9 clear pass | 99.8 clear pass |
| oracle_identification | >0.8 | 98.9 clear pass | 100.0 clear pass | 99.8 clear pass |
| idk_recall | >0.7 | 94.0 clear pass | 100.0 clear pass | 99.5 clear pass |
| rouge1 | >0.4 | 32.9 fail | 41.7 clear pass | 41.8 clear pass |
| rougeL | >0.35 | 23.2 fail | 34.9 fail | 35.0 pass |
| false_idk_rate | <0.1 | 4.4 clear pass | 0.0 clear pass | 0.2 clear pass |
| citation_presence | >0.6 | 98.9 clear pass | 100.0 clear pass | 99.8 clear pass |
| quote_then_idk | <0.1 | 0.4 clear pass | 0.0 clear pass | 0.0 clear pass |
| non_english | <0.01 | 0.0 clear pass | 0.0 clear pass | 0.0 clear pass |

## Paired differences (percentage points, 95% CI)


### v4-base (primary)

| metric | diff |
|---|---|
| correct_behaviour | +5.0 (+3.7 to +6.4) |
| correct_behaviour_oracle | +4.9 (+3.5 to +6.5) |
| correct_behaviour_no_oracle | +5.5 (+2.5 to +9.0) |
| false_idk_rate | -4.1 (-5.5 to -2.9) |
| idk_recall | +5.5 (+2.5 to +9.0) |
| idk_precision_true | +14.7 (+10.6 to +18.9) |
| citation_presence | +0.9 (+0.1 to +1.6) |
| citation_presence_all | -3.4 (-4.7 to -2.1) |
| citation_validity | +0.0 (+0.0 to +0.0) |
| oracle_identification | +0.9 (+0.1 to +1.6) |
| distractor_citation | -2.5 (-3.6 to -1.5) |
| quote_presence | +20.2 (+17.5 to +23.1) |
| quote_accuracy | +13.5 (+11.0 to +16.0) |
| quote_accuracy_fuzzy | +6.8 (+5.2 to +8.6) |
| quote_from_oracle | +28.5 (+25.4 to +31.6) |
| quote_then_idk | -0.4 (-0.9 to +0.0) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | -3.8 (-5.0 to -2.6) |
| rouge1 | +8.9 (+8.1 to +9.6) |
| rouge2 | +6.9 (+6.0 to +7.8) |
| rougeL | +11.8 (+11.0 to +12.5) |
| rougeL_oracle | +11.3 (+10.4 to +12.2) |
| rougeL_no_oracle | +13.7 (+12.5 to +14.9) |

### base-v3

| metric | diff |
|---|---|
| correct_behaviour | -5.3 (-6.7 to -4.0) |
| correct_behaviour_oracle | -5.1 (-6.8 to -3.6) |
| correct_behaviour_no_oracle | -6.0 (-9.5 to -3.0) |
| false_idk_rate | +4.4 (+3.0 to +5.9) |
| idk_recall | -6.0 (-9.5 to -3.0) |
| idk_precision_true | -15.7 (-19.9 to -11.4) |
| citation_presence | -1.1 (-1.9 to -0.4) |
| citation_presence_all | +3.3 (+2.1 to +4.6) |
| citation_validity | +0.0 (+0.0 to +0.0) |
| oracle_identification | -1.1 (-1.9 to -0.4) |
| distractor_citation | +2.5 (+1.5 to +3.6) |
| quote_presence | -20.5 (-23.5 to -17.8) |
| quote_accuracy | -13.6 (-16.1 to -11.1) |
| quote_accuracy_fuzzy | -6.8 (-8.6 to -5.2) |
| quote_from_oracle | -28.6 (-31.8 to -25.5) |
| quote_then_idk | +0.4 (+0.0 to +0.9) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | +3.8 (+2.6 to +5.0) |
| rouge1 | -8.8 (-9.5 to -8.0) |
| rouge2 | -6.8 (-7.7 to -6.0) |
| rougeL | -11.6 (-12.4 to -10.9) |
| rougeL_oracle | -11.1 (-11.9 to -10.2) |
| rougeL_no_oracle | -13.8 (-15.0 to -12.7) |

### v3-v4

| metric | diff |
|---|---|
| correct_behaviour | +0.3 (+0.0 to +0.7) |
| correct_behaviour_oracle | +0.2 (+0.0 to +0.6) |
| correct_behaviour_no_oracle | +0.5 (+0.0 to +1.5) |
| false_idk_rate | -0.2 (-0.6 to +0.0) |
| idk_recall | +0.5 (+0.0 to +1.5) |
| idk_precision_true | +1.0 (+0.0 to +2.5) |
| citation_presence | +0.2 (+0.0 to +0.6) |
| citation_presence_all | +0.1 (-0.2 to +0.5) |
| citation_validity | +0.0 (+0.0 to +0.0) |
| oracle_identification | +0.2 (+0.0 to +0.6) |
| distractor_citation | +0.0 (+0.0 to +0.0) |
| quote_presence | +0.2 (+0.0 to +0.6) |
| quote_accuracy | +0.1 (-0.0 to +0.2) |
| quote_accuracy_fuzzy | -0.0 (-0.0 to +0.0) |
| quote_from_oracle | +0.1 (-0.3 to +0.6) |
| quote_then_idk | +0.0 (+0.0 to +0.0) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | +0.0 (+0.0 to +0.0) |
| rouge1 | -0.1 (-0.5 to +0.3) |
| rouge2 | -0.1 (-0.7 to +0.5) |
| rougeL | -0.2 (-0.6 to +0.3) |
| rougeL_oracle | -0.2 (-0.8 to +0.4) |
| rougeL_no_oracle | +0.1 (-0.1 to +0.5) |
