# eval11k report

Questions: 1000 (800 with oracle, 200 without). Missing predictions: {'base': 0, 'v3': 0, 'v4': 0}.

Values are % with 95% stratified-bootstrap CIs (ROUGE ×100).

| metric | stratum | base | v3 | v4 |
|---|---|---|---|---|
| correct_behaviour | all | 95.7 (94.4–96.9) | 20.0 (20.0–20.0) | 99.7 (99.3–100.0) |
| correct_behaviour_oracle | oracle | 96.5 (95.1–97.8) | 0.0 (0.0–0.0) | 99.8 (99.4–100.0) |
| correct_behaviour_no_oracle | no_oracle | 92.5 (88.5–96.0) | 100.0 (100.0–100.0) | 99.5 (98.5–100.0) |
| false_idk_rate | oracle | 3.4 (2.2–4.6) | 99.6 (99.1–100.0) | 0.2 (0.0–0.6) |
| idk_recall | no_oracle | 92.5 (88.5–96.0) | 100.0 (100.0–100.0) | 99.5 (98.5–100.0) |
| idk_precision_true | all | 87.3 (83.2–91.3) | 20.1 (20.0–20.1) | 99.0 (97.5–100.0) |
| citation_presence | oracle | 99.8 (99.4–100.0) | 0.4 (0.0–0.9) | 99.8 (99.4–100.0) |
| citation_presence_all | all | 83.0 (82.0–84.1) | 0.3 (0.0–0.7) | 79.9 (79.5–80.2) |
| citation_validity | all | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) |
| oracle_identification | oracle | 99.6 (99.1–100.0) | 0.0 (0.0–0.0) | 99.8 (99.4–100.0) |
| distractor_citation | oracle | 2.6 (1.6–3.8) | 0.4 (0.0–0.9) | 0.0 (0.0–0.0) |
| quote_presence | oracle | 76.6 (73.6–79.5) | 0.4 (0.0–0.9) | 99.8 (99.4–100.0) |
| quote_accuracy | all | 85.3 (82.6–87.9) | 100.0 (100.0–100.0) | 99.9 (99.7–100.0) |
| quote_accuracy_fuzzy | all | 92.9 (91.1–94.7) | 100.0 (100.0–100.0) | 99.9 (99.8–100.0) |
| quote_from_oracle | oracle | 67.6 (64.4–70.9) | 0.1 (0.0–0.4) | 99.8 (99.4–100.0) |
| quote_then_idk | oracle | 0.4 (0.0–0.9) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| non_english | all | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| truncated | all | 3.3 (2.2–4.5) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| rouge1 | all | 32.8 (32.2–33.4) | 35.5 (35.1–35.9) | 41.3 (40.4–42.2) |
| rouge2 | all | 18.0 (17.4–18.7) | 14.9 (14.7–15.2) | 22.9 (21.7–24.0) |
| rougeL | all | 23.3 (22.7–23.8) | 28.7 (28.4–29.0) | 34.5 (33.6–35.4) |
| rougeL_oracle | oracle | 20.5 (19.9–21.2) | 24.1 (23.7–24.5) | 31.4 (30.3–32.6) |
| rougeL_no_oracle | no_oracle | 34.1 (33.0–35.1) | 47.4 (47.0–47.7) | 46.8 (46.2–47.2) |

## Pass marks (pre-registered)

| metric | mark | base | v3 | v4 |
|---|---|---|---|---|
| citation_validity | >0.95 | 100.0 clear pass | 100.0 clear pass | 100.0 clear pass |
| quote_accuracy | >0.85 | 85.3 pass | 100.0 clear pass | 99.9 clear pass |
| oracle_identification | >0.8 | 99.6 clear pass | 0.0 fail | 99.8 clear pass |
| idk_recall | >0.7 | 92.5 clear pass | 100.0 clear pass | 99.5 clear pass |
| rouge1 | >0.4 | 32.8 fail | 35.5 fail | 41.3 clear pass |
| rougeL | >0.35 | 23.3 fail | 28.7 fail | 34.5 fail |
| false_idk_rate | <0.1 | 3.4 clear pass | 99.6 fail | 0.2 clear pass |
| citation_presence | >0.6 | 99.8 clear pass | 0.4 fail | 99.8 clear pass |
| quote_then_idk | <0.1 | 0.4 clear pass | 0.0 clear pass | 0.0 clear pass |
| non_english | <0.01 | 0.0 clear pass | 0.0 clear pass | 0.0 clear pass |

## Paired differences (percentage points, 95% CI)


### v4-base (primary)

| metric | diff |
|---|---|
| correct_behaviour | +4.0 (+2.8 to +5.3) |
| correct_behaviour_oracle | +3.3 (+2.0 to +4.6) |
| correct_behaviour_no_oracle | +7.0 (+3.5 to +11.0) |
| false_idk_rate | -3.1 (-4.4 to -2.0) |
| idk_recall | +7.0 (+3.5 to +11.0) |
| idk_precision_true | +11.7 (+7.6 to +15.9) |
| citation_presence | +0.0 (-0.5 to +0.5) |
| citation_presence_all | -3.1 (-4.2 to -2.1) |
| citation_validity | +0.0 (+0.0 to +0.0) |
| oracle_identification | +0.1 (-0.4 to +0.7) |
| distractor_citation | -2.6 (-3.8 to -1.6) |
| quote_presence | +23.1 (+20.2 to +26.0) |
| quote_accuracy | +14.6 (+12.0 to +17.3) |
| quote_accuracy_fuzzy | +7.0 (+5.3 to +8.8) |
| quote_from_oracle | +32.1 (+28.9 to +35.4) |
| quote_then_idk | -0.4 (-0.9 to +0.0) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | -3.3 (-4.5 to -2.2) |
| rouge1 | +8.5 (+7.7 to +9.3) |
| rouge2 | +4.8 (+3.9 to +5.8) |
| rougeL | +11.2 (+10.5 to +12.0) |
| rougeL_oracle | +10.9 (+10.0 to +11.8) |
| rougeL_no_oracle | +12.7 (+11.5 to +13.9) |

### base-v3

| metric | diff |
|---|---|
| correct_behaviour | +75.7 (+74.4 to +76.9) |
| correct_behaviour_oracle | +96.5 (+95.1 to +97.8) |
| correct_behaviour_no_oracle | -7.5 (-11.5 to -4.0) |
| false_idk_rate | -96.2 (-97.5 to -94.9) |
| idk_recall | -7.5 (-11.5 to -4.0) |
| idk_precision_true | +67.2 (+63.1 to +71.2) |
| citation_presence | +99.4 (+98.8 to +99.9) |
| citation_presence_all | +82.7 (+81.6 to +83.8) |
| citation_validity | +0.0 (+0.0 to +0.0) |
| oracle_identification | +99.6 (+99.1 to +100.0) |
| distractor_citation | +2.2 (+1.2 to +3.4) |
| quote_presence | +76.2 (+73.2 to +79.1) |
| quote_accuracy | -14.7 (-17.4 to -12.1) |
| quote_accuracy_fuzzy | -7.1 (-8.9 to -5.3) |
| quote_from_oracle | +67.5 (+64.2 to +70.8) |
| quote_then_idk | +0.4 (+0.0 to +0.9) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | +3.3 (+2.2 to +4.5) |
| rouge1 | -2.7 (-3.6 to -1.8) |
| rouge2 | +3.1 (+2.3 to +3.8) |
| rougeL | -5.5 (-6.3 to -4.7) |
| rougeL_oracle | -3.5 (-4.4 to -2.6) |
| rougeL_no_oracle | -13.3 (-14.5 to -12.2) |

### v3-v4

| metric | diff |
|---|---|
| correct_behaviour | -79.7 (-80.0 to -79.3) |
| correct_behaviour_oracle | -99.8 (-100.0 to -99.4) |
| correct_behaviour_no_oracle | +0.5 (+0.0 to +1.5) |
| false_idk_rate | +99.4 (+98.8 to +99.9) |
| idk_recall | +0.5 (+0.0 to +1.5) |
| idk_precision_true | -78.9 (-80.0 to -77.5) |
| citation_presence | -99.4 (-99.9 to -98.8) |
| citation_presence_all | -79.6 (-80.0 to -79.1) |
| citation_validity | +0.0 (+0.0 to +0.0) |
| oracle_identification | -99.8 (-100.0 to -99.4) |
| distractor_citation | +0.4 (+0.0 to +0.9) |
| quote_presence | -99.4 (-99.9 to -98.8) |
| quote_accuracy | +0.1 (+0.0 to +0.3) |
| quote_accuracy_fuzzy | +0.1 (+0.0 to +0.2) |
| quote_from_oracle | -99.6 (-100.0 to -99.1) |
| quote_then_idk | +0.0 (+0.0 to +0.0) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | +0.0 (+0.0 to +0.0) |
| rouge1 | -5.8 (-6.9 to -4.7) |
| rouge2 | -7.9 (-9.2 to -6.7) |
| rougeL | -5.8 (-6.8 to -4.7) |
| rougeL_oracle | -7.4 (-8.7 to -6.1) |
| rougeL_no_oracle | +0.6 (+0.4 to +1.0) |
