# eval11k report

Questions: 1000 (800 with oracle, 200 without). Missing predictions: {'base': 0, 'v3': 0, 'v4': 0}.

Values are % with 95% stratified-bootstrap CIs (ROUGE ×100).

| metric | stratum | base | v3 | v4 |
|---|---|---|---|---|
| correct_behaviour | all | 94.6 (93.2–96.0) | 20.0 (20.0–20.0) | 99.8 (99.5–100.0) |
| correct_behaviour_oracle | oracle | 95.0 (93.4–96.5) | 0.0 (0.0–0.0) | 99.9 (99.6–100.0) |
| correct_behaviour_no_oracle | no_oracle | 93.0 (89.5–96.5) | 100.0 (100.0–100.0) | 99.5 (98.5–100.0) |
| false_idk_rate | oracle | 3.5 (2.2–4.9) | 100.0 (100.0–100.0) | 0.1 (0.0–0.4) |
| idk_recall | no_oracle | 93.0 (89.5–96.5) | 100.0 (100.0–100.0) | 99.5 (98.5–100.0) |
| idk_precision_true | all | 86.9 (82.7–91.0) | 20.0 (20.0–20.0) | 99.5 (98.5–100.0) |
| citation_presence | oracle | 98.4 (97.5–99.1) | 0.0 (0.0–0.0) | 99.9 (99.6–100.0) |
| citation_presence_all | all | 82.5 (81.2–83.8) | 0.0 (0.0–0.0) | 80.0 (79.7–80.3) |
| citation_validity | all | 100.0 (100.0–100.0) | n/a | 100.0 (100.0–100.0) |
| oracle_identification | oracle | 98.4 (97.5–99.1) | 0.0 (0.0–0.0) | 99.9 (99.6–100.0) |
| distractor_citation | oracle | 2.2 (1.2–3.4) | 0.0 (0.0–0.0) | 0.1 (0.0–0.4) |
| quote_presence | oracle | 79.8 (77.0–82.5) | 0.0 (0.0–0.0) | 99.9 (99.6–100.0) |
| quote_accuracy | all | 85.3 (82.4–88.0) | n/a | 99.8 (99.5–100.0) |
| quote_accuracy_fuzzy | all | 92.6 (90.7–94.4) | n/a | 99.9 (99.8–100.0) |
| quote_from_oracle | oracle | 70.6 (67.5–73.8) | 0.0 (0.0–0.0) | 99.8 (99.4–100.0) |
| quote_then_idk | oracle | 0.2 (0.0–0.6) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| non_english | all | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| truncated | all | 4.2 (3.0–5.5) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| rouge1 | all | 32.7 (32.0–33.3) | 35.6 (35.2–36.0) | 41.3 (40.4–42.2) |
| rouge2 | all | 18.0 (17.4–18.7) | 15.0 (14.8–15.2) | 23.0 (21.8–24.1) |
| rougeL | all | 23.1 (22.5–23.7) | 28.8 (28.4–29.1) | 34.5 (33.6–35.4) |
| rougeL_oracle | oracle | 20.6 (20.0–21.3) | 24.1 (23.7–24.5) | 31.3 (30.2–32.5) |
| rougeL_no_oracle | no_oracle | 33.0 (32.0–34.1) | 47.4 (47.1–47.8) | 47.1 (46.6–47.6) |

## Pass marks (pre-registered)

| metric | mark | base | v3 | v4 |
|---|---|---|---|---|
| citation_validity | >0.95 | 100.0 clear pass | n/a (no quotes or citations): fail | 100.0 clear pass |
| quote_accuracy | >0.85 | 85.3 pass | n/a (no quotes or citations): fail | 99.8 clear pass |
| oracle_identification | >0.8 | 98.4 clear pass | 0.0 fail | 99.9 clear pass |
| idk_recall | >0.7 | 93.0 clear pass | 100.0 clear pass | 99.5 clear pass |
| rouge1 | >0.4 | 32.7 fail | 35.6 fail | 41.3 clear pass |
| rougeL | >0.35 | 23.1 fail | 28.8 fail | 34.5 fail |
| false_idk_rate | <0.1 | 3.5 clear pass | 100.0 fail | 0.1 clear pass |
| citation_presence | >0.6 | 98.4 clear pass | 0.0 fail | 99.9 clear pass |
| quote_then_idk | <0.1 | 0.2 clear pass | 0.0 clear pass | 0.0 clear pass |
| non_english | <0.01 | 0.0 clear pass | 0.0 clear pass | 0.0 clear pass |

## Paired differences (percentage points, 95% CI)


### v4-base (primary)

| metric | diff |
|---|---|
| correct_behaviour | +5.2 (+3.9 to +6.7) |
| correct_behaviour_oracle | +4.9 (+3.4 to +6.4) |
| correct_behaviour_no_oracle | +6.5 (+3.0 to +10.5) |
| false_idk_rate | -3.4 (-4.8 to -2.2) |
| idk_recall | +6.5 (+3.0 to +10.5) |
| idk_precision_true | +12.6 (+8.5 to +16.7) |
| citation_presence | +1.5 (+0.6 to +2.5) |
| citation_presence_all | -2.5 (-3.8 to -1.2) |
| citation_validity | +0.0 (+0.0 to +0.0) |
| oracle_identification | +1.5 (+0.6 to +2.5) |
| distractor_citation | -2.1 (-3.2 to -1.2) |
| quote_presence | +20.1 (+17.4 to +22.9) |
| quote_accuracy | +14.5 (+11.8 to +17.4) |
| quote_accuracy_fuzzy | +7.3 (+5.6 to +9.2) |
| quote_from_oracle | +29.1 (+26.0 to +32.2) |
| quote_then_idk | -0.2 (-0.6 to +0.0) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | -4.2 (-5.5 to -3.0) |
| rouge1 | +8.6 (+7.9 to +9.4) |
| rouge2 | +4.9 (+4.0 to +5.8) |
| rougeL | +11.4 (+10.7 to +12.2) |
| rougeL_oracle | +10.7 (+9.8 to +11.6) |
| rougeL_no_oracle | +14.1 (+12.9 to +15.4) |

### base-v3

| metric | diff |
|---|---|
| correct_behaviour | +74.6 (+73.2 to +76.0) |
| correct_behaviour_oracle | +95.0 (+93.4 to +96.5) |
| correct_behaviour_no_oracle | -7.0 (-10.5 to -3.5) |
| false_idk_rate | -96.5 (-97.8 to -95.1) |
| idk_recall | -7.0 (-10.5 to -3.5) |
| idk_precision_true | +66.9 (+62.7 to +71.0) |
| citation_presence | +98.4 (+97.5 to +99.1) |
| citation_presence_all | +82.5 (+81.2 to +83.8) |
| citation_validity | n/a |
| oracle_identification | +98.4 (+97.5 to +99.1) |
| distractor_citation | +2.2 (+1.2 to +3.4) |
| quote_presence | +79.8 (+77.0 to +82.5) |
| quote_accuracy | n/a |
| quote_accuracy_fuzzy | n/a |
| quote_from_oracle | +70.6 (+67.5 to +73.8) |
| quote_then_idk | +0.2 (+0.0 to +0.6) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | +4.2 (+3.0 to +5.5) |
| rouge1 | -2.9 (-3.9 to -2.1) |
| rouge2 | +3.1 (+2.3 to +3.8) |
| rougeL | -5.7 (-6.5 to -4.9) |
| rougeL_oracle | -3.5 (-4.4 to -2.6) |
| rougeL_no_oracle | -14.4 (-15.6 to -13.2) |

### v3-v4

| metric | diff |
|---|---|
| correct_behaviour | -79.8 (-80.0 to -79.5) |
| correct_behaviour_oracle | -99.9 (-100.0 to -99.6) |
| correct_behaviour_no_oracle | +0.5 (+0.0 to +1.5) |
| false_idk_rate | +99.9 (+99.6 to +100.0) |
| idk_recall | +0.5 (+0.0 to +1.5) |
| idk_precision_true | -79.5 (-80.0 to -78.5) |
| citation_presence | -99.9 (-100.0 to -99.6) |
| citation_presence_all | -80.0 (-80.3 to -79.7) |
| citation_validity | n/a |
| oracle_identification | -99.9 (-100.0 to -99.6) |
| distractor_citation | -0.1 (-0.4 to +0.0) |
| quote_presence | -99.9 (-100.0 to -99.6) |
| quote_accuracy | n/a |
| quote_accuracy_fuzzy | n/a |
| quote_from_oracle | -99.8 (-100.0 to -99.4) |
| quote_then_idk | +0.0 (+0.0 to +0.0) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | +0.0 (+0.0 to +0.0) |
| rouge1 | -5.7 (-6.7 to -4.6) |
| rouge2 | -8.0 (-9.2 to -6.8) |
| rougeL | -5.7 (-6.8 to -4.7) |
| rougeL_oracle | -7.2 (-8.6 to -5.9) |
| rougeL_no_oracle | +0.3 (+0.0 to +0.7) |
