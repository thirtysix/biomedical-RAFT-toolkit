# eval11k report

Questions: 789 (622 with oracle, 167 without). Missing predictions: {'base': 0, 'base_tunedB': 0, 'v4': 0}.

Values are % with 95% stratified-bootstrap CIs (ROUGE ×100).

| metric | stratum | base | base_tunedB | v4 |
|---|---|---|---|---|
| correct_behaviour | all | 80.2 (77.8–82.6) | 80.4 (78.3–82.4) | 95.8 (94.4–97.1) |
| correct_behaviour_oracle | oracle | 90.2 (87.8–92.4) | 94.1 (92.1–95.8) | 97.6 (96.3–98.7) |
| correct_behaviour_no_oracle | no_oracle | 43.1 (35.9–50.3) | 29.3 (22.8–36.5) | 89.2 (84.4–94.0) |
| false_idk_rate | oracle | 5.1 (3.5–6.9) | 0.5 (0.0–1.1) | 1.8 (0.8–2.9) |
| idk_recall | no_oracle | 43.1 (35.9–50.3) | 29.3 (22.8–36.5) | 89.2 (84.4–94.0) |
| idk_precision_true | all | 69.2 (61.2–77.5) | 94.2 (87.3–100.0) | 93.1 (89.2–96.7) |
| citation_presence | oracle | 98.6 (97.6–99.4) | 99.5 (98.9–100.0) | 98.2 (97.1–99.2) |
| citation_presence_all | all | 96.1 (94.7–97.3) | 99.5 (99.0–99.9) | 79.7 (78.5–81.0) |
| citation_validity | all | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) |
| oracle_identification | oracle | 95.2 (93.4–96.8) | 94.5 (92.8–96.1) | 97.6 (96.3–98.7) |
| distractor_citation | oracle | 51.3 (47.4–55.1) | 29.6 (26.0–33.3) | 0.6 (0.2–1.3) |
| quote_presence | oracle | 74.0 (70.6–77.3) | 78.5 (75.2–81.7) | 98.2 (97.1–99.2) |
| quote_accuracy | all | 68.8 (64.5–73.0) | 89.5 (86.9–91.9) | 99.8 (99.6–100.0) |
| quote_accuracy_fuzzy | all | 92.5 (90.5–94.3) | 93.4 (91.3–95.4) | 99.9 (99.7–100.0) |
| quote_from_oracle | oracle | 50.5 (46.5–54.5) | 66.9 (63.2–70.6) | 97.9 (96.8–99.0) |
| quote_then_idk | oracle | 1.0 (0.3–1.8) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| non_english | all | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| truncated | all | 17.7 (15.2–20.4) | 0.3 (0.0–0.6) | 0.0 (0.0–0.0) |
| rouge1 | all | 27.7 (27.0–28.5) | 39.4 (38.5–40.3) | 80.4 (78.8–82.0) |
| rouge2 | all | 17.1 (16.3–17.8) | 24.4 (23.3–25.6) | 76.1 (74.2–77.9) |
| rougeL | all | 21.7 (21.0–22.5) | 30.6 (29.6–31.6) | 78.1 (76.3–79.7) |
| rougeL_oracle | oracle | 25.5 (24.6–26.4) | 36.2 (35.0–37.5) | 74.8 (73.0–76.6) |
| rougeL_no_oracle | no_oracle | 7.6 (7.0–8.2) | 9.4 (8.7–10.2) | 90.1 (85.7–94.4) |

## Pass marks (pre-registered)

| metric | mark | base | base_tunedB | v4 |
|---|---|---|---|---|
| citation_validity | >0.95 | 100.0 clear pass | 100.0 clear pass | 100.0 clear pass |
| quote_accuracy | >0.85 | 68.8 fail | 89.5 clear pass | 99.8 clear pass |
| oracle_identification | >0.8 | 95.2 clear pass | 94.5 clear pass | 97.6 clear pass |
| idk_recall | >0.7 | 43.1 fail | 29.3 fail | 89.2 clear pass |
| rouge1 | >0.4 | 27.7 fail | 39.4 fail | 80.4 clear pass |
| rougeL | >0.35 | 21.7 fail | 30.6 fail | 78.1 clear pass |
| false_idk_rate | <0.1 | 5.1 clear pass | 0.5 clear pass | 1.8 clear pass |
| citation_presence | >0.6 | 98.6 clear pass | 99.5 clear pass | 98.2 clear pass |
| quote_then_idk | <0.1 | 1.0 clear pass | 0.0 clear pass | 0.0 clear pass |
| non_english | <0.01 | 0.0 clear pass | 0.0 clear pass | 0.0 clear pass |

## Paired differences (percentage points, 95% CI)


### v4-base (primary)

| metric | diff |
|---|---|
| correct_behaviour | +15.6 (+13.1 to +18.1) |
| correct_behaviour_oracle | +7.4 (+5.0 to +10.0) |
| correct_behaviour_no_oracle | +46.1 (+38.3 to +53.9) |
| false_idk_rate | -3.4 (-5.3 to -1.4) |
| idk_recall | +46.1 (+38.3 to +53.9) |
| idk_precision_true | +23.9 (+15.4 to +32.3) |
| citation_presence | -0.3 (-1.6 to +1.0) |
| citation_presence_all | -16.3 (-18.1 to -14.7) |
| citation_validity | +0.0 (+0.0 to +0.0) |
| oracle_identification | +2.4 (+0.5 to +4.3) |
| distractor_citation | -50.6 (-54.7 to -46.8) |
| quote_presence | +24.3 (+20.9 to +27.7) |
| quote_accuracy | +31.0 (+26.8 to +35.3) |
| quote_accuracy_fuzzy | +7.5 (+5.6 to +9.4) |
| quote_from_oracle | +47.4 (+43.4 to +51.4) |
| quote_then_idk | -1.0 (-1.8 to -0.3) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | -17.7 (-20.4 to -15.2) |
| rouge1 | +52.7 (+51.1 to +54.2) |
| rouge2 | +59.0 (+57.2 to +60.7) |
| rougeL | +56.3 (+54.7 to +58.0) |
| rougeL_oracle | +49.3 (+47.5 to +51.0) |
| rougeL_no_oracle | +82.5 (+78.2 to +86.6) |

### v4-base_tunedB (primary)

| metric | diff |
|---|---|
| correct_behaviour | +15.5 (+13.2 to +17.7) |
| correct_behaviour_oracle | +3.5 (+1.4 to +5.6) |
| correct_behaviour_no_oracle | +59.9 (+52.1 to +67.1) |
| false_idk_rate | +1.3 (+0.3 to +2.4) |
| idk_recall | +59.9 (+52.1 to +67.1) |
| idk_precision_true | -1.1 (-6.9 to +5.3) |
| citation_presence | -1.3 (-2.6 to -0.2) |
| citation_presence_all | -19.8 (-21.2 to -18.4) |
| citation_validity | +0.0 (+0.0 to +0.0) |
| oracle_identification | +3.1 (+1.0 to +5.1) |
| distractor_citation | -28.9 (-32.5 to -25.4) |
| quote_presence | +19.8 (+16.6 to +23.0) |
| quote_accuracy | +10.3 (+7.9 to +12.8) |
| quote_accuracy_fuzzy | +6.5 (+4.5 to +8.6) |
| quote_from_oracle | +31.0 (+27.3 to +34.7) |
| quote_then_idk | +0.0 (+0.0 to +0.0) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | -0.3 (-0.6 to +0.0) |
| rouge1 | +41.0 (+39.4 to +42.6) |
| rouge2 | +51.6 (+49.7 to +53.5) |
| rougeL | +47.5 (+45.8 to +49.2) |
| rougeL_oracle | +38.6 (+36.7 to +40.4) |
| rougeL_no_oracle | +80.7 (+76.3 to +84.7) |

### base-base_tunedB

| metric | diff |
|---|---|
| correct_behaviour | -0.1 (-2.7 to +2.4) |
| correct_behaviour_oracle | -3.9 (-6.4 to -1.3) |
| correct_behaviour_no_oracle | +13.8 (+6.6 to +21.0) |
| false_idk_rate | +4.7 (+3.1 to +6.4) |
| idk_recall | +13.8 (+6.6 to +21.0) |
| idk_precision_true | -25.0 (-34.1 to -16.0) |
| citation_presence | -1.0 (-2.1 to +0.2) |
| citation_presence_all | -3.4 (-4.8 to -2.2) |
| citation_validity | +0.0 (+0.0 to +0.0) |
| oracle_identification | +0.6 (-1.4 to +2.7) |
| distractor_citation | +21.7 (+18.3 to +25.2) |
| quote_presence | -4.5 (-8.8 to +0.0) |
| quote_accuracy | -20.7 (-25.5 to -16.0) |
| quote_accuracy_fuzzy | -0.9 (-3.7 to +1.9) |
| quote_from_oracle | -16.4 (-20.9 to -11.9) |
| quote_then_idk | +1.0 (+0.3 to +1.8) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | +17.5 (+14.8 to +20.2) |
| rouge1 | -11.7 (-12.3 to -11.0) |
| rouge2 | -7.4 (-8.2 to -6.6) |
| rougeL | -8.8 (-9.6 to -8.1) |
| rougeL_oracle | -10.7 (-11.6 to -9.8) |
| rougeL_no_oracle | -1.8 (-2.4 to -1.3) |
