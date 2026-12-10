# eval11k report

Questions: 1000 (800 with oracle, 200 without). Missing predictions: {'base': 0, 'v4': 0}.

Values are % with 95% stratified-bootstrap CIs (ROUGE ×100).

| metric | stratum | base | v4 |
|---|---|---|---|
| correct_behaviour | all | 94.2 (92.7–95.6) | 99.5 (99.0–99.9) |
| correct_behaviour_oracle | oracle | 96.0 (94.6–97.2) | 99.6 (99.1–100.0) |
| correct_behaviour_no_oracle | no_oracle | 87.0 (82.0–91.5) | 99.0 (97.5–100.0) |
| false_idk_rate | oracle | 3.6 (2.4–5.0) | 0.4 (0.0–0.9) |
| idk_recall | no_oracle | 87.0 (82.0–91.5) | 99.0 (97.5–100.0) |
| idk_precision_true | all | 85.7 (81.3–90.2) | 98.5 (96.6–100.0) |
| citation_presence | oracle | 99.4 (98.8–99.9) | 99.6 (99.1–100.0) |
| citation_presence_all | all | 86.7 (85.3–88.1) | 79.9 (79.5–80.3) |
| citation_validity | all | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) |
| oracle_identification | oracle | 99.4 (98.8–99.9) | 99.6 (99.1–100.0) |
| distractor_citation | oracle | 3.0 (1.9–4.2) | 0.0 (0.0–0.0) |
| quote_presence | oracle | 79.5 (76.6–82.2) | 99.6 (99.1–100.0) |
| quote_accuracy | all | 85.7 (83.1–88.2) | 99.9 (99.7–100.0) |
| quote_accuracy_fuzzy | all | 91.3 (89.3–93.2) | 99.9 (99.8–100.0) |
| quote_from_oracle | oracle | 71.1 (68.0–74.2) | 99.6 (99.1–100.0) |
| quote_then_idk | oracle | 0.5 (0.1–1.0) | 0.0 (0.0–0.0) |
| non_english | all | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| truncated | all | 3.4 (2.3–4.5) | 0.0 (0.0–0.0) |
| rouge1 | all | 35.4 (34.8–36.1) | 85.4 (84.4–86.5) |
| rouge2 | all | 24.4 (23.7–25.1) | 81.6 (80.3–83.0) |
| rougeL | all | 30.1 (29.5–30.8) | 83.2 (82.0–84.4) |
| rougeL_oracle | oracle | 34.7 (33.8–35.5) | 79.2 (77.7–80.7) |
| rougeL_no_oracle | no_oracle | 12.0 (11.5–12.5) | 99.1 (97.7–100.0) |

## Pass marks (pre-registered)

| metric | mark | base | v4 |
|---|---|---|---|
| citation_validity | >0.95 | 100.0 clear pass | 100.0 clear pass |
| quote_accuracy | >0.85 | 85.7 pass | 99.9 clear pass |
| oracle_identification | >0.8 | 99.4 clear pass | 99.6 clear pass |
| idk_recall | >0.7 | 87.0 clear pass | 99.0 clear pass |
| rouge1 | >0.4 | 35.4 fail | 85.4 clear pass |
| rougeL | >0.35 | 30.1 fail | 83.2 clear pass |
| false_idk_rate | <0.1 | 3.6 clear pass | 0.4 clear pass |
| citation_presence | >0.6 | 99.4 clear pass | 99.6 clear pass |
| quote_then_idk | <0.1 | 0.5 clear pass | 0.0 clear pass |
| non_english | <0.01 | 0.0 clear pass | 0.0 clear pass |

## Paired differences (percentage points, 95% CI)


### v4-base (primary)

| metric | diff |
|---|---|
| correct_behaviour | +5.3 (+3.9 to +6.8) |
| correct_behaviour_oracle | +3.6 (+2.3 to +5.0) |
| correct_behaviour_no_oracle | +12.0 (+7.5 to +16.5) |
| false_idk_rate | -3.2 (-4.6 to -2.0) |
| idk_recall | +12.0 (+7.5 to +16.5) |
| idk_precision_true | +12.8 (+8.2 to +17.3) |
| citation_presence | +0.2 (-0.4 to +0.9) |
| citation_presence_all | -6.8 (-8.2 to -5.4) |
| citation_validity | +0.0 (+0.0 to +0.0) |
| oracle_identification | +0.2 (-0.4 to +0.9) |
| distractor_citation | -3.0 (-4.2 to -1.9) |
| quote_presence | +20.1 (+17.4 to +23.0) |
| quote_accuracy | +14.2 (+11.7 to +16.7) |
| quote_accuracy_fuzzy | +8.6 (+6.7 to +10.6) |
| quote_from_oracle | +28.5 (+25.4 to +31.6) |
| quote_then_idk | -0.5 (-1.0 to -0.1) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | -3.4 (-4.5 to -2.3) |
| rouge1 | +50.0 (+48.9 to +51.0) |
| rouge2 | +57.2 (+56.0 to +58.5) |
| rougeL | +53.0 (+51.9 to +54.2) |
| rougeL_oracle | +44.5 (+43.1 to +45.9) |
| rougeL_no_oracle | +87.1 (+85.7 to +88.2) |
