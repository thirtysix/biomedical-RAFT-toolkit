# eval11k report

Questions: 1000 (800 with oracle, 200 without). Missing predictions: {'base': 0, 'v4': 0}.

Values are % with 95% stratified-bootstrap CIs (ROUGE ×100).

| metric | stratum | base | v4 |
|---|---|---|---|
| correct_behaviour | all | 90.1 (88.3–91.9) | 99.0 (98.3–99.5) |
| correct_behaviour_oracle | oracle | 95.0 (93.4–96.5) | 99.2 (98.6–99.8) |
| correct_behaviour_no_oracle | no_oracle | 70.5 (64.0–77.0) | 98.0 (96.0–99.5) |
| false_idk_rate | oracle | 4.6 (3.2–6.1) | 0.6 (0.1–1.2) |
| idk_recall | no_oracle | 70.5 (64.0–77.0) | 98.0 (96.0–99.5) |
| idk_precision_true | all | 79.2 (73.8–84.7) | 97.5 (95.2–99.5) |
| citation_presence | oracle | 99.5 (99.0–99.9) | 99.4 (98.8–99.9) |
| citation_presence_all | all | 90.0 (88.6–91.4) | 79.9 (79.3–80.5) |
| citation_validity | all | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) |
| oracle_identification | oracle | 99.2 (98.6–99.8) | 99.2 (98.6–99.8) |
| distractor_citation | oracle | 8.0 (6.1–9.9) | 0.1 (0.0–0.4) |
| quote_presence | oracle | 81.1 (78.4–83.8) | 99.4 (98.8–99.9) |
| quote_accuracy | all | 82.1 (79.2–84.9) | 99.9 (99.7–100.0) |
| quote_accuracy_fuzzy | all | 92.7 (90.9–94.5) | 99.9 (99.8–100.0) |
| quote_from_oracle | oracle | 69.2 (66.0–72.4) | 99.2 (98.6–99.8) |
| quote_then_idk | oracle | 0.5 (0.1–1.0) | 0.0 (0.0–0.0) |
| non_english | all | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| truncated | all | 5.0 (3.7–6.4) | 0.0 (0.0–0.0) |
| rouge1 | all | 34.4 (33.7–35.0) | 84.5 (83.3–85.6) |
| rouge2 | all | 23.4 (22.7–24.2) | 80.5 (79.1–81.9) |
| rougeL | all | 29.0 (28.3–29.7) | 82.1 (80.9–83.4) |
| rougeL_oracle | oracle | 33.5 (32.6–34.3) | 78.1 (76.6–79.7) |
| rougeL_no_oracle | no_oracle | 11.1 (10.6–11.6) | 98.1 (96.2–99.5) |

## Pass marks (pre-registered)

| metric | mark | base | v4 |
|---|---|---|---|
| citation_validity | >0.95 | 100.0 clear pass | 100.0 clear pass |
| quote_accuracy | >0.85 | 82.1 fail | 99.9 clear pass |
| oracle_identification | >0.8 | 99.2 clear pass | 99.2 clear pass |
| idk_recall | >0.7 | 70.5 pass | 98.0 clear pass |
| rouge1 | >0.4 | 34.4 fail | 84.5 clear pass |
| rougeL | >0.35 | 29.0 fail | 82.1 clear pass |
| false_idk_rate | <0.1 | 4.6 clear pass | 0.6 clear pass |
| citation_presence | >0.6 | 99.5 clear pass | 99.4 clear pass |
| quote_then_idk | <0.1 | 0.5 clear pass | 0.0 clear pass |
| non_english | <0.01 | 0.0 clear pass | 0.0 clear pass |

## Paired differences (percentage points, 95% CI)


### v4-base (primary)

| metric | diff |
|---|---|
| correct_behaviour | +8.9 (+7.1 to +10.7) |
| correct_behaviour_oracle | +4.3 (+2.7 to +5.9) |
| correct_behaviour_no_oracle | +27.5 (+21.0 to +34.0) |
| false_idk_rate | -4.0 (-5.5 to -2.6) |
| idk_recall | +27.5 (+21.0 to +34.0) |
| idk_precision_true | +18.3 (+12.9 to +23.7) |
| citation_presence | -0.1 (-0.8 to +0.5) |
| citation_presence_all | -10.1 (-11.6 to -8.6) |
| citation_validity | +0.0 (+0.0 to +0.0) |
| oracle_identification | +0.0 (-0.8 to +0.8) |
| distractor_citation | -7.9 (-9.8 to -6.0) |
| quote_presence | +18.2 (+15.6 to +21.0) |
| quote_accuracy | +17.7 (+14.9 to +20.6) |
| quote_accuracy_fuzzy | +7.2 (+5.4 to +9.0) |
| quote_from_oracle | +30.0 (+26.9 to +33.1) |
| quote_then_idk | -0.5 (-1.0 to -0.1) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | -5.0 (-6.4 to -3.7) |
| rouge1 | +50.1 (+49.0 to +51.2) |
| rouge2 | +57.1 (+55.8 to +58.4) |
| rougeL | +53.1 (+51.9 to +54.4) |
| rougeL_oracle | +44.7 (+43.2 to +46.1) |
| rougeL_no_oracle | +87.1 (+85.1 to +88.6) |
