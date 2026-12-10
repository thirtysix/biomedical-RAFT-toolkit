# eval11k report

Questions: 1000 (500 with oracle, 500 without). Missing predictions: {'base': 0, 'v4': 0}.

Values are % with 95% stratified-bootstrap CIs (ROUGE ×100).

| metric | stratum | base | v4 |
|---|---|---|---|
| correct_behaviour | all | 77.2 (74.9–79.5) | 88.8 (86.9–90.7) |
| correct_behaviour_oracle | oracle | 96.2 (94.4–97.8) | 97.0 (95.4–98.4) |
| correct_behaviour_no_oracle | no_oracle | 58.2 (54.0–62.6) | 80.6 (77.2–84.0) |
| false_idk_rate | oracle | 2.2 (1.0–3.6) | 1.0 (0.2–2.0) |
| idk_recall | no_oracle | 58.2 (54.0–62.6) | 80.6 (77.2–84.0) |
| idk_precision_true | all | 96.4 (94.2–98.3) | 98.8 (97.6–99.8) |
| citation_presence | oracle | 98.8 (97.8–99.6) | 99.0 (98.0–99.8) |
| citation_presence_all | all | 83.3 (81.2–85.3) | 59.2 (57.4–61.0) |
| citation_validity | all | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) |
| oracle_identification | oracle | 98.4 (97.2–99.4) | 97.0 (95.4–98.4) |
| distractor_citation | oracle | 19.8 (16.4–23.4) | 2.0 (0.8–3.4) |
| quote_presence | oracle | 86.4 (83.4–89.2) | 99.0 (98.0–99.8) |
| quote_accuracy | all | 74.9 (71.1–78.6) | 100.0 (100.0–100.0) |
| quote_accuracy_fuzzy | all | 92.6 (90.7–94.4) | 100.0 (100.0–100.0) |
| quote_from_oracle | oracle | 70.8 (66.8–74.6) | 97.0 (95.4–98.4) |
| quote_then_idk | oracle | 0.4 (0.0–1.0) | 0.0 (0.0–0.0) |
| non_english | all | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| truncated | all | 6.3 (4.8–7.8) | 0.0 (0.0–0.0) |
| rouge1 | all | 25.1 (24.6–25.7) | 80.9 (79.1–82.7) |
| rouge2 | all | 15.3 (14.7–15.9) | 77.4 (75.3–79.5) |
| rougeL | all | 20.7 (20.1–21.2) | 79.2 (77.3–81.0) |
| rougeL_oracle | oracle | 32.3 (31.2–33.4) | 76.2 (74.2–78.2) |
| rougeL_no_oracle | no_oracle | 9.0 (8.7–9.3) | 82.1 (78.9–85.3) |

## Pass marks (pre-registered)

| metric | mark | base | v4 |
|---|---|---|---|
| citation_validity | >0.95 | 100.0 clear pass | 100.0 clear pass |
| quote_accuracy | >0.85 | 74.9 fail | 100.0 clear pass |
| oracle_identification | >0.8 | 98.4 clear pass | 97.0 clear pass |
| idk_recall | >0.7 | 58.2 fail | 80.6 clear pass |
| rouge1 | >0.4 | 25.1 fail | 80.9 clear pass |
| rougeL | >0.35 | 20.7 fail | 79.2 clear pass |
| false_idk_rate | <0.1 | 2.2 clear pass | 1.0 clear pass |
| citation_presence | >0.6 | 98.8 clear pass | 99.0 clear pass |
| quote_then_idk | <0.1 | 0.4 clear pass | 0.0 clear pass |
| non_english | <0.01 | 0.0 clear pass | 0.0 clear pass |

## Paired differences (percentage points, 95% CI)


### v4-base (primary)

| metric | diff |
|---|---|
| correct_behaviour | +11.6 (+9.0 to +14.1) |
| correct_behaviour_oracle | +0.8 (-1.4 to +2.8) |
| correct_behaviour_no_oracle | +22.4 (+17.8 to +26.8) |
| false_idk_rate | -1.2 (-2.6 to +0.2) |
| idk_recall | +22.4 (+17.8 to +26.8) |
| idk_precision_true | +2.4 (+0.3 to +4.7) |
| citation_presence | +0.2 (-1.0 to +1.4) |
| citation_presence_all | -24.1 (-26.4 to -21.8) |
| citation_validity | +0.0 (+0.0 to +0.0) |
| oracle_identification | -1.4 (-3.2 to +0.2) |
| distractor_citation | -17.8 (-21.2 to -14.4) |
| quote_presence | +12.6 (+9.6 to +15.6) |
| quote_accuracy | +25.1 (+21.4 to +28.9) |
| quote_accuracy_fuzzy | +7.4 (+5.6 to +9.3) |
| quote_from_oracle | +26.2 (+22.2 to +30.2) |
| quote_then_idk | -0.4 (-1.0 to +0.0) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | -6.3 (-7.8 to -4.8) |
| rouge1 | +55.8 (+54.0 to +57.5) |
| rouge2 | +62.1 (+60.1 to +64.1) |
| rougeL | +58.5 (+56.7 to +60.3) |
| rougeL_oracle | +43.9 (+42.1 to +45.7) |
| rougeL_no_oracle | +73.1 (+70.0 to +76.1) |
