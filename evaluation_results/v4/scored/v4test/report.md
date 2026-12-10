# eval11k report

Questions: 10895 (8722 with oracle, 2173 without). Missing predictions: {'base': 0, 'v4': 0}.

Values are % with 95% stratified-bootstrap CIs (ROUGE ×100).

| metric | stratum | base | v4 |
|---|---|---|---|
| correct_behaviour | all | 93.5 (93.1–94.0) | 99.3 (99.2–99.5) |
| correct_behaviour_oracle | oracle | 95.6 (95.2–96.0) | 99.5 (99.3–99.6) |
| correct_behaviour_no_oracle | no_oracle | 85.2 (83.7–86.7) | 98.8 (98.3–99.2) |
| false_idk_rate | oracle | 3.8 (3.4–4.2) | 0.4 (0.3–0.6) |
| idk_recall | no_oracle | 85.2 (83.7–86.7) | 98.8 (98.3–99.2) |
| idk_precision_true | all | 84.9 (83.5–86.2) | 98.2 (97.7–98.8) |
| citation_presence | oracle | 99.2 (99.1–99.4) | 99.5 (99.4–99.7) |
| citation_presence_all | all | 86.6 (86.1–87.0) | 79.9 (79.8–80.1) |
| citation_validity | all | 100.0 (100.0–100.0) | 100.0 (100.0–100.0) |
| oracle_identification | oracle | 99.2 (99.0–99.4) | 99.5 (99.3–99.6) |
| distractor_citation | oracle | 2.9 (2.5–3.3) | 0.1 (0.0–0.1) |
| quote_presence | oracle | 79.6 (78.8–80.5) | 99.5 (99.3–99.6) |
| quote_accuracy | all | 86.0 (85.2–86.8) | 100.0 (100.0–100.0) |
| quote_accuracy_fuzzy | all | 93.1 (92.6–93.7) | 100.0 (100.0–100.0) |
| quote_from_oracle | oracle | 70.9 (69.9–71.8) | 99.4 (99.3–99.6) |
| quote_then_idk | oracle | 0.5 (0.4–0.6) | 0.0 (0.0–0.0) |
| non_english | all | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| truncated | all | 3.2 (2.9–3.5) | 0.0 (0.0–0.1) |
| rouge1 | all | 35.4 (35.2–35.6) | 84.7 (84.4–85.1) |
| rouge2 | all | 24.0 (23.8–24.2) | 81.0 (80.6–81.4) |
| rougeL | all | 29.9 (29.7–30.1) | 82.3 (81.9–82.7) |
| rougeL_oracle | oracle | 34.3 (34.0–34.5) | 78.2 (77.7–78.7) |
| rougeL_no_oracle | no_oracle | 12.5 (12.4–12.7) | 98.9 (98.4–99.3) |

## Pass marks (pre-registered)

| metric | mark | base | v4 |
|---|---|---|---|
| citation_validity | >0.95 | 100.0 clear pass | 100.0 clear pass |
| quote_accuracy | >0.85 | 86.0 clear pass | 100.0 clear pass |
| oracle_identification | >0.8 | 99.2 clear pass | 99.5 clear pass |
| idk_recall | >0.7 | 85.2 clear pass | 98.8 clear pass |
| rouge1 | >0.4 | 35.4 fail | 84.7 clear pass |
| rougeL | >0.35 | 29.9 fail | 82.3 clear pass |
| false_idk_rate | <0.1 | 3.8 clear pass | 0.4 clear pass |
| citation_presence | >0.6 | 99.2 clear pass | 99.5 clear pass |
| quote_then_idk | <0.1 | 0.5 clear pass | 0.0 clear pass |
| non_english | <0.01 | 0.0 clear pass | 0.0 clear pass |

## Paired differences (percentage points, 95% CI)


### v4-base (primary)

| metric | diff |
|---|---|
| correct_behaviour | +5.8 (+5.4 to +6.3) |
| correct_behaviour_oracle | +3.9 (+3.4 to +4.3) |
| correct_behaviour_no_oracle | +13.6 (+12.1 to +15.1) |
| false_idk_rate | -3.3 (-3.7 to -2.9) |
| idk_recall | +13.6 (+12.1 to +15.1) |
| idk_precision_true | +13.3 (+11.9 to +14.8) |
| citation_presence | +0.3 (+0.1 to +0.5) |
| citation_presence_all | -6.7 (-7.1 to -6.2) |
| citation_validity | +0.0 (+0.0 to +0.0) |
| oracle_identification | +0.3 (+0.0 to +0.5) |
| distractor_citation | -2.8 (-3.2 to -2.5) |
| quote_presence | +19.9 (+19.0 to +20.7) |
| quote_accuracy | +14.0 (+13.2 to +14.8) |
| quote_accuracy_fuzzy | +6.8 (+6.3 to +7.4) |
| quote_from_oracle | +28.6 (+27.6 to +29.5) |
| quote_then_idk | -0.5 (-0.6 to -0.4) |
| non_english | +0.0 (+0.0 to +0.0) |
| truncated | -3.1 (-3.5 to -2.8) |
| rouge1 | +49.3 (+49.0 to +49.7) |
| rouge2 | +57.0 (+56.6 to +57.4) |
| rougeL | +52.4 (+52.0 to +52.8) |
| rougeL_oracle | +43.9 (+43.5 to +44.4) |
| rougeL_no_oracle | +86.3 (+85.9 to +86.8) |
