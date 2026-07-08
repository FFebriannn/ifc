# ICO Model Audit Todo

## Done
- [x] Deduplicate dataset: 12,380 raw rows -> 539 unique rows.
- [x] Keep raw `ico.csv` unchanged.
- [x] Clean noisy `role_of_token`, `category`, and `token_type` values.
- [x] Normalize category aliases such as `DEX` -> `Exchange`, `Market` -> `Marketplace`, and `Blockchain Platform` -> `Platform`.
- [x] Finalize dashboard feature contract: 19 active features.
- [x] Retrain baseline and dashboard models separately.
- [x] Activate dashboard model artifacts for the web app.
- [x] Use `Funding Confidence` wording instead of absolute funding probability.
- [x] Save audit files: `data_quality_report.json`, `category_cleaning_audit.csv`, and `project_duplicate_audit.csv`.

## Current Model
- Active profile: dashboard
- Dashboard model: Gradient Boosting
- Baseline model: Extra Trees
- Dashboard threshold: 0.47
- Dashboard F1 Macro: 0.500
- Dashboard AUC ROC: 0.577
- Dashboard Pending Recall: 0.389

## Remaining Risks
- [ ] Replace proxy target with verified ICO outcome data if available.
- [ ] Add more real negative/Pending examples; synthetic rows are only a guardrail.
- [ ] Revalidate metrics when new rows are added because deduplicated data is small.
