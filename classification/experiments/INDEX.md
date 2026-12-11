# Classification Experiment Index

| ID | Date | Model | Variant | CV ROC-AUC | Test ROC-AUC | Status | Commit | Notes |
|---|---|---|---|---|---|---|---|---|
| exp-0001 | 2026-12-11 | Logistic Regression | baseline | 0.9012 ± 0.0084 | 0.8910 | active | cbeb679-dirty | 10-fold SGKF on split_v2; F1-optimal OOF threshold |
| exp-0002 | 2026-12-11 | CatBoost | baseline | 0.9403 ± 0.0051 | 0.9356 | active | 82cbb4b-dirty | Native categorical handling; current best model |

## Status values

- `active` - current or candidate model
- `abandoned` - intentionally stopped; reason recorded in `notes.md`
- `superseded` - replaced by a later experiment
