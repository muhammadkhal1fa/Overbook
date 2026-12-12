# Classification Experiment Index

| ID | Date | Model | Variant | CV ROC-AUC | Test ROC-AUC | Status | Commit | Notes |
|---|---|---|---|---|---|---|---|---|
| exp-0001 | 2026-12-11 | Logistic Regression | baseline | 0.9012 ± 0.0084 | 0.8910 | active | cbeb679-dirty | 10-fold SGKF on split_v2; F1-optimal OOF threshold |
| exp-0002 | 2026-12-11 | CatBoost | baseline | 0.9403 ± 0.0051 | 0.9356 | active | 82cbb4b-dirty | Native categorical handling; best single-model test ROC-AUC |
| exp-0003 | 2026-12-11 | LightGBM | baseline | 0.9422 ± 0.0066 | 0.9340 | active | 20a5fc4-dirty | Best CV ROC-AUC; fastest; native categorical handling |
| exp-0004 | 2026-12-11 | XGBoost | baseline | 0.9414 ± 0.0060 | 0.9344 | active | 20a5fc4-dirty | Competitive; native categorical handling; ensemble candidate |
| exp-0005 | 2026-12-11 | Ensemble | OOF stack | 0.9439 ± 0.0058 | 0.9378 | active | fe70b60-dirty | CatBoost + LightGBM probability mean; current best test ROC-AUC |

## Status values

- `active` - current or candidate model
- `abandoned` - intentionally stopped; reason recorded in `notes.md`
- `superseded` - replaced by a later experiment
