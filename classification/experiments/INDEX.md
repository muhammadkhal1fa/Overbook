# Classification Experiment Index

| ID | Date | Model | Variant | CV ROC-AUC | Test ROC-AUC | Status | Commit | Notes |
|---|---|---|---|---|---|---|---|---|
| exp-0001 | 2026-12-11 | Logistic Regression | baseline | 0.9012 +/- 0.0085 | 0.8908 | active | 10c2bd7-dirty | 10-fold SGKF on split_v2; F1-optimal OOF threshold; re-run on normalized categoricals |
| exp-0002 | 2026-12-11 | CatBoost | baseline | 0.9403 +/- 0.0051 | 0.9356 | active | 82cbb4b-dirty | Native categorical handling; best single-model test ROC-AUC at the time |
| exp-0003 | 2026-12-11 | LightGBM | baseline | 0.9422 +/- 0.0066 | 0.9339 | active | 10c2bd7-dirty | Best CV ROC-AUC; fastest; native categorical handling; invariant to normalization |
| exp-0004 | 2026-12-11 | XGBoost | baseline | 0.9411 +/- 0.0060 | 0.9354 | active | 10c2bd7-dirty | Native categorical handling; ensemble candidate; re-run on normalized categoricals |
| exp-0005 | 2026-12-11 | Ensemble | OOF stack | 0.9439 +/- 0.0058 | 0.9378 | active | 10c2bd7-dirty | CatBoost + LightGBM probability mean; strongest ensemble reference |
| exp-0006 | 2026-12-14 | Logistic Regression | PCA 95% | 0.8912 +/- 0.0104 | 0.8870 | active | 72fb7d8 | Required PCA arm; 38.9 +/- 0.32 components; -0.0101 OOF vs exp-0001 |
| exp-0007 | 2026-12-14 | LightGBM | dense control | 0.9420 +/- 0.0058 | 0.9342 | active | 72fb7d8 | Dense one-hot control for exp-0008; encoding costs -0.0002 vs native |
| exp-0008 | 2026-12-14 | LightGBM | PCA 95% | 0.9277 +/- 0.0055 | 0.9272 | active | 72fb7d8 | Required PCA arm; -0.0142 OOF vs dense control |
| exp-0009 | 2026-12-14 | Logistic Regression | LDA 1 | 0.8957 +/- 0.0085 | 0.8918 | active | 72fb7d8 | Required LDA arm; one supervised component, -0.0054 OOF vs exp-0001 |
| exp-0010 | 2026-12-14 | Logistic Regression | tuned | 0.9019 +/- 0.0089 | 0.8924 | active | cd4dd35-dirty | Optuna-tuned (C=0.513, balanced); negligible gain over exp-0001 |
| exp-0011 | 2026-12-14 | LightGBM | tuned | 0.9446 +/- 0.0063 | 0.9379 | selected | cd4dd35-dirty | Winner: best CV/OOF; test tied with exp-0005 (bootstrap delta +0.00012, CI crosses 0); simpler single model |
| exp-0012 | 2026-12-14 | XGBoost | tuned | 0.9429 +/- 0.0062 | 0.9358 | active | 872f35a-dirty | Optuna-tuned (60 trials); modest gain over exp-0004, below exp-0011/0005 |
| exp-0013 | 2026-12-14 | CatBoost | tuned | 0.9427 +/- 0.0055 | 0.9370 | active | 872f35a-dirty | Optuna-tuned (23 trials, exported from study.db); improves over exp-0002 but below exp-0011 |

## Status values

- ctive - current or candidate model
- bandoned - intentionally stopped; reason recorded in 
otes.md
- superseded - replaced by a later experiment
- selected - final chosen model for delivery
