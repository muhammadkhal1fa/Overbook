# exp-0005 - Ensemble - OOF Stack

## Hypothesis and motivation

CatBoost, LightGBM, and XGBoost are within a small range of each other on `split_v2`. Blending their out-of-fold probabilities should reduce model-specific variance and may improve ranking performance without retraining the base models. The goal is to test several simple OOF blends and a logistic meta-model, select using development OOF metrics only, then evaluate the selected ensemble once on the test set.

## Data and base models

- Prediction point: confirmation time
- Target: `IsCanceled`
- Development rows: 67,433
- Test rows: 11,897
- Base OOF and test predictions are loaded from:
  - `exp-0001_logreg_baseline`
  - `exp-0002_catboost_baseline`
  - `exp-0003_lightgbm_baseline`
  - `exp-0004_xgboost_baseline`
- Row, group, target, and fold alignment were verified across all base prediction files.
- The four base models use the same 10-fold `cv_fold` assignments and the same `split_v2` test set.

## Ensemble candidates

Fourteen candidates were compared on development OOF predictions:

- Equal probability average for the three GBDTs
- Equal logit average for the three GBDTs
- Logistic stacker on probabilities and on logits for the three GBDTs
- Equal probability/logit averages for CatBoost+LightGBM, CatBoost+XGBoost, and LightGBM+XGBoost
- Equal probability/logit averages and logistic stackers including logistic regression as a fourth base model

Logistic stacker candidates use the same 10 folds for meta-level cross-fitting. Equal-average candidates have no fitted parameters. Test predictions are loaded for alignment checks but are not evaluated until after the candidate is selected.

## Selection results

Top candidates by OOF ROC-AUC:

| Candidate | Models | OOF ROC-AUC | OOF PR-AUC | OOF F1 |
|---|---|---:|---:|---:|
| `mean_prob_cat_lgb` | CatBoost + LightGBM | 0.9439 | 0.9327 | 0.8365 |
| `mean_logit_cat_lgb` | CatBoost + LightGBM | 0.9438 | 0.9327 | 0.8366 |
| `logistic_logit_cat_lgb_xgb` | CatBoost + LightGBM + XGBoost | 0.9438 | 0.9327 | 0.8367 |
| `logistic_logit_all4` | Logistic + CatBoost + LightGBM + XGBoost | 0.9438 | 0.9326 | 0.8367 |
| `mean_prob_cat_lgb_xgb` | CatBoost + LightGBM + XGBoost | 0.9437 | 0.9325 | 0.8368 |
| `logistic_prob_cat_lgb_xgb` | CatBoost + LightGBM + XGBoost | 0.9436 | 0.9324 | 0.8363 |

Selected candidate: `mean_prob_cat_lgb`, the equal probability average of CatBoost and LightGBM. The top candidates are separated by less than 0.0002 OOF ROC-AUC, so the selection is close.

Full comparison: `candidate_comparison.csv`.

## Cross-validation results for the selected ensemble

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9439 | 0.0058 |
| PR-AUC | 0.9327 | 0.0066 |
| Accuracy | 0.8639 | 0.0081 |
| Precision | 0.8384 | 0.0090 |
| Recall | 0.8346 | 0.0121 |
| F1 | 0.8365 | 0.0100 |

Per-fold ROC-AUC ranged from 0.9319 to 0.9518. Full details are in `cv_results.csv`.

## Out-of-fold results

Selected F1-optimal threshold: `0.442958`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9439 |
| PR-AUC | 0.9327 |
| Accuracy | 0.8639 |
| Precision | 0.8384 |
| Recall | 0.8346 |
| F1 | 0.8365 |

Confusion matrix at the selected threshold:

```text
[[34765,  4528],
 [ 4653, 23487]]
```

At the fixed 0.5 threshold, OOF accuracy is 0.8640 and F1 is 0.8318.

## Test results

| Metric | F1-optimal threshold (0.4430) | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9378 | 0.9378 |
| PR-AUC | 0.9252 | 0.9252 |
| Accuracy | 0.8516 | 0.8537 |
| Precision | 0.8267 | 0.8495 |
| Recall | 0.8150 | 0.7892 |
| F1 | 0.8208 | 0.8182 |

Confusion matrix at the selected threshold:

```text
[[6087,  848],
 [ 918, 4044]]
```

The OOF-to-test ROC-AUC gap is about 0.0061.

## Comparison with base models

| Metric | CatBoost | LightGBM | XGBoost | Ensemble |
|---|---:|---:|---:|---:|
| CV ROC-AUC | 0.9403 | 0.9422 | 0.9414 | 0.9439 |
| Test ROC-AUC | 0.9356 | 0.9340 | 0.9344 | 0.9378 |
| Test PR-AUC | 0.9230 | 0.9219 | 0.9212 | 0.9252 |
| Test F1 | 0.8180 | 0.8182 | 0.8167 | 0.8208 |

The ensemble improves test ROC-AUC by 0.0022 over CatBoost, test PR-AUC by 0.0022, and test F1 by 0.0028. The gain is real but modest. CatBoost remains the best single model.

## Decision

Status: active

Reason: the CatBoost+LightGBM probability blend is the current best test ROC-AUC model at 0.9378. The improvement over CatBoost is +0.0022, so the ensemble is worth keeping as the benchmark, but the simpler CatBoost model remains a strong deployment alternative.

## Limitations and next steps

- Candidate selection used OOF ROC-AUC; the top few candidates are nearly tied.
- Base OOF predictions come from the same folds, so meta-level estimates can be slightly optimistic.
- The test set was evaluated once for the selected ensemble only.
- Next: try constrained weight optimization or a nested stacking protocol.
- Next: tune CatBoost and LightGBM before rebuilding the blend.

## Commit and date

- Date: 2026-12-11
- Commit at run time: `fe70b60-dirty` (ensemble script and metadata uncommitted)
- Shipped in commit: `a4edac9` (`exp(classification): add exp-0005 catboost+lightgbm ensemble`)
- Owner: Ali-Abdelgawad
