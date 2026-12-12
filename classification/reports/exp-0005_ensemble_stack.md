# exp-0005 - CatBoost + LightGBM OOF Ensemble

## Summary

The best new experiment is an equal probability blend of CatBoost and LightGBM. It is the current best model on `split_v2`, improving test ROC-AUC from 0.9356 to 0.9378 over CatBoost.

## Selection

Fourteen ensemble candidates were evaluated on development OOF predictions only. The selected method is the equal probability average of CatBoost and LightGBM (`mean_prob_cat_lgb`). Test evaluation happened once after selection.

Top OOF candidates:

| Candidate | OOF ROC-AUC | OOF PR-AUC |
|---|---:|---:|
| CatBoost + LightGBM probability mean | 0.9439 | 0.9327 |
| CatBoost + LightGBM logit mean | 0.9438 | 0.9327 |
| CatBoost + LightGBM + XGBoost logistic stack | 0.9438 | 0.9327 |
| CatBoost + LightGBM + XGBoost probability mean | 0.9437 | 0.9325 |

The top candidates are nearly tied, so the ensemble gain should be treated as modest.

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9439 | 0.0058 |
| PR-AUC | 0.9327 | 0.0066 |
| Accuracy | 0.8639 | 0.0081 |
| Precision | 0.8384 | 0.0090 |
| Recall | 0.8346 | 0.0121 |
| F1 | 0.8365 | 0.0100 |

### Out-of-fold

Selected threshold: `0.442958`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9439 |
| PR-AUC | 0.9327 |
| Accuracy | 0.8639 |
| Precision | 0.8384 |
| Recall | 0.8346 |
| F1 | 0.8365 |

### Test

| Metric | F1-optimal threshold | Fixed 0.5 |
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

## Comparison

| Metric | CatBoost | LightGBM | XGBoost | Ensemble |
|---|---:|---:|---:|---:|
| CV ROC-AUC | 0.9403 | 0.9422 | 0.9414 | 0.9439 |
| Test ROC-AUC | 0.9356 | 0.9340 | 0.9344 | 0.9378 |
| Test PR-AUC | 0.9230 | 0.9219 | 0.9212 | 0.9252 |
| Test F1 | 0.8180 | 0.8182 | 0.8167 | 0.8208 |

The ensemble improves test ROC-AUC by 0.0022 over CatBoost, test PR-AUC by 0.0022, and test F1 by 0.0028. The OOF-to-test ROC-AUC gap is about 0.0061.

## Details

- Experiment record: `classification/experiments/exp-0005_ensemble_stack/`
- Config: `classification/configs/classification/ensemble_stack.yaml`
- Code: `classification/src/models/ensemble_stack.py`
- Artifacts: `classification/artifacts/experiments/exp-0005_ensemble_stack/`
- Candidate comparison: `classification/experiments/exp-0005_ensemble_stack/candidate_comparison.csv`
- Date: 2026-12-11

The ensemble is marked `active` as the current best test ROC-AUC model. CatBoost remains the best single model and the simpler deployment option.
