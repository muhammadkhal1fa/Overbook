# exp-0004 - XGBoost Baseline

## Summary

XGBoost reaches a cross-validation ROC-AUC of 0.9411 (±0.0060) and a held-out test ROC-AUC of 0.9354 on the leak-free 26-feature set.

The F1-optimal out-of-fold threshold is `0.440941`. At that threshold test F1 is 0.8182; at a fixed 0.5 threshold it is 0.8189.

## Configuration

- Experiment: `exp-0004` (`exp-0004_xgboost_baseline`)
- Model: `xgboost`
- `n_estimators`: `1000`
- `learning_rate`: `0.03`
- `max_depth`: `6`
- `subsample`: `0.8`
- `colsample_bytree`: `0.8`
- `reg_lambda`: `1.0`
- `tree_method`: `hist`
- `enable_categorical`: `True`
- `max_cat_to_onehot`: `8`
- `random_state`: `42`
- `n_jobs`: `-1`
- `eval_metric`: `logloss`
- `verbosity`: `0`
- Encoding: `native` (native categorical handling)
- CV: 10-fold group-aware from `cv_fold`
- Threshold: F1-optimal on pooled OOF predictions
- Test set: evaluated once

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9411 | 0.0060 |
| PR-AUC | 0.9299 | 0.0065 |
| Accuracy | 0.8606 | 0.0078 |
| Precision | 0.8319 | 0.0096 |
| Recall | 0.8347 | 0.0109 |
| F1 | 0.8333 | 0.0095 |

### Out-of-fold

Selected threshold: `0.440941`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9411 |
| PR-AUC | 0.9298 |
| Accuracy | 0.8606 |
| Precision | 0.8319 |
| Recall | 0.8347 |
| F1 | 0.8333 |

### Test

| Metric | F1-optimal threshold | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9354 | 0.9354 |
| PR-AUC | 0.9226 | 0.9226 |
| Accuracy | 0.8496 | 0.8548 |
| Precision | 0.8250 | 0.8531 |
| Recall | 0.8116 | 0.7874 |
| F1 | 0.8182 | 0.8189 |

Confusion matrix at the selected threshold:

```text
[[ 6081,   854],
 [  935,  4027]]
```

## Comparison

| Experiment | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | CV time |
|---|---:|---:|---:|---:|---:|
| `exp-0001_logreg_baseline` | 0.9012 | 0.8908 | 0.8738 | 0.7660 | 28s |
| `exp-0002_catboost_baseline` | 0.9403 | 0.9356 | 0.9230 | 0.8180 | 547s |
| `exp-0003_lightgbm_baseline` | 0.9422 | 0.9339 | 0.9218 | 0.8181 | 88s |
| `exp-0004_xgboost_baseline` | 0.9411 | 0.9354 | 0.9226 | 0.8182 | 84s |
| `exp-0005_ensemble_stack` | 0.9439 | 0.9378 | 0.9252 | 0.8207 | — |

## Details

- Experiment record: `classification/experiments/exp-0004_xgboost_baseline/`
- Config: `classification/configs/classification/xgboost_baseline.yaml`
- Artifacts: `classification/artifacts/experiments/exp-0004_xgboost_baseline/`
- Date: 2026-12-11

Status: `active`.
