# exp-0001 - Logistic Regression Baseline

## Summary

Logistic Regression reaches a cross-validation ROC-AUC of 0.9012 (±0.0085) and a held-out test ROC-AUC of 0.8908 on the leak-free 26-feature set.

The F1-optimal out-of-fold threshold is `0.366691`. At that threshold test F1 is 0.7660; at a fixed 0.5 threshold it is 0.7625.

## Configuration

- Experiment: `exp-0001` (`exp-0001_logreg_baseline`)
- Model: `logistic_regression`
- `C`: `1.0`
- `solver`: `lbfgs`
- `max_iter`: `2000`
- `class_weight`: `None`
- `random_state`: `42`
- Encoding: `one_hot` (fitted per fold)
- CV: 10-fold group-aware from `cv_fold`
- Threshold: F1-optimal on pooled OOF predictions
- Test set: evaluated once

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9012 | 0.0085 |
| PR-AUC | 0.8821 | 0.0099 |
| Accuracy | 0.8100 | 0.0095 |
| Precision | 0.7481 | 0.0123 |
| Recall | 0.8216 | 0.0129 |
| F1 | 0.7831 | 0.0107 |

### Out-of-fold

Selected threshold: `0.366691`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9012 |
| PR-AUC | 0.8813 |
| Accuracy | 0.8100 |
| Precision | 0.7480 |
| Recall | 0.8216 |
| F1 | 0.7831 |

### Test

| Metric | F1-optimal threshold | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.8908 | 0.8908 |
| PR-AUC | 0.8738 | 0.8738 |
| Accuracy | 0.7929 | 0.8137 |
| Precision | 0.7243 | 0.8139 |
| Recall | 0.8128 | 0.7173 |
| F1 | 0.7660 | 0.7625 |

Confusion matrix at the selected threshold:

```text
[[ 5400,  1535],
 [  929,  4033]]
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

- Experiment record: `classification/experiments/exp-0001_logreg_baseline/`
- Config: `classification/configs/classification/logreg_baseline.yaml`
- Artifacts: `classification/artifacts/experiments/exp-0001_logreg_baseline/`
- Date: 2026-12-11

Status: `active`.
