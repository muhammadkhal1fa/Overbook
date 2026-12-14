# exp-0003 - LightGBM Baseline

## Summary

LightGBM reaches a cross-validation ROC-AUC of 0.9422 (±0.0066) and a held-out test ROC-AUC of 0.9339 on the leak-free 26-feature set.

The F1-optimal out-of-fold threshold is `0.412802`. At that threshold test F1 is 0.8181; at a fixed 0.5 threshold it is 0.8170.

## Configuration

- Experiment: `exp-0003` (`exp-0003_lightgbm_baseline`)
- Model: `lightgbm`
- `n_estimators`: `1000`
- `learning_rate`: `0.05`
- `num_leaves`: `63`
- `min_child_samples`: `50`
- `feature_fraction`: `0.8`
- `bagging_fraction`: `0.8`
- `bagging_freq`: `1`
- `reg_lambda`: `1.0`
- `random_state`: `42`
- `n_jobs`: `-1`
- `verbose`: `-1`
- Encoding: `native` (native categorical handling)
- CV: 10-fold group-aware from `cv_fold`
- Threshold: F1-optimal on pooled OOF predictions
- Test set: evaluated once

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9422 | 0.0066 |
| PR-AUC | 0.9312 | 0.0076 |
| Accuracy | 0.8605 | 0.0098 |
| Precision | 0.8245 | 0.0140 |
| Recall | 0.8460 | 0.0123 |
| F1 | 0.8351 | 0.0113 |

### Out-of-fold

Selected threshold: `0.412802`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9422 |
| PR-AUC | 0.9312 |
| Accuracy | 0.8605 |
| Precision | 0.8243 |
| Recall | 0.8460 |
| F1 | 0.8350 |

### Test

| Metric | F1-optimal threshold | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9339 | 0.9339 |
| PR-AUC | 0.9218 | 0.9218 |
| Accuracy | 0.8474 | 0.8523 |
| Precision | 0.8133 | 0.8454 |
| Recall | 0.8229 | 0.7904 |
| F1 | 0.8181 | 0.8170 |

Confusion matrix at the selected threshold:

```text
[[ 5998,   937],
 [  879,  4083]]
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

- Experiment record: `classification/experiments/exp-0003_lightgbm_baseline/`
- Config: `classification/configs/classification/lightgbm_baseline.yaml`
- Artifacts: `classification/artifacts/experiments/exp-0003_lightgbm_baseline/`
- Date: 2026-12-11

Status: `active`.
