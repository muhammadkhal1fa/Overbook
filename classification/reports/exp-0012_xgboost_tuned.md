# exp-0012 - XGBoost Tuned

## Summary

XGBoost reaches a cross-validation ROC-AUC of 0.9429 (±0.0062) and a held-out test ROC-AUC of 0.9358 on the leak-free 26-feature set.

The F1-optimal out-of-fold threshold is `0.431552`. At that threshold test F1 is 0.8219; at a fixed 0.5 threshold it is 0.8194.

## Configuration

- Experiment: `exp-0012` (`exp-0012_xgboost_tuned`)
- Model: `xgboost`
- `colsample_bytree`: `0.9438282803372388`
- `enable_categorical`: `True`
- `eval_metric`: `logloss`
- `learning_rate`: `0.02311236006597519`
- `max_cat_to_onehot`: `8`
- `max_depth`: `8`
- `n_estimators`: `900`
- `n_jobs`: `-1`
- `random_state`: `42`
- `reg_lambda`: `0.01100885902221962`
- `subsample`: `0.8892025984462706`
- `tree_method`: `hist`
- `verbosity`: `0`
- `min_child_weight`: `1.9508269189219392`
- `reg_alpha`: `0.046129504727390615`
- `gamma`: `0.31984852362225963`
- Encoding: `native` (native categorical handling)
- CV: 10-fold group-aware from `cv_fold`
- Threshold: F1-optimal on pooled OOF predictions
- Test set: evaluated once

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9429 | 0.0062 |
| PR-AUC | 0.9316 | 0.0071 |
| Accuracy | 0.8629 | 0.0079 |
| Precision | 0.8310 | 0.0104 |
| Recall | 0.8430 | 0.0119 |
| F1 | 0.8369 | 0.0094 |

### Out-of-fold

Selected threshold: `0.431552`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9429 |
| PR-AUC | 0.9316 |
| Accuracy | 0.8629 |
| Precision | 0.8309 |
| Recall | 0.8430 |
| F1 | 0.8369 |

### Test

| Metric | F1-optimal threshold | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9358 | 0.9358 |
| PR-AUC | 0.9237 | 0.9237 |
| Accuracy | 0.8521 | 0.8549 |
| Precision | 0.8253 | 0.8522 |
| Recall | 0.8186 | 0.7890 |
| F1 | 0.8219 | 0.8194 |

Confusion matrix at the selected threshold:

```text
[[ 6075,   860],
 [  900,  4062]]
```

## Comparison

| Experiment | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | CV time |
|---|---:|---:|---:|---:|---:|
| `exp-0004_xgboost_baseline` | 0.9411 | 0.9354 | 0.9226 | 0.8182 | 84s |
| `exp-0012_xgboost_tuned` | 0.9429 | 0.9358 | 0.9237 | 0.8219 | 61s |
| `exp-0011_lightgbm_tuned` | 0.9446 | 0.9379 | 0.9261 | 0.8244 | 99s |

## Details

- Experiment record: `classification/experiments/exp-0012_xgboost_tuned/`
- Config: `classification/configs/classification/xgboost_tuned.yaml`
- Artifacts: `classification/artifacts/experiments/exp-0012_xgboost_tuned/`
- Date: 2026-12-14

Status: `active`.
