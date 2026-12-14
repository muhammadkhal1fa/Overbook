# exp-0013 - CatBoost Tuned

## Summary

CatBoost reaches a cross-validation ROC-AUC of 0.9427 (±0.0055) and a held-out test ROC-AUC of 0.9370 on the leak-free 26-feature set.

The F1-optimal out-of-fold threshold is `0.410854`. At that threshold test F1 is 0.8217; at a fixed 0.5 threshold it is 0.8229.

## Configuration

- Experiment: `exp-0013` (`exp-0013_catboost_tuned`)
- Model: `catboost`
- `allow_writing_files`: `False`
- `depth`: `8`
- `eval_metric`: `AUC`
- `iterations`: `1100`
- `l2_leaf_reg`: `6.247526840868995`
- `learning_rate`: `0.05232875695030008`
- `loss_function`: `Logloss`
- `random_seed`: `42`
- `thread_count`: `-1`
- `verbose`: `False`
- `bagging_temperature`: `0.5358893142953032`
- `border_count`: `128`
- `random_strength`: `1.4922365874357126`
- Encoding: `native` (native categorical handling)
- CV: 10-fold group-aware from `cv_fold`
- Threshold: F1-optimal on pooled OOF predictions
- Test set: evaluated once

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9427 | 0.0055 |
| PR-AUC | 0.9313 | 0.0059 |
| Accuracy | 0.8605 | 0.0077 |
| Precision | 0.8207 | 0.0075 |
| Recall | 0.8516 | 0.0133 |
| F1 | 0.8359 | 0.0097 |

### Out-of-fold

Selected threshold: `0.410854`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9427 |
| PR-AUC | 0.9313 |
| Accuracy | 0.8605 |
| Precision | 0.8207 |
| Recall | 0.8516 |
| F1 | 0.8359 |

### Test

| Metric | F1-optimal threshold | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9370 | 0.9370 |
| PR-AUC | 0.9244 | 0.9244 |
| Accuracy | 0.8496 | 0.8575 |
| Precision | 0.8127 | 0.8544 |
| Recall | 0.8309 | 0.7936 |
| F1 | 0.8217 | 0.8229 |

Confusion matrix at the selected threshold:

```text
[[ 5985,   950],
 [  839,  4123]]
```

## Comparison

| Experiment | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | CV time |
|---|---:|---:|---:|---:|---:|
| `exp-0002_catboost_baseline` | 0.9403 | 0.9356 | 0.9230 | 0.8180 | 547s |
| `exp-0013_catboost_tuned` | 0.9427 | 0.9370 | 0.9244 | 0.8217 | 1399s |
| `exp-0011_lightgbm_tuned` | 0.9446 | 0.9379 | 0.9261 | 0.8244 | 99s |

## Details

- Experiment record: `classification/experiments/exp-0013_catboost_tuned/`
- Config: `classification/configs/classification/catboost_tuned.yaml`
- Artifacts: `classification/artifacts/experiments/exp-0013_catboost_tuned/`
- Date: 2026-12-14

Status: `active`.
