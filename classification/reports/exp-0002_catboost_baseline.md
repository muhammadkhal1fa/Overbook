# exp-0002 - CatBoost Baseline

## Summary

CatBoost reaches a cross-validation ROC-AUC of 0.9403 (±0.0051) and a held-out test ROC-AUC of 0.9356 on the leak-free 26-feature set.

The F1-optimal out-of-fold threshold is `0.404496`. At that threshold test F1 is 0.8180; at a fixed 0.5 threshold it is 0.8124.

## Configuration

- Experiment: `exp-0002` (`exp-0002_catboost_baseline`)
- Model: `catboost`
- `iterations`: `800`
- `learning_rate`: `0.05`
- `depth`: `6`
- `l2_leaf_reg`: `3.0`
- `loss_function`: `Logloss`
- `eval_metric`: `AUC`
- `random_seed`: `42`
- `thread_count`: `-1`
- `verbose`: `False`
- `allow_writing_files`: `False`
- Encoding: `native` (native categorical handling)
- CV: 10-fold group-aware from `cv_fold`
- Threshold: F1-optimal on pooled OOF predictions
- Test set: evaluated once

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9403 | 0.0051 |
| PR-AUC | 0.9284 | 0.0057 |
| Accuracy | 0.8569 | 0.0070 |
| Precision | 0.8144 | 0.0067 |
| Recall | 0.8511 | 0.0122 |
| F1 | 0.8323 | 0.0087 |

### Out-of-fold

Selected threshold: `0.404496`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9404 |
| PR-AUC | 0.9284 |
| Accuracy | 0.8569 |
| Precision | 0.8145 |
| Recall | 0.8511 |
| F1 | 0.8324 |

### Test

| Metric | F1-optimal threshold | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9356 | 0.9356 |
| PR-AUC | 0.9230 | 0.9230 |
| Accuracy | 0.8450 | 0.8490 |
| Precision | 0.8017 | 0.8429 |
| Recall | 0.8349 | 0.7840 |
| F1 | 0.8180 | 0.8124 |

Confusion matrix at the selected threshold:

```text
[[ 5910,  1025],
 [  819,  4143]]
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

- Experiment record: `classification/experiments/exp-0002_catboost_baseline/`
- Config: `classification/configs/classification/catboost_baseline.yaml`
- Artifacts: `classification/artifacts/experiments/exp-0002_catboost_baseline/`
- Date: 2026-12-11

Status: `active`.
