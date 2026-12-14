# exp-0005 - Ensemble OOF Stack

## Summary

Ensemble reaches a cross-validation ROC-AUC of 0.9439 (±0.0058) and a held-out test ROC-AUC of 0.9378 on the leak-free 26-feature set.

The F1-optimal out-of-fold threshold is `0.442958`. At that threshold test F1 is 0.8207; at a fixed 0.5 threshold it is 0.8182.

Selected ensemble: `mean_prob_cat_lgb` (mean_prob) over 14 candidates, combining catboost, lightgbm.

## Configuration

- Experiment: `exp-0005` (`exp-0005_ensemble_stack`)
- Base models: see `config.yaml` `base_models` and `candidates`
- CV: 10-fold group-aware from `cv_fold`
- Threshold: F1-optimal on pooled OOF predictions
- Test set: evaluated once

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
| Accuracy | 0.8515 | 0.8537 |
| Precision | 0.8265 | 0.8495 |
| Recall | 0.8150 | 0.7892 |
| F1 | 0.8207 | 0.8182 |

Confusion matrix at the selected threshold:

```text
[[ 6086,   849],
 [  918,  4044]]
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

- Experiment record: `classification/experiments/exp-0005_ensemble_stack/`
- Config: `classification/configs/classification/ensemble_stack.yaml`
- Artifacts: `classification/artifacts/experiments/exp-0005_ensemble_stack/`
- Date: 2026-12-11

Status: `active`.
