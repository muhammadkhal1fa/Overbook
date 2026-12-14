# exp-0011 - LightGBM Tuned

## Summary

LightGBM reaches a cross-validation ROC-AUC of 0.9446 (±0.0063) and a held-out test ROC-AUC of 0.9379 on the leak-free 26-feature set.

The F1-optimal out-of-fold threshold is `0.416601`. At that threshold test F1 is 0.8244; at a fixed 0.5 threshold it is 0.8205.

## Configuration

- Experiment: `exp-0011` (`exp-0011_lightgbm_tuned`)
- Model: `lightgbm`
- `bagging_fraction`: `0.8789462580196821`
- `bagging_freq`: `1`
- `feature_fraction`: `0.6771606786575532`
- `learning_rate`: `0.022861938741166956`
- `min_child_samples`: `16`
- `n_estimators`: `800`
- `n_jobs`: `-1`
- `num_leaves`: `193`
- `random_state`: `42`
- `reg_lambda`: `0.45950556156377886`
- `verbose`: `-1`
- `reg_alpha`: `0.0016446644649558253`
- Encoding: `native` (native categorical handling)
- CV: 10-fold group-aware from `cv_fold`
- Threshold: F1-optimal on pooled OOF predictions
- Test set: evaluated once

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9446 | 0.0063 |
| PR-AUC | 0.9341 | 0.0068 |
| Accuracy | 0.8658 | 0.0088 |
| Precision | 0.8346 | 0.0105 |
| Recall | 0.8460 | 0.0119 |
| F1 | 0.8403 | 0.0105 |

### Out-of-fold

Selected threshold: `0.416601`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9446 |
| PR-AUC | 0.9341 |
| Accuracy | 0.8658 |
| Precision | 0.8346 |
| Recall | 0.8460 |
| F1 | 0.8403 |

### Test

| Metric | F1-optimal threshold | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9379 | 0.9379 |
| PR-AUC | 0.9261 | 0.9261 |
| Accuracy | 0.8528 | 0.8556 |
| Precision | 0.8204 | 0.8520 |
| Recall | 0.8285 | 0.7912 |
| F1 | 0.8244 | 0.8205 |

Confusion matrix at the selected threshold:

```text
[[ 6035,   900],
 [  851,  4111]]
```

## Comparison

| Experiment | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | CV time |
|---|---:|---:|---:|---:|---:|
| `exp-0003_lightgbm_baseline` | 0.9422 | 0.9339 | 0.9218 | 0.8181 | 88s |
| `exp-0005_ensemble_stack` | 0.9439 | 0.9378 | 0.9252 | 0.8207 | — |
| `exp-0011_lightgbm_tuned` | 0.9446 | 0.9379 | 0.9261 | 0.8244 | 99s |

## Details

- Experiment record: `classification/experiments/exp-0011_lightgbm_tuned/`
- Config: `classification/configs/classification/lightgbm_tuned.yaml`
- Artifacts: `classification/artifacts/experiments/exp-0011_lightgbm_tuned/`
- Date: 2026-12-14

Status: `active`.
