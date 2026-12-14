# exp-0007 - LightGBM Dense One-Hot Control

## Summary

Control arm for exp-0008. LightGBM normally consumes native categorical columns, which PCA cannot. This run uses the same dense one-hot matrix that the PCA arm needs, with no reduction, so the difference between exp-0007 and exp-0008 measures PCA alone. Against the native-categorical baseline (exp-0003) the encoding switch costs 0.0002 ROC-AUC, i.e. it is effectively free.

## Configuration

- Model: `LGBMClassifier(n_estimators=1000, learning_rate=0.05, num_leaves=63, min_child_samples=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, reg_lambda=1.0)`
- Reduction: none
- Input: dense one-hot, same preprocessing as exp-0006
- CV: 10-fold group-aware from `cv_fold`
- Threshold: F1-optimal on pooled OOF predictions
- Test set: evaluated once

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9420 | 0.0058 |
| PR-AUC | 0.9310 | 0.0061 |
| Accuracy | 0.8577 | 0.0086 |
| Precision | 0.8124 | 0.0097 |
| Recall | 0.8569 | 0.0132 |
| F1 | 0.8340 | 0.0103 |

### Out-of-fold

Selected threshold: `0.378758`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9420 |
| PR-AUC | 0.9310 |
| Accuracy | 0.8577 |
| Precision | 0.8124 |
| Recall | 0.8569 |
| F1 | 0.8341 |

### Test

| Metric | F1-optimal threshold | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9342 | 0.9342 |
| PR-AUC | 0.9225 | 0.9225 |
| Accuracy | 0.8466 | 0.8505 |
| Precision | 0.8043 | 0.8464 |
| Recall | 0.8356 | 0.7838 |
| F1 | 0.8196 | 0.8139 |

Confusion matrix at the selected threshold:

```text
[[5926, 1009],
 [ 816, 4146]]
```

## Comparison

| Metric | exp-0003 native | exp-0007 dense | Delta |
|---|---:|---:|---:|
| CV ROC-AUC | 0.9422 | 0.9420 | -0.0002 |
| Test ROC-AUC | 0.9340 | 0.9342 | +0.0001 |
| Test PR-AUC | 0.9219 | 0.9225 | +0.0006 |
| Test F1 | 0.8182 | 0.8196 | +0.0014 |
| CV runtime | 24.74s | 38.67s | +13.93s |

The one-hot path is 56% slower because the input is 251-259 dense columns instead of raw categoricals. Accuracy is unaffected.

## Details

- Experiment record: `classification/experiments/exp-0007_lightgbm_dense/`
- Config: `classification/configs/classification/lightgbm_dense.yaml`
- Code: `classification/src/models/reduced_model.py`
- Artifacts: `classification/artifacts/experiments/exp-0007_lightgbm_dense/`
- Date: 2026-12-14

Marked `active` as the reference row for the PCA comparison, not as a deployment candidate.
