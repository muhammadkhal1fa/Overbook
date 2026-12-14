# exp-0008 - LightGBM with PCA

## Summary

Second required PCA arm. LightGBM is given the 95%-variance projection of the one-hot matrix and the same hyperparameters as exp-0003/exp-0007. The reduction costs 0.0142 ROC-AUC against the dense control, nearly three times the loss seen for logistic regression, because trees split on individual columns and PCA replaces them with rotated mixtures.

## Configuration

- Model: `LGBMClassifier(n_estimators=1000, learning_rate=0.05, num_leaves=63, min_child_samples=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, reg_lambda=1.0)`
- Reduction: `PCA(n_components=0.95, svd_solver="full")`, fitted per fold
- Input: dense one-hot, same preprocessing as exp-0006/exp-0007
- CV: 10-fold group-aware from `cv_fold`
- Threshold: F1-optimal on pooled OOF predictions
- Test set: evaluated once

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9277 | 0.0055 |
| PR-AUC | 0.9140 | 0.0063 |
| Accuracy | 0.8348 | 0.0080 |
| Precision | 0.7766 | 0.0103 |
| Recall | 0.8483 | 0.0118 |
| F1 | 0.8108 | 0.0090 |

### Out-of-fold

Selected threshold: `0.327535`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9278 |
| PR-AUC | 0.9141 |
| Accuracy | 0.8348 |
| Precision | 0.7765 |
| Recall | 0.8483 |
| F1 | 0.8108 |

### Test

| Metric | F1-optimal threshold | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9272 | 0.9272 |
| PR-AUC | 0.9143 | 0.9143 |
| Accuracy | 0.8381 | 0.8478 |
| Precision | 0.7812 | 0.8483 |
| Recall | 0.8499 | 0.7733 |
| F1 | 0.8141 | 0.8091 |

Confusion matrix at the selected threshold:

```text
[[5754, 1181],
 [ 745, 4217]]
```

## Reduction

Each fold retained 38-39 components (mean 38.9 ± 0.32) at 95.23% ± 0.07 pp cumulative variance.

## Comparison

| Metric | exp-0007 dense control | exp-0008 PCA | Delta |
|---|---:|---:|---:|
| CV ROC-AUC | 0.9420 | 0.9277 | -0.0143 |
| Test ROC-AUC | 0.9342 | 0.9272 | -0.0070 |
| Test PR-AUC | 0.9225 | 0.9143 | -0.0082 |
| Test F1 | 0.8196 | 0.8141 | -0.0055 |
| CV runtime | 38.67s | 57.77s | +19.10s |

Against native categorical exp-0003 the OOF gap is -0.0144, so the loss is attributable to PCA rather than to the encoding change. Cross-experiment analysis: `classification/reports/pca_lda.md`.

## Details

- Experiment record: `classification/experiments/exp-0008_lightgbm_pca/`
- Config: `classification/configs/classification/lightgbm_pca.yaml`
- Code: `classification/src/models/reduced_model.py`
- Artifacts: `classification/artifacts/experiments/exp-0008_lightgbm_pca/`
- Date: 2026-12-14

Marked `active` as the required comparison; native categorical handling is strictly better for this dataset.
