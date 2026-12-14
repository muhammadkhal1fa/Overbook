# exp-0006 - Logistic Regression with PCA

## Summary

Required PCA arm. The 26 engineered features are encoded to a 251-259-column one-hot matrix, projected to ~39 principal components at 95% explained variance, and classified with the exp-0001 logistic regression. The reduction costs 0.0101 ROC-AUC out of fold, which is the expected result: the high-variance directions in this matrix are dominated by high-cardinality identifiers, not by class-separating structure.

## Configuration

- Model: `LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)`
- Reduction: `PCA(n_components=0.95, svd_solver="full", whiten=False)`
- Input: 15 numeric (median impute, `StandardScaler`) + 11 categorical (constant `"Unknown"` impute, one-hot, `min_frequency=20`)
- Reducer fitted per training fold inside the pipeline
- CV: 10-fold group-aware from `cv_fold`
- Threshold: F1-optimal on pooled OOF predictions
- Test set: evaluated once

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.8912 | 0.0104 |
| PR-AUC | 0.8733 | 0.0115 |
| Accuracy | 0.8032 | 0.0092 |
| Precision | 0.7483 | 0.0078 |
| Recall | 0.7962 | 0.0213 |
| F1 | 0.7714 | 0.0129 |

### Out-of-fold

Selected threshold: `0.386461`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.8911 |
| PR-AUC | 0.8724 |
| Accuracy | 0.8032 |
| Precision | 0.7484 |
| Recall | 0.7962 |
| F1 | 0.7716 |

### Test

| Metric | F1-optimal threshold | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.8870 | 0.8870 |
| PR-AUC | 0.8699 | 0.8699 |
| Accuracy | 0.7985 | 0.8084 |
| Precision | 0.7401 | 0.8181 |
| Recall | 0.7967 | 0.6951 |
| F1 | 0.7673 | 0.7516 |

Confusion matrix at the selected threshold:

```text
[[5547, 1388],
 [1009, 3953]]
```

## Reduction

| Fold | Components | Cumulative variance |
|---:|---:|---:|
| 0 | 39 | 95.25% |
| 1 | 39 | 95.26% |
| 2 | 39 | 95.26% |
| 3 | 39 | 95.25% |
| 4 | 39 | 95.26% |
| 5 | 39 | 95.26% |
| 6 | 38 | 95.02% |
| 7 | 39 | 95.25% |
| 8 | 39 | 95.26% |
| 9 | 39 | 95.22% |

## Comparison

| Metric | exp-0001 original | exp-0006 PCA 95% | Delta |
|---|---:|---:|---:|
| CV ROC-AUC | 0.9012 | 0.8912 | -0.0100 |
| Test ROC-AUC | 0.8910 | 0.8870 | -0.0040 |
| Test PR-AUC | 0.8740 | 0.8699 | -0.0041 |
| Test F1 | 0.7683 | 0.7673 | -0.0010 |

Cross-experiment analysis, including the component-count sweep and the explained-variance figure, is in `classification/reports/pca_lda.md`.

## Details

- Experiment record: `classification/experiments/exp-0006_logreg_pca/`
- Config: `classification/configs/classification/logreg_pca.yaml`
- Code: `classification/src/models/reduced_model.py`
- Artifacts: `classification/artifacts/experiments/exp-0006_logreg_pca/`
- Date: 2026-12-14

PCA is marked `active` as the required comparison; the deployed model remains the unreduced baseline.
