# exp-0009 - Logistic Regression with LDA

## Summary

LDA arm of the dimensionality-reduction comparison. For a binary target LDA projects to one supervised component; a logistic regression is fitted on that score so the classifier family matches exp-0001/exp-0006. One discriminant dimension gets within 0.0054 OOF ROC-AUC of the full one-hot model and beats unsupervised PCA at 39 dimensions, which shows the class-relevant linear structure is low-rank and not aligned with the high-variance directions.

## Configuration

- Model: `LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)` on the LDA score
- Reduction: `LinearDiscriminantAnalysis(n_components=1, solver="svd")`, fitted per fold
- Input: dense one-hot, same preprocessing as exp-0006
- CV: 10-fold group-aware from `cv_fold`
- Threshold: F1-optimal on pooled OOF predictions
- Test set: evaluated once

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.8957 | 0.0085 |
| PR-AUC | 0.8735 | 0.0114 |
| Accuracy | 0.8063 | 0.0113 |
| Precision | 0.7430 | 0.0142 |
| Recall | 0.8194 | 0.0154 |
| F1 | 0.7793 | 0.0126 |

### Out-of-fold

Selected threshold: `0.367591`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.8958 |
| PR-AUC | 0.8728 |
| Accuracy | 0.8063 |
| Precision | 0.7428 |
| Recall | 0.8194 |
| F1 | 0.7793 |

### Test

| Metric | F1-optimal threshold | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.8918 | 0.8918 |
| PR-AUC | 0.8682 | 0.8682 |
| Accuracy | 0.7948 | 0.8040 |
| Precision | 0.7237 | 0.7885 |
| Recall | 0.8218 | 0.7243 |
| F1 | 0.7697 | 0.7550 |

Confusion matrix at the selected threshold:

```text
[[5378, 1557],
 [ 884, 4078]]
```

## Comparison

| Model | Dimensions | CV ROC-AUC | Test ROC-AUC |
|---|---:|---:|---:|
| exp-0001 original | 255 per fold | 0.9012 | 0.8910 |
| exp-0006 PCA 95% | 39 | 0.8912 | 0.8870 |
| exp-0009 LDA | 1 | 0.8957 | 0.8918 |

LDA's OOF gap to the original is -0.0054, smaller than the baseline's 0.0084 fold-to-fold spread. Selection stays on OOF, so the unreduced model remains preferred; the LDA result is evidence about signal rank, not a deployment recommendation.

Note: `LDA.explained_variance_ratio_` sums to 1.0 by construction because it describes retained discriminative directions. The `components_for_*` fields in `reduction_summary.csv` are not comparable with the PCA rows.

## Details

- Experiment record: `classification/experiments/exp-0009_logreg_lda/`
- Config: `classification/configs/classification/logreg_lda.yaml`
- Code: `classification/src/models/reduced_model.py`
- Artifacts: `classification/artifacts/experiments/exp-0009_logreg_lda/`
- Date: 2026-12-14

Marked `active` as the required LDA comparison.
