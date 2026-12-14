# exp-0006 - Logistic Regression - PCA 95%

## Hypothesis and motivation

The brief asks for PCA applied to a prepared numeric representation of the input features, with an explained-variance justification and a comparison against the same model without reduction. Logistic regression is the natural first PCA arm: it already consumes the one-hot matrix, so replacing that matrix with principal components is a pure representation swap and the before/after difference is clean.

## Prediction point and feature set

- Prediction point: confirmation time
- Target: `IsCanceled`
- Development rows: 67,433
- Test rows: 11,897
- Input: all 26 non-leakage features (15 numeric, 11 categorical)

## Data cleaning and encoding

The preprocessor is unchanged from exp-0001 and is fitted per fold:

- Numeric: median imputation, `StandardScaler`
- Categorical: constant `"Unknown"` imputation, `OneHotEncoder(handle_unknown="ignore", min_frequency=20)`
- The one-hot output is cast to dense `float32` by `DenseTransformer`
- `PCA(n_components=0.95, svd_solver="full")` is fitted on that dense matrix inside the same pipeline

Encoded width is 251-259 columns per fold (267 on the full development set), because the one-hot vocabulary is rebuilt on each fold's training rows. The dummy block is dominated by `Agent` (99 levels), `Country` (66) and `Company` (30) at `min_frequency=20`.

## Model and hyperparameters

```text
Pipeline(
    preprocessor=ColumnTransformer(...),
    dense=DenseTransformer(),
    reduction=PCA(n_components=0.95, svd_solver="full", whiten=False),
    classifier=LogisticRegression(
        C=1.0, solver="lbfgs", max_iter=2000,
        class_weight=None, random_state=42,
    ),
)
```

The classifier hyperparameters are identical to exp-0001 so that the reduction is the only changed variable.

## Cross-validation protocol and metric

- 10-fold group-aware CV using the precomputed `cv_fold` column
- Primary metric: ROC-AUC on out-of-fold predictions
- Threshold: F1-optimal on pooled OOF predictions
- PCA is fitted once per fold on that fold's training rows only
- Test set evaluated once after threshold selection

## Results

### Explained variance

| Retained variance | Components (full development set) |
|---|---:|
| 80% | 17 |
| 90% | 26 |
| **95%** | **39** |
| 99% | 88 |

Per fold the reducer retained **38.9 ± 0.32** components (range 38-39), capturing **95.23% ± 0.07 pp** of variance. Full per-fold detail is in `reduction_summary.csv`.

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.8912 | 0.0104 |
| PR-AUC | 0.8733 | 0.0115 |
| Accuracy | 0.8032 | 0.0092 |
| Precision | 0.7483 | 0.0078 |
| Recall | 0.7962 | 0.0213 |
| F1 | 0.7714 | 0.0129 |

### Out-of-fold predictions

Selected F1-optimal threshold: `0.386461`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.8911 |
| PR-AUC | 0.8724 |
| Accuracy | 0.8032 |
| Precision | 0.7484 |
| Recall | 0.7962 |
| F1 | 0.7716 |

Confusion matrix at the selected threshold:

```text
[[31759,  7534],
 [ 5734, 22406]]
```

At the fixed 0.5 threshold, OOF accuracy is 0.8096 and F1 is 0.7528.

### Test set

| Metric | F1-optimal threshold (0.3865) | Fixed 0.5 |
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

### Comparison with the unreduced model

| Configuration | OOF ROC-AUC | Test ROC-AUC |
|---|---:|---:|
| exp-0001, original features | 0.9013 | 0.8910 |
| exp-0006, PCA 95% | 0.8911 | 0.8870 |
| Delta | -0.0101 | -0.0040 |

Custom component-count sweep (same folds, untuned logistic regression, `src.evaluation.pca_sensitivity`) confirms a diminishing-returns curve: 17 components 0.8525, 26 components 0.8754, 39 components 0.8911, 50 components 0.8944, 87 components 0.8971.

## Decision

Status: active

Reason: this is the required PCA arm. It is a clean, leakage-safe implementation and the honest result is a small AUC loss for an 85% reduction in width. The deployed model should stay unreduced; the PCA result is reported as a compression experiment, not as a performance win.

## Next steps

- Pair the loss with block-bootstrap confidence intervals so the 0.010 gap is quantified, not just observed.
- Tune `C` on the reduced representation to check whether regularization makes up part of the loss.
- Compare `whiten=True` as a sensitivity setting.

## Commit and date

- Date: 2026-12-14
- Commit at run time: `72fb7d8`
- Owner: Ali-Abdelgawad
