# exp-0009 - Logistic Regression - LDA 1 Component

## Hypothesis and motivation

The brief asks for the dimensionality-reduction comparison to include LDA alongside PCA. For a binary target LDA projects to a single supervised component. Because it uses the labels when choosing the projection, it should preserve more class-relevant signal per dimension than unsupervised PCA; the question is whether one dimension is enough to stay close to the unreduced logistic regression.

## Prediction point and feature set

- Prediction point: confirmation time
- Target: `IsCanceled`
- Development rows: 67,433
- Test rows: 11,897
- Input: all 26 non-leakage features (15 numeric, 11 categorical)

## Data cleaning and encoding

- Numeric: median imputation, `StandardScaler`
- Categorical: constant `"Unknown"` imputation, `OneHotEncoder(handle_unknown="ignore", min_frequency=20)`
- One-hot output cast to dense `float32`
- `LinearDiscriminantAnalysis(n_components=1, solver="svd")` fitted per fold
- A logistic regression is fitted on the single discriminant score so the classifier family matches exp-0001/exp-0006

## Model and hyperparameters

```text
Pipeline(
    preprocessor=ColumnTransformer(...),
    dense=DenseTransformer(),
    reduction=LinearDiscriminantAnalysis(n_components=1, solver="svd"),
    classifier=LogisticRegression(
        C=1.0, solver="lbfgs", max_iter=2000,
        class_weight=None, random_state=42,
    ),
)
```

Note: `LDA.explained_variance_ratio_` sums to 1.0 by construction because it describes the retained discriminative directions, not the total feature variance. The `components_for_*` fields in `reduction_summary.csv` are therefore not comparable with the PCA rows; only `n_components` is used in the report.

## Cross-validation protocol and metric

- 10-fold group-aware CV using `cv_fold`
- Primary metric: ROC-AUC on OOF predictions
- Threshold: F1-optimal on pooled OOF predictions
- Test set evaluated once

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

### Out-of-fold predictions

Selected F1-optimal threshold: `0.367591`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.8958 |
| PR-AUC | 0.8728 |
| Accuracy | 0.8063 |
| Precision | 0.7428 |
| Recall | 0.8194 |
| F1 | 0.7793 |

```text
[[31310,  7983],
 [ 5081, 23059]]
```

### Test set

| Metric | F1-optimal threshold (0.3676) | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.8918 | 0.8918 |
| PR-AUC | 0.8682 | 0.8682 |
| Accuracy | 0.7948 | 0.8040 |
| Precision | 0.7237 | 0.7885 |
| Recall | 0.8218 | 0.7243 |
| F1 | 0.7697 | 0.7550 |

```text
[[5378, 1557],
 [ 884, 4078]]
```

### Comparison

| Configuration | Components | OOF ROC-AUC | Test ROC-AUC |
|---|---:|---:|---:|
| exp-0001, original features | 255 (per fold) | 0.9013 | 0.8910 |
| exp-0006, PCA 95% | 39 | 0.8911 | 0.8870 |
| exp-0009, LDA | 1 | 0.8958 | 0.8918 |

LDA is 0.0054 below the original on OOF (smaller than the 0.0084 fold-to-fold spread of the baseline) and 0.0008 above it on test. The defensible reading is that one supervised component is *not worse* than the full one-hot representation, and clearly better than unsupervised PCA at a similar dimension count. Selection stays on OOF, which favours the unreduced model.

## Decision

Status: active

Reason: required LDA comparison. It shows that a single supervised direction retains almost all of the linear signal, which explains why PCA at 39 unsupervised dimensions does not: the class-relevant structure is low-rank but not aligned with the high-variance directions. Not a deployment candidate — one dimension is too coarse for calibrated probabilities.

## Next steps

- Mention the low-rank finding when discussing PCA's variance criterion.
- If a compact model is ever needed for latency, consider LDA or a shallow model on the discriminant score.

## Commit and date

- Date: 2026-12-14
- Commit at run time: `72fb7d8`
- Owner: Ali-Abdelgawad
