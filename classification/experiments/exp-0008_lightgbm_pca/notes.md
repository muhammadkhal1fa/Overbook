# exp-0008 - LightGBM - PCA 95%

## Hypothesis and motivation

Second PCA arm, required by the brief ("compare at least two supervised models with and without PCA"). LightGBM is paired with its dense control (exp-0007) so the PCA effect is isolated from the encoding effect. The expected result is a bigger loss than for logistic regression, because trees split on individual columns and PCA replaces them with rotated mixtures.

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
- `PCA(n_components=0.95, svd_solver="full")` fitted per fold
- Everything inside one pipeline, fitted on each fold's training rows

## Model and hyperparameters

```text
Pipeline(
    preprocessor=ColumnTransformer(...),
    dense=DenseTransformer(),
    reduction=PCA(n_components=0.95, svd_solver="full", whiten=False),
    classifier=LGBMClassifier(
        n_estimators=1000, learning_rate=0.05, num_leaves=63,
        min_child_samples=50, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1, reg_lambda=1.0,
        random_state=42, n_jobs=-1, verbose=-1,
    ),
)
```

Identical LightGBM hyperparameters to exp-0003/exp-0007; only the reduction differs.

## Cross-validation protocol and metric

- 10-fold group-aware CV using `cv_fold`
- Primary metric: ROC-AUC on OOF predictions
- Threshold: F1-optimal on pooled OOF predictions
- Test set evaluated once
- No component count, solver or whitening setting chosen from test performance

## Results

### Explained variance

Per fold the reducer retained **38.9 ± 0.32** components (range 38-39), capturing **95.23% ± 0.07 pp** of variance of the 251-259-column encoded matrix.

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9277 | 0.0055 |
| PR-AUC | 0.9140 | 0.0063 |
| Accuracy | 0.8348 | 0.0080 |
| Precision | 0.7766 | 0.0103 |
| Recall | 0.8483 | 0.0118 |
| F1 | 0.8108 | 0.0090 |

### Out-of-fold predictions

Selected F1-optimal threshold: `0.327535`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9278 |
| PR-AUC | 0.9141 |
| Accuracy | 0.8348 |
| Precision | 0.7765 |
| Recall | 0.8483 |
| F1 | 0.8108 |

```text
[[32421,  6872],
 [ 4270, 23870]]
```

### Test set

| Metric | F1-optimal threshold (0.3275) | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9272 | 0.9272 |
| PR-AUC | 0.9143 | 0.9143 |
| Accuracy | 0.8381 | 0.8478 |
| Precision | 0.7812 | 0.8483 |
| Recall | 0.8499 | 0.7733 |
| F1 | 0.8141 | 0.8091 |

```text
[[5754, 1181],
 [ 745, 4217]]
```

### PCA effect

| Configuration | OOF ROC-AUC | Test ROC-AUC |
|---|---:|---:|
| exp-0007, dense one-hot, no PCA | 0.9420 | 0.9342 |
| exp-0008, dense one-hot + PCA 95% | 0.9278 | 0.9272 |
| Delta | -0.0142 | -0.0070 |

Against native categorical exp-0003 the gap is -0.0144 OOF, essentially the same, confirming the loss is not an encoding artefact.

## Decision

Status: active

Reason: required comparison arm. The result is a clear negative for PCA on a tree model: a 0.014 OOF AUC loss for a 85% width reduction. Reported as a finding, not as a failed run.

## Next steps

- Report the PCA-versus-control delta as the headline tree-model result in `reports/pca_lda.md`.
- Do not spend further tuning budget on the PCA tree arm; native categorical handling is strictly better.

## Commit and date

- Date: 2026-12-14
- Commit at run time: `72fb7d8`
- Owner: Ali-Abdelgawad
