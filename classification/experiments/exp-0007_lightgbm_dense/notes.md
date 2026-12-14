# exp-0007 - LightGBM - Dense One-Hot Control

## Hypothesis and motivation

This is the control arm for the LightGBM PCA comparison in exp-0008. PCA cannot consume LightGBM's native categorical columns, so the PCA arm has to be fed a dense one-hot matrix. Without this control, a drop in exp-0008 could be blamed on the encoding switch instead of on PCA. exp-0007 uses the dense one-hot matrix and no reduction, so exp-0008 minus exp-0007 isolates the PCA effect.

It is *not* a re-run of exp-0003: exp-0003 uses `encoding: native` and gives LightGBM raw pandas category columns.

## Prediction point and feature set

- Prediction point: confirmation time
- Target: `IsCanceled`
- Development rows: 67,433
- Test rows: 11,897
- Input: all 26 non-leakage features (15 numeric, 11 categorical)

## Data cleaning and encoding

- Numeric: median imputation, `StandardScaler`
- Categorical: constant `"Unknown"` imputation, `OneHotEncoder(handle_unknown="ignore", min_frequency=20)`
- One-hot output cast to dense `float32` (`DenseTransformer`)
- No reduction step
- All preprocessing fitted inside each CV fold

## Model and hyperparameters

```text
Pipeline(
    preprocessor=ColumnTransformer(...),
    dense=DenseTransformer(),
    classifier=LGBMClassifier(
        n_estimators=1000, learning_rate=0.05, num_leaves=63,
        min_child_samples=50, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1, reg_lambda=1.0,
        random_state=42, n_jobs=-1, verbose=-1,
    ),
)
```

Identical LightGBM hyperparameters to exp-0003.

## Cross-validation protocol and metric

- 10-fold group-aware CV using `cv_fold`
- Primary metric: ROC-AUC on OOF predictions
- Threshold: F1-optimal on pooled OOF predictions
- Test set evaluated once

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

### Out-of-fold predictions

Selected F1-optimal threshold: `0.378758`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9420 |
| PR-AUC | 0.9310 |
| Accuracy | 0.8577 |
| Precision | 0.8124 |
| Recall | 0.8569 |
| F1 | 0.8341 |

```text
[[33725,  5568],
 [ 4027, 24113]]
```

### Test set

| Metric | F1-optimal threshold (0.3788) | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9342 | 0.9342 |
| PR-AUC | 0.9225 | 0.9225 |
| Accuracy | 0.8466 | 0.8505 |
| Precision | 0.8043 | 0.8464 |
| Recall | 0.8356 | 0.7838 |
| F1 | 0.8196 | 0.8139 |

```text
[[5926, 1009],
 [ 816, 4146]]
```

### Encoding effect

| Configuration | OOF ROC-AUC | Test ROC-AUC |
|---|---:|---:|
| exp-0003, native categorical | 0.9422 | 0.9340 |
| exp-0007, dense one-hot | 0.9420 | 0.9342 |
| Delta (dense - native) | -0.0002 | +0.0001 |

The encoding switch costs 0.0002 OOF AUC, i.e. it is effectively free. Any larger gap in exp-0008 is therefore attributable to PCA.

## Decision

Status: active

Reason: control arm. It reproduces exp-0003 within 0.0002 while using the representation the PCA arm requires, which makes the exp-0008 comparison interpretable. It is not a deployment candidate on its own (native encoding is marginally better and faster).

## Next steps

- Use as the reference row in `reports/pca_lda.md`.
- If one-hot is ever required in production, note that the cost versus native handling is negligible for this dataset.

## Commit and date

- Date: 2026-12-14
- Commit at run time: `72fb7d8`
- Owner: Ali-Abdelgawad
