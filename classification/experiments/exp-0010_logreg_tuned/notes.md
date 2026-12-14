# exp-0010 - Logistic Regression - Tuned

## Hypothesis and motivation

Tune the logistic regression baseline (exp-0001) to check whether regularization/weighting can recover meaningful ROC-AUC on the locked `split_v2` protocol. This is a completeness/baseline-tuning check rather than a challenger to the tree models.

## Prediction point and feature set

- Prediction point: confirmation time
- Target: `IsCanceled`
- Same 26 non-leakage features and same split_v2 folds as exp-0001.

## Data cleaning and encoding

- Identical to exp-0001: median imputation + `StandardScaler` for numeric; constant `"Unknown"` + one-hot (`handle_unknown="ignore"`, `min_frequency=20`) for categorical; all fit inside each CV fold via sklearn `Pipeline`.

## Model and hyperparameters

Tuned with Optuna (60 trials, 2 pruned, `mean_fold_roc_auc`). Best trial #30:

```text
LogisticRegression(
    C=0.5130611833687976,
    class_weight="balanced",
    solver="lbfgs",
    max_iter=2000,
    random_state=42,
)
```

## Cross-validation protocol and metric

- 10-fold `StratifiedGroupKFold` using precomputed `cv_fold` (`split_v2`)
- Primary metric: ROC-AUC; threshold = F1-optimal on pooled OOF; test evaluated once.

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9019 | 0.0089 |
| PR-AUC | 0.8805 | 0.0119 |
| Accuracy | 0.8142 | 0.0098 |
| Precision | 0.7560 | 0.0114 |
| Recall | 0.8169 | 0.0160 |
| F1 | 0.7851 | 0.0114 |

### Out-of-fold predictions

Selected F1-optimal threshold: `0.438806`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9019 |
| PR-AUC | 0.8805 |
| Accuracy | 0.8142 |
| Precision | 0.7560 |
| Recall | 0.8169 |
| F1 | 0.7852 |

### Test set

| Metric | F1-optimal threshold (0.4388) | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.8924 | 0.8924 |
| PR-AUC | 0.8740 | 0.8740 |
| Accuracy | 0.7920 | 0.8005 |
| Precision | 0.7184 | 0.7508 |
| Recall | 0.8249 | 0.7809 |
| F1 | 0.7680 | 0.7656 |

Confusion matrix at the selected threshold:

```text
[[5322, 1613],
 [ 861, 4101]]
```

## Comparison with exp-0001 (baseline logreg)

| Metric | exp-0001 baseline | exp-0010 tuned | Delta |
|---|---:|---:|---:|
| CV ROC-AUC | 0.9012 | 0.9019 | +0.0007 |
| Test ROC-AUC | 0.8908 | 0.8924 | +0.0016 |
| Test PR-AUC | 0.8738 | 0.8740 | +0.0002 |
| Test F1 | 0.7660 | 0.7680 | +0.0020 |

## Decision

Status: active (reference / completeness)

Reason: tuning yields a negligible gain over exp-0001 and remains far below tree/ensemble models (~0.892 test ROC-AUC vs 0.938 for the winner). Kept for a complete tuning record, not as a deployment candidate.

## Commit and date

- Date: 2026-12-14
- Owner: Ali-Abdelgawad
