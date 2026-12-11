# exp-0001 - Logistic Regression Baseline

## Protocol

- Data: `split_v2` development set, 67,433 rows
- CV: 10-fold group-aware CV using `cv_fold`
- Test: 11,897 rows, evaluated once
- Features: all 26 non-leakage features
- Numeric: median imputation + standard scaling
- Categorical: `"Unknown"` imputation + one-hot encoding with rare grouping
- Threshold: F1-optimal on out-of-fold predictions (`0.351426`)

## Metrics

| Metric | CV mean | CV std | OOF | Test |
|---|---:|---:|---:|---:|
| ROC-AUC | 0.9012 | 0.0084 | 0.9013 | 0.8910 |
| PR-AUC | 0.8821 | 0.0099 | 0.8813 | 0.8740 |
| Accuracy | 0.8073 | 0.0083 | 0.8073 | 0.7919 |
| Precision | 0.7382 | 0.0111 | 0.7381 | 0.7171 |
| Recall | 0.8342 | 0.0106 | 0.8342 | 0.8275 |
| F1 | 0.7832 | 0.0088 | 0.7832 | 0.7683 |

## Test confusion matrix

```text
[[5315, 1620],
 [ 856, 4106]]
```

## Conclusion

The baseline is strong and stable across folds. The ROC-AUC gap between OOF and test is about 0.0103. The selected F1-optimal threshold favors recall over precision; at a fixed 0.5 threshold, test accuracy rises to 0.8139 and F1 is 0.7637.

Experiment details: `classification/experiments/exp-0001_logreg_baseline/`.
