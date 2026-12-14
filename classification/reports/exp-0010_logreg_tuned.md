# exp-0010 - Logistic Regression Tuned

## Summary

Logistic Regression reaches a cross-validation ROC-AUC of 0.9019 (±0.0084) and a held-out test ROC-AUC of 0.8924 on the leak-free 26-feature set.

The F1-optimal out-of-fold threshold is `0.438806`. At that threshold test F1 is 0.7668; at a fixed 0.5 threshold it is 0.7656.

## Configuration

- Experiment: `exp-0010` (`exp-0010_logreg_tuned`)
- Model: `logistic_regression`
- `C`: `0.5130611833687976`
- `class_weight`: `balanced`
- `max_iter`: `2000`
- `random_state`: `42`
- `solver`: `lbfgs`
- Encoding: `one_hot` (fitted per fold)
- CV: 10-fold group-aware from `cv_fold`
- Threshold: F1-optimal on pooled OOF predictions
- Test set: evaluated once

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9019 | 0.0084 |
| PR-AUC | 0.8814 | 0.0100 |
| Accuracy | 0.8105 | 0.0082 |
| Precision | 0.7442 | 0.0112 |
| Recall | 0.8320 | 0.0105 |
| F1 | 0.7856 | 0.0088 |

### Out-of-fold

Selected threshold: `0.438806`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9019 |
| PR-AUC | 0.8805 |
| Accuracy | 0.8105 |
| Precision | 0.7441 |
| Recall | 0.8320 |
| F1 | 0.7856 |

### Test

| Metric | F1-optimal threshold | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.8924 | 0.8924 |
| PR-AUC | 0.8740 | 0.8740 |
| Accuracy | 0.7920 | 0.8005 |
| Precision | 0.7203 | 0.7508 |
| Recall | 0.8196 | 0.7809 |
| F1 | 0.7668 | 0.7656 |

Confusion matrix at the selected threshold:

```text
[[ 5356,  1579],
 [  895,  4067]]
```

## Comparison

| Experiment | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | CV time |
|---|---:|---:|---:|---:|---:|
| `exp-0001_logreg_baseline` | 0.9012 | 0.8908 | 0.8738 | 0.7660 | 28s |
| `exp-0010_logreg_tuned` | 0.9019 | 0.8924 | 0.8740 | 0.7668 | 18s |

## Details

- Experiment record: `classification/experiments/exp-0010_logreg_tuned/`
- Config: `classification/configs/classification/logreg_tuned.yaml`
- Artifacts: `classification/artifacts/experiments/exp-0010_logreg_tuned/`
- Date: 2026-12-14

Status: `active`.
