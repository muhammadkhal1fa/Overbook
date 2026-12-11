# exp-0002 - CatBoost Baseline

## Summary

CatBoost is the current best model on the `split_v2` protocol. It uses the same 26 non-leakage features as exp-0001 and native categorical handling, with no one-hot encoding or scaling. Test ROC-AUC is 0.9356 and test PR-AUC is 0.9230, improving substantially over logistic regression.

## Configuration

- Model: `CatBoostClassifier`
- Iterations: 800
- Learning rate: 0.05
- Depth: 6
- L2 leaf regularization: 3.0
- Loss: Logloss
- Categorical features: native `cat_features`
- Categorical missing values: `"Unknown"`
- CV: 10-fold `StratifiedGroupKFold` from `cv_fold`
- Threshold: F1-optimal on pooled OOF predictions
- Test set: evaluated once

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9403 | 0.0051 |
| PR-AUC | 0.9284 | 0.0057 |
| Accuracy | 0.8569 | 0.0070 |
| Precision | 0.8144 | 0.0067 |
| Recall | 0.8511 | 0.0122 |
| F1 | 0.8323 | 0.0087 |

### Out-of-fold

Selected threshold: `0.404496`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9404 |
| PR-AUC | 0.9284 |
| Accuracy | 0.8569 |
| Precision | 0.8145 |
| Recall | 0.8511 |
| F1 | 0.8324 |

### Test

| Metric | F1-optimal threshold | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9356 | 0.9356 |
| PR-AUC | 0.9230 | 0.9230 |
| Accuracy | 0.8450 | 0.8490 |
| Precision | 0.8017 | 0.8429 |
| Recall | 0.8349 | 0.7840 |
| F1 | 0.8180 | 0.8124 |

Confusion matrix at the selected threshold:

```text
[[5910, 1025],
 [ 819, 4143]]
```

## Comparison

| Metric | exp-0001 Logistic Regression | exp-0002 CatBoost |
|---|---:|---:|
| CV ROC-AUC | 0.9012 | 0.9403 |
| Test ROC-AUC | 0.8910 | 0.9356 |
| Test PR-AUC | 0.8740 | 0.9230 |
| Test F1 | 0.7683 | 0.8180 |

CatBoost improves test ROC-AUC by 0.0447 and test F1 by 0.0496. The OOF-to-test ROC-AUC gap is about 0.0047.

## Details

- Experiment record: `classification/experiments/exp-0002_catboost_baseline/`
- Config: `classification/configs/classification/catboost_baseline.yaml`
- Code: `classification/src/models/catboost_model.py`
- Artifacts: `classification/artifacts/experiments/exp-0002_catboost_baseline/`
- CV runtime: 546.69 seconds
- Final fit runtime: 63.61 seconds
- Date: 2026-12-11

CatBoost is marked `active` and replaces logistic regression as the current best reference.
