# exp-0003 - LightGBM Baseline

## Summary

LightGBM is competitive with CatBoost and dramatically faster. It has the best cross-validation ROC-AUC among the current models, while CatBoost retains a small edge on the held-out test set.

## Configuration

- Model: `LGBMClassifier`
- Trees: 1000
- Learning rate: 0.05
- Leaves: 63
- Minimum child samples: 50
- Feature fraction: 0.8
- Bagging fraction: 0.8
- L2 regularization: 1.0
- Categorical features: native pandas `category` dtype
- Categorical missing values: `"Unknown"`
- CV: 10-fold `StratifiedGroupKFold` from `cv_fold`
- Threshold: F1-optimal on pooled OOF predictions
- Test set: evaluated once

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9422 | 0.0066 |
| PR-AUC | 0.9312 | 0.0076 |
| Accuracy | 0.8605 | 0.0098 |
| Precision | 0.8245 | 0.0140 |
| Recall | 0.8460 | 0.0123 |
| F1 | 0.8351 | 0.0113 |

### Out-of-fold

Selected threshold: `0.412802`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9422 |
| PR-AUC | 0.9312 |
| Accuracy | 0.8605 |
| Precision | 0.8243 |
| Recall | 0.8460 |
| F1 | 0.8350 |

### Test

| Metric | F1-optimal threshold | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9340 | 0.9340 |
| PR-AUC | 0.9219 | 0.9219 |
| Accuracy | 0.8475 | 0.8525 |
| Precision | 0.8137 | 0.8458 |
| Recall | 0.8229 | 0.7904 |
| F1 | 0.8182 | 0.8172 |

Confusion matrix at the selected threshold:

```text
[[6000,  935],
 [ 879, 4083]]
```

## Comparison

| Metric | exp-0002 CatBoost | exp-0003 LightGBM |
|---|---:|---:|
| CV ROC-AUC | 0.9403 | 0.9422 |
| Test ROC-AUC | 0.9356 | 0.9340 |
| Test PR-AUC | 0.9230 | 0.9219 |
| Test F1 | 0.8180 | 0.8182 |
| CV runtime | 546.69s | 24.74s |

LightGBM is 22x faster in cross-validation. The OOF-to-test ROC-AUC gap is about 0.0082, larger than CatBoost's 0.0047.

## Details

- Experiment record: `classification/experiments/exp-0003_lightgbm_baseline/`
- Config: `classification/configs/classification/lightgbm_baseline.yaml`
- Code: `classification/src/models/lightgbm_model.py`
- Artifacts: `classification/artifacts/experiments/exp-0003_lightgbm_baseline/`
- Date: 2026-12-11

LightGBM is marked `active` and retained for comparison and ensembling.
