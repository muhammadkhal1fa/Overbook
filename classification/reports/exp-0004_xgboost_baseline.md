# exp-0004 - XGBoost Baseline

## Summary

XGBoost is competitive with CatBoost and LightGBM, with CV ROC-AUC of 0.9414 and test ROC-AUC of 0.9344. CatBoost remains the best test ROC-AUC model by a small margin, while XGBoost adds useful diversity for an ensemble.

## Configuration

- Model: `XGBClassifier`
- Trees: 1000
- Learning rate: 0.03
- Max depth: 6
- Subsample: 0.8
- Column sample: 0.8
- L2 regularization: 1.0
- Tree method: `hist`
- Categorical features: native pandas `category` dtype with `enable_categorical=True`
- Categorical missing values: `"Unknown"`
- CV: 10-fold `StratifiedGroupKFold` from `cv_fold`
- Threshold: F1-optimal on pooled OOF predictions
- Test set: evaluated once

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9414 | 0.0060 |
| PR-AUC | 0.9302 | 0.0066 |
| Accuracy | 0.8596 | 0.0076 |
| Precision | 0.8205 | 0.0093 |
| Recall | 0.8495 | 0.0111 |
| F1 | 0.8347 | 0.0091 |

### Out-of-fold

Selected threshold: `0.410658`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9414 |
| PR-AUC | 0.9301 |
| Accuracy | 0.8596 |
| Precision | 0.8205 |
| Recall | 0.8495 |
| F1 | 0.8347 |

### Test

| Metric | F1-optimal threshold | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9344 | 0.9344 |
| PR-AUC | 0.9212 | 0.9212 |
| Accuracy | 0.8457 | 0.8519 |
| Precision | 0.8091 | 0.8477 |
| Recall | 0.8245 | 0.7862 |
| F1 | 0.8167 | 0.8158 |

Confusion matrix at the selected threshold:

```text
[[5970,  965],
 [ 871, 4091]]
```

## Comparison

| Metric | exp-0002 CatBoost | exp-0004 XGBoost |
|---|---:|---:|
| CV ROC-AUC | 0.9403 | 0.9414 |
| Test ROC-AUC | 0.9356 | 0.9344 |
| Test PR-AUC | 0.9230 | 0.9212 |
| Test F1 | 0.8180 | 0.8167 |
| CV runtime | 546.69s | 41.13s |

XGBoost is 13x faster in cross-validation. The OOF-to-test ROC-AUC gap is about 0.0070.

## Details

- Experiment record: `classification/experiments/exp-0004_xgboost_baseline/`
- Config: `classification/configs/classification/xgboost_baseline.yaml`
- Code: `classification/src/models/xgboost_model.py`
- Artifacts: `classification/artifacts/experiments/exp-0004_xgboost_baseline/`
- Date: 2026-12-11

XGBoost is marked `active` and retained for comparison and ensembling.
