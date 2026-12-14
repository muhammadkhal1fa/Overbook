# exp-0013 - CatBoost - Tuned

## Hypothesis and motivation

Tune CatBoost (exp-0002 baseline) to see if hyperparameter search improves over the baseline and can challenge the tuned LightGBM winner (exp-0011) on the locked `split_v2` protocol.

## Prediction point and feature set

- Prediction point: confirmation time
- Target: `IsCanceled`
- Same 26 non-leakage features and `split_v2` folds as exp-0002.

## Data cleaning and encoding

- Same as exp-0002: native categorical handling (CatBoost), `"Unknown"` fill, categories learned from development and reused for test. No scaling/one-hot/PCA.

## Model and hyperparameters

Tuned with Optuna (23 trials recorded, 22 COMPLETE, 0 pruned; best trial #20, `mean_fold_roc_auc`) on the same 10 group-aware folds. Exported from `classification/artifacts/tuning/catboost/study.db` (`best_params.json`/`trials.csv` were missing and were reconstructed).

```text
CatBoostClassifier(
    iterations=1100,
    learning_rate=0.05232875695030008,
    depth=8,
    l2_leaf_reg=6.247526840868995,
    random_strength=1.4922365874357126,
    bagging_temperature=0.5358893142953032,
    border_count=128,
    loss_function="Logloss",
    eval_metric="AUC",
    random_seed=42,
    thread_count=-1,
    verbose=False,
    allow_writing_files=False,
)
```

## Cross-validation protocol and metric

- 10-fold `StratifiedGroupKFold` using precomputed `cv_fold` (`split_v2`)
- Primary metric: ROC-AUC; threshold = F1-optimal on pooled OOF; test evaluated once.

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9427 | 0.0055 |
| PR-AUC | 0.9320 | 0.0062 |
| Accuracy | 0.8645 | 0.0074 |
| Precision | 0.8375 | 0.0096 |
| Recall | 0.8379 | 0.0080 |
| F1 | 0.8377 | 0.0084 |

### Out-of-fold predictions

Selected F1-optimal threshold: `0.410854`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9427 |
| PR-AUC | 0.9320 |
| Accuracy | 0.8645 |
| Precision | 0.8375 |
| Recall | 0.8379 |
| F1 | 0.8377 |

### Test set

| Metric | F1-optimal threshold (0.4109) | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9370 | 0.9370 |
| PR-AUC | 0.9244 | 0.9244 |
| Accuracy | 0.8496 | 0.8575 |
| Precision | 0.8181 | 0.8544 |
| Recall | 0.8253 | 0.7936 |
| F1 | 0.8217 | 0.8229 |

## Comparison

| Metric | exp-0002 CatBoost baseline | exp-0013 CatBoost tuned | exp-0011 LightGBM tuned (winner) |
|---|---:|---:|---:|
| CV ROC-AUC | 0.9403 | 0.9427 | 0.9446 |
| Test ROC-AUC | 0.9356 | 0.9370 | 0.9379 |
| Test PR-AUC | 0.9230 | 0.9244 | 0.9261 |
| Test F1 | 0.8180 | 0.8217 | 0.8244 |

## Decision

Status: active (not selected)

Reason: tuning improves CatBoost over its baseline (+0.0024 CV AUC, +0.0014 test AUC) and makes it competitive, but it still trails the tuned LightGBM winner (exp-0011) on CV/OOF/test AUC and F1. exp-0011 remains the selected final model.

## Commit and date

- Date: 2026-12-14
- Owner: Ali-Abdelgawad
