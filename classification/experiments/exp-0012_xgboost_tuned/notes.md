# exp-0012 - XGBoost - Tuned

## Hypothesis and motivation

Tune XGBoost (exp-0004 baseline) to see if hyperparameter search improves over the baseline and can challenge the tuned LightGBM winner (exp-0011) on the locked `split_v2` protocol.

## Prediction point and feature set

- Prediction point: confirmation time
- Target: `IsCanceled`
- Same 26 non-leakage features and `split_v2` folds as exp-0004.

## Data cleaning and encoding

- Same as exp-0004: native categorical handling (`enable_categorical=true`, `tree_method=hist`), `"Unknown"` fill, categories aligned dev->test. No scaling/one-hot/PCA.

## Model and hyperparameters

Tuned with Optuna (60 trials, 0 pruned, `mean_fold_roc_auc`). Best trial #50:

```text
XGBClassifier(
    n_estimators=900,
    learning_rate=0.02311236006597519,
    max_depth=8,
    min_child_weight=1.9508269189219392,
    subsample=0.8892025984462706,
    colsample_bytree=0.9438282803372388,
    reg_lambda=0.01100885902221962,
    reg_alpha=0.046129504727390615,
    gamma=0.31984852362225963,
    tree_method="hist",
    enable_categorical=True,
    max_cat_to_onehot=8,
    random_state=42,
    n_jobs=-1,
    eval_metric="logloss",
    verbosity=0,
)
```

## Cross-validation protocol and metric

- 10-fold `StratifiedGroupKFold` using precomputed `cv_fold` (`split_v2`)
- Primary metric: ROC-AUC; threshold = F1-optimal on pooled OOF; test evaluated once.

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9429 | 0.0062 |
| PR-AUC | 0.9325 | 0.0066 |
| Accuracy | 0.8620 | 0.0082 |
| Precision | 0.8303 | 0.0119 |
| Recall | 0.8415 | 0.0096 |
| F1 | 0.8358 | 0.0095 |

### Out-of-fold predictions

Selected F1-optimal threshold: `0.431552`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9429 |
| PR-AUC | 0.9325 |
| Accuracy | 0.8620 |
| Precision | 0.8303 |
| Recall | 0.8415 |
| F1 | 0.8358 |

### Test set

| Metric | F1-optimal threshold (0.4316) | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9358 | 0.9358 |
| PR-AUC | 0.9237 | 0.9237 |
| Accuracy | 0.8521 | 0.8535 |
| Precision | 0.8266 | 0.8489 |
| Recall | 0.8173 | 0.7890 |
| F1 | 0.8219 | 0.8179 |

## Comparison

| Metric | exp-0004 XGBoost baseline | exp-0012 XGBoost tuned | exp-0011 LightGBM tuned (winner) |
|---|---:|---:|---:|
| CV ROC-AUC | 0.9411 | 0.9429 | 0.9446 |
| Test ROC-AUC | 0.9354 | 0.9358 | 0.9379 |
| Test PR-AUC | 0.9226 | 0.9237 | 0.9261 |
| Test F1 | 0.8182 | 0.8219 | 0.8244 |

## Decision

Status: active (not selected)

Reason: tuning improves XGBoost modestly over its baseline (+0.0018 CV AUC, +0.0004 test AUC) but it remains below tuned LightGBM (exp-0011) and the exp-0005 ensemble on test ROC-AUC. Not a winner.

## Commit and date

- Date: 2026-12-14
- Owner: Ali-Abdelgawad
