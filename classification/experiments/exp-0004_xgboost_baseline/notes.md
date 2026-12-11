# exp-0004 - XGBoost - Baseline

## Hypothesis and motivation

XGBoost is a strong boosted-tree baseline with native categorical support in recent versions. It should provide a useful comparison against CatBoost and LightGBM on the same `split_v2` folds and add diversity for a later out-of-fold ensemble.

## Prediction point and feature set

- Prediction point: confirmation time
- Target: `IsCanceled`
- Development rows: 67,433
- Test rows: 11,897
- Positive rate: 41.73%

The model uses the same 26 non-leakage features as the earlier experiments:

- Numeric: `LeadTime`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `DaysInWaitingList`, `ADR`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`
- Categorical: `ArrivalDateYear`, `ArrivalDateMonth`, `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `Agent`, `Company`, `CustomerType`

Metadata (`row_index`, `group_id`, `split`, `cv_fold`) and the four leakage columns are excluded.

## Data cleaning and encoding

- Categorical features are converted to pandas `category` dtype and passed to XGBoost with `enable_categorical=True`.
- Missing categorical values are filled with `"Unknown"`.
- Categories are learned from the development set and reused for the test set; unseen test categories map to `"Unknown"`.
- Literal `"NULL"` in `Agent` and `Company` is kept as its own category.
- Numeric missing values are handled natively by XGBoost.
- No scaling and no one-hot encoding are applied.

## Model and hyperparameters

```text
XGBClassifier(
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    tree_method="hist",
    enable_categorical=True,
    max_cat_to_onehot=8,
    random_state=42,
    n_jobs=-1,
    eval_metric="logloss",
    verbosity=0,
)
```

No early stopping is used, so each fold is trained for a fixed number of iterations and the validation fold remains unseen during fitting.

## Cross-validation protocol and metric

- 10-fold `StratifiedGroupKFold` using the precomputed `cv_fold` column
- No group appears in more than one fold
- Primary metric: ROC-AUC
- Out-of-fold predictions are used for model comparison and threshold selection
- Threshold strategy: maximize F1 on the pooled out-of-fold predictions
- The final model is refit on all 67,433 development rows
- The test set is evaluated exactly once after threshold selection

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

Per-fold ROC-AUC ranged from 0.9283 to 0.9485. Full details are in `cv_results.csv`.

### Out-of-fold predictions

Selected F1-optimal threshold: `0.410658`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9414 |
| PR-AUC | 0.9301 |
| Accuracy | 0.8596 |
| Precision | 0.8205 |
| Recall | 0.8495 |
| F1 | 0.8347 |

Confusion matrix at the selected threshold:

```text
[[34062,  5231],
 [ 4236, 23904]]
```

At the fixed 0.5 threshold, OOF accuracy is 0.8606 and F1 is 0.8280.

### Test set

| Metric | F1-optimal threshold (0.4107) | Fixed 0.5 |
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

The OOF-to-test ROC-AUC gap is about 0.0070.

### Feature importance

Top final-model gain importances:

| Feature | Importance |
|---|---:|
| DepositType | 0.7135 |
| PreviousCancellations | 0.0450 |
| RequiredCarParkingSpaces | 0.0378 |
| TotalOfSpecialRequests | 0.0312 |
| CustomerType | 0.0223 |
| Agent | 0.0218 |
| MarketSegment | 0.0173 |
| Country | 0.0165 |
| DistributionChannel | 0.0117 |
| PreviousBookingsNotCanceled | 0.0109 |

## Comparison with exp-0002 CatBoost

| Metric | exp-0002 CatBoost | exp-0004 XGBoost | Difference |
|---|---:|---:|---:|
| CV ROC-AUC | 0.9403 | 0.9414 | +0.0011 |
| CV PR-AUC | 0.9284 | 0.9302 | +0.0018 |
| CV F1 | 0.8323 | 0.8347 | +0.0024 |
| Test ROC-AUC | 0.9356 | 0.9344 | -0.0012 |
| Test PR-AUC | 0.9230 | 0.9212 | -0.0017 |
| Test F1 | 0.8180 | 0.8167 | -0.0013 |
| CV runtime | 546.69s | 41.13s | 13x faster |

XGBoost improves cross-validation metrics but remains slightly behind CatBoost on the held-out test set. The three boosted-tree models are very close, which makes them useful candidates for an ensemble.

## Decision

Status: active

Reason: XGBoost is competitive and fast, with CV ROC-AUC of 0.9414 and test ROC-AUC of 0.9344. CatBoost still has the best test ROC-AUC and PR-AUC. XGBoost is retained as a diverse model for an out-of-fold ensemble.

## Next steps

- Tune `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, and `max_cat_to_onehot`.
- Compare native categorical handling with target encoding.
- Use XGBoost in an OOF ensemble with CatBoost and LightGBM.
- Check calibration and threshold stability.

## Commit and date

- Date: 2026-12-11
- Commit at run time: `20a5fc4-dirty`
- Owner: Ali-Abdelgawad
