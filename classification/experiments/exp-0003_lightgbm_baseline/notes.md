# exp-0003 - LightGBM - Baseline

## Hypothesis and motivation

LightGBM is a fast gradient-boosted tree model with native categorical support. It should be a strong alternative to CatBoost on the same `split_v2` folds, with much lower training cost. The goal is to measure whether its different tree-growth strategy improves ranking performance or only changes the precision/recall tradeoff.

## Prediction point and feature set

- Prediction point: confirmation time
- Target: `IsCanceled`
- Development rows: 67,433
- Test rows: 11,897
- Positive rate: 41.73%

The model uses the same 26 non-leakage features as exp-0001 and exp-0002:

- Numeric: `LeadTime`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `DaysInWaitingList`, `ADR`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`
- Categorical: `ArrivalDateYear`, `ArrivalDateMonth`, `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `Agent`, `Company`, `CustomerType`

Metadata (`row_index`, `group_id`, `split`, `cv_fold`) and the four leakage columns are excluded.

## Data cleaning and encoding

- Categorical features are converted to pandas `category` dtype and passed to LightGBM natively.
- Missing categorical values are filled with `"Unknown"`.
- Categories are learned from the development set and reused for the test set; unseen test categories map to `"Unknown"`.
- Literal `"NULL"` in `Agent` and `Company` is kept as its own category.
- Numeric missing values are handled natively by LightGBM.
- No scaling and no one-hot encoding are applied.

## Model and hyperparameters

```text
LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=50,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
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
| ROC-AUC | 0.9422 | 0.0066 |
| PR-AUC | 0.9312 | 0.0076 |
| Accuracy | 0.8605 | 0.0098 |
| Precision | 0.8245 | 0.0140 |
| Recall | 0.8460 | 0.0123 |
| F1 | 0.8351 | 0.0113 |

Per-fold ROC-AUC ranged from 0.9287 to 0.9513. Full details are in `cv_results.csv`.

### Out-of-fold predictions

Selected F1-optimal threshold: `0.412802`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9422 |
| PR-AUC | 0.9312 |
| Accuracy | 0.8605 |
| Precision | 0.8243 |
| Recall | 0.8460 |
| F1 | 0.8350 |

Confusion matrix at the selected threshold:

```text
[[34220,  5073],
 [ 4333, 23807]]
```

At the fixed 0.5 threshold, OOF accuracy is 0.8624 and F1 is 0.8304.

### Test set

| Metric | F1-optimal threshold (0.4128) | Fixed 0.5 |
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

The OOF-to-test ROC-AUC gap is about 0.0082.

### Feature importance

Top final-model split-count importances:

| Feature | Importance |
|---|---:|
| LeadTime | 12344 |
| ADR | 10931 |
| ArrivalDateDayOfMonth | 7601 |
| ArrivalDateWeekNumber | 5697 |
| Country | 3995 |
| StaysInWeekNights | 3462 |
| ArrivalDateMonth | 2844 |
| Agent | 2627 |
| TotalOfSpecialRequests | 2161 |
| StaysInWeekendNights | 2144 |

## Comparison with exp-0002 CatBoost

| Metric | exp-0002 CatBoost | exp-0003 LightGBM | Difference |
|---|---:|---:|---:|
| CV ROC-AUC | 0.9403 | 0.9422 | +0.0019 |
| CV PR-AUC | 0.9284 | 0.9312 | +0.0028 |
| CV F1 | 0.8323 | 0.8351 | +0.0027 |
| Test ROC-AUC | 0.9356 | 0.9340 | -0.0016 |
| Test PR-AUC | 0.9230 | 0.9219 | -0.0011 |
| Test F1 | 0.8180 | 0.8182 | +0.0003 |
| CV runtime | 546.69s | 24.74s | 22x faster |

LightGBM has the best CV ROC-AUC and test F1, but CatBoost still has the best test ROC-AUC and PR-AUC. LightGBM's OOF-to-test gap is larger than CatBoost's.

## Decision

Status: active

Reason: LightGBM is competitive with CatBoost and dramatically faster. It is the best cross-validation model and matches CatBoost's test F1 within 0.0002. CatBoost remains the current best test ROC-AUC model by 0.0016.

## Next steps

- Tune `num_leaves`, `min_child_samples`, `feature_fraction`, and `bagging_fraction`.
- Try `class_weight` variants and check calibration.
- Use LightGBM in an OOF ensemble with CatBoost and XGBoost.
- Compare feature importance with CatBoost and XGBoost before feature ablation.

## Commit and date

- Date: 2026-12-11
- Commit at run time: `20a5fc4-dirty`
- Owner: Ali-Abdelgawad
