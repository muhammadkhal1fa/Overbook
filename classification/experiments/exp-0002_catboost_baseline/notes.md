# exp-0002 - CatBoost - Baseline

## Hypothesis and motivation

CatBoost is the first tree-based model for the cancellation task. It can model non-linear interactions and high-cardinality categorical features natively, without one-hot encoding. The goal is to test whether native categorical handling improves discrimination over the exp-0001 logistic regression baseline on the same `split_v2` folds.

## Prediction point and feature set

- Prediction point: confirmation time
- Target: `IsCanceled`
- Development rows: 67,433
- Test rows: 11,897
- Positive rate: 41.73%

The model uses the same 26 non-leakage features as exp-0001:

- Numeric: `LeadTime`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `DaysInWaitingList`, `ADR`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`
- Categorical: `ArrivalDateYear`, `ArrivalDateMonth`, `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `Agent`, `Company`, `CustomerType`

Metadata (`row_index`, `group_id`, `split`, `cv_fold`) and the four leakage columns are excluded.

## Data cleaning and encoding

- Categorical features are passed to CatBoost natively using `cat_features`.
- Categorical missing values are filled with `"Unknown"` and converted to strings.
- Literal `"NULL"` in `Agent` and `Company` is kept as its own category.
- Numeric missing values are handled natively by CatBoost.
- No scaling and no one-hot encoding are applied.

## Model and hyperparameters

```text
CatBoostClassifier(
    iterations=800,
    learning_rate=0.05,
    depth=6,
    l2_leaf_reg=3.0,
    loss_function="Logloss",
    eval_metric="AUC",
    random_seed=42,
    thread_count=-1,
    verbose=False,
    allow_writing_files=False,
    cat_features=[15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25],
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
| ROC-AUC | 0.9403 | 0.0051 |
| PR-AUC | 0.9284 | 0.0057 |
| Accuracy | 0.8569 | 0.0070 |
| Precision | 0.8144 | 0.0067 |
| Recall | 0.8511 | 0.0122 |
| F1 | 0.8323 | 0.0087 |

Per-fold ROC-AUC ranged from 0.9297 to 0.9466. Full details are in `cv_results.csv`.

### Out-of-fold predictions

Selected F1-optimal threshold: `0.404496`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9404 |
| PR-AUC | 0.9284 |
| Accuracy | 0.8569 |
| Precision | 0.8145 |
| Recall | 0.8511 |
| F1 | 0.8324 |

Confusion matrix at the selected threshold:

```text
[[33837,  5456],
 [ 4191, 23949]]
```

At the fixed 0.5 threshold, OOF accuracy is 0.8585 and F1 is 0.8246.

### Test set

| Metric | F1-optimal threshold (0.4045) | Fixed 0.5 |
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

The OOF-to-test ROC-AUC gap is about 0.0047. The majority-class accuracy reference is about 58.27%, so the model adds substantial discrimination.

### Feature importance

Top final-model importances:

| Feature | Importance |
|---|---:|
| DepositType | 27.96 |
| Agent | 10.11 |
| Country | 9.60 |
| PreviousCancellations | 8.96 |
| LeadTime | 7.03 |
| TotalOfSpecialRequests | 5.76 |
| RequiredCarParkingSpaces | 4.29 |
| CustomerType | 4.28 |
| ArrivalDateYear | 4.10 |
| MarketSegment | 3.77 |

## Comparison with exp-0001

| Metric | exp-0001 Logistic Regression | exp-0002 CatBoost | Difference |
|---|---:|---:|---:|
| CV ROC-AUC | 0.9012 | 0.9403 | +0.0391 |
| CV PR-AUC | 0.8821 | 0.9284 | +0.0463 |
| CV F1 | 0.7832 | 0.8323 | +0.0491 |
| Test ROC-AUC | 0.8910 | 0.9356 | +0.0447 |
| Test PR-AUC | 0.8740 | 0.9230 | +0.0490 |
| Test F1 | 0.7683 | 0.8180 | +0.0496 |

CatBoost improves every reported metric. The test ROC-AUC gain is 0.0447 and the test F1 gain is 0.0496.

## Decision

Status: active

Reason: CatBoost materially outperforms the logistic regression baseline on the same folds and same features. Test ROC-AUC is 0.9356, PR-AUC is 0.9230, and the OOF-to-test gap is small. CatBoost becomes the current best reference model.

## Next steps

- Tune `depth`, `learning_rate`, `iterations`, and `l2_leaf_reg` with group-aware CV.
- Try `class_weight` variants to adjust the precision/recall tradeoff.
- Compare with XGBoost and LightGBM under the same folds.
- Run feature ablations around `DepositType`, `Agent`, `Country`, and `PreviousCancellations`.
- Add engineered features such as total nights, arrival season, and previous-booking ratios.
- Investigate probability calibration before deployment decisions.

## Commit and date

- Date: 2026-12-11
- Commit at run time: `82cbb4b-dirty`
- Owner: Ali-Abdelgawad
