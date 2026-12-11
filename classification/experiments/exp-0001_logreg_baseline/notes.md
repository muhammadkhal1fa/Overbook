# exp-0001 - Logistic Regression - Baseline

## Hypothesis and motivation

Logistic regression is the first reference model for the cancellation task. It is fast, interpretable, and provides a lower-bound benchmark before trying tree-based models. The goal is to measure how far a regularized linear model can go with one-hot categorical features on the `split_v2` protocol.

## Prediction point and feature set

- Prediction point: confirmation time
- Target: `IsCanceled`
- Development rows: 67,433
- Test rows: 11,897
- Positive rate: 41.73%

The model uses all 26 non-leakage features:

- Numeric: `LeadTime`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `DaysInWaitingList`, `ADR`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`
- Categorical: `ArrivalDateYear`, `ArrivalDateMonth`, `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `Agent`, `Company`, `CustomerType`

Metadata (`row_index`, `group_id`, `split`, `cv_fold`) and the four leakage columns are excluded.

## Data cleaning and encoding

- Numeric features: median imputation and `StandardScaler`
- Categorical features: constant `"Unknown"` imputation and `OneHotEncoder(handle_unknown="ignore", min_frequency=20)`
- Literal `"NULL"` in `Agent` and `Company` is kept as its own category because it represents no agent/company
- All preprocessing is fitted inside each CV fold as part of a single sklearn `Pipeline`

## Model and hyperparameters

```text
LogisticRegression(
    C=1.0,
    solver="lbfgs",
    max_iter=2000,
    class_weight=None,
    random_state=42,
)
```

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
| ROC-AUC | 0.9012 | 0.0084 |
| PR-AUC | 0.8821 | 0.0099 |
| Accuracy | 0.8073 | 0.0083 |
| Precision | 0.7382 | 0.0111 |
| Recall | 0.8342 | 0.0106 |
| F1 | 0.7832 | 0.0088 |

Per-fold ROC-AUC ranged from 0.8827 to 0.9085. Full details are in `cv_results.csv`.

### Out-of-fold predictions

Selected F1-optimal threshold: `0.351426`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9013 |
| PR-AUC | 0.8813 |
| Accuracy | 0.8073 |
| Precision | 0.7381 |
| Recall | 0.8342 |
| F1 | 0.7832 |

Confusion matrix at the selected threshold:

```text
[[30964,  8329],
 [ 4665, 23475]]
```

At the fixed 0.5 threshold, OOF accuracy is 0.8160 and F1 is 0.7648. The lower selected threshold trades precision for recall.

### Test set

| Metric | F1-optimal threshold (0.3514) | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.8910 | 0.8910 |
| PR-AUC | 0.8740 | 0.8740 |
| Accuracy | 0.7919 | 0.8139 |
| Precision | 0.7171 | 0.8118 |
| Recall | 0.8275 | 0.7209 |
| F1 | 0.7683 | 0.7637 |

Confusion matrix at the selected threshold:

```text
[[5315, 1620],
 [ 856, 4106]]
```

The OOF-to-test ROC-AUC gap is about 0.0103. The majority-class accuracy reference is about 58.27%, so the model adds substantial discrimination.

## Decision

Status: active

Reason: strong, fast baseline. Test ROC-AUC is 0.8910 and PR-AUC is 0.8740. No evidence of severe overfitting. This becomes the reference for later models and preprocessing variants.

## Next steps

- Try `class_weight="balanced"` to see the precision/recall tradeoff.
- Tune `C` with group-aware CV.
- Compare `StandardScaler` with `RobustScaler` or winsorizing `ADR`, which has extreme values.
- Try target/frequency encoding for high-cardinality `Agent`, `Company`, and `Country`.
- Add engineered features such as total nights, arrival season, and previous-booking ratios.
- Compare against tree-based models using the same folds.

## Commit and date

- Date: 2026-12-11
- Commit at run time: `cbeb679-dirty`
- Owner: Ali-Abdelgawad
