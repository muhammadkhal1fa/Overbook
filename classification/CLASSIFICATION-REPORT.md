# CSE382 Task B - City Hotel (H2) Cancellation Classification

## 1. Problem framing and prediction point

Binary classification of `IsCanceled` (Canceled + No-Show) for the City Hotel H2 dataset.
Only information available when the guest clicks Book Now is used; anything recorded later is banned.
Prediction point: **the instant the guest clicks Book Now**.

## 2. Data understanding and split

- Raw rows: 79330
- Impossible glitch rows dropped: 170 (zero guests=167, babies>4=2, ADR>1000=1, ADR<0=0)
- Valid room bookings kept: 79160 (fine groups=51734, coarse groups=45633)
- Cancellation rate: raw=0.41727 / clean=0.417863
- Train rows: 63026 / locked holdout rows: 16134
- Cancellation rate: train=0.414861 / holdout=0.42959
- Split: 60,000-ish development rows and one held-out fold, grouped by coarse key so the same booker never appears in both parts. The holdout is read once, at the end.

## 3. Leakage audit

Columns that are only known after the booking (or would give away the answer) are removed:

| column | category | reason |
| --- | --- | --- |
| `IsCanceled` | target | Label: kept as y only, never as a model feature. |
| `ArrivalDateWeekNumber` | inconsistent | 53.8% disagrees with the actual arrival date; raw ArrivalDateMonth is used instead. |
| `AssignedRoomType` | post_booking | Assigned at check-in, after the Book Now prediction point; temporal leakage. |
| `BookingChanges` | post_booking | Amendments made after the booking; temporal leakage. |
| `Company` | mostly_missing | Raw 95.35%-NULL ID; replaced by the binary IsCompany feature. |
| `DaysInWaitingList` | post_booking | Waiting-list time before confirmation; temporal leakage. |
| `ReservationStatus` | direct_outcome | Direct outcome recorded after the decision; label leakage. |
| `ReservationStatusDate` | direct_outcome | Direct outcome date recorded after the decision; label leakage. |

Kept features (24): `LeadTime`, `ArrivalDateYear`, `ArrivalDateMonth`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `ReservedRoomType`, `DepositType`, `Agent`, `CustomerType`, `ADR`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`, `IsCompany`.

## 4. Features and preprocessing

Input: 24 raw pre-booking columns (15 numeric, 9 categorical).
Engineered: 5 extra numeric features and 3 cross-category features, so the models see 32 columns in total.

| engineered feature | meaning |
| --- | --- |
| `TotalNights` | StaysInWeekendNights + StaysInWeekNights (length of stay) |
| `TotalStayCost` | ADR x TotalNights (total room cost of the booking) |
| `PriorCancelRate` | PreviousCancellations / (PreviousCancellations + PreviousBookingsNotCanceled) |
| `ArrivalMonthSin` | sin of arrival month (December and January are neighbours) |
| `ArrivalMonthCos` | cos of arrival month |
| `Agent_MarketSegment` | Agent + MarketSegment combined into one category |
| `Country_MarketSegment` | Country + MarketSegment combined into one category |
| `Deposit_MarketSegment` | DepositType + MarketSegment combined into one category |

Eight engineered features: two booking totals, prior cancellation history, month-on-a-circle seasonality, and three category pairings so the linear model can learn interactions.

Two preprocessing branches, both fitted inside each training fold only (no target encoding):

- `native_cat` (LightGBM, XGBoost): median-impute numbers with missing indicators; group rare categories (`Missing` kept separate) and hand them to the tree model as pandas categories.
- `scaled_ohe` (LogisticRegression, RandomForest): median-impute numbers; signed log1p + robust scaling for skewed money/duration columns; standard scaling for the rest; rare-category grouping then one-hot encoding.

## 5. Four model families and Optuna tuning

| family | model | preprocessing | trials completed | best CV ROC-AUC | best params |
| --- | --- | --- | ---: | ---: | --- |
| logreg | LogisticRegression | scaled_ohe | - | - | not run |
| rf | RandomForestClassifier | scaled_ohe | - | - | not run |
| lgbm | LGBMClassifier | native_cat | - | - | not run |
| xgboost | XGBClassifier | native_cat | - | - | not run |

Tuning ran on `train.csv` only with 5-fold StratifiedGroupKFold (same coarse groups held together), scored by mean out-of-fold ROC-AUC, using Optuna's TPE sampler and a median pruner.

## 6. Baseline vs tuned (3 seeds x 5 folds on development data)
Matrix: 63026 rows, seeds [42, 7, 2026], 5 folds per seed.

| family | baseline | tuned | baseline mean ROC-AUC | tuned mean ROC-AUC | delta | delta std | fold wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| logreg | logreg_baseline | logreg_tuned | 0.9074 | 0.9081 | +0.0007 | 0.0021 | 9/15 |
| rf | rf_baseline | rf_tuned | 0.9268 | 0.9328 | +0.0061 | 0.0022 | 15/15 |
| lgbm | lgbm_baseline | lgbm_tuned | 0.9320 | 0.9362 | +0.0042 | 0.0025 | 15/15 |
| xgboost | xgboost_baseline | xgboost_tuned | 0.9326 | 0.9347 | +0.0021 | 0.0020 | 13/15 |

## 7. Calibration and threshold optimization

| model | Brier | log-loss | ECE (10 bins) |
| --- | ---: | ---: | ---: |
| logreg_tuned | 0.1188 | 0.3585 | 0.0084 |
| rf_tuned | 0.1021 | 0.3133 | 0.0098 |
| lgbm_tuned | 0.0999 | 0.3049 | 0.0082 |
| xgboost_tuned | 0.1011 | 0.3081 | 0.0112 |

Champion `lgbm_tuned`: best-F1 threshold **0.38416** (F1 0.825572). Full threshold table in `threshold_sweep.md`.

## 8. Champion, final holdout audit and served pipeline

Final holdout audit not run yet.

Served artifacts (in `classification/artifacts/`):

- `lgbm_tuned.joblib` - algorithm `LGBMClassifier`, threshold 0.38416, sha256 `0085bd0c6742...`

## 9. Limitations and reproduction

- This split is a grouped random split, which flatters scores compared with a true future-time split; treat the locked holdout number as the honest headline for this project.
- The `.joblib` artifacts stay local for the live demo and are not part of the submitted code.

```sh
python classification/data.py prepare --input F:/Notes/Projects/BUILD_ARTIFACT/cse382-hotel-ml/data/H2.csv --outdir data/processed --target IsCanceled
python classification/run.py tune
python classification/run.py matrix --seeds 42,7,2026 --folds 5
python classification/run.py sweep --champion <champion>
python classification/serve.py train --variant <champion> --threshold <tuned>
python classification/run.py audit --confirm-final --variant <champion> --threshold <tuned>
python classification/report.py write-report
```
