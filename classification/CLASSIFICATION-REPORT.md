# CSE382 Task B - City Hotel (H2) Cancellation Classification

## 1. Problem framing and prediction point

Binary classification of `IsCanceled` (Canceled + No-Show) for the City Hotel H2 dataset.
Only information available when the guest clicks Book Now is used; anything recorded later is banned.
Prediction point: **the instant the guest clicks Book Now**.

## 2. Data understanding and split

- Raw rows: 79330
- Impossible glitch rows dropped: 170 (zero guests=167, babies>4=2, ADR>1000=1, ADR<0=0)
- Valid room bookings kept: 79160 (fine groups=48898, coarse groups=39397)
- Cancellation rate: raw=0.41727 / clean=0.417863
- Train rows: 63073 / locked holdout rows: 16087
- Cancellation rate: train=0.415994 / holdout=0.425188
- Split: 60,000-ish development rows and one held-out fold, grouped by coarse key so the same booker never appears in both parts. The holdout is read once, at the end.

## 3. Leakage audit

Banned columns (recorded after the booking, or giving away the answer): `IsCanceled`, `ArrivalDateWeekNumber`, `Country`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `AssignedRoomType`, `BookingChanges`, `DepositType`, `Company`, `DaysInWaitingList`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`, `ReservationStatus`, `ReservationStatusDate`.

Kept features (17): `LeadTime`, `ArrivalDateYear`, `ArrivalDateMonth`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `Meal`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `Agent`, `CustomerType`, `ADR`, `IsCompany`.

### Leakage classification & audit notes (CSE382 Section 16)

**Direct leaks (dropped in `schema.BANNED`):**
- `ReservationStatus`: Post-outcome stay/cancellation status (`Canceled`, `Check-Out`, `No-Show`); directly encodes the target `IsCanceled`.
- `ReservationStatusDate`: Date when the final reservation status was recorded; reveals both the outcome and its timing.

**Post-booking & PMS-artifact leaks (dropped in `schema.BANNED`):**
- `AssignedRoomType`: Final room type assigned at check-in or allocation, which can reflect post-booking upgrades or check-in events.
- `BookingChanges`: Cumulative count of modifications made over the reservation's lifetime after initial booking.
- `DaysInWaitingList`: Days spent on a waitlist between initial hold and confirmation (post-submission PMS workflow state).
- Also banned in `schema.BANNED`: `ArrivalDateWeekNumber` (calendar mismatch in 53.8% of rows), `Company` (95% missing ID replaced by `IsCompany`), `IsCanceled` (target), and `SourceRowNumber` (row-order identifier).

**Indirect, temporal, and PMS-artifact risks in pre-booking fields:**
- `RequiredCarParkingSpaces`: Frequently updated at check-in or pre-arrival in PMS exports; non-zero values correlate near-deterministically with non-cancellation and act as a late-stage PMS artifact.
- `DepositType`: `Non Refund` vs. `No Deposit` / `Refundable` reflects hotel payment/policy regimes and batch posting rules that strongly separate cancellation rates.
- `TotalOfSpecialRequests`: Can be appended by guests or staff after booking; higher counts strongly signal engaged guests who rarely cancel.
- `Country`: High-cardinality origin proxy that can encode channel/agent batching and historical regime shifts.
- `PreviousCancellations`, `IsRepeatedGuest`, `PreviousBookingsNotCanceled`: Cumulative customer-history counters in the PMS snapshot; if a guest books multiple times inside the dataset window, snapshot totals can reflect concurrent/future activity (indirect temporal leakage) rather than true point-in-time history.
- `ArrivalDateYear`: Excluded from model inputs (used only to derive `ArrivalDayOfWeek`) because future deployment years are unseen and calendar year memorizes historical regime shifts rather than generalizable behaviour.
- `ADR` (Average Daily Rate): Retained as a valid pre-booking feature because the quoted nightly rate is known when the guest clicks Book Now (impossible PMS glitches `ADR < 0` or `ADR > 1000` are dropped, while `ADR == 0` complimentary/package bookings are kept).

## 4. Features and preprocessing

Input: 17 raw pre-booking columns (9 numeric, 7 categorical).
Engineered: 4 extra numeric features and 2 cross-category features, so the models see 22 columns in total.

| engineered feature | meaning |
| --- | --- |
| `TotalNights` | StaysInWeekendNights + StaysInWeekNights (length of stay) |
| `TotalStayCost` | ADR x TotalNights (total room cost of the booking) |
| `ArrivalMonthSin` | sin of arrival month (December and January are neighbours) |
| `ArrivalMonthCos` | cos of arrival month |
| `ArrivalDayOfWeek` | Day of week of arrival (Mon..Sun) derived from ArrivalDateYear/Month/DayOfMonth; ArrivalDateYear itself is excluded from model inputs. |
| `Agent_MarketSegment` | Agent + MarketSegment combined into one category |

Six engineered features: two booking totals (`TotalNights`, `TotalStayCost`), month-on-a-circle seasonality (`ArrivalMonthSin`, `ArrivalMonthCos`), arrival day of week (`ArrivalDayOfWeek`), and one category pairing (`Agent_MarketSegment`) so the linear model can learn interactions. `ArrivalDateYear` is used only to derive `ArrivalDayOfWeek` and is excluded from model features.

Two preprocessing branches, both fitted inside each training fold only (no target encoding):

- `native_cat` (LightGBM, XGBoost): median-impute numbers with missing indicators; group rare categories (`Missing` kept separate) and hand them to the tree model as pandas categories.
- `scaled_ohe` (LogisticRegression, RandomForest): median-impute numbers; signed log1p + robust scaling for skewed money/duration columns; standard scaling for the rest; rare-category grouping then one-hot encoding.

## 5. Four model families and Optuna tuning

| family | model | preprocessing | trials completed | best CV ROC-AUC | best params |
| --- | --- | --- | ---: | ---: | --- |
| logreg | LogisticRegression | scaled_ohe | 40 | 0.7999 | `{"penalty": "l2", "C": 0.22103472836010124}` |
| rf | RandomForestClassifier | scaled_ohe | 25 | 0.8356 | `{"n_estimators": 313, "max_depth": 16, "min_samples_leaf": 5, "max_features": 0.3, "criterion": "gini"}` |
| lgbm | LGBMClassifier | native_cat | 60 | 0.8423 | `{"n_estimators": 1044, "learning_rate": 0.012879717361792139, "num_leaves": 45, "min_child_samples": 29, "subsample": 0.7825250583245879, "colsample_bytree": 0.` |
| xgboost | XGBClassifier | native_cat | 50 | 0.8427 | `{"n_estimators": 400, "learning_rate": 0.026839416839338704, "max_depth": 8, "min_child_weight": 8.805871155012461, "subsample": 0.7108702647583997, "colsample_` |

Tuning ran on `train.csv` only with 5-fold StratifiedGroupKFold (same coarse groups held together), scored by mean out-of-fold ROC-AUC, using Optuna's TPE sampler and a median pruner.

## 6. Baseline vs tuned (3 seeds x 5 folds on development data)
Matrix: 63073 rows, seeds [42, 7, 2026], 5 folds per seed.

| family | baseline | tuned | baseline mean ROC-AUC | tuned mean ROC-AUC | delta | delta std | fold wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| logreg | logreg_baseline | logreg_tuned | 0.7998 | 0.8005 | +0.0006 | 0.0010 | 12/15 |
| rf | rf_baseline | rf_tuned | 0.8313 | 0.8347 | +0.0034 | 0.0042 | 13/15 |
| lgbm | lgbm_baseline | lgbm_tuned | 0.8364 | 0.8407 | +0.0043 | 0.0048 | 13/15 |
| xgboost | xgboost_baseline | xgboost_tuned | 0.8378 | 0.8406 | +0.0028 | 0.0031 | 12/15 |

### Full model comparison (all 8 variants)

| Variant | ROC-AUC | PR-AUC | F1 | Accuracy | Precision | Recall | Brier | Log Loss | Confusion Matrix (TN/FP/FN/TP) | Train Time (wall_s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| logreg_baseline | 0.7998 | 0.7829 | 0.6496 | 0.7341 | 0.7183 | 0.5932 | 0.1727 | 0.5197 | — | 9.31 |
| logreg_tuned | 0.8005 | 0.7850 | 0.6494 | 0.7346 | 0.7203 | 0.5915 | 0.1720 | 0.5174 | — | 8.33 |
| rf_baseline | 0.8313 | 0.8202 | 0.6495 | 0.7591 | 0.8217 | 0.5372 | 0.1616 | 0.4915 | — | 12.14 |
| rf_tuned | 0.8347 | 0.8212 | 0.6433 | 0.7600 | 0.8408 | 0.5211 | 0.1570 | 0.4737 | — | 21.48 |
| lgbm_baseline | 0.8364 | 0.8235 | 0.6673 | 0.7620 | 0.7958 | 0.5746 | 0.1545 | 0.4660 | — | 6.63 |
| lgbm_tuned | 0.8407 | 0.8282 | 0.6738 | 0.7646 | 0.7941 | 0.5853 | 0.1525 | 0.4611 | — | 9.93 |
| xgboost_baseline | 0.8378 | 0.8252 | 0.6773 | 0.7624 | 0.7774 | 0.6003 | 0.1545 | 0.4686 | — | 10.02 |
| xgboost_tuned | 0.8406 | 0.8286 | 0.6778 | 0.7667 | 0.7954 | 0.5908 | 0.1526 | 0.4612 | — | 8.36 |

### PCA & LDA dimensionality reduction

PCA explained-variance summary: `retained_n_components` = **50** for 95% cumulative variance.

| Model | Original (`raw`) ROC-AUC | PCA ROC-AUC | LDA ROC-AUC | Original (`raw`) PR-AUC | PCA PR-AUC | LDA PR-AUC | Features (raw / PCA / LDA) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| logreg_baseline | 0.7999 | 0.7727 | 0.7989 | 0.7836 | 0.7575 | 0.7799 | 326 / 34 / 1 |
| rf_baseline | 0.8312 | 0.7876 | 0.7531 | 0.8198 | 0.7609 | 0.7303 | 326 / 34 / 1 |
| lgbm_baseline | 0.8365 | 0.8042 | 0.7926 | 0.8245 | 0.7884 | 0.7703 | 326 / 34 / 1 |
| xgboost_baseline | 0.8400 | 0.8059 | 0.7923 | 0.8271 | 0.7890 | 0.7700 | 326 / 34 / 1 |

## 7. Calibration and threshold optimization

| model | Brier | log-loss | ECE (10 bins) |
| --- | ---: | ---: | ---: |
| logreg_tuned | 0.1720 | 0.5169 | 0.0307 |
| rf_tuned | 0.1568 | 0.4731 | 0.0195 |
| lgbm_tuned | 0.1519 | 0.4594 | 0.0130 |
| xgboost_tuned | 0.1520 | 0.4596 | 0.0135 |

Champion `lgbm_tuned`: best-F1 threshold **0.366686** (F1 0.721377). Full threshold table in `threshold_sweep.md`.

## 8. Champion, final holdout audit and served pipeline

Champion: `lgbm_tuned` (chosen using development folds only). Holdout rows: 16087, threshold: 0.366686.

| metric | @0.50 | @tuned threshold |
| --- | ---: | ---: |
| roc_auc | 0.8501 | 0.8501 |
| pr_auc | 0.8430 | 0.8430 |
| f1 | 0.6886 | 0.7282 |
| brier | 0.1481 | 0.1481 |
| log_loss | 0.4473 | 0.4473 |
| accuracy | 0.7696 | 0.7436 |
| precision | 0.8096 | 0.6628 |
| recall | 0.5991 | 0.8080 |

Confusion matrix @tuned: {'tn': 6435, 'fp': 2812, 'fn': 1313, 'tp': 5527}.
Top permutation importances (raw input columns): `CustomerType` (+0.1039), `LeadTime` (+0.0833), `Agent` (+0.0748), `MarketSegment` (+0.0334), `ADR` (+0.0238).

Served artifacts (in `classification/artifacts/`):

- `lgbm_tuned.joblib` - algorithm `LGBMClassifier`, threshold 0.366686, sha256 `f8b08f9ddb0b...`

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
