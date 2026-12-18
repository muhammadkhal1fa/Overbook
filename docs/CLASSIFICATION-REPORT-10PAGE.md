# Overbook Classification - 10-Page Summary

**Task B:** City Hotel (H2) cancellation prediction  
**Target:** `IsCanceled`  
**Prediction point:** the instant the guest clicks Book Now  
**Branch:** `app-classification`  
**Date:** 2026-12-18

---

## 1. The problem in one page

A hotel needs to know, at the moment a booking is made, how likely it is that the room will be released. That probability can support a deposit request, an overbooking decision, or a retention offer. The model therefore uses only information available at the Book Now click. Anything recorded later - confirmation wait, room assignment, amendments, the final status - or any indirect PMS-snapshot proxy is outside the contract.

The raw data is the City Hotel H2 booking stream: **79,330 bookings x 31 columns**, arrival years 2015-2017, with a **41.73%** raw cancellation rate (**41.79%** across the **79,160** clean rows). This is a moderate class imbalance, not a rare-event problem. Accuracy is a poor headline because always predicting "not canceled" is 58.27% accurate on the raw stream while catching nothing. The project reports ranking (ROC-AUC, PR-AUC), probability quality (Brier, log loss, ECE), and decision quality (F1 and cost-weighted thresholds).

The final design is compact and deliberate:

- 17 raw pre-booking fields (16 passed through as model inputs + `ArrivalDateYear` used only for `coarse_group_key()` and `ArrivalDayOfWeek`),
- 16 banned columns (including 7 indirect/PMS-artifact exclusions),
- 6 engineered features expanding into **22 model columns** (13 numeric + 9 categorical),
- 2 unsupervised preprocessing branches (`native_cat` and `scaled_ohe`),
- 4 model families, 8 registered variants,
- 175 Optuna trials (`40 + 25 + 60 + 50`),
- 3 seeds x 5 coarse-grouped folds,
- zero target encoding,
- one SHA-256-locked holdout (`16,087` rows, `lock_verified: true`),
- one self-contained served pipeline (`lgbm_tuned.joblib`).

---

## 2. Architecture at a glance

![One-glance architecture](classification-architecture.svg)

The interactive Archify diagram is [`classification-architecture.html`](classification-architecture.html); the static export is [`classification-architecture.svg`](classification-architecture.svg).

```text
Booking data (H2 CSV or 17-field JSON)
        |
        v
Classification UI  --->  FastAPI backend  --->  Predictor
                                                   |
             +-------------------+-----------------+------------------+
             |                   |                                    |
             v                   v                                    v
      Model registry       Input schema                   Training fingerprints
             |
             v
   Saved LightGBM pipeline
             |
             v
   Feature engineer (add_features: 17 raw -> 22 model columns)
             |
             v
   Preprocessors (native_cat | scaled_ohe)
             |
             v
   Threshold policy (0.366686 OOF F1)
             |
             v
   Prediction result (probability + label + calibration)

Offline: H2 training data -> grouped CV / Optuna / sweep -> audit -> Export
         Export -> registry + pipeline + schema + training fingerprints
```

The key architectural fact is that **the saved artifact is the whole pipeline**, not just the estimator. Feature engineering (`add_features`), imputation, scaling, category vocabularies, and the classifier travel together. The app's predictor only validates, prepares raw fields, and calls the artifact. This removes train/serve skew by construction.

The app contract is registry-driven: `application/models/classification/registry.json` names the default model, file, threshold (`0.366686`), target, `"cv"` metrics, `"test"` metrics with `"test_source": "locked_holdout"`, training rows (`63,073`), raw feature count (`17`), sklearn version (`1.7.2`), and development data SHA-256. `input_schema.json` drives validation and the live form. `training_rows.npy` supports the "value never seen in training" notice.

---

## 3. Data decisions

### 3.1 Keep all valid room bookings

The canonical dataset keeps every valid room booking after removing **170 impossible PMS glitches** (167 zero-guest rows, 2 rows with `Babies > 4`, 1 row with `ADR > 1000` at 5400, 0 negative ADR). That leaves **79,160 clean rows** (`41.79%` / `0.417863` cancellation rate).

Real operational edge cases stay: complimentary ADR-zero bookings, children-only adjoining rooms, and high but believable prices. The project prefers realism to cosmetic clipping.

Exact pre-booking twins are real group/agency/multi-room bookings, not corruption. Under the 17-field `fine_group_key`, multi-row blocks (`37,147` rows) are **55.13%** canceled versus **29.99%** for singletons (`42,013` rows). Dropping duplicates would shift the prior down toward 30% and change what the probabilities mean. The canonical run therefore keeps the operational stream and evaluates across row-weighted, block-uniform, and singleton-only views.

### 3.2 Group before evaluating

Two keys are defined in [`classification/schema.py`](../classification/schema.py):

- **Fine key (`fine_group_key`):** hash of the 17 pre-booking fields (`PREBOOKING_COLUMNS`); identifies exact pre-booking twins (`48,898` fine groups, `42,013` singletons, max block size `180`) and supplies block/singleton weights.
- **Coarse key (`coarse_group_key`):** for agency/group/TA/corporate reservations (`Agent` present or `MarketSegment` in `{"Groups", "Offline TA/TO", "Online TA", "Corporate"}`), hash of `Agent`, arrival date, booking date (`arrival - LeadTime`), and `MarketSegment`; sibling rooms of one reservation stay together. Direct bookings fall back to the fine key (`39,397` coarse groups).

Under a fine-only split, **2,526 coarse groups** would have crossed folds. By construction, every fine group is nested inside a single coarse group.

### 3.3 Split and holdout

The outer split is `StratifiedGroupKFold(n_splits=5, shuffle=True, seed=42)` grouped by `coarse_group_key`: fold 0 is the holdout (**16,087 rows**, `8,003` coarse groups, `9,882` fine groups, `8,511` singletons, positive rate **42.52%**), and folds 1-4 form the development set (**63,073 rows**, `31,394` coarse groups, `39,016` fine groups, `33,502` singletons, positive rate **41.60%**). Both coarse-group and fine-group overlaps between development and holdout are **0**.

The holdout is set read-only and locked in `data/processed/holdout.lock.json` (`holdout_sha256: 5b5f59b2ec9027a0ea1841d74a5244814b445c83e58cebdd563cb172f256bf82`). The audit command requires `--confirm-final`, verifies the lock, and refuses a second read without an explicit overwrite flag.

---

## 4. Features and preprocessing

### 4.1 The 17 raw pre-booking fields

[`classification/schema.py`](../classification/schema.py) defines **17** raw pre-booking fields (`PREBOOKING_COLUMNS`):

- **10 numeric (`RAW_NUMERIC_PREBOOKING`):** `LeadTime`, `ArrivalDateYear`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `ADR`, `IsCompany`.
- **7 categorical (`RAW_CATEGORICAL_PREBOOKING`):** `ArrivalDateMonth`, `Meal`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `Agent`, `CustomerType`.

`IsCompany` replaces the raw `Company` ID, which is about 95% missing; binary presence captures the corporate signal without sparse-ID memorization. `Agent` stays categorical with trailing `.0` stripped (`clean_agent_id`) and missing values kept as a distinct `Missing` level. `ArrivalDateYear` is used only for `coarse_group_key()` and to derive `ArrivalDayOfWeek`, then dropped so the model never memorizes historical calendar years; thus **16** raw fields pass through to the model (`9` numeric + `7` categorical).

### 4.2 The 6 engineered features (22 model columns)

`add_features` in [`classification/features.py`](../classification/features.py) expands the 17 raw inputs into **22 model columns** (**13 numeric** + **9 categorical**):

| Feature | Type | Formula | Job |
| --- | --- | --- | --- |
| `TotalNights` | Numeric | `StaysInWeekendNights + StaysInWeekNights` | Length of stay in one number |
| `TotalStayCost` | Numeric | `ADR * TotalNights` | Value of the whole stay |
| `ArrivalMonthSin` | Numeric | `sin(2 * pi * (month - 1) / 12)` | Circular seasonality |
| `ArrivalMonthCos` | Numeric | `cos(2 * pi * (month - 1) / 12)` | Keeps December next to January |
| `ArrivalDayOfWeek` | Categorical | 3-letter weekday `"Mon".."Sun"` (or `"Missing"`) | Arrival-day pattern without `ArrivalDateYear` |
| `Agent_MarketSegment` | Categorical | `Agent + "_" + MarketSegment` | Interaction for linear learners |

The registry reports `features: 17` because callers supply the 17 raw fields; `add_features` drops `ArrivalDateYear` and emits the 22 clean model columns internally.

### 4.3 Leakage audit and the 16 banned columns

`schema.BANNED` enforces a strict Book Now firewall over **16 banned columns**, verified by `assert_no_leakage`:

- **Direct leaks (2):** `ReservationStatus`, `ReservationStatusDate`.
- **Post-booking & PMS-workflow leaks (3):** `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`.
- **Structural / target / ID exclusions (4):** `IsCanceled` (target), `ArrivalDateWeekNumber` (disagrees with true arrival date in 53.8% of rows), `Company` (95% missing; replaced by `IsCompany`), `SourceRowNumber`.
- **Indirect, temporal, and PMS-artifact bans (7):** `RequiredCarParkingSpaces` (often updated at pre-arrival/check-in), `DepositType` (hotel payment/batch regime proxy), `TotalOfSpecialRequests` (post-booking/engagement proxy), `Country` (high-cardinality channel/regime proxy), `PreviousCancellations`, `IsRepeatedGuest`, and `PreviousBookingsNotCanceled` (cumulative PMS-snapshot history counters that can leak concurrent/future activity).

`TotalGuests` and target encoding are also set aside: `Adults`, `Children`, and `Babies` remain explicit, and avoiding target-derived features keeps every preprocessing step strictly unsupervised.

### 4.4 Plain-DataFrame refactor and two unsupervised branches

[`classification/features.py`](../classification/features.py) uses a stateless plain-DataFrame design instead of custom wrapper classes:

- `add_features` (wrapped in `FunctionTransformer(add_features, feature_names_out=engineered_feature_names)`) normalizes inputs, validates pre-booking columns, enforces `assert_no_leakage`, computes the 6 engineered features, and returns the 22 model columns.
- `signed_log1p` is a top-level picklable function wrapped in `FunctionTransformer`.
- Both `ColumnTransformer` branches call `.set_output(transform="pandas")` so feature names and pandas dtypes flow cleanly to downstream estimators.
- `RareCategoryGrouper(min_frequency=10)` maps infrequent levels to `__OTHER__` while keeping `Missing` distinct.

The two preprocessing branches (`PREPROCESSINGS`) are:

- **`native_cat` (LightGBM, XGBoost):** median imputation with missing indicators on the 13 numeric columns; `RareCategoryGrouper(min_frequency=10)` outputting pandas `category` dtype on the 9 categorical columns for native tree splits.
- **`scaled_ohe` (Logistic Regression, Random Forest, PCA, LDA):** median imputation with missing indicators, `signed_log1p` + `RobustScaler` for skewed money/duration columns (`LeadTime`, `ADR`, `TotalStayCost`), `StandardScaler` for the remaining 10 numeric columns, `RareCategoryGrouper(min_frequency=10)` plus `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` (326 dense features on dev).

Every learned statistic is fitted inside the training fold only. Unweighted classes preserve the base rate, and decision trade-offs are handled at the probability threshold.

---

## 5. Models, tuning, and evaluation

### 5.1 The four-family portfolio

| Family | Variants | Preprocessing | Role |
| --- | --- | --- | --- |
| Logistic Regression | `logreg_baseline`, `logreg_tuned` | `scaled_ohe` | Interpretable linear reference |
| Random Forest | `rf_baseline`, `rf_tuned` | `scaled_ohe` | Bagging and nonlinear interactions |
| LightGBM | `lgbm_baseline`, `lgbm_tuned` | `native_cat` | Fast native-categorical boosting; served champion |
| XGBoost | `xgboost_baseline`, `xgboost_tuned` | `native_cat` | Complementary depth-wise boosting |

Historical families (HistGradientBoosting, CatBoost, MLP, RBF SVM, ExtraTrees, stacking) remain archived in `docs/BRANCH-COMPARISON.md`, `docs/classification-report.md`, and `results/leaderboard.md`. The focused four-family portfolio provides a uniform sklearn pipeline format, small dependency footprint, predictable CPU cost, and clean ablation across linear, bagging, and boosting paradigms.

### 5.2 Optuna tuning

Optuna runs on development rows only (`train.csv`, 5 coarse-grouped folds, seed 42, `TPESampler(multivariate=True)`, `MedianPruner`, fingerprinted SQLite studies) optimizing mean OOF ROC-AUC:

| Family | Trials (pruned) | Best tuning ROC-AUC | Frozen `TUNED_PARAMS` highlights |
| --- | ---: | ---: | --- |
| `logreg` | 40 (4) | 0.7999 | `penalty="l2"`, `C=0.2210` |
| `rf` | 25 (0) | 0.8356 | `n_estimators=313`, `max_depth=16`, `min_samples_leaf=5`, `max_features=0.3` |
| `lgbm` | 60 (1) | 0.8423 | `n_estimators=1044`, `learning_rate=0.0129`, `num_leaves=45`, `min_child_samples=29`, `cat_smooth=23.08` |
| `xgboost` | 50 (0) | 0.8427 | `n_estimators=400`, `learning_rate=0.0268`, `max_depth=8`, `min_child_weight=8.81`, `gamma=1.84` |

Total tuning budget: **175 trials**. Final parameters are frozen in `classification/models.py` (`TUNED_PARAMS`).

### 5.3 Evaluation suite

| Command | Question |
| --- | --- |
| `run.py tune` | Which hyperparameters maximize 5-fold grouped OOF ROC-AUC? |
| `run.py matrix` | How do all 8 variants compare across 3 seeds x 5 folds (`120` trials)? |
| `run.py dimreduce` | Does PCA/LDA help, or does raw structure carry more? |
| `run.py sweep` | What threshold, calibration, and cost trade-off do OOF predictions imply? |
| `run.py audit --confirm-final` | Single locked-holdout evaluation of the frozen champion |

### 5.4 Matrix CV comparison and triple-view metrics

Across **3 seeds (`42, 7, 2026`) x 5 coarse-grouped folds** on the **63,073** development rows (all 120 trials succeeded):

| Variant | ROC-AUC | PR-AUC | F1 (@0.50) | Accuracy | Precision | Recall | Brier | Log Loss | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `logreg_baseline` | 0.7998 | 0.7829 | 0.6496 | 0.7341 | 0.7183 | 0.5932 | 0.1727 | 0.5197 | 9.31 |
| `logreg_tuned` | 0.8005 | 0.7850 | 0.6494 | 0.7346 | 0.7203 | 0.5915 | 0.1720 | 0.5174 | 8.33 |
| `rf_baseline` | 0.8313 | 0.8202 | 0.6495 | 0.7591 | 0.8217 | 0.5372 | 0.1616 | 0.4915 | 12.14 |
| `rf_tuned` | 0.8347 | 0.8212 | 0.6433 | 0.7600 | 0.8408 | 0.5211 | 0.1570 | 0.4737 | 21.48 |
| `lgbm_baseline` | 0.8364 | 0.8235 | 0.6673 | 0.7620 | 0.7958 | 0.5746 | 0.1545 | 0.4660 | 6.63 |
| **`lgbm_tuned`** | **0.8407** | **0.8282** | **0.6738** | **0.7646** | **0.7941** | **0.5853** | **0.1525** | **0.4611** | **9.93** |
| `xgboost_baseline` | 0.8378 | 0.8252 | 0.6773 | 0.7624 | 0.7774 | 0.6003 | 0.1545 | 0.4686 | 10.02 |
| `xgboost_tuned` | 0.8406 | 0.8286 | 0.6778 | 0.7667 | 0.7954 | 0.5908 | 0.1526 | 0.4612 | 8.36 |

Paired tuning improved every family consistently across the 15 folds: `logreg` +0.0006 (`12/15` wins), `rf` +0.0034 (`13/15`), `lgbm` +0.0043 (`13/15`), and `xgboost` +0.0028 (`12/15`). `lgbm_tuned` won champion selection on development folds with the highest mean ROC-AUC (**0.8407**), lowest Brier (**0.1525**), and lowest log loss (**0.4611**).

**Triple-view metrics (`lgbm_tuned`, 15-fold dev mean ROC-AUC):**
- **Row-weighted:** **0.8407** (each booking counts once; operational stream).
- **Block-uniform:** **0.7610** (each row weighted by `1 / fine_block_size`; each unique profile counts once).
- **Singleton-only:** **0.7503** (bookings without an exact twin; out-of-profile generalization).

### 5.5 Calibration and thresholds

On seed-42 5-fold OOF predictions (`63,073` dev rows), `lgbm_tuned` achieves the best probability calibration:

| Variant | Brier | Log Loss | ECE (10 bins) |
| --- | ---: | ---: | ---: |
| `logreg_tuned` | 0.1720 | 0.5169 | 0.0307 |
| `rf_tuned` | 0.1568 | 0.4731 | 0.0195 |
| **`lgbm_tuned`** | **0.1519** | **0.4594** | **0.0130** |
| `xgboost_tuned` | 0.1520 | 0.4596 | 0.0135 |

For `lgbm_tuned`, the exact OOF precision-recall F1 optimum is threshold **0.366686** (**OOF F1 = 0.72138**; best 0.05-grid point `0.35` gives F1 `0.7195`, catching `3,387` cancellations per 10,000 bookings with `1,868` false alarms). Cost-ratio thresholds follow `t* = C_FP / (C_FP + C_FN)`: `0.67` for FN:FP = 1:2 and `0.75` for 1:3, with full per-10,000-booking operational tables in [`threshold_sweep.md`](../classification/experiments/results/taskb/sweep/threshold_sweep.md).

### 5.6 Uncertainty

The 2,000-draw paired coarse-block bootstrap resamples whole reservation blocks (`31,394` blocks on dev; `8,003` blocks on holdout) to respect within-reservation correlation:

- **Development OOF (`lgbm_tuned`, seed 42):** row-weighted ROC-AUC **0.8420** (95% CI `0.8291-0.8535`), block-uniform ROC-AUC **0.7608** (95% CI `0.7555-0.7661`).
- **Locked Holdout (`lgbm_tuned`):** row-weighted ROC-AUC **0.8502** (95% CI `0.8291-0.8690`), block-uniform ROC-AUC **0.7635** (95% CI `0.7527-0.7740`).

### 5.7 PCA and LDA (`dimreduce`)

PCA (`PCA(n_components=0.95)`, selecting 34 components per fold; `retained_n_components = 50` on the diagnostic variance grid at `97.82%` cumulative variance vs `93.66%` at 30) and LDA (1 component) are fitted strictly inside training folds on the 326-column `scaled_ohe` matrix:

| Model | Raw ROC-AUC | PCA ROC-AUC | LDA ROC-AUC | Raw PR-AUC | PCA PR-AUC | LDA PR-AUC | Features (raw / PCA / LDA) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `logreg_baseline` | 0.7999 | 0.7727 | 0.7989 | 0.7836 | 0.7575 | 0.7799 | 326 / 34 / 1 |
| `rf_baseline` | 0.8312 | 0.7876 | 0.7531 | 0.8198 | 0.7609 | 0.7303 | 326 / 34 / 1 |
| `lgbm_baseline` | 0.8365 | 0.8042 | 0.7926 | 0.8245 | 0.7884 | 0.7703 | 326 / 34 / 1 |
| `xgboost_baseline` | 0.8400 | 0.8059 | 0.7923 | 0.8271 | 0.7890 | 0.7700 | 326 / 34 / 1 |

Every model degrades under PCA and LDA (tree baselines drop 0.032-0.034 ROC-AUC under PCA and 0.044-0.078 under LDA), confirming that axis-aligned splits on the unprojected features carry the strongest predictive signal.

---

## 6. Served model, export, and final locked holdout audit

### 6.1 Served artifact and registry contract

The exported default artifact is `lgbm_tuned` (`application/models/classification/lgbm_tuned.joblib`, identical to `classification/artifacts/lgbm_tuned.joblib`):

| Property | Value |
| --- | --- |
| Algorithm | `LGBMClassifier` (`lgbm_tuned`) |
| Training rows (`train.csv`) | `63,073` |
| Raw input features | `17` (`22` model columns internally) |
| Decision threshold | `0.366686` (dev OOF F1-optimal) |
| Artifact SHA-256 | `f8b08f9ddb0b8164cc7868ec0651f44362d27429e5c76466e450caaee0f9c46a` |
| `data_sha256` (`train.csv`) | `96d7a22945f9bbf83a6c865f38cec53ca491cd217b34d4525a261f5942a41f05` |
| `holdout_sha256` (`holdout.csv`) | `5b5f59b2ec9027a0ea1841d74a5244814b445c83e58cebdd563cb172f256bf82` |
| `sklearn_version` | `1.7.2` |

`classification/export.py` writes `application/models/classification/registry.json` with a clean separation between development cross-validation and the locked test evaluation:
- `"cv"` stores the seed-42 5-fold OOF metrics (`roc_auc: 0.84229`, `f1: 0.72133`, `brier: 0.15187`, `log_loss: 0.45942`), mirrored under `"validation"`.
- `"test"` stores the locked holdout metrics at threshold `0.366686` together with `"test_source": "locked_holdout"`, loaded from `final_audit.json` (or marked `"pending_final_audit"` if audited later).

### 6.2 Final Locked Holdout Audit (`lock_verified: true`)

Executed once on the frozen `lgbm_tuned` model over the **16,087** locked holdout bookings (`final_audit.json`):

| Metric | @0.50 | @0.366686 (Tuned) |
| --- | ---: | ---: |
| **ROC-AUC** | 0.85008 | **0.85008** |
| **PR-AUC** | 0.84303 | **0.84303** |
| **F1** | 0.68862 | **0.72824** |
| **Brier** | 0.14814 | **0.14814** |
| **Log Loss** | 0.44732 | **0.44732** |
| Accuracy | 0.76963 | 0.74358 |
| Precision | 0.80956 | 0.66279 |
| Recall | 0.59912 | 0.80804 |

- **Confusion matrix @0.366686:** `TN = 6435`, `FP = 2812`, `FN = 1313`, `TP = 5527` (vs `TN = 8283, FP = 964, FN = 2742, TP = 4098` at `0.50`).
- **Holdout triple-view ROC-AUC (@tuned):** row-weighted **0.8501**, block-uniform **0.7636**, singleton-only **0.7546** (`8,511` singletons, singleton F1 `0.5762`).
- **Top permutation importances (raw columns on holdout):** `CustomerType` (`+0.1039`), `LeadTime` (`+0.0833`), `Agent` (`+0.0748`), `MarketSegment` (`+0.0334`), `ADR` (`+0.0238`).

Holdout ROC-AUC (`0.85008`) and F1 (`0.72824`) match or slightly exceed development CV (`0.8407` 15-fold mean ROC-AUC, `0.72138` OOF F1), confirming zero leakage-inflated overfitting between dev and holdout.

---

## 7. Verification

The full test suite has **45 tests** (**30 classification tests** across `classification/tests/` + **15 application tests** in `application/tests/test_app.py`), **45 passed**.

Coverage includes:

- exact 16-column `BANNED` set and Book Now leakage assertions (`test_data_leakage.py`),
- whitespace/NA/`IsCompany` normalization and glitch filtering (`170` dropped, edge cases kept),
- zero coarse-group or fine-group overlap between `train.csv` and `holdout.csv`, and fine-in-coarse nesting,
- `add_features` plain-DataFrame output (`17` raw -> `6` engineered -> `22` model columns, `ArrivalDayOfWeek` as `"Mon".."Sun"`, `ArrivalDateYear` excluded from model inputs),
- `RareCategoryGrouper` `Missing` vs `__OTHER__` separation, `native_cat` pandas categorical dtype, `scaled_ohe` uniqueness, joblib roundtrip, and four-family end-to-end smoke fit,
- `dimreduce` summary/outputs and unknown-model rejection,
- `report.py` sections, 8-variant matrix table, and paired family table,
- `serve.py` save/load/predict roundtrip, banned-column rejection, required fields, threshold override, and registry/preprocessor contracts,
- `application` live prediction, model registry loading (`"cv"` vs `"test"` with `"test_source": "locked_holdout"`), `Company`-to-`IsCompany` handling, and raw H2 sample upload scoring.

Recent pipeline commits on `app-classification`: `66a0ea4` (leakage firewall, `ArrivalDayOfWeek`, audit/export/report fixes) and `dd664ee` (plain-DataFrame `features.py` refactor, clean retrain, locked holdout audit, and app export).

---

## 8. Limits and next steps

- **Locked holdout:** already audited once (`lock_verified: true`, `ROC-AUC = 0.85008`, `F1 = 0.72824`). Do not re-tune or re-select models against this holdout; any new feature or model iteration requires a fresh evaluation split.
- **Temporal generalization:** `StratifiedGroupKFold` on coarse groups prevents booker/agency overlap, which is stricter than random CV, yet still mixes calendar periods across 2015-2017. A true future-time split remains the natural next check for forward drift.
- **Calibration:** `lgbm_tuned` already achieves ECE `0.0130` on OOF; no separate post-hoc calibrator is wrapped in the served pipeline.
- **Threshold policy:** `0.366686` maximizes F1; operational deployment should confirm the hotel's true FN:FP cost ratio against the sweep table (`0.67` for 1:2, `0.75` for 1:3).
- **Deployment:** the FastAPI app is a local demonstration without authentication or persistent upload storage.

For the complete 30-page treatment, see [`CLASSIFICATION-FULL-REPORT.md`](CLASSIFICATION-FULL-REPORT.md). For the combined source bundle, see [`../classification/ALL-CODE.md`](../classification/ALL-CODE.md), and for the generated pipeline summary, see [`../classification/CLASSIFICATION-REPORT.md`](../classification/CLASSIFICATION-REPORT.md).
