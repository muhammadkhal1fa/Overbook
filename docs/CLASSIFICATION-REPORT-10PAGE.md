# Overbook Classification - 10-Page Summary

**Task B:** City Hotel (H2) cancellation prediction  
**Target:** `IsCanceled`  
**Prediction point:** the instant the guest clicks Book Now  
**Branch:** `app-classification`  
**Date:** 2026-12-17

---

## 1. The problem in one page

A hotel needs to know, at the moment a booking is made, how likely it is that the room will be released. That probability can support a deposit request, an overbooking decision, or a retention offer. The model therefore uses only information available at the Book Now click. Anything recorded later - confirmation wait, room assignment, amendments, the final status - is outside the contract.

The raw data is the City Hotel H2 booking stream: **79,330 bookings x 31 columns**, arrival years 2015-2017, with a **41.73%** cancellation rate. This is a moderate class imbalance, not a rare-event problem. Accuracy is a poor headline because always predicting "not canceled" is 58.27% accurate while catching nothing. The project reports ranking (ROC-AUC, PR-AUC), probability quality (Brier, log loss, ECE), and decision quality (F1 and cost-weighted thresholds).

The final design is compact and deliberate:

- 24 raw pre-booking fields,
- 8 engineered features,
- 2 unsupervised preprocessing branches,
- 4 model families, 8 registered variants,
- 175 Optuna trials,
- 3 seeds x 5 coarse-grouped folds,
- zero target encoding,
- one SHA-256-locked holdout,
- one self-contained served pipeline.

---

## 2. Architecture at a glance

![One-glance architecture](classification-architecture.svg)

The interactive Archify diagram is [`classification-architecture.html`](classification-architecture.html); the static export is [`classification-architecture.svg`](classification-architecture.svg).

```text
Booking data (H2 CSV or 24-field JSON)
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
   Feature engineer (24 raw -> 32 model columns)
             |
             v
   Preprocessors (native_cat | scaled_ohe)
             |
             v
   Threshold policy (0.38416 OOF F1)
             |
             v
   Prediction result (probability + label + calibration)

Offline: H2 training data -> grouped CV / Optuna / sweep -> Export
         Export -> registry + pipeline + schema + training fingerprints
```

The key architectural fact is that **the saved artifact is the whole pipeline**, not just the estimator. Feature engineering, imputation, scaling, category vocabularies, and the classifier travel together. The app's predictor only validates, prepares raw fields, and calls the artifact. This removes train/serve skew by construction.

The app contract is registry-driven: `application/models/classification/registry.json` names the default model, file, threshold, target, CV metrics, training rows, raw feature count, sklearn version, and data hash. `input_schema.json` drives validation and the live form. `training_rows.npy` supports the "value never seen in training" notice.

---

## 3. Data decisions

### 3.1 Keep all valid room bookings

The canonical dataset keeps every valid room booking after removing **170 impossible PMS glitches** (167 zero-guest rows, 2 rows with more than four babies, 1 row with ADR 5400, 0 negative ADR). That leaves **79,160 rows**.

Real operational edge cases stay: complimentary ADR-zero bookings, children-only adjoining rooms, and high but believable prices. Winsorising ADR moved ROC-AUC by about -0.0001, which is noise. The project prefers realism to cosmetic clipping.

Exact duplicates are real group/agency/multi-room bookings, not corruption. They are **65.84% canceled** versus **30.04%** for unique profiles. Dropping them would shift the prior from about 41.7% to about 30.1% and change what the probabilities mean. The canonical run therefore keeps the operational stream and uses the dedup experiment as a sensitivity analysis.

### 3.2 Group before evaluating

Two keys are defined:

- **Fine key:** hash of the 24 pre-booking fields; identifies exact twins and supplies block/singleton weights.
- **Coarse key:** for agency/group/TA/corporate reservations, hash of Agent, arrival, booking date, country, segment, and deposit; sibling rooms of one reservation stay together. Direct bookings fall back to the fine key.

Documented runs record roughly 51.7k fine groups and 45.6k-45.7k coarse groups; between **1,694 and 1,737 blocks** would have crossed folds under a fine-only split. The exact count varies by snapshot; the structural result is stable.

### 3.3 Split and holdout

The outer split is `StratifiedGroupKFold(n_splits=5, shuffle=True, seed=42)`: fold 0 is the holdout, the other four folds are development. The holdout is set read-only and locked with SHA-256, row counts, positive rates, group counts, and singleton counts. The audit command requires `--confirm-final` and refuses a second read without an explicit overwrite flag.

Snapshots record different counts (63,328/15,832 in one current narrative, 63,026/16,134 in the served registry and generated report). Both describe the same 80/20 coarse-grouped design at different preparation/export moments. The registry is authoritative for the served artifact: **63,026 training rows**.

---

## 4. Features and preprocessing

### 4.1 The 24 raw fields

The raw contract covers the booking's commercial and behavioral profile: lead time, arrival year/month/day, stay nights, adults/children/babies, meal, country, market segment, distribution channel, repeat-guest flag, prior cancellations and prior successful bookings, reserved room type, deposit type, agent, customer type, ADR, parking spaces, special requests, and `IsCompany`.

`IsCompany` replaces the raw `Company` ID, which is about 95% missing. The presence of a company is the stable corporate signal; the sparse ID itself would mostly invite memorization. `Agent` stays categorical because an agency identifier is a behavior label, not a quantity. Missing Agent means a direct booking and remains its own `Missing` level.

### 4.2 The 8 engineered features

| Feature | Formula | Job |
| --- | --- | --- |
| `TotalNights` | weekend + week nights | Length of stay in one number |
| `TotalStayCost` | ADR x TotalNights | Value of the whole stay |
| `PriorCancelRate` | prior cancellations / max(prior total, 1) | Normalized history |
| `ArrivalMonthSin` | sin(2*pi*(month-1)/12) | Circular seasonality |
| `ArrivalMonthCos` | cos(2*pi*(month-1)/12) | Keeps December next to January |
| `Agent_MarketSegment` | Agent + MarketSegment | Interaction for linear learners |
| `Country_MarketSegment` | Country + MarketSegment | Origin/segment interaction |
| `Deposit_MarketSegment` | DepositType + MarketSegment | Rate-policy interaction |

The registry says `features: 24` because the user supplies 24 raw fields. The pipeline expands them to **32 model columns** internally.

### 4.3 What was set aside, and why

- **Raw `Company`:** replaced by `IsCompany`; the binary presence captures the stable signal without sparse-ID memorization.
- **Raw `ArrivalDateWeekNumber`:** excluded because it disagrees with the true arrival date in 53.8% of rows; reliable date parts and circular month features carry the calendar.
- **Outcome/post-booking fields:** `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, row IDs, and the target itself are outside Book Now.
- **Broad 51-feature expansion:** set aside for the focused eight. The smaller set keeps each column's job clear, reduces correlated dimensionality, and leaves interaction discovery to the trees. Historical full-engineered vs as-is evidence is preserved in the older reports.
- **Target encoding:** set aside. Native categoricals for boosters and one-hot for dense models already represent the levels; avoiding target-derived features keeps every preprocessing step unsupervised and keeps PCA/LDA diagnostics honest.
- **`TotalGuests`:** set aside because Adults, Children, and Babies are present and the model can learn its own weighting.
- **Frequency encoding:** a future experiment; rare grouping already handles the long tail.
- **Anomaly flags:** useful in earlier branches for linear/neural models; the canonical pipeline keeps raw values and lets trees split at zero.

### 4.4 Two unsupervised branches

**`native_cat` (LightGBM, XGBoost):** median imputation with missing indicators, rare-category grouping at frequency 10, pandas categorical dtype for native splits.

**`scaled_ohe` (Logistic Regression, Random Forest, dense control, PCA, LDA):** median imputation with indicators, signed log1p plus robust scaling for skewed money/duration columns, standard scaling for the rest, rare grouping, then one-hot encoding.

Every learned statistic is fitted inside the training fold. `Missing` stays distinct from `__OTHER__`. There is no target encoding anywhere. Unweighted classes preserve the base rate, and the business trade-off is handled at the threshold rather than through SMOTE or class weights.

---

## 5. Models, tuning, and evaluation

### 5.1 The four-family portfolio

| Family | Variants | Preprocessing | Role |
| --- | --- | --- | --- |
| Logistic Regression | `logreg_baseline`, `logreg_tuned` | `scaled_ohe` | Interpretable linear reference |
| Random Forest | `rf_baseline`, `rf_tuned` | `scaled_ohe` | Bagging and nonlinear interactions |
| LightGBM | `lgbm_baseline`, `lgbm_tuned` | `native_cat` | Fast native-categorical boosting; served default |
| XGBoost | `xgboost_baseline`, `xgboost_tuned` | `native_cat` | Complementary depth-wise boosting |

The portfolio spans three paradigms and two preprocessing philosophies. It is broad enough to test whether the result depends on one algorithm and small enough to tune, explain, and serve.

Historical families - HistGradientBoosting, CatBoost, MLP, RBF SVM, ExtraTrees, calibrated variants, kernels, and stacking ensembles - remain documented evidence. They were set aside for specific positive reasons: a uniform artifact format, a smaller dependency set, predictable CPU cost, and a clearer final story. Their strengths are preserved in `docs/BRANCH-COMPARISON.md`, `docs/classification-report.md`, and `results/leaderboard.md`. The optional OOF ensemble remains available as an appendix proof because it has zero meta-parameters.

### 5.2 Tuning

Optuna uses multivariate TPE to propose correlated configurations, `MedianPruner` to stop weak trials early, and a fingerprinted SQLite study to keep searches reproducible and resumable. Budgets are 40/25/60/50 = **175 trials**. Search runs on development rows only, with 5 coarse-grouped folds and ROC-AUC as the selection metric. Final parameters are frozen in `TUNED_PARAMS`, so the reported and served model are the same object.

### 5.3 Evaluation suite

| Command | Question |
| --- | --- |
| `run.py tune` | Which hyperparameters are promising? |
| `run.py matrix` | How do baseline and tuned variants compare across 3 seeds x 5 folds? |
| `run.py dimreduce` | Does PCA/LDA help, or does raw structure carry more? |
| `run.py sweep` | What threshold, calibration, and cost trade-off do OOF predictions imply? |
| `run.py audit --confirm-final` | One final holdout read |

### 5.4 Triple-view metrics

- **Row-weighted:** each booking counts once; operational.
- **Block-uniform:** each row weighted by `1 / fine_block_size`; each unique profile counts once.
- **Singleton-only:** only bookings without an exact twin; generalization.

The keep-all development views measured row **0.9352**, block **0.8883**, singleton **0.8807** with Brier **0.1007**. The dedup-training view measured 0.8364 / 0.7428 / 0.7311 with Brier 0.2523. Random CV measured 0.9504 / 0.9175 / 0.9005. The comparison motivates both keep-all and grouped evaluation without hiding the optimistic upper bound.

### 5.5 Calibration and thresholds

Brier, log loss, and 10-bin ECE are recorded with reliability curves. The exact F1 threshold comes from OOF precision-recall. Cost thresholds follow `t* = C_FP / (C_FP + C_FN)`: about 0.67 for FN:FP = 1:2 and 0.75 for 1:3. The served LightGBM threshold is **0.38416**, the OOF F1 optimum. The cost table translates thresholds into flagged, caught, missed, and false-alarm counts per 10,000 bookings.

### 5.6 Uncertainty

The 2,000-draw paired coarse-block bootstrap resamples whole reservation blocks and scores both models on the same draws. Blocking respects within-reservation dependence; pairing cancels shared sample difficulty. A 15-fold paired matrix supplies the second uncertainty view.

### 5.7 PCA and LDA

PCA (95% variance) and LDA (1 component) are fitted inside folds, with a dense no-PCA control for boosters. Historical results:

| Model | Raw | PCA | LDA |
| --- | ---: | ---: | ---: |
| HistGB | 0.8865 | 0.8546 | 0.8013 |
| Random Forest | 0.8750 | 0.8541 | 0.7524 |
| Logistic Regression | 0.8066 | 0.7998 | 0.8025 |

The original representation is deployed. PCA/LDA remain valuable diagnostics: they show which structure is linear and which depends on axis-aligned interactions.

---

## 6. Served model and evidence

The default artifact is `lgbm_tuned`:

| Quantity | Value |
| --- | ---: |
| CV ROC-AUC | 0.93649 |
| CV F1 | 0.82557 |
| CV Brier | 0.09989 |
| CV log loss | 0.30486 |
| Threshold | 0.38416 |
| Training rows | 63,026 |
| Raw input features | 24 |
| Artifact SHA-256 | `0085bd0c674229097166b368184dbd2b277ef37a7c90bd157e40d1a1e11f57e9` |

These are cross-validation metrics stored with the artifact. They are not a new holdout score. The holdout has not been read in the canonical branch.

Historical phase-1 context: deduplicated champion `histgb_plain` reached dev ROC-AUC **0.8875 +/- 0.0042** and a spent holdout **0.8854**. The broad leaderboard's top variants sat within about 0.005 ROC-AUC, roughly one fold standard deviation. That is why the project emphasizes paired comparisons, calibration, and a small final portfolio rather than a single leaderboard winner.

---

## 7. Verification

The classification suite has **29 tests**; with **15 application tests** the full suite is **44 tests**, last run **44 passed** in about 86 seconds.

Coverage includes:

- exact banned set and leakage assertions,
- whitespace/NA/IsCompany normalization,
- glitch filtering and grouped split overlap,
- fine groups nested in coarse groups,
- dimreduce output and unknown-model rejection,
- eight engineered features and Missing vs Other separation,
- native categorical dtype and four-family smoke,
- report sections and paired table,
- save/load/predict round trip, banned-column rejection, required fields, threshold override,
- registry/preprocessor contract and exact F1 threshold,
- app saved-model reproduction, live classification prediction, Company-to-IsCompany, raw H2 sample upload.

The only warnings are scikit-learn version notices from unpickling estimators saved under 1.8.0 into 1.7.2. They are recorded as an environment caveat, not a test failure.

The latest cleanup commit `7f61e5b` removed dead code and duplicate helpers across 11 files (170 insertions, 280 deletions), and `d3b5880` added the code report. The 44-test suite, lint checks, import checks, export CLI check, and `git diff --check` were the acceptance gate.

---

## 8. Limits and next steps

- **Final holdout:** not read. Run `run.py audit --confirm-final` only after the champion is frozen.
- **Nested CV:** documented future refinement; current CV is selection evidence and the holdout is the independent check.
- **Calibration:** measured; a separate calibrator is not in the served pipeline.
- **Ensemble:** optional OOF blend remains an appendix proof.
- **Count/frequency encoding and country provenance:** future paired experiments.
- **Threshold policy:** F1 and cost tables are available; the hotel's exact cost matrix should be agreed with stakeholders.
- **Deployment:** the app is a local demonstration without authentication or persistent upload storage.

For the complete 30-page treatment, see [`CLASSIFICATION-FULL-REPORT.md`](CLASSIFICATION-FULL-REPORT.md). For the combined source bundle with this architecture overview, see [`../classification/ALL-CODE.md`](../classification/ALL-CODE.md).
