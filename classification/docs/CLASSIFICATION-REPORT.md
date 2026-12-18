# Overbook Classification Technical Report: City Hotel (H2) Cancellation Prediction

**Course & Track:** CSE382 / Khalifa ML — Task B Binary Classification  
**Target:** `IsCanceled` (Canceled or No-Show vs. Check-Out)  
**Prediction Point:** The instant the guest clicks **Book Now**  
**Model & Served Default:** `lgbm_tuned` (`LGBMClassifier`, `scikit-learn 1.8.0` served / `1.7.2` holdout audit)  
**Interactive Companions:** [PROJECT-MAP.html](PROJECT-MAP.html) (module & artifact map) · [DATA-EVIDENCE.html](DATA-EVIDENCE.html) (live charts, confusion matrices, sweep explorer, and source evidence)  
**Document Date:** 2026-12-18

---

## 1. Executive Summary

This technical report presents the architecture, methodological decisions, empirical evidence, and single-use locked holdout audit for **Overbook Task B**, a cancellation-prediction system for City Hotel (**H2.csv**). The objective is to estimate the probability that a newly submitted room booking will ultimately be canceled or result in a no-show (`IsCanceled = 1`) at the exact instant the guest clicks **Book Now**—before confirmation, check-in, room assignment, or any post-booking Property Management System (PMS) updates.

Every engineering and modeling decision flows from that single product constraint. Enforcing a strict Book Now leakage firewall removed 16 columns from the feature space (9 direct, post-booking, identifier, or corrupt-calendar columns plus 7 indirect, regime, or cumulative PMS-snapshot columns) and excluded `ArrivalDateYear` from model inputs after deriving arrival weekday and grouping keys. The resulting canonical design operates over **17 raw pre-booking fields**, engineers **6 domain-motivated features**, and feeds **22 clean model columns** (`13` numeric and `9` categorical) into two fully unsupervised preprocessing branches (`native_cat` and `scaled_ohe`) with **zero target encoding**.

Across **15 paired coarse-grouped cross-validation folds** (`3 seeds x 5 folds` on **63,073** development rows), **8 registered variants** spanning 4 model families (Logistic Regression, Random Forest, LightGBM, XGBoost) were evaluated after **175 Optuna tuning trials**. Selected strictly on cross-validation without touching the holdout, **`lgbm_tuned`** emerged as the CV champion with a 15-fold mean **ROC-AUC of 0.8407 ± 0.0075**, **PR-AUC of 0.8282**, **Brier score of 0.1525**, and **Log Loss of 0.4611**, while leading on both block-uniform (**0.7610**) and singleton-only (**0.7503**) evaluation views. On 5-fold out-of-fold predictions (`seed=42`), `lgbm_tuned` achieves an Expected Calibration Error (`ECE_10`) of **0.0130** (`Brier = 0.1519`, `Log Loss = 0.4594`) and an exact F1-optimal decision threshold of **0.366686** (`best_f1_exact = 0.721377`).

Following model freeze and SHA-256 verification (`lock_verified: true`), the single-use locked holdout (**16,087 rows**) was audited once. At the pre-registered threshold **0.366686**, `lgbm_tuned` achieves **ROC-AUC = 0.85008**, **PR-AUC = 0.84303**, **F1 = 0.72824**, **Accuracy = 0.74358**, **Precision = 0.66279**, **Recall = 0.80804**, **Brier = 0.14814**, and **Log Loss = 0.44732** (`TN = 6,435`, `FP = 2,812`, `FN = 1,313`, `TP = 5,527`). For interactive inspection of all metrics, distributions, and diagnostic plots, refer to the companion evidence dashboard in [DATA-EVIDENCE.html](DATA-EVIDENCE.html).

| Stage / Artifact | Scope | Key Result / Metric | Ground-Truth Source |
| :--- | :--- | :--- | :--- |
| Raw & Clean Dataset | `H2.csv` (`31` source cols) | `79,330` raw → `170` glitches dropped → `79,160` clean (`41.79%` canceled) | `data/processed/clean_report.json` |
| Coarse-Grouped Split | `StratifiedGroupKFold` (`k=5`, `seed=42`) | `63,073` dev (`41.60%`) / `16,087` locked holdout (`42.52%`), `0` overlaps | `data/processed/holdout.lock.json` |
| Feature Contract | Strict Book Now firewall | `16` banned cols (`step1_schema.BANNED`); `17` raw → `6` eng. → `22` model cols | `classification/src/step1_schema.py`, `leakage_audit.json` |
| 15-Fold CV Champion | `lgbm_tuned` (`3 seeds x 5 folds`) | ROC-AUC `0.8407 ± 0.0075`, PR-AUC `0.8282`, Brier `0.1525` | `classification/experiments/results/taskb/trials.jsonl` |
| OOF Calibration & Threshold | `lgbm_tuned` (`5` folds, `seed=42`) | Threshold `0.366686` (`F1 = 0.72138`), `ECE_10 = 0.0130`, Brier `0.1519` | `calibration.json`, `threshold_sweep.json` |
| Locked Holdout Audit | `16,087` rows (`lock_verified: true`) | ROC-AUC `0.85008`, PR-AUC `0.84303`, F1 `0.72824` (`@0.366686`) | `final_audit.json` |
| Served App Contract | `application/models/classification/` | `8` exported `.joblib` models (`lgbm_tuned` `2,300,102` B), `sklearn 1.8.0`, `49` passing tests | `registry.json`, `manifest.json` |

---

## 2. File Layout & System Architecture (Levels 0 & 1)

### 2.1 Ordered Package Layout (Level 0)

The `classification/` package is structured as an ordered, single-responsibility sequence (`classification/src/step1_schema.py` through `step8_report.py`), orchestrated through one unified CLI entrypoint (`classification/main.py`). Training artifacts and frozen holdout records reside in `classification/artifacts/`, documentation and Archify diagrams live in `classification/docs/`, and the exported runtime contract sits in `application/models/classification/`.

![Level 0 Complete File and Module Map](arch-L0-files.svg)

### 2.2 System & App Boundary (Level 1)

The classification system enforces a hard architectural boundary between **offline research, tuning, and auditing** (`classification/`) and **real-time application serving** (`application/`). Rather than duplicating feature extraction or encoding logic in the web backend, the offline pipeline exports all **8 trained `scikit-learn` pipelines** (4 tuned + 4 baseline across 4 model families, led by champion `lgbm_tuned.joblib`) alongside immutable JSON contracts and training-row fingerprints. The live application never trains, never tunes, and never touches raw holdout data.

![Level 1 System and App Boundary](arch-L1-system.svg)

This separation guarantees **zero train/serve skew** across three execution surfaces:

1. **Offline Pipeline (`classification/main.py` & `classification/src/step1..step8`):** `step1_schema.py` defines the 17 pre-booking fields, 16-column `BANNED` firewall, and grouping keys. `step2_data.py` (`main.py prepare`) ingests `H2.csv`, drops impossible PMS glitches, and writes read-only SHA-256-locked splits (`train.csv`, `holdout.csv`). `step3_features.py` and `step4_models.py` define the canonical preprocessing branches and 8 model variants. `step5_experiments.py` orchestrates Optuna tuning (`tune`), 15-fold paired evaluation (`matrix`), PCA/LDA diagnostics (`dimreduce`), OOF calibration and thresholding (`sweep`), and the single-use holdout check (`audit --confirm-final`). `step8_report.py` (`main.py report`) summarizes disk outputs.
2. **Frozen Export Contract (`application/models/classification/`):** `step6_serve.py` (`main.py train`) evaluates 5-fold OOF metrics and fits each of the 8 model variants on all `63,073` development rows into `classification/artifacts/*.joblib` and `manifest.json`. `step7_export.py` (`main.py export`) verifies SHA-256 digests before exporting all 8 `.joblib` pipelines, model metadata separating `cv` from `test` (`registry.json`), training-only UI schema defaults (`input_schema.json`), and training-row hashes (`training_rows.npy`).
3. **Live Application (`application/`):** The shared `application/backend/core/predictor.py` contract loads the frozen `.joblib` pipelines into the FastAPI backend (`server.py`), the interactive browser workbench (`task.js`, `classification.js`), and the CLI (`application/main.py`). Incoming JSON payloads or raw H2-formatted CSV uploads pass through the exact same `normalise_frame`, `add_features`, `SimpleImputer`, and `RareCategoryGrouper` steps baked inside each pipeline.

---

## 3. Data Cleaning & Coarse-Grouped Split

### 3.1 Single-Hotel Focus and Operational Target

All modeling targets **City Hotel (`H2.csv`)** exclusively, avoiding cross-property regime mixing with Resort Hotel (`H1`). A single-hotel model reflects one consistent deposit regime, room taxonomy, corporate mix, and operational base rate. The target variable `IsCanceled` combines cancellations and no-shows into a single positive class because both outcomes leave a booked room unoccupied on arrival night. Across **79,330 raw rows** (`31` source columns), the raw cancellation rate is **41.73%** (`0.41727`). Because the positive class represents over two-fifths of the booking stream, accuracy alone is uninformative; evaluation leads with ROC-AUC, PR-AUC, probability calibration (Brier, Log Loss, ECE), and thresholded F1.

### 3.2 Conservative Glitch Filtering

To preserve real operational edge cases—such as complimentary or package rooms with `ADR == 0` and adjoining family rooms where `Adults == 0` with `Children + Babies > 0`—cleaning (`drop_impossible_glitches` in `classification/src/step2_data.py`) removes **only physically impossible PMS glitches**. Out of `79,330` raw rows, exactly **170 rows (`0.21%`)** are dropped:

- **167 rows** with zero total guests (`Adults + Children + Babies <= 0`),
- **2 rows** with anomalous infant counts (`Babies > 4`, specifically 9 and 10),
- **1 row** with an extreme rate typo (`ADR > 1000`, specifically `5400`),
- **0 rows** with negative ADR (`ADR < 0`).

This leaves **79,160 clean room bookings** with a clean cancellation rate of **41.79%** (`0.417863`). String normalization (`normalise_frame`) strips padding from all fields before mapping NA markers (`"NULL"`, `"N/A"`, `"NA"`, `"NAN"`, `"NONE"`, `"?"`, `"-"`, `""`) to missing values and strips trailing `".0"` suffixes from CSV-coerced `Agent` IDs (`clean_agent_id`). Because `Company` is missing on roughly 95% of rows, raw `Company` is replaced with a binary indicator `IsCompany` (`1` if present, `0` otherwise) before the raw ID column is banned.

### 3.3 Multi-Room Blocks vs. Singletons and Coarse Grouping

City Hotel reservations exhibit strong multi-row structure: travel agencies, tour operators, and corporate clients book multi-room blocks that share a fate. In the `79,160`-row clean dataset (`clean_report.json`), **48,898 fine groups** exist across the 17 pre-booking fields (`fine_group_key()`):

- **42,013 fine singletons** (`fine_block_size == 1`), exhibiting a **29.99%** cancellation rate,
- **37,147 rows in multi-row fine blocks** (`fine_block_size > 1`, up to a maximum block size of **180** rooms), exhibiting a **55.13%** cancellation rate.

Deleting duplicates to artificially enforce row independence would shift the training prior from **41.79%** down toward **~30%**, severely miscalibrating predicted probabilities on the live booking stream. Conversely, splitting rows randomly would place twin rooms from the same reservation in both training and validation, allowing models to memorize exact booking twins.

The pipeline resolves this dilemma with **Keep All, Group Coarsely**:

1. **All `79,160` valid room bookings are retained** so operational priors and probability calibration remain faithful to the live City Hotel stream.
2. **Coarse reservation grouping (`coarse_group_key()`)** links sibling rooms booked by the same agency or commercial segment even when individual rooms differ in `ReservedRoomType`, `Adults`, `Children`, `Babies`, or `ADR`. Whenever an `Agent` ID is present or `MarketSegment` belongs to `{"Groups", "Offline TA/TO", "Online TA", "Corporate"}`, rows are hashed by the 4-tuple `(agent, arrival_date, booking_date, segment)` where `booking_date = arrival_date - LeadTime`. Direct individual bookings fall back to `fine_group_key()` so unrelated walk-ins are not over-merged.
3. **Measured leakage closure:** Collapsing fine profiles into reservation events reduces `48,898` fine groups to **39,397 coarse groups**, catching **2,526 coarse blocks** that would otherwise straddle a fine-only split.

### 3.4 Stratified Coarse-Grouped Split & SHA-256 Lock

The outer split (`split_grouped()` in `classification/src/step2_data.py`) applies `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` using `coarse_group_key()` as the grouping variable. Fold 0 is designated the **locked holdout** (`holdout.csv`), and folds 1–4 form the **development set** (`train.csv`). Group disjointness is explicitly asserted: there are **0 coarse-group overlaps** and **0 fine-group overlaps** between development and holdout. Upon creation, `holdout.csv` is marked read-only (`stat.S_IREAD`) and fingerprinted in `data/processed/holdout.lock.json`.

| Dataset Snapshot | Rows | Positive Rate | Fine Groups | Coarse Groups | Singletons | SHA-256 Prefix |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Raw `H2.csv` | 79,330 | 0.417270 | — | — | — | — |
| Clean (`clean.csv`) | 79,160 | 0.417863 | 48,898 | 39,397 | 42,013 | `c41504af3c52...` |
| Development (`train.csv`) | 63,073 | 0.415994 | 39,016 | 31,394 | 33,502 | `96d7a22945f9...` |
| Locked Holdout (`holdout.csv`) | 16,087 | 0.425188 | 9,882 | 8,003 | 8,511 | `5b5f59b2ec90...` |

---

## 4. Leakage Firewall & Feature Engineering (Level 2)

Every column entering the modeling pipeline passes through a hard leakage firewall centralized in `classification/src/step1_schema.py` (`BANNED` and `assert_no_leakage()`) and a plain-DataFrame feature-engineering pipeline in `classification/src/step3_features.py`.

![Level 2 Data, Leakage Firewall and Feature Pipeline](arch-L2-data-features.svg)

### 4.1 The 16-Column Leakage Firewall (CSE382 Section 16 & Indirect Bans)

Enforcing a strict Book Now boundary requires banning not only obvious post-stay outcomes (`ReservationStatus`, `ReservationStatusDate`) and post-booking PMS fields, but also **7 indirect, policy-regime, and cumulative PMS-snapshot columns** that leak future or batch information inside the H2 export. In total, `step1_schema.BANNED` enforces **16 banned columns** (15 present in the `H2.csv` header, plus `SourceRowNumber`):

| Category | Banned Columns (`step1_schema.BANNED`) | Reason for Exclusion |
| :--- | :--- | :--- |
| Direct Leaks (CSE382 §16) | `ReservationStatus`, `ReservationStatusDate` | Post-stay/post-cancellation outcome and final status timestamp |
| Post-Booking / PMS | `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList` | Determined after booking via room allocation, amendments, or waitlisting |
| Corrupt Calendar | `ArrivalDateWeekNumber` | Disagrees with the true calendar arrival date in **53.8%** of rows |
| High-Cardinality ID / Target / Row Index | `Company`, `IsCanceled`, `SourceRowNumber` | `Company` (95% missing) replaced by `IsCompany`; `IsCanceled` kept only as target `y`; row index disallowed |
| Indirect / PMS-Artifact Bans (7 columns) | `RequiredCarParkingSpaces`, `DepositType`, `TotalOfSpecialRequests`, `Country`, `PreviousCancellations`, `IsRepeatedGuest`, `PreviousBookingsNotCanceled` | Parking spaces & special requests frequently updated post-booking/pre-arrival; `DepositType` & `Country` encode historical hotel policy/batching regimes; prior-history counters are cumulative PMS snapshots that leak concurrent/future activity across the dataset window |

In `data/processed/leakage_audit.json`, `14` feature columns are dropped from `H2.csv` before writing `train.csv` and `holdout.csv` (`IsCanceled` is retained as `y`, and `Company` is converted into `IsCompany` before being dropped). `assert_no_leakage()` runs at four checkpoints: data preparation (`step2_data.py`), CV experimentation (`step5_experiments.py`), final holdout audit (`main.py audit`), and live inference (`step6_serve.py`).

### 4.2 Calendar Year Exclusion & `ADR` Justification

- **`ArrivalDateYear` Exclusion:** `ArrivalDateYear` (`2015–2017`) is included in the **17 raw pre-booking input fields** (`PREBOOKING_COLUMNS`) solely to compute `coarse_group_key()` and derive the 3-letter weekday `ArrivalDayOfWeek` (`"Mon"` through `"Sun"`, or `"Missing"` if unparseable). Once `add_features()` emits `ArrivalDayOfWeek`, `ArrivalDateYear` is **dropped from `MODEL_NUMERIC_COLUMNS`** so models cannot memorize historical calendar-year regimes that will not exist for future bookings. Consequently, **16 raw fields** (`9` numeric + `7` categorical) pass directly into the model matrix alongside the 6 engineered features.
- **`ADR` Justification:** Average Daily Rate (`ADR`) is the quoted nightly room price agreed at the moment of booking (`Book Now`). Unlike Task A (where `ADR` is the regression target), in Task B `ADR` is a legitimate pre-booking commercial signal reflecting rate plan, price sensitivity, and stay value. Impossible glitches (`ADR > 1000` or `ADR < 0`) are filtered during cleaning while valid complimentary bookings (`ADR == 0`) are preserved.

### 4.3 From 17 Raw Fields to 22 Model Columns

Inside `classification/src/step3_features.py`, `add_features()` transforms the **17 raw pre-booking inputs** (`10` raw numeric including `ArrivalDateYear` + `7` raw categorical) into **22 clean model columns** (**13 numeric** in `MODEL_NUMERIC_COLUMNS` and **9 categorical** in `MODEL_CATEGORICAL_COLUMNS`):

1. **9 Retained Raw Numeric Fields:** `LeadTime`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `ADR`, `IsCompany`.
2. **7 Retained Raw Categorical Fields:** `ArrivalDateMonth`, `Meal`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `Agent`, `CustomerType`.
3. **4 Engineered Numeric Features:** `TotalNights` (`StaysInWeekendNights + StaysInWeekNights`), `TotalStayCost` (`ADR * TotalNights`), `ArrivalMonthSin`, and `ArrivalMonthCos` (circular month encoding placing December adjacent to January).
4. **2 Engineered Categorical Features:** `ArrivalDayOfWeek` (`"Mon".."Sun"`, capturing weekday vs. weekend arrival patterns without exposing year) and `Agent_MarketSegment` (`Agent + "_" + MarketSegment`, giving linear models an explicit agency-by-segment interaction).

### 4.4 Plain-DataFrame Pipeline and Two Unsupervised Branches

`classification/src/step3_features.py` implements a clean, picklable plain-DataFrame pipeline using top-level `FunctionTransformer` callables (`add_features`, `engineered_feature_names`, `signed_log1p`), `ColumnTransformer(...).set_output(transform="pandas")`, and a single custom estimator, **`RareCategoryGrouper(min_frequency=10)`**. Crucially, `RareCategoryGrouper` keeps `"Missing"` (direct bookings with no travel agent) strictly separate from `"__OTHER__"` (rare or unseen travel agencies appearing `< 10` times in the training fold), locking fixed `pd.Categorical` vocabularies per fold.

Two unsupervised preprocessing branches serve the four model families—with **zero target encoding** anywhere:

- **`native_cat` (LightGBM, XGBoost):** `SimpleImputer(strategy="median", add_indicator=True)` on the 13 numeric columns plus `RareCategoryGrouper(min_frequency=10)` on the 9 categorical columns, preserving named pandas `category` columns for native optimal categorical splitting.
- **`scaled_ohe` (Logistic Regression, Random Forest, PCA, LDA):** Median imputation + missing indicators on all 13 numeric columns, `FunctionTransformer(signed_log1p)` followed by `RobustScaler()` on the three heavy-tailed columns (`SKEWED_NUMERIC_COLUMNS = ["LeadTime", "ADR", "TotalStayCost"]`), `StandardScaler()` on the remaining 10 numeric columns, and `RareCategoryGrouper(min_frequency=10)` followed by `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` on the 9 categorical columns. On the `63,073`-row development set, `scaled_ohe` expands the 22 model columns into **326 dense features**.

---

## 5. Model Families, Hyperparameter Tuning & CV Comparison (Level 3)

Model selection, hyperparameter tuning, dimensionality analysis, calibration checks, and threshold optimization are all conducted strictly inside the **63,073-row development set** (`train.csv`) using coarse-grouped cross-validation (`StratifiedGroupKFold(coarse_group_key)`).

![Level 3 Tuning, CV, PCA/LDA, Threshold and Holdout Gate](arch-L3-training-eval.svg)

### 5.1 Four Canonical Model Families and 175-Trial Optuna Tuning

To span complementary inductive biases while maintaining a compact, CPU-reproducible, `joblib`-serializable portfolio, four model families (each with a `baseline` and an Optuna `tuned` variant, totaling **8 registered variants**) are defined in `classification/src/step4_models.py`:

- **Linear (`LogisticRegression` + `scaled_ohe`):** Interpretable additive log-odds reference over the 326 scaled/one-hot features (`max_iter=2000`).
- **Bagging (`RandomForestClassifier` + `scaled_ohe`):** Variance-reducing ensemble of randomized decision trees capturing nonlinear feature interactions without boosting.
- **Leaf-Wise Histogram Boosting (`LGBMClassifier` + `native_cat`):** Native categorical splitting via `pd.Categorical` (`min_data_per_group`, `cat_smooth`) without OHE dilution across high-cardinality `Agent` levels.
- **Depth-Wise Histogram Boosting (`XGBClassifier` + `native_cat`):** Depth-wise histogram trees (`tree_method="hist"`, `enable_categorical=True`, `max_cat_to_onehot=8`).

Hyperparameter tuning (`python classification/main.py tune` in `step5_experiments.py`) executed **175 total Optuna trials** across the four families on 5-fold coarse-grouped CV (`seed=42`), using `TPESampler(multivariate=True, n_startup_trials=8)` and `MedianPruner(n_startup_trials=5, n_warmup_steps=3)` to maximize 5-fold mean row-weighted ROC-AUC:

| Family | Trials (Completed / Pruned) | Best 5-Fold Tuning ROC-AUC | Frozen `TUNED_PARAMS` (`step4_models.py`) |
| :--- | ---: | ---: | :--- |
| `logreg` | 40 (40 / 4) | 0.7999 (`0.799892`) | `C=0.22103`, `penalty="l2"`, `solver="lbfgs"` (`max_iter=2000`) |
| `rf` | 25 (25 / 0) | 0.8356 (`0.835592`) | `n_estimators=313`, `max_depth=16`, `min_samples_leaf=5`, `max_features=0.3`, `criterion="gini"` |
| `lgbm` | 60 (60 / 1) | 0.8423 (`0.842343`) | `n_estimators=1044`, `learning_rate=0.01288`, `num_leaves=45`, `min_child_samples=29`, `subsample=0.7825`, `subsample_freq=1`, `colsample_bytree=0.6252`, `reg_alpha=0.00325`, `reg_lambda=0.5717`, `min_data_per_group=86`, `cat_smooth=23.079` |
| `xgboost` | 50 (50 / 0) | 0.8427 (`0.842745`) | `n_estimators=400`, `learning_rate=0.02684`, `max_depth=8`, `min_child_weight=8.806`, `subsample=0.7109`, `colsample_bytree=0.9937`, `reg_lambda=0.1897`, `reg_alpha=0.7232`, `gamma=1.8390` |

### 5.2 15-Fold Paired Cross-Validation Matrix (`120 / 120` Trials)

Because a single 5-fold seed can exhibit split variance across large agency blocks, `python classification/main.py matrix --seeds 42,7,2026 --folds 5` evaluated all **8 variants** across **3 seeds x 5 folds = 15 paired coarse-grouped folds** (`120 / 120` trials succeeded, `0` failures). Every tuned variant improved over its baseline on at least **12 of 15 paired folds**:

- **`logreg_baseline` → `logreg_tuned`:** `+0.0006 ± 0.0010` ROC-AUC (`12/15` fold wins)
- **`rf_baseline` → `rf_tuned`:** `+0.0034 ± 0.0042` ROC-AUC (`13/15` fold wins)
- **`lgbm_baseline` → `lgbm_tuned`:** **`+0.0043 ± 0.0048`** ROC-AUC (`13/15` fold wins)
- **`xgboost_baseline` → `xgboost_tuned`:** `+0.0028 ± 0.0031` ROC-AUC (`12/15` fold wins)

Full 15-fold mean metrics (`trials.jsonl`; thresholded classification metrics evaluated at default `0.50` prior to threshold tuning):

| Variant | ROC-AUC (± std) | PR-AUC | F1 (@0.5) | Accuracy | Precision | Recall | Brier | Log Loss | Block-Uniform ROC-AUC | Singleton ROC-AUC | Mean Wall (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `logreg_baseline` | 0.7998 ± 0.0075 | 0.7829 | 0.6496 | 0.7341 | 0.7183 | 0.5932 | 0.1727 | 0.5197 | 0.7316 | 0.7236 | 9.31 |
| `logreg_tuned` | 0.8005 ± 0.0075 | 0.7850 | 0.6494 | 0.7346 | 0.7203 | 0.5915 | 0.1720 | 0.5174 | 0.7317 | 0.7235 | 8.33 |
| `rf_baseline` | 0.8313 ± 0.0069 | 0.8202 | 0.6495 | 0.7591 | 0.8217 | 0.5372 | 0.1616 | 0.4915 | 0.7539 | 0.7444 | 12.14 |
| `rf_tuned` | 0.8347 ± 0.0072 | 0.8212 | 0.6433 | 0.7600 | 0.8408 | 0.5211 | 0.1570 | 0.4737 | 0.7568 | 0.7471 | 21.48 |
| `lgbm_baseline` | 0.8364 ± 0.0077 | 0.8235 | 0.6673 | 0.7620 | 0.7958 | 0.5746 | 0.1545 | 0.4660 | 0.7575 | 0.7471 | 6.63 |
| **`lgbm_tuned`** | **0.8407 ± 0.0075** | 0.8282 | 0.6738 | 0.7646 | 0.7941 | 0.5853 | **0.1525** | **0.4611** | **0.7610** | **0.7503** | 9.93 |
| `xgboost_baseline` | 0.8378 ± 0.0068 | 0.8252 | 0.6773 | 0.7624 | 0.7774 | 0.6003 | 0.1545 | 0.4686 | 0.7570 | 0.7467 | 10.02 |
| `xgboost_tuned` | 0.8406 ± 0.0070 | **0.8286** | **0.6778** | **0.7667** | 0.7954 | 0.5908 | 0.1526 | 0.4612 | 0.7582 | 0.7478 | 8.36 |

### 5.3 Champion Selection Strictly on CV

**`lgbm_tuned` was selected as the canonical champion strictly on 15-fold cross-validation**, prior to any holdout evaluation. While `lgbm_tuned` and `xgboost_tuned` are virtually tied on row-weighted discrimination (`0.8407` vs. `0.8406` ROC-AUC), `lgbm_tuned` wins decisively across every generalization and probability-quality criterion:

1. **Highest 15-fold Row-Weighted ROC-AUC:** `0.8407 ± 0.0075` (largest paired tuning gain, `+0.0043`).
2. **Lowest Probability Error:** Lowest Brier (`0.1525`) and lowest Log Loss (`0.4611`) in the 15-fold matrix.
3. **Strongest De-Blocked & Novel-Booking Generalization:** Highest **Block-Uniform ROC-AUC (`0.7610` vs. `0.7582`)** and highest **Singleton ROC-AUC (`0.7503` vs. `0.7478`)**, indicating superior generalization outside large repeated agency blocks.
4. **Nonlinear Margin over Linear Reference:** Outperforms `logreg_tuned` (`0.8005`) by `+0.0402` ROC-AUC, quantifying the predictive value of nonlinear interactions among lead time, pricing, and agency segments.

---

## 6. Dimensionality Reduction (PCA & LDA)

To test whether compressing the `326`-column `scaled_ohe` space improves generalization or reduces redundancy, `python classification/main.py dimreduce` evaluated **unsupervised PCA** and **supervised LDA** strictly inside 5 coarse-grouped folds (`seed=42`, `63,073` development rows) across all four baseline model families (`dimreduce_summary.json`).

On the full cumulative variance curve over `scaled_ohe`, `retained_n_components = 50` achieves the 95% threshold grid point (**93.66%** explained variance at 30 components, **97.82%** at 50, **99.54%** at 100, and **100.00%** at 300/309 components). Inside the 5-fold cross-validation loop, `PCA(n_components=0.95)` retains an average of **34** principal components per fold (down from **326** raw `scaled_ohe` features), while `LinearDiscriminantAnalysis()` projects onto **1** supervised discriminant axis.

| Model | Raw ROC-AUC (`326`) | PCA ROC-AUC (`34`) | LDA ROC-AUC (`1`) | Raw PR-AUC | PCA PR-AUC | LDA PR-AUC | Block-Uniform ROC-AUC (Raw / PCA / LDA) | Singleton ROC-AUC (Raw / PCA / LDA) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `logreg_baseline` | **0.7999** | 0.7727 | 0.7989 | **0.7836** | 0.7575 | 0.7799 | **0.7319** / 0.6893 / 0.7312 | **0.7239** / 0.6784 / 0.7232 |
| `rf_baseline` | **0.8312** | 0.7876 | 0.7531 | **0.8198** | 0.7609 | 0.7303 | **0.7541** / 0.7327 / 0.6689 | **0.7447** / 0.7258 / 0.6581 |
| `lgbm_baseline` | **0.8365** | 0.8042 | 0.7926 | **0.8245** | 0.7884 | 0.7703 | **0.7565** / 0.7400 / 0.7194 | **0.7462** / 0.7316 / 0.7102 |
| `xgboost_baseline` | **0.8400** | 0.8059 | 0.7923 | **0.8271** | 0.7890 | 0.7700 | **0.7592** / 0.7418 / 0.7194 | **0.7491** / 0.7333 / 0.7105 |

**Why PCA and LDA Hurt Tree Models:** Original raw/engineered features (`raw`) outperform both PCA and LDA across **every model family and every evaluation view**. For tree ensembles (`rf`, `lgbm`, `xgboost`), PCA drops ROC-AUC by **-0.032 to -0.044** and LDA drops ROC-AUC by **-0.044 to -0.078**. Decision trees rely on **axis-aligned splits** along high-signal coordinates (`LeadTime`, `CustomerType`, `Agent`, `ADR`). Rotating the feature space into linear combinations mixes dense numerics with sparse one-hot columns, smearing sharp threshold boundaries and forcing oblique stair-step approximations. By contrast, `LDA` nearly matches `logreg_baseline` (`0.7989` vs. `0.7999`) because both methods optimize a single linear decision hyperplane. Consequently, the canonical pipeline **retains the original 22 engineered columns** for deployment and preserves PCA/LDA strictly as quantitative diagnostics.

---

## 7. Calibration & Threshold Optimization

### 7.1 Out-of-Fold Probability Calibration (`calibration.json`)

Ranking power (ROC-AUC) does not guarantee well-calibrated risk probabilities. Using 5-fold out-of-fold predictions (`seed=42`, `63,073` development rows) and **2,000 coarse-block bootstrap draws** over **31,394 coarse blocks**, `python classification/main.py sweep` evaluated Brier score, Log Loss, and 10-bin Expected Calibration Error (`ECE_10`) across all four tuned families:

| Tuned Model | Brier | Log Loss | `ECE_10` | Row-Weighted ROC-AUC (95% Block CI) | Block-Uniform ROC-AUC (95% Block CI) |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `logreg_tuned` | 0.1720 | 0.5169 | 0.0307 | 0.8001 `[0.7849, 0.8138]` | 0.7317 `[0.7260, 0.7374]` |
| `rf_tuned` | 0.1568 | 0.4731 | 0.0195 | 0.8349 `[0.8226, 0.8460]` | 0.7563 `[0.7508, 0.7615]` |
| **`lgbm_tuned`** | **0.1519** | **0.4594** | **0.0130** | 0.8420 `[0.8291, 0.8535]` | **0.7608** `[0.7555, 0.7661]` |
| `xgboost_tuned` | 0.1520 | 0.4596 | 0.0135 | 0.8421 `[0.8310, 0.8527]` | 0.7585 `[0.7531, 0.7639]` |

`lgbm_tuned` achieves the lowest Brier (`0.1519`), lowest Log Loss (`0.4594`), and lowest `ECE_10` (**0.0130**—an average bin calibration deviation of just 1.3 percentage points) without any separate post-hoc Platt or isotonic wrapper. Note that `ECE_10 = 0.0130` comes from unweighted training on the full operational stream; preserving the true `41.60%` development base rate avoids prior-shift miscalibration.

### 7.2 OOF F1-Optimal Threshold vs. Default `0.50` and Cost Trade-Offs

Because the positive rate is `41.60%` and false negatives vs. false positives carry asymmetric operational consequences in hotel revenue management, the default `0.50` cutoff is suboptimal for F1 (`0.6752`, catching only `58.67%` of cancellations). Optimizing the exact precision-recall curve on 5-fold OOF predictions (`threshold_sweep.json`) yields **`0.366686`** (`best_f1_exact = 0.721377`), compared with `0.35` on the 0.05 step grid (`F1 = 0.719484`). Selected operating points normalized per **10,000 bookings** demonstrate the operational trade-off:

| Threshold | Precision | Recall | F1 | Flagged / 10k | Caught / 10k | Missed / 10k | False Alarms / 10k | Cost (FN:FP = 1:2) | Cost (FN:FP = 1:3) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.30` | 0.6210 | 0.8478 | 0.7169 | 5,679 | 3,527 | 633 | 2,152 | 4,938 | 7,090 |
| `0.35` | 0.6445 | 0.8142 | 0.7195 | 5,256 | 3,387 | 773 | 1,868 | 4,510 | 6,378 |
| **`0.366686` (exact F1 opt.)** | — | — | **0.7214** | — | — | — | — | — | — |
| `0.40` | 0.6782 | 0.7618 | 0.7176 | 4,673 | 3,169 | 991 | 1,504 | 3,998 | 5,502 |
| `0.50` (default) | 0.7952 | 0.5867 | 0.6752 | 3,069 | 2,441 | 1,719 | 629 | 2,977 | 3,605 |
| `0.65` (near Bayes 1:2) | 0.9302 | 0.4527 | 0.6090 | 2,024 | 1,883 | 2,277 | 141 | 2,559 | 2,700 |
| `0.70` (min 1:2 & 1:3 cost) | 0.9501 | 0.4307 | 0.5927 | 1,886 | 1,792 | 2,368 | 94 | **2,556** | **2,650** |
| `0.75` (Bayes 1:3) | 0.9645 | 0.4062 | 0.5716 | 1,752 | 1,690 | 2,470 | 62 | 2,595 | 2,657 |

Lowering the threshold from `0.50` to `0.366686` shifts the model from a conservative high-precision posture (`0.7952` precision / `0.5867` recall) to a balanced recall-oriented F1 optimum (`0.721377` OOF F1). When false-positive interventions (such as overbooking an occupied room or turning away a kept reservation) cost 2x or 3x more than a missed cancellation, higher Bayes-optimal cutoffs (`0.67–0.75`) are directly available from the same calibrated probability output.

---

## 8. Single-Use Locked Holdout Audit

After freezing `lgbm_tuned` and the OOF-derived threshold `0.366686`, the single-use holdout audit (`python classification/main.py audit --confirm-final --variant lgbm_tuned --threshold 0.366686`) executed once against `data/processed/holdout.csv` (**16,087 rows**, positive rate **0.425188**). In `final_audit.json`, `lock_verified` is **`true`**, confirming the live SHA-256 digest (`5b5f59b2ec9027a0ea1841d74a5244814b445c83e58cebdd563cb172f256bf82`) matched `holdout.lock.json`.

### 8.1 Holdout Performance at `0.366686` vs. `0.50`

| Metric | Holdout `@0.50` | Holdout `@0.366686` (Tuned) | 5-Fold OOF / 15-Fold CV Reference |
| :--- | ---: | ---: | :--- |
| `roc_auc` | 0.85008 | **0.85008** | `0.8407` (15-fold CV) / `0.8396` (`step6_serve.py` 5-fold) |
| `pr_auc` | 0.84303 | **0.84303** | `0.8282` (15-fold CV) |
| `f1` | 0.68862 | **0.72824** | `0.72138` (OOF exact `@0.366686`) |
| `accuracy` | 0.76963 | **0.74358** | `0.7646` (15-fold CV `@0.50`) |
| `precision` | 0.80956 | **0.66279** | `0.7941` (15-fold CV `@0.50`) |
| `recall` | 0.59912 | **0.80804** | `0.5853` (15-fold CV `@0.50`) |
| `brier` | 0.14814 | **0.14814** | `0.1519` (OOF) / `0.1525` (15-fold CV) |
| `log_loss` | 0.44732 | **0.44732** | `0.4594` (OOF) / `0.4611` (15-fold CV) |

Holdout performance tracks development CV closely without optimistic collapse: ROC-AUC moves from `0.8407` (15-fold CV) to `0.85008` (holdout), Brier improves from `0.1519` to `0.14814`, and F1 at `0.366686` reaches **0.72824** (catching **80.80%** of all holdout cancellations).

### 8.2 Holdout Confusion Matrices (`16,087` Bookings)

| Operating Point | True Negatives (`TN`) | False Positives (`FP`) | False Negatives (`FN`) | True Positives (`TP`) | Recall / Precision |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`@0.366686` (Tuned Default)** | **6,435** | **2,812** | **1,313** | **5,527** | `80.80%` / `66.28%` |
| `@0.50` (Reference) | 8,283 | 964 | 2,742 | 4,098 | `59.91%` / `80.96%` |

Moving from `0.50` to `0.366686` recovers **1,429 additional cancellations** (`TP` rises from `4,098` to `5,527`, cutting `FN` in half from `2,742` to `1,313`) at the cost of `1,848` additional flagged non-cancellations.

### 8.3 Triple-View Holdout Scores & Coarse-Block Bootstrap CIs (`2,000` Draws)

Evaluating across all three views on the `8,003` coarse groups (`16,087` rows) in the locked holdout reveals how performance behaves across the full operational stream versus unique booking profiles and novel singletons:

| Holdout View (`@0.366686`) | Scope / Weighting | ROC-AUC | Block-Bootstrap Mean & 95% CI | PR-AUC | F1 | Recall | Brier |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **Row-Weighted** | All `16,087` room bookings (`42.52%` pos.) | **0.85008** | `0.85018` `[0.82911, 0.86904]` | **0.84303** | **0.72824** | **0.80804** | **0.14814** |
| **Block-Uniform** | Weighted `1 / fine_block_size` (`8,003` coarse blocks) | **0.76356** | `0.76349` `[0.75270, 0.77397]` | **0.58989** | **0.59276** | **0.73271** | **0.17289** |
| **Singleton-Only** | `8,511` unique bookings (`29.50%` pos.) | **0.75455** | — | **0.53320** | **0.57624** | **0.73517** | **0.17423** |

The gap between Row-Weighted (`0.85008`) and Block-Uniform (`0.76356`) / Singleton-Only (`0.75455`) reflects genuine operational structure: multi-room agency blocks have a higher cancellation rate (`55.13%` vs. `29.99%`) and carry strong agency/segment signatures (`CustomerType`, `Agent`, `MarketSegment`). Even on completely novel singletons with no twin anywhere in the dataset, the model maintains **0.75455 ROC-AUC** and **73.52% recall**.

### 8.4 Top 10 Raw-Column Permutation Importances (Holdout)

Model-agnostic permutation importance on the raw 17 input columns (`scoring="roc_auc"`, `permutation_importance.csv`) confirms that predictions are driven by genuine Book Now commercial signals rather than spurious artifacts:

| Rank | Raw Input Feature | Mean ROC-AUC Drop | Std | Operational Interpretation |
| ---: | :--- | ---: | ---: | :--- |
| 1 | `CustomerType` | **+0.10387** | 0.00186 | Separates `Transient`, `Transient-Party`, `Contract`, and `Group` cancellation regimes |
| 2 | `LeadTime` | **+0.08332** | 0.00235 | Booking horizon; longer lead times carry substantially higher cancellation risk |
| 3 | `Agent` | **+0.07482** | 0.00172 | Agency-specific booking and block-release behavior (vs. `"Missing"` direct bookings) |
| 4 | `MarketSegment` | **+0.03343** | 0.00182 | Commercial channel risk (`Online TA`, `Groups`, `Offline TA/TO`, `Direct`, `Corporate`) |
| 5 | `ADR` | **+0.02377** | 0.00053 | Quoted nightly price sensitivity and rate-tier cancellation behavior |
| 6 | `ArrivalDateMonth` | **+0.00744** | 0.00041 | Seasonal demand and peak-month booking volatility |
| 7 | `StaysInWeekNights` | **+0.00642** | 0.00079 | Weekday business vs. extended stay duration |
| 8 | `StaysInWeekendNights` | **+0.00622** | 0.00069 | Weekend leisure exposure |
| 9 | `Adults` | **+0.00273** | 0.00027 | Adult party size |
| 10 | `Meal` | **+0.00236** | 0.00032 | Board plan commitment (`BB`, `FB`, `HB`, `SC`) |

The remaining 7 raw fields (`ArrivalDateDayOfMonth` `+0.00187`, `IsCompany` `+0.00160`, `ArrivalDateYear` `+0.00109` via derived `ArrivalDayOfWeek`, `DistributionChannel` `+0.00091`, `ReservedRoomType` `+0.00080`, `Children` `+0.00023`, `Babies` `+0.00018`) contribute smaller, positive refinements.

---

## 9. Live App Integration, Verification & Limitations (Level 4)

![Level 4 Live App Inference and Serving Flow](arch-L4-live-serving.svg)

### 9.1 All 8 Exported Models & Real-Time Application Integration

`python classification/main.py train --variant <variant>` (`step6_serve.py`) evaluates 5-fold coarse-grouped OOF metrics, refits each pipeline on all `63,073` development rows, and writes compressed artifacts (`compress=3`) plus `classification/artifacts/manifest.json` (`4,660` bytes). Next, `python classification/main.py export` (`step7_export.py`) verifies every SHA-256 digest and exports **all 8 classification models** (4 tuned + 4 baseline across all 4 families) into `application/models/classification/`:

| Model ID | Variant | Branch | Threshold | 5-Fold CV ROC-AUC | CV F1 | CV Brier | Evaluation Source | Artifact Size |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| **`lgbm_tuned`** *(champion)* | Tuned | `native_cat` | `0.366686` | `0.8396` | `0.7169` | `0.1531` | **`locked_holdout`** (`0.8501` AUC) | `2,300,102` B |
| `lgbm_baseline` | Baseline | `native_cat` | `0.351443` | `0.8364` | `0.7170` | `0.1547` | `cv_only` | `463,926` B |
| `xgboost_tuned` | Tuned | `native_cat` | `0.310807` | `0.8372` | `0.7161` | `0.1547` | `cv_only` | `1,193,501` B |
| `xgboost_baseline` | Baseline | `native_cat` | `0.345789` | `0.8354` | `0.7163` | `0.1562` | `cv_only` | `2,144,775` B |
| `rf_tuned` | Tuned | `scaled_ohe` | `0.383822` | `0.8326` | `0.7116` | `0.1581` | `cv_only` | `14,676,522` B |
| `rf_baseline` | Baseline | `scaled_ohe` | `0.361276` | `0.8285` | `0.7100` | `0.1627` | `cv_only` | `19,643,001` B |
| `logreg_tuned` | Tuned | `scaled_ohe` | `0.371647` | `0.7963` | `0.6822` | `0.1738` | `cv_only` | `9,438` B |
| `logreg_baseline` | Baseline | `scaled_ohe` | `0.351048` | `0.7958` | `0.6830` | `0.1744` | `cv_only` | `9,442` B |

Alongside the 8 `.joblib` pipelines, `step7_export.py` writes three frozen contract files in `application/models/classification/`:

1. **`registry.json` (`8,724` bytes):** Canonical 8-model catalog cleanly separating development CV metrics under `"cv"` and `"validation"` from locked-holdout metrics under `"test"`. Only **`lgbm_tuned`** carries **`"test_source": "locked_holdout"`**; all other 7 variants carry **`"test_source": "cv_only"`** (`"test": {"status": "cv_only"}`), recording `training_rows = 63073`, `features = 17`, and `sklearn_version = "1.8.0"`.
2. **`input_schema.json` (`10,686` bytes):** Field types, ranges, category counts, and defaults computed strictly from `train.csv` so holdout values never leak into UI defaults.
3. **`training_rows.npy` (`504,712` bytes):** One 64-bit fingerprint per development row (`63,073` hashes) enabling the app's "seen in training" duplicate notice without storing raw customer rows.

Through the shared `application/backend/core/predictor.py` adapter, the application normalizes uploaded CSVs or single-booking JSON payloads identically to training (`Agent` nulls become `"Missing"`, and raw `Company` derives `IsCompany` when raw H2 files are uploaded). The **FastAPI backend** (`application/backend/server.py`) exposes dataset upload/inspection/deletion (`/api/datasets`, `/api/datasets/{dataset_id}`), batch scoring and CSV download (`/api/datasets/{dataset_id}/predict/classification/{model_id}`, `/api/datasets/{dataset_id}/predictions/classification/{model_id}.csv`), model/schema discovery (`/api/models/classification`, `/api/models/classification/{model_id}`, `/api/schema/classification`), and live single-booking prediction (`/api/predict/classification/{model_id}`). These endpoints power both the interactive **Web UI** (`application/frontend/js/pages/task.js` and `classification.js`, featuring the 8-model switcher strip, real-time what-if sliders, and batch upload evaluation) and the **CLI** (`application/main.py` supporting `export`, `models`, `predict`, and `serve`).

### 9.2 Automated Verification (`49` Passing Tests, Zero Classification Warnings)

The full verification suite passes cleanly after the `src/step1..step8` reorganization and 8-model export:

- **Classification test suite (`30` tests across 6 files in `classification/tests/`):** `test_data_leakage.py`, `test_dimreduce.py`, `test_preprocessing.py`, `test_report.py`, `test_serve.py`, and `test_unified_upgrades.py` verify the 16-column `BANNED` firewall, 0-overlap coarse-grouped split, `ArrivalDateYear` exclusion, `RareCategoryGrouper` `"Missing"` vs. `"__OTHER__"` separation, `joblib` round-trip equivalence, exact F1 threshold selection, and end-to-end CLI pipelines.
- **Application test suite (`19` tests in `application/tests/test_app.py`):** Verifies registration and inference across all 8 classification models (4 tuned + 4 baseline), raw H2 CSV scoring, `Company`-to-`IsCompany` derivation, live single-booking JSON prediction, and FastAPI endpoints.
- **Environment alignment:** All 8 exported classification `.joblib` pipelines in `classification/artifacts/` and `application/models/classification/` are trained and serialized under **`scikit-learn 1.8.0`** (matching the application runtime), producing **zero `sklearn` version mismatch warnings** across all classification loading and inference paths (`final_audit.json` was frozen under Python `3.10.11`, `sklearn 1.7.2`, `numpy 2.2.6`, `pandas 2.3.3`).

### 9.3 Honest Limitations and Future Work

1. **Single-Use Holdout Is Spent:** `holdout.csv` (`16,087` rows) was audited once (`final_audit.json`, `ROC-AUC = 0.85008`). Any further feature or model iteration requires fresh post-2017 booking logs rather than reusing the locked holdout.
2. **Temporal Validation vs. Coarse-Grouped Random CV:** While `StratifiedGroupKFold(coarse_group_key)` blocks twin and reservation-block leakage, bookings from 2015–2017 still mix chronologically across folds. Rolling forward-in-time evaluation on multi-year PMS logs is needed to measure year-to-year concept drift.
3. **Unnested Tuning Selection:** Although the locked holdout provides an independent check on `lgbm_tuned`, nested CV (outer grouped folds wrapping inner Optuna tuning) would quantify hyperparameter-selection optimism directly on development data.
4. **Post-Hoc Calibration & Stakeholder Cost Matrix:** `lgbm_tuned` already achieves `ECE_10 = 0.0130` unweighted, yet comparing out-of-fold isotonic or sigmoid calibration under paired block bootstrap—and aligning the decision threshold to an explicit hotel revenue/overbooking cost matrix—remains valuable future work.
5. **Local Demonstration Scope:** The FastAPI application keeps uploaded datasets in memory (retaining up to three recent uploads) without authentication, persistent database logging, or live data-drift monitoring; production deployment would require access controls, audit logging, and scheduled retraining pipelines.
