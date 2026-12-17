# Every Classification Decision and Concept Explained in One Place

This guide explains **every concept, statistical principle, data decision, modeling choice, evaluation metric, and software-engineering pattern** appearing across both Overbook classification branches (`Adham-Classification` at `447cba3` and `origin/classification` at `cd4dd35`). It is written to be completely self-contained: you can read it from start to finish without opening any code, while every section links back to exact source locations and the recommended canonical choice.

For the side-by-side scorecard and code-defect audit of the two branches, see the companion report `docs/BRANCH-COMPARISON.md`.

---

## Table of Contents

1. [The Prediction Problem & Prediction Point](#1-the-prediction-problem--prediction-point)
2. [Data Leakage & Firewalls](#2-data-leakage--firewalls)
3. [Data Cleaning & Domain Data-Quality Fixes](#3-data-cleaning--domain-data-quality-fixes)
4. [Exact Duplicates, Class Priors & Twin Leakage](#4-exact-duplicates-class-priors--twin-leakage)
5. [Grouping Keys: Fine vs Coarse Reservation Grouping](#5-grouping-keys-fine-vs-coarse-reservation-grouping)
6. [Data Splitting, Cross-Validation & Holdout Discipline](#6-data-splitting-cross-validation--holdout-discipline)
7. [Feature Engineering vs Raw Features](#7-feature-engineering-vs-raw-features)
8. [Preprocessing, Categorical Vocabularies & Target Encoding Traps](#8-preprocessing-categorical-vocabularies--target-encoding-traps)
9. [Dimensionality Reduction: PCA & LDA](#9-dimensionality-reduction-pca--lda)
10. [Model Families, Class Weighting & Early Stopping](#10-model-families-class-weighting--early-stopping)
11. [Ensembling & Stacking](#11-ensembling--stacking)
12. [Hyperparameter Tuning, Pruning & Freezing](#12-hyperparameter-tuning-pruning--freezing)
13. [Evaluation Metrics, Triple Views & Calibration](#13-evaluation-metrics-triple-views--calibration)
14. [Statistical Uncertainty: Paired Block Bootstrap](#14-statistical-uncertainty-paired-block-bootstrap)
15. [Thresholds, Business Cost Matrices & Temporal Drift](#15-thresholds-business-cost-matrices--temporal-drift)
16. [Feature Importance: Tree Gain vs Permutation Importance](#16-feature-importance-tree-gain-vs-permutation-importance)
17. [Model Serving, Train/Serve Skew & Reproducibility](#17-model-serving-trainserve-skew--reproducibility)
18. [Quick-Reference Master Blueprint & Glossary](#18-quick-reference-master-blueprint--glossary)

---

## 1. The Prediction Problem & Prediction Point

### 1.1 Binary Classification on H2 (City Hotel)
Both branches model the Portuguese **City Hotel (`H2.csv`)** dataset: **79,330 bookings x 31 raw columns** spanning 2015–2017. The target is `IsCanceled` (`1` = canceled or no-show, `0` = completed stay).

- **Raw base rate:** `41.73%` canceled (`33,102` positive / `46,228` negative).
- **Why this base rate matters:**
  - The dataset is **moderately balanced**, not rare-event imbalanced (unlike fraud at 0.1%).
  - **Accuracy is still misleading:** always predicting `0` gives `58.27%` accuracy while catching zero cancellations.
  - Because positives are common, **unweighted models + threshold tuning** preserve well-calibrated probabilities much better than synthetic resampling (SMOTE) or aggressive class weights.

### 1.2 Prediction Point (The Root Decision)
The **prediction point** is the exact timestamp in a booking's lifecycle when the model makes its prediction. Every feature legality rule flows from this single business choice.

| Prediction Point | Branch | Moment in Lifecycle | Legal Information | Illegal Information | Operational Use Case |
| --- | --- | --- | --- | --- | --- |
| **Book Now click** | Adham (`classification/data.py:44`) | Instant guest submits booking | Guest request, stay dates, lead time, rate, deposit policy, channel, agent | Waitlist duration, confirmation, room assignment, later edits, outcome | Real-time deposit policy, dynamic friction, upfront fraud/cancel risk |
| **Booking confirmation** | Ali (`classification/reports/leakage_audit.md:3`) | Right after booking is confirmed, before arrival | Everything at click **plus** `DaysInWaitingList` (confirmation wait) | Check-in room assignment, post-confirmation edits, final status | Overbooking optimization, proactive retention offers, revenue management |

- **Key takeaway:** Neither branch is "wrong" on `DaysInWaitingList` in isolation—they are solving slightly different operational moments. What is wrong is comparing their AUCs without fixing one shared prediction point first.

---

## 2. Data Leakage & Firewalls

**Data leakage** occurs whenever information that would not exist at prediction time—or information derived from the validation/test labels—enters training or preprocessing, inflating offline scores while failing in production.

### 2.1 Five Types of Leakage Seen in This Project
1. **Direct label leakage (outcome proxies):** Columns that literally encode or timestamp the outcome.
   - `ReservationStatus` (`Canceled` / `No-Show` = 100% `IsCanceled=1`; `Check-Out` = 0%).
   - `ReservationStatusDate` (the date the guest canceled or checked out).
2. **Temporal (post-prediction) leakage:** Columns recorded *after* the prediction point.
   - `AssignedRoomType` (assigned at check-in; equals `ReservedRoomType` for 98.7% of cancellations vs 85.3% of stays because canceled rooms are never upgraded).
   - `BookingChanges` (amendment counter; canceled bookings stop accumulating edits, giving mean `0.08` vs `0.26` for stays).
   - `DaysInWaitingList` (temporal leak if predicting at **Book Now**; legal if predicting at **confirmation**).
3. **Identifier / ordering leakage:** Row numbers (`SourceRowNumber`, `row_index`) that let trees exploit file sort order.
4. **Group / twin leakage:** Splitting exact duplicate bookings or sibling rooms of one group reservation across train and validation folds so the model memorizes the outcome instead of generalizing.
5. **Preprocessing / target-encoding leakage:** Fitting scalers, imputers, PCA, category vocabularies, or non-group-aware `TargetEncoder` across validation rows or duplicate twins.

### 2.2 How Each Branch Enforces the Firewall
- **Adham:** Centralizes all 9 banned columns + reasons in `classification/schema.py:52-99` (`BANNED`, `BANNED_REASONS`, `assert_no_leakage`), imported by `data.py`, `features.py`, `run.py`, and `serve.py`.
- **Ali:** Declares `drop_columns` (4 columns) and `metadata_columns` in every YAML config, enforces `validate_config()` in `src/preprocessing/build.py:24-47`, and verifies zero violations via `python -m src.data.audit --check`.
- **Recommended:** Keep Adham's single-source-of-truth schema module *and* Ali's CLI audit gate (`--check`).

---

## 3. Data Cleaning & Domain Data-Quality Fixes

### 3.1 Strip-First, Then Map NA Markers
Raw `H2.csv` stores fixed-width padded strings such as `'BB       '`, `'          9'`, and `'       NULL'` across all 79,330 rows.
- **Wrong order:** Mapping `"NULL"` before stripping whitespace misses `'       NULL'` and turns it into a real category!
- **Right order:** Always strip whitespace first, then map null markers to missing.
- **Adham** strips all columns and maps 8 NA markers (`NULL`, `N/A`, `NA`, `NAN`, `NONE`, `?`, `-`, `""`), plus `clean_agent_id()` (`schema.py:102-107`) which strips trailing `".0"` from float-coerced numeric IDs (`"9.0"` -> `"9"`).
- **Ali** strips categoricals and maps `("NULL", "")` (`normalize.py:7`), verifying zero residual padding/NULLs in `reports/preprocessing_audit.md`.

### 3.2 `Company` (95.35% Missing) -> Binary `IsCompany`
- `Company` is missing on `75,641 / 79,330` rows (`95.35%`). In Ali's own audit (`preprocessing_audit.md:34`), 163 of 195 dev company IDs appear fewer than 20 times, and 13 company IDs appear only in the test set.
- **Adham** drops the raw ID and derives binary `IsCompany` (`1` if present, `0` if missing).
- **Ali** keeps the raw `Company` column.
- **Concept:** A 95%-empty high-cardinality ID column carries high memorization risk and little out-of-sample stability, whereas its **missingness indicator** (`IsCompany`) cleanly captures corporate vs non-corporate booking behavior. **Recommended:** `IsCompany`.

### 3.3 `ArrivalDateWeekNumber` (53.8% Corrupted) -> `ArrivalWeekISO`
- Adham's audit discovered that the raw `ArrivalDateWeekNumber` column disagrees with the true calendar week of `(ArrivalDateYear, ArrivalDateMonth, ArrivalDateDayOfMonth)` on **53.8% of rows**.
- **Adham** bans the corrupted raw column and recomputes exact `ArrivalWeekISO` (`features.py:130`).
- **Ali** keeps raw `ArrivalDateWeekNumber` untouched.
- **Recommended:** Always replace with `ArrivalWeekISO`.

### 3.4 Unusual Rows & Outliers (`ADR = 0`, `Adults = 0`, `ADR = 5,400`, `Babies = 9`)
- Deleting unusual rows removes real operational edge cases (e.g., complimentary rooms at `ADR = 0` have only a `9.7%` cancel rate vs `30.6%` overall). Winsorizing `ADR` changed AUC by `-0.0001` (pure noise).
- Both branches **keep all unusual rows**; Adham additionally creates explicit boolean flags (`IsZeroADR`, `IsZeroGuests`, `HasAnomalousBabies`) to help linear/neural models.

### 3.5 `ArrivalDateYear`: Numeric vs Categorical
- **Adham** treats `ArrivalDateYear` as numeric (`2015, 2016, 2017`).
- **Ali** treats `ArrivalDateYear` as categorical (3 levels).
- **Concept:** As a categorical, a linear model learns separate year intercepts (good in-sample), but any future year (`2018`) maps to `"Unknown"`. As numeric, trees split on `year <= 2016` and map future years to the most recent regime (`2017`), though linear models may extrapolate linearly. For deployment into future years, year-agnostic or time-tested features matter most.

---

## 4. Exact Duplicates, Class Priors & Twin Leakage

This is the single most consequential statistical property of `H2.csv`:

- **25,902 exact duplicate copies** exist in raw `H2.csv` (`32.65%` of all rows).
- **Duplicate copies cancel at `65.84%`**, whereas **unique profiles cancel at `30.04%`**.
- Why? Group bookings, agency room blocks, and repeated standard packages generate multiple identical room reservations in the hotel's PMS—and tour/group blocks cancel together at much higher rates.

### Why You Should Keep Duplicates (Not Drop Them)
1. **Operational unit:** Revenue managers decide overbooking room-by-room, facing a real `41.73%` room-cancellation rate, not `30.14%`.
2. **Prior shift & calibration destruction:** Adham's `dedup-ablation` (`METHODS-AND-CHOICES.md:79-83`) proves what happens when you deduplicate training rows while evaluating on the real stream:

| Regime | Row AUC | Block-Uniform AUC | Singleton AUC | Brier Score | Lesson |
| --- | ---: | ---: | ---: | ---: | --- |
| **Keep all + coarse-grouped CV (Primary)** | `0.9352` | `0.8883` | `0.8807` | **`0.1007`** | Preserves true base rate, calibrated probabilities, honest grouping |
| **Dedup train only + coarse-grouped CV** | `0.8364` | `0.7428` | `0.7311` | **`0.2523`** | Severe prior mismatch destroys calibration & ranking |
| **Keep all + random CV** | `0.9504` | `0.9175` | `0.9005` | `0.0879` | **Twin leakage:** memorizing duplicate copies inflates every metric |

- **Recommended:** Keep all 79,330 rows as canonical, **never** use random CV, enforce group-disjoint splits, and run deduplication only as a documented sensitivity check.

---

## 5. Grouping Keys: Fine vs Coarse Reservation Grouping

Because rows are not independent, `StratifiedGroupKFold` requires a **group key** defining which rows must stay together in the same split/fold.

### 5.1 Fine Group Key (Exact Profile)
- Hashes all cleaned feature columns of a booking.
- Guarantees identical rows (exact twins) never split across train and validation.
- **Count:** `51,888` groups (Adham, 24 pre-booking cols) / `51,893` groups (Ali, 26 cols; `6,024` multi-row groups containing `33,461` rows; largest group = `180` rows; `214` mixed-label groups = genuine label noise ceiling).
- **Limitation:** Misses **sibling rooms** of the same group reservation! Suppose Travel Agent #9 books 20 rooms on March 1 for a July 10 arrival: 15 double rooms (`Room A`, 2 adults, `ADR=120`) and 5 single rooms (`Room B`, 1 adult, `ADR=95`). A fine key gives them *different* group IDs—putting the 15 double rooms in train and the 5 single rooms in validation, even though the agent cancels all 20 rooms simultaneously.

### 5.2 Coarse Group Key (Reservation Event)
- Implemented by **Adham** (`classification/schema.py:124-155`):
  - For agency/group/TA/corporate bookings (`Agent.notna() | MarketSegment in {"Groups", "Offline TA/TO", "Online TA", "Corporate"}`), hashes only `(Agent, ArrivalDate, BookingDate, Country, MarketSegment, DepositType)`—deliberately ignoring `ReservedRoomType`, `Adults`, `Children`, `Babies`, and `ADR`.
  - For direct/individual walk-ins, falls back to the fine key so unrelated guests arriving the same day are not over-merged.
- **Measured impact:** Reduces `51,888` fine groups to `45,749` coarse groups and proves **`1,694` coarse reservation blocks would have straddled train/validation under a fine-only split**.
- **Recommended:** Always split and cross-validate using Adham's **coarse group key**, while keeping `fine_group_key` to compute `block_uniform` and `singleton_only` evaluation views.

---

## 6. Data Splitting, Cross-Validation & Holdout Discipline

### 6.1 Outer Development vs Holdout Split (`80/20` vs `85/15`)
- **Adham (`classification/data.py:156-205`):** 5-fold `StratifiedGroupKFold` (seed 42), taking fold 0 (`20%` = 15,866 rows) as holdout and folds 1–4 (`80%` = 63,464 rows) as development.
- **Ali (`classification/configs/splits/split_v2.yaml`):** 20-fold `StratifiedGroupKFold` (seed 2026), taking folds 0–16 (`85%` = 67,433 rows) as development and folds 17–19 (`15%` = 11,897 rows) as test. *(Note: the 20-fold outer split is simply a clean partitioning trick to achieve exact 85/15 group-stratified shares, not 20-fold CV.)*
- **Trade-off:** 85/15 gives +3,969 more training rows; 80/20 gives a slightly tighter holdout confidence interval. Both are statistically solid; **85/15** is slightly preferred given 11.9k test rows is already plenty large.

### 6.2 Inner Cross-Validation (`5-fold x 3 seeds` vs `10-fold x 1 seed`)
- `StratifiedGroupKFold` balances the target positive rate across folds while keeping every group intact.
- **Ali's 10-fold (1 seed):** Each fold trains on ~90% of development (~60.7k rows) vs 80% (~50.8k rows) for 5-fold, reducing bias and giving a deterministic `cv_fold` column shared across all experiments.
- **Adham's 5-fold x 3 seeds (`42, 7, 2026`):** Measures sensitivity to random fold assignment across 15 paired folds.
- **Recommended:** 10-fold coarse-grouped CV for development, with 3-seed replication for final model selection.

### 6.3 Out-of-Fold (OOF) Predictions
Every development row is predicted by the fold model that did **not** train on it. Pooling these predictions produces a complete, leakage-free prediction vector for all development rows—the *only* valid input for:
- threshold selection,
- calibration assessment,
- ensemble/stacker training, and
- paired statistical tests between models.

### 6.4 Holdout Lock & Repeated-Look Discipline
- Every time you evaluate a new model on the test set and inspect the score, you introduce subtle **selection bias (winner's curse)** into your final generalization claim.
- **Adham** enforces single-read discipline technically: `holdout.csv` is marked OS read-only, locked with SHA-256 in `holdout.lock.json`, and `run.py audit` refuses to execute without `--confirm-final` and refuses to re-run without `--force-overwrite`.
- **Ali** evaluates `test.csv` automatically inside `experiment_runner.py` on every run—meaning 9 experiments have already read the test set.
- **Recommended:** Never score the test set inside the daily experiment runner. Keep it locked and run one final audit on the frozen champion.

### 6.5 Nested Cross-Validation (Selection Bias in Tuning)
- When Optuna evaluates 35–60 hyperparameter trials on the same CV folds used to report the model's CV AUC, the winning trial's score is biased upward by **selection noise** (max of many noisy estimates).
- **Nested CV** puts an inner CV loop inside each outer training fold so the outer score is completely unbiased—at the cost of `outer_folds x inner_folds x trials` fits.
- Neither branch implements nested CV. That makes Adham's **untouched single-use holdout** essential as the honest unbiased check on tuned models.

---

## 7. Feature Engineering vs Raw Features

- **Ali** uses **26 raw features** (15 numeric + 11 categorical), zero derived columns.
- **Adham** expands 24 raw pre-booking columns into **51 engineered features** (`classification/features.py:22-35`):
  - *Stay/party/price ratios:* `TotalNights`, `WeekendRatio`, `TotalGuests`, `TotalStayCost`, `ADRPerGuest`, `HasChildren`, `IsZeroGuests`, `HasAnomalousBabies`, `IsZeroADR`.
  - *Customer history:* `PreviousBookingsTotal`, `PriorCancelRate`, `HasPriorHistory`.
  - *Calendar & cyclical encoding:* `ArrivalMonthNum`, `ArrivalMonthSin`, `ArrivalMonthCos`, `ArrivalDayOfWeek`, `IsWeekendArrival`, `ArrivalWeekISO`, `ArrivalDayOfYear`, `BookingMonth`, `BookingDayOfWeek`.
  - *Indicators & high-cardinality interactions:* `HasAgent`, `HasSpecialRequests`, `HasParking`, `Agent_MarketSegment`, `Country_MarketSegment`, `Deposit_MarketSegment`.

### When Feature Engineering Helps—and When It Hurts
- **Linear models & MLPs** cannot easily represent ratios (`ADR / TotalGuests`), cyclical months (`sin`/`cos`), or interactions (`DepositType x MarketSegment`), so well-designed features can genuinely help them.
- **GBDTs** already discover nonlinear splits and feature interactions automatically. Adding 27 extra correlated columns and 3 massive interaction categoricals can dilute feature subsampling (`colsample_bytree`), increase overfitting, and inflate dimensionality.
- **Crucial empirical fact:** Adham's own ablation (`docs/DATA-REPORT.md:98-102`) found `clean-06 full engineered` scored `0.8270` vs `0.8865` for `clean-01 as-is` on the dedup split—yet the keep-all code adopted all 51 features without running a keep-all feature ablation.
- **Recommended:** Always benchmark **cleaned raw features (+ `IsCompany`, `ArrivalWeekISO`)** first as the baseline, then promote engineered features *only* if a controlled paired ablation beats the baseline across all three views.

---

## 8. Preprocessing, Categorical Vocabularies & Target Encoding Traps

### 8.1 Stateless (Row-Local) vs Stateful (Per-Fold) Preprocessing
- **Row-local (stateless):** Depends only on one row (e.g., stripping whitespace, mapping `"NULL"` to missing, computing `TotalNights`, deriving `IsCompany`). Safe to run before splitting.
- **Stateful:** Learns statistics from data (medians, means/stds, rare-category thresholds, one-hot vocabularies, frequency maps, target encodings, PCA/LDA). **Must be fitted strictly inside each training fold** to prevent data leakage.
- **Code audit nuance in Ali's branch:** While Ali's LogReg `Pipeline` fits everything strictly per fold, `prepare_native_categorical_xy` (`build.py:97-125`) builds the pandas `Categorical` category list on the **entire development set before the 10-fold CV loop**, leaking the existence of validation-only categories into the dtype categories. Adham's `RareCategoryGrouper` sits inside the sklearn `Pipeline` and genuinely fits per fold.

### 8.2 Missing vs Unseen Categories (`"Missing"` vs `"__OTHER__"`)
- A **missing** value in training (e.g., `Agent = NULL` = direct booking, `14.7%` cancel rate) has a completely different business meaning from an **unseen** category at test/inference time (e.g., a brand-new travel agency `Agent = 375`, ~`32%` cancel rate).
- **Adham** keeps `"Missing"` and `"__OTHER__"` separate (`RareCategoryGrouper`).
- **Ali** maps both to `"Unknown"` (`build.py:113`, `predict.py:159`), merging direct bookings with brand-new agencies.
- **Recommended:** Always separate `"Missing"` (real absence) from `"__OTHER__"` (rare or unseen levels).

### 8.3 Numeric Conditioning: Skew, Outliers & Missing Indicators
- Tree models are invariant to monotonic numeric transforms; **linear models, MLPs, PCA, and LDA are not**.
- `ADR` ranges from `0` to `5,400` and `LeadTime` from `0` to `629` (heavily right-skewed).
- **Adham's `linear_neural` branch** applies `SimpleImputer(median, add_indicator=True)`, `SignedLog1pTransformer` (`sign(x) * log1p(|x|)`) + `RobustScaler` on 7 skewed columns, and `StandardScaler` on the rest.
- **Ali** applies `SimpleImputer(median)` + `StandardScaler` on all 15 numerics.
- **Recommended:** Use Adham's skew transform + missing indicators for linear/neural models; skip scaling for trees.

### 8.4 Categorical Encodings & The Non-Group-Aware Target Encoding Trap
| Encoding | How It Works | Strengths | Risks |
| --- | --- | --- | --- |
| **One-Hot (`min_frequency`)** | Binary indicator per frequent level; rare levels grouped | Clean, unsupervised, interpretable | Explodes dimensionality on high-cardinality IDs |
| **Native Categorical Splits** (LightGBM, CatBoost, XGBoost) | Tree algorithms partition categories natively (sorted gradient stats / ordered target stats) | Fast, accurate, zero OHE explosion | Must freeze exact category vocabulary for LightGBM/XGBoost inference |
| **Frequency Encoding** | Replaces category with training proportion | Compact, unsupervised, safe | Collides unrelated categories that share a frequency |
| **Target Encoding** | Replaces category with smoothed mean of `y` | Compresses high cardinality into 1 numeric feature | **Severe leakage risk** if not cross-fitted *with group-aware folds* |

- **Critical defect found in Adham's branch (`features.py:243, 280`):**
  - Adham uses `sklearn.preprocessing.TargetEncoder(cv=5, smooth="auto")` inside **both** `tree_target_enc` (RF) **and** `linear_neural` (LogReg, MLP, **and all PCA/LDA runs**).
  - Even though it runs inside the outer training fold, `TargetEncoder(cv=5)` uses **random stratified internal folds**, NOT group-aware folds! Because 32.7% of rows have duplicate twins (and sibling rooms share outcomes), a twin in internal fold 1 leaks its label into the encoded feature of its twin in internal fold 2.
  - Furthermore, Adham's own phase-1 test (`TRACKED-SUMMARY.md:135-142`) proved target encoding *hurt* HistGB (`-0.0039` ROC-AUC).
- **Recommended:** Do **not** use `TargetEncoder` with duplicated/grouped data unless implemented with custom coarse-group-aware internal cross-fitting—and never feed target-encoded features into unsupervised PCA.

---

## 9. Dimensionality Reduction: PCA & LDA

### 9.1 PCA (Principal Component Analysis)
- **Unsupervised** linear projection onto orthogonal axes of maximum feature variance.
- `n_components=0.95` dynamically picks the smallest number of components explaining `>= 95%` of variance *inside each training fold*.
- **Why PCA hurts tree models:** Trees make axis-aligned splits (`LeadTime > 45`, `DepositType == Non Refund`). PCA rotates features into dense linear combinations of dozens of columns, destroying clean single-feature split boundaries.

### 9.2 LDA (Linear Discriminant Analysis)
- **Supervised** linear projection maximizing between-class variance over within-class variance.
- For binary classification (`K = 2` classes), LDA produces at most **`K - 1 = 1` component**.
- **Caveat (`pca_lda.md:136`):** `LDA.explained_variance_ratio_` always sums to `1.0` for 1 component because it measures fraction of *discriminative* axes retained, not total feature variance—never compare it directly against PCA's cumulative variance.

### 9.3 Causal Experimental Design: Why Ali's Study Is Superior
1. **Uncontaminated PCA:** Ali feeds strictly unsupervised OHE features (`251–259` cols -> `38.9 ± 0.32` PCs at 95% variance). Adham accidentally routes PCA through `linear_neural` (`models.py:227`, `run.py:627`), which includes `TargetEncoder(cv=5)`—making Adham's PCA semi-supervised!
2. **Causal Control (`exp-0007_lightgbm_dense`):** Because PCA cannot run on native categoricals, comparing `LGBM(native)` vs `LGBM(OHE + PCA)` confounds *encoding change* with *PCA rotation*. Ali adds a dense one-hot control with no PCA, proving:
   - Encoding change (`dense - native`): `-0.0002` OOF (`95% CI: -0.0011 to +0.0008`, `p = 0.324` — statistically zero).
   - PCA rotation (`PCA 95% - dense`): `-0.0142` OOF (`95% CI: -0.0161 to -0.0122`, `p = 0.000` — genuine loss).
   - Logistic PCA (`-0.0101`, `p = 0.000`) and LDA (`-0.0054`, `p = 0.000`) also underperform original features.
3. **Pre-registered variance rule + sensitivity sweep:** Ali fixes 95% *before* scoring models, then verifies via an 80%/90%/95%/99% sweep that 95% sits right on the elbow/knee.
- **Recommended:** Keep PCA/LDA strictly as a per-fold unsupervised diagnostic study; deploy models on original features.

---

## 10. Model Families, Class Weighting & Early Stopping

### 10.1 Why GBDTs Dominate Hotel Cancellation Data
Adham's diagnosis (`DATA-REPORT.md:54-56`) notes that the strongest single feature (`LeadTime`) reaches only **`0.638` univariate ROC-AUC**. Cancellation behavior is driven by sharp multi-way interactions (e.g., `DepositType = Non Refund` + `CustomerType = TA/TO` = `99.7%` cancellation; specific `Agent x Country x LeadTime` pockets).

| Model Family | Paradigm | Branch Coverage (HEAD) | Strengths on H2 | Weaknesses on H2 |
| --- | --- | --- | --- | --- |
| **Logistic Regression** | Linear | Both | Fast, interpretable baseline | Misses multi-way interactions (~0.04–0.08 AUC behind GBDTs) |
| **Random Forest** | Bagging | Adham | Non-linear, low variance | Slower, no native high-card cats in sklearn (pushed Adham to TargetEncoder) |
| **LightGBM** | Histogram GBDT (leaf-wise) | Both | Fast, native categorical splits, top single-model CV | Can overfit or miscalibrate if `num_leaves` is too aggressive |
| **CatBoost** | Oblivious-tree GBDT | Ali | Ordered target statistics for high-cardinality `Agent`/`Country`; strong generalization & calibration | Slower on CPU |
| **XGBoost** | Histogram GBDT (depth-wise) | Ali | Native categorical support (`tree_method="hist"`, `enable_categorical=True`), strong ensemble partner | Category split ordering slightly sensitive to label renaming |
| **MLP** | Neural network | Adham | Paradigm diversity (deep/neural) | Requires heavy preprocessing; lags GBDTs on medium tabular data |

### 10.2 Class Weighting
- Weighting classes (`class_weight="balanced"`) artificially shifts predicted probabilities toward `0.5` as if the base rate were 50/50—distorting probability calibration and Brier score without improving ROC-AUC.
- Adham keeps all models unweighted. Ali keeps baselines unweighted, **but** allows Optuna to test `class_weight="balanced"` for Logistic Regression (`search.py:53-55`).
- **Recommended:** Keep all models unweighted; optimize operating points via the decision threshold.

### 10.3 Early Stopping
- Early stopping halts boosting/neural training when an inner validation score stops improving.
- **Crucial rule (stated in Ali's ADR 0004):** Any early-stopping validation split must be carved **inside each CV training fold using group-aware splitting**, never using the outer CV validation fold and never using random splitting (which leaks twins).
- In practice: Ali uses fixed tree counts (`800` / `1000`) with no early stopping; Adham uses sklearn's `MLPClassifier(early_stopping=True, validation_fraction=0.1)`, which internally uses **non-group-aware random splitting**.

---

## 11. Ensembling & Stacking

Ensembling combines models whose errors are imperfectly correlated to reduce variance and smooth probability estimates.

### Four Combination Methods (Implemented in Ali's `ensemble_stack.py`)
1. **`mean_prob`:** Simple average of predicted probabilities `(p1 + p2) / 2`. Zero fitted parameters -> zero meta-overfitting risk.
2. **`mean_logit`:** Average in log-odds space `logit(p) = log(p / (1-p))`, then apply sigmoid. Gives more weight to confident predictions near 0 or 1.
3. **`logistic_prob`:** Cross-fitted `LogisticRegression` meta-learner trained on base OOF probabilities.
4. **`logistic_logit`:** Cross-fitted `LogisticRegression` meta-learner trained on base OOF logits.

### Why Honest Ensembling Must Use OOF Predictions
Training a stacker on *in-fold* predictions lets the meta-learner over-trust whichever base model overfits its training set most (usually the deepest trees). Ali's `exp-0005` properly evaluates all 14 candidates on **10-fold OOF predictions** (and cross-fits the logistic meta-learner on the same 10 group folds), selecting **`mean_prob(CatBoost + LightGBM)`** (`0.9439` CV / `0.9378` test, beating every single base model).

- Note why Adham's phase-1 stacker failed (`TRACKED-SUMMARY.md:151-168`): combining `histgb_plain + histgb_tuned + rf` had `0.955–0.990` error correlation and omitted the strongest boosters, whereas Ali combined **structurally distinct GBDTs** (CatBoost's oblivious trees + ordered target stats vs LightGBM's leaf-wise histogram trees).

---

## 12. Hyperparameter Tuning, Pruning & Freezing

### 12.1 Optuna & TPE (Tree-structured Parzen Estimator)
- Rather than blind grid/random search, **TPE** builds probabilistic models `l(x)` of top-performing trials and `g(x)` of poorer trials, proposing the next trial maximizing `l(x) / g(x)`.
- **Multivariate TPE (`multivariate=True`, Ali)** models joint correlations between hyperparameters (e.g., higher `n_estimators` paired with lower `learning_rate`), outperforming independent **univariate TPE (Adham)** on GBDT search spaces.

### 12.2 Pruning (`MedianPruner`)
- During 10-fold CV, a bad hyperparameter configuration reveals itself by fold 3–4.
- **Ali's `MedianPruner(n_startup_trials=5, n_warmup_steps=3)`** reports the running mean AUC after each fold and aborts trials below the median of completed trials—freeing budget to run `60/60/60/30` trials.
- **Adham** has no pruner (evaluating all 5 folds of every trial via `cross_val_score`), limiting budgets to `25/15/35/15`.

### 12.3 Persistence & Freezing (Preventing Tuning Drift)
- **Ali:** Stores trials in resumable SQLite (`study.db`), then runs `src/tuning/freeze.py` to generate an immutable YAML config + copy `tuning_best_params.json` and `tuning_trials.csv` into the new experiment folder. *(Gap: Ali never committed the resulting tuned experiment runs.)*
- **Adham:** Persists JSON snapshots after every trial, then uses regex (`re.subn` in `taskb_pipeline.py:132`) to overwrite `TUNED_PARAMS` directly inside `classification/models.py`. *(Strength: Adham actually ran and committed all 4 tuned configs; weakness: mutating source code with regex is fragile.)*
- **Recommended:** Ali's SQLite + multivariate TPE + `MedianPruner` + YAML `freeze.py` workflow—actually executed and committed.

---

## 13. Evaluation Metrics, Triple Views & Calibration

### 13.1 Discrimination (Ranking) Metrics
- **ROC-AUC:** Probability a randomly chosen canceled booking is scored higher than a randomly chosen kept booking. Threshold-free (`0.5` = random, `1.0` = perfect). Primary selection metric in both branches.
- **PR-AUC (Average Precision):** Area under the Precision–Recall curve. Focuses strictly on the positive class (`IsCanceled=1`).

### 13.2 Threshold-Dependent Classification Metrics
At a chosen cutoff `t` (predict `1` if `p >= t`):
- **Precision** = `TP / (TP + FP)` — of flagged bookings, how many actually cancel?
- **Recall** = `TP / (TP + FN)` — of actual cancellations, how many did we catch?
- **F1** = `2 * Precision * Recall / (Precision + Recall)` — harmonic mean assuming FP and FN have equal weight.
- **Confusion Matrix** = `(TN, FP, FN, TP)`.

### 13.3 Probability Quality (Calibration) Metrics
A model can have an excellent ROC-AUC while outputting badly miscalibrated probabilities (e.g., predicting `0.60` when the true cancel rate is `0.40`). Calibration matters directly for expected-revenue overbooking formulas and cost-optimal thresholds.
- **Brier Score:** `mean((p - y)^2)`. Proper scoring rule measuring both ranking and calibration (lower is better; `0` is perfect).
- **Log Loss (Binary Cross-Entropy):** `-mean(y log(p) + (1-y) log(1-p))`. Heavily penalizes confident wrong predictions (lower is better).
- **ECE (Expected Calibration Error):** Partitions predictions into `B=10` bins and computes the weighted average absolute gap `|mean_observed - mean_predicted|` (lower is better).
- **Adham** reports all three (`Brier`, `log_loss`, `ECE_10`) plus a multi-model reliability plot. **Ali** plots calibration curves but records none of the three numeric metrics in `metrics.json`. **Recommended:** Always record Brier, log loss, and ECE.

### 13.4 Triple-View Evaluation (Solving the Duplicate Illusion)
Because 32.65% of rows are exact copies with a 65.8% cancel rate, Adham (`classification/run.py:126-142`) scores every prediction vector three ways:
1. **`row_weighted`:** Every booking row has weight `1`. Measures **operational impact** on the real booking stream.
2. **`block_uniform`:** Every row has weight `1 / fine_block_size`. Each unique booking profile counts equally whether it appeared 1 time or 180 times.
3. **`singleton_only`:** Restricted strictly to bookings with no exact twin (`block_size == 1`). Cleanest measure of **generalization to novel individual bookings**.

- **Why all three are indispensable:** A model that only scores `0.94` row-weighted might score `0.88` on singletons—or worse if it overfits repeated agency templates. Reporting only `row_weighted` (Ali) hides this gap.

---

## 14. Statistical Uncertainty: Paired Block Bootstrap

Point estimates like `0.9422` vs `0.9411` mean nothing without uncertainty intervals.

### Why Standard Row-Level Bootstrap Fails Here
Resampling individual rows assumes all 67,433 development rows are statistically independent. In reality, 33,461 rows belong to multi-row duplicate/reservation blocks. Row-level bootstrap treats 180 copies of one group booking as 180 independent observations, **severely underestimating standard errors** and producing falsely narrow confidence intervals.

### Block Bootstrap & Paired Deltas
1. **Block (cluster) bootstrap:** Resample **whole groups** with replacement (bringing all rows of a drawn group along), preserving within-group correlation.
2. **Paired comparison:** Draw the *exact same* resampled blocks for Model A and Model B, compute `delta_b = AUC(A) - AUC(B)` for `b = 1..B`, and take the 2.5th and 97.5th percentiles for the 95% CI plus `p_direction` (share of draws crossing zero). Pairing cancels shared sample difficulty variance, giving vastly higher statistical power than comparing two unpaired CIs.

| Property | Adham (`run.py:145-173`) | Ali (`bootstrap.py:72-133`) | Recommended |
| --- | --- | --- | --- |
| Resampling unit | **Coarse reservation block** | Fine `group_id` block | **Coarse reservation block** |
| Pairing | Unpaired (single model CI) | **Paired** (`left - right` delta CI + `p_direction`) | **Paired** (plus single-model CI) |
| Replicates (`n_boot`) | `300` (~7.5 draws in each 2.5% tail — noisy!) | **`2,000`** (50 draws per tail — stable) | **`2,000`** |
| Views covered | Row + Block-uniform | Row only | **Row + Block-uniform + Singleton** |

---

## 15. Thresholds, Business Cost Matrices & Temporal Drift

### 15.1 Turning Probabilities into Hotel Actions
- **F1-optimal threshold (Ali exact via `precision_recall_curve`; Adham coarse grid `0.05` / `0.01`):** Good neutral ML benchmark, but implicitly assumes `Cost(FP) == Cost(FN)`.
- **Cost-sensitive threshold (Adham `run.py:945-999`):** Minimizes expected operational loss:
  $$\text{Expected Cost} = w_{\text{FN}} \cdot \text{FN} + w_{\text{FP}} \cdot \text{FP}$$
  Adham translates every threshold (`0.10` to `0.90`) into concrete hotel metrics **per 10,000 bookings** (`flagged`, `caught`, `missed`, `false_alarms`) and total cost under `FN:FP = 1:2` and `1:3` (reflecting that walking a guest due to an unnecessary overbooking action / false alarm often costs 2x–3x more than an empty room-night from a missed cancellation).
- **Bayes-optimal threshold insight:** For calibrated probabilities with error costs $C_{\text{FN}}$ and $C_{\text{FP}}$, the theoretically optimal threshold is:
  $$t^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$$
  For `FN:FP = 1:2`, $t^* = 2/3 \approx 0.67$; for `FN:FP = 1:3`, $t^* = 3/4 = 0.75$—far above the F1-optimal threshold (~`0.42–0.44`)! That is why F1-optimal alone is not an operational policy.

### 15.2 Temporal (Forward-in-Time) Drift Check
- Both branches use random group-aware splits spanning 2015–2017. In production, a hotel trains on *past* years to predict *future* arrivals—where pricing, agency mix, and macro travel patterns drift.
- **Adham's `run.py temporal-check` (`run.py:819-863`)** trains strictly on arrivals `< 2017-01-01` and scores arrivals `>= 2017-01-01` across all three views—empirically quantifying temporal degradation instead of leaving it as an untested disclaimer (Ali).

---

## 16. Feature Importance: Tree Gain vs Permutation Importance

- **Built-in tree importance (`feature_importances_`, Ali):** Sums split counts or gain across trees during training. Fast, but **biased toward high-cardinality and continuous features** (e.g., `Agent`, `ADR`, `LeadTime`) and not comparable across model families.
- **Permutation importance (`run.py:1114-1137`, Adham):** Randomly shuffles one raw input column at a time (`n_repeats=5`) and measures the resulting drop in `ROC-AUC` on held-out rows. Model-agnostic, operates on raw pre-booking columns (summing across all derived/encoded descendants automatically), and reflects true predictive reliance.
- **Best practice:** Compute permutation importance on **development OOF predictions** (not the holdout, to keep holdout strictly for final scoring), and keep note that correlated features split permutation importance between each other.

---

## 17. Model Serving, Train/Serve Skew & Reproducibility

### 17.1 Train/Serve Skew
**Train/serve skew** occurs when preprocessing, missing-value rules, category integer codes, or thresholds differ between training and live inference.
- **Why LightGBM/XGBoost native categoricals are tricky at serving:** They store split decisions against integer category indices (`0, 1, 2, ...`). If inference builds a `pd.Categorical` from a single booking row, `"PRT"` gets code `0` instead of its training code `112`—silently producing garbage predictions!
- **Adham's solution (`features.py:161-186`, `serve.py`):** Embeds `RareCategoryGrouper` (which freezes `self.categories_` during `fit`) inside the serialized sklearn `Pipeline` + writes a `manifest.json` with artifact SHA-256, data SHA-256, schema, threshold, sklearn version, and runtime `assert_no_leakage`. *(Design is A+; execution in HEAD is broken due to stale `manifest.json` and missing `lgbm_tuned.joblib`.)*
- **Ali's solution (`predict.py:44-63, 112-161`):** Reconstructs the exact sorted training vocabulary from `development.csv` at inference time and provides both CLI and Tkinter GUI. *(Fragilities: requires `development.csv` to exist on disk in production, and crashes on CatBoost because `catboost_model.py` saves `model.cbm` while `predict.py` only loads `model.joblib`.)*
- **Recommended:** Serialize the exact preprocessing + category vocabulary inside one self-contained artifact alongside Adham's `manifest.json` contract, and add an end-to-end serving test covering **every** model family (including CatBoost).

### 17.2 Reproducibility & Governance Stack
True ML reproducibility requires six pillars:
1. **Immutable experiment configs & IDs** (Ali's `configs/` + `experiments/exp-XXXX/`).
2. **Written ADRs** explaining *why* decisions were made (Ali's `docs/decisions/0001-0006`).
3. **Cryptographic lineage** (split SHA-256, holdout SHA-256 lock, artifact SHA-256, clean non-`-dirty` git commit hash).
4. **Exact pinned dependencies** matching what the code actually imports (fix both branches' `requirements.txt`).
5. **Automated invariant tests** (Ali's 16 tests + Adham's leakage/serving tests + a docs-vs-code consistency check).
6. **Clean separation of historical vs canonical reports** so stale dedup-era numbers never masquerade as current results.

---

## 18. Quick-Reference Master Blueprint & Glossary

### Recommended Canonical Configuration

| Decision Area | Best Choice | Borrowed From |
| --- | --- | --- |
| Prediction point | Explicitly lock **Book Now** or **Confirmation** in ADR + header | Product decision |
| Row policy | Keep all `79,330` rows (`41.73%` pos); dedup as sensitivity ablation | Both (ablation from Adham) |
| Data-quality fixes | Strip -> 8 NA markers -> `clean_agent_id` -> `IsCompany` + `ArrivalWeekISO` | Adham |
| Grouping | `coarse_group_key` for splits/CV; `fine_group_key` for triple-view weights | Adham |
| Outer split & CV | `85/15` outer + `10-fold` inner CV (x 3 seeds for final comparison) | Ali + Adham |
| Holdout lock | Read-only SHA-256 locked holdout, single `--confirm-final` audit | Adham |
| Features | Cleaned raw baseline (+ `IsCompany`, `ArrivalWeekISO`); engineered set as ablated challenger | Ali + Adham |
| Categorical handling | Per-fold `"Missing"` vs `"__OTHER__"`; native cats for GBDTs, OHE for linear; **no non-group TargetEncoder** | Adham (separation) + Ali (no TE) |
| Dim reduction | Per-fold strictly unsupervised PCA/LDA + dense OHE control (diagnostic only) | Ali |
| Models & ensemble | LogReg + LightGBM + CatBoost + XGBoost + OOF Ensemble (unweighted) | Ali |
| Tuning | Optuna multivariate TPE + `MedianPruner` + SQLite + YAML `freeze.py` | Ali |
| Evaluation | Triple views + ROC/PR-AUC + Brier/LogLoss/ECE + 2,000 paired coarse-block bootstrap + temporal check | Adham + Ali |
| Thresholds | Exact OOF F1 threshold + business cost table (`1:2`, `1:3` per 10k bookings) | Ali + Adham |
| Serving & engineering | Modular `src/` package + self-contained pipeline/vocab artifact + `manifest.json` + CLI/GUI + 20+ tests | Ali + Adham |

### Compact Glossary
- **ADR (Architecture Decision Record):** Short versioned document capturing a technical decision, its context, and its consequences.
- **Base rate:** Overall fraction of positive outcomes (`41.73%` keep-all, `30.14%` deduped).
- **Block-uniform view:** Scoring metric where each row is weighted by `1 / fine_block_size`, giving every unique booking profile equal weight.
- **Brier score:** Mean squared error of predicted probabilities; lower is better.
- **Calibration:** How closely predicted probabilities match observed cancellation frequencies.
- **Coarse group key:** Reservation-event identifier merging sibling rooms (same agent, arrival/booking dates, country, segment, deposit) so multi-room bookings never split across folds.
- **ECE (Expected Calibration Error):** Weighted average gap between predicted probabilities and observed rates across probability bins.
- **Fine group key:** Exact booking-profile hash over all cleaned pre-booking features.
- **Group / twin leakage:** Placing exact duplicates or sibling rooms of one booking in both train and validation folds.
- **LDA (Linear Discriminant Analysis):** Supervised linear projection onto at most `K - 1` (1 for binary) class-separating axes.
- **Log loss:** Negative log-likelihood of true labels given predicted probabilities; penalizes confident errors sharply.
- **Nested CV:** Inner CV for tuning inside outer CV for unbiased performance estimation.
- **OOF (Out-of-Fold) predictions:** Predictions for each development row produced by the fold model that excluded it.
- **Paired block bootstrap:** Resampling whole group blocks with replacement and computing `metric(A) - metric(B)` on the exact same draws.
- **PCA (Principal Component Analysis):** Unsupervised orthogonal projection capturing maximum feature variance.
- **Permutation importance:** Model-agnostic drop in held-out metric when a single raw input feature is randomly shuffled.
- **PR-AUC:** Area under the Precision–Recall curve.
- **Pruner (`MedianPruner`):** Stops underperforming Optuna trials mid-CV to save compute.
- **ROC-AUC:** Probability a random positive is ranked above a random negative.
- **Row-weighted view:** Standard scoring where every room booking row counts once (operational view).
- **SGKF (`StratifiedGroupKFold`):** Cross-validation splitter preserving both class proportions and group integrity.
- **Singleton view:** Scoring restricted to unique bookings that have no exact twin (`block_size == 1`).
- **Stacking:** Training a meta-model on OOF predictions of base models.
- **Target encoding:** Replacing category values with smoothed target means; leaks if internal CV is not group-aware.
- **Temporal drift:** Performance degradation when predicting future time periods from past data.
- **TPE (Tree-structured Parzen Estimator):** Bayesian hyperparameter sampler used by Optuna.
- **Train/serve skew:** Any discrepancy between training preprocessing/vocabularies and live inference.
