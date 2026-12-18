# Overbook Classification: Cancellation Prediction for City Hotel H2

## Full Task B Technical Report

**Course context:** CSE382 / Khalifa ML - City Hotel (H2), Task B cancellation classification  
**Target:** `IsCanceled` (Canceled or No-Show)  
**Prediction point:** the instant the guest clicks **Book Now**  
**Repository:** `F:/Notes/Projects/GENERAL/Overbook`  
**Worktree:** `F:/tmp/opencode/overbook-main`  
**Branch documented:** `app-classification`  
**Report date:** 2026-12-18

---

## Executive summary

This report documents the cancellation-classification project from its first logistic baseline to the audited and served LightGBM pipeline in the Overbook application. The final canonical design is intentionally compact and leak-free:

- **17 raw pre-booking input fields** (`10` numeric including `ArrivalDateYear` + `7` categorical; `ArrivalDateYear` is used only for grouping and deriving `ArrivalDayOfWeek`, leaving `16` raw fields in model inputs)
- **6 engineered features** (`4` numeric + `2` categorical) producing **22 model columns** (`13` numeric + `9` categorical)
- **16 banned columns** enforced in `classification/schema.py` (`9` direct/post-booking/ID/corrupt-date fields + `7` indirect/temporal/PMS-artifact fields)
- **2 fully unsupervised preprocessing branches** (`native_cat`, `scaled_ohe`) built with plain top-level DataFrame functions (`FunctionTransformer`), `.set_output(transform="pandas")`, and `RareCategoryGrouper` as the sole custom estimator
- **4 model families** - Logistic Regression, Random Forest, LightGBM, XGBoost
- **8 registered variants** - one baseline and one Optuna-tuned version per family
- **175 tuning trials** across the four families (`40 + 25 + 60 + 50`)
- **3 seeds x 5 coarse-grouped folds = 15 paired folds** for model comparison on **63,073 development rows**
- **zero target encoding**
- **one single-use, SHA-256-locked holdout** (**16,087 rows**, `lock_verified: true`) — audited once with `run.py audit --confirm-final`
- **one self-contained served pipeline** plus manifest, registry, input schema, and training fingerprints (all trained and exported on `scikit-learn 1.7.2`)

The served default and CV champion is `lgbm_tuned`. Across the 15 paired development folds (`3 seeds x 5 folds`), `lgbm_tuned` achieves mean ROC-AUC **0.8407 ± 0.0075**, PR-AUC **0.8282**, Brier **0.1525**, and Log Loss **0.4611**. On 5-fold out-of-fold predictions (`seed=42`), the exact F1-optimal decision threshold is **0.366686** (`best_f1_exact = 0.721377`), with ECE (10 bins) **0.0130**, Brier **0.1519**, and Log Loss **0.4594**. Its exported serving artifact records 5-fold CV ROC-AUC **0.84229**, F1 **0.72133** (at threshold `0.366686`), Brier **0.15187**, and Log Loss **0.45942** on **63,073 training rows** with **17 raw input fields**.

The single final holdout audit (`run.py audit --confirm-final`) has been executed on the locked **16,087-row** holdout (`lock_verified: true`). At the OOF-tuned threshold **0.366686**, `lgbm_tuned` achieves **ROC-AUC = 0.85008**, **PR-AUC = 0.84303**, **F1 = 0.72824**, **Accuracy = 0.74358**, **Precision = 0.66279**, **Recall = 0.80804**, **Brier = 0.14814**, and **Log Loss = 0.44732** (`TN=6435, FP=2812, FN=1313, TP=5527`).

The project's guiding rule is simple: **the prediction point decides the feature contract**. Once the contract is fixed, every other decision - cleaning, grouping, splitting, preprocessing, evaluation, thresholding, auditing, and serving - follows from it.

---

## Reading guide

The classification work spans several eras. This report keeps them distinct.

| Document or era | What it established |
| --- | --- |
| Early baseline (`053fcce`) | Preprocessing, logistic classifier, threshold tuning, artifact and manifest |
| Cleaning pipeline (`487b5f1`, `a164b96`) | Inspect, leakage audit, clean, locked split, pipeline specification |
| Broad phase 1 | 41 registered variants across 7 families, deduplicated dataset, locked holdout, `histgb_plain` historical champion |
| Cross-branch comparison | 38 decisions compared between the Adham and Ali classification branches, with the best ideas synthesized |
| Canonical simplification (`9aa978e`) | Two unsupervised preprocessors, four model families, no target encoding |
| Focused features (`b1f1176`) | Compact engineered feature design (subsequently tightened under the stricter leakage firewall) |
| Full regeneration (`e3e2edd`) | Matrix, sweep, dimensionality study, served LightGBM artifact |
| Application integration (`5d48b80`) | Classification page, live API, exported artifacts |
| Cleanup (`7f61e5b`) | Dead-code and duplicate-helper removal across the pipeline |
| Code report (`d3b5880`) | Human-readable account of the cleaned code |
| Leakage firewall & weekday (`66a0ea4`) | Expanded `BANNED` to 16 columns (adding 7 indirect/PMS-artifact bans), dropped `ArrivalDateYear` from model inputs after deriving `ArrivalDayOfWeek`, slimmed `coarse_group_key()`, and wired holdout metrics into `export.py` |
| Plain-DataFrame refactor & final audit (`dd664ee`) | Refactored `classification/features.py` per `CodeFix.md` (`FunctionTransformer` + `.set_output(transform="pandas")` + `RareCategoryGrouper`), re-tuned all 4 families, ran 15-fold matrix/dimreduce/sweep, executed single final holdout audit, and exported `sklearn 1.7.2` artifacts |

The older reports are historical evidence from earlier data/feature eras, not current performance estimates. All current figures in this report come from the post-`dd664ee` leak-free canonical pipeline.

---

# Part I - Problem and data

## 1. Problem framing

### 1.1 A single hotel, a single decision

The model predicts cancellation for the City Hotel booking stream. A single-hotel model has one market mix, one room-type structure, one deposit policy, and one operational base rate. It is the unit a revenue manager can actually act on. The classification code explicitly excludes H1 references, and the test suite checks it (`test_no_h1_references_in_code`).

### 1.2 The target

`IsCanceled` is the hotel's own label. It folds no-shows into cancellations, which matches the operational question: will this room be occupied? The raw positive rate is **41.73%** (`0.41727` across `79,330` raw rows; `0.417863` across `79,160` clean rows).

This is a moderate imbalance, not a rare-event problem. Accuracy is therefore a poor headline: always predicting "not canceled" is 58.27% accurate while catching zero cancellations. The project leads with ROC-AUC for ranking, PR-AUC for the positive class, Brier/log loss/ECE for probability quality, and F1 or cost-weighted thresholds for decisions.

### 1.3 The prediction point

The model predicts at **Book Now**, before confirmation, before arrival, before room assignment, and without relying on PMS snapshot counters or post-submission artifacts. Every feature must be legitimately known at that instant. The contract is centralised in `classification/schema.py` and asserted at preparation, experimentation, audit, and inference time.

This is a product decision with a technical consequence. A model that uses deposit batching, special requests, parking spaces, cumulative prior-history snapshot counters, waitlist time, or final status may score higher offline while leaking post-booking or snapshot artifacts. The project chooses the strict Book Now contract first and accepts the honest difficulty of the remaining 17 raw pre-booking fields.

---

## 2. Data understanding

### 2.1 Shape and time span

- Raw H2: **79,330 rows x 31 source columns**
- Clean H2: **79,160 rows** (`170` impossible glitch rows dropped)
- Arrival years in source: 2015-2017 (`ArrivalDateYear` used only to construct `ArrivalDayOfWeek` and `coarse_group_key()`, then excluded from model inputs)
- Target: `IsCanceled`
- Positive rate: raw **41.73%** (`0.41727`), clean **41.79%** (`0.417863`), dev **41.60%** (`0.415994`), holdout **42.52%** (`0.425188`)

### 2.2 Multi-row reservation blocks and duplicates

In the clean 79,160-row dataset (`clean_report.json`), **48,898 fine groups** exist under the 17-column pre-booking key: **42,013 fine singletons** and **37,147 rows sitting in multi-row fine blocks** (up to a maximum block size of **180** rows). When sibling rooms of the same agency/group booking are collapsed into reservation events (`coarse_group_key()`), there are **39,397 coarse groups**, and **2,526 coarse groups** span what would otherwise be separate fine groups.

These multi-row blocks are real group, agency, and multi-room bookings, not corruption. They cancel together more often than independent leisure bookings. The multi-row structure is therefore both a business fact and a statistical dependency.

The project handles it in two layers:

1. **Keep** all valid rows in the canonical dataset so the operational base rate and calibration stay realistic.
2. **Group** reservation siblings and exact profiles during splitting (`StratifiedGroupKFold` on `coarse_group_key()`) so the model cannot memorize a twin in another fold.

### 2.3 Missingness

- `Company` is missing on roughly 95% of rows. The raw ID is sparse and high-cardinality, so `classification/data.py` bans raw `Company` and replaces it with binary `IsCompany`: `1` when a company is present, `0` otherwise. This keeps the stable corporate/non-corporate signal and avoids memorizing rare IDs.
- `Agent` is missing on roughly 10% of rows. Missing Agent means a direct booking; a present Agent means an agency. The two have different cancellation behavior. Agent is therefore kept as a categorical feature with a dedicated `Missing` level, and `clean_agent_id()` strips whitespace, maps NA markers, and removes float-style suffixes such as `"9.0"` -> `"9"`.
- `Children` (and any other numeric fields with occasional missing values, e.g., 4 missing values in `train.csv` `Children`) are handled by per-fold median imputation with missing indicators (`SimpleImputer(strategy="median", add_indicator=True)`).

### 2.4 Edge cases and glitches

The `prepare` step keeps real operational edge cases and removes only impossible records (`drop_impossible_glitches` in `classification/data.py`). It drops **170 rows** (`0.21%` of `79,330`):

- **167** with zero guests (`Adults + Children + Babies <= 0`),
- **2** with `Babies > 4` (9 and 10),
- **1** with `ADR > 1000` (5400),
- **0** with negative ADR (`ADR < 0`).

It keeps complimentary `ADR == 0` bookings, adjoining children-only rooms where `Adults == 0` and `Children + Babies > 0`, and high but plausible prices (dev `train.csv` `ADR` ranges from `0.0` to `510.0`). Earlier branches exposed explicit flags such as `IsZeroADR`, `IsZeroGuests`, and `HasAnomalousBabies`; the canonical pipeline keeps the raw values and tree models can split at zero directly. Those flags are not part of the final **22 model columns**.

### 2.5 Label noise

Near-identical rows can still carry mixed outcomes (for instance, partial cancellations within a multi-room booking). No model can separate identical feature rows with different answers, establishing an irreducible noise floor and reinforcing the need for paired grouped fold comparisons and block-uniform/singleton views alongside row-weighted scores.

---

## 3. Leakage firewall

### 3.1 The 16 banned columns

`classification/schema.py` defines the single-source `BANNED` set (16 columns) and `assert_no_leakage()`:

| Column | Category | Reason |
| --- | --- | --- |
| `ReservationStatus` | Direct leak | Outcome encoded after the stay/cancellation (`Canceled`, `Check-Out`, `No-Show`) |
| `ReservationStatusDate` | Direct leak | Timestamp when the final status was recorded |
| `AssignedRoomType` | Post-booking / PMS | Room type assigned at check-in or allocation |
| `BookingChanges` | Post-booking / PMS | Cumulative amendments made after initial booking |
| `DaysInWaitingList` | Post-booking / PMS | Days spent on waitlist after initial submission |
| `ArrivalDateWeekNumber` | Corrupt calendar | Disagrees with the true arrival date in 53.8% of rows |
| `Company` | High-cardinality ID | 95% missing ID; replaced by binary `IsCompany` |
| `IsCanceled` | Target | Target variable, kept only as `y` |
| `SourceRowNumber` | Row identifier | Ordering/row-index identifier |
| `RequiredCarParkingSpaces` | Indirect / PMS artifact | Frequently updated at check-in/pre-arrival; non-zero values near-deterministically indicate non-cancellation |
| `DepositType` | Indirect / regime | `Non Refund` vs `No Deposit` / `Refundable` reflects hotel policy regimes and batch posting rules |
| `TotalOfSpecialRequests` | Post-booking / PMS | Often appended by guests or staff after booking; strongly separates cancellation rates |
| `Country` | Indirect / regime | High-cardinality origin proxy encoding channel/agent batching and historical regime shifts |
| `PreviousCancellations` | Indirect temporal | Cumulative PMS snapshot counter; reflects concurrent/future activity inside the dataset window rather than strict point-in-time history |
| `IsRepeatedGuest` | Indirect temporal | Cumulative PMS snapshot flag subject to the same snapshot leakage risk |
| `PreviousBookingsNotCanceled` | Indirect temporal | Cumulative PMS snapshot counter subject to the same snapshot leakage risk |

Additionally, `ArrivalDateYear` is retained in the 17 raw pre-booking columns **only** to compute `coarse_group_key()` and derive `ArrivalDayOfWeek`, and is then excluded from `MODEL_NUMERIC_COLUMNS` so the model cannot memorize historical calendar years (`2015-2017`) that do not generalize to future bookings.

In `data/processed/leakage_audit.json`, 15 of the 16 `BANNED` names appear in `H2.csv` (`SourceRowNumber` is absent from the CSV header), so 14 feature columns are dropped from `H2.csv` while `IsCanceled` is retained as the target `y` and `Company` is converted to `IsCompany` before dropping.

Every module imports the same `BANNED` set. A banned column in a feature list raises `AssertionError` immediately.

### 3.2 Leakage at four levels

The firewall is applied at:

1. **Preparation:** banned columns are dropped before `train.csv` and `holdout.csv` are written (`data.py prepare`).
2. **Experimentation:** `run.py` checks the loaded development frame (`load_dev`).
3. **Audit:** `run.py audit` repeats the check on both dev and holdout frames.
4. **Inference:** `serve.py` and the application reject banned columns in incoming data.

### 3.3 Per-fold stateful preprocessing

Every learned preprocessing value - median, scale, rare-category vocabulary, one-hot vocabulary, PCA components, LDA projection - is fitted inside the training fold only. The pipeline object encapsulates the whole graph, and the test suite checks unseen categories and `joblib` round-trip equality.

---

## 4. Dataset policy: keep all, group carefully

### 4.1 Why keep all

The operational unit is a room booking. City Hotel H2 faces a **41.79%** clean room-cancellation rate (`41.73%` raw), including multi-room group blocks. Keeping all valid rows:

- preserves the prior the model will see in production,
- keeps predicted probabilities calibrated near the observed base rate,
- avoids a large prior shift,
- and treats multi-room bookings as real room reservations rather than noise.

### 4.2 Why group

Keeping multi-row reservation blocks without grouping would be statistically dishonest: exact twins in both training and validation let the model memorize the answer. `StratifiedGroupKFold` with `coarse_group_key()` keeps them together. The canonical design therefore gets both benefits: realistic operational base rates and non-leaking grouped evaluation.

### 4.3 Why random CV and naive deduplication are rejected

- **Random CV** splits twin rows and sibling rooms of the same reservation across train and validation folds, artificially inflating discrimination.
- **Deduplicating training rows while evaluating the full stream** creates a strong base-rate mismatch between training (~30% unique-profile cancel rate) and production (~42% room-booking cancel rate), degrading probability calibration.

Instead, the project trains on all valid room bookings, splits strictly by `coarse_group_key()`, and reports **triple-view metrics** (row-weighted, block-uniform, and singleton-only) so multi-row effects remain transparent.

---

## 5. Grouping keys

### 5.1 Fine group key

`fine_group_key()` hashes the **17 pre-booking fields** (`PREBOOKING_COLUMNS`) after string normalization (`strip()`, `<NA>` fill, pipe-joined, 64-bit pandas hash). It identifies exact pre-booking profiles and is used for:

- block-uniform weights (`1 / fine_block_size`),
- singleton-only evaluation (`fine_block_size == 1`),
- overlap assertions between train and holdout.

### 5.2 Coarse group key

`coarse_group_key()` starts from `fine_group_key()`. For agency/group/TA/corporate bookings — where `Agent` is non-missing or `MarketSegment` is in `{"Groups", "Offline TA/TO", "Online TA", "Corporate"}` — it hashes the reservation event using the four-part tuple:

`(agent, arrival, booking, segment)`

where `arrival` is formatted as `YYYY-MM-DD`, `booking` is `arrival - LeadTime` days formatted as `YYYY-MM-DD`, `agent` is cleaned via `clean_agent_id()`, and `segment` is `MarketSegment` (notice `country` and `deposit` are no longer part of the key because both were moved to `BANNED`).

It deliberately ignores `ReservedRoomType`, `Adults`, `Children`, `Babies`, and `ADR`, because sibling rooms of one reservation can differ on those fields while sharing a cancellation fate. Direct/individual bookings fall back to `fine_group_key()` so unrelated walk-ins arriving on the same day are not over-merged.

### 5.3 Measured impact

From `data/processed/clean_report.json` on the **79,160** clean rows:

- **Fine groups:** `48,898` (`42,013` fine singletons; `37,147` rows in multi-row blocks; max block size `180`)
- **Coarse groups:** `39,397`
- **Coarse blocks spanning a fine-only split:** `2,526`

Coarse grouping closes a real leakage channel that row-level and fine-only splitters leave open, and `test_fine_groups_nested_in_coarse_groups` verifies every fine group maps to exactly one coarse group.

---

## 6. Split and holdout discipline

### 6.1 Outer split

`split_grouped()` uses `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`. Fold 0 becomes the locked holdout; folds 1-4 become development (`train.csv`). This gives an approximately 80/20 split while preserving both class balance and coarse-group integrity.

Train and holdout group sets are explicitly asserted disjoint (**0 group overlaps** on both `coarse_group_key()` and `fine_group_key()`).

### 6.2 Physical lock

The holdout CSV is written, set read-only (`stat.S_IREAD`), and accompanied by `data/processed/holdout.lock.json`. The audit command (`classification/run.py audit`):

- verifies `lock["status"] == "LOCKED"` and checks the live SHA-256 of `holdout.csv` against `holdout_sha256`,
- requires `--confirm-final`,
- refuses a second read if `final_audit.json` already exists unless `--force-overwrite` is explicit,
- and records `lock_verified: true` along with all metrics and plots.

### 6.3 Authoritative dataset & split counts

From `data/processed/run_manifest.json`, `clean_report.json`, and `holdout.lock.json`:

| Split / Snapshot | Rows | Positive rate | Fine groups | Coarse groups | Singletons | SHA-256 (prefix) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Raw `H2.csv` | 79,330 | 0.417270 | — | — | — | — |
| Clean (`clean.csv`) | 79,160 | 0.417863 | 48,898 | 39,397 | 42,013 | `c41504af3c52...` |
| Development (`train.csv`) | 63,073 | 0.415994 | 39,016 | 31,394 | 33,502 | `96d7a22945f9...` |
| Locked holdout (`holdout.csv`) | 16,087 | 0.425188 | 9,882 | 8,003 | 8,511 | `5b5f59b2ec90...` |

Group overlap between `train.csv` and `holdout.csv`: **0** coarse groups, **0** fine groups.

---

# Part II - Features and preprocessing

## 7. Feature system

### 7.1 The 17 raw pre-booking fields

`classification/schema.py` defines `PREBOOKING_COLUMNS = RAW_NUMERIC_PREBOOKING + RAW_CATEGORICAL_PREBOOKING` (**10 numeric + 7 categorical = 17 raw pre-booking fields**):

| Feature | Raw Type | Role in pipeline |
| --- | --- | --- |
| `LeadTime` | numeric | Booking horizon; one of the strongest behavioral signals |
| `ArrivalDateYear` | numeric | **Used only** for `coarse_group_key()` and deriving `ArrivalDayOfWeek`; **excluded from model inputs** (`MODEL_NUMERIC_COLUMNS`) |
| `ArrivalDateDayOfMonth` | numeric | Within-month timing (and input to `ArrivalDayOfWeek`) |
| `StaysInWeekendNights` | numeric | Stay length and leisure pattern |
| `StaysInWeekNights` | numeric | Stay length and business pattern |
| `Adults` | numeric | Party size |
| `Children` | numeric | Family demand |
| `Babies` | numeric | Family demand; rare but real |
| `ADR` | numeric | Quoted nightly rate at Book Now (`0` kept, glitches `>1000` or `<0` dropped) |
| `IsCompany` | numeric | Binary corporate presence derived from 95%-empty `Company` |
| `ArrivalDateMonth` | categorical | Seasonality and holiday demand (and input to `ArrivalMonthSin`/`Cos` & `ArrivalDayOfWeek`) |
| `Meal` | categorical | Package type and rate plan |
| `MarketSegment` | categorical | Commercial segment |
| `DistributionChannel` | categorical | Booking path |
| `ReservedRoomType` | categorical | Product tier |
| `Agent` | categorical | Travel agency behavior (`Missing` = direct booking) |
| `CustomerType` | categorical | Relationship type (`Transient`, `Contract`, `Transient-Party`, `Group`) |

Because `ArrivalDateYear` is excluded after `add_features()` derives `ArrivalDayOfWeek`, **16 raw fields** (`9` numeric in `KEPT_RAW_NUMERIC` + `7` categorical in `RAW_CATEGORICAL_PREBOOKING`) pass into the model feature matrix alongside the 6 engineered features.

### 7.2 The 6 engineered features (22 model columns)

`add_features()` in `classification/features.py` transforms the **17** raw inputs into **22 model columns** (**13 numeric** in `MODEL_NUMERIC_COLUMNS` + **9 categorical** in `MODEL_CATEGORICAL_COLUMNS`):

| Feature | Type | Formula / Derivation | Job |
| --- | --- | --- | --- |
| `TotalNights` | numeric | `StaysInWeekendNights.fillna(0) + StaysInWeekNights.fillna(0)` | Total length of stay |
| `TotalStayCost` | numeric | `ADR * TotalNights` | Total quoted room value of the stay |
| `ArrivalMonthSin` | numeric | `sin(2 * pi * (month_num - 1) / 12)` | Circular seasonality for linear models |
| `ArrivalMonthCos` | numeric | `cos(2 * pi * (month_num - 1) / 12)` | Circular seasonality keeping December next to January |
| `ArrivalDayOfWeek` | categorical | 3-letter weekday `"Mon".."Sun"` from (`ArrivalDateYear`, `ArrivalDateMonth`, `ArrivalDateDayOfMonth`), or `"Missing"` if unparseable | Captures weekend vs mid-week arrival regimes without exposing raw calendar year |
| `Agent_MarketSegment` | categorical | `Agent + "_" + MarketSegment` | Explicit interaction so linear learners can pair agency and commercial segment |

The registry (`application/models/classification/registry.json`) and `input_schema.json` record `features: 17` because those are the raw pre-booking fields supplied by the caller. Internally, `add_features()` drops `ArrivalDateYear` and emits the **22** clean model columns (`13` numeric + `9` categorical).

### 7.3 Feature candidates considered and set aside

- **7 indirect/temporal/PMS-artifact fields moved to `BANNED`:** `RequiredCarParkingSpaces`, `DepositType`, `TotalOfSpecialRequests`, `Country`, `PreviousCancellations`, `IsRepeatedGuest`, and `PreviousBookingsNotCanceled` were excluded in commit `66a0ea4` because they capture post-booking/check-in PMS artifacts, policy/batching regimes, or cumulative snapshot leakage rather than strict Book Now guest behavior.
- **`ArrivalDateYear` as a model feature:** used only to derive `ArrivalDayOfWeek` (and `coarse_group_key()`), then dropped before modeling because future years are unseen at inference time and calendar year memorizes historical regime shifts.
- **Raw `Company` and `ArrivalDateWeekNumber`:** replaced/excluded (`Company` -> `IsCompany`; `ArrivalDateWeekNumber` has a 53.8% calendar mismatch).
- **Target encoding:** set aside in the canonical branch so preprocessing stays 100% unsupervised and PCA/LDA diagnostics remain target-free.
- **`TotalGuests` and anomaly flags:** omitted because raw party counts and `ADR`/`Adults`/`Children`/`Babies` are already present for tree splits.

---

## 8. Preprocessing (`CodeFix.md` refactor)

### 8.1 Plain-DataFrame pipeline architecture

In commit `dd664ee` (`CodeFix.md` refactor of `classification/features.py`), custom feature-engineering and math transformer classes were replaced by standard scikit-learn idioms over pandas DataFrames:

1. **Plain top-level DataFrame functions wrapped in `FunctionTransformer`:**
   - `add_features(X: pd.DataFrame) -> pd.DataFrame` normalizes the 17 inputs via `normalise_frame(X, RAW_NUMERIC_PREBOOKING)`, asserts `assert_no_leakage(df.columns)`, computes the 6 engineered features, drops `ArrivalDateYear`, and returns `df[MODEL_NUMERIC_COLUMNS + MODEL_CATEGORICAL_COLUMNS]` (22 columns).
   - `engineered_feature_names(transformer, input_features=None)` returns the 22 output column names as a top-level picklable callable for `FunctionTransformer(..., feature_names_out=engineered_feature_names)`.
   - `signed_log1p(x)` (`np.sign(x) * np.log1p(np.abs(x))`) is a top-level function wrapped in `FunctionTransformer(signed_log1p, feature_names_out="one-to-one")`.
2. **`.set_output(transform="pandas")` on `ColumnTransformer`:** Both branches emit named pandas DataFrames (`verbose_feature_names_out=False`), preserving column names and pandas `category` dtypes directly into LightGBM and XGBoost.
3. **`RareCategoryGrouper` as the sole custom estimator:** Inherits from `(TransformerMixin, BaseEstimator)` and groups categories seen `< 10` times in the training fold into `"__OTHER__"`, while keeping `"Missing"` separate and emitting a fixed `pd.Categorical` vocabulary.

### 8.2 Two preprocessing branches

**`native_cat` (LightGBM, XGBoost):**

1. `SimpleImputer(strategy="median", add_indicator=True)` on the 13 `MODEL_NUMERIC_COLUMNS`,
2. `RareCategoryGrouper(min_frequency=10)` on the 9 `MODEL_CATEGORICAL_COLUMNS`, emitting pandas `category` dtype (`"Missing"` kept separate from `"__OTHER__"`).

**`scaled_ohe` (Logistic Regression, Random Forest, PCA, LDA):**

1. Skewed numeric branch (`SKEWED_NUMERIC_COLUMNS = ["LeadTime", "ADR", "TotalStayCost"]`): `SimpleImputer(strategy="median", add_indicator=True)` -> `FunctionTransformer(signed_log1p)` -> `RobustScaler()`,
2. Other numeric branch (`OTHER_NUMERIC_COLUMNS`, the remaining 10 numeric model columns): `SimpleImputer(strategy="median", add_indicator=True)` -> `StandardScaler()`,
3. Categorical branch (`MODEL_CATEGORICAL_COLUMNS`, 9 columns): `RareCategoryGrouper(min_frequency=10)` -> `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.

With the 63,073-row development set, the `scaled_ohe` preprocessor expands the 22 model columns into **326 dense features** (used by `logreg_baseline`, `rf_baseline`, and `dimreduce`).

### 8.3 Zero target encoding, Missing vs Unseen, and unweighted classes

- **Zero target encoding:** Every learned quantity (medians, robust/standard scales, rare-category vocabularies, one-hot columns) is fitted unsupervised inside each training fold.
- **Missing vs `__OTHER__`:** Missing `Agent` denotes a direct booking (`"Missing"`), whereas a rare or unseen inference agency maps to `"__OTHER__"`.
- **Unweighted classes:** With a ~41.6%–42.5% positive rate, unweighted training preserves calibrated probabilities; business asymmetry is handled via the decision threshold.

---

# Part III - Models, tuning, and experiments

## 9. Model portfolio

### 9.1 Four canonical families

| Family | Variants | Preprocessing | Role |
| --- | --- | --- | --- |
| Linear | `logreg_baseline`, `logreg_tuned` | `scaled_ohe` | Interpretable, calibrated linear reference |
| Bagging | `rf_baseline`, `rf_tuned` | `scaled_ohe` | Variance reduction and nonlinear interactions without boosting |
| Boosting | `lgbm_baseline`, `lgbm_tuned` | `native_cat` | Leaf-wise histogram boosting with native categories; **CV champion & served default** |
| Boosting | `xgboost_baseline`, `xgboost_tuned` | `native_cat` | Depth-wise histogram boosting (`tree_method="hist"`, `enable_categorical=True`) |

### 9.2 Frozen tuned configurations (`TUNED_PARAMS`)

Optuna tuning ran on `train.csv` (`63,073` rows, 5-fold `StratifiedGroupKFold(coarse_group_key)`, `seed=42`, `TPESampler(multivariate=True, n_startup_trials=8)` + `MedianPruner(n_startup_trials=5, n_warmup_steps=3)`), maximizing mean 5-fold CV ROC-AUC. All 175 requested trials executed and the winning hyperparameters are frozen in `classification/models.py` (`TUNED_PARAMS`):

| Family | Model | Preprocessing | Trials (completed / pruned) | Best 5-fold CV ROC-AUC | Frozen `TUNED_PARAMS` (`classification/models.py`) |
| --- | --- | --- | ---: | ---: | --- |
| `logreg` | `LogisticRegression` | `scaled_ohe` | 40 (40 / 4) | 0.7999 (`0.799892`) | `{"C": 0.22103472836010124, "penalty": "l2", "solver": "lbfgs"}` (`max_iter=2000`) |
| `rf` | `RandomForestClassifier` | `scaled_ohe` | 25 (25 / 0) | 0.8356 (`0.835592`) | `{"n_estimators": 313, "max_depth": 16, "min_samples_leaf": 5, "max_features": 0.3, "criterion": "gini"}` |
| `lgbm` | `LGBMClassifier` | `native_cat` | 60 (60 / 1) | 0.8423 (`0.842343`) | `{"n_estimators": 1044, "learning_rate": 0.012879717361792139, "num_leaves": 45, "min_child_samples": 29, "subsample": 0.7825250583245879, "subsample_freq": 1, "colsample_bytree": 0.625234890806381, "reg_alpha": 0.003252827687688934, "reg_lambda": 0.5717239954066431, "min_data_per_group": 86, "cat_smooth": 23.078827375347146}` |
| `xgboost` | `XGBClassifier` | `native_cat` | 50 (50 / 0) | 0.8427 (`0.842745`) | `{"n_estimators": 400, "learning_rate": 0.026839416839338704, "max_depth": 8, "min_child_weight": 8.805871155012461, "subsample": 0.7108702647583997, "colsample_bytree": 0.9936528208146118, "reg_lambda": 0.18972766747651978, "reg_alpha": 0.723163274944223, "gamma": 1.8390329882895284}` (`max_cat_to_onehot=8`) |

Note: `TPESampler` prints the 5-fold CV score on `seed=42`; the final model comparison uses the full 15-fold (`3 seeds x 5 folds`) paired matrix below.

### 9.3 Historical families and dispositions

Earlier broad exploration evaluated 41 variants across 7 families (including `HistGradientBoosting`, `CatBoost`, `MLP`, `RBF SVM`, `ExtraTrees`, calibrated wrappers, and stacking). Those were set aside to keep one compact, self-contained, `joblib`-serialized 4-family portfolio with clear paradigms and reproducible CPU runtimes.

---

## 10. Matrix evaluation (3 seeds x 5 folds = 15 paired folds)

The experiment matrix (`classification/run.py matrix --seeds 42,7,2026 --folds 5`) completed **120 / 120** trials (`8 variants x 3 seeds x 5 folds`, `0` failures) on `train.csv` (`63,073` rows).

### 10.1 Paired baseline vs tuned comparison

| Family | Baseline | Tuned | Baseline mean ROC-AUC | Tuned mean ROC-AUC | Paired delta | Delta std | Fold wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `logreg` | `logreg_baseline` | `logreg_tuned` | 0.7998 | 0.8005 | +0.0006 | 0.0010 | 12/15 |
| `rf` | `rf_baseline` | `rf_tuned` | 0.8313 | 0.8347 | +0.0034 | 0.0042 | 13/15 |
| `lgbm` | `lgbm_baseline` | `lgbm_tuned` | 0.8364 | **0.8407** | **+0.0043** | 0.0048 | 13/15 |
| `xgboost` | `xgboost_baseline` | `xgboost_tuned` | 0.8378 | 0.8406 | +0.0028 | 0.0031 | 12/15 |

Every family improved across at least 12 of 15 paired folds after tuning.

### 10.2 Full 8-variant 15-fold CV comparison

Mean metrics across the 15 coarse-grouped folds (`trials.jsonl`; threshold `0.50` for thresholded classification metrics):

| Variant | ROC-AUC (± std) | PR-AUC | F1 | Accuracy | Precision | Recall | Brier | Log Loss | Block-Uniform ROC-AUC | Singleton ROC-AUC | Mean Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `logreg_baseline` | 0.7998 ± 0.0075 | 0.7829 | 0.6496 | 0.7341 | 0.7183 | 0.5932 | 0.1727 | 0.5197 | 0.7316 | 0.7236 | 9.31 |
| `logreg_tuned` | 0.8005 ± 0.0075 | 0.7850 | 0.6494 | 0.7346 | 0.7203 | 0.5915 | 0.1720 | 0.5174 | 0.7317 | 0.7235 | 8.33 |
| `rf_baseline` | 0.8313 ± 0.0069 | 0.8202 | 0.6495 | 0.7591 | 0.8217 | 0.5372 | 0.1616 | 0.4915 | 0.7539 | 0.7444 | 12.14 |
| `rf_tuned` | 0.8347 ± 0.0072 | 0.8212 | 0.6433 | 0.7600 | 0.8408 | 0.5211 | 0.1570 | 0.4737 | 0.7568 | 0.7471 | 21.48 |
| `lgbm_baseline` | 0.8364 ± 0.0077 | 0.8235 | 0.6673 | 0.7620 | 0.7958 | 0.5746 | 0.1545 | 0.4660 | 0.7575 | 0.7471 | 6.63 |
| **`lgbm_tuned`** | **0.8407 ± 0.0075** | **0.8282** | 0.6738 | 0.7646 | 0.7941 | 0.5853 | **0.1525** | **0.4611** | **0.7610** | **0.7503** | 9.93 |
| `xgboost_baseline` | 0.8378 ± 0.0068 | 0.8252 | 0.6773 | 0.7624 | 0.7774 | 0.6003 | 0.1545 | 0.4686 | 0.7570 | 0.7467 | 10.02 |
| `xgboost_tuned` | 0.8406 ± 0.0070 | **0.8286** | **0.6778** | **0.7667** | 0.7954 | 0.5908 | 0.1526 | 0.4612 | 0.7582 | 0.7478 | 8.36 |

**Why `lgbm_tuned` is the CV champion:** It achieves the highest 15-fold mean ROC-AUC (**0.8407 ± 0.0075**), lowest Brier (**0.1525**), lowest Log Loss (**0.4611**), highest block-uniform ROC-AUC (**0.7610**), and highest singleton ROC-AUC (**0.7503**), outperforming `xgboost_tuned` (`0.8406` row-weighted, `0.7582` block-uniform, `0.7478` singleton) across all three evaluation views and calibration metrics.

---

## 11. Experiment suite

| Command | Question it answers |
| --- | --- |
| `run.py tune` | Which hyperparameters are promising on 5-fold coarse-grouped development folds? |
| `run.py matrix --seeds 42,7,2026 --folds 5` | How do all 8 baseline and tuned variants compare across 15 paired folds? |
| `run.py dimreduce` | Does PCA or LDA improve the representation, or does the original feature space carry more usable structure? |
| `run.py sweep --champion lgbm_tuned` | What threshold, calibration profile, and cost trade-off do OOF predictions imply? |
| `run.py audit --confirm-final --variant lgbm_tuned --threshold 0.366686` | One final single-use evaluation on the locked holdout |

---

## 12. Dimensionality reduction (PCA & LDA)

`classification/run.py dimreduce` fits `scaled_ohe` strictly inside each of 5 coarse-grouped folds (`seed=42`, `63,073` rows) and compares `raw` (**326** OHE features), `PCA(n_components=0.95)` (**34** components per fold on average), and `LinearDiscriminantAnalysis()` (**1** supervised discriminant component) across all four baseline models (`dimreduce_summary.json` and `dimreduce_comparison.csv`).

On the full cumulative explained-variance grid (`pca-variance.csv`), `retained_n_components` = **50** for the 95% cumulative variance threshold (**93.66%** at 30 components, **97.82%** at 50 components, **99.54%** at 100 components, **100.0%** at 300/309 components), while per-fold `PCA(n_components=0.95)` retains **34** components on average across folds.

| Model | Raw ROC-AUC | PCA ROC-AUC | LDA ROC-AUC | Raw PR-AUC | PCA PR-AUC | LDA PR-AUC | Block-Uniform ROC-AUC (raw / PCA / LDA) | Singleton ROC-AUC (raw / PCA / LDA) | Features (raw / PCA / LDA) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `logreg_baseline` | 0.7999 | 0.7727 | 0.7989 | 0.7836 | 0.7575 | 0.7799 | 0.7319 / 0.6893 / 0.7312 | 0.7239 / 0.6784 / 0.7232 | 326 / 34 / 1 |
| `rf_baseline` | 0.8312 | 0.7876 | 0.7531 | 0.8198 | 0.7609 | 0.7303 | 0.7541 / 0.7327 / 0.6689 | 0.7447 / 0.7258 / 0.6581 | 326 / 34 / 1 |
| `lgbm_baseline` | 0.8365 | 0.8042 | 0.7926 | 0.8245 | 0.7884 | 0.7703 | 0.7565 / 0.7400 / 0.7194 | 0.7462 / 0.7316 / 0.7102 | 326 / 34 / 1 |
| `xgboost_baseline` | 0.8400 | 0.8059 | 0.7923 | 0.8271 | 0.7890 | 0.7700 | 0.7592 / 0.7418 / 0.7194 | 0.7491 / 0.7333 / 0.7105 | 326 / 34 / 1 |

**Conclusion:** Original (`raw`) features outperform both PCA and LDA on every single model family (`-0.032` to `-0.044` ROC-AUC drop under PCA for tree models; `LDA` nearly matches `logreg_baseline` at `0.7989` vs `0.7999` because both are linear projections, but drops `-0.044` to `-0.078` for nonlinear trees). Rotation destroys axis-aligned splits on `LeadTime`, `Agent`, and `CustomerType`. The original feature representation is therefore retained for deployment, while PCA and LDA remain quantitative diagnostics.

---

## 13. Calibration, thresholds, and evaluation discipline

### 13.1 Metrics and triple-view evaluation

Every model is scored across three views (`compute_all_views` in `classification/run.py`):

- **Row-weighted:** each room booking counts once; operational stream view.
- **Block-uniform:** each row weighted by `1 / fine_block_size`; each unique profile counts once.
- **Singleton-only:** only bookings with `fine_block_size == 1`; pure novel-booking generalization view.

### 13.2 Calibration across tuned models (5-fold OOF, seed 42, 63,073 rows)

From `classification/experiments/results/taskb/sweep/calibration.json` (with 2,000-draw coarse-block bootstrap 95% CIs over `31,394` blocks):

| Model | Brier | Log Loss | ECE (10 bins) | Row-Weighted ROC-AUC 95% CI | Block-Uniform ROC-AUC 95% CI |
| --- | ---: | ---: | ---: | --- | --- |
| `logreg_tuned` | 0.1720 | 0.5169 | 0.0307 | 0.8001 [0.7849, 0.8138] | 0.7317 [0.7260, 0.7374] |
| `rf_tuned` | 0.1568 | 0.4731 | 0.0195 | 0.8349 [0.8226, 0.8460] | 0.7563 [0.7508, 0.7615] |
| **`lgbm_tuned`** | **0.1519** | **0.4594** | **0.0130** | 0.8420 [0.8291, 0.8535] | **0.7608** [0.7555, 0.7661] |
| `xgboost_tuned` | 0.1520 | 0.4596 | 0.0135 | 0.8421 [0.8310, 0.8527] | 0.7585 [0.7531, 0.7639] |

`lgbm_tuned` delivers the lowest Brier (**0.1519**), lowest Log Loss (**0.4594**), and lowest ECE (**0.0130**) of all four tuned families without requiring a separate post-hoc calibrator.

### 13.3 Threshold optimization (`lgbm_tuned` OOF)

From `classification/experiments/results/taskb/sweep/threshold_sweep.json` and `threshold_sweep.md` (`63,073` development rows, `seed=42`, `5` folds, scaled per 10,000 bookings):

- **Exact OOF F1-optimal threshold:** **`0.366686`** (`best_f1_exact = 0.721377`)
- **Best 0.05-grid threshold:** `0.35` (`F1 = 0.719484`)

Selected operating points from `threshold_sweep.md`:

| Threshold | Precision | Recall | F1 | Flagged / 10k | Caught / 10k | Missed / 10k | False alarms / 10k | Cost FN:FP=1:2 | Cost FN:FP=1:3 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0.6210 | 0.8478 | 0.7169 | 5,679 | 3,527 | 633 | 2,152 | 4,938 | 7,090 |
| 0.35 | 0.6445 | 0.8142 | 0.7195 | 5,256 | 3,387 | 773 | 1,868 | 4,510 | 6,378 |
| 0.40 | 0.6782 | 0.7618 | 0.7176 | 4,673 | 3,169 | 991 | 1,504 | 3,998 | 5,502 |
| 0.50 | 0.7952 | 0.5867 | 0.6752 | 3,069 | 2,441 | 1,719 | 629 | 2,977 | 3,605 |
| 0.67 (Bayes 1:2: 0.65/0.70) | 0.9302 / 0.9501 | 0.4527 / 0.4307 | 0.6090 / 0.5927 | 2,024 / 1,886 | 1,883 / 1,792 | 2,277 / 2,368 | 141 / 94 | 2,559 / 2,556 | 2,700 / 2,650 |
| 0.75 (Bayes 1:3) | 0.9645 | 0.4062 | 0.5716 | 1,752 | 1,690 | 2,470 | 62 | 2,595 | 2,657 |

### 13.4 Why nested CV and random CV are distinguished

- **Random CV** leaks twin bookings across folds and is never used.
- **Row-level bootstrap** underestimates variance because multi-room blocks are dependent; coarse-block bootstrap (`2,000` draws) resamples whole reservation events.
- **Nested CV** is a documented future refinement; in the current design, the single-use locked holdout provides the independent out-of-sample check on the frozen `lgbm_tuned` configuration and threshold.

---

## 14. Model serving and export

### 14.1 `serve.py`

`classification/serve.py train --variant lgbm_tuned --threshold 0.366686`:

1. reads `data/processed/train.csv` (`63,073` rows) and runs `assert_no_leakage`,
2. fits five coarse-grouped OOF folds (`seed=42`) to record CV metrics, triple views, and block-bootstrap intervals,
3. refits the full pipeline on all `63,073` training rows,
4. saves `classification/artifacts/lgbm_tuned.joblib` (compressed `joblib`) with `threshold=0.366686`, `feature_columns=PREBOOKING_COLUMNS` (17 raw fields), `sklearn_version="1.7.2"`, and `data_sha256`,
5. writes `classification/artifacts/manifest.json` with SHA-256 (`f8b08f9ddb0b8164cc7868ec0651f44362d27429e5c76466e450caaee0f9c46a`).

`serve.py predict` loads the artifact, rejects banned columns, requires all **17** pre-booking fields, predicts, applies the threshold, and never retrains.

### 14.2 Why a full pipeline

Serializing feature engineering (`add_features`), imputation, scaling, `RareCategoryGrouper` vocabularies, and `LGBMClassifier` together in one `sklearn.pipeline.Pipeline` eliminates train/serve skew.

### 14.3 Export to the application (`export.py`)

`classification/export.py` copies and generates the served files in `application/models/classification/`:

- `lgbm_tuned.joblib` (**2,300,084 bytes**)
- `registry.json` (**1,316 bytes**), which cleanly separates development cross-validation from locked-holdout evaluation:
  - `"cv"`: `roc_auc`, `f1`, `brier`, `log_loss` from `manifest.json`,
  - `"validation"`: `roc_auc`, `f1` from development CV,
  - `"test"`: `roc_auc`, `pr_auc`, `f1`, `brier`, `log_loss`, `accuracy`, `precision`, `recall` loaded from `final_audit.json` (`metrics_at_tuned_threshold`),
  - `"test_source"`: `"locked_holdout"` (falls back to `"pending_final_audit"` if `final_audit.json` is absent),
  - `"training_rows": 63073`, `"features": 17`, `"sklearn_version": "1.7.2"`.
- `input_schema.json` (**10,686 bytes**) describing the **17** raw pre-booking fields, their types, defaults, allowed categories, and missing counts derived from `train.csv` only.
- `training_rows.npy` (**504,712 bytes**) storing one fingerprint per training booking (`63,073` rows) for the "seen in training" check.

---

## 15. Classification in the application

The application loads classification through the shared `predictor.py` contract:

- `models("classification")`, `default_model("classification")`, `model_info()`, `load_model()`, `schema()`, `prepare()`, `predict()`, `predict_one()`, `threshold()`, and `classification_scores()`.
- Missing `Agent` becomes `"Missing"` (matching training), and `IsCompany` is derived from `Company` when raw H2-format rows are uploaded.

Backend endpoints:

- `POST /api/datasets`, `GET /api/datasets/{dataset_id}`, `DELETE /api/datasets/{dataset_id}`
- `POST /api/datasets/{dataset_id}/predict/classification/{model_id}`
- `GET /api/datasets/{dataset_id}/predictions/classification/{model_id}.csv`
- `GET /api/models/classification`, `GET /api/models/classification/{model_id}`
- `GET /api/schema/classification`
- `POST /api/predict/classification/{model_id}`

---

## 16. Results, final holdout audit, and served status

### 16.1 Served artifact (`classification/artifacts/manifest.json` & `registry.json`)

| Quantity | Value |
| --- | ---: |
| Model | `lgbm_tuned` |
| Algorithm | `LGBMClassifier` |
| 5-fold CV ROC-AUC (`serve.py`) | 0.84229 |
| 5-fold CV F1 (`@0.366686`) | 0.72133 |
| 5-fold CV Brier | 0.15187 |
| 5-fold CV Log Loss | 0.45942 |
| Decision threshold (OOF F1-optimal) | 0.366686 |
| Training rows | 63,073 |
| Raw input features | 17 (22 model columns internally) |
| `sklearn_version` | 1.7.2 |
| `data_sha256` (`train.csv`) | `96d7a22945f9bbf83a6c865f38cec53ca491cd217b34d4525a261f5942a41f05` |
| Artifact SHA-256 (`lgbm_tuned.joblib`) | `f8b08f9ddb0b8164cc7868ec0651f44362d27429e5c76466e450caaee0f9c46a` |

### 16.2 Final locked holdout audit (`final_audit.json`)

The single-use locked holdout audit was executed once after champion selection (`python classification/run.py audit --confirm-final --variant lgbm_tuned --threshold 0.366686`):

- **Status:** `final_audit_complete`, `confirm_final: true`, `lock_verified: true`
- **Holdout set:** **16,087 rows** (`holdout_sha256: 5b5f59b2ec9027a0ea1841d74a5244814b445c83e58cebdd563cb172f256bf82`), positive rate **0.425188**
- **Runtime stack:** Python `3.10.11`, `scikit-learn 1.7.2`, `numpy 2.2.6`, `pandas 2.3.3`

| Metric | @0.50 | @0.366686 (tuned threshold) |
| --- | ---: | ---: |
| `roc_auc` | 0.85008 | **0.85008** |
| `pr_auc` | 0.84303 | **0.84303** |
| `f1` | 0.68862 | **0.72824** |
| `accuracy` | 0.76963 | **0.74358** |
| `precision` | 0.80956 | **0.66279** |
| `recall` | 0.59912 | **0.80804** |
| `brier` | 0.14814 | **0.14814** |
| `log_loss` | 0.44732 | **0.44732** |

**Confusion matrices on the 16,087 holdout bookings:**

- **@0.366686 (tuned):** `TN = 6,435`, `FP = 2,812`, `FN = 1,313`, `TP = 5,527`
- **@0.50:** `TN = 8,283`, `FP = 964`, `FN = 2,742`, `TP = 4,098`

**Triple views & block bootstrap on holdout (`@0.366686`):**

- **Row-weighted:** ROC-AUC **0.85008**, PR-AUC **0.84303**, F1 **0.72824** (2,000-draw coarse-block bootstrap over 8,003 blocks: mean `0.85018`, 95% CI `[0.82911, 0.86904]`).
- **Block-uniform:** ROC-AUC **0.76356**, PR-AUC **0.58989**, F1 **0.59276** (block-bootstrap mean `0.76349`, 95% CI `[0.75270, 0.77397]`).
- **Singleton-only (`8,511` bookings, positive rate `0.2950`):** ROC-AUC **0.75455**, PR-AUC **0.53320**, F1 **0.57624**, Recall **0.73517**.

**Top permutation importances on raw holdout columns (`scoring="roc_auc"`, `permutation_importance.csv`):**

| Rank | Raw input column | Mean importance | Std |
| ---: | --- | ---: | ---: |
| 1 | `CustomerType` | +0.1039 (`0.103869`) | 0.0019 |
| 2 | `LeadTime` | +0.0833 (`0.083321`) | 0.0024 |
| 3 | `Agent` | +0.0748 (`0.074820`) | 0.0017 |
| 4 | `MarketSegment` | +0.0334 (`0.033428`) | 0.0018 |
| 5 | `ADR` | +0.0238 (`0.023774`) | 0.0005 |
| 6 | `ArrivalDateMonth` | +0.0074 (`0.007438`) | 0.0004 |
| 7 | `StaysInWeekNights` | +0.0064 (`0.006424`) | 0.0008 |
| 8 | `StaysInWeekendNights` | +0.0062 (`0.006219`) | 0.0007 |
| 9 | `Adults` | +0.0027 (`0.002731`) | 0.0003 |
| 10 | `Meal` | +0.0024 (`0.002362`) | 0.0003 |

Generated audit diagnostics are stored in `classification/experiments/results/taskb/final_audit/` (`holdout_roc.png`, `holdout_pr.png`, `holdout_confusion.png`, `permutation_importance.csv`, `final_audit.json`).

### 16.3 Historical context & documentation alignment

- Phase-1 deduplicated champion `histgb_plain` achieved dev ROC-AUC **0.8875 ± 0.0042** and holdout **0.8854** under the older, less restrictive feature era (before removing the 7 indirect/PMS-artifact columns).
- Under the strict 17-raw-field / 16-banned-column Book Now contract, the four-family portfolio achieves **0.8005–0.8407** on 15-fold grouped CV and **0.85008** on the locked holdout (`lgbm_tuned`), confirming both the operational ranking signal and the impact of removing indirect/PMS-artifact leaks.
- `classification/CLASSIFICATION-REPORT.md` has been regenerated via `classification/report.py write-report` and matches all on-disk results (`tuning/`, `trials.jsonl`, `dimreduce/`, `sweep/`, `final_audit/`, `artifacts/manifest.json`).

---

# Part IV - Engineering, verification, and governance

## 17. Tests

The classification suite has **30 tests** across 6 files:

- `test_data_leakage.py` (8): exact 16-column `BANNED` set, whitespace/NA/IsCompany normalization, glitch filtering, train/holdout 17-column contract and leakage checks, 0-overlap grouped split, fine-nested-in-coarse groups, apply-leakage behavior, no H1 references.
- `test_dimreduce.py` (2): dimreduce runs and writes outputs; unknown model is rejected.
- `test_preprocessing.py` (8): dtypes and Agent cleaning, boolean IsCompany, exactly six engineered features (and `ArrivalDateYear` excluded from outputs), Missing vs `__OTHER__` separation, unseen/unique category handling, native categorical dtype, `joblib` preprocessor round-trip, four-family smoke.
- `test_report.py` (3): all report sections (including leakage notes for `RequiredCarParkingSpaces`, `DepositType`, `ArrivalDateYear`), paired table matching seed/fold, audit/sweep/served artifact rendering.
- `test_serve.py` (4): train-save-load-predict round trip, banned-column rejection, all 17 pre-booking fields required, explicit threshold override.
- `test_unified_upgrades.py` (5): registry/preprocessor contract, scaled OHE pipeline, unknown variant rejection, exact F1 threshold, matrix/sweep CLI round trip.

Together with **15 application tests** (`application/tests/test_app.py`), the full suite is **45 tests** (**45 passed** in 176.89s). All classification models and exported artifacts were trained and serialized under **scikit-learn 1.7.2**, producing **zero `sklearn` version warnings** when loading classification pipelines (the only `InconsistentVersionWarning` messages in the full-suite run come from regression-task artifacts in `application/tests/test_app.py::Explanations`).

## 18. Code consolidation and cleanup

The branch has a deliberate code-health arc:

- `ddb62ac` consolidated many experimental modules into five classification scripts.
- `585bae2` brought in strong ideas from both branches.
- `9aa978e` reduced to two preprocessors and four families.
- `b1f1176` compacted the engineered feature structure.
- `e3e2edd` regenerated the matrix, sweep, dimensionality study, and served artifact.
- `2928338` / `5d48b80` structured per-task app packages and added the classification page and live API.
- `115777a` / `7f61e5b` removed legacy banned-decision reasons, dead code, and duplicate helpers (`170` insertions, `280` deletions).
- `d3b5880` added the code report.
- `66a0ea4` enforced the 16-column leakage firewall, added `ArrivalDayOfWeek`, excluded `ArrivalDateYear` from model inputs, updated `coarse_group_key()`, and wired locked-holdout metrics into `export.py`.
- `dd664ee` executed the `CodeFix.md` refactor in `classification/features.py` (plain DataFrame functions `add_features` and `signed_log1p` wrapped in `FunctionTransformer`, `.set_output(transform="pandas")`, `RareCategoryGrouper` as sole custom estimator), re-tuned and re-ran the full experiment suite, executed the single final holdout audit, and exported clean `sklearn 1.7.2` artifacts.

## 19. Governance and responsible use

### 19.1 What the project does and does not claim

- It reports one single-use, lock-verified holdout score (`ROC-AUC = 0.85008`, `F1 = 0.72824` at `0.366686`) on `holdout.csv` (`16,087` rows).
- It does not claim that CV scores are unbiased after tuning; the locked holdout audit is the independent check, and grouped random splitting remains more optimistic than a strict forward-time split.
- It does not claim production readiness: the app is a local demonstration without authentication or persistent storage.
- It does not claim that a cancellation probability should automatically cancel a booking.

### 19.2 Responsible interpretation

A cancellation probability is decision support. A hotel can use it to request a deposit, adjust overbooking, or offer a retention incentive. The cost-sensitive threshold table makes the human trade-off visible. A probability is not a verdict about a guest.

### 19.3 Privacy

Uploaded files stay in memory; the app keeps only the three most recent datasets and writes none of them to disk. Saved models contain learned parameters, not raw training rows. `training_rows.npy` contains only the hashes/fingerprints needed for the "seen in training" notice.

### 19.4 Environment alignment

All canonical classification training, tuning, auditing, serving, and export steps run on **Python 3.10.11**, **scikit-learn 1.7.2**, **numpy 2.2.6**, and **pandas 2.3.3**, matching `manifest.json`, `registry.json`, and `final_audit.json` with zero `sklearn` version mismatch warnings on classification artifacts.

---

# Part V - Complete decision register

## 20. Data and contract decisions

| # | Decision | Positive rationale | Evidence |
| ---: | --- | --- | --- |
| D-1 | H2 City Hotel only | One operational domain and consistent base rate | `test_no_h1_references_in_code` |
| D-2 | Predict at Book Now | Clear product moment; fixes the feature contract | `schema.py`, `METHODS-AND-CHOICES.md` |
| D-3 | Target `IsCanceled` | Matches the hotel's operational room-occupancy question | `schema.TARGET` |
| D-4 | Keep all valid rows | Preserves operational prior and calibration | `clean_report.json` |
| D-5 | Drop only impossible glitches | Removes clerical errors (`170` rows) while keeping real edge cases | `data.py prepare` |
| D-6 | Keep ADR-zero and kids-only rooms | Real operational events, not corruption | `test_keeps_all_valid_rows_and_drops_only_glitches` |
| D-7 | Strip before mapping NA markers | Correct order catches fixed-width padded nulls | `schema.normalise_frame` |
| D-8 | `IsCompany` instead of `Company` | Stable presence signal from a 95%-empty ID | `schema.py`, `data.py` |
| D-9 | Keep Agent categorical | Agency identity is behavioral, not a quantity | `features.py` |
| D-10 | Exclude raw week number | Disagrees with the actual date in 53.8% of rows | Leakage audit |
| D-11 | Exclude 16 banned columns + year from model inputs | Blocks direct, post-booking, indirect, temporal-snapshot, and calendar-year leaks | `BANNED`, `MODEL_NUMERIC_COLUMNS`, `assert_no_leakage` |
| D-12 | Fine key for views | Identifies exact twins across 17 fields for block/singleton weighting | `schema.py` |
| D-13 | Coarse key for splits | Keeps sibling rooms together via `(agent, arrival, booking, segment)` | `schema.py`, `data.split_grouped` |
| D-14 | StratifiedGroupKFold 80/20 | Preserves class balance and 0-overlap group integrity (`63,073 / 16,087`) | `data.py`, `holdout.lock.json` |
| D-15 | SHA-256 read-only holdout | Technical single-use discipline (`lock_verified: true`) | `holdout.lock.json`, `final_audit.json` |
| D-16 | 5 folds x 3 seeds | Measures seed sensitivity with 15 paired folds | `run.py matrix` |
| D-17 | Three evaluation views | Separates operational, profile-equal, and novel-booking performance | `metric_view` |
| D-18 | Unweighted classes | Keeps probabilities near the base rate | `METHODS-AND-CHOICES.md` |
| D-19 | Threshold-based business trade-off | Handles FN/FP costs without distorting training | `run.py sweep` |
| D-20 | No SMOTE | Moderate imbalance and real rows make synthetic data unnecessary | Methods report |
| D-21 | No target encoding | Keeps every preprocessing step unsupervised and leakage-free | `features.py` |
| D-22 | Missing separate from other | Preserves direct-booking vs rare-agency distinction | `RareCategoryGrouper` |
| D-23 | Per-fold learned state | No vocabulary or scaling leakage | `test_preprocessing.py` |
| D-24 | Native cats for boosters | Efficient, accurate handling of high-cardinality `Agent` | `features.py` |
| D-25 | OHE plus scaling for dense models | Interpretable and well-conditioned (`326` features) | `features.py` |
| D-26 | Top-level `FunctionTransformer` + `.set_output(transform="pandas")` | Clean pickling, DataFrame column preservation, and `signed_log1p` on `LeadTime`, `ADR`, `TotalStayCost` | `features.py` (`CodeFix.md` refactor) |
| D-27 | Six focused engineered features (22 model columns) | Stay totals, circular month, `ArrivalDayOfWeek`, and `Agent_MarketSegment` | `features.py` |
| D-28 | Four model families, eight variants | Covers three paradigms and two preprocessing branches | `models.py` |
| D-29 | Optuna multivariate TPE | Proposes correlated configurations efficiently (`175` trials) | `run.py tune` |
| D-30 | Median pruner | Spends trials on promising configurations | `run.py tune` |
| D-31 | Fingerprinted SQLite | Keeps tuning reproducible and resumable | `run.py tune` |
| D-32 | Freeze tuned parameters | Makes the reported model exactly the served model | `TUNED_PARAMS` |
| D-33 | Paired block bootstrap | Honest uncertainty for dependent bookings (`2,000` draws) | `block_bootstrap_ci` |
| D-34 | Exact OOF F1 threshold | No arbitrary grid around the operating point (`0.366686`) | `find_f1_threshold` |
| D-35 | Cost thresholds 1:2 and 1:3 | Reflects asymmetric hotel costs | `run.py sweep` |
| D-36 | Calibration metrics | Ranking quality alone is incomplete (`ECE_10 = 0.0130`) | `run.py sweep` |
| D-37 | PCA/LDA diagnostic | Separates rotation effect from encoding effect; confirms raw features win | `run.py dimreduce` |
| D-40 | Permutation importance | Model-agnostic, raw-field explanation on holdout | `run.py audit` |
| D-41 | Full pipeline artifact plus manifest | Eliminates train/serve skew and records provenance on `sklearn 1.7.2` | `serve.py`, `export.py` |
| D-42 | Registry-driven app loading | Separates `"cv"` / `"validation"` from `"test"` (`"locked_holdout"`) | `export.py`, `predictor.py` |
| D-43 | Single-use audit command | Enforces one-time locked holdout read (`final_audit.json`) | `run.py audit --confirm-final` |

## 21. Model and feature dispositions

| Candidate | Disposition | Positive reason |
| --- | --- | --- |
| Logistic Regression | Kept | Interpretable linear reference and calibrated baseline |
| Random Forest | Kept | Bagging diversity and nonlinear interactions |
| LightGBM | Kept, served | Fast native-categorical boosting; CV champion (`0.8407`) & holdout (`0.85008`) |
| XGBoost | Kept | Complementary depth-wise boosting (`0.8406` CV) |
| HistGradientBoosting | Historical champion | Strong phase-1 evidence (`0.8854` historical holdout); set aside for a smaller native-cat portfolio |
| CatBoost / MLP / RBF SVM / ExtraTrees | Research evidence | Broad phase-1 coverage; set aside for unified `joblib` serving and compute budget |
| 7 indirect/PMS-artifact fields | Banned (`schema.BANNED`) | `RequiredCarParkingSpaces`, `DepositType`, `TotalOfSpecialRequests`, `Country`, `PreviousCancellations`, `IsRepeatedGuest`, `PreviousBookingsNotCanceled` |
| `ArrivalDateYear` | Input-only (`PREBOOKING_COLUMNS`) | Used only to derive `ArrivalDayOfWeek` and `coarse_group_key()`, then dropped from model inputs |
| Raw `Company` | Replaced | `IsCompany` captures the stable presence signal |
| Raw week number | Excluded | Disagrees with actual date in 53.8% of rows |
| Target encoding | Set aside | Fully unsupervised preprocessing, no twin leakage, honest PCA/LDA |
| `TotalGuests` & anomaly flags | Set aside | Raw components allow trees to split directly |
| SMOTE / class weights | Set aside | Moderate imbalance; threshold handles operational cost |
| Random CV & row bootstrap | Not used | Coarse-grouped CV and block bootstrap reflect reservation dependence |

---

# Part VI - Conclusions and appendices

## 22. What we learned

1. **Prediction-point discipline is the highest-leverage decision.** Removing the 7 indirect/PMS-artifact columns and dropping `ArrivalDateYear` from model inputs lowered scores honestly while making the pipeline defensible at Book Now.
2. **Duplicate structure must be seen, not deleted by reflex.** Keep the operational stream (`79,160` clean rows), group the evaluation, and inspect triple views.
3. **Coarse reservation grouping closes a leakage channel that exact-row grouping misses.** `2,526` coarse groups span fine-only splits.
4. **Triple views are more informative than one flattering number.** Row (`0.85008`), block (`0.76356`), and singleton (`0.75455`) holdout views answer different operational and generalization questions.
5. **Target-free preprocessing buys trust.** Zero target encoding keeps fold leakage low and PCA/LDA diagnostics honest.
6. **Two preprocessing branches are enough.** Plain top-level DataFrame `FunctionTransformer`s + `.set_output(transform="pandas")` + `RareCategoryGrouper` keep both `native_cat` and `scaled_ohe` clean and picklable.
7. **Original features outperform PCA/LDA rotations.** Tree models rely on axis-aligned splits (`LeadTime`, `Agent`, `CustomerType`); 34 PCA components or 1 LDA projection lose 0.03–0.08 ROC-AUC.
8. **Calibration and threshold are separate from ranking.** `lgbm_tuned` reaches `ECE_10 = 0.0130` unweighted, and tuning the threshold to `0.366686` lifts holdout F1 from `0.68862` (`@0.50`) to `0.72824`.
9. **Paired grouped comparison beats one unpaired mean.** 15 paired folds confirm consistent gains across all four families.
10. **A holdout is a scarce resource.** Locked via SHA-256 (`5b5f59b2ec90...`), read once via `--confirm-final`, and verified (`lock_verified: true`).

## 23. Limits and future work

| Area | Current state | Future step |
| --- | --- | --- |
| Final holdout | **Completed once** (`final_audit.json`, `ROC-AUC = 0.85008`) | Holdout is now spent; any new model iteration requires fresh post-2017 data |
| Nested CV | Documented gap | Add outer/inner evaluation for an unbiased check on tuning |
| Calibration | Measured (`ECE_10 = 0.0130`, no post-hoc calibrator) | Compare isotonic/sigmoid calibration on paired folds |
| Ensemble | Not deployed (`lgbm_tuned` served alone) | Evaluate `lgbm_tuned` + `xgboost_tuned` OOF blend with paired block bootstrap on new data |
| Count/frequency encoding | Research idea | Compare under the same grouped protocol |
| Threshold policy | F1 (`0.366686`) and cost tables (`1:2`, `1:3`) | Agree an explicit hotel cost matrix with stakeholders |
| Temporal validation | Grouped random split (`2015-2017`) | Evaluate forward-in-time rolling splits on multi-year logs |
| Deployment | Local app demo | Add auth, persistence, and drift monitoring if it leaves the laptop |

## 24. Evidence index

- `classification/schema.py`, `data.py`, `features.py`, `models.py`, `run.py`, `serve.py`, `export.py`, `report.py`
- `classification/ALL-CODE.md`
- `classification/CLASSIFICATION-REPORT.md`
- `classification/artifacts/manifest.json`
- `classification/experiments/results/taskb/matrix_manifest.json`, `trials.jsonl`
- `classification/experiments/results/taskb/tuning/*_optuna.json`
- `classification/experiments/results/taskb/dimreduce/dimreduce_summary.json`, `dimreduce_comparison.csv`, `pca-variance.csv`
- `classification/experiments/results/taskb/sweep/calibration.json`, `threshold_sweep.json`, `threshold_sweep.md`
- `classification/experiments/results/taskb/final_audit/final_audit.json`, `permutation_importance.csv`
- `data/processed/clean_report.json`, `leakage_audit.json`, `holdout.lock.json`, `pipeline_spec.json`, `run_manifest.json`
- `application/models/classification/registry.json`, `input_schema.json`
- `application/backend/core/predictor.py`, `application/backend/server.py`
- `application/frontend/js/pages/classification.js`
- `application/tests/test_app.py`, `classification/tests/`

## 25. Commit milestones

| Commit | Milestone |
| --- | --- |
| `053fcce` | Classification baseline: preprocessing, logistic classifier, threshold, artifact |
| `487b5f1` | Data-cleaning pipeline: inspect, leakage audit, clean, locked split |
| `a164b96` | Cleaning pipeline pointed at H2 |
| `ddb62ac` | Consolidation into five scripts; Optuna and PCA/LDA axis |
| `cd2549b` | Modern model family, champion serving, Colab runner |
| `0b88a74` | Single-source schema, coarse-grouped CV, triple-view metrics |
| `585bae2` | CatBoost/XGBoost, OOF ensemble, paired bootstrap, pruned TPE, exact F1 |
| `9aa978e` | Two unsupervised preprocessors, four models |
| `b1f1176` | Focused feature design and dimreduce restoration |
| `e3e2edd` | Full matrix, sweep, dimreduce, served LightGBM artifact |
| `2928338` | Per-task app structure |
| `5d48b80` | Classification page and live API |
| `115777a` | Legacy banned-decision reasons removed |
| `7f61e5b` | Dead code and duplicate helpers removed |
| `d3b5880` | Code report added |
| `66a0ea4` | 16-column leakage firewall enforced, `ArrivalDayOfWeek` added, `ArrivalDateYear` excluded from model inputs, `coarse_group_key()` updated, audit/export/report fixed |
| `dd664ee` | `CodeFix.md` refactor of `features.py` to plain DataFrames, 175-trial re-tuning, 15-fold matrix, dimreduce, sweep, single final holdout audit (`ROC-AUC = 0.85008`), and `sklearn 1.7.2` export |

## Appendix A - Metrics glossary

- **ADR:** average daily rate, revenue per occupied room-night. Used here only as a booking input, not as the target.
- **ROC-AUC:** probability that a random positive is ranked above a random negative.
- **PR-AUC:** area under precision-recall, focused on the positive class.
- **F1:** harmonic mean of precision and recall.
- **Brier:** mean squared error of predicted probabilities.
- **Log loss:** negative log likelihood of the true labels.
- **ECE:** expected calibration error across probability bins.
- **OOF:** out-of-fold prediction from the model that did not train on that row.
- **Fine group:** exact 17-column pre-booking profile hash.
- **Coarse group:** reservation-event hash `(agent, arrival, booking, segment)` that keeps sibling rooms together.
- **Row-weighted:** every booking counts once.
- **Block-uniform:** each row weighted by `1 / fine_block_size`.
- **Singleton-only:** only bookings without an exact twin.
- **TPE:** Tree-structured Parzen Estimator.
- **Median pruner:** stops trials below the running median.
- **Paired block bootstrap:** resample whole coarse blocks and compare metrics on identical draws.

## Appendix B - Ground-truth data & metric summary

| Quantity | Value | Source |
| --- | --- | --- |
| Raw / clean rows | 79,330 / 79,160 (170 glitches dropped) | `clean_report.json` |
| Fine / coarse groups (clean) | 48,898 / 39,397 (2,526 spanning) | `clean_report.json` |
| Train / locked holdout rows | 63,073 / 16,087 (0 group overlaps) | `holdout.lock.json` |
| Raw / engineered / model columns | 17 raw / 6 engineered / 22 model (`13` num + `9` cat) | `schema.py`, `features.py` |
| Banned columns (`schema.BANNED`) | 16 (9 direct/post-booking + 7 indirect/PMS-artifact) | `schema.py` |
| 15-fold CV champion | `lgbm_tuned` (ROC-AUC `0.8407 ± 0.0075`, PR-AUC `0.8282`) | `trials.jsonl` |
| OOF calibration & threshold | Brier `0.1519`, Log Loss `0.4594`, ECE `0.0130`, threshold `0.366686` | `calibration.json`, `threshold_sweep.json` |
| Served artifact CV (`serve.py`) | ROC-AUC `0.84229`, F1 `0.72133`, `sklearn 1.7.2` | `manifest.json`, `registry.json` |
| Final locked holdout audit | ROC-AUC `0.85008`, PR-AUC `0.84303`, F1 `0.72824` (`@0.366686`) | `final_audit.json` |

## Appendix C - Reproduction commands

```powershell
# Data preparation
python classification/data.py prepare --input data/H2.csv --outdir data/processed --target IsCanceled

# Tuning and experiments
python classification/run.py tune
python classification/run.py matrix --seeds 42,7,2026 --folds 5
python classification/run.py dimreduce
python classification/run.py sweep --champion lgbm_tuned

# Serving and export
python classification/serve.py train --variant lgbm_tuned --threshold 0.366686
python classification/serve.py predict --input bookings.csv
python classification/export.py
python classification/report.py write-report

# Single-use final holdout audit (already executed; requires --force-overwrite to re-run)
python classification/run.py audit --confirm-final --variant lgbm_tuned --threshold 0.366686

# Application
python application/main.py models --task classification
python application/main.py predict --task classification --model lgbm_tuned --booking '{"LeadTime": 30, "Adults": 2}'
python application/main.py serve --port 8000

# Verification
& 'C:\Program Files\Python310\python.exe' -m pytest classification/tests application/tests -q
& 'C:\Program Files\Python310\python.exe' -m ruff check classification application --select F401,F821,RUF046
```

## Appendix D - Historical model landscape (phase-1 reference)

Earlier broad exploration ranked 35 complete variants from 7 families on an older deduplicated dataset before the 16-column leakage firewall was enforced. Boosting led (`histgb_plain` 0.8875 dev / 0.8854 historical holdout; `lgbm_leaf15_unweighted` 0.8838; `catboost_tuned` 0.8834), followed by bagging (`rf_250_entropy` 0.8822) and linear models (~0.805–0.809). Those historical runs motivated the canonical four-family portfolio and are not comparable to the current leak-free `0.8407` CV / `0.85008` holdout figures.

## Appendix E - Statistical details

### E.1 Triple-view weights

For a fine block with size `n_b`, the row-weighted view gives each row weight `1`. The block-uniform view gives each row weight `1/n_b`, so each unique profile contributes one unit in total. The singleton view keeps only rows with `n_b = 1`.

### E.2 Core formulas

- **Brier:** `mean((p - y)^2)`.
- **Log loss:** `-mean(y log(p) + (1-y) log(1-p))`.
- **ECE:** `sum_b (n_b / n) * |accuracy_b - confidence_b|` over ten probability bins.
- **F1:** `2TP / (2TP + FP + FN)`.
- **Bayes threshold:** `t* = C_FP / (C_FP + C_FN)`, giving `2/3` for FN:FP = 1:2 and `3/4` for 1:3.

### E.3 Out-of-fold predictions & paired coarse-block bootstrap

Every development row is predicted by the fold model that did not train on it. The pooled OOF vector drives threshold selection (`0.366686`), calibration analysis, and paired comparisons. The 2,000-draw coarse-block bootstrap resamples whole coarse reservation blocks with replacement so within-reservation correlation is preserved.

## Appendix F - Model family deep dives

- **Logistic Regression (`scaled_ohe`):** Estimates log-odds as a linear combination of 326 scaled one-hot and numeric inputs. Makes the additive baseline explicit (`0.8005` ROC-AUC) and reveals how much nonlinear interactions add (+0.0402 ROC-AUC).
- **Random Forest (`scaled_ohe`):** Bagged decision trees (`313` trees, `max_depth=16`, `max_features=0.3`) reduce variance and capture nonlinear interactions (`0.8347` ROC-AUC) without boosting.
- **LightGBM (`native_cat`):** Leaf-wise histogram boosting (`1044` estimators, `num_leaves=45`) handles high-cardinality `Agent` and `Agent_MarketSegment` natively via pandas `category` dtypes without OHE explosion. Achieves the top 15-fold CV ROC-AUC (`0.8407 ± 0.0075`), lowest Brier/Log Loss/ECE, and `0.85008` locked holdout ROC-AUC.
- **XGBoost (`native_cat`):** Depth-wise histogram boosting (`400` estimators, `max_depth=8`, `enable_categorical=True`) provides a complementary tree inductive bias (`0.8406 ± 0.0070` ROC-AUC).

---

## Closing statement

The canonical classification pipeline enforces a strict Book Now prediction-point contract: **17 raw pre-booking fields** (`16` banned columns enforced by `schema.BANNED`, `ArrivalDateYear` excluded after deriving `ArrivalDayOfWeek` and `coarse_group_key()`), **6 purposeful engineered features**, **22 model columns**, **2 unsupervised preprocessing branches** built with plain DataFrame `FunctionTransformer`s and `RareCategoryGrouper`, **4 model families / 8 variants**, **15-fold coarse-grouped paired evaluation**, **calibration-aware thresholding (`0.366686`)**, **one verified single-use holdout audit (`ROC-AUC = 0.85008`, `F1 = 0.72824`)**, and **one self-contained `scikit-learn 1.7.2` served pipeline** in the Overbook application.
