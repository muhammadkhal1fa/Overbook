# Overbook Classification: Cancellation Prediction for City Hotel H2

## Full Task B Technical Report

**Course context:** CSE382 / Khalifa ML - City Hotel (H2), Task B cancellation classification  
**Target:** `IsCanceled` (Canceled or No-Show)  
**Prediction point:** the instant the guest clicks **Book Now**  
**Repository:** `F:/Notes/Projects/GENERAL/Overbook`  
**Worktree:** `F:/tmp/opencode/overbook-main`  
**Branch documented:** `app-classification`  
**Report date:** 2026-12-17

---

## Executive summary

This report documents the cancellation-classification project from its first logistic baseline to the served LightGBM pipeline in the Overbook application. The final canonical design is intentionally compact:

- **24 raw pre-booking input fields**
- **8 engineered features** with distinct jobs
- **2 fully unsupervised preprocessing branches** (`native_cat`, `scaled_ohe`)
- **4 model families** - Logistic Regression, Random Forest, LightGBM, XGBoost
- **8 registered variants** - one baseline and one Optuna-tuned version per family
- **175 tuning trials** across the four families
- **3 seeds x 5 coarse-grouped folds = 15 paired folds** for model comparison
- **zero target encoding**
- **one single-use, SHA-256-locked holdout**
- **one self-contained served pipeline** plus manifest, registry, input schema, and training fingerprints

The served default is `lgbm_tuned`. Its artifact records cross-validation ROC-AUC **0.93649**, F1 **0.82557**, Brier **0.09989**, log loss **0.30486**, and decision threshold **0.38416** on **63,026 training rows** with **24 raw input fields**. These are cross-validation metrics stored with the artifact, not a new holdout score.

The classification holdout has not been read in the canonical branch. That is a feature of the discipline, not a gap in the code: the final audit is a deliberately separate, confirmed action. Historical phase-1 results are preserved with era labels and are not reused as current estimates.

The project's guiding rule is simple: **the prediction point decides the feature contract**. Once the contract is fixed, every other decision - cleaning, grouping, splitting, preprocessing, evaluation, thresholding, and serving - follows from it.

---

## Reading guide

The classification work spans several eras. This report keeps them distinct.

| Document or era | What it established |
| --- | --- |
| Early baseline (`053fcce`) | Preprocessing, logistic classifier, threshold tuning, artifact and manifest |
| Cleaning pipeline (`487b5f1`, `a164b96`) | Inspect, leakage audit, clean, locked split, pipeline specification |
| Broad phase 1 | 41 registered variants across 7 families, deduplicated 52,580-row dataset, locked holdout, `histgb_plain` champion |
| Cross-branch comparison | 38 decisions compared between the Adham and Ali classification branches, with the best ideas synthesized |
| Canonical simplification (`9aa978e`) | Two unsupervised preprocessors, four model families, no target encoding |
| Focused features (`b1f1176`) | Eight engineered features with clear responsibilities |
| Full regeneration (`e3e2edd`) | Matrix, sweep, dimensionality study, served LightGBM artifact |
| Application integration (`5d48b80`) | Classification page, live API, exported artifacts |
| Cleanup (`7f61e5b`) | Dead-code and duplicate-helper removal across the pipeline |
| Code report (`d3b5880`) | Human-readable account of the cleaned code |

The older reports are evidence, not outdated errors. They answered different questions with the best measurement available at the time. The canonical branch answers a narrower question with a cleaner pipeline.

---

# Part I - Problem and data

## 1. Problem framing

### 1.1 A single hotel, a single decision

The model predicts cancellation for the City Hotel booking stream. A single-hotel model has one market mix, one room-type structure, one deposit policy, and one operational base rate. It is the unit a revenue manager can actually act on. The classification code explicitly excludes H1 references, and the test suite checks it.

### 1.2 The target

`IsCanceled` is the hotel's own label. It folds no-shows into cancellations, which matches the operational question: will this room be occupied? The raw positive rate is **41.73%** (33,102 canceled or no-show out of 79,330).

This is a moderate imbalance, not a rare-event problem. Accuracy is therefore a poor headline: always predicting "not canceled" is 58.27% accurate while catching zero cancellations. The project leads with ROC-AUC for ranking, PR-AUC for the positive class, Brier/log loss/ECE for probability quality, and F1 or cost-weighted thresholds for decisions.

### 1.3 The prediction point

The model predicts at **Book Now**, before confirmation, before arrival, before room assignment. Every feature must be available at that instant. The contract is centralised in `classification/schema.py` and asserted at preparation, experimentation, audit, and inference time.

This is a product decision with a technical consequence. A model that uses waitlist time or final status may score better offline while being unusable at the product moment. The project chooses the product moment first and accepts the stricter feature set.

---

## 2. Data understanding

### 2.1 Shape and time span

- Raw H2: **79,330 rows x 31 source columns**
- Arrival years: 2015-2017
- Target: `IsCanceled`
- Raw positive rate: **41.73%**

The dataset contains lead time, arrival date parts, stay nights, party size, meal, country, market segment, distribution channel, prior history, room types, deposit type, agent, company, waiting list, customer type, ADR, parking spaces, special requests, and outcome/status fields.

### 2.2 Exact duplicates

**25,902 exact duplicate copies** exist in the raw file (32.65%). Duplicate copies are **65.84% canceled**; unique profiles are **30.04% canceled**.

These copies are real group, agency, and multi-room bookings, not corruption. They cancel together more often than independent leisure bookings. The duplicate structure is therefore both a business fact and a statistical dependency.

The project handles it in two layers:

1. **Keep** all valid rows in the canonical dataset so the operational base rate and calibration stay realistic.
2. **Group** reservation siblings and exact profiles during splitting so the model cannot memorize a twin in another fold.

The deduplication experiment remains available as a sensitivity analysis. In that view, training on deduplicated rows while evaluating the real stream shifted Brier from **0.1007** to **0.2523**; random CV without grouping raised row AUC to **0.9504**. Those results are used as evidence for the grouping/keep-all design, not as the deployed estimand.

### 2.3 Missingness

`Company` is missing on about 95% of rows. The raw ID is sparse and high-cardinality, so the canonical schema replaces it with binary `IsCompany`: 1 when a company is present, 0 otherwise. This keeps the stable corporate/non-corporate signal and avoids memorizing rare IDs.

`Agent` is missing on about 10% of rows. Missing Agent means a direct booking; a present Agent means an agency. The two have different cancellation behavior. Agent is therefore kept as a categorical feature with a dedicated `Missing` level, and `clean_agent_id()` removes float-style suffixes such as `"9.0"` -> `"9"`.

Country and Children have only a handful of missing rows. They are still handled by the imputation/encoding graph rather than assumed complete.

### 2.4 Edge cases and glitches

The prepare step keeps real operational edge cases and removes only impossible records. It drops **170 rows** (about 0.23%):

- 167 with zero guests,
- 2 with more than four babies (9 and 10),
- 1 with ADR 5400,
- 0 with negative ADR.

It keeps complimentary ADR-zero bookings, adjoining children-only rooms where adults are zero, and high but believable prices. Winsorising ADR changed ROC-AUC by about -0.0001, which is noise; the project prefers realistic values over cosmetic clipping.

Earlier branches exposed explicit flags such as `IsZeroADR`, `IsZeroGuests`, and `HasAnomalousBabies` for linear/neural models. The canonical pipeline keeps the raw values, and tree models can split at zero directly. The flags remain part of the research history rather than the final 32 model columns.

### 2.5 Label noise

About 0.6% of rows sit in near-identical groups with mixed labels. No model can separate identical rows with different answers. That is an irreducible floor and a reason not to chase small AUC differences without paired evidence.

---

## 3. Leakage firewall

### 3.1 The banned set

`classification/schema.py` defines `BANNED` and `assert_no_leakage()`:

| Column | Reason |
| --- | --- |
| `ReservationStatus` | Outcome encoded after the stay/cancellation |
| `ReservationStatusDate` | Timestamp of the outcome |
| `AssignedRoomType` | Assigned at check-in |
| `BookingChanges` | Amendments after booking |
| `DaysInWaitingList` | Waiting time after booking |
| `ArrivalDateWeekNumber` | Disagrees with the true arrival date in 53.8% of rows |
| `Company` | 95% missing ID; replaced by `IsCompany` |
| `IsCanceled` | Target, kept only as `y` |
| `SourceRowNumber` | Identifier that can leak ordering |

Every module imports the same set. A banned column in a feature list raises immediately. This single-source contract is one of the project's strongest engineering choices: the audit JSON, saved CSVs, experiment harness, and served pipeline cannot drift apart.

### 3.2 Leakage at four levels

The firewall is applied at:

1. **Preparation:** banned columns are dropped before train/holdout CSVs are written.
2. **Experimentation:** the runner checks the loaded development frame.
3. **Audit:** the holdout path repeats the check.
4. **Inference:** `serve.py` and the application reject banned columns in incoming data.

### 3.3 Per-fold stateful preprocessing

The banned-column check is only one kind of leakage protection. The other is that every learned preprocessing value - median, scale, rare-category vocabulary, one-hot vocabulary, PCA components, LDA projection - is fitted inside the training fold. The pipeline object encapsulates the whole graph, and the tests use unseen categories to confirm that inference does not crash.

---

## 4. Dataset policy: keep all, group carefully

### 4.1 Why keep all

The operational unit is a room booking. A hotel faces a 41.73% room-cancellation rate, including group blocks, not a 30.14% unique-profile rate. Keeping all valid rows:

- preserves the prior the model will see in production,
- keeps probabilities near the observed base rate,
- avoids a large prior shift,
- and treats duplicate copies as real bookings rather than noise.

### 4.2 Why group

Keeping duplicates without grouping would be statistically dishonest: exact twins in both training and validation let the model memorize the answer. `StratifiedGroupKFold` with a coarse reservation key keeps them together. The canonical design therefore gets both benefits: operational rows and non-leaking evaluation.

### 4.3 Why the dedup ablation remains

The deduplicated experiment is a useful counterfactual:

| Regime | Row AUC | Block AUC | Singleton AUC | Brier |
| --- | ---: | ---: | ---: | ---: |
| Keep all, coarse grouped | 0.9352 | 0.8883 | 0.8807 | 0.1007 |
| Dedup training rows, coarse grouped | 0.8364 | 0.7428 | 0.7311 | 0.2523 |
| Keep all, random CV | 0.9504 | 0.9175 | 0.9005 | 0.0879 |

The first is the primary design. The second documents what changes when the training prior no longer matches the evaluation stream. The third is an upper-bound illustration of twin leakage. Keeping all three makes the choice evidence-based.

---

## 5. Grouping keys

### 5.1 Fine group key

`fine_group_key()` hashes the 24 pre-booking fields after string normalization. It identifies exact booking profiles. It is used for:

- block-uniform weights (`1 / fine_block_size`),
- singleton-only evaluation,
- overlap assertions between train and holdout.

### 5.2 Coarse group key

`coarse_group_key()` starts from the fine key. For agency/group/TA/corporate bookings - Agent present or MarketSegment in Groups, Offline TA/TO, Online TA, Corporate - it hashes the reservation event:

`(Agent, ArrivalDate, BookingDate, Country, MarketSegment, DepositType)`

It deliberately ignores `ReservedRoomType`, `Adults`, `Children`, `Babies`, and `ADR`, because sibling rooms of one reservation can differ on those fields while sharing a cancellation fate. Direct/individual bookings fall back to the fine key so unrelated walk-ins arriving on the same day are not over-merged.

### 5.3 Measured impact

Documented runs record roughly **51.7k fine groups** and **45.6k-45.7k coarse groups**, with **1,694-1,737 reservation blocks** that would have crossed folds under a fine-only split. The exact count varies by data snapshot; the structural conclusion is stable. Coarse grouping is the strongest methodological improvement in the classification history because it closes a real leakage channel that row-level and fine-only splitters leave open.

---

## 6. Split and holdout discipline

### 6.1 Outer split

`split_grouped()` uses `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`. Fold 0 becomes the holdout; folds 1-4 become development. This gives an approximately 80/20 split while preserving both class balance and coarse-group integrity.

The train and holdout group sets are explicitly asserted disjoint on both fine and coarse keys. The lock file records row counts, positive rates, group counts, singleton counts, and the holdout SHA-256.

### 6.2 Physical lock

The holdout is written, set read-only, and accompanied by `holdout.lock.json`. The audit command:

- verifies the lock,
- requires `--confirm-final`,
- refuses a second read unless `--force-overwrite` is explicit,
- and records the result.

This is technical holdout discipline, not merely a promise in a README.

### 6.3 Exact counts across snapshots

The repository preserves multiple measured snapshots. `CURRENT-DECISIONS-AND-REPORT.md` records 63,328 train / 15,832 holdout; the served registry and generated classification report record 63,026 / 16,134. Both describe a coarse-grouped 80/20 design, but from different preparation/export moments. The registry is authoritative for what the app serves (63,026 training rows). This report keeps both figures visible rather than collapsing them into a false single number.

---

# Part II - Features and preprocessing

## 7. Feature system

### 7.1 The 24 raw pre-booking fields

| Feature | Type | Why it stays |
| --- | --- | --- |
| `LeadTime` | numeric | Booking horizon; one of the strongest behavioral signals |
| `ArrivalDateYear` | numeric | Calendar regime and long-term demand level |
| `ArrivalDateMonth` | categorical | Seasonality and holiday demand |
| `ArrivalDateDayOfMonth` | numeric | Within-month timing |
| `StaysInWeekendNights` | numeric | Stay length and leisure pattern |
| `StaysInWeekNights` | numeric | Stay length and business pattern |
| `Adults` | numeric | Party size |
| `Children` | numeric | Family demand |
| `Babies` | numeric | Family demand; rare but real |
| `Meal` | categorical | Package type and rate plan |
| `Country` | categorical | Guest origin and market mix |
| `MarketSegment` | categorical | Commercial segment |
| `DistributionChannel` | categorical | Booking path |
| `IsRepeatedGuest` | numeric | Loyalty/history signal |
| `PreviousCancellations` | numeric | Prior behavior |
| `PreviousBookingsNotCanceled` | numeric | Prior successful history |
| `ReservedRoomType` | categorical | Product tier |
| `DepositType` | categorical | Commitment and rate policy |
| `Agent` | categorical | Travel agency behavior |
| `CustomerType` | categorical | Relationship type |
| `ADR` | numeric | Rate/value and segment proxy |
| `RequiredCarParkingSpaces` | numeric | Product usage |
| `TotalOfSpecialRequests` | numeric | Engagement and intent |
| `IsCompany` | numeric | Corporate presence; the stable part of a 95%-empty ID |

These are the fields a booking payload can contain at Book Now. Arrival date is represented by year, month, and day rather than the corrupted raw week number.

### 7.2 The eight engineered features

| Feature | Formula | Job |
| --- | --- | --- |
| `TotalNights` | weekend + week nights | One length-of-stay summary |
| `TotalStayCost` | ADR x TotalNights | Value of the whole stay |
| `PriorCancelRate` | prior cancellations / max(prior total, 1) | Normalized history instead of two raw counts |
| `ArrivalMonthSin` | sin(2*pi*(month-1)/12) | Circular seasonality for linear models |
| `ArrivalMonthCos` | cos(2*pi*(month-1)/12) | Circular seasonality, keeping December next to January |
| `Agent_MarketSegment` | Agent + MarketSegment | Explicit interaction for linear learners |
| `Country_MarketSegment` | Country + MarketSegment | Explicit origin/segment interaction |
| `Deposit_MarketSegment` | DepositType + MarketSegment | Explicit rate-policy interaction |

The registry reports `features: 24` because that is the number of raw fields a user supplies. Inside the pipeline the engineer expands them to **32 model columns** (24 raw + 8 engineered). This distinction is important for serving: the user never has to compute the engineered features.

Why this specific eight, rather than a larger expansion?

- `TotalNights` and `TotalStayCost` summarize the two things a booking is: time and money.
- `PriorCancelRate` turns two history counts into a comparable rate and guards division by zero.
- The sine/cosine pair represents a cyclical month without the artificial December-to-January jump.
- The three category pairings give linear models the interactions that trees can discover on their own.

The set is small enough that every column has a clear job and large enough to cover stay, value, history, seasonality, and interactions.

### 7.3 Feature candidates considered and set aside

The selection rule is positive: a feature earns a place when it adds decision-relevant information across grouped folds and keeps the pipeline explainable. The following candidates remain documented evidence.

- **Raw `Company`:** set aside in favor of `IsCompany`. A 95%-empty high-cardinality ID invites memorization; presence is the stable corporate signal.
- **Raw `ArrivalDateWeekNumber`:** excluded because it disagrees with the actual date in 53.8% of rows. Year, month, day, and cyclical month features carry the calendar information reliably.
- **`ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, row IDs:** excluded by the prediction-point contract.
- **Broad 51-feature expansion:** the earlier branch produced many correlated columns and three very large interaction categoricals. The focused eight keep the interpretable ratios, seasonality, and pairings while leaving the rest to the tree models. The historical full-engineered vs as-is comparison (0.8270 vs 0.8865 in the dedup era) is preserved as motivation for the focused set, not as a claim about the current artifact.
- **Target encoding:** set aside in the canonical branch. Native categoricals for boosters and one-hot for linear/bagging models already represent the levels; avoiding target-derived features keeps every preprocessing step fully unsupervised and keeps PCA/LDA diagnostics honest.
- **`TotalGuests` as an extra column:** its components are present, so the model can learn its own weighting and the artifact stays smaller.
- **Frequency/count encoding:** a reasonable future experiment. Rare-category grouping already handles the long tail; it is not added without paired evidence.
- **Explicit anomaly flags (`IsZeroADR`, `IsZeroGuests`, `HasAnomalousBabies`):** useful in earlier branches for linear/neural models. The canonical pipeline keeps the raw values; tree splits can express the same conditions, and the flags remain in the research history.
- **Country provenance ablation, seasonality additions, and interaction-constrained HGB:** listed in the methods playbook as future work rather than silently assumed.

## 8. Preprocessing

### 8.1 Two branches

**`native_cat` - LightGBM and XGBoost:**

1. median impute numeric fields with missing indicators,
2. group rare categories at minimum frequency 10,
3. keep `Missing` separate from `__OTHER__`,
4. emit pandas categorical dtype for native tree splits.

**`scaled_ohe` - Logistic Regression, Random Forest, dense control, PCA, LDA:**

1. median impute with indicators,
2. signed log1p then robust scaling on skewed money/duration columns,
3. standard scaling on the rest,
4. rare-category grouping,
5. one-hot encoding with unknown-category handling.

### 8.2 Why two branches

Trees with native categorical support do not need one-hot expansion, and native splits are efficient for high-cardinality Agent/Country. Linear and bagging models need a dense, scaled representation. Using the right representation for each family is more informative than forcing every model through one graph.

### 8.3 Zero target encoding

There is no target encoding anywhere. This is a deliberate positive choice:

- no label-derived feature can leak across folds,
- no target information can contaminate PCA or LDA,
- the artifact is simpler and the preprocessing is fully explainable,
- and the two branches already cover the categorical needs of all four families.

### 8.4 Missing versus unseen

Real absence stays `Missing`; rare or unseen inference levels become `__OTHER__`. Missing Agent is a direct booking; a new agency is a different event. Keeping them separate preserves that business distinction while keeping a frozen vocabulary that cannot crash at inference.

### 8.5 Numeric conditioning

Skewed columns (`LeadTime`, `ADR`, `TotalStayCost`, `PreviousCancellations`, `PreviousBookingsNotCanceled`) receive signed log1p plus robust scaling in the dense branch. Other numerics are standard-scaled. Missing indicators preserve the information in absence rather than making the median stand for two different situations.

### 8.6 Why no class weights or SMOTE

At about 42% positive, the class ratio is moderate. Unweighted training keeps probabilities near the observed base rate, which matters for calibration and cost-based thresholds. The business trade-off is handled at the decision threshold. Synthetic oversampling adds manufactured rows and complicates calibration without a demonstrated need. Weighted variants remain part of the historical research record.

---

# Part III - Models, tuning, and experiments

## 9. Model portfolio

### 9.1 Four canonical families

| Family | Variants | Preprocessing | Role |
| --- | --- | --- | --- |
| Linear | `logreg_baseline`, `logreg_tuned` | `scaled_ohe` | Interpretable, calibrated reference |
| Bagging | `rf_baseline`, `rf_tuned` | `scaled_ohe` | Variance reduction and nonlinear interactions without boosting |
| Boosting | `lgbm_baseline`, `lgbm_tuned` | `native_cat` | Fast leaf-wise boosting with native categories; served default |
| Boosting | `xgboost_baseline`, `xgboost_tuned` | `native_cat` | Depth-wise boosting with complementary regularization and ensemble value |

Four families cover three paradigms and two preprocessing philosophies. The portfolio is small enough to tune and explain, broad enough to test whether the result depends on one algorithm.

### 9.2 Frozen tuned configurations

The final tuned parameters in `models.py` include:

- **Logistic Regression:** C = 0.054851, L2 penalty, lbfgs.
- **Random Forest:** 312 trees, max depth 30, min samples leaf 5, max features 0.3, gini.
- **LightGBM:** 817 estimators, learning rate 0.0120, 116 leaves, min child samples 23, subsample 0.9141, colsample 0.8480, L1 0.006297, L2 0.073144, min data per group 128, cat smooth 74.705.
- **XGBoost:** 1100 estimators, learning rate 0.02015, max depth 8, min child weight 4.786, subsample 0.9851, colsample 0.5578, L2 1.5040, L1 0.006793, gamma 0.2389.

These are the values the served pipelines use. They were written back from the Optuna studies, so the reported model and the app model are the same object.

### 9.3 Historical families and their positive disposition

The broad phase included 41 variants in 7 families: linear, calibration, bagging, boosting, deep, kernel, and ensemble. They mapped the landscape and remain in `results/leaderboard.md` and `docs/classification-report.md`. The canonical branch selects a smaller portfolio.

- **HistGradientBoosting:** the phase-1 champion and a fast, strong baseline. It is set aside from the canonical four to keep the portfolio centered on models with native categorical handling and one tuning workflow. Its historical holdout result remains evidence about the dataset's ceiling.
- **CatBoost:** excellent categorical boosting, especially for high-cardinality agency/country fields. It is set aside to keep one artifact format (`joblib`), one dependency set, and one CPU-cost profile across registered models. The branch comparison records its strengths.
- **MLP:** valuable paradigm diversity, but it requires the heaviest preprocessing and the most tuning attention for a role tree ensembles already fill on this tabular problem. It remains a documented challenger.
- **RBF SVM:** a strong nonlinear boundary in principle, but expensive on tens of thousands of rows. The compute budget is better spent on repeated grouped folds of the four core families.
- **ExtraTrees, calibrated variants, kernel variants, stacking ensembles:** retained as research evidence. The canonical portfolio favors a small set of directly comparable models; the optional OOF ensemble remains an appendix proof.

None of these is framed as a failure. They are alternatives whose incremental value did not exceed their cost in this particular portfolio.

## 10. Tuning protocol

### 10.1 Optuna design

- **Multivariate TPE:** proposes correlated configurations rather than treating each hyperparameter independently.
- **MedianPruner:** stops trials whose running score is below the median after warmup, spending the budget on promising regions.
- **Fingerprinted SQLite:** persists trials and prevents a stale study from being reused with different data.
- **Budgets:** 40 logistic, 25 forest, 60 LightGBM, 50 XGBoost = **175 trials**.
- **Metric:** mean out-of-fold ROC-AUC on 5 coarse-grouped folds, with row, block, or balanced views supported.
- **Search space:** model-specific and bounded; the final values are frozen in `TUNED_PARAMS`.

### 10.2 Why tuning is development-only

Tuning sees `train.csv` only. The holdout is never passed to Optuna, never used for early stopping, and never used for model selection. The best CV configuration is then compared with its baseline on the same paired folds.

### 10.3 Why 3 seeds x 5 folds

A single seed can make a 0.003 difference look meaningful. Fifteen paired folds measure how often the tuned model wins and how large the paired delta is relative to its variation. This is the project's strongest model-comparison evidence short of nested CV.

## 11. Experiment suite

| Command | Question it answers |
| --- | --- |
| `run.py tune` | Which hyperparameters are promising on grouped development folds? |
| `run.py matrix` | How do baseline and tuned variants compare across seeds and folds? |
| `run.py dimreduce` | Does PCA/LDA improve the representation or does the original carry more usable structure? |
| `run.py sweep` | What threshold, calibration profile, and cost trade-off do OOF predictions imply? |
| `run.py audit --confirm-final` | One final holdout read, only when authorized |

The suite turns a single leaderboard number into a set of questions: generalization, representation, calibration, and cost.

## 12. Dimensionality reduction

PCA (95% variance) and LDA (one component for binary classification) are fitted strictly inside each fold. Boosters also run a **dense control** - one-hot without PCA - so the comparison separates the effect of encoding from the effect of rotation.

Historical results across families:

| Model | Raw | PCA | LDA |
| --- | ---: | ---: | ---: |
| HistGB | 0.8865 | 0.8546 | 0.8013 |
| Random Forest | 0.8750 | 0.8541 | 0.7524 |
| Logistic Regression | 0.8066 | 0.7998 | 0.8025 |

The consistent conclusion is that the original feature representation is the right deployment choice. PCA and LDA remain valuable diagnostics: they show which structure is linear and which depends on axis-aligned interactions. A technique can be scientifically useful even when it is not deployed.

## 13. Evaluation

### 13.1 Metrics

| Metric | Meaning | Role |
| --- | --- | --- |
| ROC-AUC | Probability a positive ranks above a negative | Primary ranking metric |
| PR-AUC | Precision-recall area | Positive-class focus |
| F1 | Harmonic mean of precision and recall | Neutral threshold benchmark |
| Brier | Mean squared probability error | Proper score for calibration + ranking |
| Log loss | Negative log likelihood | Penalizes confident errors |
| ECE (10 bins) | Weighted calibration gap | Human-readable calibration check |
| Cost at FN:FP 1:2, 1:3 | Expected operational loss | Hotel decision support |
| Confusion counts per 10k | Flagged, caught, missed, false alarms | Concrete threshold interpretation |

### 13.2 Triple-view evaluation

- **Row-weighted:** each room booking counts once; operational view.
- **Block-uniform:** each row weighted by `1 / fine_block_size`; each unique profile counts once.
- **Singleton-only:** only bookings with no exact twin; generalization view.

Reporting all three prevents the duplicate structure from being hidden. A model that looks strong only on row-weighted scores is visible as such.

### 13.3 Thresholds

The exact F1-optimal threshold is computed from the OOF precision-recall curve. Cost-sensitive thresholds follow the Bayes rule `t* = C_FP / (C_FP + C_FN)`: about 0.67 for 1:2 and 0.75 for 1:3. The served LightGBM threshold is **0.38416**, the OOF F1 optimum. The sweep keeps the operational alternatives visible.

### 13.4 Calibration

The project records Brier, log loss, ECE, and reliability curves. Unweighted training preserves the base rate. The threshold is selected on OOF predictions, not the holdout. A separate post-hoc calibrator is not added to the served pipeline because the saved probabilities plus threshold already define the policy; calibration metrics remain the check on whether that policy is sound.

### 13.5 Uncertainty

The 2,000-draw paired coarse-block bootstrap resamples whole reservation blocks and computes the same draws for both models. Pairing cancels shared sample difficulty; block resampling respects within-group correlation. This is the project's strongest answer to "is the difference real?"

### 13.6 Why not nested CV

Nested CV would isolate the outer estimate from the tuning loop. It is a documented future refinement. In the current design, the single-use holdout is the independent check on tuned development scores, and paired seed/fold comparison is the uncertainty estimate. The project does not claim CV scores are unbiased; it labels them as selection evidence.

### 13.7 Why not random CV

Random K-fold lets exact twins and sibling rooms share folds. The ablation shows how much this inflates the row view. Grouped CV is the honest alternative even when it produces lower, less flattering numbers.

### 13.8 Why not row-level bootstrap

Individual rows are not independent. A 180-copy booking is one reservation event. Resampling rows would underestimate uncertainty; resampling coarse blocks does not.

## 14. Model serving and export

### 14.1 `serve.py`

`serve.py train`:

1. reads a prepared training CSV and asserts the firewall,
2. fits five coarse-grouped OOF folds,
3. computes the exact F1 threshold or accepts an explicit override,
4. computes triple-view metrics and block-bootstrap intervals,
5. refits the full pipeline on all training rows,
6. saves a compressed `joblib` payload with pipeline, threshold, feature columns, seed, sklearn version, data hash, and CV metrics,
7. writes `manifest.json` with artifact SHA-256 and summary metrics.

`serve.py predict` loads the artifact, rejects banned columns, requires the 24 pre-booking fields, predicts, applies the threshold, and never retrains.

### 14.2 Why a full pipeline

Serializing feature engineering, imputation, scaling, category vocabularies, and estimator together eliminates train/serve skew. The application cannot accidentally implement a different median, a different rare-category rule, or a different category code order.

### 14.3 Export to the application

`classification/export.py` writes:

- `application/models/classification/lgbm_tuned.joblib` (4,506,146 bytes),
- `registry.json` with display metadata, family, algorithm, target, threshold, CV metrics, training rows, raw feature count, sklearn version, data hash, and export time,
- `input_schema.json` with the 24 raw fields, types, defaults, allowed values, and examples,
- `training_rows.npy` (504,336 bytes) for the "value never seen in training" check.

The registry records `features: 24` because those are the raw fields the user provides; the pipeline expands them to 32 internally.

## 15. Classification in the application

The application loads classification through the same `predictor.py` contract as other tasks:

- `models(task)` reads the registry,
- `default_model(task)` picks the default card,
- `model_info(task, model_id)` returns metadata,
- `load_model(task, model_id)` loads and caches the pipeline,
- `schema(task)` loads the input contract,
- `prepare(task, data)` validates and normalizes raw booking fields,
- `predict()` and `predict_one()` score files or single bookings,
- `threshold()` reads the saved cutoff,
- `classification_scores()` computes ROC-AUC, F1, precision, recall, and Brier when a target column is present.

For classification, a blank Agent becomes `"Missing"` (matching training), and `IsCompany` is derived from `Company` when only the raw column is supplied. Raw H2 uploads work end-to-end.

Backend endpoints involved in classification:

- `POST /api/datasets` - upload and analyze a CSV,
- `GET /api/datasets/{dataset_id}` - inspect the stored dataset,
- `POST /api/datasets/{dataset_id}/predict/classification/{model_id}` - score a file,
- `GET /api/datasets/{dataset_id}/predictions/classification/{model_id}.csv` - download predictions,
- `DELETE /api/datasets/{dataset_id}` - forget a dataset,
- `GET /api/models/classification` - model cards,
- `GET /api/models/classification/{model_id}` - one model,
- `GET /api/schema/classification` - live-form contract,
- `POST /api/predict/classification/{model_id}` - score one booking.

The classification frontend page presents the model card, file upload results, probability/calibration display, and live single-booking form. The design keeps the same zero-build, plain-JS philosophy as the rest of the app: the source is the deliverable and the behavior is inspectable in a browser.

## 16. Results and status

### 16.1 Served artifact

| Quantity | Value |
| --- | ---: |
| Model | `lgbm_tuned` |
| Algorithm | `LGBMClassifier` |
| CV ROC-AUC | 0.93649 |
| CV F1 | 0.82557 |
| CV Brier | 0.09989 |
| CV log loss | 0.30486 |
| Threshold | 0.38416 |
| Training rows | 63,026 |
| Raw input features | 24 |
| Artifact SHA-256 | `0085bd0c674229097166b368184dbd2b277ef37a7c90bd157e40d1a1e11f57e9` |

These are CV metrics stored with the artifact. They are not a new holdout score.

### 16.2 Historical context

- Phase-1 deduplicated champion `histgb_plain`: dev ROC-AUC **0.8875 +/- 0.0042**, single holdout **0.8854** (spent).
- Keep-all coarse-grouped development views: row **0.9352**, block **0.8883**, singleton **0.8807**.
- The top historical variants sat within about 0.005 ROC-AUC - roughly one fold standard deviation - which is why paired comparisons and a small final portfolio matter.

The positive conclusion is not that one model is universally best. It is that the dataset has a well-measured practical ceiling, the four-family portfolio covers the plausible structure, and the served artifact is reproducible and calibration-aware enough to support a threshold-based decision.

### 16.3 Documentation status

`classification/CLASSIFICATION-REPORT.md` shows "not run" in sections whose underlying results directory is absent from this worktree. That is a documentation-state fact, not evidence that the model is untrained. The registry and saved artifact are the serving truth; this report is the narrative synthesis.

---

# Part IV - Engineering, verification, and governance

## 17. Tests

The classification suite has **29 tests**:

- `test_data_leakage.py` (8): exact banned set, whitespace/NA/IsCompany normalization, glitch filtering, train/holdout columns and leakage, grouped split overlap, fine-nested-in-coarse groups, apply-leakage behavior, no H1 references.
- `test_dimreduce.py` (2): dimreduce runs and writes outputs; unknown model is rejected.
- `test_preprocessing.py` (7): dtypes and Agent cleaning, boolean IsCompany, exactly eight engineered features, Missing vs Other separation, unseen/unique category handling, native categorical dtype, four-family smoke.
- `test_report.py` (3): all report sections, paired table matching seed/fold, audit/sweep/served artifact rendering.
- `test_serve.py` (4): train-save-load-predict round trip, banned-column rejection, all pre-booking fields required, explicit threshold override.
- `test_unified_upgrades.py` (5): registry/preprocessor contract, scaled OHE pipeline, unknown variant rejection, exact F1 threshold, matrix/sweep CLI round trip.

Together with 15 application tests, the full suite is **44 tests**, last run **44 passed** in about 86 seconds. The only warnings were scikit-learn version warnings from unpickling estimators saved under 1.8.0 into 1.7.2. That is a recorded environment caveat, not a test failure.

## 18. Code consolidation and cleanup

The branch has a deliberate code-health arc:

- `ddb62ac` consolidated many experimental modules into five classification scripts.
- `585bae2` brought in strong ideas from both branches.
- `9aa978e` reduced to two preprocessors and four families.
- `b1f1176` focused the feature set to eight engineered columns.
- `e3e2edd` regenerated the full matrix, sweep, dimensionality study, and served artifact.
- `2928338` restructured the app into per-task packages.
- `5d48b80` added the classification page and live API.
- `115777a` removed legacy banned-decision reasons.
- `7f61e5b` removed dead code and duplicate helpers.
- `d3b5880` added the code report.

The `7f61e5b` cleanup is behavior-preserving:

- removed dead `classification_metrics()` and unused metric imports,
- removed the `tune_threshold()` wrapper in favor of the exact threshold function,
- reused one SHA-256 file helper instead of a duplicate hashing loop,
- added a shared `normalise_frame()` used by data and feature preparation,
- replaced unbounded `lru_cache` with `functools.cache`,
- unified blank-marker handling for Company-derived IsCompany,
- simplified threshold lookup while preserving error behavior,
- removed duplicate server constants and imports,
- extracted shared prediction preview formatting,
- stopped computing a regression histogram on the classification path,
- removed redundant integer casts.

The commit changed 11 files with **170 insertions and 280 deletions** before line-ending normalization. The 44-test suite, lint checks, import checks, export CLI check, and `git diff --check` were the acceptance gate.

## 19. Governance and responsible use

### 19.1 What the project does not claim

- It does not claim a fresh final holdout score for the canonical branch.
- It does not claim that CV scores are unbiased after tuning; the holdout is the independent check.
- It does not claim production readiness: the app is a local demonstration without authentication or persistent storage.
- It does not claim that a cancellation probability should automatically cancel a booking.

### 19.2 Responsible interpretation

A cancellation probability is decision support. A hotel can use it to request a deposit, adjust overbooking, or offer a retention incentive. The cost-sensitive threshold table makes the human trade-off visible. A probability is not a verdict about a guest.

### 19.3 Privacy

Uploaded files stay in memory; the app keeps only the three most recent datasets and writes none of them to disk. Saved models contain learned parameters, not raw training rows. `training_rows.npy` contains only the values needed for the "seen in training" notice.

### 19.4 Environment caveat

The artifact manifest records scikit-learn 1.7.2, while some serialized estimators emit 1.8.0 metadata warnings. The version is part of the model contract. A future export should either pin the exact stack or re-export under the runtime version so metadata and manifest agree.

---

# Part V - Complete decision register

## 20. Data and contract decisions

| # | Decision | Positive rationale | Evidence |
| ---: | --- | --- | --- |
| D-1 | H2 City Hotel only | One operational domain and consistent base rate | `test_no_h1_references` |
| D-2 | Predict at Book Now | Clear product moment; fixes the feature contract | `schema.py`, `METHODS-AND-CHOICES.md` |
| D-3 | Target `IsCanceled` | Matches the hotel's operational room-occupancy question | `schema.TARGET` |
| D-4 | Keep all valid rows | Preserves operational prior and calibration | Dedup ablation |
| D-5 | Drop only impossible glitches | Removes clerical errors while keeping real edge cases | `data.py prepare` |
| D-6 | Keep ADR-zero and kids-only rooms | Real operational events, not corruption | `CURRENT-DECISIONS-AND-REPORT.md` |
| D-7 | Strip before mapping NA markers | Correct order catches fixed-width padded nulls | `schema.normalise_frame` |
| D-8 | `IsCompany` instead of `Company` | Stable presence signal from a 95%-empty ID | `schema.py`, `data.py` |
| D-9 | Keep Agent categorical | Agency identity is behavioral, not a quantity | `features.py` |
| D-10 | Exclude raw week number | It disagrees with the actual date in 53.8% of rows | Leakage audit |
| D-11 | Exclude nine banned columns | Enforces the prediction point everywhere | `BANNED`, `assert_no_leakage` |
| D-12 | Fine key for views | Identifies exact twins for block/singleton weighting | `schema.py` |
| D-13 | Coarse key for splits | Keeps sibling rooms of one reservation together | `schema.py`, `data.split_grouped` |
| D-14 | StratifiedGroupKFold 80/20 | Preserves class balance and group integrity | `data.py` |
| D-15 | SHA-256 read-only holdout | Technical single-use discipline | `holdout.lock.json` |
| D-16 | 5 folds x 3 seeds | Measures seed sensitivity with paired folds | `run.py matrix` |
| D-17 | Three evaluation views | Separates operational, profile-equal, and novel-booking performance | `metric_view` |
| D-18 | Unweighted classes | Keeps probabilities near the base rate | `METHODS-AND-CHOICES.md` |
| D-19 | Threshold-based business trade-off | Handles FN/FP costs without distorting training | `run.py sweep` |
| D-20 | No SMOTE | Moderate imbalance and real rows make synthetic data unnecessary | Methods report |
| D-21 | No target encoding | Keeps every preprocessing step unsupervised and leakage-free | `features.py` |
| D-22 | Missing separate from other | Preserves different business meanings | `RareCategoryGrouper` |
| D-23 | Per-fold learned state | No vocabulary or scaling leakage | Pipeline tests |
| D-24 | Native cats for boosters | Efficient, accurate handling of high cardinality | `features.py` |
| D-25 | OHE plus scaling for dense models | Interpretable and well-conditioned | `features.py` |
| D-26 | Signed log1p plus robust scaling | Handles money/duration tails for linear models | `SignedLog1pTransformer` |
| D-27 | Eight focused engineered features | Each has a clear job; less correlated dimensionality | `features.py` |
| D-28 | Four model families, eight variants | Covers three paradigms and two preprocessing branches | `models.py` |
| D-29 | Optuna multivariate TPE | Proposes correlated configurations efficiently | `run.py tune` |
| D-30 | Median pruner | Spends trials on promising configurations | `run.py tune` |
| D-31 | Fingerprinted SQLite | Keeps tuning reproducible and resumable | `run.py tune` |
| D-32 | Freeze tuned parameters | Makes the reported model exactly the served model | `TUNED_PARAMS` |
| D-33 | Paired block bootstrap | Honest uncertainty for dependent bookings | `block_bootstrap_ci` |
| D-34 | Exact OOF F1 threshold | No arbitrary grid around the operating point | `find_f1_threshold` |
| D-35 | Cost thresholds 1:2 and 1:3 | Reflects asymmetric hotel costs | `run.py sweep` |
| D-36 | Calibration metrics | Ranking quality alone is incomplete | `run.py sweep` |
| D-37 | PCA/LDA diagnostic plus dense control | Separates rotation effect from encoding effect; keeps deployment representation | `run.py dimreduce` |
| D-40 | Permutation importance | Model-agnostic, raw-field explanation | `run.py audit` |
| D-41 | Full pipeline artifact plus manifest | Eliminates train/serve skew and records provenance | `serve.py`, `export.py` |
| D-42 | Registry-driven app loading | New exported models appear without backend changes | `predictor.py` |
| D-43 | Single-use audit command | Prevents repeated holdout looks | `run.py audit` |

## 21. Model and feature dispositions

| Candidate | Disposition | Positive reason |
| --- | --- | --- |
| Logistic Regression | Kept | Interpretable linear reference and calibrated baseline |
| Random Forest | Kept | Bagging diversity and nonlinear interactions |
| LightGBM | Kept, served | Fast native-categorical boosting with strong tuning path |
| XGBoost | Kept | Complementary depth-wise boosting and ensemble partner |
| HistGradientBoosting | Historical champion | Strong phase-1 evidence; set aside for a smaller native-cat portfolio |
| CatBoost | Research evidence | Excellent categorical booster; set aside for one artifact/dependency profile |
| MLP | Research evidence | Paradigm diversity; set aside because trees fill the tabular role more directly |
| RBF SVM | Research evidence | Strong nonlinear boundary; set aside for compute budget |
| ExtraTrees / calibrated / kernel variants | Research evidence | Broad coverage; canonical registry keeps four families |
| Stacking / voting | Appendix option | Diversity without required meta-parameters; simple OOF blend remains available |
| Raw `Company` | Replaced | `IsCompany` captures the stable presence signal |
| Raw week number | Excluded | Replaced by reliable date parts and cyclical month |
| Target encoding | Set aside | Fully unsupervised preprocessing, no twin leakage, honest PCA |
| Broad 51-feature set | Set aside | Focused eight retain clear jobs with less correlation |
| `TotalGuests` | Set aside | Components allow the model to learn its own weighting |
| Frequency encoding | Future work | Rare grouping already handles the tail; needs paired evidence |
| Anomaly flags | Historical | Trees can split raw values; flags remain in research history |
| SMOTE / class weights | Set aside | Moderate imbalance; threshold handles operational cost |
| Random CV | Not used | Grouped CV reflects reservation dependence |
| Row bootstrap | Not used | Coarse-block bootstrap reflects group structure |

---

# Part VI - Conclusions and appendices

## 22. What we learned

1. **Prediction-point discipline is the highest-leverage decision.** It simplifies every later choice.
2. **Duplicate structure must be seen, not deleted by reflex.** Keep the operational stream, group the evaluation, and use dedup as a sensitivity analysis.
3. **Coarse reservation grouping closes a leakage channel that exact-row grouping misses.** Sibling rooms share outcomes.
4. **Triple views are more informative than one flattering number.** Row, block, and singleton answer different questions.
5. **Target-free preprocessing buys trust.** No target encoding means PCA/LDA diagnostics are honest and fold leakage risk is lower.
6. **Two preprocessing branches are enough.** Native categoricals for trees; scaled one-hot for linear/bagging.
7. **A focused feature set can be stronger than a broad one.** Eight features with clear jobs plus raw columns give the models the useful structure without correlated clutter.
8. **Calibration and threshold are separate from ranking.** A model can rank well and still need a decision policy.
9. **Paired grouped comparison beats one unpaired mean.** Seeds and folds are cheap compared with an unsupported claim.
10. **A holdout is a scarce resource.** Lock it, read it once, and record the result.

## 23. Limits and future work

| Area | Current state | Future step |
| --- | --- | --- |
| Final holdout | Not read in canonical branch | Run `run.py audit --confirm-final` after the champion is frozen |
| Nested CV | Documented gap | Add outer/inner evaluation for an unbiased check on tuning |
| Calibration | Measured; no separate calibrator in pipeline | Compare isotonic/sigmoid calibration on paired folds |
| Ensemble | Optional OOF proof | Test mean-prob/mean-logit against the served model with paired bootstrap |
| Count/frequency encoding | Research idea | Compare under the same grouped protocol |
| Country provenance | Research idea | Run the planned ablation |
| Threshold policy | F1 and cost tables | Agree an explicit hotel cost matrix with stakeholders |
| Temporal validation | Implemented check | Repeat across multiple forward windows |
| Compute | CPU-focused | GPU/Colab only for foundation-model research if it changes the decision |
| Deployment | Local app demo | Add auth, persistence, and drift monitoring if it leaves the laptop |

## 24. Evidence index

- `classification/schema.py`, `data.py`, `features.py`, `models.py`, `run.py`, `serve.py`, `export.py`, `report.py`
- `classification/ALL-CODE.md`
- `classification/CLASSIFICATION-REPORT.md`
- `classification/artifacts/manifest.json`
- `application/models/classification/registry.json`, `input_schema.json`
- `application/backend/core/predictor.py`, `application/backend/server.py`
- `application/frontend/js/pages/classification.js`
- `application/tests/test_app.py`
- `classification/tests/`
- `docs/METHODS-AND-CHOICES.md`
- `docs/ARCHITECTURE.md`
- `docs/CURRENT-DECISIONS-AND-REPORT.md`
- `docs/DECISIONS-EXPLAINED.md`
- `docs/BRANCH-COMPARISON.md`
- `docs/DATA-REPORT.md`
- `docs/classification-report.md` (historical)
- `docs/PROJECT-REPORT.md` (historical)
- `docs/CODE-REPORT.md`
- `results/leaderboard.md`
- `results/dimreduce/REPORT.md`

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
| `b1f1176` | Eight focused engineered features |
| `e3e2edd` | Full matrix, sweep, dimreduce, served LightGBM artifact |
| `2928338` | Per-task app structure |
| `5d48b80` | Classification page and live API |
| `115777a` | Legacy banned-decision reasons removed |
| `7f61e5b` | Dead code and duplicate helpers removed |
| `d3b5880` | Code report added |

## Appendix A - Metrics glossary

- **ADR:** average daily rate, revenue per occupied room-night. Used here only as a booking input, not as the target.
- **ROC-AUC:** probability that a random positive is ranked above a random negative.
- **PR-AUC:** area under precision-recall, focused on the positive class.
- **F1:** harmonic mean of precision and recall.
- **Brier:** mean squared error of predicted probabilities.
- **Log loss:** negative log likelihood of the true labels.
- **ECE:** expected calibration error across probability bins.
- **OOF:** out-of-fold prediction from the model that did not train on that row.
- **Fine group:** exact pre-booking profile hash.
- **Coarse group:** reservation-event hash that keeps sibling rooms together.
- **Row-weighted:** every booking counts once.
- **Block-uniform:** each row weighted by `1 / fine_block_size`.
- **Singleton-only:** only bookings without an exact twin.
- **TPE:** Tree-structured Parzen Estimator.
- **Median pruner:** stops trials below the running median.
- **Paired block bootstrap:** resample whole groups and compare two models on identical draws.
- **Dense control:** one-hot representation without PCA, isolating encoding from rotation.

## Appendix B - Snapshot reconciliation

| Quantity | Values found | Interpretation |
| --- | --- | --- |
| Valid classification rows | 79,160 after 170 glitches | Consistent with 79,330 raw minus impossible rows |
| Fine groups | 51,734 / 51,888 | Different preparation snapshots; both are large multi-row structures |
| Coarse groups | 45,633 / 45,749 | Same design, slightly different snapshot |
| Coarse blocks protected | 1,737 / 1,694 | Both show substantial sibling-room protection |
| Classification train/holdout | 63,328/15,832 and 63,026/16,134 | Different export/preparation snapshots; registry is authoritative for served rows |
| Served features | 24 raw fields; 32 model columns | Registry counts raw inputs; the pipeline expands internally |
| Historical champion | `histgb_plain` 0.8875 dev / 0.8854 holdout | Deduplicated phase-1 era; holdout spent |
| Current served model | `lgbm_tuned` CV 0.93649 | Keep-all CV evidence recorded with the artifact; not a holdout claim |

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
python classification/serve.py train --variant lgbm_tuned --threshold 0.38416
python classification/serve.py predict --input bookings.csv
python classification/export.py

# Application
python application/main.py models --task classification
python application/main.py predict --task classification --model lgbm_tuned --booking '{"LeadTime": 30, "Adults": 2}'
python application/main.py serve --port 8000

# Verification
& 'C:\Program Files\Python310\python.exe' -m pytest classification/tests application/tests -q
& 'C:\Program Files\Python310\python.exe' -m ruff check classification application --select F401,F821,RUF046
```

The final holdout audit is intentionally not listed as a routine command. It is a one-time, confirmed action:

```powershell
python classification/run.py audit --confirm-final --variant lgbm_tuned --threshold 0.38416
```

## Appendix D - Historical model landscape

The broad phase ranked 35 complete variants from 7 families. The top ten on the historical deduplicated development set were:

| Rank | Variant | Family | ROC-AUC | PR-AUC | Brier |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | `histgb_plain` | boosting | 0.8875 | 0.7807 | 0.1227 |
| 2 | `histgb_class_weighted` | boosting | 0.8867 | 0.7779 | 0.1381 |
| 3 | `calibrated_histgb_sigmoid` | calibration | 0.8852 | 0.7759 | 0.1241 |
| 4 | `lgbm_leaf15_unweighted` | boosting | 0.8838 | 0.7739 | 0.1250 |
| 5 | `catboost_tuned` | boosting | 0.8834 | 0.7745 | 0.1373 |
| 6 | `rf_250_entropy` | bagging | 0.8822 | 0.7690 | 0.1340 |
| 7 | `ensemble_stacking` | ensemble | 0.8822 | 0.7745 | 0.1406 |
| 8 | `rf_250_balanced` | bagging | 0.8815 | 0.7666 | 0.1345 |
| 9 | `xgb_tuned` | boosting | 0.8812 | 0.7715 | 0.1349 |
| 10 | `catboost_baseline` | boosting | 0.8810 | 0.7710 | 0.1408 |

The family ranges tell the same story more compactly: linear models sat around 0.805-0.809, calibrated variants 0.807-0.885, bagging 0.867-0.882, boosting 0.874-0.892, deep models 0.861-0.863, kernel models 0.806-0.811, and ensembles 0.874-0.890. Boosting led the ranking, but every family contributed a distinct view: linear models exposed the additive ceiling, bagging tested variance reduction, calibration tested probability quality, deep models tested a different function class, and ensembles tested error diversity. That broad map is why the canonical four-family portfolio is credible rather than arbitrary.

## Appendix E - Paired tuning evidence (historical)

The historical 3-seed x 5-fold paired comparison recorded positive mean deltas for every tuned family:

| Family | Baseline ROC-AUC | Tuned ROC-AUC | Paired delta | Delta std | Fold wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| HistGradientBoosting | 0.8875 | 0.8888 | +0.0014 | 0.0009 | 13/15 |
| LightGBM | 0.8881 | 0.8917 | +0.0036 | 0.0009 | 15/15 |
| XGBoost | 0.8792 | 0.8889 | +0.0097 | 0.0016 | 15/15 |
| CatBoost | 0.8875 | 0.8912 | +0.0037 | 0.0015 | 15/15 |

A separate Optuna session on the deduplicated development set recorded four 5-fold baseline/tuned pairs, all winning on every fold: HistGB +0.0015, LightGBM +0.0036, XGBoost +0.0105, CatBoost +0.0042. These are historical results from different searches and data eras; they are presented as evidence that paired evaluation is informative, not as current artifact scores. The canonical branch repeats the same paired protocol with its frozen 175-trial configuration.

## Appendix F - Statistical details

### F.1 Triple-view weights

For a fine block with size `n_b`, the row-weighted view gives each row weight `1`. The block-uniform view gives each row weight `1/n_b`, so each unique profile contributes one unit in total. The singleton view keeps only rows with `n_b = 1`. ROC-AUC and the other metrics are then computed on the weighted labels and scores. This is why the three views differ so much when duplicates are concentrated in the positive class.

### F.2 Core formulas

- **Brier:** `mean((p - y)^2)`.
- **Log loss:** `-mean(y log(p) + (1-y) log(1-p))`.
- **ECE:** `sum_b (n_b / n) * |accuracy_b - confidence_b|` over ten probability bins.
- **F1:** `2TP / (2TP + FP + FN)`.
- **Bayes threshold:** `t* = C_FP / (C_FP + C_FN)`, which gives 2/3 for FN:FP = 1:2 and 3/4 for 1:3.

### F.3 Out-of-fold predictions

Every development row is predicted by the fold model that did not train on it. The pooled OOF vector is the only valid input for threshold selection, calibration analysis, ensemble training, and paired tests. Using in-fold predictions for any of those steps would let the model see the answer it is being judged on.

### F.4 Paired coarse-block bootstrap

The algorithm is:

1. Assign every development row to its coarse reservation block.
2. Draw `B = 2,000` bootstrap samples of whole blocks with replacement.
3. For each draw, concatenate all rows of the drawn blocks.
4. Score model A and model B on the exact same draw.
5. Record `delta_b = metric(A) - metric(B)`.
6. Report the 2.5th and 97.5th percentiles as the 95% interval and the share of draws on each side of zero as `p_direction`.

Block resampling preserves within-reservation dependence; pairing removes shared sample difficulty. Both choices make the interval more honest than an unpaired row bootstrap.

### F.5 Paired folds

The 15 seed/fold pairs are compared within each pair rather than as two independent mean scores. The paired delta and its standard deviation show whether a gain is consistent across folds. A small positive mean with a large spread is not the same claim as a small positive mean with a tiny spread.

## Appendix G - Model family deep dives

**Logistic Regression.** The linear model estimates log-odds as a weighted sum of scaled one-hot and numeric inputs. Its value is not that it wins the leaderboard; it is that it makes the additive baseline explicit, produces calibrated probabilities, and reveals what the engineered interactions buy. If a tree beats it, the gain is evidence of nonlinearity or interactions rather than tuning luck.

**Random Forest.** Bagged decision trees reduce variance by averaging many high-variance learners. The forest captures interactions without boosting, handles mixed feature types after one-hot encoding, and provides a useful contrast to the boosters. Its feature-importance and tree-path explanations are also the basis of the app's forest explanation view.

**LightGBM.** Leaf-wise histogram boosting grows the leaves with the greatest loss reduction. Native categorical splits handle Agent and Country without an OHE explosion, and the small tuned leaves/regularization produce a strong, fast model. It is the served default because it pairs competitive discrimination with a manageable artifact and a complete preprocessing graph.

**XGBoost.** Depth-wise boosting with explicit regularization follows a different inductive bias: it grows balanced trees and penalizes complexity directly. That makes it a valuable ensemble partner and a check that the result is not unique to one boosting strategy.

Each family has a baseline and a tuned variant. The pair separates "the algorithm's default behavior" from "what tuning can add," and the paired matrix ensures both members see identical data and folds.

## Appendix H - Research frontier considered

The project researched modern tabular methods and kept the practical portfolio local:

- **TabDPT:** the only foundation-style tabular model that ran at roughly 42k CPU rows in the study; its measured 0.8695 was below the strong HGB reference and its runtime was higher. It is a promising GPU-scale candidate, not a reason to replace the validated pipeline.
- **TabPFN:** capped at about 5,000 CPU rows, so it could not represent the full development set without subsampling.
- **TabICLv2 and Kumo:** hours per fold on this CPU, outside the project's compute budget.
- **Shortlisted but not registered:** xRFM, GRANDE, RuleFit, ModernNCA, EBM, RealMLP, and interaction-constrained HGB. They remain documented candidates for a future round with a common artifact and grouped protocol.
- **Future feature experiments:** count/frequency encoding of Agent and Country, Country provenance ablation, and additional seasonality features.

The result is a complete map of what was tested now and what is deliberately reserved for later, rather than a claim that the model landscape has been exhausted.

---

## Closing statement

The classification project moved from a broad exploration of the tabular model landscape to a compact, defensible pipeline: 24 raw fields, 8 purposeful engineered features, 2 unsupervised preprocessing branches, 4 model families, 8 registered variants, grouped and paired evaluation, calibration-aware thresholds, and a self-contained served artifact. The choices that were set aside remain documented as evidence. The choices that were kept have a reason, a test, and a path to the application.

The result is not just a model score. It is a measured argument about how to build a cancellation model that a hotel, a teaching assistant, and a future maintainer can all inspect.
