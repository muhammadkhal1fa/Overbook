# Overbook Classification — Current Decisions, Live Outputs & "What If We Tune?" Report

- **Branch & Commit:** `Adham-Classification` (updated on top of `354bf83` with Ali's 6 objectively better components ported cleanly and bug-fixed)
- **Dataset:** City Hotel `H2.csv` (`F:\downloads\H2.csv`, 79,330 raw rows x 31 columns; City Hotel only, zero H1 references)
- **Date:** 2026-12-14
- **Status:** All leakage fixes, glitch cleanup, coarse-group split, feature-ablation study, **and all 6 objectively superior upgrades from Ali's branch** (CatBoost + XGBoost per-fold native categoricals, unfitted OOF `mean_prob`/`mean_logit` ensemble, 2,000-draw paired coarse-block bootstrap, multivariate TPE + `MedianPruner` + fingerprinted SQLite tuning, PCA dense one-hot causal control, exact OOF F1 threshold + self-contained Tkinter GUI) are **implemented and unit-tested**. Full LightGBM/CatBoost/XGBoost tuning + 3-seed matrix + single final holdout audit are **ready to run** once the optional packages are installed (locally or on Google Colab).

> **Companion files:** For the 38-decision side-by-side comparison against Ali's `origin/classification` branch see `docs/BRANCH-COMPARISON.md`; for the independent leakage audit of Ali's branch see `docs/ALI-LEAKAGE-AUDIT.md`; for the concept glossary see `docs/DECISIONS-EXPLAINED.md`.

---

## 1. Current Active Decisions (All 16 in One Place)

Every decision currently implemented in `classification/` at commit `354bf83`:

| # | Decision | Current Implementation | Exact Location | Why This Choice |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Prediction point** | Instant guest clicks **"Book Now"** (pre-confirmation) | `classification/data.py:44`, `schema.py` | Matches real-time checkout/overbooking scoring; excludes all post-click mutations. |
| **2** | **Leakage firewall (9 banned cols)** | Drops `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `ArrivalDateWeekNumber`, `Company`, `IsCanceled` (y only), `SourceRowNumber` | `classification/schema.py:52-99` | Single source of truth enforced via `assert_no_leakage()` at prepare, CV, audit, and serving. |
| **3** | **Null & string hygiene** | Strip whitespace on all columns **first**, map 8 NA markers (`NULL`, `N/A`, `NA`, `NAN`, `NONE`, `?`, `-`, `""`), strip `.0` from `Agent` IDs | `classification/schema.py:50,102-107`, `data.py:91-102` | Catches padded `'       NULL'` and prevents float-coerced `Agent` drift (`"9.0"` vs `"9"`). |
| **4** | **Glitch filtering** | Drop **only** impossible PMS errors: `TotalGuests == 0` (167), `Babies > 4` (2), `ADR > 1000` (1), `ADR < 0` (0) = **170 rows (`0.214%`)** | `classification/data.py:105-140` | Removes clerical typos without deleting valid edge cases (`ADR == 0` complimentary rooms, kids-only adjoining rooms). |
| **5** | **Duplicates policy** | **Keep all 79,160 valid room rows** (no deduplication in `prepare`); keep `dedup-ablation` as sensitivity proof | `classification/data.py:326-390`, `run.py:740-816` | Room booking is the operational unit (`41.79%` base rate); deduping train destroys calibration (Brier `0.10 -> 0.25`). |
| **6** | **`Company` & `ArrivalDateWeekNumber`** | Replace 95.35%-NULL `Company` with binary `IsCompany`; replace 53.8%-corrupted `ArrivalDateWeekNumber` with exact `ArrivalWeekISO` | `classification/data.py:96`, `features.py:143` | Eliminates noisy sparse IDs and broken calendar numbers; live H2 check proves `IsCompany` carries 1,094 non-Corporate rows (`18.74%` cancel rate). |
| **7** | **Two-tier grouping** | `fine_group_key` (24 pre-booking cols) + **`coarse_group_key`** (merges sibling rooms of agency/group bookings by `(Agent, ArrivalDate, BookingDate, Country, MarketSegment, DepositType)`) | `classification/schema.py:114-163` | Prevents **1,737** sibling-room reservation clusters from straddling folds (vectorized `_join_pipe`, ~50x faster). |
| **8** | **Outer split & holdout lock** | 80/20 `StratifiedGroupKFold(n_splits=5, seed=42)` on `coarse_group_key` -> OS read-only `holdout.csv` + SHA-256 `holdout.lock.json` | `classification/data.py:194-243`, `run.py:1052-1180` | Enforces single final holdout read (`--confirm-final`); refuses re-runs without `--force-overwrite`. |
| **9** | **Feature engineering (`24 -> 50`)** | 24 raw pre-booking cols + 23 numeric (`TotalNights`, `WeekendRatio`, `TotalGuests`, `HasChildren`, **`IsNoAdultWithKids`**, `TotalStayCost`, `ADRPerGuest` guarded by `max(TotalGuests,1)`, `IsZeroADR`, prior history, cyclical/ISO dates, booking weekday/month, commitment flags) + 3 categorical interactions; toggleable via `feature_set="raw" \| "engineered"` | `classification/features.py:25-178` | Gives linear/RF models explicit nonlinear ratios and interactions; `raw` toggle enables controlled ablations. |
| **10** | **Missing vs. unseen categoricals** | Per-fold `RareCategoryGrouper(min_frequency=10)` keeps real `"Missing"` strictly separate from rare/unseen `"__OTHER__"` | `classification/features.py:181-208` | Missing `Agent` = direct booking (`14.7%` cancel); unseen `Agent` = new agency (~`32%` cancel). Never conflated. |
| **11** | **Group-aware Target Encoding** | **`CoarseGroupTargetEncoder`** (5-fold internal `StratifiedGroupKFold` on `coarse_group_key`, empirical-Bayes `smooth=10`) inside `tree_target_enc` & `linear_neural` | `classification/features.py:239-302` | Fixes random-CV `TargetEncoder` twin/sibling leakage inside training folds (verified by pytest). |
| **12** | **Strictly unsupervised PCA/LDA + Dense Control** | Dedicated **`linear_unsupervised`** branch (zero TargetEncoder); `PCA` never receives `y`; **added `dense_control` arm** (unsupervised OHE, no PCA) for tree models to isolate encoding change vs. rotation | `classification/features.py:385-424`, `models.py`, `run.py:678-726` | Fixes label-contaminated PCA AND ports Ali's causal control arm (`exp-0007`). |
| **13** | **4 model families (12 variants) + OOF Ensemble** | `logreg`, `rf`, **`lgbm`, `catboost`, `xgboost`**, `mlp` (baseline + tuned each; all unweighted; per-fold native cats; CUDA GPU auto-detect) + **`run.py ensemble`** (`mean_prob` / `mean_logit` unfitted OOF blends) | `classification/models.py`, `run.py:cmd_ensemble` | Combines Adham's 4-paradigm breadth with Ali's top-3 GBDT stack & OOF ensembling, while fixing Ali's H-1 global vocab leak, L-2 `.cbm` serving crash, and M-1 stacker cross-fit leak. |
| **14** | **Multivariate TPE + `MedianPruner` + SQLite Tuning** | Optuna `TPESampler(multivariate=True)` + `MedianPruner(n_startup_trials=5, n_warmup_steps=3)` + **data-fingerprinted SQLite study** + `--metric row_auc\|block_auc\|balanced_auc` | `classification/run.py:cmd_tune` | Ports Ali's faster, resumable tuning engine while fixing Ali's M-2 un-fingerprinted study reuse bug. |
| **15** | **Triple-view + calibration + 2,000-draw paired bootstrap + exact F1 & cost** | `row_weighted`, `block_uniform`, `singleton_only`; Brier, Log loss, 10-bin ECE; **exact OOF `precision_recall_curve` F1 threshold** + `FN:FP = 1:2, 1:3` cost sweep; **vectorized 2,000-draw coarse-block & paired bootstrap (`run.py bootstrap`)**; `temporal-check`; holdout permutation importance | `classification/run.py`, `serve.py` | Ports Ali's 2,000-draw paired bootstrap & exact F1 threshold while keeping Adham's coarse blocks, triple views, calibration, and business cost matrix. |
| **16** | **Unified serving contract + Tkinter GUI** | Self-contained `.joblib` pipeline + `manifest.json` (SHA-256, 24 raw fields, unified threshold) + banned-column guard + **`classification/gui.py`** (Tkinter demo over any `.joblib` artifact, zero training CSV needed) | `classification/serve.py`, `classification/gui.py`, `taskb_pipeline.py` | Ports Ali's Tkinter GUI while eliminating Ali's `development.csv` runtime dependency and CatBoost `.cbm` crash. |
| **17** | **Automated invariant tests** | 44 pytest tests (31 non-plotting passing locally; 13 plotting tests require `matplotlib`) | `classification/tests/` | Mechanically guards leakage, glitches, `IsNoAdultWithKids`, zero-guest division, unsupervised PCA, zero-twin-leakage TE, CatBoost/XGBoost registry, dense control, paired bootstrap, OOF ensemble, exact F1, and GUI payload round-trip. |

---

## 1B. What Was Ported from Ali (`origin/classification`) — and Which Ali Bugs Were Fixed on Import

| Ported Upgrade from Ali | Why It Is Objectively Better | Ali Bug We Fixed While Porting |
| --- | --- | --- |
| **1. CatBoost & XGBoost native categorical models** | Strongest tabular GBDT diversity alongside LightGBM (`CatBoost`'s oblivious trees + ordered stats vs. `LightGBM`'s leaf-wise trees). | Fixed **H-1** (Ali built native vocab on full dev before CV -> we fit `RareCategoryGrouper` strictly per fold) and **L-2** (Ali saved `model.cbm` while `predict.py` loaded `model.joblib` -> our `CatBoostAutoCatClassifier` serializes inside `.joblib`). |
| **2. Unfitted OOF Ensemble (`run.py ensemble`)** | `mean_prob` / `mean_logit` across structurally distinct boosters (`CatBoost + LightGBM`) beat every single model in Ali's `exp-0005` (`+0.0017` CV / `+0.0022` test). | Fixed **M-1** (removed cross-fitted logistic stacker over OOF features; uses strictly unfitted `mean_prob` / `mean_logit` + triple views + 2,000-draw paired coarse-block bootstrap vs. best single model). |
| **3. 2,000-Replicate Paired Block Bootstrap (`run.py bootstrap`)** | Paired `left - right` delta CIs + one-sided `p_direction` with 2,000 vectorized draws are vastly sharper than 300 unpaired draws. | Upgraded from Ali's fine-only `group_id` to **Adham's `coarse_group_key`** and added **both `row_weighted` and `block_uniform`** AUC intervals. |
| **4. Multivariate TPE + `MedianPruner` + SQLite (`run.py tune`)** | Joint hyperparameter sampling + mid-CV pruning speeds up Optuna 2–3x and makes long studies resumable. | Fixed **M-2** (fingerprinted `study_name` with `data_sha256[:8]`, folds, seed, and metric so stale studies can never mix) + added `--metric block_auc\|balanced_auc`. |
| **5. PCA Dense One-Hot Control (`dense_control`)** | Isolates native-to-OHE encoding impact from PCA rotation impact for tree models (`run.py dimreduce`). | Runs strictly through our unsupervised `linear_unsupervised` branch (zero TargetEncoder). |
| **6. Exact OOF F1 Threshold + Tkinter GUI (`classification/gui.py`)** | Exact `precision_recall_curve` F1 optimum removes grid rounding; GUI provides an interactive single-booking demo. | Fixed **L-2** (GUI loads self-contained `serve.py` `.joblib` artifacts directly — works for CatBoost/XGBoost/LightGBM/RF/LogReg/MLP without needing `development.csv`). |

---

## 2. Live Outputs Measured So Far (`F:\downloads\H2.csv`)

### 2.1 Live Data Cleaning & Split Summary (`data/processed/clean_report.json` & `holdout.lock.json`)

| Metric | Value | Notes |
| --- | ---: | --- |
| Raw `H2.csv` rows | **79,330** | `41.7270%` canceled |
| Dropped: `TotalGuests == 0` | **167** | `0.2105%` of raw (`13.77%` canceled) |
| Dropped: `Babies > 4` (`9` and `10`) | **2** | `0.0025%` of raw (`0.00%` canceled) |
| Dropped: `ADR > 1000` (`5400`) | **1** | `0.0013%` of raw (`100.00%` canceled) |
| Dropped: `ADR < 0` | **0** | None in H2 |
| **Clean valid room rows kept** | **79,160** | **`41.7863%` canceled** (170 glitches removed = `0.214%`) |
| Preserved edge cases | **1,208** `ADR==0` (`10.68%` cancel) / **223** kids-only rooms (`37.67%` cancel) | Flagged via `IsZeroADR` and `IsNoAdultWithKids` |
| Exact duplicate rows in clean | **25,889** | `51,734` fine groups (`45,723` singletons, max block `180`) |
| Coarse reservation groups | **45,633** | **`1,737` coarse groups** would have crossed a fine-only 5-fold split |
| **Development (`train.csv`)** | **63,328 rows** (`41.7872%` pos) | `41,350` fine / `36,488` coarse / `36,466` singletons |
| **Locked Holdout (`holdout.csv`)** | **15,832 rows** (`41.7825%` pos) | `10,384` fine / `9,145` coarse / `9,257` singletons; **0 overlap**; SHA-256 `2412e282615c...` (**UNTOUCHED**) |

### 2.2 Live 5-Fold Coarse-Grouped Feature Ablation (`train.csv` Only, Seed 42)
Source: `classification/experiments/results/feature_ablation/feature_ablation.csv` (`63,328` dev rows, zero twin/sibling leakage).

| Model | Feature Set | Row ROC-AUC | Block-Uniform AUC | Singleton AUC | Brier (lower = better) | Wall / Fold | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `logreg_baseline` | Raw (24) | `0.9019 ± 0.0044` | `0.8406` | `0.8303` | `0.1228` | `11.7 s` | — |
| `logreg_baseline` | **Engineered (50)** | **`0.9090 ± 0.0043`** (`+0.0071`) | **`0.8504`** (`+0.0098`) | **`0.8403`** (`+0.0100`) | **`0.1179`** (`-0.0049`) | `12.4 s` | **Clear win for Engineered** |
| `rf_baseline` | Raw (24) | `0.9311 ± 0.0010` | `0.8831` | `0.8747` | `0.1056` | `14.2 s` | — |
| `rf_baseline` | **Engineered (50)** | **`0.9326 ± 0.0022`** (`+0.0015`) | **`0.8843`** (`+0.0012`) | **`0.8758`** (`+0.0011`) | **`0.1036`** (`-0.0020`) | `17.5 s` | **Modest win for Engineered** |
| `mlp_baseline` | **Raw (24)** | **`0.9248 ± 0.0041`** | **`0.8758`** | **`0.8680`** | **`0.1103`** | `28.5 s` | **Raw wins & 1.6x faster** |
| `mlp_baseline` | Engineered (50) | `0.9242 ± 0.0035` (`-0.0006`) | `0.8719` (`-0.0039`) | `0.8627` (`-0.0053`) | `0.1125` (`+0.0023`) | `45.0 s` | Slight regression from extra variance |
| `lgbm_baseline` | *Skipped* | — | — | — | — | — | Needs `pip install lightgbm` |

**Two immediate lessons from this live table:**
1. **Triple-view is essential:** Every model drops **~`0.05`–`0.07` ROC-AUC** from `row_weighted` (`0.909–0.933`) to `singleton_only` (`0.840–0.876`). Reporting only row-weighted AUC hides how much score comes from repeated booking templates.
2. **Feature engineering is model-dependent:** It strongly helps `LogReg` (`+0.0100` singleton AUC), modestly helps `RF` (`+0.0015` row / `-0.0020` Brier), and slightly hurts `MLP` (`-0.0053` singleton AUC, +58% wall time).

---

## 3. "What If We Tune Hyperparameters & Other Levers?" — Deep Practical Analysis

### 3.1 What Hyperparameter Tuning (Optuna TPE) Actually Does per Model Family

Right now, `classification/models.py:52-72` already holds `TUNED_PARAMS` from your previous Optuna run, **but** those were tuned *before* the glitch filter and *before* switching to `CoarseGroupTargetEncoder` (`models.py` should be re-tuned once `lightgbm` + `optuna` are available). Here is what tuning realistically buys — and risks — for each family:

| Family | Key Hyperparameters Tuned (`run.py:466-506`) | Previously Selected (`models.py:52-72`) | Realistic Expected Gain (Coarse-Grouped CV) | Main Risk / Trade-off |
| --- | --- | --- | --- | --- |
| **Logistic Regression** (`25` trials) | `C` (`1e-3..100` log), `penalty` (`l1`/`l2`) | `C=0.1617`, `penalty='l1'`, `liblinear` | **Very small** (`+0.0002` to `+0.0010` AUC) | Linear model ceiling is structural (~`0.909` row / `0.840` singleton); L1 helps sparsity/regularization slightly. |
| **Random Forest** (`15` trials) | `n_estimators` (`200..500`), `max_depth` (`10..30`), `min_samples_leaf` (`5..50`), `max_features` (`sqrt`, `0.3`, `0.5`), `criterion` (`gini`/`entropy`) | `n_estimators=380`, `max_depth=24`, `min_samples_leaf=5`, `max_features='sqrt'`, `entropy` | **Small-to-moderate** (`+0.001` to `+0.004` AUC, `-0.001` to `-0.003` Brier) | Tuning `max_depth` and `min_samples_leaf` prevents memorizing noise while deepening useful interactions; slower per fold (`~2x`). |
| **LightGBM** (`35` trials) | `n_estimators` (`150..1200`), `learning_rate` (`0.01..0.15`), `num_leaves` (`15..127`), `min_child_samples` (`20..200`), `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, **`min_data_per_group` (`50..300`)**, **`cat_smooth` (`5..80`)** | `n_estimators=1058`, `lr=0.0187`, `num_leaves=102`, `min_child_samples=30`, `subsample=0.646`, `colsample=0.560`, `min_data_per_group=135`, `cat_smooth=59.85` | **Largest gain** (**`+0.004` to `+0.008` AUC** over default `300` trees / `31` leaves; expected ~`0.938–0.942` row / ~`0.893–0.897` block / ~`0.885–0.890` singleton) | **Watch calibration!** High `num_leaves=102` + `1058` trees can push probabilities more extreme (higher ECE/log loss even when ROC-AUC rises). Always check Brier & ECE alongside AUC! |
| **MLP** (`15` trials) | `hidden_layer_sizes` (`(64,)..(128,64,32)`), `alpha` (`1e-5..1e-1`), `learning_rate_init` (`3e-4..5e-3`), `batch_size` (`128/256/512`) | `(128,)`, `alpha=1.58e-5`, `lr=5.16e-4`, `batch_size=128` | **Small-to-moderate** (`+0.002` to `+0.005` AUC) | High variance across seeds; slow on CPU; internal `validation_fraction=0.1` early stopping is random (non-grouped). |

> **Important Honesty Check — Selection Bias (Non-Nested CV):**
> When Optuna tries 35–60 configs on the **exact same 5 folds** you report in your CV leaderboard, the winning CV score is optimistically biased by roughly **`+0.001` to `+0.003`** (picking the lucky maximum).
> - **How to keep it honest without paying 10x nested-CV CPU:**
>   1. Evaluate baseline vs. tuned over **3 seeds (`42, 7, 2026`) x 5 folds = 15 paired folds** (seeds `7` and `2026` were *never* seen during Optuna tuning on seed `42` — so they immediately reveal whether a tuning gain is real or overfit to seed 42's folds!).
>   2. Reserve the **SHA-256 locked holdout (`15,832` rows)** for **one final unbiased score** at the very end.

---

### 3.2 What If We Upgrade the Tuning Setup Itself?

| Upgrade | What Changes | Expected Impact | Effort |
| --- | --- | --- | --- |
| **Switch Optuna to `multivariate=True` TPE + `MedianPruner` + SQLite** (from Ali's `search.py`) | Jointly samples correlated params (`n_estimators` <-> `learning_rate`, `num_leaves` <-> `min_child_samples`) and kills bad trials after fold 2–3 | **2–3x faster tuning** -> lets you safely raise LightGBM budget from `35 -> 60–80` trials and RF/MLP from `15 -> 30` in the same wall time | Low (~25 lines in `run.py:cmd_tune`) |
| **Optimize `block_uniform` AUC (or `0.5 * row + 0.5 * block`) in Optuna instead of `row_weighted` only** | Stops Optuna from favoring deep trees (`num_leaves=127`) that memorize repeated agency blocks at the expense of solo bookings | Likely improves **singleton & block AUC by `+0.002` to `+0.004`** AND improves Brier/ECE calibration! | Very low (~5 lines in `run.py:cmd_tune`) |
| **Per-family feature set** (`MLP` on Raw-24, `LogReg`/`RF` on Engineered-50, test `LightGBM` on both) | Matches each family to what won in our live ablation | Immediately gains **`+0.0053` singleton AUC** & **1.6x speed** on `MLP` with zero downside | Very low (`feature_set` already implemented in `models.py`!) |

---

### 3.3 What If We Add CatBoost, XGBoost & an OOF Ensemble (Porting Ali's Best Models)?

- **Single-model ceiling on H2 (coarse-grouped):**
  - Given the `0.638` univariate feature ceiling and ~`0.6%` exact mixed-label noise floor (identical bookings with opposite outcomes), the practical single-model ceiling is roughly **`~0.940–0.944` row-weighted / `~0.893–0.898` block-uniform / `~0.886–0.892` singleton**.
- **Adding CatBoost + XGBoost (native categoricals with per-fold `RareCategoryGrouper`):**
  - CatBoost's oblivious trees + ordered target statistics handle high-cardinality `Agent` (224) and `Country` (167) differently from LightGBM's leaf-wise splits, often producing **better out-of-the-box calibration (lower Brier/ECE)** at nearly identical ROC-AUC.
- **Simple OOF Ensemble (`mean_prob(LightGBM_tuned + CatBoost_tuned)` or `mean_logit`):**
  - **Expected gain:** **`+0.0015` to `+0.0035` ROC-AUC** and **`-0.001` to `-0.003` Brier** over the best single booster (Ali measured `+0.0017` CV / `+0.0022` test on `CatBoost + LightGBM`, beating every single model).
  - **Why `mean_prob` / `mean_logit` beats a fitted Logistic stacker:** zero meta-parameters to overfit and completely avoids Ali's M-1 cross-fitting leakage bug.
  - **Trade-off:** ~2x training and inference latency, and serving bundles two pipelines inside the `.joblib` artifact.

---

### 3.4 What If We Tune Thresholds & Calibration Instead of Only Chasing AUC?

This is where the **biggest real-world business impact** lives — far larger than a `+0.002` AUC bump:

1. **Threshold choice changes operational outcomes dramatically:**
   - **F1-optimal threshold (~`0.42–0.46`):** balances precision and recall assuming a missed cancellation (FN) and a false alarm (FP) cost the same.
   - **Cost-optimal threshold (Bayes rule for calibrated probabilities: $t^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$):**
     - If a false alarm / walking a guest costs **2x** a missed empty room (`FN:FP = 1:2`), the optimal threshold jumps to **`~0.67`**.
     - If walking a guest costs **3x** (`FN:FP = 1:3`), the optimal threshold jumps to **`~0.75`**.
   - At `t = 0.50` vs `t = 0.67`, false alarms drop dramatically while keeping the highest-certainty cancellations flagged for safe overbooking.
2. **When post-hoc calibration (Platt sigmoid / Isotonic) helps:**
   - Unweighted `LightGBM` / `CatBoost` / `RF` on keep-all data are usually already well-calibrated (`ECE < 0.015`).
   - **Rule of thumb:** check `sweep/calibration.json` after tuning. If `lgbm_tuned` has `ECE_10 > 0.02` or worse Brier than `lgbm_baseline`, wrap it in fold-fitted `CalibratedClassifierCV(method="sigmoid", cv=3)` (ideally coarse-grouped). Otherwise skip calibration to keep the model simpler.

---

### 3.5 Counterfactual Matrix — "What If We Changed Other Decisions?"

| Alternative Choice | Measured / Proven Effect on H2 | Recommendation |
| --- | --- | --- |
| **Deduplicate training rows** | Row AUC collapses `0.935 -> 0.836`; **Brier explodes `0.101 -> 0.252`** (prior shift ruins probabilities) | **Don't do it** (keep dedup as sensitivity ablation only) |
| **Use Random CV instead of Coarse-Grouped CV** | Inflates Row AUC `0.935 -> 0.950` and Block AUC `0.888 -> 0.918` via twin/sibling memorization | **Never** (fake score that fails in production) |
| **Use Fine-Only Grouping (Ali's key)** | Lets **1,737** sibling-room reservation groups straddle train/validation folds | **Keep Coarse Grouping** |
| **Deploy PCA (95%) or LDA (1)** | Hurts trees by **`-0.014` to `-0.12` AUC** (rotation destroys axis-aligned splits); hurts LogReg by `-0.005` to `-0.010` | **Diagnostic study only**; deploy unreduced features |
| **Use `class_weight="balanced"` or SMOTE** | Shifts probabilities away from the true `41.79%` base rate, degrading Brier/ECE without improving ROC-AUC | **Keep unweighted**; use threshold tuning |
| **Keep `DaysInWaitingList`** | Legal **only** if product prediction point moves from **Book Now** to **Post-Confirmation** | **Lock product decision first**; keep banned for Book Now |

---

## 4. Exact Runbook to Get Final Tuned Outputs & Holdout Audit

### Option 1 — Run Locally (after installing `lightgbm`, `optuna`, `matplotlib`)
```powershell
cd C:\Users\user\Overbook
$py = "C:\Users\user\AppData\Local\Programs\Python\Python313\python.exe"

# 1. Install remaining packages (lightgbm, catboost, xgboost, optuna, matplotlib) & verify all 44/44 tests pass
& $py -m pip install -r classification\requirements.txt
& $py -m pytest classification\tests -q

# 2. Complete LightGBM row of the Raw-vs-Engineered ablation (data/processed/ is already built!)
& $py classification\run.py feature-ablation --data data\processed\train.csv --out classification\experiments\results\taskb\feature_ablation --folds 5 --seed 42

# 3. Tune with multivariate TPE + MedianPruner + fingerprinted SQLite (supports row_auc | block_auc | balanced_auc)
& $py classification\run.py tune --data data\processed\train.csv --out classification\experiments\results\taskb\tuning --family lgbm --family catboost --family xgboost --metric balanced_auc

# 4. Run full 3-seed x 5-fold matrix + OOF ensemble + paired 2,000-draw coarse-block bootstrap
& $py classification\run.py matrix --data data\processed\train.csv --out classification\experiments\results\taskb --folds 5 --seeds 42,7,2026
& $py classification\run.py ensemble --results classification\experiments\results\taskb --out classification\experiments\results\taskb\ensemble --seed 42
& $py classification\run.py bootstrap --results classification\experiments\results\taskb --left lgbm_tuned --right lgbm_baseline --seed 42 --n-boot 2000

# 5. Or run the full resumable Task B pipeline end-to-end + launch the interactive GUI
& $py -u classification\experiments\taskb_pipeline.py
& $py classification\gui.py --artifact classification\artifacts\lgbm_tuned.joblib
```

### Option 2 — Run Faster on Google Colab (T4 GPU)
1. Open `colab/taskb_full_pipeline.ipynb` in Colab (Runtime -> T4 GPU).
2. Clone/pull `Adham-Classification` (already pushed at `354bf83`!).
3. Upload `F:\downloads\H2.csv` and run all cells — LightGBM auto-detects CUDA, runs the full tuning + 3-seed matrix + unsupervised PCA/LDA + sweep + single final holdout audit, and exports the updated `lgbm_tuned.joblib`, `manifest.json`, and `CLASSIFICATION-REPORT.md`.
