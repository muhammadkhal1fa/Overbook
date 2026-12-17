# Overbook Classification — Simplified Current Decisions, Outputs & TA Discussion Guide

- **Branch:** `Merged-Classification` (cleanly simplified synthesis of `Adham-Classification` + Ali's best upgrades)
- **Dataset:** City Hotel `H2.csv` (`F:\downloads\H2.csv`, 79,330 raw rows -> **79,160 valid room rows**; City Hotel only)
- **Date:** 2026-12-14
- **Design Goal:** Maximum statistical rigor with **minimum moving parts** — **2 unsupervised preprocessing branches**, **4 fast tabular models (`LogisticRegression`, `RandomForest`, `LightGBM`, `XGBoost`)**, **zero Target Encoding**, **zero MLP**, **zero CatBoost `.cbm` headaches**, and a clear **5-step story** you can defend effortlessly in a 10-minute TA discussion.

---

## 1. The Whole Architecture in 5 Simple Steps

1. **Prepare (`data.py prepare`):** Strip whitespace, map 8 null markers, drop 9 leaked/broken columns (`Book Now` firewall), drop 170 impossible typos (`TotalGuests==0`, `Babies>4`, `ADR>1000`), keep all `79,160` valid room rows, and split **80/20 using coarse reservation grouping** (`63,328` train / `15,832` SHA-256 locked holdout).
2. **Train & Tune (`run.py tune` + `run.py matrix`):** Compare **4 models (baseline vs. Optuna-tuned)** across 5-fold coarse-grouped dev CV (x 3 seeds = 15 paired folds) using **multivariate TPE + `MedianPruner` + fingerprinted SQLite**:
   - **Linear:** `LogisticRegression` (`scaled_ohe`)
   - **Bagging:** `RandomForest` (`scaled_ohe`)
   - **Boosting:** `LightGBM` (`native_cat`, CUDA auto-detect) + `XGBoost` (`native_cat`)
3. **PCA & LDA (`run.py dimreduce`):** Fit strictly unsupervised `scaled_ohe -> PCA(95%)` and `-> LDA(1)` inside each training fold (plus `dense_control` no-PCA control for LightGBM/XGBoost) to prove empirically why original features win.
4. **Threshold & Single Holdout Exam (`run.py sweep` + `run.py audit --confirm-final`):** Pick exact OOF F1 threshold + cost-sensitive hotel thresholds (`FN:FP = 1:2, 1:3`), verify Brier/LogLoss/10-bin ECE, then unlock `holdout.csv` **ONCE** for the final unbiased score + permutation importance.
5. **Serve & Demo (`serve.py` + `gui.py`):** Save the entire preprocessing + model pipeline + threshold in one self-contained `.joblib` + `manifest.json`, and demo single-booking scoring live in `gui.py` (zero training CSV needed at inference).

*(Optional appendix proofs available in `run.py` if a TA asks: `feature-ablation`, `dedup-ablation`, `temporal-check`, `ensemble` (`mean_prob`/`mean_logit`), and `bootstrap` (2,000 paired coarse-block draws).)*

---

## 2. Why Only 2 Preprocessing Branches (Zero Target Encoding)

| Branch | Models | What Happens Strictly Inside Each Training Fold |
| --- | --- | --- |
| **`native_cat`** | `LightGBM`, `XGBoost` | Median impute + missing indicator on numerics; per-fold `RareCategoryGrouper(min_frequency=10)` keeping real `"Missing"` separate from rare/unseen `"__OTHER__"` as pandas `category` dtype. |
| **`scaled_ohe`** | `LogisticRegression`, `RandomForest`, `dense_control`, `PCA`, `LDA` | Median impute + indicator, `SignedLog1p + RobustScaler` on 7 skewed numerics, `StandardScaler` on remaining numerics, per-fold `RareCategoryGrouper` + `OneHotEncoder`. |

**Why dropping Target Encoding, CatBoost, and MLP was the right simplification:**
- **Zero Target Encoding** = zero twin/sibling leakage inside training folds and zero label contamination in PCA (both branches are 100% unsupervised!).
- **Dropping MLP** removes our slowest, noisiest CPU model (which also slightly regressed on engineered features and used non-grouped internal early stopping).
- **Dropping CatBoost** removes `.cbm` serialization friction while keeping **two top native-categorical boosters (`LightGBM` + `XGBoost`)** that still ensemble cleanly via `run.py ensemble`.

---

## 3. Live Measured Outputs (`F:\downloads\H2.csv`)

### 3.1 Cleaning & Coarse-Group Split (`data/processed/clean_report.json` & `holdout.lock.json`)
- **Raw `H2.csv`:** `79,330` rows (`41.73%` canceled).
- **Glitches dropped (`170` rows = `0.214%`):** `TotalGuests == 0` (**167**), `Babies > 4` (**2**: `9` and `10`), `ADR > 1000` (**1**: `5400`), `ADR < 0` (**0**).
- **Valid edge cases preserved:** `1,208` complimentary `ADR == 0` bookings (`10.68%` canceled, flagged `IsZeroADR`) and `223` adjoining kids-only rooms (`37.67%` canceled, flagged `IsNoAdultWithKids`).
- **Clean dataset:** **`79,160` rows** (`41.79%` canceled; `25,889` exact duplicates; `51,734` fine groups; **`45,633` coarse reservation groups**).
- **Coarse grouping impact:** **`1,737` coarse groups** would have leaked across folds under a fine-only split.
- **Locked 80/20 split:** **`63,328` train** (`41.79%` pos) / **`15,832` locked holdout** (`41.78%` pos, SHA-256 `2412e282615c...`, **0 coarse overlap, 0 fine overlap, UNTOUCHED**).

### 3.2 What Was Ported from Ali (`origin/classification`) — With Bugs Fixed
1. **XGBoost native categoricals** (per-fold `RareCategoryGrouper`, fixing Ali's H-1 global dev vocabulary leak).
2. **Unfitted OOF `mean_prob` / `mean_logit` Ensemble (`run.py ensemble`)** (fixing Ali's M-1 cross-fitted stacker leak).
3. **2,000-Draw Vectorized Paired Coarse-Block Bootstrap (`run.py bootstrap`)** (upgraded to `coarse_group_key` + both `row_weighted` and `block_uniform` CIs).
4. **Multivariate TPE + `MedianPruner` + Data-Fingerprinted SQLite Tuning (`run.py tune`)** (fixing Ali's M-2 un-fingerprinted study reuse bug; supports `row_auc`, `block_auc`, `balanced_auc`).
5. **PCA `dense_control` arm** (isolates one-hot encoding change from PCA rotation for LightGBM/XGBoost).
6. **Exact OOF `precision_recall_curve` F1 threshold + self-contained Tkinter GUI (`classification/gui.py`)** (zero `development.csv` dependency at inference).

---

## 4. What Happens When We Tune Hyperparameters & Thresholds?

| Lever | Realistic Expected Impact | Key Watch-Out |
| --- | --- | --- |
| **Optuna on `LightGBM` (60 trials, pruned)** | **Biggest gain:** `+0.004` to `+0.008` AUC over default `300` trees / `31` leaves | Deep trees (`num_leaves ~ 100`) can slightly raise ECE/Brier — verify `sweep/calibration.json`! |
| **Optuna on `XGBoost` (50 trials, pruned)** | `+0.002` to `+0.005` AUC; strong partner for `LightGBM + XGBoost` OOF blend | Watch non-nested CV selection bias (`+0.001` to `+0.003`); confirm on seeds `7, 2026` + final holdout. |
| **Optuna on `RandomForest` (25) & `LogReg` (40)** | Modest (`+0.001–0.003` RF; `< +0.001` LogReg) | Linear model ceiling is structural (~`0.91` row / `0.84` singleton). |
| **`--metric balanced_auc` in `run.py tune`** | Optimizes `0.5 * (row_auc + block_auc)` | Stops trees from memorizing repeated agency templates; boosts solo-booking AUC & calibration. |
| **OOF Ensemble (`LightGBM + XGBoost`)** | `+0.001` to `+0.003` AUC & lower Brier vs. best single booster | Unfitted `mean_prob`/`mean_logit` has zero meta-overfitting risk. |
| **Cost-Sensitive Threshold (`sweep`)** | **Largest real business impact:** F1-optimal `~0.43` vs. `FN:FP = 1:2 -> ~0.67`, `1:3 -> ~0.75` | Directly controls hotel false-alarm / guest-walk cost per 10,000 bookings. |

---

## 5. 60-Second TA Discussion Cheat Sheet (7 Guaranteed Questions)

1. **Prediction point & leakage?** *"Instant the guest clicks **Book Now**. Nine columns are banned in one central `schema.py` firewall (status, status date, assigned room, booking changes, waiting list, broken week number, 95%-empty Company ID, target, row ID) and asserted at prepare, CV, audit, and serving."*
2. **Why not drop duplicate rows?** *"Each row is a real room booking (`41.8%` cancel rate). Dropping duplicates broke the base rate and wrecked Brier from `0.10` to `0.25`. We kept all `79,160` valid rows (dropping only `170` impossible typos) and used **coarse reservation grouping** so exact clones and sibling rooms never cross splits (`1,737` blocks protected)."*
3. **Why only 2 preprocessing branches and no Target Encoding?** *"`native_cat` for LightGBM/XGBoost and `scaled_ohe` for LogReg/RF/PCA/LDA. Both are 100% unsupervised and fit strictly inside each training fold—zero target-encoding leakage and zero PCA label contamination."*
4. **Did PCA/LDA help?** *"No—PCA (95% variance) and LDA (1 component) hurt trees because rotation destroys axis-aligned splits. We proved it with an unsupervised per-fold study + `dense_control` and deployed original features."*
5. **How do you know tuning didn't overfit?** *"Tuning runs on `train.csv` CV folds only, gains are checked across 3 seeds (`42, 7, 2026`), and `holdout.csv` (`15,832` rows, SHA-256 locked) is opened **once** at the very end via `run.py audit --confirm-final`."*
6. **Why no SMOTE or class weights?** *"At `41.8%` positive rate the data isn't severely imbalanced. Unweighted training preserves calibrated probabilities, and we control false alarms vs. missed cancellations with the decision threshold (`FN:FP = 1:2, 1:3`)."*
7. **How does live serving work?** *"`serve.py` pickles the entire preprocessing + model pipeline + exact threshold in one `.joblib` + `manifest.json`. `gui.py` scores a single 24-field booking in real time with zero training CSV dependency and rejects banned columns."*

---

## 6. Copy-Paste Runbook (Local or Colab)

```powershell
cd C:\Users\user\Overbook
$py = "C:\Users\user\AppData\Local\Programs\Python\Python313\python.exe"

# 1. Install deps & verify all tests pass
& $py -m pip install -r classification\requirements.txt
& $py -m pytest classification\tests -q

# 2. Run the full resumable pipeline (tune -> patch -> 3-seed matrix -> PCA/LDA -> sweep -> serve -> 1-time holdout audit -> report)
& $py -u classification\experiments\taskb_pipeline.py

# 3. Optional: check LightGBM+XGBoost OOF ensemble & 2,000-draw paired bootstrap
& $py classification\run.py ensemble --results classification\experiments\results\taskb --seed 42
& $py classification\run.py bootstrap --results classification\experiments\results\taskb --left lgbm_tuned --right lgbm_baseline --n-boot 2000

# 4. Launch live single-booking demo GUI
& $py classification\gui.py --artifact classification\artifacts\lgbm_tuned.joblib
```
