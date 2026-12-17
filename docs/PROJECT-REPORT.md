> [!NOTE]
> **Historical Phase-1 Report (Deduplicated 52,580-row Era):** This report records the 2026-12-11 `phase1-classification` deduplicated run (`histgb_plain`, 42,064 / 10,516 split, 47 historical variants). For the current canonical keep-all 4-family pipeline (`Adham-Classification` HEAD), see `docs/METHODS-AND-CHOICES.md` and `docs/ARCHITECTURE.md`.

# Overbook - Classification Project Report

Branch: `phase1-classification` · Repo: `F:/Notes/Projects/GENERAL/Overbook` · Report date: 2026-12-11
Course context: Khalifa ML / CSE382, City Hotel (H2), Task B (cancellation classification).
Every number below is read from a repo results file or was measured in this session; source files are named.

## 0. TL;DR

- Data: H2.csv (79,330 rows) -> leakage-filtered -> deduplicated 52,580 -> locked split 42,064 dev / 10,516 holdout.
- Champion: `histgb_plain` (sklearn HistGradientBoosting), dev ROC-AUC **0.8875 +- 0.0042** (5 folds x 3 seeds),
  holdout ROC-AUC **0.8854** (single, already-spent evaluation).
- Best challengers are within noise: `lgbm_tuned` 0.8918, `catboost_tuned` 0.8911, `ensemble_stacking_next` 0.8895,
  `histgb_tuned` 0.8885 (single-seed 5-fold runs).
- PCA/LDA hurt every tree/booster model (LDA up to -0.12); they only leave linear/MLP roughly flat.
- No-dedup data inflates every score by ~0.05 ROC-AUC (duplicate copies are 65.8% canceled vs 30.0% unique);
  it is useful for relative comparison only, always with grouped folds.
- Codebase consolidated from 20 modules to **5 scripts** (`data.py`, `models.py`, `run.py`, `report.py`, `serve.py`).

## 1. Task and data

- Prediction point: the instant the guest clicks Book Now. Target: `IsCanceled`.
- `H2.csv` lives outside the repo (pointer: `F:/Notes/Projects/BUILD_ARTIFACT/cse382-hotel-ml/data/H2.csv`); it is never copied in (LAW-4).
- Raw: 79,330 rows x 31 source columns. `IsCanceled` raw rate 0.4173; 25,902 exact duplicate copies.
- Duplicate copies are 65.84% canceled while unique rows are 30.04% canceled (measured 2026-12-11).
- Leakage firewall (never features): `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`,
  `BookingChanges`, `DaysInWaitingList`, `Company`, row ids. `ArrivalDateWeekNumber` is also excluded
  (53.8% inconsistent with the true arrival date).
- Processed data (`data/processed/`, gitignored):
  - `leakage_filtered.csv` 79,330 rows
  - `clean.csv` 52,580 rows (26,750 duplicate rows removed)
  - `train.csv` 42,064 rows / `holdout.csv` 10,516 rows, locked by SHA-256 in `holdout.lock.json`
- No-dedup dataset (`data/processed_nodedup/`, built this session): 79,330 rows kept, split 63,464 / 15,866, own lock file.
- Six exploratory cleaning variants in `data/clean/` (as-is, no-nullcompany, drop-constant, outliers-clipped, minimal,
  full-engineered) used by the dimensionality study.

## 2. Timeline (reconstructed from git history and repo records)

1. **Raw material.** Data uploads and EDA (`statistical analysis.pdf`, `understanding data script`), initial commits.
2. **Regression track.** PR #1 from `Regression` merged (`596167e`).
3. **Classification baseline.** `053fcce`: preprocessing + logistic classifier, grouped 60/20/20 split,
   threshold tuning, artifact + manifest, train/predict CLIs.
4. **Cleaning pipeline.** `487b5f1`: inspect -> leakage audit -> clean -> locked split -> pipeline spec,
   with its own SPEC/README; `a164b96` pointed it at H2.csv.
5. **Research.** `classification/research/model-landscape.md` (2026-11-28): per-library constraints for this exact
   machine (Python 3.10, CPU, sklearn 1.7.2), Hugging Face tabular models, source links.
6. **Experiment harness.** `models.py` variant registry, `run_matrix.py`, `report.py`, `holdout_audit.py`;
   279 trials across 5 folds x 3 seeds; single final holdout audit -> champion `histgb_plain` (0.8854).
7. **Phase-2 plan/spec** (`docs/superpowers/{plans,specs}/2026-11-29-*`): six families x six technique axes,
   ~300-trial manifest, Colab GPU run. Partially executed (the harness part); the manifest/technique
   modules, Colab execution and `docs/classification-report.md` were never built.
8. **Parallel workers (2026-12-02):**
   - more models: 6 new variants (`histgb_class_weighted`, `histgb_shallow`, `rf_250_entropy`,
     `extra_trees_300_unweighted`, `xgb_shallow_unweighted`, `lgbm_leaf15_unweighted`) + saved models;
   - compare harness: `compare.py` merging every results dir + 8 tests;
   - improvement research: 22 cited sources, ranked recommendations, 3-round plan;
   - dimensionality study: six cleaning variants x raw/PCA/LDA x three families -> `results/dimreduce/REPORT.md`.
9. **Booster session** (`TRACKED-SUMMARY.md`): lightgbm 4.7.0 + xgboost 3.2.0 installed; histgb randomized
   search (48 trials -> `histgb_tuned`); threshold sweep; target-encoding variant; blend. New variants
   added: `lgbm_leaf15_unweighted`, etc.
10. **This session (2026-12-10/11):**
    - pre-dedup vs dedup A/B (grouped 5-fold, identical features);
    - consolidation of 20 modules into 5 scripts; tests migrated and passing;
    - no-dedup dataset generated; grouped-fold support and a `raw|pca|lda` representation axis added;
    - two model-shortlist research rounds, a methods playbook, and a data diagnosis;
    - 540-trial representation sweep on the no-dedup data.

## 3. Codebase today

`classification/` contains exactly five scripts (plus `__init__.py` and `tests/`):

| script | contains | subcommands |
|---|---|---|
| `data.py` | H2 loader/feature contract, leakage firewall, cleaning, inspection, locked split, pipeline spec, sklearn preprocessors | `prepare inspect leakage clean split pipeline-spec` |
| `models.py` | variant registry (~40 variants, 7 families), preprocessing branches, `build_pipeline(name, seed, representation)` | - |
| `run.py` | matrix runner, randomized tuning, threshold sweep, final holdout audit | `matrix tune sweep audit` |
| `report.py` | leaderboard, compare-all harness, PCA/LDA study | `leaderboard compare dimreduce` |
| `serve.py` | train/save/load/predict the served logistic classifier | `train predict` |

- Tests: `classification/tests/test_report.py` - 8 passed.
- Served artifact: `classification/artifacts/logistic_classifier.joblib` + `manifest.json` (regenerated after the refactor).
- Historical READMEs in `experiments/` and `data_cleaning/` carry a pointer to the consolidated layout.

### 3.1 Model inventory - 41 registered variants in 7 families

Counted from `classification/models.py` (`VARIANTS`) on 2026-12-11.

| family | n | variants |
|---|---:|---|
| linear | 7 | `logreg_l2_balanced`, `logreg_l2_unweighted`, `logreg_l1_balanced`, `logreg_l2_rare100` (OHE min-frequency 100), `logreg_l2_robust` (robust scaling), `sgd_logloss`, `sgd_modified_huber` |
| calibration | 5 | `calibrated_linearsvc`, `calibrated_logreg_sigmoid`, `calibrated_logreg_isotonic`, `calibrated_histgb_sigmoid`, `calibrated_histgb_isotonic` |
| bagging | 5 | `rf_250_balanced`, `rf_500_depth16`, `extra_trees_300`, `rf_250_entropy`, `extra_trees_300_unweighted` |
| boosting | 17 | sklearn: `histgb_plain`, `histgb_regularized`, `histgb_target_enc`, `histgb_tuned`, `histgb_class_weighted`, `histgb_shallow`; XGBoost: `xgb_hist`, `xgb_baseline`, `xgb_tuned`, `xgb_shallow_unweighted`; LightGBM: `lgbm_gbdt`, `lgbm_baseline`, `lgbm_tuned`, `lgbm_leaf15_unweighted`; CatBoost: `catboost_ohe`, `catboost_baseline`, `catboost_tuned` |
| deep | 2 | `mlp_64`, `mlp_128_64` (one-hot scaled) |
| kernel | 2 | `svm_rbf_baseline` (C=1, gamma=scale), `svm_rbf_tuned` (C=10, gamma=0.01) |
| ensemble | 3 | `ensemble_voting`, `ensemble_stacking`, `ensemble_stacking_next` |

Every variant is trained and scored by the same harness (5-fold stratified CV on development data, metrics ROC-AUC, PR-AUC, F1, Brier, log loss, wall time).

### 3.2 Baseline vs tuned - what exists, honestly

| family | baseline | tuned | Evidence that a search ran |
|---|---|---|---|
| HistGradientBoosting | `histgb_plain` | `histgb_tuned` | **Yes** - `RandomizedSearchCV`, 48 trials, result at `classification/experiments/results/next_steps/tuning/histgb_random_search.json` |
| LightGBM | `lgbm_baseline` | `lgbm_tuned` | No search record in the repo; the tuned config is hard-coded in `models.py` |
| XGBoost | `xgb_baseline` | `xgb_tuned` | No search record; hard-coded config |
| CatBoost | `catboost_baseline` | `catboost_tuned` | No search record; hard-coded config |
| SVM-RBF | `svm_rbf_baseline` | `svm_rbf_tuned` | No search record; hard-coded (C=10, gamma=0.01) |
| Logistic Regression | - | - | No explicit baseline/tuned pair (variants differ in penalty/scaling, not tuning) |

So five baseline/tuned pairs exist (the assignment needs three), but only the histgb pair has documented search evidence. The main results (`results/leaderboard.md`, the booster session, the threshold sweep, the PCA/LDA study) were all computed on `data/processed/train.csv` - the **deduplicated clean data** (42,064 rows). The no-dedup sweep is the only work on the pre-dedup data, and it is clearly separated in section 5.6.

## 4. Splits, exactly

1. **Data split** (`data.py split`): `StratifiedShuffleSplit(test_size=0.2, random_state=42)` on `clean.csv`;
   holdout made read-only and locked by SHA-256. Dedup: 42,064 / 10,516. No-dedup: 63,464 / 15,866.
2. **Served-model split** (`serve.py`): `StratifiedGroupKFold(5, shuffle, seed=42)` grouped by a hash of the
   booking's source features (duplicates can never span sides); folds 2-4 train (60%), fold 1 val (20%),
   fold 0 test (20%); grouped-shuffle fallback.
3. **Experiment matrix** (`run.py matrix`): `StratifiedKFold(--folds, shuffle, seed)` on `train.csv` only;
   `--seeds` repeats it; `--grouped` switches to `StratifiedGroupKFold` (used for the no-dedup dataset).
   The holdout is never read by the matrix.

## 5. Results

### 5.1 Main leaderboard (`results/leaderboard.md`, 35 ranked variants, 465 trial records in the primary dir)

Top 10: `histgb_plain` 0.8875 · `histgb_class_weighted` 0.8867 · `calibrated_histgb_sigmoid` 0.8852 ·
`lgbm_leaf15_unweighted` 0.8838 · `catboost_tuned` 0.8834 · `rf_250_entropy` 0.8822 · `ensemble_stacking` 0.8822 ·
`rf_250_balanced` 0.8815 · `xgb_tuned` 0.8812 · `catboost_baseline` 0.8810.
Bottom: MLP 0.8608-0.8626, RBF-SVM 0.8111, linear models 0.8049-0.8090.

### 5.2 Final holdout audit (`holdout_report.md`, single use, threshold 0.5)

ROC-AUC 0.8854 · PR-AUC 0.7734 · F1 0.6658 · Brier 0.1245 · log loss 0.3797 · accuracy 0.8145 ·
precision 0.7283 · recall 0.6131. Confusion: TN 6622, FP 725, FN 1226, TP 1943.
The champion's margin over #2 is 0.0023, inside the 0.0042 fold std - the pick is noise-level,
decided on calibration quality (Brier 0.1227 vs 0.1241) and 2.5x lower fit time.

### 5.3 Booster session (`TRACKED-SUMMARY.md`, single seed 42, 5 folds)

`lgbm_tuned` 0.8918 · `catboost_tuned` 0.8911 · `xgb_tuned` 0.8885 · `lgbm_gbdt` 0.8876 ·
`histgb_plain` 0.8874 · `catboost_ohe` 0.8872 · `histgb_regularized` 0.8813 · `xgb_hist` 0.8787.
`histgb_tuned` (48-trial search) 0.8884, 10-fold 0.8885, paired gain over plain +0.0011 +- 0.0010.
Boosters trade probability quality for ranking: LightGBM Brier 0.1317 vs 0.1229 for histgb.

### 5.4 Threshold sweep (`next_steps/threshold_sweep.md`)

Per 10,000 bookings: `lgbm_tuned` at 0.5 -> F1 0.7130, 3,756 flagged, 2,414 caught, 1,342 false alarms.
`histgb_plain` at 0.5 -> F1 0.6791; at 0.4 -> F1 0.7054 (3,187 flagged, 2,187 caught, 1,000 false alarms).
0.4-0.5 is the F1 plateau; 0.6 is the precision-leaning choice.

### 5.5 PCA/LDA study (`results/dimreduce/REPORT.md`)

On `clean-01` with `histgb_plain`: raw 0.8865 -> PCA(50) 0.8546 (-0.0319) -> LDA(1) 0.8013 (-0.0852).
RF: PCA -0.0209, LDA -0.1226. Logistic: PCA -0.0068, LDA -0.0041 (flat).
Winsorising ADR/LeadTime changed nothing (-0.0001, noise); dropping `Company` NULLs collapsed to 2,722 rows (0.8276);
minimal/engineered variants were worse (0.8149 / 0.8270). `clean-01-as-is` is the best data variant.

### 5.6 No-dedup representation sweep (this session; grouped 5-fold, seed 42, 540 ok trials)

Best per family x representation (mean ROC-AUC):

| family | raw | PCA | LDA |
|---|---|---|---|
| boosting | 0.9389 (`lgbm_tuned`) | 0.8235 | 0.8763 |
| ensemble | 0.9373 (`ensemble_stacking_next`) | blocked | blocked |
| calibration | 0.9348 (`calibrated_histgb_sigmoid`) | 0.8702 | 0.8766 |
| bagging | 0.9335 (`rf_250_entropy`) | 0.8282 | 0.8324 |
| deep | 0.9210 (`mlp_64`) | 0.9151 | 0.8766 |
| linear | 0.8820 (`logreg_l1_balanced`) | 0.8701 | 0.8766 |

Representation deltas for key variants: `histgb_plain` raw 0.9361 -> PCA 0.8210 -> LDA 0.8452;
`lgbm_tuned` 0.9389 -> 0.8226 -> 0.8422; `catboost_tuned` 0.9375 -> 0.7473 -> 0.8750;
`logreg_l2_balanced` 0.8819 -> 0.8701 -> 0.8766; `mlp_128_64` 0.9166 -> 0.9151 -> 0.8766.
Blockers: RBF-SVM could not finish a fold on 63k rows in 10 min; ensemble x PCA/LDA fails because the
passthrough preprocessing passes raw date strings into the projection.

### 5.7 Pre-dedup vs post-dedup A/B (this session, identical features and grouped folds)

| model | pre-dedup | post-dedup |
|---|---|---|
| histgb_plain | 0.9357 +- 0.0015 | 0.8889 +- 0.0026 |
| lgbm_tuned | 0.9392 +- 0.0016 | 0.8939 +- 0.0031 |

The pre-dedup gains are an evaluation artifact: duplicates are 65.84% canceled, so keeping them reweights the
problem and inflates both train and test. Deduplication remains the correct choice for comparable numbers.

### 5.8 Optuna tuning session (2026-12-11)

Search: Optuna TPE, 5-fold `StratifiedKFold` on the clean development set (42,064 rows), scoring ROC-AUC,
per-trial checkpointing. Spaces: HistGB (7 params), LightGBM (8), XGBoost (8), CatBoost (4), SVM (C, gamma).
Saved studies (`classification/experiments/results/next_steps/tuning/<family>_optuna_search.json`):
histgb 15 trials (best CV 0.8889), lgbm 15 (0.8911), xgb 8 (0.8892), catboost 4 (0.8906).
SVM is a recorded blocker: SVC with `probability=True` on 42k rows did not finish one trial in 10 minutes.

The winners were registered as `histgb_optuna`, `lgbm_optuna`, `xgb_optuna`, `catboost_optuna` and scored against
their baselines on identical folds (`classification/experiments/results/optuna_pairs`, 40 trials, all ok):

| pair | baseline ROC-AUC | tuned ROC-AUC | paired delta | delta std | folds won | Brier base/tuned |
|---|---:|---:|---:|---:|---:|---:|
| histgb_plain -> histgb_optuna | 0.8874 | 0.8889 | +0.0015 | 0.0006 | 5/5 | 0.1229 / 0.1219 |
| lgbm_baseline -> lgbm_optuna | 0.8876 | 0.8912 | +0.0036 | 0.0013 | 5/5 | 0.1371 / 0.1208 |
| xgb_baseline -> xgb_optuna | 0.8787 | 0.8892 | +0.0105 | 0.0012 | 5/5 | 0.1387 / 0.1277 |
| catboost_baseline -> catboost_optuna | 0.8872 | 0.8914 | +0.0042 | 0.0007 | 5/5 | 0.1391 / 0.1204 |

All four tuned variants are ahead on every fold, and the outside-fold deltas are far larger than the paired std -
this is the first tuning evidence in the project that is consistent across folds. Note the search budget was small
(4-15 trials), so the numbers are lower bounds on what more trials could give; and the CV used for search is not
nested, so the reported deltas remain slightly optimistic.

## 6. What we learned

- **The ceiling is ~0.89 on the clean data.** Every family tops out within ~0.008, which is about two fold standard
  deviations. Nothing has demonstrated a real win over `histgb_plain`.
- **GBDTs own this dataset.** Boosting > ensemble > calibration > bagging > deep > linear, on both datasets.
- **PCA/LDA do not help.** They cost trees 0.02-0.19 ROC-AUC across two independent studies; only linear/MLP
  tolerate PCA, and nothing is helped by LDA.
- **Calibration is not the bottleneck.** HistGradientBoosting is already well calibrated (Brier 0.1227; ECE 0.0048
  for the tuned model); the error is ranking error, concentrated in the 0.2-0.8 probability band.
- **Imbalance work is not indicated** at ~30% positive (IR ~2.3); class weights change F1 more than AUC.
- **Threshold matters more than model choice** for business outcomes: the F1 plateau is 0.4-0.5, not 0.5.
- **Measurement is the weakest link.** Plain single-seed CV + tuned-on-the-same-folds variants overstate differences;
  paired per-fold comparisons are ~3x tighter than the unpaired fold std.

## 7. Research backlog (documents in `classification/research/`)

- `model-landscape.md` - the original per-library landscape.
- `improvement-research-2026-12-02.md` - 22 sources; encoding, calibration, ensembling, measurement.
- `model-shortlist-2026-12-10.md` - round 1: LightGBM refinement, CatBoost native categoricals, EBM, RealMLP, decorrelated stack.
- `model-shortlist-round2-2026-12-10.md` - round 2: xRFM, GRANDE, RuleFit, ModernNCA, interaction-constrained HGB.
- `methods-playbook-2026-12-10.md` - 31 sources; ranked methods incl. paired evaluation harness, nested CV, calibration + cost threshold, Country provenance ablation, count encoding, seasonality features.
- `data-diagnosis-2026-12-10.md` - profiled ceiling: max univariate AUC 0.638 (LeadTime); `Agent` missingness carries signal; `ArrivalDateYear/Week/Day` are corrupted into nanosecond strings by the cleaning pipeline's date parser; 855 rows with ADR=0.

## 8. What remains

Submission/reporting:
1. The formal course report (this document is the working draft; the phase-2 plan's `docs/classification-report.md` was never generated).
2. Document PCA/LDA per selected model, baseline vs tuned per model, and the leakage audit in the final deliverable.
3. Confirm the M2 deadline (the phase-2 design notes 11 Dec 2026) and what exactly must be submitted.

Modelling:
4. Repeat the no-dedup raw winners across seeds (`--seeds 42,7,2026`); everything so far is one seed.
5. Paired evaluation harness + nested CV before trusting any 0.002-0.004 gap.
6. Register and test the shortlisted model types (xRFM, GRANDE, RuleFit, ModernNCA, EBM, RealMLP, `interaction_cst` HGB).
7. Count/frequency encoding of `Agent`/`Country`; seasonality features; Country provenance ablation.
8. Calibrate `lgbm_tuned` and re-run the business threshold sweep.
9. LLM-guided search experiment (LLM proposes configs/features/representations, CV scores each proposal).
10. Optional: kernel family on the no-dedup data (sample or LinearSVC), ensemble x PCA/LDA fix.

Housekeeping:
11. Decide the `ArrivalDateYear/Week/Day` corruption fix (changes data -> requires a full re-run).
12. Commit the untracked/consolidated work when the user asks.

## 9. Evidence index

- `results/leaderboard.md`, `results/models/README.md`
- `classification/experiments/results/{leaderboard.md,holdout_report.md,TRACKED-SUMMARY.md,final_audit/final_audit.json}`
- `classification/experiments/results/compare/{leaderboard.md,summary.json}`
- `results/dimreduce/REPORT.md`
- `classification/experiments/results/nodedup_repr/*/trials.jsonl` (540 ok trials)
- `docs/handoffs/*.md` (five worker briefs), `docs/superpowers/{plans,specs}/2026-11-29-*`
- `classification/research/*.md` (six research documents)
