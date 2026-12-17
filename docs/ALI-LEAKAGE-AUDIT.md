# Independent leakage audit of `classification`

- **Audited ref:** `origin/classification` at `cd4dd35de9a96381c50928c3c1e9ef30c17d0729` (detached HEAD in the audit checkout).
- **Existing audit:** `classification/reports/leakage_audit.md` (Ali's audit).
- **Scope:** `classification/src`, `classification/configs`, `classification/experiments`, `classification/reports`, and `classification/tests`. No repository files were modified by this audit.
- **Evidence labels:**
  - **Confirmed** — verified directly in the code and committed experiment/report records.
  - **Latent** — the code path exists but no committed experiment currently reflects it.
  - **Unverified** — cannot be reproduced in this checkout.

## Limits of this audit

The audit checkout contains no `classification/data/` (no raw `H2.csv`, no processed split CSVs) and no `classification/artifacts/`. Therefore:

- The column-level measurements in `reports/leakage_audit.md:14-19` (collinearity, single-feature AUCs, row counts) and the bootstrap JSONs cannot be re-run here.
- `tests/test_split_reproducible.py:19-20,30-32` skips when raw/processed data is absent; `src/data/audit.py:295-296` requires the processed development/test CSVs.
- Where a finding depends on metric impact, the numbers below come from committed `metrics.json`, `candidate_comparison.csv`, `cv_results.csv`, report files, and `reports/figures/bootstrap_*.json`.

## Verdict

**No Critical (label/target) leakage was found.** The target `IsCanceled` is never a feature; the four known post-confirmation columns are excluded from every current classifier config; the split/CV code is group-disjoint; categorical cleaning is stateless; and no target encoding, pseudo-labelling, or early stopping on the scored fold was found.

However, the existing audit's statement that *"Nothing is fitted on the full development set or the test set"* with only the PCA report curve as an exception (`reports/leakage_audit.md:53-57`) is **false**. There are three **High** evaluation-integrity findings and four **Medium** latent/protocol findings, plus reporting/serving gaps:

| ID | Severity | Finding | Current status | Primary evidence |
|---|---|---|---|---|
| H-1 | **High** | Native categorical vocabulary is learned on all development rows and reused across CV folds (LightGBM, XGBoost, ensemble bases) | Confirmed; target-free transductive leak; CatBoost unaffected | `src/preprocessing/build.py:97-124,115-118`; `src/models/lightgbm_model.py:20-24`; `src/models/xgboost_model.py:20-24`; `src/models/experiment_runner.py:170-173` |
| H-2 | **High** | The same test set is reused and used to rank 9 experiments, contradicting the one-touch test protocol | Confirmed | `experiments/INDEX.md:3-13`; `reports/exp-0005_ensemble_stack.md:63-71`; `reports/leakage_audit.md:60-62` |
| H-3 | **High** | The pooled-OOF F1-optimal threshold is applied back to the same OOF rows to compute per-fold CV metrics | Confirmed | `src/models/experiment_runner.py:228-264,286`; `src/models/catboost_model.py:115-151`; `src/models/logistic_regression.py:163-199`; `src/models/ensemble_stack.py:205-215,281-309` |
| M-1 | **Medium** | Meta-stacker cross-fitting leaks outer validation-fold labels through base-model OOF features; 14 candidates selected on pooled OOF | Latent for final model (selected `mean_prob_cat_lgb` has no stacker); stacker comparisons in `candidate_comparison.csv` are optimistic | `src/models/ensemble_stack.py:120-167,188-201,242-278` |
| M-2 | **Medium** | Optuna selects hyperparameters on the same 10 folds later reported as CV; study is reused without a data/config fingerprint | Latent (no tuned experiment committed) | `src/tuning/search.py:188-227,315-322,338-356`; `src/tuning/freeze.py:35-80` |
| M-3 | **Medium** | Runners do not verify split identity/disjointness; ensemble checks base frames only against each other | Confirmed | `src/models/experiment_runner.py:170-183,272-276`; `src/models/ensemble_stack.py:46-90,228-237` |
| M-4 | **Medium** | Model-ready CSVs and group key use exclusion (drop list), not an explicit feature allowlist | Confirmed; current configs exclude the four known columns | `src/data/cv.py:238-256`; `src/data/split.py:38-53`; `configs/splits/split_v2.yaml:4-8` |
| L-1 | **Low** | The audit tool audits only `prepare_xy`; "unseen levels to Unknown" is path-dependent and false for the logistic path | Confirmed | `src/data/audit.py:302-303`; `src/preprocessing/build.py:156-162`; `reports/preprocessing_audit.md:21-41,76-78` |
| L-2 | **Low** | Inference/serving gaps: vocabulary rebuilt from a labeled development CSV; CatBoost and selected ensemble cannot be served by the CLI/GUI | Confirmed | `src/inference/predict.py:44-62,95-98,112-128,146-160`; `src/models/catboost_model.py:170`; `src/models/ensemble_stack.py:350-351` |
| L-3 | **Low** | Stale experiment notes, absolute machine paths in split summary, superseded split default, and README/leakage-audit drift | Confirmed | `reports/split_v2_summary.md:50-51`; `src/data/split.py:283-285`; `experiments/exp-0001_logreg_baseline/notes.md` vs `reports/exp-0001_logreg_baseline.md:7,38` |
| L-4 | **Low / informational** | Verification claims cannot be reproduced in this checkout; historical-feature provenance and raw-schema risks remain unverified | Unverified | `tests/test_split_reproducible.py:19-20,30-32`; `reports/leakage_audit.md:14-19,27-37,85-98` |

---

## Verified controls (no finding)

- **Known leakage columns excluded from current classifier configs.** All current classifier configs declare `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges` under `data.drop_columns` (e.g. `configs/classification/logreg_baseline.yaml:23-27`, `lightgbm_baseline.yaml:23-27`, `xgboost_baseline.yaml:23-27`; `configs/splits/split_v2.yaml:4-8`), and `validate_config` rejects features overlapping metadata/drop columns/target (`src/preprocessing/build.py:24-47`).
- **Row-local cleaning is stateless.** `src/preprocessing/normalize.py:20-43` strips/pads and maps `NULL`/empty to missing with no fitted state. `prepare_xy` calls it once (`src/preprocessing/build.py:60-80`).
- **Split and CV are group-disjoint by construction.** `src/data/split.py:61-102` builds the outer split with `StratifiedGroupKFold`; `src/data/cv.py:24-68` builds development-only CV folds; `validate_protocol` asserts no group crosses an outer split or CV fold and that test has `cv_fold = -1` (`src/data/cv.py:167-235`). The committed summary reports zero overlap (`reports/split_v2_summary.md:40-46`). It cannot be rebuilt here without `H2.csv`.
- **One-hot, imputation, scaling, PCA, and LDA are per-fold pipeline steps for the logistic/dense/reduced paths.** `build_preprocessor` (`src/preprocessing/build.py:133-174`), `build_pipeline` (`:177-194`), and `src/models/reduced_model.py:21-66` construct the encoder/reducer inside the estimator; reducers are fitted on training rows only (`src/preprocessing/dimensionality.py:61-86`). The full-development PCA in `src/evaluation/pca_report.py:51-69` is report-only and not consumed by any model (also noted in `reports/leakage_audit.md:53-57`).
- **CatBoost learns categoricals inside each fit.** `src/models/catboost_model.py:53-58,89-103` builds a fresh `CatBoostClassifier` per fold and fits only on the training mask; `prepare_catboost_xy` is stateless string filling (`src/preprocessing/build.py:83-94`). There is no `eval_set`, early stopping, or global vocabulary on this path; configs train a fixed number of iterations (`configs/classification/catboost_baseline.yaml:63`).
- **No early stopping on scored folds for LightGBM/XGBoost.** Baselines fit on the training mask only (`src/models/experiment_runner.py:197-216`); configs contain fixed `n_estimators` and no early-stopping parameters (`configs/classification/lightgbm_baseline.yaml:63`, `xgboost_baseline.yaml:63`).
- **No target encoding, pseudo-labelling, or target-derived feature construction found.** Features are the 26 listed in the configs; LDA uses `y` only inside the per-fold pipeline (`src/models/reduced_model.py:51-53`), which is valid training-fold supervision.

---

## Detailed findings

### H-1 (High) — Global native categorical vocabulary fitted on all development rows

**Status:** Confirmed. Target-free (transductive), but it violates the stated per-fold fitting contract.

**Evidence**

- `src/preprocessing/build.py:97-124` (`prepare_native_categorical_xy`) learns the category list from the full input frame:
  - lines 115-118: `column_categories = pd.Index(sorted(set(series.tolist()) | {fill_value}))`
  - lines 119-123: casts every categorical column to `pd.Categorical(..., categories=column_categories)`.
- The LightGBM and XGBoost adapters call this once on the entire development frame before any CV split:
  - `src/models/lightgbm_model.py:20-24` and `src/models/xgboost_model.py:20-24` return the learned categories as `prepare_state`.
  - `src/models/experiment_runner.py:170-173` calls `prepare_development(development, config)` once before the fold loop; the fold models at `:197-216` then fit on `X_development.iloc[training_mask]`, whose categorical dtypes still contain the validation fold's category levels.
  - `src/models/lightgbm_model.py:27-35` / `src/models/xgboost_model.py:27-35` map the test set to the same development-derived categories. That is appropriate for the final test evaluation, but during CV "development" includes the validation fold.
- Tuning repeats the global preparation: `src/tuning/search.py:173-185` calls `prepare_features` before `cross_validate`, and `src/tuning/search.py:207-211` fits each fold on the pre-built frame.
- Inference reconstructs the same global vocabulary from the development CSV at prediction time: `src/inference/predict.py:44-62,122-128,153-160`.
- This is acknowledged in `docs/decisions/0005-categorical-normalization.md:49-51` ("The category vocabulary stays global and target-free, as documented in `0004`"), but `reports/leakage_audit.md:53-57` explicitly claims nothing is fitted on the full development set except the PCA report curve. Those two statements conflict.

**Why it matters**

Validation-fold feature values determine the category set and code ordering used by the fold model. No outcome label enters the vocabulary, so this is not label leakage; it is a transductive preprocessing leak across CV folds. It affects the headline OOF scores for LightGBM, XGBoost, and the ensemble bases. The logistic/dense/reduced paths and CatBoost do not share this defect: their encoders/categories are fitted inside each fold (`src/preprocessing/build.py:133-174`, `src/models/catboost_model.py:89-99`).

**Quantitative impact**

This cannot be measured here without the raw data. Illustrative evidence that category vocabularies vary materially across folds comes from the per-fold one-hot path: `reports/pca_lda.md:27` records 251-259 input columns across the ten folds versus 267 on full development. The native vocabulary has the same structural property; exactly how many levels are validation-only (and the resulting AUC shift) is unmeasured. The effect is expected to be smaller than label leakage but is systematic across every GBDT baseline and the ensemble.

**Exact fix**

1. Fit the category vocabulary inside each fold on `X.iloc[training_mask]` only, then transform the validation fold with that training-fold vocabulary. For `LGBMClassifier`/`XGBClassifier`, either:
   - wrap preprocessing in a scikit-learn `Pipeline` with an `OrdinalEncoder`/category-casting transformer fitted per fold, or
   - keep native categorical dtype but construct it inside a custom estimator's `fit` from training rows and store the vocabulary on the fitted model.
2. Persist the fitted vocabulary (and one-hot encoders) with the final model artifact instead of recomputing from development at inference (`src/inference/predict.py:44-62`).
3. Re-run exp-0003, exp-0004, exp-0005 (and any future tuned GBDT/ensemble) after the fix; update `reports/leakage_audit.md:53-57` and `docs/decisions/0005-categorical-normalization.md:49-51` to state the actual per-fold behavior.
4. Add a unit test that changes a validation-fold-only category label/value and asserts the trained fold's category vocabulary is unchanged.

---

### H-2 (High) — Test set reused across nine experiments and used for ranking

**Status:** Confirmed. Contradicts the one-touch test protocol in `reports/leakage_audit.md:60-62`, `reports/split_v2_summary.md:54`, and `docs/decisions/0004-split-v2-85-15-10fold-cv.md:20,44`.

**Evidence**

- All nine committed experiments (exp-0001 through exp-0009) use the same development/test CSV paths and the same test split (e.g., `configs/classification/logreg_baseline.yaml:14-15`, `lightgbm_baseline.yaml:14-15`, `ensemble_stack.yaml:13-16`; base predictions consumed by the ensemble at `ensemble_stack.yaml:18-34`).
- `experiments/INDEX.md:3-13` ranks experiments by **Test ROC-AUC** and records test-based notes such as "best single-model test ROC-AUC" (`:6`) and "best baseline test ROC-AUC" (`:9`).
- Experiment reports compare models on test metrics and make test-based claims, e.g. `reports/exp-0005_ensemble_stack.md:63-71` and `reports/exp-0005_ensemble_stack.md:65-71` ("The ensemble improves test ROC-AUC by 0.0022 over CatBoost... The gain is real but modest."). `reports/pca_lda.md:313-365` tabulates test metrics and deltas; `reports/pca_lda.md:389-408` interprets test bootstrap intervals; `reports/figures/bootstrap_test_*.json` compute test-set intervals.
- The test set was not used to fit the F1 threshold (thresholds come from development OOF), but it was used repeatedly for model/feature/reduction comparison and ranking across nine experiments. That violates the stated "test evaluated once after model selection" rule.

**Quantitative impact**

- Top test ROC-AUCs: exp-0005 = `0.9377594738033568`; exp-0002 = `0.9356451787732405`; exp-0004 = `0.9353855560369841`; exp-0003 = `0.9339392940783989`.
- Deltas: exp-0005 − exp-0002 = `+0.0021143`; exp-0005 − exp-0004 = `+0.0023739`; exp-0005 − exp-0003 = `+0.0038202`; exp-0002 − exp-0004 = `+0.0002596`.
- These differences are of the same order as test noise. Committed paired group-bootstrap test intervals (2,000 replicates, 7,804 groups) show typical half-widths of ~0.002-0.004:
  - LightGBM dense vs native: observed `+0.000237`, 95% CI `(-0.002000, +0.002536)`.
  - LogReg PCA vs baseline: observed `-0.003836`, 95% CI `(-0.011827, +0.003379)`.
  - LogReg LDA vs baseline: observed `+0.000968`, 95% CI `(-0.004750, +0.009296)`.
  - LightGBM PCA vs dense: observed `-0.006989`, 95% CI `(-0.011129, -0.002904)`.
- There is no committed bootstrap interval for exp-0005 vs exp-0002/CatBoost, so the claim that the `+0.0022` gain is "real" is not established. The fold-to-fold CV ROC-AUC std for exp-0005 is `0.0058` (`metrics.json`).
- With nine (or more) evaluations and a test-ranked INDEX, the maximum test score is upward-selected; any future tuning or ablations would compound this.

**Exact fix**

1. Stop ranking experiments by test metrics. Rewrite `experiments/INDEX.md` to rank/select on OOF ROC-AUC (with a clearly separate, non-ranking "test diagnostic" column if retained). Remove "best ... test ROC-AUC" notes.
2. Treat the existing test set as already observed/used for selection. Report this explicitly in the audit and final report; do not use it to choose among models or hyperparameters. If a clean estimate is required, carve a fresh untouched holdout or use nested CV on development only.
3. Report all test deltas with paired group-bootstrap CIs and multiple-comparison caveats; soften "gain is real" language in `reports/exp-0005_ensemble_stack.md:65-71` unless supported by an interval.
4. If a test "once" rule is retained operationally, evaluate only one pre-registered final model after all selection on OOF/nested CV is complete, and log it.

---

### H-3 (High) — Pooled-OOF threshold selection reused for per-fold CV thresholded metrics

**Status:** Confirmed. This is evaluation leakage of labels across the same OOF rows, not model-training leakage.

**Evidence**

- `src/evaluation/metrics.py:53-73` (`find_f1_threshold`) picks the threshold that maximizes F1 on the supplied `(y_true, y_prob)`.
- `src/models/experiment_runner.py:228-238` selects one threshold on the **entire** pooled OOF prediction vector; `:240-264` then computes each fold's `accuracy`, `precision`, `recall`, `f1` using that same threshold on the same rows (`binary_metrics` at `src/evaluation/metrics.py:18-50`). `:349-360` stores those thresholded metrics as `cv_*_mean/std`.
- The same pattern is duplicated in:
  - `src/models/catboost_model.py:115-151` (threshold at 115-117; fold loop at 127-149);
  - `src/models/logistic_regression.py:163-199` (threshold at 163-165; fold loop at 175-197);
  - `src/models/ensemble_stack.py:281-309` (threshold at 281; fold loop at 289-306).
- The final test threshold is also taken from this pooled OOF (`experiment_runner.py:286`; `catboost_model.py:163`; `logistic_regression.py:211`; `ensemble_stack.py:318-322`). That is not test leakage by itself, but test F1/precision/recall inherit threshold instability from pooled OOF selection, and the same OOF predictions were used for model/candidate selection.

**Why it matters**

Every row's validation prediction contributes its label to choosing the threshold that is then scored on that same row. Per-fold F1/accuracy/precision/recall are therefore optimistically biased, and `cv_f1_mean` is not an honest estimate of thresholded performance. Threshold-free metrics (ROC-AUC, PR-AUC) are unaffected. The test metrics are evaluated at a development-chosen threshold (legitimate) but across many experiment test evaluations (H-2).

**Quantitative impact**

OOF F1 at the pooled-OOF threshold versus a fixed 0.5 threshold (`metrics.json` `oof.f1` vs `oof_fixed_0_5.f1`), and test F1 at the same two thresholds:

| Experiment | OOF F1 @selected | OOF F1 @0.5 | Δ OOF F1 | Test F1 @selected | Test F1 @0.5 | Δ test F1 | CV F1 mean (thresholded) |
|---|---:|---:|---:|---:|---:|---:|---:|
| exp-0001 | 0.783086 | 0.764334 | +0.018751 | 0.766002 | 0.762507 | +0.003495 | 0.783091 |
| exp-0002 | 0.832357 | 0.824561 | +0.007796 | 0.817966 | 0.812363 | +0.005603 | 0.832328 |
| exp-0003 | 0.835040 | 0.830397 | +0.004643 | 0.818073 | 0.816998 | +0.001074 | 0.835058 |
| exp-0004 | 0.833292 | 0.827788 | +0.005504 | 0.818246 | 0.818906 | -0.000659 | 0.833284 |
| exp-0005 | 0.836506 | 0.831848 | +0.004658 | 0.820700 | 0.818220 | +0.002480 | 0.836486 |
| exp-0006 | 0.771556 | 0.752797 | +0.018759 | 0.767349 | 0.751580 | +0.015769 | 0.771436 |
| exp-0007 | 0.834057 | 0.826839 | +0.007218 | 0.819611 | 0.813854 | +0.005757 | 0.834037 |
| exp-0008 | 0.810774 | 0.800849 | +0.009925 | 0.814093 | 0.809067 | +0.005026 | 0.810772 |
| exp-0009 | 0.779257 | 0.762596 | +0.016661 | 0.769652 | 0.755042 | +0.014610 | 0.779263 |

Key readings:

- The OOF "gain" is in-sample by construction (the threshold was picked to maximize F1 on those exact predictions), ranging from `+0.0046` to `+0.0188`.
- On test the gain is smaller and inconsistent: exp-0004 actually has **lower** test F1 at the OOF-selected threshold than at 0.5 (`-0.000659`); exp-0001 and exp-0002 gain only ~0.0035-0.0056. This is the signature of threshold overfitting.
- `cv_f1_mean` values in report tables are therefore not unbiased; e.g. exp-0005 reports CV F1 mean `0.8365` (`reports/exp-0005_ensemble_stack.md:30`) computed with the single threshold `0.442958` chosen on all folds.

**Exact fix**

1. For fold-level thresholded metrics, select the threshold using an inner CV / out-of-outer-fold subset (e.g., for outer fold k, pick the threshold on OOF predictions of folds ≠ k, then apply to fold k), or use a nested CV threshold procedure.
2. Alternatively, report threshold-dependent CV metrics only at a pre-specified fixed threshold (e.g., 0.5) and separately report the pooled-OOF threshold for the final test only; label metrics clearly.
3. Use the pooled-OOF threshold only once for the final frozen model's test evaluation; keep the fixed-0.5 and threshold-free metrics alongside.
4. Apply the same fix to all four runner/ensemble paths, because CatBoost and logistic regression duplicate this logic outside `experiment_runner.py`.

---

### M-1 (Medium) — Ensemble stacker cross-fold contamination and 14-candidate OOF selection

**Status:** Confirmed in code; **latent** for the committed selected model because `mean_prob_cat_lgb` has no fitted stacker. The stacker candidate metrics in `candidate_comparison.csv` are optimistic.

**Evidence**

- `src/models/ensemble_stack.py:120-140` (`_cross_fit_stacker`) fits the meta-model for validation fold k on rows with `folds != k`, using base-model OOF probabilities as features.
- Those base OOF features for rows in fold j ≠ k were produced by base models trained on all folds except j — which **includes fold k**. Therefore the stacker's training features encode information from base models that saw fold k's labels. This is the standard stacker cross-fitting leak.
- `_candidate_oof` (`:143-167`) applies this to logistic-prob/logit candidates; `_candidate_test` (`:170-202`) fits the final stacker on all development OOF features and applies it to test base predictions.
- `run_experiment` evaluates all 14 candidates (`:242-278`) on the same pooled OOF, sorts by `roc_auc`/`pr_auc` (`:269-277`), picks the top candidate (`:278`), and then applies the pooled-OOF threshold to the selected candidate's OOF (`:281-309`).
- The selected candidate is `mean_prob_cat_lgb`, an unfitted average (`candidate_comparison.csv` top row), so the final ensemble's OOF is not directly produced by the contaminated stacker. Its own candidate selection, however, was made in a comparison where stacker candidates had optimistic OOF scores.
- `classification/experiments/exp-0005_ensemble_stack/notes.md` ("Limitations and next steps") acknowledges that base OOF predictions come from the same folds and meta-level estimates can be "slightly optimistic", but `reports/leakage_audit.md` does not mention this as a leakage/residual issue.

**Quantitative impact**

Top candidates from `classification/experiments/exp-0005_ensemble_stack/candidate_comparison.csv`:

| Candidate | Type | Models | OOF ROC-AUC | Δ vs top | OOF F1 |
|---|---|---|---:|---:|---:|
| `mean_prob_cat_lgb` | mean_prob | catboost+lightgbm | 0.943926078 | — | 0.836506099 |
| `mean_logit_cat_lgb` | mean_logit | catboost+lightgbm | 0.943845032 | 0.000081046 | 0.836608212 |
| `logistic_logit_cat_lgb_xgb` | logistic_logit | catboost+lightgbm+xgboost | 0.943769911 | 0.000156167 | 0.837027655 |
| `logistic_logit_all4` | logistic_logit | logistic_regression+catboost+lightgbm+xgboost | 0.943747994 | 0.000178084 | 0.836693084 |
| `logistic_prob_cat_lgb_xgb` | logistic_prob | catboost+lightgbm+xgboost | 0.943623255 | 0.000302823 | 0.836419970 |

- The top candidate leads the second by only `0.000081` ROC-AUC and leads the best stacker candidate (`logistic_logit_cat_lgb_xgb`) by `0.000156` — well within fold/test noise. Honest nested stacking could change the selected candidate.
- All 14 candidates span only `0.943926` down to `0.940888` (`candidate_comparison.csv`).
- Candidate selection itself (max over 14 correlated candidates on the same OOF) is an additional selection bias not quantified in the report.

**Exact fix**

1. Generate meta-features with nested cross-fitting: for each outer fold k, re-fit each base model inside inner folds on the outer-training portion, so the stacker's training features for outer fold k never come from a base model trained on fold k. This is expensive but is the only clean stacking OOF.
2. Simpler immediate option: restrict the shipped ensemble to unfitted averages (`mean_prob`/`mean_logit`) and still use nested/outer-fold selection to compare candidates.
3. Select candidates with a nested CV protocol; report bootstrap CIs for the top-candidate deltas; do not describe near-tied candidate selection as a clear winner.
4. Document the stacker limitation in `reports/leakage_audit.md` under residual risks.

---

### M-2 (Medium) — Optuna tuning on the same 10 CV folds, with unfingerprinted study reuse

**Status:** Latent — no tuned experiment appears in `experiments/INDEX.md:3-13` or the committed experiment directories (only exp-0001 through exp-0009). The code path exists and is documented in the README as the intended workflow.

**Evidence**

- `src/tuning/search.py:188-227` (`cross_validate`) evaluates each trial with the same `folds` array from the development set; `:207-211` fits and predicts per fold.
- `src/tuning/search.py:280-297` returns `mean_fold_auc` as the trial objective; `:325-330` optimizes over 60 trials for logistic/LightGBM/XGBoost and 30 for CatBoost (`DEFAULT_TRIALS`, `:27-32`).
- `:338-360` writes the best trial's `mean_fold_auc` and fold AUCs to `best_params.json`; these are the same folds that a tuned experiment would later report as CV (frozen config via `src/tuning/freeze.py:35-80`).
- `:305-322` uses a fixed `study.db` path per model with `study_name=f"{model}_{SELECTION_METRIC}"` and `load_if_exists=True`; there is no data hash, split digest, config hash, or search-space version in the study key. `--fresh` only deletes storage if explicitly requested (`:306-307`).
- The audit `reports/leakage_audit.md:63-64` notes that tuning reuses the same folds and never touches test, but presents this as a control rather than flagging the winner's-curse/selection-bias issue.
- Test is not touched by `search.py`; the risk is that a tuned model's reported CV will be optimistic, and selecting/fixing hyperparameters on the same folds used for comparison overstates performance.

**Quantitative impact**

No tuned experiment metrics are committed, so no measured gap is available. By design, the reported `best_value` (mean fold ROC-AUC) is the maximum of 30-60 trials evaluated on the exact folds later reported as CV, so it is upward-biased relative to an unbiased estimate. The selection gap cannot be computed without re-running trials/artifacts.

**Exact fix**

1. Use nested CV (inner folds for hyperparameter selection, outer folds for reporting) or a separate tuning holdout carved from development; if neither is feasible, clearly label the tuned CV as selection-contaminated and do not use it for final model ranking without an unbiased estimate.
2. Include a fingerprint of data (e.g., `split_v2_sha256.txt` / data hash), config, fold assignments, search space, and seed in the Optuna study name or metadata; refuse to append trials when the fingerprint changes. Set `load_if_exists=False` unless resuming the same fingerprint.
3. Persist the fingerprint in `freeze.py`'s tuned config and tuning audit trail; validate it when running the tuned experiment.
4. Update `reports/leakage_audit.md:63-64` to describe this as a selection-bias risk requiring nested CV/holdout.

---

### M-3 (Medium) — Missing split/data integrity guards in runners and ensemble

**Status:** Confirmed. Latent risk of silently using stale or misaligned prediction artifacts.

**Evidence**

- `src/models/experiment_runner.py:170-183` checks only that the configured `cv_column` exists and that its unique values equal `0..cv_folds-1`. It does not verify:
  - that development rows have `split == development` and test rows have `split == test`;
  - that development and test are row-index-disjoint and group-disjoint;
  - that config `data.drop_columns` matches the split config's drop columns;
  - that the development/test CSVs match the committed `split_v2_sha256.txt` digest.
- `load_development`/`load_test` simply read paths from config (`src/preprocessing/build.py:50-57`).
- `src/models/ensemble_stack.py:46-90` (`_load_base_predictions`) checks base OOF/test frames against each other on `row_index`, `group_id`, `y_true`, and `cv_fold`. It never checks them against the current `development.csv`/`test.csv`, the split digest, or the base experiment configs/feature sets. If any base artifact came from a stale split, a different drop-column list, or a pre-normalization run with matching mutual alignment, the ensemble would silently blend it.
- `configs/classification/ensemble_stack.yaml:13-17` defines `data` with only paths/target/cv_column; unlike single-model configs it has no `metadata_columns` or `drop_columns` and is not passed through `validate_config` (ensemble consumes predictions, not raw features, but this means the config cannot self-check expected schema).

**Why it matters**

The committed artifacts appear internally consistent (the reports and base notes claim alignment), but the pipeline has no hard guard against an old split artifact or a changed config. A stale base prediction is an evaluation leak in practice: it can mix predictions trained with a different split or leakage-column set. This is especially relevant because several experiments were re-run after the normalization change (`docs/decisions/0005-categorical-normalization.md:71-89`) and older notes remain in experiment folders.

**Exact fix**

1. Record a data/split fingerprint (e.g., the SHA-256 in `classification/artifacts/splits/split_v2_sha256.txt` plus CSV hashes and feature/drop list) in every experiment's metrics/meta and base prediction metadata.
2. In `experiment_runner`/`catboost_model`/`logistic_regression`/`reduced_model`, assert:
   - development `split` values are all the development label; test values all test label;
   - row_index/group_id sets are disjoint across development/test and group overlap is zero;
   - config `drop_columns` equals the split config list;
   - expected split digest matches the committed digest.
3. In `ensemble_stack._load_base_predictions`, assert each base frame matches the current development/test row_index, group_id, cv_fold, and y_true (and split digest recorded with the base artifacts); reject mismatches.
4. Add tests for mismatched/stale artifacts and missing split columns.

---

### M-4 (Medium) — Allowlist-by-exclusion in output CSVs and group key

**Status:** Confirmed. Current configs happen to exclude the four known leakage columns, so current committed model CSVs are not known to contain them; the structure is fragile.

**Evidence**

- `src/data/cv.py:238-256` (`build_output_frames`) copies **every** column in the raw frame except `config["drop_columns"]`:
  - line 241: `drop_columns = list(config["drop_columns"])`
  - line 242: `feature_columns = [column for column in df.columns if column not in drop_columns]`
  - lines 243-249 concatenate metadata + all remaining columns into development/test outputs.
- Therefore any new raw column (an identifier, a post-confirmation field, a derived outcome field) automatically flows into `development.csv` and `test.csv` and is available to every model config unless separately listed in `drop_columns` and excluded from features. `validate_config` (`src/preprocessing/build.py:24-47`) only stops a column if it is listed in `drop_columns`/metadata or is the target; it cannot know an unlisted column is leaky.
- `src/data/split.py:38-53` (`build_group_key`) similarly drops only the target and `config["drop_columns"]` and builds the group key from all remaining columns. If a processed frame containing `row_index`/`group_id`/`split`/`cv_fold` were ever passed to `build_split`/`build_development_cv`, those metadata columns would enter the group key; `row_index` alone would make every row its own group and defeat duplicate grouping. The split v2 config has no `metadata_columns` key to exclude them (`configs/splits/split_v2.yaml`).
- Currently all current single-model configs list the four known leakage columns in `drop_columns` (e.g., `configs/classification/logreg_baseline.yaml:23-27`, `lightgbm_baseline.yaml:23-27`, `xgboost_baseline.yaml:23-27`) and `split_v2.yaml:4-8` lists the same four. But the safeguard is exclusion-by-name, not an explicit feature schema.

**Exact fix**

1. Define one canonical schema for model-ready outputs: metadata columns + target + explicit `features.numeric` + `features.categorical`. Generate CSV outputs from that allowlist and assert no unexpected columns are present or missing.
2. Build the group key from the normalized feature frame (`normalize_categoricals` on the explicit feature list), not from "all columns minus drop/target", or explicitly exclude metadata columns too.
3. Add a test that injects an extra raw column and asserts it does not reach model-ready feature frames unless explicitly declared.
4. Re-run schema/leakage audit whenever the raw schema changes (`reports/leakage_audit.md:95-98` notes this need but the code does not enforce it).

---

### L-1 (Low) — Audit coverage and path-specific "Unknown" claims

**Status:** Confirmed.

**Evidence**

- `src/data/audit.py:302-303` audits `prepare_xy` only (`X_development, _ = prepare_xy(...)`, `X_test, _ = prepare_xy(...)`). It does not call `prepare_native_categorical_xy` or `prepare_catboost_xy`, so the "Prepared categorical state (after `prepare_xy`)" and "Violations: None. Model matrices contain no padding..." claims (`reports/preprocessing_audit.md:21-41,76-78`) do not cover the actual native/CatBoost model inputs built at `src/preprocessing/build.py:83-124`.
- `raw_categorical_profile` and `prepared_categorical_profile` combine/read the test set to list test-only levels (`src/data/audit.py:44-69,72-103`); this is reporting-only (not used for fitting), but it is a test-feature peek in the audit and the report heading says these levels are "mapped to `Unknown` at prediction" (`reports/preprocessing_audit.md:37-41`).
- That statement is path-dependent:
  - Native LightGBM/XGBoost: unseen test categories are explicitly mapped to the fill value `Unknown` when using saved categories (`src/preprocessing/build.py:109-114`; `src/inference/predict.py:155-160`). The test at `tests/test_normalization.py:134-149` covers only this path.
  - Logistic/reduced one-hot: `OneHotEncoder(handle_unknown="ignore")` with `min_frequency=20` (`configs/classification/logreg_baseline.yaml:61-63`; `src/preprocessing/build.py:156-162`) ignores unseen levels (all-zero indicator), it does not map them to `Unknown`.
  - CatBoost: unseen categories are handled internally by CatBoost after string filling; there is no explicit map to `Unknown` in the pipeline.
- `reports/leakage_audit.md:76` therefore overstates the normalization/unseen-level invariant across paths.
- The audit report's "Violations" check also includes only padding/`NULL`/missing and feature/leakage overlap (`src/data/audit.py:154-188`); it does not check category-vocabulary provenance, threshold selection, or split identity.

**Exact fix**

1. Extend `audit.py` to run each preparation path (`prepare_xy`, `prepare_catboost_xy`, `prepare_native_categorical_xy`) and verify the actual matrices/dtypes/category sets; compute development-only statistics and list test-only levels in a clearly separate diagnostic section.
2. Correct the "mapped to `Unknown`" wording per model path (or implement a uniform policy if desired) and reference the path-specific behavior.
3. Add path-specific tests for logistic one-hot unseen levels (currently only native is tested) and CatBoost unseen levels.

---

### L-2 (Low) — Inference/serving reproducibility gaps and label dependency

**Status:** Confirmed; operational/reproducibility risk rather than label leakage into the committed test metrics.

**Evidence**

- `src/inference/predict.py:95-98` requires `model.joblib`. However:
  - `src/models/catboost_model.py:170` saves only `model.cbm`; CatBoost experiments (exp-0002, and any future tuned CatBoost) cannot be loaded by `CancellationPredictor` or the GUI.
  - `src/models/ensemble_stack.py:350-351` saves `stacker.joblib` only when the selected candidate is a logistic stacker; the selected `mean_prob_cat_lgb` has no saved model file. There is no `model.joblib` for exp-0005.
  - `src/inference/gui.py:38,55` only lists experiments that have `model.joblib`, so CatBoost and exp-0005 are absent from the GUI.
  - The README's "Every run saves `model.joblib`" claim is false for those paths, and its inference example references `exp-0013_catboost_tuned` / `exp-0011_lightgbm_tuned`, which do not exist in the committed experiments.
- `src/inference/predict.py:1-6` claims the saved model + config is enough to rebuild exact inference; actually `src/inference/predict.py:44-62,112-128,153-160` reads the development CSV (including the target column `IsCanceled`) and recomputes the category vocabulary at prediction time. If development data changes or is unavailable, native-model inference silently changes or fails. The docstring at `:49-51` explicitly relies on `prepare_native_categorical_xy` learning the vocabulary from the development frame.

**Exact fix**

1. Persist the fitted category vocabulary/encoder, feature schema, and selected threshold with each model artifact; load them in `CancellationPredictor` instead of reading the development CSV.
2. Add a CatBoost loader (`.cbm`) and an ensemble artifact/loader (save the selected ensemble config/candidate or a serving function), or document clearly that only logistic/GBDT joblib models are servable.
3. Stop reading a labeled development frame during inference; accept only inference features and the persisted schema.
4. Fix the README claims/examples to match actual artifact types and committed experiment IDs.

---

### L-3 (Low) — Documentation and report drift

**Status:** Confirmed.

**Evidence**

- `reports/split_v2_summary.md:50-51` contains absolute Windows paths from another machine (`C:\Users\PC\Desktop\ML classification\Overbook\classification\data\processed\split_v2\...`), produced by `src/data/cv.py:355-356` writing resolved absolute paths.
- `src/data/split.py:283-285` defaults to `classification/configs/splits/split_v1.yaml` even though split_v1 is superseded by 0004 and the README states split_v2 is active. Running `python -m src.data.split` without `--config` would regenerate the old protocol; the v2 pipeline is `src.data.cv` (defaults to `split_v2.yaml` at `src/data/cv.py:373-375`).
- Stale committed experiment notes versus current artifacts: e.g. `experiments/exp-0001_logreg_baseline/notes.md` reports threshold `0.351426`, test F1 `0.7683`, and says literal `NULL` is kept as its own category, while current `metrics.json`/`exp-0001_logreg_baseline.md:7,38` report threshold `0.366691` and test F1 `0.7660`, and normalization maps `NULL` to `Unknown`. `exp-0002`, `exp-0003`, `exp-0004` notes similarly predate the normalization re-run recorded in `docs/decisions/0005-categorical-normalization.md:71-89`.
- `reports/exp-0005_ensemble_stack.md:63-71` describes the test gain as "real" without a committed CI, while the companion notes acknowledge meta-level estimates may be optimistic. `reports/leakage_audit.md:53-57,60-64,76` has the inaccuracies detailed in the comparison section below.
- `reports/exp-0005_ensemble_stack.md:65-71` and `reports/exp-0001_logreg_baseline.md:67-75` embed cross-experiment test comparisons that are now affected by H-2.

**Exact fix**

1. Regenerate experiment notes/reports from `metrics.json` or update them to the final normalized runs; mark old notes clearly as historical if retained.
2. Write paths relative to the repository in `cv.py` reports (or omit machine paths); regenerate `split_v2_summary.md`.
3. Change the `split.py` default to `split_v2.yaml` or remove the legacy `main` behavior in favor of `src.data.cv`.
4. Update README and `reports/leakage_audit.md` for actual model artifacts, unseen-level behavior per path, tuning/test-reuse/threshold caveats.

---

### L-4 (Low / informational) — Unverified claims and residual risks

**Status:** Cannot be independently verified in this checkout.

**Evidence / notes**

- No raw `H2.csv`, processed CSVs, or artifacts are present. The exact measured exclusion evidence in `reports/leakage_audit.md:14-19` (e.g., `ReservationStatus` collinearity counts, `BookingChanges` single-feature ROC-AUC 0.433) could not be recomputed. The code does exclude those four columns from current classifier configs, which is the relevant structural control, but the data measurements remain historical claims.
- `tests/test_split_reproducible.py:19-20,30-32` skips without raw/processed data; the verification table in `reports/leakage_audit.md:71-77` therefore cannot be reproduced in this checkout.
- Historical feature provenance: `PreviousCancellations`, `PreviousBookingsNotCanceled`, `IsRepeatedGuest`, and `DaysInWaitingList` are justified only by semantic timing arguments in `reports/leakage_audit.md:29-33`; the raw data-generation process that guarantees these counts exclude the current booking's outcome is not documented in code or verified here. This is a residual risk, not a confirmed leak.
- Raw schema is not allowlisted (M-4), so additional raw columns (if any) would flow into group keys and model-ready CSVs by default; without the raw CSV I cannot verify how many columns `H2.csv` has beyond the listed features/metadata/target/four leakage columns.
- `reports/leakage_audit.md:85-98` near-duplicate, temporal-drift, label-noise, and post-confirmation-edit risks remain valid; the mixed-label group count in the committed audit is 177 groups / 1,559 rows (`reports/preprocessing_audit.md:63-70`).
- `pca_report.py:51-69` fits the preprocessor/PCA on full development for the explained-variance figure only; no model consumes it (consistent with the stated exception). `src/evaluation/pca_sensitivity.py` sweeps component counts on the same 10 folds for a report-only justification check (`reports/pca_lda.md:240-307`); it is not used to select a shipped component count, but it is another same-fold OOF evaluation and should not be used for model selection.

---

## Comparison with Ali's `reports/leakage_audit.md`

| Ali audit claim | Code/report reality | Verdict |
|---|---|---|
| `:14-19` measured evidence for the four excluded columns | Code consistently drops the four columns in all current classifier configs and split config; data-level measurements cannot be reproduced here (no `H2.csv`) | Structurally consistent; measurements unverified here |
| `:44-52` group-disjoint split, duplicates kept | `split.py` and `cv.py` build group-disjoint splits; committed summary reports zero overlaps (`split_v2_summary.md:40-46`); tests skip without data | Consistent in code; not reproducible here |
| `:53-57` "Per-fold fitting... Nothing is fitted on the full development set or the test set, with one exception" | False for the native categorical vocabulary: `build.py:97-124,115-118` learns it on full development before CV for LightGBM/XGBoost and ensemble bases; `predict.py:44-62` recomputes it; `docs/decisions/0005-categorical-normalization.md:49-51` admits it is global | **Contradicted (H-1)** |
| `:58-59` no target-derived features, no pseudo-labelling, no feature selected by test performance | No target encoding/pseudo-labelling found; historical feature provenance unverified; test metrics used to rank experiments and reported as selection evidence (`INDEX.md:3-13`; `pca_lda.md:313-365`) | Partly consistent; test-use claim incomplete (H-2) |
| `:60-62` OOF-only selection; pooled-OOF threshold; test evaluated once per experiment | Threshold is selected on pooled OOF and then used to compute the same folds' metrics (H-3); nine experiments are evaluated and ranked on the same test set (H-2). Threshold is not fitted on test | **Partially false / incomplete** |
| `:63-64` tuning scores on same ten folds, never touches test | True that `search.py` never touches test; the same-fold selection bias and unfingerprinted study reuse are unflagged (M-2) | True but incomplete |
| `:65-67` row-local cleaning stateless | `normalize.py:20-43` is row-local; `prepare_xy` applies it once | Consistent |
| `:71-77` verification table results | Audit runs `prepare_xy` only (`audit.py:302-303`); unseen-to-Unknown test covers native path only; split reproducibility tests skip without raw/processed data (`test_split_reproducible.py:19-20,30-32`); `leakage_audit.md:76` overstates logistic behavior | **Overstated / not reproducible here (L-1, L-4)** |
| `:85-98` residual risks (near-duplicates, temporal drift, label noise, post-confirmation edits) | Valid, but omits global vocab, threshold reuse, test reuse, stacker cross-fitting, same-fold tuning, artifact alignment, schema exclusion, and historical-feature provenance | Valid but incomplete |
| Section 2 retained-feature timing (`:27-37`) | Semantic arguments only; code treats them as features; no raw generation provenance | Unverified historical/design risk |

**Bottom line on the existing audit:** it correctly identifies the four column-level exclusions and the stateless cleaning, and its split/group and per-fold one-hot/PCA/LDA descriptions match the code. It is wrong or materially incomplete on (1) the global native categorical vocabulary, (2) threshold reuse for per-fold metrics, (3) test reuse/ranking across experiments, (4) stacker cross-fitting, (5) same-fold tuning selection bias, (6) artifact/split alignment, and (7) the scope of the audit tool and unavailable verification tests.

---

## Quantitative summary tables

### Experiment metrics (from committed `metrics.json`)

| Experiment | OOF ROC-AUC | OOF F1 @selected | OOF F1 @0.5 | Test ROC-AUC | Test F1 @selected | Test F1 @0.5 | Selected threshold | CV ROC-AUC mean | CV F1 mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exp-0001 | 0.901236 | 0.783086 | 0.764334 | 0.890828 | 0.766002 | 0.762507 | 0.366691 | 0.901160 | 0.783091 |
| exp-0002 | 0.940377 | 0.832357 | 0.824561 | 0.935645 | 0.817966 | 0.812363 | 0.404496 | 0.940297 | 0.832328 |
| exp-0003 | 0.942189 | 0.835040 | 0.830397 | 0.933939 | 0.818073 | 0.816998 | 0.412802 | 0.942172 | 0.835058 |
| exp-0004 | 0.941070 | 0.833292 | 0.827788 | 0.935386 | 0.818246 | 0.818906 | 0.440941 | 0.941116 | 0.833284 |
| exp-0005 | 0.943926 | 0.836506 | 0.831848 | 0.937759 | 0.820700 | 0.818220 | 0.442958 | 0.943899 | 0.836486 |
| exp-0006 | 0.891146 | 0.771556 | 0.752797 | 0.886993 | 0.767349 | 0.751580 | 0.386461 | 0.891243 | 0.771436 |
| exp-0007 | 0.942010 | 0.834057 | 0.826839 | 0.934176 | 0.819611 | 0.813854 | 0.378838 | 0.942010 | 0.834037 |
| exp-0008 | 0.927804 | 0.810774 | 0.800849 | 0.927187 | 0.814093 | 0.809067 | 0.327472 | 0.927712 | 0.810772 |
| exp-0009 | 0.895833 | 0.779257 | 0.762596 | 0.891796 | 0.769652 | 0.755042 | 0.367637 | 0.895742 | 0.779263 |

### Ensemble candidate top rows (from `experiments/exp-0005_ensemble_stack/candidate_comparison.csv`)

| Candidate | Type | OOF ROC-AUC | Δ vs top | OOF F1 |
|---|---|---:|---:|---:|
| `mean_prob_cat_lgb` | mean_prob | 0.943926078 | — | 0.836506099 |
| `mean_logit_cat_lgb` | mean_logit | 0.943845032 | 0.000081046 | 0.836608212 |
| `logistic_logit_cat_lgb_xgb` | logistic_logit | 0.943769911 | 0.000156167 | 0.837027655 |
| `logistic_logit_all4` | logistic_logit | 0.943747994 | 0.000178084 | 0.836693084 |
| `logistic_prob_cat_lgb_xgb` | logistic_prob | 0.943623255 | 0.000302823 | 0.836419970 |

---

## Prioritized fix checklist

1. **H-1:** Move native categorical vocabulary into per-fold fitting and persist it with the final model; re-run GBDT/ensemble experiments.
2. **H-2:** Remove test ranking from `INDEX.md` and reports; treat test as already used; select only on OOF/nested CV; add bootstrap CIs and caveats.
3. **H-3:** Use inner-fold threshold selection or report fixed-threshold/threshold-free metrics for CV; reserve pooled-OOF threshold for the final test only; patch all runner paths.
4. **M-1:** Use nested cross-fitting for meta-stackers or ship only unfitted averages; compare candidates with nested CV and CIs.
5. **M-2:** Nested CV or tuning holdout; fingerprint data/split/config in Optuna study identity and frozen configs.
6. **M-3:** Add split/digest/data alignment assertions in runners, ensemble, and inference; reject stale base artifacts.
7. **M-4:** Replace exclusion-based output/grouping with an explicit feature allowlist; add schema tests.
8. **L-1:** Extend audit tool to all prep paths; compute dev-only stats; fix unseen-level wording/tests; regenerate audit reports.
9. **L-2:** Persist vocabulary/encoder/schema with model artifacts; support CatBoost/ensemble serving or document limitation; stop loading labels at inference.
10. **L-3/L-4:** Regenerate stale notes/reports, make paths relative, default split CLI to v2, update README and `leakage_audit.md`, and document all unverified historical/raw-data risks.
