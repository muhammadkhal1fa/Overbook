> Historical: the classification pipeline is consolidated into `classification/{data,models,run,report,serve}.py` - see `classification/README.md`.

# Brute-force classification experiment system

Scope: repeatable, wide model Ã— preprocessing Ã— fold search on the City Hotel (H2) `IsCanceled` binary label. Research behind the registry is in `../research/model-landscape.md`.

## Data and holdout rule

Development data and holdout come **only** from the existing cleaning pipeline:

```sh
python classification/data_cleaning/run_cleaning.py --input "F:/Notes/Projects/BUILD_ARTIFACT/cse382-hotel-ml/data/H2.csv" --outdir data/processed --target IsCanceled
```

`--target IsCanceled` is required: without it the cleaner auto-detects `ReservationStatus` as the target. The cleaner's line `blocker: No cancellation label source columns found in the input` is benign because `IsCanceled` is already present as a real label. It writes `data/processed/train.csv` (42,064 rows), a read-only `data/processed/holdout.csv` (10,516 rows) and `data/processed/holdout.lock.json` with a SHA-256 record. Never recompute preprocessing on the full dataset, never copy `H2.csv` into the repo, and never read the holdout during model selection.

The experiment matrix reads `data/processed/train.csv` only. Feature selection drops `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `Company`, `IsCanceled` as a feature and row ids (`models.BANNED_COLUMNS`). The holdout is touched only by `holdout_audit.py --confirm-final`.

## Exact commands

Run from the repo root (`F:/Notes/Projects/GENERAL/Overbook`):

```sh
python classification/experiments/run_matrix.py --help
python classification/experiments/report.py --help
python classification/experiments/holdout_audit.py --help

python classification/experiments/run_matrix.py --smoke
python classification/experiments/report.py

python classification/experiments/run_matrix.py --family linear --family bagging --max-trials 12
python classification/experiments/run_matrix.py --variant logreg_l2_balanced --variant histgb_plain --folds 5 --seed 7
python classification/experiments/report.py --top 30
```

`--smoke` draws 3,000 deterministic development rows, uses 2 folds and runs four representative variants (linear, bagging, boosting, MLP). The default full run uses all registered variants, 3 stratified folds and all development rows. Optional variants (XGBoost, LightGBM, CatBoost) are registered but logged as `skipped` with the missing package name until installed; `report.py` surfaces them rather than dropping them.

Single final audit, only after the winner is chosen:

```sh
python classification/experiments/holdout_audit.py --confirm-final
```

Without `--confirm-final` this script refuses with exit code 2. It also aborts if the holdout SHA-256 no longer matches the lock. The decision threshold is fixed at 0.5; no threshold tuning happens on the holdout.

## File layout

```text
classification/experiments/
  models.py          variant registry, preprocessing variants (including cross-fitted target encoding), sklearn Pipeline factory
  run_matrix.py      variant x fold runner, JSONL trial log, last_run_metrics.md
  tune.py            RandomizedSearchCV hyperparameter search for the histgb family (dev CV only)
  threshold_sweep.py threshold sweep and business translation over dev out-of-fold predictions
  report.py          leaderboard.csv, leaderboard.md, failures.csv
  holdout_audit.py   final-only holdout evaluation, curves, permutation importance
  README.md          this file
  results/           gitignored
    matrix_manifest.json   data hash, versions, fold count, variant list, trial counts
    trials.jsonl           one JSON record per trial (seed, config, fold metrics, wall time, artifacts)
    trials/<trial_id>.json same record, one file per trial
    predictions/<trial_id>.npz  y_true and probabilities for each validation fold
    models/<trial_id>.joblib    present only with --save-models
    last_run_metrics.md        per-trial metrics table from the last matrix run
    leaderboard.csv / .md       variant ranking by mean fold ROC-AUC
    failures.csv                every failed/skipped/missing trial with its error
    final_audit/                final_audit.json, holdout_roc.png, holdout_pr.png, permutation_importance.csv
```

`data/processed/` and `classification/experiments/results/` are gitignored. Nothing in these scripts writes to another worktree.

## Adding a variant

1. Add a builder function in `models.py` returning an unfitted sklearn-compatible estimator with `predict_proba`.
2. Append a `Variant(name, family, preprocessing, description, builder, requires=())` to `VARIANTS`; use an existing `PREPROCESSINGS` name or add a new branch in `build_preprocessor`.
3. Check with `python classification/experiments/run_matrix.py --variant <name> --smoke --max-trials 2`.
4. Update `../research/model-landscape.md` if the new family or dependency was not covered there.

Calibration variants wrap the base estimator in `CalibratedClassifierCV` with `cv=3`, so calibration is fitted strictly inside each outer training fold. Tree models use `ordinal` preprocessing and HistGradientBoosting receives the resulting category-column indices explicitly; linear models and MLPs use one-hot variants with scaling.

## Measurement caveat: plain CV, not nested or repeated

Every number in `leaderboard.md` and `results/compare/leaderboard.md` is a **plain 5-fold
cross-validation** estimate at a single split seed (42, or the seed shown in the row). Three
consequences, which must be stated whenever a "winner" is chosen:

- **Tuned variants are optimistically biased.** When hyperparameters (`histgb_tuned`) or a
  threshold are selected on the same folds that are reported, the reported score is the maximum
  over many trials, not an unbiased estimate. The bias grows with the number of trials: a
  48-trial search moves the selected score upward by roughly the search's own selection noise,
  which here is the same order as the 0.0042 fold standard deviation.
- **Single-seed folds make differences inside one fold std unreadable.** `histgb_plain`,
  `lgbm_tuned`, `catboost_tuned` and `xgb_tuned` sit within ~0.004 of each other, so the current
  ranking cannot separate them. Only a mean over several seeds (as in the 3-seed runs recorded
  earlier) makes a 0.002-0.004 gap meaningful.
- **Hyperparameter selection inside the fold is required for a clean estimate.** Tuning on the
  full development set and then scoring the same set with those parameters (`tune.py` followed
  by `run_matrix.py`) reuses the data twice.

What honest measurement would require, if it is ever worth the CPU:

1. **Nested CV** â€” outer 5-fold split for evaluation, inner 3-fold `RandomizedSearchCV` refit
   inside each outer training fold, so the reported score never sees the rows used to pick the
   parameters. This costs about `inner_trials x inner_folds x outer_folds` fits (48 x 3 x 5 =
   720 fits for the histgb search above) and must be a separate script, not a change to
   `run_matrix.py`.
2. **Repeated CV across seeds** â€” at least 3-5 seeds x 5 folds, reporting mean and std, which is
   already the format the earlier 3-seed runs used (`--seeds 42,7,2026`).
3. **A frozen report rule** â€” adopt a change only when the nested-CV mean exceeds the incumbent
   by more than the fold std and Brier/log loss do not regress.

This is a flag, not a rewrite: `run_matrix.py` and `report.py` still produce plain CV rankings,
and the holdout stays single-use (already scored at 0.8854). Treat any plain-CV gap under
~0.004 in this report as noise.

## Interpreting results

`rank` orders complete (`OK`) variants by mean fold ROC-AUC, descending. PR-AUC is the second ranking signal when AUCs are close; F1 at threshold 0.5, Brier score and log loss expose probability quality. `roc_auc_std` shows fold instability â€” a variant with slightly lower AUC but much lower std is often the safer pick. `folds_ok`, `folds_failed`, `folds_skipped` and `failures.csv` must be checked before trusting a ranking: a variant with incomplete folds is labelled `INCOMPLETE` and placed below complete ones, never silently averaged away.

This project is deliberately brute-force: prefer breadth of variants and repeatable trials over tuning one champion. The final holdout audit is the only place the 20% holdout is scored, and it is single-use by convention â€” record its result and do not iterate on it.

