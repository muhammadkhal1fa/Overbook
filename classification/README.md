# classification — Canonical Task B Pipeline (City Hotel H2)

Core modules in `classification/`:

| module | role | subcommands |
|---|---|---|
| `schema.py` | single source of truth: 24 pre-booking fields, 9-column leakage firewall, `fine_group_key`, `coarse_group_key` | — |
| `data.py` | inspect, normalise, drop impossible PMS glitches, leakage audit, 80/20 coarse-grouped split, SHA-256 holdout lock | `prepare` `inspect` `leakage` `clean` `split` `pipeline-spec` |
| `features.py` | `BookingFeatureEngineer` (24 raw -> 50 engineered), `RareCategoryGrouper`, `CoarseGroupTargetEncoder`, 5 preprocessing branches (`native_cat`, `catboost_cat`, `tree_target_enc`, `linear_neural`, `linear_unsupervised`) | — |
| `models.py` | 4-family / 12-variant registry (`logreg`, `rf`, `lgbm`, `catboost`, `xgboost`, `mlp` baseline + tuned) + representation axis (`raw`, `dense_control`, `pca`, `lda`) | — |
| `run.py` | matrix, multivariate-TPE+MedianPruner SQLite tuning, unsupervised PCA/LDA + dense control, feature ablation, dedup ablation, temporal drift, OOF ensemble, 2,000-draw paired coarse-block bootstrap, calibration/cost sweep, single holdout audit | `matrix` `tune` `dimreduce` `feature-ablation` `dedup-ablation` `temporal-check` `ensemble` `bootstrap` `sweep` `audit` |
| `report.py` | leaderboard, multi-dir compare, PCA/LDA summary, full markdown report | `leaderboard` `compare` `dimreduce` `write-report` |
| `serve.py` | train / save / load / predict the served classifier with `manifest.json` + SHA-256 + exact OOF F1 threshold + leakage guard | `train` `predict` |
| `gui.py` | self-contained Tkinter single-booking predictor over any saved `serve.py` `.joblib` artifact | — |

`tests/` holds the automated test suite (`python -m pytest classification/tests -q`).

## Exact commands

```sh
# 1. Prepare canonical dataset (keeps all valid room rows; drops only ~0.23% impossible PMS glitches)
python classification/data.py prepare --input /path/to/H2.csv --outdir data/processed --target IsCanceled

# 2. Verify raw-24 vs +engineered ablation on dev folds
python classification/run.py feature-ablation --data data/processed/train.csv --folds 5 --seed 42

# 3. Hyperparameter tuning (Optuna TPE, 5-fold coarse-grouped CV on dev only)
python classification/run.py tune --data data/processed/train.csv --out classification/experiments/results/taskb/tuning

# 4. Baseline vs tuned matrix (8 variants x 3 seeds x 5 coarse-grouped folds)
python classification/run.py matrix --data data/processed/train.csv --out classification/experiments/results/taskb --folds 5 --seeds 42,7,2026

# 5. Strictly unsupervised PCA/LDA study, duplicate ablation, temporal drift check, calibration & cost sweep
python classification/run.py dimreduce --data data/processed/train.csv --out classification/experiments/results/taskb/dimreduce
python classification/run.py dedup-ablation --data-dir data/processed --out classification/experiments/results/taskb/dedup_ablation
python classification/run.py temporal-check --data data/processed/train.csv --out classification/experiments/results/taskb/temporal_check
python classification/run.py sweep --results classification/experiments/results/taskb --out classification/experiments/results/taskb/sweep --champion lgbm_tuned

# 6. Single final holdout audit (verifies SHA-256 lock; refuses re-run without --force-overwrite)
python classification/run.py audit --confirm-final --results classification/experiments/results/taskb --variant lgbm_tuned --threshold 0.45

# 7. Serve (train on train.csv only, predict on 24 pre-booking fields; never retrains at predict time)
python classification/serve.py train --data data/processed/train.csv --variant lgbm_tuned --threshold 0.45
python classification/serve.py predict --artifact classification/artifacts/lgbm_tuned.joblib --input bookings.csv
```

Or run the entire resumable pipeline end-to-end:

```sh
python -u classification/experiments/taskb_pipeline.py
```

## Rules & Invariants

- **Prediction point:** the instant the guest clicks **Book Now**. Nine columns (`ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `ArrivalDateWeekNumber`, `Company`, `IsCanceled`, `SourceRowNumber`) are banned by `classification/schema.py` and rejected at prepare, experiment, and inference time.
- **Data cleaning:** drops only impossible PMS glitches (`TotalGuests == 0`, `Babies > 4`, `ADR > 1000`, `ADR < 0`). Keeps `ADR == 0` (`IsZeroADR`), keeps adjoining kids-only rooms (`IsNoAdultWithKids`), and keeps all valid room rows (no deduplication in `prepare`).
- **Leakage-free preprocessing:** `RareCategoryGrouper` keeps `"Missing"` separate from `"__OTHER__"` per fold; `CoarseGroupTargetEncoder` uses coarse-grouped internal `StratifiedGroupKFold` (zero twin/sibling target leakage); PCA and LDA strictly use `linear_unsupervised` (zero target encoding).
- **Single-use holdout:** `data/processed/holdout.csv` is read-only and SHA-256 locked in `holdout.lock.json`, read only once by `run.py audit --confirm-final`.
- **Artifacts notice:** Older `.joblib` files committed under `classification/artifacts/` (`histgb_plain.joblib`, `logistic_classifier.joblib`) are phase-1 historical artifacts; re-run `serve.py train` on prepared `data/processed/train.csv` to produce a current `lgbm_tuned.joblib` and updated `manifest.json`.
- **Measurement caveat:** Hyperparameter tuning selects parameters on development CV folds (non-nested CV). Treat small CV gaps inside fold std as noise, prefer 3-seed paired comparisons and triple views (`row_weighted`, `block_uniform`, `singleton_only`), and rely on the single untouched holdout read for final unbiased evaluation.
