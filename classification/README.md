# classification — Simplified Task B Pipeline (`Merged-Classification`, City Hotel H2)

Clean, discussion-proof 5-step pipeline: **2 preprocessing branches (zero Target Encoding)** and **4 tabular models (`LogisticRegression`, `RandomForest`, `LightGBM`, `XGBoost`)**, each baseline + Optuna-tuned.

| module | role |
|---|---|
| `schema.py` | Single source of truth: 24 pre-booking fields, 9-column leakage firewall, `fine_group_key`, `coarse_group_key` |
| `data.py` | Clean whitespace/nulls, drop 170 impossible PMS glitches, enforce leakage firewall, 80/20 coarse-grouped split + SHA-256 holdout lock |
| `features.py` | `BookingFeatureEngineer` (24 raw -> 50 engineered) + **2 strictly unsupervised per-fold branches**: `native_cat` & `scaled_ohe` |
| `models.py` | 4-model / 8-variant registry (`logreg`, `rf`, `lgbm`, `xgboost` baseline + tuned) + representation axis (`raw`, `dense_control`, `pca`, `lda`) |
| `run.py` | `matrix`, `tune` (multivariate TPE + MedianPruner + fingerprinted SQLite), `dimreduce`, `sweep`, `audit`, plus optional appendix checks (`feature-ablation`, `dedup-ablation`, `temporal-check`, `ensemble`, `bootstrap`) |
| `report.py` | `leaderboard`, `compare`, `dimreduce`, `write-report` |
| `serve.py` & `gui.py` | Self-contained `.joblib` + `manifest.json` serving + Tkinter single-booking demo GUI |

## The 5 Core Steps

```sh
# 1. Prepare data (keeps all 79,160 valid room rows; drops only 170 impossible typos; SHA-256 locks holdout)
python classification/data.py prepare --input /path/to/H2.csv --outdir data/processed --target IsCanceled

# 2. Tune & evaluate 4 models (baseline vs tuned on 5-fold coarse-grouped dev CV only)
python classification/run.py tune --data data/processed/train.csv --out classification/experiments/results/taskb/tuning
python classification/run.py matrix --data data/processed/train.csv --out classification/experiments/results/taskb --folds 5 --seeds 42,7,2026

# 3. Strictly unsupervised PCA / LDA comparison (fitted inside each training fold)
python classification/run.py dimreduce --data data/processed/train.csv --out classification/experiments/results/taskb/dimreduce

# 4. Exact OOF F1 + business cost sweep, then SINGLE final holdout audit
python classification/run.py sweep --results classification/experiments/results/taskb --out classification/experiments/results/taskb/sweep --champion lgbm_tuned
python classification/run.py audit --confirm-final --results classification/experiments/results/taskb --variant lgbm_tuned --threshold 0.45

# 5. Train & demo the self-contained classifier (CLI + Tkinter GUI)
python classification/serve.py train --data data/processed/train.csv --variant lgbm_tuned --threshold 0.45
python classification/gui.py --artifact classification/artifacts/lgbm_tuned.joblib
```

Or run the entire resumable pipeline in one command:
```sh
python -u classification/experiments/taskb_pipeline.py
```

Optional appendix commands (proof tables if asked in discussion):
```sh
python classification/run.py feature-ablation --data data/processed/train.csv --folds 5 --seed 42
python classification/run.py dedup-ablation --data-dir data/processed --folds 5 --seed 42
python classification/run.py temporal-check --data data/processed/train.csv --cutoff 2017-01-01
python classification/run.py ensemble --results classification/experiments/results/taskb --seed 42
python classification/run.py bootstrap --results classification/experiments/results/taskb --left lgbm_tuned --right lgbm_baseline --n-boot 2000
```

## Key Invariants
- **Prediction point:** instant guest clicks **Book Now** (9 banned columns enforced in `schema.py`).
- **Zero Target Encoding anywhere:** both `native_cat` and `scaled_ohe` are 100% unsupervised and fitted strictly inside each training fold.
- **No deduplication of valid bookings:** all `79,160` valid room rows kept (`41.79%` base rate); coarse reservation grouping stops exact clones and sibling rooms from crossing splits.
- **Single-use holdout:** `data/processed/holdout.csv` is read-only and SHA-256 locked, read once by `run.py audit --confirm-final`.
