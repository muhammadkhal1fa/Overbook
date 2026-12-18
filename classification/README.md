# Classification (Task B — City Hotel H2 Cancellation)

Binary classification predicting `IsCanceled` (Canceled or No-Show vs. Check-Out) at the instant the guest clicks **Book Now**, trained on `data/H2.csv` using a strict 16-column leakage firewall and coarse-grouped `StratifiedGroupKFold` evaluation.

## Architecture

```text
classification/
├── main.py                      unified CLI entrypoint for all pipeline stages
├── src/                         ordered pipeline package (step1..step8)
│   ├── __init__.py
│   ├── step1_schema.py          pre-booking columns, leakage firewall (BANNED), grouping keys
│   ├── step2_data.py            H2 cleaning, glitch filter, coarse-grouped train/holdout split
│   ├── step3_features.py        6 engineered features + native_cat / scaled_ohe preprocessors
│   ├── step4_models.py          8 variants across 4 families (logreg, rf, lgbm, xgboost)
│   ├── step5/                   modular experiment stage package
│   │   ├── __init__.py          package re-exports
│   │   ├── metrics.py           paths, schema check, views, F1 threshold, ECE, bootstrap CI
│   │   ├── tune.py              Optuna TPE search per model family
│   │   ├── matrix.py            paired seed x fold StratifiedGroupKFold CV matrix
│   │   ├── dimreduce.py         raw vs. PCA vs. LDA baseline comparison
│   │   ├── sweep.py             OOF calibration & F1-optimal threshold sweep
│   │   └── audit.py             single-use locked holdout evaluation & curves
│   ├── step5_experiments.py     re-export facade + CLI entrypoint for step5/
│   ├── step6_serve.py           fit on train.csv, save compressed .joblib + manifest, local predict
│   ├── step7_export.py          SHA-256 verified export to application/models/classification/
│   └── step8_report.py          render pipeline markdown summary from disk results
├── docs/                        visual project map, reports, interactive evidence, and diagrams
│   ├── MASTER-CLASSIFICATION.html  complete interactive defense & explanation hub (start here)
│   ├── PROJECT-MAP.html         offline visual map of classification/ + application/
│   ├── CLASSIFICATION-REPORT.pdf
│   ├── CLASSIFICATION-REPORT.md
│   ├── DATA-EVIDENCE.html
│   ├── arch-L0-files.html         (+ .svg)
│   ├── arch-L1-system.html        (+ .svg)
│   ├── arch-L2-data-features.html (+ .svg)
│   ├── arch-L3-training-eval.html (+ .svg)
│   └── arch-L4-live-serving.html  (+ .svg)
├── artifacts/                   8 trained .joblib pipelines, manifest.json, and final_audit.json
└── requirements.txt
```

> **Note:** Historical `experiments/` and `data_cleaning/` directories have been removed from version control; the frozen locked holdout evaluation lives in `artifacts/final_audit.json`, and local unit/integration tests (`classification/tests/`) remain gitignored on disk for local `pytest` verification.

## Quick Start

Run all commands from the repository root using `classification/main.py`:

```powershell
# Inspect all subcommands and pipeline stages
python classification/main.py --help

# 1. Prepare clean development and locked holdout splits
python classification/main.py prepare --input data/H2.csv --outdir data/processed --target IsCanceled

# 2. Run experiments (Optuna tuning, 3x5 CV matrix, PCA/LDA check, calibration & threshold sweep)
python classification/main.py tune
python classification/main.py matrix --seeds 42,7,2026 --folds 5
python classification/main.py dimreduce
python classification/main.py sweep --champion lgbm_tuned

# 3. Train, evaluate on locked holdout (once), and export to the web app
python classification/main.py train --data data/processed/train.csv --variant lgbm_tuned --threshold 0.366686
python classification/main.py audit --confirm-final --variant lgbm_tuned --threshold 0.366686
python classification/main.py export --variant lgbm_tuned --threshold 0.366686

# 4. Score a single booking or generate the markdown summary
python classification/main.py predict --json '{"LeadTime": 30, ...}'
python classification/main.py report
```

## Exported Models (8 Variants) & Locked Holdout Champion

All 8 variants (4 tuned + 4 baseline across `lgbm`, `xgboost`, `rf`, and `logreg`) are trained via `classification/main.py train` and exported to `application/models/classification/` (`registry.json`, `input_schema.json`, `training_rows.npy`):

| Variant | Algorithm | Preprocessing | Threshold | CV ROC-AUC | CV F1 | Evaluation Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`lgbm_tuned`** *(default)* | `LGBMClassifier` | `native_cat` | `0.366686` | `0.8396` | `0.7169` | **Locked holdout:** `ROC-AUC 0.8501`, `F1 0.7282` |
| `lgbm_baseline` | `LGBMClassifier` | `native_cat` | `0.3514` | `0.8364` | `0.7170` | `cv_only` |
| `xgboost_tuned` | `XGBClassifier` | `native_cat` | `0.3108` | `0.8372` | `0.7161` | `cv_only` |
| `xgboost_baseline` | `XGBClassifier` | `native_cat` | `0.3458` | `0.8354` | `0.7163` | `cv_only` |
| `rf_tuned` | `RandomForestClassifier` | `scaled_ohe` | `0.3838` | `0.8326` | `0.7116` | `cv_only` |
| `rf_baseline` | `RandomForestClassifier` | `scaled_ohe` | `0.3613` | `0.8285` | `0.7100` | `cv_only` |
| `logreg_tuned` | `LogisticRegression` | `scaled_ohe` | `0.3716` | `0.7963` | `0.6822` | `cv_only` |
| `logreg_baseline` | `LogisticRegression` | `scaled_ohe` | `0.3510` | `0.7958` | `0.6830` | `cv_only` |

Only the CV-selected champion (`lgbm_tuned`) was evaluated on the single-use locked holdout (`16,087` bookings, `ROC-AUC 0.8501`, `F1 0.7282` at threshold `0.366686`).

## Documentation & Diagrams

- **Master Classification Defense Hub (Start Here):** [`docs/MASTER-CLASSIFICATION.html`](docs/MASTER-CLASSIFICATION.html) — complete interactive defense guide (rubric checklist, L0–L4 Archify switcher, leak proofs, Optuna, PCA/LDA, holdout audit, and live app)
- **Offline Visual Project Map:** [`docs/PROJECT-MAP.html`](docs/PROJECT-MAP.html)
- **Technical Report (PDF):** [`docs/CLASSIFICATION-REPORT.pdf`](docs/CLASSIFICATION-REPORT.pdf) (Markdown source: [`docs/CLASSIFICATION-REPORT.md`](docs/CLASSIFICATION-REPORT.md))
- **Interactive Evidence Dashboard:** [`docs/DATA-EVIDENCE.html`](docs/DATA-EVIDENCE.html)
- **Architecture Diagrams:**
  - L0 Complete File & Module Map: [`docs/arch-L0-files.html`](docs/arch-L0-files.html) ([`.svg`](docs/arch-L0-files.svg))
  - L1 System & App Boundary: [`docs/arch-L1-system.html`](docs/arch-L1-system.html) ([`.svg`](docs/arch-L1-system.svg))
  - L2 Data, Leakage Firewall & Features: [`docs/arch-L2-data-features.html`](docs/arch-L2-data-features.html) ([`.svg`](docs/arch-L2-data-features.svg))
  - L3 Tuning, CV, PCA/LDA, Threshold & Holdout Gate: [`docs/arch-L3-training-eval.html`](docs/arch-L3-training-eval.html) ([`.svg`](docs/arch-L3-training-eval.svg))
  - L4 Live Inference & App Serving Flow: [`docs/arch-L4-live-serving.html`](docs/arch-L4-live-serving.html) ([`.svg`](docs/arch-L4-live-serving.svg))
