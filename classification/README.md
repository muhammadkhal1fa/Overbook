# Classification (Task B — City Hotel H2 Cancellation)

Binary classification predicting `IsCanceled` (Canceled or No-Show vs. Check-Out) at the instant the guest clicks **Book Now**, trained on `data/H2.csv` using a strict 16-column leakage firewall and coarse-grouped `StratifiedGroupKFold` evaluation.

## Architecture

```text
classification/
├── main.py                    unified CLI entrypoint for all pipeline stages
├── src/                       core pipeline package
│   ├── __init__.py
│   ├── schema.py              pre-booking columns, leakage firewall (BANNED), grouping keys
│   ├── data.py                H2 cleaning, glitch filter, coarse-grouped train/holdout split
│   ├── features.py            6 engineered features + native_cat / scaled_ohe preprocessors
│   ├── models.py              8 variants across 4 families (logreg, rf, lgbm, xgboost)
│   ├── run.py                 Optuna tuning, 3x5 CV matrix, PCA/LDA dimreduce, sweep, audit
│   ├── serve.py               fit on train.csv, save artifacts + manifest, local predict
│   ├── export.py              SHA-256 verified export to application/models/classification/
│   └── report.py              render pipeline markdown summary from disk results
├── tests/                     pytest suite (leakage, preprocessing, dimreduce, serve, report)
├── docs/                      reports, interactive evidence, and architecture diagrams
├── artifacts/                 local trained .joblib pipelines and manifest.json
├── experiments/               full pipeline runner and saved Task B experiment outputs
├── data_cleaning/             historical Deliverable 1 cleaning scripts and SPEC.md
└── requirements.txt
```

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

Run tests from the repository root:

```powershell
python -m pytest classification/tests -q
```

## Exported Models & Locked Holdout Champion

Four tuned models are exported to `application/models/classification/` (`registry.json`, `input_schema.json`, `training_rows.npy`):

| Variant | Algorithm | Threshold | CV ROC-AUC | CV F1 | Holdout / Test Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`lgbm_tuned`** *(default)* | `LGBMClassifier` | `0.366686` | `0.8396` | `0.7169` | **Locked holdout:** `ROC-AUC 0.8501`, `F1 0.7282` |
| `xgboost_tuned` | `XGBClassifier` | `0.3108` | `0.8372` | `0.7161` | `cv_only` |
| `rf_tuned` | `RandomForestClassifier` | `0.3838` | `0.8326` | `0.7116` | `cv_only` |
| `logreg_tuned` | `LogisticRegression` | `0.3716` | `0.7963` | `0.6822` | `cv_only` |

Only the CV-selected champion (`lgbm_tuned`) was evaluated on the single-use locked holdout (`16,087` bookings, `ROC-AUC 0.8501`, `F1 0.7282` at threshold `0.366686`).

## Documentation & Diagrams

- **Technical Report (PDF):** [`docs/CLASSIFICATION-REPORT.pdf`](docs/CLASSIFICATION-REPORT.pdf) (Markdown source: [`docs/CLASSIFICATION-REPORT.md`](docs/CLASSIFICATION-REPORT.md))
- **Interactive Evidence Dashboard:** [`docs/DATA-EVIDENCE.html`](docs/DATA-EVIDENCE.html)
- **Architecture Diagrams:**
  - L1 System Overview: [`docs/arch-L1-system.html`](docs/arch-L1-system.html)
  - L2 Data & Features: [`docs/arch-L2-data-features.html`](docs/arch-L2-data-features.html)
  - L3 Training & Evaluation: [`docs/arch-L3-training-eval.html`](docs/arch-L3-training-eval.html)
