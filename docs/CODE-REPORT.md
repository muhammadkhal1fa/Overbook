# Overbook code report - `app-classification`

- **Date:** 2026-12-17
- **Branch:** `app-classification`
- **Commit:** `7f61e5b` (`refactor: remove dead code and deduplicate helpers`)
- **Remote:** pushed to `origin/app-classification`
- **Worktree:** `F:/tmp/opencode/overbook-main`
- **Not merged into `main`**

## 1. What the new code does

This branch adds the cancellation-classification task to the shared Overbook web application and cleans up the
classification pipeline code. The pipeline is fitted from the raw City Hotel H2 booking columns, exported as a
complete scikit-learn pipeline, and served without retraining.

### Classification pipeline (`classification/`)

| File | Bytes | Responsibility |
| --- | ---: | --- |
| `classification/schema.py` | 5,965 | Pre-booking column contract, leakage firewall, blank/agent cleaning, shared `normalise_frame()`, fine/coarse reservation group keys |
| `classification/data.py` | 14,722 | Raw loading, cleaning, glitch filter, SHA-256 file hashing, grouped train/holdout split and lock handling |
| `classification/features.py` | 10,283 | Eight engineered features and the two fold-fitted preprocessing pipelines (`native_cat`, `scaled_ohe`) |
| `classification/models.py` | 6,740 | Four model families and baseline/tuned variant registry |
| `classification/run.py` | 50,210 | Tuning, model matrix, PCA/LDA study, threshold sweep and single final holdout audit |
| `classification/serve.py` | 8,698 | Save/load one self-contained classifier artifact and predict from it |
| `classification/export.py` | 7,829 | Export the selected model, input schema, training rows and registry metadata to the app |
| `classification/report.py` | 16,385 | Build `classification/CLASSIFICATION-REPORT.md` from on-disk experiment results |
| `classification/ALL-CODE.md` | 130,158 | Generated source bundle (9 source files / 9 blocks) |

Model families: Logistic Regression, Random Forest, LightGBM and XGBoost. Features are built only from pre-booking
information; post-booking/answer-revealing columns are excluded by `assert_no_leakage()`. The two preprocessing
branches are fitted inside each training fold:

- `native_cat` for LightGBM/XGBoost: median imputation, missing indicators, rare-category grouping with `Missing`
  kept separate, then native pandas categoricals.
- `scaled_ohe` for Logistic Regression/Random Forest: median imputation, signed log1p + robust scaling for skewed
  numeric columns, standard scaling for the rest, rare-category grouping and one-hot encoding.

The saved default artifact is `lgbm_tuned.joblib`: 24 model features, 63,026 training rows, threshold `0.38416`.
The registry's cross-validation scores are ROC-AUC `0.93649`, F1 `0.82557`, Brier `0.09989`, log loss `0.30486`;
these are CV metrics, not a claim of a new holdout evaluation.

### Application integration (`application/`)

| File | Bytes | Responsibility |
| --- | ---: | --- |
| `application/backend/core/predictor.py` | 12,119 | Registry lookup, cached model/schema loading, input validation, preparation, prediction and score helpers for all tasks |
| `application/backend/server.py` | 21,400 | FastAPI upload/prediction/export endpoints, shared preview and classification prediction formatting |
| `application/main.py` | 9,562 | CLI `export`, `models`, `predict` and `serve` commands with classification support |
| `application/frontend/js/pages/classification.js` | 25,363 | Classification page, live single-booking form and prediction display |

Saved applications models live in `application/models/classification/`:

- `lgbm_tuned.joblib` (4,506,146 bytes)
- `registry.json`
- `input_schema.json`
- `training_rows.npy` (504,336 bytes)

The app predicts by loading the exported pipeline, preparing raw H2-style columns or a typed booking, and applying
the saved threshold. It never retrains at request time. `prepare()` derives `IsCompany` from `Company` when the
latter is present and maps a blank Agent to `Missing` for classification.

## 2. Cleanup in `7f61e5b`

The cleanup changed 11 files: **170 insertions, 280 deletions** before line-ending normalization. Behaviour was kept
unchanged and all changes were verified by the test suite.

- `classification/serve.py`: removed the unused `classification_metrics()` helper and metric imports; replaced the
  `tune_threshold()` wrapper with the existing `find_f1_threshold()` call; reused `sha256_file()`.
- `classification/export.py`: removed the duplicated local SHA-256 implementation; imports `sha256_file()`.
- `classification/schema.py`: added shared `normalise_frame(frame, numeric_columns)`.
- `classification/data.py` and `classification/features.py`: use that shared normaliser instead of duplicate cleaning
  logic; removed now-unused imports.
- `application/backend/core/predictor.py`: switched unbounded `lru_cache` use to `functools.cache`; centralised blank
  marker sets; `threshold()` uses `model_info()` with the same `InputError` fallback to `0.5`; removed redundant casts.
- `application/backend/server.py`: removed unused imports/constants and duplicate `TASKS`; shared prediction preview
  helper; collapsed duplicated readiness setup; stopped computing and discarding a regression histogram on the
  classification path; simplified prediction helper parameters.
- `classification/run.py`, `classification/tests/test_unified_upgrades.py`,
  `application/backend/tasks/regression/routes.py`: removed unused imports and redundant integer casts.
- `classification/ALL-CODE.md` regenerated from the cleaned source.

## 3. Verification

Run with the Python 3.10 environment that matches the exported artifact (`sklearn 1.7.2`):

```powershell
& 'C:\Program Files\Python310\python.exe' -m pytest classification/tests application/tests -q
# 44 passed, 15 warnings in 86.17s
```

The warnings are scikit-learn `InconsistentVersionWarning` messages from unpickling an artifact saved with
scikit-learn 1.8.0 into 1.7.2; no test failed.

Also verified:

```powershell
& 'C:\Program Files\Python310\python.exe' -m ruff check classification application --select F401,F821
# All checks passed!

& 'C:\Program Files\Python310\python.exe' -m ruff check classification application --select RUF046
# All checks passed!

& 'C:\Program Files\Python310\python.exe' -c "import classification.export, classification.serve, classification.data, classification.features"
# imports ok

& 'C:\Program Files\Python310\python.exe' classification/export.py --help
# exit 0
```

`git diff --check` was clean before committing. The branch was pushed successfully:

```text
115777a..7f61e5b  app-classification -> app-classification
```

## 4. Limits / not done

- No model was retrained and no classification metric was re-evaluated during cleanup.
- The holdout was not read; `classification/run.py audit` was not run.
- `classification/CLASSIFICATION-REPORT.md` was not regenerated because the local
  `classification/experiments/results/taskb/` and `data/processed/` directories are absent in this worktree. This
  report documents the code and cleanup instead.
- The branch has not been merged into `main`.
