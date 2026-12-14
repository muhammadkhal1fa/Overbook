# City Hotel Booking Demand - Classification

Independent classification workstream for the CSE382 end-to-end machine learning project, using the City Hotel dataset (`H2.csv`).

## Branch notice

This is a clean orphan branch named `classification`. It intentionally shares no history with `main` or the other task branches. Existing branches are not modified by work on this branch.

## Scope

- Target: `IsCanceled`
- Prediction point: confirmation time, after the booking is confirmed and before arrival
- Primary model-selection metric: ROC-AUC, with accuracy reported alongside precision, recall, F1, PR-AUC, and the confusion matrix
- Required comparisons: baseline vs tuned models, feature-set ablations, PCA/LDA comparisons, and leakage audit

## Split protocol

The active protocol is `split_v2`:

- 85% development, 15% test
- Outer split built from a 20-fold `StratifiedGroupKFold` partition with seed `2026`
- Development: outer folds 0-16; test: outer folds 17-19
- 10-fold `StratifiedGroupKFold` inside the development set with seed `2026`
- Groups are based on all cleaned feature columns after removing target and leakage columns
- No group may appear in more than one outer split or more than one CV fold
- Test set is evaluated once, after model selection
- Model comparison and thresholds use out-of-fold predictions from the development set
- Full details: `classification/docs/decisions/0004-split-v2-85-15-10fold-cv.md`
- Historical 70/15/15 protocol: `classification/docs/decisions/0003-split-and-leakage.md`

Generate the two model-ready CSV files:

```powershell
cd classification
python -m src.data.cv
```

Outputs:

```text
classification/data/processed/split_v2/development.csv
classification/data/processed/split_v2/test.csv
```

The development CSV has `cv_fold` values 0-9. The test CSV has `cv_fold = -1`. The four leakage columns `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, and `BookingChanges` are excluded from both files.

Run split tests:

```powershell
cd classification
python -m pytest -q
```

### Preprocessing layers

Model preparation is split into two explicit layers:

- **Row-local, stateless** - `prepare_xy` strips whitespace and maps `"NULL"` and
  empty strings to a single `"Unknown"` category. Because it depends only on the
  row itself, it can run once before cross-validation without leaking across folds.
- **Per fold, stateful** - imputation, scaling, one-hot vocabulary, and
  rare-category grouping are fit on the nine training folds only.

The splitter reuses the same missing-token definition, so `split_v2` is unchanged.
See `classification/docs/decisions/0005-categorical-normalization.md`.

Audit the invariants and fail on drift:

```powershell
cd classification
python -m src.data.audit --check
```

### Dimensionality reduction

PCA and LDA are model-pipeline steps, not standalone preprocessing:

- `src/preprocessing/dimensionality.py` provides `DenseTransformer` (sparse one-hot to dense `float32`) and `build_reducer`, which reads an optional `reduction` block from the experiment config (`type: none | pca | lda`).
- The reducer is fitted once per CV fold on that fold's training rows. It is never fitted on the development set as a whole or on the test set.
- `n_components: 0.95` for PCA means "retain 95% of variance"; the component count is resolved per fold and recorded in `reduction_summary.csv`.
- The dense one-hot path (including LightGBM) uses `src/models/reduced_model.py`.

Run the required comparison:

```powershell
cd classification
python -m src.models.reduced_model --config configs/classification/logreg_pca.yaml   # exp-0006
python -m src.models.reduced_model --config configs/classification/lightgbm_dense.yaml # exp-0007
python -m src.models.reduced_model --config configs/classification/lightgbm_pca.yaml  # exp-0008
python -m src.models.reduced_model --config configs/classification/logreg_lda.yaml    # exp-0009
python -m src.evaluation.pca_sensitivity   # component-count sweep
python -m src.evaluation.pca_report        # writes reports/pca_lda.md
```

Results and the explained-variance justification: `classification/reports/pca_lda.md`.

## Data

`H2.csv` is not committed to Git.

Expected local path:

```text
classification/data/raw/H2.csv
```

Source:

```text
https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv
```

The `classification/data/` directory is intentionally ignored, including the generated split files under `classification/data/processed/split_v2/`.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r classification/requirements.txt
```

## Repository layout

```text
classification/
├── README.md
├── requirements.txt
├── configs/
│   ├── classification/
│   └── splits/
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── models/
│   ├── tuning/
│   ├── evaluation/
│   └── inference/
├── experiments/
│   ├── INDEX.md
│   └── _template/
├── docs/
│   └── decisions/
├── data/               # ignored
│   ├── raw/
│   └── processed/
├── artifacts/          # ignored
│   └── splits/
├── reports/
└── tests/
```

## Experiment workflow

Each trial gets its own immutable folder:

```text
classification/experiments/exp-0001_logreg_baseline/
```

Every experiment folder must contain:

- `meta.yaml` - experiment ID, model, variant, status, commit, owner, prediction point
- `config.yaml` - exact configuration used
- `notes.md` - hypothesis, feature set, preprocessing, model, results, decision, next steps
- `metrics.json` - exact metric values
- `cv_results.csv` - cross-validation results where applicable
- `environment.txt` - package versions
- `plots/` - small diagnostic figures

Never overwrite an existing experiment folder. A rerun gets a new ID. Abandoned models keep their folder and code and are marked `status: abandoned` with a reason.

## Commit and tag conventions

```text
exp(classification): exp-000N <model> <variant>
```

Tag each completed experiment:

```text
exp-cls-000N
```

Do not commit raw data, trained model binaries, or notebook outputs. Save fitted pipelines under `classification/artifacts/` and keep only text-based experiment records in Git.

## Integration

This branch is independent and is not merged into `main` automatically. Integration into the shared project is a separate, reviewed step so that the regression and clustering workstreams are not disturbed.
