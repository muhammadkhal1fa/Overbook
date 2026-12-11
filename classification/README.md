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

- 70% train, 15% validation, 15% test
- Built from a 20-fold `StratifiedGroupKFold` partition with seed `42`
- Groups are based on all cleaned feature columns after removing target and leakage columns
- No group may appear in more than one split
- Test set is evaluated once, after model selection
- Full details: `classification/docs/decisions/0003-split-and-leakage.md`

Generate the split artifacts:

```powershell
python classification/src/data/split.py
```

Run split tests:

```powershell
cd classification
python -m pytest -q
```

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

The `classification/data/` directory is intentionally ignored.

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
