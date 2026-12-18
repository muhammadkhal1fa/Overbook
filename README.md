# Overbook

CSE382 end-to-end machine learning project on City Hotel (H2) booking demand: price per night (regression),
cancellation (classification) and booking groups (clustering), shown in one web application with live prediction.

## Repository layout

```
data/H2.csv                    the dataset, shared by every task

regression/                    price per night (ADR, €)
├── eda/                       exploratory data analysis
├── random_forest/             experiments: preprocessing, baselines, untuned, tuned, test, PCA, leakage audit
├── linear_regression/         experiments (same structure)
├── export.py                  saves the final models into application/models/regression/
├── graphs/                    figures
└── report/                    regression report (PDF + Markdown), statistical analysis

classification/                cancellation (IsCanceled)
├── main.py                    unified CLI entrypoint (prepare, tune, matrix, dimreduce, sweep, audit, train, predict, export, report)
├── src/                       core modules: schema, data, features, models, run, serve, export, report
├── tests/                     unit & integration tests
├── docs/                      technical report (PDF + Markdown), DATA-EVIDENCE.html, architecture diagrams
├── artifacts/                 local trained .joblib pipelines + manifest.json
└── experiments/               Task B Optuna tuning, CV matrix, sweep, and final audit results

clustering/                    booking groups (same shape; see its README)

application/                   the web app (FastAPI + plain HTML/JS, no build step)
├── main.py                    command line: serve, predict, models, export
├── backend/
│   ├── server.py              upload, analysis, predictions, live prediction
│   ├── core/predictor.py      loads saved models, checks and cleans input, predicts
│   └── tasks/<task>/          task-only routes and explanations (regression: comparison, tuning, what-if, tree path)
├── frontend/
│   ├── index.html, css/app.css
│   └── js/core.js, js/main.js, js/pages/<page>.js
├── models/<task>/             saved pipelines + registry.json, one folder per task
└── tests/
```

## Run the app

```powershell
pip install -r requirements.txt
python application/main.py serve --port 8000
```

Open <http://localhost:8000>, upload `data/H2.csv` (or any CSV in the same format) on the **Data** page, then open
a task. Each task page lists its saved models; the default one is marked in `models/<task>/registry.json`.

Command line, without the browser:

```powershell
python application/main.py models                 # saved models and their test scores
python application/main.py predict --help         # predict a CSV file or one booking
python regression/export.py                       # rebuild the regression models (about a minute)
```

## Run an experiment

Each experiment script runs from its own folder, prints its results and writes an HTML page next to it:

```powershell
cd regression/random_forest
python random_forest_tuned.py
```

## Tests

```powershell
python -m unittest discover -s application/tests -v
```

The saved models reproduce the test scripts' predictions to within 1e-13 €, so the app's scores match the report:
Random Forest test MAE €20.30, Linear Regression €18.20.

## Adding a task's models (classification, clustering)

1. Work on your own branch and only inside `classification/` (or `clustering/`) and the matching
   `application/models/<task>/`, `application/backend/tasks/<task>/` and `application/frontend/js/pages/` files,
   so merges never conflict.
2. Save each final model as a full scikit-learn pipeline (raw H2 columns in, prediction out) with `joblib.dump`
   into `application/models/<task>/<id>.joblib`.
3. List it in `application/models/<task>/registry.json` (copy a regression entry: `id`, `name`, `variant`, `file`,
   `test` scores, `params`, `selection`; add `"default": true` to the one the app should open with).
4. Add `application/models/<task>/input_schema.json` listing the input columns (same format as regression's).

The model then appears on its task page with its card, file predictions and the live form.
