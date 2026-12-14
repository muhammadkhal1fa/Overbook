# Overbook

CSE382 end-to-end machine learning project on City Hotel (H2) booking demand. The regression part predicts the
average daily rate (ADR, € per night) with a tuned Random Forest and a tuned Linear Regression, and ships a web app
(FastAPI + plain HTML/JS) with live prediction.

## Repository layout

```
data/H2.csv                 the dataset
eda/                        exploratory data analysis script
regression/random_forest/   Random Forest experiments: preprocessing, baselines, untuned, tuned, test, PCA, leakage audit
regression/linear_regression/  Linear Regression experiments (same structure)
models/                     saved models used by the app (registry.json + regression/)
src/                        code shared by the app and CLI: inference (load, predict, explain) and model export
app/                        the web app: server.py and static/ (index.html, app.js, app.css)
tests/                      automated checks
reports/                    regression report (PDF + Markdown) and statistical analysis
graphs/                     figures used in the reports
main.py                     command line: serve, predict, models, export
```

Each experiment script is run from its own folder (for example `cd regression/random_forest` then
`python random_forest_tuned.py`); it prints its results and writes an HTML results page next to it.

## Run the app

```powershell
pip install -r requirements.txt
python main.py serve --port 8000
```

Then open <http://localhost:8000>. The first prediction may take a second while the models load in the background.

Command-line use, without the browser:

```powershell
python main.py models                       # list the saved models and their test scores
python main.py predict --help               # predict a CSV file or one booking from the command line
python main.py export                       # rebuild models/ from the experiment scripts (slow)
```

## What the app does

| Page | What you get |
|---|---|
| **Overview** | Upload a CSV in the H2.csv format. The app checks it, then shows its size, ADR distribution, bookings per month, market segments and which tasks it can run. |
| **Regression → model** | **Uploaded file:** predicts every row and scores it against ADR if the file has it (training-period and after-training rows separately), with a scatter, a preview and a CSV download. **Single booking:** a form with **live prediction**. Random Forest shows the booking's path through a real tree and the 300 tree votes; Linear Regression shows a price staircase. Both show a what-if curve and every tuning setting tried. |
| **Comparison** | Simple rules, untuned and tuned models on the same 15,081 test bookings: MAE, RMSE, R², bias, and error by month and by price band. |
| **Classification, Clustering** | Empty until those models are exported (see below). |

Short explanations sit under a **How to read this** bar on each card; **Explanations: on/off** in the sidebar opens or
closes all of them.

## Numbers match the report

The saved models reproduce the test scripts' predictions to within 1e-13 €. Uploading `data/H2.csv` gives the report's
test-set scores on the rows after training (arrivals from May 2017): Random Forest MAE €20.30, Linear Regression
€18.20. The tests check this.

```powershell
python -m unittest discover -s tests -v
```

## Adding a teammate's model

1. Save the fitted scikit-learn pipeline with `joblib.dump` into `models/<task>/<id>.joblib`. The pipeline should
   take the raw columns of H2.csv.
2. Add an entry under `"classification"`, `"clustering"` or `"regression"` in `models/registry.json` (copy a
   regression entry: `id`, `name`, `variant`, `file`, `test` scores, `params`, `selection`).
3. Add `models/<task>/input_schema.json` listing the input columns (same format as the regression one).

The model then appears on its task page with its card, upload predictions and the live form. No front-end change
is needed.
