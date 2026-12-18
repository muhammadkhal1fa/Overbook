# H2 booking clustering

Start with the [final report](../../reports/Clustering_Task.pdf) or the [decision log](decisions.md). Each row represents a booking. Recorded details may include edits after creation.

## Run the models

From the general clustering folder, use a separate virtual environment for clustering. The reported run used Python 3.15.2 and scikit-learn 1.9.1. The team app pins scikit-learn 1.8.0. Keep the environments separate and retrain these models after the package rename.

```sh
python -m pip install -r requirements_clustering.txt
python -m src.kmeans_gmm.run_kmeans train
python -m src.kmeans_gmm.run_gmm train
python -m src.kmeans_gmm.run_kmeans predict
python -m src.kmeans_gmm.run_gmm predict
```

Training reads `../data/H2.csv` and writes the fitted pipelines under `artifacts/clustering/`. Prediction defaults to validation bookings. Add `--csv ../data/H2.csv` to either prediction command to process an H2-format file. The scripts filter ineligible rows and display groups starting at 1.

## Trace a booking through the code

Start at the bottom of [run_kmeans.py](run_kmeans.py) or [run_gmm.py](run_gmm.py). Both give their two functions to [`booking_io.run_cli()`](booking_io.py#L49). The terminal command selects one of them.

### Training

1. [`run_kmeans.train()`](run_kmeans.py#L15) or [`run_gmm.train()`](run_gmm.py#L16) calls [`booking_io.read_bookings()`](booking_io.py#L21). It reads H2 and passes the raw table to [`cleaning.clean_booking_inputs()`](cleaning.py#L38). The result is 78,672 rows with 14 fields each.
2. [`kmeans.booking_split()`](kmeans.py#L20) gives each row a role. Both models use the same 55,111 training rows. The 11,421 validation rows and 12,140 test rows stay separate.
3. K-Means uses [`kmeans.make_kmeans_pipeline()`](kmeans.py#L48). GMM uses [`gmm.selected_gmm()`](gmm.py#L33), which calls [`gmm.make_gmm_pipeline()`](gmm.py#L19). Both call [`preprocessing.make_preprocessor()`](preprocessing.py#L65).
4. `pipeline.fit(training)` fits preprocessing and produces 32 numeric columns. The model learns from those columns. `joblib.dump` saves the fitted transformer and model together.

### Prediction

1. [`run_kmeans.predict()`](run_kmeans.py#L35) or [`run_gmm.predict()`](run_gmm.py#L37) calls [`booking_io.load_for_prediction()`](booking_io.py#L33). This loads the saved pipeline and calls `read_bookings` for the incoming CSV.
2. Cleaning runs outside the saved pipeline. Both prediction methods take **14 cleaned fields** and automatically reuse the training scales to produce **32 numeric inputs** per booking.
3. K-Means uses `predict` to choose the nearest center. The returned table keeps the 14 readable fields and adds `Group` for **15 columns**.
4. GMM uses `predict_proba` to calculate three probabilities. `argmax(axis=1) + 1` selects the group number for each row. The table includes `Group`, `P1`, `P2` and `P3` for **18 columns**.

### Where settings come from

Notebook 06 calls [`kmeans.compare_cluster_counts()`](kmeans.py#L105). Notebook 14 calls [`gmm.evaluate_gmm()`](gmm.py#L48). The training commands reuse the chosen settings. The [Optuna search](optuna_search.py), [PCA comparison](compare_pca.py), [smaller feature sets](compare_compact.py) and [report figures](latex_figures.py) run separately.

## Find the evidence

- Notebooks 01 to 04 cover data quality and preprocessing.
- Notebooks 05, 06 and 10 cover K-Means. The [extra checks](../../notebooks/kmeans_checks/) explain choices about features, tuning, repeated rows and overlap.
- Notebooks 13 to 16 cover GMM and the final booking profiles.
- Notebooks 17 to 19 cover PCA, compact feature sets and Optuna. The [report source](../../reports/Clustering_Task/main.tex) includes the reproduction commands. The figure script reads saved notebook outputs and local comparison results.

The reported models use three groups each. Their test scores describe held-out booking patterns. Keep the original split when comparing settings.
