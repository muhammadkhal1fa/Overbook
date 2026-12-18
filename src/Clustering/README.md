# H2 booking clustering

Start with the [final report](../../reports/Clustering_Task.pdf) or the [decision log](decisions.md). Each row represents a booking. Recorded details may include edits after creation.

## Run the models

From the repository root, activate the project environment and run these commands.

```sh
python -m pip install -r requirements.txt
python -m src.Clustering.run_kmeans train
python -m src.Clustering.run_gmm train
python -m src.Clustering.run_kmeans predict
python -m src.Clustering.run_gmm predict
```

Training reads `data/H2.csv` and writes the fitted pipelines under `artifacts/clustering/`. Prediction defaults to validation bookings. Add `--csv data/H2.csv` to either prediction command to process an H2-format file. The scripts filter ineligible rows and display groups starting at 1.

## Follow the code

| Step | Files | What happens |
| --- | --- | --- |
| Build features | [cleaning.py](cleaning.py) | Filter invalid stays and build 14 inputs. |
| Split | [booking_split](kmeans.py) | Keep identical input patterns together across training, validation and test. |
| Transform | [preprocessing.py](preprocessing.py) | Learn scaling and categories on training rows. Both models use 32 columns. |
| Tune | [kmeans.py](kmeans.py), [gmm.py](gmm.py) | Compare validation scores and agreement across random seeds. |
| Save and predict | [run_kmeans.py](run_kmeans.py), [run_gmm.py](run_gmm.py) | Save preprocessing and the model together. [booking_io.py](booking_io.py) handles file and command-line options. |

## Find the evidence

- Notebooks 01 to 04 cover data quality and preprocessing.
- Notebooks 05, 06 and 10 cover K-Means. The [extra checks](../../notebooks/kmeans_checks/) explain choices about features, tuning, repeated rows and overlap.
- Notebooks 13 to 16 cover GMM and the final booking profiles.
- Notebooks 17 to 19 cover PCA, compact feature sets and Optuna. The [report source](../../reports/Clustering_Task/main.tex) includes the reproduction commands. The figure script reads saved notebook outputs and local comparison results.

The reported models use three groups each. Their test scores describe held-out booking patterns. Keep the original split when comparing settings.
