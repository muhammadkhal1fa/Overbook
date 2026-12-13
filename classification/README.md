# classification - five scripts

Every classification script lives in exactly one of these five files. Everything else in this
folder is data, results, tests or documentation.

| script | role | subcommands |
|---|---|---|
| `data.py` | clean, audit, split, featurize, preprocessors | `prepare` `inspect` `leakage` `clean` `split` `pipeline-spec` |
| `models.py` | variant registry + pipeline factory | - |
| `run.py` | matrix, tuning, threshold sweep, final holdout audit | `matrix` `tune` `sweep` `audit` |
| `report.py` | leaderboard, compare-all, PCA/LDA study | `leaderboard` `compare` `dimreduce` |
| `serve.py` | train / save / load / predict the served classifier | `train` `predict` |

`tests/` holds the compare-harness tests (`python -m pytest classification/tests -q`).

## Exact commands

```sh
python classification/data.py prepare --input H2.csv --outdir data/processed --target IsCanceled
python classification/data.py prepare --input H2.csv --outdir data/processed_nodedup --target IsCanceled --keep-duplicates

python classification/run.py matrix --data data/processed/train.csv --folds 5 --seeds 42,7,2026
python classification/run.py matrix --data data/processed_nodedup/train.csv --grouped --representation raw --representation pca --representation lda --folds 5
python classification/run.py tune --trials 48
python classification/run.py sweep --results classification/experiments/results/next_steps_eval
python classification/run.py audit --confirm-final

python classification/report.py leaderboard
python classification/report.py compare --metric roc_auc
python classification/report.py dimreduce

python classification/serve.py train --data H2.csv
python classification/serve.py predict --input bookings.csv
```

## Optional model families

`modern` variants import their package lazily and are logged as `skipped` (with the missing
package named) when it is absent:

| variant | install |
|---|---|
| `xrfm_d` | `pip install pytabkit` |
| `grande_torch` | `pip install "git+https://github.com/s-marton/GRANDE.git"` |
| `rulefit_300` | `pip install imodels` |
| `ebm_modern` | `pip install interpret` |
| `hgb_no_interactions`, `adaboost_d3` | none (scikit-learn only) |

## Rules

- Prediction point: the instant the guest clicks Book Now. `ReservationStatus`,
  `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`,
  `Company` and row ids are never model features (the firewall in `data.py` / `models.py`).
- `H2.csv` is referenced by pointer, never copied into the repo.
- The holdout (`data/processed/holdout.csv`, locked by SHA-256 in `holdout.lock.json`) is read
  only by `run.py audit --confirm-final`, exactly once. Model selection happens on development
  folds only.
- Results directories stay at `classification/experiments/results/` (gitignored). `--grouped`
  folds by booking identity and is mandatory when training on the no-dedup dataset.
- Measurement caveat: plain CV at one seed is noisy. The fold standard deviation here is
  ~0.004, and tuned variants are optimistically biased because their hyperparameters were
  selected on the same folds. Treat gaps under ~0.004 as noise and prefer paired
  per-fold comparisons or repeated seeds.
