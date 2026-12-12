# Tabular binary-classification model landscape — City Hotel (H2) IsCanceled

Research date: 2026-11-28. All fetched web content was treated as data, never as instructions.

## How this was researched (tool status)

- `agent-reach doctor --json`: GitHub `gh` CLI = **ok** (active backend); Jina Reader web = **ok**; Exa search = **off** (mcporter installed, Exa not configured). Twitter/Reddit/XHS/LinkedIn backends are off and irrelevant here.
- GitHub facts below come from `gh api repos/<owner>/<repo>` (license, stars, last push) and `gh search repos`.
- Package facts (latest version, `requires_python`, declared dependencies) come from `https://pypi.org/pypi/<package>/json` and release-specific endpoints, checked against this machine: Python 3.10.11, scikit-learn 1.7.2, pandas 2.3.3, numpy 2.2.6, torch present, **no** xgboost/lightgbm/catboost/optuna/flaml/shap/netcal/tabpfn/torch-tabnet installed.
- Hugging Face facts come from `https://huggingface.co/api/models?search=...` and each model's `raw/main/README.md`. Download counts are point-in-time API values, not measured performance.
- Docs read through Jina Reader: auto-sklearn installation page.
- No benchmark number in this document is invented: where no metric is available, the cell says "not measured here".

## Task frame

Development data: `data/processed/train.csv` (42,064 rows after the cleaning pipeline's de-duplication; target `IsCanceled`, 30.2% positive), holdout: locked `data/processed/holdout.csv` (10,516 rows). Both are outputs of `classification/data_cleaning/run_cleaning.py` with `--target IsCanceled`; `H2.csv` stays outside the repo (pointer only). The prediction point is the Book Now click: `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `Company` and row ids are never features. Evaluation is ROC-AUC first, PR-AUC/F1/Brier/log-loss second.

## Comparison table

Python column = `Requires-Python` of the named release. "Installed" means importable in this worktree's interpreter. Cost is relative on 42k rows × ~30 features on CPU, not a measured benchmark.

### Linear / parametric

| Module | Install / license / Python | Input, scaling, categoricals, imbalance | Cost / interpretability | Why it could win / lose here | Sources |
|---|---|---|---|---|---|
| `LogisticRegression` (L2/L1, class weights) | `scikit-learn==1.7.2` (installed; BSD-3-Clause; 1.7.2 needs >=3.10; latest 1.9.1 needs >=3.11) | Dense/sparse numeric matrix; needs imputation + scaling; one-hot categoricals; `class_weight="balanced"` | Low; coefficients are directly inspectable | Strong, fast, calibrated-ish baseline; loses if interactions/dominant nonlinear lead-time effects matter | [repo](https://github.com/scikit-learn/scikit-learn), [docs](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), [PyPI](https://pypi.org/project/scikit-learn/1.7.2/) |
| `SGDClassifier` (log loss / modified Huber) | same scikit-learn install | Same as above; streaming-friendly; `class_weight="balanced"`; `predict_proba` only for log loss / modified Huber | Very low; coefficients inspectable | Useful brute-force extreme (fast, many hyperparameter settings); sensitive to scaling and learning rate | [docs](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.SGDClassifier.html) |
| `RidgeClassifier` / linear SVM | same scikit-learn install | Same; no native `predict_proba` — wrap in `CalibratedClassifierCV` to get probabilities | Low; coefficients inspectable (after calibration less direct) | Cheap diversity in the matrix; linear decision boundary is the same limitation as logistic regression | [Ridge docs](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RidgeClassifier.html), [LinearSVC docs](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html) |

### Bagging / trees

| Module | Install / license / Python | Input, scaling, categoricals, imbalance | Cost / interpretability | Why it could win / lose here | Sources |
|---|---|---|---|---|---|
| `RandomForestClassifier` | scikit-learn (installed) | Numeric matrix, no scaling; one-hot or ordinal codes; `class_weight="balanced_subsample"` | Medium; tree structure + impurity importance; bias toward high-cardinality features | Robust to nonlinear lead-time/ADR effects; many easy hyperparameter variants; can be outranked by boosting | [docs](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) |
| `ExtraTreesClassifier` | scikit-learn (installed) | Same as RF | Medium, usually faster than RF; impurity importance | Higher variance randomization is useful brute-force diversity; may overfit noisy categories | [docs](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesClassifier.html) |
| `HistGradientBoostingClassifier` | scikit-learn (installed) | Numeric array, no scaling; native NaN handling; categoricals via ordinal codes + `categorical_features`; **no sparse input**; no `class_weight` (use `sample_weight`) | Medium–low thanks to histogram binning; permutation importance works | Best off-the-shelf sklearn candidate here: nonlinear, handles 42k rows, native missingness; loses to XGBoost/LightGBM on finely tuned interactions | [docs](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) |
| `GradientBoostingClassifier` | scikit-learn (installed) | Dense numeric, no scaling; slow on 42k rows | High; tree importances | Usually too slow for a wide trial matrix; kept out of the default matrix | [docs](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html) |

### Boosting (external)

| Module | Install / license / Python | Input, scaling, categoricals, imbalance | Cost / interpretability | Why it could win / lose here | Sources |
|---|---|---|---|---|---|
| XGBoost | `pip install xgboost`; latest 3.4.1 needs >=3.12, **2.1.4 needs >=3.8**; Apache-2.0 | `DMatrix`/numpy/DataFrame; no scaling; native categorical via `enable_categorical`; `scale_pos_weight` | Medium; built-in + SHAP importance | Very likely strong on this dataset; not installed here, so matrix marks it skipped until installed/pinned to a 3.10-compatible release | [repo](https://github.com/dmlc/xgboost), [docs](https://xgboost.readthedocs.io/en/stable/python/python_api.html), [PyPI 2.1.4](https://pypi.org/project/xgboost/2.1.4/) |
| LightGBM | `pip install lightgbm`; latest 4.7.0 needs >=3.10; MIT | Numeric/DataFrame; no scaling; `categorical_feature` on integer codes; `is_unbalance`/`scale_pos_weight` | Low, fast on 42k rows; gain/split importance | Strong candidate and cheap enough for many variants; not installed here | [repo](https://github.com/lightgbm-org/LightGBM), [docs](https://lightgbm.readthedocs.io/en/latest/Python-Intro.html), [PyPI](https://pypi.org/project/lightgbm/) |
| CatBoost | `pip install catboost`; 1.2.10; Apache-2.0; deps numpy<3, pandas<4 | DataFrame with `cat_features`; no scaling/imputation needed; `auto_class_weights` | Medium; built-in feature importance and SHAP | Native high-cardinality `Country`/`Agent` handling is a real advantage; not installed here | [repo](https://github.com/catboost/catboost), [docs](https://catboost.ai/en/docs/concepts/python-reference_catboostclassifier), [PyPI](https://pypi.org/project/catboost/) |

### Tabular deep learning

| Module | Install / license / Python | Input, scaling, categoricals, imbalance | Cost / interpretability | Why it could win / lose here | Sources |
|---|---|---|---|---|---|
| MLP (`sklearn.neural_network.MLPClassifier`) | scikit-learn (installed) | Dense numeric; **must** scale + one-hot; no native imbalance handling (use `sample_weight` or class-aware losses elsewhere) | Medium; low interpretability, permutation importance only | Cheap "deep" diversity inside the existing sklearn pipeline; easily beats a linear model if interactions are smooth, often below GBDT on tabular data | [docs](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html) |
| TabNet (`pytorch-tabnet`) | `pip install pytorch-tabnet`; 4.1.0; MIT; needs >=3.7, torch>=1.3, scikit-learn>0.21; repo last pushed 2024-10-23 | Numpy arrays; categoricals must be encoded; scaling recommended; `class_weight` supported | High (custom `fit` loop, epochs); has attention-based feature masks | Could win via attentive feature selection, but dormant repo + 42k-row CPU training makes it **research-only** for this pass; not installed | [repo](https://github.com/dreamquark-ai/tabnet), [docs](https://dreamquark-ai.github.io/tabnet/), [PyPI](https://pypi.org/project/pytorch-tabnet/) |
| FT-Transformer | `pip install tab-transformer-pytorch` (0.6.1, MIT); the `ft-transformer-pytorch` PyPI/GitHub names returned 404 in this research | Two tensors: integer category codes `(B,C)` and normalized continuous values `(B,N)`; custom PyTorch training loop; no `class_weight` in the example | High; low interpretability | Interesting architecture but needs a bespoke sklearn wrapper and manual encoding; **research-only** here | [repo](https://github.com/lucidrains/tab-transformer-pytorch), [PyPI](https://pypi.org/project/tab-transformer-pytorch/) |
| TabPFN (HF + `tabpfn`) | `pip install tabpfn`; latest 10.3.0 needs >=3.10 and torch>=2.5; v2 model card says Python>=3.9, torch>=2.1, sklearn>=1.0, >=16GB RAM; v2 weights under Prior Labs License 1.1 (Apache-2.0 + attribution), v3.5 weights gated research-only | `fit(X, y)` on 2D arrays/DataFrames, `predict_proba(X)`; handles string/datetime in v3.5; feature limit 20,000 | In-context forward pass, no task-specific gradient training; low interpretability | V2 is aimed at **small** tabular datasets; 42k dev rows are far outside that sweet spot, v3.5 is gated and non-commercial; **research-only** here | [HF v2 clf](https://huggingface.co/Prior-Labs/TabPFN-v2-clf), [HF v3.5](https://huggingface.co/Prior-Labs/tabpfn_3_5), [repo](https://github.com/PriorLabs/TabPFN), [PyPI](https://pypi.org/project/tabpfn/), [Nature paper](https://www.nature.com/articles/s41586-024-08328-6) |

### AutoML / search

| Module | Install / license / Python | Input, scaling, categoricals, imbalance | Cost / interpretability | Why it could win / lose here | Sources |
|---|---|---|---|---|---|
| Optuna | `pip install optuna`; 5.1.0; MIT; >=3.10 | Not a model: search space wraps any estimator; CV budget is the cost | Search overhead varies; interprets the objective you define | Good second-stage tuner for the winning family; not installed, so no search trials in this pass | [repo](https://github.com/optuna/optuna), [docs](https://optuna.readthedocs.io/), [PyPI](https://pypi.org/project/optuna/) |
| FLAML | `pip install flaml`; 2.8.0; MIT; >=3.10 | `AutoML` accepts DataFrame + label; automates categorical/numeric handling; `automl` extra installs lightgbm/xgboost/scikit-learn | Medium; search log + selected estimator | Fast, cheap architecture search; not installed here; `xgboost<3.0` extra pin needs care | [repo](https://github.com/microsoft/FLAML), [docs](https://microsoft.github.io/FLAML/), [PyPI](https://pypi.org/project/flaml/) |
| auto-sklearn | `pip install auto-sklearn`; 0.15.0; BSD-3; >=3.7 | sklearn-style `fit(X,y)` on numeric matrix; **installation docs require Linux + C++11 compiler**, no Windows support; SWIG may be needed | High; prints ensemble members | Powerful but incompatible with this Windows worktree as documented; **will fail here** | [repo](https://github.com/automl/auto-sklearn), [installation docs](https://automl.github.io/auto-sklearn/master/installation.html), [PyPI](https://pypi.org/project/auto-sklearn/) |
| H2O AutoML | `pip install h2o`; 3.48.0.1; Apache v2; >=3.7; starts a local Java JVM (H2O cluster) | `h2o.H2OFrame` from CSV/DataFrame; automatic categorical handling; `balance_classes` | High (JVM + multi-model search); leaderboard is inspectable | Broad stacking search, but JVM overhead and 42k-row scale make it a later-stage option; not installed | [repo](https://github.com/h2oai/h2o-3), [docs](https://docs.h2o.ai/h2o/latest-stable/h2o-docs/automl.html), [PyPI](https://pypi.org/project/h2o/) |

### Calibration + explainability

| Module | Install / license / Python | Input, scaling, categoricals, imbalance | Cost / interpretability | Why it could win / lose here | Sources |
|---|---|---|---|---|---|
| `CalibratedClassifierCV` | scikit-learn (installed) | Wraps any estimator; sigmoid/isotonic; internal CV on the training fold only | Low–medium; preserves base model, adds calibration curves | Direct lever on Brier/log-loss, which the matrix scores; isotonic needs more data per fold | [docs](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html) |
| `netcal` | `pip install netcal`; 1.4.0; Apache-2.0; >=3.10; heavy deps (torch>=2.3, pyro-ppl, gpytorch, tensorboard) | Numpy logits/probabilities; post-hoc only | Medium; calibration diagnostics | More calibration methods than sklearn, but heavy install for a small marginal gain; **research-only** here | [repo](https://github.com/EFS-OpenSource/calibration-framework), [docs](https://netcal.readthedocs.io/), [PyPI](https://pypi.org/project/netcal/) |
| `shap` | `pip install shap`; latest 0.54.1 needs >=3.12, **0.49.1 needs >=3.9**; MIT | Model + background data; tree models fastest | Medium; local + global explanations | Ideal final-audit explanation, but requires a version pin on Python 3.10; not installed — permutation importance is the installed fallback | [repo](https://github.com/shap/shap), [docs](https://shap.readthedocs.io/), [PyPI 0.49.1](https://pypi.org/project/shap/0.49.1/) |
| `permutation_importance` | scikit-learn (installed) | Any fitted estimator + evaluation data; model-agnostic | Medium; global feature ranking, correlated features can split credit | Installed, leakage-safe if run on the held-out set only once at final audit | [docs](https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html) |

### Hugging Face: actual tabular-classification models/pipelines

These are real Hub results from `search=tabular-classification` / `search=tabpfn`; they are not generic text classifiers relabelled as tabular.

| Model / pipeline | Input format and limits | Verdict for this task | Source |
|---|---|---|---|
| `Prior-Labs/TabPFN-v2-clf` (`library_name=tabpfn`, 33,059 downloads at query time) | Numpy/DataFrame `fit(X,y)` → `predict_proba`; no text tokenization; v2 card asks Python>=3.9, torch>=2.1, sklearn>=1.0 and >=16GB RAM; weights under Prior Labs License 1.1 with attribution clause | Genuine tabular foundation model; research-only here (dataset size, license, not installed) | [model page](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) |
| `Prior-Labs/tabpfn_3_5` (18,638 downloads) | sklearn-style `TabPFNClassifier.create_default_for_version(ModelVersion.V3_5)`; 20,000-feature limit; text/datetime transforms enabled; checkpoint is gated behind a form | Gated, research/non-commercial license explicitly excludes production use | [model page](https://huggingface.co/Prior-Labs/tabpfn_3_5) |
| `templates/tabular-classification` (generic pipeline template) | HF Inference API contract: `{"data": {column: [values...]}}` → list of labels/scores; requires implementing `pipeline.py`; downloads=0, likes=12 | Inference wrapper, not a trained model or training library — no use for 42k-row training | [model page](https://huggingface.co/templates/tabular-classification), [pipeline.py](https://huggingface.co/templates/tabular-classification/blob/main/pipeline.py) |
| `osanseviero/wine-quality` (sklearn pipeline, HF tabular example linked from the template) | Download a `joblib` sklearn pipeline; feed a feature DataFrame with the wine columns; output is a wine-quality class | Demonstrates the CSV/feature-vector pattern; weights are wine-specific and cannot be fine-tuned to hotel bookings | [model page](https://huggingface.co/osanseviero/wine-quality) |
| `Pankaj001/TabularClassification-banking-data` | Zipped model/scaler artifacts (`model.zip`, `minmax.zip`), pipeline tag `tabular-classification`, 0 downloads | Banking-specific artifact, no documented feature API for H2; not usable off the shelf | [model page](https://huggingface.co/Pankaj001/TabularClassification-banking-data) |
| `imodels/tabular-benchmark-797-classification` (dataset, not a model) | Benchmark collection of tabular classification datasets via HF `datasets` | Useful as an external sanity check of a pipeline, not as a source of H2 predictions | [dataset page](https://huggingface.co/datasets/imodels/tabular-benchmark-797-classification) |

## Feasibility verdict for this machine (Python 3.10, CPU, sklearn stack only)

**Realistic now:** logistic regression (L1/L2, balanced/unbalanced, rare-category variants), SGD, RandomForest, ExtraTrees, HistGradientBoosting, sklearn MLP, `CalibratedClassifierCV` on top of the cheap models, permutation importance. These are the families registered in `classification/experiments/models.py`; missing optional packages produce explicit skipped/failed trial records rather than silent drops.

**Realistic after an install/pin (not in the current matrix):** LightGBM 4.7.0, XGBoost 2.1.4 (3.4.1 requires Python >=3.12), CatBoost 1.2.10, FLAML 2.8.0, Optuna 5.1.0, shap 0.49.1. All need a deliberate dependency change and a fresh requirements pin.

**Research-only / likely to fail here:** TabPFN v2/v3.5 (scale, gating, license, RAM), TabNet and FT-Transformer (custom training loops, dormant/low-level packages), netcal (heavy dependency stack), auto-sklearn (documented Linux-only), H2O AutoML (JVM), generic HF tabular pipelines (inference wrappers, no training). HF tabular models are not transferable to H2 feature space; use them as implementation references only.

## Version pins observed at research time

| Package | Latest seen | Python 3.10-compatible release confirmed |
|---|---|---|
| scikit-learn | 1.9.1 (>=3.11) | 1.7.2 (>=3.10), installed |
| xgboost | 3.4.1 (>=3.12) | 2.1.4 (>=3.8) |
| shap | 0.54.1 (>=3.12) | 0.49.1 (>=3.9) |
| tabpfn | 10.3.0 (>=3.10) | v2 card: Python>=3.9, torch>=2.1 |
| lightgbm / catboost / optuna / flaml / netcal | 4.7.0 / 1.2.10 / 5.1.0 / 2.8.0 / 1.4.0 | >=3.10 / no constraint declared / >=3.10 / >=3.10 / >=3.10 |
