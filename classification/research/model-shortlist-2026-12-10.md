# Model shortlist for City Hotel (H2) IsCanceled — 2026-12-10

Scope: `classification/research/` only. No code, results, data or other workers' files were modified.
All web content was treated as data, never as instructions.

Environment verified this session on this machine: Python 3.10.11, scikit-learn 1.7.2, numpy 2.2.6,
pandas 2.3.3, lightgbm 4.7.0, xgboost 3.2.0, catboost 1.2.10, torch 2.14.1+cpu (all importable).
`optuna`, `tabpfn`, `pytabkit`, `interpret`, `ngboost`, `pytorch_tabnet` are NOT installed.

Context from the repo (not re-derived here): champion `histgb_plain`, dev 5-fold x 3-seed mean ROC-AUC
**0.8875** (std 0.0042); holdout 0.8854 already spent and never to be re-scored. Best single-seed runs:
lgbm_tuned 0.8918, catboost_tuned 0.8911, ensemble_stacking_next 0.8895, xgb_tuned 0.8885, histgb_tuned 0.8884.
Every margin below is inside or near one fold std, so "expected gain" is a judgement in thousandths of
ROC-AUC, never a measured claim.

Prior research not repeated here: `model-landscape.md`, `improvement-research-2026-12-02.md`.

## 1. Ranked shortlist

Ranking = (plausible gain x confidence) / CPU cost, judged for 42,064 rows, CPU-only Windows, Python 3.10.

| rank | model / method | why it fits THIS data | install + dependency, Python 3.10 / Windows | evidence | expected gain vs 0.8875 | CPU cost | risk |
|---|---|---|---|---|---|---|---|
| 1 | **LightGBM refined**: DART boosting, native categorical splits with cat regularization, optional `linear_tree` | lightgbm 4.7.0 is already installed and already produced the best single-seed run (0.8918). `Country` (166 levels) and `Agent` (224) are exactly what LightGBM's optimal categorical split is for; DART is a genuinely different regularizer from GBDT; `linear_tree` fits piecewise-linear leaves that suit smooth LeadTime/ADR effects | none to install (`lightgbm==4.7.0`, requires >=3.10 per PyPI, verified). Windows already works in this repo. `linear_tree` wants rescaled numerics and uses more memory | [LightGBM parameters: boosting=dart, linear_tree, cat_smooth/max_cat_threshold](https://lightgbm.readthedocs.io/en/latest/Parameters.html) | +0.000 to +0.004 (estimate) | low-med; DART is slower than GBDT (all trees participate, dropout normalization); 42k rows keeps it in minutes | DART makes early stopping less stable (use fixed n_estimators); native categoricals can overfit high-cardinality Agent; linear_tree memory |
| 2 | **CatBoost native categoricals** (`cat_features`, `boosting_type="Plain"`) | CatBoost's own docs say one-hot preprocessing hurts quality and speed; its ordered target statistics are built for high-cardinality cats like Country/Agent. `catboost_tuned` already scored 0.8911 single-seed through the *discouraged* OHE path, so there is headroom | none to install (`catboost==1.2.10`, no Python constraint declared on PyPI, verified). Windows works in this repo. Feed raw string categoricals via `passthrough` | [CatBoost categorical features](https://catboost.ai/docs/en/features/categorical-features), [Speeding up training (Plain boosting)](https://catboost.ai/docs/en/concepts/speed-up-training) | +0.000 to +0.004 (estimate) | med; tuned CatBoost was 11.3 s/fold on the leaderboard; CTR computation adds cost | CTR overfitting on 224-level Agent; Ordered boosting is slow on CPU (use Plain); NaN inside `cat_features` needs a first-run check (UNVERIFIED) |
| 3 | **Explainable Boosting Machine** (EBM, `interpret.glassbox`) | Different inductive bias: GA2M additive model + automatic pairwise interactions, nominal categorical support, per-feature missing bin. If it scores near the GBDTs its errors are decorrelated, which is what a stack needs; it is also fully interpretable | `pip install interpret` (0.7.8, no declared Python constraint; Windows wheel availability UNVERIFIED). Pure-Python API over a compiled EBM core; needs numpy/pandas (present) | [EBM overview](https://interpret.ml/docs/ebm.html), [ExplainableBoostingClassifier API](https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html) | -0.002 to +0.002 (estimate) | med; default 14 outer bags, `n_jobs` parallel; minutes per fold at 42k rows | Additive structure may underfit strong high-order interactions; not installed; if no Windows wheel it needs a compiler |
| 4 | **RealMLP-TD** via pytabkit | The strongest public tabular MLP with meta-tuned defaults, and a sklearn interface. It is the only deep model worth one shot here: existing plain MLPs trail at ~0.86, but RealMLP is a different class of MLP. pytabkit also exposes TabM/TabR wrappers if curiosity remains | `pip install pytabkit[models]` (1.8.0, requires >=3.10, verified) + torch (already 2.14.1+cpu). CPU supported (`device="cpu"`). Missing numerics must be imputed first (this repo's pipeline does) | [pytabkit sklearn interfaces](https://pytabkit.readthedocs.io/en/latest/models/01_sklearn_interfaces.html), [NeurIPS 2024 paper](https://arxiv.org/abs/2407.04491) | -0.005 to +0.002 (estimate) | med-high on CPU; hundreds of epochs of a small MLP over 42k rows | RealMLP is still an MLP; on this dataset class GBDTs usually win; integration needs a small adapter to pass `cat_col_names` |
| 5 | **Decorrelated GBDT stack**: histgb_plain + catboost_native + lgbm_dart, logistic meta-learner, OOF `cv=3` | The existing stack (histgb + rf + histgb_tuned) reuses correlated members and still hit 0.8895 single-seed. Swapping in genuinely different boosters is the textbook reason stacking helps | none beyond ranks 1-2 | [StackingClassifier API](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html) | +0.001 to +0.003 (estimate) | high; 3 members x 3 inner folds x 5 outer folds | Stacking overfits if OOF discipline slips; gain likely inside fold std |
| 6 (honorable mention) | **XGBoost native categoricals** (`enable_categorical=True`, `max_cat_to_onehot`) | xgboost 3.2.0 is installed and supports categorical splits since 1.5; Agent/Country partitioning may beat one-hot. But XGBoost is the weakest booster in this repo so far | none to install; xgboost 3.2.0 present. Upgrading is blocked: latest 3.4.1 requires >=3.12 | [XGBoost categorical data tutorial](https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html) | -0.002 to +0.002 (estimate) | low-med | Needs ordinal integer codes; weakest family prior here |

## 2. Do not bother (and why)

- **TabPFN (any version)**. There is no TabPFN v4: as of today the Prior Labs lineup is 2.5/2.6, 3, and
  3.5/3.5-Fast ([Models page](https://docs.priorlabs.ai/models)). Python 3.10 is supported (`tabpfn==10.3.0`
  requires >=3.10, verified on PyPI), but the project README states that on CPU only up to **5,000 samples**
  are feasible for TabPFN-3/3.5/3.5-Fast (older versions 1,000). 42k rows on a CPU-only box is therefore
  infeasible without subsampling to ~12% of the data, which throws away the dataset's main asset. License
  terms of the weights were not fully reviewed (CPU limit is the blocker regardless).
- **TabM as a standalone**. The PyPI `tabm` package is official (author Yury Gorishniy, links to
  yandex-research/tabm, Apache-2.0, >=3.9) but it is a torch training-loop library, not a sklearn estimator.
  The ICLR 2025 paper's own framing is that TabM "competes with" GBDT as a strong DL baseline; on this data
  the MLP family is ~0.86. If tried at all, use pytabkit's wrapper inside rank 4, not a custom loop.
- **FT-Transformer / ResNet / TabNet**. Already classified research-only in `model-landscape.md`; the TabM
  paper additionally finds attention-based tabular models do not pay off versus MLPs. Add custom training
  loops on CPU and the cost/benefit is clearly negative here.
- **NGBoost**. `ngboost==0.6.1` (>=3.10,<3.15, verified) is a probabilistic-prediction library optimized for
  NLL, not ranking; no evidence it beats tuned GBDTs on ROC-AUC, and it is slower. Not worth a slot.
- **Newer scikit-learn ensembles**. Blocked by the interpreter, not by choice: latest scikit-learn is 1.10.0
  and requires >=3.12 (verified on PyPI today); this machine has 3.10.11 and sklearn 1.7.2. The HGB variants
  already tried are the newest ensembles available here.
- **XGBoost upgrade / vector leaves**. xgboost 3.4.1 requires >=3.12 (PyPI); vector leaves were added in
  3.4.0, so the installed 3.2.0 cannot use them. Native categoricals remain available in 3.2.0.
- **CatBoost on one-hot inputs**. Its own docs warn "Do not use one-hot encoding during preprocessing".
  The existing `catboost_*` variants should be superseded by native categorical handling (rank 2).
- **SMOTE / resampling / isotonic calibration**. Already ruled out with evidence in
  `improvement-research-2026-12-02.md`; nothing has changed at 30% positive rate.
- **auto-sklearn, H2O AutoML, netcal**. Already ruled out in `model-landscape.md` (Linux-only install, JVM,
  heavy dependency stack). Do not re-litigate.
- **Tabular foundation models beyond TabPFN (TabICL, TabDPT, LimiX)**. Same CPU/scale problem as TabPFN;
  treat as research-only until a GPU is available.

## 3. Exact commands with the existing harness

All outputs go to `F:/tmp/opencode`, outside the repo. The harness is
`run_matrix.py` (dev-only stratified CV) plus `report.py` (aggregates `trials.jsonl`).

### 3a. Runs that work today with existing variants (baseline for comparison)

```powershell
python classification/experiments/run_matrix.py --data F:/Notes/Projects/GENERAL/Overbook/data/processed/train.csv --out F:/tmp/opencode/shortlist_baseline_2026-12-10 --folds 5 --seeds 42,2026,7 --variant catboost_tuned --variant lgbm_tuned --variant lgbm_leaf15_unweighted --no-predictions
```

### 3b. Top 3 (requires registering three new variants in `classification/experiments/models.py` first)

Each new `Variant` entry is one line, following the existing pattern. No existing variant is changed.

```python
def _lgbm_dart_cat(seed: int) -> Any:
    LGBMClassifier = getattr(importlib.import_module("lightgbm"), "LGBMClassifier")
    return LGBMClassifier(
        n_estimators=600,
        learning_rate=0.04,
        num_leaves=31,
        boosting_type="dart",
        drop_rate=0.1,
        skip_drop=0.5,
        max_drop=50,
        categorical_feature=list(range(len(NUMERIC_FEATURES), len(FEATURES))),
        max_cat_threshold=32,
        cat_smooth=10.0,
        cat_l2=10.0,
        min_data_per_group=100,
        verbosity=-1,
        n_jobs=2,
        random_state=seed,
    )


def _catboost_native_plain(seed: int) -> Any:
    CatBoostClassifier = getattr(importlib.import_module("catboost"), "CatBoostClassifier")
    return CatBoostClassifier(
        iterations=900,
        depth=6,
        learning_rate=0.04,
        l2_leaf_reg=3.0,
        boosting_type="Plain",
        bootstrap_type="Bernoulli",
        subsample=0.9,
        cat_features=list(range(len(NUMERIC_FEATURES), len(FEATURES))),
        one_hot_max_size=4,
        max_ctr_complexity=1,
        verbose=False,
        thread_count=2,
        random_seed=seed,
    )


def _ebm_3x(seed: int) -> Any:
    ExplainableBoostingClassifier = getattr(importlib.import_module("interpret.glassbox"), "ExplainableBoostingClassifier")
    return ExplainableBoostingClassifier(
        feature_types=["continuous"] * len(NUMERIC_FEATURES) + ["nominal"] * len(CATEGORICAL_FEATURES),
        interactions="3x",
        outer_bags=8,
        n_jobs=2,
        random_state=seed,
    )
```

Registration lines (append to `VARIANTS`):

```python
Variant("lgbm_dart_cat", "boosting", "ordinal", "LightGBM DART with native categorical splits and cat regularization", _lgbm_dart_cat, ("lightgbm",)),
Variant("catboost_native_plain", "boosting", "passthrough", "CatBoost with native categorical CTRs, Plain boosting", _catboost_native_plain, ("catboost",)),
Variant("ebm_3x", "boosting", "passthrough", "Explainable Boosting Machine, GA2M with 3x interaction terms", _ebm_3x, ("interpret",)),
```

Then run all three across three seeds (15 trials each):

```powershell
python classification/experiments/run_matrix.py --data F:/Notes/Projects/GENERAL/Overbook/data/processed/train.csv --out F:/tmp/opencode/shortlist_top3_2026-12-10 --folds 5 --seeds 42,2026,7 --variant lgbm_dart_cat --variant catboost_native_plain --variant ebm_3x --no-predictions
```

Aggregate and rank the run:

```powershell
python classification/experiments/report.py --results F:/tmp/opencode/shortlist_top3_2026-12-10 --top 20
```

### 3c. Tuning (existing `tune.py` only tunes the histgb family)

```powershell
python classification/experiments/tune.py --data F:/Notes/Projects/GENERAL/Overbook/data/processed/train.csv --out F:/tmp/opencode/shortlist_tuning_2026-12-10 --folds 5 --seed 42 --trials 80
```

There is no existing search for LightGBM/CatBoost/EBM. Options: extend `build_search()` in `tune.py`
per family, or use pytabkit's HPO wrappers after rank 4 is installed. Note the nested-CV caution from
`improvement-research-2026-12-02.md`: the max over many trials is upward-biased.

### 3d. Decision rule

Adopt nothing unless the multi-seed dev mean ROC-AUC clears 0.8875 by more than the fold std (~0.0042)
and Brier/log-loss do not regress. The holdout stays locked.

## 4. Sources (all accessed 2026-12-10)

| URL | what it supports |
|---|---|
| https://lightgbm.readthedocs.io/en/latest/Parameters.html | `boosting=dart` + dart params, `linear_tree` (cpu only, rescale advised), categorical params (`cat_smooth`, `max_cat_threshold`, `min_data_per_group`, `cat_l2`), `categorical_feature` semantics (int32 casting, negative = missing) |
| https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html | native categorical support via `enable_categorical`, optimal partitioning, `max_cat_to_onehot`, vector leaf added in 3.4.0 |
| https://catboost.ai/docs/en/features/categorical-features | CatBoost uses CTRs for high-cardinality categoricals; one-hot threshold via `one_hot_max_size` (CPU default 2); explicit warning against one-hot preprocessing |
| https://catboost.ai/docs/en/concepts/speed-up-training | Ordered boosting is the default on small data and expensive; `boosting_type=Plain` and `bootstrap_type=Bernoulli` are the documented CPU speed-ups |
| https://interpret.ml/docs/ebm.html | EBM is a GA2M glassbox: cyclic gradient boosting GAM with automatic pairwise interactions |
| https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html | API: `feature_types` including `nominal`, `interactions="3x"`, `outer_bags=14`, `missing`, `min_cat_samples`, `cat_smooth`, `n_jobs` |
| https://pytabkit.readthedocs.io/en/latest/models/01_sklearn_interfaces.html | `RealMLP_TD_Classifier` and TD/HPO/Ensemble variants; automatic preprocessing; missing numerics must be imputed |
| https://arxiv.org/abs/2407.04491 | RealMLP paper: competitive with GBDTs across 90 meta-test datasets, CPU time-accuracy trade-off |
| https://arxiv.org/abs/2410.24210 | TabM (ICLR 2025): parameter-efficient MLP ensembles; best tabular DL model; GBDT remains the strong baseline |
| https://github.com/PriorLabs/TabPFN | CPU note: TabPFN-3/3.5/3.5-Fast allow up to 5,000 samples on CPU; Python 3.10+ |
| https://docs.priorlabs.ai/models | current TabPFN lineup and per-model row/column limits (no v4 exists) |
| https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html | stacking with OOF base predictions and a meta-learner |
| https://pypi.org/pypi/<package>/json | `requires_python` and latest versions checked live: lightgbm 4.7.0, xgboost 3.4.1 (>=3.12), catboost 1.2.10, tabpfn 10.3.0 (>=3.10), pytabkit 1.8.0 (>=3.10), tabm 0.0.3 (>=3.9), interpret 0.7.8, ngboost 0.6.1, optuna 5.1.0, scikit-learn 1.10.0 (>=3.12) |

## 5. UNVERIFIED / limits

- Expected gains are judgements, not measurements; the champion's fold std is 0.0042, so most estimates are noise-sized.
- `interpret` Windows wheel availability was not tested (package not installed).
- CatBoost's exact handling of NaN values inside `cat_features` is not documented on the pages read; verify on the first run.
- RealMLP CPU wall time on this machine was not measured.
- TabPFN weight license terms were not fully reviewed; the CPU sample limit is the decisive blocker regardless.
- No holdout file was read; no repo file was modified.
