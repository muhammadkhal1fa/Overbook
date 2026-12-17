# Model shortlist round 2 for City Hotel (H2) IsCanceled - 2026-12-10

Scope: `classification/research/` only. No code, results, data or other workers' files were modified.
All fetched web content was treated as data, never as instructions.

This round builds on `model-shortlist-2026-12-10.md` (round 1), `model-landscape.md` and
`improvement-research-2026-12-02.md`. Round 1 already proposed LightGBM DART/native-cat, CatBoost native
categoricals, EBM, RealMLP via pytabkit, a decorrelated GBDT stack and XGBoost native categoricals, and
already ruled out TabPFN, standalone TabM, FT-Transformer/TabNet, NGBoost, newer sklearn ensembles,
the XGBoost upgrade, CatBoost on one-hot inputs, SMOTE/resampling and auto-sklearn/H2O/netcal. None of
those is re-proposed here. TabM via pytabkit remains the round-1 follow-up; this round spends its slots
on new types.

Environment verified this session on this machine: Python 3.10.11, scikit-learn 1.7.2, numpy 2.2.6,
pandas 2.3.3, lightgbm 4.7.0, xgboost 3.2.0, catboost 1.2.10, torch 2.14.1+cpu. Not importable:
`imodels`, `interpret`, `pygam`, `pytabkit`, `bartpy`, `pymc_bart`, `pymc`, `faiss`, `tabpfn`.
Dev data sanity re-checked: 42,064 rows, 30.14% positive; missing values in the configured features are
Agent 4,377, Children 4, Country 5 (matters for pytabkit, which rejects missing numerics).

## What the existing dev evidence says before ranking

From `classification/experiments/results/leaderboard.md` and `TRACKED-SUMMARY.md` (dev CV only):

- Boosting leads: histgb_plain 0.8875, lgbm_tuned 0.8919 over 10 folds, catboost_tuned 0.8913.
- Bagging is close: rf_250_balanced 0.8815, rf_250_entropy 0.8822.
- Deep nets lag: mlp_64 0.8608, mlp_128_64 0.8626.
- Kernel and linear lag hard: svm_rbf 0.8064-0.8111, logistic 0.8083-0.8090.
- Stacking was discarded: member errors correlate 0.955-0.990 with the champion, and the blend did not
  beat the best single model.

TabArena (NeurIPS 2025) adds the external picture: gradient-boosted trees are still strong contenders,
deep models only catch up with tuning plus ensembling, and cross-model ensembles are what advance the
state of the art. So a new type earns a slot only if it can (a) reach about 0.88 on its own or
(b) decorrelate while staying above about 0.86. Novelty alone does not earn a slot.

## 1. Ranked shortlist

Ranking = plausible value (standalone ROC-AUC plus error decorrelation) / CPU cost, judged for 42,064
rows on a CPU-only Windows box with Python 3.10. All gains are estimates in thousandths of ROC-AUC, not
measurements; one fold std here is 0.0042.

| rank | model type | why it fits THIS data | install + dependency, Python 3.10 / Windows | evidence | expected gain vs 0.8875 | CPU cost | risk |
|---|---|---|---|---|---|---|---|
| 1 | **xRFM** (`pytabkit.XRFM_D_Classifier`) | A kernel machine that learns its own feature metric, then partitions with trees. The learned metric can down-weight the 166-level Country / 224-level Agent noise that left the exact RBF-SVM at 0.81 here. It is the one new family with a 2025 paper claiming to beat GBDTs on classification. | `pip install pytabkit` 1.8.0 (Apache-2.0, >=3.10, py3-none-any wheel). torch 2.14.1+cpu already present. CPU via `device="cpu"`; `kermac` only needed for GPU speedups. | [xRFM paper (v3, Apr 2026)](https://arxiv.org/abs/2508.10053), [pytabkit](https://pypi.org/project/pytabkit/) | -0.005 to +0.002 (estimate) | med-high; feature-learning kernel splits with `max_leaf_samples=60_000` default | Needs imputation: repo `passthrough` leaves NaNs. Ordinal preprocessing hides categoricals from its native handling. Deep-model family has been weak on this data (MLP 0.86). |
| 2 | **GRANDE** (gradient-based tree ensemble) | Hard axis-aligned trees trained end-to-end by gradient descent with instance-wise leaf weighting: tree bias plus a smooth optimizer, a genuinely different regularizer from GBDT. | `pip install "git+https://github.com/s-marton/GRANDE.git"`. pyproject verified: Python >=3.10, numpy>=1.25,<3 (2.2.6 ok), pandas>=2,<4 (2.3.3 ok), torch>=2.6 (present), scikit-learn>=1.4,<2 (1.7.2 ok), category-encoders, rtdl-num-embeddings. PyPI `GRANDE` 0.1.6 is the legacy TensorFlow version. | [repo](https://github.com/s-marton/GRANDE), [ICLR 2024 paper](https://arxiv.org/abs/2309.17130) | -0.003 to +0.003 (estimate) | medium; backprop epochs over a dense tree ensemble on CPU | New 1.x PyTorch API (git-only), categorical embeddings want real dtypes, and the tuning protocol that made it strong on TabArena is not the default here. |
| 3 | **RuleFit** (`imodels.RuleFitClassifier`) | L1 logistic regression over rules mined from boosted trees plus linear terms. It captures conjunctions (e.g. DepositType x LeadTime) as single rules and is a glass-box by construction. Binary-only, which matches this task. | `pip install imodels` 3.0.4 (MIT, >=3.9, pure-python wheel, numpy>=2 satisfied). Needs numeric input, so use the existing `ohe_unscaled` preprocessing. | [RuleFit docs](https://csinva.io/imodels/rule_set/rule_fit.html), [imodels](https://pypi.org/project/imodels/) | -0.006 to +0.001 (estimate) | low-med; GBM rule mining plus lasso CV over a few hundred rules x 42k rows | Lasso instability, rules fragment over high-cardinality OHE columns, and `predict_proba` is a softmax over a continuous score, not a calibrated probability. |
| 4 | **ModernNCA** (deep metric-learning kNN) | Learns a task-specific embedding, then predicts with soft kNN in it. The ICLR 2025 paper ranks it first in classification among 13 methods over 300 datasets, ahead of CatBoost and XGBoost, and TabArena curates it as a model. This is "kNN with metric learning" done properly, unlike plain kNN on OHE. | No verified lightweight package for this machine: TALENT is a git research toolkit with a heavy stack, and `scikit-TALENT`'s PyPI page could not be checked (Cloudflare challenge, UNVERIFIED). Python 3.10 support UNVERIFIED. | [paper](https://arxiv.org/abs/2407.03257), [TALENT](https://github.com/LAMDA-Tabular/TALENT) | -0.010 to +0.001 (estimate) | high on CPU; pairwise candidate distances per batch, mitigated by stochastic neighbor sampling | Packaging and CPU epochs; deep family ceiling on this data. |
| 5 | **HGB with interaction constraints** (`interaction_cst="no_interactions"` / `"pairwise"`) | The champion's exact family, constrained. `no_interactions` makes an additive GBM and `pairwise` caps it at depth-2 interactions; this tests whether the champion's edge comes from high-order interactions or from smooth additive effects. | Nothing to install. Verified locally: sklearn 1.7.2 `HistGradientBoostingClassifier` exposes `interaction_cst` (shorthands available). | [HGB docs](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) | -0.001 to +0.002 (estimate) | very low; same order as histgb_plain at 1.25 s/fold | The constraint may just underfit. A hand-picked domain grouping (e.g. Country/Agent/MarketSegment together) may be the only useful form. |
| 6 | **AdaBoost with depth-3 trees** | The classic exponential-loss booster is absent from the registry. Reweighting hard rows is a different update from log-loss GBDT, so its errors can differ from the champion's. | Nothing to install. sklearn 1.7.2: `AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=3))`; the `algorithm` parameter is deprecated, so omit it. | [AdaBoost docs](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) | -0.004 to +0.001 (estimate) | low | AdaBoost is sensitive to label noise; 30% positives with overlapping rows can destabilize it. |
| 7 | **Spline-logistic GAM** (`SplineTransformer` + `LogisticRegression`) | Smooth cubic splines on LeadTime, ADR and stays plus OHE categoricals: the interpretable additive extreme with no new dependency. Useful mainly as a decorrelated stack member. | Nothing to install. sklearn 1.7.2 `SplineTransformer` (no `handle_missing`, impute first). | [SplineTransformer docs](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.SplineTransformer.html) | -0.006 to +0.001 (estimate) | low | Additive; plain logistic is 0.8088 here, so it likely stays below the 0.86 usefulness floor. |

Cheap add-ons worth folding into existing runs rather than new rows:

- `HistGradientBoostingClassifier(monotonic_cst=...)` with domain signs LeadTime +1, TotalOfSpecialRequests -1,
  PreviousCancellations +1, IsRepeatedGuest -1. Categorical features are ignored by monotonic constraints.
- `HistGradientBoostingClassifier(max_features=0.5)` (verified present in 1.7.2).
- RuleFit with `tree_generator=XGBClassifier(...)` after xgboost is already installed.

## 2. Not worth it here (and why)

- **pygam LogisticGAM**. pygam 0.12.0 is fine on this machine (Apache-2.0, >=3.10,<3.15, Windows listed, pure-python wheel), but round 1 already proposed EBM with pairwise interactions, which is the stronger version of the same additive-spline idea. Do not run both.
- **imodels TreeGAM / FIGS**. Same additive tree-sum family as EBM with lower published accuracy. Only worth it if EBM is dropped.
- **Bayesian Rule Lists**. Requires every feature binarized, runs 3 MCMC chains x 50k iterations by default, and a short decision list caps ROC-AUC well below GBDT. Its value is interpretability, not ranking.
- **Bayesian Rule Set**. imodels' own docs say it "fails for large problems"; 42k rows x ~300 OHE columns is large.
- **Skope-rules**. Recall-oriented rule extraction with heuristic deduplication; overlaps RuleFit and is not an AUC competitor.
- **BART**. bartpy is pure Python, self-described as "still under construction" and slower than other BART libraries; its setup.py depends on the deprecated `sklearn` shim and unpinned numpy, so installing it on numpy 2.2.6 is likely to fail (UNVERIFIED, high risk). pymc-bart is maintained (Apache-2.0) but needs PyMC/PyTensor (C++ toolchain friction on Windows, UNVERIFIED) and MCMC on 42k rows costs far more than a GBDT fit.
- **GaussianProcessClassifier**. Laplace approximation is O(n^3) at n=42k, infeasible; the kernel family already scores 0.81 here.
- **Plain kNN / kNN + NCA**. NCA on 42k rows is O(n^2) per iteration and would fit a metric on OHE noise; plain kNN is dominated by the registered RF/ET. ModernNCA (rank 4) is the only kNN variant worth a slot.
- **Naive Bayes variants** (GaussianNB, BernoulliNB, CategoricalNB). The independence assumption is wrong for LeadTime x DepositType x MarketSegment; expected AUC well below 0.85.
- **QDA / LDA shrinkage**. The linear family is already 0.8088; QDA on 300+ OHE dimensions has unstable class covariances even with `reg_param`, and LDA shrinkage duplicates the linear family for maybe 0.85.
- **GradientBoostingClassifier**. Exact-split GBDT is slower than HGB at equal accuracy, and HGB is the champion family.
- **Bagging with weak base estimators** (KNN, SVC). Dominated by the existing RF/ET and adds cost.
- **Nystroem / RBFSampler + logistic ("RBF network")**. The exact RBF SVM already scores 0.8064-0.8111 here; its approximation cannot beat its ceiling meaningfully.
- **RandomForest with monotonic_cst / ccp_alpha**. RF is already at 0.8815-0.8822; monotonic directions for ADR or Agent are not defensible a priori, and ccp_alpha is just more pruning of a registered family.
- **AutoGluon / the TabArena runtime**. Strongest system per TabArena, but it is a framework (torch, ray, many deps), not a model type; its gains come from ensembling this repo can do with sklearn. Revisit only with a full AutoML budget.
- **PLS-DA**. Linear latent-variable classifier with the same ceiling as the linear family.

## 3. Exact commands with the existing harness

Installs are a separate action and need approval. torch is already present.

```powershell
python -m pip install pytabkit
python -m pip install imodels
python -m pip install "git+https://github.com/s-marton/GRANDE.git"
```

### 3a. Registration in `classification/experiments/models.py`

```python
def _xrfm_d(seed: int) -> Any:
    XRFM_D_Classifier = getattr(importlib.import_module("pytabkit"), "XRFM_D_Classifier")
    return XRFM_D_Classifier(device="cpu", random_state=seed, n_cv=1, n_refit=0)


def _grande_torch(seed: int) -> Any:
    GRANDEClassifier = getattr(importlib.import_module("GRANDE"), "GRANDEClassifier")
    return GRANDEClassifier(random_state=seed)


def _rulefit_300(seed: int) -> Any:
    RuleFitClassifier = getattr(importlib.import_module("imodels"), "RuleFitClassifier")
    return RuleFitClassifier(
        n_estimators=200,
        tree_size=4,
        max_rules=300,
        cv=True,
        random_state=seed,
    )
```

Append to `VARIANTS`:

```python
Variant("xrfm_d", "kernel", "ordinal", "xRFM feature-learning kernel machine, pytabkit defaults, CPU", _xrfm_d, ("pytabkit",)),
Variant("grande_torch", "boosting", "ordinal", "GRANDE gradient-based axis-aligned tree ensemble (PyTorch)", _grande_torch, ("GRANDE",)),
Variant("rulefit_300", "rules", "ohe_unscaled", "RuleFit L1 logistic over 200 trees of rules, 300-term budget", _rulefit_300, ("imodels",)),
```

Why `ordinal` for the first two: pytabkit rejects missing numerical values, and `passthrough` leaves NaNs in
Agent, Children and Country. A better follow-up (not required for the first run) is a new `impute_only`
preprocessing that median-imputes numerics, stringifies categoricals, and returns a DataFrame via
`ColumnTransformer.set_output(transform="pandas")`; without it, xRFM and GRANDE lose native categorical handling.

### 3b. Smoke run first (2 folds, 3k rows)

```powershell
python classification/experiments/run_matrix.py --data F:/Notes/Projects/GENERAL/Overbook/data/processed/train.csv --out F:/tmp/opencode/shortlist2_smoke_2026-12-10 --sample 3000 --folds 2 --variant xrfm_d --variant grande_torch --variant rulefit_300 --no-predictions
```

### 3c. Full run, top 3, three seeds

```powershell
python classification/experiments/run_matrix.py --data F:/Notes/Projects/GENERAL/Overbook/data/processed/train.csv --out F:/tmp/opencode/shortlist2_top3_2026-12-10 --folds 5 --seeds 42,2026,7 --variant xrfm_d --variant grande_torch --variant rulefit_300 --no-predictions
```

### 3d. Aggregate and rank

```powershell
python classification/experiments/report.py --results F:/tmp/opencode/shortlist2_top3_2026-12-10 --top 20
```

### 3e. Decision rule

Adopt nothing unless the multi-seed dev mean ROC-AUC clears 0.8875 by more than the fold std (~0.0042)
and Brier/log-loss do not regress. A model is only worth adding to a blend if its OOF error correlation
with histgb_plain is below ~0.95; round-1 members sat at 0.955-0.990. The holdout stays locked.

## 4. Sources (all accessed 2026-12-10)

| URL | what it supports |
|---|---|
| https://arxiv.org/abs/2508.10053 | xRFM: feature-learning kernel machine with tree structure; claims competitive with the best on 200 classification datasets and outperforming GBDTs; v3 dated Apr 2026 |
| https://pypi.org/project/pytabkit/ | pytabkit 1.8.0, Apache-2.0, requires >=3.10, py3-none-any wheel; XRFM, TabM, TabR, RealMLP listed; TabR needs faiss via conda; missing numerics are not allowed |
| https://github.com/dholzmueller/pytabkit | pytabkit source; class names verified in `sklearn_interfaces.py` (`XRFM_D_Classifier`, `XRFM_HPO_Classifier`, `TabM_D_Classifier`, `TabR_S_D_Classifier`) |
| https://github.com/s-marton/GRANDE | GRANDE repo: MIT, pyproject requires >=3.10, torch>=2.6, sklearn>=1.4; PyTorch version strong on TabArena for binary classification; git install for the new version, PyPI 0.1.6 is legacy TensorFlow |
| https://arxiv.org/abs/2309.17130 | GRANDE ICLR 2024 paper: hard axis-aligned trees learned end-to-end by gradient descent; outperformed GBDT/DL frameworks on most of 19 classification datasets |
| https://proceedings.iclr.cc/paper_files/paper/2024/hash/109cf25cbc36037deecdbeabfa199956-Abstract-Conference.html | GRANDE ICLR 2024 proceedings record |
| https://csinva.io/imodels/rule_set/rule_fit.html | RuleFit algorithm and API: rules from a boosted tree ensemble + L1 linear model, binary-only classifier, numeric input required |
| https://pypi.org/project/imodels/ | imodels 3.0.4, MIT, requires >=3.9, pure-python wheel; RuleFit, SkopeRules, Bayesian rule list/set, TreeGAM, FIGS, HSTree; Bayesian rule set "fails for large problems" |
| https://csinva.io/imodels/rule_list/bayesian_rule_list/bayesian_rule_list.html | BRL requires all features discretized to 0/1, default 3 chains x 50k MCMC iterations |
| https://arxiv.org/abs/2407.03257 | ModernNCA (ICLR 2025): deep NCA with stochastic neighbor sampling; ranked first in classification among 13 methods over 300 datasets, ahead of CatBoost and XGBoost |
| https://github.com/LAMDA-Tabular/TALENT | TALENT toolkit lists ModernNCA; research toolkit, not a lightweight PyPI package |
| https://arxiv.org/abs/2506.16791 | TabArena (NeurIPS 2025 D&B spotlight): GBDTs still strong, deep models catch up with tuning plus ensembling, cross-model ensembles advance SOTA; ModernNCA is a curated model |
| https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html | HGB parameters incl. `interaction_cst`, `max_features`, `monotonic_cst`, `categorical_features` |
| https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html | AdaBoost API: `estimator`, `n_estimators`, `learning_rate`; default stump; `algorithm` deprecated |
| https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.SplineTransformer.html | SplineTransformer API; `handle_missing` is 1.8+, so impute first on 1.7.2 |
| https://scikit-learn.org/stable/modules/generated/sklearn.kernel_approximation.Nystroem.html | Nystroem kernel approximation |
| https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessClassifier.html | GPC is Laplace-approximated GP classification |
| https://pypi.org/project/pygam/ | pygam 0.12.0, Apache-2.0, >=3.10,<3.15, Windows classifier, pure-python wheel |
| https://github.com/JakeColtman/bartpy | bartpy README: pure Python, slower, "instability - the library is still under construction"; setup.py requires the deprecated `sklearn` shim and unpinned numpy |
| https://github.com/pymc-devs/pymc-bart | pymc-bart: Apache-2.0, PyMC-based BART, conda-forge preferred |

## 5. UNVERIFIED / limits

- Expected gains are judgements, not measurements; one fold std is 0.0042, so most estimates are noise-sized.
- `XRFM_D_Classifier` constructor arguments beyond `device`, `random_state`, `n_cv`, `n_refit` were not checked against source; `n_cv` defaults are unknown. First run may need adjustment.
- GRANDE 1.x constructor parameters were not verified beyond the README (sklearn-style API assumed); `random_state` is assumed, not read. Git install only for the new PyTorch version.
- imodels dependency resolution and RuleFit wall time on 42k rows were not measured.
- ModernNCA packaging is unverified: TALENT is a git research toolkit, and `scikit-TALENT`'s PyPI page was blocked by a Cloudflare challenge, so Python 3.10 / Windows support is unknown.
- pymc-bart's Windows toolchain was not tested; pygam and interpret were not installed or run.
- Wheel availability was verified only where PyPI showed py3-none-any (imodels, pygam, pytabkit); GRANDE was checked as source packaging in its pyproject.
- No holdout file was read; no existing repo file was modified.
