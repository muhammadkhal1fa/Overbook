# Overbook architecture

One repo, five layers, five core scripts plus Colab helpers.

```text
H2.csv  (pointer only, never in the repo)
   |
   v
[1] DATA          classification/data.py
    prepare | inspect | leakage | clean | split | pipeline-spec
    -> data/processed/{clean,train,holdout}.csv + holdout.lock.json (SHA-256)
    -> data/processed_nodedup/  (same chain, --keep-duplicates)
    feature contract: 34 FEATURES + IsCanceled, leakage firewall BANNED
   |
   v
[2] MODELS        classification/models.py
    47 variants / 8 families, preprocessing branches (ordinal, ohe_*, target_enc),
    representation axis raw | pca | lda, build_pipeline(name, seed, representation)
   |
   v
[3] EXPERIMENTS   classification/run.py
    matrix  -> trials.jsonl + predictions/*.npz (+ optional models/*.joblib)
    tune    -> Optuna TPE studies (*_optuna_search.json)
    sweep   -> threshold business tables
    audit   -> final_audit.json   (single use, verifies the holdout lock)
   |
   v
[4] EVIDENCE      classification/report.py
    leaderboard -> leaderboard.md/.csv, failures.csv
    compare     -> merged dev/holdout leaderboards + plots
    dimreduce   -> PCA/LDA study per family
   |
   v
[5] SERVING       classification/serve.py
    train   -> classification/artifacts/<variant>.joblib + manifest.json
    predict -> cancel_probability for raw H2 rows or engineered features
```

Colab helpers (`colab/`):

```text
colab/modern_setup.py   install + verify optional modern-family packages
colab/modern_run.py     run every runnable modern variant, then the leaderboard
colab/modern_benchmark.ipynb  one pasteable notebook that does setup, data upload and run
```

## Model families (47 variants)

| family | n | what it is | role in the project |
|---|---:|---|---|
| linear | 7 | LogisticRegression (L2/L1, weighted, rare-OHE, robust) + SGD | interpretable floor |
| bagging | 5 | RandomForest, ExtraTrees | variance reduction, strong non-boosting baseline |
| boosting | 17 | HistGB, XGBoost, LightGBM, CatBoost (baseline + tuned + Optuna) | the winning family |
| kernel | 2 | RBF-SVM baseline/tuned | nonlinear margin baseline (weak here) |
| deep | 2 | MLP 64 / 128-64 | neural baseline |
| calibration | 5 | sigmoid/isotonic wrappers | probability-quality technique |
| ensemble | 3 | voting + two stackings | combine decorrelated families |
| modern | 6 | xRFM, GRANDE, RuleFit, EBM, additive HGB, AdaBoost | 2025-26 method coverage |

## Presentation set

All 47 variants stay registered so every past result remains reproducible, but the submitted
report presents 14 variants in 6 families:

| family | presented variants |
|---|---|
| linear | `logreg_l2_balanced`, `logreg_l1_balanced` |
| bagging | `rf_250_balanced` |
| boosting | `histgb_plain` (baseline), `histgb_optuna`, `lgbm_optuna`, `xgb_optuna`, `catboost_optuna` |
| kernel | `svm_rbf_tuned` |
| deep | `mlp_128_64` |
| modern | `hgb_no_interactions`, `adaboost_d3`, `rulefit_300`, `xrfm_d` |

Cut from the presentation, kept in the registry and the research notes:
- **calibration** and **ensemble** as families - they are techniques applied on top of other
  models, already covered in the techniques section (`calibrated_histgb_sigmoid`, `ensemble_stacking_next`).
- duplicate configurations of the same method (`histgb_tuned`, `lgbm_tuned`, `xgb_tuned`,
  `catboost_tuned`, extra RF/ET/MLP/SGD/logreg settings).

This set still covers every requirement: 4 baseline/tuned pairs, PCA/LDA across families,
a leakage audit, and a modern-methods showcase.

## Invariants

- Prediction point: the instant the guest clicks Book Now. No post-booking field is ever a feature.
- Every data-dependent transform is fitted inside the sklearn pipeline on training folds only.
- The holdout is read exactly once, by `run.py audit --confirm-final`, after the SHA-256 lock check.
- `H2.csv` and generated data/results stay out of git; only code, docs and tracked summaries are committed.
- Failed and skipped trials are always surfaced, never silently dropped.
