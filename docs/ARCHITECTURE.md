# Overbook Classification Architecture (`Merged-Classification`)

Simplified, leakage-free, discussion-ready architecture for City Hotel `H2.csv` (CSE382 Task B).

> **Historical note:** Earlier phase-1 exploration benchmarked 41–47 variants on a deduplicated 52,580-row split (archived in `docs/PROJECT-REPORT.md`, `docs/DATA-REPORT.md`, and `docs/classification-report.md`). `Merged-Classification` consolidates the best ideas from both `Adham-Classification` and `origin/classification` into **2 unsupervised preprocessing branches** and **4 tabular models**.

```text
H2.csv  (external pointer, never committed)
   |
   v
[0] SCHEMA        classification/schema.py
    24 PREBOOKING_COLUMNS (15 numeric incl. IsCompany + 9 categorical incl. Agent),
    9-column BANNED leakage firewall, fine_group_key, coarse_group_key (vectorized)
   |
   v
[1] DATA          classification/data.py
    strip whitespace -> 8 NA markers -> IsCompany -> clean_agent_id
    -> drop_impossible_glitches (170 typos: TotalGuests==0, Babies>4, ADR>1000, ADR<0; keeps all 79,160 valid room rows)
    -> 80/20 coarse-grouped StratifiedGroupKFold -> data/processed/{clean,train,holdout}.csv + holdout.lock.json (SHA-256)
   |
   v
[2] FEATURES      classification/features.py
    BookingFeatureEngineer (24 raw -> 50 engineered, or 24 raw-only for ablation)
    2 strictly unsupervised, per-fold preprocessing branches (ZERO target encoding):
      - native_cat  (LightGBM, XGBoost: median+indicator, RareCategoryGrouper -> pandas category)
      - scaled_ohe  (LogReg, RF, dense_control, PCA, LDA: median+indicator, SignedLog1p+RobustScaler, StandardScaler, RareCategoryGrouper+OHE)
   |
   v
[3] MODELS        classification/models.py
    4 tabular models / 8 registered variants (baseline + Optuna-tuned):
      - Linear:   logreg_baseline, logreg_tuned    (scaled_ohe)
      - Bagging:  rf_baseline, rf_tuned            (scaled_ohe)
      - Boosting: lgbm_baseline, lgbm_tuned        (native_cat, CUDA auto-detect)
      - Boosting: xgboost_baseline, xgboost_tuned  (native_cat)
    Representations: raw | dense_control | pca (95%) | lda (1)
   |
   v
[4] EXPERIMENTS   classification/run.py
    Core 5-step flow:
      tune (multivariate TPE + MedianPruner + fingerprinted SQLite) -> matrix (3 seeds x 5 folds)
      -> dimreduce (unsupervised PCA/LDA + dense_control) -> sweep (Brier/ECE + exact OOF F1 + FN:FP 1:2, 1:3)
      -> audit (single-use SHA-256 locked holdout + permutation importance)
    Optional appendix proofs: feature-ablation | dedup-ablation | temporal-check | ensemble | bootstrap (2,000 paired draws)
   |
   v
[5] SERVING & UI  classification/serve.py + classification/gui.py
    Self-contained .joblib pipeline + manifest.json (SHA-256, exact threshold, 24 raw fields, leakage guard)
    + Tkinter single-booking demo GUI (zero training CSV needed at inference)
```

## Registered Models (8 Variants, 3 Paradigms, 2 Preprocessors)

| paradigm | model | variants | preprocessing |
| --- | --- | --- | --- |
| Linear | `LogisticRegression` | `logreg_baseline`, `logreg_tuned` | `scaled_ohe` |
| Bagging | `RandomForest` | `rf_baseline`, `rf_tuned` | `scaled_ohe` |
| Boosting | `LightGBM` | `lgbm_baseline`, `lgbm_tuned` | `native_cat` |
| Boosting | `XGBoost` | `xgboost_baseline`, `xgboost_tuned` | `native_cat` |

## Invariants
- Prediction point: instant guest clicks **Book Now**.
- Zero Target Encoding anywhere: all preprocessing is 100% unsupervised and fitted strictly inside each training fold.
- Coarse reservation grouping prevents both exact duplicate clones and sibling rooms from crossing train/val/holdout splits.
- Single-use holdout: `holdout.csv` is read-only and SHA-256 locked, evaluated once via `run.py audit --confirm-final`.
