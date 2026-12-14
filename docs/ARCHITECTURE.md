# Overbook Classification Architecture

Canonical architecture for `Adham-Classification` (City Hotel `H2.csv`, CSE382 Task B).

> **Historical note:** Earlier phase-1 exploration benchmarked 41–47 model variants on a deduplicated 52,580-row split (preserved in `docs/PROJECT-REPORT.md`, `docs/DATA-REPORT.md`, and `docs/classification-report.md`). The current canonical codebase consolidates into the clean 4-family keep-all pipeline documented below.

```text
H2.csv  (pointer only, never committed to git)
   |
   v
[0] SCHEMA        classification/schema.py
    24 PREBOOKING_COLUMNS (15 numeric incl. IsCompany + 9 categorical incl. Agent),
    9-column BANNED leakage firewall, fine_group_key, coarse_group_key
   |
   v
[1] DATA          classification/data.py
    prepare | inspect | leakage | clean | split | pipeline-spec
    -> normalise (strip first, 8 NA markers, IsCompany, clean_agent_id)
    -> drop_impossible_glitches (TotalGuests==0, Babies>4, ADR>1000, ADR<0; keeps all valid room rows)
    -> 80/20 coarse-grouped StratifiedGroupKFold -> data/processed/{clean,train,holdout}.csv + holdout.lock.json (SHA-256)
   |
   v
[2] FEATURES      classification/features.py
    BookingFeatureEngineer (24 raw -> 50 engineered, or 24 raw-only for ablation)
    4 preprocessing branches (all fitted strictly inside training folds):
      - native_cat          (LightGBM: median+indicator, RareCategoryGrouper -> pandas category)
      - tree_target_enc     (RandomForest: median+indicator, CoarseGroupTargetEncoder + FrequencyEncoder + OHE)
      - linear_neural       (LogReg, MLP: SignedLog1p+RobustScaler, StandardScaler, CoarseGroupTargetEncoder + Freq + OHE)
      - linear_unsupervised (PCA, LDA: ZERO target encoding; SignedLog1p+RobustScaler, StandardScaler, RareCategoryGrouper+OHE)
   |
   v
[3] MODELS        classification/models.py
    4 families / 8 registered variants (baseline + Optuna-tuned per family),
    representation axis raw | pca | lda, feature_set engineered | raw,
    build_pipeline(name, seed, representation, feature_set)
   |
   v
[4] EXPERIMENTS   classification/run.py
    matrix           -> trials.jsonl + predictions/*.npz (triple-view + coarse-block bootstrap)
    tune             -> Optuna TPE studies (*_optuna.json)
    feature-ablation -> Raw-24 vs Engineered 5-fold coarse-grouped ablation
    dimreduce        -> strictly unsupervised per-fold PCA(95%) / LDA(1) study across 4 families
    dedup-ablation   -> keep-all grouped vs dedup-train grouped vs keep-all random
    temporal-check   -> forward-in-time drift sanity check (< 2017-01-01 vs >= 2017-01-01)
    sweep            -> calibration (Brier, log loss, 10-bin ECE) + threshold/cost table (FN:FP 1:2, 1:3)
    audit            -> final_audit.json + curves + permutation importance (single use, SHA-256 lock)
   |
   v
[5] EVIDENCE      classification/report.py
    leaderboard | compare | dimreduce | write-report
   |
   v
[6] SERVING       classification/serve.py
    train   -> classification/artifacts/<variant>.joblib + manifest.json (with SHA-256 & threshold)
    predict -> cancel_probability for 24 pre-booking fields (JSON or CSV; rejects banned columns)
```

Orchestration & Colab helpers:
- `classification/experiments/taskb_pipeline.py` — resumable end-to-end runner (`tune -> patch -> matrix -> dimreduce -> dedup-ablation -> temporal-check -> sweep -> serve -> audit -> report`).
- `colab/taskb_full_pipeline.ipynb` & `colab/AGENT-PROMPT.md` — single merged Colab runner.

## Registered Model Families (12 Canonical Variants)

| family | variants | preprocessing | role |
| --- | --- | --- | --- |
| `linear` | `logreg_baseline`, `logreg_tuned` | `linear_neural` | interpretable linear baseline & tuned challenger |
| `bagging` | `rf_baseline`, `rf_tuned` | `tree_target_enc` | variance-reducing non-boosting tree ensemble |
| `boosting` | `lgbm_baseline`, `lgbm_tuned`, `catboost_baseline`, `catboost_tuned`, `xgboost_baseline`, `xgboost_tuned` | `native_cat` / `catboost_cat` | primary high-performing tabular family (per-fold native categorical splits + optional GPU + OOF ensemble via `run.py ensemble`) |
| `neural` | `mlp_baseline`, `mlp_tuned` | `linear_neural` | deep/neural tabular paradigm |

## Invariants

- **Prediction point:** the instant the guest clicks Book Now. No post-booking field is ever a feature.
- **Zero leakage inside folds:** every stateful transform (`SimpleImputer`, scalers, `RareCategoryGrouper`, `FrequencyEncoder`, `CoarseGroupTargetEncoder`, `PCA`, `LDA`) fits strictly inside each training fold.
- **Strictly unsupervised PCA:** PCA never consumes target-encoded features (`linear_unsupervised` only).
- **Group-aware splits & target encoding:** outer split, CV folds, and internal target-encoding folds all respect `coarse_group_key`.
- **Single-use holdout:** `holdout.csv` is read-only and SHA-256 locked, read once by `run.py audit --confirm-final`.
- **No silent drops:** failed or skipped trials are always logged and surfaced in leaderboards.
