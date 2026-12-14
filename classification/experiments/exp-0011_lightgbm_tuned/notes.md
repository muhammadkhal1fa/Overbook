# exp-0011 - LightGBM - Tuned (Selected / Winner)

## Hypothesis and motivation

Tune the strongest baseline family (LightGBM, exp-0003) with Optuna to see if hyperparameter search improves ranking on the locked `split_v2` protocol without adding leakage. The tuned candidate is compared against the previous best committed models (exp-0003 baseline and exp-0005 CatBoost+LightGBM ensemble) and selected as the final model if it is at least as good on held-out test while remaining simple.

## Prediction point and feature set

- Prediction point: confirmation time
- Target: `IsCanceled`
- Development rows: 67,433
- Test rows: 11,897
- Positive rate: 41.73%

Same 26 non-leakage features as exp-0003 (15 numeric + 11 categorical). Metadata (`row_index`, `group_id`, `split`, `cv_fold`) and leakage columns (`ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`) are excluded.

## Data cleaning and encoding

- Same as exp-0003: row-local normalization in `prepare_xy` / native categorical prep, categorical `category` dtype with `"Unknown"` fill, categories learned from development and reused for test.
- No scaling, no one-hot encoding, no PCA/LDA.
- Preprocessing fit per CV fold via the experiment runner; test evaluated once.

## Model and hyperparameters

Tuned with Optuna (60 trials, 0 pruned, `mean_fold_roc_auc`) on the same 10 group-aware folds (`classification/artifacts/tuning/lightgbm/best_params.json`). Best trial #59:

```text
LGBMClassifier(
    n_estimators=800,
    learning_rate=0.022861938741166956,
    num_leaves=193,
    min_child_samples=16,
    feature_fraction=0.6771606786575532,
    bagging_fraction=0.8789462580196821,
    bagging_freq=1,
    reg_lambda=0.45950556156377886,
    reg_alpha=0.0016446644649558253,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)
```

## Cross-validation protocol and metric

- 10-fold `StratifiedGroupKFold` using precomputed `cv_fold` (`split_v2`)
- No group appears in more than one fold; test evaluated once after selection
- Primary metric: ROC-AUC; secondary: PR-AUC, accuracy, precision, recall, F1, confusion matrix
- Threshold strategy: maximize F1 on pooled OOF predictions (also report fixed 0.5)

## Results

### Cross-validation

| Metric | Mean | Std |
|---|---:|---:|
| ROC-AUC | 0.9446 | 0.0063 |
| PR-AUC | 0.9341 | 0.0068 |
| Accuracy | 0.8643 | 0.0090 |
| Precision | 0.8323 | 0.0141 |
| Recall | 0.8452 | 0.0094 |
| F1 | 0.8385 | 0.0099 |

Per-fold ROC-AUC ranged from ~0.9324 to 0.9527 (see `cv_results.csv`).

### Out-of-fold predictions

Selected F1-optimal threshold: `0.416601`

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9446 |
| PR-AUC | 0.9341 |
| Accuracy | 0.8642 |
| Precision | 0.8321 |
| Recall | 0.8452 |
| F1 | 0.8386 |

Confusion matrix at the selected threshold:

```text
[[34502,  4791],
 [ 4334, 23806]]
```

At fixed 0.5 threshold, OOF accuracy is 0.8657 and F1 is 0.8334.

### Test set

| Metric | F1-optimal threshold (0.4166) | Fixed 0.5 |
|---|---:|---:|
| ROC-AUC | 0.9379 | 0.9379 |
| PR-AUC | 0.9261 | 0.9261 |
| Accuracy | 0.8528 | 0.8556 |
| Precision | 0.8204 | 0.8520 |
| Recall | 0.8285 | 0.7912 |
| F1 | 0.8244 | 0.8205 |

Confusion matrix at the selected threshold:

```text
[[6035,  900],
 [ 851, 4111]]
```

The OOF-to-test ROC-AUC gap is about 0.0067.

## Comparison

| Metric | exp-0003 LightGBM baseline | exp-0005 Ensemble (Cat+LGBM) | exp-0011 LightGBM tuned |
|---|---:|---:|---:|
| CV ROC-AUC | 0.9422 | 0.9439 | 0.9446 |
| OOF ROC-AUC | 0.9422 | 0.9439 | 0.9446 |
| Test ROC-AUC | 0.9339 | 0.9378 | 0.9379 |
| Test PR-AUC | 0.9218 | 0.9252 | 0.9261 |
| Test F1 | 0.8181 | 0.8207 | 0.8244 |

Paired block-bootstrap (2000 resamples, group blocks, seed 42), exp-0011 minus exp-0005:
- OOF ROC-AUC delta: +0.00068 (95% CI [-0.00001, 0.00135], p_direction=0.028) — marginal, CI touches 0.
- Test ROC-AUC delta: +0.00012 (95% CI [-0.00367, 0.00300], p_direction=0.408) — no meaningful difference.

## Decision

Status: selected (winner)

Reason: exp-0011 is the best single-model result and is effectively tied with the exp-0005 ensemble on held-out test while being slightly better on CV/OOF and simpler to deploy/maintain (one model, no blend). The improvement over the ensemble is not statistically decisive on the test set, but there is no evidence the ensemble is better either; we lock exp-0011 as the final classification model for its simplicity and top overall score.

## Next steps

- Use `classification/artifacts/experiments/exp-0011_lightgbm_tuned/model.joblib` with `src.inference.predict`/`gui` for demo/inference.
- If more time: try tuned CatBoost/XGBoost and a tuned CatBoost+LightGBM blend to confirm no material gain.
- Keep exp-0005 as the strongest ensemble reference.

## Commit and date

- Date: 2026-12-14
- Owner: Ali-Abdelgawad
