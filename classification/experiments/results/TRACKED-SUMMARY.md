# Next-steps results (2026-12-02) — boosters, histgb tuning, thresholds, target encoding, blend

Scope: development data only. The 10,516-row holdout was **not** read and `holdout_audit.py` was **not**
run; the existing holdout score (ROC-AUC 0.8854) stands as the single, already-spent evaluation.
Every number below comes from a run in this session. Champion of record remains `histgb_plain`
(dev 0.8875 across the earlier 3-seed runs, holdout 0.8854).

## Environment

| item | value |
| --- | --- |
| Python | 3.10.11 |
| scikit-learn | 1.7.2 |
| numpy / pandas | 2.2.6 / 2.3.3 |
| lightgbm | 4.7.0 |
| xgboost | 3.2.0 |
| catboost | 1.2.10 (already present, not installed here) |

`python -m pip install lightgbm xgboost` → exit 0, both requirements already satisfied.
`python -c "import lightgbm, xgboost; print(lightgbm.__version__, xgboost.__version__)"` → `4.7.0 3.2.0`, exit 0.

Results directories are gitignored and hold the raw evidence:

- `classification/experiments/results/next_steps/` — Step 1 boosting matrix, Step 4 target encoder, tuning JSON
- `classification/experiments/results/next_steps_eval/` — combined 5-fold run whose out-of-fold predictions feed Step 3 and Step 6
- `classification/experiments/results/next_steps_seed7/` — second-seed replication

## Step 1 — LightGBM and XGBoost on the full development set

`python classification/experiments/run_matrix.py --family boosting --folds 5 --seed 42 --out classification/experiments/results/next_steps` → exit 0, 55 trials, 55 ok, 0 failed, 0 skipped.

42,064 rows, 5 stratified folds, seed 42. Mean ± std over the 5 folds:

| variant | ROC-AUC | std | PR-AUC | F1@0.5 | Brier | log loss | wall/fold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lgbm_tuned | **0.8918** | 0.0045 | 0.7874 | 0.7129 | 0.1317 | 0.3983 | 2.29 s |
| catboost_tuned | 0.8911 | 0.0042 | 0.7860 | 0.7108 | 0.1346 | 0.4073 | 12.65 s |
| xgb_tuned | 0.8885 | 0.0047 | 0.7815 | 0.7107 | 0.1318 | 0.4006 | 4.95 s |
| lgbm_gbdt / lgbm_baseline | 0.8876 | 0.0045 | 0.7793 | 0.7068 | 0.1371 | 0.4128 | 1.06 s |
| histgb_plain (champion) | 0.8874 | 0.0062 | 0.7800 | 0.6790 | 0.1229 | 0.3772 | 1.28 s |
| catboost_ohe / catboost_baseline | 0.8872 | 0.0040 | 0.7788 | 0.7043 | 0.1391 | 0.4197 | 5.07 s |
| histgb_regularized | 0.8813 | 0.0059 | 0.7697 | 0.6658 | 0.1261 | 0.3878 | 1.32 s |
| xgb_hist / xgb_baseline | 0.8787 | 0.0052 | 0.7653 | 0.6980 | 0.1387 | 0.4213 | 2.30 s |

Notes that matter for reading this table:

- `lgbm_gbdt`/`lgbm_baseline`, `catboost_ohe`/`catboost_baseline` and `xgb_hist`/`xgb_baseline` are
  registry aliases built by the same function, so their metrics are identical by construction, not a
  copy-paste error.
- LightGBM and XGBoost now run on all 42,064 rows. The earlier 2-fold / 3,000-row numbers for these
  variants are superseded.
- The boosters trade ROC-AUC against probability quality: `lgbm_tuned` gains about 0.0044 ROC-AUC but
  its Brier is 0.1317 versus 0.1229 for `histgb_plain`.

## Step 2 — Randomised tuning of the histgb family

`python classification/experiments/tune.py --trials 48 --folds 5 --seed 42` (script added this session;
RandomizedSearchCV over `max_iter`, `learning_rate`, `max_leaf_nodes`, `max_depth`,
`min_samples_leaf`, `l2_regularization`, `max_bins`; scoring ROC-AUC, 5-fold StratifiedKFold).

- Best dev CV ROC-AUC **0.8884** (std 0.0049), 48 trials, 559.5 s.
- Selected parameters: `max_iter=448`, `learning_rate=0.1027`, `max_leaf_nodes=45`, `max_depth=7`,
  `min_samples_leaf=27`, `l2_regularization=0.01561`, `max_bins=166`, early stopping on, validation
  fraction 0.1.
- First pass (32–255 `max_bins`) wasted 100 of 240 fits: `ValueError: Categorical feature at index 4 is
  expected to have a cardinality <= ... but actually has a cardinality of 152/154/155`, because Country
  has 155 categories and `max_bins` was drawn below that. The search space was changed to
  160–255 and rerun; the rerun produced the same winning trial and no failed fits.

Registered as a new variant `histgb_tuned` (the original `histgb_plain` untouched, still reproducible):

| variant | seed 42 ROC-AUC | seed 7 ROC-AUC | 10-fold mean | Brier | log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| histgb_plain | 0.8874 | 0.8875 | 0.8874 | 0.1228 | 0.3769 |
| histgb_tuned | 0.8884 | 0.8886 | 0.8885 | 0.1220 | 0.3743 |

Paired per-fold comparison over both seeds: `histgb_tuned − histgb_plain` = **+0.0011 ± 0.0010**
ROC-AUC, 9 wins of 10 folds. Real but small; inside the 0.0042 fold std used for adoption decisions.

## Step 3 — Threshold sweep (development out-of-fold predictions)

`python classification/experiments/threshold_sweep.py --results classification/experiments/results/next_steps_eval --variant lgbm_tuned --variant histgb_plain --variant histgb_tuned --seed 42` → exit 0.
Predictions are the 5 concatenated out-of-fold validation sets, covering all 42,064 development rows.
Base cancellation rate 0.3014, so 10,000 bookings contain about 3,014 cancellations.

`lgbm_tuned` (best dev ROC-AUC):

| threshold | precision | recall | F1 | flagged / 10k | caught / 10k | missed / 10k | false alarms / 10k |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3 | 0.5337 | 0.9224 | 0.6762 | 5209 | 2780 | 234 | 2429 |
| 0.4 | 0.5873 | 0.8677 | 0.7005 | 4453 | 2615 | 399 | 1837 |
| 0.5 | 0.6426 | 0.8008 | **0.7130** | 3756 | 2414 | 600 | 1342 |
| 0.6 | 0.6975 | 0.7185 | 0.7079 | 3105 | 2166 | 848 | 939 |
| 0.7 | 0.7514 | 0.6142 | 0.6759 | 2464 | 1851 | 1163 | 612 |

`histgb_plain` (champion):

| threshold | precision | recall | F1 | flagged / 10k | caught / 10k | missed / 10k | false alarms / 10k |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3 | 0.6211 | 0.8146 | 0.7048 | 3953 | 2455 | 559 | 1498 |
| 0.4 | 0.6863 | 0.7257 | 0.7054 | 3187 | 2187 | 827 | 1000 |
| 0.5 | 0.7341 | 0.6318 | 0.6791 | 2594 | 1904 | 1110 | 690 |
| 0.6 | 0.7873 | 0.5159 | 0.6234 | 1975 | 1555 | 1459 | 420 |
| 0.7 | 0.8505 | 0.3777 | 0.5231 | 1339 | 1138 | 1876 | 200 |

`histgb_tuned`:

| threshold | precision | recall | F1 | flagged / 10k | caught / 10k | missed / 10k | false alarms / 10k |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3 | 0.6193 | 0.8222 | 0.7065 | 4001 | 2478 | 536 | 1523 |
| 0.4 | 0.6831 | 0.7337 | 0.7075 | 3237 | 2211 | 803 | 1026 |
| 0.5 | 0.7340 | 0.6385 | 0.6829 | 2622 | 1924 | 1090 | 697 |
| 0.6 | 0.7835 | 0.5278 | 0.6307 | 2030 | 1591 | 1423 | 440 |
| 0.7 | 0.8457 | 0.4020 | 0.5449 | 1433 | 1212 | 1802 | 221 |

Reading it in business terms, per 10,000 bookings:

- `histgb_plain` at 0.5 catches 1,904 cancellations, misses 1,110 and raises 690 false alarms.
- Tightening to 0.6 saves 270 false alarms but misses 349 more cancellations; loosening to 0.4
  catches 283 more but adds 310 false alarms. 0.4 and 0.5 tie on F1 (0.7054 vs 0.6791 — 0.4 is higher),
  so the right threshold depends on the cost ratio between a missed cancellation and a held room.
- `lgbm_tuned` at 0.6 catches 2,166 and raises 939 false alarms, versus 1,904 / 690 for `histgb_plain`
  at 0.5: +262 cancellations caught for +249 false alarms, roughly one extra false alarm per extra
  catch. That is the strongest operating point in the sweep and it needs a re-tuned threshold, not 0.5.
- 0.7 is clearly too aggressive for either model: recall drops to 0.38–0.61 and misses exceed catches.

## Step 4 — Cross-fitted TargetEncoder for Country, Agent, MarketSegment

New `target_enc` preprocessing branch (sklearn `TargetEncoder(cv=5, smooth="auto")`, fitted inside each
training fold via ColumnTransformer) and the new variant `histgb_target_enc`. The champion's `ordinal`
path is unchanged.

`python classification/experiments/run_matrix.py --variant histgb_target_enc --folds 5 --seed 42` → exit 0, 5/5 ok.

| variant | ROC-AUC (seed 42) | ROC-AUC (seed 7) | 10-fold mean | PR-AUC | Brier | wall/fold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| histgb_plain (ordinal) | 0.8874 | 0.8875 | 0.8874 | 0.7800 | 0.1228 | 1.28 s |
| histgb_target_enc | 0.8835 | 0.8834 | 0.8835 | 0.7741 | 0.1247 | 2.16 s |

Verdict: it does **not** help. −0.0039 ROC-AUC on both seeds, slightly worse Brier, ~1.7x slower.
The histogram GBDT already handles ordinal categorical splits well; replacing Country/Agent/
MarketSegment with target means removes information.

## Step 5 — Measurement caveat (flag only)

`classification/experiments/README.md` now carries a "Measurement caveat: plain CV, not nested or
repeated" section: tuned scores are optimistically biased because parameters were chosen on the same
folds, single-seed gaps inside 0.0042 are unreadable, and an honest number needs nested CV
(inner 3-fold search inside each outer training fold) plus repeated seeds. No evaluation code changed.

## Step 6 — Blend: attempted, measured, discarded

Error correlation on dev out-of-fold predictions is 0.955–0.990 between `histgb_plain`,
`histgb_tuned`, `rf_250_balanced` and `lgbm_tuned`, i.e. the errors are not meaningfully decorrelated.
A `StackingClassifier` (members `histgb_plain`, `rf_250_balanced`, `histgb_tuned`; logistic final
estimator, cv=3, predict_proba) was registered as `ensemble_stacking_next` and run anyway:

`python classification/experiments/run_matrix.py --variant ensemble_stacking_next --folds 5 --seed 42` → exit 0.

| model | ROC-AUC | PR-AUC | F1@0.5 | Brier | wall/fold |
| --- | ---: | ---: | ---: | ---: | ---: |
| lgbm_tuned (best single) | **0.8918** | 0.7874 | 0.7129 | 0.1317 | 2.29 s |
| ensemble_stacking_next | 0.8895 | 0.7842 | 0.7139 | 0.1366 | 44.79 s |
| histgb_plain | 0.8874 | 0.7800 | 0.6790 | 0.1229 | 1.28 s |

The blend is 0.0023 below the best single model and only +0.0021 above `histgb_plain`, well inside the
0.0042 fold std, while costing ~35x the fit time and worsening Brier. **Discarded.**

## Second-seed replication

`python classification/experiments/run_matrix.py --variant histgb_plain --variant histgb_tuned --variant lgbm_tuned --variant catboost_tuned --variant histgb_target_enc --folds 5 --seed 7` → exit 0, 25/25 ok.

Over seeds 42 and 7 (10 folds):

| variant | mean ROC-AUC | std | mean Brier | mean log loss |
| --- | ---: | ---: | ---: | ---: |
| lgbm_tuned | **0.8919** | 0.0039 | 0.1316 | 0.3980 |
| catboost_tuned | 0.8913 | 0.0039 | 0.1345 | 0.4069 |
| histgb_tuned | 0.8885 | 0.0045 | 0.1220 | 0.3743 |
| histgb_plain | 0.8874 | 0.0049 | 0.1228 | 0.3769 |
| histgb_target_enc | 0.8835 | 0.0054 | 0.1247 | 0.3823 |

Paired per fold, `lgbm_tuned − histgb_plain` = **+0.0044 ± 0.0015** ROC-AUC, winning 10 of 10 folds.
That is the one result here that survives the noise band: the LightGBM family is genuinely ahead on
ranking. It is not a free upgrade, because its probabilities are worse calibrated (Brier 0.1316 vs
0.1228, log loss 0.3980 vs 0.3769), which is exactly why the threshold sweep matters more than the AUC
delta.

## Bottom line

1. **Ranking:** `lgbm_tuned` (0.8919 over 10 folds) is the best dev-CV variant, ~+0.0044 paired over
   `histgb_plain`; `catboost_tuned` is statistically its equal.
2. **Probability quality:** `histgb_tuned` is the best calibrated (Brier 0.1220, log loss 0.3743) and
   keeps the champion's simplicity; `histgb_plain` remains the model of record until someone decides
   the business prefers ranking over calibration.
3. **No adoption decision is implied** beyond the numbers: the holdout is spent, so none of this is a
   new holdout claim. Any switch must be made on operating cost at a chosen threshold, not on AUC.
4. **Rejected on evidence:** target encoding (−0.0039), stacking blend (−0.0023 vs best single, and
   inside noise vs champion), isotonic/sigmoid calibration unchanged from earlier findings.

## What did not work, or was not done

- Target encoding of Country/Agent/MarketSegment lost ~0.004 ROC-AUC on both seeds.
- The stacking blend did not beat the best single model and is inside noise versus the champion; discarded.
- HistGB tuning gained only +0.0011 paired ROC-AUC, inside the fold std.
- The first tuning pass failed 100/240 fits on `max_bins` below Country cardinality; fixed by
  restricting the range and rerunning (kept in the record rather than hidden).
- **Not done:** no nested or repeated-seed evaluation of the tuned variant (flagged in the README, not
  implemented); no holdout touch; no threshold tuning on the holdout; no SMOTE/resampling; no CatBoost
  tuning beyond the pre-registered variant.
- `run_matrix.py` deletes older `.npz` prediction files in a results directory at the start of each run,
  so the Step 3 threshold sweep uses the dedicated `next_steps_eval` directory rather than predictions
  from the Step 1 directory.

## Reproduce

```sh
python -m pip install lightgbm xgboost
python classification/experiments/run_matrix.py --family boosting --folds 5 --seed 42 --out classification/experiments/results/next_steps
python classification/experiments/tune.py --trials 48 --folds 5 --seed 42
python classification/experiments/run_matrix.py --variant histgb_plain --variant histgb_tuned --variant lgbm_tuned --variant histgb_target_enc --variant rf_250_balanced --variant ensemble_stacking_next --folds 5 --seed 42 --out classification/experiments/results/next_steps_eval
python classification/experiments/threshold_sweep.py --results classification/experiments/results/next_steps_eval --variant lgbm_tuned --variant histgb_plain --variant histgb_tuned --seed 42
python classification/experiments/run_matrix.py --variant histgb_plain --variant histgb_tuned --variant lgbm_tuned --variant catboost_tuned --variant histgb_target_enc --folds 5 --seed 7 --out classification/experiments/results/next_steps_seed7
```
