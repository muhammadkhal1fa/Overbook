> [!NOTE]
> **Historical Phase-1 Report (Deduplicated 52,580-row / 41-Variant Era):** Preserved for audit trail. The current canonical pipeline keeps all valid room rows with coarse grouping, 4 families / 8 variants, and triple-view evaluation — see `docs/METHODS-AND-CHOICES.md` and `docs/ARCHITECTURE.md`.

# Overbook - Classification Report

City Hotel (H2) booking-cancellation classification - CSE382 Task B.
Branch `Adham-Classification` · Repo `F:/Notes/Projects/GENERAL/Overbook` · Generated 2026-12-11.

Prediction point: **the instant the guest clicks Book Now**. Target: `IsCanceled` (binary).
Everything known only after that instant is treated as leakage and excluded.

## 1. Problem framing

Given a booking's pre-booking attributes (lead time, arrival date, stay length, guests, meal,
country, market segment, distribution channel, deposit type, agent, ADR, requests, prior history),
predict whether the booking will be canceled. Primary metric ROC-AUC; secondary PR-AUC, F1,
Brier score, log loss. Business framing: catching cancellations early (overbooking policy) trades
against false alarms, so the decision threshold matters as much as the model.

## 2. Data and EDA summary

- Raw `H2.csv`: 79,330 rows x 31 source columns, referenced by pointer and never copied into the repo.
- 25,902 exact duplicate copies; duplicates are 65.84% canceled versus 30.04% for unique rows.
- Deduplicated: 52,580 rows, positive rate 41.73% -> 30.14%.
- Locked split: 42,064 development rows / 10,516 holdout rows (SHA-256 lock).
- Missingness with signal: `Agent` 10.4% (cancel rate 14.7% when missing vs 31.9% present),
  `Company` 94.8%, `Country` a few rows.
- Top mutual information with the target: `Agent` 0.045, `ADR` 0.036, `LeadTime` 0.035,
  `MarketSegment` 0.022, `Country` 0.020, `DepositType` 0.017.
- The strongest single feature (`LeadTime`) alone reaches only 0.638 AUC - the signal is spread
  across interactions, which is why tree ensembles dominate linear models here.
- `ADR` outliers and 855 zero-ADR rows exist; winsorising them changed ROC-AUC by -0.0001 (noise),
  so they are kept (outliers are not automatically errors).
- The raw `statistical analysis.pdf` EDA is the origin of these findings.

Known data-quality caveat: the cleaning pipeline's date parser used to coerce integer date-part
columns (`ArrivalDateYear`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`) into nanosecond
timestamps. This was diagnosed, fixed in `classification/data.py` on 2026-12-11, and the processed
data was regenerated; split membership is unchanged because the fix does not touch row order or labels.

## 3. Leakage audit (required)

The audit classifies every input column against the Book Now prediction point
(`data/processed/leakage_audit.json`):

| column | category | reason |
|---|---|---|
| `ReservationStatus` | direct outcome | perfect function of the label |
| `ReservationStatusDate` | direct outcome | records when the outcome was set |
| `AssignedRoomType` | post-booking | assigned at check-in |
| `BookingChanges` | post-booking | modified after booking |
| `DaysInWaitingList` | post-booking | waiting-list time after booking |
| `ArrivalDateWeekNumber` | inconsistent | 53.8% disagrees with the true arrival date |
| `Company` | exclusion | 95.35% missing; excluded by the experiment firewall |
| `IsCanceled` | target | label, never a feature |
| row identifiers | identifier | no signal, leak ordering |

Additional protections:
- The same firewall (`BANNED`) is asserted at load time, at experiment time and at inference time;
  a banned column in a feature list raises immediately.
- All imputers, encoders, scalers, PCA/LDA and target encoders are fitted inside the sklearn
  pipeline on training folds only - never on the holdout or the full dataset.
- Note: the generic cleaner keeps `Company`/`BookingChanges`/`DaysInWaitingList` in `clean.csv`;
  the experiment firewall drops them. This discrepancy is deliberate and documented here.

## 4. Preprocessing

34 engineered features from the 31 source columns:
- 25 numeric (lead time, arrival year/day, stay nights, guests, prior bookings/cancellations,
  ADR, parking, special requests, month number, total nights/guests, day-of-week, ISO week,
  weekend flag, month sin/cos, has-agent, has-company);
- 9 categorical (arrival month, meal, country, market segment, distribution channel,
  reserved room type, deposit type, agent, customer type).

Branches in `models.py`: `ordinal` (impute + scale numerics, ordinal-encode categoricals, passed
as `categorical_features` to HistGradientBoosting), `ohe_scaled` / `ohe_unscaled` / `ohe_rare` /
`ohe_robust` (median impute, scale where needed, one-hot with `handle_unknown=ignore`,
`min_frequency=20` or 100), and `target_enc` (cross-fitted `TargetEncoder(cv=5)`).
Missing values are informative: median imputation plus a missing indicator for numerics, an
explicit `Missing` level for categoricals.

## 5. Models - 41 registered variants in 7 families

| family | n | variants |
|---|---:|---|
| linear | 7 | LogisticRegression (L2 balanced/unweighted, L1, rare-OHE, robust-scaled), SGD (log loss, modified Huber) |
| calibration | 5 | calibrated LinearSVC, calibrated logreg (sigmoid/isotonic), calibrated HistGB (sigmoid/isotonic) |
| bagging | 5 | RandomForest (3 configurations), ExtraTrees (2) |
| boosting | 17 | HistGradientBoosting (6), XGBoost (4), LightGBM (4), CatBoost (3) |
| deep | 2 | MLP 64, MLP 128-64 |
| kernel | 2 | RBF-SVM baseline / tuned |
| ensemble | 3 | soft voting, two stacking configurations |

Every variant is scored by the same harness: stratified K-fold on the development set, with
per-fold ROC-AUC, PR-AUC, F1, Brier, log loss and wall time logged to `trials.jsonl`.

## 6. Baseline vs tuned (required)

Definitions: **baseline** = documented default/first-guess hyperparameters, no search.
**Tuned** = the same estimator with hyperparameters selected by cross-validated search on the
development data only.

Documented searches (evidence saved):
1. **RandomizedSearchCV** (HistGB), 48 trials, 5-fold, ROC-AUC - `histgb_random_search.json`.
   Best: `max_iter=448, lr=0.1027, max_leaf_nodes=45, max_depth=7, min_samples_leaf=27,
   l2=0.0156, max_bins=166`.
2. **Optuna TPE** (2026-12-11), 5-fold, ROC-AUC, per-trial checkpointed studies
   (`results/next_steps/tuning/<family>_optuna_search.json`):
   HistGB 15 trials (0.8889), LightGBM 15 (0.8911), XGBoost 8 (0.8892), CatBoost 4 (0.8906).
   SVM is a recorded blocker (SVC with probability calibration cannot finish a trial on 42k rows).

Paired baseline-vs-tuned comparison, identical folds, 3 seeds x 5 folds (mean ROC-AUC):

| family | baseline | tuned | paired delta | delta std | fold wins |
|---|---|---:|---:|---:|---:|
| HistGB | 0.8875 | 0.8888 | +0.0014 | 0.0009 | 13/15 |
| LightGBM | 0.8881 | 0.8917 | +0.0036 | 0.0009 | 15/15 |
| XGBoost | 0.8792 | 0.8889 | +0.0097 | 0.0016 | 15/15 |
| CatBoost | 0.8875 | 0.8912 | +0.0037 | 0.0015 | 15/15 |

Legacy "tuned" variants with hard-coded parameters are preserved in
`docs/legacy-hardcoded-configs.json`; they are not presented as search evidence.

Caveat: the searches score the same folds that rank them, so tuned numbers are slightly optimistic;
paired wins across 15 folds are the strongest evidence available without nested CV.

## 7. Improvement techniques

### 7.1 PCA / LDA per model family (required)

Clean data, 3-fold, top-3 families (`results/dimreduce/REPORT.md`), mean ROC-AUC:

| model | raw | PCA (95% var) | LDA (1 comp) |
|---|---:|---:|---:|
| histgb_plain | 0.8865 | 0.8546 (-0.0319) | 0.8013 (-0.0852) |
| rf_250_balanced | 0.8750 | 0.8541 (-0.0209) | 0.7524 (-0.1226) |
| logreg_l2_balanced | 0.8066 | 0.7998 (-0.0068) | 0.8025 (-0.0041) |

Full per-family matrix on the no-dedup data (relative comparison only), best per cell:

| family | raw | PCA | LDA |
|---|---:|---:|---:|
| boosting | 0.9389 | 0.8235 | 0.8763 |
| calibration | 0.9348 | 0.8702 | 0.8766 |
| bagging | 0.9335 | 0.8282 | 0.8324 |
| deep | 0.9210 | 0.9151 | 0.8766 |
| linear | 0.8820 | 0.8701 | 0.8766 |

Conclusion: PCA/LDA hurt trees badly and leave linear/MLP roughly flat. The one-dimensional LDA
projection discards the interactions the trees rely on. Six cleaning variants were also compared
(as-is, no-null-company, drop-constant, outliers-clipped, minimal, full-engineered):
`clean-01-as-is` wins; dropping `Company` NULLs collapses to 2,722 rows and 0.8276.

### 7.2 Calibration
HistGB is already well calibrated (Brier 0.1227, holdout 0.1245; tuned ECE 0.0048).
Sigmoid calibration ties on ROC-AUC and costs ~2.5x fit time; isotonic can introduce ties.
Decision: keep the uncalibrated champion.

### 7.3 Class imbalance (~30% positive, ratio 2.3)
Class weights change F1 more than AUC; the literature review found no case for SMOTE at this
ratio, and no resampling was adopted. `histgb_class_weighted` is kept as a diversity variant.

### 7.4 Encoding
Ordinal for trees, one-hot for linear/MLP, cross-fitted target encoding as a variant
(`histgb_target_enc`, 0.884 in the matrix). Count/frequency encoding remains untested.

### 7.5 Ensembles
Stacking of HistGB + RF + logistic reaches 0.8822 on the main leaderboard; a second stacking
configuration reaches 0.8895 in the compare-all view. Gains over the best single model are
inside fold noise.

### 7.6 Threshold
Out-of-fold sweep per 10,000 bookings: HistGB F1 0.7054 at 0.4, 0.6791 at 0.5; LightGBM-tuned
F1 0.7130 at 0.5. The F1 plateau is 0.4-0.5, so 0.5 is not automatically optimal.

## 8. Results

Main leaderboard top 10 (mean fold ROC-AUC, mixed fold counts):

| rank | variant | ROC-AUC | PR-AUC | Brier |
|---:|---|---:|---:|---:|
| 1 | histgb_plain | 0.8875 | 0.7807 | 0.1227 |
| 2 | histgb_class_weighted | 0.8867 | 0.7779 | 0.1381 |
| 3 | calibrated_histgb_sigmoid | 0.8852 | 0.7759 | 0.1241 |
| 4 | lgbm_leaf15_unweighted | 0.8838 | 0.7739 | 0.1250 |
| 5 | catboost_tuned | 0.8834 | 0.7745 | 0.1373 |
| 6 | rf_250_entropy | 0.8822 | 0.7690 | 0.1340 |
| 7 | ensemble_stacking | 0.8822 | 0.7745 | 0.1406 |
| 8 | rf_250_balanced | 0.8815 | 0.7666 | 0.1345 |
| 9 | xgb_tuned | 0.8812 | 0.7715 | 0.1349 |
| 10 | catboost_baseline | 0.8810 | 0.7710 | 0.1408 |

Single final holdout audit of `histgb_plain` (spent once, never reused):
ROC-AUC **0.8854**, PR-AUC 0.7734, F1 0.6658, Brier 0.1245, log loss 0.3797, accuracy 0.8145,
precision 0.7283, recall 0.6131 (TN 6622, FP 725, FN 1226, TP 1943).
The margin over the runner-up is 0.0023, inside the 0.0042 fold std: the choice is noise-level and
rests on calibration quality and speed.

## 9. Champion and serving decision

- Champion of record: `histgb_plain` - best dev ROC-AUC among documented variants, best Brier,
  fastest booster (~1.3 s/fold), holdout 0.8854.
- Highest measured ranking: `lgbm_optuna` 0.8917 (3-seed mean) and `catboost_optuna` 0.8912;
  they win paired folds but are less calibrated, so they remain challengers.
- The served artifact is now the champion (`classification/artifacts/histgb_plain.joblib`,
  threshold 0.35 tuned for F1 on the validation split), replacing the logistic baseline
  (~0.80 ROC-AUC) that was previously served.

## 10. Reproduction

```sh
python classification/data.py prepare --input H2.csv --outdir data/processed --target IsCanceled
python classification/run.py matrix --data data/processed/train.csv --folds 5 --seeds 42,7,2026
python classification/run.py tune --family histgb --trials 15 --folds 5
python classification/report.py leaderboard
python classification/report.py compare
python classification/report.py dimreduce
python classification/serve.py train --data H2.csv --variant histgb_plain
python classification/serve.py predict --input bookings.csv
```

## 11. Limitations and next steps

- Differences under ~0.004 ROC-AUC are noise at one seed; repeated seeds and paired folds are used
  where it matters, nested CV is the remaining measurement fix.
- The holdout is spent; all new model decisions must use development CV.
- Modern tabular foundation models were researched (`classification/research/tfm-and-modern-methods-2026-12-11.md`):
  on this CPU, TabDPT is the only one that runs at 42k rows (0.8695, slower and below HGB),
  TabPFN is capped at 5,000 CPU rows, TabICLv2/Kumo are hours per fold. A Colab GPU run is the only
  realistic way to test them at full scale.
- Newer model types (xRFM, GRANDE, RuleFit, ModernNCA, EBM, RealMLP) are shortlisted but not yet
  registered and tested.
- The threshold could be optimized against an explicit business cost matrix instead of F1.

## 12. Evidence index

`docs/PROJECT-REPORT.md` (full project history) · `results/leaderboard.md` ·
`classification/experiments/results/holdout_report.md` · `final_audit/final_audit.json` ·
`results/next_steps/tuning/*_optuna_search.json` · `results/dimreduce/REPORT.md` ·
`docs/legacy-hardcoded-configs.json` · `classification/research/*.md`.
