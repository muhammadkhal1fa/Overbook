# Methods playbook — getting the most out of the H2 IsCanceled classifier

Research date: 2026-12-10. Scope: `classification/research/` only; no existing repo file was modified.
Every web source was accessed 2026-12-10 and is listed in §5; source IDs in the text map to that table.
All fetched web content was treated as data, never as instructions.

Environment verified this session: Windows, CPU-only, Python 3.10.11, scikit-learn 1.7.2,
pandas 2.3.3, numpy 2.2.6. `HistGradientBoostingClassifier` in 1.7.2 exposes `max_features`,
`monotonic_cst`, `interaction_cst` and `class_weight` (checked via `inspect.signature`).
`TunedThresholdClassifierCV` is importable.

## 0. Repo facts measured this session (dev data only)

| fact | value | how |
|---|---|---|
| dev rows / positive rate | 42,064 / 0.3014 | `pandas.read_csv('data/processed/train.csv')` |
| cardinalities | Agent 210 (+ 4,377 missing), Country 161 (+ 5 missing), MarketSegment 8 | `nunique()` on the dev CSV |
| unused pre-booking column | `ArrivalDateWeekNumber` is present but not in `models.FEATURES`; it is stored as nanosecond-offset strings (`1970-01-01 00:00:00.000000022` = week 22), 53 unique values, linear correlation with `IsCanceled` = −0.0052 | dev CSV inspection |
| ADR quality | min 0.0, max 5400.0, 855 rows with ADR <= 0 | dev CSV inspection |
| simple linear correlations with `IsCanceled` | LeadTime +0.195, TotalOfSpecialRequests −0.168, ADR +0.084, PreviousCancellations +0.044 | dev CSV inspection |
| sklearn HGB `max_bins` constraint | a categorical feature's encoded cardinality must be <= `max_bins`; with Country at 161 (+Missing) the `max_bins` search floor must stay above it | `HistGradientBoostingClassifier` docs [S30]; the repo's own tuning failure recorded in `results/TRACKED-SUMMARY.md` |

Paired fold statistics derived from the repo's recorded trial metrics (`results/trials.jsonl`,
15 folds for variants that ran 3 seeds):

| pair | mean paired delta | paired std | folds won |
|---|---:|---:|---:|
| calibrated_histgb_sigmoid − histgb_plain | −0.0022 | 0.0014 | 1/15 |
| rf_250_balanced − histgb_plain | −0.0059 | 0.0012 | 0/15 |

These are derived here from stored per-fold ROC-AUC values, and they show the central measurement
fact: paired deltas are ~3x tighter than the 0.0042 unpaired fold std. `results/TRACKED-SUMMARY.md`
records the same pattern independently: `histgb_tuned − histgb_plain` = +0.0011 ± 0.0010 (9/10 folds)
and `lgbm_tuned − histgb_plain` = +0.0044 ± 0.0015 (10/10 folds).

---

## 1. Ranked experiment table

Ranking criterion: expected decision value = P(real gain) x expected magnitude / CPU cost. For
measurement rows the "effect" is on decision validity, not on ROC-AUC. Cost uses measured wall times
from this repo's records (HGB ~1.25 s/fold, LGBM tuned ~2.3 s/fold, CatBoost tuned ~12.6 s/fold,
stacking ~44.8 s/fold). No claim of beating 0.8875 without a dev-CV test under §2.

| rank | experiment | kind | expected effect (honest) | CPU cost | confidence | exact repo change |
|---:|---|---|---|---|---|---|
| 1 | Paired repeated-seed evaluation harness | measurement | 0 on AUC; large on decision validity: the current 0.0042 yardstick hides real 0.001-0.006 deltas (§2) | low-med: 5 seeds x 5 folds x 1.25 s ≈ 31 s per HGB variant | high | new file `classification/experiments/paired_eval.py` reading `results/**/trials.jsonl` + `predictions/*.npz`; drive it with existing `run_matrix.py --seeds 42,7,2026,13,99` (option already parsed at `run_matrix.py:180`) |
| 2 | Nested CV for the histgb and lgbm searches | measurement | 0 on AUC; removes the optimistic bias of `histgb_tuned`-style numbers | med: 5 outer x 3 inner x 48 trials = 720 fits ≈ 15 min at 1.25 s/fit | high | new file `classification/experiments/nested_tune.py` importing `tune.build_search` (`tune.py:38`) and refitting it inside each outer training fold |
| 3 | Calibrate `lgbm_tuned` (sigmoid, cv=5) and re-run the business-cost threshold sweep | model | ranking already +0.0044 paired (10/10 folds); calibration is monotone so AUC unchanged, Brier should move from 0.1316 toward the 0.1228 champion's; threshold at the chosen cost ratio is where the real value sits | low: ~2.3 s/fold + 3 calibration fits, 25 folds ≈ 4 min | med-high (ranking), med (calibration gain) | `models.py`: new `_lgbm_tuned_calibrated` builder reusing `_calibrated` (`models.py:587`) + a `Variant` entry in `VARIANTS`; then `threshold_sweep.py` `sweep()` on dev OOF predictions |
| 4 | Country provenance ablation (drop Country, re-run HGB) | leakage audit | − if Country is legitimately known at book time; if the drop costs ~0, the champion was leaning on a field one published study removed as check-in-time leakage | low: 5 folds ≈ 7 s | med (the question), low (the answer) | `models.py`: `build_preprocessor` new branch (e.g. `ordinal_no_country`) + one `Variant`; do not edit the champion |
| 5 | Count/frequency encoding of Agent, Country, MarketSegment added to the ordinal HGB | model | small +/−; target-agnostic, leak-free, gives trees a global-frequency signal they otherwise need many splits to approximate | low: +0.1 s/fold | low-med | `models.py`: `build_preprocessor` (`models.py:124`) new branch `ordinal_counts` using a fold-fitted value-count map (FunctionTransformer or a small ColumnTransformer step) + one `Variant` |
| 6 | Seasonality features: usable week-of-year (sin/cos), month sin/cos, weekend-arrival flag | model | small +/−; `ArrivalDateWeekNumber` is free signal currently unused and ranked 4th by RF importance in [S9] | low | low-med | `models.py`: new engineered-feature branch in `build_preprocessor` + one `Variant`; parse the ns-offset column to an int week |
| 7 | CatBoost with native categoricals (ordered target statistics) instead of one-hot | model | small +/−; the theoretically strongest high-cardinality handling [S3], but CatBoost one-hot variants here already score 0.883-0.891 | med: 25 folds x 12.6 s ≈ 5 min | low-med | `models.py`: new `_catboost_native` builder setting `cat_features` to `categorical_indices()` and a new preprocessing branch that leaves categoricals as strings (`_to_string`) instead of one-hot; one `Variant` |
| 8 | Guest/price ratio features: ADR per guest, total nights, total booking value, family size (guard ADR <= 0) | model | small +/−; domain-motivated transform, gain only for models that cannot build ratios themselves (linear/MLP), UNVERIFIED for HGB | low | low | `models.py`: same engineered branch as rank 6 |
| 9 | Prior-history features: cancellation ratio, has-requests flag, net prior bookings | model | small +/−; PreviousCancellations is a top-10 importance in [S10][S12][S15], but trees already combine the raw counts | low | low | `models.py`: engineered branch |
| 10 | DepositType x LeadTime and TotalOfSpecialRequests x LeadTime interactions | model | small +/−; deposit and lead time are the top-2 importances in [S9][S11][S15], but depth-limited trees already model low-order interactions [S31] | low | low | `models.py`: engineered branch; keep each interaction as its own variant so the effect is attributable |
| 11 | Extend the HGB TPE/random search with `max_features` and `n_iter_no_change` | model | small +; column subsampling adds diversity, but 48 trials already spent and overtuning is a real risk [S26] | med-high: 100 trials x 5 folds ≈ 10 min | low-med | `tune.py`: `build_search` search space (`tune.py:46`) |
| 12 | HGB with monotonic constraints (LeadTime +, TotalOfSpecialRequests −) | model | small +/−; encodes domain priors, can regularize, can hurt if the prior is wrong | low | low | `models.py`: `_histgb_monotonic` builder setting `monotonic_cst` + one `Variant` |
| 13 | HGB `max_features` < 1.0 as a standalone variant, and `interaction_cst` grouping | model | small +/−; cheap diversity/regularization knobs | low | low | `models.py`: builders `_histgb_colsample` / `_histgb_interaction` + `Variant` entries |

Adoption rule for every model row: only under the §2 protocol, and only with the champion's Brier
not regressing (or an explicit decision that the business prefers ranking over probability quality).

---

## 2. Measurement protocol

The current 0.0042 is the across-fold std of one variant's absolute ROC-AUC. It is the wrong
yardstick for comparing two variants: paired deltas on identical splits are ~3x tighter (§0), so
using 0.0042 as the "noise band" throws away real signal in both directions. The protocol below
replaces it.

**P1. Pair on identical splits.** Compare variants fold-by-fold at the same `(seed, fold)`.
`run_matrix.py:300` builds `StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)`, so
same seed + same folds count = identical splits. Never compare a mean from one seed to a mean from
another.

**P2. Repeated seeds before any claim.** Minimum 3 seeds x 5 folds (15 paired folds) to adopt
anything; 5 seeds x 5 folds to claim a challenger "wins". The `--seeds` flag already exists
(`run_matrix.py:180`). Repeated CV reduces the variance of the estimate but does not remove the
pessimistic bias of k-fold [S24]; state that bias, do not correct it by pretending.

**P3. Use a corrected test, not a naive paired t-test.** Folds are correlated because their training
sets overlap; the naive paired t-test is liberal (Type I error up to ~2x nominal) [S21][S22]. Use the
Nadeau-Bengio corrected resampled t-test [S22]:

```
t = mean(d) / sqrt((1/J + n_test/n_train) * var(d)),   df = J - 1
```

with `J` paired folds, `n_test/n_train` = 1/(k-1) for k-fold (0.25 for 5-fold). Worked examples
derived from the repo's recorded numbers:

| pair (repo data) | mean d | s(d) | J | t | two-sided p (df=9) | verdict |
|---|---:|---:|---:|---:|---:|---|
| histgb_tuned − histgb_plain | +0.0011 | 0.0010 | 10 | 1.86 | ≈ 0.10 | NOT a winner, even at 9/10 folds |
| lgbm_tuned − histgb_plain | +0.0044 | 0.0015 | 10 | 4.96 | ≈ 0.001 | winner on ranking |

(The p-values are computed here from the formula above and the repo's stored fold metrics; they are
derived, not recorded in the repo. They illustrate why "9 of 10 folds won" and "statistically
significant" are different statements.)

**P4. Report the fold-win count next to the p-value.** A winner needs p < 0.05 AND at least 80% of
paired folds won (12/15 or 4/5 per-seed blocks). A mean carried by one outlier fold is not a winner
(see `lgbm_tuned`'s 0.0296 paired std in the broad matrix: two anomalous seed-42 folds of −0.086 and
−0.073 against a median paired delta of +0.0045).

**P5. Two gates, declared in advance.** Primary gate ROC-AUC (P3+P4). Secondary gate: Brier and log
loss must not regress for a "champion" adoption. If the business decides ranking matters more than
probabilities, say so before the run and then calibrate the winner (rank 3 in §1). Do not switch the
gate after seeing the result.

**P6. Nested CV for anything tuned.** Any variant whose hyperparameters were chosen on dev CV must
be evaluated by nested CV (outer 5, inner 3-5), because the max over trials is optimistically
biased and the bias grows with the trial count [S20][S26]. `histgb_tuned`'s 0.8884 and the
`lgbm_tuned` numbers are selection-biased point estimates until this is done.

**P7. Thresholds are a separate, cost-based decision.** ROC-AUC is threshold-free. Choose the
operating threshold on dev out-of-fold predictions only, by an explicit cost ratio, with
`TunedThresholdClassifierCV` [S18][S19] or the existing `threshold_sweep.py` table. Report the
confusion matrix per 10,000 bookings at that ratio (the sweep already does). Never tune a threshold
on the holdout.

**P8. Pre-register.** Before running, write down the variant list, the seed list, the gates and the
adoption rule (e.g. in the experiment's commit message or a notes file). No "best of N" after the
fact, no re-labeling a loser as "promising".

**P9. Holdout stays sealed.** `data/processed/holdout.csv` was spent once (ROC-AUC 0.8854). Nothing
in this playbook may be scored on it. If a winner is ever declared under P1-P8, the final audit is
`holdout_audit.py --confirm-final`, once.

---

## 3. Explicit non-recommendations

1. **Do not pursue SMOTE / oversampling / undersampling / class-weighting as a route to better ranking.**
   On logistic-style models, imbalance corrections did not improve AUROC and made probabilities
   badly miscalibrated (event fraction 30%: calibration intercept <= −0.7 after correction) [S15].
   Repo evidence agrees: `histgb_class_weighted` scores 0.8867 vs 0.8875 for the champion, with
   Brier 0.1381 vs 0.1227. Keep weighting only as cheap diversity, never as the default.
2. **Do not add isotonic calibration to the champion.** `calibrated_histgb_isotonic` measures 0.8778.
   Isotonic needs ~1000+ calibration samples to beat Platt scaling and creates flat segments/ties
   [S16][S17]; the plain HGB is already the best-calibrated variant in the repo (Brier 0.1227).
   Sigmoid only behind a declared Brier gate.
3. **Do not re-add target encoding to the ordinal HGB champion.** Measured −0.0039 ROC-AUC on both
   seeds 42 and 7 (`TRACKED-SUMMARY.md`). Target encoding exists to give models that cannot split
   categoricals a numeric signal [S1][S3]; HGB splits them natively. It may still help linear/MLP
   variants, which are 0.07-0.08 AUC below the champion anyway.
4. **Do not stack or blend the current booster zoo and expect a gain.** Dev OOF error correlations
   are 0.955-0.990 between histgb, rf and lgbm (`TRACKED-SUMMARY.md`); `ensemble_stacking_next`
   scored 0.8895 at 44.8 s/fold vs 0.8918 for `lgbm_tuned` at 2.3 s/fold. Super Learner theory
   promises asymptotically no worse than the best candidate, not a gain when candidates are
   near-duplicates [S28].
5. **Do not target-encode or preprocess on the full dataset before splitting.** That is target
   leakage and inflates the estimate [S27]; sklearn's own `TargetEncoder` warns that
   `fit().transform()` differs from `fit_transform()` precisely because only the latter cross-fits
   [S1][S2]. Pipeline discipline (fit transforms inside the fold) is the fix, and the repo's
   ColumnTransformer pipeline already does this.
6. **Do not add HPO trials without nested evaluation.** More trials on the same folds raise the max
   and the optimism; overtuning is documented as a first-class HPO failure mode [S20][S26].
7. **Do not re-open the holdout, and do not tune a threshold on it.** Single-use rule.
8. **Do not expect a deep tabular model to win here.** MLP variants score 0.8608-0.8626 in the
   leaderboard; GBDTs dominate at this scale [S31].

---

## 4. Evidence notes by method area

### 4.1 Categorical encoding for high cardinality (Agent 210, Country 161)

- Target encoding must be cross-fitted. sklearn's `TargetEncoder.fit_transform` encodes each fold
  from the other folds; without that, a downstream model overfits high-cardinality columns
  catastrophically (example: ridge test score 0.634 without cross-fitting vs 0.793 with it) [S1][S2].
- CatBoost's ordered target statistics exist because greedy and leave-one-out encoding leak the
  row's own target; ordered TS satisfies both unbiasedness and full-data usage [S3].
- A large benchmark across regression/binary/multiclass with five algorithms found regularized
  target encoding (GLMM, 5-fold) consistently best or competitive, and never convincingly beaten;
  integer/ordinal encoding underperformed for gradient boosting [S4].
- Frequency/count encoding is target-agnostic and appears in encoder benchmarks [S5][S6]; in a
  Kaggle-based comparison it was reported to work well with gradient boosting on many datasets
  [S6]. Treat its gain on THIS dataset as UNVERIFIED until rank 5 runs.
- For very high cardinality, learned embeddings can beat one-hot: Hcpcs2Vec embeddings with XGBoost
  reached the best average AUC (0.8715) in a 2021 study, and using a categorical feature via
  non-one-hot encodings significantly improved all ensemble learners [S7][S8].
- Practical read for this repo: HGB's ordinal + native categorical splits is already a strong
  encoding; the cheap unexplored options are count encoding (rank 5) and CatBoost's native path
  (rank 7). Target encoding is already measured and rejected for the champion.

### 4.2 Hotel-cancellation feature engineering from pre-booking columns only

- Consistently top importances across independent studies: DepositType, LeadTime, Country,
  TotalOfSpecialRequests, ADR/price, MarketSegment, PreviousCancellations, ArrivalDateWeekNumber
  [S9][S10][S11][S12][S15]. These are all available at the Book Now click in this dataset.
- ArrivalDateWeekNumber ranked 4th in a 2025 RF importance analysis [S9] yet is currently unused by
  `models.FEATURES` here; it is the cheapest untapped feature (rank 6).
- Country caution: one H2/H1 study removed Country because it "was only confirmed and corrected at
  check-in" and therefore leaks relative to a booking-time prediction point [S13]. This repo keeps
  Country; rank 4 quantifies what dropping it costs. Whether Country is truly known at booking is
  a data-provenance question for the Sovereign, not something the numbers can settle.
- Deposit type has been reported as the single strongest predictor, with non-refundable bookings
  paradoxically more likely to cancel in one study [S9][S11]; the direction is dataset-specific, so
  do not hard-code a monotonic prior for it.
- Per-guest price, total nights and prior-history ratios are domain transforms with no direct
  published ablation found; mark their expected gain UNVERIFIED (rank 8-9). Trees can already form
  ratios approximately; the transform mainly helps linear/MLP models.

### 4.3 Imbalance (~30%), calibration, threshold / business cost

- At 30% positives the problem is mild (imbalance ratio ~2.3). Imbalance is not itself a modeling problem
  for probability-producing models; threshold choice is the real lever [S15].
- Imbalance corrections (ROS/RUS/SMOTE) leave AUROC unchanged and damage calibration [S15].
- Boosted trees tend to push probabilities away from 0/1 (sigmoid-shaped distortion); Platt scaling
  works best with small calibration sets, isotonic with large ones [S16]. The repo's own numbers
  match: sigmoid ≈ neutral (0.8852), isotonic worse (0.8778).
- Threshold selection should minimize an explicit business cost, not F1 by default; the cost matrix
  and the gain formulation are exactly what `TunedThresholdClassifierCV` implements [S18][S19]. A
  useful rule of thumb from the cost-sensitive literature (cited by [S19]): with calibrated
  probabilities the optimal threshold is the cost ratio, e.g. 1/5 for a 5:1 cost matrix.
- Repo operating points (dev OOF, [TRACKED-SUMMARY]): histgb_plain at 0.5 catches 1,904 / misses
  1,110 / 690 false alarms per 10k; at 0.4 it catches 2,187 / misses 827 / 1,000 false alarms.

### 4.4 Ensembling

- Stacking should use out-of-fold predictions for the meta-learner; training the meta-learner on
  in-sample base predictions overfits severely [S29].
- Super Learner formalizes this: V-fold cross-validated predictions, a meta-learner over them, and
  oracle guarantees that the combination is asymptotically at least as good as the best candidate
  [S28]. The guarantee is relative to the candidate set; it does not manufacture diversity.
- Here the candidates are near-duplicates (error correlation 0.955-0.990), and the measured stack
  was worse than the best single model. Soft voting is even less expressive. Prefer spending the
  CPU on the best single model's calibration/threshold (rank 3).

### 4.5 Trustworthy model selection

- Nested CV: model selection is part of model fitting; evaluating a tuned model on the same folds
  that chose it is optimistically biased, often by as much as the true difference between
  algorithms [S20].
- Statistical comparison of classifiers: the naive paired t-test over CV folds is liberal; 5x2 CV
  or McNemar are the dietterich recommendations, and the Nadeau-Bengio corrected resampled t-test
  fixes the variance underestimation [S21][S22]. DeLong's test is the right tool for comparing two
  ROC-AUCs on the same test cases [S23].
- Repeated CV: useful for reducing variance of the estimate; do not interpret its confidence
  interval as covering the deployed model's accuracy, because k-fold has a pessimistic bias that
  repetition does not remove [S24].
- HPO: TPE (Optuna's default family) is a good budget-efficient choice for low effective
  dimensionality; random search is a strong baseline; pruning (ASHA) is what makes big trial counts
  affordable [S25]. Guidance: small spaces → random/grid; <~10 HP → GP-BO; big mixed spaces → TPE /
  RF-BO / Hyperband [S26]. This repo has 7-9 HPs → TPE/RandomizedSearchCV is appropriate, and
  ~50-100 trials is a reasonable budget [S26].
- Early stopping: HGB enables it automatically above 10k samples using a random 10%
  `validation_fraction` (`random_state` controls that split) [S30]. It is legitimate (inside the
  training fold) but adds seed-dependent variance; for repeated-CV comparisons either fix
  `n_iter_no_change`/`validation_fraction` across variants or tune `max_iter` with early stopping
  off inside nested CV.

### 4.6 Leakage prevention and pipeline discipline

- Leakage is "the introduction of information about the target that would not be available at
  prediction time"; the standard formulation separates leaking features (no-time-machine rule)
  from leaking training examples (non-i.i.d. samples), and recommends legitimacy tagging plus
  learn-predict separation [S27].
- For this repo: the Book Now prediction point defines legitimacy. Anything recorded or corrected
  later (ReservationStatus, ReservationStatusDate, AssignedRoomType, BookingChanges,
  DaysInWaitingList) is banned, which `models.BANNED_COLUMNS` already enforces. Country's
  provenance deserves the explicit audit in rank 4 [S13].
- All supervised transforms (target encoding, imputation statistics, scalers, calibration) must be
  fitted inside the training fold. The `Pipeline` + `ColumnTransformer` design already guarantees
  this for the current variants; keep it that way when adding new branches.
- Never touch the holdout during selection; the SHA-256 lock in `holdout.lock.json` exists for this.

---

## 5. Sources (all accessed 2026-12-10)

| id | URL | title / type | supports |
|---|---|---|---|
| S1 | https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html | TargetEncoder API docs | cross-fitting via fit_transform, cv parameter, fit().transform() != fit_transform() |
| S2 | https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html | Target Encoder's Internal Cross fitting (sklearn example) | catastrophic overfitting without cross-fitting (0.634 vs 0.793 test score) |
| S3 | https://proceedings.neurips.cc/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf | CatBoost: unbiased boosting with categorical features (NeurIPS 2018) | greedy/LOO target-statistic leakage; ordered TS definition |
| S4 | https://link.springer.com/article/10.1007/s00180-022-01207-6 | Pargent et al., Regularized target encoding outperforms traditional methods (Computational Statistics, 2022) | regularized target encoding best/competitive across 5 algorithms; ordinal encoding weak for GB |
| S5 | https://arxiv.org/abs/2307.09191 | Matteucci et al., A benchmark of categorical encoders for binary classification (2023) | encoder taxonomy incl. Count encoder |
| S6 | https://arxiv.org/abs/2401.09682 | Zhu et al., Comparative Study on Categorical Variable Encoders (2024) | target encoders strong with sufficient data; count encoding reported effective with GBT in a Kaggle comparison |
| S7 | https://doi.org/10.1109/iri51335.2021.00055 | Johnson & Khoshgoftaar, Encoding Techniques for High-Cardinality Features and Ensemble Learners (2021) | Hcpcs2Vec + XGBoost best average AUC 0.8715; one-hot omission of the feature hurts all ensembles |
| S8 | https://arxiv.org/abs/1604.06737 | Guo & Berkhahn, Entity Embeddings of Categorical Variables (2016) | learned embeddings beat one-hot in sparse/high-cardinality settings |
| S9 | https://dl.acm.org/doi/10.1145/3779475.3779521 | Zhao & Qin, Hotel Booking Cancellation Prediction by Feature Interaction and ML (2025) | deposit_type #1, lead_time #2, country #3, arrival week #4, ADR #5, previous_cancellations #6 RF importance |
| S10 | https://doi.org/10.64336/001c.133741 | Lau & Kerimov, Hotel reservation cancellations: predictive modeling and feature impact (2025) | lead time and special requests as top SHAP drivers |
| S11 | https://doi.org/10.31058/j.data.2025.91001 | Yang, Predicting Hotel Booking Cancellations (2025) | previous_cancellations and deposit type top predictors; non-refundable paradox |
| S12 | https://doi.org/10.1109/access.2025.3536094 | Gomez-Talal et al., ML in Hospitality: Interpretable Forecasting of Booking Cancellations (IEEE Access 2025) | stacked generalization for cancellation prediction; behavioral drivers |
| S13 | https://pmc.ncbi.nlm.nih.gov/articles/PMC11623061/ | Yang & Miao, Predicting hotel booking cancellations using tree-based NN (2024) | H2 context; Country removed as check-in-confirmed leakage; time variables removed for seasonality |
| S14 | https://doi.org/10.1057/s41272-025-00532-x | Ampountolas, Predicting hotel booking cancellations: a comprehensive ML approach (2025) | lead time, loyalty, seasonality prioritized; metric-dependent model ranking |
| S15 | https://doi.org/10.1093/jamia/ocac093 | van den Goorbergh et al., The harm of class imbalance corrections (JAMIA 2022) | no AUROC gain from ROS/RUS/SMOTE; miscalibration; threshold alternative |
| S16 | https://doi.org/10.1145/1102351.1102430 | Niculescu-Mizil & Caruana, Predicting good probabilities with supervised learning (ICML 2005) | boosted trees sigmoid-distorted; Platt vs isotonic learning curves (~1000 samples crossover) |
| S17 | https://scikit-learn.org/stable/modules/calibration.html | Probability calibration (sklearn user guide) | calibrator fitted on disjoint data; isotonic caveats |
| S18 | https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html | TunedThresholdClassifierCV API docs | post-hoc threshold tuning by CV, added 1.5, cv/prefit semantics |
| S19 | https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html | Post-tuning the decision threshold for cost-sensitive learning (sklearn example) | business-metric thresholding; cost-ratio rule from Elkan (2001) |
| S20 | https://www.jmlr.org/papers/v11/cawley10a.html | Cawley & Talbot, On Over-fitting in Model Selection (JMLR 2010) | nested CV; selection bias of tuned scores |
| S21 | https://doi.org/10.1162/089976698300017197 | Dietterich, Approximate Statistical Tests (Neural Computation 1998) | paired CV t-test liberal; 5x2 CV / McNemar recommendations |
| S22 | https://doi.org/10.1023/a:1024068626366 | Nadeau & Bengio, Inference for the Generalization Error (2003) | corrected resampled t-test; CV variance underestimation |
| S23 | https://doi.org/10.2307/2531595 | DeLong et al., Comparing AUCs of correlated ROC curves (Biometrics 1988) | nonparametric AUC comparison |
| S24 | https://lirias.kuleuven.be/handle/123456789/346385 | Vanwinckelen & Blockeel, On estimating model accuracy with repeated CV (2012) | repeated CV reduces variance but not bias; CI interpretation caveat |
| S25 | https://arxiv.org/abs/1907.10902 | Akiba et al., Optuna (KDD 2019) | TPE works well without parameter correlations; pruning accelerates search |
| S26 | https://doi.org/10.1002/widm.1484 | Bischl et al., Hyperparameter optimization: foundations, best practices (WIREs 2023) | algorithm choice by search-space size; overtuning; multi-fidelity |
| S27 | https://doi.org/10.1145/2382577.2382579 | Kaufman et al., Leakage in data mining (TKDD 2012) | leakage formulation; no-time-machine; learn-predict separation |
| S28 | https://biostats.bepress.com/ucbbiostat/paper222/ | van der Laan, Polley, Hubbard, Super Learner (2007) | CV-stacked ensemble + oracle guarantee relative to candidates |
| S29 | https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html | StackingClassifier API docs | OOF meta-features; in-sample stacking overfits |
| S30 | https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html | HistGradientBoostingClassifier API docs | early_stopping auto >10k, validation_fraction, max_bins constraint, categorical_features |
| S31 | https://scikit-learn.org/stable/modules/ensemble.html | Ensembles guide (sklearn) | tree depth captures interactions; HGB vs classic GBM; GBDT strength |

Repo sources (not web): `results/leaderboard.md`, `classification/experiments/README.md`,
`classification/experiments/results/TRACKED-SUMMARY.md`, `classification/research/model-landscape.md`,
`classification/research/improvement-research-2026-12-02.md`.

---

## 6. Provenance and limits

- **Measured this session (dev only):** cardinalities, positive rate, week-number encoding quirk,
  ADR range, linear correlations, sklearn version/API surface, paired delta statistics derived
  from `results/trials.jsonl`.
- **Read from repo records:** champion 0.8875 dev / 0.8854 holdout; per-variant means/stds; wall
  times; the paired +0.0011 and +0.0044 results; error correlations 0.955-0.990.
- **Cited from web sources:** every methodological claim in §4, via the S-table with URLs and the
  common access date 2026-12-10.
- **Derived here, not recorded anywhere:** the two-sided p-values in §2 P3 (formula stated, inputs
  from repo records); the nested-CV fit-count and runtime estimates (fit count x measured per-fit
  time).
- **UNVERIFIED:** expected gains for per-guest price, prior-history ratios, deposit x lead time
  interactions, monotonic constraints, interaction constraints, count encoding on THIS dataset.
  They are hypotheses to test, not results.
- **Not done:** no experiment was run for this playbook (research scope only); no existing repo file
  was modified; the holdout was not read.
- **Blockers for executing §1:** ranks 3 and 7 need `lightgbm`/`catboost` installed (both importable
  in the current environment per `TRACKED-SUMMARY.md`; verify before running); rank 11 benefits from
  `optuna` (not installed); ranks 1-2 need the two new scripts (`paired_eval.py`, `nested_tune.py`)
  which do not exist yet.
