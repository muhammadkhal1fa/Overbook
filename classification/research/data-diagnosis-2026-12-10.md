# Data diagnosis - 2026-12-10

Scope: development data only. `data/processed/holdout.csv` was never read. Sources: `data/processed/train.csv`,
`classification/experiments/results/trials.jsonl`, OOF predictions under
`classification/experiments/results/next_steps_eval/predictions/` and `classification/experiments/results/broad/predictions/`,
plus the processed-data manifests (`clean_report.json`, `split_manifest.json`, `pipeline_spec.json`, `leakage_audit.json`).

## Data profile

`train.csv`: 42,064 rows x 28 columns (7.87 MB). Target `IsCanceled`: 12,678 positive / 29,386 negative = 30.14%.

Pipeline context (verified from manifests): raw 79,330 rows -> 26,750 exact duplicate rows removed -> clean 52,580 ->
80/20 stratified split -> train 42,064 / holdout 10,516. That is 33.7% of the raw rows removed as exact duplicates.

### Missingness

| Column | Missing | Share | Cancel rate when missing | Cancel rate when present |
|---|---|---|---|---|
| Company | 39,873 | 94.79% | 31.1% | 12.2% |
| Agent | 4,377 | 10.41% | 14.7% | 31.9% |
| Country | 5 | 0.012% | 60.0% | - |
| Children | 4 | 0.010% | 100.0% | - |

All other columns are complete. `Agent` and `Company` missingness is itself predictive and is currently thrown away by
median imputation in the numeric pipeline.

### Cardinality (non-null levels)

| Column | Levels | Top-1 coverage | Rows in levels with n<20 | Singleton levels |
|---|---|---|---|---|
| Country | 161 | 24.5% (PRT) | 494 (1.17%) | 35 |
| Agent | 210 | 54.5% (agent 9) | 730 (1.74%) | 47 |
| Company | 192 | 1.6% | 584 (1.39%) | 85 |

Other categoricals: MarketSegment 8, DistributionChannel 5, ReservedRoomType 8, Meal 4, CustomerType 4, DepositType 3,
ArrivalDateMonth 12, ArrivalDateYear 3, ArrivalDateWeekNumber 53, ArrivalDateDayOfMonth 31.

### Target rate per key feature (verified)

- DepositType: No Deposit 41,375 @ 29.0%; Non Refund 677 @ 97.2%; Refundable 12 @ 75.0%.
- DepositType x DistributionChannel: Non Refund + TA/TO = 617 rows @ 99.7%. Non Refund is only 1.6% of rows, which is why its
  univariate AUC is just 0.526 despite near-perfect purity in that cell.
- LeadTime buckets: [0,1) 7.4%, [1,7) 11.4%, [7,14) 22.9%, [14,30) 29.6%, [30,60) 32.6%, [60,90) 34.3%, [90,180) 36.5%,
  [180,365) 44.8%, [365,1000) 55.4%. Monotone.
- MarketSegment: Complementary 10.8%, Corporate 11.8%, Direct 16.1%, Offline TA/TO 17.6%, Aviation 20.4%, Groups 35.8%,
  Online TA 36.0% (27,858 rows).
- Country (top levels): PRT 37.1% (10,307), FRA 20.8%, DEU 21.1%, GBR 28.4%, ESP 29.9%, ITA 38.2%, BRA 40.3%, CHN 54.4%.
  For levels with n>=50 the rate spans 0.116 to 0.580 across 39 levels - the strongest categorical signal after Agent.
- Agent (top levels): agent 9 = 39.9% (22,919 rows), missing 14.7%, agent 14 = 17.2%, agent 7 = 13.2%, agent 28 = 5.9%.
  For n>=50 levels the rate spans 0.018 to 0.407 across 42 levels.
- PreviousCancellations: 0 -> 29.3% (41,137 rows); 1 -> 80.7% (763); 2 -> 18.9%; levels >=3 are tiny and drop back to 9-15%.
- TotalOfSpecialRequests: 0 -> 38.6%, 1 -> 23.2%, 2 -> 20.7%, 3 -> 16.5%, 4 -> 10.1%, 5 -> 6.7%. Monotone.
- IsRepeatedGuest: 0 -> 30.8%, 1 -> 11.0%. CustomerType: Group 8.7%, Transient-Party 16.9%, Contract 25.0%, Transient 32.3%.

### Mutual information with target (sklearn, k=3, seed 42, categoricals code-encoded)

Agent 0.0449, ADR 0.0360, LeadTime 0.0347, MarketSegment 0.0218, Country 0.0199, DepositType 0.0173,
TotalOfSpecialRequests 0.0170, RequiredCarParkingSpaces 0.0133, DistributionChannel 0.0126, PreviousCancellations 0.0105,
BookingChanges 0.0103, Company 0.0089, CustomerType 0.0075, StaysInWeekNights 0.0070, PreviousBookingsNotCanceled 0.0059,
Adults 0.0040, IsRepeatedGuest 0.0034, StaysInWeekendNights 0.0033, ArrivalDateYear 0.0031, ArrivalDateWeekNumber 0.0028,
ArrivalDateMonth 0.0020, ReservedRoomType 0.0018, Meal 0.0014; all others < 0.001.

### Numeric correlations

Max off-diagonal Pearson |r| = 0.495 (IsRepeatedGuest vs PreviousBookingsNotCanceled). Next: PreviousCancellations vs
PreviousBookingsNotCanceled 0.492, Company vs ADR 0.408, IsRepeatedGuest vs Company -0.336, StaysInWeekendNights vs
StaysInWeekNights 0.320. No collinearity problem; the guest-history features carry overlapping signal.

### Univariate AUC (single feature, best orientation)

LeadTime 0.6380, TotalOfSpecialRequests 0.6033, MarketSegment 0.5952, ADR 0.5622, DistributionChannel 0.5611,
StaysInWeekNights 0.5587, Agent 0.5543, BookingChanges 0.5512, Company 0.5488, Adults 0.5431, ArrivalDateYear 0.5422,
Country 0.5419, CustomerType 0.5314, DepositType 0.5259, PreviousCancellations 0.5204, DaysInWaitingList 0.5033.

### Data-quality findings

1. **Corrupted date-part columns.** `ArrivalDateYear/WeekNumber/DayOfMonth` are object strings like
   `1970-01-01 00:00:00.000002016` - integers serialized as nanosecond timestamps. `clean_report.json` lists these three
   under `parsed_dates`, so the cleaning step `parse_date_columns` coerced ints to datetimes. Values are recoverable
   (nanosecond component = 2015/2016/2017, week 1-53, day 1-31). Lexicographic order happens to be correct, but any
   scaling/distance-based model sees meaningless magnitudes.
2. **ADR anomalies.** 855 rows have ADR = 0 (cancel rate 9.7% vs 30.6% when ADR > 0 - informative, not missing). One row
   has ADR = 5,400.
3. **Zero-night stays.** 233 rows with 0 weekend and 0 week nights (cancel rate 5.6%). 296 rows have Adults = 0.
4. **Conflicting duplicate labels.** 122 feature-identical row pairs with different labels (244 rows); 122 minority-label
   rows (0.29%). On a 10-column booking fingerprint: 1,127 groups, 2,406 rows, 250 mixed-label groups, 251 minority rows
   (0.60%). These are irreducible errors under the current feature set.
5. Missingness of Agent/Company is predictive (see table above) and currently imputed away.

## Trial landscape

`trials.jsonl`: 465 trials, all `status = ok` (0 failed/skipped/incomplete), 35 variants, 7 families, seeds {7, 42, 2026},
5 folds per variant. Preprocessing mix: ohe_scaled 180, ordinal 160, ohe_unscaled 65, passthrough 30, ohe_rare 15,
ohe_robust 15. Trial scale is mixed: n_train 1,500 (smoke), 2,400 (kernel), 33,651/33,652 (full).

Best variant per family (mean ROC-AUC over that variant's folds):

| Family | Best variant | Mean AUC | Fold std | n_train |
|---|---|---|---|---|
| boosting | histgb_plain | 0.8875 | 0.0042 | 33,652 |
| calibration | calibrated_histgb_sigmoid | 0.8852 | 0.0041 | 33,652 |
| bagging | rf_250_entropy | 0.8822 | 0.0054 | 33,652 |
| ensemble | ensemble_stacking | 0.8822 | 0.0198 | 33,652 |
| deep | mlp_128_64 | 0.8626 | 0.0045 | 33,652 |
| kernel | svm_rbf_tuned | 0.8111 | 0.0189 | 2,400 (subsample only) |
| linear | logreg_l1_balanced | 0.8090 | 0.0042 | 33,652 |

- **Plateau:** top 5 variants span 0.8875 to 0.8834 (0.4 pp): histgb_plain 0.8875, histgb_class_weighted 0.8867,
  calibrated_histgb_sigmoid 0.8852, lgbm_leaf15_unweighted 0.8838, catboost_tuned 0.8834. The median fold std across
  variants is 0.0050, so this top cluster is statistically indistinguishable.
- **Underperformers:** linear is -7.9 pp and kernel -7.6 pp vs boosting. Kernel is not comparable (2,400-row subsample);
  linear is full-scale, so the nonlinearity/interaction gap is real at about 8 pp.
- **Mixed-scale caveat:** several variants (catboost_*, lgbm_*, xgb_*, ensemble_*) have smoke folds mixed with full folds,
  which inflates their recorded fold std (e.g. lgbm_tuned 0.0311, catboost_tuned 0.0223) - that is scale variance, not
  seed variance.
- histgb_plain per seed: seed 7 = 0.8875, seed 42 = 0.8874, seed 2026 = 0.8875 (fold std 0.0041 / 0.0062 / 0.0026).
  The champion number is reproducible, not a lucky seed.

## Calibration read

Pooled 5-fold OOF predictions (`next_steps_eval/predictions`, n = 42,064 each):

| Variant | AUC | Brier | Brier after isotonic | Gap | ECE (10 bins) | Mean proba | Observed rate |
|---|---|---|---|---|---|---|---|
| lgbm_tuned | 0.8917 | 0.1317 | 0.1201 | 0.0116 | 0.0846 | 0.3860 | 0.3014 |
| ensemble_stacking_next | 0.8893 | 0.1366 | 0.1211 | 0.0155 | 0.1105 | 0.4119 | 0.3014 |
| histgb_tuned | 0.8882 | 0.1222 | 0.1218 | 0.0004 | 0.0048 | 0.3004 | 0.3014 |
| histgb_plain | 0.8873 | 0.1229 | 0.1223 | 0.0006 | 0.0108 | 0.3007 | 0.3014 |
| histgb_target_enc | 0.8834 | 0.1248 | 0.1242 | 0.0006 | 0.0102 | 0.3010 | 0.3014 |
| rf_250_balanced | 0.8812 | 0.1346 | 0.1253 | 0.0093 | 0.0830 | 0.3844 | 0.3014 |

- The histgb variants are already calibrated: isotonic recalibration buys 0.0004-0.0006 Brier. Their error is **ranking**
  error, not calibration error.
- lgbm_tuned ranks best (wins all 5 folds vs histgb_tuned: 0.8926/0.8856/0.8956/0.8889/0.8963 vs
  0.8897/0.8810/0.8936/0.8846/0.8931) but is systematically overconfident: predicted 0.386 vs observed 0.301, ECE 0.085,
  with bin gaps up to -17.2 pp at the 0.54-predicted bin. Recalibrating it would improve Brier from 0.1317 to 0.1201,
  better than histgb's 0.1222.
- Only 106 of 42,064 rows (0.25%) are confidently wrong (p<0.05 and y=1, or p>0.95 and y=0) - extreme predictions are
  almost never wrong, so the head of the distribution is clean.
- 42.9% of rows sit in the ambiguous 0.2-0.8 band, and inside that band AUC is only 0.7036. The score is limited in the
  middle, where most of the residual error lives.

## What limits the score

Ranked by strength of evidence:

1. **Interaction structure, not any single feature (strong).** Max univariate AUC is 0.638 (LeadTime); the best linear model
   reaches 0.809 and boosting 0.8875 on identical data. About 8 pp comes from nonlinearity/interactions. DepositType alone
   is 0.526 univariate but 99.7% pure when combined with channel.
2. **Label noise (moderate).** Exact-duplicate conflicts guarantee >=122 wrong labels (0.29%), near-duplicate fingerprint
   conflicts >=251 (0.60%), and 106 confident-wrong rows. This is a lower bound on noise; the true irreducible error is
   larger. The 26,750 exact duplicates removed during cleaning also show the raw data is heavily repeated.
3. **High-cardinality sparsity (moderate).** Country (161 levels, rate spread 0.12-0.58), Agent (210 levels, 0.02-0.41) and
   Company (192 levels but 94.8% missing) hold real signal, yet rare levels are thin (1.2-1.7% of rows in n<20 levels,
   35-85 singletons). The default linear pipeline excludes Country entirely and median-imputes Agent/Company, so that
   signal is only reachable by tree models.
4. **Feature ceiling from the pre-booking snapshot (moderate, structural).** At Book Now nothing about the guest's later
   behavior exists. BookingChanges and DaysInWaitingList are semantically post-booking yet kept by the leakage audit
   (MI 0.010 and 0.0007) - worth a drop-test, not new leakage.
5. **Calibration (not a limiter for the champion).** Histgb variants are calibrated; the only miscalibrated top ranker is
   lgbm_tuned.

## Candidate data-side improvements (ranked)

Expected gain is an estimate, not verified - the evidence column says what it rests on. Gains under ~0.5 pp are inside
the observed fold noise (std 0.004-0.006) and need multi-seed evaluation before being believed. All use only
pre-booking columns.

| # | Improvement | Effort | Risk | Expected direction (estimate) | Basis |
|---|---|---|---|---|---|
| 1 | Fix the date columns: recover ints from the nanosecond strings, add sin/cos for month/week, keep year as a trend | S | Low | Small-medium for scaled/ordinal models; ~0 for OHE trees | Data-quality finding 1; ArrivalDateYear MI 0.0031, univariate AUC 0.542 |
| 2 | Explicit missing indicators for Agent/Company/Country/Children; never median-impute Agent/Company into a fake level | S | Low | Medium for linear/deep; small for trees | Missing rates differ 14.7% vs 31.9% (Agent) and 12.2% vs 31.1% (Company) |
| 3 | Country encoding: frequency + OOF-smoothed target encoding, group rare levels; add it back to the linear pipeline | M | Medium (leakage if not OOF) | Medium | Country rate spread 0.12-0.58, MI 0.0199, currently excluded from the default pipeline |
| 4 | Domain features: total nights, guests, ADR x nights proxy, previous_cancel_ratio = PC/(PBNC+1), requests per guest, booking-changes-per-lead-day | S | Low | Small-medium | All computable at Book Now; PC and PBNC correlated 0.492 with overlapping signal |
| 5 | Deposit x channel / market x deposit interaction flags, LeadTime bucket x channel | S | Low | Small | Non Refund + TA/TO = 99.7% pure, n=617 |
| 6 | ADR cleanup: keep zero as an explicit flag, log/winsorize the tail | S | Low | Small | ADR=0: 855 rows at 9.7% vs 30.6%; ADR=5,400 outlier |
| 7 | Duplicate-conflict handling: merge exact-conflict pairs to group rates or train with robust loss | M | Medium (label distortion) | Small | 122 exact / 251 near-dup minority rows; noise floor is real but small |
| 8 | Class weighting/resampling re-investment | S | Low | ~0 | histgb_class_weighted 0.8867 vs plain 0.8875; rf_250_balanced 0.8815 vs rf_250_entropy 0.8822 |
| 9 | Calibrate lgbm_tuned (isotonic) instead of discarding it for miscalibration | S | Low | Brier 0.1317 -> 0.1201, AUC unchanged | Calibration table; it wins all 5 folds on AUC |
| 10 | Agent target encoding with NaN as its own level | M | Medium | Small-medium | Agent MI 0.0449 (top), 42 levels with rate spread 0.02-0.41 |

Note on #9: this is a model-side action, listed because the diagnosis shows the current champion is beaten on ranking.
The highest-value data-side items are 1-3; the rest are incremental.

## Verified numbers (actual outputs)

- train.csv: 42,064 x 28; 12,678 positives; positive rate 0.3014; 0 exact duplicate rows.
- clean.csv lineage: 79,330 raw -> 26,750 duplicates removed -> 52,580; split 42,064 / 10,516 (seed 42, 20%).
- 122 feature-identical row pairs with mixed labels (244 rows); near-dup fingerprint: 1,127 groups, 2,406 rows,
  250 mixed groups, 251 minority rows.
- Missing: Agent 4,377 (10.41%), Company 39,873 (94.79%), Country 5, Children 4.
- Agent/Company missingness rates: 14.7% vs 31.9% (Agent), 31.1% vs 12.2% (Company).
- Cardinality: Country 161, Agent 210, Company 192.
- Top MI: Agent 0.0449, ADR 0.0360, LeadTime 0.0347, MarketSegment 0.0218, Country 0.0199, DepositType 0.0173,
  TotalOfSpecialRequests 0.0170.
- Max numeric correlation: |r| = 0.495.
- Max univariate AUC: LeadTime 0.6380.
- DepositType rates: No Deposit 29.0%, Non Refund 97.2%, Refundable 75.0%; Non Refund + TA/TO 617 rows @ 99.7%.
- trials.jsonl: 465 trials, all ok; 35 variants; 7 families; boosting 140, linear 105, calibration 75, bagging 55,
  ensemble 30, deep 30, kernel 30.
- Best per family: boosting histgb_plain 0.8875 (std 0.0042), calibration 0.8852, bagging 0.8822, ensemble 0.8822,
  deep 0.8626, kernel 0.8111 (subsample), linear 0.8090.
- histgb_plain per seed: 0.8875 / 0.8874 / 0.8875.
- OOF calibration: histgb_tuned Brier 0.1222 (ECE 0.0048), histgb_plain 0.1229 (ECE 0.0108), lgbm_tuned 0.1317
  (ECE 0.0846, isotonic-recalibrated 0.1201), ensemble_stacking_next 0.1366 (ECE 0.1105), rf_250_balanced 0.1346 (ECE 0.0830).
- Pooled OOF AUC: lgbm_tuned 0.8917, ensemble_stacking_next 0.8893, histgb_tuned 0.8882, histgb_plain 0.8873,
  histgb_target_enc 0.8834, rf_250_balanced 0.8812.
- 106 confident-wrong rows (0.25%); 42.9% of rows in the 0.2-0.8 band with within-band AUC 0.7036.

## Assumptions

- The holdout stayed locked; every number here comes from train or from OOF predictions produced on train folds.
- ECE uses 10 quantile bins; pooled OOF AUC concatenates folds, so it can differ slightly from the mean per-fold AUC in
  the leaderboard.
- The near-duplicate fingerprint is 10 columns (LeadTime, weekend/week nights, adults, children, market segment,
  country, agent, ADR, arrival week) with NaN mapped to -999; it is a heuristic for "same booking", not a proof.
- The date-column corruption is verified from the values themselves; attributing it to `parse_date_columns` is inferred
  from `clean_report.json` listing those columns under `parsed_dates`.
- Kernel-family numbers come from 2,400-row subsamples and are excluded from fair comparisons; variants with mixed
  smoke/full folds have inflated recorded std.
- Leaderboard numbers may predate the next_steps_eval runs; where they differ (histgb_plain 0.8875 mean-per-fold vs
  0.8873 pooled) the difference is fold averaging, not a rerun.
- Expected gains in the improvement table are estimates based on MI, target-rate spreads and family gaps - none of
  them was trained or verified in this diagnosis.
