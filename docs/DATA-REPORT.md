> [!NOTE]
> **Historical Phase-1 Report (Deduplicated 52,580-row Era):** The scores and 52,580-row split below come from the earlier deduplicated phase-1 exploration. The current canonical pipeline keeps all valid room rows (~79.1k after dropping ~0.23% impossible PMS glitches) with coarse reservation grouping, triple-view metrics, and 4 canonical model families — see `docs/METHODS-AND-CHOICES.md` and `docs/ARCHITECTURE.md`.

# Overbook - Data Report ("Discoveries")

City Hotel (H2) booking data · target `IsCanceled` · compiled 2026-12-13 from this project's own outputs.
Every number here comes from a repo artifact or a measurement in this project; sources are named per section.

## 1. Origin and shape

- Public hotel-booking dataset (City Hotel H2 subset of the Portuguese hotel-booking data), kept outside the repo as
  `F:/Notes/Projects/BUILD_ARTIFACT/cse382-hotel-ml/data/H2.csv` (LAW-4 pointer rule).
- Raw H2: **79,330 rows x 31 source columns**. Booking dates span 2015-2017 (`ArrivalDateYear`).
- Raw positive rate: **41.73%** canceled.
- Columns include lead time, arrival date parts, stay nights, guests, meal, country, market
  segment, distribution channel, prior history, room types, deposit, agent, company, waiting
  list, customer type, ADR, parking, special requests, plus `ReservationStatus` /
  `ReservationStatusDate` (the outcome fields).

## 2. The duplicate discovery (most important)

- **25,902 exact duplicate copies** exist in the raw data (32.65% of rows).
- Duplicate copies are **65.84% canceled**, while unique rows are **30.04% canceled**.
- Consequence: keeping duplicates nearly doubles the weight of the canceled class and inflates
  every score. Measured A/B on identical features with grouped 5-fold CV:
  `histgb_plain` 0.9357 (pre-dedup) vs 0.8889 (post-dedup); `lgbm_tuned` 0.9392 vs 0.8939.
- Decision: **deduplicate**. `data/processed/clean.csv` = **52,580 rows** (26,750 removed by the
  project cleaner; positive rate **30.14%**). The no-dedup variant is kept separately at
  `data/processed_nodedup/` for reference experiments only.

## 3. Splits

- Locked stratified 80/20 split (seed 42): **42,064 development / 10,516 holdout**, holdout
  read-only with a SHA-256 lock. The holdout was scored exactly once (ROC-AUC 0.8854).
- No-dedup variant: 63,464 / 15,866 with its own lock.

## 4. Missingness

| column | missing (dev) | what it means |
|---|---:|---|
| `Company` | 94.79% | almost empty; excluded by the firewall |
| `Agent` | 10.41% | informative: cancel rate 14.7% when missing vs 31.9% when present |
| `Country` | 5 rows | negligible |
| `Children` | 4 rows | negligible |

Missingness is treated as an informative category (missing indicator + explicit `Missing` level),
not silently imputed away.

## 5. Signal ranking

Mutual information with the target on the development set:
`Agent` 0.0449 · `ADR` 0.0360 · `LeadTime` 0.0347 · `MarketSegment` 0.0218 · `Country` 0.0199 · `DepositType` 0.0173.

The EDA PDF (different estimator, raw data) ranks `DepositType` first (0.165), then `LeadTime`,
`ADR`, `Agent`, `Country`, `TotalOfSpecialRequests` - same broad family of drivers, different order.

Univariate ceiling: the strongest single feature (`LeadTime`) reaches only **0.638 AUC**. No single
column explains the label - the signal is in interactions, which is why tree ensembles beat linear
models by ~0.08 ROC-AUC here.

Extreme cell worth knowing: `DepositType = Non Refund` + `CustomerType = TA/TO` is **617 rows at
99.7% cancellation** - a near-deterministic pocket, but far too small to drive the overall score.

## 6. Label noise

- 122 feature-identical row pairs carry different labels; a near-duplicate fingerprint finds
  **250 mixed-label groups (251 rows, 0.60%)**.
- This is the noise floor: no model can resolve rows that are identical except for the label.

## 7. Leakage and the firewall

Columns excluded because they are only known after the prediction point (Book Now click):

| column | reason |
|---|---|
| `ReservationStatus` | perfect function of the label |
| `ReservationStatusDate` | records when the outcome was set |
| `AssignedRoomType` | assigned at check-in |
| `BookingChanges` | post-booking modification |
| `DaysInWaitingList` | post-booking waiting time |
| `Company` | 95% missing (excluded by the experiment firewall) |
| `ArrivalDateWeekNumber` | 53.8% inconsistent with the true arrival date |
| row ids | ordering leakage |

Enforced in code (`BANNED` in `data.py`/`models.py`) and asserted at load, experiment and inference time.

## 8. Anomalies found

- **ADR outliers** exist (high prices); winsorising at 0.5/99.5 changed ROC-AUC by -0.0001 (noise),
  so they are kept - outliers are not automatically errors.
- **855 rows with ADR = 0**, cancel rate 9.7% vs 30.6% for the rest.
- **Date corruption**: the cleaning pipeline's date parser coerced `ArrivalDateYear`,
  `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth` into nanosecond-timestamp strings
  (`1970-01-01 00:00:00.000002015`). Diagnosed 2026-12-10, fixed in `classification/data.py`,
  data regenerated; split membership unchanged.

## 9. What cleaning choices actually do (six variants study)

| variant | rows | best histgb ROC-AUC |
|---|---:|---:|
| clean-01 as-is | 52,580 | **0.8865** |
| clean-04 outliers clipped | 52,580 | 0.8864 (noise) |
| clean-02 no-null-company | 2,722 | 0.8276 (collapses) |
| clean-05 minimal (top-10 MI) | 52,580 | 0.8149 |
| clean-06 full engineered | 52,580 | 0.8270 |

The existing clean data is the most efficient version tested; more aggressive cleaning hurts.

## 10. Representation: PCA and LDA

Clean data, 3-fold (`histgb_plain` / `rf_250_balanced` / `logreg_l2_balanced`):

| model | raw | PCA (95% var) | LDA (1 comp) |
|---|---:|---:|---:|
| histgb_plain | 0.8865 | 0.8546 | 0.8013 |
| rf_250_balanced | 0.8750 | 0.8541 | 0.7524 |
| logreg_l2_balanced | 0.8066 | 0.7998 | 0.8025 |

PCA and LDA do not help: they hurt trees badly (LDA worst) and leave linear models roughly flat.
The same pattern held across all families on the no-dedup sweep (e.g. boosting 0.9389 raw ->
0.8235 PCA -> 0.8763 LDA).

## 11. Probability quality (calibration)

- `histgb_tuned`: ECE 0.0048, isotonic only improves Brier by 0.0004 - already calibrated.
- `lgbm_tuned`: ranks best but is miscalibrated - mean predicted probability 0.386 vs true 0.301,
  ECE 0.0846; recalibration improves Brier from 0.1317 to 0.1201.
- 42.9% of rows fall in the 0.2-0.8 probability band, where within-band AUC is 0.7036; only
  106 rows (0.25%) are confidently wrong. The remaining error is ranking in the ambiguous middle,
  not calibration.

## 12. How much is the data worth

- Champion `histgb_plain`: dev ROC-AUC 0.8875 +- 0.0042 (5 folds x 3 seeds), holdout 0.8854.
- Best tuned challengers: lgbm 0.8917, catboost 0.8912, xgb 0.8889 (3-seed paired means); every
  pair wins 5/5 folds at one seed, 15/15 across three seeds for the three boosters.
- The top dozen variants sit within ~0.005 - roughly one fold standard deviation. The dataset's
  practical ceiling is ~0.89-0.89x; a modern foundation model is not expected to jump past 0.895
  given the 0.638 univariate ceiling and the 0.6% label-noise floor.

## 13. Verified numbers / assumptions

Verified (repo artifacts): sections 1-3 (`run_manifest.json`, `split_manifest.json`,
`holdout.lock.json`), 6-8 (`data-diagnosis-2026-12-10.md`, `clean_report.json`), 9
(`results/dimreduce/REPORT.md`), 10-11 (dimreduce report, `TRACKED-SUMMARY.md`,
`optuna_*_search.json`), 12 (`results/leaderboard.md`, `holdout_report.md`, paired runs).
Measured this session: pre-dedup A/B (section 2).
Assumptions: the EDA-PDF MI values come from a different estimator on raw data and are quoted for
context only; "ceiling" is an inference from the evidence, not a mathematical bound.
