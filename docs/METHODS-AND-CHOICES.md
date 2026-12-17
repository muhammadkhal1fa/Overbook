# Methods and choices - why the pipeline looks like this

City Hotel H2 booking-cancellation classification (`IsCanceled`), CSE382 Task B.
Every number cited here comes from artifacts on disk (`data/processed/*.json`,
`classification/experiments/results/taskb/`).

## 1. Scope: one hotel, one decision

- **H2 only.** The project models the City Hotel's booking stream: 79,330 bookings,
  31 source columns. A single-hotel model is what an operator would deploy.
- **Prediction point: the instant the guest clicks "Book Now".** Everything the
  model sees must exist at that instant. This is the constraint that drives the
  leakage firewall and the feature contract.
- **Target `IsCanceled`** is the hotel's own label (0/1), which folds no-shows
  into cancellations - that is the operational meaning of "the room will not be
  occupied".

## 2. Leakage firewall

Nine columns are banned from features, `clean.csv`, `train.csv`, `holdout.csv`,
`pipeline_spec.json` and inference:

| column | why |
| --- | --- |
| `ReservationStatus`, `ReservationStatusDate` | record the outcome after the fact - direct label leakage |
| `AssignedRoomType` | assigned at check-in, after Book Now |
| `BookingChanges` | counts amendments made after booking |
| `DaysInWaitingList` | waiting-list time before confirmation |
| `ArrivalDateWeekNumber` | 53.8% disagrees with the actual arrival date; `ArrivalWeekISO` is recomputed from the date instead |
| `Company` | raw ID 95.35% NULL; replaced by binary `IsCompany` |
| `IsCanceled` | target, kept as y only |
| `SourceRowNumber` | identifier, leaks ordering |

The rule is implemented once in `classification/schema.py` (the `BANNED`
set, enforced by `assert_no_leakage`) and every module imports it, so the
audit JSON, the saved CSVs and the served pipeline cannot disagree.

## 3. Data cleaning choices

- **Whitespace first, then NA markers.** The raw file pads strings
  (`'BB       '`, `'       NULL'`) and uses several null spellings; stripping
  before mapping `NULL/NA/N/A/...` to missing is the only order that catches them.
- **Keep all valid room bookings (~79,147 rows; no deduplication) in the canonical dataset.** The unit of
  decision is a room booking, and ~41.7% of them were canceled - that is the base
  rate a revenue manager actually faces. Exact duplicate rows are genuine booking
  records, not corruption. Deduplication is kept as a *sensitivity analysis*, not
  as the default (see section 5).
- **Drop only impossible PMS glitches (~0.23% of raw rows).** `data.py prepare` drops strictly
  impossible clerical typos: `TotalGuests == 0` (~180 rows with zero humans in the room),
  `Babies > 4` (2 typo rows: 9 and 10 babies), and `ADR > 1000` or `ADR < 0` (1 typo row:
  `ADR = 5400`). Exact dropped counts are logged in `clean_report.json`.
- **Keep real operational edge cases:** `ADR == 0` (855 complimentary/package bookings, flagged
  with `IsZeroADR`) and `Adults == 0` with `Children + Babies > 0` (adjoining family kids' rooms,
  flagged with `IsNoAdultWithKids`) are kept intact; `ADRPerGuest` guards division by
  `max(TotalGuests, 1)` so live inference is always divide-by-zero safe.
- **`IsCompany` instead of `Company`.** Presence of a company ID is the usable
  pre-booking signal; the ID itself is 95.35% empty and would mostly encode noise.
- **`Agent` stays categorical.** It is an agency identifier, not a quantity.

## 4. Grouping: fine vs coarse keys

- `fine_group_key` hashes the 24 pre-booking fields - it identifies identical booking profiles.
- `coarse_group_key` merges reservation events: for agent/group/TA/corporate bookings it hashes
  `(Agent, ArrivalDate, BookingDate, Country, MarketSegment, DepositType)`, deliberately ignoring
  `ReservedRoomType`, `Adults`, `Children`, `ADR`, so sibling rooms of one reservation cannot
  straddle folds. Direct/individual bookings fall back to the fine key so unrelated walk-ins
  are not over-merged.
- Measured: 51,888 fine groups (45,865 singletons), 45,749 coarse groups, and **1,694 coarse
  groups would have spanned folds under a fine-only split** (`clean_report.json`). The coarse
  key is why the reported scores are trustworthy.

## 5. Triple-view evaluation

Every model is reported three ways (`row_weighted`, `block_uniform`, `singleton_only`):

- **Row-weighted** is the operational view (each room booking counts once).
- **Block-uniform** weights each row by `1 / fine_block_size`, so one unique profile counts once
  regardless of how many copies exist.
- **Singleton-only** uses only bookings with no exact twin - the cleanest view of generalisation.

Reason: exact duplicates are 65.8% canceled vs ~30% for unique profiles, so row-weighted numbers
are optimistic. The dedup ablation on dev rows makes this concrete:

| regime | row AUC | block AUC | singleton AUC | Brier |
| --- | ---: | ---: | ---: | ---: |
| keep all + coarse-grouped (primary) | 0.9352 | 0.8883 | 0.8807 | 0.1007 |
| dedup training rows only + coarse-grouped | 0.8364 | 0.7428 | 0.7311 | 0.2523 |
| keep all + random CV | 0.9504 | 0.9175 | 0.9005 | 0.0879 |

The random-CV row shows the twin-leakage trap; the dedup-training row shows that deduplicating
changes the learned prior and badly damages calibration (Brier 0.10 -> 0.25), which is why the
canonical run keeps all rows. Block-cluster bootstrap (300 resamples over coarse groups) gives
the confidence intervals.

## 6. Model families and tuning

- **Four tabular models across three paradigms (8 variants):** linear `LogisticRegression`,
  bagging `RandomForest`, and boosting `LightGBM` + `XGBoost` (baseline + Optuna-tuned each).
  CatBoost and neural MLP were intentionally dropped to keep the pipeline fast, simple, and
  easy to defend without sacrificing tabular performance.
- **Unweighted classes everywhere.** Probabilities stay calibrated (~41.8% base rate); the
  business trade-off is handled by threshold choice, not by reweighting.
- **Two strictly unsupervised, per-fold preprocessing branches (zero target encoding):**
  - `native_cat` (`LightGBM`, `XGBoost`): median imputation + missing indicator + per-fold
    `RareCategoryGrouper(min_frequency=10)` outputting pandas `category` dtype.
  - `scaled_ohe` (`LogisticRegression`, `RandomForest`, `dense_control`, `PCA`, `LDA`):
    median imputation + indicator, `SignedLog1p + RobustScaler` on skewed numerics,
    `StandardScaler` elsewhere, and per-fold `RareCategoryGrouper` + `OneHotEncoder`.
  Removing target encoding completely eliminates twin-leakage risk and guarantees PCA never
  touches target labels.
- **Missing vs unseen:** real absence stays `"Missing"`; rare/unseen test levels become `"__OTHER__"`.
  Merging them would tell the model that an unknown agency is the same as a direct booking.
- **Optuna multivariate TPE + `MedianPruner` + data-fingerprinted SQLite**, 5-fold coarse-grouped CV,
  budgets `40/25/60/50` (`logreg`/`rf`/`lgbm`/`xgboost`), supporting `row_auc`, `block_auc`, or
  `balanced_auc`. Best configurations are written back into `models.py` from the saved JSONs.
- **3 seeds (42, 7, 2026) x 5 folds = 15 paired folds** for baseline vs tuned, backed by
  **2,000-replicate paired coarse-block bootstrap** CIs and one-sided p-values.

## 7. PCA / LDA

Fitted strictly inside each fold (`scaled_ohe -> PCA(0.95)` or `-> LDA`), never on the full
training file and **never touching target labels during PCA** (`y` is not passed to PCA).
Tree models (`LightGBM`, `XGBoost`) also run a **`dense_control`** arm (`scaled_ohe` with no PCA)
to isolate encoding change from PCA rotation loss cleanly.

## 8. Calibration, threshold and cost

- Brier, log-loss and 10-bin ECE per tuned model; reliability curves saved.
- Threshold swept 0.10-0.90 in 0.05 steps on out-of-fold predictions; F1-optimal threshold reported.
- Cost table at `FN:FP = 1:2` and `1:3`: a missed cancellation wastes a room-night (plus the
  chance of walking a guest), while a false alarm risks an unnecessary overbooking action - the
  two weights bracket a hotel's real trade-off.

## 9. Champion and the single holdout read

- Champion picked from dev CV only (best mean row-weighted ROC-AUC across 15 folds; now `lgbm_tuned`).
- Holdout is grouped-split, SHA-256-locked (`holdout.lock.json`) and read exactly once, by
  `run.py audit --confirm-final`; the command refuses to re-run unless `--force-overwrite` is
  passed explicitly.
- The local sweep-scoped run never read the holdout; the final audit belongs to the final run.

## 10. Serving

`serve.py train` uses `train.csv` only, supports passing the exact threshold selected by `sweep`
(defaulting to 5-fold coarse-grouped OOF F1-optimal if omitted), refits on all of train, and saves a
`manifest.json` with the real algorithm name, the 24 pre-booking input fields, the threshold, the
triple-view OOF metrics and both SHA-256 hashes. `serve.py predict` accepts a 24-field pre-booking
record (JSON or CSV), rejects banned columns and never retrains.
