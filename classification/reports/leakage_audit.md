# Leakage audit

Prediction point: **the moment a booking is confirmed**. Every feature must be
knowable then, and no feature may be updated because the booking was later
cancelled or completed. This note records the column-level audit, the
measured evidence for each exclusion, and the controls that stop leakage
entering through the pipeline rather than through a column.

## 1. Excluded columns

The specification does not list leakage columns, so each was judged on its
semantics and timing.

| Column | Available at confirmation? | Why it is excluded | Measured evidence |
|---|---|---|---|
| `ReservationStatus` | No | Final outcome of the booking (`Canceled`, `Check-Out`, `No-Show`); only known at the end of the lifecycle | 100% collinear with the target: `Canceled`/`No-Show` are 100% cancelled, `Check-Out` 0% (32,186 / 46,228 / 916 rows) |
| `ReservationStatusDate` | No | Date the status was last set, i.e. cancellation date or check-out date | Range 2014-10-17 to 2017-09-07, no missing values; it is a timestamp of the outcome |
| `AssignedRoomType` | No | Room assignment happens at check-in, after the cancellation decision | Assigned type equals reserved type for 98.7% of cancelled bookings but only 85.3% of completed stays, so the mismatch itself reveals the outcome |
| `BookingChanges` | No | Counter incremented whenever the booking is modified; updates stop at cancellation, so the count depends on the outcome | Alone it scores 0.433 ROC-AUC (inverted); mean 0.08 for cancelled vs 0.26 for completed bookings |

`IsCanceled` is the target and is never a feature.

## 2. Retained features

All 26 retained columns are booking attributes fixed at confirmation time.

| Block | Columns | Timing argument |
|---|---|---|
| Stay | `ArrivalDateYear`, `ArrivalDateMonth`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights` | Requested stay, set when the booking is made |
| Party | `Adults`, `Children`, `Babies` | Party size on the booking |
| History | `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled` | Historical aggregates over bookings that ended before this one; they do not include this booking's outcome |
| Booking | `LeadTime`, `DaysInWaitingList`, `ADR`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests` | Lead time and price are fixed at confirmation; waiting-list days refer to the confirmation wait; special requests are recorded with the booking |
| Product | `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `Agent`, `Company`, `CustomerType` | Contracted attributes of the booking, set at reservation time |

`DepositType` deserves a note: it records the deposit policy contracted at
booking (no deposit / non-refund / refundable), not whether a deposit was
later paid, so it is known at confirmation and is kept.

## 3. Indirect leakage controls

Column exclusion alone is not sufficient; the evaluation also has to stop
information flowing from validation rows into training.

- **Group-aware split.** `split_v2` is an 85/15 group-disjoint split built
  from a 20-fold `StratifiedGroupKFold` partition. The group key is built
  from the cleaned feature values (never the target), so exact duplicates and
  feature-identical rows stay in one split. Development has 67,433 rows in
  44,089 groups; 5,113 groups have more than one row and the largest has 180.
  Mixed-label groups (177 groups, 1,559 rows) are genuine label noise, not
  leakage, because the features are identical but the target differs.
- **Duplicates are kept.** Dropping them would change the class prior and
  make evaluation unrepresentative; grouping removes the leakage instead.
- **Per-fold fitting.** Imputers, scalers, the one-hot vocabulary, PCA and
  LDA are fitted on the nine training folds only. Nothing is fitted on the
  full development set or the test set, with one exception: the explained
  variance curve in `reports/pca_lda.md` is fitted once for reporting and is
  used by no model.
- **No target-derived features.** There is no target encoding, no
  pseudo-labelling and no feature selected by looking at test performance.
- **Selection on out-of-fold predictions only.** The F1-optimal threshold is
  chosen on pooled OOF predictions. Test is evaluated once per experiment,
  after the model and threshold are frozen.
- **Tuning reuses the same folds.** `src/tuning/search.py` scores every trial
  on the same ten folds and never touches the test file.
- **Row-level cleaning is stateless.** Stripping whitespace and mapping
  `"NULL"`/`""` to `"Unknown"` depends on one row only, so applying it before
  cross-validation cannot leak across folds.

## 4. Verification

| Check | Command | Result |
|---|---|---|
| Feature/leakage overlap | `python -m src.data.audit --check` | No violations |
| Prepared matrices | same | No padding, `NULL` tokens or missing categoricals |
| Split reproducibility | `pytest tests/test_split_reproducible.py` | Rebuilds `split_v2` from raw and matches |
| Normalization invariants | `pytest tests/test_normalization.py` | Padding stripped, sentinel mapped, unseen levels to `Unknown` |
| Pipeline fitting | `pytest tests/test_dimensionality.py` | Reducer is inside the pipeline and not pre-fitted |

The generated audit (`reports/preprocessing_audit.md`) also lists per-column
level counts, test-only levels that map to `Unknown`, numeric ranges, and
group statistics.

## 5. Residual risks

- **Near-duplicates.** Grouping uses exact feature equality, not fuzzy
  matching. Two bookings with almost identical features can still land in
  different folds; this inflates nothing directly but makes the effective
  sample smaller than the row count suggests, which is why model comparisons
  use a paired block bootstrap over `group_id`.
- **Temporal drift.** The data covers 2014-2017 and the split is random, not
  temporal. Performance on a future period may be lower; the current
  protocol measures generalisation to unseen bookings, not to future seasons.
- **Label noise.** The 177 mixed-label groups cannot be predicted from the
  features by construction and put a ceiling on accuracy.
- **Post-confirmation edits.** Any raw field that hotel staff can edit after
  confirmation would be a leak; the four excluded columns are the ones in
  `H2.csv` with that property. A new export with fields such as final price,
  final room or cancellation reason would need a fresh audit.

## 6. Files

- `docs/decisions/0003-split-and-leakage.md` - original split/leakage rule
- `docs/decisions/0004-split-v2-85-15-10fold-cv.md` - current split protocol
- `docs/decisions/0005-categorical-normalization.md` - row-local cleaning
- `reports/preprocessing_audit.md` - generated column audit
- `src/data/audit.py` - the checker behind the audit
