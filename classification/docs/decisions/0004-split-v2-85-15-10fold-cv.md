# 0004 - 85/15 split with 10-fold group-aware CV

- Date: 2026-12-11
- Status: accepted
- Supersedes: 0003

## Context

The 70/15/15 split in 0003 reserved a fixed 15% validation set. That made validation straightforward, but every model comparison and tuning run was limited to a smaller training portion. A single 15% validation set also gives a noisier performance estimate than cross-validation.

## Decision

Use an 85/15 outer split and 10-fold cross-validation on the development portion:

- Outer partition: 20-fold `StratifiedGroupKFold` with `random_state=2026`
- Development: outer folds 0-16 (85%)
- Test: outer folds 17-19 (15%)
- Development CV: 10-fold `StratifiedGroupKFold` with `random_state=2026`

The development set is used for model comparison, hyperparameter tuning, and threshold selection through out-of-fold predictions. The test set is evaluated once after the final model is selected and refit on all development rows.

Two model-ready CSV files are generated:

- `classification/data/processed/split_v2/development.csv`
- `classification/data/processed/split_v2/test.csv`

Both files include `row_index`, `group_id`, `split`, and `cv_fold`. Development rows have `cv_fold` values 0-9. Test rows have `cv_fold = -1`.

The following leakage columns are excluded from both CSVs:

- `ReservationStatus`
- `ReservationStatusDate`
- `AssignedRoomType`
- `BookingChanges`

Grouping continues to use all cleaned feature columns after removing the target and leakage columns. String fields are stripped, `"NULL"` placeholders are treated as missing, and missing values use a sentinel before the group key is built.

## Consequences

- Development has about 67,433 rows and test has about 11,897 rows.
- Each CV fold has about 6,743 validation rows and about 60,689 training rows.
- No group appears in more than one outer split or more than one CV fold.
- Every development row is used for validation exactly once.
- Model selection and threshold selection use out-of-fold predictions, not the test set.
- Early stopping must use an inner validation split from each CV training portion, not the CV fold being scored.
- The fresh test split may overlap the historical `split_v1` test by chance. This is accepted because no model has been evaluated on `split_v1`.
- `split_v1` remains in the repository for reproducibility but is no longer the active protocol.
