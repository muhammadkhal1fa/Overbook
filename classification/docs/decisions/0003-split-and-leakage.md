# 0003 - Group-aware 70/15/15 split and leakage control

- Date: 2026-12-11
- Status: superseded by 0004

## Context

The H2 dataset contains exact duplicate rows and near-duplicate rows that become identical once leakage columns are removed. A plain random row split would place the same feature vector in training and validation or test, inflating measured performance.

## Decision

Use a 70/15/15 split built from a 20-fold `StratifiedGroupKFold` partition with `random_state=42`:

- Train: folds 0-13
- Validation: folds 14-16
- Test: folds 17-19

Grouping is based on all cleaned feature columns after dropping:

- `IsCanceled`
- `ReservationStatus`
- `ReservationStatusDate`
- `AssignedRoomType`
- `BookingChanges`

String fields are stripped of whitespace, `"NULL"` placeholders are treated as missing, and missing values use a sentinel before the group key is built.

## Why keep duplicate rows

Duplicate-heavy groups have a different cancellation rate from unique rows. Dropping duplicates would change the class prior and make the evaluation less representative. The group-aware split prevents leakage while preserving the booking distribution.

## Consequences

- No group appears in more than one split.
- Exact duplicates and feature-identical rows stay in the same split.
- Class prevalence is balanced across splits.
- The test set is touched only once.
- All preprocessing, encoding, target encoding, PCA, and LDA must be fit inside training folds only.
- Hyperparameter tuning uses `StratifiedGroupKFold` on the training portion.
- If the feature set changes enough to add or remove grouping fields, a new split version must be generated.
- No time-based holdout is used in this version. Future-booking drift is outside the current evaluation scope.
