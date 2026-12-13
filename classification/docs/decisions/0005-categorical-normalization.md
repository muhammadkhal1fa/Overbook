# 0005 - Row-local categorical normalization shared by split and models

- Date: 2026-12-13
- Status: accepted

## Context

An audit of the preprocessing path found that the splitter and the model
inputs disagreed about what a categorical value is:

1. **Fixed-width space padding.** `Meal`, `ReservedRoomType`, `DepositType`,
   `Agent`, and `Company` are stored left-padded, e.g. `"          9"`.
   Every one of the 79,330 raw rows is affected. The splitter stripped these
   values when building the group key; the model paths passed them through
   untouched.
2. **Literal `"NULL"` modelled as a category.** `Agent` uses `"NULL"` on
   8,131 rows (10.2%) and `Company` on 75,641 rows (95.3%). The splitter
   treated `"NULL"` as missing; the models treated it as a real level. For
   `Company` this produced one legitimate level holding 95% of the data plus
   ~194 near-empty levels - a memorisation trap for any encoder.
3. **Three names for missing.** `__MISSING__` in grouping, `"Unknown"` in the
   one-hot/logistic path, native NaN handling in CatBoost.

None of these leaked labels: the values are unnormalized identically for
training and validation rows, and no statistic is derived from the validation
fold. They are correctness and hygiene defects, not leakage.

## Decision

Split preprocessing into two explicit layers.

### Layer 1 - stateless, row-local, applied once

`src/preprocessing/normalize.py` provides:

- `normalize_categorical_series`: strip whitespace, map `"NULL"` and `""`
  to missing.
- `normalize_categoricals`: apply the above and fill missing with `"Unknown"`.

`prepare_xy` - the single entry point every model path uses - now calls
`normalize_categoricals`. This is safe to run once, before cross-validation,
because the output for a row depends only on that row. It is mathematically
identical whether run once or per fold.

### Layer 2 - stateful, fit inside each fold

`SimpleImputer`, `StandardScaler`, and `OneHotEncoder` (`min_frequency`)
remain inside the logistic `Pipeline`, learned on the nine training folds
only. The GBDTs continue to use native categorical handling with no fitted
preprocessing. The category vocabulary stays global and target-free, as
documented in `0004`.

### Shared missing-token definition

`src/data/split.py::build_group_key` reuses `missing_token_replacements()`
from the same module, so the group key and the model inputs can no longer
drift apart. The splitter keeps the `__MISSING__` sentinel and an identical
join, so the output is unchanged.

## Evidence

- `split_v2` is byte-identical after the change: rebuilt `row_index`,
  `group_id`, `cv_fold`, and test assignments match the saved CSVs exactly.
  The split was **not** regenerated.
- The LightGBM A/B, same folds and parameters:
  padded/raw OOF ROC-AUC `0.942189` vs normalized `0.942189`,
  delta `0.000000`, max absolute OOF probability difference `0.0`.
  Trees are invariant to category relabeling, so the fix is a pure hygiene
  change for the existing models.
- After `prepare_xy`, zero padded values, zero literal `"NULL"` tokens, and
  zero missing categoricals reach the model matrices.

Because the A/B delta is exactly zero, the committed `exp-0001`-`exp-0005`
artifacts remain valid and were not re-run. Only category labels in future
importances and reports are cleaner.

## Consequences

- All four model families receive stripped, `"NULL"`-free categoricals with a
  single `"Unknown"` level.
- `tests/test_normalization.py` guards the invariants, including unseen test
  levels mapping to `"Unknown"`.
- `tests/test_split_reproducible.py` rebuilds the split from raw and fails if
  a preprocessing edit ever reshuffles folds.
- `python -m src.data.audit --check` writes
  `classification/reports/preprocessing_audit.md` and exits non-zero on
  padding, `"NULL"` tokens, missing categoricals, or feature/leakage overlap.
- Rare-category grouping, per-fold vocabularies, and numeric outlier policy
  remain out of scope; they change model behaviour and belong in a separate
  experiment.
