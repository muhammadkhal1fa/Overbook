# 0006 - Dimensionality reduction: per-fold PCA and LDA

- Date: 2026-12-14
- Status: accepted

## Context

CSE382 section 9 asks for PCA on a prepared numeric representation, a
reported explained-variance justification for the retained components, and a
comparison of at least two supervised models with and without PCA (plus LDA
where appropriate). The classifier consumes either a one-hot matrix
(logistic regression) or native categorical columns (the GBDTs), so "the
numeric representation" is not obvious and needs an explicit choice.

Three candidate representations were considered:

1. **Numeric block only** (15 scaled numeric columns, no categoricals).
2. **All 26 features one-hot encoded** (251-259 columns per fold).
3. **A hand-built "semantic" block** (engineered ratios and aggregates).

## Decision

PCA receives **all 26 features, encoded exactly as the logistic regression
sees them**: numeric median-impute + `StandardScaler`, categorical
`"Unknown"` impute + `OneHotEncoder(min_frequency=20)`, cast to dense
`float32`.

- Representing the numeric block alone is rejected: it retains all 15
  columns, so a 95% rule removes almost nothing and the experiment answers
  the wrong question (it also scored 0.8996 OOF, no real compression).
- The hand-built semantic block is rejected: it drops raw categorical
  information and both models lost signal (0.852 logreg, 0.900 LightGBM).
- The one-hot matrix is what the linear model actually uses, so reducing it
  is a clean representation swap.

The reducer is a **pipeline step**, fitted inside each training fold. No
component, variance threshold or whitening setting is fitted on validation
rows or the test set.

### Component rule

The headline rule is `n_components=0.95` as a float, evaluated per fold, so
PCA keeps the smallest number of components whose cumulative explained
variance reaches 95%. This yields 38.9 ± 0.32 components per fold.

The rule is fixed **before** any model is scored. A component-count sweep is
reported as justification (10, 17, 25, 26, 39, 50, 87, 99% and no PCA), but
no experiment selects a component count from it.

### Second model and control

Two supervised families are compared with and without PCA:

- Logistic regression: exp-0001 vs exp-0006.
- LightGBM: exp-0003 (native) vs exp-0007 (dense one-hot, no PCA) vs
  exp-0008 (dense one-hot + PCA).

The dense control exists because PCA cannot consume native categorical
columns. Without it, the PCA delta would mix the rotation with the
native-to-one-hot encoding change. The control measures the encoding change
separately at -0.0002 OOF.

### LDA

For a binary target LDA projects to one supervised component. It is fitted
per fold and a logistic regression is trained on that column (exp-0009), so
the comparison holds the classifier family fixed.

LDA's `explained_variance_ratio_` sums to 1.0 by construction because it
describes retained discriminative directions, not total feature variance.
Its `components_for_*` fields are therefore not comparable with PCA rows.

## Evidence

| Comparison | OOF ROC-AUC delta |
|---|---:|
| Logistic regression: PCA 95% - original | -0.0101 |
| Logistic regression: LDA 1 - original | -0.0054 |
| LightGBM: dense one-hot - native | -0.0002 |
| LightGBM: PCA 95% - dense control | -0.0142 |

The component sweep shows the knee at 95%: 90% -> 95% buys +0.0157 AUC,
95% -> 99% buys +0.0060 while more than doubling width. Details and the
per-fold table live in `reports/pca_lda.md`.

## Consequences

- PCA is treated as a compression and visualisation tool, not a performance
  win; the deployed classifier keeps the unreduced representation.
- The reduction is available through `reduction:` blocks in the experiment
  configs, so a tuned or alternate model can be run on any representation
  without code changes.
- `tests/test_dimensionality.py` asserts the reducer is inside the pipeline
  and is not pre-fitted on the full development set.
