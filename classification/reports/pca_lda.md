# PCA and LDA for the cancellation classifier

Required comparison for CSE382 section 9: apply PCA to a prepared numeric representation, report explained variance, justify the number of retained components, and compare at least two supervised models with and without PCA. LDA is included for the original/PCA/LDA comparison.

## 1. Protocol

| Item | Value |
|---|---|
| Split | `split_v2` 85/15, group-disjoint |
| CV | 10-fold, grouped by 26-feature block |
| Target | `IsCanceled` |
| Primary metric | ROC-AUC on out-of-fold predictions |
| Reducer fitting | inside the model pipeline, one fit per training fold |
| Threshold | F1-optimal on OOF predictions |
| Test set | evaluated once per experiment, never used to choose components |

## 2. What PCA receives

PCA needs a dense numeric matrix, so all 26 features are encoded first, inside the same per-fold pipeline:

| Block | Preparation | Columns |
|---|---|---:|
| 15 numeric features | median impute, `StandardScaler` | 15 |
| 11 categorical features | constant `"Unknown"` impute, one-hot with rare levels (< 20 rows) grouped | 252 |
| **Total input to PCA** | | **267** |

The dummy block is dominated by three high-cardinality columns: `Agent` keeps 99 levels, `Country` 66 and `Company` 30 at the `min_frequency=20` threshold. Because the category vocabulary is rebuilt on each fold's training rows, the matrix width varies slightly between folds (251-259 in the ten folds; 267 on the full development set).

## 3. Explained variance

| Retained variance | Components | Share of input columns |
|---|---:|---:|
| 80% | 17 | 6.4% |
| 90% | 26 | 9.7% |
| 95% | 39 | 14.6% |
| 99% | 88 | 33.0% |

![Explained variance](figures/pca_explained_variance.png)

Per-fold behaviour of the PCA runs (each fold fits its own reducer):

| Fold | Components | Cumulative variance | Input columns |
|---:|---:|---:|---:|
| 0 | 39 | 95.25% | 256 |
| 1 | 39 | 95.26% | 259 |
| 2 | 39 | 95.26% | 251 |
| 3 | 39 | 95.25% | 254 |
| 4 | 39 | 95.26% | 253 |
| 5 | 39 | 95.26% | 256 |
| 6 | 38 | 95.02% | 251 |
| 7 | 39 | 95.25% | 256 |
| 8 | 39 | 95.26% | 254 |
| 9 | 39 | 95.22% | 257 |

Retained components: **38.9 ± 0.32** (range 38-39); cumulative variance **95.23% ± 0.07 pp**.

## 4. Why 39 components

The 95% variance rule is fixed before any model is scored, so the component count cannot drift toward whatever scores best. To check that the threshold is sensible rather than arbitrary, the component count was swept on the same folds with the same classifier (`src.evaluation.pca_sensitivity`, untuned logistic regression):

| Arm | Components fitted | OOF ROC-AUC | Δ vs no PCA |
|---|---:|---:|---:|
| No reduction | 255 | 0.901236 | — |
| PCA 10 components | 10.0 | 0.774918 | -0.1263 |
| PCA 80% variance | 17.0 | 0.852531 | -0.0487 |
| PCA 25 components | 25.0 | 0.873980 | -0.0273 |
| PCA 90% variance | 26.0 | 0.875440 | -0.0258 |
| PCA 95% variance | 38.9 | 0.891146 | -0.0101 |
| PCA 50 components | 50.0 | 0.894404 | -0.0068 |
| PCA 99% variance | 86.9 | 0.897064 | -0.0042 |
| LDA 1 component | 1.0 | 0.895833 | -0.0054 |

The curve has a clear knee at 95%. Widening 90% → 95% (26 → 39 components) buys +0.0157 AUC; widening 95% → 99% (39 → 87 components) buys only +0.0059 while more than doubling the width. Narrowing to 80% (17 components) costs -0.0386 AUC against the 95% setting. So 95% is where the marginal component stops paying for itself: it keeps the compressed representation close to the unreduced baseline while still removing 85% of the columns.

- 90% (26 components) is the stricter option. It is defensible, but the sweep shows it gives up 0.0157 AUC for 13 fewer columns.
- 99% (88 components) retains almost everything and recovers only 0.0059 AUC, which defeats the purpose of the reduction.
- The sweep is a justification check, not a selection step: the 95% setting was fixed first, the sweep is reported to show the choice sits on the knee, and no experiment in section 5 uses a component count picked from this table. Untuned logistic regression is used throughout so the comparison isolates the reduction step.

## 5. With and without PCA

### 5.1 Logistic regression (one-hot, 256-267 columns)

| Configuration | OOF ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | CV time |
|---|---:|---:|---:|---:|---:|
| Original features (exp-0001) | 0.901236 | 0.890828 | 0.873845 | 0.7660 | 28s |
| PCA 95% (exp-0006) | 0.891146 | 0.886993 | 0.869905 | 0.7673 | 13s |
| LDA 1 component (exp-0009) | 0.895833 | 0.891796 | 0.868195 | 0.7697 | 14s |

### 5.2 LightGBM

The dense control (exp-0007) exists so that the PCA comparison is not confounded by the encoding change: PCA cannot consume native categorical columns, so the PCA arm has to use the one-hot matrix.

| Configuration | OOF ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | CV time |
|---|---:|---:|---:|---:|---:|
| Native categorical, no PCA (exp-0003) | 0.942189 | 0.933939 | 0.921778 | 0.8181 | 88s |
| Dense one-hot, no PCA (exp-0007) | 0.942010 | 0.934176 | 0.922535 | 0.8196 | 39s |
| Dense one-hot + PCA 95% (exp-0008) | 0.927804 | 0.927187 | 0.914285 | 0.8141 | 58s |

### 5.3 Deltas

| Comparison | Δ OOF ROC-AUC | Δ Test ROC-AUC |
|---|---:|---:|
| Logistic regression: PCA - original | -0.0101 | -0.0038 |
| Logistic regression: LDA - original | -0.0054 | +0.0010 |
| LightGBM: dense - native encoding | -0.0002 | +0.0002 |
| LightGBM: PCA - dense control | -0.0142 | -0.0070 |
| LightGBM: PCA - native baseline | -0.0144 | -0.0068 |

### 5.4 Block-bootstrap intervals on the deltas

A point difference says nothing about whether it is real. The deltas below are re-estimated with a paired block bootstrap: whole `group_id` blocks are resampled with replacement (2,000 replicates, seed 42), so duplicate bookings stay together. Row-level resampling would overstate precision because the development set has 67,433 rows but only 44,089 booking groups.

| Comparison | Split | Δ ROC-AUC | 95% CI | Bootstrap p |
|---|---|---:|---|---:|
| Logistic regression: PCA - original | oof | -0.0101 | (-0.0138, -0.0064) | 0.000 |
| Logistic regression: PCA - original | test | -0.0038 | (-0.0118, +0.0034) | 0.159 |
| Logistic regression: LDA - original | oof | -0.0054 | (-0.0067, -0.0041) | 0.000 |
| Logistic regression: LDA - original | test | +0.0010 | (-0.0047, +0.0093) | 0.458 |
| LightGBM: dense - native encoding | oof | -0.0002 | (-0.0011, +0.0008) | 0.324 |
| LightGBM: dense - native encoding | test | +0.0002 | (-0.0020, +0.0025) | 0.422 |
| LightGBM: PCA - dense control | oof | -0.0142 | (-0.0161, -0.0122) | 0.000 |
| LightGBM: PCA - dense control | test | -0.0070 | (-0.0111, -0.0029) | 0.002 |

On out-of-fold predictions every reduction interval excludes zero: the PCA and LDA losses are larger than fold noise, and the encoding change is the only comparison whose interval contains zero. On the smaller test set only the LightGBM PCA loss stays significant; the logistic deltas are within test noise. That is the expected pattern when selection happens on OOF and the test set is used once.

Reproduce with `python -m src.evaluation.bootstrap --left exp-0006_logreg_pca --right exp-0001_logreg_baseline`.

## 6. LDA

For a binary target LDA projects to a single supervised component. It is fitted per fold like PCA, and a logistic regression is fitted on that one column so the comparison uses the same classifier family. On OOF predictions it is closer to the original-feature logistic regression than PCA is: the discriminant uses the labels, so it can keep the direction that separates the classes.

Each fold retained 1 component, as expected for a binary target.

The LDA gap is -0.0054 OOF AUC, smaller than the fold-to-fold spread of the baseline (±0.0085), and its test delta is positive. The honest reading is that a single supervised component is *not worse* than the full one-hot representation, not that LDA improves it; model selection stays on OOF AUC, which favours the original features.

One artefact to note when reading `reduction_summary.csv`: `LinearDiscriminantAnalysis.explained_variance_ratio_` sums to 1.0 by construction because it measures the retained discriminative directions, not total feature variance. Its `components_for_*` fields are therefore not comparable with the PCA rows; only `n_components` is used from the LDA record.

## 7. Interpretation

- PCA compresses about 255 input columns to 39 and costs 0.010 AUC for logistic regression and 0.014 AUC for LightGBM (OOF), while retaining 95.2% of the variance.
- The loss is larger for the tree model. Trees split on individual columns; after rotation each column is a mixture of many original features, so axis-aligned splits become less informative.
- The encoding change alone is nearly free for LightGBM (-0.0002 OOF), which is why the dense control is reported: the PCA gap is attributable to the rotation, not to one-hot encoding.
- Supervised LDA compresses to one dimension at a smaller cost than PCA at 39 dimensions, because it is allowed to use the target when choosing the projection. It is a comparison point, not a deployment candidate: one dimension is too coarse for calibrated probabilities.
- Practical conclusion: for this dataset PCA is a compression and visualisation tool, not a performance win. The deployed classifier should use the original feature representation.

## 8. Leakage and experimental integrity

- The reducer is a pipeline step fitted only on each fold's training rows. Validation rows are transformed with the reducer fitted without them; the test set is transformed by the reducer fitted on the full development set.
- No component count, whitening setting or feature subset was chosen using test performance. The 95% variance rule is fixed and the component count is a per-fold output, not a tuned hyperparameter.
- The explained-variance curve in section 3 is fitted once on the development set for reporting only; it is not used by any model.
- The four leakage columns (`ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`) are excluded before encoding, so no outcome information enters the matrix PCA sees.

## 9. Reproduction

```powershell
cd classification
python -m src.models.reduced_model --config configs/classification/logreg_pca.yaml
python -m src.models.reduced_model --config configs/classification/lightgbm_dense.yaml
python -m src.models.reduced_model --config configs/classification/lightgbm_pca.yaml
python -m src.models.reduced_model --config configs/classification/logreg_lda.yaml
python -m src.evaluation.pca_sensitivity
python -m src.evaluation.pca_report
```

## 10. Files

| File | Contents |
|---|---|
| `experiments/exp-0006_logreg_pca/` | PCA + logistic regression |
| `experiments/exp-0007_lightgbm_dense/` | dense one-hot control |
| `experiments/exp-0008_lightgbm_pca/` | PCA + LightGBM |
| `experiments/exp-0009_logreg_lda/` | LDA + logistic regression |
| `experiments/exp-000*/reduction_summary.csv` | per-fold components and variance |
| `reports/figures/pca_explained_variance.png` | variance curve |
| `reports/figures/pca_explained_variance.csv` | curve data |
| `reports/figures/pca_sensitivity.csv` | component-count sweep |
| `reports/figures/bootstrap_*.json` | paired block-bootstrap deltas |
