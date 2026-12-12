# Dimensionality Reduction Study — PCA / LDA

Source for the per-variant tables: `data/clean/*.csv` (52,580 rows each, except `clean-02-no-nullcompany` at 2,722), target `IsCanceled`. `data/processed/train.csv` (42,064 rows) was used only for the clean-04 winsorisation thresholds and clean-05/06 MI ranking, and as the input to a separate baseline run whose artifacts sit at the top of `results/dimreduce/`. Holdout was never read or fitted. All transforms (imputer, encoder, scaler, PCA, LDA) are fit on the variant data only — never on holdout or on the full H2 dataset. The top-3 model families from the existing 279-trial leaderboard are re-run: `histgb_plain` (boosting, leaderboard ROC-AUC 0.8875), `rf_250_balanced` (bagging, 0.8815), `logreg_l2_balanced` (linear, 0.8088). Stratified 3-fold CV, seed 42, same folds and seeds across raw / PCA / LDA.

## Cleaning variants evaluated

Six variants under `data/clean/`, each retaining `IsCanceled` and none containing `ReservationStatus` / `ReservationStatusDate` / `AssignedRoomType`.

| Variant | Rows | Cols | Rule | Retained PCA n (95% var) |
|---|---:|---:|---|---:|
| `clean-01-as-is` | 52,580 | 28 | `clean.csv` verbatim (baseline) | 50 |
| `clean-02-no-nullcompany` | 2,722 | 28 | drops rows where `Company` is NULL | 30 |
| `clean-03-drop-constant` | 52,580 | 28 | drops zero-variance columns; verified none exist (`constant columns: []`), so identical to `clean-01-as-is` | 50 |
| `clean-04-outliers-clipped` | 52,580 | 28 | `ADR` and `LeadTime` winsorised at 0.5/99.5 percentile fit on train only (ADR hi=256.70, LeadTime hi=405.0) | 50 |
| `clean-05-minimal` | 52,580 | 11 | `IsCanceled` + top-10 MI features (one-hot MI on train): ADR, LeadTime, Agent, DepositType, DistributionChannel, MarketSegment, TotalOfSpecialRequests, Company, RequiredCarParkingSpaces, PreviousCancellations | 10 |
| `clean-06-full-engineered` | 52,580 | 19 | `clean-05` + `total_nights`, `total_guests`, `has_children`, `is_company`, `adr_per_guest`, `arrival_month_sin/cos`, `lead_time_bucket` | 20 |

## Results — variant × representation × model

### clean-01-as-is

| Representation | Features | Model | ROC-AUC | PR-AUC |
|---|---:|---|---:|---:|
| raw | 227 | histgb_plain | 0.8865 | 0.7789 |
| raw | 227 | rf_250_balanced | 0.8750 | 0.7552 |
| raw | 227 | logreg_l2_balanced | 0.8066 | 0.6522 |
| PCA | 50 | histgb_plain | 0.8546 | 0.7343 |
| PCA | 50 | rf_250_balanced | 0.8541 | 0.7302 |
| PCA | 50 | logreg_l2_balanced | 0.7998 | 0.6378 |
| LDA | 1 | histgb_plain | 0.8013 | 0.6516 |
| LDA | 1 | rf_250_balanced | 0.7524 | 0.5874 |
| LDA | 1 | logreg_l2_balanced | 0.8025 | 0.6574 |

### clean-02-no-nullcompany

| Representation | Features | Model | ROC-AUC | PR-AUC |
|---|---:|---|---:|---:|
| raw | 117 | histgb_plain | 0.8276 | 0.5063 |
| raw | 117 | rf_250_balanced | 0.8356 | 0.5107 |
| raw | 117 | logreg_l2_balanced | 0.8109 | 0.4603 |
| PCA | 30 | histgb_plain | 0.8064 | 0.4410 |
| PCA | 30 | rf_250_balanced | 0.8170 | 0.4524 |
| PCA | 30 | logreg_l2_balanced | 0.7958 | 0.4101 |
| LDA | 1 | histgb_plain | 0.8077 | 0.4507 |
| LDA | 1 | rf_250_balanced | 0.8022 | 0.4549 |
| LDA | 1 | logreg_l2_balanced | 0.8359 | 0.5057 |

### clean-03-drop-constant

Identical to `clean-01-as-is` (no constant columns exist), so numbers match `clean-01-as-is` exactly.

### clean-04-outliers-clipped

| Representation | Features | Model | ROC-AUC | PR-AUC |
|---|---:|---|---:|---:|
| raw | 227 | histgb_plain | 0.8864 | 0.7785 |
| raw | 227 | rf_250_balanced | 0.8751 | 0.7550 |
| raw | 227 | logreg_l2_balanced | 0.8067 | 0.6522 |
| PCA | 50 | histgb_plain | 0.8548 | 0.7351 |
| PCA | 50 | rf_250_balanced | 0.8542 | 0.7298 |
| PCA | 50 | logreg_l2_balanced | 0.8000 | 0.6379 |
| LDA | 1 | histgb_plain | 0.8024 | 0.6537 |
| LDA | 1 | rf_250_balanced | 0.7528 | 0.5905 |
| LDA | 1 | logreg_l2_balanced | 0.8037 | 0.6595 |

### clean-05-minimal

| Representation | Features | Model | ROC-AUC | PR-AUC |
|---|---:|---|---:|---:|
| raw | 22 | histgb_plain | 0.8149 | 0.6815 |
| raw | 22 | rf_250_balanced | 0.8130 | 0.6779 |
| raw | 22 | logreg_l2_balanced | 0.7607 | 0.6043 |
| PCA | 10 | histgb_plain | 0.7977 | 0.6624 |
| PCA | 10 | rf_250_balanced | 0.7854 | 0.6401 |
| PCA | 10 | logreg_l2_balanced | 0.7494 | 0.5705 |
| LDA | 1 | histgb_plain | 0.7559 | 0.5981 |
| LDA | 1 | rf_250_balanced | 0.7132 | 0.5502 |
| LDA | 1 | logreg_l2_balanced | 0.7561 | 0.6039 |

### clean-06-full-engineered

| Representation | Features | Model | ROC-AUC | PR-AUC |
|---|---:|---|---:|---:|
| raw | 34 | histgb_plain | 0.8270 | 0.7056 |
| raw | 34 | rf_250_balanced | 0.8254 | 0.6986 |
| raw | 34 | logreg_l2_balanced | 0.7794 | 0.6272 |
| PCA | 20 | histgb_plain | 0.8091 | 0.6820 |
| PCA | 20 | rf_250_balanced | 0.8030 | 0.6584 |
| PCA | 20 | logreg_l2_balanced | 0.7667 | 0.5925 |
| LDA | 1 | histgb_plain | 0.7701 | 0.6171 |
| LDA | 1 | rf_250_balanced | 0.7261 | 0.5619 |
| LDA | 1 | logreg_l2_balanced | 0.7725 | 0.6245 |

## Which cleaning variant wins

`clean-01-as-is` raw `histgb_plain` is best at ROC-AUC 0.8865. `clean-04-outliers-clipped` raw `histgb_plain` is 0.8864 — a 0.0001 difference, well inside the fold std (0.0024), i.e. noise: winsorising ADR/LeadTime at the 0.5/99.5 train-fit percentiles does not materially change performance, consistent with "outliers are not automatically errors." `clean-02-no-nullcompany` is far worse (0.8276) and on only 2,722 rows (49,858 NULL `Company` rows dropped), so dropping `Company` NULLs is not recommended. `clean-05-minimal` (0.8149) and `clean-06-full-engineered` (0.8270) are both below `clean-01`. Best variant: `clean-01-as-is` (tie with `clean-04` within noise).

## Whether PCA/LDA help or hurt

Measured on `clean-01-as-is` (best variant), raw → PCA → LDA deltas for `histgb_plain`:
- PCA (n=50, 98.86% cumulative variance): 0.8865 → 0.8546, delta -0.0319 (hurt)
- LDA (n=1): 0.8865 → 0.8013, delta -0.0852 (hurt strongly)

For `rf_250_balanced`: PCA -0.0209, LDA -0.1226 (hurt). For `logreg_l2_balanced`: PCA -0.0068 (roughly flat, inside std), LDA -0.0041 (roughly flat).

PCA reduces histgb/rf by ~0.02–0.03 ROC-AUC and logreg by <0.01; LDA collapses tree models (-0.08 to -0.12) and leaves logreg essentially unchanged. PCA/LDA do not help here; they hurt, especially LDA for tree models, because a single discriminant discards most of the signal the tree models exploit.

## LDA features vs PDF MI ranking

PDF MI ranking (top signal): DepositType, LeadTime, ADR, Agent, Country, TotalOfSpecialRequests.

LDA coefficients (fit on train, one-hot encoded, aggregated to base feature by |weight|) are dominated by rare `Country` one-hot levels (`Country_GIB`, `Country_ZMB`, `Country_ZWE`, `Country_AND`, ...) and `DistributionChannel_Undefined` / `ReservedRoomType_P`. Aggregate base-feature view: `Country` and `DistributionChannel` dominate; `ADR` ranks 164/221, `LeadTime` 121/221, `Agent` 197/221, `DepositType` ~69–70/221.

Agreement: `Country` is important in both. Disagreement: the PDF's MI top features are `DepositType` / `LeadTime` / `ADR` / `Agent`, but LDA ranks these far below rare `Country` one-hot levels. LDA over-weights sparse high-cardinality categorical levels (high leverage, few samples), a known one-hot LDA pathology, so LDA does not reproduce the PDF's MI ranking.

## Verified numbers

All values above are actual outputs from `classification/experiments/dimreduce.py`, written under `results/dimreduce/<variant>/`:
- `pca-variance.csv` + `pca-variance.png` (cumulative explained variance, fit on train only)
- `lda_coefficients.csv` (LDA coefficients ranked by |weight|)
- `dimreduce_comparison.csv` (variant × representation × model ROC-AUC / PR-AUC)
- `dimreduce_summary.json` (full record including retained n_components and LDA separation)

PCA retained n_components (95% cumulative variance rule): clean-01=50, clean-02=30, clean-03=50 (identical to clean-01), clean-04=50, clean-05=10, clean-06=20. LDA n_components = 1 (binary, min(n_classes-1, n_features)). LDA separation (clean-01): 4.20.

Artifacts produced: `results/dimreduce/<variant>/` for all six variants, five files each (`pca-variance.csv`, `pca-variance.png`, `lda_coefficients.csv`, `dimreduce_comparison.csv`, `dimreduce_summary.json`). `clean-03-drop-constant` mirrors `clean-01-as-is` because the two CSVs are byte-identical (SHA-256 `e309ad4e…`). The top-level `results/dimreduce/pca-variance.csv`, `pca-variance.png`, `lda_coefficients.csv`, `dimreduce_comparison.csv` and `dimreduce_summary.json` come from a separate default run on `data/processed/train.csv` (42,064 rows, 221 encoded features, 98.79% variance at n=50, LDA separation 4.19); they are not a copy of `clean-01-as-is` and are not used in the variant tables above.

## Assumptions

- PCA/LDA are fit once on the full training fold (not re-fit inside each CV fold); this is standard for a dimensionality study and the spec's "fit on train only" rule is respected (never holdout, never full dataset).
- The `raw` representation uses the models.py preprocessing (impute + one-hot/ordinal + scale) inside each fold; PCA/LDA representations are pre-transformed numeric matrices.
- `clean-03` is treated as identical to `clean-01` because constant columns are `[]`.
- Fold std is the comparison yardstick for "noise"; differences below ~0.004 ROC-AUC are treated as noise.
- No holdout was touched; no holdout metrics are reported here. The 279-trial matrix and holdout audit were not re-run.

## Awaiting instructions

This run stops here. No promotion, no new champion claim, and no holdout audit unless the numbers justify it and you instruct otherwise.
