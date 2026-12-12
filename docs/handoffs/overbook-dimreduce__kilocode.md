# Spec — Overbook: full model matrix + PCA/LDA dimensionality study

**Worktree:** `F:/Notes/Projects/GENERAL/Overbook` · branch `phase1-classification` · Runner: kilocode
**Goal:** `overbook-khalifa-ml`

## Read first
`classification/MODEL_RESEARCH_SPEC.md`, `classification/experiments/README.md`, `classification/data_cleaning/README.md`, `data/processed/clean_report.json`, `data/processed/pipeline_spec.json`, `data/processed/leakage_audit.json`.

## What already exists — do not rebuild
| Asset | State |
|---|---|
| `data/processed/clean.csv` | **52,580 rows × 28 cols**, 9.95 MB — already cleaned (dedupe removed 26,750 duplicate rows) |
| `data/processed/train.csv` / `holdout.csv` | split, holdout locked (`holdout.lock.json`) |
| `classification/experiments/{models,run_matrix,report,holdout_audit}.py` | written |
| `results/trials.jsonl` | **279 trials complete**, champion `histgb_plain` holdout ROC-AUC 0.8854 |

The matrix and holdout audit are done. **Do not re-run them unless a cleaning change requires it.**

## The PDF's requirements (`statistical analysis.pdf`, 10 sections)
The PDF is EDA, not a modelling recipe. Its actual constraints, verbatim from `=== IMPORTANT INTERPRETATION NOTES ===`:

1. Correlation is association, not causation.
2. Raw variance depends on units — do not compare across columns blindly.
3. Outliers are not automatically errors.
4. **`ReservationStatus` and `ReservationStatusDate` leak the outcome** — both must stay out.
5. **Fit imputers/encoders/scalers on training data only.**
6. Mutual information excluded the leakage fields explicitly; top signal: `DepositType 0.165`, `LeadTime 0.100`, `ADR 0.087`, `Agent 0.085`, `Country 0.081`, `TotalOfSpecialRequests 0.057`.

Also from the PDF: `Adults`/`Children`/`Babies`/`PreviousCancellations`/`PreviousBookingsNotCanceled`/`IsRepeatedGuest`/`BookingChanges`/`DaysInWaitingList` are numeric-as-float; `IsCanceled` = 58.27% / 41.73% split; `Company` is `NULL` for 75,641 rows; `Country` has 166 levels; `Agent` 224 levels.

## Deliverable 1 — `data/clean/` — the base model-ready cleaned data, one file per variant
The user asked for "all the base model cleaned data". Produce a **separate, explicitly-named export per cleaning decision** so the effect of each choice is measurable. All under `data/clean/`, all with the same row order, all reporting row/col counts:

| File | Rule |
|---|---|
`clean-01-as-is.csv` | the current `clean.csv` verbatim (28 cols) |
`clean-02-no-nullcompany.csv` | drops rows where `Company` is NULL/`NULL` (the 75,641-row gap) |
`clean-03-drop-constant.csv` | drops any zero-variance column (PDF §3 reports `Constant columns: []`, so verify, don't assume) |
`clean-04-outliers-clipped.csv` | ADR and LeadTime winsorised at the 0.5/99.5 percentile **computed on train only** |
`clean-05-minimal.csv` | `IsCanceled` + the top-10 MI features only |
`clean-06-full-engineered.csv` | `clean-05` + derived: `total_nights`, `total_guests`, `has_children`, `is_company`, `adr_per_guest`, `arrival_month_sin/cos`, `lead_time_bucket` |

Write `data/clean/README.md`: one row per variant — columns, rows, what changed, why, and **which model family it is meant for**. Every variant must still contain `IsCanceled` and none may contain `ReservationStatus` / `ReservationStatusDate`.

## Deliverable 2 — `classification/experiments/dimreduce.py` — PCA and LDA
A new, tested module. Never fit a transform on holdout.

- **PCA** — fit `StandardScaler` + `PCA` on **train only**; report explained variance ratio for 2, 5, 10, 20, 30, and 50 components; save `results/dimreduce/pca-variance.csv` and a cumulative-variance plot (`pca-variance.png`).
- **LDA** — fit `LinearDiscriminantAnalysis` on train only; n_components = min(n_classes-1, n_features) = 1 for binary. Report the separation it achieves and its coefficients ranked by |weight|.
- **Choose the retained dimensionality** by a stated rule (e.g. 95% cumulative variance) and record the number.
- Re-run the **top-3 model families** from the existing leaderboard on: raw train, PCA-reduced train, LDA-reduced train. Same folds, same seeds. This answers "how does PCA/LDA change model performance".
- Save everything under `results/dimreduce/`. Never touch `holdout.csv`.

## Deliverable 3 — `results/dimreduce/REPORT.md`
One table per cleaning variant × per representation (raw / PCA / LDA) × per model family, with ROC-AUC and PR-AUC. Then:
- Which cleaning variant wins, and whether the difference is inside fold std (say "noise" when it is).
- Whether PCA/LDA help or hurt, with the number.
- The features LDA leans on vs the PDF's MI ranking — where they agree and where they disagree.
- A `## Verified numbers` section (actual output) and a `## Assumptions` section. Never blur them.
- End with `## Awaiting instructions` — this run stops here, no promotion, no new champion claim unless the numbers justify it.

## Constraints
- **Do not re-run the 279-trial matrix or the holdout audit** unless a cleaning variant changes the training data — if it does, run only the affected variants and say so.
- Never fit imputers/encoders/scalers/PCA/LDA on holdout or on the full dataset.
- `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType` (post-booking) stay dropped. No PII. No row ids.
- `H2.csv` by pointer only: `F:/Notes/Projects/BUILD_ARTIFACT/cse382-hotel-ml/data/H2.csv`. Never copy it into the repo.
- No fabricated metrics. A failed variant goes into a failures file and is reported.
- No commits, no pushes. No code comments.

## Evidence of done
- `data/clean/` with all 6 CSVs + README, each row count stated.
- `dimreduce.py` runs, writes `pca-variance.csv`, `pca-variance.png`, and the comparison table.
- `results/dimreduce/REPORT.md` with the variant × representation × model table, `## Verified numbers`, `## Awaiting instructions`.
- Final message: rows per variant, retained n_components, best variant, and whether PCA/LDA helped (with the delta).
