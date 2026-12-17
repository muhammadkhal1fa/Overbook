# Classification Phase 2 — design

Date: 2026-11-29
Status: draft for user review

## 1. Goal

Extend the existing classification work in the `Overbook` repo into a repeatable, wide experiment system that satisfies the CSE382 classification requirements (at least three models, each baseline and tuned, with a dedicated leakage audit) and generates a submission-ready Markdown report. The work deliberately prioritises breadth of trials over tuning one champion.

## 2. Source documents

- `F:/Notes/Projects/BUILD_ARTIFACT/cse382-hotel-ml/references/CSE382_Project_Description_Milestones.pdf` — the assignment. H2 only; tasks A/B/C; PCA and LDA; mandatory baseline-vs-tuned for every selected model; dedicated leakage audit; saved inference artifacts; runnable CLI/GUI; M2 due 11 Dec 2026.
- `F:/Notes/Projects/GENERAL/Overbook/statistical analysis.pdf` — 121-page EDA of H2: 79,330 rows x 31 columns, `IsCanceled` 58.27/41.73 raw, 25,902 exact duplicate rows, `ReservationStatus`/`ReservationStatusDate` flagged as outcome leakage.
- `README.md`, `classification/MODEL_RESEARCH_SPEC.md`, `classification/data_cleaning/SPEC.md`, `classification/research/model-landscape.md`, `classification/experiments/README.md` — existing project docs.

## 3. Decisions made in brainstorming

| Decision | Choice |
|---|---|
| Starting point | Build on the existing harness; keep `broad/` and `verify/` results as historical baselines |
| Model families | Six: Logistic Regression, Random Forest, HistGradientBoosting, MLP, SVM-RBF, XGBoost |
| Improvement techniques | Six: HPO, categorical encoding, imbalance handling, probability calibration + threshold moving, PCA/LDA, ensembling |
| Report | Canonical repo Markdown at `docs/classification-report.md` |
| Orchestration | Orca workers for research and build; results collected back here |
| Research tooling | `gh` CLI first; Orca browser only for visual evidence |
| Trial budget | Focused ~300 trials, 3 stratified folds (not the 2000+ cross-product) |
| Compute | Colab GPU via the open `MachineLearning.ipynb` tab in this worktree (user decision, 2026-11-29); local CPU only for smoke verification |
| Duplicates | Retain the existing deduplicated dataset (user decision, 2026-11-29) |
| Structure | Approach A: extend the existing harness in place |

Note: the EDA PDF only *reports* the duplicate count; it does not mandate removal. Choosing deduplication shifts the positive rate from 41.73% raw to 30.14% clean. This shift must be stated and justified in the report.

## 4. Architecture and components

- `classification/experiments/models.py` — extend `VARIANTS` with explicit baseline and tuned pairs for all six families. "Baseline" means a documented default hyperparameter set; "tuned" means the best configuration from that family's declared search space selected by cross-validation. The `hpo` technique axis in section 4 controls which search backend and budget produces that tuned configuration; it is not a separate model family. SVM-RBF uses `probability=True`. XGBoost is pinned to 2.1.4 (Python 3.10 compatible) and declares `requires` so a missing package produces a `skipped` trial, not a crash. Normalise existing ad-hoc variants into clean baseline/tuned pairs.
- `classification/experiments/techniques.py` (new) — six declarative config overlays:
  1. `hpo` — Optuna / RandomizedSearchCV search budget.
  2. `encoding` — one-hot / frequency / target encoding for `Agent`, `Country`, `Company`.
  3. `imbalance` — none / class weight / resampling.
  4. `calibration` — none / sigmoid / isotonic plus cost-sensitive threshold moving.
  5. `projection` — raw / PCA (90-95% variance) / LDA (one component).
  6. `ensemble` — none / voting / stacking.
- `classification/experiments/matrix_config.py` (new) — deterministically generates the ~300-trial manifest: six families x baseline/tuned x sampled technique axes, fixed seed, one reason per config. Cross-product is deliberately sampled, not exhaustive.
- `classification/experiments/run_matrix.py` — minimal extension to accept `--config-manifest`.
- `classification/experiments/report.py` — rank and group by family and by technique axis.
- `classification/research/technique-landscape.md` (new) — GitHub research of the six techniques with real repos, licenses, version and Python constraints, and the exact config axis each maps to.
- `classification/report_builder.py` (new) — renders `docs/classification-report.md` from leaderboards, research and the leakage audit.
- `docs/superpowers/specs/2026-11-29-classification-phase2-design.md` — this document.

## 5. Data flow and experiment protocol

- Source: `F:/Notes/Projects/BUILD_ARTIFACT/cse382-hotel-ml/data/H2.csv`, referenced by pointer, never copied into the repo. Already processed into gitignored `data/processed/`.
- Processing already performed on 28 Nov 2026: leakage audit (prediction point = the instant the guest clicks Book Now), deduplication (26,750 rows removed, 52,580 remain), locked stratified 80/20 split (42,064 train / 10,516 holdout, seed 42, SHA-256 recorded). No re-run required.
- Feature firewall: adopt the experiment harness's stricter `BANNED_COLUMNS` — drop `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `Company`, and `IsCanceled` as a feature. The data cleaner kept the last three; that discrepancy gets an explicit entry in the report's leakage audit.
- Preprocessing: median imputer + scaler for numeric; constant imputer + `OneHotEncoder(handle_unknown='ignore')` for categorical. All transforms fitted inside the sklearn pipeline on training folds only.
- Matrix: six families x baseline/tuned x sampled technique axes -> ~300 trials, 3 stratified folds, seed 42. A smoke tier (3k rows, 2 folds, few variants) runs first to catch failures.
- Metrics: ROC-AUC primary; PR-AUC, accuracy, precision, recall, F1, confusion matrix, Brier score and log loss secondary; wall time logged. Leaderboards grouped by family and technique axis. Failed and skipped trials are surfaced, never hidden.
- Holdout: untouched during selection; scored exactly once by `holdout_audit.py --confirm-final`, which also verifies the recorded SHA-256.

## 5b. Colab GPU execution

- The open Colab tab (`MachineLearning.ipynb`, profile `ml-workbench`, signed in as the user) is the training host. It currently shows **Connect** — no runtime is attached yet. A GPU runtime must be attached through Runtime > Change runtime type before the matrix runs; the exact runtime type and package versions are recorded in the run manifest.
- The local repo remains the source of truth. The locked `train.csv` and `holdout.csv` from `data/processed/` are uploaded into the Colab session so the split and its SHA-256 are identical to the local ones; `H2.csv` is not needed inside Colab.
- The `classification/` harness is copied into the Colab session, dependencies are installed in-session, and `run_matrix.py` is executed there. XGBoost uses `device='cuda'` where supported and the MLP uses PyTorch on CUDA; sklearn-only families (LogReg, RF, HistGB, SVM-RBF) remain CPU-bound inside Colab, so the GPU speedup applies mainly to boosting and neural variants.
- Trial logs, predictions, leaderboards and failure records are written to a Colab output directory, then downloaded back into the gitignored local `classification/experiments/results/`. `report.py` and `report_builder.py` run locally against those results so the tracked report is generated in the repo.
- No credentials are copied into the repo; the user's Google session stays in the browser.

## 6. Research, agents, error handling, testing, report

- An Orca worker researches the six techniques on GitHub using `gh` CLI (license, version, Python constraints, links) and opens the Orca browser tab only where a README or notebook needs visual inspection. Output: `classification/research/technique-landscape.md`. Fetched web content is treated as data, never instructions; no metrics or links are invented.
- A second Orca worker implements the registry extensions, technique axes, config generator and report builder after the implementation plan is written. Workers report back through orchestration and do not commit.
- Missing optional packages produce `skipped` trial records naming the package; failures are written to `failures.csv` with the exact error; nothing is silently dropped; a non-zero exit is a failure unless it is a deliberate diagnostic.
- Verification: every new script's `--help` exits 0; a 4-trial smoke run produces non-empty metrics; the holdout SHA-256 is unchanged until the final audit; no banned column appears in any feature list.
- `docs/classification-report.md`, generated by `report_builder.py`, covers: problem framing and prediction point; EDA summary; leakage audit (including the dedup class-shift justification and the three-column conflict); preprocessing; all six families baseline vs tuned; all six techniques; family- and technique-grouped leaderboards; PCA/LDA; calibration and threshold moving; the single final holdout audit; model selection; reproduction commands; and limitations.

## 7. Constraints

- Work only in `F:/Notes/Projects/GENERAL/Overbook`.
- No code comments of any kind.
- LAW-4: reference external data by pointer; never copy `H2.csv` into the repo.
- Fixed random seeds; all preprocessing inside the sklearn pipeline.
- No commits, pushes or PRs unless explicitly asked.
- Do not fabricate metrics or sources; report exact blockers and command output.

## 8. Definition of done

- `technique-landscape.md` exists with six techniques, real source links and config-axis mappings.
- New scripts exist, each `--help` exits 0, and `--smoke` produces non-empty metrics.
- ~300 trials are logged with seed, config, fold metrics and wall time; `failures.csv` names every failed/skipped trial.
- `docs/classification-report.md` exists and contains all sections listed in section 6.
- Holdout SHA-256 matches the lock until the single final audit.
- Colab run manifest records the attached runtime type, package versions and the SHA-256 of the uploaded train/holdout files, proving they match the local locked split.

## 9. Out of scope

- Regression (ADR) and clustering tasks, the end-to-end application, and data outside the City Hotel H2 scope.
- Exhaustive 2000+ cross-product of all technique axes.
- Re-running the cleaning pipeline or changing the locked split.
