# Spec — Overbook: finish the classification pipeline

**Worktree:** `F:/Notes/Projects/GENERAL/Overbook` · branch `phase1-classification` · Runner: kilocode
**Goal:** `overbook-khalifa-ml` · Runner spec: `classification/MODEL_RESEARCH_SPEC.md`

## Read first
`classification/MODEL_RESEARCH_SPEC.md`, `classification/experiments/README.md`, `classification/research/model-landscape.md`, `classification/data_cleaning/README.md`, and the current `experiments/results/leaderboard.md`.

## Context — what already exists (do not rebuild)
- Cleaning pipeline is done: `data/processed/clean.csv` (9.95 MB), `holdout.csv` (1.97 MB), `leakage_audit.json`, `split_manifest.json`.
- Scripts are written: `experiments/models.py`, `run_matrix.py`, `report.py`, `holdout_audit.py`.
- One run has happened but **`smoke=True`, 3000 dev rows, 2 folds, 4 variants only**. That is not the deliverable.

## Deliverable 1 — full matrix run
Run the full development matrix, not a smoke sample:
```
python classification/experiments/run_matrix.py --family all --max-trials 300 --folds 5 --seeds 42,7,2026
```
Requirements: every variant in `models.py` attempted, `smoke=False`, 5 stratified folds × 3 seeds, and `results/leaderboard.md` + `leaderboard.csv` + `trials.jsonl` written with **no INCOMPLETE/SKIPPED/MISSING rows silently dropped** — failures go to `failures.csv` and are reported.

If a variant cannot run on this machine, record the exact error in `failures.csv` and name it in the final report. Do not delete it.

## Deliverable 2 — final holdout audit
Only after the leaderboard is complete, run the single final evaluation of the rank-1 config:
```
python classification/experiments/holdout_audit.py --confirm-final
```
Must produce `experiments/results/holdout_report.md` containing: champion config, holdout ROC-AUC, PR-AUC, F1, Brier, log-loss, confusion matrix, and the calibration read. It must refuse to run without `--confirm-final`.

## Deliverable 3 — a decision line
Append to `experiments/results/holdout_report.md` a final section `## Champion` naming ONE model, its holdout numbers, and why it beats the next-best by a margin that matters (or state that the margin is noise).

## Constraints
- Do not touch `data/processed/clean.csv` or `holdout.csv`; do not re-run cleaning.
- Do not copy `H2.csv` into the repo (LAW-4 pointer only).
- No fabricated metrics. If a run fails, report the exact command and error.
- No commits, no pushes.
- No code comments.

## Evidence of done
- `results/leaderboard.md` with `smoke=False` and ≥15 complete variants.
- `results/holdout_report.md` with all six metrics and `## Champion`.
- Final message listing: variants run, failures, champion, holdout ROC-AUC.

Non-zero exit is failure unless it is a reported blocker.
