# Overbook compare-all harness — kilocode

## Target
Worktree: `F:/Notes/Projects/GENERAL/Overbook` (branch `phase1-classification`). You are one of three concurrent kilocode workers. You own new file `classification/experiments/compare.py`, its tests, and `classification/experiments/results/compare/`. Do not edit `models.py`, `run_matrix.py`, `report.py`, `classification/research/`, or any trial/leaderboard file owned by the training worker.

## Task
Build one command that compares every model result across every results directory, including dev matrix trials, optional holdout audits, and models saved by the training worker. The user needs a single, trustworthy comparison surface for all models.

## Read first
1. `classification/experiments/README.md`
2. `classification/experiments/report.py`
3. `classification/experiments/run_matrix.py`
4. One `trials.jsonl` record from `classification/experiments/results/trials.jsonl`
5. `classification/experiments/results/leaderboard.md`
6. `classification/experiments/results/final_audit/final_audit.json`

## Work
1. Implement `classification/experiments/compare.py` with this CLI: `python classification/experiments/compare.py [--results-dir DIR ...] [--top N] [--metric roc_auc|pr_auc|f1|brier|log_loss] [--include-skipped] [--json]`. Default results dirs: `classification/experiments/results`, `results/broad`, `results/verify` when present.
2. Load every `trials.jsonl`, normalize schema differences, dedupe by trial id, and preserve whether a trial is complete, failed, or skipped. Never silently drop a failed or skipped trial.
3. Rank by mean fold metric with a tie-break on lower standard deviation, then wall time. Merge holdout metrics from `final_audit/final_audit.json` when present and label dev vs holdout separately. Do not mix them into one score.
4. Write: `results/compare/leaderboard.csv`; `results/compare/leaderboard.md`; `results/compare/summary.json`; `results/compare/plots/` with a ROC-AUC ranking bar chart, a metric heatmap by variant, and a wall-time-vs-score scatter; `results/compare/README.md` with exact commands and column definitions.
5. Link saved model artifacts: for each trial, report whether `results/models/<trial_id>.joblib` exists and its size. Do not load or execute the models.
6. Add `classification/experiments/tests/test_compare.py` using tiny synthetic trials JSONL fixtures. Cover missing dirs, duplicate trials, skipped trials, holdout merge, and metric ordering. Run the tests and the real comparison command.

## Constraints
- No commits, pushes, PRs, or branch changes.
- No code comments.
- Read-only on existing trial and holdout files; write only under `results/compare/` and your test fixture dir.
- Never read `data/processed/holdout.csv`.
- Do not fabricate metrics; every number must come from a file you read.
- Tolerance for concurrent writes: if a `trials.jsonl` is mid-write, retry once, then report it as unreadable rather than crashing the whole comparison.

## Done when
`python classification/experiments/compare.py` runs on the existing results and writes all five outputs; the new tests pass; the leaderboard includes every complete, failed, and skipped trial with dev/holdout separation. Report exact output paths, row counts, the top 3 variants, and test results. A non-zero exit is failure; if blocked, state the blocker and what you completed.
