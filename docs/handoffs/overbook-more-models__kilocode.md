# Overbook more models — kilocode

## Target
Worktree: `F:/Notes/Projects/GENERAL/Overbook` (branch `phase1-classification`). You are one of three concurrent kilocode workers. You own `classification/experiments/models.py`, `classification/experiments/run_matrix.py`, and new files under `classification/experiments/results/` that the harness writes. Do not edit `classification/research/`, `classification/experiments/report.py`, or `classification/experiments/compare.py`.

## Task
Actually train more classification variants and persist real fitted model artifacts plus metrics. The existing matrix trained 18 variants across 5 folds x 3 seeds (279 trials) but did not save models; only `classification/artifacts/logistic_classifier.joblib` exists. Fix that and add more model families.

## Read first
1. `README.md`
2. `classification/experiments/README.md`
3. `classification/experiments/models.py`
4. `classification/experiments/run_matrix.py`
5. `classification/experiments/results/leaderboard.md`
6. `classification/experiments/results/holdout_report.md`
7. `docs/superpowers/plans/2026-11-29-classification-phase2.md`

## Work
1. Inspect the variant registry and confirm how `--save-models` is wired. If it is incomplete, finish it so each fitted fold model is written to `results/models/<trial_id>.joblib` and the manifest records the mapping.
2. Add at least these if the environment supports them: XGBoost baseline and tuned; LightGBM baseline and tuned; CatBoost baseline and tuned; RBF SVM baseline and tuned; a stacking or voting ensemble over the best diverse families; at least one calibrated variant of the best booster. If a package cannot be installed, record the exact import/install error and keep the variant flagged `skipped`. Do not fake a run.
3. Install missing packages only if it is safe and offline-friendly; prefer `python -m pip install` into the existing interpreter and record the exact command and versions. Do not upgrade scikit-learn, numpy, or pandas; the champion audit depends on current versions.
4. Run a smoke matrix first. Then run the real matrix with `--save-models` using 5 folds and seeds 42, 7, 2026 for the new variants. Keep `BANNED_COLUMNS` untouched.
5. Write `classification/experiments/results/models/README.md` explaining artifact naming, how to load a model, expected feature schema, and the exact command that produced it. Include a small load-and-predict example that runs.
6. Update `classification/experiments/results/last_run_metrics.md` through the existing harness if it does so automatically; do not hand-edit metrics.
7. Do not run `holdout_audit.py` and do not read `data/processed/holdout.csv`. The holdout stays locked.

## Constraints
- No commits, pushes, PRs, or branch changes.
- No code comments in Python or other code.
- Never copy `H2.csv` into the repo; development data comes only from `data/processed/train.csv`.
- Fixed seed 42 for the primary matrix; the extra seeds are for variance only.
- Do not change `BANNED_COLUMNS` or the leakage firewall.
- Do not edit other agents' files: no research docs, no `report.py`, no `compare.py`.
- No fabricated metrics or artifacts.

## Done when
At least 5 new variants have real trials in `trials.jsonl`, at least one fitted model artifact per new variant exists under `results/models/` with a manifest mapping, and `results/models/README.md` documents loading and prediction. Report exact variant names, trial counts, artifact paths/sizes, and any skipped variants with the exact missing-package reason. A non-zero exit is failure; if blocked, state the blocker and what you did complete.
