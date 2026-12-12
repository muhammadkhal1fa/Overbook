# Overbook research brief — kilocode

## Target
Worktree: `F:/Notes/Projects/GENERAL/Overbook` (branch `phase1-classification`). You are one of three concurrent kilocode workers. You own only `classification/research/`. Do not edit `models.py`, `run_matrix.py`, `report.py`, `compare.py`, or any results file.

## Task
Research proven, current ways to improve tabular binary classification for this exact problem: City Hotel (H2) booking cancellation, target `IsCanceled`, 42,064 development rows, 10,516 locked holdout rows, ~30% positive rate, CPU-only Windows box with scikit-learn 1.7.2. Produce an actionable research report, not generic advice.

## Read first
1. `README.md`
2. `classification/experiments/README.md`
3. `docs/superpowers/plans/2026-11-29-classification-phase2.md`
4. `classification/experiments/models.py`
5. `classification/experiments/results/leaderboard.md`
6. `classification/experiments/results/holdout_report.md`
7. `classification/experiments/results/final_audit/final_audit.json`

## Work
1. Search the web for 2024-2026 proven methods for tabular binary classification. Cover at minimum: gradient boosting (XGBoost, LightGBM, CatBoost), RBF SVM, regularized linear models, MLP, probability calibration, class imbalance, target/categorical encoding, feature interactions, stacking and blending, repeated/nested cross-validation, Optuna-style hyperparameter search, and leakage prevention.
2. Prefer primary sources: official docs, papers, and maintained repositories. Every claim needs a URL and the date accessed. Mark anything you could not verify as UNVERIFIED. Never invent citations, numbers, or benchmarks.
3. Map each recommendation to this repo: exact file/function to change, exact config to try, CPU cost, risk, and expected effect. The existing champion is `histgb_plain` with dev mean fold ROC-AUC 0.8875 and holdout 0.8854; do not claim a method will beat that without evidence.
4. Write `classification/research/improvement-research-2026-12-02.md` containing: a ranked recommendation table (rank, method, evidence, repo change, cost, expected impact, confidence); an evidence table with source URL, title, date accessed, and what it supports; a 3-round experiment plan (round 1 cheap/high-confidence, round 2 medium, round 3 expensive); explicit non-recommendations and why.
5. If you inspect package availability, use `python -c "import xgboost"` style checks and record exact results. Do not install packages.

## Constraints
- No commits, pushes, PRs, or branch changes.
- No code edits outside `classification/research/`.
- No fabricated metrics, sources, or file paths.
- Never read `data/processed/holdout.csv`; it is locked for the final audit only.
- Never copy `H2.csv` into the repo.
- No code comments in any code you write (you should not write code).
- Do not touch other agents' files or results.

## Done when
`classification/research/improvement-research-2026-12-02.md` exists with at least 10 cited sources, at least 8 concrete repo-mapped recommendations, and a prioritized 3-round plan. Report the file path, byte size, and a short summary. A non-zero exit is failure; if blocked, write the blocker precisely into the report and say so.
