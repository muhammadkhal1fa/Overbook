# Agent prompt for Colab

Paste this into the agent inside your Colab session.

```text
You are running inside a Colab notebook for the Overbook repo (CSE382 Task B: City Hotel H2 booking-cancellation classification, target IsCanceled).

Environment
- Repo: https://github.com/muhammadkhal1fa/Overbook, branch Adham-Classification
- Data: /content/H2.csv (City Hotel H2, 79,330 rows x 31 columns)
- Notebook: colab/taskb_full_pipeline.ipynb

Goal: execute the notebook end to end and report verified results.

Steps
1. !pip -q install "lightgbm>=4" "optuna>=3"; verify sklearn >= 1.4 (TargetEncoder needs target_type).
2. Clone or pull the repo, then %cd /content/Overbook.
3. Make sure /content/H2.csv exists (Drive or upload).
4. !python classification/data.py prepare --input /content/H2.csv --outdir data/processed --target IsCanceled
5. !python -u classification/experiments/taskb_pipeline.py --stop-after sweep
   - This is long (hours). Do NOT interrupt. If the session disconnects, rerun the same command: the state file skips completed steps.
6. !python classification/report.py leaderboard --results classification/experiments/results/taskb
7. Report, from the files on disk: top rows of classification/experiments/results/taskb/leaderboard.csv, dimreduce/dimreduce_comparison.csv, sweep/threshold_sweep.md and sweep/calibration.json.

Rules
- Do NOT run the audit and do NOT read data/processed/holdout.csv: the holdout may be read only once and that decision belongs to the human.
- Do NOT delete classification/experiments/results/taskb: it is the resume state.
- If a step fails, quote the exact error, inspect trials.jsonl and the log, fix the cause, then rerun the same step (resumable).
- Report exact numbers read from disk files. Never estimate or invent metrics.
```
