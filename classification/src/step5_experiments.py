"""Experiment runner: cross-validation matrix, Optuna tuning, threshold sweep, holdout audit.

Everything here uses the development data (``data/processed/train.csv``) except
the ``audit`` subcommand, which reads the locked holdout exactly once.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from classification.src.step4_models import FAMILIES
from classification.src.step5 import (
    DEFAULT_DATA, DEFAULT_DIMREDUCE_OUT, DEFAULT_HOLDOUT, DEFAULT_LOCK, DEFAULT_OUT,
    DEFAULT_SWEEP_OUT, DEFAULT_TUNE_OUT, DIMREDUCE_MODELS, RESULTS, ROOT, TUNE_BASE_VARIANTS,
    TUNE_TRIALS, append_jsonl, block_bootstrap_ci, cmd_audit, cmd_dimreduce, cmd_matrix,
    cmd_sweep, cmd_tune, compute_all_views, expected_calibration_error, find_f1_threshold,
    fine_block_sizes, load_dev, load_predictions, metric_view, read_existing_trial_ids,
    run_fold, save_curves, suggest_params, trial_id, write_metrics_table,
)

__all__ = [
    "ROOT", "RESULTS", "DEFAULT_DATA", "DEFAULT_OUT", "DEFAULT_TUNE_OUT", "DEFAULT_SWEEP_OUT",
    "DEFAULT_DIMREDUCE_OUT", "DEFAULT_HOLDOUT", "DEFAULT_LOCK", "load_dev", "metric_view",
    "fine_block_sizes", "compute_all_views", "find_f1_threshold", "block_bootstrap_ci",
    "expected_calibration_error", "TUNE_TRIALS", "TUNE_BASE_VARIANTS", "suggest_params", "cmd_tune",
    "append_jsonl", "trial_id", "run_fold", "read_existing_trial_ids", "write_metrics_table",
    "cmd_matrix", "DIMREDUCE_MODELS", "cmd_dimreduce", "load_predictions", "cmd_sweep",
    "save_curves", "cmd_audit", "main",
]


def _add_cv_args(parser: argparse.ArgumentParser, default_out: Path) -> None:
    """Register common ``--data``, ``--out``, ``--folds``, and ``--seed`` CLI arguments."""
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--out", default=str(default_out))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)


def main(argv=None) -> int:
    """Parse CLI arguments for ``run.py`` and dispatch to the requested experiment subcommand.

    Optionally accepts ``argv`` (defaults to ``sys.argv``). Supports ``matrix``,
    ``tune``, ``dimreduce``, ``sweep``, and ``audit``. Returns the integer exit code
    from the chosen subcommand handler.
    """
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Cross-validation matrix, Optuna tuning, PCA/LDA comparison, threshold sweep, holdout audit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("matrix", help="Run the model x seed x fold matrix on development data.")
    _add_cv_args(p, DEFAULT_OUT)
    p.add_argument("--seeds", default=None)
    p.add_argument("--family", action="append", choices=list(FAMILIES) + ["all"], default=[])
    p.add_argument("--variant", action="append", default=[])
    p.set_defaults(func=cmd_matrix)

    p = sub.add_parser("tune", help="Optuna search per model family (TPE sampler + median pruner + SQLite).")
    _add_cv_args(p, DEFAULT_TUNE_OUT)
    p.add_argument("--family", action="append", choices=list(TUNE_BASE_VARIANTS), default=[])
    p.add_argument("--trials", type=int, default=None, help="Override the per-family trial budget.")
    p.add_argument("--fresh", action="store_true", help="Delete existing SQLite study before searching.")
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("dimreduce", help="Compare raw features, PCA and LDA on baseline models.")
    _add_cv_args(p, DEFAULT_DIMREDUCE_OUT)
    p.add_argument("--models", action="append", default=[])
    p.set_defaults(func=cmd_dimreduce)

    p = sub.add_parser("sweep", help="Calibration and threshold sweep over out-of-fold predictions.")
    p.add_argument("--results", default=str(DEFAULT_OUT))
    p.add_argument("--out", default=str(DEFAULT_SWEEP_OUT))
    p.add_argument("--variant", action="append", default=[])
    p.add_argument("--champion", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bookings", type=int, default=10000)
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("audit", help="Single final holdout audit. Requires --confirm-final.")
    p.add_argument("--confirm-final", action="store_true")
    p.add_argument("--force-overwrite", action="store_true")
    p.add_argument("--results", default=str(DEFAULT_OUT))
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--holdout", default=str(DEFAULT_HOLDOUT))
    p.add_argument("--lock", default=str(DEFAULT_LOCK))
    p.add_argument("--variant", default=None)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-repeats", type=int, default=5)
    p.set_defaults(func=cmd_audit)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
