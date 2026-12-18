"""Unified CLI entrypoint for the Task B (City Hotel H2) cancellation pipeline.

Run from the repository root:
    python classification/main.py --help
    python classification/main.py <command> [args...]

Pipeline stages:
  1. Data preparation    prepare    Clean H2.csv, block leakage, write locked train/holdout splits.
  2. Experiments         tune       Run Optuna hyperparameter search per model family.
                         matrix     Run paired multi-seed StratifiedGroupKFold CV matrix.
                         dimreduce  Compare raw features vs PCA and LDA representations.
                         sweep      Evaluate OOF calibration and find F1-optimal threshold.
                         audit      Run the single-use locked holdout evaluation.
  3. Serving & export    train      Fit a model variant on train.csv and save artifact + manifest.
                         predict    Score pre-booking JSON/CSV rows with a saved artifact.
                         export     Package frozen artifacts into application/models/classification/.
  4. Reporting           report     Generate the markdown summary report from disk outputs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HELP_EPILOG = """pipeline stages and subcommands:
  data preparation:
    prepare     Clean H2.csv, enforce Book Now leakage firewall, and split train/holdout

  experiments & evaluation:
    tune        Optuna hyperparameter search per model family (logreg, rf, lgbm, xgboost)
    matrix      Paired seed x fold cross-validation matrix on development data
    dimreduce   Compare raw features, PCA, and LDA on baseline models
    sweep       OOF calibration check and F1-optimal threshold sweep
    audit       Single final locked holdout audit (requires --confirm-final)

  serving & app export:
    train       Train a variant on development data and save .joblib + manifest
    predict     Score bookings (JSON or CSV) using a saved .joblib artifact
    export      Verify SHA-256 and export frozen models to application/models/classification/

  reporting:
    report      Write pipeline report markdown from saved results and artifacts

Run `python classification/main.py <command> --help` for command-specific options.
"""

RUN_COMMANDS = ("tune", "matrix", "dimreduce", "sweep", "audit")
SERVE_COMMANDS = ("train", "predict")
ALL_COMMANDS = ("prepare", *RUN_COMMANDS, *SERVE_COMMANDS, "export", "report")


def _build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="python classification/main.py",
        description="Task B (City Hotel H2) cancellation classification pipeline CLI.",
        epilog=HELP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,
    )


def _run_export(rest: list[str]) -> int:
    from classification.src import step7_export as export_module

    saved_argv = sys.argv
    sys.argv = ["classification/main.py export", *rest]
    try:
        result = export_module.main()
    finally:
        sys.argv = saved_argv
    return int(result or 0)


def main(argv: list[str] | None = None) -> int:
    """Parse the top-level subcommand and delegate to the owning module."""
    args = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()

    if not args or args[0] in ("-h", "--help"):
        parser.print_help()
        return 0

    command, rest = args[0], args[1:]
    if command == "prepare":
        from classification.src.step2_data import main as data_main

        return int(data_main(["prepare", *rest]) or 0)
    if command in RUN_COMMANDS:
        from classification.src.step5_experiments import main as run_main

        return int(run_main([command, *rest]) or 0)
    if command in SERVE_COMMANDS:
        from classification.src.step6_serve import main as serve_main

        return int(serve_main([command, *rest]) or 0)
    if command == "export":
        return _run_export(rest)
    if command == "report":
        from classification.src.step8_report import main as report_main

        report_argv = rest if (rest and rest[0] == "write-report") else ["write-report", *rest]
        return int(report_main(report_argv) or 0)

    parser.error(f"unknown command '{command}' (choose from: {', '.join(ALL_COMMANDS)})")
    return 2


if __name__ == "__main__":
    sys.exit(main())
