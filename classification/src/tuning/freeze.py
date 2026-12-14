"""Freeze an Optuna study into a runnable, committed experiment config.

The search phase (``src.tuning.search``) writes ``best_params.json`` and
``trials.csv`` into a gitignored artifacts directory. This module turns the
winning parameter set into a normal config file that the existing experiment
runners can execute, and copies the audit trail next to the experiment so the
search is reproducible after the artifacts directory is cleaned.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import yaml

from src.data.split import REPO_ROOT

DEFAULT_TUNING_ROOT = REPO_ROOT / "classification" / "artifacts" / "tuning"


def load_best(tuning_root: Path, model: str) -> dict[str, Any]:
    path = Path(tuning_root) / model / "best_params.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No best_params.json for {model!r} at {path}. "
            "Run the search first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def build_tuned_config(
    baseline: dict[str, Any],
    best: dict[str, Any],
    *,
    experiment_id: str,
    slug: str,
    created_at: str,
    owner: str,
    status: str = "active",
) -> dict[str, Any]:
    """Return a copy of ``baseline`` with the tuned parameters applied."""
    config = yaml.safe_load(yaml.safe_dump(baseline))  # deep copy
    config["model"]["params"].update(best["best_params"])

    model = config["model"]["name"]
    config["experiment"].update(
        {
            "id": experiment_id,
            "slug": slug,
            "variant": "tuned",
            "created_at": created_at,
            "owner": owner,
            "status": status,
            "git_commit": "",
        }
    )
    config["paths"] = {
        "experiment_dir": f"classification/experiments/{slug}",
        "artifacts_dir": f"classification/artifacts/experiments/{slug}",
        "report": f"classification/reports/{slug}.md",
    }
    config["tuning"] = {
        "source": f"classification/artifacts/tuning/{model}/best_params.json",
        "selection_metric": best["selection_metric"],
        "best_value": float(best["best_value"]),
        "best_trial": int(best["best_trial"]),
        "trials": int(best["trials"]),
        "pruned": int(best.get("pruned", 0)),
        "search_time_seconds": float(best.get("search_time_seconds", 0.0)),
        "mean_fold_auc": float(best["mean_fold_auc"]),
        "std_fold_auc": float(best["std_fold_auc"]),
        "pooled_oof_auc": float(best["pooled_oof_auc"]),
        "fold_aucs": [float(v) for v in best["fold_aucs"]],
        "gpu": bool(best.get("gpu", False)),
    }
    return config


def copy_audit_trail(
    tuning_root: Path, model: str, experiment_dir: Path
) -> list[Path]:
    """Copy best_params.json and trials.csv into the experiment folder."""
    source = Path(tuning_root) / model
    experiment_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for name, target in (
        ("best_params.json", "tuning_best_params.json"),
        ("trials.csv", "tuning_trials.csv"),
    ):
        origin = source / name
        if not origin.exists():
            raise FileNotFoundError(f"Missing tuning artifact: {origin}")
        destination = experiment_dir / target
        shutil.copyfile(origin, destination)
        copied.append(destination)
    return copied


def freeze(
    *,
    model: str,
    baseline_config: Path,
    output_config: Path,
    experiment_id: str,
    slug: str,
    created_at: str,
    owner: str,
    tuning_root: Path = DEFAULT_TUNING_ROOT,
    status: str = "active",
) -> Path:
    baseline = yaml.safe_load(Path(baseline_config).read_text(encoding="utf-8"))
    best = load_best(tuning_root, model)
    config = build_tuned_config(
        baseline,
        best,
        experiment_id=experiment_id,
        slug=slug,
        created_at=created_at,
        owner=owner,
        status=status,
    )
    output_config = Path(output_config)
    output_config.parent.mkdir(parents=True, exist_ok=True)
    output_config.write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    copy_audit_trail(
        tuning_root,
        model,
        (REPO_ROOT / config["paths"]["experiment_dir"]).resolve(),
    )
    return output_config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write a tuned experiment config from an Optuna study."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--created-at", required=True)
    parser.add_argument("--owner", default="Ali-Abdelgawad")
    parser.add_argument("--status", default="active")
    parser.add_argument(
        "--tuning-root", default=str(DEFAULT_TUNING_ROOT)
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    path = freeze(
        model=args.model,
        baseline_config=Path(args.baseline),
        output_config=Path(args.output),
        experiment_id=args.experiment_id,
        slug=args.slug,
        created_at=args.created_at,
        owner=args.owner,
        tuning_root=Path(args.tuning_root),
        status=args.status,
    )
    print(path)


if __name__ == "__main__":
    main()
