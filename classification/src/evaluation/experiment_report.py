"""Generate a per-experiment report from the committed experiment record.

The report reads ``metrics.json`` and ``config.yaml`` inside the experiment
folder, so every number in the markdown is copied from what the runner wrote.
This keeps baselines and tuned runs describing themselves rather than being
hand-edited after a re-run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from src.data.split import REPO_ROOT

CLASSIFICATION = REPO_ROOT / "classification"
EXPERIMENTS = CLASSIFICATION / "experiments"
REPORTS = CLASSIFICATION / "reports"

MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "ensemble": "Ensemble",
}

VARIANT_NAMES = {
    "baseline": "Baseline",
    "oof_stack": "OOF Stack",
    "tuned": "Tuned",
    "dense": "Dense One-Hot",
}

METRIC_ROWS = (
    ("roc_auc", "ROC-AUC"),
    ("pr_auc", "PR-AUC"),
    ("accuracy", "Accuracy"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1", "F1"),
)


def load_record(slug: str) -> tuple[dict[str, Any], dict[str, Any]]:
    folder = EXPERIMENTS / slug
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    return metrics, config


def _title(config: dict[str, Any]) -> str:
    experiment = config["experiment"]
    model = MODEL_NAMES.get(experiment["model"], experiment["model"])
    raw_variant = str(experiment["variant"])
    variant = VARIANT_NAMES.get(raw_variant, raw_variant.replace("_", " ").title())
    return f"{experiment['id']} - {model} {variant}"


def _cell(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def _summary(
    slug: str, metrics: dict[str, Any], config: dict[str, Any]
) -> list[str]:
    experiment = config["experiment"]
    model = MODEL_NAMES.get(experiment["model"], experiment["model"])
    lines = [
        f"{model} reaches a cross-validation ROC-AUC of "
        f"{_cell(metrics['cv_roc_auc_mean'])} "
        f"(±{_cell(metrics['cv_roc_auc_std'])}) and a held-out test ROC-AUC "
        f"of {_cell(metrics['roc_auc'])} on the leak-free 26-feature set.",
        "",
        f"The F1-optimal out-of-fold threshold is "
        f"`{metrics['threshold']:.6f}`. At that threshold test F1 is "
        f"{_cell(metrics['f1'])}; at a fixed 0.5 threshold it is "
        f"{_cell(metrics['test_fixed_0_5']['f1'])}.",
    ]
    if "selected_candidate" in metrics:
        models = ", ".join(metrics.get("selected_models", []))
        lines.extend(
            [
                "",
                f"Selected ensemble: `{metrics['selected_candidate']}` "
                f"({metrics.get('candidate_type', 'unknown')}) over "
                f"{metrics.get('candidate_count', '?')} candidates, "
                f"combining {models}.",
            ]
        )
    return lines


def _configuration(metrics: dict[str, Any], config: dict[str, Any]) -> list[str]:
    experiment = config["experiment"]
    lines = [f"- Experiment: `{experiment['id']}` (`{experiment['slug']}`)"]
    model_section = config.get("model") or {}
    params = model_section.get("params") or {}
    if params:
        lines.append(f"- Model: `{model_section.get('name', 'unknown')}`")
        for key, value in params.items():
            lines.append(f"- `{key}`: `{value}`")
    if experiment["model"] == "ensemble":
        lines.append("- Base models: see `config.yaml` `base_models` and `candidates`")
    encoding = (config.get("preprocessing") or {}).get("encoding")
    if encoding:
        how = (
            "fitted per fold"
            if encoding == "one_hot"
            else "native categorical handling"
        )
        lines.append(f"- Encoding: `{encoding}` ({how})")
    lines.extend(
        [
            f"- CV: {metrics['cv_folds']}-fold group-aware from `cv_fold`",
            "- Threshold: F1-optimal on pooled OOF predictions",
            "- Test set: evaluated once",
        ]
    )
    return lines


def _results(metrics: dict[str, Any]) -> list[str]:
    lines = ["### Cross-validation", "", "| Metric | Mean | Std |", "|---|---:|---:|"]
    for key, label in METRIC_ROWS:
        lines.append(
            f"| {label} | {_cell(metrics[f'cv_{key}_mean'])} | "
            f"{_cell(metrics[f'cv_{key}_std'])} |"
        )
    lines.extend(
        [
            "",
            "### Out-of-fold",
            "",
            f"Selected threshold: `{metrics['threshold']:.6f}`",
            "",
            "| Metric | Value |",
            "|---|---:|",
        ]
    )
    for key, label in METRIC_ROWS:
        lines.append(f"| {label} | {_cell(metrics['oof'][key])} |")
    lines.extend(
        [
            "",
            "### Test",
            "",
            "| Metric | F1-optimal threshold | Fixed 0.5 |",
            "|---|---:|---:|",
        ]
    )
    for key, label in METRIC_ROWS:
        lines.append(
            f"| {label} | {_cell(metrics[key])} | "
            f"{_cell(metrics['test_fixed_0_5'][key])} |"
        )
    matrix = metrics["confusion_matrix"]
    lines.extend(
        [
            "",
            "Confusion matrix at the selected threshold:",
            "",
            "```text",
            f"[[{matrix[0][0]:5d}, {matrix[0][1]:5d}],",
            f" [{matrix[1][0]:5d}, {matrix[1][1]:5d}]]",
            "```",
        ]
    )
    return lines


def _comparison(
    reference: list[tuple[str, dict[str, Any]]],
) -> list[str]:
    lines = [
        "## Comparison",
        "",
        "| Experiment | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | CV time |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for slug, metrics in reference:
        runtime = metrics.get("cv_time_seconds")
        runtime_text = f"{runtime:.0f}s" if runtime is not None else "—"
        lines.append(
            f"| `{slug}` | {_cell(metrics['cv_roc_auc_mean'])} | "
            f"{_cell(metrics['roc_auc'])} | {_cell(metrics['pr_auc'])} | "
            f"{_cell(metrics['f1'])} | {runtime_text} |"
        )
    return lines


def build_report(
    slug: str,
    *,
    reference: list[tuple[str, dict[str, Any]]] | None = None,
) -> str:
    metrics, config = load_record(slug)
    experiment = config["experiment"]
    lines: list[str] = []
    A = lines.append
    A(f"# {_title(config)}")
    A("")
    A("## Summary")
    A("")
    lines.extend(_summary(slug, metrics, config))
    A("")
    A("## Configuration")
    A("")
    lines.extend(_configuration(metrics, config))
    A("")
    A("## Results")
    A("")
    lines.extend(_results(metrics))
    A("")
    if reference:
        lines.extend(_comparison(reference))
        A("")
    A("## Details")
    A("")
    A(f"- Experiment record: `classification/experiments/{slug}/`")
    A(f"- Config: `classification/configs/classification/"
      f"{slug.removeprefix(experiment['id'] + '_')}.yaml`")
    A(f"- Artifacts: `classification/artifacts/experiments/{slug}/`")
    A(f"- Date: {experiment['created_at']}")
    A("")
    A(f"Status: `{experiment['status']}`.")
    A("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate per-experiment reports from committed metrics."
    )
    parser.add_argument(
        "--experiment", action="append", required=True, dest="experiments"
    )
    parser.add_argument(
        "--comparison",
        action="append",
        default=None,
        dest="comparison",
        help="Experiments to include in the comparison table.",
    )
    parser.add_argument("--output-dir", default=str(REPORTS))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    reference_slugs = args.comparison or args.experiments
    reference = [ (slug, load_record(slug)[0]) for slug in reference_slugs ]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for slug in args.experiments:
        text = build_report(slug, reference=reference)
        output = output_dir / f"{slug}.md"
        output.write_text(text, encoding="utf-8")
        print(f"wrote {output}")


if __name__ == "__main__":
    main()
