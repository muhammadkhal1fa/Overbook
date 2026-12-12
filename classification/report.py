"""Reporting: leaderboard, compare-all harness and the PCA/LDA study.

One CLI for every results view:
    python classification/report.py leaderboard --results classification/experiments/results
    python classification/report.py compare --metric roc_auc
    python classification/report.py dimreduce --data data/processed/train.csv

Dev and holdout scores are always reported separately, never mixed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.data import sha256_file
from classification.models import BANNED_COLUMNS, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET

RESULTS = ROOT / "classification" / "experiments" / "results"
DEFAULT_DIMREDUCE_OUT = ROOT / "results" / "dimreduce"

# ---------------------------------------------------------------------------
# Leaderboard
# ---------------------------------------------------------------------------

METRICS = ("roc_auc", "pr_auc", "f1", "brier", "log_loss", "accuracy", "precision", "recall")
COLUMNS = (
    "rank",
    "variant",
    "family",
    "preprocessing",
    "status",
    "folds_ok",
    "folds_failed",
    "folds_skipped",
    "roc_auc_mean",
    "roc_auc_std",
    "pr_auc_mean",
    "f1_mean",
    "brier_mean",
    "log_loss_mean",
    "wall_s_mean",
    "seed",
)


def load_trials_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            records.append({"variant": "UNPARSEABLE", "status": "failed", "error": line[:200]})
    return records


def fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "-"
        return f"{value:.4f}"
    return str(value)


def aggregate_leaderboard(records: list[dict[str, Any]], manifest: dict[str, Any]) -> list[dict[str, Any]]:
    expected = int(manifest.get("folds", 3))
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_variant.setdefault(str(record.get("variant", "UNKNOWN")), []).append(record)
    for name in manifest.get("variants", []):
        by_variant.setdefault(name, [])

    rows = []
    for name, entries in by_variant.items():
        ok = [entry for entry in entries if entry.get("status") == "ok"]
        failed = [entry for entry in entries if entry.get("status") == "failed"]
        skipped = [entry for entry in entries if entry.get("status") == "skipped"]
        if not entries:
            status = "MISSING"
        elif skipped and not ok and not failed:
            status = "SKIPPED"
        elif ok and not failed and len(ok) >= expected:
            status = "OK"
        else:
            status = "INCOMPLETE"
        sample = entries[0]
        row: dict[str, Any] = {
            "variant": name,
            "family": sample.get("family", "-"),
            "preprocessing": sample.get("preprocessing", "-"),
            "status": status,
            "folds_ok": len(ok),
            "folds_failed": len(failed),
            "folds_skipped": len(skipped),
            "seed": sample.get("seed", manifest.get("seed", "-")),
        }
        for metric in METRICS:
            values = [
                float(entry["metrics"][metric])
                for entry in ok
                if isinstance(entry.get("metrics"), dict) and metric in entry["metrics"]
            ]
            row[f"{metric}_mean"] = statistics.fmean(values) if values else None
            row[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        walls = [float(entry["wall_s"]) for entry in entries if entry.get("wall_s") is not None]
        row["wall_s_mean"] = statistics.fmean(walls) if walls else None
        rows.append(row)

    def key(row: dict[str, Any]) -> tuple[int, float]:
        if row["status"] == "OK":
            return (0, -(row["roc_auc_mean"] or 0.0))
        if row["status"] == "INCOMPLETE":
            return (1, -(row["roc_auc_mean"] or 0.0))
        return (2, 0.0)

    rows.sort(key=key)
    for index, row in enumerate(rows, start=1):
        row["rank"] = index
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], columns: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: fmt(row.get(column)) for column in columns})


def write_leaderboard_markdown(path: Path, rows: list[dict[str, Any]], records: list[dict[str, Any]], manifest: dict[str, Any]) -> None:
    lines = [
        "# Experiment leaderboard",
        "",
        f"Source: `trials.jsonl` ({(manifest.get('rows', '?'))} development rows, "
        f"{manifest.get('folds', '?')} stratified folds, seed {manifest.get('seed', '?')}, "
        f"smoke={manifest.get('smoke', False)}).",
        "",
        "Ranked by mean fold ROC-AUC. Complete variants are ranked first; "
        "INCOMPLETE / SKIPPED / MISSING variants are flagged, not hidden.",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "| " + " | ".join("---" for _ in COLUMNS) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(column)) for column in COLUMNS) + " |")

    lines.extend(["", "## Flagged trials", ""])
    flagged = [record for record in records if record.get("status") != "ok"]
    missing_rows = [row for row in rows if row["status"] == "MISSING"]
    for row in missing_rows:
        lines.append(f"- MISSING variant `{row['variant']}`: no trial records at all.")
    if not flagged and not missing_rows:
        lines.append("- None. Every recorded trial succeeded.")
    for record in flagged:
        lines.append(
            f"- {record.get('status', 'UNKNOWN').upper()} `{record.get('trial_id', '?')}`: "
            f"{str(record.get('error', 'no error recorded'))[:300]}"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def cmd_leaderboard(args) -> int:
    out = Path(args.results)
    jsonl_path = out / "trials.jsonl"
    manifest_path = out / "matrix_manifest.json"
    records = load_trials_jsonl(jsonl_path)
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not records and not manifest:
        print(f"BLOCKED: no results found in {out}; run run.py matrix first")
        return 1

    rows = aggregate_leaderboard(records, manifest)
    write_csv(out / "leaderboard.csv", rows, COLUMNS)
    write_leaderboard_markdown(out / "leaderboard.md", rows, records, manifest)
    failure_columns = ("trial_id", "variant", "family", "fold", "status", "error", "wall_s")
    flagged = [record for record in records if record.get("status") != "ok"]
    write_csv(out / "failures.csv", flagged, failure_columns)

    print(f"ranked {len(rows)} variants from {len(records)} trial records")
    for row in rows[: args.top]:
        print(
            f"{row['rank']:>2} {row['variant']:30} {row['status']:11} "
            f"roc_auc={fmt(row['roc_auc_mean'])} pr_auc={fmt(row['pr_auc_mean'])} "
            f"f1={fmt(row['f1_mean'])} brier={fmt(row['brier_mean'])} log_loss={fmt(row['log_loss_mean'])}"
        )
    print(f"markdown -> {out / 'leaderboard.md'}")
    print(f"csv      -> {out / 'leaderboard.csv'}")
    print(f"flagged  -> {out / 'failures.csv'} ({len(flagged)} trials)")
    return 0


# ---------------------------------------------------------------------------
# Compare-all harness
# ---------------------------------------------------------------------------

PRIMARY = RESULTS
OUT_DIR = PRIMARY / "compare"

METRIC_CHOICES = ("roc_auc", "pr_auc", "f1", "brier", "log_loss")
HIGHER_IS_BETTER = {"roc_auc": True, "pr_auc": True, "f1": True, "brier": False, "log_loss": False}
ALL_METRICS = ("roc_auc", "pr_auc", "f1", "brier", "log_loss")
STATUS_RANK = {"OK": 0, "INCOMPLETE": 1, "FAILED": 2, "SKIPPED": 3, "MISSING": 4}
COMPARE_COLUMNS = (
    "rank",
    "variant",
    "family",
    "preprocessing",
    "split",
    "status",
    "folds_ok",
    "folds_failed",
    "folds_skipped",
    "roc_auc_mean",
    "roc_auc_std",
    "pr_auc_mean",
    "f1_mean",
    "brier_mean",
    "log_loss_mean",
    "wall_s_mean",
    "seed",
    "models_present",
    "models_total",
)


def resolve_default_dirs() -> list[Path]:
    candidates: list[Path] = [PRIMARY]
    for candidate in (ROOT / "results" / "broad", ROOT / "results" / "verify"):
        if candidate.exists():
            candidates.append(candidate)
    if PRIMARY.exists():
        for child in sorted(PRIMARY.iterdir()):
            if child.is_dir() and (child / "trials.jsonl").exists() and child not in candidates:
                candidates.append(child)
    seen: set[Path] = set()
    resolved: list[Path] = []
    for candidate in candidates:
        key = candidate.resolve()
        if key not in seen:
            seen.add(key)
            resolved.append(candidate)
    return resolved


def load_jsonl_tolerant(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    if not path.exists():
        return [], None
    last_error: str | None = None
    for attempt in range(2):
        try:
            text = path.read_text(encoding="utf-8")
            records: list[dict[str, Any]] = []
            for line in text.splitlines():
                if not line.strip():
                    continue
                records.append(json.loads(line))
            return records, None
        except json.JSONDecodeError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt == 0:
                time.sleep(0.2)
    return [], last_error


def normalize(record: dict[str, Any]) -> dict[str, Any]:
    variant = record.get("variant")
    trial_id = record.get("trial_id")
    if not variant and trial_id:
        variant = str(trial_id).split("__")[0]
    if not trial_id and variant is not None:
        trial_id = f"{variant}__seed{record.get('seed', '?')}__fold{record.get('fold', '?')}"
    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        metrics = {}
    status = str(record.get("status", "failed")).lower()
    wall = record.get("wall_s")
    return {
        "trial_id": str(trial_id) if trial_id is not None else "UNKNOWN",
        "variant": str(variant) if variant is not None else "UNKNOWN",
        "family": str(record.get("family", "-")),
        "preprocessing": str(record.get("preprocessing", "-")),
        "seed": record.get("seed"),
        "fold": record.get("fold"),
        "status": status,
        "metrics": metrics,
        "wall_s": float(wall) if isinstance(wall, (int, float)) else None,
        "error": record.get("error"),
    }


def variant_status(entries: list[dict[str, Any]]) -> str:
    if not entries:
        return "MISSING"
    ok = [entry for entry in entries if entry["status"] == "ok"]
    failed = [entry for entry in entries if entry["status"] == "failed"]
    skipped = [entry for entry in entries if entry["status"] == "skipped"]
    if ok and not failed and not skipped:
        return "OK"
    if ok:
        return "INCOMPLETE"
    if failed:
        return "FAILED"
    return "SKIPPED"


def mean_std(values: list[float]) -> tuple[float | None, float]:
    if not values:
        return None, 0.0
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def model_artifact(source: Path, trial_id: str) -> tuple[bool, int | None]:
    for base in (source, PRIMARY):
        candidate = base / "models" / f"{trial_id}.joblib"
        if candidate.exists():
            return True, candidate.stat().st_size
    return False, None


def aggregate_compare(records: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_variant.setdefault(record["variant"], []).append(record)

    rows: list[dict[str, Any]] = []
    for name, entries in by_variant.items():
        ok = [entry for entry in entries if entry["status"] == "ok"]
        failed = [entry for entry in entries if entry["status"] == "failed"]
        skipped = [entry for entry in entries if entry["status"] == "skipped"]
        sample = entries[0]
        row: dict[str, Any] = {
            "variant": name,
            "family": sample["family"],
            "preprocessing": sample["preprocessing"],
            "split": "dev",
            "status": variant_status(entries),
            "folds_ok": len(ok),
            "folds_failed": len(failed),
            "folds_skipped": len(skipped),
            "seed": sample["seed"] if sample["seed"] is not None else "-",
        }
        for name_metric in ALL_METRICS:
            values = [
                float(entry["metrics"][name_metric])
                for entry in ok
                if name_metric in entry["metrics"] and entry["metrics"][name_metric] is not None
            ]
            mean, std = mean_std(values)
            row[f"{name_metric}_mean"] = mean
            row[f"{name_metric}_std"] = std
        walls = [entry["wall_s"] for entry in entries if entry["wall_s"] is not None]
        row["wall_s_mean"] = statistics.fmean(walls) if walls else None
        present = 0
        for entry in entries:
            exists, _ = model_artifact(entry["source"], entry["trial_id"])
            if exists:
                present += 1
        row["models_present"] = present
        row["models_total"] = len(entries)
        row["_trials"] = entries
        rows.append(row)
    return rows


def sort_rows(rows: list[dict[str, Any]], metric: str) -> None:
    higher = HIGHER_IS_BETTER[metric]

    def key(row: dict[str, Any]) -> tuple[Any, ...]:
        mean = row[f"{metric}_mean"]
        std = row[f"{metric}_std"]
        wall = row["wall_s_mean"] if row["wall_s_mean"] is not None else math.inf
        if mean is None:
            metric_key = math.inf
        else:
            metric_key = -mean if higher else mean
        return (STATUS_RANK.get(row["status"], 9), metric_key, std, wall, row["variant"])

    rows.sort(key=key)
    for index, row in enumerate(rows, start=1):
        row["rank"] = index if row["status"] == "OK" else None


def holdout_rows(audit: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not audit:
        return []
    metrics = audit.get("metrics")
    if not isinstance(metrics, dict):
        return []
    row: dict[str, Any] = {
        "rank": None,
        "variant": str(audit.get("variant", "UNKNOWN")),
        "family": "holdout",
        "preprocessing": "-",
        "split": "holdout",
        "status": "OK",
        "folds_ok": 1,
        "folds_failed": 0,
        "folds_skipped": 0,
        "wall_s_mean": None,
        "seed": audit.get("seed", "-"),
        "models_present": 0,
        "models_total": 0,
    }
    for name_metric in ALL_METRICS:
        value = metrics.get(name_metric)
        row[f"{name_metric}_mean"] = float(value) if isinstance(value, (int, float)) else None
        row[f"{name_metric}_std"] = 0.0
    return [row]


def load_holdout(dirs: list[Path]) -> dict[str, Any] | None:
    for directory in dirs:
        candidate = directory / "final_audit" / "final_audit.json"
        if candidate.exists():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None
    return None


def write_compare_markdown(
    path: Path,
    rows: list[dict[str, Any]],
    holdout: list[dict[str, Any]],
    metric: str,
    top: int,
    include_skipped: bool,
) -> None:
    higher = HIGHER_IS_BETTER[metric]
    direction = "higher is better" if higher else "lower is better"
    lines = [
        "# Compare-all leaderboard",
        "",
        f"Ranking metric: `{metric}` ({direction}); ties broken by lower standard deviation, then wall time.",
        "Dev and holdout scores are reported separately and never combined into one score.",
        "",
        "## Dev leaderboard",
        "",
        "| " + " | ".join(COMPARE_COLUMNS) + " |",
        "| " + " | ".join("---" for _ in COMPARE_COLUMNS) + " |",
    ]
    ranked = [row for row in rows if row["status"] == "OK"]
    if include_skipped:
        table_rows = rows[: top] if top and top > 0 else rows
    else:
        table_rows = ranked[: top] if top and top > 0 else ranked
    for row in table_rows:
        lines.append("| " + " | ".join(fmt(row.get(column)) for column in COMPARE_COLUMNS) + " |")

    flagged = [row for row in rows if row["status"] != "OK"]
    lines.extend(["", "## Flagged variants", ""])
    if not flagged:
        lines.append("- None. Every variant is complete.")
    for row in flagged:
        trials = row.get("_trials", [])
        reasons = []
        for entry in trials:
            if entry["status"] != "ok":
                reasons.append(f"{entry['trial_id']}={entry['status']}" + (f" ({entry['error']})" if entry.get("error") else ""))
        detail = "; ".join(reasons) if reasons else "no successful folds"
        lines.append(
            f"- {row['status']} `{row['variant']}`: folds_ok={row['folds_ok']} "
            f"folds_failed={row['folds_failed']} folds_skipped={row['folds_skipped']}: {detail[:400]}"
        )

    lines.extend(["", "## Holdout audit", ""])
    if not holdout:
        lines.append("- No final_audit/final_audit.json found; holdout not scored.")
    for row in holdout:
        lines.append(
            f"- Holdout `{row['variant']}`: roc_auc={fmt(row['roc_auc_mean'])} "
            f"pr_auc={fmt(row['pr_auc_mean'])} f1={fmt(row['f1_mean'])} "
            f"brier={fmt(row['brier_mean'])} log_loss={fmt(row['log_loss_mean'])}"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_compare_readme(path: Path, metric: str, dirs: list[Path]) -> None:
    resolved = "\n".join(f"- `{directory}`" for directory in dirs)
    column_docs = "\n".join(
        f"- `{column}`: {description}"
        for column, description in (
            ("rank", "1-based rank among complete (OK) dev variants by the chosen metric; blank for flagged and holdout rows."),
            ("variant", "Model variant name from the trial registry."),
            ("family", "Model family (linear, bagging, boosting, calibration, deep)."),
            ("preprocessing", "Preprocessing branch used for the variant."),
            ("split", "`dev` for development-fold aggregates, `holdout` for the single final holdout audit."),
            ("status", "OK, INCOMPLETE, FAILED, SKIPPED, or MISSING. Flagged statuses are never dropped."),
            ("folds_ok", "Number of successful development folds."),
            ("folds_failed", "Number of failed development folds."),
            ("folds_skipped", "Number of skipped development folds (missing dependency)."),
            ("roc_auc_mean", "Mean fold ROC-AUC (dev) or holdout ROC-AUC."),
            ("roc_auc_std", "Standard deviation of fold ROC-AUC."),
            ("pr_auc_mean", "Mean fold PR-AUC (average precision)."),
            ("f1_mean", "Mean fold F1 at threshold 0.5."),
            ("brier_mean", "Mean fold Brier score (lower is better)."),
            ("log_loss_mean", "Mean fold log loss (lower is better)."),
            ("wall_s_mean", "Mean per-trial wall time in seconds."),
            ("seed", "Split/estimator seed for the variant."),
            ("models_present", "Trials for the variant with a saved results/models/<trial_id>.joblib artifact."),
            ("models_total", "Total trials aggregated for the variant."),
        )
    )
    text = f"""# Compare-all harness

Single comparison surface across every results directory. Ranking metric: `{metric}`.
Dev and holdout scores are kept in separate rows and never averaged together.

## Exact commands

```sh
python classification/report.py compare
python classification/report.py compare --metric pr_auc --top 10
python classification/report.py compare --results-dir classification/experiments/results --results-dir classification/experiments/results/broad --json
python classification/report.py compare --include-skipped
python -m pytest classification/tests -q
```

## Default results directories

{resolved}

Any directory containing a `trials.jsonl` is loaded. Duplicate trial ids are deduped with the
earliest directory winning. A `trials.jsonl` that is mid-write is retried once, then reported as
unreadable instead of aborting the comparison.

## Outputs

- `leaderboard.csv` - every dev variant plus a separate holdout row.
- `leaderboard.md` - ranked dev table, flagged variants, and holdout audit.
- `summary.json` - machine-readable counts, per-variant detail, per-trial model artifacts, top 3.
- `plots/roc_auc_ranking.png` - ROC-AUC ranking bar chart.
- `plots/metric_heatmap.png` - metric heatmap by variant.
- `plots/walltime_vs_score.png` - wall time versus score scatter.
- `README.md` - this file.

## Column definitions

{column_docs}
"""
    path.write_text(text, encoding="utf-8")


def plot_ranking(path: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    complete = [row for row in rows if row["status"] == "OK" and row["roc_auc_mean"] is not None]
    complete.sort(key=lambda row: row["roc_auc_mean"])
    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(complete) + 1)))
    if complete:
        names = [row["variant"] for row in complete]
        values = [row["roc_auc_mean"] for row in complete]
        ax.barh(names, values, color="#4c72b0")
        ax.set_xlabel("Mean fold ROC-AUC")
        ax.set_title("ROC-AUC ranking (dev)")
        ax.set_xlim(min(values) - 0.02 if values else 0, 1.0)
    else:
        ax.text(0.5, 0.5, "No complete trials", ha="center", va="center")
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_heatmap(path: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    usable = [row for row in rows if any(row[f"{m}_mean"] is not None for m in ALL_METRICS)]
    fig, ax = plt.subplots(figsize=(7, max(3, 0.4 * len(usable) + 1)))
    if usable:
        matrix = np.zeros((len(usable), len(ALL_METRICS)))
        for i, row in enumerate(usable):
            for j, name_metric in enumerate(ALL_METRICS):
                value = row[f"{name_metric}_mean"]
                matrix[i, j] = value if value is not None else np.nan
        for j in range(len(ALL_METRICS)):
            column = matrix[:, j]
            finite = column[np.isfinite(column)]
            if finite.size and finite.max() > finite.min():
                low, high = finite.min(), finite.max()
                matrix[:, j] = (column - low) / (high - low)
        im = ax.imshow(matrix, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(ALL_METRICS)))
        ax.set_xticklabels(ALL_METRICS, rotation=45, ha="right")
        ax.set_yticks(range(len(usable)))
        ax.set_yticklabels([row["variant"] for row in usable])
        ax.set_title("Metric heatmap by variant (per-column normalized)")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    else:
        ax.text(0.5, 0.5, "No metric data", ha="center", va="center")
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_scatter(path: Path, rows: list[dict[str, Any]], metric: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = [
        row
        for row in rows
        if row["status"] == "OK" and row["wall_s_mean"] is not None and row[f"{metric}_mean"] is not None
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    if points:
        xs = [row["wall_s_mean"] for row in points]
        ys = [row[f"{metric}_mean"] for row in points]
        ax.scatter(xs, ys, color="#c44e52")
        for row in points:
            ax.annotate(row["variant"], (row["wall_s_mean"], row[f"{metric}_mean"]), fontsize=7)
        ax.set_xlabel("Mean wall time (s)")
        ax.set_ylabel(f"Mean {metric}")
        ax.set_title(f"Wall time vs {metric} (dev)")
    else:
        ax.text(0.5, 0.5, "No complete trials", ha="center", va="center")
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def build_summary(
    metric: str,
    dirs: list[Path],
    unreadable: list[str],
    total_records: int,
    duplicates: int,
    rows: list[dict[str, Any]],
    holdout: list[dict[str, Any]],
) -> dict[str, Any]:
    ranked = [row for row in rows if row["status"] == "OK"]
    top3 = [
        {
            "variant": row["variant"],
            "metric": metric,
            "mean": row[f"{metric}_mean"],
            "std": row[f"{metric}_std"],
            "wall_s_mean": row["wall_s_mean"],
        }
        for row in ranked[:3]
    ]
    variants = []
    for row in rows:
        variants.append(
            {
                "variant": row["variant"],
                "family": row["family"],
                "preprocessing": row["preprocessing"],
                "status": row["status"],
                "folds_ok": row["folds_ok"],
                "folds_failed": row["folds_failed"],
                "folds_skipped": row["folds_skipped"],
                f"{metric}_mean": row[f"{metric}_mean"],
                f"{metric}_std": row[f"{metric}_std"],
                "wall_s_mean": row["wall_s_mean"],
                "models_present": row["models_present"],
                "models_total": row["models_total"],
                "trials": [
                    {
                        "trial_id": entry["trial_id"],
                        "status": entry["status"],
                        "model_artifact": model_artifact(entry["source"], entry["trial_id"])[0],
                        "model_bytes": model_artifact(entry["source"], entry["trial_id"])[1],
                    }
                    for entry in row.get("_trials", [])
                ],
            }
        )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metric": metric,
        "results_dirs": [str(directory) for directory in dirs],
        "unreadable_dirs": unreadable,
        "counts": {
            "trial_records": total_records,
            "unique_trials": sum(row["models_total"] for row in rows),
            "duplicates_dropped": duplicates,
            "variants": len(rows),
            "ok_variants": sum(1 for row in rows if row["status"] == "OK"),
            "flagged_variants": sum(1 for row in rows if row["status"] != "OK"),
        },
        "holdout": holdout[0] if holdout else None,
        "top3": top3,
        "variants": variants,
    }


def cmd_compare(args) -> int:
    dirs = [Path(value) for value in args.results_dir] if args.results_dir else resolve_default_dirs()
    existing_dirs = [directory for directory in dirs if directory.exists()]
    if not existing_dirs:
        print(f"BLOCKED: no results directories found among {[str(d) for d in dirs]}")
        return 1

    records: list[dict[str, Any]] = []
    unreadable: list[str] = []
    total_records = 0
    duplicates = 0
    seen: set[str] = set()
    for directory in existing_dirs:
        jsonl_path = directory / "trials.jsonl"
        loaded, error = load_jsonl_tolerant(jsonl_path)
        if error is not None:
            unreadable.append(f"{jsonl_path}: {error}")
            continue
        total_records += len(loaded)
        for raw in loaded:
            record = normalize(raw)
            record["source"] = directory
            if record["trial_id"] in seen:
                duplicates += 1
                continue
            seen.add(record["trial_id"])
            records.append(record)

    if not records:
        print(f"BLOCKED: no trial records readable from {[str(d) for d in existing_dirs]}")
        for note in unreadable:
            print(f"  unreadable: {note}")
        return 1

    rows = aggregate_compare(records, args.metric)
    sort_rows(rows, args.metric)
    holdout = holdout_rows(load_holdout(existing_dirs))

    out_dir = Path(os.environ.get("COMPARE_OUT_DIR", str(OUT_DIR)))
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    all_rows = rows + holdout
    write_csv(out_dir / "leaderboard.csv", all_rows, COMPARE_COLUMNS)
    write_compare_markdown(out_dir / "leaderboard.md", rows, holdout, args.metric, args.top, args.include_skipped)
    summary = build_summary(args.metric, existing_dirs, unreadable, total_records, duplicates, rows, holdout)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    write_compare_readme(out_dir / "README.md", args.metric, existing_dirs)

    plot_ranking(plots_dir / "roc_auc_ranking.png", rows)
    plot_heatmap(plots_dir / "metric_heatmap.png", rows)
    plot_scatter(plots_dir / "walltime_vs_score.png", rows, args.metric)

    if args.json:
        print(json.dumps(summary, indent=2, default=str))
    else:
        ranked = [row for row in rows if row["status"] == "OK"]
        print(f"compared {total_records} trial records ({len(records)} unique, {duplicates} duplicates dropped) across {len(existing_dirs)} dirs")
        print(f"variants={len(rows)} ok={summary['counts']['ok_variants']} flagged={summary['counts']['flagged_variants']}")
        for row in ranked[: args.top]:
            print(
                f"{row['rank']:>2} {row['variant']:30} {args.metric}={fmt(row[f'{args.metric}_mean'])} "
                f"std={fmt(row[f'{args.metric}_std'])} wall={fmt(row['wall_s_mean'])}s"
            )
        for note in unreadable:
            print(f"unreadable: {note}")
        print(f"csv      -> {out_dir / 'leaderboard.csv'}")
        print(f"markdown -> {out_dir / 'leaderboard.md'}")
        print(f"summary  -> {out_dir / 'summary.json'}")
        print(f"readme   -> {out_dir / 'README.md'}")
        print(f"plots    -> {plots_dir}")
    return 0


# ---------------------------------------------------------------------------
# PCA / LDA study
# ---------------------------------------------------------------------------

N_COMPONENTS_LIST = (2, 5, 10, 20, 30, 50)
CUMULATIVE_TARGET = 0.95
FOLDS = 3
SEED = 42

DIMREDUCE_MODELS = {
    "histgb_plain": lambda seed: HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    ),
    "rf_250_balanced": lambda seed: RandomForestClassifier(
        n_estimators=250,
        max_depth=None,
        max_features="sqrt",
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=seed,
    ),
    "logreg_l2_balanced": lambda seed: LogisticRegression(
        C=1.0,
        penalty="l2",
        solver="lbfgs",
        max_iter=2000,
        class_weight="balanced",
        random_state=seed,
    ),
}


def load_dimreduce_data(data_path: Path):
    frame = pd.read_csv(data_path)
    feature_cols = [c for c in frame.columns if c != TARGET and c not in BANNED_COLUMNS]
    missing = [c for c in [TARGET] if c not in frame.columns]
    if missing:
        raise ValueError(f"columns missing from {data_path}: {missing}")
    if not feature_cols:
        raise ValueError(f"no feature columns in {data_path}")
    X = frame[feature_cols].copy()
    y = frame[TARGET].to_numpy(dtype=int)
    return X, y


def _to_numeric(X):
    frame = pd.DataFrame(X)
    converted = frame.apply(pd.to_numeric, errors="coerce")
    mask = converted.isna() & frame.notna()
    if mask.to_numpy().any():
        for column in frame.columns[mask.any()]:
            rows = mask[column]
            parsed = pd.to_datetime(frame.loc[rows, column], errors="coerce")
            recovered = parsed.astype("int64").astype("float64")
            recovered[parsed.isna()] = np.nan
            converted.loc[rows, column] = recovered
    return converted


def split_columns_dimreduce(X_df: pd.DataFrame):
    numeric = []
    categorical = []
    for c in X_df.columns:
        if pd.api.types.is_numeric_dtype(X_df[c]):
            numeric.append(c)
        else:
            conv = _to_numeric(X_df[[c]].to_numpy())
            frac = float(pd.Series(conv.iloc[:, 0]).notna().mean())
            if frac >= 0.8:
                numeric.append(c)
            else:
                categorical.append(c)
    return numeric, categorical


def build_dimreduce_preprocessor(X_df: pd.DataFrame) -> ColumnTransformer:
    numeric_cols, categorical_cols = split_columns_dimreduce(X_df)
    transforms = []
    if numeric_cols:
        transforms.append(
            (
                "num",
                Pipeline(
                    [
                        ("to_numeric", FunctionTransformer(_to_numeric, feature_names_out="one-to-one")),
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transforms.append(
            (
                "cat",
                Pipeline(
                    [
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
                    ]
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(
        transforms,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def cv_scores(estimator_builder, X: np.ndarray, y: np.ndarray, folds: int = FOLDS, seed: int = SEED):
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    roc = []
    pr = []
    for train_idx, val_idx in splitter.split(X, y):
        est = estimator_builder(seed)
        est.fit(X[train_idx], y[train_idx])
        proba = est.predict_proba(X[val_idx])[:, 1]
        roc.append(roc_auc_score(y[val_idx], proba))
        pr.append(average_precision_score(y[val_idx], proba))
    return float(np.mean(roc)), float(np.std(roc)), float(np.mean(pr)), float(np.std(pr))


def cmd_dimreduce(args) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data_path = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X_df, y = load_dimreduce_data(data_path)
    pre = build_dimreduce_preprocessor(X_df)
    Xs = pre.fit_transform(X_df)
    feature_names = list(pre.get_feature_names_out())

    pca_rows = []
    max_n = int(Xs.shape[1])
    seen = set()
    for n in N_COMPONENTS_LIST:
        eff = min(n, max_n)
        if eff in seen:
            continue
        seen.add(eff)
        pca = PCA(n_components=eff, random_state=SEED)
        pca.fit(Xs)
        evr = float(pca.explained_variance_ratio_.sum())
        pca_rows.append({"n_components": eff, "explained_variance_ratio": round(evr, 6), "cumulative_variance": round(evr, 6)})
    pca_csv = out / "pca-variance.csv"
    with pca_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["n_components", "explained_variance_ratio", "cumulative_variance"])
        writer.writeheader()
        writer.writerows(pca_rows)

    retained = None
    for row in pca_rows:
        if row["cumulative_variance"] >= CUMULATIVE_TARGET:
            retained = row["n_components"]
            break
    if retained is None:
        retained = N_COMPONENTS_LIST[-1]
    retained = min(retained, max_n)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ns = [r["n_components"] for r in pca_rows]
    cum = [r["cumulative_variance"] for r in pca_rows]
    ax.plot(ns, cum, marker="o", label="cumulative explained variance")
    ax.axhline(CUMULATIVE_TARGET, linestyle="--", color="red", label=f"{int(CUMULATIVE_TARGET*100)}% threshold")
    if retained in ns:
        ax.axvline(retained, linestyle=":", color="green", label=f"retained n={retained}")
    ax.set_xlabel("n_components")
    ax.set_ylabel("Cumulative explained variance ratio")
    ax.set_title("PCA cumulative explained variance (fit on train only)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(out / "pca-variance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    pca_retained = PCA(n_components=retained, random_state=SEED)
    Xpca = pca_retained.fit_transform(Xs)

    lda = LinearDiscriminantAnalysis()
    lda.fit(Xs, y)
    Xlda = lda.transform(Xs)
    coef = np.abs(lda.coef_.ravel())
    lda_map = {}
    for fname, w in zip(feature_names, coef):
        if fname.startswith("num__"):
            base = fname.split("__", 1)[1]
        elif fname.startswith("cat__"):
            base = fname.split("__", 1)[1].split("=", 1)[0]
        else:
            base = fname
        lda_map[base] = lda_map.get(base, 0.0) + float(w)
    lda_rows = sorted(lda_map.items(), key=lambda kv: -kv[1])
    lda_csv = out / "lda_coefficients.csv"
    with lda_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["base_feature", "abs_coefficient_sum", "rank"])
        for rank, (base, w) in enumerate(lda_rows, start=1):
            writer.writerow([base, f"{w:.8f}", rank])

    lda_separation = float(np.abs(lda.means_[1] - lda.means_[0]).sum())

    comparison = []
    for rep_name, Xmat in (("raw", Xs), ("pca", Xpca), ("lda", Xlda)):
        for model_name, builder in DIMREDUCE_MODELS.items():
            roc_mean, roc_std, pr_mean, pr_std = cv_scores(builder, Xmat, y)
            comparison.append(
                {
                    "representation": rep_name,
                    "model": model_name,
                    "n_features": int(Xmat.shape[1]),
                    "roc_auc_mean": round(roc_mean, 6),
                    "roc_auc_std": round(roc_std, 6),
                    "pr_auc_mean": round(pr_mean, 6),
                    "pr_auc_std": round(pr_std, 6),
                }
            )

    comp_csv = out / "dimreduce_comparison.csv"
    with comp_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["representation", "model", "n_features", "roc_auc_mean", "roc_auc_std", "pr_auc_mean", "pr_auc_std"],
        )
        writer.writeheader()
        writer.writerows(comparison)

    summary = {
        "status": "complete",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "data": str(data_path),
        "data_sha256": sha256_file(data_path),
        "rows": int(len(X_df)),
        "target": TARGET,
        "folds": FOLDS,
        "seed": SEED,
        "cumulative_target": CUMULATIVE_TARGET,
        "retained_n_components": retained,
        "pca_rows": pca_rows,
        "lda_n_components": int(Xlda.shape[1]),
        "lda_separation": round(lda_separation, 6),
        "lda_top_features": [(base, round(w, 6)) for base, w in lda_rows[:10]],
        "comparison": comparison,
        "versions": {
            "python": sys.version.split()[0],
            "sklearn": __import__("sklearn").__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    (out / "dimreduce_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"retained n_components (95% variance): {retained}")
    print(f"lda n_components: {Xlda.shape[1]}  separation: {lda_separation:.4f}")
    print(f"comparison -> {comp_csv}")
    print(f"pca-variance -> {pca_csv}")
    print(f"pca-variance.png -> {out / 'pca-variance.png'}")
    print(f"lda_coefficients -> {lda_csv}")
    print(f"summary -> {out / 'dimreduce_summary.json'}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="report.py", description="Leaderboard, compare-all and PCA/LDA reporting.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("leaderboard", help="Rank experiment trials by ROC-AUC and flag failed or missing trials.")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--top", type=int, default=20)
    p.set_defaults(func=cmd_leaderboard)

    p = sub.add_parser("compare", help="Compare every model result across all results directories.")
    p.add_argument("--results-dir", action="append", default=[])
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--metric", choices=METRIC_CHOICES, default="roc_auc")
    p.add_argument("--include-skipped", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("dimreduce", help="PCA/LDA dimensionality study on development data only.")
    p.add_argument("--data", default=str(ROOT / "data" / "processed" / "train.csv"))
    p.add_argument("--out", default=str(DEFAULT_DIMREDUCE_OUT))
    p.set_defaults(func=cmd_dimreduce)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
