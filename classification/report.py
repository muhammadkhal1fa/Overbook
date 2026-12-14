"""Reporting: leaderboard, compare-all harness and the final report writer.

    python classification/report.py leaderboard --results classification/experiments/results
    python classification/report.py compare --metric roc_auc
    python classification/report.py write-report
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "classification" / "experiments" / "results"
DATA_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "classification" / "artifacts"

METRICS = ("roc_auc", "pr_auc", "f1", "brier", "log_loss", "accuracy", "precision", "recall")
COLUMNS = (
    "rank", "variant", "representation", "family", "preprocessing", "status",
    "folds_ok", "folds_failed", "folds_skipped", "expected_trials",
    "roc_auc_mean", "roc_auc_std", "block_roc_auc_mean", "singleton_roc_auc_mean",
    "pr_auc_mean", "f1_mean", "brier_mean", "log_loss_mean", "wall_s_mean", "seed",
)

HIGHER_IS_BETTER = {"roc_auc": True, "pr_auc": True, "f1": True, "brier": False, "log_loss": False}
ALL_METRICS = ("roc_auc", "pr_auc", "f1", "brier", "log_loss")
STATUS_RANK = {"OK": 0, "INCOMPLETE": 1, "FAILED": 2, "SKIPPED": 3, "MISSING": 4}
COMPARE_COLUMNS = (
    "rank", "variant", "representation", "family", "preprocessing", "split", "status",
    "folds_ok", "folds_failed", "folds_skipped", "roc_auc_mean", "roc_auc_std",
    "block_roc_auc_mean", "singleton_roc_auc_mean",
    "pr_auc_mean", "f1_mean", "brier_mean", "log_loss_mean", "wall_s_mean", "seed",
    "models_present", "models_total",
)


def view_means(entries: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    block, singleton = [], []
    for entry in entries:
        views = entry.get("views")
        if not isinstance(views, dict):
            continue
        block_view = views.get("block_uniform")
        if isinstance(block_view, dict) and block_view.get("roc_auc") is not None:
            block.append(float(block_view["roc_auc"]))
        singleton_view = views.get("singleton_only")
        if isinstance(singleton_view, dict) and singleton_view.get("roc_auc") is not None:
            singleton.append(float(singleton_view["roc_auc"]))
    return (
        statistics.fmean(block) if block else None,
        statistics.fmean(singleton) if singleton else None,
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


def expected_trials(manifest: dict[str, Any]) -> int:
    folds = int(manifest.get("folds", 5))
    seeds = manifest.get("seeds") or [manifest.get("seed", 42)]
    representations = manifest.get("representations") or ["raw"]
    return folds * len(seeds) * len(representations)


def record_key(record: dict[str, Any]) -> tuple[str, str]:
    return str(record.get("variant", "UNKNOWN")), str(record.get("representation", "raw"))


def aggregate_leaderboard(records: list[dict[str, Any]], manifest: dict[str, Any]) -> list[dict[str, Any]]:
    expected = expected_trials(manifest)
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        by_key.setdefault(record_key(record), []).append(record)
    for name in manifest.get("variants", []):
        for representation in manifest.get("representations") or ["raw"]:
            by_key.setdefault((str(name), str(representation)), [])

    rows = []
    for (name, representation), entries in by_key.items():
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
        sample = entries[0] if entries else {}
        row: dict[str, Any] = {
            "variant": name,
            "representation": representation,
            "family": sample.get("family", "-"),
            "preprocessing": sample.get("preprocessing", "-"),
            "status": status,
            "folds_ok": len(ok),
            "folds_failed": len(failed),
            "folds_skipped": len(skipped),
            "expected_trials": expected,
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
        block, singleton = view_means(ok)
        row["block_roc_auc_mean"] = block
        row["singleton_roc_auc_mean"] = singleton
        rows.append(row)

    def key(row: dict[str, Any]) -> tuple[int, float, str, str]:
        if row["status"] == "OK":
            return (0, -(row["roc_auc_mean"] or 0.0), row["variant"], row["representation"])
        if row["status"] == "INCOMPLETE":
            return (1, -(row["roc_auc_mean"] or 0.0), row["variant"], row["representation"])
        return (2, 0.0, row["variant"], row["representation"])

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
    lines = [
        "# Experiment leaderboard",
        "",
        f"Source: `trials.jsonl` ({manifest.get('rows', '?')} development rows, "
        f"{manifest.get('folds', '?')} grouped folds, seeds {manifest.get('seeds', '?')}, "
        f"representations {manifest.get('representations', ['raw'])}).",
        "",
        "Ranked by mean trial ROC-AUC. Variants are keyed by (variant, representation); "
        "INCOMPLETE / SKIPPED / MISSING variants are flagged, not hidden.",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "| " + " | ".join("---" for _ in COLUMNS) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(column)) for column in COLUMNS) + " |")
    flagged = [record for record in records if record.get("status") != "ok"]
    lines.extend(["", "## Flagged trials", ""])
    if not flagged and all(row["status"] != "MISSING" for row in rows):
        lines.append("- None. Every recorded trial succeeded.")
    for row in rows:
        if row["status"] == "MISSING":
            lines.append(f"- MISSING `{row['variant']}` [{row['representation']}]: no trial records at all.")
    for record in flagged:
        lines.append(
            f"- {record.get('status', 'UNKNOWN').upper()} `{record.get('trial_id', '?')}`: "
            f"{str(record.get('error', 'no error recorded'))[:300]}"
        )
    lines.append("")
    (out / "leaderboard.md").write_text("\n".join(lines), encoding="utf-8")
    failure_columns = ("trial_id", "variant", "representation", "family", "fold", "status", "error", "wall_s")
    write_csv(out / "failures.csv", flagged, failure_columns)

    print(f"ranked {len(rows)} (variant, representation) rows from {len(records)} trial records")
    for row in rows[: args.top]:
        print(
            f"{row['rank']:>2} {row['variant']:20} {row['representation']:4} {row['status']:11} "
            f"roc_auc={fmt(row['roc_auc_mean'])} pr_auc={fmt(row['pr_auc_mean'])} "
            f"f1={fmt(row['f1_mean'])} brier={fmt(row['brier_mean'])} log_loss={fmt(row['log_loss_mean'])}"
        )
    print(f"markdown -> {out / 'leaderboard.md'}")
    print(f"csv      -> {out / 'leaderboard.csv'}")
    print(f"flagged  -> {out / 'failures.csv'} ({len(flagged)} trials)")
    return 0


def resolve_default_dirs() -> list[Path]:
    candidates: list[Path] = [RESULTS]
    if RESULTS.exists():
        for child in sorted(RESULTS.iterdir()):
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
            records: list[dict[str, Any]] = []
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(json.loads(line))
            return records, None
        except json.JSONDecodeError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt == 0:
                time.sleep(0.2)
    return [], last_error


def normalize(record: dict[str, Any]) -> dict[str, Any]:
    variant = record.get("variant")
    tid = record.get("trial_id")
    if not variant and tid:
        variant = str(tid).split("__")[0]
    representation = str(record.get("representation") or "raw")
    if not tid and variant is not None:
        tid = f"{variant}__seed{record.get('seed', '?')}__fold{record.get('fold', '?')}"
    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        metrics = {}
    wall = record.get("wall_s")
    return {
        "trial_id": str(tid) if tid is not None else "UNKNOWN",
        "variant": str(variant) if variant is not None else "UNKNOWN",
        "representation": representation,
        "family": str(record.get("family", "-")),
        "preprocessing": str(record.get("preprocessing", "-")),
        "seed": record.get("seed"),
        "fold": record.get("fold"),
        "status": str(record.get("status", "failed")).lower(),
        "metrics": metrics,
        "views": record.get("views"),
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


def model_artifact(source: Path, tid: str) -> tuple[bool, int | None]:
    for base in (source, RESULTS):
        candidate = base / "models" / f"{tid}.joblib"
        if candidate.exists():
            return True, candidate.stat().st_size
    return False, None


def aggregate_compare(records: list[dict[str, Any]], metric: str, expected_keys=()) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        by_key.setdefault((record["variant"], record["representation"]), []).append(record)
    for key in expected_keys:
        by_key.setdefault((str(key[0]), str(key[1])), [])

    rows: list[dict[str, Any]] = []
    for (name, representation), entries in by_key.items():
        ok = [entry for entry in entries if entry["status"] == "ok"]
        failed = [entry for entry in entries if entry["status"] == "failed"]
        skipped = [entry for entry in entries if entry["status"] == "skipped"]
        sample = entries[0] if entries else {}
        row: dict[str, Any] = {
            "variant": name,
            "representation": representation,
            "family": sample.get("family", "-"),
            "preprocessing": sample.get("preprocessing", "-"),
            "split": "dev",
            "status": variant_status(entries),
            "folds_ok": len(ok),
            "folds_failed": len(failed),
            "folds_skipped": len(skipped),
            "seed": sample.get("seed", "-") if sample.get("seed") is not None else "-",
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
        block, singleton = view_means(ok)
        row["block_roc_auc_mean"] = block
        row["singleton_roc_auc_mean"] = singleton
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
        metric_key = math.inf if mean is None else (-mean if higher else mean)
        return (STATUS_RANK.get(row["status"], 9), metric_key, std, wall, row["variant"], row["representation"])

    rows.sort(key=key)
    for index, row in enumerate(rows, start=1):
        row["rank"] = index if row["status"] == "OK" else None


def holdout_rows(audit: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not audit or not isinstance(audit.get("metrics_at_0_5") or audit.get("metrics"), dict):
        return []
    metrics = audit.get("metrics_at_0_5") or audit.get("metrics")
    row: dict[str, Any] = {
        "rank": None, "variant": str(audit.get("variant", "UNKNOWN")), "representation": "raw",
        "family": "holdout", "preprocessing": "-", "split": "holdout", "status": "OK",
        "folds_ok": 1, "folds_failed": 0, "folds_skipped": 0, "wall_s_mean": None,
        "seed": audit.get("seed", "-"), "models_present": 0, "models_total": 0,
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


def write_compare_markdown(path, rows, holdout, metric, top, include_skipped) -> None:
    higher = HIGHER_IS_BETTER[metric]
    direction = "higher is better" if higher else "lower is better"
    lines = [
        "# Compare-all leaderboard",
        "",
        f"Ranking metric: `{metric}` ({direction}); ties broken by lower standard deviation, then wall time.",
        "Variants are keyed by (variant, representation). Dev and holdout scores are reported separately.",
        "",
        "## Dev leaderboard",
        "",
        "| " + " | ".join(COMPARE_COLUMNS) + " |",
        "| " + " | ".join("---" for _ in COMPARE_COLUMNS) + " |",
    ]
    ranked = [row for row in rows if row["status"] == "OK"]
    table_rows = (rows if include_skipped else ranked)
    table_rows = table_rows[:top] if top and top > 0 else table_rows
    for row in table_rows:
        lines.append("| " + " | ".join(fmt(row.get(column)) for column in COMPARE_COLUMNS) + " |")

    flagged = [row for row in rows if row["status"] != "OK"]
    lines.extend(["", "## Flagged variants", ""])
    if not flagged:
        lines.append("- None. Every variant is complete.")
    for row in flagged:
        reasons = [
            f"{entry['trial_id']}={entry['status']}" + (f" ({entry['error']})" if entry.get("error") else "")
            for entry in row.get("_trials", [])
            if entry["status"] != "ok"
        ]
        detail = "; ".join(reasons) if reasons else "no successful folds"
        lines.append(
            f"- {row['status']} `{row['variant']}` [{row['representation']}]: folds_ok={row['folds_ok']} "
            f"folds_failed={row['folds_failed']} folds_skipped={row['folds_skipped']}: {detail[:400]}"
        )

    lines.extend(["", "## Holdout audit", ""])
    if not holdout:
        lines.append("- No final_audit/final_audit.json found; holdout not scored.")
    for row in holdout:
        lines.append(
            f"- Holdout `{row['variant']}`: roc_auc={fmt(row['roc_auc_mean'])} pr_auc={fmt(row['pr_auc_mean'])} "
            f"f1={fmt(row['f1_mean'])} brier={fmt(row['brier_mean'])} log_loss={fmt(row['log_loss_mean'])}"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_compare_readme(path: Path, metric: str, dirs: list[Path]) -> None:
    resolved = "\n".join(f"- `{directory}`" for directory in dirs)
    text = f"""# Compare-all harness

Single comparison surface across every results directory. Ranking metric: `{metric}`.
Rows are keyed by (variant, representation). Dev and holdout scores are never averaged together.

## Exact commands

```sh
python classification/report.py compare
python classification/report.py compare --metric brier --top 10
python classification/report.py compare --results-dir classification/experiments/results --json
```

## Results directories

{resolved}

## Outputs

- `leaderboard.csv` - every dev (variant, representation) row plus a separate holdout row.
- `leaderboard.md` - ranked dev table, flagged variants, and holdout audit.
- `summary.json` - machine-readable counts and per-variant detail.
- `plots/roc_auc_ranking.png`, `plots/metric_heatmap.png`, `plots/walltime_vs_score.png`.
- `README.md` - this file.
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
        names = [f"{row['variant']} [{row['representation']}]" for row in complete]
        values = [row["roc_auc_mean"] for row in complete]
        ax.barh(names, values, color="#4c72b0")
        ax.set_xlabel("Mean trial ROC-AUC")
        ax.set_title("ROC-AUC ranking (dev)")
        ax.set_xlim(min(values) - 0.02, 1.0)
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
        matrix = np.full((len(usable), len(ALL_METRICS)), np.nan)
        for i, row in enumerate(usable):
            for j, name_metric in enumerate(ALL_METRICS):
                value = row[f"{name_metric}_mean"]
                if value is not None:
                    matrix[i, j] = value
        for j, name_metric in enumerate(ALL_METRICS):
            column = matrix[:, j]
            finite = column[np.isfinite(column)]
            if finite.size and finite.max() > finite.min():
                low, high = finite.min(), finite.max()
                scaled = (column - low) / (high - low)
                if not HIGHER_IS_BETTER[name_metric]:
                    scaled = 1.0 - scaled
                matrix[:, j] = scaled
        im = ax.imshow(matrix, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(ALL_METRICS)))
        ax.set_xticklabels([f"{m}\n({'↑ better' if HIGHER_IS_BETTER[m] else '↓ better'})" for m in ALL_METRICS], rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(usable)))
        ax.set_yticklabels([f"{row['variant']} [{row['representation']}]" for row in usable])
        ax.set_title("Metric heatmap by variant (bright = better)")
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
        row for row in rows
        if row["status"] == "OK" and row["wall_s_mean"] is not None and row[f"{metric}_mean"] is not None
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    if points:
        ax.scatter([row["wall_s_mean"] for row in points], [row[f"{metric}_mean"] for row in points], color="#c44e52")
        for row in points:
            ax.annotate(f"{row['variant']} [{row['representation']}]", (row["wall_s_mean"], row[f"{metric}_mean"]), fontsize=6)
        ax.set_xlabel("Mean wall time (s)")
        ax.set_ylabel(f"Mean {metric}")
        ax.set_title(f"Wall time vs {metric} (dev)")
    else:
        ax.text(0.5, 0.5, "No complete trials", ha="center", va="center")
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def build_summary(metric, dirs, unreadable, total_records, duplicates, rows, holdout) -> dict[str, Any]:
    ranked = [row for row in rows if row["status"] == "OK"]
    top3 = [
        {
            "variant": row["variant"],
            "representation": row["representation"],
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
                "representation": row["representation"],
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


def manifest_sha(directory: Path) -> str | None:
    path = directory / "matrix_manifest.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("data_sha256")
    except json.JSONDecodeError:
        return None


def cmd_compare(args) -> int:
    dirs = [Path(value) for value in args.results_dir] if args.results_dir else resolve_default_dirs()
    existing_dirs = [directory for directory in dirs if directory.exists()]
    if not existing_dirs:
        print(f"BLOCKED: no results directories found among {[str(d) for d in dirs]}")
        return 1

    shas = {directory: sha for directory in existing_dirs if (sha := manifest_sha(directory))}
    if len(set(shas.values())) > 1 and not args.allow_mixed_data:
        print("BLOCKED: results directories were produced from different data_sha256 values:")
        for directory, sha in shas.items():
            print(f"  {directory}: {sha[:12]}")
        print("Pass --allow-mixed-data to compare anyway.")
        return 2

    records: list[dict[str, Any]] = []
    unreadable: list[str] = []
    total_records = 0
    duplicates = 0
    seen: set[str] = set()
    expected_keys: set[tuple[str, str]] = set()
    for directory in existing_dirs:
        manifest = load_json(directory / "matrix_manifest.json", {}) or {}
        for name in manifest.get("variants", []):
            for representation in manifest.get("representations") or ["raw"]:
                expected_keys.add((str(name), str(representation)))
    for directory in existing_dirs:
        loaded, error = load_jsonl_tolerant(directory / "trials.jsonl")
        if error is not None:
            unreadable.append(f"{directory / 'trials.jsonl'}: {error}")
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

    rows = aggregate_compare(records, args.metric, expected_keys)
    sort_rows(rows, args.metric)
    holdout = holdout_rows(load_holdout(existing_dirs))

    out_dir = Path(os.environ.get("COMPARE_OUT_DIR", str(RESULTS / "compare")))
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    write_csv(out_dir / "leaderboard.csv", rows + holdout, COMPARE_COLUMNS)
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
                f"{row['rank']:>2} {row['variant']:20} {row['representation']:4} {args.metric}={fmt(row[f'{args.metric}_mean'])} "
                f"std={fmt(row[f'{args.metric}_std'])} wall={fmt(row['wall_s_mean'])}s"
            )
        for note in unreadable:
            print(f"unreadable: {note}")
        print(f"csv      -> {out_dir / 'leaderboard.csv'}")
        print(f"markdown -> {out_dir / 'leaderboard.md'}")
        print(f"summary  -> {out_dir / 'summary.json'}")
        print(f"plots    -> {plots_dir}")
    return 0


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def load_trials(results: Path) -> list[dict[str, Any]]:
    return load_trials_jsonl(results / "trials.jsonl")


def paired_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs = (("logreg_baseline", "logreg_tuned"), ("rf_baseline", "rf_tuned"), ("lgbm_baseline", "lgbm_tuned"), ("mlp_baseline", "mlp_tuned"))
    by_variant: dict[str, dict[tuple[int, int], float]] = {}
    for record in records:
        if record.get("status") != "ok" or not isinstance(record.get("metrics"), dict):
            continue
        key = (int(record.get("seed", 0)), int(record.get("fold", 0)))
        by_variant.setdefault(str(record["variant"]), {})[key] = float(record["metrics"]["roc_auc"])
    rows = []
    for baseline, tuned in pairs:
        if baseline not in by_variant or tuned not in by_variant:
            rows.append({"family": baseline.split("_")[0], "baseline": baseline, "tuned": tuned, "status": "not run"})
            continue
        common = sorted(set(by_variant[baseline]) & set(by_variant[tuned]))
        deltas = [by_variant[tuned][key] - by_variant[baseline][key] for key in common]
        rows.append(
            {
                "family": baseline.split("_")[0],
                "baseline": baseline,
                "tuned": tuned,
                "status": "ok",
                "baseline_mean": statistics.fmean([by_variant[baseline][key] for key in common]) if common else None,
                "tuned_mean": statistics.fmean([by_variant[tuned][key] for key in common]) if common else None,
                "delta_mean": statistics.fmean(deltas) if deltas else None,
                "delta_std": statistics.stdev(deltas) if len(deltas) > 1 else 0.0,
                "wins": sum(1 for delta in deltas if delta > 0),
                "folds": len(deltas),
            }
        )
    return rows


def render_report(results: Path, data_dir: Path, artifacts: Path) -> str:
    dedup = load_json(data_dir / "clean_report.json", {})
    leakage = load_json(data_dir / "leakage_audit.json", {})
    lock = load_json(data_dir / "holdout.lock.json", {})
    spec = load_json(data_dir / "pipeline_spec.json", {})
    manifest = load_json(results / "matrix_manifest.json", {})
    records = load_trials(results)
    paired = paired_table(records)
    tuning = {family: load_json(results / "tuning" / f"{family}_optuna.json") for family in ("logreg", "rf", "lgbm", "mlp")}
    dimreduce = load_json(results / "dimreduce" / "dimreduce_summary.json", {})
    comparison_csv = results / "dimreduce" / "dimreduce_comparison.csv"
    calibration = load_json(results / "sweep" / "calibration.json", {})
    sweep_json = load_json(results / "sweep" / "threshold_sweep.json", {})
    audit = load_json(results / "final_audit" / "final_audit.json")
    served = load_json(artifacts / "manifest.json", {})
    ablation = load_json(results / "dedup_ablation" / "dedup_ablation.json")

    lines = ["# CSE382 Task B - City Hotel (H2) Cancellation Classification", ""]
    lines += ["## 1. Problem framing and prediction point", "",
              "Binary classification of `IsCanceled` (Canceled + No-Show) for the City Hotel H2 dataset.",
              "Features are restricted to what is known at the instant the guest clicks Book Now; anything recorded later is banned.",
              f"Prediction point: **{spec.get('prediction_point', 'the instant the guest clicks Book Now')}**.", ""]

    glitch = dedup.get("glitch_filter") or {}
    lines += ["## 2. Data understanding, glitch cleanup, and coarse grouping", "",
              f"- Raw rows: {dedup.get('rows_raw', '?')} (31 columns)",
              f"- Impossible PMS glitch rows dropped: {glitch.get('total_glitches_dropped', 0)} "
              f"(zero guests={glitch.get('zero_guests_dropped', 0)}, babies>4={glitch.get('anomalous_babies_dropped', 0)}, "
              f"ADR>1000={glitch.get('extreme_adr_dropped', 0)}, ADR<0={glitch.get('negative_adr_dropped', 0)})",
              f"- Valid room rows kept (no deduplication): {dedup.get('rows', '?')} "
              f"(exact duplicates={dedup.get('exact_duplicate_rows', '?')}, fine groups={dedup.get('fine_groups', '?')}, "
              f"coarse groups={dedup.get('coarse_groups', '?')})",
              f"- Target rate: raw={dedup.get('target_rate_raw', '?')} / clean={dedup.get('target_rate_clean', dedup.get('target_rate_raw', '?'))}",
              f"- Train rows: {lock.get('rows_train', '?')} / locked holdout rows: {lock.get('rows_holdout', '?')}",
              f"- Holdout positive rate: {lock.get('positive_rate_holdout', '?')} (train {lock.get('positive_rate_train', '?')})", ""]
    if ablation:
        lines += ["Three-way duplicate-handling ablation (dev rows only):", "",
                  "| condition | rows | row ROC-AUC | block ROC-AUC | singleton ROC-AUC | Brier |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for name, result in ablation.get("conditions", {}).items():
            row_auc = result.get("row_weighted_roc_auc") or {}
            block_auc = result.get("block_uniform_roc_auc") or {}
            single_auc = result.get("singleton_roc_auc") or {}
            brier = result.get("row_weighted_brier") or {}
            lines.append(
                f"| {name} | {result.get('rows', '?')} | "
                f"{row_auc.get('mean', float('nan')):.4f} ± {row_auc.get('std', float('nan')):.4f} | "
                f"{block_auc.get('mean', float('nan')):.4f} | "
                f"{single_auc.get('mean', float('nan')):.4f} | "
                f"{brier.get('mean', float('nan')):.4f} |"
            )
        lines.append("")

    lines += ["## 3. Leakage audit", "",
              "| column | category | reason |", "| --- | --- | --- |"]
    for entry in leakage.get("banned_decisions", []):
        lines.append(f"| `{entry['column']}` | {entry['category']} | {entry['reason']} |")
    lines += ["", f"Kept features ({len(leakage.get('feature_columns', []))}): {', '.join(f'`{c}`' for c in leakage.get('feature_columns', []))}.",
              "The split is grouped on `coarse_group_key` (reservation-event key over agency/group bookings, falling back to the 24-field `fine_group_key` for direct bookings), so neither exact twins nor sibling rooms straddle train and holdout.", ""]

    lines += ["## 4. Feature engineering and preprocessing", "",
              f"24 raw pre-booking columns -> {len(spec.get('engineered', {}).get('numeric', []))} numeric + {len(spec.get('engineered', {}).get('categorical', []))} categorical engineered features.",
              "`Agent` is a categorical ID, never numeric.",
              "- `native_cat` (LightGBM): median imputation + missing indicator + per-fold rare-category grouping (`Missing` separate from `__OTHER__`) to pandas category dtype, native categorical splits.",
              "- `tree_target_enc` (RandomForest): median imputation + indicator, coarse-group-aware 5-fold target encoding + frequency encoding for high cardinality, one-hot for low cardinality.",
              "- `linear_neural` (LogReg, MLP): signed log1p + robust scaling for skewed numerics, standard scaling elsewhere, coarse-group-aware 5-fold target + frequency encoding, one-hot.",
              "- `linear_unsupervised` (PCA, LDA): purely unsupervised (zero target encoding) signed log1p + robust/standard scaling + per-fold rare-category grouping + one-hot.", ""]

    lines += ["## 5. Four model families and Optuna optimization", "",
              "| family | model | trials | best CV ROC-AUC | best params |", "| --- | --- | ---: | ---: | --- |"]
    for family, payload in tuning.items():
        if payload:
            lines.append(f"| {family} | {payload.get('base_variant')} | {payload.get('n_trials_completed')} | {payload.get('best_value'):.4f} | `{json.dumps(payload.get('best_params'))[:180]}` |")
        else:
            lines.append(f"| {family} | - | - | - | not run |")
    lines += ["", "Search: TPE sampler, 5-fold StratifiedGroupKFold on train.csv only, scoring ROC-AUC.", ""]

    lines += ["## 6. Paired baseline vs tuned (3 seeds x 5 folds)", "",
              "| family | baseline | tuned | baseline mean | tuned mean | delta | delta std | fold wins |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in paired:
        if row["status"] != "ok":
            lines.append(f"| {row['family']} | {row['baseline']} | {row['tuned']} | - | - | - | - | not run |")
        else:
            lines.append(f"| {row['family']} | {row['baseline']} | {row['tuned']} | {row['baseline_mean']:.4f} | {row['tuned_mean']:.4f} | {row['delta_mean']:+.4f} | {row['delta_std']:.4f} | {row['wins']}/{row['folds']} |")
    lines.append("")

    lines += ["## 7. PCA and LDA study (leakage-free)", ""]
    if dimreduce:
        lines += [f"PCA retained {dimreduce.get('retained_n_components')} components for 95% variance (fitted per training fold).",
                  f"LDA top features: {', '.join(f'`{name}`' for name, _ in dimreduce.get('lda_top_features', [])[:8])}.", ""]
        if comparison_csv.exists():
            lines += ["| representation | model | n_features | row ROC-AUC | block ROC-AUC | singleton ROC-AUC | PR-AUC |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
            for row in csv.DictReader(comparison_csv.open(encoding="utf-8")):
                lines.append(
                    f"| {row['representation']} | {row['model']} | {row['n_features']} | "
                    f"{float(row['row_weighted_roc_auc_mean']):.4f} ± {float(row['row_weighted_roc_auc_std']):.4f} | "
                    f"{float(row['block_uniform_roc_auc_mean']):.4f} | "
                    f"{float(row['singleton_roc_auc_mean']):.4f} | "
                    f"{float(row['row_weighted_pr_auc_mean']):.4f} |"
                )
            lines.append("")
    else:
        lines += ["Not run yet.", ""]

    lines += ["## 8. Calibration and threshold optimization", ""]
    if calibration:
        lines += ["| model | Brier | Log-loss | ECE (10 bins) |", "| --- | ---: | ---: | ---: |"]
        for name, row in calibration.items():
            lines.append(f"| {name} | {row['brier']:.4f} | {row['log_loss']:.4f} | {row['ece_10']:.4f} |")
        lines.append("")
    if sweep_json:
        lines += [f"Champion `{sweep_json.get('variant')}` best-F1 threshold: **{sweep_json.get('best_f1_threshold')}**. Full cost table in `threshold_sweep.md`.", ""]

    lines += ["## 9. Champion, final holdout audit and served pipeline", ""]
    if audit:
        m05 = audit.get("metrics_at_0_5", {})
        mt = audit.get("metrics_at_tuned_threshold", {})
        lines += [f"Champion: `{audit.get('variant')}` (selected on dev CV only).", "",
                  "| metric | @0.50 | @tuned |", "| --- | ---: | ---: |"]
        for metric in ("roc_auc", "pr_auc", "f1", "brier", "log_loss", "accuracy", "precision", "recall"):
            lines.append(f"| {metric} | {fmt(m05.get(metric))} | {fmt(mt.get(metric))} |")
        lines += ["", f"Confusion matrix @tuned: {audit.get('confusion_matrix')}.",
                  "Top permutation importances: "
                  + ", ".join(
                      f"`{row['feature']}` ({row['importance_mean']:+.4f})"
                      for row in audit.get("top_permutation_importance", [])[:5]
                  ) + ".", ""]
    else:
        lines += ["Final holdout audit not run yet.", ""]
    if served:
        lines += ["Served artifacts:", ""]
        for name, entry in served.get("models", {}).items():
            lines += [f"- `{entry.get('artifact')}` - algorithm `{entry.get('algorithm')}`, threshold {entry.get('threshold')}, sha256 `{str(entry.get('sha256'))[:12]}...`"]
        lines.append("")

    lines += ["## 10. Limitations and reproduction", "",
              "- Public honest time-split results on this dataset are ~0.83-0.85 ROC-AUC vs 0.88-0.96 on random splits; this work uses a grouped random split, so the locked holdout is the fairest single number we have.",
              "- Prior tabular foundation models on CPU were impractical (TabPFN capped at 5k rows, TabICLv2 hours per fold); they are out of scope for the 4-family benchmark.",
              "- `.joblib` artifacts stay local for the live demo and are excluded from the submission ZIP.", "",
              "```sh",
              "python classification/data.py prepare --input F:/Notes/Projects/BUILD_ARTIFACT/cse382-hotel-ml/data/H2.csv --outdir data/processed --target IsCanceled",
              "python classification/run.py matrix --family linear --family bagging --family boosting --family neural --seeds 42,7,2026",
              "python classification/run.py tune",
              "python classification/run.py dimreduce",
              "python classification/run.py dedup-ablation",
              "python classification/run.py sweep --champion <champion>",
              "python classification/serve.py train --data data/processed/train.csv --variant <champion>",
              "python classification/run.py audit --confirm-final --variant <champion> --threshold <tuned>",
              "```", ""]
    return "\n".join(lines)


def cmd_write_report(args) -> int:
    results = Path(args.results)
    data_dir = Path(args.data_dir)
    artifacts = Path(args.artifacts_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report(results, data_dir, artifacts), encoding="utf-8")
    print(f"report -> {out}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="report.py", description="Leaderboard, compare-all and final report writer.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("leaderboard", help="Rank experiment trials and flag failed or missing trials.")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--top", type=int, default=20)
    p.set_defaults(func=cmd_leaderboard)

    p = sub.add_parser("compare", help="Compare every model result across results directories.")
    p.add_argument("--results-dir", action="append", default=[])
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--metric", choices=tuple(HIGHER_IS_BETTER), default="roc_auc")
    p.add_argument("--include-skipped", action="store_true")
    p.add_argument("--allow-mixed-data", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("write-report", help="Write CLASSIFICATION-REPORT.md from on-disk outputs.")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--artifacts-dir", default=str(ARTIFACT_DIR))
    p.add_argument("--out", default=str(ROOT / "classification" / "CLASSIFICATION-REPORT.md"))
    p.set_defaults(func=cmd_write_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
