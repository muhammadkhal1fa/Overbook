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

ROOT = Path(__file__).resolve().parents[2]
PRIMARY = Path(__file__).resolve().parent / "results"
OUT_DIR = PRIMARY / "compare"

METRIC_CHOICES = ("roc_auc", "pr_auc", "f1", "brier", "log_loss")
HIGHER_IS_BETTER = {"roc_auc": True, "pr_auc": True, "f1": True, "brier": False, "log_loss": False}
ALL_METRICS = ("roc_auc", "pr_auc", "f1", "brier", "log_loss")
STATUS_RANK = {"OK": 0, "INCOMPLETE": 1, "FAILED": 2, "SKIPPED": 3, "MISSING": 4}
CSV_COLUMNS = (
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


def load_jsonl(path: Path) -> tuple[list[dict[str, Any]], str | None]:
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


def aggregate(
    records: list[dict[str, Any]],
    metric: str,
) -> list[dict[str, Any]]:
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


def fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "-"
        return f"{value:.4f}"
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: fmt(row.get(column)) for column in CSV_COLUMNS})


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


def write_markdown(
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
        "| " + " | ".join(CSV_COLUMNS) + " |",
        "| " + " | ".join("---" for _ in CSV_COLUMNS) + " |",
    ]
    ranked = [row for row in rows if row["status"] == "OK"]
    if include_skipped:
        table_rows = rows[: top] if top and top > 0 else rows
    else:
        table_rows = ranked[: top] if top and top > 0 else ranked
    for row in table_rows:
        lines.append("| " + " | ".join(fmt(row.get(column)) for column in CSV_COLUMNS) + " |")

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


def write_readme(path: Path, metric: str, dirs: list[Path]) -> None:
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
python classification/experiments/compare.py
python classification/experiments/compare.py --metric pr_auc --top 10
python classification/experiments/compare.py --results-dir classification/experiments/results --results-dir classification/experiments/results/broad --json
python classification/experiments/compare.py --include-skipped
python -m pytest classification/experiments/tests/test_compare.py -q
```

## Default results directories

{resolved}

Any directory containing a `trials.jsonl` is loaded. Duplicate trial ids are deduped with the
earliest directory winning. A `trials.jsonl` that is mid-write is retried once, then reported as
unreadable instead of aborting the comparison.

## Outputs

- `leaderboard.csv` — every dev variant plus a separate holdout row.
- `leaderboard.md` — ranked dev table, flagged variants, and holdout audit.
- `summary.json` — machine-readable counts, per-variant detail, per-trial model artifacts, top 3.
- `plots/roc_auc_ranking.png` — ROC-AUC ranking bar chart.
- `plots/metric_heatmap.png` — metric heatmap by variant.
- `plots/walltime_vs_score.png` — wall time versus score scatter.
- `README.md` — this file.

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
    import numpy as np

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare every model result across all results directories into one leaderboard."
    )
    parser.add_argument("--results-dir", action="append", default=[], help="Results directory; repeatable. Defaults to the primary results dir plus any broad/verify dirs.")
    parser.add_argument("--top", type=int, default=20, help="Top rows to show in the dev table and stdout.")
    parser.add_argument("--metric", choices=METRIC_CHOICES, default="roc_auc", help="Ranking metric.")
    parser.add_argument("--include-skipped", action="store_true", help="Render skipped/failed variants as rows in the main dev table too.")
    parser.add_argument("--json", action="store_true", help="Print the summary JSON to stdout.")
    args = parser.parse_args(argv)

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
        loaded, error = load_jsonl(jsonl_path)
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

    rows = aggregate(records, args.metric)
    sort_rows(rows, args.metric)
    holdout = holdout_rows(load_holdout(existing_dirs))

    out_dir = Path(os.environ.get("COMPARE_OUT_DIR", str(OUT_DIR)))
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    all_rows = rows + holdout
    write_csv(out_dir / "leaderboard.csv", all_rows)
    write_markdown(out_dir / "leaderboard.md", rows, holdout, args.metric, args.top, args.include_skipped)
    summary = build_summary(args.metric, existing_dirs, unreadable, total_records, duplicates, rows, holdout)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    write_readme(out_dir / "README.md", args.metric, existing_dirs)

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


if __name__ == "__main__":
    sys.exit(main())