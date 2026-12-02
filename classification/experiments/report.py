from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

DEFAULT_OUT = Path(__file__).resolve().parent / "results"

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


def load_jsonl(path: Path) -> list[dict[str, Any]]:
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
        if math.isnan(value):
            return "-"
        return f"{value:.4f}"
    return str(value)


def aggregate(records: list[dict[str, Any]], manifest: dict[str, Any]) -> list[dict[str, Any]]:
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


def write_markdown(path: Path, rows: list[dict[str, Any]], records: list[dict[str, Any]], manifest: dict[str, Any]) -> None:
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rank experiment trials by ROC-AUC and flag failed or missing trials.")
    parser.add_argument("--results", default=str(DEFAULT_OUT), help="Experiment results directory.")
    parser.add_argument("--top", type=int, default=20, help="Print this many top rows to stdout.")
    args = parser.parse_args(argv)

    out = Path(args.results)
    jsonl_path = out / "trials.jsonl"
    manifest_path = out / "matrix_manifest.json"
    records = load_jsonl(jsonl_path)
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not records and not manifest:
        print(f"BLOCKED: no results found in {out}; run run_matrix.py first")
        return 1

    rows = aggregate(records, manifest)
    write_csv(out / "leaderboard.csv", rows, COLUMNS)
    write_markdown(out / "leaderboard.md", rows, records, manifest)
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


if __name__ == "__main__":
    sys.exit(main())
