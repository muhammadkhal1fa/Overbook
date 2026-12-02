from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "next_steps"


def load_trials(results: Path) -> list[dict[str, Any]]:
    path = results / "trials.jsonl"
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def best_variant(records: list[dict[str, Any]]) -> str:
    by_variant: dict[str, list[float]] = {}
    for record in records:
        if record.get("status") == "ok" and isinstance(record.get("metrics"), dict):
            by_variant.setdefault(record["variant"], []).append(float(record["metrics"]["roc_auc"]))
    if not by_variant:
        raise SystemExit("BLOCKED: no successful trials in trials.jsonl")
    return max(by_variant.items(), key=lambda item: statistics.fmean(item[1]))[0]


def load_predictions(results: Path, variant: str, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    pattern = f"{variant}__seed{seed}__fold*.npz"
    files = sorted((results / "predictions").glob(pattern))
    if not files:
        raise SystemExit(f"BLOCKED: no prediction files matching {pattern} in {results / 'predictions'}")
    y_parts = []
    p_parts = []
    for path in files:
        with np.load(path) as data:
            y_parts.append(data["y_true"])
            p_parts.append(data["proba"])
    return np.concatenate(y_parts), np.concatenate(p_parts), len(files)


def sweep(y_true: np.ndarray, proba: np.ndarray, thresholds: list[float], bookings: int) -> list[dict[str, Any]]:
    scale = bookings / len(y_true)
    positives = int(y_true.sum())
    rows = []
    for threshold in thresholds:
        pred = (proba >= threshold).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "threshold": threshold,
                "predicted_positive_rate": float(pred.mean()),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "caught_per_10k": round(tp * scale, 1),
                "missed_per_10k": round(fn * scale, 1),
                "false_alarms_per_10k": round(fp * scale, 1),
                "flagged_per_10k": round((tp + fp) * scale, 1),
                "actual_cancellations_per_10k": round(positives * scale, 1),
            }
        )
    return rows


def render_markdown(variant: str, seed: int, folds: int, rows: list[dict[str, Any]], bookings: int, y_true: np.ndarray) -> str:
    lines = [
        "# Decision threshold sweep (development data only)",
        "",
        f"Variant `{variant}`, seed {seed}, {folds} out-of-fold prediction sets covering all {len(y_true)} development rows.",
        f"Business view scales the development confusion matrix to {bookings:,} bookings "
        f"(base cancellation rate {y_true.mean():.4f}, i.e. {rows[0]['actual_cancellations_per_10k']:.0f} cancellations per {bookings:,}).",
        "",
        "| threshold | precision | recall | F1 | flagged / 10k | caught / 10k | missed / 10k | false alarms / 10k |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['threshold']:.1f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | "
            f"{row['flagged_per_10k']:.0f} | {row['caught_per_10k']:.0f} | {row['missed_per_10k']:.0f} | "
            f"{row['false_alarms_per_10k']:.0f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sweep decision thresholds on development out-of-fold predictions only.")
    parser.add_argument("--results", default=str(DEFAULT_OUT))
    parser.add_argument("--variant", action="append", default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--thresholds", default="0.3,0.4,0.5,0.6,0.7")
    parser.add_argument("--bookings", type=int, default=10000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    results = Path(args.results)
    records = load_trials(results)
    thresholds = [float(value) for value in args.thresholds.split(",") if value.strip()]
    variants = args.variant or [best_variant(records)]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "results_dir": str(results),
        "seed": args.seed,
        "thresholds": thresholds,
        "bookings": args.bookings,
        "variants": {},
    }
    sections = []
    for variant in variants:
        y_true, proba, folds = load_predictions(results, variant, args.seed)
        rows = sweep(y_true, proba, thresholds, args.bookings)
        payload["variants"][variant] = {"folds": folds, "rows": int(len(y_true)), "table": rows}
        sections.append(render_markdown(variant, args.seed, folds, rows, args.bookings, y_true))
        print(f"== {variant} (folds={folds}, rows={len(y_true)}) ==")
        print(f"{'thr':>4} {'prec':>7} {'recall':>7} {'f1':>7} {'caught':>8} {'missed':>8} {'false':>8}")
        for row in rows:
            print(
                f"{row['threshold']:>4.1f} {row['precision']:>7.4f} {row['recall']:>7.4f} {row['f1']:>7.4f} "
                f"{row['caught_per_10k']:>8.0f} {row['missed_per_10k']:>8.0f} {row['false_alarms_per_10k']:>8.0f}"
            )

    markdown_path = out / "threshold_sweep.md"
    json_path = out / "threshold_sweep.json"
    markdown_path.write_text("\n".join(sections), encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"markdown -> {markdown_path}")
    print(f"json     -> {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
