"""Write CLASSIFICATION-REPORT.md from the files on disk.

    python classification/report.py write-report

Reads the development results in ``classification/experiments/results/taskb``,
the prepared data in ``data/processed``, and the served artifact manifest in
``classification/artifacts``.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.features import (
    ENGINEERED_CATEGORICAL_COLUMNS,
    ENGINEERED_NUMERIC_COLUMNS,
    MODEL_CATEGORICAL_COLUMNS,
    MODEL_NUMERIC_COLUMNS,
)
from classification.schema import PREBOOKING_COLUMNS

RESULTS = ROOT / "classification" / "experiments" / "results" / "taskb"
DATA_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "classification" / "artifacts"

# Plain-English explanation of each engineered feature, for the report table.
FEATURE_NOTES = {
    "TotalNights": "StaysInWeekendNights + StaysInWeekNights (length of stay)",
    "TotalStayCost": "ADR x TotalNights (total room cost of the booking)",
    "PriorCancelRate": "PreviousCancellations / (PreviousCancellations + PreviousBookingsNotCanceled)",
    "ArrivalMonthSin": "sin of arrival month (December and January are neighbours)",
    "ArrivalMonthCos": "cos of arrival month",
    "Agent_MarketSegment": "Agent + MarketSegment combined into one category",
    "Country_MarketSegment": "Country + MarketSegment combined into one category",
    "Deposit_MarketSegment": "DepositType + MarketSegment combined into one category",
}

FAMILIES = ("logreg", "rf", "lgbm", "xgboost")
FAMILY_LABELS = {
    "logreg": "LogisticRegression",
    "rf": "RandomForestClassifier",
    "lgbm": "LGBMClassifier",
    "xgboost": "XGBClassifier",
}


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def load_trials(results: Path) -> list[dict[str, Any]]:
    path = results / "trials.jsonl"
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "-"
        return f"{value:.4f}"
    return str(value)


def paired_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare each family's tuned variant against its baseline on matching seed/fold."""
    pairs = (
        ("logreg_baseline", "logreg_tuned"),
        ("rf_baseline", "rf_tuned"),
        ("lgbm_baseline", "lgbm_tuned"),
        ("xgboost_baseline", "xgboost_tuned"),
    )
    by_variant: dict[str, dict[tuple[int, int], float]] = {}
    for record in records:
        if record.get("status") != "ok" or not isinstance(record.get("metrics"), dict):
            continue
        key = (int(record.get("seed", 0)), int(record.get("fold", 0)))
        by_variant.setdefault(str(record["variant"]), {})[key] = float(record["metrics"]["roc_auc"])
    rows = []
    for baseline, tuned in pairs:
        family = baseline.split("_")[0]
        if baseline not in by_variant or tuned not in by_variant:
            rows.append({"family": family, "baseline": baseline, "tuned": tuned, "status": "not run"})
            continue
        common = sorted(set(by_variant[baseline]) & set(by_variant[tuned]))
        deltas = [by_variant[tuned][key] - by_variant[baseline][key] for key in common]
        rows.append(
            {
                "family": family,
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
    clean_report = load_json(data_dir / "clean_report.json", {})
    leakage = load_json(data_dir / "leakage_audit.json", {})
    lock = load_json(data_dir / "holdout.lock.json", {})
    spec = load_json(data_dir / "pipeline_spec.json", {})
    manifest = load_json(results / "matrix_manifest.json", {})
    records = load_trials(results)
    paired = paired_table(records)
    tuning = {family: load_json(results / "tuning" / f"{family}_optuna.json") for family in FAMILIES}
    calibration = load_json(results / "sweep" / "calibration.json", {})
    sweep = load_json(results / "sweep" / "threshold_sweep.json", {})
    audit = load_json(results / "final_audit" / "final_audit.json")
    served = load_json(artifacts / "manifest.json", {})

    lines = ["# CSE382 Task B - City Hotel (H2) Cancellation Classification", ""]

    lines += [
        "## 1. Problem framing and prediction point",
        "",
        "Binary classification of `IsCanceled` (Canceled + No-Show) for the City Hotel H2 dataset.",
        "Only information available when the guest clicks Book Now is used; anything recorded later is banned.",
        f"Prediction point: **{spec.get('prediction_point', 'the instant the guest clicks Book Now')}**.",
        "",
    ]

    glitch = clean_report.get("glitch_filter") or {}
    lines += [
        "## 2. Data understanding and split",
        "",
        f"- Raw rows: {clean_report.get('rows_raw', '?')}",
        f"- Impossible glitch rows dropped: {glitch.get('total_glitches_dropped', 0)} "
        f"(zero guests={glitch.get('zero_guests_dropped', 0)}, babies>4={glitch.get('anomalous_babies_dropped', 0)}, "
        f"ADR>1000={glitch.get('extreme_adr_dropped', 0)}, ADR<0={glitch.get('negative_adr_dropped', 0)})",
        f"- Valid room bookings kept: {clean_report.get('rows', '?')} "
        f"(fine groups={clean_report.get('fine_groups', '?')}, coarse groups={clean_report.get('coarse_groups', '?')})",
        f"- Cancellation rate: raw={clean_report.get('target_rate_raw', '?')} / "
        f"clean={clean_report.get('target_rate_clean', clean_report.get('target_rate_raw', '?'))}",
        f"- Train rows: {lock.get('rows_train', '?')} / locked holdout rows: {lock.get('rows_holdout', '?')}",
        f"- Cancellation rate: train={lock.get('positive_rate_train', '?')} / holdout={lock.get('positive_rate_holdout', '?')}",
        "- Split: 60,000-ish development rows and one held-out fold, grouped by coarse key so the same booker never "
        "appears in both parts. The holdout is read once, at the end.",
        "",
    ]

    lines += [
        "## 3. Leakage audit",
        "",
        "Columns that are only known after the booking (or would give away the answer) are removed:",
        "",
        "| column | category | reason |",
        "| --- | --- | --- |",
    ]
    for entry in leakage.get("banned_decisions", []):
        lines.append(f"| `{entry['column']}` | {entry['category']} | {entry['reason']} |")
    lines += [
        "",
        f"Kept features ({len(leakage.get('feature_columns', []))}): "
        + ", ".join(f"`{column}`" for column in leakage.get("feature_columns", []))
        + ".",
        "",
    ]

    lines += [
        "## 4. Features and preprocessing",
        "",
        f"Input: {len(PREBOOKING_COLUMNS)} raw pre-booking columns "
        f"({len(MODEL_NUMERIC_COLUMNS) - len(ENGINEERED_NUMERIC_COLUMNS)} numeric, "
        f"{len(MODEL_CATEGORICAL_COLUMNS) - len(ENGINEERED_CATEGORICAL_COLUMNS)} categorical).",
        f"Engineered: {len(ENGINEERED_NUMERIC_COLUMNS)} extra numeric features and "
        f"{len(ENGINEERED_CATEGORICAL_COLUMNS)} cross-category features, so the models see "
        f"{len(MODEL_NUMERIC_COLUMNS) + len(MODEL_CATEGORICAL_COLUMNS)} columns in total.",
        "",
        "| engineered feature | meaning |",
        "| --- | --- |",
    ]
    for feature in ENGINEERED_NUMERIC_COLUMNS + ENGINEERED_CATEGORICAL_COLUMNS:
        lines.append(f"| `{feature}` | {FEATURE_NOTES.get(feature, '')} |")
    lines += [
        "",
        "Eight engineered features: two booking totals, prior cancellation history, month-on-a-circle "
        "seasonality, and three category pairings so the linear model can learn interactions.",
        "",
        "Two preprocessing branches, both fitted inside each training fold only (no target encoding):",
        "",
        "- `native_cat` (LightGBM, XGBoost): median-impute numbers with missing indicators; group rare "
        "categories (`Missing` kept separate) and hand them to the tree model as pandas categories.",
        "- `scaled_ohe` (LogisticRegression, RandomForest): median-impute numbers; signed log1p + robust "
        "scaling for skewed money/duration columns; standard scaling for the rest; rare-category grouping "
        "then one-hot encoding.",
        "",
    ]

    lines += [
        "## 5. Four model families and Optuna tuning",
        "",
        "| family | model | preprocessing | trials completed | best CV ROC-AUC | best params |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    preprocessing_by_family = {"logreg": "scaled_ohe", "rf": "scaled_ohe", "lgbm": "native_cat", "xgboost": "native_cat"}
    for family in FAMILIES:
        payload = tuning.get(family)
        if payload:
            lines.append(
                f"| {family} | {FAMILY_LABELS[family]} | {preprocessing_by_family[family]} | "
                f"{payload.get('n_trials_completed')} | {payload.get('best_value'):.4f} | "
                f"`{json.dumps(payload.get('best_params'))[:160]}` |"
            )
        else:
            lines.append(
                f"| {family} | {FAMILY_LABELS[family]} | {preprocessing_by_family[family]} | - | - | not run |"
            )
    lines += [
        "",
        "Tuning ran on `train.csv` only with 5-fold StratifiedGroupKFold (same coarse groups held "
        "together), scored by mean out-of-fold ROC-AUC, using Optuna's TPE sampler and a median pruner.",
        "",
    ]

    lines += [
        "## 6. Baseline vs tuned (3 seeds x 5 folds on development data)",
    ]
    if manifest:
        seeds = manifest.get("seeds", "?")
        folds = manifest.get("folds", "?")
        lines += [f"Matrix: {manifest.get('rows', '?')} rows, seeds {seeds}, {folds} folds per seed.", ""]
    lines += [
        "| family | baseline | tuned | baseline mean ROC-AUC | tuned mean ROC-AUC | delta | delta std | fold wins |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in paired:
        if row["status"] != "ok":
            lines.append(f"| {row['family']} | {row['baseline']} | {row['tuned']} | - | - | - | - | not run |")
        else:
            lines.append(
                f"| {row['family']} | {row['baseline']} | {row['tuned']} | "
                f"{row['baseline_mean']:.4f} | {row['tuned_mean']:.4f} | "
                f"{row['delta_mean']:+.4f} | {row['delta_std']:.4f} | {row['wins']}/{row['folds']} |"
            )
    lines.append("")

    lines += ["## 7. Calibration and threshold optimization", ""]
    if calibration:
        lines += [
            "| model | Brier | log-loss | ECE (10 bins) |",
            "| --- | ---: | ---: | ---: |",
        ]
        for name, row in calibration.items():
            lines.append(f"| {name} | {row['brier']:.4f} | {row['log_loss']:.4f} | {row['ece_10']:.4f} |")
        lines.append("")
    if sweep:
        lines += [
            f"Champion `{sweep.get('variant')}`: best-F1 threshold **{sweep.get('best_f1_threshold')}** "
            f"(F1 {sweep.get('best_f1_exact')}). Full threshold table in `threshold_sweep.md`.",
            "",
        ]
    else:
        lines += ["Threshold sweep not run yet.", ""]

    lines += ["## 8. Champion, final holdout audit and served pipeline", ""]
    if audit:
        m05 = audit.get("metrics_at_0_5", {})
        mt = audit.get("metrics_at_tuned_threshold", {})
        lines += [
            f"Champion: `{audit.get('variant')}` (chosen using development folds only). "
            f"Holdout rows: {audit.get('holdout_rows')}, threshold: {audit.get('threshold')}.",
            "",
            "| metric | @0.50 | @tuned threshold |",
            "| --- | ---: | ---: |",
        ]
        for metric in ("roc_auc", "pr_auc", "f1", "brier", "log_loss", "accuracy", "precision", "recall"):
            lines.append(f"| {metric} | {fmt(m05.get(metric))} | {fmt(mt.get(metric))} |")
        lines += [
            "",
            f"Confusion matrix @tuned: {audit.get('confusion_matrix')}.",
            "Top permutation importances (raw input columns): "
            + ", ".join(
                f"`{row['feature']}` ({row['importance_mean']:+.4f})"
                for row in audit.get("top_permutation_importance", [])[:5]
            )
            + ".",
            "",
        ]
    else:
        lines += ["Final holdout audit not run yet.", ""]
    if served:
        lines += ["Served artifacts (in `classification/artifacts/`):", ""]
        for name, entry in served.get("models", {}).items():
            lines.append(
                f"- `{entry.get('artifact')}` - algorithm `{entry.get('algorithm')}`, "
                f"threshold {entry.get('threshold')}, sha256 `{str(entry.get('sha256'))[:12]}...`"
            )
        lines.append("")

    lines += [
        "## 9. Limitations and reproduction",
        "",
        "- This split is a grouped random split, which flatters scores compared with a true future-time split; "
        "treat the locked holdout number as the honest headline for this project.",
        "- The `.joblib` artifacts stay local for the live demo and are not part of the submitted code.",
        "",
        "```sh",
        "python classification/data.py prepare --input F:/Notes/Projects/BUILD_ARTIFACT/cse382-hotel-ml/data/H2.csv --outdir data/processed --target IsCanceled",
        "python classification/run.py tune",
        "python classification/run.py matrix --seeds 42,7,2026 --folds 5",
        "python classification/run.py sweep --champion <champion>",
        "python classification/serve.py train --variant <champion> --threshold <tuned>",
        "python classification/run.py audit --confirm-final --variant <champion> --threshold <tuned>",
        "python classification/report.py write-report",
        "```",
        "",
    ]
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
    parser = argparse.ArgumentParser(prog="report.py", description="Write the final classification report.")
    sub = parser.add_subparsers(dest="command", required=True)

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
