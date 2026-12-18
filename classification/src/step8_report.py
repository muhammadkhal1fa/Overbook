"""Write CLASSIFICATION-REPORT.md from the files on disk.

    python classification/report.py write-report

Reads the development results in ``classification/experiments/results/taskb``,
the prepared data in ``data/processed``, and the served artifact manifest in
``classification/artifacts``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.src.step3_features import (
    ENGINEERED_CATEGORICAL_COLUMNS,
    ENGINEERED_NUMERIC_COLUMNS,
    MODEL_CATEGORICAL_COLUMNS,
    MODEL_NUMERIC_COLUMNS,
)
from classification.src.step4_models import VARIANT_NAMES
from classification.src.step1_schema import PREBOOKING_COLUMNS

RESULTS = ROOT / "classification" / "experiments" / "results" / "taskb"
DATA_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "classification" / "artifacts"
DEFAULT_OUT = ROOT / "classification" / "docs" / "PIPELINE-REPORT.md"

# Plain-English explanation of each engineered feature, for the report table.
FEATURE_NOTES = {
    "TotalNights": "StaysInWeekendNights + StaysInWeekNights (length of stay)",
    "TotalStayCost": "ADR x TotalNights (total room cost of the booking)",
    "ArrivalMonthSin": "sin of arrival month (December and January are neighbours)",
    "ArrivalMonthCos": "cos of arrival month",
    "ArrivalDayOfWeek": (
        "Day of week of arrival (Mon..Sun) derived from ArrivalDateYear/Month/DayOfMonth; "
        "ArrivalDateYear itself is excluded from model inputs."
    ),
    "Agent_MarketSegment": "Agent + MarketSegment combined into one category",
}

DIMREDUCE_MODELS = ("logreg_baseline", "rf_baseline", "lgbm_baseline", "xgboost_baseline")

FAMILIES = ("logreg", "rf", "lgbm", "xgboost")
FAMILY_LABELS = {
    "logreg": "LogisticRegression",
    "rf": "RandomForestClassifier",
    "lgbm": "LGBMClassifier",
    "xgboost": "XGBClassifier",
}


def load_json(path: Path, default=None):
    """Safely load a JSON file at ``path``, returning ``default`` if missing or invalid.

    Expects a ``Path`` and an optional fallback value ``default`` (defaults to ``None``).
    Returns the decoded JSON value, or ``default`` on missing file or ``JSONDecodeError``.
    """
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def load_trials(results: Path) -> list[dict[str, Any]]:
    """Load all valid JSON-lines trial records from ``results / 'trials.jsonl'``.

    Expects the task results directory ``results``. Skips blank lines and malformed
    JSON lines. Returns a list of trial record dicts (empty list if the file is absent).
    """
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


def fmt(value: Any, missing: str = "-") -> str:
    """Format a metric value as a 4-decimal string for Markdown report tables.

    Accepts any ``value`` and a fallback string ``missing``. Returns ``missing`` for
    ``None``, ``NaN``, or ``inf`` floats; returns ``f"{value:.4f}"`` for finite floats
    and ``str(value)`` for other types.
    """
    if value is None:
        return missing
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return missing
        return f"{value:.4f}"
    return str(value)


def _extract_cm(record: dict[str, Any], metrics: dict[str, Any]) -> tuple[int, int, int, int] | None:
    """Extract ``(tn, fp, fn, tp)`` confusion-matrix counts from a trial record or metrics dict.

    Checks ``record['confusion_matrix']`` and ``metrics`` for either lowercase/uppercase
    dict keys, a 2x2 nested sequence, or flat ``tn/fp/fn/tp`` entries in ``metrics``.
    Returns a 4-tuple of ints, or ``None`` if no confusion matrix is stored.
    """
    cm = record.get("confusion_matrix")
    if cm is None:
        cm = metrics.get("confusion_matrix")
    if isinstance(cm, dict):
        if all(k in cm for k in ("tn", "fp", "fn", "tp")):
            return int(cm["tn"]), int(cm["fp"]), int(cm["fn"]), int(cm["tp"])
        if all(k in cm for k in ("TN", "FP", "FN", "TP")):
            return int(cm["TN"]), int(cm["FP"]), int(cm["FN"]), int(cm["TP"])
    if isinstance(cm, (list, tuple)) and len(cm) == 2 and all(
        isinstance(row, (list, tuple)) and len(row) == 2 for row in cm
    ):
        return int(cm[0][0]), int(cm[0][1]), int(cm[1][0]), int(cm[1][1])
    if all(k in metrics for k in ("tn", "fp", "fn", "tp")):
        return int(metrics["tn"]), int(metrics["fp"]), int(metrics["fn"]), int(metrics["tp"])
    return None


def variant_comparison_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate successful CV trials per variant across all seeds and folds.

    Expects ``records`` loaded from ``trials.jsonl``. Filters to ``status == "ok"`` rows,
    averages finite evaluation metrics and wall times per variant, and sums any available
    confusion matrices into ``"tn/fp/fn/tp"``. Returns a list of per-variant summary
    dicts ordered by ``VARIANT_NAMES`` followed by any additional variants.

    Invariant: summarizes development CV trials only.
    """
    metric_keys = ("roc_auc", "pr_auc", "f1", "accuracy", "precision", "recall", "brier", "log_loss")
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        if record.get("status") != "ok" or not isinstance(record.get("metrics"), dict):
            continue
        variant = record.get("variant")
        if variant:
            grouped.setdefault(str(variant), []).append(record)

    extra_variants = sorted(
        {str(r["variant"]) for r in records if r.get("variant") and str(r["variant"]) not in VARIANT_NAMES}
    )
    variants = list(VARIANT_NAMES) + extra_variants
    rows: list[dict[str, Any]] = []
    for variant in variants:
        ok_records = grouped.get(variant, [])
        row: dict[str, Any] = {"variant": variant}
        for key in metric_keys:
            vals = []
            for rec in ok_records:
                val = rec["metrics"].get(key)
                if val is None:
                    continue
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                if not math.isnan(fval) and not math.isinf(fval):
                    vals.append(fval)
            row[key] = statistics.fmean(vals) if vals else None

        cm_tuples = [cm for rec in ok_records if (cm := _extract_cm(rec, rec["metrics"])) is not None]
        if cm_tuples:
            tn = sum(c[0] for c in cm_tuples)
            fp = sum(c[1] for c in cm_tuples)
            fn = sum(c[2] for c in cm_tuples)
            tp = sum(c[3] for c in cm_tuples)
            row["confusion_matrix"] = f"{tn}/{fp}/{fn}/{tp}"
        else:
            row["confusion_matrix"] = None

        walls = []
        for rec in ok_records:
            w = rec.get("wall_s")
            if w is None:
                continue
            try:
                fw = float(w)
            except (TypeError, ValueError):
                continue
            if not math.isnan(fw) and not math.isinf(fw):
                walls.append(fw)
        row["wall_s"] = statistics.fmean(walls) if walls else None
        rows.append(row)
    return rows


def load_dimreduce_comparison(results: Path, summary: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Load the raw vs. PCA vs. LDA comparison rows from disk or fallback summary JSON.

    Reads ``results / "dimreduce" / "dimreduce_comparison.csv"`` if present and non-empty,
    otherwise falls back to ``summary["comparison"]``. Returns a list of row dicts (or
    ``[]`` if dimensionality reduction has not been run).
    """
    csv_path = results / "dimreduce" / "dimreduce_comparison.csv"
    if csv_path.exists():
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            if rows:
                return rows
        except OSError:
            pass
    if isinstance(summary, dict) and isinstance(summary.get("comparison"), list):
        return summary["comparison"]
    return []


def paired_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare each model family's tuned variant against its baseline on matched folds.

    Expects ``records`` from ``trials.jsonl`` and pairs baseline vs. tuned runs sharing
    the same ``(seed, fold)`` key. Returns a list of per-family dicts containing mean
    ROC-AUC for baseline and tuned, mean and std of fold deltas, win count, and status
    (``"ok"`` or ``"not run"``).

    Invariant: pairs strictly on identical development CV splits so comparisons are apples-to-apples.
    """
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
    """Assemble the complete ``CLASSIFICATION-REPORT.md`` document from saved artifacts.

    Reads data preparation, leakage, and holdout lock metadata from ``data_dir``; Optuna,
    CV matrix, dimensionality reduction, calibration/sweep, and final audit outputs from
    ``results``; and served artifact metadata from ``artifacts``. Returns the full
    Markdown report as a string.

    Invariant: reports development CV experiments (Sections 5-7) separately from the
    locked single-use holdout audit (Section 8).
    """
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

    banned = leakage.get("banned_columns", [])
    lines += [
        "## 3. Leakage audit",
        "",
        "Banned columns (recorded after the booking, or giving away the answer): "
        + ", ".join(f"`{column}`" for column in banned)
        + ".",
        "",
        f"Kept features ({len(leakage.get('feature_columns', []))}): "
        + ", ".join(f"`{column}`" for column in leakage.get("feature_columns", []))
        + ".",
        "",
        "### Leakage classification & audit notes (CSE382 Section 16)",
        "",
        "**Direct leaks (dropped in `schema.BANNED`):**",
        "- `ReservationStatus`: Post-outcome stay/cancellation status (`Canceled`, `Check-Out`, `No-Show`); directly encodes the target `IsCanceled`.",
        "- `ReservationStatusDate`: Date when the final reservation status was recorded; reveals both the outcome and its timing.",
        "",
        "**Post-booking & PMS-artifact leaks (dropped in `schema.BANNED`):**",
        "- `AssignedRoomType`: Final room type assigned at check-in or allocation, which can reflect post-booking upgrades or check-in events.",
        "- `BookingChanges`: Cumulative count of modifications made over the reservation's lifetime after initial booking.",
        "- `DaysInWaitingList`: Days spent on a waitlist between initial hold and confirmation (post-submission PMS workflow state).",
        "- Also banned in `schema.BANNED`: `ArrivalDateWeekNumber` (calendar mismatch in 53.8% of rows), `Company` (95% missing ID replaced by `IsCompany`), `IsCanceled` (target), and `SourceRowNumber` (row-order identifier).",
        "",
        "**Indirect, temporal, and PMS-artifact risks in pre-booking fields:**",
        "- `RequiredCarParkingSpaces`: Frequently updated at check-in or pre-arrival in PMS exports; non-zero values correlate near-deterministically with non-cancellation and act as a late-stage PMS artifact.",
        "- `DepositType`: `Non Refund` vs. `No Deposit` / `Refundable` reflects hotel payment/policy regimes and batch posting rules that strongly separate cancellation rates.",
        "- `TotalOfSpecialRequests`: Can be appended by guests or staff after booking; higher counts strongly signal engaged guests who rarely cancel.",
        "- `Country`: High-cardinality origin proxy that can encode channel/agent batching and historical regime shifts.",
        "- `PreviousCancellations`, `IsRepeatedGuest`, `PreviousBookingsNotCanceled`: Cumulative customer-history counters in the PMS snapshot; if a guest books multiple times inside the dataset window, snapshot totals can reflect concurrent/future activity (indirect temporal leakage) rather than true point-in-time history.",
        "- `ArrivalDateYear`: Excluded from model inputs (used only to derive `ArrivalDayOfWeek`) because future deployment years are unseen and calendar year memorizes historical regime shifts rather than generalizable behaviour.",
        "- `ADR` (Average Daily Rate): Retained as a valid pre-booking feature because the quoted nightly rate is known when the guest clicks Book Now (impossible PMS glitches `ADR < 0` or `ADR > 1000` are dropped, while `ADR == 0` complimentary/package bookings are kept).",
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
        "Six engineered features: two booking totals (`TotalNights`, `TotalStayCost`), "
        "month-on-a-circle seasonality (`ArrivalMonthSin`, `ArrivalMonthCos`), arrival day of week "
        "(`ArrivalDayOfWeek`), and one category pairing (`Agent_MarketSegment`) so the linear model "
        "can learn interactions. `ArrivalDateYear` is used only to derive `ArrivalDayOfWeek` and is "
        "excluded from model features.",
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

    full_rows = variant_comparison_table(records)
    lines += [
        "### Full model comparison (all 8 variants)",
        "",
        "| Variant | ROC-AUC | PR-AUC | F1 | Accuracy | Precision | Recall | Brier | Log Loss | Confusion Matrix (TN/FP/FN/TP) | Train Time (wall_s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for row in full_rows:
        wall_str = f"{row['wall_s']:.2f}" if row["wall_s"] is not None else "—"
        cm_str = row["confusion_matrix"] if row["confusion_matrix"] is not None else "—"
        lines.append(
            f"| {row['variant']} | {fmt(row['roc_auc'], '—')} | {fmt(row['pr_auc'], '—')} | "
            f"{fmt(row['f1'], '—')} | {fmt(row['accuracy'], '—')} | {fmt(row['precision'], '—')} | "
            f"{fmt(row['recall'], '—')} | {fmt(row['brier'], '—')} | {fmt(row['log_loss'], '—')} | "
            f"{cm_str} | {wall_str} |"
        )
    lines.append("")

    dim_summary = load_json(results / "dimreduce" / "dimreduce_summary.json")
    dim_rows = load_dimreduce_comparison(results, dim_summary)
    lines += ["### PCA & LDA dimensionality reduction", ""]
    if not dim_summary and not dim_rows:
        lines += ["Dimensionality reduction (PCA & LDA) not run yet.", ""]
    else:
        if isinstance(dim_summary, dict):
            retained = dim_summary.get("retained_n_components")
            target_var = dim_summary.get("cumulative_target", 0.95)
            try:
                target_pct = f"{float(target_var) * 100:.0f}%"
            except (TypeError, ValueError):
                target_pct = "95%"
            retained_str = str(retained) if retained is not None else "—"
            lines += [
                f"PCA explained-variance summary: `retained_n_components` = **{retained_str}** "
                f"for {target_pct} cumulative variance.",
                "",
            ]
        if dim_rows:
            by_model_cond: dict[tuple[str, str], dict[str, Any]] = {}
            seen_models: list[str] = []
            for r in dim_rows:
                model_name = str(r.get("model", ""))
                cond = str(r.get("condition", ""))
                if model_name and model_name not in seen_models:
                    seen_models.append(model_name)
                if model_name and cond:
                    by_model_cond[(model_name, cond)] = r
            models_to_show = list(DIMREDUCE_MODELS) + [m for m in seen_models if m not in DIMREDUCE_MODELS]

            def _cell_float(model_name: str, cond: str, field: str) -> str:
                """Format a numeric metric ``field`` for ``(model_name, cond)`` or return ``"—"`` if absent."""
                entry = by_model_cond.get((model_name, cond))
                if not entry:
                    return "—"
                val = entry.get(field)
                if val is None or val == "":
                    return "—"
                try:
                    return fmt(float(val), "—")
                except (TypeError, ValueError):
                    return "—"

            def _cell_int(model_name: str, cond: str, field: str) -> str:
                """Format an integer count ``field`` for ``(model_name, cond)`` or return ``"—"`` if absent."""
                entry = by_model_cond.get((model_name, cond))
                if not entry:
                    return "—"
                val = entry.get(field)
                if val is None or val == "":
                    return "—"
                try:
                    return str(int(float(val)))
                except (TypeError, ValueError):
                    return "—"

            lines += [
                "| Model | Original (`raw`) ROC-AUC | PCA ROC-AUC | LDA ROC-AUC | Original (`raw`) PR-AUC | PCA PR-AUC | LDA PR-AUC | Features (raw / PCA / LDA) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
            for model_name in models_to_show:
                feats = (
                    f"{_cell_int(model_name, 'raw', 'n_features')} / "
                    f"{_cell_int(model_name, 'pca', 'n_features')} / "
                    f"{_cell_int(model_name, 'lda', 'n_features')}"
                )
                lines.append(
                    f"| {model_name} | "
                    f"{_cell_float(model_name, 'raw', 'row_weighted_roc_auc_mean')} | "
                    f"{_cell_float(model_name, 'pca', 'row_weighted_roc_auc_mean')} | "
                    f"{_cell_float(model_name, 'lda', 'row_weighted_roc_auc_mean')} | "
                    f"{_cell_float(model_name, 'raw', 'row_weighted_pr_auc_mean')} | "
                    f"{_cell_float(model_name, 'pca', 'row_weighted_pr_auc_mean')} | "
                    f"{_cell_float(model_name, 'lda', 'row_weighted_pr_auc_mean')} | "
                    f"{feats} |"
                )
            lines.append("")
        else:
            lines += ["Comparison table (`dimreduce_comparison.csv`) not available.", ""]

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
    """CLI handler that renders and writes ``CLASSIFICATION-REPORT.md`` to ``args.out``.

    Expects parsed CLI ``args`` (``results``, ``data_dir``, ``artifacts_dir``, ``out``).
    Calls ``render_report``, ensures parent directories exist, writes the file, and
    returns exit code ``0``.
    """
    results = Path(args.results)
    data_dir = Path(args.data_dir)
    artifacts = Path(args.artifacts_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report(results, data_dir, artifacts), encoding="utf-8")
    print(f"report -> {out}")
    return 0


def main(argv=None) -> int:
    """Parse CLI arguments for ``report.py`` and run the ``write-report`` subcommand.

    Optionally accepts an argument list ``argv`` (defaults to ``sys.argv``). Returns the
    integer exit code from the selected subcommand handler.
    """
    parser = argparse.ArgumentParser(prog="report.py", description="Write the final classification report.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("write-report", help="Write CLASSIFICATION-REPORT.md from on-disk outputs.")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--artifacts-dir", default=str(ARTIFACT_DIR))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.set_defaults(func=cmd_write_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
