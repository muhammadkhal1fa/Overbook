# Export the frozen Task B champion into the web app's model folder.
#
# The app never trains: it reads ``application/models/classification/registry.json`` and
# loads the joblib pipeline it points to. This script puts everything there:
#
#   lgbm_tuned.joblib      copy of the trained pipeline (feature engineering + preprocessing + model)
#   input_schema.json      the 17 pre-booking columns, their types, allowed values and defaults
#   registry.json          the model list the app reads (metrics, threshold, file name)
#   training_rows.npy      one fingerprint per training booking, so the app can say
#                          whether an uploaded booking was seen during training
#
# It uses only files that already exist: the artifact manifest written by
# ``classification/serve.py train`` and the development split ``data/processed/train.csv``.
# Nothing is tuned, refitted or decided here.
#
# Run from the repository root:
#
#   python classification/export.py
#   python classification/export.py --variant lgbm_tuned --threshold 0.366686
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIT = PROJECT / "classification" / "artifacts" / "final_audit.json"
HOLDOUT_METRIC_KEYS = (
    "roc_auc",
    "pr_auc",
    "f1",
    "brier",
    "log_loss",
    "accuracy",
    "precision",
    "recall",
)
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "application"))

from classification.src.step2_data import sha256_file  # noqa: E402
from classification.src.step1_schema import (  # noqa: E402
    PREBOOKING_COLUMNS,
    RAW_CATEGORICAL_PREBOOKING,
    RAW_NUMERIC_PREBOOKING,
    TARGET,
)

REGISTRY_ORDER = (
    "lgbm_tuned",
    "lgbm_baseline",
    "xgboost_tuned",
    "xgboost_baseline",
    "rf_tuned",
    "rf_baseline",
    "logreg_tuned",
    "logreg_baseline",
    "lgbm_pca",
    "lgbm_lda",
)

DISPLAY = {
    "logreg_baseline": ("Logistic Regression", "Baseline", "linear"),
    "logreg_tuned": ("Logistic Regression", "Tuned", "linear"),
    "rf_baseline": ("Random Forest", "Baseline", "forest"),
    "rf_tuned": ("Random Forest", "Tuned", "forest"),
    "lgbm_baseline": ("LightGBM", "Baseline", "boosting"),
    "lgbm_tuned": ("LightGBM", "Tuned", "boosting"),
    "xgboost_baseline": ("XGBoost", "Baseline", "boosting"),
    "xgboost_tuned": ("XGBoost", "Tuned", "boosting"),
    "lgbm_pca": ("LightGBM + PCA (95% var)", "PCA", "boosting"),
    "lgbm_lda": ("LightGBM + LDA (1D)", "LDA", "boosting"),
}


def input_schema(train: pd.DataFrame) -> dict:
    # Build the web app's input schema from development training rows only.
    #
    # Inspects ``RAW_NUMERIC_PREBOOKING`` (min, max, median default, missing count) and
    # ``RAW_CATEGORICAL_PREBOOKING`` (allowed values, frequency counts, mode default) on
    # ``train``. Returns a JSON-serializable schema dictionary for ``input_schema.json``.
    #
    # Invariant: learned solely from ``train.csv`` so holdout values never leak into defaults.
    columns = {}
    for column in RAW_NUMERIC_PREBOOKING:
        values = pd.to_numeric(train[column], errors="coerce")
        columns[column] = {
            "kind": "number",
            "min": float(values.min()),
            "max": float(values.max()),
            "default": float(values.median()),
            "missing": int(values.isna().sum()),
        }
    for column in RAW_CATEGORICAL_PREBOOKING:
        values = train[column].astype("string").fillna("Missing").astype(str)
        counts = values.value_counts()
        columns[column] = {
            "kind": "category",
            "values": [str(v) for v in counts.index],
            "counts": [int(c) for c in counts],
            "default": str(counts.index[0]),
        }
    columns["Agent"]["note"] = "'Missing' = booked without a travel agent (NULL in H2.csv)"
    return {
        "task": "classification",
        "target": TARGET,
        "positive": "canceled",
        "features": list(PREBOOKING_COLUMNS),
        "source": f"development split only: {len(train):,} bookings",
        "columns": columns,
    }


def load_holdout_metrics(audit_path: Path | None, variant: str | None = None) -> tuple[dict, str]:
    # Read locked-holdout evaluation metrics from ``final_audit.json`` when available.
    #
    # Expects ``audit_path`` pointing to the single-use final audit JSON (or ``None``) and
    # optional ``variant`` identifier. Returns ``(metrics_dict, "locked_holdout")`` only
    # when ``audit_path`` exists, ``variant`` is ``None`` or matches ``audit["variant"]``,
    # and ``metrics_at_tuned_threshold`` is present. Returns ``({"status": "cv_only"}, "cv_only")``
    # when ``audit_path`` exists for a different champion variant, or
    # ``({"status": "pending_final_audit"}, "pending_final_audit")`` when no audit file exists.
    #
    # Invariant: keeps locked holdout test scores strictly separate from CV scores.
    if audit_path is not None and audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if variant is not None and audit.get("variant") != variant:
            return {"status": "cv_only"}, "cv_only"
        metrics = audit.get("metrics_at_tuned_threshold")
        if isinstance(metrics, dict) and metrics:
            return {k: metrics[k] for k in HOLDOUT_METRIC_KEYS if k in metrics}, "locked_holdout"
    return {"status": "pending_final_audit"}, "pending_final_audit"


def registry_entry(
    variant: str,
    info: dict,
    threshold: float,
    pr_auc: float | None = None,
    audit_path: Path | None = DEFAULT_AUDIT,
) -> dict:
    # Build one model-card entry for the web app's ``registry.json``.
    #
    # Combines the manifest metadata ``info`` for ``variant``, the selected decision
    # ``threshold``, optional ``pr_auc``, and optional locked-holdout metrics loaded from
    # ``audit_path``. Returns the complete dictionary expected by the application backend.
    #
    # Invariant: stores honest CV metrics under ``cv`` and locked holdout metrics under
    # ``test`` without mixing them, noting that ``threshold`` came from OOF CV only.
    name, label, family = DISPLAY.get(variant, (variant, "Tuned", "boosting"))
    cv = {
        "roc_auc": info.get("cv_roc_auc"),
        "f1": info.get("cv_f1"),
        "brier": info.get("cv_brier"),
        "log_loss": info.get("cv_log_loss"),
    }
    if pr_auc is not None:
        cv["pr_auc"] = pr_auc
    test, test_source = load_holdout_metrics(audit_path, variant=variant)
    return {
        "id": variant,
        "name": f"{name} ({label.lower()})",
        "variant": label,
        "family": family,
        "summary": "Predicts whether a booking will be canceled (Canceled or No-Show).",
        "algorithm": info.get("algorithm"),
        "file": f"{variant}.joblib",
        "default": variant == "lgbm_tuned",
        "threshold": threshold,
        "threshold_note": "chosen on out-of-fold training predictions to maximise F1; the test set was not used",
        "target": TARGET,
        "cv": cv,
        "test": test,
        "test_source": test_source,
        "validation": {"roc_auc": info.get("cv_roc_auc"), "f1": info.get("cv_f1")},
        "training_rows": int(info.get("rows") or 0),
        "features": int(info.get("features") or len(PREBOOKING_COLUMNS)),
        "sklearn_version": info.get("sklearn_version"),
        "data_sha256": info.get("data_sha256"),
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> None:
    # Export a frozen trained classifier artifact and metadata for the web application.
    #
    # Reads ``manifest.json`` in ``--artifact-dir``, verifies the artifact's SHA-256 hash,
    # copies the ``.joblib`` pipeline to ``--out``, writes ``input_schema.json`` and
    # ``registry.json``, and saves row fingerprints from ``--data`` to ``training_rows.npy``
    # so the app can flag rows seen during training. Returns ``None``.
    #
    # Invariant: exports frozen artifacts only — nothing is tuned, refitted, or decided here.
    parser = argparse.ArgumentParser(description="Export the trained Task B champion into the app's model folder.")
    parser.add_argument("--artifact-dir", default=str(PROJECT / "classification" / "artifacts"))
    parser.add_argument("--data", default=str(PROJECT / "data" / "processed" / "train.csv"))
    parser.add_argument("--out", default=str(PROJECT / "application" / "models" / "classification"))
    parser.add_argument("--audit", default=str(DEFAULT_AUDIT), help="optional final_audit.json with locked holdout metrics")
    parser.add_argument("--variant", default=None, help="model id from the artifact manifest (default: first)")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--pr-auc", type=float, default=None, help="optional PR-AUC for the model card")
    args = parser.parse_args()

    artifact_dir, out_dir = Path(args.artifact_dir), Path(args.out)
    manifest = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    models = manifest.get("models") or {}
    if not models:
        sys.exit("No trained models in the artifact manifest. Run: python classification/serve.py train ...")
    variant = args.variant or next(iter(models))
    if variant not in models:
        sys.exit(f"'{variant}' is not in the manifest. Trained models: {', '.join(models)}")
    info = models[variant]
    source = artifact_dir / info["artifact"]
    if not source.exists():
        sys.exit(f"Artifact file is missing: {source}")

    # Verify SHA-256 before copying so the exported pipeline matches the recorded manifest exactly.
    expected = info.get("sha256")
    if expected and sha256_file(source) != expected:
        sys.exit("Artifact SHA-256 does not match the manifest; refusing to export a different model.")

    train = pd.read_csv(args.data)
    missing = [c for c in PREBOOKING_COLUMNS if c not in train.columns]
    if missing:
        sys.exit(f"Training split is missing columns: {missing}")

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{variant}.joblib"
    shutil.copy2(source, target)

    schema = input_schema(train)
    (out_dir / "input_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    threshold = args.threshold
    if threshold is None:
        threshold = float(info.get("threshold") or 0.5)

    # Upsert the exported model entry, preserve lgbm_tuned as the sole default, and keep canonical ordering.
    audit_path = Path(args.audit) if args.audit else None
    entry = registry_entry(variant, info, threshold, args.pr_auc, audit_path=audit_path)
    registry_path = out_dir / "registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else []
    registry = [m for m in registry if m.get("id") != variant] + [entry]
    for model in registry:
        model["default"] = model.get("id") == "lgbm_tuned"
    order_rank = {name: idx for idx, name in enumerate(REGISTRY_ORDER)}
    registry.sort(key=lambda m: order_rank.get(m.get("id"), len(REGISTRY_ORDER)))
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    # Precompute hashes of development rows so the UI can detect training-set duplicates at inference time.
    from backend.core import predictor  # the app's own fingerprint function

    fingerprints = predictor.fingerprints("classification", train[list(PREBOOKING_COLUMNS)])
    np.save(out_dir / "training_rows.npy", fingerprints)

    print(f"exported {variant}: {target.name} ({target.stat().st_size / 1e6:.1f} MB)")
    print(f"  schema     {len(schema['features'])} features -> {out_dir / 'input_schema.json'}")
    print(f"  registry   threshold {threshold:.5f} -> {registry_path}")
    print(f"  training   {len(fingerprints):,} fingerprints -> {out_dir / 'training_rows.npy'}")


if __name__ == "__main__":
    main()
