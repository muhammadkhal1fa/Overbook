# Train, save, load and serve the cancellation classifier.
#
# python classification/serve.py train --data data/processed/train.csv --variant lgbm_tuned
# python classification/serve.py predict --json '{"LeadTime": 30, ...}'
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.src.step2_data import sha256_file
from classification.src.step4_models import DIMREDUCE_VARIANTS, VARIANT_NAMES, build_pipeline
from classification.src.step5_experiments import block_bootstrap_ci, compute_all_views, find_f1_threshold
from classification.src.step1_schema import PREBOOKING_COLUMNS, TARGET, assert_no_leakage, coarse_group_key, fine_group_key

SEED = 42
DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"


def train_classification(
    data_path,
    seed: int = SEED,
    variant: str = "lgbm_tuned",
    out_dir=None,
    save: bool = True,
    threshold: float | None = None,
) -> dict[str, Any]:
    # Train a cancellation classifier on development data and evaluate it via 5-fold CV.
    #
    # Reads ``data_path``, validates pre-booking columns and leakage rules, runs 5-fold
    # ``StratifiedGroupKFold`` grouped by coarse booker key to compute honest out-of-fold
    # metrics and the F1-optimal decision threshold (unless ``threshold`` is supplied),
    # then refits ``variant`` on all rows in ``data_path``. Optionally saves the artifact
    # and manifest to ``out_dir`` when ``save`` is True. Returns a dict with the fitted
    # ``pipeline``, chosen ``threshold``, ``cv_metrics``, and provenance metadata.
    #
    # Invariant: trains strictly on development rows (``train.csv``) and never reads holdout.
    source = Path(data_path)
    frame = pd.read_csv(source)
    missing = [column for column in PREBOOKING_COLUMNS + [TARGET] if column not in frame.columns]
    if missing:
        raise ValueError(f"{source} is not a prepared train.csv; missing: {missing}")
    assert_no_leakage([column for column in frame.columns if column != TARGET])

    X = frame[PREBOOKING_COLUMNS]
    y = frame[TARGET].to_numpy(dtype=int)

    # Generate out-of-fold probabilities on coarse-grouped CV splits for unbiased metrics and cutoff selection.
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(frame), dtype=float)
    for train_idx, val_idx in splitter.split(X, y, coarse_group_key(frame)):
        fold_pipeline = build_pipeline(variant, seed=seed)
        fold_pipeline.fit(X.iloc[train_idx], y[train_idx])
        oof[val_idx] = fold_pipeline.predict_proba(X.iloc[val_idx])[:, 1]
    oof_threshold, oof_best_f1 = find_f1_threshold(y, oof)
    chosen_threshold = float(oof_threshold if threshold is None else threshold)
    fine_keys = fine_group_key(frame)
    views = compute_all_views(y, oof, fine_keys, chosen_threshold)
    cv_metrics = views["row_weighted"]
    cv_metrics["best_f1"] = float(oof_best_f1)
    cv_metrics["views"] = {name: value for name, value in views.items() if name != "row_weighted"}
    cv_metrics["block_bootstrap_ci"] = block_bootstrap_ci(y, oof, fine_keys, coarse_group_key(frame))

    # Refit the final pipeline on the full development split using the selected variant and threshold.
    pipeline = build_pipeline(variant, seed=seed)
    pipeline.fit(X, y)

    result: dict[str, Any] = {
        "task": "classification",
        "target": TARGET,
        "model": variant,
        "algorithm": type(pipeline.named_steps["model"]).__name__,
        "seed": seed,
        "rows": len(frame),
        "feature_columns": PREBOOKING_COLUMNS,
        "threshold": chosen_threshold,
        "oof_best_f1": float(oof_best_f1),
        "cv_metrics": cv_metrics,
        "data_path": str(source),
        "data_sha256": sha256_file(source),
        "sklearn_version": sklearn.__version__,
        "pipeline": pipeline,
    }
    if save:
        result["artifact_path"] = str(save_artifact(result, out_dir=out_dir))
    return result


def save_artifact(result: dict[str, Any], out_dir=None) -> Path:
    # Serialize the trained pipeline and write its integrity manifest to disk.
    #
    # Saves ``result`` (pipeline, threshold, feature columns, and CV metrics) as a
    # compressed ``<model>.joblib`` file under ``out_dir`` (defaulting to
    # ``DEFAULT_ARTIFACT_DIR``), computes its SHA-256 digest, and writes ``manifest.json``
    # recording CV scores and checksums. Returns the ``Path`` to the saved ``.joblib`` file.
    out = Path(out_dir) if out_dir is not None else DEFAULT_ARTIFACT_DIR
    out.mkdir(parents=True, exist_ok=True)
    name = str(result["model"])
    artifact_path = out / f"{name}.joblib"

    payload = {
        "task": "classification",
        "target": TARGET,
        "model_name": name,
        "algorithm": result["algorithm"],
        "pipeline": result["pipeline"],
        "threshold": float(result["threshold"]),
        "feature_columns": PREBOOKING_COLUMNS,
        "seed": result["seed"],
        "sklearn_version": result["sklearn_version"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_sha256": result["data_sha256"],
        "cv_metrics": result["cv_metrics"],
    }
    joblib.dump(payload, artifact_path, compress=3)

    digest = sha256_file(artifact_path)
    manifest_path = out / "manifest.json"
    existing = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    models = dict(existing.get("models") or {})
    models[name] = {
        "artifact": artifact_path.name,
        "sha256": digest,
        "algorithm": result["algorithm"],
        "threshold": float(result["threshold"]),
        "features": len(PREBOOKING_COLUMNS),
        "rows": int(result["rows"]),
        "sklearn_version": result["sklearn_version"],
        "cv_roc_auc": result["cv_metrics"]["roc_auc"],
        "cv_f1": result["cv_metrics"]["f1"],
        "cv_brier": result["cv_metrics"]["brier"],
        "cv_log_loss": result["cv_metrics"]["log_loss"],
        "data_sha256": result["data_sha256"],
    }
    manifest = {
        "task": "classification",
        "target": TARGET,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": models,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return artifact_path


def load_artifact(path) -> dict[str, Any]:
    # Load a saved classification artifact from ``path`` and verify its task type.
    #
    # Expects a path to a ``.joblib`` file produced by ``save_artifact``. Returns the
    # unpacked artifact dictionary, raising ``ValueError`` if ``task`` is not
    # ``"classification"``.
    artifact = joblib.load(Path(path))
    if artifact.get("task") != "classification":
        raise ValueError(f"not a classification artifact: {path}")
    return artifact


def predict_cancel(artifact, rows, threshold: float | None = None) -> list[dict[str, Any]]:
    # Score one or more pre-booking rows with a trained cancellation artifact.
    #
    # Accepts either a loaded ``artifact`` dict or a file path, ``rows`` as a single dict
    # or table-like sequence/DataFrame of the 17 pre-booking fields, and an optional
    # override ``threshold`` (defaulting to the artifact's saved cutoff). Returns a list
    # of per-row dicts containing ``cancel_probability``, ``is_canceled_pred``,
    # ``threshold``, and ``model_name``.
    #
    # Invariant: inference-only; enforces ``assert_no_leakage`` and never retrains.
    art = load_artifact(artifact) if isinstance(artifact, (str, Path)) else artifact
    frame = pd.DataFrame([rows]) if isinstance(rows, dict) else pd.DataFrame(rows)
    assert_no_leakage(frame.columns)
    missing = [column for column in art["feature_columns"] if column not in frame.columns]
    if missing:
        raise ValueError(f"input is missing pre-booking field(s): {missing}")
    X = frame[art["feature_columns"]]
    proba = art["pipeline"].predict_proba(X)[:, 1]
    cut = float(art["threshold"] if threshold is None else threshold)
    return [
        {
            "cancel_probability": float(p),
            "is_canceled_pred": int(p >= cut),
            "threshold": cut,
            "model_name": art["model_name"],
        }
        for p in proba
    ]


def cmd_train(args):
    # Run the ``train`` CLI subcommand and print a JSON summary of the trained model.
    #
    # Expects parsed CLI ``args`` (``data``, ``seed``, ``variant``, ``out_dir``,
    # ``no_save``, ``threshold``). Calls ``train_classification`` and returns exit code ``0``.
    result = train_classification(
        args.data,
        args.seed,
        args.variant,
        args.out_dir,
        save=not args.no_save,
        threshold=args.threshold,
    )
    summary = {
        "task": result["task"],
        "model": result["model"],
        "algorithm": result["algorithm"],
        "rows": result["rows"],
        "threshold": result["threshold"],
        "cv_metrics": result["cv_metrics"],
        "artifact": result.get("artifact_path"),
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_predict(args):
    # Run the ``predict`` CLI subcommand on JSON or CSV booking input.
    #
    # Expects parsed CLI ``args`` (``artifact``, ``json`` or ``input``, ``threshold``).
    # Scores the rows via ``predict_cancel``, prints JSON predictions, and returns ``0``.
    rows = json.loads(args.json) if args.json else pd.read_csv(args.input)
    print(json.dumps(predict_cancel(args.artifact, rows, threshold=args.threshold), indent=2))
    return 0


def main(argv=None):
    # Parse CLI arguments for ``serve.py`` and dispatch to ``train`` or ``predict``.
    #
    # Optionally accepts an argument list ``argv`` (defaults to ``sys.argv``). Returns the
    # integer exit status from the selected subcommand handler.
    parser = argparse.ArgumentParser(prog="serve.py", description="Train, save and serve the H2 cancellation classifier.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="Train on data/processed/train.csv and save the artifact + manifest.")
    p.add_argument("--data", default=str(ROOT / "data" / "processed" / "train.csv"))
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out-dir", default=str(DEFAULT_ARTIFACT_DIR))
    p.add_argument("--variant", choices=list((*VARIANT_NAMES, *DIMREDUCE_VARIANTS)), default="lgbm_tuned")
    p.add_argument("--threshold", type=float, default=None, help="Optional fixed decision threshold (defaults to OOF F1-optimal).")
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="Score bookings with the saved classifier. Never retrains.")
    p.add_argument("--artifact", default=str(DEFAULT_ARTIFACT_DIR / "lgbm_tuned.joblib"))
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", help="CSV with the 17 pre-booking fields.")
    group.add_argument("--json", help="One booking as a JSON object with the 17 pre-booking fields.")
    p.add_argument("--threshold", type=float, default=None)
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
