"""Train, save, load and serve the cancellation classifier.

    python classification/serve.py train --data data/processed/train.csv --variant lgbm_tuned
    python classification/serve.py predict --json '{"LeadTime": 30, ...}'
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.data import sha256_file
from classification.models import VARIANT_NAMES, build_pipeline
from classification.run import block_bootstrap_ci, compute_all_views
from classification.schema import PREBOOKING_COLUMNS, TARGET, assert_no_leakage, coarse_group_key, fine_group_key

SEED = 42
DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"


def tune_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    best_t, best_score = 0.5, -1.0
    for threshold in np.round(np.linspace(0.05, 0.95, 91), 4):
        score = float(f1_score(y_true, (proba >= threshold).astype(int), zero_division=0))
        if score > best_score + 1e-12:
            best_t, best_score = float(threshold), score
        elif abs(score - best_score) <= 1e-12 and abs(float(threshold) - 0.5) < abs(best_t - 0.5):
            best_t = float(threshold)
    if best_score <= 0.0:
        return 0.5, 0.0
    return best_t, best_score


def classification_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, proba)),
        "log_loss": float(log_loss(y_true, np.clip(proba, 1e-12, 1 - 1e-12), labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train_classification(
    data_path,
    seed: int = SEED,
    variant: str = "lgbm_tuned",
    out_dir=None,
    save: bool = True,
    threshold: float | None = None,
) -> dict[str, Any]:
    source = Path(data_path)
    frame = pd.read_csv(source)
    missing = [column for column in PREBOOKING_COLUMNS + [TARGET] if column not in frame.columns]
    if missing:
        raise ValueError(f"{source} is not a prepared train.csv; missing: {missing}")
    assert_no_leakage([column for column in frame.columns if column != TARGET])

    X = frame[PREBOOKING_COLUMNS]
    y = frame[TARGET].to_numpy(dtype=int)

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(frame), dtype=float)
    for train_idx, val_idx in splitter.split(X, y, coarse_group_key(frame)):
        fold_pipeline = build_pipeline(variant, seed=seed)
        fold_pipeline.fit(X.iloc[train_idx], y[train_idx])
        oof[val_idx] = fold_pipeline.predict_proba(X.iloc[val_idx])[:, 1]
    oof_threshold, oof_best_f1 = tune_threshold(y, oof)
    chosen_threshold = float(oof_threshold if threshold is None else threshold)
    fine_keys = fine_group_key(frame)
    views = compute_all_views(y, oof, fine_keys, chosen_threshold)
    cv_metrics = views["row_weighted"]
    cv_metrics["best_f1"] = float(oof_best_f1)
    cv_metrics["views"] = {name: value for name, value in views.items() if name != "row_weighted"}
    cv_metrics["block_bootstrap_ci"] = block_bootstrap_ci(y, oof, fine_keys, coarse_group_key(frame))

    pipeline = build_pipeline(variant, seed=seed)
    pipeline.fit(X, y)

    result: dict[str, Any] = {
        "task": "classification",
        "target": TARGET,
        "model": variant,
        "algorithm": type(pipeline.named_steps["model"]).__name__,
        "seed": seed,
        "rows": int(len(frame)),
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

    digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    manifest = {
        "task": "classification",
        "target": TARGET,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": {
            name: {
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
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return artifact_path


def load_artifact(path) -> dict[str, Any]:
    artifact = joblib.load(Path(path))
    if artifact.get("task") != "classification":
        raise ValueError(f"not a classification artifact: {path}")
    return artifact


def predict_cancel(artifact, rows, threshold: float | None = None) -> list[dict[str, Any]]:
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
    rows = json.loads(args.json) if args.json else pd.read_csv(args.input)
    print(json.dumps(predict_cancel(args.artifact, rows, threshold=args.threshold), indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="serve.py", description="Train, save and serve the H2 cancellation classifier.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="Train on data/processed/train.csv and save the artifact + manifest.")
    p.add_argument("--data", default=str(ROOT / "data" / "processed" / "train.csv"))
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out-dir", default=str(DEFAULT_ARTIFACT_DIR))
    p.add_argument("--variant", choices=list(VARIANT_NAMES), default="lgbm_tuned")
    p.add_argument("--threshold", type=float, default=None, help="Optional fixed decision threshold (defaults to OOF F1-optimal).")
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="Score bookings with the saved classifier. Never retrains.")
    p.add_argument("--artifact", default=str(DEFAULT_ARTIFACT_DIR / "lgbm_tuned.joblib"))
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", help="CSV with the 24 pre-booking fields.")
    group.add_argument("--json", help="One booking as a JSON object with the 24 pre-booking fields.")
    p.add_argument("--threshold", type=float, default=None)
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
