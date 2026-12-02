from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from classification.experiments.models import (
    BANNED_COLUMNS,
    FEATURES,
    TARGET,
    build_pipeline,
)
from classification.experiments.run_matrix import compute_metrics

DEFAULT_OUT = Path(__file__).resolve().parent / "results"
DEFAULT_DEV = ROOT / "data" / "processed" / "train.csv"
DEFAULT_HOLDOUT = ROOT / "data" / "processed" / "holdout.csv"
DEFAULT_LOCK = ROOT / "data" / "processed" / "holdout.lock.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_leader(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"leaderboard not found: {path}; run report.py first")
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") == "OK":
                return row
    raise RuntimeError("no OK-ranked variant in leaderboard; only a complete variant may be audited")


def save_curves(y_true: np.ndarray, proba: np.ndarray, out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    artifacts = []
    fpr, tpr, _ = roc_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label="model")
    ax.plot([0, 1], [0, 1], linestyle="--", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Holdout ROC")
    ax.legend()
    roc_path = out / "holdout_roc.png"
    fig.savefig(roc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(str(roc_path))

    precision, recall, _ = precision_recall_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(recall, precision, label="model")
    ax.axhline(y_true.mean(), linestyle="--", label="prevalence")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Holdout PR")
    ax.legend()
    pr_path = out / "holdout_pr.png"
    fig.savefig(pr_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(str(pr_path))
    return artifacts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Single final holdout audit of the best complete variant. Never run during model selection."
    )
    parser.add_argument("--confirm-final", action="store_true", help="Required acknowledgement that this is the one final audit.")
    parser.add_argument("--results", default=str(DEFAULT_OUT), help="Experiment results directory.")
    parser.add_argument("--data", default=str(DEFAULT_DEV), help="Development CSV from the cleaning pipeline.")
    parser.add_argument("--holdout", default=str(DEFAULT_HOLDOUT), help="Locked 20%% holdout CSV from the cleaning pipeline.")
    parser.add_argument("--lock", default=str(DEFAULT_LOCK), help="Holdout lock JSON from split_data.py.")
    parser.add_argument("--target", default=TARGET, help="Label column name.")
    parser.add_argument("--seed", type=int, default=42, help="Seed used to build the winning pipeline.")
    parser.add_argument("--n-repeats", type=int, default=5, help="Permutation-importance repeats.")
    args = parser.parse_args(argv)

    if not args.confirm_final:
        print("REFUSED: final holdout audit requires --confirm-final. Selection must be finished first.")
        return 2

    out = Path(args.results)
    audit_dir = out / "final_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    dev_path = Path(args.data)
    holdout_path = Path(args.holdout)
    lock_path = Path(args.lock)
    for path in (dev_path, holdout_path, lock_path, out / "leaderboard.csv"):
        if not path.exists():
            print(f"BLOCKED: required file missing: {path}")
            return 1

    for path in (dev_path, holdout_path):
        frame_columns = pd.read_csv(path, nrows=0).columns
        leaked = sorted(set(FEATURES) & BANNED_COLUMNS)
        if leaked:
            print(f"BLOCKED: leakage firewall violation in selected features for {path}: {leaked}")
            return 1
        missing = [column for column in FEATURES + [args.target] if column not in frame_columns]
        if missing:
            print(f"BLOCKED: columns missing from {path}: {missing}")
            return 1

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    current_hash = sha256_file(holdout_path)
    expected_hash = str(lock.get("holdout_sha256", ""))
    if lock.get("status") != "LOCKED" or current_hash != expected_hash:
        print(f"BLOCKED: holdout lock mismatch (expected {expected_hash[:12]}, found {current_hash[:12]})")
        return 1

    leader = load_leader(out / "leaderboard.csv")
    variant = str(leader["variant"])
    dev = pd.read_csv(dev_path)
    holdout = pd.read_csv(holdout_path)
    y_dev = dev[args.target].to_numpy(dtype=int)
    y_hold = holdout[args.target].to_numpy(dtype=int)
    X_dev = dev[FEATURES].copy()
    X_hold = holdout[FEATURES].copy()

    from sklearn.inspection import permutation_importance

    pipeline = build_pipeline(variant, seed=args.seed)
    pipeline.fit(X_dev, y_dev)
    proba = pipeline.predict_proba(X_hold)[:, 1]
    metrics = compute_metrics(y_hold, proba)
    matrix = confusion_matrix(y_hold, (proba >= 0.5).astype(int), labels=[0, 1])
    report = classification_report(y_hold, (proba >= 0.5).astype(int), output_dict=True, zero_division=0)
    artifacts = save_curves(y_hold, proba, audit_dir)

    importance = permutation_importance(
        pipeline,
        X_hold,
        y_hold,
        scoring="roc_auc",
        n_repeats=max(1, args.n_repeats),
        random_state=args.seed,
        n_jobs=1,
    )
    importance_rows = []
    for index, feature in enumerate(FEATURES):
        importance_rows.append(
            {
                "feature": feature,
                "importance_mean": float(importance.importances_mean[index]),
                "importance_std": float(importance.importances_std[index]),
            }
        )
    importance_rows.sort(key=lambda row: row["importance_mean"], reverse=True)
    importance_path = audit_dir / "permutation_importance.csv"
    with importance_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("feature", "importance_mean", "importance_std"))
        writer.writeheader()
        writer.writerows(importance_rows)
    artifacts.append(str(importance_path))

    audit = {
        "status": "final_audit_complete",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "confirm_final": True,
        "variant": variant,
        "leaderboard_roc_auc_mean": leader.get("roc_auc_mean"),
        "seed": args.seed,
        "threshold": 0.5,
        "dev_rows": int(len(dev)),
        "holdout_rows": int(len(holdout)),
        "dev_sha256": sha256_file(dev_path),
        "holdout_sha256": current_hash,
        "lock_verified": True,
        "metrics": metrics,
        "confusion_matrix": {
            "tn": int(matrix[0][0]),
            "fp": int(matrix[0][1]),
            "fn": int(matrix[1][0]),
            "tp": int(matrix[1][1]),
        },
        "classification_report": report,
        "top_permutation_importance": importance_rows[:10],
        "artifacts": artifacts,
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    audit_path = audit_dir / "final_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({key: audit[key] for key in ("status", "variant", "metrics", "confusion_matrix", "lock_verified")}, indent=2))
    print(f"audit -> {audit_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
