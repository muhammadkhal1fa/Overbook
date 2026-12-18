"""Single-use locked holdout evaluation and diagnostic plot generation stage."""
from __future__ import annotations

import csv
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from classification.src.step1_schema import PREBOOKING_COLUMNS, TARGET, assert_no_leakage, coarse_group_key, fine_group_key
from classification.src.step2_data import sha256_file
from classification.src.step4_models import build_pipeline
from classification.src.step5.metrics import block_bootstrap_ci, compute_all_views


def save_curves(y_true: np.ndarray, proba: np.ndarray, out: Path, threshold: float) -> list[str]:
    """Plot and save holdout ROC, precision-recall, and confusion-matrix figures.

    Expects binary labels ``y_true``, predicted probabilities ``proba``, output directory
    ``out``, and decision cutoff ``threshold``. Saves ``holdout_roc.png``,
    ``holdout_pr.png``, and ``holdout_confusion.png`` and returns their file paths.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_curve, roc_curve

    artifacts = []
    fpr, tpr, _ = roc_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label="model")
    ax.plot([0, 1], [0, 1], linestyle="--", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Holdout ROC")
    ax.legend()
    path = out / "holdout_roc.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(str(path))

    precision, recall, _ = precision_recall_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(recall, precision, label="model")
    ax.axhline(y_true.mean(), linestyle="--", label="prevalence")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Holdout PR")
    ax.legend()
    path = out / "holdout_pr.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(str(path))

    matrix = confusion_matrix(y_true, (proba >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay(matrix, display_labels=["not canceled", "canceled"]).plot(ax=ax, colorbar=False)
    ax.set_title(f"Holdout confusion @ {threshold:.2f}")
    path = out / "holdout_confusion.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(str(path))
    return artifacts


def cmd_audit(args) -> int:
    """Run the single, final evaluation of the chosen champion on the locked holdout split.

    Expects CLI ``args`` (``confirm_final``, ``force_overwrite``, ``results``, ``data``,
    ``holdout``, ``lock``, ``variant``, ``threshold``, ``seed``, ``n_repeats``). Fits
    ``args.variant`` once on full development data, scores ``args.holdout``, evaluates
    metrics at ``0.5`` and ``args.threshold``, computes block-bootstrap CIs, saves curves
    and permutation importances, and writes ``final_audit/final_audit.json``. Returns
    ``0`` on success, ``1`` on missing files/variant or lock mismatch, or ``2`` if refused.

    Invariant: enforces single-use holdout governance — requires ``--confirm-final``,
    verifies ``holdout.lock.json`` (``LOCKED`` + SHA-256), enforces ``assert_no_leakage``,
    and refuses to overwrite an existing ``final_audit.json`` without ``--force-overwrite``.
    """
    if not args.confirm_final:
        print("REFUSED: final holdout audit requires --confirm-final. Selection must be finished first.")
        return 2
    out = Path(args.results)
    audit_dir = out / "final_audit"
    audit_path = audit_dir / "final_audit.json"
    if audit_path.exists() and not args.force_overwrite:
        print(f"REFUSED: {audit_path} already exists; the holdout has already been read. Pass --force-overwrite to re-read.")
        return 2

    dev_path = Path(args.data)
    holdout_path = Path(args.holdout)
    lock_path = Path(args.lock)
    for path in (dev_path, holdout_path, lock_path):
        if not path.exists():
            print(f"BLOCKED: required file missing: {path}")
            return 1

    # Verify the holdout file is still locked and unmodified before reading any holdout labels.
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    current_hash = sha256_file(holdout_path)
    if lock.get("status") != "LOCKED" or current_hash != str(lock.get("holdout_sha256", "")):
        print(
            f"BLOCKED: holdout lock mismatch (expected {str(lock.get('holdout_sha256', ''))[:12]}, "
            f"found {current_hash[:12]})"
        )
        return 1

    dev = pd.read_csv(dev_path)
    holdout = pd.read_csv(holdout_path)
    assert_no_leakage([column for column in dev.columns if column != TARGET])
    assert_no_leakage([column for column in holdout.columns if column != TARGET])

    variant = args.variant
    if variant is None:
        print("BLOCKED: --variant is required (choose the champion from the development results)")
        return 1

    # Fit the chosen champion once on all development rows and score the locked holdout once.
    y_dev = dev[TARGET].to_numpy(dtype=int)
    y_hold = holdout[TARGET].to_numpy(dtype=int)
    pipeline = build_pipeline(variant, seed=args.seed)
    pipeline.fit(dev[PREBOOKING_COLUMNS], y_dev)
    proba = pipeline.predict_proba(holdout[PREBOOKING_COLUMNS])[:, 1]

    fine_hold = fine_group_key(holdout)
    coarse_hold = coarse_group_key(holdout)
    audit_dir.mkdir(parents=True, exist_ok=True)
    threshold = float(args.threshold)
    views_at_05 = compute_all_views(y_hold, proba, fine_hold, threshold=0.5)
    views_at_tuned = compute_all_views(y_hold, proba, fine_hold, threshold=threshold)
    bootstrap = block_bootstrap_ci(y_hold, proba, fine_hold, coarse_hold)
    metrics_at_05 = views_at_05["row_weighted"]
    metrics_at_tuned = views_at_tuned["row_weighted"]
    artifacts = save_curves(y_hold, proba, audit_dir, threshold)

    from sklearn.inspection import permutation_importance

    importance = permutation_importance(
        pipeline,
        holdout[PREBOOKING_COLUMNS],
        y_hold,
        scoring="roc_auc",
        n_repeats=max(1, args.n_repeats),
        random_state=args.seed,
        n_jobs=1,
    )
    # Raw column names only, because feature engineering happens inside the pipeline.
    importance_rows = sorted(
        [
            {
                "feature": feature,
                "importance_mean": float(importance.importances_mean[index]),
                "importance_std": float(importance.importances_std[index]),
            }
            for index, feature in enumerate(PREBOOKING_COLUMNS)
        ],
        key=lambda row: row["importance_mean"],
        reverse=True,
    )
    importance_path = audit_dir / "permutation_importance.csv"
    with importance_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("feature", "importance_mean", "importance_std"))
        writer.writeheader()
        writer.writerows(importance_rows)
    artifacts.append(str(importance_path))

    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(y_hold, (proba >= threshold).astype(int), labels=[0, 1])
    matrix_05 = confusion_matrix(y_hold, (proba >= 0.5).astype(int), labels=[0, 1])
    audit = {
        "status": "final_audit_complete",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "confirm_final": True,
        "variant": variant,
        "seed": args.seed,
        "threshold": threshold,
        "dev_rows": len(dev),
        "holdout_rows": len(holdout),
        "dev_sha256": sha256_file(dev_path),
        "holdout_sha256": current_hash,
        "lock_verified": True,
        "metrics_at_0_5": metrics_at_05,
        "metrics_at_tuned_threshold": metrics_at_tuned,
        "views_at_0_5": views_at_05,
        "views_at_tuned_threshold": views_at_tuned,
        "block_bootstrap_ci": bootstrap,
        "confusion_matrix": {
            "tn": int(matrix[0][0]),
            "fp": int(matrix[0][1]),
            "fn": int(matrix[1][0]),
            "tp": int(matrix[1][1]),
        },
        "confusion_matrix_at_0_5": {
            "tn": int(matrix_05[0][0]),
            "fp": int(matrix_05[0][1]),
            "fn": int(matrix_05[1][0]),
            "tp": int(matrix_05[1][1]),
        },
        "top_permutation_importance": importance_rows[:10],
        "artifacts": artifacts,
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    audit_path.write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    summary = {
        key: audit[key]
        for key in (
            "status",
            "variant",
            "metrics_at_0_5",
            "metrics_at_tuned_threshold",
            "confusion_matrix",
            "lock_verified",
        )
    }
    print(json.dumps(summary, indent=2))
    print(f"audit -> {audit_path}")
    return 0
