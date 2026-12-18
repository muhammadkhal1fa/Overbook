"""Out-of-fold calibration diagnostics and F1-optimal threshold sweep stage."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss

from classification.src.step5.metrics import (
    block_bootstrap_ci,
    expected_calibration_error,
    find_f1_threshold,
)


def load_predictions(results: Path, variant: str, seed: int) -> dict[str, Any]:
    """Load and concatenate all per-fold out-of-fold ``.npz`` predictions for one variant.

    Expects ``results`` directory, ``variant`` name, and ``seed``. Returns a dict with
    concatenated ``y_true``, ``proba``, ``folds`` count, and optional ``fine_keys`` and
    ``coarse_keys`` (or raises ``SystemExit`` if no matching files exist).
    """
    pattern = f"{variant}__seed{seed}__fold*.npz"
    files = sorted((results / "predictions").glob(pattern))
    if not files:
        raise SystemExit(f"BLOCKED: no prediction files matching {pattern} in {results / 'predictions'}")
    y_parts, p_parts, fine_parts, coarse_parts = [], [], [], []
    for path in files:
        with np.load(path) as data:
            y_parts.append(data["y_true"])
            p_parts.append(data["proba"])
            if "fine_keys" in data:
                fine_parts.append(data["fine_keys"])
            if "coarse_keys" in data:
                coarse_parts.append(data["coarse_keys"])
    return {
        "y_true": np.concatenate(y_parts),
        "proba": np.concatenate(p_parts),
        "folds": len(files),
        "fine_keys": np.concatenate(fine_parts) if fine_parts else None,
        "coarse_keys": np.concatenate(coarse_parts) if coarse_parts else None,
    }


def cmd_sweep(args) -> int:
    """Compute calibration diagnostics and sweep decision thresholds on OOF predictions.

    Expects CLI ``args`` (``results``, ``out``, ``variant``, ``champion``, ``seed``,
    ``bookings``). Scores Brier, log-loss, 10-bin ECE, and block-bootstrap CIs for the
    tuned variants, plots ``calibration_curve.png``, and sweeps thresholds ``0.10..0.90``
    plus the exact F1-optimal cutoff for ``args.champion``, writing ``calibration.json``,
    ``threshold_sweep.json``, and ``threshold_sweep.md``. Returns ``0``.

    Invariant: operates strictly on development out-of-fold predictions; holdout is untouched.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = Path(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    calibration = {}
    for variant in args.variant or [v for v in ("logreg_tuned", "rf_tuned", "lgbm_tuned", "xgboost_tuned")]:
        try:
            prediction = load_predictions(results, variant, args.seed)
        except SystemExit as exc:
            print(str(exc))
            continue
        y_true, proba = prediction["y_true"], prediction["proba"]
        entry = {
            "folds": prediction["folds"],
            "rows": len(y_true),
            "brier": float(brier_score_loss(y_true, proba)),
            "log_loss": float(log_loss(y_true, np.clip(proba, 1e-12, 1 - 1e-12), labels=[0, 1])),
            "ece_10": expected_calibration_error(y_true, proba, bins=10),
        }
        if prediction["fine_keys"] is not None and prediction["coarse_keys"] is not None:
            entry["block_bootstrap_ci"] = block_bootstrap_ci(
                y_true, proba, prediction["fine_keys"], prediction["coarse_keys"]
            )
        calibration[variant] = entry
    (out / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")

    # Reliability diagram: average predicted probability vs observed rate per bucket.
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect")
    for variant in calibration:
        prediction = load_predictions(results, variant, args.seed)
        y_true, proba = prediction["y_true"], prediction["proba"]
        edges = np.linspace(0.0, 1.0, 11)
        index = np.clip(np.digitize(proba, edges[1:-1]), 0, 9)
        xs, ys = [], []
        for bucket in range(10):
            mask = index == bucket
            if mask.any():
                xs.append(float(proba[mask].mean()))
                ys.append(float(y_true[mask].mean()))
        ax.plot(xs, ys, marker="o", label=variant)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed cancellation rate")
    ax.set_title("Calibration (dev out-of-fold)")
    ax.legend(fontsize=7)
    fig.savefig(out / "calibration_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Sweep thresholds on the champion's dev OOF predictions, scaling counts to args.bookings.
    champion = args.champion or (args.variant[0] if args.variant else "lgbm_tuned")
    prediction = load_predictions(results, champion, args.seed)
    y_true, proba, folds = prediction["y_true"], prediction["proba"], prediction["folds"]
    thresholds = [round(t, 2) for t in np.arange(0.10, 0.9001, 0.05)]
    scale = args.bookings / len(y_true)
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
        row = {
            "threshold": threshold,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "caught_per_10k": round(tp * scale, 1),
            "missed_per_10k": round(fn * scale, 1),
            "false_alarms_per_10k": round(fp * scale, 1),
            "flagged_per_10k": round((tp + fp) * scale, 1),
        }
        for label, fn_weight, fp_weight in (("cost_1_2", 1.0, 2.0), ("cost_1_3", 1.0, 3.0)):
            row[label] = round((fn_weight * fn + fp_weight * fp) * scale, 1)
        rows.append(row)
    exact_thr, exact_f1 = find_f1_threshold(y_true, proba)
    best_f1 = max(rows, key=lambda row: row["f1"])
    payload = {
        "results_dir": str(results),
        "variant": champion,
        "seed": args.seed,
        "folds": folds,
        "rows": len(y_true),
        "bookings": args.bookings,
        "best_f1_threshold": round(float(exact_thr), 6),
        "best_f1_exact": round(float(exact_f1), 6),
        "best_f1_grid_threshold": best_f1["threshold"],
        "table": rows,
    }
    (out / "threshold_sweep.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Threshold sweep (development OOF)",
        "",
        f"Variant `{champion}`, seed {args.seed}, {folds} folds, {len(y_true)} rows, scaled to {args.bookings:,} bookings.",
        f"Exact OOF F1-optimal threshold: **{exact_thr:.4f}** (F1={exact_f1:.4f}); best 0.05-grid point: **{best_f1['threshold']:.2f}** (F1={best_f1['f1']:.4f}).",
        "",
        "| thr | precision | recall | F1 | flagged/10k | caught/10k | missed/10k | false alarms/10k | cost FN:FP=1:2 | cost FN:FP=1:3 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['threshold']:.2f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | "
            f"{row['flagged_per_10k']:.0f} | {row['caught_per_10k']:.0f} | {row['missed_per_10k']:.0f} | "
            f"{row['false_alarms_per_10k']:.0f} | {row['cost_1_2']:.0f} | {row['cost_1_3']:.0f} |"
        )
    (out / "threshold_sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"calibration -> {out / 'calibration.json'}")
    print(f"sweep        -> {out / 'threshold_sweep.md'}")
    return 0
