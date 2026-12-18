"""Dimensionality reduction comparison stage (raw scaled_ohe vs. PCA vs. LDA)."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from classification.src.step1_schema import PREBOOKING_COLUMNS, TARGET, coarse_group_key, fine_group_key
from classification.src.step2_data import sha256_file
from classification.src.step3_features import build_preprocessor
from classification.src.step4_models import build_model
from classification.src.step5.metrics import compute_all_views, load_dev

# Baseline variants compared under raw features, PCA and LDA in ``dimreduce``.
DIMREDUCE_MODELS = ("logreg_baseline", "rf_baseline", "lgbm_baseline", "xgboost_baseline")


def cmd_dimreduce(args) -> int:
    """Compare raw ``scaled_ohe`` features against PCA (95% variance) and LDA on baselines.

    Expects CLI ``args`` (``data``, ``out``, ``folds``, ``seed``, ``models``). Fits PCA
    and LDA strictly inside each ``StratifiedGroupKFold`` training fold on development
    data, writes ``pca-variance.csv``, ``pca-variance.png``, ``dimreduce_comparison.csv``,
    and ``dimreduce_summary.json``. Returns ``0``.

    Invariant: development data only; preprocessors and reducers never see validation rows.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import Pipeline

    data_path = Path(args.data)
    frame = load_dev(data_path)
    X = frame[PREBOOKING_COLUMNS].copy()
    y = frame[TARGET].to_numpy(dtype=int)
    groups = coarse_group_key(frame)
    fine_keys = fine_group_key(frame)
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_indices = list(splitter.split(X, y, groups))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # PCA variance curve: the reducer is fitted per training fold, never on validation rows.
    curves = []
    for train_idx, _ in fold_indices:
        Xt = np.asarray(build_preprocessor("scaled_ohe").fit_transform(X.iloc[train_idx]), dtype=float)
        pca = PCA(n_components=min(Xt.shape[0], Xt.shape[1]), random_state=args.seed)
        pca.fit(Xt)
        curves.append(np.cumsum(pca.explained_variance_ratio_))
    max_n = min(len(curve) for curve in curves)
    mean_curve = np.mean([curve[:max_n] for curve in curves], axis=0)
    grid = sorted({n for n in (5, 10, 20, 30, 50, 75, 100, 150, 200, 300) if n <= max_n} | {max_n})
    pca_rows = [
        {"n_components": n, "cumulative_variance": round(float(mean_curve[n - 1]), 6)}
        for n in grid
    ]
    retained = next((row["n_components"] for row in pca_rows if row["cumulative_variance"] >= 0.95), grid[-1])
    pd.DataFrame(pca_rows).to_csv(out / "pca-variance.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([row["n_components"] for row in pca_rows], [row["cumulative_variance"] for row in pca_rows], marker="o")
    ax.axhline(0.95, linestyle="--", color="red", label="95% threshold")
    ax.axvline(retained, linestyle=":", color="green", label=f"retained n={retained}")
    ax.set_xlabel("n_components")
    ax.set_ylabel("Cumulative explained variance ratio")
    ax.set_title("PCA cumulative explained variance (fitted inside training folds)")
    ax.legend()
    fig.savefig(out / "pca-variance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    def make_pipeline(model_name: str, condition: str) -> Pipeline:
        """Build an unfitted ``scaled_ohe`` pipeline with optional ``raw``, ``pca``, or ``lda`` step."""
        steps = [("preprocess", build_preprocessor("scaled_ohe"))]
        if condition == "pca":
            steps.append(("reduce", PCA(n_components=0.95, random_state=args.seed)))
        elif condition == "lda":
            steps.append(("reduce", LinearDiscriminantAnalysis()))
        steps.append(("model", build_model(model_name, args.seed)))
        return Pipeline(steps)

    comparison = []
    for model_name in args.models or DIMREDUCE_MODELS:
        for condition in ("raw", "pca", "lda"):
            rows, blocks, singles, prs, walls = [], [], [], [], []
            n_features = None
            for train_idx, val_idx in fold_indices:
                started = time.perf_counter()
                pipeline = make_pipeline(model_name, condition)
                pipeline.fit(X.iloc[train_idx], y[train_idx])
                proba = pipeline.predict_proba(X.iloc[val_idx])[:, 1]
                views = compute_all_views(y[val_idx], proba, fine_keys[val_idx])
                rows.append(views["row_weighted"]["roc_auc"])
                prs.append(views["row_weighted"]["pr_auc"])
                blocks.append(views["block_uniform"].get("roc_auc", np.nan))
                singles.append(views["singleton_only"].get("roc_auc", np.nan))
                walls.append(time.perf_counter() - started)
                n_features = int(pipeline[:-1].transform(X.iloc[val_idx]).shape[1])
            comparison.append(
                {
                    "condition": condition,
                    "model": model_name,
                    "n_features": n_features,
                    "row_weighted_roc_auc_mean": round(float(np.mean(rows)), 6),
                    "row_weighted_roc_auc_std": round(float(np.std(rows)), 6),
                    "row_weighted_pr_auc_mean": round(float(np.mean(prs)), 6),
                    "block_uniform_roc_auc_mean": round(float(np.nanmean(blocks)), 6),
                    "singleton_roc_auc_mean": round(float(np.nanmean(singles)), 6),
                    "wall_s_mean": round(float(np.mean(walls)), 3),
                }
            )
            print(
                f"{condition:5} {model_name:18} row={np.mean(rows):.4f} "
                f"block={np.nanmean(blocks):.4f} singleton={np.nanmean(singles):.4f} pr={np.mean(prs):.4f}"
            )
    pd.DataFrame(comparison).to_csv(out / "dimreduce_comparison.csv", index=False)

    summary = {
        "status": "complete",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "data": str(data_path),
        "data_sha256": sha256_file(data_path),
        "rows": len(frame),
        "target": TARGET,
        "folds": args.folds,
        "seed": args.seed,
        "cumulative_target": 0.95,
        "retained_n_components": retained,
        "pca_rows": pca_rows,
        "comparison": comparison,
    }
    (out / "dimreduce_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"retained n_components (95% variance): {retained}")
    print(f"outputs -> {out}")
    return 0
