from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data.split import REPO_ROOT, load_config
from src.preprocessing.build import build_pipeline, load_development, prepare_xy

CLASSIFICATION = REPO_ROOT / "classification"
FIGURE_DATA = CLASSIFICATION / "reports" / "figures"

# (label, reduction spec). "Variance" arms are fitted per fold, so the
# retained component count is chosen by each fold's own spectrum.
ARMS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("PCA 80% variance", {"type": "pca", "n_components": 0.80}),
    ("PCA 90% variance", {"type": "pca", "n_components": 0.90}),
    ("PCA 95% variance", {"type": "pca", "n_components": 0.95}),
    ("PCA 99% variance", {"type": "pca", "n_components": 0.99}),
    ("PCA 10 components", {"type": "pca", "n_components": 10}),
    ("PCA 25 components", {"type": "pca", "n_components": 25}),
    ("PCA 50 components", {"type": "pca", "n_components": 50}),
    ("LDA 1 component", {"type": "lda", "n_components": 1}),
)


def _components_fitted(model: Any) -> float:
    reducer = getattr(model, "named_steps", {}).get("reduction")
    if reducer is None:
        return float("nan")
    if hasattr(reducer, "n_components_"):
        return float(reducer.n_components_)
    return float(reducer.n_components)


def evaluate(config: dict[str, Any], folds: np.ndarray, X, y) -> dict[str, Any]:
    start = time.perf_counter()
    oof = np.full(len(X), np.nan, dtype=float)
    fitted: list[float] = []
    for fold in np.unique(folds):
        validation = folds == fold
        pipeline = build_pipeline(config)
        pipeline.fit(X.iloc[~validation], y[~validation])
        oof[validation] = pipeline.predict_proba(X.iloc[validation])[:, 1]
        fitted.append(_components_fitted(pipeline))
    return {
        "oof_roc_auc": float(roc_auc_score(y, oof)),
        "fitted_components": float(np.mean(fitted)),
        "cv_time_seconds": time.perf_counter() - start,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Component-count sensitivity sweep for the PCA report."
    )
    parser.add_argument(
        "--config",
        default="classification/configs/classification/logreg_pca.yaml",
        help="Config whose model/preprocessing sections are reused.",
    )
    parser.add_argument(
        "--output",
        default=str(FIGURE_DATA / "pca_sensitivity.csv"),
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    base = load_config(config_path)
    development = load_development(base)
    X, y = prepare_xy(development, base)
    folds = development[base["data"]["cv_column"]].to_numpy()

    records: list[dict[str, Any]] = []
    for label, spec in ARMS:
        config = copy.deepcopy(base)
        config["reduction"] = spec
        result = evaluate(config, folds, X, y)
        records.append({"arm": label, "requested": str(spec["n_components"]), **result})
        print(
            f"{label:24s} components={result['fitted_components']:6.1f} "
            f"OOF={result['oof_roc_auc']:.6f} "
            f"({result['cv_time_seconds']:.0f}s)"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output, index=False)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
