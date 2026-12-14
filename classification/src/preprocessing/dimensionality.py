from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

REDUCTION_TYPES = ("none", "pca", "lda")
VARIANCE_THRESHOLDS = (0.80, 0.90, 0.95, 0.99)


class DenseTransformer(BaseEstimator, TransformerMixin):
    """Convert a possibly sparse matrix to a dense float array.

    Dimensionality reduction needs a dense numeric representation: the
    one-hot block produced by the shared preprocessor is sparse, and
    ``PCA`` only accepts sparse input with solvers that cannot report a
    variance ratio. This transformer is stateless, so it can sit inside a
    per-fold pipeline without leaking information between folds.
    """

    def __init__(self, dtype: str | np.dtype = "float32") -> None:
        self.dtype = dtype

    def fit(self, X, y=None) -> "DenseTransformer":
        return self

    def transform(self, X) -> np.ndarray:
        if sparse.issparse(X):
            return np.asarray(X.toarray(), dtype=self.dtype)
        return np.asarray(X, dtype=self.dtype)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if input_features is None:
            raise ValueError(
                "input_features is required for DenseTransformer."
            )
        return np.asarray(input_features, dtype=object)


def reduction_spec(config: dict[str, Any]) -> dict[str, Any]:
    spec = config.get("reduction") or {}
    if not isinstance(spec, dict):
        raise ValueError("'reduction' must be a mapping when provided.")
    return dict(spec)


def reduction_type(config: dict[str, Any]) -> str:
    kind = str(reduction_spec(config).get("type", "none")).lower()
    if kind not in REDUCTION_TYPES:
        raise ValueError(
            f"Unsupported reduction type {kind!r}; "
            f"expected one of {REDUCTION_TYPES}."
        )
    return kind


def build_reducer(config: dict[str, Any]):
    """Build the configured reducer, or ``None`` when reduction is off.

    The reducer is fitted inside the model pipeline, i.e. once per CV fold
    on that fold's training rows only. It is never fitted on the
    development set as a whole and never on the test set.
    """
    kind = reduction_type(config)
    if kind == "none":
        return None

    spec = reduction_spec(config)
    experiment = config.get("experiment") or {}
    seed = int(experiment.get("random_seed", 42))

    if kind == "pca":
        return PCA(
            n_components=spec.get("n_components", 0.95),
            svd_solver=str(spec.get("svd_solver", "full")),
            whiten=bool(spec.get("whiten", False)),
            random_state=seed,
        )
    return LinearDiscriminantAnalysis(
        n_components=spec.get("n_components", 1),
        solver=str(spec.get("solver", "svd")),
    )


def summarise_reducer(reducer: Any) -> dict[str, Any] | None:
    """Summarise a fitted reducer for the experiment record.

    Returns ``None`` for transformers that do not expose explained
    variance, so the caller can skip the record.
    """
    if not hasattr(reducer, "explained_variance_ratio_"):
        return None

    ratios = np.asarray(reducer.explained_variance_ratio_, dtype=float)
    cumulative = np.cumsum(ratios)
    n_components = int(ratios.shape[0])
    record: dict[str, Any] = {
        "n_components": n_components,
        "cumulative_variance": float(cumulative[-1]),
        "total_variance_captured": float(cumulative[-1]),
    }
    for threshold in VARIANCE_THRESHOLDS:
        label = f"components_for_{int(round(threshold * 100))}"
        if cumulative[-1] + 1e-12 >= threshold:
            record[label] = int(np.searchsorted(cumulative, threshold) + 1)
        else:
            record[label] = None
    if hasattr(reducer, "n_features_in_"):
        record["n_features_in"] = int(reducer.n_features_in_)
    return record


def summarise_folds(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-fold reducer summaries into one metrics block."""
    if not records:
        return {"type": "none"}
    components = np.asarray(
        [record["n_components"] for record in records], dtype=float
    )
    variance = np.asarray(
        [record["cumulative_variance"] for record in records], dtype=float
    )
    return {
        "folds": len(records),
        "mean_n_components": float(components.mean()),
        "std_n_components": float(components.std()),
        "min_n_components": int(components.min()),
        "max_n_components": int(components.max()),
        "mean_cumulative_variance": float(variance.mean()),
        "std_cumulative_variance": float(variance.std()),
    }
