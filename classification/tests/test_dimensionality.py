import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from src.preprocessing.build import build_pipeline, prepare_xy
from src.preprocessing.dimensionality import (
    DenseTransformer,
    build_reducer,
    reduction_type,
    summarise_folds,
    summarise_reducer,
)


def _config(**overrides):
    config = {
        "data": {
            "target": "IsCanceled",
            "metadata_columns": ["row_index", "group_id", "split", "cv_fold"],
            "drop_columns": [
                "ReservationStatus",
                "ReservationStatusDate",
                "AssignedRoomType",
                "BookingChanges",
            ],
        },
        "features": {
            "numeric": ["LeadTime", "Children"],
            "categorical": ["Country", "ArrivalDateMonth", "Agent"],
        },
        "preprocessing": {
            "numeric_imputer": "median",
            "categorical_imputer": "constant",
            "categorical_fill_value": "Unknown",
            "handle_unknown": "ignore",
            "min_frequency": 1,
        },
        "model": {
            "name": "logistic_regression",
            "params": {
                "C": 1.0,
                "solver": "lbfgs",
                "max_iter": 1000,
                "random_state": 42,
            },
        },
        "experiment": {"random_seed": 42},
    }
    config.update(overrides)
    return config


def _frame(rows: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "row_index": np.arange(rows),
            "group_id": np.arange(rows),
            "split": ["development"] * rows,
            "cv_fold": np.arange(rows) % 2,
            "IsCanceled": (rng.random(rows) > 0.5).astype(int),
            "LeadTime": rng.integers(0, 100, rows),
            "Children": rng.integers(0, 3, rows).astype(float),
            "Country": rng.choice(["PRT", "FRA", "DEU", "ESP"], rows),
            "ArrivalDateMonth": rng.choice(
                ["July", "August", "December"], rows
            ),
            "Agent": rng.choice(["9", "NULL", "14", "240"], rows),
            "ReservationStatus": ["Check-Out"] * rows,
            "ReservationStatusDate": ["2026-01-01"] * rows,
            "AssignedRoomType": ["A"] * rows,
            "BookingChanges": [0] * rows,
        }
    )


def test_dense_transformer_handles_sparse_and_dense():
    matrix = sparse.csr_matrix(np.array([[0.0, 1.0], [2.0, 0.0]]))
    transformer = DenseTransformer()
    dense = transformer.fit_transform(matrix)
    assert isinstance(dense, np.ndarray)
    assert dense.dtype == np.dtype("float32")
    assert np.allclose(dense, [[0.0, 1.0], [2.0, 0.0]])

    dense_input = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert np.allclose(transformer.transform(dense_input), dense_input)


def test_reduction_type_defaults_to_none_and_rejects_unknown():
    assert reduction_type(_config()) == "none"
    assert reduction_type(_config(reduction={"type": "pca"})) == "pca"
    with pytest.raises(ValueError):
        reduction_type(_config(reduction={"type": "umap"}))


def test_build_reducer_returns_none_or_configured_transformer():
    assert build_reducer(_config()) is None
    assert build_reducer(_config(reduction={"type": "none"})) is None
    pca = build_reducer(
        _config(reduction={"type": "pca", "n_components": 0.95})
    )
    assert isinstance(pca, PCA)
    assert pca.n_components == 0.95
    lda = build_reducer(_config(reduction={"type": "lda", "n_components": 1}))
    assert isinstance(lda, LinearDiscriminantAnalysis)


def test_pipeline_without_reduction_has_no_reduction_step():
    pipeline = build_pipeline(_config())
    assert "reduction" not in pipeline.named_steps
    assert "dense" not in pipeline.named_steps


def test_pipeline_with_pca_inserts_dense_and_reduction_steps():
    config = _config(reduction={"type": "pca", "n_components": 0.95})
    pipeline = build_pipeline(config)
    assert "dense" in pipeline.named_steps
    assert "reduction" in pipeline.named_steps
    X, y = prepare_xy(_frame(), config)
    pipeline.fit(X, y)
    probabilities = pipeline.predict_proba(X)
    assert probabilities.shape == (len(X), 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_lda_returns_single_component_for_binary_target():
    config = _config(reduction={"type": "lda", "n_components": 1})
    pipeline = build_pipeline(config)
    X, y = prepare_xy(_frame(), config)
    pipeline.fit(X, y)
    transformed = pipeline.named_steps["reduction"].transform(
        pipeline.named_steps["preprocessor"].transform(X)
    )
    assert transformed.shape[1] == 1


def test_summarise_reducer_reports_variance_and_counts():
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(200, 6)) @ np.diag([5, 3, 2, 1, 0.5, 0.2])
    reducer = PCA(n_components=6, svd_solver="full").fit(matrix)
    summary = summarise_reducer(reducer)
    assert summary is not None
    assert summary["n_components"] == 6
    assert summary["n_features_in"] == 6
    assert summary["cumulative_variance"] == pytest.approx(1.0)
    assert summary["components_for_95"] <= 6

    assert summarise_reducer(LinearDiscriminantAnalysis()) is None


def test_summarise_folds_aggregates_components():
    records = [
        {"fold": 0, "n_components": 4, "cumulative_variance": 0.96},
        {"fold": 1, "n_components": 6, "cumulative_variance": 0.95},
    ]
    summary = summarise_folds(records)
    assert summary["folds"] == 2
    assert summary["mean_n_components"] == pytest.approx(5.0)
    assert summary["min_n_components"] == 4
    assert summary["max_n_components"] == 6
    assert summarise_folds([]) == {"type": "none"}
