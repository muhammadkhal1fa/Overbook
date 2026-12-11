import numpy as np
import pandas as pd

from src.models.catboost_model import build_catboost_model
from src.preprocessing.build import (
    catboost_cat_features,
    prepare_catboost_xy,
)


def _config():
    return {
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
            "categorical": [
                "Country",
                "ArrivalDateMonth",
                "Agent",
                "Company",
            ],
        },
        "preprocessing": {
            "categorical_fill_value": "Unknown",
            "encoding": "native",
        },
        "model": {
            "name": "catboost",
            "params": {
                "iterations": 10,
                "learning_rate": 0.1,
                "depth": 2,
                "loss_function": "Logloss",
                "random_seed": 42,
                "thread_count": 1,
                "verbose": False,
                "allow_writing_files": False,
            },
        },
    }


def _frame(rows: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "row_index": np.arange(rows),
            "group_id": np.arange(rows),
            "split": ["development"] * rows,
            "cv_fold": np.arange(rows) % 2,
            "IsCanceled": (np.arange(rows) % 2).astype(int),
            "LeadTime": rng.integers(0, 100, rows),
            "Children": rng.integers(0, 3, rows).astype(float),
            "Country": rng.choice(["PRT", "FRA", "DEU", None], rows),
            "ArrivalDateMonth": rng.choice(["July", "August"], rows),
            "Agent": rng.choice(["9", "NULL", "14"], rows),
            "Company": rng.choice(["NULL", "40"], rows),
            "ReservationStatus": ["Check-Out"] * rows,
            "ReservationStatusDate": ["2026-01-01"] * rows,
            "AssignedRoomType": ["A"] * rows,
            "BookingChanges": [0] * rows,
        }
    )


def test_prepare_catboost_xy_fills_categorical_missing_values():
    config = _config()
    X, y = prepare_catboost_xy(_frame(), config)

    assert list(X.columns) == [
        "LeadTime",
        "Children",
        "Country",
        "ArrivalDateMonth",
        "Agent",
        "Company",
    ]
    assert y.shape == (40,)
    assert not set(config["data"]["metadata_columns"]) & set(X.columns)
    assert not set(config["data"]["drop_columns"]) & set(X.columns)
    assert not X[config["features"]["categorical"]].isna().any().any()
    assert all(
        pd.api.types.is_string_dtype(X[column])
        for column in config["features"]["categorical"]
    )
    assert "Unknown" in set(X["Country"])


def test_catboost_cat_feature_indices():
    assert catboost_cat_features(_config()) == [2, 3, 4, 5]


def test_catboost_model_fits_and_predicts_probabilities():
    config = _config()
    X, y = prepare_catboost_xy(_frame(), config)
    model = build_catboost_model(config)
    model.fit(X, y)
    probabilities = model.predict_proba(X)

    assert probabilities.shape == (40, 2)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
