import numpy as np
import pandas as pd

from src.preprocessing.build import build_pipeline, prepare_xy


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
                "class_weight": None,
                "random_state": 42,
            },
        },
    }


def _frame(rows: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "row_index": np.arange(rows),
            "group_id": np.arange(rows),
            "split": ["development"] * rows,
            "cv_fold": np.arange(rows) % 2,
            "IsCanceled": (np.arange(rows) % 3 == 0).astype(int),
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


def test_prepare_xy_excludes_metadata_and_leakage():
    config = _config()
    X, y = prepare_xy(_frame(), config)
    assert list(X.columns) == [
        "LeadTime",
        "Children",
        "Country",
        "ArrivalDateMonth",
        "Agent",
        "Company",
    ]
    assert y.shape == (20,)
    assert not set(config["data"]["metadata_columns"]) & set(X.columns)
    assert not set(config["data"]["drop_columns"]) & set(X.columns)


def test_pipeline_fits_and_predicts_probabilities():
    config = _config()
    X, y = prepare_xy(_frame(), config)
    pipeline = build_pipeline(config)
    pipeline.fit(X, y)
    probabilities = pipeline.predict_proba(X)

    assert probabilities.shape == (20, 2)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
