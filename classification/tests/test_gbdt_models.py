import numpy as np
import pandas as pd

from src.models.lightgbm_model import (
    build_model as build_lightgbm,
)
from src.models.lightgbm_model import (
    prepare_development as prepare_lightgbm_development,
)
from src.models.xgboost_model import build_model as build_xgboost
from src.models.xgboost_model import (
    prepare_development as prepare_xgboost_development,
)
from src.models.xgboost_model import prepare_test as prepare_xgboost_test
from src.preprocessing.build import prepare_native_categorical_xy


def _config(model: str, params: dict) -> dict:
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
            "name": model,
            "params": params,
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


def test_native_categorical_categories_align_between_development_and_test():
    config = _config("lightgbm", {})
    development = _frame()
    test = _frame()
    test.loc[0, "Country"] = "ESP"

    X_development, _, categories = prepare_native_categorical_xy(
        development, config
    )
    X_test, _, _ = prepare_native_categorical_xy(
        test, config, categories=categories
    )

    for column in config["features"]["categorical"]:
        assert X_development[column].dtype.name == "category"
        assert X_test[column].dtype.name == "category"
        assert list(X_test[column].cat.categories) == list(
            X_development[column].cat.categories
        )
    assert X_test.loc[0, "Country"] == "Unknown"
    assert not X_development[config["features"]["categorical"]].isna().any().any()


def test_lightgbm_fits_and_predicts_probabilities():
    config = _config(
        "lightgbm",
        {
            "n_estimators": 10,
            "learning_rate": 0.1,
            "num_leaves": 7,
            "min_child_samples": 5,
            "random_state": 42,
            "n_jobs": 1,
            "verbose": -1,
        },
    )
    X, y, _ = prepare_lightgbm_development(_frame(), config)
    model = build_lightgbm(config)
    model.fit(X, y)
    probabilities = model.predict_proba(X)

    assert probabilities.shape == (40, 2)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_xgboost_fits_and_predicts_probabilities():
    config = _config(
        "xgboost",
        {
            "n_estimators": 10,
            "learning_rate": 0.1,
            "max_depth": 2,
            "tree_method": "hist",
            "enable_categorical": True,
            "random_state": 42,
            "n_jobs": 1,
            "verbosity": 0,
        },
    )
    X, y, categories = prepare_xgboost_development(_frame(), config)
    X_test, _ = prepare_xgboost_test(_frame(), config, categories)
    model = build_xgboost(config)
    model.fit(X, y)
    probabilities = model.predict_proba(X_test)

    assert probabilities.shape == (40, 2)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
