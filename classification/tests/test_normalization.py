from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.build import (
    prepare_catboost_xy,
    prepare_native_categorical_xy,
    prepare_xy,
)
from src.preprocessing.normalize import (
    MISSING_CATEGORY,
    normalize_categorical_series,
    normalize_categoricals,
)

CATEGORICAL = ["Country", "ArrivalDateMonth", "Agent", "Company"]


def _config() -> dict:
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
            "categorical": CATEGORICAL,
        },
        "preprocessing": {
            "numeric_imputer": "median",
            "categorical_imputer": "constant",
            "categorical_fill_value": MISSING_CATEGORY,
            "handle_unknown": "ignore",
            "min_frequency": 1,
            "encoding": "native",
        },
        "model": {"name": "lightgbm", "params": {}},
    }


def _frame(rows: int = 12) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_index": np.arange(rows),
            "group_id": np.arange(rows),
            "split": ["development"] * rows,
            "cv_fold": np.arange(rows) % 2,
            "IsCanceled": (np.arange(rows) % 2).astype(int),
            "LeadTime": np.arange(rows),
            "Children": np.zeros(rows),
            # Deliberately mix padding, the "NULL" sentinel, empty strings
            # and true NaN so every missing form is exercised.
            "Country": ["PRT", "  FRA", "NULL", "", None, "ESP"] * 2,
            "ArrivalDateMonth": ["  July", "August", "July", "August"] * 3,
            "Agent": ["          9", "       NULL", "         14", ""] * 3,
            "Company": ["       NULL", "         40", "       NULL", "  "] * 3,
            "ReservationStatus": ["Check-Out"] * rows,
            "ReservationStatusDate": ["2026-01-01"] * rows,
            "AssignedRoomType": ["A"] * rows,
            "BookingChanges": [0] * rows,
        }
    )


def test_series_strips_and_maps_sentinels_to_missing():
    series = pd.Series(["  PRT", "NULL", "", None, "  9"], dtype="object")
    result = normalize_categorical_series(series)

    assert result.tolist()[:2] == ["PRT", pd.NA]
    assert pd.isna(result.iloc[1])
    assert pd.isna(result.iloc[2])
    assert pd.isna(result.iloc[3])
    assert result.iloc[4] == "9"


def test_normalization_is_idempotent():
    series = pd.Series(["  PRT", "NULL", "", None, "  9"], dtype="object")
    once = normalize_categorical_series(series)
    twice = normalize_categorical_series(once)

    assert once.fillna("__NA__").tolist() == twice.fillna("__NA__").tolist()


def test_all_missing_forms_collapse_to_one_level():
    frame = _frame()
    result = normalize_categoricals(frame, CATEGORICAL)

    # Every sentinel form in Agent becomes the single "Unknown" level.
    agent_levels = set(result["Agent"])
    assert "NULL" not in agent_levels
    assert "" not in agent_levels
    assert all(value == value.strip() for value in agent_levels)
    assert agent_levels == {"9", "14", MISSING_CATEGORY}

    # Same story for Company.
    assert set(result["Company"]) == {"40", MISSING_CATEGORY}


def test_prepare_xy_leaves_no_padding_or_null_sentinel():
    config = _config()
    X, _ = prepare_xy(_frame(), config)

    for column in CATEGORICAL:
        values = X[column].astype("string")
        assert not values.isna().any()
        assert all(value == value.strip() for value in values)
        assert "NULL" not in set(values)
        assert "" not in set(values)


@pytest.mark.parametrize(
    "prepare",
    [prepare_catboost_xy, prepare_native_categorical_xy],
)
def test_model_preparation_paths_are_normalized(prepare):
    config = _config()
    X = prepare(_frame(), config)[0]

    for column in CATEGORICAL:
        values = X[column].astype("string")
        assert not values.isna().any()
        assert "NULL" not in set(values)
        assert all(value == value.strip() for value in values)


def test_unseen_test_level_maps_to_unknown_and_vocabulary_matches():
    config = _config()
    development = _frame()
    test = _frame()
    test.loc[0, "Country"] = "ZZZ"

    _, _, categories = prepare_native_categorical_xy(development, config)
    X_test, _, _ = prepare_native_categorical_xy(
        test, config, categories=categories
    )

    assert X_test.loc[0, "Country"] == MISSING_CATEGORY
    for column in CATEGORICAL:
        assert list(X_test[column].cat.categories) == list(
            categories[column]
        )
