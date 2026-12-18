from __future__ import annotations

import io

import joblib
import numpy as np
import pandas as pd

from classification.src import data
from classification.src.features import (
    ENGINEERED_CATEGORICAL_COLUMNS,
    ENGINEERED_NUMERIC_COLUMNS,
    RareCategoryGrouper,
    add_features,
    build_preprocessor,
)
from classification.src.models import VARIANT_NAMES, build_pipeline
from classification.src.schema import PREBOOKING_COLUMNS, TARGET


def raw_prebooking(raw_h2) -> tuple[pd.DataFrame, np.ndarray]:
    frame = data.normalise(data.load_raw(raw_h2))
    return frame[PREBOOKING_COLUMNS], frame[TARGET].to_numpy(dtype=int)


def engineered_frame(raw_h2) -> tuple[pd.DataFrame, np.ndarray]:
    X, y = raw_prebooking(raw_h2)
    return add_features(X), y


def test_engineer_no_nullable_dtypes_and_clean_agent(raw_h2):
    X, _ = engineered_frame(raw_h2)
    for column in X.columns:
        assert str(X[column].dtype) not in ("Int64", "string", "boolean")
    numeric = X.select_dtypes(include=[np.number])
    assert all(str(dtype) == "float64" for dtype in numeric.dtypes)
    agents = set(X["Agent"].astype(str))
    assert "9.0" not in agents
    assert "9" in agents
    assert "Missing" in agents
    assert set(X["IsCompany"].unique()) <= {0.0, 1.0}


def test_engineer_accepts_boolean_iscompany(raw_h2):
    X, y = raw_prebooking(raw_h2)
    X = X.copy()
    X["IsCompany"] = X["IsCompany"].map({1: True, 0: False})
    out = add_features(X)
    assert set(out["IsCompany"].unique()) <= {0.0, 1.0}


def test_engineer_builds_the_six_extra_features(raw_h2):
    X, _ = raw_prebooking(raw_h2)
    out = add_features(X)
    expected_engineered = [
        "TotalNights",
        "TotalStayCost",
        "ArrivalMonthSin",
        "ArrivalMonthCos",
        "ArrivalDayOfWeek",
        "Agent_MarketSegment",
    ]
    assert ENGINEERED_NUMERIC_COLUMNS + ENGINEERED_CATEGORICAL_COLUMNS == expected_engineered
    for column in expected_engineered:
        assert column in out.columns
    assert "ArrivalDateYear" not in out.columns
    assert not {"TotalGuests", "ArrivalWeekISO", "HasSpecialRequests", "PriorCancelRate"} & set(out.columns)

    nights = X["StaysInWeekendNights"].fillna(0) + X["StaysInWeekNights"].fillna(0)
    np.testing.assert_allclose(out["TotalNights"], nights, equal_nan=True)
    np.testing.assert_allclose(out["TotalStayCost"], X["ADR"] * nights, equal_nan=True)
    assert out["ArrivalMonthSin"].between(-1.0, 1.0).all()
    assert out["ArrivalMonthCos"].between(-1.0, 1.0).all()
    assert set(out["ArrivalDayOfWeek"].unique()) <= {"Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Missing"}
    assert (out["ArrivalDayOfWeek"] != "Missing").any()


def test_missing_vs_other_separation():
    train = pd.DataFrame({"X": ["Missing"] * 5 + ["Common"] * 20 + ["Rare"] * 2})
    grouper = RareCategoryGrouper(min_frequency=10).fit(train)
    out = grouper.transform(pd.DataFrame({"X": ["Missing", "Common", "Rare", "Unseen"]}))
    assert list(out["X"].astype(str)) == ["Missing", "Common", "__OTHER__", "__OTHER__"]


def test_preprocessors_handle_unseen_and_unique_names(raw_h2):
    X, _ = raw_prebooking(raw_h2)
    unseen = X.copy()
    unseen["Meal"] = "ZZZ_UNSEEN"
    unseen["MarketSegment"] = "ZZZ_UNSEEN"
    unseen["Agent"] = "ZZZ_UNSEEN"
    unseen["IsCompany"] = True
    for name in ("native_cat", "scaled_ohe"):
        pre = build_preprocessor(name)
        # Both branches are strictly unsupervised (fit without y).
        Xt = pre.fit_transform(X)
        Xv = pre.transform(unseen)
        assert Xt.shape[0] == len(X)
        assert Xv.shape[0] == len(unseen)
        names = list(pre.get_feature_names_out())
        assert len(names) == len(set(names)), f"duplicate feature names in {name}"


def test_native_cat_outputs_pandas_categories(raw_h2):
    X, y = raw_prebooking(raw_h2)
    pre = build_preprocessor("native_cat")
    Xt = pre.fit_transform(X, y)
    assert isinstance(Xt, pd.DataFrame)
    assert any(str(dtype) == "category" for dtype in Xt.dtypes)


def test_preprocessors_joblib_roundtrip(raw_h2):
    X, _ = raw_prebooking(raw_h2)
    for name in ("native_cat", "scaled_ohe"):
        pre = build_preprocessor(name).fit(X)
        buf = io.BytesIO()
        joblib.dump(pre, buf)
        buf.seek(0)
        reloaded = joblib.load(buf)
        Xt = pre.transform(X)
        Xr = reloaded.transform(X)
        assert isinstance(Xt, pd.DataFrame)
        pd.testing.assert_frame_equal(Xt, Xr)


def test_four_family_smoke(raw_h2):
    X, y = raw_prebooking(raw_h2)
    for variant in VARIANT_NAMES:
        pipeline = build_pipeline(variant, seed=42)
        pipeline.fit(X, y)
        proba = pipeline.predict_proba(X)[:, 1]
        assert len(proba) == len(y)
        assert np.all((proba >= 0) & (proba <= 1))
