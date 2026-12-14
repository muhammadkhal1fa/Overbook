from __future__ import annotations

import numpy as np
import pandas as pd

from classification import data
from classification.features import (
    BookingFeatureEngineer,
    RareCategoryGrouper,
    build_preprocessor,
)
from classification.models import VARIANTS, build_pipeline
from classification.schema import PREBOOKING_COLUMNS, TARGET


def raw_prebooking(raw_h2) -> tuple[pd.DataFrame, np.ndarray]:
    frame = data.normalise(data.load_raw(raw_h2))
    return frame[PREBOOKING_COLUMNS], frame[TARGET].to_numpy(dtype=int)


def engineered_frame(raw_h2) -> tuple[pd.DataFrame, np.ndarray]:
    X, y = raw_prebooking(raw_h2)
    engineer = BookingFeatureEngineer()
    return engineer.fit_transform(X, y), y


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
    engine = BookingFeatureEngineer()
    out = engine.fit_transform(X, y)
    assert set(out["IsCompany"].unique()) <= {0.0, 1.0}


def test_missing_vs_other_separation():
    train = pd.DataFrame({"X": ["Missing"] * 5 + ["Common"] * 20 + ["Rare"] * 2})
    grouper = RareCategoryGrouper(min_frequency=10).fit(train)
    out = grouper.transform(pd.DataFrame({"X": ["Missing", "Common", "Rare", "Unseen"]}))
    assert list(out["X"].astype(str)) == ["Missing", "Common", "__OTHER__", "__OTHER__"]


def test_preprocessors_handle_unseen_and_unique_names(raw_h2):
    X, y = raw_prebooking(raw_h2)
    unseen = X.copy()
    unseen["Meal"] = "ZZZ_UNSEEN"
    unseen["Country"] = "ZZZ_UNSEEN"
    unseen["Agent"] = "ZZZ_UNSEEN"
    unseen["IsCompany"] = True
    for name in ("native_cat", "tree_target_enc", "linear_neural", "linear_unsupervised"):
        for feature_set in ("engineered", "raw"):
            pre = build_preprocessor(name, feature_set=feature_set)
            if name == "linear_unsupervised":
                Xt = pre.fit_transform(X)
            else:
                Xt = pre.fit_transform(X, y)
            Xv = pre.transform(unseen)
            assert Xt.shape[0] == len(X)
            assert Xv.shape[0] == len(unseen)
            names = list(pre.get_feature_names_out())
            assert len(names) == len(set(names)), f"duplicate feature names in {name}/{feature_set}"


def test_is_no_adult_with_kids_and_zero_guest_adr_safety(raw_h2):
    X, y = raw_prebooking(raw_h2)
    sample = X.head(3).copy().reset_index(drop=True)
    # Row 0: adjoining kids-only room
    sample.loc[0, "Adults"] = 0
    sample.loc[0, "Children"] = 2
    sample.loc[0, "Babies"] = 0
    # Row 1: live zero-guest edge case (must never divide by zero in ADRPerGuest)
    sample.loc[1, "Adults"] = 0
    sample.loc[1, "Children"] = 0
    sample.loc[1, "Babies"] = 0
    sample.loc[1, "ADR"] = 120.0
    # Row 2: normal adult room
    sample.loc[2, "Adults"] = 2
    sample.loc[2, "Children"] = 1
    sample.loc[2, "Babies"] = 0

    out = BookingFeatureEngineer().fit_transform(sample, y[:3])
    assert list(out["IsNoAdultWithKids"]) == [1.0, 0.0, 0.0]
    assert np.isfinite(out["ADRPerGuest"]).all()
    assert out.loc[1, "ADRPerGuest"] == 120.0


def test_pca_preprocessing_is_strictly_unsupervised(raw_h2):
    X, y = raw_prebooking(raw_h2)
    y_flipped = 1 - y
    pipe_a = build_pipeline("logreg_baseline", seed=42, representation="pca")
    pipe_b = build_pipeline("logreg_baseline", seed=42, representation="pca")
    pipe_a.fit(X, y)
    pipe_b.fit(X, y_flipped)
    # Preprocessing + PCA projection must be identical regardless of y!
    proj_a = pipe_a[:-1].transform(X)
    proj_b = pipe_b[:-1].transform(X)
    np.testing.assert_allclose(proj_a, proj_b, atol=1e-10)


def test_coarse_group_target_encoder_no_twin_leakage(raw_h2):
    X, y = raw_prebooking(raw_h2)
    # Rows 0..19 and 90..109 are exact duplicates in synthetic_raw
    pre = build_preprocessor("tree_target_enc")
    Xt = pre.fit_transform(X, y)
    names = list(pre.get_feature_names_out())
    te_idx = [i for i, n in enumerate(names) if n.endswith("_te")]
    assert te_idx
    # Exact twins must sit in the same internal coarse-group fold, so their OOF TE values match identically
    np.testing.assert_allclose(Xt[:20, te_idx], Xt[90:110, te_idx], atol=1e-12)


def test_native_cat_outputs_pandas_categories(raw_h2):
    X, y = raw_prebooking(raw_h2)
    pre = build_preprocessor("native_cat")
    Xt = pre.fit_transform(X, y)
    assert isinstance(Xt, pd.DataFrame)
    assert any(str(dtype) == "category" for dtype in Xt.dtypes)


def test_four_family_smoke(raw_h2):
    from classification.models import missing_dependencies

    X, y = raw_prebooking(raw_h2)
    for variant in VARIANTS:
        if missing_dependencies(variant):
            continue
        pipeline = build_pipeline(variant.name, seed=42)
        pipeline.fit(X, y)
        proba = pipeline.predict_proba(X)[:, 1]
        assert len(proba) == len(y)
        assert np.all((proba >= 0) & (proba <= 1))
