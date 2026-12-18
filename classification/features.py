"""Feature engineering and preprocessing for the Task B cancellation model.

The raw data has 17 pre-booking fields (listed in ``schema.py``): 16 passed
through as model inputs plus ``ArrivalDateYear``, which is used only to derive
``ArrivalDayOfWeek`` and reservation grouping keys. This module does two jobs:

1. ``add_features`` turns a booking DataFrame into 22 model columns (16 raw
   fields + 6 engineered features):
   - booking totals: ``TotalNights`` (weekend + week nights),
     ``TotalStayCost`` (ADR x TotalNights)
   - seasonality & calendar: ``ArrivalMonthSin`` / ``ArrivalMonthCos`` (month on
     a circle, so December and January sit next to each other) and
     ``ArrivalDayOfWeek`` (3-letter weekday ``"Mon".."Sun"`` derived from arrival
     date, or ``"Missing"`` if unparseable)
   - category pairing: ``Agent_MarketSegment`` so a linear model can learn
     interactions between agent and market segment.

2. ``build_preprocessor`` returns one of two preprocessing branches:

   - ``native_cat`` (LightGBM, XGBoost): median-impute numbers, group rare
     categories with ``RareCategoryGrouper``, keep categories as pandas
     ``category`` dtype so the tree can split on them natively.
   - ``scaled_ohe`` (LogisticRegression, RandomForest): median-impute numbers,
     log-transform skewed money/duration columns then robust-scale them,
     standard-scale the rest, group rare categories and one-hot encode.

Everything that learns from data (medians, scales, category lists) is fitted
inside the training fold only. There is no target encoding anywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler

from classification.schema import (
    MONTHS,
    PREBOOKING_COLUMNS,
    RAW_CATEGORICAL_PREBOOKING,
    RAW_NUMERIC_PREBOOKING,
    assert_no_leakage,
    normalise_frame,
)

# 17 raw inputs -> ArrivalDateYear is used only to compute ArrivalDayOfWeek, then dropped
KEPT_RAW_NUMERIC = [c for c in RAW_NUMERIC_PREBOOKING if c != "ArrivalDateYear"]
ENGINEERED_NUMERIC_COLUMNS = ["TotalNights", "TotalStayCost", "ArrivalMonthSin", "ArrivalMonthCos"]
ENGINEERED_CATEGORICAL_COLUMNS = ["ArrivalDayOfWeek", "Agent_MarketSegment"]

MODEL_NUMERIC_COLUMNS = KEPT_RAW_NUMERIC + ENGINEERED_NUMERIC_COLUMNS
MODEL_CATEGORICAL_COLUMNS = RAW_CATEGORICAL_PREBOOKING + ENGINEERED_CATEGORICAL_COLUMNS

# Numeric columns that are heavily right-skewed (money and long durations).
# They get a signed log1p transform before robust scaling in ``scaled_ohe``.
SKEWED_NUMERIC_COLUMNS = ["LeadTime", "ADR", "TotalStayCost"]
OTHER_NUMERIC_COLUMNS = [c for c in MODEL_NUMERIC_COLUMNS if c not in SKEWED_NUMERIC_COLUMNS]

PREPROCESSINGS = ("native_cat", "scaled_ohe")


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Turn the 17 pre-booking fields into the 22 model columns."""
    df = normalise_frame(X, RAW_NUMERIC_PREBOOKING)
    missing = [column for column in PREBOOKING_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"pre-booking columns missing: {missing}")
    assert_no_leakage(df.columns)

    for col in KEPT_RAW_NUMERIC:
        df[col] = df[col].astype("float64")

    # 1. Stay length & total booking value
    df["TotalNights"] = (
        df["StaysInWeekendNights"].fillna(0.0) + df["StaysInWeekNights"].fillna(0.0)
    ).astype("float64")
    df["TotalStayCost"] = (df["ADR"] * df["TotalNights"]).astype("float64")

    # 2. Circular month (so December sits next to January)
    month_num = pd.to_numeric(df["ArrivalDateMonth"].map(MONTHS), errors="coerce").astype("float64")
    angle = 2 * np.pi * (month_num - 1) / 12.0
    df["ArrivalMonthSin"] = np.sin(angle).astype("float64")
    df["ArrivalMonthCos"] = np.cos(angle).astype("float64")

    # 3. Day of week ("Mon".."Sun") -> then ArrivalDateYear is dropped below
    date = pd.to_datetime(
        pd.DataFrame({
            "year": pd.to_numeric(df["ArrivalDateYear"], errors="coerce"),
            "month": month_num,
            "day": pd.to_numeric(df["ArrivalDateDayOfMonth"], errors="coerce"),
        }),
        errors="coerce",
    )
    df["ArrivalDayOfWeek"] = date.dt.day_name().str[:3].fillna("Missing").astype(str)

    # 4. Explicit interaction so Logistic Regression can pair Agent + MarketSegment
    for col in RAW_CATEGORICAL_PREBOOKING:
        df[col] = df[col].astype("string").fillna("Missing").astype(str)
    df["Agent_MarketSegment"] = (df["Agent"] + "_" + df["MarketSegment"]).astype(str)

    # Return ONLY the 22 clean model columns (ArrivalDateYear is NOT in this list)
    return df[MODEL_NUMERIC_COLUMNS + MODEL_CATEGORICAL_COLUMNS]


def engineered_feature_names(transformer, input_features=None) -> np.ndarray:
    """Output feature names for FunctionTransformer(add_features); top-level for pickling."""
    return np.asarray(MODEL_NUMERIC_COLUMNS + MODEL_CATEGORICAL_COLUMNS, dtype=object)


def signed_log1p(x):
    """Apply log(1 + |x|) while keeping the sign; top-level for pickling."""
    return np.sign(x) * np.log1p(np.abs(x))


class RareCategoryGrouper(TransformerMixin, BaseEstimator):
    """Groups categories seen < 10 times into '__OTHER__', keeping 'Missing' separate."""

    def __init__(self, min_frequency: int = 10, missing_label: str = "Missing", other_label: str = "__OTHER__"):
        self.min_frequency = min_frequency
        self.missing_label = missing_label
        self.other_label = other_label

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        self.categories_ = {}
        for col in df.columns:
            counts = df[col].astype("string").fillna(self.missing_label).astype(str).value_counts()
            kept = sorted(counts[counts >= self.min_frequency].index.tolist())
            for special in (self.other_label, self.missing_label):
                if special not in kept:
                    kept.append(special)
            self.categories_[col] = kept
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        for col, allowed in self.categories_.items():
            vals = df[col].astype("string").fillna(self.missing_label).astype(str)
            vals = vals.where(vals.isin(allowed), self.other_label)
            df[col] = pd.Categorical(vals, categories=allowed)
        return df

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)


def build_preprocessor(name: str) -> Pipeline:
    """Return an unfitted pipeline: engineering -> preprocessing branch ``name``."""
    if name == "native_cat":
        # For LightGBM & XGBoost: median impute numbers + native pandas categories
        columns = ColumnTransformer([
            ("num", SimpleImputer(strategy="median", add_indicator=True), MODEL_NUMERIC_COLUMNS),
            ("cat", RareCategoryGrouper(min_frequency=10), MODEL_CATEGORICAL_COLUMNS),
        ], verbose_feature_names_out=False).set_output(transform="pandas")
    elif name == "scaled_ohe":
        # For Logistic Regression, Random Forest, PCA & LDA: scale numbers + one-hot categories
        columns = ColumnTransformer([
            ("num_skew", Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("log1p", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
                ("scale", RobustScaler()),
            ]), SKEWED_NUMERIC_COLUMNS),
            ("num_rest", Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]), OTHER_NUMERIC_COLUMNS),
            ("cat_ohe", Pipeline([
                ("rare", RareCategoryGrouper(min_frequency=10)),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), MODEL_CATEGORICAL_COLUMNS),
        ], sparse_threshold=0.0, verbose_feature_names_out=False).set_output(transform="pandas")
    else:
        raise ValueError(f"unknown preprocessing: {name}; expected one of {PREPROCESSINGS}")

    return Pipeline([
        ("engineer", FunctionTransformer(add_features, feature_names_out=engineered_feature_names)),
        ("columns", columns),
    ])
