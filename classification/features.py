"""Feature engineering and preprocessing for the Task B cancellation model.

The raw data has 17 pre-booking fields (listed in ``schema.py``): 16 passed
through as model inputs plus ``ArrivalDateYear``, which is used only to derive
``ArrivalDayOfWeek`` and reservation grouping keys. This module does two jobs:

1. ``BookingFeatureEngineer`` turns a booking row into 22 model columns (16 raw
   fields + 6 engineered features):
   - booking totals: ``TotalNights`` (weekend + week nights),
     ``TotalStayCost`` (ADR x TotalNights)
   - seasonality & calendar: ``ArrivalMonthSin`` / ``ArrivalMonthCos`` (month on
     a circle, so December and January sit next to each other) and
     ``ArrivalDayOfWeek`` (0=Monday..6=Sunday derived from arrival date)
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
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from classification.schema import (
    MONTHS,
    PREBOOKING_COLUMNS,
    RAW_CATEGORICAL_PREBOOKING,
    RAW_NUMERIC_PREBOOKING,
    assert_no_leakage,
    normalise_frame,
)

# Extra numeric columns we build from the raw fields.
ENGINEERED_NUMERIC_COLUMNS = [
    "TotalNights",
    "TotalStayCost",
    "ArrivalMonthSin",
    "ArrivalMonthCos",
    "ArrivalDayOfWeek",
]

# Extra categorical columns: <raw category>_MarketSegment.
ENGINEERED_CATEGORICAL_COLUMNS = [
    "Agent_MarketSegment",
]

# Every column the model sees, in order.
# ArrivalDateYear is kept in raw input only to derive ArrivalDayOfWeek and
# reservation grouping keys; excluded from model features because future years are unseen.
MODEL_NUMERIC_COLUMNS = [c for c in RAW_NUMERIC_PREBOOKING if c != "ArrivalDateYear"] + ENGINEERED_NUMERIC_COLUMNS
MODEL_CATEGORICAL_COLUMNS = RAW_CATEGORICAL_PREBOOKING + ENGINEERED_CATEGORICAL_COLUMNS

# Numeric columns that are heavily right-skewed (money and long durations).
# They get a signed log1p transform before robust scaling in ``scaled_ohe``.
SKEWED_NUMERIC_COLUMNS = [
    "LeadTime",
    "ADR",
    "TotalStayCost",
]
OTHER_NUMERIC_COLUMNS = [column for column in MODEL_NUMERIC_COLUMNS if column not in SKEWED_NUMERIC_COLUMNS]

PREPROCESSINGS = ("native_cat", "scaled_ohe")


def _normalise_input(frame: pd.DataFrame) -> pd.DataFrame:
    return normalise_frame(frame, RAW_NUMERIC_PREBOOKING)


class BookingFeatureEngineer(TransformerMixin, BaseEstimator):
    """Turn the 17 pre-booking fields into the model's numeric + categorical columns."""

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.n_features_in_ = frame.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def transform(self, X):
        df = _normalise_input(X)
        missing = [column for column in PREBOOKING_COLUMNS if column not in df.columns]
        if missing:
            raise ValueError(f"pre-booking columns missing: {missing}")
        assert_no_leakage(df.columns)

        out = pd.DataFrame(index=df.index)
        for column in RAW_NUMERIC_PREBOOKING:
            if column != "ArrivalDateYear":
                out[column] = df[column].astype("float64")

        # --- plain booking totals ---------------------------------------
        nights = out["StaysInWeekendNights"].fillna(0.0) + out["StaysInWeekNights"].fillna(0.0)
        out["TotalNights"] = nights
        out["TotalStayCost"] = out["ADR"] * nights

        # --- seasonality & calendar --------------------------------------
        month_number = pd.to_numeric(df["ArrivalDateMonth"].map(MONTHS), errors="coerce")
        angle = 2 * np.pi * (month_number.astype("float64") - 1) / 12.0
        out["ArrivalMonthSin"] = np.sin(angle)
        out["ArrivalMonthCos"] = np.cos(angle)
        arrival_dt = pd.to_datetime(
            pd.DataFrame({
                "year": pd.to_numeric(df["ArrivalDateYear"], errors="coerce"),
                "month": month_number,
                "day": pd.to_numeric(df["ArrivalDateDayOfMonth"], errors="coerce"),
            }),
            errors="coerce",
        )
        out["ArrivalDayOfWeek"] = arrival_dt.dt.dayofweek.astype("float64")

        # --- categories --------------------------------------------------
        for column in RAW_CATEGORICAL_PREBOOKING:
            out[column] = df[column].astype("string").fillna("Missing").astype(str)
        out["Agent_MarketSegment"] = (
            df["Agent"].astype("string").fillna("Missing").astype(str)
            + "_"
            + df["MarketSegment"].astype("string").fillna("Missing").astype(str)
        )

        return out[MODEL_NUMERIC_COLUMNS + MODEL_CATEGORICAL_COLUMNS]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(MODEL_NUMERIC_COLUMNS + MODEL_CATEGORICAL_COLUMNS, dtype=object)


class RareCategoryGrouper(TransformerMixin, BaseEstimator):
    """Replace rare category values with "__OTHER__", keeping "Missing" separate.

    The category counts are learned from the training data only (``fit``), so
    a value that is rare in a training fold is grouped consistently afterwards.
    """

    def __init__(self, min_frequency: int = 10, missing_label: str = "Missing", other_label: str = "__OTHER__"):
        self.min_frequency = min_frequency
        self.missing_label = missing_label
        self.other_label = other_label

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.categories_ = {}
        for column in frame.columns:
            values = frame[column].astype("string").fillna(self.missing_label).astype(str)
            counts = values.value_counts()
            kept = sorted(counts[counts >= self.min_frequency].index)
            extras = [extra for extra in (self.other_label, self.missing_label) if extra not in kept]
            self.categories_[column] = kept + extras
        return self

    def transform(self, X):
        frame = pd.DataFrame(X)
        out = {}
        for column in self.feature_names_in_:
            values = frame[column].astype("string").fillna(self.missing_label).astype(str)
            values = values.where(values.isin(self.categories_[column]), self.other_label)
            out[column] = pd.Categorical(values, categories=self.categories_[column])
        return pd.DataFrame(out, index=frame.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)


class SignedLog1pTransformer(TransformerMixin, BaseEstimator):
    """Apply log(1 + |x|) while keeping the sign; compresses long tails."""

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1] if np.asarray(X).ndim > 1 else 1
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        return np.sign(values) * np.log1p(np.abs(values))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_preprocessor(name: str) -> Pipeline:
    """Return an unfitted pipeline: engineering -> preprocessing branch ``name``."""
    if name == "native_cat":
        columns = ColumnTransformer(
            [
                ("num", SimpleImputer(strategy="median", add_indicator=True), MODEL_NUMERIC_COLUMNS),
                ("cat", RareCategoryGrouper(min_frequency=10), MODEL_CATEGORICAL_COLUMNS),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")
    elif name == "scaled_ohe":
        columns = ColumnTransformer(
            [
                (
                    "num_skew",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                            ("log1p", SignedLog1pTransformer()),
                            ("scale", RobustScaler()),
                        ]
                    ),
                    SKEWED_NUMERIC_COLUMNS,
                ),
                (
                    "num_rest",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    OTHER_NUMERIC_COLUMNS,
                ),
                (
                    "cat_ohe",
                    Pipeline(
                        [
                            ("rare", RareCategoryGrouper(min_frequency=10)),
                            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ]
                    ),
                    MODEL_CATEGORICAL_COLUMNS,
                ),
            ],
            remainder="drop",
            sparse_threshold=0.0,
            verbose_feature_names_out=False,
        )
    else:
        raise ValueError(f"unknown preprocessing: {name}; expected one of {PREPROCESSINGS}")

    return Pipeline([("engineer", BookingFeatureEngineer()), ("columns", columns)])
