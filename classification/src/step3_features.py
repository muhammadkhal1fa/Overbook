# Feature engineering and preprocessing for the Task B cancellation model.
#
# The raw data has 17 pre-booking fields (listed in ``schema.py``): 16 passed
# through as model inputs plus ``ArrivalDateYear``, which is used only to derive
# ``ArrivalDayOfWeek`` and reservation grouping keys. This module does two jobs:
#
# 1. ``add_features`` turns a booking DataFrame into 22 model columns (16 raw
#    fields + 6 engineered features):
#    - booking totals: ``TotalNights`` (weekend + week nights),
#      ``TotalStayCost`` (ADR x TotalNights)
#    - seasonality & calendar: ``ArrivalMonthSin`` / ``ArrivalMonthCos`` (month on
#      a circle, so December and January sit next to each other) and
#      ``ArrivalDayOfWeek`` (3-letter weekday ``"Mon".."Sun"`` derived from arrival
#      date, or ``"Missing"`` if unparseable)
#    - category pairing: ``Agent_MarketSegment`` so a linear model can learn
#      interactions between agent and market segment.
#
# 2. ``build_preprocessor`` returns one of two preprocessing branches:
#
#    - ``native_cat`` (LightGBM, XGBoost): median-impute numbers, group rare
#      categories with ``RareCategoryGrouper``, keep categories as pandas
#      ``category`` dtype so the tree can split on them natively.
#    - ``scaled_ohe`` (LogisticRegression, RandomForest): median-impute numbers,
#      log-transform skewed money/duration columns then robust-scale them,
#      standard-scale the rest, group rare categories and one-hot encode.
#
# Everything that learns from data (medians, scales, category lists) is fitted
# inside the training fold only. There is no target encoding anywhere.
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler

from classification.src.step1_schema import (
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
    # Turn the 17 pre-booking fields into the 22 clean model columns.
    #
    # Normalises raw inputs via ``normalise_frame``, asserts no leakage columns
    # are present, engineers stay totals, circular month sin/cos, arrival
    # weekday, and ``Agent_MarketSegment``, then drops ``ArrivalDateYear``.
    #
    # Args:
    #     X: Input DataFrame containing all 17 ``PREBOOKING_COLUMNS``.
    #
    # Returns:
    #     ``pd.DataFrame`` with the exact 22 columns in
    #     ``MODEL_NUMERIC_COLUMNS + MODEL_CATEGORICAL_COLUMNS``. Raises
    #     ``ValueError`` if any pre-booking column is missing.
    #
    # Invariant:
    #     Because ``normalise_frame`` and all feature math run inside the sklearn
    #     pipeline, training and live serving execute identical code paths (zero
    #     train/serve skew), and ``ArrivalDateYear`` is dropped to prevent year
    #     memorisation.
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
    # Return the 22 output feature names produced by ``add_features``.
    #
    # Args:
    #     transformer: Calling ``FunctionTransformer`` instance (unused; required
    #         by scikit-learn's ``feature_names_out`` callback protocol).
    #     input_features: Optional input feature names (unused).
    #
    # Returns:
    #     1D object-dtype ``np.ndarray`` of the 22 model column names.
    #
    # Invariant:
    #     Defined at module top level so scikit-learn pipelines containing
    #     ``FunctionTransformer`` can be pickled cleanly.
    return np.asarray(MODEL_NUMERIC_COLUMNS + MODEL_CATEGORICAL_COLUMNS, dtype=object)


def signed_log1p(x):
    # Apply ``sign(x) * log(1 + |x|)`` element-wise to compress heavy tails.
    #
    # Args:
    #     x: Array-like numeric values (e.g. ``LeadTime``, ``ADR``, ``TotalStayCost``).
    #
    # Returns:
    #     Array of transformed values preserving zeros and negative signs.
    #
    # Invariant:
    #     Defined at module top level for pipeline pickling and used before
    #     ``RobustScaler`` in ``scaled_ohe`` to tame skewed monetary/duration values.
    return np.sign(x) * np.log1p(np.abs(x))


class RareCategoryGrouper(TransformerMixin, BaseEstimator):
    # Bucket infrequent categories into ``__OTHER__`` while keeping ``Missing`` separate.
    #
    # Fits category frequency thresholds strictly on training data and outputs
    # ``pandas.Categorical`` columns with fixed category vocabularies.

    def __init__(self, min_frequency: int = 10, missing_label: str = "Missing", other_label: str = "__OTHER__"):
        # Initialise the rare-category grouper thresholds and sentinel labels.
        #
        # Args:
        #     min_frequency: Minimum training-fold row count required to keep a
        #         category as its own level (default ``10``).
        #     missing_label: Label assigned to null values so missingness stays
        #         distinct from rare categories (default ``"Missing"``).
        #     other_label: Bucket label for rare or unseen categories at
        #         transform time (default ``"__OTHER__"``).
        self.min_frequency = min_frequency
        self.missing_label = missing_label
        self.other_label = other_label

    def fit(self, X, y=None):
        # Learn per-column allowed category lists from the training fold only.
        #
        # Args:
        #     X: Training DataFrame (or array-like) of categorical columns.
        #     y: Ignored target array (unsupervised transformer; zero target encoding).
        #
        # Returns:
        #     ``self`` with ``feature_names_in_`` and ``categories_`` fitted.
        df = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        self.categories_ = {}
        for col in df.columns:
            counts = df[col].astype("string").fillna(self.missing_label).astype(str).value_counts()
            kept = sorted(counts[counts >= self.min_frequency].index.tolist())
            # Guarantee both sentinel levels exist so transform never yields NaN codes.
            for special in (self.other_label, self.missing_label):
                if special not in kept:
                    kept.append(special)
            self.categories_[col] = kept
        return self

    def transform(self, X):
        # Map rare or unseen categories to ``other_label`` and cast to ``Categorical``.
        #
        # Args:
        #     X: DataFrame (or array-like) with the columns seen during ``fit``.
        #
        # Returns:
        #     Copy of ``X`` where each column is a ``pd.Categorical`` locked to
        #     the training-fold category list.
        #
        # Invariant:
        #     Locking ``categories=allowed`` guarantees identical category levels
        #     between training and serving (zero train/serve skew for LightGBM/XGBoost).
        df = pd.DataFrame(X).copy()
        for col, allowed in self.categories_.items():
            vals = df[col].astype("string").fillna(self.missing_label).astype(str)
            vals = vals.where(vals.isin(allowed), self.other_label)
            df[col] = pd.Categorical(vals, categories=allowed)
        return df

    def get_feature_names_out(self, input_features=None):
        # Return output column names unchanged for scikit-learn DataFrame output.
        #
        # Args:
        #     input_features: Optional input feature names (ignored; uses fitted names).
        #
        # Returns:
        #     1D object-dtype ``np.ndarray`` of fitted input column names.
        return np.asarray(self.feature_names_in_, dtype=object)


def build_preprocessor(name: str) -> Pipeline:
    # Build an unfitted feature-engineering and preprocessing pipeline for branch ``name``.
    #
    # Args:
    #     name: Preprocessing branch name, either ``"native_cat"`` (median
    #         imputation + native ``Categorical`` levels for tree boosters) or
    #         ``"scaled_ohe"`` (log/robust/standard scaling + one-hot encoding for
    #         linear and bagging models).
    #
    # Returns:
    #     Unfitted scikit-learn ``Pipeline`` with steps ``("engineer", ...)`` and
    #     ``("columns", ...)``. Raises ``ValueError`` for unknown branch names.
    #
    # Invariant:
    #     All learned statistics (medians, scalers, category lists, OHE columns)
    #     are completely unsupervised and fitted strictly inside CV training folds.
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
