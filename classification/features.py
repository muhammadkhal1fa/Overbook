"""Feature engineering and the three model-specific preprocessing branches."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler, TargetEncoder

from classification.schema import (
    MONTHS,
    NA_MARKERS,
    PREBOOKING_COLUMNS,
    RAW_CATEGORICAL_PREBOOKING,
    RAW_NUMERIC_PREBOOKING,
    assert_no_leakage,
    clean_agent_id,
)

ENGINEERED_NUMERIC_EXTRA = [
    "TotalNights", "WeekendRatio", "TotalGuests", "HasChildren", "IsZeroGuests",
    "HasAnomalousBabies", "TotalStayCost", "ADRPerGuest", "IsZeroADR",
    "PreviousBookingsTotal", "PriorCancelRate", "HasPriorHistory",
    "ArrivalMonthNum", "ArrivalMonthSin", "ArrivalMonthCos", "ArrivalDayOfWeek",
    "IsWeekendArrival", "ArrivalWeekISO", "ArrivalDayOfYear", "BookingMonth",
    "BookingDayOfWeek", "HasAgent", "HasSpecialRequests", "HasParking",
]

ENGINEERED_NUMERIC_COLS = RAW_NUMERIC_PREBOOKING + ENGINEERED_NUMERIC_EXTRA

ENGINEERED_CAT_COLS = RAW_CATEGORICAL_PREBOOKING + [
    "Agent_MarketSegment", "Country_MarketSegment", "Deposit_MarketSegment",
]

HIGH_CARD_CAT_COLS = [
    "Country", "Agent", "Agent_MarketSegment", "Country_MarketSegment",
    "Deposit_MarketSegment",
]
LOW_CARD_CAT_COLS = [column for column in ENGINEERED_CAT_COLS if column not in HIGH_CARD_CAT_COLS]

SKEWED_NUMERIC_COLS = [
    "LeadTime", "ADR", "TotalStayCost", "ADRPerGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "PreviousBookingsTotal",
]
NON_SKEWED_NUMERIC_COLS = [column for column in ENGINEERED_NUMERIC_COLS if column not in SKEWED_NUMERIC_COLS]


def _normalise_input(frame: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(frame).copy()
    for column in df.columns:
        df[column] = df[column].astype("string").str.strip()
    df = df.replace(list(NA_MARKERS), np.nan)
    for column in RAW_NUMERIC_PREBOOKING:
        if column in df.columns:
            if column == "IsCompany":
                values = df[column].astype("string").str.lower()
                df[column] = values.replace({"true": "1", "false": "0", "yes": "1", "no": "0"})
            df[column] = pd.to_numeric(df[column], errors="coerce")
    if "Agent" in df.columns:
        df["Agent"] = clean_agent_id(df["Agent"])
    return df


class BookingFeatureEngineer(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.n_features_in_ = pd.DataFrame(X).shape[1]
        self.feature_names_in_ = np.asarray(pd.DataFrame(X).columns, dtype=object)
        return self

    def transform(self, X):
        df = _normalise_input(X)
        missing = [column for column in PREBOOKING_COLUMNS if column not in df.columns]
        if missing:
            raise ValueError(f"pre-booking columns missing: {missing}")
        assert_no_leakage(df.columns)

        out = pd.DataFrame(index=df.index)
        for column in RAW_NUMERIC_PREBOOKING:
            out[column] = df[column].astype("float64")

        children = out["Children"].fillna(0.0)
        babies = out["Babies"].fillna(0.0)
        adults = out["Adults"].fillna(0.0)
        weekend = out["StaysInWeekendNights"].fillna(0.0)
        week = out["StaysInWeekNights"].fillna(0.0)
        adr = out["ADR"]
        prev_cancel = out["PreviousCancellations"].fillna(0.0)
        prev_keep = out["PreviousBookingsNotCanceled"].fillna(0.0)

        total_nights = weekend + week
        total_guests = adults + children + babies
        prev_total = prev_cancel + prev_keep

        out["TotalNights"] = total_nights
        out["WeekendRatio"] = weekend / np.maximum(total_nights, 1.0)
        out["TotalGuests"] = total_guests
        out["HasChildren"] = ((children + babies) > 0).astype("float64")
        out["IsZeroGuests"] = (total_guests == 0).astype("float64")
        out["HasAnomalousBabies"] = (babies > 4).astype("float64")
        out["TotalStayCost"] = adr * total_nights
        out["ADRPerGuest"] = adr / np.maximum(total_guests, 1.0)
        out["IsZeroADR"] = (adr <= 0).astype("float64")
        out["PreviousBookingsTotal"] = prev_total
        out["PriorCancelRate"] = prev_cancel / np.maximum(prev_total, 1.0)
        out["HasPriorHistory"] = (prev_total > 0).astype("float64")

        month_num = df["ArrivalDateMonth"].map(MONTHS)
        month_num = pd.to_numeric(month_num, errors="coerce")
        angle = 2 * np.pi * (month_num.astype("float64") - 1) / 12.0
        out["ArrivalMonthNum"] = month_num.astype("float64")
        out["ArrivalMonthSin"] = np.sin(angle)
        out["ArrivalMonthCos"] = np.cos(angle)

        arrival = pd.to_datetime(
            pd.DataFrame(
                {
                    "year": out["ArrivalDateYear"],
                    "month": month_num.astype("float64"),
                    "day": out["ArrivalDateDayOfMonth"],
                }
            ),
            errors="coerce",
        )
        day_of_week = arrival.dt.dayofweek.astype("float64")
        out["ArrivalDayOfWeek"] = day_of_week
        out["IsWeekendArrival"] = (day_of_week >= 5).astype("float64")
        iso = arrival.dt.isocalendar()
        out["ArrivalWeekISO"] = iso["week"].astype("float64") if len(iso) else np.nan
        out["ArrivalDayOfYear"] = arrival.dt.dayofyear.astype("float64")

        booking = arrival - pd.to_timedelta(out["LeadTime"], unit="D")
        out["BookingMonth"] = booking.dt.month.astype("float64")
        out["BookingDayOfWeek"] = booking.dt.dayofweek.astype("float64")

        out["HasAgent"] = df["Agent"].notna().astype("float64")
        out["HasSpecialRequests"] = (out["TotalOfSpecialRequests"].fillna(0.0) > 0).astype("float64")
        out["HasParking"] = (out["RequiredCarParkingSpaces"].fillna(0.0) > 0).astype("float64")

        for column in ENGINEERED_CAT_COLS:
            if column in df.columns:
                out[column] = df[column].astype("string").fillna("Missing").astype(str)
        for column, left, right in (
            ("Agent_MarketSegment", "Agent", "MarketSegment"),
            ("Country_MarketSegment", "Country", "MarketSegment"),
            ("Deposit_MarketSegment", "DepositType", "MarketSegment"),
        ):
            out[column] = (
                df[left].astype("string").fillna("Missing").astype(str)
                + "_"
                + df[right].astype("string").fillna("Missing").astype(str)
            )

        return out[ENGINEERED_NUMERIC_COLS + ENGINEERED_CAT_COLS]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(ENGINEERED_NUMERIC_COLS + ENGINEERED_CAT_COLS, dtype=object)


class RareCategoryGrouper(TransformerMixin, BaseEstimator):
    def __init__(self, min_frequency: int = 10):
        self.min_frequency = min_frequency

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.categories_ = {}
        for column in frame.columns:
            values = frame[column].astype("string").fillna("Missing").astype(str)
            counts = values.value_counts()
            kept = sorted(counts[counts >= self.min_frequency].index)
            self.categories_[column] = kept + [extra for extra in ("__OTHER__", "Missing") if extra not in kept]
        return self

    def transform(self, X):
        frame = pd.DataFrame(X)
        out = {}
        for column in self.feature_names_in_:
            values = frame[column].astype("string").fillna("Missing").astype(str)
            values = values.where(values.isin(self.categories_[column]), "__OTHER__")
            out[column] = pd.Categorical(values, categories=self.categories_[column])
        return pd.DataFrame(out, index=frame.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.proportions_ = {}
        for column in frame.columns:
            values = frame[column].astype("string").fillna("Missing").astype(str)
            self.proportions_[column] = values.value_counts(normalize=True).to_dict()
        return self

    def transform(self, X):
        frame = pd.DataFrame(X)
        out = {}
        for column in self.feature_names_in_:
            values = frame[column].astype("string").fillna("Missing").astype(str)
            out[f"{column}_freq"] = values.map(self.proportions_[column]).fillna(0.0).astype(float)
        return pd.DataFrame(out, index=frame.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{column}_freq" for column in self.feature_names_in_], dtype=object)


class SignedLog1pTransformer(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1] if np.asarray(X).ndim > 1 else 1
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        return np.sign(values) * np.log1p(np.abs(values))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_preprocessor(name: str) -> Pipeline:
    return Pipeline([("engineer", BookingFeatureEngineer()), ("columns", _build_columns(name))])


def _build_columns(name: str) -> ColumnTransformer:
    if name == "native_cat":
        return ColumnTransformer(
            [
                ("num", SimpleImputer(strategy="median", add_indicator=True), ENGINEERED_NUMERIC_COLS),
                ("cat", RareCategoryGrouper(min_frequency=10), ENGINEERED_CAT_COLS),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")

    if name == "tree_target_enc":
        return ColumnTransformer(
            [
                ("num", SimpleImputer(strategy="median", add_indicator=True), ENGINEERED_NUMERIC_COLS),
                ("high_te", TargetEncoder(cv=5, smooth="auto", target_type="binary", random_state=42), HIGH_CARD_CAT_COLS),
                ("high_freq", FrequencyEncoder(), HIGH_CARD_CAT_COLS),
                ("low_ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), LOW_CARD_CAT_COLS),
            ],
            remainder="drop",
            sparse_threshold=0.0,
            verbose_feature_names_out=False,
        )

    if name == "linear_neural":
        return ColumnTransformer(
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
                    SKEWED_NUMERIC_COLS,
                ),
                (
                    "num_rest",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    NON_SKEWED_NUMERIC_COLS,
                ),
                (
                    "high_te",
                    Pipeline(
                        [
                            ("te", TargetEncoder(cv=5, smooth="auto", target_type="binary", random_state=42)),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    HIGH_CARD_CAT_COLS,
                ),
                (
                    "high_freq",
                    Pipeline(
                        [
                            ("freq", FrequencyEncoder()),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    HIGH_CARD_CAT_COLS,
                ),
                ("low_ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), LOW_CARD_CAT_COLS),
            ],
            remainder="drop",
            sparse_threshold=0.0,
            verbose_feature_names_out=False,
        )

    raise ValueError(f"unknown preprocessing: {name}")


PREPROCESSINGS = ("native_cat", "tree_target_enc", "linear_neural")
