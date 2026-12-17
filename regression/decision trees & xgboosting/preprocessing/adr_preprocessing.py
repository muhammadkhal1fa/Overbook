"""Modular, leakage-free preprocessing pipeline for Task A (ADR Regression on H2.csv)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import _check_feature_names_in, check_is_fitted

TARGET_COL = "ADR"
ADR_UPPER_BOUND = 1000.0

MONTH_MAP = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

DROP_COLS = [
    # Direct & Future Leakage
    "ReservationStatus",
    "ReservationStatusDate",
    "IsCanceled",
    # Post-Booking / Check-In Leakage
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "RequiredCarParkingSpaces",
    # Low Signal / Sparse / Redundant
    "Company",
    "PreviousBookingsNotCanceled",
    "PreviousCancellations",
    "Babies",
    # Excluded from the finalized 19-feature at-booking schema
    "TotalOfSpecialRequests",
]

NUMERIC_FEATURES = [
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateMonth_Num",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "TotalNights",
    "Adults",
    "Children",
    "IsRepeatedGuest",
]

LOW_CARD_CAT_FEATURES = [
    "Meal",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "CustomerType",
]

HIGH_CARD_CAT_FEATURES = ["Country", "Agent"]

FEATURE_COLS = NUMERIC_FEATURES + LOW_CARD_CAT_FEATURES + HIGH_CARD_CAT_FEATURES


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode categorical columns by their training-set relative frequency.

    Unseen categories at transform time are mapped to ``unknown_value`` (default 0.0).
    Compatible with both ``pandas.DataFrame`` and 2D ``numpy.ndarray`` inputs.
    """

    def __init__(self, unknown_value: float = 0.0) -> None:
        self.unknown_value = unknown_value

    @staticmethod
    def _to_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            df = X
        else:
            arr = np.asarray(X)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D input, got shape {arr.shape}.")
            df = pd.DataFrame(arr)
        if df.shape[0] == 0:
            raise ValueError("Input must contain at least one sample.")
        return df

    def fit(self, X: pd.DataFrame | np.ndarray, y=None) -> "FrequencyEncoder":
        df = self._to_dataframe(X)
        self.n_features_in_ = df.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        self.freq_maps_: list[dict] = []
        self.na_freqs_: list[float | None] = []
        n_rows = len(df)

        for j in range(self.n_features_in_):
            s = pd.Series(df.iloc[:, j], dtype=object)
            is_na = pd.isna(s)
            na_freq = float(is_na.sum() / n_rows) if is_na.any() else None
            counts = s[~is_na].value_counts(normalize=False)
            freq_map = {k: float(v / n_rows) for k, v in counts.items()}
            self.freq_maps_.append(freq_map)
            self.na_freqs_.append(na_freq)

        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["freq_maps_", "na_freqs_", "n_features_in_"])
        df = self._to_dataframe(X)
        if df.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {df.shape[1]}."
            )

        unknown = float(self.unknown_value)
        out = np.empty((len(df), self.n_features_in_), dtype=np.float64)

        for j in range(self.n_features_in_):
            s = pd.Series(df.iloc[:, j], dtype=object)
            is_na = pd.isna(s)
            mapped = s.map(self.freq_maps_[j]).astype("float64")
            if is_na.any():
                na_val = self.na_freqs_[j]
                mapped[is_na] = na_val if na_val is not None else unknown
            out[:, j] = mapped.fillna(unknown).to_numpy(dtype=np.float64)

        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, ["freq_maps_", "n_features_in_"])
        names = _check_feature_names_in(self, input_features)
        return np.asarray([f"{name}_freq" for name in names], dtype=object)


def load_and_clean_h2(csv_path: str | Path = "H2.csv") -> pd.DataFrame:
    """Load H2.csv, strip whitespace, remove extreme ADR outliers, and deduplicate."""
    df = pd.read_csv(csv_path)
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        # Convert to object dtype after stripping so sklearn SimpleImputer handles NAs cleanly in pandas 3+.
        df[col] = df[col].str.strip().astype(object)

    df = df[df[TARGET_COL] < ADR_UPPER_BOUND]
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic at-booking feature engineering and drop excluded columns."""
    out = df.copy()

    month_num = out["ArrivalDateMonth"].map(MONTH_MAP)
    if month_num.isna().any():
        bad_vals = out.loc[month_num.isna(), "ArrivalDateMonth"].unique().tolist()
        raise ValueError(f"Unrecognized ArrivalDateMonth values: {bad_vals}")

    out["ArrivalDateMonth_Num"] = month_num.astype("int64")
    out = out.drop(columns=["ArrivalDateMonth"])

    out["TotalNights"] = out["StaysInWeekendNights"] + out["StaysInWeekNights"]
    out = out.drop(columns=DROP_COLS, errors="ignore")
    return out


def build_preprocessor() -> ColumnTransformer:
    """Build the unfitted ColumnTransformer for numeric, low-card, and high-card features."""
    numeric_transformer = SimpleImputer(strategy="constant", fill_value=0)
    low_card_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    high_card_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("freq", FrequencyEncoder(unknown_value=0.0)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("low_card_cat", low_card_transformer, LOW_CARD_CAT_FEATURES),
            ("high_card_cat", high_card_transformer, HIGH_CARD_CAT_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def prepare_adr_dataset(
    csv_path: str | Path = "H2.csv",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load, clean, engineer features, and split H2.csv into train/test sets."""
    df = load_and_clean_h2(csv_path)
    df = engineer_features(df)

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    return train_test_split(X, y, test_size=test_size, random_state=random_state)
