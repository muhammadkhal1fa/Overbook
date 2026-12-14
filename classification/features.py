"""Feature engineering and model-specific preprocessing branches.

All stateful transformations (imputation, scaling, rare-category grouping,
frequency encoding, and coarse-group-aware target encoding) are fitted strictly
inside each training fold. PCA/LDA use the purely unsupervised
``linear_unsupervised`` branch (zero target encoding).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from classification.schema import (
    MONTHS,
    NA_MARKERS,
    PREBOOKING_COLUMNS,
    RAW_CATEGORICAL_PREBOOKING,
    RAW_NUMERIC_PREBOOKING,
    assert_no_leakage,
    clean_agent_id,
    coarse_group_key,
)

ENGINEERED_NUMERIC_EXTRA = [
    "TotalNights", "WeekendRatio", "TotalGuests", "HasChildren", "IsNoAdultWithKids",
    "TotalStayCost", "ADRPerGuest", "IsZeroADR",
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

RAW_HIGH_CARD_CAT_COLS = ["Country", "Agent"]
RAW_LOW_CARD_CAT_COLS = [column for column in RAW_CATEGORICAL_PREBOOKING if column not in RAW_HIGH_CARD_CAT_COLS]

SKEWED_NUMERIC_COLS = [
    "LeadTime", "ADR", "TotalStayCost", "ADRPerGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "PreviousBookingsTotal",
]
NON_SKEWED_NUMERIC_COLS = [column for column in ENGINEERED_NUMERIC_COLS if column not in SKEWED_NUMERIC_COLS]

RAW_SKEWED_NUMERIC_COLS = [
    "LeadTime", "ADR", "PreviousCancellations", "PreviousBookingsNotCanceled",
]
RAW_NON_SKEWED_NUMERIC_COLS = [column for column in RAW_NUMERIC_PREBOOKING if column not in RAW_SKEWED_NUMERIC_COLS]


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
    """Stateless row-local feature transformer over the 24 pre-booking fields.

    Parameters
    ----------
    include_engineered : bool, default=True
        When True, outputs the 24 raw columns + 26 engineered columns (50 total).
        When False, outputs only the cleaned 24 raw pre-booking columns (for
        raw-vs-engineered ablation studies).
    """

    def __init__(self, include_engineered: bool = True):
        self.include_engineered = include_engineered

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
            out[column] = df[column].astype("float64")

        if not self.include_engineered:
            for column in RAW_CATEGORICAL_PREBOOKING:
                out[column] = df[column].astype("string").fillna("Missing").astype(str)
            return out[RAW_NUMERIC_PREBOOKING + RAW_CATEGORICAL_PREBOOKING]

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
        out["IsNoAdultWithKids"] = ((adults == 0.0) & ((children + babies) > 0.0)).astype("float64")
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

        for column in RAW_CATEGORICAL_PREBOOKING:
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
        if self.include_engineered:
            return np.asarray(ENGINEERED_NUMERIC_COLS + ENGINEERED_CAT_COLS, dtype=object)
        return np.asarray(RAW_NUMERIC_PREBOOKING + RAW_CATEGORICAL_PREBOOKING, dtype=object)


class RareCategoryGrouper(TransformerMixin, BaseEstimator):
    """Fold-fitted rare-category grouper keeping real Missing separate from __OTHER__."""

    def __init__(
        self,
        min_frequency: int = 10,
        missing_label: str = "Missing",
        other_label: str = "__OTHER__",
        as_str: bool = False,
    ):
        self.min_frequency = min_frequency
        self.missing_label = missing_label
        self.other_label = other_label
        self.as_str = as_str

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
            if self.as_str:
                out[column] = values.astype(object)
            else:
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


class CoarseGroupTargetEncoder(TransformerMixin, BaseEstimator):
    """Out-of-fold empirical-Bayes target encoder using coarse-group StratifiedGroupKFold.

    Unlike sklearn's ``TargetEncoder(cv=5)`` (which uses random stratified internal
    folds and therefore leaks targets between duplicate twins and sibling rooms),
    this encoder computes ``coarse_group_key`` on the incoming pre-booking columns
    so no twin or sibling room can ever leak its label into another member of the
    same reservation event during ``fit_transform``.
    """

    def __init__(self, columns: tuple[str, ...] | list[str], n_splits: int = 5, smooth: float = 10.0, seed: int = 42):
        self.columns = tuple(columns)
        self.n_splits = n_splits
        self.smooth = smooth
        self.seed = seed

    def _fit_mapping(self, frame: pd.DataFrame, y: np.ndarray) -> tuple[float, dict[str, dict[str, float]]]:
        prior = float(np.mean(y))
        mappings: dict[str, dict[str, float]] = {}
        y_series = pd.Series(y, index=frame.index, dtype=float)
        for column in self.columns:
            values = frame[column].astype("string").fillna("Missing").astype(str)
            stats = y_series.groupby(values).agg(["count", "sum"])
            smoothed = (stats["sum"] + self.smooth * prior) / (stats["count"] + self.smooth)
            mappings[column] = smoothed.to_dict()
        return prior, mappings

    def _apply_mapping(self, frame: pd.DataFrame, prior: float, mappings: dict[str, dict[str, float]]) -> np.ndarray:
        cols = []
        for column in self.columns:
            values = frame[column].astype("string").fillna("Missing").astype(str)
            encoded = values.map(mappings[column]).fillna(prior).to_numpy(dtype=float)
            cols.append(encoded)
        return np.column_stack(cols) if cols else np.empty((len(frame), 0), dtype=float)

    def fit(self, X, y):
        frame = pd.DataFrame(X)
        y_arr = np.asarray(y, dtype=float)
        self.prior_, self.mappings_ = self._fit_mapping(frame, y_arr)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        if y is None:
            raise ValueError("CoarseGroupTargetEncoder requires y during fit_transform")
        frame = pd.DataFrame(X)
        y_arr = np.asarray(y, dtype=int)
        self.prior_, self.mappings_ = self._fit_mapping(frame, y_arr.astype(float))

        groups = coarse_group_key(frame)
        unique_groups = np.unique(groups)
        pos_groups = len(np.unique(groups[y_arr == 1]))
        neg_groups = len(np.unique(groups[y_arr == 0]))
        effective_splits = min(self.n_splits, len(unique_groups), pos_groups, neg_groups)

        if effective_splits < 2:
            return np.full((len(frame), len(self.columns)), self.prior_, dtype=float)

        out = np.full((len(frame), len(self.columns)), self.prior_, dtype=float)
        splitter = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=self.seed)
        dummy = np.zeros((len(frame), 1))
        for train_idx, val_idx in splitter.split(dummy, y_arr, groups):
            fold_prior, fold_map = self._fit_mapping(frame.iloc[train_idx], y_arr[train_idx].astype(float))
            out[val_idx] = self._apply_mapping(frame.iloc[val_idx], fold_prior, fold_map)
        return out

    def transform(self, X):
        frame = pd.DataFrame(X)
        return self._apply_mapping(frame, self.prior_, self.mappings_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{column}_te" for column in self.columns], dtype=object)


def _column_sets(feature_set: str) -> dict[str, list[str]]:
    if feature_set == "engineered":
        return {
            "num_all": ENGINEERED_NUMERIC_COLS,
            "num_skew": SKEWED_NUMERIC_COLS,
            "num_rest": NON_SKEWED_NUMERIC_COLS,
            "cat_all": ENGINEERED_CAT_COLS,
            "cat_high": HIGH_CARD_CAT_COLS,
            "cat_low": LOW_CARD_CAT_COLS,
        }
    if feature_set == "raw":
        return {
            "num_all": RAW_NUMERIC_PREBOOKING,
            "num_skew": RAW_SKEWED_NUMERIC_COLS,
            "num_rest": RAW_NON_SKEWED_NUMERIC_COLS,
            "cat_all": RAW_CATEGORICAL_PREBOOKING,
            "cat_high": RAW_HIGH_CARD_CAT_COLS,
            "cat_low": RAW_LOW_CARD_CAT_COLS,
        }
    raise ValueError(f"unknown feature_set: {feature_set}; expected 'engineered' or 'raw'")


def build_preprocessor(name: str, feature_set: str = "engineered") -> Pipeline:
    include_engineered = feature_set == "engineered"
    return Pipeline(
        [
            ("engineer", BookingFeatureEngineer(include_engineered=include_engineered)),
            ("columns", _build_columns(name, feature_set=feature_set)),
        ]
    )


def _build_columns(name: str, feature_set: str = "engineered") -> ColumnTransformer:
    cols = _column_sets(feature_set)
    # Columns needed by CoarseGroupTargetEncoder to compute coarse_group_key + encode high-card cols
    te_input_cols = list(dict.fromkeys(PREBOOKING_COLUMNS + cols["cat_high"]))

    if name == "native_cat":
        return ColumnTransformer(
            [
                ("num", SimpleImputer(strategy="median", add_indicator=True), cols["num_all"]),
                ("cat", RareCategoryGrouper(min_frequency=10), cols["cat_all"]),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")

    if name == "catboost_cat":
        return ColumnTransformer(
            [
                ("num", SimpleImputer(strategy="median", add_indicator=True), cols["num_all"]),
                ("cat", RareCategoryGrouper(min_frequency=10, as_str=True), cols["cat_all"]),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")

    if name == "tree_target_enc":
        return ColumnTransformer(
            [
                ("num", SimpleImputer(strategy="median", add_indicator=True), cols["num_all"]),
                ("high_te", CoarseGroupTargetEncoder(columns=cols["cat_high"], n_splits=5, smooth=10.0, seed=42), te_input_cols),
                ("high_freq", FrequencyEncoder(), cols["cat_high"]),
                ("low_ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), cols["cat_low"]),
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
                    cols["num_skew"],
                ),
                (
                    "num_rest",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    cols["num_rest"],
                ),
                (
                    "high_te",
                    Pipeline(
                        [
                            ("te", CoarseGroupTargetEncoder(columns=cols["cat_high"], n_splits=5, smooth=10.0, seed=42)),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    te_input_cols,
                ),
                (
                    "high_freq",
                    Pipeline(
                        [
                            ("freq", FrequencyEncoder()),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    cols["cat_high"],
                ),
                ("low_ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), cols["cat_low"]),
            ],
            remainder="drop",
            sparse_threshold=0.0,
            verbose_feature_names_out=False,
        )

    if name == "linear_unsupervised":
        # Purely unsupervised preprocessing for PCA and LDA: ZERO target encoding.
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
                    cols["num_skew"],
                ),
                (
                    "num_rest",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    cols["num_rest"],
                ),
                (
                    "cat_ohe",
                    Pipeline(
                        [
                            ("rare", RareCategoryGrouper(min_frequency=10)),
                            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ]
                    ),
                    cols["cat_all"],
                ),
            ],
            remainder="drop",
            sparse_threshold=0.0,
            verbose_feature_names_out=False,
        )

    raise ValueError(f"unknown preprocessing: {name}")


PREPROCESSINGS = ("native_cat", "catboost_cat", "tree_target_enc", "linear_neural", "linear_unsupervised")
