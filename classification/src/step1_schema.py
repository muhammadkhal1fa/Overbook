# Shared schema, leakage firewall, normalization, and grouping keys for Task B.
#
# This module is the single source of truth for which H2 columns are allowed at
# booking time, which columns are banned to prevent target leakage, how raw
# inputs are cleaned identically during training and serving, and how related
# bookings are grouped so they never straddle a train/holdout or CV split.
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "IsCanceled"

MONTHS = {
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11, "December": 12,
}

# Exact 31 columns present in the raw H2 CSV export.
SOURCE_COLUMNS = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateMonth",
    "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth", "StaysInWeekendNights",
    "StaysInWeekNights", "Adults", "Children", "Babies", "Meal", "Country",
    "MarketSegment", "DistributionChannel", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled", "ReservedRoomType",
    "AssignedRoomType", "BookingChanges", "DepositType", "Agent", "Company",
    "DaysInWaitingList", "CustomerType", "ADR", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests", "ReservationStatus", "ReservationStatusDate",
]

RAW_NUMERIC_PREBOOKING = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateDayOfMonth", "StaysInWeekendNights",
    "StaysInWeekNights", "Adults", "Children", "Babies", "ADR", "IsCompany",
]

RAW_CATEGORICAL_PREBOOKING = [
    "ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "Agent", "CustomerType",
]

PREBOOKING_COLUMNS = RAW_NUMERIC_PREBOOKING + RAW_CATEGORICAL_PREBOOKING

NUMERIC_SOURCE_COLUMNS = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "BookingChanges", "DaysInWaitingList", "ADR",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]

# String placeholders in raw CSV/API inputs treated as missing values.
NA_MARKERS = {"NULL", "N/A", "NA", "NAN", "NONE", "?", "-", ""}

# Leakage firewall: post-booking updates, target proxies, and identifiers that
# must never enter model features at the instant of booking.
BANNED = {
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "ArrivalDateWeekNumber",
    "Company",
    "IsCanceled",
    "SourceRowNumber",
    "RequiredCarParkingSpaces",
    "DepositType",
    "TotalOfSpecialRequests",
    "Country",
    "PreviousCancellations",
    "IsRepeatedGuest",
    "PreviousBookingsNotCanceled",
}

# Market segments where one agency/corporate booker often submits multi-room blocks.
AGENCY_SEGMENTS = {"Groups", "Offline TA/TO", "Online TA", "Corporate"}


def assert_no_leakage(columns) -> None:
    # Verify that none of the provided column names are in the banned leakage set.
    #
    # Args:
    #     columns: Iterable of column names to check against ``BANNED``.
    #
    # Returns:
    #     None. Raises ``AssertionError`` listing any offending columns if a
    #     leakage or post-booking column is present.
    #
    # Invariant:
    #     Acts as a hard leakage firewall enforced during data preparation and
    #     feature engineering so post-booking columns can never reach a model.
    hit = set(columns) & BANNED
    if hit:
        raise AssertionError(f"leakage: banned column(s) selected -> {sorted(hit)}")


def clean_agent_id(series: pd.Series) -> pd.Series:
    # Normalise raw travel-agent identifiers into consistent string or missing values.
    #
    # Args:
    #     series: Series of raw ``Agent`` values (strings, floats like ``"9.0"``,
    #         or NA markers like ``"NULL"``).
    #
    # Returns:
    #     Object-dtype ``pd.Series`` containing stripped agent ID strings with
    #     trailing ``".0"`` removed and NA markers converted to ``pd.NA``.
    #
    # Invariant:
    #     Ensures numeric IDs stored as floats during CSV parsing match integer or
    #     string IDs sent at serving time (zero train/serve skew).
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.mask(cleaned.isin(NA_MARKERS))
    # CSV float coercion often turns agent "9" into "9.0"; strip the ".0" suffix.
    numeric_string = cleaned.str.fullmatch(r"\d+\.0", na=False)
    cleaned = cleaned.mask(numeric_string, cleaned.str.replace(r"\.0$", "", regex=True))
    return cleaned.astype(object)


def normalise_frame(frame: pd.DataFrame, numeric_columns) -> pd.DataFrame:
    # Clean a raw booking DataFrame into consistent strings, nulls, and numbers.
    #
    # Strips whitespace from every cell, turns NA marker strings into ``NaN``,
    # parses the specified numeric columns (converting boolean-like ``IsCompany``
    # text to ``0``/``1`` first), and standardises ``Agent`` IDs when present.
    #
    # Args:
    #     frame: Input DataFrame or dict-like booking payload.
    #     numeric_columns: Iterable of column names to coerce to numeric dtype.
    #
    # Returns:
    #     Cleaned copy of the input ``pd.DataFrame`` with standardised missing
    #     values, parsed numeric columns, and normalised ``Agent`` strings.
    #
    # Invariant:
    #     Shared by both offline data prep and online feature engineering/serving
    #     so train and inference apply identical parsing (zero train/serve skew).
    df = pd.DataFrame(frame).copy()
    for column in df.columns:
        df[column] = df[column].astype("string").str.strip()
    df = df.replace(list(NA_MARKERS), np.nan)
    for column in numeric_columns:
        if column in df.columns:
            if column == "IsCompany":
                values = df[column].astype("string").str.lower()
                df[column] = values.replace({"true": "1", "false": "0", "yes": "1", "no": "0"})
            df[column] = pd.to_numeric(df[column], errors="coerce")
    if "Agent" in df.columns:
        df["Agent"] = clean_agent_id(df["Agent"])
    return df


def _hash_strings(values: pd.Series) -> np.ndarray:
    # Deterministically hash a Series of strings into 64-bit unsigned integers.
    #
    # Args:
    #     values: ``pd.Series`` of pipe-joined key strings.
    #
    # Returns:
    #     1D ``np.ndarray`` of ``np.uint64`` hash digests aligned to ``values``.
    return pd.util.hash_pandas_object(values, index=False).to_numpy(dtype=np.uint64)


def _join_pipe(frame: pd.DataFrame) -> pd.Series:
    # Concatenate all columns of a DataFrame row-wise with ``"|"`` separators.
    #
    # Args:
    #     frame: DataFrame whose columns form a composite key.
    #
    # Returns:
    #     String-dtype ``pd.Series`` with each row's values joined by ``"|"``.
    cols = list(frame.columns)
    first = frame[cols[0]].astype("string")
    if len(cols) == 1:
        return first
    return first.str.cat([frame[col].astype("string") for col in cols[1:]], sep="|")


def fine_group_key(df: pd.DataFrame) -> np.ndarray:
    # Compute a fine-grained booking group hash from all 17 pre-booking fields.
    #
    # Rows with identical pre-booking attributes (e.g. duplicate room bookings
    # within a single reservation) receive the same ``uint64`` key.
    #
    # Args:
    #     df: DataFrame containing every column in ``PREBOOKING_COLUMNS``.
    #
    # Returns:
    #     1D ``np.ndarray`` of ``np.uint64`` hashes, one per row. Raises
    #     ``ValueError`` if any pre-booking column is missing.
    #
    # Invariant:
    #     Used alongside ``coarse_group_key`` to verify zero near-duplicate
    #     leakage between train and holdout splits.
    missing = [column for column in PREBOOKING_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"fine_group_key needs pre-booking columns; missing: {missing}")
    frame = df[PREBOOKING_COLUMNS].astype("string").fillna("<NA>")
    for column in frame.columns:
        frame[column] = frame[column].str.strip()
    return _hash_strings(_join_pipe(frame))


def coarse_group_key(df: pd.DataFrame) -> np.ndarray:
    # Compute the primary splitting group key linking multi-room agency blocks.
    #
    # For agency or group bookings (an ``Agent`` ID is present or
    # ``MarketSegment`` is in ``AGENCY_SEGMENTS``), rows are grouped by
    # ``(agent, arrival_date, booking_date, segment)`` so all rooms booked by the
    # same agency on the same day for the same arrival stay together. All other
    # bookings fall back to ``fine_group_key``.
    #
    # Args:
    #     df: DataFrame containing every column in ``PREBOOKING_COLUMNS``.
    #
    # Returns:
    #     1D ``np.ndarray`` of ``np.uint64`` group IDs, one per row. Raises
    #     ``ValueError`` if any pre-booking column is missing.
    #
    # Invariant:
    #     Serves as the grouping key for ``StratifiedGroupKFold`` in both the
    #     train/holdout split and cross-validation so one booker never sits on
    #     both sides of a split.
    missing = [column for column in PREBOOKING_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"coarse_group_key needs pre-booking columns; missing: {missing}")
    fine = fine_group_key(df)

    # Reconstruct exact arrival and booking dates (arrival - LeadTime days).
    year = pd.to_numeric(df["ArrivalDateYear"], errors="coerce")
    month = df["ArrivalDateMonth"].astype("string").str.strip().map(MONTHS)
    day = pd.to_numeric(df["ArrivalDateDayOfMonth"], errors="coerce")
    arrival = pd.to_datetime(
        pd.DataFrame({"year": year, "month": pd.to_numeric(month, errors="coerce"), "day": day}),
        errors="coerce",
    )
    lead = pd.to_numeric(df["LeadTime"], errors="coerce")
    booking = arrival - pd.to_timedelta(lead, unit="D")

    # Group agency/corporate multi-room reservations even when room types or guests differ.
    agent = clean_agent_id(df["Agent"])
    segment = df["MarketSegment"].astype("string").str.strip()
    is_group = agent.notna() | segment.isin(AGENCY_SEGMENTS)

    parts = pd.DataFrame(
        {
            "agent": agent.astype("string"),
            "arrival": arrival.dt.strftime("%Y-%m-%d").astype("string"),
            "booking": booking.dt.strftime("%Y-%m-%d").astype("string"),
            "segment": segment,
        }
    ).fillna("<NA>")
    coarse_hash = _hash_strings(_join_pipe(parts))
    return np.where(is_group.to_numpy(), coarse_hash, fine)
