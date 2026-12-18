# Shared schema, leakage firewall, normalization, and grouping keys for Task B.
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

# Leakage firewall: post-booking updates, target proxies, and booking identifiers.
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
    hit = set(columns) & BANNED
    if hit:
        raise AssertionError(f"leakage: banned column(s) selected -> {sorted(hit)}")


def clean_agent_id(series: pd.Series) -> pd.Series:
    # Normalise raw travel-agent identifiers into consistent string or missing values.
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.mask(cleaned.isin(NA_MARKERS))
    # CSV float coercion often turns agent "9" into "9.0"; strip the ".0" suffix.
    numeric_string = cleaned.str.fullmatch(r"\d+\.0", na=False)
    cleaned = cleaned.mask(numeric_string, cleaned.str.replace(r"\.0$", "", regex=True))
    return cleaned.astype(object)


def normalise_frame(frame: pd.DataFrame, numeric_columns) -> pd.DataFrame:
    # Clean a raw booking DataFrame into consistent strings, nulls, and numbers.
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
    return pd.util.hash_pandas_object(values, index=False).to_numpy(dtype=np.uint64)


def _join_pipe(frame: pd.DataFrame) -> pd.Series:
    # Concatenate all columns of a DataFrame row-wise with ``"|"`` separators.
    cols = list(frame.columns)
    first = frame[cols[0]].astype("string")
    if len(cols) == 1:
        return first
    return first.str.cat([frame[col].astype("string") for col in cols[1:]], sep="|")


def fine_group_key(df: pd.DataFrame) -> np.ndarray:
    # Compute a fine-grained booking group hash from all 17 pre-booking fields.
    missing = [column for column in PREBOOKING_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"fine_group_key needs pre-booking columns; missing: {missing}")
    frame = df[PREBOOKING_COLUMNS].astype("string").fillna("<NA>")
    for column in frame.columns:
        frame[column] = frame[column].str.strip()
    return _hash_strings(_join_pipe(frame))


def coarse_group_key(df: pd.DataFrame) -> np.ndarray:
    # Compute the primary splitting group key linking multi-room agency blocks.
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
