"""Single source of truth for columns, the leakage firewall and grouping.

Every other module imports its column constants from here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "IsCanceled"

MONTHS = {
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11, "December": 12,
}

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
    "StaysInWeekNights", "Adults", "Children", "Babies", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled", "ADR",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests", "IsCompany",
]

RAW_CATEGORICAL_PREBOOKING = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "Agent", "CustomerType",
]

PREBOOKING_COLUMNS = RAW_NUMERIC_PREBOOKING + RAW_CATEGORICAL_PREBOOKING

NUMERIC_SOURCE_COLUMNS = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "BookingChanges", "DaysInWaitingList", "ADR",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]

NA_MARKERS = {"NULL", "N/A", "NA", "NAN", "NONE", "?", "-", ""}

BANNED_REASONS = {
    "ReservationStatus": (
        "direct_outcome",
        "Direct outcome recorded after the decision; label leakage.",
    ),
    "ReservationStatusDate": (
        "direct_outcome",
        "Direct outcome date recorded after the decision; label leakage.",
    ),
    "AssignedRoomType": (
        "post_booking",
        "Assigned at check-in, after the Book Now prediction point; temporal leakage.",
    ),
    "BookingChanges": (
        "post_booking",
        "Amendments made after the booking; temporal leakage.",
    ),
    "DaysInWaitingList": (
        "post_booking",
        "Waiting-list time before confirmation; temporal leakage.",
    ),
    "ArrivalDateWeekNumber": (
        "inconsistent",
        "53.8% disagrees with the actual arrival date; raw ArrivalDateMonth is used instead.",
    ),
    "Company": (
        "mostly_missing",
        "Raw 95.35%-NULL ID; replaced by the binary IsCompany feature.",
    ),
    "IsCanceled": (
        "target",
        "Label: kept as y only, never as a model feature.",
    ),
    "SourceRowNumber": (
        "identifier",
        "Row identifier; no signal and leaks ordering.",
    ),
}

BANNED = set(BANNED_REASONS)

AGENCY_SEGMENTS = {"Groups", "Offline TA/TO", "Online TA", "Corporate"}


def assert_no_leakage(columns) -> None:
    hit = set(columns) & BANNED
    if hit:
        raise AssertionError(f"leakage: banned column(s) selected -> {sorted(hit)}")


def clean_agent_id(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.mask(cleaned.isin(NA_MARKERS))
    numeric_string = cleaned.str.fullmatch(r"\d+\.0", na=False)
    cleaned = cleaned.mask(numeric_string, cleaned.str.replace(r"\.0$", "", regex=True))
    return cleaned.astype(object)


def _hash_strings(values: pd.Series) -> np.ndarray:
    return pd.util.hash_pandas_object(values, index=False).to_numpy(dtype=np.uint64)


def _join_pipe(frame: pd.DataFrame) -> pd.Series:
    cols = list(frame.columns)
    first = frame[cols[0]].astype("string")
    if len(cols) == 1:
        return first
    return first.str.cat([frame[col].astype("string") for col in cols[1:]], sep="|")


def fine_group_key(df: pd.DataFrame) -> np.ndarray:
    missing = [column for column in PREBOOKING_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"fine_group_key needs pre-booking columns; missing: {missing}")
    frame = df[PREBOOKING_COLUMNS].astype("string").fillna("<NA>")
    for column in frame.columns:
        frame[column] = frame[column].str.strip()
    return _hash_strings(_join_pipe(frame))


def coarse_group_key(df: pd.DataFrame) -> np.ndarray:
    missing = [column for column in PREBOOKING_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"coarse_group_key needs pre-booking columns; missing: {missing}")
    fine = fine_group_key(df)

    year = pd.to_numeric(df["ArrivalDateYear"], errors="coerce")
    month = df["ArrivalDateMonth"].astype("string").str.strip().map(MONTHS)
    day = pd.to_numeric(df["ArrivalDateDayOfMonth"], errors="coerce")
    arrival = pd.to_datetime(
        pd.DataFrame({"year": year, "month": pd.to_numeric(month, errors="coerce"), "day": day}),
        errors="coerce",
    )
    lead = pd.to_numeric(df["LeadTime"], errors="coerce")
    booking = arrival - pd.to_timedelta(lead, unit="D")

    agent = clean_agent_id(df["Agent"])
    segment = df["MarketSegment"].astype("string").str.strip()
    is_group = agent.notna() | segment.isin(AGENCY_SEGMENTS)

    parts = pd.DataFrame(
        {
            "agent": agent.astype("string"),
            "arrival": arrival.dt.strftime("%Y-%m-%d").astype("string"),
            "booking": booking.dt.strftime("%Y-%m-%d").astype("string"),
            "country": df["Country"].astype("string").str.strip(),
            "segment": segment,
            "deposit": df["DepositType"].astype("string").str.strip(),
        }
    ).fillna("<NA>")
    coarse_hash = _hash_strings(_join_pipe(parts))
    return np.where(is_group.to_numpy(), coarse_hash, fine)
