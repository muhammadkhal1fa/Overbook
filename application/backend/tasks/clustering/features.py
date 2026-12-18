"""Clustering inputs: the cleaning step and the small functions stored inside the saved K-Means and GMM pipelines.

A saved (pickled) pipeline can only be loaded when Python can import every function inside it from the module path it
was saved with. Mohamed's code lives in "general clustering/src/kmeans_gmm", a folder the app cannot import, so the
functions are kept here, in one fixed importable place. "general clustering/export_for_app.py" swaps them into the
pipelines before fitting and checks the saved models give the same groups as his own code.

Identical to cleaning.py and preprocessing.py in "general clustering/src/kmeans_gmm" (only the pieces the app needs).
"""
import numpy as np
import pandas as pd

# The four text fields and the order of the 14 cleaned inputs (cleaning.py)
CATEGORIES = ["MarketSegment", "CustomerType", "Meal", "ReservedRoomType"]
INPUT_COLUMNS = [
    "LeadTime", "Adults", "HasKids", "TotalNights", "WeekendNightPct", *CATEGORIES,
    "IsRepeatedGuest", "HasPreviousCancellation", "TotalOfSpecialRequests", "ArrivalMonthCos", "ArrivalMonthSin",
]
# The raw H2 columns the cleaning reads
RAW_COLUMNS = [
    "LeadTime", "Adults", "Children", "Babies", "StaysInWeekendNights", "StaysInWeekNights", *CATEGORIES,
    "IsRepeatedGuest", "PreviousCancellations", "TotalOfSpecialRequests", "ArrivalDateMonth",
]


class CleaningError(ValueError):
    """The bookings cannot be cleaned; the message says why."""


def read_count(raw, name, *, allow_unknown=False):
    """One whole number per row; only Children may be missing in H2."""
    values = raw[name].astype("string").str.strip().replace("NA", pd.NA)
    numbers = pd.to_numeric(values, errors="coerce").astype("Float64")
    if (numbers < 0).any() or (not allow_unknown and numbers.isna().any()):
        raise CleaningError(f"{name} has missing, negative or non-numeric values")
    return numbers.round().astype("Int64")


def eligible(raw):
    """True for bookings the clustering models describe: at least one adult, at least one night, known kids count."""
    adults, children, babies = read_count(raw, "Adults"), read_count(raw, "Children", allow_unknown=True), read_count(raw, "Babies")
    kids = (children > 0) | (babies > 0)
    nights = read_count(raw, "StaysInWeekendNights") + read_count(raw, "StaysInWeekNights")
    return (kids.notna() & (adults > 0) & (nights > 0)).fillna(False).astype(bool)


def clean_booking_inputs(raw: pd.DataFrame) -> pd.DataFrame:
    """The 14 cleaned inputs for the eligible bookings, keeping the original row index (cleaning.py)."""
    keep = eligible(raw)
    adults = read_count(raw, "Adults")
    kids = (read_count(raw, "Children", allow_unknown=True) > 0) | (read_count(raw, "Babies") > 0)
    weekend = read_count(raw, "StaysInWeekendNights")
    nights = weekend + read_count(raw, "StaysInWeekNights")

    inputs = raw.loc[keep, CATEGORIES].copy()
    for column in CATEGORIES:
        labels = inputs[column].astype("string").str.strip()
        if labels.isna().any() or labels.isin(["", "NA", "NULL", "Undefined"]).any():
            raise CleaningError(f"Missing category in {column}")
        inputs[column] = labels

    inputs["LeadTime"] = read_count(raw, "LeadTime").loc[keep].astype(int)
    inputs["Adults"] = adults.loc[keep].astype(int)
    inputs["HasKids"] = kids.loc[keep].astype(bool)
    inputs["TotalNights"] = nights.loc[keep].astype(int)
    inputs["WeekendNightPct"] = 100 * weekend.loc[keep].astype(int) / inputs["TotalNights"]

    repeated = read_count(raw, "IsRepeatedGuest").loc[keep]
    if not repeated.isin([0, 1]).all():
        raise CleaningError("IsRepeatedGuest must be zero or one")
    inputs["IsRepeatedGuest"] = repeated.astype("int8")
    inputs["HasPreviousCancellation"] = (read_count(raw, "PreviousCancellations").loc[keep] > 0).astype("int8")
    inputs["TotalOfSpecialRequests"] = read_count(raw, "TotalOfSpecialRequests").loc[keep].astype(int)

    names = raw.loc[keep, "ArrivalDateMonth"].astype("string").str.strip()
    month = pd.to_datetime(names, format="%B", errors="coerce")
    if month.isna().any():
        raise CleaningError("ArrivalDateMonth must be a month name such as July")
    angle = 2 * np.pi * (month.dt.month - 1) / 12  # months on a circle, so December sits next to January
    inputs["ArrivalMonthCos"] = np.cos(angle)
    inputs["ArrivalMonthSin"] = np.sin(angle)
    return inputs[INPUT_COLUMNS]


# --- the three functions stored inside the saved pipelines (preprocessing.py) ---

def _weekend_fraction(values):
    """Weekend share of the stay, 0 to 1 (50 % becomes 0.5)."""
    return values / 100.0


def _fraction_name(transformer, input_features):
    return ["WeekendNightFraction"]


def _as_floats(frame):
    return frame.astype(float)
