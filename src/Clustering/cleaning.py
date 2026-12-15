"""Build the H2 inputs selected in notebook 02 with the rules from notebook 03."""

import numpy as np
import pandas as pd


CATEGORIES = ["MarketSegment", "CustomerType", "Meal", "ReservedRoomType"]
INPUT_COLUMNS = [
    "LeadTime", "Adults", "HasKids", "TotalNights", "WeekendNightPct",
    *CATEGORIES, "IsRepeatedGuest", "HasPreviousCancellation",
    "TotalOfSpecialRequests", "ArrivalMonthCos", "ArrivalMonthSin",
]


def clean_booking_inputs(raw: pd.DataFrame, *, include_zero_adults: bool = False) -> pd.DataFrame:
    """Return unscaled inputs, preserving H2 row indices and repeated records.

    Set include_zero_adults=True to include overnight bookings with kids but
    no recorded adult. Both versions exclude unknown HasKids and empty parties.
    """
    def count(name, *, allow_unknown=False):
        values = raw[name].astype("string").str.strip().replace("NA", pd.NA)
        numbers = pd.to_numeric(values).astype("Int64")
        if numbers.lt(0).any() or (not allow_unknown and numbers.isna().any()):
            raise ValueError(f"Check missing or negative counts in {name}")
        return numbers

    adults = count("Adults")
    kids = count("Children", allow_unknown=True).gt(0) | count("Babies").gt(0)
    weekend = count("StaysInWeekendNights")
    nights = weekend + count("StaysInWeekNights")
    eligible_party = adults.gt(0)
    if include_zero_adults:
        eligible_party = eligible_party | kids
    keep = kids.notna() & eligible_party & nights.gt(0)

    inputs = raw.loc[keep, CATEGORIES].astype("string").apply(lambda col: col.str.strip())
    unknown = inputs.isna() | inputs.isin(["", "NA", "NULL", "Undefined"])
    if unknown.any().any():
        raise ValueError(f"Check missing categories in {unknown.columns[unknown.any()].tolist()}")

    inputs["LeadTime"] = count("LeadTime").loc[keep].astype(int)
    inputs["Adults"] = adults.loc[keep].astype(int)
    inputs["HasKids"] = kids.loc[keep].astype(bool)
    inputs["TotalNights"] = nights.loc[keep].astype(int)
    inputs["WeekendNightPct"] = 100 * weekend.loc[keep].astype(int) / inputs["TotalNights"]
    repeated = count("IsRepeatedGuest").loc[keep]
    if not repeated.isin([0, 1]).all():
        raise ValueError("IsRepeatedGuest must be zero or one")
    inputs["IsRepeatedGuest"] = repeated.astype("int8")
    inputs["HasPreviousCancellation"] = count("PreviousCancellations").loc[keep].gt(0).astype("int8")
    inputs["TotalOfSpecialRequests"] = count("TotalOfSpecialRequests").loc[keep].astype(int)
    month = pd.to_datetime(raw.loc[keep, "ArrivalDateMonth"].astype("string").str.strip(), format="%B")
    if month.isna().any():
        raise ValueError("Missing arrival month")
    angle = 2 * np.pi * (month.dt.month - 1) / 12
    inputs["ArrivalMonthCos"] = np.cos(angle)
    inputs["ArrivalMonthSin"] = np.sin(angle)
    return inputs[INPUT_COLUMNS]
