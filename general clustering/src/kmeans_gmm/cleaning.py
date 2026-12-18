"""Build the H2 inputs selected in notebook 02 with the rules from notebook 03."""

import numpy as np
import pandas as pd


# CATEGORIES lists the text fields. INPUT_COLUMNS fixes the names and order of all 14 inputs.
CATEGORIES = ["MarketSegment", "CustomerType", "Meal", "ReservedRoomType"]
INPUT_COLUMNS = [
    "LeadTime",
    "Adults",
    "HasKids",
    "TotalNights",
    "WeekendNightPct",
    *CATEGORIES,
    "IsRepeatedGuest",
    "HasPreviousCancellation",
    "TotalOfSpecialRequests",
    "ArrivalMonthCos",
    "ArrivalMonthSin",
]


# clean_booking_inputs calls this for one raw column. Return one integer per row. Only Children
# allows missing counts in H2.
def read_count(raw, name, *, allow_unknown=False):
    # H2 stores some counts as text. Keep unknown values separate from zero.
    values = raw[name].astype("string").str.strip().replace("NA", pd.NA)
    # Capital I in Int64 lets pandas preserve a missing count as NA.
    numbers = pd.to_numeric(values).astype("Int64")
    if (numbers < 0).any() or (not allow_unknown and numbers.isna().any()):
        raise ValueError(f"Check missing or negative counts in {name}")
    return numbers


# Called by booking_io.read_bookings, comparisons and notebooks. Use read_count to build the 14
# columns that make_preprocessor expects. This runs before the saved pipeline.
def clean_booking_inputs(raw: pd.DataFrame, *, include_zero_adults: bool = False) -> pd.DataFrame:
    """Return unscaled inputs, preserving H2 row indices and repeated records.

    Set include_zero_adults=True to include overnight bookings with kids but
    no recorded adult. Both versions exclude unknown HasKids and empty parties.
    """
    adults = read_count(raw, "Adults")
    children = read_count(raw, "Children", allow_unknown=True)
    babies = read_count(raw, "Babies")
    # A baby and a child both count towards the same yes/no flag.
    kids = (children > 0) | (babies > 0)
    # weekend counts only weekend nights. nights adds weekday nights to get the whole stay.
    weekend = read_count(raw, "StaysInWeekendNights")
    nights = weekend + read_count(raw, "StaysInWeekNights")

    # Keep overnight stays with a known kids flag and at least one adult.
    eligible_party = adults > 0
    # Notebook 03 also tests allowing kids-only bookings. The normal training run skips this
    # branch.
    if include_zero_adults:
        eligible_party = eligible_party | kids
    # keep is a True/False filter. Only True rows enter inputs. The original H2 row IDs stay
    # attached.
    keep = kids.notna() & eligible_party & (nights > 0)

    # Clean the four text fields before one-hot encoding.
    inputs = raw.loc[keep, CATEGORIES].copy()
    for column in CATEGORIES:
        labels = inputs[column].astype("string").str.strip()
        if labels.isna().any() or labels.isin(["", "NA", "NULL", "Undefined"]).any():
            raise ValueError(f"Missing category in {column}")
        inputs[column] = labels

    # Keep the original row numbers so we can match bookings to their profiles.
    inputs["LeadTime"] = read_count(raw, "LeadTime").loc[keep].astype(int)
    inputs["Adults"] = adults.loc[keep].astype(int)
    inputs["HasKids"] = kids.loc[keep].astype(bool)
    inputs["TotalNights"] = nights.loc[keep].astype(int)
    inputs["WeekendNightPct"] = 100 * weekend.loc[keep].astype(int) / inputs["TotalNights"]

    # repeated is a 0 or 1 flag. cancellations below is a count that we turn into another flag.
    repeated = read_count(raw, "IsRepeatedGuest").loc[keep]
    if not repeated.isin([0, 1]).all():
        raise ValueError("IsRepeatedGuest must be zero or one")
    inputs["IsRepeatedGuest"] = repeated.astype("int8")
    cancellations = read_count(raw, "PreviousCancellations").loc[keep]
    inputs["HasPreviousCancellation"] = (cancellations > 0).astype("int8")
    inputs["TotalOfSpecialRequests"] = (
        read_count(raw, "TotalOfSpecialRequests").loc[keep].astype(int)
    )

    # Place months on a circle so December stays close to January.
    names = raw.loc[keep, "ArrivalDateMonth"].astype("string").str.strip()
    month = pd.to_datetime(names, format="%B")
    if month.isna().any():
        raise ValueError("Missing arrival month")
    # Each month advances one twelfth of a circle. Cosine and sine give its two coordinates.
    angle = 2 * np.pi * (month.dt.month - 1) / 12
    inputs["ArrivalMonthCos"] = np.cos(angle)
    inputs["ArrivalMonthSin"] = np.sin(angle)
    return inputs[INPUT_COLUMNS]
