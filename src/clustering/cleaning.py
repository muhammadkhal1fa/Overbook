import numpy as np
import pandas as pd

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]

# The 13 features from the team notes (Stage 2). Month becomes 2 columns, so 14 columns here.
FEATURES = ["LeadTime", "Adults", "HasKids", "TotalNights", "WeekendNightPct", "MarketSegment", "CustomerType", "Meal", "ReservedRoomType", "IsRepeatedGuest", "HasPreviousCancellation", "TotalOfSpecialRequests", "ArrivalMonthCos", "ArrivalMonthSin"]


def load_clean(path="data/H2.csv"):
    """Return (x, y_cancel). y_cancel is only for describing clusters later, never for fitting."""
    df = pd.read_csv(path)

    # 1. Clean text: remove the spaces around labels like "       BB"
    text_cols = df.select_dtypes(include=["object", "str"]).columns
    df[text_cols] = df[text_cols].apply(lambda c: c.str.strip())

    # 2. Remove rows (team notes, Stage 3). Duplicates are KEPT: H2 has no booking ID to prove they are errors.
    df = df[df["Children"].notna()]                                  # 4 bookings: unknown number of children
    df = df[(df["Adults"] + df["Children"] + df["Babies"]) > 0]      # 167 bookings: no guests at all
    df = df[df["Adults"] > 0]                                        # 223 bookings: kids but no adult
    df = df[(df["StaysInWeekendNights"] + df["StaysInWeekNights"]) > 0]  # 264 bookings: zero nights

    # 3. New features (team notes, Stage 2)
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["WeekendNightPct"] = 100 * df["StaysInWeekendNights"] / df["TotalNights"]
    df["HasKids"] = ((df["Children"] + df["Babies"]) > 0).astype(int)
    df["HasPreviousCancellation"] = (df["PreviousCancellations"] > 0).astype(int)

    # Month on a circle, so December (11) sits next to January (0)
    month_number = df["ArrivalDateMonth"].map({name: i for i, name in enumerate(MONTHS)})
    df["ArrivalMonthCos"] = np.cos(2 * np.pi * month_number / 12)
    df["ArrivalMonthSin"] = np.sin(2 * np.pi * month_number / 12)

    # 4. Keep only the 13 features. Everything else (IsCanceled, ADR, DepositType, Country...) never enters the model.
    y_cancel = df["IsCanceled"]
    x = df[FEATURES]
    return x, y_cancel