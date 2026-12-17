import numpy as np
import pandas as pd

leakage = ["IsCanceled", "ReservationStatus", "ReservationStatusDate","AssignedRoomType","BookingChanges"]
useless_date = ["ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth"]
irrelevant = ["Agent", "Company"]


def load_clean(path="data/H2.csv", keep_country=True, top_n=8):
    """Return (x, y_cancel). y_cancel is only for profiling clusters, never for fitting."""
    df = pd.read_csv(path)

    # 1. Clean text: strip padding, turn "NULL" into real NaN
    text_cols = df.select_dtypes(include=["object", "str"]).columns
    df[text_cols] = df[text_cols].apply(lambda c: c.str.strip())
    df = df.replace("NULL", np.nan) 

    # 2. Fill the few missing Children values, then remove exact duplicate rows
    df["Children"] = df["Children"].fillna(0)
    df = df.drop_duplicates()

    # 3. Remove invalid rows and extreme outliers
    nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    bad = (
        (df["ADR"] <= 0) | (df["ADR"] >= 1000)
        | (df["Adults"] == 0) | (nights == 0)
        | (df["Babies"] > 2)
    )
    df = df[~bad]

    # 4. Keep the outcome aside, drop leakage / redundant / ID columns
    y_cancel = df["IsCanceled"].copy()
    x = df.drop(columns=leakage + useless_date + irrelevant)

    # 5. Country: keep top N countries (rest "Other"), or drop the column
    if keep_country:
        country = x["Country"].fillna("Unknown")
        top = country.value_counts().head(top_n).index
        x["Country"] = country.where(country.isin(top), "Other")
    else:
        x = x.drop(columns=["Country"])
    
    df["HasAgent"] = df["Agent"].notna().astype(int)
    df["HasCompany"] = df["Company"].notna().astype(int)

    return x, y_cancel