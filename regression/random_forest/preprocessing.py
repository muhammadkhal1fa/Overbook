"""Preprocessing for the ADR regression task (decisions 1-7 in regression_report.md).

Run directly to rebuild preprocessing_results.html (see preprocessing_report.py).
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer # beacaue diff columns need diff preprocessing
from sklearn.impute import SimpleImputer # missing value
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE.parents[1] / "data" / "H2.csv"

RANDOM_STATE = 42 # seed to make fixed rows
TARGET = "ADR"
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]

# Decision 5: time-based split
TEST_START, TEST_END = "2017-05-01", "2017-09-01"
VALIDATION_WINDOWS = [("2016-05-01", "2016-09-01"),
                      ("2016-09-01", "2017-01-01"),
                      ("2017-01-01", "2017-05-01")]

# Decision 2: features known at booking time that survived the ablation tests
FEATURES = ["ReservedRoomType", "Adults", "Children", "MarketSegment", "DistributionChannel",
            "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber", "LeadTime", "Agent",
            "Meal", "StaysInWeekNights", "StaysInWeekendNights", "PreviousBookingsNotCanceled"]
ONE_HOT = ["ReservedRoomType", "MarketSegment", "DistributionChannel", "Meal"]
NUMERIC = ["Adults", "Children", "ArrivalDateYear", "ArrivalDateWeekNumber", "LeadTime",
           "StaysInWeekNights", "StaysInWeekendNights", "PreviousBookingsNotCanceled"]

# Decision 6: agents with fewer training bookings than this share one "infrequent" column
AGENT_MIN_BOOKINGS = 20


def load_data(path=DATA_PATH): 
    df = pd.read_csv(path, skipinitialspace=True) 
    for col in df.columns:#loop through the columns
        if not pd.api.types.is_numeric_dtype(df[col]):#check if the column is non numeric
            df[col] = df[col].str.strip()  # remove extra spaces, ex. "HB       "
    df["ArrivalDate"] = pd.to_datetime(dict(# combine to make a date
        year=df.ArrivalDateYear,
        month=df.ArrivalDateMonth.map({m: i + 1 for i, m in enumerate(MONTHS)}),# create dic mapp month names to numbers
        day=df.ArrivalDateDayOfMonth))
    return df


def cleaning_rules(df):
    """Decision 3: rows whose ADR is undefined, erroneous or not a room price."""
    nights = df.StaysInWeekendNights + df.StaysInWeekNights
    guests = df.Adults + df.Children.fillna(0) + df.Babies
    return {
        "A · 0 nights (ADR undefined)": nights == 0,
        "B · ADR above 1,000 (the 5,400 error)": df.ADR > 1000,
        "C · Complementary stays": df.MarketSegment == "Complementary",
        "D · ADR = 0 (group revenue on other rooms)": df.ADR == 0,
        "E · 0 guests": guests == 0,
    }


def clean_target(df):
    rules = cleaning_rules(df) # return the conditions
    remove = pd.concat(rules.values(), axis=1).any(axis=1)# one column for each condition and check if true or false
    return df[~remove].copy(), rules, remove # keep rows dont match the conditions


def split_train_test(df):
    train = df[df.ArrivalDate < TEST_START].copy()
    test = df[(df.ArrivalDate >= TEST_START) & (df.ArrivalDate < TEST_END)].copy()
    return train, test


def drop_training_duplicates(train):
    """Decision 4: applied to data the model learns from, never to validation or test."""
    return train.drop_duplicates()


def prepare_features(df):
    X = df[FEATURES].copy()
    # NULL Agent means "no travel agent" in the source paper, not a missing value
    X["Agent"] = df["Agent"].map(lambda a: "none" if pd.isna(a) else str(int(a))) # .map means apply the function for every value
    #pd.isna checj if missing  then convert to integer and text because it is category
    return X, df[TARGET]


def build_preprocessor():
    """Decision 6: fitted inside the model pipeline, on training data only."""
    return ColumnTransformer([
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ONE_HOT),
        ("agent", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                min_frequency=AGENT_MIN_BOOKINGS, sparse_output=False), ["Agent"]),
        ("month", OrdinalEncoder(categories=[MONTHS]), ["ArrivalDateMonth"]),
        ("numeric", SimpleImputer(strategy="median"), NUMERIC),
    ])


def time_validation_folds(train):# three validation windows
    """Expanding windows inside the training period: fit on earlier arrivals, validate on the next window."""
    for start, end in VALIDATION_WINDOWS:
        fit = drop_training_duplicates(train[train.ArrivalDate < start])
        val = train[(train.ArrivalDate >= start) & (train.ArrivalDate < end)]
        yield f"{start} to {end}", fit, val


if __name__ == "__main__":
    import preprocessing_report

    preprocessing_report.main()
