from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


from src.clustering.cleaning import load_clean

ARTIFACT_PATH = Path("artifacts/preprocessor.joblib")

SQRT_COLS = ["LeadTime"]
LOG_COLS = ["TotalNights"]
SCALE_COLS = ["Adults", "TotalOfSpecialRequests"]
FRACTION_COLS = ["WeekendNightPct"]
PASS_COLS = ["HasKids", "IsRepeatedGuest", "HasPreviousCancellation", "ArrivalMonthCos", "ArrivalMonthSin"]
CAT_COLS = ["MarketSegment", "CustomerType", "Meal", "ReservedRoomType"]


def to_fraction(values):
    return values / 100


def build_preprocessor():
    sqrt_tool = FunctionTransformer(np.sqrt, feature_names_out="one-to-one")
    log_tool = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    fraction_tool = FunctionTransformer(to_fraction, feature_names_out="one-to-one")
    one_hot_tool = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    sqrt_then_scale = Pipeline([("sqrt", sqrt_tool), ("scale", StandardScaler())])
    log_then_scale = Pipeline([("log", log_tool), ("scale", StandardScaler())])

    sqrt_step = ("lead_time", sqrt_then_scale, SQRT_COLS)
    log_step = ("nights", log_then_scale, LOG_COLS)
    scale_step = ("counts", StandardScaler(), SCALE_COLS)
    fraction_step = ("weekend", fraction_tool, FRACTION_COLS)
    pass_step = ("flags_month", "passthrough", PASS_COLS)
    one_hot_step = ("one_hot", one_hot_tool, CAT_COLS)

    preprocessor = ColumnTransformer([sqrt_step, log_step, scale_step, fraction_step, pass_step, one_hot_step])
    return preprocessor


def split_rows(x, seed=42):
    """70% train / 15% validation / 15% test. Identical bookings always land in the same part (team notes, Stage 5)."""
    groups = x.groupby(list(x.columns), sort=True).ngroup() # this groups the dups so they take the same id
    _, held = next(GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed).split(x, groups=groups))
    val, test = next(GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1).split(x.iloc[held], groups=groups.iloc[held]))

    split = np.full(len(x), "train", dtype=object)
    split[held[val]] = "validation"
    split[held[test]] = "test"
    return split


DATA_PATH = Path(__file__).resolve().parents[3] / "data" / "H2.csv"   # Overbook/data/H2.csv

def run_preprocessing(data_path=DATA_PATH):
    x, y_cancel = load_clean(data_path)
    split = split_rows(x)

    preprocessor = build_preprocessor()
    preprocessor.fit(x[split == "train"])           # learn means/spreads/categories from training rows only
    x_val = preprocessor.transform(x[split == "validation"])
    x_test = preprocessor.transform(x[split == "test"])

    ARTIFACT_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(preprocessor, ARTIFACT_PATH)

    print("Cleaned data:", x.shape)
    print("Train / validation / test:", (split == "train").sum(), (split == "validation").sum(), (split == "test").sum())
    print("Model-ready columns:", x_val.shape[1])
    return x, y_cancel, split, x_val, x_test