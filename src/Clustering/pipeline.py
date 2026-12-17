
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler 
from src.clustering.preprocessing.cleaning import load_clean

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


def run_preprocessing(data_path="data/H2.csv", train_index=None):
    x, _ = load_clean(data_path)
    x_train = x if train_index is None else x.loc[train_index]

    preprocessor = build_preprocessor()
    preprocessor.fit(x_train)
    x_ready = preprocessor.transform(x)

    ARTIFACT_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(preprocessor, ARTIFACT_PATH)

    print("Cleaned data:", x.shape)
    print("Model-ready matrix:", x_ready.shape)
    print("Missing values:", int(np.isnan(x_ready).sum()))
    return x_ready
