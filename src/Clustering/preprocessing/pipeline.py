from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.clustering.preprocessing.cleaning import load_clean

ARTIFACT_PATH = Path("artifacts/preprocessor.joblib")

LOG_COLS = ["LeadTime", "StaysInWeekNights"]
FLAG_COLS = ["Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled", "DaysInWaitingList", "RequiredCarParkingSpaces", "BookingChanges"]
SCALE_COLS = ["Adults", "StaysInWeekendNights", "TotalOfSpecialRequests", "ADR"]
BINARY_COLS = ["IsRepeatedGuest"]
CAT_COLS = ["ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel", "ReservedRoomType", "DepositType", "CustomerType"]


def to_flags (values):
    return (values>0).astype(int)

def build_preprocessor ():
    log_trans = FunctionTransformer(np.log1p ,feature_names_out= "one-to-one" )
    flag_trans = FunctionTransformer(to_flags , feature_names_out="one-to-one")
    scale_trans = StandardScaler()
    One_hot = OneHotEncoder(handle_unknown="ignore",sparse_output=False)
    log_then_scale = Pipeline([("log" , log_trans ) , ("scale" , StandardScaler())])
    
    log_step = ("log" , log_then_scale , LOG_COLS)
    scale_step = ("scale" , scale_trans , SCALE_COLS)
    binary_step = ("binary", "passthrough", BINARY_COLS)
    flag_step = ("flag" , flag_trans , FLAG_COLS)
    One_hot_step = ("one_hot" , One_hot , CAT_COLS)
    
    preprocessor = ColumnTransformer([log_step, scale_step , flag_step , One_hot_step,binary_step])
    return preprocessor

def run_preprocessing(data_path="data/H2.csv"):
    x, _ = load_clean(data_path)

    preprocessor = build_preprocessor()
    x_ready = preprocessor.fit_transform(x)

    ARTIFACT_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(preprocessor, ARTIFACT_PATH)

    print("Cleaned data:", x.shape)
    print("Model-ready matrix:", x_ready.shape)
    print("Missing values:", int(np.isnan(x_ready).sum()))
    return x_ready