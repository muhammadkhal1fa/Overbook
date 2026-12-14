"""Simple baselines the Random Forest must beat (decision R2 in regression_report.md).

Ladder: Dummy (training mean) -> room type average -> room type x month x segment average.
Run directly to print all six candidate rules on the three validation windows.
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import preprocessing as pp


class GroupMeanRegressor:
    """Predicts the training-mean ADR of the booking's group.

    Groups not seen in training fall back to broader groups by dropping the last key,
    then to the overall training mean. Every average comes from training data only.
    """

    def __init__(self, keys):
        self.keys = list(keys)

    def fit(self, X, y):
        data = X[self.keys].assign(_y=np.asarray(y))
        self.levels_ = [data.groupby(self.keys[:n])["_y"].mean() for n in range(len(self.keys), 0, -1)]
        self.global_mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        pred = pd.Series(np.nan, index=range(len(X)))
        for means in self.levels_:
            cols = list(means.index.names)
            index = pd.MultiIndex.from_frame(X[cols]) if len(cols) > 1 else pd.Index(X[cols[0]])
            pred = pred.fillna(pd.Series(means.reindex(index).to_numpy()))
        return pred.fillna(self.global_mean_).to_numpy()


def dummy(strategy="mean"):
    return DummyRegressor(strategy=strategy)


# The ladder chosen in decision R2, from least to most information
LADDER = {
    "Dummy (training mean)": lambda: dummy("mean"),
    "Room type average": lambda: GroupMeanRegressor(["ReservedRoomType"]),
    "Room type x month x segment average": lambda: GroupMeanRegressor(
        ["ReservedRoomType", "ArrivalDateMonth", "MarketSegment"]),
}

# All rules compared when choosing the ladder (evidence in the report)
CANDIDATES = {
    "Dummy (training mean)": lambda: dummy("mean"),
    "Dummy (training median)": lambda: dummy("median"),
    "Month average": lambda: GroupMeanRegressor(["ArrivalDateMonth"]),
    "Room type average": lambda: GroupMeanRegressor(["ReservedRoomType"]),
    "Room type x month average": lambda: GroupMeanRegressor(["ReservedRoomType", "ArrivalDateMonth"]),
    "Room type x month x segment average": lambda: GroupMeanRegressor(
        ["ReservedRoomType", "ArrivalDateMonth", "MarketSegment"]),
}


def regression_scores(y_true, y_pred):
    """The four metrics reported for every model. Bias < 0 means under-prediction."""
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
            "R2": r2_score(y_true, y_pred),
            "Bias": float(np.mean(y_pred) - np.mean(y_true))}


def evaluate_on_windows(models, train):
    """Fit each model on each expanding window's training rows and score it on that window's validation rows.

    Training time (decision R3) is the wall-clock time of fit() only, in seconds; it varies between runs.
    Columns "Train MAE" etc. score the model on the same rows it learned from (always optimistic);
    the unprefixed MAE, RMSE, R2, Bias are the validation scores used for every decision.
    """
    rows = []
    for window, fit, val in pp.time_validation_folds(train):
        X_fit, y_fit = pp.prepare_features(fit)
        X_val, y_val = pp.prepare_features(val)
        for name, make in models.items():
            start = time.perf_counter()
            model = make().fit(X_fit, y_fit)
            seconds = time.perf_counter() - start
            on_training = regression_scores(y_fit, model.predict(X_fit))
            rows.append({"Model": name, "Window": window, **regression_scores(y_val, model.predict(X_val)),
                         **{f"Train {k}": v for k, v in on_training.items()},
                         "Training time (s)": seconds})
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    raw = pp.load_data()
    cleaned, _, _ = pp.clean_target(raw)
    train, _ = pp.split_train_test(cleaned)
    results = evaluate_on_windows(CANDIDATES, train)
    print(results.pivot(index="Model", columns="Window", values="MAE").round(2).to_string())
    print(results.groupby("Model")[["MAE", "RMSE", "R2", "Bias"]].mean().sort_values("MAE").round(3).to_string())


if __name__ == "__main__":
    main()
