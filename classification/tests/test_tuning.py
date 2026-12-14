import numpy as np
import optuna
import pandas as pd
import pytest

from src.tuning.search import MODELS, cross_validate, suggest_params


def _trial() -> optuna.trial.Trial:
    study = optuna.create_study(direction="maximize")
    return study.ask()


def _config() -> dict:
    return {
        "data": {
            "target": "IsCanceled",
            "metadata_columns": ["row_index", "group_id", "split", "cv_fold"],
            "drop_columns": [
                "ReservationStatus",
                "ReservationStatusDate",
                "AssignedRoomType",
                "BookingChanges",
            ],
        },
        "features": {
            "numeric": ["LeadTime", "Children"],
            "categorical": ["Country", "ArrivalDateMonth", "Agent"],
        },
        "preprocessing": {
            "numeric_imputer": "median",
            "numeric_scaler": "standard",
            "categorical_imputer": "constant",
            "categorical_fill_value": "Unknown",
            "encoding": "one_hot",
            "handle_unknown": "ignore",
            "min_frequency": 1,
        },
        "model": {
            "name": "logistic_regression",
            "params": {
                "C": 1.0,
                "solver": "lbfgs",
                "max_iter": 500,
                "random_state": 42,
            },
        },
        "experiment": {"random_seed": 42},
    }


def _frame(rows: int = 160, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "row_index": np.arange(rows),
            "group_id": np.arange(rows),
            "split": ["development"] * rows,
            "cv_fold": np.arange(rows) % 2,
            "IsCanceled": (rng.random(rows) > 0.5).astype(int),
            "LeadTime": rng.integers(0, 200, rows),
            "Children": rng.integers(0, 3, rows).astype(float),
            "Country": rng.choice(["PRT", "FRA", "DEU", "ESP"], rows),
            "ArrivalDateMonth": rng.choice(
                ["July", "August", "December"], rows
            ),
            "Agent": rng.choice(["9", "NULL", "14", "240"], rows),
            "ReservationStatus": ["Check-Out"] * rows,
            "ReservationStatusDate": ["2026-01-01"] * rows,
            "AssignedRoomType": ["A"] * rows,
            "BookingChanges": [0] * rows,
        }
    )


@pytest.mark.parametrize("model", MODELS)
def test_suggest_params_returns_every_searched_key(model):
    params = suggest_params(_trial(), model)
    expected = {
        "logistic_regression": {"C", "class_weight"},
        "lightgbm": {
            "n_estimators",
            "learning_rate",
            "num_leaves",
            "min_child_samples",
            "feature_fraction",
            "bagging_fraction",
            "reg_lambda",
            "reg_alpha",
        },
        "xgboost": {
            "n_estimators",
            "learning_rate",
            "max_depth",
            "min_child_weight",
            "subsample",
            "colsample_bytree",
            "reg_lambda",
            "reg_alpha",
            "gamma",
        },
        "catboost": {
            "iterations",
            "learning_rate",
            "depth",
            "l2_leaf_reg",
            "random_strength",
            "bagging_temperature",
            "border_count",
        },
    }[model]
    assert set(params) == expected


def test_suggest_params_respects_declared_bounds():
    params = suggest_params(_trial(), "logistic_regression")
    assert 1e-3 <= params["C"] <= 1e2
    assert params["class_weight"] in (None, "balanced")

    params = suggest_params(_trial(), "xgboost")
    assert 300 <= params["n_estimators"] <= 1200
    assert 3 <= params["max_depth"] <= 8
    assert 0.6 <= params["subsample"] <= 1.0
    assert 0.5 <= params["colsample_bytree"] <= 1.0
    assert 0.0 <= params["gamma"] <= 3.0

    params = suggest_params(_trial(), "catboost")
    assert 400 <= params["iterations"] <= 1200
    assert 4 <= params["depth"] <= 8
    assert params["border_count"] in (64, 128, 254)


def test_suggest_params_rejects_unknown_model():
    with pytest.raises(ValueError):
        suggest_params(_trial(), "random_forest")


def test_cross_validate_returns_full_fold_diagnostics():
    frame = _frame()
    config = _config()
    X = frame[["LeadTime", "Children", "Country", "ArrivalDateMonth", "Agent"]]
    y = frame["IsCanceled"].to_numpy()
    folds = frame["cv_fold"].to_numpy()

    result = cross_validate(
        model="logistic_regression",
        config=config,
        X=X,
        y=y,
        folds=folds,
        params={"C": 1.0, "solver": "lbfgs", "max_iter": 500},
    )

    assert len(result["fold_aucs"]) == 2
    assert 0.0 <= result["mean_fold_auc"] <= 1.0
    assert 0.0 <= result["pooled_oof_auc"] <= 1.0
    assert result["std_fold_auc"] >= 0.0


def test_cross_validate_reports_progress_to_the_trial():
    frame = _frame()
    config = _config()
    X = frame[["LeadTime", "Children", "Country", "ArrivalDateMonth", "Agent"]]
    y = frame["IsCanceled"].to_numpy()
    folds = frame["cv_fold"].to_numpy()
    trial = _trial()
    study = trial.study

    cross_validate(
        model="logistic_regression",
        config=config,
        X=X,
        y=y,
        folds=folds,
        params={"C": 10.0, "solver": "lbfgs", "max_iter": 500},
        trial=trial,
    )

    recorded = study.trials[-1].intermediate_values
    assert len(recorded) == len(np.unique(folds))
    assert sorted(recorded) == list(
        range(1, len(np.unique(folds)) + 1)
    )
