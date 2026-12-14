import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from lightgbm import LGBMClassifier

from src.inference.predict import CancellationPredictor, main
from src.preprocessing.build import build_pipeline

TARGET = "IsCanceled"
NUMERIC = ["LeadTime", "Children"]
CATEGORICAL = ["Country", "Meal"]


def _config(model: str = "logistic_regression") -> dict:
    params = (
        {"C": 1.0, "solver": "lbfgs", "max_iter": 500, "random_state": 42}
        if model == "logistic_regression"
        else {
            "n_estimators": 40,
            "learning_rate": 0.2,
            "num_leaves": 7,
            "min_child_samples": 5,
            "verbose": -1,
            "random_state": 42,
        }
    )
    return {
        "experiment": {
            "id": "exp-9000",
            "slug": "exp-9000_toy",
            "task": "classification",
            "model": model,
            "variant": "baseline",
            "prediction_point": "confirmation",
            "random_seed": 42,
            "owner": "Ali-Abdelgawad",
            "created_at": "2026-12-14",
            "status": "active",
            "git_commit": "",
        },
        "data": {
            "development_path": "unused.csv",
            "test_path": "unused.csv",
            "target": TARGET,
            "cv_column": "cv_fold",
            "metadata_columns": ["row_index", "group_id", "split", "cv_fold"],
            "drop_columns": ["BookingChanges"],
        },
        "features": {"numeric": NUMERIC, "categorical": CATEGORICAL},
        "preprocessing": {
            "numeric_imputer": "median",
            "numeric_scaler": "standard",
            "categorical_imputer": "constant",
            "categorical_fill_value": "Unknown",
            "encoding": "one_hot" if model == "logistic_regression" else "native",
            "handle_unknown": "ignore",
            "min_frequency": 1,
        },
        "model": {"name": model, "params": params},
        "evaluation": {
            "primary_metric": "roc_auc",
            "threshold_strategy": "f1_oof",
            "fixed_threshold": 0.5,
            "cv_folds": 2,
            "secondary_metrics": ["f1"],
        },
        "paths": {
            "experiment_dir": "unused",
            "artifacts_dir": "unused",
            "report": "unused",
        },
    }


def _frame(rows: int = 200, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "row_index": np.arange(rows),
            "group_id": np.arange(rows),
            "LeadTime": rng.integers(1, 300, rows),
            "Children": rng.integers(0, 3, rows),
            "Country": rng.choice(["PRT", "FRA", "DEU"], rows),
            "Meal": rng.choice(["BB", "HB", "NULL"], rows),
            TARGET: (rng.random(rows) > 0.5).astype(int),
            "BookingChanges": rng.integers(0, 5, rows),
            "cv_fold": np.arange(rows) % 2,
            "split": "development",
        }
    )


def _save_experiment(
    tmp_path: Path, config: dict, model
) -> tuple[Path, Path]:
    experiment_dir = tmp_path / "experiment"
    artifacts_dir = tmp_path / "artifacts"
    experiment_dir.mkdir()
    artifacts_dir.mkdir()
    config = yaml.safe_load(yaml.safe_dump(config))
    config["paths"]["artifacts_dir"] = str(artifacts_dir)
    (experiment_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (experiment_dir / "metrics.json").write_text(
        json.dumps({"threshold": 0.37}), encoding="utf-8"
    )
    joblib.dump(model, artifacts_dir / "model.joblib")
    return experiment_dir, artifacts_dir


def _train_logreg(frame: pd.DataFrame, config: dict):
    model = build_pipeline(config)
    X = frame[NUMERIC + CATEGORICAL]
    model.fit(X, frame[TARGET].to_numpy())
    return model


def _train_lightgbm(frame: pd.DataFrame, config: dict):
    X = frame[NUMERIC + CATEGORICAL].copy()
    X["Meal"] = X["Meal"].replace("NULL", "Unknown").astype("string")
    for column in CATEGORICAL:
        X[column] = pd.Categorical(X[column].astype("string"))
    model = LGBMClassifier(**config["model"]["params"])
    model.fit(X, frame[TARGET].to_numpy())
    return model


def _predictor(tmp_path, frame, config, model) -> CancellationPredictor:
    experiment_dir, artifacts_dir = _save_experiment(tmp_path, config, model)
    return CancellationPredictor(
        "exp-9000_toy",
        experiment_dir=experiment_dir,
        artifacts_dir=artifacts_dir,
        development=frame,
    )


def test_logreg_predictor_scores_and_thresholds(tmp_path):
    frame = _frame()
    config = _config("logistic_regression")
    model = _train_logreg(frame, config)
    predictor = _predictor(tmp_path, frame, config, model)

    scores = predictor.predict_frame(frame.head(10))

    assert len(scores) == 10
    assert scores["probability"].between(0, 1).all()
    assert (scores["label"].to_numpy() == (scores["probability"] >= 0.37)).all()
    assert scores["row_index"].tolist() == list(range(10))


def test_logreg_prepare_normalizes_missing_categories(tmp_path):
    frame = _frame()
    config = _config("logistic_regression")
    model = _train_logreg(frame, config)
    predictor = _predictor(tmp_path, frame, config, model)

    prepared = predictor.prepare(frame.head(5))

    assert list(prepared.columns) == NUMERIC + CATEGORICAL
    assert (prepared["Meal"].astype(str) != "NULL").all()
    assert (prepared["Meal"].astype(str) != "nan").all()


def test_native_predictor_maps_unseen_category_to_unknown(tmp_path):
    frame = _frame()
    config = _config("lightgbm")
    model = _train_lightgbm(frame, config)
    predictor = _predictor(tmp_path, frame, config, model)

    probe = frame.head(1).copy()
    probe["Country"] = "ZZZ"
    prepared = predictor.prepare(probe)

    assert isinstance(prepared["Country"].dtype, pd.CategoricalDtype)
    assert prepared["Country"].iloc[0] == "Unknown"
    assert set(prepared["Country"].cat.categories) == set(
        predictor.vocabulary["Country"]
    )


def test_predictor_rejects_missing_feature(tmp_path):
    frame = _frame()
    config = _config("logistic_regression")
    model = _train_logreg(frame, config)
    predictor = _predictor(tmp_path, frame, config, model)

    with pytest.raises(ValueError, match="Missing feature columns"):
        predictor.predict_frame(frame.drop(columns=["LeadTime"]))


def test_threshold_override_flips_labels(tmp_path):
    frame = _frame()
    config = _config("logistic_regression")
    model = _train_logreg(frame, config)
    predictor = _predictor(tmp_path, frame, config, model)

    strict = predictor.predict_frame(frame.head(20), threshold=0.99)
    loose = predictor.predict_frame(frame.head(20), threshold=0.01)

    assert strict["label"].sum() <= loose["label"].sum()


def test_cli_writes_predictions(tmp_path, monkeypatch, capsys):
    frame = _frame()
    config = _config("logistic_regression")
    model = _train_logreg(frame, config)
    experiment_dir, artifacts_dir = _save_experiment(tmp_path, config, model)

    import src.inference.predict as module

    monkeypatch.setattr(module, "EXPERIMENTS", experiment_dir.parent)
    monkeypatch.setattr(module, "ARTIFACTS", artifacts_dir.parent)

    input_path = tmp_path / "bookings.csv"
    frame.head(15).to_csv(input_path, index=False)
    output_path = tmp_path / "scores.csv"

    main(
        [
            "--experiment",
            "experiment",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )

    assert output_path.exists()
    written = pd.read_csv(output_path)
    assert len(written) == 15
    assert set(written.columns) == {"row_index", "probability", "label"}
    assert "scored 15 rows" in capsys.readouterr().out
