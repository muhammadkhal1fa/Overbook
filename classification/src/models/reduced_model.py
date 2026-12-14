from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.models.experiment_runner import resolve_config_path, run_experiment
from src.preprocessing.build import build_preprocessor, prepare_xy
from src.preprocessing.dimensionality import DenseTransformer, build_reducer


def prepare_development(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, np.ndarray, None]:
    """Return the normalized feature frame; the pipeline owns preprocessing.

    Unlike the native-categorical runners, the reduced runs need a numeric
    matrix, so the encoder (and the reducer) must sit inside the estimator
    and be fitted per fold.
    """
    X, y = prepare_xy(df, config)
    return X, y, None


def prepare_test(
    df: pd.DataFrame,
    config: dict[str, Any],
    state: None,
) -> tuple[pd.DataFrame, np.ndarray]:
    X, y = prepare_xy(df, config)
    return X, y


def build_estimator(config: dict[str, Any]) -> Pipeline:
    model_config = config["model"]
    name = str(model_config["name"])

    steps: list[tuple[str, Any]] = [
        ("preprocessor", build_preprocessor(config)),
        ("dense", DenseTransformer()),
    ]
    reducer = build_reducer(config)
    if reducer is not None:
        steps.append(("reduction", reducer))

    if name == "logistic_regression":
        classifier: Any = LogisticRegression(
            **dict(model_config["params"])
        )
    elif name == "lightgbm":
        classifier = LGBMClassifier(**dict(model_config["params"]))
    else:
        raise ValueError(
            f"Unsupported model for reduced runs: {name!r}"
        )
    steps.append(("classifier", classifier))
    return Pipeline(steps=steps)


def run(config_path: Path) -> dict[str, Any]:
    config = resolve_config_path(config_path)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    extra: dict[str, str] = {}
    if str(raw["model"]["name"]) == "lightgbm":
        extra["lightgbm"] = lightgbm.__version__

    return run_experiment(
        config_path,
        prepare_development=prepare_development,
        prepare_test=prepare_test,
        estimator_factory=build_estimator,
        extra_versions=extra,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="classification/configs/classification/logreg_pca.yaml",
    )
    args = parser.parse_args()
    metrics = run(resolve_config_path(args.config))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
