from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from src.models.experiment_runner import (
    resolve_config_path,
    run_experiment,
)
from src.preprocessing.build import prepare_native_categorical_xy


def prepare_development(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, np.ndarray, dict[str, pd.Index]]:
    X, y, categories = prepare_native_categorical_xy(df, config)
    return X, y, categories


def prepare_test(
    df: pd.DataFrame,
    config: dict[str, Any],
    categories: dict[str, pd.Index],
) -> tuple[pd.DataFrame, np.ndarray]:
    X, y, _ = prepare_native_categorical_xy(
        df, config, categories=categories
    )
    return X, y


def build_model(config: dict[str, Any]) -> LGBMClassifier:
    return LGBMClassifier(**dict(config["model"]["params"]))


def run(config_path: Path) -> dict[str, Any]:
    return run_experiment(
        config_path,
        prepare_development=prepare_development,
        prepare_test=prepare_test,
        model_factory=build_model,
        extra_versions={"lightgbm": lightgbm.__version__},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="classification/configs/classification/lightgbm_baseline.yaml",
    )
    args = parser.parse_args()
    config_path = resolve_config_path(args.config)
    metrics = run(config_path)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
