from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.split import REPO_ROOT, load_dataframe
from src.preprocessing.dimensionality import DenseTransformer, build_reducer
from src.preprocessing.normalize import normalize_categoricals


def feature_columns(config: dict[str, Any]) -> list[str]:
    return list(config["features"]["numeric"]) + list(
        config["features"]["categorical"]
    )


def validate_config(config: dict[str, Any]) -> None:
    numeric = list(config["features"]["numeric"])
    categorical = list(config["features"]["categorical"])
    target = str(config["data"]["target"])
    metadata = set(config["data"]["metadata_columns"])
    leakage = set(config["data"]["drop_columns"])

    if not numeric:
        raise ValueError("At least one numeric feature is required.")
    if not categorical:
        raise ValueError("At least one categorical feature is required.")

    overlap = set(numeric) & set(categorical)
    if overlap:
        raise ValueError(f"Features declared twice: {sorted(overlap)}")

    forbidden = set(feature_columns(config)) & (
        metadata | leakage | {target}
    )
    if forbidden:
        raise ValueError(
            f"Metadata, target, or leakage columns used as features: "
            f"{sorted(forbidden)}"
        )


def load_development(config: dict[str, Any]) -> pd.DataFrame:
    path = (REPO_ROOT / config["data"]["development_path"]).resolve()
    return load_dataframe(path)


def load_test(config: dict[str, Any]) -> pd.DataFrame:
    path = (REPO_ROOT / config["data"]["test_path"]).resolve()
    return load_dataframe(path)


def prepare_xy(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, np.ndarray]:
    validate_config(config)
    target = str(config["data"]["target"])
    features = feature_columns(config)

    missing_features = sorted(set(features) - set(df.columns))
    if missing_features:
        raise ValueError(f"Missing feature columns: {missing_features}")
    if target not in df.columns:
        raise ValueError(f"Missing target column: {target}")

    X = df[features].copy()
    # Row-local, stateless cleaning: strip whitespace and map sentinel
    # strings ("NULL", "") to a single missing category. Because this is
    # stateless it is safe to apply once, before cross-validation, and it
    # keeps model inputs consistent with the group key used for splitting.
    X = normalize_categoricals(X, config["features"]["categorical"])
    y = df[target].astype(int).to_numpy()
    return X, y


def prepare_catboost_xy(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, np.ndarray]:
    X, y = prepare_xy(df, config)
    fill_value = str(config["preprocessing"]["categorical_fill_value"])
    categorical = list(config["features"]["categorical"])
    X = X.copy()
    for column in categorical:
        X[column] = (
            X[column].astype("string").fillna(fill_value).astype(str)
        )
    return X, y


def prepare_native_categorical_xy(
    df: pd.DataFrame,
    config: dict[str, Any],
    categories: dict[str, pd.Index] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, pd.Index]]:
    X, y = prepare_xy(df, config)
    fill_value = str(config["preprocessing"]["categorical_fill_value"])
    categorical = list(config["features"]["categorical"])
    learned: dict[str, pd.Index] = {}
    X = X.copy()
    for column in categorical:
        series = X[column].astype("string").fillna(fill_value)
        if categories is not None and column in categories:
            column_categories = categories[column]
            series = series.where(
                series.isin(column_categories),
                fill_value,
            )
        else:
            column_categories = pd.Index(
                sorted(set(series.tolist()) | {fill_value})
            )
        X[column] = pd.Categorical(
            series,
            categories=column_categories,
        )
        learned[column] = X[column].cat.categories
    return X, y, learned


def catboost_cat_features(config: dict[str, Any]) -> list[int]:
    numeric = list(config["features"]["numeric"])
    categorical = list(config["features"]["categorical"])
    return list(range(len(numeric), len(numeric) + len(categorical)))


def build_preprocessor(config: dict[str, Any]) -> ColumnTransformer:
    numeric = list(config["features"]["numeric"])
    categorical = list(config["features"]["categorical"])
    preprocessing = config["preprocessing"]

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy=str(preprocessing["numeric_imputer"])),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy=str(preprocessing["categorical_imputer"]),
                    fill_value=str(preprocessing["categorical_fill_value"]),
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown=str(preprocessing["handle_unknown"]),
                    min_frequency=int(preprocessing["min_frequency"]),
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",
        sparse_threshold=0.3,
        verbose_feature_names_out=False,
    )


def build_pipeline(config: dict[str, Any]) -> Pipeline:
    model_config = config["model"]
    if model_config["name"] != "logistic_regression":
        raise ValueError(
            f"Unsupported model: {model_config['name']!r}. "
            "This runner only supports logistic_regression."
        )

    classifier = LogisticRegression(**dict(model_config["params"]))
    steps: list[tuple[str, Any]] = [
        ("preprocessor", build_preprocessor(config))
    ]
    reducer = build_reducer(config)
    if reducer is not None:
        steps.append(("dense", DenseTransformer()))
        steps.append(("reduction", reducer))
    steps.append(("classifier", classifier))
    return Pipeline(steps=steps)
