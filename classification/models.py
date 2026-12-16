"""Simple 4-model registry (LogisticRegression, RandomForest, LightGBM, XGBoost) + representation axis."""
from __future__ import annotations

import importlib
import importlib.util
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from classification.features import build_preprocessor
from classification.schema import TARGET

REPRESENTATIONS = ("raw", "dense_control", "pca", "lda")


def gpu_available() -> bool:
    if os.environ.get("OVERBOOK_DEVICE", "auto").lower() == "cpu":
        return False
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    return bool(torch.cuda.is_available())


@lru_cache(maxsize=1)
def lgbm_gpu_supported() -> bool:
    if not gpu_available():
        return False
    try:
        rng = np.random.default_rng(0)
        X = rng.random((64, 3))
        y = rng.integers(0, 2, 64)
        _lightgbm()(n_estimators=1, num_leaves=2, min_child_samples=1, device="gpu", verbosity=-1).fit(X, y)
        return True
    except Exception:
        return False


def lgbm_device() -> str:
    return "gpu" if lgbm_gpu_supported() else "cpu"


TUNED_PARAMS = {'logreg': {'C': 0.054851021564690405, 'penalty': 'l2', 'solver': 'lbfgs'},
 'rf': {'n_estimators': 312,
        'max_depth': 30,
        'min_samples_leaf': 5,
        'max_features': 0.3,
        'criterion': 'gini'},
 'lgbm': {'n_estimators': 817,
          'learning_rate': 0.012000311789986152,
          'num_leaves': 116,
          'min_child_samples': 23,
          'subsample': 0.9141000229914049,
          'subsample_freq': 1,
          'colsample_bytree': 0.8480131594857981,
          'reg_alpha': 0.006296924866701078,
          'reg_lambda': 0.07314408543803014,
          'min_data_per_group': 128,
          'cat_smooth': 74.70492491112037},
 'xgboost': {'n_estimators': 1100,
             'learning_rate': 0.020152131944622776,
             'max_depth': 8,
             'min_child_weight': 4.785672369211071,
             'subsample': 0.9850682749170117,
             'colsample_bytree': 0.5578307199990513,
             'reg_lambda': 1.5040201715590906,
             'reg_alpha': 0.006792828974614087,
             'gamma': 0.23893405032994347}}


@dataclass(frozen=True)
class Variant:
    name: str
    family: str
    preprocessing: str
    description: str
    build: Callable[[int], Any]
    requires: tuple[str, ...] = ()


def _lightgbm():
    return getattr(importlib.import_module("lightgbm"), "LGBMClassifier")


def _xgboost():
    return getattr(importlib.import_module("xgboost"), "XGBClassifier")


def _logreg_baseline(seed: int) -> LogisticRegression:
    return LogisticRegression(
        C=1.0, penalty="l2", solver="lbfgs", max_iter=2000, random_state=seed
    )


def _logreg_tuned(seed: int) -> LogisticRegression:
    params = dict(TUNED_PARAMS["logreg"])
    return LogisticRegression(
        C=params["C"],
        penalty=params["penalty"],
        solver=params["solver"],
        max_iter=2000,
        random_state=seed,
    )


def _rf_baseline(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=250,
        max_depth=None,
        min_samples_leaf=5,
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    )


def _rf_tuned(seed: int) -> RandomForestClassifier:
    params = dict(TUNED_PARAMS["rf"])
    return RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        criterion=params["criterion"],
        n_jobs=-1,
        random_state=seed,
    )


def _lgbm_baseline(seed: int) -> Any:
    return _lightgbm()(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=30,
        cat_smooth=10.0,
        min_data_per_group=100,
        device=lgbm_device(),
        verbosity=-1,
        n_jobs=4,
        random_state=seed,
    )


def _lgbm_tuned(seed: int) -> Any:
    params = dict(TUNED_PARAMS["lgbm"])
    return _lightgbm()(
        **params,
        device=lgbm_device(),
        verbosity=-1,
        n_jobs=4,
        random_state=seed,
    )


def _xgboost_baseline(seed: int) -> Any:
    return _xgboost()(
        n_estimators=1000,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        enable_categorical=True,
        max_cat_to_onehot=8,
        eval_metric="logloss",
        verbosity=0,
        n_jobs=-1,
        random_state=seed,
    )


def _xgboost_tuned(seed: int) -> Any:
    params = dict(TUNED_PARAMS["xgboost"])
    return _xgboost()(
        **params,
        tree_method="hist",
        enable_categorical=True,
        max_cat_to_onehot=8,
        eval_metric="logloss",
        verbosity=0,
        n_jobs=-1,
        random_state=seed,
    )


VARIANTS: tuple[Variant, ...] = (
    Variant("logreg_baseline", "linear", "scaled_ohe", "scaled L2 logistic regression, unweighted", _logreg_baseline),
    Variant("logreg_tuned", "linear", "scaled_ohe", "Optuna-tuned logistic regression", _logreg_tuned),
    Variant("rf_baseline", "bagging", "scaled_ohe", "250-tree random forest, sqrt features, min_samples_leaf=5", _rf_baseline),
    Variant("rf_tuned", "bagging", "scaled_ohe", "Optuna-tuned random forest", _rf_tuned),
    Variant("lgbm_baseline", "boosting", "native_cat", "LightGBM with per-fold native categorical splits", _lgbm_baseline, ("lightgbm",)),
    Variant("lgbm_tuned", "boosting", "native_cat", "Optuna-tuned LightGBM with per-fold native categorical splits", _lgbm_tuned, ("lightgbm",)),
    Variant("xgboost_baseline", "boosting", "native_cat", "XGBoost hist with per-fold native categorical splits", _xgboost_baseline, ("xgboost",)),
    Variant("xgboost_tuned", "boosting", "native_cat", "Optuna-tuned XGBoost hist with per-fold native categorical splits", _xgboost_tuned, ("xgboost",)),
)

VARIANT_NAMES = tuple(variant.name for variant in VARIANTS)
FAMILIES = tuple(sorted({variant.family for variant in VARIANTS}))
SMOKE_VARIANTS = ("logreg_baseline", "rf_baseline", "lgbm_baseline", "xgboost_baseline")
CHAMPION_CANDIDATES = tuple(VARIANTS)


def variant_by_name(name: str) -> Variant:
    for variant in VARIANTS:
        if variant.name == name:
            return variant
    raise KeyError(f"unknown variant: {name}; available: {', '.join(VARIANT_NAMES)}")


def missing_dependencies(variant: Variant) -> tuple[str, ...]:
    return tuple(module for module in variant.requires if importlib.util.find_spec(module) is None)


def representation_step(representation: str, seed: int = 42):
    if representation in ("raw", "dense_control"):
        return None
    if representation == "pca":
        return PCA(n_components=0.95, random_state=seed)
    if representation == "lda":
        return LinearDiscriminantAnalysis()
    raise ValueError(f"unknown representation: {representation}")


def build_pipeline(
    name: str,
    seed: int = 42,
    representation: str = "raw",
    feature_set: str = "engineered",
) -> Pipeline:
    variant = variant_by_name(name)
    missing = missing_dependencies(variant)
    if missing:
        raise ImportError(f"{name} needs missing package(s): {', '.join(missing)}")
    estimator = variant.build(seed)
    # dense_control, PCA, and LDA always use the purely unsupervised scaled_ohe branch
    preprocessing = variant.preprocessing if representation == "raw" else "scaled_ohe"
    steps: list[tuple[str, Any]] = [("preprocess", build_preprocessor(preprocessing, feature_set=feature_set))]
    projection = representation_step(representation, seed)
    if projection is not None:
        steps.append(("projection", projection))
    steps.append(("model", estimator))
    return Pipeline(steps)


def select_variants(families: tuple[str, ...] = (), names: tuple[str, ...] = ()) -> tuple[Variant, ...]:
    if names:
        return tuple(variant_by_name(name) for name in names)
    selected = [variant for variant in VARIANTS if not families or variant.family in families]
    if not selected:
        raise ValueError(f"no variants for families: {', '.join(families)}")
    return tuple(selected)
