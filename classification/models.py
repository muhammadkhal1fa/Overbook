"""Four-family registry (linear, bagging, boosting [LGBM/CatBoost/XGBoost], neural) with representation axis."""
from __future__ import annotations

import importlib
import importlib.util
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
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


def catboost_task_type() -> str:
    return "GPU" if gpu_available() else "CPU"


TUNED_PARAMS = {
    "logreg": {"C": 0.1616630746632614, "penalty": "l1", "solver": "liblinear"},
    "rf": {
        "n_estimators": 380,
        "max_depth": 24,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        "criterion": "entropy",
    },
    "lgbm": {
        "n_estimators": 1058,
        "learning_rate": 0.018711617627308705,
        "num_leaves": 102,
        "min_child_samples": 30,
        "subsample": 0.6460699285813561,
        "subsample_freq": 1,
        "colsample_bytree": 0.559974471428071,
        "reg_alpha": 0.0027443969840681764,
        "reg_lambda": 0.024148441619338542,
        "min_data_per_group": 135,
        "cat_smooth": 59.852299575263594,
    },
    "catboost": {
        "iterations": 800,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 3.0,
        "random_strength": 1.0,
        "bagging_temperature": 0.5,
        "border_count": 128,
    },
    "xgboost": {
        "n_estimators": 1000,
        "learning_rate": 0.03,
        "max_depth": 6,
        "min_child_weight": 5.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.01,
        "gamma": 0.0,
    },
    "mlp": {
        "hidden_layer_sizes": [128],
        "alpha": 1.578532147864711e-05,
        "learning_rate_init": 0.000516030769416255,
        "batch_size": 128,
    },
}


class CatBoostAutoCatClassifier(ClassifierMixin, BaseEstimator):
    """Picklable sklearn wrapper around CatBoostClassifier that auto-detects categorical columns.

    Works seamlessly with both ``catboost_cat`` DataFrames (native categorical splits
    fitted strictly per fold) and dense numeric arrays (``dense_control``, ``pca``, ``lda``),
    and serializes cleanly inside ``joblib`` artifacts alongside the preprocessing pipeline.
    """

    def __init__(
        self,
        iterations: int = 800,
        learning_rate: float = 0.05,
        depth: int = 6,
        l2_leaf_reg: float = 3.0,
        random_strength: float = 1.0,
        bagging_temperature: float = 0.5,
        border_count: int = 128,
        random_seed: int = 42,
        task_type: str = "CPU",
        thread_count: int = -1,
    ):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.random_strength = random_strength
        self.bagging_temperature = bagging_temperature
        self.border_count = border_count
        self.random_seed = random_seed
        self.task_type = task_type
        self.thread_count = thread_count

    def _detect_cat_features(self, X) -> list[int]:
        if not isinstance(X, pd.DataFrame):
            return []
        return [
            idx
            for idx, dtype in enumerate(X.dtypes)
            if pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ]

    def fit(self, X, y):
        cls = _catboost()
        cat_features = self._detect_cat_features(X)
        self.cat_features_ = cat_features
        self.model_ = cls(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg,
            random_strength=self.random_strength,
            bagging_temperature=self.bagging_temperature,
            border_count=self.border_count,
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=self.random_seed,
            task_type=self.task_type,
            thread_count=self.thread_count,
            verbose=False,
            allow_writing_files=False,
        )
        self.model_.fit(X, y, cat_features=cat_features or None)
        self.classes_ = np.asarray(self.model_.classes_)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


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


def _catboost():
    return getattr(importlib.import_module("catboost"), "CatBoostClassifier")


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


def _catboost_baseline(seed: int) -> CatBoostAutoCatClassifier:
    return CatBoostAutoCatClassifier(
        iterations=800,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3.0,
        random_seed=seed,
        task_type=catboost_task_type(),
    )


def _catboost_tuned(seed: int) -> CatBoostAutoCatClassifier:
    params = dict(TUNED_PARAMS["catboost"])
    return CatBoostAutoCatClassifier(
        **params,
        random_seed=seed,
        task_type=catboost_task_type(),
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


def _mlp_baseline(seed: int) -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=(128, 64),
        alpha=0.001,
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=60,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )


def _mlp_tuned(seed: int) -> MLPClassifier:
    params = dict(TUNED_PARAMS["mlp"])
    return MLPClassifier(
        hidden_layer_sizes=tuple(params["hidden_layer_sizes"]),
        alpha=params["alpha"],
        batch_size=params["batch_size"],
        learning_rate_init=params["learning_rate_init"],
        max_iter=60,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )


VARIANTS: tuple[Variant, ...] = (
    Variant("logreg_baseline", "linear", "linear_neural", "scaled L2 logistic regression, unweighted", _logreg_baseline),
    Variant("logreg_tuned", "linear", "linear_neural", "Optuna-tuned logistic regression", _logreg_tuned),
    Variant("rf_baseline", "bagging", "tree_target_enc", "250-tree random forest, sqrt features, min_samples_leaf=5", _rf_baseline),
    Variant("rf_tuned", "bagging", "tree_target_enc", "Optuna-tuned random forest", _rf_tuned),
    Variant("lgbm_baseline", "boosting", "native_cat", "LightGBM with per-fold native categorical splits", _lgbm_baseline, ("lightgbm",)),
    Variant("lgbm_tuned", "boosting", "native_cat", "Optuna-tuned LightGBM with per-fold native categorical splits", _lgbm_tuned, ("lightgbm",)),
    Variant("catboost_baseline", "boosting", "catboost_cat", "CatBoost with per-fold native categorical splits", _catboost_baseline, ("catboost",)),
    Variant("catboost_tuned", "boosting", "catboost_cat", "Optuna-tuned CatBoost with per-fold native categorical splits", _catboost_tuned, ("catboost",)),
    Variant("xgboost_baseline", "boosting", "native_cat", "XGBoost hist with per-fold native categorical splits", _xgboost_baseline, ("xgboost",)),
    Variant("xgboost_tuned", "boosting", "native_cat", "Optuna-tuned XGBoost hist with per-fold native categorical splits", _xgboost_tuned, ("xgboost",)),
    Variant("mlp_baseline", "neural", "linear_neural", "two-layer MLP (128, 64), early stopping", _mlp_baseline),
    Variant("mlp_tuned", "neural", "linear_neural", "Optuna-tuned MLP", _mlp_tuned),
)

VARIANT_NAMES = tuple(variant.name for variant in VARIANTS)
FAMILIES = tuple(sorted({variant.family for variant in VARIANTS}))
SMOKE_VARIANTS = ("logreg_baseline", "rf_baseline", "lgbm_baseline", "mlp_baseline")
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
    # dense_control, PCA, and LDA strictly use the purely unsupervised branch (zero TargetEncoder)
    preprocessing = variant.preprocessing if representation == "raw" else "linear_unsupervised"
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
