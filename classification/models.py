"""The eight model variants: four model families, each baseline + tuned.

| family  | model                 | preprocessing |
|---------|-----------------------|---------------|
| logreg  | LogisticRegression    | scaled_ohe    |
| rf      | RandomForestClassifier| scaled_ohe    |
| lgbm    | LightGBMClassifier    | native_cat    |
| xgboost | XGBClassifier         | native_cat    |

Every family has two variants:

- ``<family>_baseline``: simple hand-chosen defaults.
- ``<family>_tuned``: hyperparameters from the Optuna search, stored in
  ``TUNED_PARAMS`` (the ``tune`` step writes them here before the matrix runs).
"""
from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from classification.features import build_preprocessor

VARIANT_NAMES = (
    "logreg_baseline",
    "logreg_tuned",
    "rf_baseline",
    "rf_tuned",
    "lgbm_baseline",
    "lgbm_tuned",
    "xgboost_baseline",
    "xgboost_tuned",
)

FAMILIES = ("linear", "bagging", "boosting")

FAMILY = {
    "logreg_baseline": "linear",
    "logreg_tuned": "linear",
    "rf_baseline": "bagging",
    "rf_tuned": "bagging",
    "lgbm_baseline": "boosting",
    "lgbm_tuned": "boosting",
    "xgboost_baseline": "boosting",
    "xgboost_tuned": "boosting",
}

PREPROCESSING = {
    "logreg_baseline": "scaled_ohe",
    "logreg_tuned": "scaled_ohe",
    "rf_baseline": "scaled_ohe",
    "rf_tuned": "scaled_ohe",
    "lgbm_baseline": "native_cat",
    "lgbm_tuned": "native_cat",
    "xgboost_baseline": "native_cat",
    "xgboost_tuned": "native_cat",
}

# Best hyperparameters found by ``python classification/run.py tune``.
TUNED_PARAMS = {
    "logreg": {"C": 0.054851021564690405, "penalty": "l2", "solver": "lbfgs"},
    "rf": {
        "n_estimators": 312,
        "max_depth": 30,
        "min_samples_leaf": 5,
        "max_features": 0.3,
        "criterion": "gini",
    },
    "lgbm": {
        "n_estimators": 817,
        "learning_rate": 0.012000311789986152,
        "num_leaves": 116,
        "min_child_samples": 23,
        "subsample": 0.9141000229914049,
        "subsample_freq": 1,
        "colsample_bytree": 0.8480131594857981,
        "reg_alpha": 0.006296924866701078,
        "reg_lambda": 0.07314408543803014,
        "min_data_per_group": 128,
        "cat_smooth": 74.70492491112037,
    },
    "xgboost": {
        "n_estimators": 1100,
        "learning_rate": 0.020152131944622776,
        "max_depth": 8,
        "min_child_weight": 4.785672369211071,
        "subsample": 0.9850682749170117,
        "colsample_bytree": 0.5578307199990513,
        "reg_lambda": 1.5040201715590906,
        "reg_alpha": 0.006792828974614087,
        "gamma": 0.23893405032994347,
    },
}


def build_model(name: str, seed: int = 42) -> Any:
    """Create one unfitted classifier for the given variant name."""
    if name == "logreg_baseline":
        return LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=2000, random_state=seed)
    if name == "logreg_tuned":
        params = TUNED_PARAMS["logreg"]
        return LogisticRegression(
            C=params["C"], penalty=params["penalty"], solver=params["solver"], max_iter=2000, random_state=seed
        )
    if name == "rf_baseline":
        return RandomForestClassifier(
            n_estimators=250,
            max_depth=None,
            min_samples_leaf=5,
            max_features="sqrt",
            n_jobs=-1,
            random_state=seed,
        )
    if name == "rf_tuned":
        params = TUNED_PARAMS["rf"]
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            criterion=params["criterion"],
            n_jobs=-1,
            random_state=seed,
        )
    if name == "lgbm_baseline":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            min_data_per_group=100,
            cat_smooth=10.0,
            verbosity=-1,
            n_jobs=4,
            random_state=seed,
        )
    if name == "lgbm_tuned":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(**TUNED_PARAMS["lgbm"], verbosity=-1, n_jobs=4, random_state=seed)
    if name == "xgboost_baseline":
        from xgboost import XGBClassifier

        return XGBClassifier(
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
    if name == "xgboost_tuned":
        from xgboost import XGBClassifier

        return XGBClassifier(
            **TUNED_PARAMS["xgboost"],
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=8,
            eval_metric="logloss",
            verbosity=0,
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(f"unknown variant: {name}; expected one of {VARIANT_NAMES}")


def build_pipeline(name: str, seed: int = 42) -> Pipeline:
    """Full unfitted pipeline: feature engineering -> preprocessing -> model."""
    if name not in VARIANT_NAMES:
        raise ValueError(f"unknown variant: {name}; expected one of {VARIANT_NAMES}")
    return Pipeline(
        [
            ("preprocess", build_preprocessor(PREPROCESSING[name])),
            ("model", build_model(name, seed)),
        ]
    )


def select_variants(families: tuple[str, ...] = (), names: tuple[str, ...] = ()) -> list[str]:
    """Resolve --family / --variant command-line filters into variant names."""
    if names:
        for name in names:
            if name not in VARIANT_NAMES:
                raise ValueError(f"unknown variant: {name}; expected one of {VARIANT_NAMES}")
        return list(names)
    selected = [name for name in VARIANT_NAMES if not families or FAMILY[name] in families]
    if not selected:
        raise ValueError(f"no variants for families: {', '.join(families)}; expected {FAMILIES}")
    return selected
