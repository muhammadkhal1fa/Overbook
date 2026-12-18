# The eight model variants: four model families, each baseline + tuned.
#
# | family  | model                 | preprocessing |
# |---------|-----------------------|---------------|
# | logreg  | LogisticRegression    | scaled_ohe    |
# | rf      | RandomForestClassifier| scaled_ohe    |
# | lgbm    | LightGBMClassifier    | native_cat    |
# | xgboost | XGBClassifier         | native_cat    |
#
# Every family has two variants:
#
# - ``<family>_baseline``: simple hand-chosen defaults.
# - ``<family>_tuned``: hyperparameters from the Optuna search, stored in
#   ``TUNED_PARAMS`` (the ``tune`` step writes them here before the matrix runs).
from __future__ import annotations

from typing import Any

from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from classification.src.step3_features import build_preprocessor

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

DIMREDUCE_VARIANTS = ("lgbm_pca", "lgbm_lda")
ALL_VARIANTS = VARIANT_NAMES + DIMREDUCE_VARIANTS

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
    "lgbm_pca": "boosting",
    "lgbm_lda": "boosting",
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
    "lgbm_pca": "scaled_ohe",
    "lgbm_lda": "scaled_ohe",
}

# Best hyperparameters found by ``python classification/run.py tune``.
TUNED_PARAMS = {
    "logreg": {"C": 0.22103472836010124, "penalty": "l2", "solver": "lbfgs"},
    "rf": {
        "n_estimators": 313,
        "max_depth": 16,
        "min_samples_leaf": 5,
        "max_features": 0.3,
        "criterion": "gini",
    },
    "lgbm": {
        "n_estimators": 1044,
        "learning_rate": 0.012879717361792139,
        "num_leaves": 45,
        "min_child_samples": 29,
        "subsample": 0.7825250583245879,
        "subsample_freq": 1,
        "colsample_bytree": 0.625234890806381,
        "reg_alpha": 0.003252827687688934,
        "reg_lambda": 0.5717239954066431,
        "min_data_per_group": 86,
        "cat_smooth": 23.078827375347146,
    },
    "xgboost": {
        "n_estimators": 400,
        "learning_rate": 0.026839416839338704,
        "max_depth": 8,
        "min_child_weight": 8.805871155012461,
        "subsample": 0.7108702647583997,
        "colsample_bytree": 0.9936528208146118,
        "reg_lambda": 0.18972766747651978,
        "reg_alpha": 0.723163274944223,
        "gamma": 1.8390329882895284,
    },
}


def build_model(name: str, seed: int = 42) -> Any:
    # Instantiate one unfitted classifier for the given model variant name.
    #
    # Args:
    #     name: Variant identifier in ``VARIANT_NAMES`` (e.g. ``"logreg_baseline"``
    #         or ``"lgbm_tuned"``).
    #     seed: Random seed passed to the estimator for reproducible training.
    #
    # Returns:
    #     Unfitted scikit-learn-compatible classifier (``LogisticRegression``,
    #     ``RandomForestClassifier``, ``LGBMClassifier``, or ``XGBClassifier``).
    #     Raises ``ValueError`` if ``name`` is not in ``VARIANT_NAMES``.
    #
    # Invariant:
    #     ``lightgbm`` and ``xgboost`` are imported lazily inside their branches
    #     so importing ``models.py`` does not fail when optional boosters are absent.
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
    # Create a complete unfitted pipeline for ``name``.
    #
    # Args:
    #     name: Variant identifier in ``VARIANT_NAMES`` or ``DIMREDUCE_VARIANTS``.
    #     seed: Random seed forwarded to ``build_model`` (and ``PCA`` when applicable).
    #
    # Returns:
    #     Unfitted scikit-learn ``Pipeline`` pairing the variant's matching
    #     ``build_preprocessor`` branch (plus an optional dimensionality-reduction
    #     step for ``lgbm_pca`` and ``lgbm_lda``) with its classifier. Raises
    #     ``ValueError`` if ``name`` is not in ``ALL_VARIANTS``.
    #
    # Invariant:
    #     Bundling feature engineering, preprocessing, and estimator in one
    #     ``Pipeline`` enforces zero train/serve skew when serialised and served.
    if name == "lgbm_pca":
        return Pipeline(
            [
                ("prep", build_preprocessor("scaled_ohe")),
                ("reduce", PCA(n_components=0.95, random_state=seed).set_output(transform="pandas")),
                ("model", build_model("lgbm_tuned", seed)),
            ]
        )
    if name == "lgbm_lda":
        return Pipeline(
            [
                ("prep", build_preprocessor("scaled_ohe")),
                ("reduce", LinearDiscriminantAnalysis(n_components=1).set_output(transform="pandas")),
                ("model", build_model("lgbm_tuned", seed)),
            ]
        )
    if name not in VARIANT_NAMES:
        raise ValueError(f"unknown variant: {name}; expected one of {ALL_VARIANTS}")
    return Pipeline(
        [
            ("preprocess", build_preprocessor(PREPROCESSING[name])),
            ("model", build_model(name, seed)),
        ]
    )


def select_variants(families: tuple[str, ...] = (), names: tuple[str, ...] = ()) -> list[str]:
    # Resolve CLI ``--family`` and ``--variant`` filters into a validated variant list.
    #
    # Args:
    #     families: Optional tuple of family names from ``FAMILIES``
    #         (``"linear"``, ``"bagging"``, ``"boosting"``). Ignored when
    #         ``names`` is non-empty.
    #     names: Optional tuple of explicit variant names from ``VARIANT_NAMES``.
    #
    # Returns:
    #     Ordered list of matching variant names. Defaults to all 8
    #     ``VARIANT_NAMES`` when both arguments are empty. Raises ``ValueError``
    #     if any requested name is unknown or a family filter matches nothing.
    if names:
        for name in names:
            if name not in VARIANT_NAMES:
                raise ValueError(f"unknown variant: {name}; expected one of {VARIANT_NAMES}")
        return list(names)
    selected = [name for name in VARIANT_NAMES if not families or FAMILY[name] in families]
    if not selected:
        raise ValueError(f"no variants for families: {', '.join(families)}; expected {FAMILIES}")
    return selected
