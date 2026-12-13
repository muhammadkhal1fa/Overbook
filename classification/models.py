from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from typing import Any, Callable

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)
from sklearn.svm import LinearSVC, SVC

TARGET = "IsCanceled"

NUMERIC_FEATURES = [
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "Agent",
    "ADR",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

CATEGORICAL_FEATURES = [
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "CustomerType",
]

TARGET_ENCODED_FEATURES = ["Country", "Agent", "MarketSegment"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

BANNED_COLUMNS = {
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "Company",
    "IsCanceled",
    "SourceRowNumber",
}

PREPROCESSINGS = (
    "ohe_scaled",
    "ohe_rare",
    "ohe_robust",
    "ohe_unscaled",
    "ordinal",
    "target_enc",
    "passthrough",
)


@dataclass(frozen=True)
class Variant:
    name: str
    family: str
    preprocessing: str
    description: str
    build: Callable[[int], Any]
    requires: tuple[str, ...] = ()


def _to_string(X: Any) -> Any:
    import pandas as pd

    frame = pd.DataFrame(X)
    return frame.astype("string").fillna("Missing").astype(object)


def _to_numeric(X: Any) -> Any:
    import numpy as np
    import pandas as pd

    frame = pd.DataFrame(X)
    converted = frame.apply(pd.to_numeric, errors="coerce")
    mask = converted.isna() & frame.notna()
    if mask.to_numpy().any():
        for column in frame.columns[mask.any()]:
            rows = mask[column]
            parsed = pd.to_datetime(frame.loc[rows, column], errors="coerce")
            recovered = parsed.astype("int64").astype("float64")
            recovered[parsed.isna()] = np.nan
            converted.loc[rows, column] = recovered
    return converted


def _passthrough(X: Any) -> Any:
    return X


def build_preprocessor(name: str) -> Any:
    if name not in PREPROCESSINGS:
        raise ValueError(f"unknown preprocessing: {name}")
    if name == "passthrough":
        return FunctionTransformer(_passthrough, feature_names_out="one-to-one")
    min_frequency = 20
    numeric_steps: list[tuple[str, Any]] = [
        ("to_numeric", FunctionTransformer(_to_numeric, feature_names_out="one-to-one"))
    ]
    if name in ("ohe_scaled", "ohe_rare"):
        numeric_steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True)))
        numeric_steps.append(("scale", StandardScaler()))
        if name == "ohe_rare":
            min_frequency = 100
    elif name == "ohe_robust":
        numeric_steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True)))
        numeric_steps.append(("scale", RobustScaler()))
    else:
        numeric_steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True)))

    if name in ("ordinal", "target_enc"):
        categorical_steps = [
            ("to_string", FunctionTransformer(_to_string, feature_names_out="one-to-one")),
            (
                "encode",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
            ),
        ]
    else:
        categorical_steps = [
            ("to_string", FunctionTransformer(_to_string, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_frequency,
                    sparse_output=False,
                ),
            ),
        ]

    if name == "target_enc":
        remaining = [column for column in CATEGORICAL_FEATURES if column not in TARGET_ENCODED_FEATURES]
        target_steps = [
            ("to_string", FunctionTransformer(_to_string, feature_names_out="one-to-one")),
            ("encode", TargetEncoder(cv=5, smooth="auto", shuffle=True, random_state=42)),
        ]
        return ColumnTransformer(
            [
                ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
                ("target", Pipeline(target_steps), TARGET_ENCODED_FEATURES),
                ("cat", Pipeline(categorical_steps), remaining),
            ],
            remainder="drop",
            sparse_threshold=0.0,
            verbose_feature_names_out=False,
        )

    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("cat", Pipeline(categorical_steps), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )


def _logreg(seed: int, penalty: str = "l2", balanced: bool = True) -> LogisticRegression:
    return LogisticRegression(
        C=1.0,
        penalty=penalty,
        solver="liblinear" if penalty == "l1" else "lbfgs",
        max_iter=2000,
        class_weight="balanced" if balanced else None,
        random_state=seed,
    )


def _sgd(seed: int, loss: str) -> SGDClassifier:
    return SGDClassifier(
        loss=loss,
        alpha=0.0001,
        max_iter=2000,
        tol=0.0001,
        class_weight="balanced",
        random_state=seed,
    )


def _rf(seed: int, n_estimators: int, max_depth: int | None, max_features: Any) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        max_features=max_features,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=seed,
    )


def _histgb(seed: int, regularized: bool) -> HistGradientBoostingClassifier:
    if regularized:
        return HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.03,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=seed,
        )
    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )


def _histgb_tuned(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=448,
        learning_rate=0.10265223173044848,
        max_leaf_nodes=45,
        max_depth=7,
        min_samples_leaf=27,
        l2_regularization=0.01560647548530182,
        max_bins=166,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )


def _histgb_class_weighted(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        class_weight="balanced",
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )


def _histgb_shallow(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=7,
        min_samples_leaf=50,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )


def _rf_250_entropy(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=250,
        criterion="entropy",
        max_depth=None,
        max_features="sqrt",
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=seed,
    )


def _extra_trees_300_unweighted(seed: int) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        class_weight=None,
        n_jobs=1,
        random_state=seed,
    )


def _xgb_shallow_unweighted(seed: int) -> Any:
    XGBClassifier = getattr(importlib.import_module("xgboost"), "XGBClassifier")
    return XGBClassifier(
        n_estimators=400,
        max_depth=2,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=1.0,
        eval_metric="logloss",
        n_jobs=2,
        random_state=seed,
    )


def _lgbm_leaf15_unweighted(seed: int) -> Any:
    LGBMClassifier = getattr(importlib.import_module("lightgbm"), "LGBMClassifier")
    return LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=15,
        is_unbalance=False,
        verbosity=-1,
        n_jobs=2,
        random_state=seed,
    )


def _histgb_optuna(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=190,
        learning_rate=0.09126584432164625,
        max_leaf_nodes=58,
        max_depth=12,
        min_samples_leaf=79,
        l2_regularization=0.318343102958083,
        max_bins=238,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )


def _lgbm_optuna(seed: int) -> Any:
    LGBMClassifier = getattr(importlib.import_module("lightgbm"), "LGBMClassifier")
    return LGBMClassifier(
        n_estimators=434,
        learning_rate=0.034646653174710614,
        num_leaves=59,
        min_child_samples=32,
        subsample=0.8059264473611898,
        subsample_freq=1,
        colsample_bytree=0.569746930326021,
        reg_alpha=0.01474275315991467,
        reg_lambda=0.029204338471814112,
        verbosity=-1,
        n_jobs=2,
        random_state=seed,
    )


def _xgb_optuna(seed: int) -> Any:
    XGBClassifier = getattr(importlib.import_module("xgboost"), "XGBClassifier")
    return XGBClassifier(
        n_estimators=171,
        max_depth=10,
        learning_rate=0.17618561667189314,
        subsample=0.9041986740582306,
        colsample_bytree=0.6523068845866853,
        min_child_weight=2,
        reg_lambda=0.5456725485601477,
        scale_pos_weight=2.0405337280886044,
        eval_metric="logloss",
        n_jobs=2,
        random_state=seed,
    )


def _catboost_optuna(seed: int) -> Any:
    CatBoostClassifier = getattr(importlib.import_module("catboost"), "CatBoostClassifier")
    return CatBoostClassifier(
        iterations=574,
        depth=10,
        learning_rate=0.08960785365368121,
        l2_leaf_reg=4.550475813202184,
        verbose=False,
        random_seed=seed,
    )


def _xrfm_d(seed: int) -> Any:
    XRFM_D_Classifier = getattr(importlib.import_module("pytabkit"), "XRFM_D_Classifier")
    return XRFM_D_Classifier(device="cpu", random_state=seed, n_cv=1, n_refit=0)


def _grande_torch(seed: int) -> Any:
    GRANDEClassifier = getattr(importlib.import_module("GRANDE"), "GRANDEClassifier")
    return GRANDEClassifier(random_state=seed)


def _rulefit_300(seed: int) -> Any:
    RuleFitClassifier = getattr(importlib.import_module("imodels"), "RuleFitClassifier")
    return RuleFitClassifier(n_estimators=200, tree_size=4, max_rules=300, cv=True, random_state=seed)


def _ebm_modern(seed: int) -> Any:
    ExplainableBoostingClassifier = getattr(
        importlib.import_module("interpret.glassbox"), "ExplainableBoostingClassifier"
    )
    return ExplainableBoostingClassifier(random_state=seed, interactions=10)


def _hgb_no_interactions(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.1,
        interaction_cst="no_interactions",
        random_state=seed,
    )


def _adaboost_d3(seed: int) -> Any:
    from sklearn.ensemble import AdaBoostClassifier
    from sklearn.tree import DecisionTreeClassifier

    return AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=3),
        n_estimators=300,
        learning_rate=0.5,
        random_state=seed,
    )


def _xgb(seed: int) -> Any:
    XGBClassifier = getattr(importlib.import_module("xgboost"), "XGBClassifier")
    return XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=2.0,
        eval_metric="logloss",
        n_jobs=2,
        random_state=seed,
    )


def _lgbm(seed: int) -> Any:
    LGBMClassifier = getattr(importlib.import_module("lightgbm"), "LGBMClassifier")
    return LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        is_unbalance=True,
        verbosity=-1,
        n_jobs=2,
        random_state=seed,
    )


def _catboost(seed: int) -> Any:
    CatBoostClassifier = getattr(importlib.import_module("catboost"), "CatBoostClassifier")
    return CatBoostClassifier(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        auto_class_weights="Balanced",
        verbose=False,
        thread_count=2,
        random_seed=seed,
    )


def _catboost_tuned(seed: int) -> Any:
    CatBoostClassifier = getattr(importlib.import_module("catboost"), "CatBoostClassifier")
    return CatBoostClassifier(
        iterations=900,
        depth=8,
        learning_rate=0.03,
        l2_leaf_reg=5.0,
        auto_class_weights="Balanced",
        bootstrap_type="Bernoulli",
        subsample=0.9,
        verbose=False,
        thread_count=2,
        random_seed=seed,
    )


def _xgb_tuned(seed: int) -> Any:
    XGBClassifier = getattr(importlib.import_module("xgboost"), "XGBClassifier")
    return XGBClassifier(
        n_estimators=800,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=2.0,
        scale_pos_weight=2.0,
        tree_method="hist",
        eval_metric="logloss",
        n_jobs=2,
        random_state=seed,
    )


def _lgbm_tuned(seed: int) -> Any:
    LGBMClassifier = getattr(importlib.import_module("lightgbm"), "LGBMClassifier")
    return LGBMClassifier(
        n_estimators=700,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=30,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        is_unbalance=True,
        verbosity=-1,
        n_jobs=2,
        random_state=seed,
    )


def _svm_rbf(seed: int, C: float, gamma: str | float) -> SVC:
    return SVC(
        C=C,
        kernel="rbf",
        gamma=gamma,
        probability=True,
        cache_size=300,
        class_weight="balanced",
        random_state=seed,
    )


def _histgb_ordinal(seed: int, regularized: bool) -> HistGradientBoostingClassifier:
    estimator = _histgb(seed, regularized)
    estimator.set_params(categorical_features=list(range(len(NUMERIC_FEATURES), len(FEATURES))))
    return estimator


def _voting_ensemble(seed: int) -> Any:
    from sklearn.ensemble import VotingClassifier

    members = [
        (
            "histgb",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ordinal")),
                    ("model", _histgb_ordinal(seed, False)),
                ]
            ),
        ),
        (
            "rf",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ordinal")),
                    ("model", _rf(seed, 250, None, "sqrt")),
                ]
            ),
        ),
        (
            "logreg",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ohe_scaled")),
                    ("model", _logreg(seed)),
                ]
            ),
        ),
    ]
    return VotingClassifier(members, voting="soft")


def _stacking_ensemble(seed: int) -> Any:
    from sklearn.ensemble import StackingClassifier

    members = [
        (
            "histgb",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ordinal")),
                    ("model", _histgb_ordinal(seed, False)),
                ]
            ),
        ),
        (
            "rf",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ordinal")),
                    ("model", _rf(seed, 250, None, "sqrt")),
                ]
            ),
        ),
        (
            "logreg",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ohe_scaled")),
                    ("model", _logreg(seed)),
                ]
            ),
        ),
    ]
    return StackingClassifier(
        members,
        final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        cv=3,
        stack_method="predict_proba",
        n_jobs=1,
    )


def _stacking_next(seed: int) -> Any:
    from sklearn.ensemble import StackingClassifier

    members = [
        (
            "histgb_plain",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ordinal")),
                    ("model", _histgb_ordinal(seed, False)),
                ]
            ),
        ),
        (
            "rf_250_balanced",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ordinal")),
                    ("model", _rf(seed, 250, None, "sqrt")),
                ]
            ),
        ),
        (
            "histgb_tuned",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ordinal")),
                    ("model", _histgb_tuned(seed)),
                ]
            ),
        ),
    ]
    return StackingClassifier(
        members,
        final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        cv=3,
        stack_method="predict_proba",
        n_jobs=1,
    )


def _mlp(seed: int, layers: tuple[int, ...], alpha: float, max_iter: int) -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=layers,
        activation="relu",
        alpha=alpha,
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )


def _calibrated(seed: int, estimator: Any, method: str) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(estimator=estimator, method=method, cv=3, ensemble=True)


VARIANTS: tuple[Variant, ...] = (
    Variant("logreg_l2_balanced", "linear", "ohe_scaled", "scaled one-hot L2 logistic regression, balanced classes", lambda s: _logreg(s)),
    Variant("logreg_l2_unweighted", "linear", "ohe_scaled", "same logistic regression without class weights", lambda s: _logreg(s, balanced=False)),
    Variant("logreg_l1_balanced", "linear", "ohe_scaled", "L1 logistic regression with liblinear", lambda s: _logreg(s, penalty="l1")),
    Variant("logreg_l2_rare100", "linear", "ohe_rare", "L2 logistic regression with rare categories pooled at 100", lambda s: _logreg(s)),
    Variant("logreg_l2_robust", "linear", "ohe_robust", "L2 logistic regression with RobustScaler", lambda s: _logreg(s)),
    Variant("sgd_logloss", "linear", "ohe_scaled", "SGDClassifier with log loss", lambda s: _sgd(s, "log_loss")),
    Variant("sgd_modified_huber", "linear", "ohe_scaled", "SGDClassifier with modified Huber loss", lambda s: _sgd(s, "modified_huber")),
    Variant("calibrated_linearsvc", "calibration", "ohe_scaled", "LinearSVC with sigmoid calibration", lambda s: _calibrated(s, LinearSVC(C=0.5, class_weight="balanced", max_iter=5000, random_state=s), "sigmoid")),
    Variant("rf_250_balanced", "bagging", "ordinal", "250 trees, min_samples_leaf=5, balanced subsample", lambda s: _rf(s, 250, None, "sqrt")),
    Variant("rf_500_depth16", "bagging", "ordinal", "500 trees, depth 16, max_features=0.5", lambda s: _rf(s, 500, 16, 0.5)),
    Variant("extra_trees_300", "bagging", "ordinal", "300 extremely randomized trees", lambda s: ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=1, random_state=s)),
    Variant("histgb_plain", "boosting", "ordinal", "sklearn histogram GBDT with early stopping", lambda s: _histgb(s, False)),
    Variant("histgb_regularized", "boosting", "ordinal", "shallow, heavily regularized histogram GBDT", lambda s: _histgb(s, True)),
    Variant("histgb_target_enc", "boosting", "target_enc", "histogram GBDT on cross-fitted target encoding for Country, Agent and MarketSegment", lambda s: _histgb(s, False)),
    Variant("histgb_tuned", "boosting", "ordinal", "histogram GBDT from the 48-trial randomised search (dev CV only)", _histgb_tuned),
    Variant("xgb_hist", "boosting", "ohe_unscaled", "XGBoost histogram boosting, scale_pos_weight=2.0", _xgb, ("xgboost",)),
    Variant("lgbm_gbdt", "boosting", "ordinal", "LightGBM GBDT with is_unbalance", _lgbm, ("lightgbm",)),
    Variant("catboost_ohe", "boosting", "ohe_unscaled", "CatBoost with one-hot inputs and auto class weights", _catboost, ("catboost",)),
    Variant("mlp_64", "deep", "ohe_scaled", "single hidden layer MLP, alpha=1e-3", lambda s: _mlp(s, (64,), 0.001, 40)),
    Variant("mlp_128_64", "deep", "ohe_scaled", "two hidden layer MLP, alpha=1e-2", lambda s: _mlp(s, (128, 64), 0.01, 60)),
    Variant("calibrated_logreg_sigmoid", "calibration", "ohe_scaled", "balanced logistic regression with sigmoid calibration", lambda s: _calibrated(s, _logreg(s), "sigmoid")),
    Variant("calibrated_logreg_isotonic", "calibration", "ohe_scaled", "balanced logistic regression with isotonic calibration", lambda s: _calibrated(s, _logreg(s), "isotonic")),
    Variant("calibrated_histgb_sigmoid", "calibration", "ordinal", "histogram GBDT with sigmoid calibration", lambda s: _calibrated(s, _histgb(s, False), "sigmoid")),
    Variant("svm_rbf_baseline", "kernel", "ohe_scaled", "RBF SVM, C=1, gamma=scale, Platt probabilities", lambda s: _svm_rbf(s, 1.0, "scale")),
    Variant("svm_rbf_tuned", "kernel", "ohe_scaled", "RBF SVM, C=10, gamma=0.01, Platt probabilities", lambda s: _svm_rbf(s, 10.0, 0.01)),
    Variant("xgb_baseline", "boosting", "ohe_unscaled", "XGBoost defaults with scale_pos_weight=2", _xgb, ("xgboost",)),
    Variant("xgb_tuned", "boosting", "ohe_unscaled", "XGBoost deeper regularized search result", _xgb_tuned, ("xgboost",)),
    Variant("lgbm_baseline", "boosting", "ordinal", "LightGBM GBDT baseline with is_unbalance", _lgbm, ("lightgbm",)),
    Variant("lgbm_tuned", "boosting", "ordinal", "LightGBM deeper regularized GBDT", _lgbm_tuned, ("lightgbm",)),
    Variant("catboost_baseline", "boosting", "ohe_unscaled", "CatBoost baseline with auto class weights", _catboost, ("catboost",)),
    Variant("catboost_tuned", "boosting", "ohe_unscaled", "CatBoost deeper regularized with Bernoulli bootstrap", _catboost_tuned, ("catboost",)),
    Variant("calibrated_histgb_isotonic", "calibration", "ordinal", "histogram GBDT with isotonic calibration", lambda s: _calibrated(s, _histgb(s, False), "isotonic")),
    Variant("ensemble_voting", "ensemble", "passthrough", "soft voting over histgb, random forest and logistic regression", _voting_ensemble),
    Variant("ensemble_stacking", "ensemble", "passthrough", "stacking over histgb, random forest and logistic regression", _stacking_ensemble),
    Variant("ensemble_stacking_next", "ensemble", "passthrough", "stacking over histgb_plain, rf_250_balanced and histgb_tuned", _stacking_next),
    Variant("histgb_class_weighted", "boosting", "ordinal", "histogram GBDT with balanced class weights", _histgb_class_weighted),
    Variant("histgb_shallow", "boosting", "ordinal", "shallow histogram GBDT, 7 leaves, min_samples_leaf=50, l2=1", _histgb_shallow),
    Variant("rf_250_entropy", "bagging", "ordinal", "250 trees, entropy splitting, balanced subsample, min_samples_leaf=5", _rf_250_entropy),
    Variant("extra_trees_300_unweighted", "bagging", "ordinal", "300 extremely randomized trees without class weights, min_samples_leaf=3", _extra_trees_300_unweighted),
    Variant("xgb_shallow_unweighted", "boosting", "ohe_unscaled", "XGBoost max_depth=2, no scale_pos_weight, n_estimators=400, lr=0.05", _xgb_shallow_unweighted, ("xgboost",)),
    Variant("lgbm_leaf15_unweighted", "boosting", "ordinal", "LightGBM num_leaves=15, no is_unbalance, n_estimators=400, lr=0.05", _lgbm_leaf15_unweighted, ("lightgbm",)),
    Variant("histgb_optuna", "boosting", "ordinal", "TPE-searched histogram GBDT, 15 Optuna trials", _histgb_optuna),
    Variant("lgbm_optuna", "boosting", "ordinal", "TPE-searched LightGBM, 15 Optuna trials", _lgbm_optuna, ("lightgbm",)),
    Variant("xgb_optuna", "boosting", "ohe_unscaled", "TPE-searched XGBoost, 8 Optuna trials", _xgb_optuna, ("xgboost",)),
    Variant("catboost_optuna", "boosting", "ohe_unscaled", "TPE-searched CatBoost, 4 Optuna trials", _catboost_optuna, ("catboost",)),
    Variant("xrfm_d", "modern", "ordinal", "xRFM feature-learning kernel machine, pytabkit defaults, CPU", _xrfm_d, ("pytabkit",)),
    Variant("grande_torch", "modern", "ordinal", "GRANDE gradient-based axis-aligned tree ensemble (PyTorch)", _grande_torch, ("GRANDE",)),
    Variant("rulefit_300", "modern", "ohe_unscaled", "RuleFit L1 logistic over 200 trees of rules, 300-term budget", _rulefit_300, ("imodels",)),
    Variant("ebm_modern", "modern", "ohe_unscaled", "Explainable Boosting Machine with pairwise interactions", _ebm_modern, ("interpret",)),
    Variant("hgb_no_interactions", "modern", "ordinal", "histogram GBDT restricted to additive effects (interaction_cst)", _hgb_no_interactions),
    Variant("adaboost_d3", "modern", "ordinal", "AdaBoost with depth-3 trees, 300 rounds", _adaboost_d3),
)

VARIANT_NAMES = tuple(v.name for v in VARIANTS)
FAMILIES = tuple(sorted({v.family for v in VARIANTS}))
SMOKE_VARIANTS = ("logreg_l2_balanced", "rf_250_balanced", "histgb_plain", "mlp_64")


def variant_by_name(name: str) -> Variant:
    for variant in VARIANTS:
        if variant.name == name:
            return variant
    raise KeyError(f"unknown variant: {name}; available: {', '.join(VARIANT_NAMES)}")


def missing_dependencies(variant: Variant) -> tuple[str, ...]:
    return tuple(module for module in variant.requires if importlib.util.find_spec(module) is None)


REPRESENTATIONS = ("raw", "pca", "lda")


def _densify(X):
    return X.toarray() if hasattr(X, "toarray") else X


def representation_step(representation: str, seed: int = 42):
    if representation == "raw":
        return None
    if representation == "pca":
        return Pipeline(
            [
                ("densify", FunctionTransformer(_densify)),
                ("pca", PCA(n_components=0.95, random_state=seed)),
            ]
        )
    if representation == "lda":
        return Pipeline(
            [
                ("densify", FunctionTransformer(_densify)),
                ("lda", LinearDiscriminantAnalysis()),
            ]
        )
    raise ValueError(f"unknown representation: {representation}")


def build_pipeline(name: str, seed: int = 42, representation: str = "raw") -> Pipeline:
    variant = variant_by_name(name)
    missing = missing_dependencies(variant)
    if missing:
        raise ImportError(f"{name} needs missing package(s): {', '.join(missing)}")
    estimator = variant.build(seed)
    if isinstance(estimator, HistGradientBoostingClassifier) and variant.preprocessing == "ordinal" and representation == "raw":
        estimator.set_params(categorical_features=list(range(len(NUMERIC_FEATURES), len(FEATURES))))
    steps: list[tuple[str, Any]] = [("preprocess", build_preprocessor(variant.preprocessing))]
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
