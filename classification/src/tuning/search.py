from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from optuna.trial import Trial
from sklearn.metrics import roc_auc_score

from src.data.split import REPO_ROOT, load_config
from src.models.experiment_runner import resolve_config_path
from src.preprocessing.build import (
    catboost_cat_features,
    load_development,
    prepare_catboost_xy,
    prepare_native_categorical_xy,
    prepare_xy,
)

MODELS = ("logistic_regression", "lightgbm", "xgboost", "catboost")

DEFAULT_TRIALS = {
    "logistic_regression": 60,
    "lightgbm": 60,
    "xgboost": 60,
    "catboost": 30,
}

DEFAULT_CONFIGS = {
    "logistic_regression": "classification/configs/classification/logreg_baseline.yaml",
    "lightgbm": "classification/configs/classification/lightgbm_baseline.yaml",
    "xgboost": "classification/configs/classification/xgboost_baseline.yaml",
    "catboost": "classification/configs/classification/catboost_baseline.yaml",
}

SELECTION_METRIC = "mean_fold_roc_auc"


def suggest_params(trial: Trial, model: str) -> dict[str, Any]:
    """Return the hyperparameter suggestion for one Optuna trial.

    Ranges are deliberately wide enough to include the shipped baseline so
    that tuning can discover it rather than being constrained around it.
    """
    if model == "logistic_regression":
        return {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "class_weight": trial.suggest_categorical(
                "class_weight", [None, "balanced"]
            ),
        }

    if model == "lightgbm":
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 300, 1500, step=100
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.02, 0.15, log=True
            ),
            "num_leaves": trial.suggest_int(
                "num_leaves", 15, 255, log=True
            ),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 10, 100
            ),
            "feature_fraction": trial.suggest_float(
                "feature_fraction", 0.5, 1.0
            ),
            "bagging_fraction": trial.suggest_float(
                "bagging_fraction", 0.6, 1.0
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-2, 20.0, log=True
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", 1e-3, 5.0, log=True
            ),
        }

    if model == "xgboost":
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 300, 1200, step=100
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.02, 0.15, log=True
            ),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_float(
                "min_child_weight", 1.0, 30.0, log=True
            ),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.5, 1.0
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-2, 10.0, log=True
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", 1e-3, 5.0, log=True
            ),
            "gamma": trial.suggest_float("gamma", 0.0, 3.0),
        }

    if model == "catboost":
        return {
            "iterations": trial.suggest_int(
                "iterations", 400, 1200, step=100
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.02, 0.12, log=True
            ),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float(
                "l2_leaf_reg", 1.0, 20.0, log=True
            ),
            "random_strength": trial.suggest_float(
                "random_strength", 0.0, 2.0
            ),
            "bagging_temperature": trial.suggest_float(
                "bagging_temperature", 0.0, 1.0
            ),
            "border_count": trial.suggest_categorical(
                "border_count", [64, 128, 254]
            ),
        }

    raise ValueError(f"Unknown model: {model!r}")


def build_estimator(
    model: str,
    params: dict[str, Any],
    config: dict[str, Any],
) -> Any:
    if model == "logistic_regression":
        from src.preprocessing.build import build_pipeline

        pipeline_config = dict(config)
        pipeline_config["model"] = {
            "name": "logistic_regression",
            "params": params,
        }
        return build_pipeline(pipeline_config)

    if model == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(**params)

    if model == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(**params)

    if model == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            cat_features=catboost_cat_features(config),
            **params,
        )

    raise ValueError(f"Unknown model: {model!r}")


def prepare_features(
    model: str, config: dict[str, Any]
) -> tuple[pd.DataFrame, np.ndarray]:
    development = load_development(config)
    target = str(config["data"]["target"])
    y = development[target].astype(int).to_numpy()
    if model == "logistic_regression":
        X, y = prepare_xy(development, config)
    elif model == "catboost":
        X, y = prepare_catboost_xy(development, config)
    else:
        X, _, _ = prepare_native_categorical_xy(development, config)
    return X, y


def cross_validate(
    *,
    model: str,
    config: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    params: dict[str, Any],
    trial: Trial | None = None,
) -> dict[str, Any]:
    """Run the 10-fold grouped CV and return OOF diagnostics.

    When ``trial`` is provided, the running mean fold AUC is reported after
    every fold so the pruner can stop hopeless trials early. The returned
    score is always the full 10-fold mean, so pruned trials never influence
    the final ranking.
    """
    oof = np.full(len(y), np.nan, dtype=float)
    fold_aucs: list[float] = []
    for step, fold in enumerate(np.unique(folds), start=1):
        validation = folds == fold
        estimator = build_estimator(model, params, config)
        estimator.fit(X.iloc[~validation], y[~validation])
        probability = estimator.predict_proba(X.iloc[validation])[:, 1]
        oof[validation] = probability
        auc = float(roc_auc_score(y[validation], probability))
        fold_aucs.append(auc)
        if trial is not None:
            trial.report(float(np.mean(fold_aucs)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()

    if np.isnan(oof).any():
        raise RuntimeError("Missing OOF predictions after CV.")
    return {
        "fold_aucs": fold_aucs,
        "mean_fold_auc": float(np.mean(fold_aucs)),
        "std_fold_auc": float(np.std(fold_aucs, ddof=1)),
        "pooled_oof_auc": float(roc_auc_score(y, oof)),
    }


def _trial_callback(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
    if trial.state is optuna.trial.TrialState.PRUNED:
        print(f"[pruned] trial {trial.number}")
        return
    value = "nan" if trial.value is None else f"{trial.value:.6f}"
    mean_auc = trial.user_attrs.get("mean_fold_auc")
    pooled = trial.user_attrs.get("pooled_oof_auc")
    detail = ""
    if mean_auc is not None and pooled is not None:
        detail = f" fold_mean={mean_auc:.6f} pooled={pooled:.6f}"
    print(
        f"[trial {trial.number}] {trial.state.name} value={value}{detail} "
        f"({trial.duration.total_seconds():.0f}s)"
    )
    if study.best_trial.number == trial.number:
        print(f"  new best: {json.dumps(trial.params)}")


def run_search(
    *,
    model: str,
    config_path: Path,
    trials: int,
    seed: int = 42,
    timeout: float | None = None,
    gpu: bool = True,
    fresh: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    if model not in MODELS:
        raise ValueError(f"Unknown model: {model!r}")

    config = load_config(config_path)
    X, y = prepare_features(model, config)
    folds = load_development(config)[str(config["data"]["cv_column"])].to_numpy()

    base_params = dict(config["model"]["params"])
    if model == "catboost":
        base_params["task_type"] = "GPU" if gpu else "CPU"
        base_params["devices"] = "0"
        base_params.setdefault("thread_count", -1)
        base_params["verbose"] = False
        base_params["allow_writing_files"] = False
    if model == "logistic_regression":
        # The pipeline owns preprocessing; the suggestion only replaces C and
        # class_weight, so make sure solver settings stay comparable.
        base_params.setdefault("solver", "lbfgs")
        base_params.setdefault("random_state", seed)
        base_params.setdefault("max_iter", 3000)

    def objective(trial: Trial) -> float:
        suggested = suggest_params(trial, model)
        params = dict(base_params)
        params.update(suggested)
        result = cross_validate(
            model=model,
            config=config,
            X=X,
            y=y,
            folds=folds,
            params=params,
            trial=trial,
        )
        trial.set_user_attr("mean_fold_auc", result["mean_fold_auc"])
        trial.set_user_attr("std_fold_auc", result["std_fold_auc"])
        trial.set_user_attr("pooled_oof_auc", result["pooled_oof_auc"])
        trial.set_user_attr("fold_aucs", result["fold_aucs"])
        return result["mean_fold_auc"]

    if output_dir is None:
        output_dir = (
            REPO_ROOT / "classification" / "artifacts" / "tuning" / model
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    storage_path = output_dir / "study.db"
    if fresh and storage_path.exists():
        storage_path.unlink()

    sampler = optuna.samplers.TPESampler(
        seed=seed, multivariate=True, n_startup_trials=8
    )
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=5, n_warmup_steps=3
    )
    study = optuna.create_study(
        study_name=f"{model}_{SELECTION_METRIC}",
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        storage=f"sqlite:///{storage_path.as_posix()}",
        load_if_exists=True,
    )

    started = time.perf_counter()
    study.optimize(
        objective,
        n_trials=trials,
        timeout=timeout,
        callbacks=[_trial_callback],
    )
    elapsed = time.perf_counter() - started

    trials_frame = study.trials_dataframe(
        attrs=("number", "state", "value", "duration", "params", "user_attrs")
    )
    trials_frame.to_csv(output_dir / "trials.csv", index=False)

    best = study.best_trial
    summary = {
        "model": model,
        "selection_metric": SELECTION_METRIC,
        "best_value": float(best.value),
        "best_trial": int(best.number),
        "best_params": dict(best.params),
        "mean_fold_auc": float(best.user_attrs["mean_fold_auc"]),
        "std_fold_auc": float(best.user_attrs["std_fold_auc"]),
        "pooled_oof_auc": float(best.user_attrs["pooled_oof_auc"]),
        "fold_aucs": list(best.user_attrs["fold_aucs"]),
        "trials": len(study.trials),
        "pruned": sum(
            t.state is optuna.trial.TrialState.PRUNED for t in study.trials
        ),
        "search_time_seconds": elapsed,
        "config": str(config_path),
        "gpu": bool(gpu) if model == "catboost" else False,
    }
    (output_dir / "best_params.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optuna hyperparameter search on the split_v2 CV folds."
    )
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Optional wall-clock budget in seconds.",
    )
    parser.add_argument(
        "--gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="CatBoost only: train trials on the GPU when available.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Delete the existing Optuna study before searching.",
    )
    parser.add_argument("--output", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    trials = args.trials or DEFAULT_TRIALS[args.model]
    config_path = resolve_config_path(
        args.config or DEFAULT_CONFIGS[args.model]
    )
    summary = run_search(
        model=args.model,
        config_path=config_path,
        trials=trials,
        seed=args.seed,
        timeout=args.timeout,
        gpu=args.gpu,
        fresh=args.fresh,
        output_dir=Path(args.output) if args.output else None,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
