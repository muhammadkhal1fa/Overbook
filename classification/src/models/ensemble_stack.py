from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import catboost
import joblib
import lightgbm
import numpy as np
import pandas as pd
import xgboost
from sklearn.linear_model import LogisticRegression

from src.data.split import REPO_ROOT, load_config
from src.evaluation.metrics import (
    aggregate_fold_metrics,
    binary_metrics,
    find_f1_threshold,
)
from src.evaluation.plots import save_diagnostic_plots
from src.models.experiment_runner import (
    _write_metadata,
    environment_text,
    resolve_config_path,
)

METRIC_KEYS = ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]
PROBABILITY_EPSILON = 1e-6


def _logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(
        probability,
        PROBABILITY_EPSILON,
        1.0 - PROBABILITY_EPSILON,
    )
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -50.0, 50.0)))


def _load_base_predictions(
    config: dict[str, Any],
) -> tuple[
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame],
    pd.DataFrame,
    pd.DataFrame,
]:
    oof_frames: dict[str, pd.DataFrame] = {}
    test_frames: dict[str, pd.DataFrame] = {}
    base_models = list(config["base_models"])

    for base in base_models:
        name = str(base["name"])
        oof_path = (REPO_ROOT / base["oof_predictions"]).resolve()
        test_path = (REPO_ROOT / base["test_predictions"]).resolve()
        if not oof_path.exists():
            raise FileNotFoundError(f"Missing OOF predictions: {oof_path}")
        if not test_path.exists():
            raise FileNotFoundError(f"Missing test predictions: {test_path}")
        oof_frames[name] = pd.read_csv(oof_path)
        test_frames[name] = pd.read_csv(test_path)

    reference_oof = oof_frames[str(base_models[0]["name"])]
    reference_test = test_frames[str(base_models[0]["name"])]
    for base in base_models:
        name = str(base["name"])
        oof = oof_frames[name]
        test = test_frames[name]
        if not len(oof) == len(reference_oof):
            raise ValueError(f"OOF row count mismatch for {name}")
        if not len(test) == len(reference_test):
            raise ValueError(f"Test row count mismatch for {name}")
        for column in ["row_index", "group_id", "y_true", "cv_fold"]:
            if not oof[column].equals(reference_oof[column]):
                raise ValueError(
                    f"OOF column {column!r} is misaligned for {name}"
                )
        for column in ["row_index", "group_id", "y_true"]:
            if not test[column].equals(reference_test[column]):
                raise ValueError(
                    f"Test column {column!r} is misaligned for {name}"
                )

    return oof_frames, test_frames, reference_oof, reference_test


def _feature_matrix(
    frames: dict[str, pd.DataFrame],
    models: list[str],
    transform: str,
) -> np.ndarray:
    columns: list[np.ndarray] = []
    for name in models:
        probabilities = frames[name]["y_prob"].to_numpy(dtype=float)
        if transform == "probability":
            columns.append(probabilities)
        elif transform == "logit":
            columns.append(_logit(probabilities))
        else:
            raise ValueError(f"Unknown transform: {transform!r}")
    return np.column_stack(columns)


def _fit_stacker(
    features: np.ndarray,
    target: np.ndarray,
    config: dict[str, Any],
) -> LogisticRegression:
    model = LogisticRegression(**dict(config["stacker"]))
    model.fit(features, target)
    return model


def _cross_fit_stacker(
    features: np.ndarray,
    target: np.ndarray,
    folds: np.ndarray,
    config: dict[str, Any],
) -> np.ndarray:
    oof_probability = np.full(len(target), np.nan, dtype=float)
    for fold in sorted(np.unique(folds).tolist()):
        training_mask = folds != fold
        validation_mask = folds == fold
        model = _fit_stacker(
            features[training_mask],
            target[training_mask],
            config,
        )
        oof_probability[validation_mask] = model.predict_proba(
            features[validation_mask]
        )[:, 1]
    if np.isnan(oof_probability).any():
        raise RuntimeError("Some rows are missing stacked OOF predictions.")
    return oof_probability


def _candidate_oof(
    candidate: dict[str, Any],
    oof_frames: dict[str, pd.DataFrame],
    target: np.ndarray,
    folds: np.ndarray,
    config: dict[str, Any],
) -> np.ndarray:
    models = list(candidate["models"])
    candidate_type = str(candidate["type"])

    if candidate_type == "mean_prob":
        return _feature_matrix(
            oof_frames, models, "probability"
        ).mean(axis=1)
    if candidate_type == "mean_logit":
        return _sigmoid(
            _feature_matrix(oof_frames, models, "logit").mean(axis=1)
        )
    if candidate_type == "logistic_prob":
        features = _feature_matrix(oof_frames, models, "probability")
        return _cross_fit_stacker(features, target, folds, config)
    if candidate_type == "logistic_logit":
        features = _feature_matrix(oof_frames, models, "logit")
        return _cross_fit_stacker(features, target, folds, config)
    raise ValueError(f"Unknown candidate type: {candidate_type!r}")


def _candidate_test(
    candidate: dict[str, Any],
    oof_frames: dict[str, pd.DataFrame],
    test_frames: dict[str, pd.DataFrame],
    target: np.ndarray,
    config: dict[str, Any],
) -> tuple[np.ndarray, LogisticRegression | None]:
    models = list(candidate["models"])
    candidate_type = str(candidate["type"])

    if candidate_type == "mean_prob":
        return _feature_matrix(
            test_frames, models, "probability"
        ).mean(axis=1), None
    if candidate_type == "mean_logit":
        return _sigmoid(
            _feature_matrix(test_frames, models, "logit").mean(axis=1)
        ), None
    if candidate_type == "logistic_prob":
        train_features = _feature_matrix(
            oof_frames, models, "probability"
        )
        test_features = _feature_matrix(
            test_frames, models, "probability"
        )
        model = _fit_stacker(train_features, target, config)
        return model.predict_proba(test_features)[:, 1], model
    if candidate_type == "logistic_logit":
        train_features = _feature_matrix(oof_frames, models, "logit")
        test_features = _feature_matrix(test_frames, models, "logit")
        model = _fit_stacker(train_features, target, config)
        return model.predict_proba(test_features)[:, 1], model
    raise ValueError(f"Unknown candidate type: {candidate_type!r}")


def _candidate_metrics(
    target: np.ndarray,
    probability: np.ndarray,
) -> dict[str, Any]:
    threshold, best_f1 = find_f1_threshold(target, probability)
    metrics = binary_metrics(target, probability, threshold)
    return {
        **metrics,
        "threshold": threshold,
        "best_f1": best_f1,
    }


def run_experiment(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    experiment = config["experiment"]
    experiment_dir = (REPO_ROOT / config["paths"]["experiment_dir"]).resolve()
    artifacts_dir = (REPO_ROOT / config["paths"]["artifacts_dir"]).resolve()
    plots_dir = experiment_dir / "plots"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    oof_frames, test_frames, reference_oof, reference_test = (
        _load_base_predictions(config)
    )
    target_oof = reference_oof["y_true"].to_numpy(dtype=int)
    target_test = reference_test["y_true"].to_numpy(dtype=int)
    folds = reference_oof["cv_fold"].to_numpy(dtype=int)

    expected_folds = list(range(int(config["evaluation"]["cv_folds"])))
    if sorted(np.unique(folds).tolist()) != expected_folds:
        raise ValueError("Base OOF folds do not match the configured folds.")

    candidate_records: list[dict[str, Any]] = []
    candidate_oof_probabilities: dict[str, np.ndarray] = {}
    candidates_by_name: dict[str, dict[str, Any]] = {}
    for candidate in config["candidates"]:
        name = str(candidate["name"])
        probability = _candidate_oof(
            candidate,
            oof_frames,
            target_oof,
            folds,
            config,
        )
        metrics = _candidate_metrics(target_oof, probability)
        candidate_oof_probabilities[name] = probability
        candidates_by_name[name] = candidate
        candidate_records.append(
            {
                "name": name,
                "type": candidate["type"],
                "models": "+".join(candidate["models"]),
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "threshold": metrics["threshold"],
            }
        )

    comparison = pd.DataFrame(candidate_records).sort_values(
        ["roc_auc", "pr_auc"],
        ascending=False,
    )
    comparison.to_csv(
        experiment_dir / "candidate_comparison.csv",
        index=False,
    )

    selected_name = str(comparison.iloc[0]["name"])
    selected_candidate = candidates_by_name[selected_name]
    selected_oof = candidate_oof_probabilities[selected_name]
    threshold, best_oof_f1 = find_f1_threshold(target_oof, selected_oof)
    oof_metrics = binary_metrics(target_oof, selected_oof, threshold)
    oof_metrics_fixed = binary_metrics(
        target_oof,
        selected_oof,
        float(config["evaluation"]["fixed_threshold"]),
    )

    fold_records: list[dict[str, Any]] = []
    for fold in expected_folds:
        validation_mask = folds == fold
        fold_metrics = binary_metrics(
            target_oof[validation_mask],
            selected_oof[validation_mask],
            threshold,
        )
        fold_records.append(
            {
                "fold": fold,
                "validation_rows": int(validation_mask.sum()),
                "validation_positive_rate": float(
                    target_oof[validation_mask].mean()
                ),
                **fold_metrics,
            }
        )
    cv_results = pd.DataFrame(fold_records)
    cv_results.to_csv(experiment_dir / "cv_results.csv", index=False)
    cv_summary = aggregate_fold_metrics(fold_records, METRIC_KEYS)

    test_probability, final_model = _candidate_test(
        selected_candidate,
        oof_frames,
        test_frames,
        target_oof,
        config,
    )
    test_metrics = binary_metrics(
        target_test,
        test_probability,
        threshold,
    )
    test_metrics_fixed = binary_metrics(
        target_test,
        test_probability,
        float(config["evaluation"]["fixed_threshold"]),
    )

    pd.DataFrame(
        {
            "row_index": reference_oof["row_index"].to_numpy(),
            "group_id": reference_oof["group_id"].to_numpy(),
            "cv_fold": folds,
            "y_true": target_oof,
            "y_prob": selected_oof,
            "y_pred": (selected_oof >= threshold).astype(int),
        }
    ).to_csv(artifacts_dir / "oof_predictions.csv", index=False)

    pd.DataFrame(
        {
            "row_index": reference_test["row_index"].to_numpy(),
            "group_id": reference_test["group_id"].to_numpy(),
            "y_true": target_test,
            "y_prob": test_probability,
            "y_pred": (test_probability >= threshold).astype(int),
        }
    ).to_csv(artifacts_dir / "test_predictions.csv", index=False)

    if final_model is not None:
        joblib.dump(final_model, artifacts_dir / "stacker.joblib")

    save_diagnostic_plots(
        target_oof,
        selected_oof,
        threshold,
        plots_dir,
        "oof",
    )
    save_diagnostic_plots(
        target_test,
        test_probability,
        threshold,
        plots_dir,
        "test",
    )

    details: dict[str, Any] = {
        "selected_candidate": selected_name,
        "candidate_type": selected_candidate["type"],
        "models": selected_candidate["models"],
        "threshold": threshold,
        "candidate_count": len(candidate_records),
        "candidate_comparison": candidate_records,
    }
    if final_model is not None:
        details["stacker_coefficients"] = final_model.coef_[0].tolist()
        details["stacker_intercept"] = float(final_model.intercept_[0])
    (artifacts_dir / "ensemble_details.json").write_text(
        json.dumps(details, indent=2),
        encoding="utf-8",
    )

    metrics = {
        "accuracy": test_metrics["accuracy"],
        "precision": test_metrics["precision"],
        "recall": test_metrics["recall"],
        "f1": test_metrics["f1"],
        "roc_auc": test_metrics["roc_auc"],
        "pr_auc": test_metrics["pr_auc"],
        "confusion_matrix": test_metrics["confusion_matrix"],
        "cv_roc_auc_mean": cv_summary["roc_auc_mean"],
        "cv_roc_auc_std": cv_summary["roc_auc_std"],
        "cv_pr_auc_mean": cv_summary["pr_auc_mean"],
        "cv_pr_auc_std": cv_summary["pr_auc_std"],
        "cv_accuracy_mean": cv_summary["accuracy_mean"],
        "cv_accuracy_std": cv_summary["accuracy_std"],
        "cv_precision_mean": cv_summary["precision_mean"],
        "cv_precision_std": cv_summary["precision_std"],
        "cv_recall_mean": cv_summary["recall_mean"],
        "cv_recall_std": cv_summary["recall_std"],
        "cv_f1_mean": cv_summary["f1_mean"],
        "cv_f1_std": cv_summary["f1_std"],
        "threshold": threshold,
        "threshold_strategy": config["evaluation"]["threshold_strategy"],
        "oof_best_f1": best_oof_f1,
        "oof": oof_metrics,
        "oof_fixed_0_5": oof_metrics_fixed,
        "test_fixed_0_5": test_metrics_fixed,
        "development_rows": int(len(reference_oof)),
        "test_rows": int(len(reference_test)),
        "cv_folds": len(expected_folds),
        "experiment": experiment["slug"],
        "selected_candidate": selected_name,
        "candidate_type": selected_candidate["type"],
        "selected_models": selected_candidate["models"],
        "candidate_count": len(candidate_records),
    }
    (experiment_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    (experiment_dir / "environment.txt").write_text(
        environment_text(
            {
                "catboost": catboost.__version__,
                "lightgbm": lightgbm.__version__,
                "xgboost": xgboost.__version__,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    _write_metadata(config, config_path, experiment_dir)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="classification/configs/classification/ensemble_stack.yaml",
    )
    args = parser.parse_args()
    config_path = resolve_config_path(args.config)
    metrics = run_experiment(config_path)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
