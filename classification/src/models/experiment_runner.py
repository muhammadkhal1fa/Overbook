from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml

from src.data.split import REPO_ROOT, load_config
from src.evaluation.metrics import (
    aggregate_fold_metrics,
    binary_metrics,
    find_f1_threshold,
)
from src.evaluation.plots import save_diagnostic_plots
from src.preprocessing.build import load_development, load_test
from src.preprocessing.dimensionality import (
    reduction_type,
    summarise_folds,
    summarise_reducer,
)

METRIC_KEYS = ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]

PrepareDevelopment = Callable[
    [pd.DataFrame, dict[str, Any]],
    tuple[pd.DataFrame, np.ndarray, Any],
]
PrepareTest = Callable[
    [pd.DataFrame, dict[str, Any], Any],
    tuple[pd.DataFrame, np.ndarray],
]
ModelFactory = Callable[[dict[str, Any]], Any]
SaveModel = Callable[[Any, Path], None]


def resolve_config_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    candidate = (REPO_ROOT / path).resolve()
    if candidate.exists():
        return candidate
    candidate = (Path.cwd() / path).resolve()
    if candidate.exists():
        return candidate
    return (REPO_ROOT / path).resolve()


def _git_commit() -> str:
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
        return f"{head}-dirty" if dirty else head
    except Exception:
        return ""


def environment_text(extra_versions: dict[str, str] | None = None) -> str:
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
    }
    if extra_versions:
        versions.update(extra_versions)
    return "\n".join(f"{name}={version}" for name, version in versions.items())


def _write_metadata(
    config: dict[str, Any],
    config_path: Path,
    experiment_dir: Path,
) -> None:
    experiment = config["experiment"]
    meta = {
        "id": experiment["id"],
        "task": experiment["task"],
        "model": experiment["model"],
        "variant": experiment["variant"],
        "status": experiment["status"],
        "created_at": experiment["created_at"],
        "git_commit": _git_commit(),
        "owner": experiment["owner"],
        "prediction_point": experiment["prediction_point"],
        "config": str(config_path.relative_to(REPO_ROOT)).replace("\\", "/"),
    }
    (experiment_dir / "meta.yaml").write_text(
        yaml.safe_dump(meta, sort_keys=False),
        encoding="utf-8",
    )
    (experiment_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )


def _default_save_model(model: Any, path: Path) -> None:
    joblib.dump(model, path)


def _feature_importance_frame(
    model: Any,
    feature_names: list[str],
) -> pd.DataFrame | None:
    if not hasattr(model, "feature_importances_"):
        return None
    importances = np.asarray(model.feature_importances_, dtype=float)
    if len(importances) != len(feature_names):
        return None
    return pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
        }
    ).sort_values("importance", ascending=False)


def _extract_reducer(model: Any) -> Any | None:
    """Return the fitted reducer inside a model pipeline, if any."""
    if hasattr(model, "named_steps"):
        return model.named_steps.get("reduction")
    return None


def run_experiment(
    config_path: Path,
    *,
    prepare_development: PrepareDevelopment,
    prepare_test: PrepareTest,
    model_factory: ModelFactory | None = None,
    estimator_factory: Callable[[dict[str, Any]], Any] | None = None,
    extra_versions: dict[str, str] | None = None,
    save_model: SaveModel | None = None,
) -> dict[str, Any]:
    if model_factory is None and estimator_factory is None:
        raise ValueError(
            "Either model_factory or estimator_factory must be provided."
        )
    config = load_config(config_path)
    experiment = config["experiment"]
    experiment_dir = (REPO_ROOT / config["paths"]["experiment_dir"]).resolve()
    artifacts_dir = (REPO_ROOT / config["paths"]["artifacts_dir"]).resolve()
    plots_dir = experiment_dir / "plots"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    development = load_development(config)
    X_development, y_development, prepare_state = prepare_development(
        development, config
    )
    cv_column = str(config["data"]["cv_column"])
    if cv_column not in development.columns:
        raise ValueError(f"Missing CV column: {cv_column}")

    cv_folds = sorted(development[cv_column].unique().tolist())
    expected_folds = list(range(int(config["evaluation"]["cv_folds"])))
    if cv_folds != expected_folds:
        raise ValueError(
            f"CV folds {cv_folds} do not match expected {expected_folds}."
        )

    oof_probability = np.full(len(development), np.nan, dtype=float)
    fold_masks: dict[int, np.ndarray] = {}
    fit_times: dict[int, float] = {}
    reduction_records: list[dict[str, Any]] = []

    def make_model() -> Any:
        if estimator_factory is not None:
            return estimator_factory(config)
        return model_factory(config)

    cv_start = time.perf_counter()

    for fold in cv_folds:
        fold_start = time.perf_counter()
        validation_mask = development[cv_column].eq(fold).to_numpy()
        training_mask = ~validation_mask
        fold_masks[fold] = validation_mask

        model = make_model()
        model.fit(
            X_development.iloc[training_mask],
            y_development[training_mask],
        )
        reducer = _extract_reducer(model)
        if reducer is not None:
            summary = summarise_reducer(reducer)
            if summary is not None:
                reduction_records.append({"fold": fold, **summary})
        fit_times[fold] = time.perf_counter() - fold_start
        oof_probability[validation_mask] = model.predict_proba(
            X_development.iloc[validation_mask]
        )[:, 1]
        print(
            f"fold {fold + 1}/{len(cv_folds)} "
            f"train={int(training_mask.sum())} "
            f"validation={int(validation_mask.sum())} "
            f"time={fit_times[fold]:.2f}s"
        )

    cv_time = time.perf_counter() - cv_start
    if np.isnan(oof_probability).any():
        raise RuntimeError("Some development rows are missing OOF predictions.")

    threshold, best_oof_f1 = find_f1_threshold(
        y_development, oof_probability
    )
    oof_metrics = binary_metrics(
        y_development, oof_probability, threshold
    )
    oof_metrics_fixed = binary_metrics(
        y_development,
        oof_probability,
        float(config["evaluation"]["fixed_threshold"]),
    )

    fold_records: list[dict[str, Any]] = []
    for fold in cv_folds:
        validation_mask = fold_masks[fold]
        metrics = binary_metrics(
            y_development[validation_mask],
            oof_probability[validation_mask],
            threshold,
        )
        fold_records.append(
            {
                "fold": fold,
                "train_rows": int((~validation_mask).sum()),
                "validation_rows": int(validation_mask.sum()),
                "train_positive_rate": float(
                    y_development[~validation_mask].mean()
                ),
                "validation_positive_rate": float(
                    y_development[validation_mask].mean()
                ),
                **metrics,
                "fit_time_seconds": fit_times[fold],
            }
        )

    cv_summary = aggregate_fold_metrics(fold_records, METRIC_KEYS)
    cv_results = pd.DataFrame(fold_records)
    cv_results.to_csv(experiment_dir / "cv_results.csv", index=False)
    if reduction_records:
        pd.DataFrame(reduction_records).to_csv(
            experiment_dir / "reduction_summary.csv", index=False
        )

    test = load_test(config)
    X_test, y_test = prepare_test(test, config, prepare_state)
    final_model = make_model()
    final_fit_start = time.perf_counter()
    final_model.fit(X_development, y_development)
    final_fit_time = time.perf_counter() - final_fit_start
    final_reducer = _extract_reducer(final_model)
    final_reduction = (
        summarise_reducer(final_reducer)
        if final_reducer is not None
        else None
    )
    test_probability = final_model.predict_proba(X_test)[:, 1]

    test_metrics = binary_metrics(y_test, test_probability, threshold)
    test_metrics_fixed = binary_metrics(
        y_test,
        test_probability,
        float(config["evaluation"]["fixed_threshold"]),
    )

    saver = save_model or _default_save_model
    saver(final_model, artifacts_dir / "model.joblib")

    importances = _feature_importance_frame(
        final_model, list(X_development.columns)
    )
    if importances is not None:
        importances.to_csv(
            artifacts_dir / "feature_importances.csv",
            index=False,
        )

    pd.DataFrame(
        {
            "row_index": development["row_index"].to_numpy(),
            "group_id": development["group_id"].to_numpy(),
            "cv_fold": development[cv_column].to_numpy(),
            "y_true": y_development,
            "y_prob": oof_probability,
            "y_pred": (oof_probability >= threshold).astype(int),
        }
    ).to_csv(artifacts_dir / "oof_predictions.csv", index=False)

    pd.DataFrame(
        {
            "row_index": test["row_index"].to_numpy(),
            "group_id": test["group_id"].to_numpy(),
            "y_true": y_test,
            "y_prob": test_probability,
            "y_pred": (test_probability >= threshold).astype(int),
        }
    ).to_csv(artifacts_dir / "test_predictions.csv", index=False)

    save_diagnostic_plots(
        y_development,
        oof_probability,
        threshold,
        plots_dir,
        "oof",
    )
    save_diagnostic_plots(
        y_test,
        test_probability,
        threshold,
        plots_dir,
        "test",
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
        "development_rows": int(len(development)),
        "test_rows": int(len(test)),
        "cv_folds": len(cv_folds),
        "cv_time_seconds": cv_time,
        "training_time_seconds": final_fit_time,
        "reduction": {
            "type": reduction_type(config),
            "per_fold": summarise_folds(reduction_records),
            "final_model": final_reduction,
        },
        "experiment": experiment["slug"],
    }
    (experiment_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    (experiment_dir / "environment.txt").write_text(
        environment_text(extra_versions) + "\n",
        encoding="utf-8",
    )
    _write_metadata(config, config_path, experiment_dir)

    return metrics
