from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(
    y_true: Iterable[int],
    y_prob: Iterable[float],
    threshold: float,
) -> dict[str, Any]:
    y_true_array = np.asarray(y_true, dtype=int)
    y_prob_array = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_array >= threshold).astype(int)
    has_two_classes = len(np.unique(y_true_array)) == 2

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true_array, y_pred)),
        "precision": float(
            precision_score(y_true_array, y_pred, zero_division=0)
        ),
        "recall": float(recall_score(y_true_array, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_array, y_pred, zero_division=0)),
        "roc_auc": (
            float(roc_auc_score(y_true_array, y_prob_array))
            if has_two_classes
            else float("nan")
        ),
        "pr_auc": (
            float(average_precision_score(y_true_array, y_prob_array))
            if has_two_classes
            else float("nan")
        ),
        "confusion_matrix": confusion_matrix(
            y_true_array, y_pred, labels=[0, 1]
        ).tolist(),
        "threshold": float(threshold),
    }
    return metrics


def find_f1_threshold(
    y_true: Iterable[int], y_prob: Iterable[float]
) -> tuple[float, float]:
    y_true_array = np.asarray(y_true, dtype=int)
    y_prob_array = np.asarray(y_prob, dtype=float)
    if len(np.unique(y_true_array)) < 2:
        return 0.5, 0.0

    precision, recall, thresholds = precision_recall_curve(
        y_true_array, y_prob_array
    )
    numerator = 2 * precision * recall
    denominator = precision + recall
    f1 = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0,
    )
    best_index = int(np.argmax(f1[:-1]))
    return float(thresholds[best_index]), float(f1[best_index])


def aggregate_fold_metrics(
    fold_metrics: list[dict[str, Any]], keys: Iterable[str]
) -> dict[str, float]:
    result: dict[str, float] = {}
    for key in keys:
        values = np.asarray([metrics[key] for metrics in fold_metrics], dtype=float)
        result[f"{key}_mean"] = float(np.nanmean(values))
        result[f"{key}_std"] = float(np.nanstd(values, ddof=0))
    return result
