import pytest

from src.evaluation.metrics import (
    aggregate_fold_metrics,
    binary_metrics,
    find_f1_threshold,
)


def test_binary_metrics_perfect_predictions():
    metrics = binary_metrics([0, 1], [0.1, 0.9], threshold=0.5)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["confusion_matrix"] == [[1, 0], [0, 1]]


def test_find_f1_threshold_uses_oof_probabilities():
    threshold, best_f1 = find_f1_threshold(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
    )
    assert threshold == pytest.approx(0.8)
    assert best_f1 == pytest.approx(1.0)


def test_aggregate_fold_metrics():
    summary = aggregate_fold_metrics(
        [
            {"roc_auc": 0.7, "f1": 0.5},
            {"roc_auc": 0.9, "f1": 0.7},
        ],
        ["roc_auc", "f1"],
    )
    assert summary["roc_auc_mean"] == pytest.approx(0.8)
    assert summary["roc_auc_std"] == pytest.approx(0.1)
    assert summary["f1_mean"] == pytest.approx(0.6)
