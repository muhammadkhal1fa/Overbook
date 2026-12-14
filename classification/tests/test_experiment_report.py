import pytest

import src.evaluation.experiment_report as report


def _metrics() -> dict:
    return {
        "accuracy": 0.85,
        "precision": 0.82,
        "recall": 0.83,
        "f1": 0.824,
        "roc_auc": 0.935,
        "pr_auc": 0.922,
        "confusion_matrix": [[6000, 900], [900, 4000]],
        "cv_roc_auc_mean": 0.941,
        "cv_roc_auc_std": 0.006,
        "cv_pr_auc_mean": 0.93,
        "cv_pr_auc_std": 0.007,
        "cv_accuracy_mean": 0.86,
        "cv_accuracy_std": 0.008,
        "cv_precision_mean": 0.83,
        "cv_precision_std": 0.009,
        "cv_recall_mean": 0.84,
        "cv_recall_std": 0.01,
        "cv_f1_mean": 0.835,
        "cv_f1_std": 0.01,
        "threshold": 0.41,
        "oof": {
            "accuracy": 0.86,
            "precision": 0.83,
            "recall": 0.84,
            "f1": 0.835,
            "roc_auc": 0.941,
            "pr_auc": 0.93,
        },
        "test_fixed_0_5": {
            "accuracy": 0.85,
            "precision": 0.84,
            "recall": 0.79,
            "f1": 0.81,
            "roc_auc": 0.935,
            "pr_auc": 0.922,
        },
        "cv_folds": 10,
        "cv_time_seconds": 84.0,
        "experiment": "exp-0004_xgboost_baseline",
    }


def _config() -> dict:
    return {
        "experiment": {
            "id": "exp-0004",
            "slug": "exp-0004_xgboost_baseline",
            "model": "xgboost",
            "variant": "baseline",
            "created_at": "2026-12-11",
            "status": "active",
        },
        "model": {
            "name": "xgboost",
            "params": {"n_estimators": 1000, "max_depth": 6},
        },
        "preprocessing": {"encoding": "native"},
    }


def test_title_uses_readable_names():
    assert report._title(_config()) == "exp-0004 - XGBoost Baseline"


def test_report_contains_every_section(monkeypatch):
    monkeypatch.setattr(
        report, "load_record", lambda slug: (_metrics(), _config())
    )
    text = report.build_report("exp-0004_xgboost_baseline")
    for heading in (
        "## Summary",
        "## Configuration",
        "## Results",
        "### Cross-validation",
        "### Out-of-fold",
        "### Test",
        "## Details",
    ):
        assert heading in text


def test_report_copies_metrics_not_rounded_guesses(monkeypatch):
    monkeypatch.setattr(
        report, "load_record", lambda slug: (_metrics(), _config())
    )
    text = report.build_report("exp-0004_xgboost_baseline")
    assert "0.9410" in text  # cv mean
    assert "0.9350" in text  # test roc
    assert "0.410000" in text  # threshold


def test_report_renders_confusion_matrix(monkeypatch):
    monkeypatch.setattr(
        report, "load_record", lambda slug: (_metrics(), _config())
    )
    text = report.build_report("exp-0004_xgboost_baseline")
    assert "[[ 6000,   900]," in text
    assert " [  900,  4000]]" in text


def test_ensemble_report_names_the_selected_candidate(monkeypatch):
    metrics = _metrics()
    metrics.update(
        {
            "selected_candidate": "mean_prob_cat_lgb",
            "candidate_type": "mean_prob",
            "selected_models": ["catboost", "lightgbm"],
            "candidate_count": 14,
        }
    )
    config = _config()
    config["experiment"]["id"] = "exp-0005"
    config["experiment"]["slug"] = "exp-0005_ensemble_stack"
    config["experiment"]["model"] = "ensemble"
    config["experiment"]["variant"] = "oof_stack"
    config.pop("model")
    config.pop("preprocessing")
    monkeypatch.setattr(report, "load_record", lambda slug: (metrics, config))

    text = report.build_report("exp-0005_ensemble_stack")
    assert "exp-0005 - Ensemble OOF Stack" in text
    assert "mean_prob_cat_lgb" in text
    assert "14 candidates" in text


def test_comparison_table_lists_reference_rows(monkeypatch):
    monkeypatch.setattr(
        report, "load_record", lambda slug: (_metrics(), _config())
    )
    text = report.build_report(
        "exp-0004_xgboost_baseline",
        reference=[
            ("exp-0003_lightgbm_baseline", _metrics()),
            ("exp-0004_xgboost_baseline", _metrics()),
        ],
    )
    assert "## Comparison" in text
    assert "`exp-0003_lightgbm_baseline`" in text
