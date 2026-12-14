import pytest

import src.evaluation.tuning_report as report


def _metrics() -> dict:
    return {
        "experiment": "exp-x",
        "roc_auc": 0.93,
        "pr_auc": 0.92,
        "f1": 0.81,
        "threshold": 0.34,
        "cv_roc_auc_mean": 0.94,
        "cv_roc_auc_std": 0.006,
        "oof": {"roc_auc": 0.941},
    }


def _tuning() -> dict:
    return {
        "trials": 60,
        "pruned": 2,
        "best_trial": 17,
        "search_time_seconds": 600.0,
        "mean_fold_auc": 0.9445,
        "best_params": {"C": 0.5, "class_weight": "balanced"},
        "gpu": False,
    }


def test_build_report_renders_every_pair(monkeypatch):
    monkeypatch.setattr(report, "load_metrics", lambda slug: _metrics())
    monkeypatch.setattr(report, "load_tuning", lambda slug: _tuning())

    text = report.build_report()

    assert "# Hyperparameter tuning" in text
    assert "## 4. Baseline versus tuned" in text
    for label in ("Logistic regression", "CatBoost", "LightGBM", "XGBoost"):
        assert label in text
    assert "0.940000" in text  # CV column
    assert "0.941000" in text  # OOF column


def test_build_report_marks_catboost_gpu(monkeypatch):
    monkeypatch.setattr(report, "load_metrics", lambda slug: _metrics())

    def tuning(slug):
        value = _tuning()
        value["gpu"] = True
        return value

    monkeypatch.setattr(report, "load_tuning", tuning)

    text = report.build_report()
    assert "RTX 3060" in text


def test_delta_formatting_is_signed():
    assert report._delta(0.94, 0.95) == "-0.0100"
    assert report._delta(0.96, 0.95) == "+0.0100"


def test_build_report_is_reproducible(monkeypatch):
    monkeypatch.setattr(report, "load_metrics", lambda slug: _metrics())
    monkeypatch.setattr(report, "load_tuning", lambda slug: _tuning())
    assert report.build_report() == report.build_report()
