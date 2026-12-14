from __future__ import annotations

import json

import pandas as pd

from classification import run


def test_base_feature_aggregation():
    assert run.base_feature_name("missingindicator_LeadTime") == "LeadTime"
    assert run.base_feature_name("Country_freq") == "Country"
    assert run.base_feature_name("Meal_BB") == "Meal"
    assert run.base_feature_name("DepositType_Non Refund") == "DepositType"
    assert run.base_feature_name("Agent_MarketSegment") == "Agent_MarketSegment"
    assert run.base_feature_name("Country_te") == "Country"
    assert run.base_feature_name("Agent_MarketSegment_9_Online TA") == "Agent_MarketSegment"
    assert run.base_feature_name("TotalNights") == "TotalNights"


def test_dimreduce_runs_and_writes_outputs(prepared, tmp_path):
    out = tmp_path / "dimreduce"
    code = run.main(
        [
            "dimreduce",
            "--data", str(prepared / "train.csv"),
            "--out", str(out),
            "--folds", "2",
            "--models", "logreg_baseline",
        ]
    )
    assert code == 0
    for name in ("pca-variance.csv", "pca-variance.png", "dimreduce_comparison.csv", "lda_coefficients.csv", "dimreduce_summary.json", "pca_pipeline.joblib", "lda_pipeline.joblib"):
        assert (out / name).exists(), name

    comparison = pd.read_csv(out / "dimreduce_comparison.csv")
    assert set(comparison["representation"]) == {"raw", "pca", "lda"}
    assert (comparison["n_features"] > 0).all()
    for column in ("row_weighted_roc_auc_mean", "block_uniform_roc_auc_mean", "singleton_roc_auc_mean"):
        assert column in comparison.columns

    summary = json.loads((out / "dimreduce_summary.json").read_text(encoding="utf-8"))
    assert summary["retained_n_components"] >= 1
    assert summary["lda_top_features"]


def test_lda_coefficients_are_base_features(prepared, tmp_path):
    out = tmp_path / "dimreduce"
    run.main(["dimreduce", "--data", str(prepared / "train.csv"), "--out", str(out), "--folds", "2", "--models", "logreg_baseline"])
    lda = pd.read_csv(out / "lda_coefficients.csv")
    names = set(lda["base_feature"])
    assert names
    assert all("=" not in name for name in names)
    assert all("__" not in name for name in names)
    assert "Meal" in names


def test_feature_ablation_runs(prepared, tmp_path):
    out = tmp_path / "ablation"
    code = run.main(
        [
            "feature-ablation",
            "--data", str(prepared / "train.csv"),
            "--out", str(out),
            "--folds", "2",
            "--models", "logreg_baseline",
        ]
    )
    assert code == 0
    df = pd.read_csv(out / "feature_ablation.csv")
    assert set(df["feature_set"]) == {"raw", "engineered"}
    assert (df["status"] == "ok").all()
