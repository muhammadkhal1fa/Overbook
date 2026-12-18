from __future__ import annotations

import json

import pandas as pd

from classification.src import run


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
    for name in ("pca-variance.csv", "pca-variance.png", "dimreduce_comparison.csv", "dimreduce_summary.json"):
        assert (out / name).exists(), name

    comparison = pd.read_csv(out / "dimreduce_comparison.csv")
    assert set(comparison["condition"]) == {"raw", "pca", "lda"}
    assert (comparison["n_features"] > 0).all()
    for column in ("row_weighted_roc_auc_mean", "block_uniform_roc_auc_mean", "singleton_roc_auc_mean"):
        assert column in comparison.columns

    summary = json.loads((out / "dimreduce_summary.json").read_text(encoding="utf-8"))
    assert summary["retained_n_components"] >= 1
    assert {row["condition"] for row in summary["comparison"]} == {"raw", "pca", "lda"}


def test_dimreduce_unknown_model_is_rejected(prepared, tmp_path):
    try:
        run.main(
            [
                "dimreduce",
                "--data", str(prepared / "train.csv"),
                "--out", str(tmp_path / "dimreduce"),
                "--folds", "2",
                "--models", "catboost_baseline",
            ]
        )
    except ValueError:
        return
    raise AssertionError("unknown model should raise ValueError")
