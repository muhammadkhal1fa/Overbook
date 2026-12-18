from __future__ import annotations

import json

import pandas as pd
import pytest

from classification.src import serve


def test_train_save_load_predict_roundtrip(prepared, tmp_path):
    artifacts = tmp_path / "artifacts"
    result = serve.train_classification(
        prepared / "train.csv", seed=42, variant="logreg_baseline", out_dir=artifacts
    )
    assert result["algorithm"] == "LogisticRegression"
    artifact_path = artifacts / "logreg_baseline.joblib"
    assert artifact_path.exists()

    manifest = json.loads((artifacts / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["models"]["logreg_baseline"]
    assert entry["algorithm"] == "LogisticRegression"
    assert entry["threshold"] == result["threshold"]

    train = pd.read_csv(prepared / "train.csv")
    booking = {column: train.iloc[0][column] for column in serve.PREBOOKING_COLUMNS}
    for column in booking:
        if pd.isna(booking[column]):
            booking[column] = None
    booking["IsCompany"] = False

    artifact = serve.load_artifact(artifact_path)
    predictions = serve.predict_cancel(artifact, booking)
    assert len(predictions) == 1
    row = predictions[0]
    assert 0.0 <= row["cancel_probability"] <= 1.0
    assert row["is_canceled_pred"] in (0, 1)
    assert row["model_name"] == "logreg_baseline"
    assert row["threshold"] == result["threshold"]
    assert "views" in result["cv_metrics"]
    assert "block_bootstrap_ci" in result["cv_metrics"]


def test_predict_rejects_banned_columns(prepared, tmp_path):
    artifacts = tmp_path / "artifacts"
    serve.train_classification(prepared / "train.csv", variant="logreg_baseline", out_dir=artifacts)
    train = pd.read_csv(prepared / "train.csv")
    booking = {column: train.iloc[0][column] for column in serve.PREBOOKING_COLUMNS}
    booking["ReservationStatus"] = "Canceled"
    with pytest.raises(AssertionError):
        serve.predict_cancel(artifacts / "logreg_baseline.joblib", booking)


def test_predict_requires_all_prebooking_fields(prepared, tmp_path):
    artifacts = tmp_path / "artifacts"
    serve.train_classification(prepared / "train.csv", variant="logreg_baseline", out_dir=artifacts)
    with pytest.raises(ValueError):
        serve.predict_cancel(artifacts / "logreg_baseline.joblib", {"LeadTime": 10})


def test_train_respects_explicit_threshold_override(prepared, tmp_path):
    artifacts = tmp_path / "artifacts_thr"
    result = serve.train_classification(
        prepared / "train.csv", seed=42, variant="logreg_baseline", out_dir=artifacts, threshold=0.45
    )
    assert result["threshold"] == 0.45
    manifest = json.loads((artifacts / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["models"]["logreg_baseline"]["threshold"] == 0.45
