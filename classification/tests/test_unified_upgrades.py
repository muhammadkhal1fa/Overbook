from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from classification import models, run
from classification.features import PREPROCESSINGS, build_preprocessor
from classification.schema import PREBOOKING_COLUMNS, TARGET


def test_registry_and_preprocessors():
    assert set(models.VARIANT_NAMES) == {
        "logreg_baseline",
        "logreg_tuned",
        "rf_baseline",
        "rf_tuned",
        "lgbm_baseline",
        "lgbm_tuned",
        "xgboost_baseline",
        "xgboost_tuned",
    }
    assert PREPROCESSINGS == ("native_cat", "scaled_ohe")
    assert models.FAMILIES == ("linear", "bagging", "boosting")


def test_scaled_ohe_pipeline(prepared):
    train = pd.read_csv(prepared / "train.csv")
    X = train[PREBOOKING_COLUMNS]
    y = train[TARGET].to_numpy(dtype=int)

    pre = build_preprocessor("scaled_ohe")
    Xt = pre.fit_transform(X)
    assert Xt.shape[0] == len(X)

    pipe = models.build_pipeline("rf_baseline", seed=42)
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)[:, 1]
    assert len(proba) == len(y)
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_unknown_variant_is_rejected():
    try:
        models.build_pipeline("catboost_baseline")
    except ValueError:
        return
    raise AssertionError("unknown variant should raise ValueError")


def test_exact_find_f1_threshold():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.65, 0.8, 0.9])
    thr, f1 = run.find_f1_threshold(y, p)
    assert 0.3 < thr <= 0.65
    assert f1 == 1.0


def test_matrix_and_sweep_cli_roundtrip(prepared, tmp_path):
    results_dir = tmp_path / "results"
    code = run.main(
        [
            "matrix",
            "--data", str(prepared / "train.csv"),
            "--out", str(results_dir),
            "--variant", "logreg_baseline",
            "--variant", "rf_baseline",
            "--folds", "2",
            "--seed", "42",
        ]
    )
    assert code == 0
    trials = (results_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(trials) == 4
    assert len(list((results_dir / "predictions").glob("*.npz"))) == 4
    manifest = json.loads((results_dir / "matrix_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["succeeded_this_run"] == 4

    sweep_dir = tmp_path / "sweep"
    code = run.main(
        [
            "sweep",
            "--results", str(results_dir),
            "--out", str(sweep_dir),
            "--variant", "logreg_baseline",
            "--champion", "logreg_baseline",
            "--seed", "42",
        ]
    )
    assert code == 0
    calibration = json.loads((sweep_dir / "calibration.json").read_text(encoding="utf-8"))
    assert "logreg_baseline" in calibration
    threshold = json.loads((sweep_dir / "threshold_sweep.json").read_text(encoding="utf-8"))
    assert threshold["variant"] == "logreg_baseline"
    assert 0.0 <= threshold["best_f1_threshold"] <= 1.0
    assert (sweep_dir / "threshold_sweep.md").exists()
