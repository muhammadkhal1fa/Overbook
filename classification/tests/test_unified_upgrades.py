from __future__ import annotations

import json
import numpy as np
import pandas as pd

from classification import gui, models, run, serve
from classification.features import build_preprocessor
from classification.schema import PREBOOKING_COLUMNS, TARGET, coarse_group_key, fine_group_key


def test_catboost_and_xgboost_variants_registered():
    names = set(models.VARIANT_NAMES)
    for expected in ("catboost_baseline", "catboost_tuned", "xgboost_baseline", "xgboost_tuned"):
        assert expected in names
    assert "dense_control" in models.REPRESENTATIONS


def test_catboost_cat_and_dense_control_pipeline(prepared):
    train = pd.read_csv(prepared / "train.csv")
    X = train[PREBOOKING_COLUMNS]
    y = train[TARGET].to_numpy(dtype=int)

    pre = build_preprocessor("catboost_cat")
    Xt = pre.fit_transform(X, y)
    assert isinstance(Xt, pd.DataFrame)
    assert Xt.shape[0] == len(X)
    assert all(not isinstance(dt, pd.CategoricalDtype) for dt in Xt.dtypes)

    pipe = models.build_pipeline("rf_baseline", seed=42, representation="dense_control")
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)[:, 1]
    assert len(proba) == len(y)
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_paired_coarse_block_bootstrap_detects_better_model():
    rng = np.random.default_rng(42)
    n = 400
    y = rng.integers(0, 2, size=n)
    fine = np.arange(n, dtype=np.uint64)
    coarse = (np.arange(n) // 2).astype(np.uint64)
    p_good = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.12, size=n), 0.01, 0.99)
    p_weak = np.clip(0.4 + 0.2 * y + rng.normal(0, 0.2, size=n), 0.01, 0.99)

    res = run.paired_block_bootstrap(y, p_good, p_weak, fine, coarse, n_boot=400, seed=42)
    row = res["row_weighted_roc_auc"]
    blk = res["block_uniform_roc_auc"]
    assert row["observed"] > 0.1
    assert row["ci_low"] > 0.0
    assert row["p_direction"] < 0.01
    assert blk["ci_low"] > 0.0


def test_exact_find_f1_threshold():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.65, 0.8, 0.9])
    thr, f1 = run.find_f1_threshold(y, p)
    assert 0.3 < thr <= 0.65
    assert f1 == 1.0


def test_matrix_bootstrap_and_ensemble_cli_roundtrip(prepared, tmp_path):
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

    boot_out = tmp_path / "boot.json"
    code = run.main(
        [
            "bootstrap",
            "--results", str(results_dir),
            "--left", "rf_baseline",
            "--right", "logreg_baseline",
            "--seed", "42",
            "--n-boot", "200",
            "--out", str(boot_out),
        ]
    )
    assert code == 0
    boot = json.loads(boot_out.read_text(encoding="utf-8"))
    assert "row_weighted_roc_auc" in boot
    assert "block_uniform_roc_auc" in boot

    ens_dir = tmp_path / "ensemble"
    code = run.main(
        [
            "ensemble",
            "--results", str(results_dir),
            "--out", str(ens_dir),
            "--seed", "42",
            "--n-boot", "200",
        ]
    )
    assert code == 0
    assert (ens_dir / "candidate_comparison.csv").exists()
    summary = json.loads((ens_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    assert summary["candidates_evaluated"] == 2  # mean_prob + mean_logit for 2 models
    assert "paired_bootstrap_vs_best_single" in summary


def test_gui_payload_predicts_without_training_csv(prepared, tmp_path):
    artifacts = tmp_path / "artifacts"
    serve.train_classification(prepared / "train.csv", seed=42, variant="logreg_baseline", out_dir=artifacts)
    art = serve.load_artifact(artifacts / "logreg_baseline.joblib")

    raw_form = {**gui.DEFAULT_NUMERIC_VALUES, **{k: v[0] for k, v in gui.DEFAULT_CATEGORICAL_CHOICES.items()}}
    payload = gui.build_booking_payload(raw_form)
    assert set(payload) == set(PREBOOKING_COLUMNS)
    preds = serve.predict_cancel(art, payload)
    assert len(preds) == 1
    assert 0.0 <= preds[0]["cancel_probability"] <= 1.0
