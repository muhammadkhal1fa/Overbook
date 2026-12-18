"""Save the frozen tuned ADR models as reusable model files for the CLI and the web app.

Nothing is tuned or decided here. Each final model is rebuilt exactly as its test script builds it:
  * settings: the frozen ones (FINAL_PARAMS in random_forest_tuned.py, FINAL in linear_regression_tuned.py);
  * training rows: the whole training period (arrivals before 2017-05-01, cleaned, exact duplicates dropped);
  * random_state 42, so the fit is the same every time.
The model is then saved, loaded back from disk, and its test-set predictions are compared with the predictions file
its test script wrote (random_forest_test_predictions.csv / linear_regression_test_predictions.csv). The export stops
if they differ: the deployed model is exactly the one evaluated in the report. The test set is only predicted for that
check; it is never used to choose anything.

Writes into application/models/regression/:
  random_forest.joblib, linear_regression.joblib   preprocessing + model, one pipeline each
  input_schema.json   the 14 input columns, their types and allowed values (from training rows only)
  registry.json                  the saved regression models, read by the app

Run from the repository root:  python regression/export.py
"""
import importlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

PROJECT = Path(__file__).resolve().parents[1]  # the repository root
sys.path.insert(0, str(PROJECT / "application"))  # the app's code: the saved Linear model refers to its class
from backend.tasks.regression.estimators import PerBookingRidge  # noqa: E402

ARTIFACTS = PROJECT / "application" / "models"
REG_DIR = ARTIFACTS / "regression"
REGISTRY = REG_DIR / "registry.json"
RF_FOLDER = PROJECT / "regression" / "random_forest"
LR_FOLDER = PROJECT / "regression" / "linear_regression"
SHARED_MODULES = ["preprocessing", "baselines", "preprocessing_report"]
TOLERANCE = 1e-6  # largest allowed difference (euros) between the saved model and the test script's predictions


def import_from(folder, names):
    """Import modules from one experiment folder. Both folders contain modules with the same names (preprocessing,
    baselines), so those are dropped from Python's module cache before importing from the other folder."""
    for name in SHARED_MODULES + names:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(folder))
    try:
        return [importlib.import_module(name) for name in names]
    finally:
        sys.path.remove(str(folder))


def split(pp):
    cleaned, _, _ = pp.clean_target(pp.load_data())
    train, test = pp.split_train_test(cleaned)
    fit = pp.drop_training_duplicates(train)
    X_fit, y_fit = pp.prepare_features(fit)
    X_test, y_test = pp.prepare_features(test)
    return fit, X_fit, y_fit, X_test, y_test


def scores(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    e = p - y
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)), "Bias": float(np.mean(e))}


def input_schema(pp, X_fit, fit):
    """What a booking must contain, with allowed values and defaults taken from the training rows only."""
    columns = {}
    for col in pp.FEATURES:
        s = X_fit[col]
        if col in pp.NUMERIC:
            columns[col] = {"kind": "number", "min": float(s.min()), "max": float(s.max()),
                            "default": float(s.median()), "missing": int(s.isna().sum())}
        elif col == "ArrivalDateMonth":
            columns[col] = {"kind": "category", "values": list(pp.MONTHS), "default": str(s.mode()[0])}
        else:
            counts = s.astype(str).value_counts()
            columns[col] = {"kind": "category", "values": [str(v) for v in counts.index],
                            "counts": [int(c) for c in counts], "default": str(counts.index[0])}
    columns["Agent"]["note"] = "'none' = booked without a travel agent (NULL in H2.csv)"
    return {"task": "regression", "target": "ADR", "unit": "EUR", "features": list(pp.FEATURES),
            "source": f"training period only: {len(fit):,} bookings arriving "
                      f"{fit.ArrivalDate.min():%Y-%m-%d} to {fit.ArrivalDate.max():%Y-%m-%d}",
            "columns": columns}


def save_and_verify(model_id, model, X_test, y_test, predictions_csv):
    """Save, load back from disk, and compare the reloaded model's test predictions with the test script's file."""
    path = REG_DIR / f"{model_id}.joblib"
    joblib.dump(model, path, compress=3)
    loaded = joblib.load(path)
    pred = loaded.predict(X_test)
    saved = pd.read_csv(predictions_csv)
    if len(saved) != len(y_test) or not np.allclose(saved["Actual ADR"], y_test, rtol=0, atol=1e-9):
        raise SystemExit(f"{predictions_csv.name} covers different test bookings than this export; "
                         f"re-run the test script first.")
    diff = float(np.max(np.abs(pred - saved["Tuned prediction"].to_numpy())))
    status = "identical" if diff <= TOLERANCE else "DIFFERENT"
    print(f"  saved model vs {predictions_csv.name}: largest difference €{diff:.2e} over {len(pred):,} test bookings "
          f"-> {status}", flush=True)
    if diff > TOLERANCE:
        raise SystemExit(f"The saved {model_id} does not reproduce the test script's predictions; nothing registered.")
    row = X_test.iloc[[0]]
    loaded.predict(row)
    start = time.perf_counter()
    for _ in range(20):
        loaded.predict(row)
    single_ms = (time.perf_counter() - start) / 20 * 1000
    untuned = scores(saved["Actual ADR"], saved["Untuned prediction"])
    return path, scores(y_test, pred), untuned, diff, single_ms


def entry(model_id, path, test, untuned, diff, single_ms, predictions_csv, **fields):
    return {"id": model_id, "task": "regression", "target": "ADR", "unit": "EUR",
            "file": path.relative_to(REG_DIR).as_posix(), "file_mb": round(path.stat().st_size / 1e6, 2),
            **fields, "test": test, "untuned_test": untuned,
            "verified": {"against": predictions_csv.relative_to(PROJECT).as_posix(), "max_abs_difference": diff},
            "single_prediction_ms": round(single_ms, 1), "exported_at": f"{datetime.now():%Y-%m-%d %H:%M}"}


def export_random_forest(test_rows):
    pp, rft, rftest = import_from(RF_FOLDER, ["preprocessing", "random_forest_tuned", "random_forest_test"])
    fit, X_fit, y_fit, X_test, y_test = split(pp)
    assert len(y_test) == test_rows, "the test set changed"
    print(f"Random Forest: fitting the frozen settings {rft.describe(rft.FINAL_PARAMS)}, {rft.N_TREES} trees, "
          f"on {len(fit):,} training bookings ...", flush=True)
    start = time.perf_counter()
    model = rft.forest(**rft.FINAL_PARAMS).fit(X_fit, y_fit)
    seconds = time.perf_counter() - start
    path, test, untuned, diff, ms = save_and_verify("random_forest", model, X_test, y_test, rftest.PREDICTIONS)
    grid = pd.read_csv(rft.CACHE)
    key = json.dumps(rft.FINAL_PARAMS, sort_keys=True)
    val = grid[grid.params == key].iloc[0]
    trees = model[-1].estimators_
    return pp, fit, X_fit, entry(
        "random_forest", path, test, untuned, diff, ms, rftest.PREDICTIONS,
        name="Random Forest", variant="Tuned", family="forest", visual="trees",
        summary=f"Ensemble of {rft.N_TREES} decision trees; the prediction is their average",
        params={**rft.FINAL_PARAMS, "n_estimators": rft.N_TREES, "random_state": pp.RANDOM_STATE},
        selection="Grid search (189 combinations + edge check), ranked by mean validation MAE over 3 time-based "
                  "windows (May 2016 - Apr 2017); test set not used",
        validation={"MAE": float(val.MAE), "RMSE": float(val.RMSE), "R2": float(val.R2), "windows": 3},
        training_rows=len(fit), training_time_s=round(seconds, 2),
        trees={"count": len(trees), "mean_nodes": round(float(np.mean([t.tree_.node_count for t in trees]))),
               "max_depth": int(max(t.tree_.max_depth for t in trees))})


def export_linear_regression(test_rows):
    pp, lrt, lrtest = import_from(LR_FOLDER, ["preprocessing", "linear_regression_tuned", "linear_regression_test"])
    fit, X_fit, y_fit, X_test, y_test = split(pp)
    assert len(y_test) == test_rows, "the test set changed"
    model = lrt.make_tuned(*lrt.FINAL)
    # Swap in the importable copy of PerBookingRidge (same parameters) so the saved file can be loaded anywhere.
    reg = model.named_steps["reg"]
    inner = reg.regressor if isinstance(reg, TransformedTargetRegressor) else reg
    if isinstance(inner, lrt.PerBookingRidge):
        new = PerBookingRidge(per_booking=inner.per_booking)
        model.set_params(**({"reg__regressor": new} if isinstance(reg, TransformedTargetRegressor) else {"reg": new}))
    print(f"Linear Regression: fitting the frozen setting {lrt.setting_name(*lrt.FINAL)} "
          f"on {len(fit):,} training bookings ...", flush=True)
    start = time.perf_counter()
    model.fit(X_fit, y_fit)
    seconds = time.perf_counter() - start
    path, test, untuned, diff, ms = save_and_verify("linear_regression", model, X_test, y_test, lrtest.PREDICTIONS)
    fitted = model.named_steps["reg"]
    alpha = getattr(getattr(fitted, "regressor_", fitted), "alpha_", None)
    log, pair, penalty = lrt.FINAL
    return entry(
        "linear_regression", path, test, untuned, diff, ms, lrtest.PREDICTIONS,
        name="Linear Regression", variant="Tuned", family="linear", visual="contributions",
        summary="Ridge regression on log(ADR); the prediction is a weighted sum of the booking's features",
        params={"target": "log(ADR)" if log else "ADR", "combined_feature": pair,
                "penalty": lrt.penalty_name(penalty), "alpha_used": None if alpha is None else round(float(alpha), 4)},
        selection="Grid over target transform x combined feature x penalty (+ edge check and per-booking curve), "
                  "ranked by mean validation MAE over 2 time-based windows; test set not used",
        validation={"MAE": float(lrtest.EXPECTED_VALIDATION[lrtest.TUNED]), "windows": 2},
        training_rows=len(fit), training_time_s=round(seconds, 3))


def export_baselines():
    """Test scores of the simple-rule ladder (report §15.8), fitted on the same training rows, so the Comparison page
    can show how far each model gets above a rule anyone could write. Checked against the test script's numbers."""
    pp, bl, lrtest = import_from(LR_FOLDER, ["preprocessing", "baselines", "linear_regression_test"])
    _, X_fit, y_fit, X_test, y_test = split(pp)
    rows = []
    for name, make in bl.LADDER.items():
        s = scores(y_test, make().fit(X_fit, y_fit).predict(X_test))
        expected = lrtest.EXPECTED_RULES_TEST.get(name)
        if expected is not None and abs(round(s["MAE"], 2) - expected) > 0.005:
            raise SystemExit(f"{name}: test MAE {s['MAE']:.2f} does not match the test script ({expected}).")
        rows.append({"name": name, **s})
        print(f"  baseline {name:38s} test MAE €{s['MAE']:.2f}  (test script: €{expected})")
    (REG_DIR / "baselines.json").write_text(json.dumps({"task": "regression", "test_rows": int(len(y_test)),
                                                         "rules": rows}, indent=2), encoding="utf-8")


def export_training_rows():
    """Fingerprints of the training bookings (see predictor.fingerprints), so the app can tell which uploaded bookings
    the models were trained on and which are a fair test. Only the numbers are stored, no booking data."""
    from backend.core import predictor
    (pp,) = import_from(RF_FOLDER, ["preprocessing"])
    fit = split(pp)[0]
    fp = np.unique(predictor.fingerprints("regression", fit))
    np.save(REG_DIR / "training_rows.npy", fp)
    print(f"  {len(fp):,} training-booking fingerprints saved ({len(fit):,} training bookings)")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    REG_DIR.mkdir(parents=True, exist_ok=True)
    if "--baselines-only" in sys.argv:
        return export_baselines()
    if "--training-rows-only" in sys.argv:
        return export_training_rows()
    pp, fit, X_fit, rf = export_random_forest(test_rows=15081)
    lr = export_linear_regression(test_rows=15081)
    export_baselines()
    (REG_DIR / "input_schema.json").write_text(json.dumps(input_schema(pp, X_fit, fit), indent=2), encoding="utf-8")
    export_training_rows()
    previous = {m["id"]: m for m in json.loads(REGISTRY.read_text(encoding="utf-8"))} if REGISTRY.exists() else {}
    for m in (rf, lr):  # keep which model the app opens with
        if previous.get(m["id"], {}).get("default"):
            m["default"] = True
    # keep models registered by other export scripts (regression/export_dt_xgb.py), after these two
    registry = [rf, lr] + [m for k, m in previous.items() if k not in (rf["id"], lr["id"])]
    REGISTRY.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(f"\nRegistered {len(registry)} regression models in {REGISTRY.relative_to(PROJECT)}")
    for m in (rf, lr):
        t = m["test"]
        print(f"  {m['name']:18s} {m['variant']}  test MAE €{t['MAE']:.2f}  RMSE €{t['RMSE']:.2f}  R² {t['R2']:.3f}  "
              f"| file {m['file_mb']} MB | one booking {m['single_prediction_ms']} ms")


if __name__ == "__main__":
    main()
