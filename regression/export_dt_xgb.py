"""Re-save the winning Decision Tree and XGBoost ADR models under the app's scikit-learn version (1.8.0) and
register them in the app, labelled as scored on a random split.

Why re-save: the winning files in "regression/decision trees & xgboosting/artifacts/winning artifacts/" were saved
with scikit-learn 1.10.0. Tree files only open in the version that saved them, and the app must stay on 1.8.0 because
the Random Forest saved under 1.8.0 is the one evaluated in the report (under 1.10 it cannot be opened, and a refit
differs by up to EUR 11.50 per booking). So each winning model is rebuilt here exactly as its notebook built it:
  * the notebook's own preprocessing and split (prepare_adr_dataset: cleaned, deduplicated, random 80/20, seed 42);
  * the winning settings, copied from the saved 1.10 files (read under 1.10 on 2026-12-18; listed below);
  * the same FrequencyEncoder, imported from the app (application/backend/tasks/regression/estimators.py), so the
    saved file can be opened by the app.

Why labelled: these models were tested on a random 20% of all bookings and trained on the other 80%, which includes
arrivals of May-Aug 2017, the period of the report's time-based test set. Their scores are therefore not comparable
with the Random Forest and Linear Regression and are shown apart, never ranked against them.

Checks (the script stops if one fails, and then leaves the registry as it was):
  1. the reloaded file predicts the same as the fitted model;
  2. the app's own path (H2.csv read as the app reads an upload -> predictor.prepare -> predict) gives the same
     predictions as the notebook pipeline, on their test rows and their training rows;
  3. optionally, against a file of the original 1.10 models' predictions on their test rows (difference printed).

Writes into application/models/regression/:
  decision_tree.joblib, xgboost.joblib     the re-saved pipelines
  input_schema_dt_xgb.json                 their 18 input columns, allowed values and defaults (their training rows)
  training_rows_dt_xgb.npy                 fingerprints of their 42,741 training bookings (no booking data)
  registry.json                            their two entries added or replaced; the other entries are kept

Run from the repository root:  python "regression/export_dt_xgb.py" [original_predictions.csv]
"""
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

PROJECT = Path(__file__).resolve().parents[1]
DT_XGB = PROJECT / "regression" / "decision trees & xgboosting"
REG_DIR = PROJECT / "application" / "models" / "regression"
REGISTRY = REG_DIR / "registry.json"
H2 = PROJECT / "data" / "H2.csv"
sys.path.insert(0, str(PROJECT / "application"))
sys.path.insert(0, str(DT_XGB))
from backend.core import predictor  # noqa: E402
from backend.server import read_csv  # noqa: E402  (how the app reads an uploaded file)
from backend.tasks.regression.estimators import FrequencyEncoder  # noqa: E402
from preprocessing import adr_preprocessing as ap  # noqa: E402

SCHEMA_FILE, ROWS_FILE = "input_schema_dt_xgb.json", "training_rows_dt_xgb.npy"
MONTHS = sorted(ap.MONTH_MAP, key=ap.MONTH_MAP.get)
# raw input columns (what a booking file must contain); the model's own columns are ap.FEATURE_COLS
INPUTS = ["LeadTime", "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
          "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "IsRepeatedGuest",
          "Meal", "MarketSegment", "DistributionChannel", "ReservedRoomType", "DepositType", "CustomerType",
          "Country", "Agent"]
NUMBERS = [c for c in INPUTS if c in ap.NUMERIC_FEATURES]

# Winning settings, copied from dt_best.joblib and xgb_best_pipeline.joblib (scikit-learn 1.10.0, xgboost 3.4.1)
DT_PARAMS = {"criterion": "squared_error", "splitter": "best", "max_depth": None, "min_samples_split": 25,
             "min_samples_leaf": 5, "min_weight_fraction_leaf": 0.0, "max_features": None, "max_leaf_nodes": None,
             "min_impurity_decrease": 0.0, "ccp_alpha": 0.0056558691932750566, "random_state": 42}
XGB_PARAMS = {"objective": "reg:squarederror", "n_estimators": 1000, "learning_rate": 0.05, "max_depth": 10,
              "min_child_weight": 5, "gamma": 0.1, "subsample": 1.0, "colsample_bytree": 0.75, "reg_lambda": 5.0,
              "reg_alpha": 0.1, "tree_method": "hist", "enable_categorical": True, "importance_type": "gain",
              "missing": np.nan, "n_jobs": 4, "random_state": 42}

LABEL = "Random 80/20 split · not comparable"
NOTE = ("Tested on a random 20% of all bookings; the other 80%, used for training, includes arrivals of May–Aug 2017. "
        "Not comparable with the time-based test (May–Aug 2017) of the Random Forest and Linear Regression.")
# validation and untuned scores: copied from the notebooks' printed results (original runs, their random split)
MODELS = {
    "dt": {
        "id": "decision_tree", "name": "Decision Tree", "family": "tree", "make": lambda: DecisionTreeRegressor(**DT_PARAMS),
        "summary": "One pruned decision tree; the prediction is the average price in the booking's leaf",
        "params": {"max_depth": None, "min_samples_split": 25, "min_samples_leaf": 5, "ccp_alpha": 0.005656,
                   "random_state": 42},
        "selection": "Grid search (135 settings x 10-fold CV) over depth, split and leaf sizes, then cost-complexity "
                     "pruning (ccp_alpha); on a random 80% of the bookings (notebook decision_tree_adr_regression.ipynb)",
        "validation": {"MAE": 11.4458, "RMSE": 20.0177, "R2": 0.7751, "folds": 10},
        "untuned_test": {"MAE": 10.8317, "RMSE": 22.1487, "R2": 0.7265},
    },
    "xgb": {
        "id": "xgboost", "name": "XGBoost", "family": "boosting", "make": lambda: XGBRegressor(**XGB_PARAMS),
        "summary": "1,000 small trees built one after another, each correcting the errors of those before it",
        "params": {"n_estimators": 1000, "learning_rate": 0.05, "max_depth": 10, "min_child_weight": 5, "gamma": 0.1,
                   "subsample": 1.0, "colsample_bytree": 0.75, "reg_lambda": 5.0, "reg_alpha": 0.1, "random_state": 42},
        "selection": "Random search (50 settings x 10-fold CV) on a random 80% of the bookings "
                     "(notebook xgboost_adr_regression.ipynb)",
        "validation": {"MAE": 8.3857, "RMSE": 15.0378, "R2": 0.8730, "folds": 10},
        "untuned_test": {"MAE": 9.8230, "RMSE": 15.9050, "R2": 0.8590},
    },
}


def pipeline(model):
    """The notebooks' pipeline (their build_preprocessor), with the app's importable copy of FrequencyEncoder."""
    pre = ap.build_preprocessor()
    pre.set_params(high_card_cat__freq=FrequencyEncoder(unknown_value=0.0))
    return Pipeline([("preprocessor", pre), ("model", model)])


def scores(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)), "Bias": float(np.mean(e))}


def show(s):
    return f"MAE EUR {s['MAE']:.4f} | RMSE EUR {s['RMSE']:.4f} | R2 {s['R2']:.4f}"


def raw_positions(X_tr, X_te, y_tr, y_te):
    """Row positions in H2.csv of their training and test bookings (their cleaning drops rows and renumbers)."""
    raw = pd.read_csv(H2)
    for col in raw.select_dtypes(include=["object", "string"]).columns:
        raw[col] = raw[col].str.strip().astype(object)
    kept = raw[raw[ap.TARGET_COL] < ap.ADR_UPPER_BOUND].drop_duplicates().index.to_numpy()
    tr, te = kept[X_tr.index.to_numpy()], kept[X_te.index.to_numpy()]
    for pos, X, y in ((tr, X_tr, y_tr), (te, X_te, y_te)):
        if not (np.allclose(raw.loc[pos, "ADR"].to_numpy(float), y.to_numpy(float))
                and np.array_equal(raw.loc[pos, "LeadTime"].to_numpy(), X.LeadTime.to_numpy())):
            raise SystemExit("Could not find their bookings in H2.csv; nothing registered.")
    return tr, te


def input_schema(X_tr):
    cols = {}
    raw = X_tr.assign(ArrivalDateMonth=X_tr.ArrivalDateMonth_Num.map(lambda i: MONTHS[i - 1]))
    for c in INPUTS:
        s = raw[c]
        if c in NUMBERS:
            cols[c] = {"kind": "number", "min": float(s.min()), "max": float(s.max()), "default": float(s.median())}
        elif c == "ArrivalDateMonth":
            cols[c] = {"kind": "category", "values": MONTHS, "default": str(s.mode()[0])}
        else:
            counts = s.dropna().astype(str).replace({"NULL": "none"} if c == "Agent" else {}).value_counts()
            cols[c] = {"kind": "category", "values": [str(v) for v in counts.index], "counts": [int(n) for n in counts],
                       "default": str(counts.index[0])}
    cols["Agent"]["note"] = "'none' = booked without a travel agent (NULL in H2.csv)"
    return {"task": "regression", "target": "ADR", "unit": "EUR", "format": "dt_xgb", "features": INPUTS,
            "model_columns": list(ap.FEATURE_COLS),
            "source": f"their training rows only: {len(X_tr):,} bookings (random 80% of the cleaned, deduplicated data)",
            "columns": cols}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.simplefilter("ignore", UserWarning)
    reference = pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else None
    X_train, X_test, y_train, y_test = ap.prepare_adr_dataset(H2)
    print(f"scikit-learn {sklearn.__version__}; their split: {len(X_train):,} train / {len(X_test):,} test bookings")
    if reference is not None and not np.allclose(reference["y_test"], y_test.to_numpy(), atol=1e-9):
        raise SystemExit("The reference file covers different test bookings; the split is not the same.")
    tr_pos, te_pos = raw_positions(X_train, X_test, y_train, y_test)
    app_df = read_csv(H2.read_bytes())  # H2.csv exactly as the app reads an upload
    print(f"found their {len(tr_pos):,} training and {len(te_pos):,} test bookings in H2.csv")

    (REG_DIR / SCHEMA_FILE).write_text(json.dumps(input_schema(X_train), indent=2), encoding="utf-8")
    before = REGISTRY.read_text(encoding="utf-8")
    registry = json.loads(before)
    entries, fitted = {}, {}
    try:
        for key, spec in MODELS.items():
            print(f"\n{spec['name']}: fitting the winning settings on {len(X_train):,} bookings ...", flush=True)
            start = time.perf_counter()
            model = pipeline(spec["make"]()).fit(X_train, y_train)
            seconds = time.perf_counter() - start
            path = REG_DIR / f"{spec['id']}.joblib"
            joblib.dump(model, path, compress=3)
            loaded = joblib.load(path)
            pred = loaded.predict(X_test)
            same = float(np.max(np.abs(pred - model.predict(X_test))))
            print(f"  fitted in {seconds:.1f} s; saved {path.name} ({path.stat().st_size / 1e6:.2f} MB); "
                  f"reloaded file predicts the same: largest difference EUR {same:.1e}")
            if same > 1e-9:
                raise SystemExit("The reloaded file predicts differently.")
            test = scores(y_test, pred)
            print(f"  re-saved model on their test split: {show(test)}")
            verified = {"against": "original winning file (scikit-learn 1.10), their test split"}
            if reference is not None:
                diff = np.abs(pred - reference[key].to_numpy())
                print(f"  original (scikit-learn 1.10) model:  {show(scores(y_test, reference[key]))}")
                print(f"  re-saved vs original: largest difference EUR {diff.max():.4f}, "
                      f"same (< EUR 0.01) for {np.mean(diff < 0.01):.1%} of bookings")
                verified.update(max_abs_difference=float(diff.max()), same_share=float(np.mean(diff < 0.01)))
            else:
                verified = next((m for m in registry if m["id"] == spec["id"]), {}).get("verified", verified)
            fitted[spec["id"]] = loaded
            entries[spec["id"]] = {
                "id": spec["id"], "task": "regression", "target": "ADR", "unit": "EUR",
                "file": path.name, "file_mb": round(path.stat().st_size / 1e6, 2),
                "name": spec["name"], "variant": "Tuned", "family": spec["family"], "visual": "none",
                "summary": spec["summary"], "inputs": SCHEMA_FILE, "training_rows_file": ROWS_FILE,
                "evaluation": {"split": "random", "label": LABEL, "note": NOTE, "test_rows": int(len(y_test))},
                "params": spec["params"], "selection": spec["selection"],
                "validation": spec["validation"], "test": test, "untuned_test": spec["untuned_test"],
                "verified": verified, "training_rows": int(len(X_train)), "training_time_s": round(seconds, 2),
                "single_prediction_ms": None, "exported_at": f"{datetime.now():%Y-%m-%d %H:%M}",
            }

        # register, then check the app's own path against the notebook pipeline
        registry = [m for m in registry if m["id"] not in entries] + list(entries.values())
        REGISTRY.write_text(json.dumps(registry, indent=2), encoding="utf-8")
        fp = np.unique(predictor.fingerprints("regression", app_df.loc[tr_pos], model_id="decision_tree"))
        np.save(REG_DIR / ROWS_FILE, fp)
        print(f"\n{len(fp):,} training-booking fingerprints saved ({len(tr_pos):,} training bookings)")
        for mid, e in entries.items():
            for name, pos, X in (("test", te_pos, X_test), ("training", tr_pos, X_train)):
                app_pred, _ = predictor.predict("regression", mid, app_df.loc[pos])
                d = float(np.max(np.abs(app_pred - fitted[mid].predict(X))))
                print(f"  {e['name']}: app path vs notebook pipeline on their {name} rows: largest difference EUR {d:.1e}")
                if d > 1e-6:
                    raise SystemExit("The app prepares these bookings differently from the notebook.")
            row = app_df.loc[te_pos[:1]]
            predictor.predict("regression", mid, row)
            start = time.perf_counter()
            for _ in range(20):
                predictor.predict("regression", mid, row)
            e["single_prediction_ms"] = round((time.perf_counter() - start) / 20 * 1000, 1)
        seen = predictor.seen_in_training("regression", app_df, model_id="xgboost")
        print(f"  whole H2.csv: {seen.mean():.1%} of bookings marked as seen in their training")
    except BaseException:
        REGISTRY.write_text(before, encoding="utf-8")  # leave the app's registry as it was
        raise
    REGISTRY.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(f"\nRegistered in {REGISTRY.relative_to(PROJECT)}: " + ", ".join(m["id"] for m in registry))


if __name__ == "__main__":
    main()
