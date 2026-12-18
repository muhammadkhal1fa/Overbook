"""Load saved models from models/ and predict for new bookings (used by the CLI and the web app).

Nothing here trains or refits: every prediction goes through a saved pipeline (preprocessing + model), so new
bookings are encoded exactly as the training bookings were. Models are listed in models/<task>/registry.json; a model a
teammate exports and registers there becomes available without changing this file.

A model may use its own inputs: its registry entry can name its own input list ("inputs", an input_schema*.json file)
and its own training-booking list ("training_rows_file"). Without them the task's input_schema.json and
training_rows.npy are used. An input list with "format": "dt_xgb" is converted the way the Decision Tree and XGBoost
notebooks prepared their data (regression/decision trees & xgboosting/preprocessing/adr_preprocessing.py).
"""
import json
import math
import sys
import threading
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]  # the repository root
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))  # saved pipelines refer to classification.features.* classes
ARTIFACTS = PROJECT / "application" / "models"  # one folder per task, each with its own registry.json
TASKS = ("regression", "classification", "clustering")
PARALLEL_FROM_ROWS = 1000  # below this, single-threaded prediction is faster (73 ms vs 128 ms for one booking)
_jobs_lock = threading.Lock()


class InputError(ValueError):
    """The uploaded or typed booking data cannot be used; the message says why, in plain words."""


class NotExportedError(FileNotFoundError):
    """No saved model yet."""


def models(task):
    """The task's saved models, from models/<task>/registry.json. Read on every call (it is small), so a newly
    exported model appears without restarting the app."""
    path = ARTIFACTS / task / "registry.json"
    if not path.exists():
        raise NotExportedError(f"No saved {task} models yet.")
    return json.loads(path.read_text(encoding="utf-8"))


def default_model(task):
    """The model a task page opens with: the one marked "default": true, else the first."""
    ms = models(task)
    return next((m for m in ms if m.get("default")), ms[0] if ms else None)


def model_info(task, model_id):
    for info in models(task):
        if info["id"] == model_id:
            return info
    known = ", ".join(m["id"] for m in models(task)) or "none"
    raise InputError(f"No saved {task} model called '{model_id}'. Saved models: {known}.")


@lru_cache(maxsize=None)
def load_model(task, model_id):
    """Loaded once per process and then kept in memory (the Random Forest file takes about 2.5 s to load)."""
    info = model_info(task, model_id)
    path = ARTIFACTS / task / info["file"]
    if not path.exists():
        raise NotExportedError(f"{path.name} is missing. Run:  python main.py export --task {task}")
    loaded = joblib.load(path)
    if isinstance(loaded, dict) and "pipeline" in loaded:  # classification artifacts carry metadata beside the pipeline
        return loaded["pipeline"]
    return loaded


def _schema_file(task, model_id):
    """A model may name its own input list ("inputs" in the registry); otherwise the task's input_schema.json."""
    return model_info(task, model_id).get("inputs", "input_schema.json") if model_id else "input_schema.json"


def schema(task, model_id=None):
    return _read_schema(task, _schema_file(task, model_id))


@lru_cache(maxsize=None)
def _read_schema(task, name):
    path = ARTIFACTS / task / name
    if not path.exists():
        raise NotExportedError(f"No input schema {name} for {task}. Run:  python main.py export --task {task}")
    return json.loads(path.read_text(encoding="utf-8"))


_BLANK_MARKERS = frozenset({"", "null", "nan", "none"})
_COMPANY_BLANK_MARKERS = _BLANK_MARKERS | {"n/a", "na", "?", "-"}


def _is_blank(v, markers=_BLANK_MARKERS):
    return v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip().lower() in markers


def _agent(v, blank="none"):
    """Same rule as preprocessing.prepare_features: NULL means 'no travel agent', IDs become text ('9', not 9.0).
    The Decision Tree / XGBoost notebooks kept H2.csv's own word for it, so they pass blank="NULL"."""
    if _is_blank(v):
        return blank
    try:
        return str(int(float(v)))
    except (TypeError, ValueError):
        return str(v).strip()


def _month_lookup(months):
    lookup = {}
    for i, m in enumerate(months, 1):
        for key in (m, m[:3], str(i)):
            lookup[key.lower()] = m
    return lookup


def prepare(task, data, model_id=None):
    """Check and convert raw booking rows (an H2.csv-style table or a typed booking) into the model's input columns.

    Accepts the raw H2.csv format as it is: space-padded text, NULL agents, extra columns (ignored, including the
    target and leakage columns such as ReservationStatus, which the models never see)."""
    sch = schema(task, model_id)
    features, cols = sch["features"], sch["columns"]
    df = data.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if "IsCompany" not in df.columns and "Company" in df.columns:
        df["IsCompany"] = df["Company"].map(lambda v: 0 if _is_blank(v, _COMPANY_BLANK_MARKERS) else 1)
    missing = [c for c in features if c not in df.columns]
    if missing:
        who = f"The {model_info(task, model_id)['name']} model needs" if model_id and "inputs" in model_info(task, model_id) \
            else f"The {task} models need"
        raise InputError(f"Missing column{'s' if len(missing) > 1 else ''}: {', '.join(missing)}. "
                         f"{who} these {len(features)} columns: {', '.join(features)}.")
    if df.empty:
        raise InputError("The file has no rows.")
    X = df[features].copy()
    problems = []
    months = _month_lookup(cols["ArrivalDateMonth"]["values"])
    notebook = sch.get("format") == "dt_xgb"
    for c in features:
        raw = X[c]
        if c == "Agent":
            # H2.csv pads a missing agent ("       NULL"), so the notebooks read it as the text "NULL"; a missing
            # country is written unpadded and was read as empty (the generic rule below), like here.
            # regression's cleaning wrote 'none' for a NULL agent; the classification pipeline trained on 'Missing'.
            blank = "NULL" if notebook else ("Missing" if task == "classification" else "none")
            X[c] = raw.map(lambda v: _agent(v, blank))
        elif c == "ArrivalDateMonth":
            mapped = raw.map(lambda v: months.get(str(v).strip().lower()))
            bad = mapped.isna()
            if bad.any():
                problems.append(f"ArrivalDateMonth has {int(bad.sum()):,} row(s) that are not a month "
                                f"(first: {str(raw[bad].iloc[0])!r})")
            X[c] = mapped
        elif cols[c]["kind"] == "number":
            num = pd.to_numeric(raw.map(lambda v: None if _is_blank(v) else str(v).strip()), errors="coerce")
            bad = num.isna() & ~raw.map(_is_blank)
            if bad.any():
                problems.append(f"{c} has {int(bad.sum()):,} row(s) that are not numbers (first: {str(raw[bad].iloc[0])!r})")
            if (num < 0).any():
                problems.append(f"{c} has {int((num < 0).sum()):,} negative value(s)")
            X[c] = num.astype(float)
        else:
            X[c] = raw.map(lambda v: np.nan if _is_blank(v) else str(v).strip())
    if problems:
        raise InputError("Some values cannot be used: " + "; ".join(problems) + ".")
    if notebook:  # the notebooks' engineer_features: month as a number, total nights; their column order
        X["ArrivalDateMonth_Num"] = X.pop("ArrivalDateMonth").map(lambda m: months_index(m)).astype("int64")
        X["TotalNights"] = X["StaysInWeekendNights"] + X["StaysInWeekNights"]
        X = X[sch["model_columns"]]
    return X


def months_index(month):
    return ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
            "November", "December"].index(month) + 1


def fingerprints(task, df, X=None, model_id=None):
    """One number per booking, made from its model inputs, arrival day and price: two bookings with the same number
    are the same booking as far as the model can tell. Used to find which uploaded bookings the model learned from."""
    X = prepare(task, df, model_id) if X is None else X
    key = X.reset_index(drop=True).copy()
    for c in ("ArrivalDateDayOfMonth", "ADR"):
        key[c] = pd.to_numeric(df[c], errors="coerce").round(2).to_numpy() if c in df.columns else np.nan
    return pd.util.hash_pandas_object(key, index=False).to_numpy()


@lru_cache(maxsize=None)
def _training_rows(task, name):
    path = ARTIFACTS / task / name
    return np.load(path) if path.exists() else None


def seen_in_training(task, df, X=None, model_id=None):
    """True for each uploaded booking that is one of the model's training bookings (None if not recorded)."""
    name = model_info(task, model_id).get("training_rows_file", "training_rows.npy") if model_id else "training_rows.npy"
    known = _training_rows(task, name)
    return None if known is None else np.isin(fingerprints(task, df, X, model_id), known)


def unknown_values(task, X, model_id=None):
    """Category values never seen in training (the model treats them as 'none of the known values')."""
    cols = schema(task, model_id)["columns"]
    out = {}
    for c, spec in cols.items():
        if spec["kind"] == "category" and c not in ("ArrivalDateMonth", "Agent") and c in X.columns:
            new = sorted(set(X[c].dropna().astype(str)) - set(spec["values"]))
            if new:
                out[c] = new
    return out


def _predict(model, X):
    final = model[-1] if hasattr(model, "steps") else model
    if not hasattr(final, "n_jobs"):
        return model.predict(X)
    with _jobs_lock:  # the number of threads never changes the result, only the speed
        final.n_jobs = 1 if len(X) < PARALLEL_FROM_ROWS else -1
        return model.predict(X)


def predict(task, model_id, data):
    """Predictions for a table of bookings, plus the converted inputs (for display).

    Regression models return the price; classification models return the probability
    that the booking is canceled (the positive class, always the second column).
    """
    X = prepare(task, data, model_id)
    return predict_prepared(task, model_id, X), X


def predict_prepared(task, model_id, X):
    """The same, when the inputs have already been converted with ``prepare``."""
    model = load_model(task, model_id)
    if task == "classification":
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    return np.asarray(_predict(model, X), dtype=float)


def threshold(task, model_id):
    """The probability above which a classification model says 'canceled'."""
    try:
        info = model_info(task, model_id)
    except InputError:
        return 0.5
    return float(info.get("threshold") or 0.5)


def booking_defaults(task, model_id=None):
    """A typical booking (median numbers, most common categories), used to fill fields the user leaves out."""
    return {c: spec["default"] for c, spec in schema(task, model_id)["columns"].items()}


def predict_one(task, model_id, booking):
    """One booking given as a dict; fields that are left out take the typical value. Returns (prediction, filled)."""
    defaults = booking_defaults(task, model_id)
    filled = [c for c in defaults if c not in booking]
    row = {**defaults, **booking}
    pred, _ = predict(task, model_id, pd.DataFrame([row]))
    return float(pred[0]), filled


def scores(y, p):
    """MAE, RMSE, R² and bias (mean of predicted - actual), when the uploaded file contains the real ADR."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    keep = np.isfinite(y)
    y, p = y[keep], p[keep]
    e = p - y
    ss = np.sum((y - y.mean()) ** 2)
    return {"rows": int(len(y)), "MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "R2": float(1 - np.sum(e ** 2) / ss) if ss > 0 else float("nan"), "Bias": float(np.mean(e))}


def _auc(score, label):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(label, score)) if len(np.unique(label)) == 2 else None


def classification_scores(y, p, threshold_value=0.5):
    """Cancellation scores when the uploaded file still has the real IsCanceled (1 = canceled)."""
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
    y_raw, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    keep = np.isfinite(y_raw) & np.isfinite(p)
    y = (y_raw[keep] > 0).astype(int)
    p = np.clip(p[keep], 1e-6, 1 - 1e-6)
    if not len(y):
        return {"rows": 0}
    called = (p >= threshold_value).astype(int)
    tp = int(np.sum((called == 1) & (y == 1)))
    fp = int(np.sum((called == 1) & (y == 0)))
    fn = int(np.sum((called == 0) & (y == 1)))
    tn = int(np.sum((called == 0) & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    both = len(np.unique(y)) == 2
    return {
        "rows": int(len(y)),
        "threshold": float(threshold_value),
        "ROC_AUC": _auc(p, y),
        "PR_AUC": float(average_precision_score(y, p)) if both else None,
        "F1": float(f1),
        "Precision": float(precision),
        "Recall": float(recall),
        "Accuracy": float((called == y).mean()),
        "Brier": float(brier_score_loss(y, p)),
        "LogLoss": float(log_loss(y, p, labels=[0, 1])) if both else None,
        "Canceled_actual": int(y.sum()),
        "Flagged": int(called.sum()),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }
