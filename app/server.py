"""FastAPI backend of the hotel booking application: serves the web page and a small JSON API.

Start:  python main.py serve      then open http://127.0.0.1:8000   (API documentation: /api/docs)

The app reads no dataset by itself: the user uploads a CSV of bookings (for example H2.csv), which is analysed and
kept in memory for prediction. Models come only from the saved models (models/registry.json and the model
files) through src.inference.predictor. Nothing is trained when the app starts or runs.
"""
import io
import json
import re
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from src.inference import explain, predictor

APP_DIR = Path(__file__).resolve().parent
STATIC = APP_DIR / "static"
TASKS = ("regression", "classification", "clustering")
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
MONTH_INDEX = {m: i for i, m in enumerate(MONTHS)}
TRAINING_END = pd.Timestamp("2017-05-01")  # the models learned from arrivals before this date
MAX_UPLOAD_MB = 60
KEEP_DATASETS = 3  # uploaded files kept in memory (the most recent ones)

def _warm_up():
    """Load every saved model once in the background, so the first prediction in a demo does not wait for the
    90 MB forest to be read from disk (about 10 s on a cold start)."""
    for task in ("regression", "classification"):
        for m in predictor.models(task):
            try:
                predictor.load_model(task, m["id"])
            except Exception:  # a broken file shows its error when the model is used, not at startup
                pass


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(title="Hotel Analytics · City Hotel (H2)", docs_url="/api/docs", redoc_url=None, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
datasets: "OrderedDict[str, dict]" = OrderedDict()


@app.middleware("http")
async def revalidate(request, call_next):
    """Browsers must re-check the page files on each load, so an updated app is never shown from an old cache."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


def read_csv(body: bytes):
    """A CSV as published in the H2 format: space-padded text, NULL agents/companies become missing values."""
    try:
        df = pd.read_csv(io.BytesIO(body), skipinitialspace=True)
    except Exception as e:  # pandas raises several error types for unreadable files
        raise HTTPException(400, f"This file could not be read as a CSV ({type(e).__name__}).")
    if df.empty or df.shape[1] < 2:
        raise HTTPException(400, "The file has no rows or only one column; it does not look like a bookings table.")
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].str.strip()
    return df


def _num(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    return v


def _col(df, name):
    return pd.to_numeric(df[name], errors="coerce")


def arrival_dates(df):
    """Arrival date of each booking, or None if the file lacks the three date columns."""
    if not {"ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth"} <= set(df.columns):
        return None
    month = df.ArrivalDateMonth.map(MONTH_INDEX)
    return pd.to_datetime(dict(year=_col(df, "ArrivalDateYear"), month=month + 1,
                               day=_col(df, "ArrivalDateDayOfMonth")), errors="coerce")


def priced_mask(df, adr):
    """Bookings whose ADR is a real room price, by the report's cleaning rules (decision 3): at least one night,
    ADR above 0 and at most 1,000, not a Complementary stay, at least one guest. Rules whose columns are missing
    from the file are skipped. Used for price statistics and for scoring predictions against the file's ADR."""
    cols = set(df.columns)
    ok = adr.notna() & (adr > 0) & (adr <= 1000)
    if {"StaysInWeekendNights", "StaysInWeekNights"} <= cols:
        ok &= (_col(df, "StaysInWeekendNights") + _col(df, "StaysInWeekNights")) > 0
    if "MarketSegment" in cols:
        ok &= df.MarketSegment != "Complementary"
    if {"Adults", "Children", "Babies"} <= cols:
        ok &= (_col(df, "Adults").fillna(0) + _col(df, "Children").fillna(0) + _col(df, "Babies").fillna(0)) > 0
    return ok


def histogram(values, step=20, top=300):
    edges = list(range(0, top + step, step))
    counts, _ = np.histogram(np.clip(values, 0, edges[-1] - 0.01), bins=edges)
    return {"labels": [str(a) for a in edges[:-1]], "values": [int(c) for c in counts]}


def analyse(df, name):
    """Dataset facts and chart data. Every part is optional: it appears only if the file has the columns it needs."""
    n, cols = len(df), set(df.columns)
    missing = df.isna().sum()
    summary = {"name": name, "rows": n, "columns": df.shape[1], "duplicates": int(df.duplicated().sum()),
               "missing_cells": int(missing.sum()), "missing_share": float(missing.sum() / df.size)}
    charts = {}
    month = df.ArrivalDateMonth.map(MONTH_INDEX) if "ArrivalDateMonth" in cols else None
    canceled = pd.to_numeric(df.IsCanceled, errors="coerce") if "IsCanceled" in cols else None
    adr = pd.to_numeric(df.ADR, errors="coerce") if "ADR" in cols else None
    valid = None

    arrival = arrival_dates(df)
    if arrival is not None:
        if arrival.notna().any():
            summary.update(first_arrival=f"{arrival.min():%Y-%m-%d}", last_arrival=f"{arrival.max():%Y-%m-%d}",
                           in_training_period=float((arrival < TRAINING_END).mean()))
    if canceled is not None:
        summary["cancel_rate"] = _num(canceled.mean())
    if "LeadTime" in cols:
        summary["lead_median"] = _num(pd.to_numeric(df.LeadTime, errors="coerce").median())
    if adr is not None:
        valid = priced_mask(df, adr)  # price charts use only bookings with a real room price
        if valid.any():
            priced = adr[valid]
            charts["adr_hist"] = histogram(priced.to_numpy())
            summary.update(adr_mean=float(priced.mean()), adr_median=float(priced.median()),
                           adr_excluded=int((~valid).sum()))
    if month is not None and month.notna().any():
        g = pd.DataFrame({"m": month, "c": canceled if canceled is not None else np.nan,
                          "a": adr.where(valid) if valid is not None else np.nan}).groupby("m")
        by = g.agg(bookings=("m", "size"), canceled=("c", "sum"), adr=("a", "mean")).reindex(range(12))
        charts["by_month"] = {"labels": [m[:3] for m in MONTHS],
                              "bookings": [int(v) if v == v else 0 for v in by.bookings],
                              "canceled": [int(v) if v == v else 0 for v in by.canceled] if canceled is not None else None,
                              "adr": [_num(v) for v in by.adr] if valid is not None else None}
    if "MarketSegment" in cols:
        seg = df.MarketSegment.fillna("(missing)").value_counts()
        charts["segments"] = [{"name": str(s), "bookings": int(c),
                               "cancel_rate": _num(canceled[df.MarketSegment == s].mean()) if canceled is not None else None}
                              for s, c in seg.items()]

    try:
        predictor.prepare("regression", df)
        regression = {"ready": True, "message": f"All {len(predictor.schema('regression')['features'])} columns the "
                                                f"ADR models need are present."}
    except predictor.InputError as e:
        regression = {"ready": False, "message": str(e)}
    except predictor.NotExportedError as e:
        regression = {"ready": False, "message": str(e)}

    return {"summary": summary, "charts": charts, "regression": regression,
            "columns": [{"name": c, "type": "number" if pd.api.types.is_numeric_dtype(df[c]) else "text",
                         "unique": int(df[c].nunique()), "missing": int(missing[c]),
                         "example": str(df[c].dropna().iloc[0]) if df[c].notna().any() else ""} for c in df.columns]}


@app.post("/api/datasets")
async def upload_dataset(request: Request):
    """Upload a CSV (sent as the raw request body, file name in the X-Filename header); returns its analysis."""
    body = await request.body()
    if not body:
        raise HTTPException(400, "The file is empty.")
    if len(body) > MAX_UPLOAD_MB * 1e6:
        raise HTTPException(413, f"The file is larger than {MAX_UPLOAD_MB} MB.")
    name = unquote(request.headers.get("x-filename", "upload.csv"))[:120]
    df = read_csv(body)
    dataset_id = uuid.uuid4().hex[:12]
    result = {"id": dataset_id, **analyse(df, name)}
    datasets[dataset_id] = {"name": name, "df": df, "analysis": result}
    while len(datasets) > KEEP_DATASETS:
        datasets.popitem(last=False)
    return result


@app.get("/api/datasets/{dataset_id}")
def get_dataset(dataset_id: str):
    return _stored(dataset_id)["analysis"]


def _stored(dataset_id):
    if dataset_id not in datasets:
        raise HTTPException(404, "This upload is no longer in memory (the app was restarted). Upload the file again.")
    return datasets[dataset_id]


def _predictions(entry, task, model_id):
    """Predict every row of an uploaded file with a saved model (cached per file and model)."""
    key = f"{task}/{model_id}"
    store = entry.setdefault("predictions", {})
    if key not in store:
        start = time.perf_counter()
        try:
            pred, X = predictor.predict(task, model_id, entry["df"])
        except predictor.InputError as e:
            raise HTTPException(400, str(e))
        except predictor.NotExportedError as e:
            raise HTTPException(404, str(e))
        store[key] = {"pred": pred, "seconds": time.perf_counter() - start,
                      "unknown": predictor.unknown_values(task, X)}
    return store[key]


PREVIEW_COLUMNS = ["ReservedRoomType", "MarketSegment", "Adults", "LeadTime", "StaysInWeekNights", "StaysInWeekendNights"]


@app.post("/api/datasets/{dataset_id}/predict/{task}/{model_id}")
def predict_dataset(dataset_id: str, task: str, model_id: str):
    """ADR predictions for every booking of an upload, and, when the file has the real ADR, how close they are.

    Scores are split by arrival date: bookings before May 2017 are in the period the models learned from (scores there
    are optimistic); bookings from May 2017 on were never seen in training. For H2.csv, that second group with the
    report's cleaning rules is exactly the report's test set, so its MAE equals the test MAE in the report."""
    entry = _stored(dataset_id)
    try:
        info = predictor.model_info(task, model_id)
    except (predictor.InputError, predictor.NotExportedError) as e:
        raise HTTPException(404, str(e))
    p = _predictions(entry, task, model_id)
    pred, df = p["pred"], entry["df"]
    arrival = arrival_dates(df)
    out = {"rows": int(len(pred)), "seconds": round(p["seconds"], 2), "unknown": p["unknown"],
           "model": {"id": info["id"], "name": info["name"], "variant": info["variant"], "test": info["test"]},
           "stats": {"mean": float(pred.mean()), "median": float(np.median(pred)), "min": float(pred.min()),
                     "max": float(pred.max())},
           "hist": histogram(pred),
           "download": f"/api/datasets/{dataset_id}/predictions/{task}/{model_id}.csv"}
    if arrival is not None:
        out["in_training_period"] = float((arrival < TRAINING_END).mean())

    if "ADR" in df.columns:
        adr = _col(df, "ADR")
        priced = priced_mask(df, adr)
        groups = [("all", "All bookings with a real room price", priced)]
        if arrival is not None:
            groups += [("train", "Training period · arrivals before May 2017", priced & (arrival < TRAINING_END)),
                       ("after", "After training · arrivals from May 2017", priced & (arrival >= TRAINING_END))]
        out["scores"] = [{"key": k, "group": g, **predictor.scores(adr[m], pred[m.to_numpy()])}
                         for k, g, m in groups if m.sum() > 0]
        out["excluded"] = int((~priced).sum())
        idx = np.flatnonzero(priced.to_numpy())
        pick = np.sort(np.random.default_rng(42).choice(idx, size=min(1500, len(idx)), replace=False))
        out["scatter"] = {"actual": adr.to_numpy()[pick].round(2).tolist(), "predicted": pred[pick].round(2).tolist(),
                          "after": ((arrival.to_numpy()[pick] >= np.datetime64(TRAINING_END)).tolist()
                                    if arrival is not None else None)}

    head = df.head(50)
    cols = [c for c in PREVIEW_COLUMNS if c in df.columns]
    rows = []
    for i, (_, r) in enumerate(head.iterrows()):
        row = {"Arrival": f"{arrival.iloc[i]:%Y-%m-%d}" if arrival is not None and pd.notna(arrival.iloc[i]) else ""}
        row.update({c: _num(r[c]) if not isinstance(r[c], str) else r[c] for c in cols})
        row["Predicted"] = float(pred[i])
        if "ADR" in df.columns:
            row["Actual"] = _num(pd.to_numeric(r["ADR"], errors="coerce"))
            row["Scored"] = bool(priced.iloc[i])  # False: no real room price, so left out of the scores
        rows.append(row)
    out["preview"] = {"columns": (["Arrival"] if arrival is not None else []) + cols, "rows": rows}
    return out


@app.get("/api/datasets/{dataset_id}/predictions/{task}/{model_id}.csv")
def download_predictions(dataset_id: str, task: str, model_id: str):
    """The uploaded file with one column added: the model's predicted ADR for every booking."""
    entry = _stored(dataset_id)
    try:
        info = predictor.model_info(task, model_id)
    except (predictor.InputError, predictor.NotExportedError) as e:
        raise HTTPException(404, str(e))
    pred = _predictions(entry, task, model_id)["pred"]
    out = entry["df"].copy()
    out[f"Predicted ADR ({info['name']}, {info['variant']})"] = np.round(pred, 2)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(entry["name"]).stem)[:60] or "bookings"
    return Response(out.to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{stem}_{model_id}_predictions.csv"'})


@app.delete("/api/datasets/{dataset_id}")
def forget_dataset(dataset_id: str):
    datasets.pop(dataset_id, None)
    return {"removed": dataset_id}


@app.get("/api/models/{task}")
def list_models(task: str):
    if task not in TASKS:
        raise HTTPException(404, f"Unknown task '{task}'")
    try:
        return {"task": task, "models": predictor.models(task)}
    except predictor.NotExportedError as e:
        return {"task": task, "models": [], "message": str(e)}


@app.get("/api/models/{task}/{model_id}")
def get_model(task: str, model_id: str):
    try:
        return predictor.model_info(task, model_id)
    except (predictor.InputError, predictor.NotExportedError) as e:
        raise HTTPException(404, str(e))


PRICE_BANDS = [(-np.inf, 50, "under €50"), (50, 100, "€50–100"), (100, 150, "€100–150"), (150, 200, "€150–200"),
               (200, np.inf, "€200 and more")]


def _test_csv(info):
    """The test script's predictions file for a model (the file the saved model was verified against)."""
    path = predictor.PROJECT / info.get("verified", {}).get("against", "")
    return path if path.is_file() else None


@app.get("/api/comparison/{task}")
def comparison(task: str):
    """Baselines against untuned and tuned models on the same held-out test set, read from the test scripts' own
    prediction files, so every number matches the report. Includes error by arrival month and by price band."""
    try:
        models = predictor.models(task)
    except predictor.NotExportedError as e:
        raise HTTPException(404, str(e))
    rows, months, bands = [], None, None
    base = predictor.ARTIFACTS / task / "baselines.json"
    if base.exists():
        rows += [{"kind": "rule", "name": r["name"], "variant": "Rule", **{k: r[k] for k in ("MAE", "RMSE", "R2", "Bias")}}
                 for r in json.loads(base.read_text(encoding="utf-8"))["rules"]]
    series = []
    for m in models:
        csv = _test_csv(m)
        if csv is None:
            continue
        df = pd.read_csv(csv)
        y = df["Actual ADR"].to_numpy()
        order = list(dict.fromkeys(df.ArrivalDateMonth))
        months = order
        band = pd.cut(df["Actual ADR"], [b[0] for b in PRICE_BANDS] + [np.inf], labels=[b[2] for b in PRICE_BANDS], right=False)
        bands = [b[2] for b in PRICE_BANDS]
        for variant, col in (("Untuned", "Untuned prediction"), ("Tuned", "Tuned prediction")):
            p = df[col].to_numpy()
            rows.append({"kind": "model", "id": m["id"], "name": m["name"], "variant": variant,
                         **{k: v for k, v in predictor.scores(y, p).items() if k != "rows"}})
            err = pd.Series(np.abs(p - y))
            series.append({"id": m["id"], "name": m["name"], "variant": variant,
                           "by_month": [float(err[df.ArrivalDateMonth == mo].mean()) for mo in order],
                           "by_band": [float(err[band == b].mean()) if (band == b).any() else None for b in bands],
                           "band_rows": [int((band == b).sum()) for b in bands]})
    if not series:
        raise HTTPException(404, "No test prediction files found for the saved models.")
    return {"task": task, "test_rows": int(len(y)), "rows": rows, "months": months, "bands": bands, "series": series}


def _rf_setting(p):
    depth = "no depth limit" if p.get("max_depth") is None else f"depth {p['max_depth']}"
    feats = p.get("max_features")
    feats = f"{feats} columns per split" if isinstance(feats, int) else f"{feats} of columns per split"
    rows_ = "all rows per tree" if p.get("max_samples") is None else f"{p['max_samples']:.0%} rows per tree"
    return f"{depth} · {feats} · {rows_} · leaf ≥ {p.get('min_samples_leaf')}"


@app.get("/api/tuning/{task}/{model_id}")
def tuning(task: str, model_id: str):
    """Every setting the tuning script tried, ranked by mean validation MAE, with the chosen one marked.
    Read from <model id>_tuning_grid.csv next to the model's test predictions."""
    try:
        info = predictor.model_info(task, model_id)
    except (predictor.InputError, predictor.NotExportedError) as e:
        raise HTTPException(404, str(e))
    csv = _test_csv(info)
    grid = csv.parent / f"{model_id}_tuning_grid.csv" if csv else None
    if grid is None or not grid.is_file():
        raise HTTPException(404, "No tuning results saved for this model.")
    g = pd.read_csv(grid)
    if "params" in g.columns:  # Random Forest: one row per setting, MAE already the mean over its windows
        windows = sum(c.startswith("MAE window") for c in g.columns)
        chosen = {k: v for k, v in info["params"].items() if k in ("max_depth", "max_features", "max_samples", "min_samples_leaf")}
        rows = [{"setting": _rf_setting(json.loads(r.params)), "MAE": float(r.MAE), "chosen": json.loads(r.params) == chosen,
                 "search": "grid"} for r in g.itertuples()]
    else:  # Linear Regression: one row per setting and window
        windows = g.Window.nunique()
        s = g.groupby(["Setting", "Search"], sort=False).MAE.mean().reset_index()
        p = info["params"]
        name = f"{p['target']} · {p['combined_feature']} · {p['penalty']}"
        rows = [{"setting": r.Setting, "MAE": float(r.MAE), "chosen": r.Setting == name, "search": r.Search}
                for r in s.itertuples()]
    rows.sort(key=lambda r: r["MAE"])
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return {"model": info["name"], "settings": len(rows), "windows": int(windows), "rows": rows,
            "untuned_validation": None}


WHATIF = {
    "LeadTime": {"label": "Lead time (days)", "values": list(range(0, 401, 10))},
    "ArrivalDateMonth": {"label": "Arrival month", "values": list(range(1, 13))},
}


@app.post("/api/whatif/{task}")
def what_if(task: str, body: dict = Body(...)):
    """Every saved model's price for one booking while a single input sweeps its range, the rest held fixed.

    Body: {"booking": {...}, "feature": "LeadTime" | "ArrivalDateMonth"}. For the month, the arrival week moves
    with it (the week of the 15th of that month), so each point is a real date."""
    feature = body.get("feature", "LeadTime")
    if feature not in WHATIF:
        raise HTTPException(400, f"What-if is available for: {', '.join(WHATIF)}")
    booking = {**predictor.booking_defaults(task), **(body.get("booking") or {})}
    rows = []
    for v in WHATIF[feature]["values"]:
        row = dict(booking)
        if feature == "ArrivalDateMonth":
            year = int(float(row.get("ArrivalDateYear", 2017)))
            mid = pd.Timestamp(year=year, month=v, day=15)
            row["ArrivalDateMonth"], row["ArrivalDateWeekNumber"] = mid.strftime("%B"), int(mid.isocalendar()[1])
        else:
            row[feature] = v
        rows.append(row)
    try:
        X = predictor.prepare(task, pd.DataFrame(rows))
        curves = [{"id": m["id"], "name": m["name"],
                   "y": np.round(predictor._predict(predictor.load_model(task, m["id"]), X), 2).tolist()}
                  for m in predictor.models(task)]
    except predictor.InputError as e:
        raise HTTPException(400, str(e))
    except predictor.NotExportedError as e:
        raise HTTPException(404, str(e))
    labels = ([pd.Timestamp(2017, v, 1).strftime("%b") for v in WHATIF[feature]["values"]]
              if feature == "ArrivalDateMonth" else [str(v) for v in WHATIF[feature]["values"]])
    return {"feature": feature, "label": WHATIF[feature]["label"], "x": WHATIF[feature]["values"], "labels": labels,
            "curves": curves}


@app.get("/api/schema/{task}")
def get_schema(task: str):
    """The model inputs, with allowed values, how often each occurred in training, and a typical value (for the form)."""
    try:
        return predictor.schema(task)
    except predictor.NotExportedError as e:
        raise HTTPException(404, str(e))


@app.post("/api/predict/{task}/{model_id}")
def predict_booking(task: str, model_id: str, body: dict = Body(...)):
    """Real-time prediction for one booking typed in the form, with an explanation that fits the model.

    Body: {"booking": {column: value, ...}, "tree": index of the tree to draw (forests only)}. Columns left out take
    the typical value. Runs in about 0.1 s, so the page can call it on every change."""
    booking, tree = body.get("booking") or {}, int(body.get("tree") or 0)
    start = time.perf_counter()
    try:
        X = predictor.prepare(task, pd.DataFrame([{**predictor.booking_defaults(task), **booking}]))
        value = float(predictor._predict(predictor.load_model(task, model_id), X)[0])
        why = explain.explain(task, model_id, X, tree)
    except predictor.InputError as e:
        raise HTTPException(400, str(e))
    except predictor.NotExportedError as e:
        raise HTTPException(404, str(e))
    return {"prediction": value, "ms": round((time.perf_counter() - start) * 1000, 1),
            "unknown": predictor.unknown_values(task, X), "explain": why}
