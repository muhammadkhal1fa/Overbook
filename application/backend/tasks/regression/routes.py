"""Regression-only API routes: model comparison on the test set, tuning results and the what-if curve."""
import json

import numpy as np
import pandas as pd
from fastapi import APIRouter, Body, HTTPException

from backend.core import predictor

TASK = "regression"
router = APIRouter()


PRICE_BANDS = [(-np.inf, 50, "under €50"), (50, 100, "€50–100"), (100, 150, "€100–150"), (150, 200, "€150–200"),
               (200, np.inf, "€200 and more")]


def _test_csv(info):
    """The test script's predictions file for a model (the file the saved model was verified against)."""
    path = predictor.PROJECT / info.get("verified", {}).get("against", "")
    return path if path.is_file() else None


@router.get(f"/api/comparison/{TASK}")
def comparison():
    """Baselines against untuned and tuned models on the same held-out test set, read from the test scripts' own
    prediction files, so every number matches the report. Includes error by arrival month and by price band."""
    task = TASK
    try:
        models = predictor.models(task)
    except predictor.NotExportedError as e:
        raise HTTPException(404, str(e))
    rows, months, bands = [], None, None
    # Models scored on a different (random) split are listed apart and never ranked against the time-based test.
    other = [{"id": m["id"], "name": m["name"], "variant": m["variant"], "label": m["evaluation"]["label"],
              "test_rows": m["evaluation"].get("test_rows"), **{k: m["test"][k] for k in ("MAE", "RMSE", "R2", "Bias")}}
             for m in models if m.get("evaluation", {}).get("split") == "random"]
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
    return {"task": task, "test_rows": int(len(y)), "rows": rows, "months": months, "bands": bands, "series": series,
            "other": other}


def _rf_setting(p):
    depth = "no depth limit" if p.get("max_depth") is None else f"depth {p['max_depth']}"
    feats = p.get("max_features")
    feats = f"{feats} columns per split" if isinstance(feats, int) else f"{feats} of columns per split"
    rows_ = "all rows per tree" if p.get("max_samples") is None else f"{p['max_samples']:.0%} rows per tree"
    return f"{depth} · {feats} · {rows_} · leaf ≥ {p.get('min_samples_leaf')}"


@router.get(f"/api/tuning/{TASK}/{{model_id}}")
def tuning(model_id: str):
    """Every setting the tuning script tried, ranked by mean validation MAE, with the chosen one marked.
    Read from <model id>_tuning_grid.csv next to the model's test predictions."""
    task = TASK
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


@router.post(f"/api/whatif/{TASK}")
def what_if(body: dict = Body(...)):
    """Every saved model's price for one booking while a single input sweeps its range, the rest held fixed.

    Body: {"booking": {...}, "feature": "LeadTime" | "ArrivalDateMonth"}. For the month, the arrival week moves
    with it (the week of the 15th of that month), so each point is a real date."""
    task = TASK
    feature = body.get("feature", "LeadTime")
    if feature not in WHATIF:
        raise HTTPException(400, f"What-if is available for: {', '.join(WHATIF)}")
    def sweep(model_id):
        """The booking (fields left out take this model's typical value) with only `feature` changing."""
        booking = {**predictor.booking_defaults(task, model_id), **(body.get("booking") or {})}
        rows = []
        for v in WHATIF[feature]["values"]:
            row = dict(booking)
            if feature == "ArrivalDateMonth":
                year = int(float(row.get("ArrivalDateYear", 2017)))
                mid = pd.Timestamp(year=year, month=v, day=15)
                row["ArrivalDateMonth"], row["ArrivalDateWeekNumber"] = mid.strftime("%B"), int(mid.isocalendar()[1])
                row["ArrivalDateDayOfMonth"] = 15
            else:
                row[feature] = v
            rows.append(row)
        return predictor.prepare(task, pd.DataFrame(rows), model_id)

    try:
        curves = [{"id": m["id"], "name": m["name"],
                   "y": np.round(predictor._predict(predictor.load_model(task, m["id"]), sweep(m["id"])), 2).tolist()}
                  for m in predictor.models(task)]
    except predictor.InputError as e:
        raise HTTPException(400, str(e))
    except predictor.NotExportedError as e:
        raise HTTPException(404, str(e))
    labels = ([pd.Timestamp(2017, v, 1).strftime("%b") for v in WHATIF[feature]["values"]]
              if feature == "ArrivalDateMonth" else [str(v) for v in WHATIF[feature]["values"]])
    return {"feature": feature, "label": WHATIF[feature]["label"], "x": WHATIF[feature]["values"], "labels": labels,
            "curves": curves}
