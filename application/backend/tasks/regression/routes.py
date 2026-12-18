"""Regression-only API routes: tuning results and the what-if curve."""
import json

import numpy as np
import pandas as pd
from fastapi import APIRouter, Body, HTTPException

from backend.core import predictor

TASK = "regression"
router = APIRouter()


def _test_csv(info):
    """The test script's predictions file for a model (the file the saved model was verified against)."""
    path = predictor.PROJECT / info.get("verified", {}).get("against", "")
    return path if path.is_file() else None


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
