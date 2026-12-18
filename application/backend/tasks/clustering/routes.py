"""Clustering API: group every booking of an uploaded file, group one typed booking live, and a what-if strip.

The saved pipelines (application/models/clustering/*.joblib) hold the encoding and the model (for DBSCAN and
agglomerative clustering, the rule that places new bookings: assigners.py); the cleaning runs first
(features.clean_booking_inputs, the same code as Mohamed's cleaning.py). Bookings the cleaning leaves out (no adult,
0 nights, or values that cannot be read) are counted as "not grouped" instead of stopping the whole file.

Groups are shown by their description ("Booked well in advance", ...): the models number their groups
differently, and the registry records which number is which description.
"""
import time

import numpy as np
import pandas as pd
from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import Response

from backend.core import predictor

from . import features

TASK = "clustering"
router = APIRouter()
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
NUMBERS = ["LeadTime", "Adults", "Children", "Babies", "StaysInWeekendNights", "StaysInWeekNights", "IsRepeatedGuest",
           "PreviousCancellations", "TotalOfSpecialRequests"]
WHATIF = {
    "LeadTime": {"label": "Lead time (days)", "values": list(range(0, 401, 5))},
    "TotalOfSpecialRequests": {"label": "Special requests", "values": list(range(0, 6))},
    "StaysInWeekNights": {"label": "Week nights", "values": list(range(0, 15))},
    "Adults": {"label": "Adults", "values": list(range(0, 6))},
}


# ---------- models and inputs ----------

def _info(model_id):
    try:
        return predictor.model_info(TASK, model_id)
    except (predictor.InputError, predictor.NotExportedError) as e:
        raise HTTPException(404, str(e))


def _model(model_id):
    try:
        return predictor.load_model(TASK, model_id)
    except predictor.NotExportedError as e:
        raise HTTPException(404, str(e))


def _usable(raw):
    """True for rows whose values the cleaning can read."""
    ok = pd.Series(True, index=raw.index)
    for c in NUMBERS:
        s = raw[c].astype("string").str.strip()
        n = pd.to_numeric(s.replace("NA", pd.NA), errors="coerce")
        bad = (n < 0) | (n.isna() & (c != "Children"))
        ok &= ~bad.fillna(False).astype(bool)
    ok &= raw["IsRepeatedGuest"].astype("string").str.strip().isin(["0", "1", "0.0", "1.0"]).fillna(False).astype(bool)
    for c in features.CATEGORIES:
        s = raw[c].astype("string").str.strip()
        ok &= ~(s.isna() | s.isin(["", "NA", "NULL", "Undefined"])).fillna(True).astype(bool)
    ok &= raw["ArrivalDateMonth"].astype("string").str.strip().isin(MONTHS).fillna(False).astype(bool)
    return ok.astype(bool)


def clean(df):
    """Cleaned inputs of the bookings that can be grouped, and counts of those that cannot (by reason)."""
    missing = [c for c in features.RAW_COLUMNS if c not in df.columns]
    if missing:
        raise HTTPException(400, f"Missing column{'s' if len(missing) > 1 else ''}: {', '.join(missing)}. The clustering "
                                 f"models need these {len(features.RAW_COLUMNS)} columns: {', '.join(features.RAW_COLUMNS)}.")
    raw = df[features.RAW_COLUMNS].astype("string")
    usable = _usable(raw)
    keep = usable.copy()
    if usable.any():
        keep[usable] = features.eligible(raw[usable])
    try:
        inputs = features.clean_booking_inputs(raw[keep])
    except features.CleaningError as e:
        raise HTTPException(400, str(e))
    return inputs, {"unreadable": int((~usable).sum()), "no_adult_or_nights": int((usable & ~keep).sum())}


def assign(model_id, X):
    """Group index (0-based, the model's own numbering) and, per model, how sure: GMM probabilities, the vote of the
    15 nearest bookings (agglomerative), distances to the centres (K-Means) or to each group's nearest core booking
    (DBSCAN, where a booking further than eps from all of them is noise, the last group)."""
    model = _model(model_id)
    if hasattr(model["model"], "predict_proba"):
        p = model.predict_proba(X)
        return p.argmax(axis=1), {"probabilities": p}
    d = np.asarray(model.transform(X))
    rule = model["model"]
    if hasattr(rule, "noise_label"):
        return np.where(d.min(axis=1) <= rule.eps, d.argmin(axis=1), rule.noise_label), {"distances": d, "eps": rule.eps}
    return d.argmin(axis=1), {"distances": d}


def _names(info):
    """0-based model group index -> its registry entry (number, key, description, training profile)."""
    return {gr["number"] - 1: gr for gr in info["groups"]}


# ---------- describing groups ----------

def _profile(inputs, mask):
    x = inputs[mask]
    if not len(x):
        return None
    return {"bookings": int(mask.sum()), "lead_median": float(x.LeadTime.median()),
            "nights_median": float(x.TotalNights.median()), "adults_mean": float(x.Adults.mean()),
            "kids_pct": float(100 * x.HasKids.mean()), "requests_pct": float(100 * (x.TotalOfSpecialRequests > 0).mean()),
            "online_ta_pct": float(100 * (x.MarketSegment == "Online TA").mean()),
            "repeated_pct": float(100 * x.IsRepeatedGuest.mean())}


def _afterwards(df, idx, labels, k):
    """Cancellation rate and average price per group, when the file has them. The models never use these columns."""
    out = {}
    if "IsCanceled" in df.columns:
        c = pd.to_numeric(df.loc[idx, "IsCanceled"], errors="coerce").to_numpy(dtype=float)
        out["canceled_pct"] = [float(100 * np.nanmean(c[labels == g])) if (labels == g).any() else None for g in range(k)]
    if "ADR" in df.columns:
        a = pd.to_numeric(df.loc[idx, "ADR"], errors="coerce").to_numpy(dtype=float)
        out["adr_mean"] = [float(np.nanmean(a[(labels == g) & (a > 0)])) if ((labels == g) & (a > 0)).any() else None
                           for g in range(k)]
    return out


def _file_result(entry, model_id):
    key = f"{TASK}/{model_id}"
    store = entry.setdefault("predictions", {})
    if key in store:
        return store[key]
    df = entry["df"]
    start = time.perf_counter()
    inputs, dropped = clean(df)
    if inputs.empty:
        raise HTTPException(400, "None of the bookings can be grouped (each needs at least one adult and one night).")
    labels, extra = assign(model_id, inputs)
    seconds = time.perf_counter() - start
    known = predictor._training_rows(TASK, _info(model_id).get("fitted_rows_file", "training_rows.npy"))
    seen = None if known is None else np.isin(
        pd.util.hash_pandas_object(inputs.reset_index(drop=True), index=False).to_numpy(), known)
    store[key] = {"inputs": inputs, "labels": labels, "extra": extra, "dropped": dropped, "seconds": seconds, "seen": seen}
    return store[key]


@router.post(f"/api/{TASK}/{{model_id}}/file/{{dataset_id}}")
def group_file(model_id: str, dataset_id: str):
    """Every booking of an uploaded file put in a group, with what the groups look like in that file."""
    from backend import server  # the uploads live in the server module (imported here: it imports this module)
    entry = server._stored(dataset_id)
    info = _info(model_id)
    r = _file_result(entry, model_id)
    df, inputs, labels = entry["df"], r["inputs"], r["labels"]
    names = _names(info)
    k = len(names)
    sizes = np.bincount(labels, minlength=k)

    month = df.loc[inputs.index, "ArrivalDateMonth"].astype("string").str.strip().to_numpy()
    by_month = []
    for m in MONTHS:
        sel = month == m
        n = int(sel.sum())
        by_month.append({"month": m[:3], "bookings": n,
                         "share": [float((labels[sel] == g).mean()) if n else 0.0 for g in range(k)]})
    seg = inputs.MarketSegment.to_numpy()
    segments = [[{"name": str(n), "share": float(v)} for n, v in pd.Series(seg[labels == g]).value_counts(normalize=True).items()]
                for g in range(k)]

    arrival = server.arrival_dates(df)
    preview = [{"Arrival": f"{arrival.loc[i]:%Y-%m-%d}" if arrival is not None and pd.notna(arrival.loc[i]) else "",
                "LeadTime": int(row.LeadTime), "Nights": int(row.TotalNights), "Adults": int(row.Adults),
                "Segment": row.MarketSegment, "Requests": int(row.TotalOfSpecialRequests),
                "group": names[int(labels[j])]["key"]} for j, (i, row) in enumerate(inputs.head(50).iterrows())]

    return {
        "model": {"id": info["id"], "name": info["name"]}, "rows": int(len(df)), "grouped": int(len(inputs)),
        "dropped": r["dropped"], "seconds": round(r["seconds"], 2),
        "seen_in_training": None if r["seen"] is None else float(r["seen"].mean()),
        "groups": [{"number": g + 1, "key": names[g]["key"], "name": names[g]["name"], "short": names[g].get("short"),
                    "noise": bool(names[g].get("noise")), "bookings": int(sizes[g]),
                    "share": float(sizes[g] / len(labels)), "profile": _profile(inputs, labels == g),
                    "segments": segments[g]} for g in range(k)],
        "all": _profile(inputs, np.ones(len(inputs), bool)),
        "by_month": by_month, "afterwards": _afterwards(df, inputs.index, labels, k), "preview": preview,
        "download": f"/api/{TASK}/{model_id}/file/{dataset_id}.csv",
    }


@router.get(f"/api/{TASK}/{{model_id}}/file/{{dataset_id}}.csv")
def download_groups(model_id: str, dataset_id: str):
    """The uploaded file with the group added to every booking (empty for bookings that cannot be grouped)."""
    from backend import server
    entry = server._stored(dataset_id)
    info = _info(model_id)
    r = _file_result(entry, model_id)
    names = {g: gr["name"] for g, gr in _names(info).items()}
    out = entry["df"].copy()
    out[f"Group ({info['name']})"] = pd.Series([names[int(g)] for g in r["labels"]], index=r["inputs"].index)
    if "probabilities" in r["extra"]:
        share = "P" if info.get("family") == "mixture" else "Share of nearest"
        for g in range(r["extra"]["probabilities"].shape[1]):
            out[f"{share} ({names[g]})"] = pd.Series(np.round(r["extra"]["probabilities"][:, g], 4), index=r["inputs"].index)
    return Response(out.to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="bookings_{model_id}_groups.csv"'})


# ---------- one booking, live ----------

def _one(booking):
    return clean(pd.DataFrame([{**predictor.booking_defaults(TASK), **(booking or {})}]))


def _describe(model_id, X):
    names = _names(_info(model_id))
    labels, extra = assign(model_id, X)
    g = int(labels[0])
    out = {"number": g + 1, "key": names[g]["key"], "name": names[g]["name"]}
    if "probabilities" in extra:
        p = extra["probabilities"][0]
        out["probabilities"] = [{"key": names[i]["key"], "name": names[i]["name"], "p": float(p[i])} for i in range(len(p))]
    elif "eps" in extra:  # DBSCAN: how far the nearest core booking of each group is, against eps
        d = extra["distances"][0]
        out["radius"] = float(extra["eps"])
        out["nearest"] = float(d.min())
        out["distances"] = [{"key": names[i]["key"], "name": names[i]["name"], "d": float(d[i])} for i in range(len(d))]
    else:
        d = extra["distances"][0]
        second = int(np.argsort(d)[1])
        out["next"] = {"key": names[second]["key"], "name": names[second]["name"]}
        out["gap"] = float((d[second] - d[g]) / d[second]) if d[second] > 0 else 0.0  # 0 = exactly between the two
        out["distances"] = [{"key": names[i]["key"], "name": names[i]["name"], "d": float(d[i])} for i in range(len(d))]
    return out


@router.post(f"/api/{TASK}/{{model_id}}/predict")
def group_booking(model_id: str, body: dict = Body(...)):
    """The group of one typed booking, how sure the model is, the other models' groups, and the booking beside its
    group's typical booking. Body: {"booking": {column: value}}; columns left out take the typical value."""
    start = time.perf_counter()
    X, dropped = _one(body.get("booking"))
    if X.empty:
        why = ("some values cannot be read" if dropped["unreadable"] else
               "the clustering models only describe stays of at least one night with at least one adult")
        return {"grouped": False, "message": f"Not grouped: {why}.", "ms": round((time.perf_counter() - start) * 1000, 1)}
    me = _describe(model_id, X)
    others = []
    for m in predictor.models(TASK):
        if m["id"] != model_id:
            o = _describe(m["id"], X)
            others.append({"id": m["id"], "name": m["name"], "key": o["key"], "group": o["name"]})
    typical = next(gr for gr in _info(model_id)["groups"] if gr["key"] == me["key"])
    x = X.iloc[0]
    return {"grouped": True, **me, "others": others, "ms": round((time.perf_counter() - start) * 1000, 1),
            "booking": {"lead": int(x.LeadTime), "nights": int(x.TotalNights), "adults": int(x.Adults),
                        "kids": bool(x.HasKids), "requests": int(x.TotalOfSpecialRequests), "segment": str(x.MarketSegment)},
            "typical": {k: typical[k] for k in ("lead_median", "nights_median", "adults_mean", "kids_pct", "requests_pct",
                                                 "online_ta_pct", "top_segment")}}


@router.post(f"/api/{TASK}/{{model_id}}/whatif")
def what_if(model_id: str, body: dict = Body(...)):
    """The group of one booking while a single input sweeps its range, the rest held fixed."""
    feature = body.get("feature", "LeadTime")
    if feature not in WHATIF:
        raise HTTPException(400, f"What-if is available for: {', '.join(WHATIF)}")
    base = {**predictor.booking_defaults(TASK), **(body.get("booking") or {})}
    values = WHATIF[feature]["values"]
    X, _ = clean(pd.DataFrame([{**base, feature: v} for v in values]))
    names = {g: gr["key"] for g, gr in _names(_info(model_id)).items()}
    by_row = dict(zip(X.index, assign(model_id, X)[0])) if len(X) else {}
    keys = [names[int(by_row[i])] if i in by_row else None for i in range(len(values))]  # None: not grouped (0 nights)
    return {"feature": feature, "label": WHATIF[feature]["label"], "x": values, "groups": keys}
