"""Save the K-Means and GMM pipelines in a form the team app can load, and check them against this folder's own code.

Nothing is tuned or decided here. Both models are rebuilt with the settings frozen in src/kmeans_gmm (run_kmeans.train,
gmm.selected_gmm): the same cleaning, the same 55,111 training rows (kmeans.booking_split, seed 42), the same seeds.
The only change: the three small functions stored inside the pipelines (weekend fraction, its column name, convert to
floats) are taken from application/backend/tasks/clustering/features.py, a module the app can import. The script then
fits this folder's original pipelines too and stops unless both give the same group for every test booking.

Writes into application/models/clustering/:
  kmeans.joblib, gmm.joblib   cleaning is NOT inside: the app runs features.clean_booking_inputs first
  input_schema.json           the 14 raw H2 columns the cleaning reads, allowed values and typical values (training rows)
  training_rows.npy           one fingerprint per training booking pattern, to mark uploaded bookings the models saw
  registry.json               the saved clustering models, their test scores and their three described groups

Run from the repository root:  python "general clustering/export_for_app.py"
"""
import io
import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import davies_bouldin_score, silhouette_samples
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))                            # this folder's package: src.kmeans_gmm
sys.path.insert(0, str(PROJECT / "application"))         # the app's copy of the functions: backend.tasks.clustering
from src.kmeans_gmm import cleaning, gmm, kmeans  # noqa: E402
from backend.tasks.clustering import features  # noqa: E402

OUT = PROJECT / "application" / "models" / "clustering"
DATA = PROJECT / "data" / "H2.csv"
SEED = 42
# The descriptions in src/kmeans_gmm/decisions.md (Interpretation), and the group numbers each model gave them there
GROUPS = {
    "short": "Short stays booked close to arrival",
    "advance": "Booked well in advance",
    "requests": "Online TA bookings with special requests",
}
REPORTED_NUMBERS = {"kmeans": {"short": 1, "advance": 2, "requests": 3}, "gmm": {"short": 2, "advance": 1, "requests": 3}}
REPORTED_TEST = {  # notebook 10 and 15, 12,140 test bookings, 32 transformed columns
    "kmeans": {"Silhouette": 0.14533, "DaviesBouldin": 1.99959, "NegativePct": 7.20},
    "gmm": {"Silhouette": 0.15155, "DaviesBouldin": 2.01420, "NegativePct": 1.64},
}


def app_version(pipeline):
    """The same pipeline with its stored functions taken from the app's module."""
    pipeline.set_params(
        preprocess__numeric__func=features._as_floats,
        preprocess__features__weekend__func=features._weekend_fraction,
        preprocess__features__weekend__feature_names_out=features._fraction_name,
    )
    return pipeline


def builders():
    return {
        "kmeans": lambda: kmeans.make_kmeans_pipeline(seed=SEED, n_clusters=3, n_init=10),
        "gmm": gmm.selected_gmm,
    }


BASELINES = {  # notebook 05 (scikit-learn's default K-Means, 8 groups) and notebook 13 (GMM with default settings)
    "kmeans": lambda: kmeans.make_kmeans_pipeline(seed=SEED),
    "gmm": lambda: gmm.make_gmm_pipeline(n_components=3, seed=SEED),
}


def labels_of(model_id, pipeline, X):
    if model_id == "gmm":
        p = pipeline.predict_proba(X)
        return p.argmax(axis=1), p
    return pipeline.predict(X), None


def scores(pipeline, X, labels):
    Z = pipeline["preprocess"].transform(X).to_numpy()
    s = silhouette_samples(Z, labels)
    return {"Silhouette": float(s.mean()), "DaviesBouldin": float(davies_bouldin_score(Z, labels)),
            "NegativePct": float(100 * (s < 0).mean())}


def fingerprints(inputs):
    return pd.util.hash_pandas_object(inputs.reset_index(drop=True), index=False).to_numpy()


def profile(raw, inputs, labels, k):
    """Per group: how many bookings and what they look like (inputs), plus outcomes used only to describe them."""
    rows = []
    adr = pd.to_numeric(raw.loc[inputs.index, "ADR"], errors="coerce")
    canceled = pd.to_numeric(raw.loc[inputs.index, "IsCanceled"], errors="coerce")
    for g in range(k):
        m = labels == g
        x = inputs[m]
        rows.append({
            "bookings": int(m.sum()), "share": float(m.mean()),
            "lead_median": float(x.LeadTime.median()), "nights_median": float(x.TotalNights.median()),
            "adults_mean": float(x.Adults.mean()), "kids_pct": float(100 * x.HasKids.mean()),
            "requests_pct": float(100 * (x.TotalOfSpecialRequests > 0).mean()),
            "online_ta_pct": float(100 * (x.MarketSegment == "Online TA").mean()),
            "repeated_pct": float(100 * x.IsRepeatedGuest.mean()),
            "weekend_pct": float(x.WeekendNightPct.mean()),
            "top_segment": str(x.MarketSegment.mode()[0]), "top_meal": str(x.Meal.mode()[0]),
            "canceled_pct": float(100 * canceled[m].mean()), "adr_mean": float(adr[m][adr[m] > 0].mean()),
        })
    return rows


def name_groups(prof):
    """Booked well in advance = the longest median lead time; of the other two, the one with most special requests is
    the Online TA group; the last one is the short-stay group."""
    advance = max(range(3), key=lambda g: prof[g]["lead_median"])
    rest = [g for g in range(3) if g != advance]
    requests = max(rest, key=lambda g: prof[g]["requests_pct"])
    short = next(g for g in rest if g != requests)
    return {advance: "advance", requests: "requests", short: "short"}


def input_schema(raw_train):
    cols = {}
    for c in features.RAW_COLUMNS:
        s = raw_train[c].astype("string").str.strip()
        if c in features.CATEGORIES or c == "ArrivalDateMonth":
            counts = s.value_counts()
            if c == "ArrivalDateMonth":
                order = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
                         "October", "November", "December"]
                counts = counts.reindex(order).fillna(0).astype(int)
            cols[c] = {"kind": "category", "values": [str(v) for v in counts.index], "counts": [int(v) for v in counts],
                       "default": str(s.mode()[0])}
        else:
            n = pd.to_numeric(s.replace("NA", pd.NA), errors="coerce")
            cols[c] = {"kind": "number", "min": float(n.min()), "max": float(n.max()), "default": float(n.median())}
    return {"task": "clustering", "features": features.RAW_COLUMNS, "columns": cols,
            "source": f"training rows only: {len(raw_train):,} eligible bookings",
            "eligibility": "at least one adult and at least one night; bookings that fail this are not grouped"}


def main():
    raw = pd.read_csv(DATA, dtype="string", keep_default_na=False)
    inputs = cleaning.clean_booking_inputs(raw)
    mine = features.clean_booking_inputs(raw)
    pd.testing.assert_frame_equal(inputs, mine, check_dtype=False)
    print(f"Cleaning: the app's copy gives the same {len(inputs):,} bookings and 14 inputs as cleaning.py")

    split = kmeans.booking_split(inputs, seed=SEED)
    train, test = inputs[split == "train"], inputs[split == "test"]
    print(f"Split: {len(train):,} training, {int((split == 'validation').sum()):,} validation, {len(test):,} test bookings")
    assert len(train) == 55_111 and len(test) == 12_140, "the split changed"

    OUT.mkdir(parents=True, exist_ok=True)
    registry = []
    with threadpool_limits(limits=1):
        for model_id, build in builders().items():
            start = time.perf_counter()
            model = app_version(build()).fit(train)
            seconds = time.perf_counter() - start
            if model_id == "gmm" and not model["model"].converged_:
                raise SystemExit("GMM did not converge; nothing saved.")
            original = build().fit(train)  # this folder's own pipeline, for the check
            buf = io.BytesIO()
            pickle.dump(model, buf)
            if b"src.kmeans_gmm" in buf.getvalue():
                raise SystemExit(f"{model_id}: the saved model still refers to src.kmeans_gmm")

            path = OUT / f"{model_id}.joblib"
            joblib.dump(model, path, compress=3)
            loaded = joblib.load(path)
            got, p_got = labels_of(model_id, loaded, test)
            want, p_want = labels_of(model_id, original, test)
            same = float((got == want).mean())
            prob_diff = float(np.max(np.abs(p_got - p_want))) if p_got is not None else None
            if same < 1:
                raise SystemExit(f"{model_id}: the saved model gives other groups than src/kmeans_gmm for {1 - same:.2%}")
            test_scores = scores(loaded, test, got)
            base = BASELINES[model_id]().fit(train)
            base_scores = scores(base, test, labels_of(model_id, base, test)[0])

            k = 3
            train_labels = labels_of(model_id, loaded, train)[0]
            prof = profile(raw, train, train_labels, k)
            names = name_groups(prof)
            numbers = {names[g]: g + 1 for g in range(k)}
            if numbers != REPORTED_NUMBERS[model_id]:
                raise SystemExit(f"{model_id}: the groups are numbered {numbers}, decisions.md says {REPORTED_NUMBERS[model_id]}")

            row = test.iloc[[0]]
            loaded.predict(row)
            t0 = time.perf_counter()
            for _ in range(20):
                loaded.predict(row)
            single_ms = (time.perf_counter() - t0) / 20 * 1000

            rep = REPORTED_TEST[model_id]
            print(f"{model_id}: same group as src/kmeans_gmm for {same:.1%} of {len(test):,} test bookings"
                  + (f", largest probability difference {prob_diff:.1e}" if prob_diff is not None else "")
                  + f"\n   test silhouette {test_scores['Silhouette']:.5f} (report {rep['Silhouette']}), "
                  f"Davies-Bouldin {test_scores['DaviesBouldin']:.5f} (report {rep['DaviesBouldin']}), "
                  f"negative {test_scores['NegativePct']:.2f}% (report {rep['NegativePct']}%)"
                  f"\n   baseline silhouette {base_scores['Silhouette']:.5f}; groups: "
                  + ", ".join(f"{g + 1} = {GROUPS[names[g]]} ({prof[g]['share']:.0%})" for g in range(k)))

            m = loaded["model"]
            if model_id == "kmeans":
                info = {"name": "K-Means", "family": "centroid", "visual": "centers",
                        "summary": "Puts each booking in the group whose centre is closest",
                        "params": {"n_clusters": 3, "n_init": 10, "init": "k-means++", "random_state": SEED},
                        "selection": "K compared from 2 to 12 on validation bookings (silhouette, Davies-Bouldin, "
                                     "stability across seeds), then preprocessing and feature checks at K = 3 "
                                     "(notebooks 05-09); test set not used",
                        "baseline": {"label": "Default K-Means (8 groups)", **base_scores}}
            else:
                info = {"name": "Gaussian mixture (GMM)", "family": "mixture", "visual": "probabilities",
                        "summary": "Gives each booking a probability of belonging to each group",
                        "params": {"n_components": 3, "covariance_type": "spherical", "reg_covar": 0.1, "n_init": 3,
                                   "random_state": SEED},
                        "selection": "Staged search over components, covariance type and regularisation on "
                                     "validation bookings (notebooks 13-14); test set not used",
                        "baseline": {"label": "Default GMM (3 components, full covariance)", **base_scores}}
            registry.append({
                "id": model_id, "task": "clustering", "variant": "Tuned", "file": path.name,
                "file_mb": round(path.stat().st_size / 1e6, 2), **info,
                "groups": [{"number": g + 1, "key": names[g], "name": GROUPS[names[g]], **prof[g]} for g in range(k)],
                "test": test_scores, "test_rows": int(len(test)), "reported_test": rep,
                "training_rows": int(len(train)), "training_time_s": round(seconds, 2),
                "inputs_transformed": int(loaded["preprocess"].transform(test.iloc[[0]]).shape[1]),
                "verified": {"against": "general clustering/src/kmeans_gmm (same settings, fitted in this export)",
                             "same_share": same, "max_probability_difference": prob_diff},
                "single_prediction_ms": round(single_ms, 1), "sklearn_version": sklearn.__version__,
                "converged": bool(getattr(m, "converged_", True)),
                "exported_at": f"{datetime.now():%Y-%m-%d %H:%M}",
            })

    raw_train = raw.loc[train.index]
    (OUT / "input_schema.json").write_text(json.dumps(input_schema(raw_train), indent=2), encoding="utf-8")
    np.save(OUT / "training_rows.npy", np.unique(fingerprints(train)))
    path = OUT / "registry.json"  # other clustering models (clustering/export.py) keep their entries
    others = [m for m in json.loads(path.read_text(encoding="utf-8")) if m["id"] not in builders()] if path.exists() else []
    path.write_text(json.dumps(registry + others, indent=2), encoding="utf-8")
    print(f"Saved to {OUT.relative_to(PROJECT)}: kmeans.joblib, gmm.joblib, input_schema.json, training_rows.npy, registry.json")


if __name__ == "__main__":
    main()
