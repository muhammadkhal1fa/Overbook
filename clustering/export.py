"""Save Abdallah's tuned DBSCAN and agglomerative clustering for the app (application/models/clustering/).

    python clustering/export.py        (from the repository root, or: python application/main.py export --task clustering)

His code (src/clustering) cleans H2, splits it 70/15/15, fits the preprocessing on the training bookings and then runs
each algorithm directly on the 12,140 test bookings (fit_predict). Neither algorithm can group a booking it was not run
on, so the app keeps those test bookings with their groups and gives new bookings a group by a rule
(application/backend/tasks/clustering/assigners.py):

  dbscan.joblib           preprocessing + DBSCAN's own rule (within eps = 1.75 of a core booking, else noise)
  agglomerative.joblib    preprocessing + the group of most of the 15 nearest test bookings
  <id>_rows.npy           fingerprints of the test bookings each model was run on
  registry.json           the entries for these two models are replaced; K-Means and GMM are kept

The script stops if his numbers or his groups are not reproduced.
"""
import io
import json
import pickle
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", category=FutureWarning)
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))                       # his package: src.clustering
sys.path.insert(0, str(PROJECT / "application"))    # the app's copies: backend.tasks.clustering
from src.clustering import pipeline as his  # noqa: E402
from src.clustering.cleaning import load_clean  # noqa: E402
from backend.tasks.clustering import assigners, features  # noqa: E402

OUT = PROJECT / "application" / "models" / "clustering"
DATA = PROJECT / "data" / "H2.csv"
NEIGHBOURS = 15
REPORTED = pd.read_csv(HERE / "outputs" / "clustering_results.csv")  # his results table
TUNED = {"dbscan": {"eps": 1.75, "min_samples": 50}, "agglomerative": {"n_clusters": 2, "linkage": "ward"}}
NAMES = {  # by the adults in each group: his groups split mostly by the number of adults
    "dbscan": {1: ("solo", "Solo travellers", "Solo"), 2: ("two", "Two adults", "2 adults"),
               3: ("three", "Three adults", "3 adults")},
    "agglomerative": {1: ("solo", "Solo travellers", "Solo"), 2: ("two", "Two or more adults", "2+ adults")},
}
NOISE = ("noise", "Fits no group (noise)", "Noise")


def scores(Z, labels, noise=None):
    keep = labels != noise if noise is not None else np.ones(len(labels), bool)
    out = {"Silhouette": float(silhouette_score(Z[keep], labels[keep])),
           "DaviesBouldin": float(davies_bouldin_score(Z[keep], labels[keep]))}
    if noise is not None:
        out["NoisePct"] = float(100 * (~keep).mean())
    return out


def reported(model, stage):
    r = REPORTED[(REPORTED.model == model) & (REPORTED.stage == stage) & (REPORTED.data == "test")].iloc[0]
    return {"Silhouette": float(r.silhouette), "DaviesBouldin": float(r.davies_bouldin), "groups": int(r.clusters),
            "NoisePct": float(r.noise_pct)}


def profile(raw, inputs, labels, k):
    adr = pd.to_numeric(raw.loc[inputs.index, "ADR"], errors="coerce")
    canceled = pd.to_numeric(raw.loc[inputs.index, "IsCanceled"], errors="coerce")
    rows = []
    for g in range(k):
        m = labels == g
        x = inputs[m]
        rows.append({
            "bookings": int(m.sum()), "share": float(m.mean()),
            "lead_median": float(x.LeadTime.median()), "nights_median": float(x.TotalNights.median()),
            "adults_mean": float(x.Adults.mean()), "kids_pct": float(100 * x.HasKids.mean()),
            "requests_pct": float(100 * (x.TotalOfSpecialRequests > 0).mean()),
            "online_ta_pct": float(100 * (x.MarketSegment == "Online TA").mean()),
            "repeated_pct": float(100 * x.IsRepeatedGuest.mean()), "weekend_pct": float(x.WeekendNightPct.mean()),
            "top_segment": str(x.MarketSegment.mode()[0]), "top_meal": str(x.Meal.mode()[0]),
            "canceled_pct": float(100 * canceled[m].mean()), "adr_mean": float(adr[m][adr[m] > 0].mean()),
            "adults_mode": int(x.Adults.mode()[0]), "adults_mode_share": float((x.Adults == x.Adults.mode()[0]).mean()),
        })
    return rows


def main():
    # His cleaning and split, and the app's cleaning of the same file: the same bookings and the same 14 inputs
    x, _ = load_clean(DATA)
    split = his.split_rows(x)
    raw = pd.read_csv(DATA, dtype="string", keep_default_na=False)
    inputs = features.clean_booking_inputs(raw)
    assert list(x.columns) == features.INPUT_COLUMNS and x.index.equals(inputs.index), "the cleanings differ"
    pd.testing.assert_frame_equal(x.astype({"HasKids": bool}), inputs, check_dtype=False)
    train, test = inputs[split == "train"], inputs[split == "test"]
    print(f"Cleaning: the app gives the same {len(inputs):,} bookings and 14 inputs as his cleaning.py; "
          f"{len(train):,} training / {len(test):,} test bookings")

    # His preprocessing, fitted on the training bookings, with its weekend function taken from the app's module
    original = his.build_preprocessor().fit(x[split == "train"])
    pre = his.build_preprocessor().set_params(weekend__func=assigners.to_fraction).fit(train)
    Z = pre.transform(test)
    assert np.allclose(Z, original.transform(x[split == "test"])), "the preprocessing differs"

    registry_path = OUT / "registry.json"
    registry = [m for m in json.loads(registry_path.read_text(encoding="utf-8")) if m["id"] not in TUNED] \
        if registry_path.exists() else []
    fingerprints = np.unique(pd.util.hash_pandas_object(test.reset_index(drop=True), index=False).to_numpy())

    for model_id, params in TUNED.items():
        is_db = model_id == "dbscan"
        start = time.perf_counter()
        fitted = (DBSCAN(**params) if is_db else AgglomerativeClustering(**params)).fit(Z)
        his_labels = fitted.labels_
        if is_db:
            rule = assigners.NearestCore(eps=params["eps"]).fit(Z, his_labels, fitted.core_sample_indices_)
            k = rule.noise_label
            his_labels = np.where(his_labels == -1, k, his_labels)  # noise as the last group
        else:
            rule = KNeighborsClassifier(n_neighbors=NEIGHBOURS).fit(Z, his_labels)
            k = int(his_labels.max()) + 1
        seconds = time.perf_counter() - start
        model = Pipeline([("preprocess", pre), ("model", rule)])

        buf = io.BytesIO()
        pickle.dump(model, buf)
        if b"src.clustering" in buf.getvalue():
            raise SystemExit(f"{model_id}: the saved model still refers to src.clustering")
        path = OUT / f"{model_id}.joblib"
        joblib.dump(model, path, compress=3)
        loaded = joblib.load(path)

        got = loaded.predict(test)
        same = float((got == his_labels).mean())
        if same < 0.995:
            raise SystemExit(f"{model_id}: the rule gives his test bookings other groups for {1 - same:.2%}")
        test_scores = scores(Z, his_labels, k if is_db else None)
        rep = reported("DBSCAN" if is_db else "Agglomerative", "tuned")
        for key in ("Silhouette", "DaviesBouldin"):
            if abs(test_scores[key] - rep[key]) > 1e-9:
                raise SystemExit(f"{model_id}: test {key} {test_scores[key]:.6f}, his results say {rep[key]:.6f}")
        base_labels = (DBSCAN() if is_db else AgglomerativeClustering()).fit_predict(Z)
        base = scores(Z, base_labels, -1 if is_db else None)
        base_groups = len(set(base_labels) - {-1})

        prof = profile(raw, test, his_labels, k + (1 if is_db else 0))
        groups = []
        for g in range(k):
            adults = prof[g]["adults_mode"]
            if adults not in NAMES[model_id]:
                raise SystemExit(f"{model_id}: group {g + 1} is mostly {adults} adults; no name for that")
            key, name, short = NAMES[model_id][adults]
            groups.append({"number": g + 1, "key": key, "name": name, "short": short, **prof[g]})
        if is_db:
            groups.append({"number": k + 1, "key": NOISE[0], "name": NOISE[1], "short": NOISE[2], "noise": True, **prof[k]})
        if len({gr["key"] for gr in groups}) != len(groups):
            raise SystemExit(f"{model_id}: two groups got the same name")

        row = test.iloc[[0]]
        loaded.predict(row)
        t0 = time.perf_counter()
        for _ in range(20):
            loaded.predict(row)
        single_ms = (time.perf_counter() - t0) / 20 * 1000

        print(f"{model_id}: test silhouette {test_scores['Silhouette']:.5f}, Davies-Bouldin {test_scores['DaviesBouldin']:.5f} "
              f"(his results: {rep['Silhouette']:.5f}, {rep['DaviesBouldin']:.5f}); the rule gives {same:.2%} of his "
              f"test bookings his group\n   groups: " + ", ".join(
                  f"{gr['number']} = {gr['name']} ({gr['share']:.0%}, {gr['adults_mode_share']:.0%} have {gr['adults_mode']} adults)"
                  for gr in groups))

        if is_db:
            info = {"name": "DBSCAN", "family": "density", "visual": "radius",
                    "summary": "Groups bookings that sit in dense crowds; lone bookings fit no group",
                    "params": {"eps": params["eps"], "min_samples": params["min_samples"]},
                    "selection": "eps 0.5-2.0 and min_samples 5-100 tried on validation bookings; kept the highest "
                                 "silhouette with 2-15 groups, at most 20% noise and no group over 90%",
                    "baseline": {"label": f"Default DBSCAN ({base_groups} groups, {base['NoisePct']:.0f}% noise)", **base},
                    "how": f"DBSCAN's own rule: a booking within {params['eps']} of a core booking of a group joins "
                           f"it; further from every core booking, it fits no group.",
                    "live_label": "Distance to each group's nearest core booking"}
        else:
            info = {"name": "Agglomerative", "family": "hierarchy", "visual": "votes",
                    "summary": "Merges the closest bookings step by step until two groups are left",
                    "params": {"n_clusters": params["n_clusters"], "linkage": params["linkage"],
                               "new_bookings": f"{NEIGHBOURS} nearest"},
                    "selection": "2-10 groups with ward, average and complete linkage tried on validation bookings; "
                                 "kept the highest silhouette with no group over 90% (same as the default)",
                    "baseline": {"label": f"Default agglomerative ({base_groups} groups, ward)", **base},
                    "how": f"Agglomerative clustering cannot place a new booking, so it takes the group most of its "
                           f"{NEIGHBOURS} nearest test bookings are in.",
                    "live_label": f"Share of the {NEIGHBOURS} nearest bookings in each group"}
        rows_file = f"{model_id}_rows.npy"
        np.save(OUT / rows_file, fingerprints)
        registry.append({
            "id": model_id, "task": "clustering", "variant": "Tuned", "file": path.name,
            "file_mb": round(path.stat().st_size / 1e6, 2), **info, "groups": groups,
            "test": test_scores, "test_rows": int(len(test)), "reported_test": rep,
            "training_rows": int(len(test)), "training_time_s": round(seconds, 2),
            "fitted_label": "Bookings it was run on", "fitted_note": "his test set",
            "seen_label": "Bookings it was run on", "fitted_rows_file": rows_file,
            "inputs_transformed": int(Z.shape[1]),
            "verified": {"against": "clustering/src/clustering (same settings, run in this export)",
                         "source": "Abdallah's code (clustering)", "same_share": same},
            "single_prediction_ms": round(single_ms, 1), "sklearn_version": sklearn.__version__,
            "exported_at": f"{datetime.now():%Y-%m-%d %H:%M}",
        })

    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(f"Saved to {OUT.relative_to(PROJECT)}: dbscan.joblib, agglomerative.joblib, their _rows.npy, registry.json")


if __name__ == "__main__":
    main()
