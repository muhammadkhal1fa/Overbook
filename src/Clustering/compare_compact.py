"""Compare fixed three-group models on the original validation bookings."""

from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits

from .cleaning import clean_booking_inputs
from .gmm import selected_gmm
from .kmeans import booking_split
from .preprocessing import make_preprocessor
from .run_gmm import DATA, MODEL


def compare():
    raw = pd.read_csv(DATA, dtype="string", keep_default_na=False)
    bookings = clean_booking_inputs(raw)
    split = booking_split(bookings)
    train = bookings[split == "train"]
    valid = bookings[split == "validation"]
    prep = make_preprocessor()
    full_train = prep.fit_transform(train)
    full_valid = prep.transform(valid)
    requests = ["LeadTime", "TotalNights", "Adults", "TotalOfSpecialRequests"]

    # Reuse the same eligible rows. The main cleaning rules already excluded
    # four missing child counts, so the median imputer is a safeguard here.
    def party(frame):
        return pd.DataFrame({
            "LeadTime": np.sqrt(frame.LeadTime),
            "TotalNights": np.log1p(frame.TotalNights),
            "Adults": frame.Adults,
            "Children": pd.to_numeric(raw.loc[frame.index, "Children"].replace("NA", np.nan)),
        })

    a, b = party(train), party(valid)
    for cols, scaler in [(["LeadTime", "TotalNights"], RobustScaler()),
                         (["Adults"], StandardScaler()), (["Children"], SimpleImputer(strategy="median"))]:
        a[cols] = scaler.fit_transform(a[cols])
        b[cols] = scaler.transform(b[cols])
    for frame in (a, b):
        frame["Children"] = np.log1p(frame["Children"].astype(float))
    spaces = {"Original": (full_train, full_valid),
              "Requests": (full_train[requests], full_valid[requests]),
              "Children": (a, b)}
    results, profiles = [], []
    reference = {}
    for space, (x, y) in spaces.items():
        matches = pd.MultiIndex.from_frame(y).isin(pd.MultiIndex.from_frame(x)).sum()
        for name in ["K-Means", "GMM"]:
            runs = []
            for seed in [42, 43, 44]:
                if name == "K-Means":
                    model = KMeans(n_clusters=3, n_init=10, random_state=seed)
                else:
                    model = selected_gmm()["model"].set_params(random_state=seed)
                start = perf_counter()
                model.fit(x)
                if seed == 42:
                    fit42 = perf_counter() - start
                if name == "GMM" and not model.converged_:
                    raise ValueError("GMM failed to converge")
                runs.append(model.predict(y))
            labels = runs[0]
            if space == "Original":
                reference[name] = labels
            common = silhouette_score(full_valid, labels)
            results.append({
                "Space": space, "Model": name,
                "OwnSil": common if space == "Original" else silhouette_score(y, labels),
                "CommonSil": common, "OwnDB": davies_bouldin_score(y, labels),
                "CommonDB": davies_bouldin_score(full_valid, labels),
                "SeedARI": np.mean([adjusted_rand_score(i, j) for i, j in combinations(runs, 2)]),
                "OriginalARI": adjusted_rand_score(reference[name], labels),
                "Matches": matches, "FitSeconds": fit42,
            })
            for group in range(3):
                rows = valid[labels == group]
                profiles.append([space, name, group + 1, len(rows), rows.LeadTime.median(),
                                 rows.TotalNights.median(), rows.Adults.median(),
                                 100 * rows.TotalOfSpecialRequests.gt(0).mean(),
                                 100 * rows.HasKids.mean()])
    return pd.DataFrame(results), pd.DataFrame(profiles, columns=[
        "Space", "Model", "Group", "Rows", "Lead", "Nights", "Adults", "RequestPct", "KidsPct"])


def run():
    with threadpool_limits(limits=1), config_context(working_memory=96):
        return compare()


if __name__ == "__main__":
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    for name, table in zip(["scores", "profiles"], run()):
        print(table.round(5).to_string(index=False))
        table.to_csv(MODEL.parent / f"compact_{name}.csv", index=False)
