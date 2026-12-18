"""Compare fixed three-group models on the original validation bookings."""

from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits

from .cleaning import clean_booking_inputs
from .gmm import selected_gmm
from .kmeans import booking_split
from .preprocessing import make_preprocessor
from .run_gmm import DATA, MODEL


# run calls this to compare the full inputs and two smaller sets. Clean and split once, build the
# inputs with make_preprocessor and party, then fit both models.
def compare():
    raw = pd.read_csv(DATA, dtype="string", keep_default_na=False)
    bookings = clean_booking_inputs(raw)
    split = booking_split(bookings)
    train = bookings[split == "train"]
    valid = bookings[split == "validation"]
    prep = make_preprocessor()
    full_train = prep.fit_transform(train)
    full_valid = prep.transform(valid)
    # Requests keeps the special request count. The Children option replaces it with the child
    # count.
    requests = ["LeadTime", "TotalNights", "Adults", "TotalOfSpecialRequests"]

    # Use the same rows as the full pipeline. Read the original child counts by row ID.
    # compare calls this for train and validation separately. Use the original row IDs to recover
    # Children and build the four columns for this alternative.
    def party(frame):
        return pd.DataFrame(
            {
                "LeadTime": np.sqrt(frame.LeadTime),
                "TotalNights": np.log1p(frame.TotalNights),
                "Adults": frame.Adults,
                "Children": pd.to_numeric(raw.loc[frame.index, "Children"].replace("NA", np.nan)),
            }
        )

    party_train = party(train)
    party_valid = party(valid)

    # Learn the median from training bookings only. H2 already lost four unknown counts.
    median = party_train["Children"].median()
    for frame in (party_train, party_valid):
        frame["Children"] = np.log1p(frame["Children"].fillna(median).astype(float))

    # Robust scaling uses the median and middle 50% for the two skewed features.
    for columns, scaler in [
        (["LeadTime", "TotalNights"], RobustScaler()),
        (["Adults"], StandardScaler()),
    ]:
        party_train[columns] = scaler.fit_transform(party_train[columns])
        party_valid[columns] = scaler.transform(party_valid[columns])

    # Each name maps to a pair of tables with matching training and validation columns.
    spaces = {
        "Original": (full_train, full_valid),
        "Requests": (full_train[requests], full_valid[requests]),
        "Children": (party_train, party_valid),
    }
    results, profiles = [], []
    # Keep the original labels for each model to compare with the reduced versions.
    reference = {}
    for space, (train_features, valid_features) in spaces.items():
        # Fewer columns can turn distinct bookings into identical input patterns.
        train_patterns = pd.MultiIndex.from_frame(train_features)
        valid_patterns = pd.MultiIndex.from_frame(valid_features)
        matches = valid_patterns.isin(train_patterns).sum()
        for name in ["K-Means", "GMM"]:
            # Store one array of validation group IDs for each seed.
            runs = []
            for seed in [42, 43, 44]:
                if name == "K-Means":
                    model = KMeans(n_clusters=3, n_init=10, random_state=seed)
                else:
                    model = selected_gmm()["model"].set_params(random_state=seed)
                start = perf_counter()
                model.fit(train_features)
                if seed == 42:
                    fit42 = perf_counter() - start
                if name == "GMM" and not model.converged_:
                    raise ValueError("GMM failed to converge")
                runs.append(model.predict(valid_features))
            # Report seed 42. Use all three runs to measure stability.
            labels = runs[0]
            if space == "Original":
                reference[name] = labels
            # Compare every grouping on the same 32 columns too.
            common = silhouette_score(full_valid, labels)
            results.append(
                {
                    "Space": space,
                    "Model": name,
                    "OwnSil": common
                    if space == "Original"
                    else silhouette_score(valid_features, labels),
                    "CommonSil": common,
                    "OwnDB": davies_bouldin_score(valid_features, labels),
                    "CommonDB": davies_bouldin_score(full_valid, labels),
                    "SeedARI": np.mean(
                        [adjusted_rand_score(i, j) for i, j in combinations(runs, 2)]
                    ),
                    "OriginalARI": adjusted_rand_score(reference[name], labels),
                    "Matches": matches,
                    "FitSeconds": fit42,
                }
            )
            for group in range(3):
                rows = valid[labels == group]
                profiles.append(
                    [
                        space,
                        name,
                        group + 1,
                        len(rows),
                        rows.LeadTime.median(),
                        rows.TotalNights.median(),
                        rows.Adults.median(),
                        100 * rows.TotalOfSpecialRequests.gt(0).mean(),
                        100 * rows.HasKids.mean(),
                    ]
                )
    return pd.DataFrame(results), pd.DataFrame(
        profiles,
        columns=[
            "Space",
            "Model",
            "Group",
            "Rows",
            "Lead",
            "Nights",
            "Adults",
            "RequestPct",
            "KidsPct",
        ],
    )


# Notebook 18 and the command line call this. Run compare with limited memory and return the
# score and profile tables.
def run():
    with threadpool_limits(limits=1), config_context(working_memory=96):
        return compare()


if __name__ == "__main__":
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    for name, table in zip(["scores", "profiles"], run()):
        print(table.round(5).to_string(index=False))
        table.to_csv(MODEL.parent / f"compact_{name}.csv", index=False)
