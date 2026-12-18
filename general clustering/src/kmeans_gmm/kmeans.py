"""Reproducible K-Means fits using the shared booking inputs."""

from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_samples
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .preprocessing import make_preprocessor


# Both training scripts, the demo and experiments call this. The input is the cleaned table.
# Return one split name for each original row index.
def booking_split(inputs: pd.DataFrame, *, seed: int = 42) -> pd.Series:
    """Split distinct cleaned input patterns roughly 70/15/15, retaining repeats.

    Build this once on the baseline inputs, before trying feature variants.
    Reuse the returned row assignments across runs.
    """
    if not inputs.index.is_unique or inputs.isna().any().any():
        raise ValueError("Expected cleaned bookings with unique row indices and no missing values")
    # Give identical bookings the same pattern number, starting at zero.
    pattern = inputs.groupby(list(inputs.columns), sort=True).ngroup()
    # pattern has one ID per booking. pattern_ids lists each distinct ID once.
    pattern_ids = np.arange(pattern.nunique())

    # Split the pattern numbers, so copies of a booking always stay together.
    # held contains the 30% reserved for later. The underscore discards the training ID list.
    _, held = train_test_split(pattern_ids, test_size=0.30, random_state=seed)
    # Sorting reproduces the original grouped split before the second shuffle.
    validation, test = train_test_split(sorted(held), test_size=0.50, random_state=seed + 1)

    # Start every row in training. Change only the rows whose IDs were reserved.
    split = pd.Series("train", index=inputs.index, name="split")
    split[pattern.isin(validation)] = "validation"
    split[pattern.isin(test)] = "test"
    return split


# run_kmeans.train and the notebooks call this. Join preprocessing.make_preprocessor and KMeans.
# The caller must still call fit on the returned pipeline.
def make_kmeans_pipeline(*, seed: int = 42, preprocessing=None, **settings) -> Pipeline:
    """Keep sklearn defaults for the baseline and allow explicit tuning later."""
    # preprocessing holds optional feature choices. settings holds KMeans options such as
    # n_clusters.
    if preprocessing is None:
        preprocessing = {}
    return Pipeline(
        [
            ("preprocess", make_preprocessor(**preprocessing)),
            ("model", KMeans(random_state=seed, **settings)),
        ]
    )


# Notebook 12 calls this with a fitted K-Means pipeline. Return the closest two groups, their
# relative distance gap and an optional close-call flag for each booking.
def assignment_details(
    pipeline: Pipeline, inputs: pd.DataFrame, *, gap_threshold: float | None = None
) -> pd.DataFrame:
    """Report the two closest centers using the one-based group IDs in the notebooks.

    The relative distance gap is zero for ties. It is not a probability.
    Choose the optional review threshold on training inputs for this fitted pipeline.
    """
    if gap_threshold is not None and not 0 <= gap_threshold <= 1:
        raise ValueError("gap_threshold must be between 0 and 1")
    # Here transform runs through K-Means too. Each column gives the distance to one center.
    distances = np.asarray(pipeline.transform(inputs))
    if distances.shape[1] < 2:
        raise ValueError("At least two centers are required to compare distances")
    # Sort each booking's distances and keep the two closest center IDs.
    nearest = np.argsort(distances, axis=1, kind="stable")
    # rows selects every booking. nearest gives the column numbers of its closest centers.
    rows = np.arange(len(inputs))
    first = distances[rows, nearest[:, 0]]
    second = distances[rows, nearest[:, 1]]
    # A tie at zero distance also has a gap of zero.
    gap = np.zeros_like(second)
    # Divide only where the distance to the second center is positive. A small gap means a close
    # call.
    positive = second > 0
    gap[positive] = (second[positive] - first[positive]) / second[positive]
    result = pd.DataFrame(
        {
            "Group": nearest[:, 0] + 1,
            "SecondCenter": nearest[:, 1] + 1,
            "RelativeGap": gap,
        },
        index=inputs.index,
    )
    if gap_threshold is not None:
        result["CloseCall"] = gap <= gap_threshold
    return result


# Notebook 06 calls this with cleaned training and validation rows. Call make_preprocessor once,
# then fit KMeans for each K and seed. Return run scores, seed comparisons and predictions.
def compare_cluster_counts(
    train, validation, *, k_values=range(2, 13), seeds=(42, 43, 44), n_init=10
):
    """Compare K on one fixed split of cleaned rows. Never pass final test rows.

    Fit the common transformation once because only K and the seed change.
    Return one row per fit, pairwise stability and indexed validation labels.
    """
    if not train.index.intersection(validation.index).empty:
        raise ValueError("Training and validation rows must be disjoint")
    # Learn scales and category labels once using only training rows.
    seeds = list(seeds)
    if len(set(seeds)) < 2:
        raise ValueError("Stability needs at least two different seeds")
    prep = make_preprocessor()
    # X_train and X_val use the same columns. Only X_train supplies the scaling statistics.
    X_train = prep.fit_transform(train)
    X_val = prep.transform(validation)
    # runs holds one row per fit. pairs holds one ARI per seed pair. predictions uses (K, seed)
    # as the key.
    runs = []
    pairs = []
    predictions = {}
    with threadpool_limits(limits=1), config_context(working_memory=128):
        for k in k_values:
            for seed in seeds:
                model = KMeans(n_clusters=k, init="k-means++", n_init=n_init, random_state=seed)
                start = perf_counter()
                model.fit(X_train)
                seconds = perf_counter() - start

                # labels uses IDs starting at 0. The notebook displays IDs starting at 1.
                labels = model.predict(X_val)
                predictions[k, seed] = pd.Series(labels + 1, index=validation.index, name="Group")
                # sizes counts bookings in each validation group, including any empty group.
                sizes = np.bincount(labels, minlength=k)
                if sizes.min() == 0:
                    raise ValueError("A candidate has an empty validation group")

                # Each booking gets its own silhouette. Negative values suggest overlap.
                scores = silhouette_samples(X_val, labels)
                runs.append(
                    {
                        "K": k,
                        "Seed": seed,
                        "Silhouette": scores.mean(),
                        "DB": davies_bouldin_score(X_val, labels),
                        "Inertia": model.inertia_,  # Training distance to the assigned centers, squared and summed
                        "Negative %": 100 * (scores < 0).mean(),
                        "Smallest %": 100 * sizes.min() / len(labels),
                        "Largest %": 100 * sizes.max() / len(labels),
                        "Iterations": model.n_iter_,
                        "Fit seconds": seconds,
                    }
                )

            # For the same K, check whether different seeds group the same bookings together.
            for a, b in combinations(seeds, 2):
                ari = adjusted_rand_score(predictions[k, a], predictions[k, b])
                pairs.append({"K": k, "Seed A": a, "Seed B": b, "ARI": ari})

    return pd.DataFrame(runs), pd.DataFrame(pairs), predictions
