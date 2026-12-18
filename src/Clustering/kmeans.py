"""Reproducible K-Means fits using the shared booking inputs."""

from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_samples
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .preprocessing import make_preprocessor


def booking_split(inputs: pd.DataFrame, *, seed: int = 42) -> pd.Series:
    """Split distinct cleaned input patterns roughly 70/15/15, retaining repeats.

    Build this once on the baseline inputs, before trying feature variants.
    Reuse the returned row assignments across runs.
    """
    if not inputs.index.is_unique or inputs.isna().any().any():
        raise ValueError("Expected cleaned bookings with unique row indices and no missing values")
    # Bookings with the same 14 features must stay together.
    groups = inputs.groupby(list(inputs.columns), sort=True, observed=True).ngroup()
    # First reserve 30% of patterns. Split those patterns equally for validation and test.
    first = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train, held = next(first.split(inputs, groups=groups))
    remaining = inputs.iloc[held]
    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    validation, test = next(second.split(remaining, groups=groups.iloc[held]))

    split = pd.Series(index=inputs.index, dtype="str", name="split")
    split.loc[inputs.index[train]] = "train"
    split.loc[remaining.index[validation]] = "validation"
    split.loc[remaining.index[test]] = "test"
    return split


def make_kmeans_pipeline(*, seed: int = 42, preprocessing=None, **settings) -> Pipeline:
    """Keep sklearn defaults for the baseline and allow explicit tuning later."""
    return Pipeline([
        ("preprocess", make_preprocessor(**(preprocessing or {}))),
        ("model", KMeans(random_state=seed, **settings)),
    ])


def assignment_details(
    pipeline: Pipeline, inputs: pd.DataFrame, *, gap_threshold: float | None = None
) -> pd.DataFrame:
    """Report the two closest centers using the one-based group IDs in the notebooks.

    The relative distance gap is zero for ties. It is not a probability.
    Choose the optional review threshold on training inputs for this fitted pipeline.
    """
    if gap_threshold is not None and not 0 <= gap_threshold <= 1:
        raise ValueError("gap_threshold must be between 0 and 1")
    distances = np.asarray(pipeline.transform(inputs))
    if distances.shape[1] < 2:
        raise ValueError("At least two centers are required to compare distances")
    nearest = np.argsort(distances, axis=1, kind="stable")[:, :2]
    first, second = np.take_along_axis(distances, nearest, axis=1).T
    # A tie at zero distance also has a gap of zero.
    gap = np.zeros_like(second)
    positive = second > 0
    gap[positive] = (second[positive] - first[positive]) / second[positive]
    result = pd.DataFrame({
        "Group": nearest[:, 0] + 1,
        "SecondCenter": nearest[:, 1] + 1,
        "RelativeGap": gap,
    }, index=inputs.index)
    if gap_threshold is not None:
        result["CloseCall"] = gap <= gap_threshold
    return result


def compare_cluster_counts(
    train, validation, *, k_values=range(2, 13), seeds=(42, 43, 44), n_init=10
):
    """Compare K on one fixed split of cleaned rows. Never pass final test rows.

    Fit the common transformation once because only K and the seed change.
    Return one row per fit, pairwise stability and indexed validation labels.
    """
    if not train.index.intersection(validation.index).empty:
        raise ValueError("Training and validation rows must be disjoint")
    ks, repeats = list(k_values), list(seeds)
    if not ks or len(set(repeats)) < 2 or len(set(repeats)) != len(repeats):
        raise ValueError("Use at least one K and two or more distinct seeds")
    prep = make_preprocessor()
    X_train = prep.fit_transform(train)
    X_val = prep.transform(validation)
    runs = []
    pairs = []
    predictions = {}
    with threadpool_limits(limits=1), config_context(working_memory=128):
        for k in ks:
            for seed in repeats:
                model = KMeans(n_clusters=k, init="k-means++", n_init=n_init, random_state=seed)
                start = perf_counter()
                model.fit(X_train)
                seconds = perf_counter() - start

                labels = model.predict(X_val)
                predictions[k, seed] = pd.Series(labels + 1, index=validation.index, name="Group")
                sizes = np.bincount(labels, minlength=k)
                if sizes.min() == 0:
                    raise ValueError("A candidate has an empty validation group")

                scores = silhouette_samples(X_val, labels)
                runs.append({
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
                })

            # For the same K, check whether different seeds group the same bookings together.
            for a, b in combinations(repeats, 2):
                ari = adjusted_rand_score(predictions[k, a], predictions[k, b])
                pairs.append({"K": k, "Seed A": a, "Seed B": b, "ARI": ari})

    return pd.DataFrame(runs), pd.DataFrame(pairs), predictions
