"""Reproducible K-Means fits using the shared booking inputs."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_samples
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, PredefinedSplit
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
    groups = inputs.groupby(list(inputs.columns), sort=True, observed=True).ngroup()
    reserve = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    _, held = next(reserve.split(inputs, groups=groups))
    divide = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    validation, test = next(divide.split(inputs.iloc[held], groups=groups.iloc[held]))
    split = pd.Series("train", index=inputs.index, name="split")
    split.iloc[held[validation]] = "validation"
    split.iloc[held[test]] = "test"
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
    gap = np.divide(second - first, second, out=np.zeros_like(second), where=second > 0)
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
    X = pd.concat([X_train, X_val], axis=0)
    fold = PredefinedSplit(np.r_[np.full(len(train), -1), np.zeros(len(validation), dtype=int)])
    predictions = {}

    def measure(estimator, held_out):
        # GridSearchCV runs serially so we can retain each assignment for ARI.
        if not held_out.index.equals(validation.index):
            raise ValueError("Unexpected validation row order")
        labels = estimator.predict(held_out)
        predictions[estimator.n_clusters, estimator.random_state] = pd.Series(
            labels + 1, index=held_out.index, name="Group"
        )
        sizes = np.bincount(labels, minlength=estimator.n_clusters)
        if sizes.min() == 0:
            raise ValueError("A candidate has an empty validation group")
        scores = silhouette_samples(held_out, labels)
        return {
            "silhouette": scores.mean(),
            "neg_db": -davies_bouldin_score(held_out, labels),
            "neg_inertia": -estimator.inertia_,
            "negative_pct": 100 * (scores < 0).mean(),
            "min_pct": 100 * sizes.min() / len(labels),
            "max_pct": 100 * sizes.max() / len(labels),
            "iterations": estimator.n_iter_,
        }

    # A single fixed validation fold. No automatic refit on validation rows.
    search = GridSearchCV(
        KMeans(init="k-means++", n_init=n_init, algorithm="lloyd", max_iter=300, tol=1e-4),
        {"n_clusters": ks, "random_state": repeats},
        cv=fold, scoring=measure, refit=False, n_jobs=1, error_score="raise",
    )
    with threadpool_limits(limits=1), config_context(working_memory=128):
        search.fit(X)
    results = pd.DataFrame(search.cv_results_)
    runs = pd.DataFrame({
        "K": results.param_n_clusters.astype(int),
        "Seed": results.param_random_state.astype(int),
        "Silhouette": results.mean_test_silhouette,
        "DB": -results.mean_test_neg_db,
        "Inertia": -results.mean_test_neg_inertia,
        "Negative %": results.mean_test_negative_pct,
        "Smallest %": results.mean_test_min_pct,
        "Largest %": results.mean_test_max_pct,
        "Iterations": results.mean_test_iterations.astype(int),
        "Fit seconds": results.mean_fit_time,
    })
    pairs = pd.DataFrame([
        (k, a, b, adjusted_rand_score(predictions[k, a], predictions[k, b]))
        for k in ks for a, b in combinations(repeats, 2)
    ], columns=["K", "Seed A", "Seed B", "ARI"])
    return runs, pairs, predictions
