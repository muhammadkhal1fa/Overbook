"""Gaussian mixture models using the shared booking preprocessing."""

from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_samples
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .preprocessing import make_preprocessor


# selected_gmm and notebooks 13 to 15 call this. Combine preprocessing.make_preprocessor and
# GaussianMixture. Return the pipeline before fitting it.
def make_gmm_pipeline(*, n_components=3, seed=42, **settings):
    """Start with three components for comparison with the selected K-Means fit."""
    # n_components sets the number of groups. settings contains the remaining mixture options.
    model = GaussianMixture(n_components=n_components, random_state=seed, **settings)
    return Pipeline(
        [
            ("preprocess", make_preprocessor()),
            ("model", model),
        ]
    )


# run_gmm.train, notebook 15 and the comparison scripts call this. Pass the chosen settings to
# make_gmm_pipeline. Comparisons take only the model when inputs are already scaled.
def selected_gmm():
    """Notebook 14 chose three groups on validation bookings."""
    # Spherical gives each group one variance. reg_covar prevents tiny variances.
    # Each of the three starts fits a complete mixture. Keep the best likelihood.
    return make_gmm_pipeline(
        n_components=3,
        covariance_type="spherical",
        reg_covar=0.1,
        n_init=3,
        seed=42,
    )


# Notebook 14 calls this with two numeric matrices, a settings dictionary and seeds. Fit one
# mixture per seed and return a score table plus mean agreement across seeds.
def evaluate_gmm(X_train, X_valid, settings, seeds):
    """Fit one configuration for several seeds on already transformed inputs."""
    # rows collects one score record per seed. assignments keeps label arrays for the ARI
    # comparison.
    rows = []
    assignments = []
    with threadpool_limits(limits=1), config_context(working_memory=96):
        for seed in seeds:
            model = GaussianMixture(random_state=seed, **settings)
            start = perf_counter()
            model.fit(X_train)
            seconds = perf_counter() - start

            # One row per booking, one column per group. Take the largest probability.
            probabilities = model.predict_proba(X_valid)
            # axis 1 goes across one booking's probabilities. The largest value's position is the
            # group ID.
            labels = probabilities.argmax(axis=1)
            assignments.append(labels)
            # counts includes a zero for any component that no validation booking chose.
            counts = np.bincount(labels, minlength=model.n_components)

            # A low maximum means the model divides its support across groups.
            best_probability = probabilities.max(axis=1)
            row = {
                "Seed": seed,
                "Converged": model.converged_,
                "FitSeconds": seconds,
                "SmallestPct": 100 * counts.min() / len(labels),
                "LargestPct": 100 * counts.max() / len(labels),
                "Below80Pct": 100 * (best_probability < 0.8).mean(),
                "LogLikelihood": model.score(X_valid),
                "Silhouette": np.nan,
                "DB": np.nan,
                "NegativePct": np.nan,
            }
            # Separation scores need at least two occupied groups.
            # Leave scores missing if all bookings chose one component or every booking has its
            # own group.
            occupied = np.count_nonzero(counts)
            if 1 < occupied < len(labels):
                scores = silhouette_samples(X_valid, labels)
                row["Silhouette"] = scores.mean()
                row["DB"] = davies_bouldin_score(X_valid, labels)
                row["NegativePct"] = 100 * (scores < 0).mean()
            rows.append(row)

    # ARI checks whether two runs group the same bookings together, even if IDs change.
    agreements = []
    for first, second in combinations(assignments, 2):
        agreements.append(adjusted_rand_score(first, second))
    return pd.DataFrame(rows), np.mean(agreements)
