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


def make_gmm_pipeline(*, n_components=3, seed=42, **settings):
    """Start with three components for comparison with the selected K-Means fit."""
    model = GaussianMixture(n_components=n_components, random_state=seed, **settings)
    return Pipeline([
        ("preprocess", make_preprocessor()),
        ("model", model),
    ])


def selected_gmm():
    """Notebook 14 chose three groups on validation bookings."""
    # Spherical gives each group one variance. reg_covar prevents tiny variances.
    # Each of the three starts fits a complete mixture. Keep the best likelihood.
    return make_gmm_pipeline(
        n_components=3, covariance_type="spherical", reg_covar=0.1, n_init=3, seed=42
    )


def evaluate_gmm(X_train, X_valid, settings, seeds):
    """Fit one configuration for several seeds on already transformed inputs."""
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
            labels = probabilities.argmax(axis=1)
            assignments.append(labels)
            counts = np.bincount(labels, minlength=model.n_components)

            row = {
                "Seed": seed,
                "Converged": model.converged_,
                "FitSeconds": seconds,
                "SmallestPct": 100 * counts.min() / len(labels),
                "LargestPct": 100 * counts.max() / len(labels),
                "Below80Pct": 100 * (probabilities.max(axis=1) < 0.8).mean(),
                "LogLikelihood": model.score(X_valid),
                "Silhouette": np.nan,
                "DB": np.nan,
                "NegativePct": np.nan,
            }
            # Separation scores need at least two occupied groups.
            occupied = np.count_nonzero(counts)
            if 1 < occupied < len(labels):
                scores = silhouette_samples(X_valid, labels)
                row["Silhouette"] = scores.mean()
                row["DB"] = davies_bouldin_score(X_valid, labels)
                row["NegativePct"] = 100 * (scores < 0).mean()
            rows.append(row)

    agreements = [adjusted_rand_score(a, b) for a, b in combinations(assignments, 2)]
    return pd.DataFrame(rows), np.mean(agreements)
