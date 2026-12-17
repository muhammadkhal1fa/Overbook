"""Validation-only tuning. Run once per family with the kmeans or gmm argument."""

import argparse
from itertools import combinations
from time import perf_counter

import numpy as np
import optuna
import pandas as pd
from sklearn import config_context
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from .kmeans import booking_split
from .preprocessing import make_preprocessor
from .run_gmm import DATA, read_bookings


OUTPUT = DATA.parents[1] / "reports" / "optuna"
CURRENT = {
    "kmeans": dict(n_clusters=3, init="k-means++", n_init=10, tol=0.0001),
    "gmm": dict(n_components=3, covariance_type="spherical", reg_covar=0.1,
                n_init=3, init_params="kmeans"),
}


def suggest(trial, family):
    if family == "kmeans":
        return dict(
            n_clusters=trial.suggest_int("n_clusters", 2, 12),
            init=trial.suggest_categorical("init", ["k-means++", "random"]),
            n_init=trial.suggest_int("n_init", 5, 30),
            tol=trial.suggest_float("tol", 1e-5, 1e-3, log=True),
        )
    return dict(
        n_components=trial.suggest_int("n_components", 2, 12),
        covariance_type=trial.suggest_categorical(
            "covariance_type", ["full", "diag", "tied", "spherical"]),
        reg_covar=trial.suggest_float("reg_covar", 1e-6, 1.0, log=True),
        n_init=trial.suggest_int("n_init", 1, 10),
        init_params=trial.suggest_categorical("init_params", ["kmeans", "k-means++", "random"]),
    )


def evaluate(family, params, seed, train, valid):
    estimator = KMeans if family == "kmeans" else GaussianMixture
    model = estimator(random_state=seed, **params)
    start = perf_counter()
    model.fit(train)
    seconds = perf_counter() - start
    labels = model.predict(valid)
    k = params.get("n_clusters", params.get("n_components"))
    sizes = np.bincount(labels, minlength=k)
    result = dict(seed=seed, fit_seconds=seconds, smallest=int(sizes.min()),
                  largest=int(sizes.max()), sizes=" ".join(map(str, sizes)),
                  converged=bool(getattr(model, "converged_", True)))
    if result["converged"] and sizes.min() > 0:
        result["silhouette"] = silhouette_score(valid, labels)
        result["db"] = davies_bouldin_score(valid, labels)
    return result, labels


def run(family, checks_only=False):
    bookings = read_bookings(DATA)
    split = booking_split(bookings)
    prep = make_preprocessor()
    train = prep.fit_transform(bookings[split == "train"])
    valid = prep.transform(bookings[split == "validation"])
    assert train.shape == (55111, 32) and valid.shape == (11421, 32)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if checks_only:
        return check_finalists(family, train, valid)
    history = []

    def objective(trial):
        params = suggest(trial, family)
        metrics, _ = evaluate(family, params, 42, train, valid)
        history.append(dict(trial=trial.number, **params, **metrics))
        pd.DataFrame(history).to_csv(OUTPUT / f"{family}_trials.csv", index=False)
        if "silhouette" not in metrics:
            raise optuna.TrialPruned("Nonconvergence or empty validation group")
        return metrics["silhouette"]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.enqueue_trial(CURRENT[family])
    if family == "gmm":
        # Probe above the previous upper limit with everything else held fixed.
        for reg in [0.15, 0.3, 0.6, 1.0]:
            study.enqueue_trial(dict(CURRENT[family], reg_covar=reg))
    study.optimize(objective, n_trials=30)
    print("Best trial", study.best_trial.number, study.best_params, flush=True)
    check_finalists(family, train, valid)


def check_finalists(family, train, valid):
    # Trial zero is already the current choice. Compare it with a distinct challenger.
    trials = pd.read_csv(OUTPUT / f"{family}_trials.csv")
    assert len(trials) == 30
    keys = list(CURRENT[family])
    distinct = trials.drop_duplicates(subset=keys)
    challenger = distinct.iloc[1:].silhouette.idxmax()
    params = trials.loc[challenger, keys].to_dict()
    checks = []
    for choice, number, settings in [("Current", 0, CURRENT[family]), ("Challenger", challenger, params)]:
        labels = []
        for seed in [517, 829, 1237]:
            result, groups = evaluate(family, settings, seed, train, valid)
            labels.append(groups)
            checks.append(dict(choice=choice, trial=int(number), **result))
        ari = np.mean([adjusted_rand_score(a, b) for a, b in combinations(labels, 2)])
        for row in checks[-3:]:
            row["seed_ari"] = ari
    table = pd.DataFrame(checks)
    table.to_csv(OUTPUT / f"{family}_checks.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=CURRENT)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1), config_context(working_memory=96):
        run(args.family, args.checks_only)
