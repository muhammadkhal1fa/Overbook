"""Run with python -m src.Clustering.compare_pca from the project root."""

from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits

from .gmm import selected_gmm
from .kmeans import booking_split
from .preprocessing import make_preprocessor
from .run_gmm import DATA, MODEL, read_bookings


def compare():
    bookings = read_bookings(DATA)
    split = booking_split(bookings)
    prep = make_preprocessor()
    train = prep.fit_transform(bookings[split == "train"])
    valid = prep.transform(bookings[split == "validation"])
    print(f"Training {len(train):,}, validation {len(valid):,}")

    # A single training fit gives the same axes for both plots and both thresholds.
    pca = PCA(svd_solver="full").fit(train)
    cumulative = pca.explained_variance_ratio_.cumsum()
    train_pc = pca.transform(train)
    valid_pc = pca.transform(valid)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"preprocess": prep, "pca": pca}, MODEL.parent / "pca_display.joblib")
    spaces = {"Original": (train, valid, 1.0)}
    for threshold in (0.90, 0.95):
        n = np.searchsorted(cumulative, threshold) + 1
        spaces[f"PCA {threshold:.0%}"] = (train_pc[:, :n], valid_pc[:, :n], cumulative[n-1])

    rows = []
    original = {}
    for space, (x, y, variance) in spaces.items():
        models = {
            "K-Means": KMeans(n_clusters=3, n_init=10, random_state=42),
            "GMM": selected_gmm()["model"],
        }
        for name, model in models.items():
            start = perf_counter()
            model.fit(x)
            seconds = perf_counter() - start
            if name == "GMM" and not model.converged_:
                raise RuntimeError("GMM did not converge")
            labels = model.predict(y)
            if space == "Original":
                original[name] = labels
            # Keep distances comparable even when the model uses fewer dimensions.
            common = silhouette_score(valid, labels)
            own = common if space == "Original" else silhouette_score(y, labels)
            rows.append({
                "Model": name, "Space": space, "Dims": x.shape[1],
                "Variance %": 100 * variance, "Common Sil": common,
                "Common DB": davies_bouldin_score(valid, labels),
                "Own Sil": own, "ARI vs original": adjusted_rand_score(original[name], labels),
                "Fit seconds": seconds,
            })

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True)
    for ax, (name, labels) in zip(axes, original.items()):
        for group, color in enumerate(["#146594", "#ce6419", "#108060"]):
            points = valid_pc[labels == group, :2]
            ax.scatter(*points.T, s=5, alpha=0.3, color=color, label=str(group + 1))
        ax.set_title(name)
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.2%})")
        ax.legend(title="Group", markerscale=3)
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.2%})")
    fig.suptitle(f"Original models on validation bookings | Two axes show {cumulative[1]:.2%} of training variance")
    fig.tight_layout()
    return pd.DataFrame(rows), fig


def run():
    with threadpool_limits(limits=1), config_context(working_memory=96):
        return compare()


if __name__ == "__main__":
    results, figure = run()
    print(results.round(5).to_string(index=False))
    results.to_csv(MODEL.parent / "pca_comparison.csv", index=False)
    figure.savefig(MODEL.parent / "pca_groups.png", dpi=160)
    print("Saved the table, plot and fitted display transformations in", MODEL.parent)
