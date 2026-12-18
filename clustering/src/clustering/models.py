import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score

from Overbook.clustering.src.clustering.pipeline import run_preprocessing
from Overbook.clustering.src.clustering.plots import plot_dendrogram, plot_pca


def get_scores(x, labels):
    keep = labels != -1                                 # -1 = DBSCAN noise
    n_clusters = len(set(labels[keep]))
    noise_pct = 100 * (~keep).mean()
    largest_pct = 100 * np.bincount(labels[keep]).max() / len(labels) if keep.any() else 100

    if n_clusters < 2:                                  # silhouette needs at least 2 groups
        return n_clusters, noise_pct, largest_pct, None, None
    score = silhouette_score(x[keep], labels[keep])
    db_score = davies_bouldin_score(x[keep], labels[keep])
    return n_clusters, noise_pct, largest_pct, score, db_score


def is_valid(n_clusters, noise_pct, largest_pct, score):
    
    return score is not None and 2 <= n_clusters <= 15 and noise_pct <= 20 and largest_pct <= 90


def describe_groups(x_raw, y_cancel, labels):

    d = x_raw.assign(group=labels, cancelled=y_cancel) #we add 2 new cols so that we can group them
    profile = d.groupby("group").agg(bookings=("group", "size"), lead_time=("LeadTime", "median"), nights=("TotalNights", "median"), adults=("Adults", "mean"), kids_pct=("HasKids", "mean"), requests=("TotalOfSpecialRequests", "mean"), cancel_pct=("cancelled", "mean"))
    profile[["kids_pct", "cancel_pct"]] *= 100
    print(profile.round(2)) #2 decimals and prints the table


def run_clustering():
    x, y_cancel, split, x_val, x_test = run_preprocessing()
    results = []

    # DBSCAN ----------------
    base_labels = DBSCAN().fit_predict(x_val)           # baseline (eps=0.5, min_samples=5)
    results.append(["DBSCAN", "baseline", "validation", "defaults", *get_scores(x_val, base_labels)])

    highest = -2
    best_eps = None
    best_min_samples = None
    for eps in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 1.75, 2.0]:
        for min_samples in [5, 10, 20, 50, 100]:
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(x_val)
            n_clusters, noise_pct, largest_pct, score, db_score = get_scores(x_val, labels)
            print("DBSCAN", eps, min_samples, n_clusters, round(noise_pct, 1), score, db_score)
            if is_valid(n_clusters, noise_pct, largest_pct, score) and score > highest:
                highest = score
                best_eps = eps
                best_min_samples = min_samples

    #Agglomerative ---------------------
    base_labels = AgglomerativeClustering().fit_predict(x_val)   # baseline: (2 groups, ward)
    results.append(["Agglomerative", "baseline", "validation", "defaults", *get_scores(x_val, base_labels)])

    highest_agg = -2
    best_n_clusters = None
    best_linkage = None
    for n_clusters in range(2, 11):
        for linkage in ["ward", "average", "complete"]:
            labels = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage).fit_predict(x_val)
            groups, noise_pct, largest_pct, score, db_score = get_scores(x_val, labels)
            print("Agglomerative", n_clusters, linkage, round(largest_pct, 1), score, db_score)
            if is_valid(groups, noise_pct, largest_pct, score) and score > highest_agg:
                highest_agg = score
                best_n_clusters = n_clusters
                best_linkage = linkage

    # Tuned on validation, then the test set ONCE ----------------
    db_tuned = DBSCAN(eps=best_eps, min_samples=best_min_samples)
    ag_tuned = AgglomerativeClustering(n_clusters=best_n_clusters, linkage=best_linkage)
    db_setting = f"eps={best_eps}, min_samples={best_min_samples}"
    ag_setting = f"{best_linkage}, {best_n_clusters} groups"


    #building the 
    results.append(["DBSCAN", "tuned", "validation", db_setting, *get_scores(x_val, db_tuned.fit_predict(x_val))])
    results.append(["Agglomerative", "tuned", "validation", ag_setting, *get_scores(x_val, ag_tuned.fit_predict(x_val))])
    results.append(["DBSCAN", "baseline", "test", "defaults", *get_scores(x_test, DBSCAN().fit_predict(x_test))])
    results.append(["DBSCAN", "tuned", "test", db_setting, *get_scores(x_test, db_tuned.fit_predict(x_test))])
    results.append(["Agglomerative", "baseline", "test", "defaults", *get_scores(x_test, AgglomerativeClustering().fit_predict(x_test))])
    results.append(["Agglomerative", "tuned", "test", ag_setting, *get_scores(x_test, ag_tuned.fit_predict(x_test))])

    table = pd.DataFrame(results, columns=["model", "stage", "data", "setting", "clusters", "noise_pct", "largest_pct", "silhouette", "davies_bouldin"])
    print(table.round(3).to_string(index=False))
    table.to_csv("outputs/clustering_results.csv", index=False)

    # ---------------- What the groups mean (test bookings) ----------------
    test_rows = split == "test"
    db_test_labels = db_tuned.fit_predict(x_test)
    ag_test_labels = ag_tuned.fit_predict(x_test)
    print("\nDBSCAN groups:")
    describe_groups(x[test_rows], y_cancel[test_rows], db_test_labels)
    print("\nAgglomerative groups:")
    describe_groups(x[test_rows], y_cancel[test_rows], ag_test_labels)

    # ---------------- Required plots ----------------
    plot_pca(x_test, db_test_labels, f"DBSCAN ({db_setting}), test bookings", "outputs/dbscan_pca.png")
    plot_pca(x_test, ag_test_labels, f"Agglomerative ({ag_setting}), test bookings", "outputs/agglomerative_pca.png")
    plot_dendrogram(x_val, best_linkage, best_n_clusters, "outputs/agglomerative_dendrogram.png")
    print("\nPlots saved in outputs/")