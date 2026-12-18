import matplotlib
matplotlib.use("Agg")                      # save to files, no window
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def plot_pca(x, labels, title, path):
    """2-D view of the groups. PCA squeezes the 32 columns into 2, for display only."""
    pca = PCA(n_components=2, random_state=42)
    points = pca.fit_transform(x)
    shown = 100 * pca.explained_variance_ratio_.sum()

    plt.figure(figsize=(8, 6))
    noise = labels == -1
    if noise.any():
        plt.scatter(points[noise, 0], points[noise, 1], s=6, c="#c8c8c8", label=f"Noise ({noise.sum()})")
    for i, group in enumerate(sorted(set(labels[~noise]))):
        rows = labels == group
        plt.scatter(points[rows, 0], points[rows, 1], s=6, alpha=0.6, c=COLORS[i % len(COLORS)], label=f"Group {group + 1} ({rows.sum()})")
    plt.title(f"{title}\nPCA: these 2 components show {shown:.1f}% of the variance", loc="left")
    plt.xlabel("PCA component 1")
    plt.ylabel("PCA component 2")
    plt.legend(markerscale=3, frameon=False)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_dendrogram(x, method, n_clusters, path):
    """Tree of merges. Only the top 30 branches are drawn; the dotted line is where the tree is cut."""
    tree = linkage(x, method=method)
    cut = (tree[-n_clusters, 2] + tree[-n_clusters + 1, 2]) / 2   # height between the last merges kept and removed

    plt.figure(figsize=(10, 5))
    dendrogram(tree, truncate_mode="lastp", p=30, color_threshold=cut, above_threshold_color="#999999")
    plt.axhline(cut, color="#666666", linestyle=":")
    plt.title(f"Dendrogram ({method} linkage, {len(x):,} validation bookings): the dotted cut gives {n_clusters} groups", loc="left")
    plt.xlabel("Branches (number of bookings in brackets)")
    plt.ylabel("Merge distance")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()