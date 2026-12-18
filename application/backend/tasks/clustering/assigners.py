"""DBSCAN and agglomerative clustering (Abdallah's models, clustering/): the pieces stored inside their saved pipelines.

Neither algorithm can put a new booking in a group: they only label the bookings they were run on. So the app keeps the
bookings his models were run on (his 12,140 test bookings) with the groups they got, and gives new bookings a group
by a fixed rule:

- DBSCAN: its own rule for border bookings. A booking within eps of a core booking joins that core booking's group;
  further than eps from every core booking, it fits no group (noise).
- Agglomerative: the group most of the 15 nearest of those bookings belong to (KNeighborsClassifier).

clustering/export.py checks both rules give his bookings the groups his own code gave them. The functions live here,
in a module the app can import, because a saved pipeline can only be loaded when Python can import what it contains.
"""
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.neighbors import NearestNeighbors


def to_fraction(values):
    """Weekend share of the stay, 0 to 1 (pipeline.py in clustering/src/clustering)."""
    return values / 100


class NearestCore(BaseEstimator):
    """DBSCAN's rule for a new booking: the group of the nearest core booking if it is within eps, else noise.

    transform gives, per group, the distance to that group's nearest core booking; predict gives the group index
    (0-based), or noise_label (= number of groups) for bookings within eps of no core booking.
    """

    def __init__(self, eps=0.5):
        self.eps = eps

    def fit(self, Z, labels, core_indices):
        labels = np.asarray(labels)
        core_indices = np.asarray(core_indices)
        groups = sorted(set(labels[core_indices]) - {-1})
        self.noise_label = len(groups)
        self.cores_ = [np.asarray(Z)[core_indices[labels[core_indices] == g]] for g in groups]
        self.search_ = [NearestNeighbors(n_neighbors=1).fit(c) for c in self.cores_]
        return self

    def transform(self, Z):
        return np.column_stack([s.kneighbors(np.asarray(Z))[0][:, 0] for s in self.search_])

    def predict(self, Z):
        d = self.transform(Z)
        return np.where(d.min(axis=1) <= self.eps, d.argmin(axis=1), self.noise_label)
