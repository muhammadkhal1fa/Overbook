"""Run from the project root with python -m src.Clustering.run_kmeans."""

import joblib

from .booking_io import DATA, ROOT, load_for_prediction, read_bookings, run_cli
from .kmeans import booking_split, make_kmeans_pipeline


MODEL = ROOT / "artifacts" / "clustering" / "kmeans.joblib"


def train():
    bookings = read_bookings(DATA)
    split = booking_split(bookings, seed=42)
    training = bookings[split == "train"]

    pipeline = make_kmeans_pipeline(seed=42, n_clusters=3, n_init=10)
    pipeline.fit(training)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL)
    print(f"Trained on {len(training):,} bookings. Saved {MODEL}")


def predict(path=None):
    pipeline, bookings = load_for_prediction(MODEL, path)

    # The notebooks number groups from 1. Scikit-learn starts at 0.
    groups = pipeline.predict(bookings) + 1
    result = bookings.assign(Group=groups)
    print(result[["Group", "LeadTime", "TotalNights", "Adults"]].head())
    print(result.groupby("Group").agg(
        Bookings=("Adults", "size"),
        MedianLeadDays=("LeadTime", "median"),
        MedianNights=("TotalNights", "median"),
        MeanAdults=("Adults", "mean"),
    ).round(2))
    return result


if __name__ == "__main__":
    run_cli(train, predict)
