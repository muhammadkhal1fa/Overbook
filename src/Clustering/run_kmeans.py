"""Run from the project root with python -m src.Clustering.run_kmeans."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from .cleaning import clean_booking_inputs
from .kmeans import booking_split, make_kmeans_pipeline


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "H2.csv"
MODEL = ROOT / "artifacts" / "clustering" / "kmeans.joblib"


def read_bookings(path):
    raw = pd.read_csv(path, dtype="string", keep_default_na=False)
    bookings = clean_booking_inputs(raw)
    print(f"Kept {len(bookings):,} of {len(raw):,} rows after cleaning.")
    if bookings.empty:
        raise ValueError("No eligible bookings remain after cleaning.")
    return bookings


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
    if not MODEL.exists():
        raise SystemExit("Run the train command first.")
    pipeline = joblib.load(MODEL)
    bookings = read_bookings(path or DATA)
    if path is None:
        split = booking_split(bookings, seed=42)
        bookings = bookings[split == "validation"]
        print("Showing the validation bookings.")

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
    parser = argparse.ArgumentParser(description="Train or load the three-group H2 model.")
    parser.add_argument("action", choices=["train", "predict"])
    parser.add_argument("--csv", type=Path, help="H2-format input for predict. Defaults to validation rows.")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.action == "train":
            if args.csv is not None:
                parser.error("--csv applies only to predict")
            train()
        else:
            predict(args.csv)
