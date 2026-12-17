"""Run from the project root with python -m src.Clustering.run_gmm."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from .cleaning import clean_booking_inputs
from .gmm import selected_gmm
from .kmeans import booking_split


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "H2.csv"
MODEL = ROOT / "artifacts" / "clustering" / "gmm.joblib"


def read_bookings(path):
    raw = pd.read_csv(path, dtype="string", keep_default_na=False)
    bookings = clean_booking_inputs(raw)
    print(f"Kept {len(bookings):,} of {len(raw):,} bookings.")
    if bookings.empty:
        raise ValueError("No eligible bookings remain after cleaning.")
    return bookings


def train():
    bookings = read_bookings(DATA)
    split = booking_split(bookings, seed=42)
    training = bookings[split == "train"]

    pipeline = selected_gmm()
    pipeline.fit(training)
    if not pipeline["model"].converged_:
        raise RuntimeError("GMM did not converge. No model was saved.")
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
        print("Showing validation bookings.")

    probabilities = pipeline.predict_proba(bookings)
    result = bookings.copy()
    result["Group"] = probabilities.argmax(axis=1) + 1
    for number, values in enumerate(probabilities.T, start=1):
        result[f"P{number}"] = values

    print(result[["Group", "P1", "P2", "P3"]].head().round(4))
    print(result.groupby("Group").agg(
        Bookings=("Adults", "size"),
        MedianLeadDays=("LeadTime", "median"),
        MedianNights=("TotalNights", "median"),
    ))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or load the H2 Gaussian mixture.")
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
