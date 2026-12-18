"""File handling and command-line options shared by both clustering models."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from .cleaning import clean_booking_inputs
from .kmeans import booking_split


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "H2.csv"


def read_bookings(path):
    raw = pd.read_csv(path, dtype="string", keep_default_na=False)
    bookings = clean_booking_inputs(raw)
    print(f"Kept {len(bookings):,} of {len(raw):,} rows after cleaning.")
    if bookings.empty:
        raise ValueError("No eligible bookings remain after cleaning.")
    return bookings


def load_for_prediction(model_path, path):
    if not model_path.exists():
        raise SystemExit("Run the train command first.")
    pipeline = joblib.load(model_path)
    bookings = read_bookings(path or DATA)
    if path is None:
        split = booking_split(bookings)
        bookings = bookings[split == "validation"]
        print("Showing validation bookings.")
    return pipeline, bookings


def run_cli(train, predict):
    parser = argparse.ArgumentParser(description="Train or load a booking model.")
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
