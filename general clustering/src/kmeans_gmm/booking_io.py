"""File handling and command-line options shared by both clustering models."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from .cleaning import clean_booking_inputs
from .kmeans import booking_split


# ROOT is the project directory. DATA is the default path to the original H2 file.
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "data" / "H2.csv"


# Both train functions and load_for_prediction call this. Read the CSV at path, then pass raw
# rows to cleaning.clean_booking_inputs. Return the eligible rows.
def read_bookings(path):
    # Keep H2 text as written so cleaning can interpret missing counts.
    raw = pd.read_csv(path, dtype="string", keep_default_na=False)
    bookings = clean_booking_inputs(raw)
    print(f"Kept {len(bookings):,} of {len(raw):,} rows after cleaning.")
    if bookings.empty:
        raise ValueError("No eligible bookings remain after cleaning.")
    return bookings


# Both predict functions call this. Load the fitted pipeline, call read_bookings and return both
# objects. Only the default demo needs kmeans.booking_split.
def load_for_prediction(model_path, path):
    if not model_path.exists():
        raise SystemExit("Run the train command first.")
    # model_path points to a joblib file. pipeline is the actual object loaded into memory.
    pipeline = joblib.load(model_path)
    bookings = read_bookings(path or DATA)
    # With no CSV, show validation examples and leave the test set alone.
    if path is None:
        split = booking_split(bookings)
        bookings = bookings[split == "validation"]
        print("Showing validation bookings.")
    return pipeline, bookings


# Both run scripts pass their train and predict functions here. Read the command and call just
# one of them. The command prints results and returns nothing.
def run_cli(train, predict):
    parser = argparse.ArgumentParser(description="Train or load a booking model.")
    parser.add_argument("action", choices=["train", "predict"])
    parser.add_argument(
        "--csv", type=Path, help="H2-format input for predict. Defaults to validation rows."
    )
    # args.action is train or predict. args.csv is the optional input file for prediction.
    args = parser.parse_args()
    # One thread keeps the numerical setup consistent with the experiments.
    with threadpool_limits(limits=1):
        if args.action == "train":
            if args.csv is not None:
                parser.error("--csv applies only to predict")
            train()
        else:
            predict(args.csv)
