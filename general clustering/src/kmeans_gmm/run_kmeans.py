"""Run from the general clustering folder with python -m src.kmeans_gmm.run_kmeans."""

import joblib

from .booking_io import DATA, ROOT, load_for_prediction, read_bookings, run_cli
from .kmeans import booking_split, make_kmeans_pipeline


# MODEL is the path of the saved file. The pipeline variable holds the Python object.
MODEL = ROOT / "artifacts" / "clustering" / "kmeans.joblib"


# booking_io.run_cli calls this for train. Read the bookings, call kmeans.booking_split and build
# the pipeline with kmeans.make_kmeans_pipeline. Save it to MODEL. No return value.
def train():
    # bookings contains all eligible rows and 14 fields. split stores one role per row.
    bookings = read_bookings(DATA)
    split = booking_split(bookings, seed=42)
    # training keeps only the 55,111 H2 rows used to learn model parameters.
    training = bookings[split == "train"]

    # Try ten starts and keep the one with the lowest training inertia.
    pipeline = make_kmeans_pipeline(seed=42, n_clusters=3, n_init=10)
    # Fit both preprocessing and the model on training bookings only.
    pipeline.fit(training)

    # Save the whole pipeline so prediction never needs to fit again.
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL)
    print(f"Trained on {len(training):,} bookings. Saved {MODEL}")


# booking_io.run_cli calls this for predict. load_for_prediction returns the model and cleaned
# bookings. Return a table with 15 columns including Group.
def predict(path=None):
    # path selects a raw CSV. With no path, the helper loads the validation bookings.
    pipeline, bookings = load_for_prediction(MODEL, path)

    # predict scales the 14 fields into 32 numbers and chooses the nearest center for each
    # booking.
    # Add 1 to display IDs 1 to 3 instead of 0 to 2.
    groups = pipeline.predict(bookings) + 1
    # result keeps the 14 readable fields and adds Group as column 15.
    result = bookings.assign(Group=groups)
    print(result[["Group", "LeadTime", "TotalNights", "Adults"]].head())
    print(
        result.groupby("Group")
        .agg(
            Bookings=("Adults", "size"),
            MedianLeadDays=("LeadTime", "median"),
            MedianNights=("TotalNights", "median"),
            MeanAdults=("Adults", "mean"),
        )
        .round(2)
    )
    return result


# Pass the two functions to run_cli. It chooses one based on the terminal command.
if __name__ == "__main__":
    run_cli(train, predict)
