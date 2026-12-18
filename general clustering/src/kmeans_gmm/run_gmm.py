"""Run from the general clustering folder with python -m src.kmeans_gmm.run_gmm."""

import joblib

from .booking_io import DATA, ROOT, load_for_prediction, read_bookings, run_cli
from .gmm import selected_gmm
from .kmeans import booking_split


# MODEL is the path of the saved file. The pipeline variable holds the Python object.
MODEL = ROOT / "artifacts" / "clustering" / "gmm.joblib"


# booking_io.run_cli calls this for train. Read the bookings, call kmeans.booking_split and build
# the pipeline with gmm.selected_gmm. Save it to MODEL. No return value.
def train():
    # bookings contains all eligible rows and 14 fields. split stores one role per row.
    bookings = read_bookings(DATA)
    split = booking_split(bookings, seed=42)
    # training keeps only the 55,111 H2 rows used to learn model parameters.
    training = bookings[split == "train"]

    pipeline = selected_gmm()
    # Fit both preprocessing and the model on training bookings only.
    pipeline.fit(training)
    if not pipeline["model"].converged_:
        raise RuntimeError("GMM did not converge. No model was saved.")

    # Save the whole pipeline so prediction never needs to fit again.
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL)
    print(f"Trained on {len(training):,} bookings. Saved {MODEL}")


# booking_io.run_cli calls this for predict. load_for_prediction returns the model and cleaned
# bookings. Return a table with 18 columns including Group, P1, P2 and P3.
def predict(path=None):
    # path selects a raw CSV. With no path, the helper loads the validation bookings.
    pipeline, bookings = load_for_prediction(MODEL, path)

    # predict_proba applies the saved transform first. Each row of 32 numbers produces three
    # probabilities.
    probabilities = pipeline.predict_proba(bookings)
    # Keep the 14 readable fields. Add Group, then P1 to P3, for a total of 18 columns.
    result = bookings.copy()
    # argmax returns the position of the largest probability. Add 1 for groups 1 to 3.
    result["Group"] = probabilities.argmax(axis=1) + 1
    result[["P1", "P2", "P3"]] = probabilities

    print(result[["Group", "P1", "P2", "P3"]].head().round(4))
    print(
        result.groupby("Group").agg(
            Bookings=("Adults", "size"),
            MedianLeadDays=("LeadTime", "median"),
            MedianNights=("TotalNights", "median"),
        )
    )
    return result


# Pass the two functions to run_cli. It chooses one based on the terminal command.
if __name__ == "__main__":
    run_cli(train, predict)
