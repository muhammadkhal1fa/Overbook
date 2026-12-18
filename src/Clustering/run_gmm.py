"""Run from the project root with python -m src.Clustering.run_gmm."""

import joblib

from .booking_io import DATA, ROOT, load_for_prediction, read_bookings, run_cli
from .gmm import selected_gmm
from .kmeans import booking_split


MODEL = ROOT / "artifacts" / "clustering" / "gmm.joblib"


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
    pipeline, bookings = load_for_prediction(MODEL, path)

    probabilities = pipeline.predict_proba(bookings)
    result = bookings.copy()
    result["Group"] = probabilities.argmax(axis=1) + 1
    result[["P1", "P2", "P3"]] = probabilities

    print(result[["Group", "P1", "P2", "P3"]].head().round(4))
    print(result.groupby("Group").agg(
        Bookings=("Adults", "size"),
        MedianLeadDays=("LeadTime", "median"),
        MedianNights=("TotalNights", "median"),
    ))
    return result


if __name__ == "__main__":
    run_cli(train, predict)
