"""Stage 4 preprocessing for the selected H2 booking features."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .cleaning import CATEGORIES


# These lists tell ColumnTransformer which input columns belong to each operation.
FLAGS = ["HasKids", "IsRepeatedGuest", "HasPreviousCancellation"]
COUNT_COLUMNS = ["Adults", "TotalOfSpecialRequests"]
MONTH_COLUMNS = ["ArrivalMonthCos", "ArrivalMonthSin"]


# make_preprocessor and make_binary_encoder use this encoder to turn category names into
# indicator columns.
def one_hot():
    # An unseen category gets zeros in that field's columns when we predict.
    return OneHotEncoder(sparse_output=False, handle_unknown="ignore")


# Called by make_lead_time_transformer and make_preprocessor. The name labels the step. The
# transform function changes the values before StandardScaler learns their scale.
def _transform_and_standardize(name, transform) -> Pipeline:
    # Reduce large values first. Then learn the mean and standard deviation.
    return Pipeline(
        [
            (name, FunctionTransformer(transform, feature_names_out="one-to-one")),
            ("standardize", StandardScaler()),
        ]
    ).set_output(transform="pandas")


# make_preprocessor and notebook 04 call this. Return the square-root and scaling steps for
# LeadTime.
def make_lead_time_transformer() -> Pipeline:
    """Fit on the training rows of the LeadTime column, including same-day bookings."""
    return _transform_and_standardize("square_root", np.sqrt)


# FunctionTransformer calls this during fit and prediction with the weekend percentage column.
# Return the same rows on a 0 to 1 scale.
def _weekend_fraction(values):
    # For example, 50% weekend nights becomes 0.5.
    return values / 100.0


# Scikit-learn passes the transformer and input column names here. Return the new column name so
# a fraction cannot be mistaken for a percentage.
def _fraction_name(transformer, input_features):
    return ["WeekendNightFraction"]


# The last preprocessing step calls this with the combined table. Return numeric columns for
# K-Means and GMM.
def _as_floats(frame):
    # Keep the row index and avoid an object array when combining flags and numbers.
    return frame.astype(float)


# Both model builders and the comparison scripts call this. Return an unfitted transformer.
# Fitting it on H2 training rows turns 14 inputs into 32 numeric columns.
def make_preprocessor(
    *, nights_transform: str = "log1p", include_weekend: bool = True, include_lead_time: bool = True
) -> Pipeline:
    """Build the four-model baseline or a controlled comparison.

    Pass the output of clean_booking_inputs. Fit on training rows only, then
    reuse the fitted pipeline for new bookings. An unseen category has zeros
    in its own one-hot block. Keep raw counts separately for interpretation.
    """
    # The main pipeline uses log(1 + nights). Notebook 04 also tests square root.
    if nights_transform == "log1p":
        nights = _transform_and_standardize("log1p", np.log1p)
    elif nights_transform == "sqrt":
        nights = _transform_and_standardize("sqrt", np.sqrt)
    else:
        raise ValueError("nights_transform must be 'log1p' or 'sqrt'")

    # Keep flags and one-hot indicators at 0 or 1. Scale counts separately.
    # Each entry holds a step name, an operation and the columns it should receive.
    steps = [
        ("flags", "passthrough", FLAGS),
        ("categories", one_hot(), CATEGORIES),
        ("counts", StandardScaler(), COUNT_COLUMNS),
        ("nights", nights, ["TotalNights"]),
        ("month", "passthrough", MONTH_COLUMNS),
    ]
    # Month already uses sine and cosine. The two switches are for experiments.
    if include_lead_time:
        steps.append(("lead", make_lead_time_transformer(), ["LeadTime"]))
    if include_weekend:
        # FunctionTransformer lets our divide-by-100 function run inside the saved pipeline.
        fraction = FunctionTransformer(_weekend_fraction, feature_names_out=_fraction_name)
        steps.append(("weekend", fraction, ["WeekendNightPct"]))

    return Pipeline(
        [
            (
                "features",
                ColumnTransformer(steps, remainder="drop", verbose_feature_names_out=False),
            ),
            ("numeric", FunctionTransformer(_as_floats, feature_names_out="one-to-one")),
        ]
    ).set_output(transform="pandas")


# Notebook 04 studies these two parts on their own before using the full pipeline.
# Notebook 04 calls this to inspect the flags and one_hot output without the other features.
def make_binary_encoder():
    steps = [("flags", "passthrough", FLAGS), ("categories", one_hot(), CATEGORIES)]
    return ColumnTransformer(steps, verbose_feature_names_out=False).set_output(transform="pandas")


# Notebook 04 calls this to check StandardScaler on adults and special requests alone.
def make_count_transformer():
    steps = [("counts", StandardScaler(), COUNT_COLUMNS)]
    return ColumnTransformer(steps, verbose_feature_names_out=False).set_output(transform="pandas")
