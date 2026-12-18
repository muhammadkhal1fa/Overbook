"""Stage 4 preprocessing for the selected H2 booking features."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .cleaning import CATEGORIES


FLAGS = ["HasKids", "IsRepeatedGuest", "HasPreviousCancellation"]
COUNT_COLUMNS = ["Adults", "TotalOfSpecialRequests"]
MONTH_COLUMNS = ["ArrivalMonthCos", "ArrivalMonthSin"]


def make_binary_encoder() -> ColumnTransformer:
    """Build only the unscaled binary part of the inputs. Fit on training rows."""
    return ColumnTransformer(
        [
            ("flags", "passthrough", FLAGS),
            ("categories", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), CATEGORIES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def _transform_and_standardize(name, transform) -> Pipeline:
    return Pipeline([
        (name, FunctionTransformer(transform, feature_names_out="one-to-one")),
        ("standardize", StandardScaler()),
    ]).set_output(transform="pandas")


def make_lead_time_transformer() -> Pipeline:
    """Fit on the training rows of the LeadTime column, including same-day bookings."""
    return _transform_and_standardize("square_root", np.sqrt)


def make_count_transformer() -> ColumnTransformer:
    """Standardize each agreed count independently, using training rows only."""
    return ColumnTransformer(
        [("counts", StandardScaler(), COUNT_COLUMNS)],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def _weekend_fraction(values):
    return values / 100.0


def _fraction_name(transformer, input_features):
    return ["WeekendNightFraction"]


def _as_floats(frame):
    # Keep the row index and avoid an object array when combining flags and numbers.
    return frame.astype(float)


def make_preprocessor(
    *, nights_transform: str = "log1p", include_weekend: bool = True, include_lead_time: bool = True
) -> Pipeline:
    """Build the four-model baseline or a controlled comparison.

    Pass the output of clean_booking_inputs. Fit on training rows only, then
    reuse the fitted pipeline for new bookings. An unseen category has zeros
    in its own one-hot block. Keep raw counts separately for interpretation.
    """
    transforms = {"log1p": np.log1p, "sqrt": np.sqrt}
    if nights_transform not in transforms:
        raise ValueError("nights_transform must be 'log1p' or 'sqrt'")

    nights = _transform_and_standardize(nights_transform, transforms[nights_transform])
    # Keep flags and one-hot indicators at 0 or 1. Scale counts separately.
    steps = [
        ("flags", "passthrough", FLAGS),
        ("categories", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), CATEGORIES),
        ("counts", StandardScaler(), COUNT_COLUMNS),
        ("nights", nights, ["TotalNights"]),
        ("month", "passthrough", MONTH_COLUMNS),
    ]
    if include_lead_time:
        steps.append(("lead", make_lead_time_transformer(), ["LeadTime"]))
    if include_weekend:
        fraction = FunctionTransformer(_weekend_fraction, feature_names_out=_fraction_name)
        steps.append(("weekend", fraction, ["WeekendNightPct"]))

    return Pipeline([
        ("features", ColumnTransformer(steps, remainder="drop", verbose_feature_names_out=False)),
        ("numeric", FunctionTransformer(_as_floats, feature_names_out="one-to-one")),
    ]).set_output(transform="pandas")
