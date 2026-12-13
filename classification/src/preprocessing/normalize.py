from __future__ import annotations

from typing import Iterable

import pandas as pd

RAW_MISSING_TOKENS: tuple[str, ...] = ("NULL", "")
MISSING_CATEGORY = "Unknown"


def missing_token_replacements() -> dict[str, object]:
    """Sentinel strings that should be treated as missing, mapped to NA.

    Shared with the splitting code so that the group key and the model
    inputs agree on what counts as a missing value.
    """
    return {token: pd.NA for token in RAW_MISSING_TOKENS}


def normalize_categorical_series(series: pd.Series) -> pd.Series:
    """Strip whitespace and map sentinel strings to missing values.

    This is a row-local, stateless transformation: the output for a row
    depends only on that row's value. It can therefore be applied once to
    the whole development set before cross-validation without leaking
    information between folds.
    """
    stripped = series.astype("string").str.strip()
    return stripped.replace(missing_token_replacements())


def normalize_categoricals(
    frame: pd.DataFrame,
    columns: Iterable[str],
    fill_value: str = MISSING_CATEGORY,
) -> pd.DataFrame:
    """Apply row-local categorical cleaning and fill missing categories."""
    normalized = frame.copy()
    for column in columns:
        normalized[column] = normalize_categorical_series(
            normalized[column]
        ).fillna(fill_value)
    return normalized
