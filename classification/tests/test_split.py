from pathlib import Path

import pandas as pd
import pytest

from src.data.split import (
    REPO_ROOT,
    build_split,
    load_config,
    load_dataframe,
    summarize_split,
    validate_split,
)

CONFIG_PATH = REPO_ROOT / "classification" / "configs" / "splits" / "split_v1.yaml"
DATA_PATH = REPO_ROOT / "classification" / "data" / "raw" / "H2.csv"


@pytest.fixture(scope="module")
def split_state():
    if not DATA_PATH.exists():
        pytest.skip(f"Missing dataset: {DATA_PATH}")

    config = load_config(CONFIG_PATH)
    df = load_dataframe(DATA_PATH)
    assignment = build_split(df, config)
    summary = summarize_split(df, assignment, config)
    validate_split(summary, config)
    return df, assignment, summary, config


def test_group_disjoint(split_state):
    _, assignment, summary, _ = split_state
    assert summary["max_splits_per_group"] == 1
    assert all(overlap == 0 for overlap in summary["overlaps"].values())


def test_row_proportions(split_state):
    _, _, summary, config = split_state
    n_splits = int(config["split"]["n_splits"])
    tolerance = float(config["tolerances"]["row_pct"])
    expected = {
        label: (int(end) - int(start) + 1) / n_splits * 100
        for label, (start, end) in config["split"]["fold_ranges"].items()
    }
    for row in summary["rows"]:
        assert abs(row["row_pct"] - expected[row["split"]]) <= tolerance


def test_positive_rate_balanced(split_state):
    _, _, summary, config = split_state
    tolerance = float(config["tolerances"]["positive_rate_pct"])
    overall = summary["overall_positive_rate_pct"]
    for row in summary["rows"]:
        assert abs(row["positive_rate_pct"] - overall) <= tolerance


def test_exact_duplicates_stay_together(split_state):
    df, assignment, _, _ = split_state
    exact_duplicate_groups = df.duplicated(keep=False)
    duplicate_rows = assignment.loc[exact_duplicate_groups.to_numpy()]
    assert duplicate_rows.groupby("group_id")["split"].nunique().max() == 1


def test_split_is_deterministic(split_state):
    df, assignment, _, config = split_state
    repeated = build_split(df, config)
    pd.testing.assert_frame_equal(assignment, repeated)


def test_assignment_covers_every_row(split_state):
    df, assignment, _, _ = split_state
    assert len(assignment) == len(df)
    assert assignment["row_index"].is_unique
    assert set(assignment["split"]).issubset({"train", "validation", "test"})
