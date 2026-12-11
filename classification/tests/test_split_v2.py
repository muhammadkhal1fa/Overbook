from __future__ import annotations

from copy import deepcopy

import pandas as pd
import pytest

from src.data.cv import (
    METADATA_COLUMNS,
    build_development_cv,
    build_output_frames,
    save_outputs,
    summarize_protocol,
    validate_protocol,
)
from src.data.split import REPO_ROOT, load_config, load_dataframe

CONFIG_PATH = (
    REPO_ROOT / "classification" / "configs" / "splits" / "split_v2.yaml"
)
DATA_PATH = REPO_ROOT / "classification" / "data" / "raw" / "H2.csv"


@pytest.fixture(scope="module")
def protocol_state():
    if not DATA_PATH.exists():
        pytest.skip(f"Missing dataset: {DATA_PATH}")

    config = load_config(CONFIG_PATH)
    df = load_dataframe(DATA_PATH)
    assignment = build_development_cv(df, config)
    summary = summarize_protocol(df, assignment, config)
    validate_protocol(summary, config)
    development, test = build_output_frames(df, assignment, config)
    return df, assignment, summary, config, development, test


def test_outer_split_sizes(protocol_state):
    df, _, summary, _, development, test = protocol_state
    assert len(development) == 67_433
    assert len(test) == 11_897
    assert len(development) + len(test) == len(df)

    rows = {row["split"]: row for row in summary["outer_rows"]}
    assert abs(rows["development"]["row_pct"] - 85.0) <= 1.0
    assert abs(rows["test"]["row_pct"] - 15.0) <= 1.0


def test_outer_group_disjoint(protocol_state):
    _, _, summary, _, _, _ = protocol_state
    assert summary["max_outer_splits_per_group"] == 1
    assert summary["overlaps"]["development_test"] == 0


def test_outer_positive_rates_balanced(protocol_state):
    _, _, summary, config, _, _ = protocol_state
    tolerance = float(config["tolerances"]["positive_rate_pct"])
    overall = summary["overall_positive_rate_pct"]
    for row in summary["outer_rows"]:
        assert abs(row["positive_rate_pct"] - overall) <= tolerance


def test_cv_covers_development_once(protocol_state):
    _, _, summary, config, _, _ = protocol_state
    expected_folds = list(range(int(config["cv"]["n_splits"])))
    assert summary["development_cv_fold_values"] == expected_folds
    assert summary["test_cv_fold_values"] == [-1]

    development_rows = next(
        row["rows"]
        for row in summary["outer_rows"]
        if row["split"] == config["cv"]["development_label"]
    )
    assert sum(fold["rows"] for fold in summary["cv_folds"]) == development_rows


def test_cv_groups_disjoint(protocol_state):
    _, _, summary, _, _, _ = protocol_state
    assert summary["max_cv_folds_per_group"] == 1


def test_cv_folds_balanced(protocol_state):
    _, _, summary, config, _, _ = protocol_state
    row_tolerance = float(config["tolerances"]["cv_fold_row_pct"])
    positive_tolerance = float(config["tolerances"]["positive_rate_pct"])
    overall = summary["overall_positive_rate_pct"]
    expected_pct = 100.0 / int(config["cv"]["n_splits"])

    for fold in summary["cv_folds"]:
        assert abs(fold["row_pct_of_development"] - expected_pct) <= row_tolerance
        assert abs(fold["positive_rate_pct"] - overall) <= positive_tolerance


def test_output_rows_are_disjoint_and_cover_all(protocol_state):
    df, _, _, _, development, test = protocol_state
    development_rows = set(development["row_index"])
    test_rows = set(test["row_index"])
    assert development_rows.isdisjoint(test_rows)
    assert development_rows | test_rows == set(range(len(df)))


def test_output_groups_are_disjoint(protocol_state):
    _, _, _, _, development, test = protocol_state
    assert set(development["group_id"]).isdisjoint(set(test["group_id"]))


def test_leakage_columns_absent(protocol_state):
    _, _, _, config, development, test = protocol_state
    for column in config["drop_columns"]:
        assert column not in development.columns
        assert column not in test.columns


def test_output_schemas_match(protocol_state):
    df, _, _, config, development, test = protocol_state
    expected_columns = METADATA_COLUMNS + [
        column for column in df.columns if column not in config["drop_columns"]
    ]
    assert list(development.columns) == expected_columns
    assert list(test.columns) == expected_columns
    assert "IsCanceled" in development.columns


def test_output_metadata_is_consistent(protocol_state):
    _, _, _, config, development, test = protocol_state
    assert list(development.columns[: len(METADATA_COLUMNS)]) == METADATA_COLUMNS
    assert list(test.columns[: len(METADATA_COLUMNS)]) == METADATA_COLUMNS
    assert set(development["split"]) == {config["cv"]["development_label"]}
    assert set(test["split"]) == {config["cv"]["test_label"]}
    assert set(development["cv_fold"]) == set(
        range(int(config["cv"]["n_splits"]))
    )
    assert set(test["cv_fold"]) == {-1}
    assert development["row_index"].is_monotonic_increasing
    assert test["row_index"].is_monotonic_increasing


def test_exact_duplicates_stay_together(protocol_state):
    _, assignment, _, _, _, _ = protocol_state
    assert assignment.groupby("group_id")["split"].nunique().max() == 1
    assert assignment.groupby("group_id")["cv_fold"].nunique().max() == 1


def test_protocol_is_deterministic(protocol_state):
    df, assignment, _, config, development, test = protocol_state
    repeated_assignment = build_development_cv(df, config)
    repeated_development, repeated_test = build_output_frames(
        df, repeated_assignment, config
    )
    pd.testing.assert_frame_equal(assignment, repeated_assignment)
    pd.testing.assert_frame_equal(development, repeated_development)
    pd.testing.assert_frame_equal(test, repeated_test)


def test_save_outputs_writes_two_matching_csvs(
    protocol_state, tmp_path
):
    _, _, _, config, development, test = protocol_state
    local_config = deepcopy(config)
    local_config["paths"] = {
        "development": str(tmp_path / "development.csv"),
        "test": str(tmp_path / "test.csv"),
        "sha256": str(tmp_path / "sha256.txt"),
    }

    _, development_path, test_path = save_outputs(
        development, test, local_config
    )
    saved_development = pd.read_csv(development_path)
    saved_test = pd.read_csv(test_path)

    assert development_path.exists()
    assert test_path.exists()
    assert len(saved_development) == len(development)
    assert len(saved_test) == len(test)
    assert list(saved_development.columns) == list(saved_test.columns)
    assert (tmp_path / "sha256.txt").read_text(encoding="utf-8").strip()
