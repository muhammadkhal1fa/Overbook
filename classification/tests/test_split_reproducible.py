from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.cv import build_development_cv, build_output_frames
from src.data.split import REPO_ROOT, load_config

RAW_DATA = REPO_ROOT / "classification" / "data" / "raw" / "H2.csv"
SPLIT_CONFIG = (
    REPO_ROOT / "classification" / "configs" / "splits" / "split_v2.yaml"
)
PROCESSED_DIR = REPO_ROOT / "classification" / "data" / "processed" / "split_v2"


@pytest.fixture(scope="module")
def rebuilt():
    if not RAW_DATA.exists() or not SPLIT_CONFIG.exists():
        pytest.skip("Raw data or split config missing.")

    config = load_config(SPLIT_CONFIG)
    raw = pd.read_csv(RAW_DATA)
    assignment = build_development_cv(raw, config)
    development, test = build_output_frames(raw, assignment, config)
    return development, test


def _saved(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / name
    if not path.exists():
        pytest.skip(f"Missing processed split: {path}")
    return pd.read_csv(path)


def test_rebuild_matches_saved_development_rows(rebuilt):
    development, _ = rebuilt
    saved = _saved("development.csv")

    assert len(development) == len(saved)
    for column in ("row_index", "group_id", "cv_fold"):
        assert np.array_equal(
            development[column].to_numpy(), saved[column].to_numpy()
        ), f"development {column} drifted from the saved split"


def test_rebuild_matches_saved_test_rows(rebuilt):
    _, test = rebuilt
    saved = _saved("test.csv")

    assert len(test) == len(saved)
    for column in ("row_index", "group_id", "cv_fold"):
        assert np.array_equal(
            test[column].to_numpy(), saved[column].to_numpy()
        ), f"test {column} drifted from the saved split"


def test_rebuilt_splits_remain_group_disjoint(rebuilt):
    development, test = rebuilt
    assert set(development["group_id"]).isdisjoint(set(test["group_id"]))
