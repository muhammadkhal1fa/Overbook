import numpy as np
import pytest

from src.evaluation.bootstrap import (
    paired_block_bootstrap,
    _resample_index,
    _sorted_groups,
)


def _toy(n_groups: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), 2)
    y = rng.integers(0, 2, size=len(groups))
    weak = rng.random(len(groups))
    strong = weak + 0.2 * y
    return y, strong, weak, groups


def test_resample_keeps_blocks_together():
    rng = np.random.default_rng(0)
    groups = np.array(["a", "a", "b", "b", "c"])
    order, unique, lengths = _sorted_groups(groups)
    index = _resample_index(order, unique, lengths, rng)

    sampled = groups[index]
    counts = {g: int((sampled == g).sum()) for g in unique}
    # Every sampled group contributes either 0 or all of its rows.
    for group, total in zip(unique, lengths, strict=True):
        assert counts[group] % total == 0


def test_bootstrap_detects_a_clear_winner():
    y, strong, weak, groups = _toy()
    result = paired_block_bootstrap(
        y, strong, weak, groups, n_boot=400, seed=1
    )
    assert result.observed > 0
    assert result.ci_low > 0
    assert result.p_direction < 0.05
    assert result.n_groups == 40


def test_bootstrap_is_symmetric():
    y, strong, weak, groups = _toy()
    forward = paired_block_bootstrap(
        y, strong, weak, groups, n_boot=300, seed=7
    )
    backward = paired_block_bootstrap(
        y, weak, strong, groups, n_boot=300, seed=7
    )
    assert forward.observed == pytest.approx(-backward.observed)
    assert forward.ci_low == pytest.approx(-backward.ci_high)


def test_bootstrap_identical_models_have_zero_delta():
    y, strong, _, groups = _toy()
    result = paired_block_bootstrap(
        y, strong, strong, groups, n_boot=200, seed=3
    )
    assert result.observed == 0.0
    assert result.std == 0.0
    assert result.ci_low == 0.0
    assert result.ci_high == 0.0


def test_bootstrap_rejects_mismatched_lengths():
    y, strong, weak, groups = _toy()
    with pytest.raises(ValueError):
        paired_block_bootstrap(y[:-1], strong, weak, groups)


def test_bootstrap_rejects_unknown_metric():
    y, strong, weak, groups = _toy()
    with pytest.raises(ValueError):
        paired_block_bootstrap(
            y, strong, weak, groups, n_boot=10, metric="accuracy"
        )


def test_bootstrap_skips_single_class_replicates():
    # One group carries all positives, so some resamples are single-class and
    # must be skipped rather than crashing the AUC call.
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    prob = np.array([0.9, 0.8, 0.1, 0.2, 0.2, 0.1, 0.3, 0.2])
    result = paired_block_bootstrap(
        y, prob, prob, groups, n_boot=50, seed=0
    )
    assert result.n_boot <= 50
    assert result.observed == 0.0
