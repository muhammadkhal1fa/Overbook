"""Shared paths, data validation, scoring views, thresholding, calibration, and bootstrap CIs."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.src.step1_schema import PREBOOKING_COLUMNS, TARGET, assert_no_leakage

RESULTS = ROOT / "classification" / "experiments" / "results" / "taskb"
DEFAULT_DATA = ROOT / "data" / "processed" / "train.csv"
DEFAULT_OUT = RESULTS
DEFAULT_TUNE_OUT = RESULTS / "tuning"
DEFAULT_SWEEP_OUT = RESULTS / "sweep"
DEFAULT_DIMREDUCE_OUT = RESULTS / "dimreduce"
DEFAULT_HOLDOUT = ROOT / "data" / "processed" / "holdout.csv"
DEFAULT_LOCK = ROOT / "data" / "processed" / "holdout.lock.json"


def load_dev(path: Path) -> pd.DataFrame:
    """Read the development CSV and verify schema and leakage constraints.

    Expects ``path`` pointing to ``train.csv``. Checks that all ``PREBOOKING_COLUMNS``
    and ``TARGET`` exist and runs ``assert_no_leakage`` on feature columns. Returns the
    loaded ``pd.DataFrame``, or raises ``SystemExit`` if required columns are missing.

    Invariant: enforces pre-booking-only features on development data.
    """
    frame = pd.read_csv(path)
    missing = [column for column in PREBOOKING_COLUMNS + [TARGET] if column not in frame.columns]
    if missing:
        raise SystemExit(f"BLOCKED: columns missing from {path}: {missing}")
    assert_no_leakage([column for column in frame.columns if column != TARGET])
    return frame


def metric_view(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float = 0.5,
    sample_weight: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute binary classification metrics for one set of predicted probabilities.

    Expects binary ground-truth labels ``y_true``, predicted positive probabilities
    ``proba``, a decision cutoff ``threshold`` (default ``0.5``), and optional per-row
    ``sample_weight``. Clips probabilities to ``[1e-12, 1 - 1e-12]`` for log-loss.
    Returns a dict of floats: ``roc_auc``, ``pr_auc``, ``f1``, ``brier``, ``log_loss``,
    ``accuracy``, ``precision``, ``recall``, and ``positive_rate``.
    """
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    clipped = np.clip(proba, 1e-12, 1 - 1e-12)
    weights = {} if sample_weight is None else {"sample_weight": np.asarray(sample_weight, dtype=float)}
    return {
        "roc_auc": float(roc_auc_score(y_true, proba, **weights)),
        "pr_auc": float(average_precision_score(y_true, proba, **weights)),
        "f1": float(f1_score(y_true, pred, zero_division=0, **weights)),
        "brier": float(brier_score_loss(y_true, proba, **weights)),
        "log_loss": float(log_loss(y_true, clipped, labels=[0, 1], **weights)),
        "accuracy": float(accuracy_score(y_true, pred, **weights)),
        "precision": float(precision_score(y_true, pred, zero_division=0, **weights)),
        "recall": float(recall_score(y_true, pred, zero_division=0, **weights)),
        "positive_rate": float(y_true.mean()),
    }


def fine_block_sizes(fine_keys) -> np.ndarray:
    """Count how many rows share each fine group key (e.g., identical booking block).

    Expects a 1D sequence/array ``fine_keys``. Returns a float NumPy array aligned with
    ``fine_keys`` giving each row's block multiplicity, used for ``1 / size`` weighting.
    """
    values = pd.Series(np.asarray(fine_keys))
    return values.map(values.value_counts()).to_numpy(dtype=float)


def compute_all_views(y_true, proba, fine_keys, threshold: float = 0.5) -> dict[str, Any]:
    """Score predictions under three complementary row/group weighting schemes.

    Expects labels ``y_true``, predicted probabilities ``proba``, reservation-level
    ``fine_keys``, and decision cutoff ``threshold``. Computes:
    - ``row_weighted``: every booking row has weight 1.
    - ``block_uniform``: every fine group has equal total weight (``1 / group_size``)
      so large multi-room bookings cannot dominate the score.
    - ``singleton_only``: metrics restricted to rows with fine group size 1.

    Returns a dict mapping each view name to its metric dictionary (plus ``n_singletons``).
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    sizes = fine_block_sizes(fine_keys)
    views: dict[str, Any] = {"row_weighted": metric_view(y, p, threshold)}
    try:
        views["block_uniform"] = metric_view(y, p, threshold, sample_weight=1.0 / sizes)
    except ValueError as exc:
        views["block_uniform"] = {"error": str(exc)}
    mask = sizes == 1
    n_singletons = int(mask.sum())
    if n_singletons and len(np.unique(y[mask])) == 2:
        views["singleton_only"] = metric_view(y[mask], p[mask], threshold)
    else:
        views["singleton_only"] = {}
    views["singleton_only"]["n_singletons"] = n_singletons
    return views


def find_f1_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """Find the exact probability threshold maximizing F1 along the precision-recall curve.

    Expects binary labels ``y_true`` and predicted probabilities ``proba``. Returns
    ``(best_threshold, best_f1)``, falling back to ``(0.5, 0.0)`` when only one class
    is present or no thresholds are produced.

    Invariant: run on development out-of-fold predictions only, never on holdout.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    if len(np.unique(y)) < 2:
        return 0.5, 0.0
    precision, recall, thresholds = precision_recall_curve(y, p)
    if len(thresholds) == 0:
        return 0.5, 0.0
    numerator = 2.0 * precision[:-1] * recall[:-1]
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx]), float(f1[best_idx])


def _sorted_blocks(coarse_keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort row indices into contiguous blocks by ``coarse_keys`` for fast resampling.

    Expects a 1D array ``coarse_keys``. Returns ``(order, unique, lengths)`` where
    ``order`` is the stable-sorted index permutation, ``unique`` are the distinct block
    keys, and ``lengths`` is the row count per block.
    """
    order = np.argsort(coarse_keys, kind="stable")
    sorted_keys = coarse_keys[order]
    unique, _, lengths = np.unique(sorted_keys, return_index=True, return_counts=True)
    return order, unique, lengths


def _resample_block_indices(
    order: np.ndarray,
    n_blocks: int,
    lengths: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one block-bootstrap sample of row indices by sampling coarse blocks with replacement.

    Expects ``order`` and ``lengths`` from ``_sorted_blocks``, the number of distinct
    blocks ``n_blocks``, and NumPy ``rng``. Returns a 1D integer array of resampled
    row indices.
    """
    drawn = rng.integers(0, n_blocks, size=n_blocks)
    counts = np.bincount(drawn, minlength=n_blocks)
    multiplicity = np.repeat(counts, lengths)
    return np.repeat(order, multiplicity)


def block_bootstrap_ci(y_true, proba, fine_keys, coarse_keys, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Estimate 95% confidence intervals by resampling whole coarse groups with replacement.

    Expects labels ``y_true``, predicted probabilities ``proba``, reservation-level
    ``fine_keys`` (for ``1 / group_size`` weights), booker-level ``coarse_keys``,
    bootstrap count ``n_boot``, and random ``seed``. Returns a dict containing
    ``n_blocks``, ``n_rows``, ``row_weighted_roc_auc``, and ``block_uniform_roc_auc``.

    Invariant: respects correlation among bookings from the same booker/agent and skips
    degenerate bootstrap draws with a single class.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    weights = 1.0 / fine_block_sizes(fine_keys)
    order, unique_blocks, lengths = _sorted_blocks(np.asarray(coarse_keys))
    n_blocks = len(unique_blocks)
    rng = np.random.default_rng(seed)
    row_aucs: list[float] = []
    block_aucs: list[float] = []
    for _ in range(n_boot):
        idx = _resample_block_indices(order, n_blocks, lengths, rng)
        yy, pp = y[idx], p[idx]
        if yy.min() == yy.max():
            continue
        row_aucs.append(float(roc_auc_score(yy, pp)))
        block_aucs.append(float(roc_auc_score(yy, pp, sample_weight=weights[idx])))

    def ci(values: list[float]) -> dict[str, Any]:
        """Summarize bootstrap replicates into mean, std, 2.5%/97.5% bounds, and count."""
        arr = np.asarray(values, dtype=float)
        return {
            "mean": float(arr.mean()) if len(arr) else None,
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else None,
            "ci_low": float(np.percentile(arr, 2.5)) if len(arr) else None,
            "ci_high": float(np.percentile(arr, 97.5)) if len(arr) else None,
            "n_boot": len(arr),
        }

    return {
        "n_blocks": n_blocks,
        "n_rows": len(y),
        "row_weighted_roc_auc": ci(row_aucs),
        "block_uniform_roc_auc": ci(block_aucs),
    }


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
    """Compute the binned Expected Calibration Error (ECE) of predicted probabilities.

    Buckets ``proba`` into ``bins`` equal-width intervals over ``[0, 1]`` and sums each
    non-empty bin's ``|observed_rate - mean_predicted_prob|`` weighted by bin fraction.
    Returns the scalar ECE float.
    """
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(proba, edges[1:-1]), 0, bins - 1)
    error = 0.0
    for bucket in range(bins):
        mask = index == bucket
        if not mask.any():
            continue
        error += float(mask.mean()) * abs(float(y_true[mask].mean()) - float(proba[mask].mean()))
    return error
