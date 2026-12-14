"""Paired block bootstrap for model comparisons.

Row-level bootstrap understates uncertainty on this dataset because a booking
can appear on several rows (block bookings) and because group-disjoint folds
mean the effective sample is the group, not the row. This module resamples
whole ``group_id`` blocks with replacement, keeping every row of a sampled
group together, and reports the distribution of the paired AUC difference.

The comparison is paired: both models are scored on the same resampled rows,
so the interval describes "how much better is A than B on the same blocks",
not the difference of two independent intervals.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data.split import REPO_ROOT

ARTIFACTS = REPO_ROOT / "classification" / "artifacts" / "experiments"
REPORTS = REPO_ROOT / "classification" / "reports"


@dataclass
class BootstrapResult:
    metric: str
    observed: float
    mean: float
    std: float
    ci_low: float
    ci_high: float
    p_direction: float
    n_boot: int
    n_groups: int
    n_rows: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _sorted_groups(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the row order, per-group counts and boundaries for resampling."""
    order = np.argsort(groups, kind="stable")
    sorted_groups = groups[order]
    unique, starts, lengths = np.unique(
        sorted_groups, return_index=True, return_counts=True
    )
    return order, unique, lengths


def _resample_index(
    order: np.ndarray,
    unique_groups: np.ndarray,
    lengths: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one block-bootstrap replicate as row indices."""
    drawn = rng.integers(0, len(unique_groups), size=len(unique_groups))
    counts = np.bincount(drawn, minlength=len(unique_groups))
    row_multiplicity = np.repeat(counts, lengths)
    return np.repeat(order, row_multiplicity)


def paired_block_bootstrap(
    y_true: np.ndarray,
    prob_left: np.ndarray,
    prob_right: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
    metric: str = "roc_auc",
) -> BootstrapResult:
    """Bootstrap the paired difference ``left - right`` over group blocks.

    ``p_direction`` is the share of replicates on the other side of zero,
    reported as a one-sided bootstrap p-value for "left is not better".
    Replicates whose resample contains a single class are skipped, because
    AUC is undefined there.
    """
    if metric != "roc_auc":
        raise ValueError("Only roc_auc is supported.")
    y_true = np.asarray(y_true)
    prob_left = np.asarray(prob_left, dtype=float)
    prob_right = np.asarray(prob_right, dtype=float)
    groups = np.asarray(groups)
    if not (len(y_true) == len(prob_left) == len(prob_right) == len(groups)):
        raise ValueError("All arrays must have the same length.")

    observed = float(
        roc_auc_score(y_true, prob_left) - roc_auc_score(y_true, prob_right)
    )
    order, unique_groups, lengths = _sorted_groups(groups)
    rng = np.random.default_rng(seed)

    deltas: list[float] = []
    for _ in range(n_boot):
        index = _resample_index(order, unique_groups, lengths, rng)
        sample_y = y_true[index]
        if sample_y.min() == sample_y.max():
            continue
        left = roc_auc_score(sample_y, prob_left[index])
        right = roc_auc_score(sample_y, prob_right[index])
        deltas.append(left - right)

    values = np.asarray(deltas)
    if values.size == 0:
        raise RuntimeError("Every bootstrap replicate was single-class.")
    low, high = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    p_direction = float(np.mean(values <= 0.0)) if observed > 0 else float(
        np.mean(values >= 0.0)
    )
    return BootstrapResult(
        metric=metric,
        observed=observed,
        mean=float(values.mean()),
        std=float(values.std(ddof=1)),
        ci_low=float(low),
        ci_high=float(high),
        p_direction=p_direction,
        n_boot=int(values.size),
        n_groups=int(len(unique_groups)),
        n_rows=int(len(y_true)),
    )


def load_predictions(experiment: str, split: str = "oof") -> pd.DataFrame:
    path = ARTIFACTS / experiment / f"{split}_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing predictions: {path}")
    frame = pd.read_csv(path)
    required = {"group_id", "y_true", "y_prob"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return frame


def compare(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> BootstrapResult:
    """Compare two prediction frames on their shared rows."""
    if not left["y_true"].reset_index(drop=True).equals(
        right["y_true"].reset_index(drop=True)
    ):
        raise ValueError("Prediction frames are not row-aligned.")
    if not left["group_id"].reset_index(drop=True).equals(
        right["group_id"].reset_index(drop=True)
    ):
        raise ValueError("Prediction frames are not group-aligned.")
    return paired_block_bootstrap(
        left["y_true"].to_numpy(),
        left["y_prob"].to_numpy(),
        right["y_prob"].to_numpy(),
        left["group_id"].to_numpy(),
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
    )


def write_result(result: BootstrapResult, output: Path, metadata: dict) -> None:
    payload = {"metadata": metadata, **result.to_dict()}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paired block bootstrap of the AUC difference."
    )
    parser.add_argument("--left", required=True, help="experiment slug")
    parser.add_argument("--right", required=True, help="experiment slug")
    parser.add_argument("--split", default="oof", choices=("oof", "test"))
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--output", default=None)
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    left = load_predictions(args.left, args.split)
    right = load_predictions(args.right, args.split)
    result = compare(
        left,
        right,
        n_boot=args.n_boot,
        seed=args.seed,
        alpha=args.alpha,
    )
    output = (
        Path(args.output)
        if args.output
        else REPORTS
        / "figures"
        / f"bootstrap_{args.split}_{args.left}_vs_{args.right}.json"
    )
    write_result(
        result,
        output,
        {
            "left": args.left,
            "right": args.right,
            "split": args.split,
            "seed": args.seed,
            "alpha": args.alpha,
        },
    )
    print(json.dumps(result.to_dict(), indent=2))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
