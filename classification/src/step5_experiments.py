# Experiment runner: cross-validation matrix, Optuna tuning, threshold sweep, holdout audit.
#
# Everything here uses the development data (``data/processed/train.csv``) except
# the ``audit`` subcommand, which reads the locked holdout exactly once.
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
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
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.src.step2_data import sha256_file
from classification.src.step3_features import build_preprocessor
from classification.src.step4_models import (
    FAMILIES,
    FAMILY,
    PREPROCESSING,
    build_model,
    build_pipeline,
    select_variants,
)
from classification.src.step1_schema import PREBOOKING_COLUMNS, TARGET, assert_no_leakage, coarse_group_key, fine_group_key

RESULTS = ROOT / "classification" / "experiments" / "results" / "taskb"
DEFAULT_DATA = ROOT / "data" / "processed" / "train.csv"
DEFAULT_OUT = RESULTS
DEFAULT_TUNE_OUT = RESULTS / "tuning"
DEFAULT_SWEEP_OUT = RESULTS / "sweep"
DEFAULT_DIMREDUCE_OUT = RESULTS / "dimreduce"
DEFAULT_HOLDOUT = ROOT / "data" / "processed" / "holdout.csv"
DEFAULT_LOCK = ROOT / "data" / "processed" / "holdout.lock.json"

# Baseline variants compared under raw features, PCA and LDA in ``dimreduce``.
DIMREDUCE_MODELS = ("logreg_baseline", "rf_baseline", "lgbm_baseline", "xgboost_baseline")

# Number of Optuna trials per family (40 + 25 + 60 + 50 = 175 total).
TUNE_TRIALS = {
    "logreg": 40,
    "rf": 25,
    "lgbm": 60,
    "xgboost": 50,
}
TUNE_BASE_VARIANTS = {
    "logreg": "logreg_baseline",
    "rf": "rf_baseline",
    "lgbm": "lgbm_baseline",
    "xgboost": "xgboost_baseline",
}


def load_dev(path: Path) -> pd.DataFrame:
    # Read the development CSV and verify schema and leakage constraints.
    #
    # Expects ``path`` pointing to ``train.csv``. Checks that all ``PREBOOKING_COLUMNS``
    # and ``TARGET`` exist and runs ``assert_no_leakage`` on feature columns. Returns the
    # loaded ``pd.DataFrame``, or raises ``SystemExit`` if required columns are missing.
    #
    # Invariant: enforces pre-booking-only features on development data.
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
    # Compute binary classification metrics for one set of predicted probabilities.
    #
    # Expects binary ground-truth labels ``y_true``, predicted positive probabilities
    # ``proba``, a decision cutoff ``threshold`` (default ``0.5``), and optional per-row
    # ``sample_weight``. Clips probabilities to ``[1e-12, 1 - 1e-12]`` for log-loss.
    # Returns a dict of floats: ``roc_auc``, ``pr_auc``, ``f1``, ``brier``, ``log_loss``,
    # ``accuracy``, ``precision``, ``recall``, and ``positive_rate``.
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
    # Count how many rows share each fine group key (e.g., identical booking block).
    #
    # Expects a 1D sequence/array ``fine_keys``. Returns a float NumPy array aligned with
    # ``fine_keys`` giving each row's block multiplicity, used for ``1 / size`` weighting.
    values = pd.Series(np.asarray(fine_keys))
    return values.map(values.value_counts()).to_numpy(dtype=float)


def compute_all_views(y_true, proba, fine_keys, threshold: float = 0.5) -> dict[str, Any]:
    # Score predictions under three complementary row/group weighting schemes.
    #
    # Expects labels ``y_true``, predicted probabilities ``proba``, reservation-level
    # ``fine_keys``, and decision cutoff ``threshold``. Computes:
    # - ``row_weighted``: every booking row has weight 1.
    # - ``block_uniform``: every fine group has equal total weight (``1 / group_size``)
    #   so large multi-room bookings cannot dominate the score.
    # - ``singleton_only``: metrics restricted to rows with fine group size 1.
    #
    # Returns a dict mapping each view name to its metric dictionary (plus ``n_singletons``).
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
    # Find the exact probability threshold maximizing F1 along the precision-recall curve.
    #
    # Expects binary labels ``y_true`` and predicted probabilities ``proba``. Returns
    # ``(best_threshold, best_f1)``, falling back to ``(0.5, 0.0)`` when only one class
    # is present or no thresholds are produced.
    #
    # Invariant: run on development out-of-fold predictions only, never on holdout.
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
    # Sort row indices into contiguous blocks by ``coarse_keys`` for fast resampling.
    #
    # Expects a 1D array ``coarse_keys``. Returns ``(order, unique, lengths)`` where
    # ``order`` is the stable-sorted index permutation, ``unique`` are the distinct block
    # keys, and ``lengths`` is the row count per block.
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
    # Draw one block-bootstrap sample of row indices by sampling coarse blocks with replacement.
    #
    # Expects ``order`` and ``lengths`` from ``_sorted_blocks``, the number of distinct
    # blocks ``n_blocks``, and NumPy ``rng``. Returns a 1D integer array of resampled
    # row indices.
    drawn = rng.integers(0, n_blocks, size=n_blocks)
    counts = np.bincount(drawn, minlength=n_blocks)
    multiplicity = np.repeat(counts, lengths)
    return np.repeat(order, multiplicity)


def block_bootstrap_ci(y_true, proba, fine_keys, coarse_keys, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    # Estimate 95% confidence intervals by resampling whole coarse groups with replacement.
    #
    # Expects labels ``y_true``, predicted probabilities ``proba``, reservation-level
    # ``fine_keys`` (for ``1 / group_size`` weights), booker-level ``coarse_keys``,
    # bootstrap count ``n_boot``, and random ``seed``. Returns a dict containing
    # ``n_blocks``, ``n_rows``, ``row_weighted_roc_auc``, and ``block_uniform_roc_auc``.
    #
    # Invariant: respects correlation among bookings from the same booker/agent and skips
    # degenerate bootstrap draws with a single class.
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
        # Summarize bootstrap replicates into mean, std, 2.5%/97.5% bounds, and count.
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
    # Compute the binned Expected Calibration Error (ECE) of predicted probabilities.
    #
    # Buckets ``proba`` into ``bins`` equal-width intervals over ``[0, 1]`` and sums each
    # non-empty bin's ``|observed_rate - mean_predicted_prob|`` weighted by bin fraction.
    # Returns the scalar ECE float.
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(proba, edges[1:-1]), 0, bins - 1)
    error = 0.0
    for bucket in range(bins):
        mask = index == bucket
        if not mask.any():
            continue
        error += float(mask.mean()) * abs(float(y_true[mask].mean()) - float(proba[mask].mean()))
    return error


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    # Append one trial metadata dictionary as a single JSON line to ``path``.
    #
    # Expects output ``path`` and ``record`` dict (keys are sorted, non-JSON objects fall
    # back to ``str``). Returns ``None``.
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def trial_id(variant: str, seed: int, fold: int) -> str:
    # Build the canonical trial identifier ``"{variant}__seed{seed}__fold{fold}"``.
    #
    # Expects model ``variant`` name, CV ``seed``, and 0-based ``fold`` index. Returns
    # the formatted identifier string used for trial JSON and prediction ``.npz`` files.
    return f"{variant}__seed{seed}__fold{fold}"


def run_fold(
    variant: str,
    seed: int,
    fold: int,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    fine_val: np.ndarray,
    coarse_val: np.ndarray,
    out: Path,
    data_sha256: str,
) -> dict[str, Any]:
    # Train one model variant on a single CV fold and save its out-of-fold predictions.
    #
    # Builds and fits ``build_pipeline(variant, seed=seed)`` on ``(X_train, y_train)``,
    # predicts on ``X_val``, evaluates all three views against ``y_val`` and ``fine_val``,
    # computes ``block_bootstrap_ci`` on ``seed == 42``, writes predictions to
    # ``out / 'predictions'`` and metadata to ``out / 'trials'``. Returns the trial
    # record dict (capturing any exception traceback without crashing the matrix).
    #
    # Invariant: preprocessing and estimation are fit exclusively on ``X_train``.
    tid = trial_id(variant, seed, fold)
    started = time.perf_counter()
    record: dict[str, Any] = {
        "trial_id": tid,
        "variant": variant,
        "family": FAMILY[variant],
        "preprocessing": PREPROCESSING[variant],
        "seed": seed,
        "fold": fold,
        "data_sha256": data_sha256,
        "n_train": len(X_train),
        "n_val": len(X_val),
        "status": "failed",
        "error": None,
        "metrics": None,
        "views": None,
        "bootstrap": None,
        "wall_s": None,
        "artifacts": {},
        "finished_at": None,
    }
    try:
        pipeline = build_pipeline(variant, seed=seed)
        record["config"] = {
            "estimator": type(pipeline.named_steps["model"]).__name__,
            "pipeline_steps": list(pipeline.named_steps),
        }
        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_val)[:, 1]
        views = compute_all_views(y_val, proba, fine_val)
        record["views"] = views
        record["metrics"] = views["row_weighted"]
        if seed == 42:
            # Confidence intervals only for the main seed, to keep records small.
            record["bootstrap"] = block_bootstrap_ci(y_val, proba, fine_val, coarse_val)
        record["status"] = "ok"
        pred_path = out / "predictions" / f"{tid}.npz"
        np.savez_compressed(
            pred_path,
            y_true=y_val,
            proba=proba,
            fine_keys=np.asarray(fine_val, dtype=np.uint64),
            coarse_keys=np.asarray(coarse_val, dtype=np.uint64),
        )
        record["artifacts"]["predictions"] = str(pred_path)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc(limit=6)
    record["wall_s"] = round(time.perf_counter() - started, 3)
    record["finished_at"] = datetime.now(timezone.utc).isoformat()
    trial_path = out / "trials" / f"{tid}.json"
    record["artifacts"]["trial_json"] = str(trial_path)
    trial_path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return record


def read_existing_trial_ids(out: Path) -> set[str]:
    # Collect previously recorded trial IDs from ``out`` so ``matrix`` can resume cleanly.
    #
    # Reads ``trial_id`` entries from ``out / 'trials.jsonl'`` (skipping malformed lines)
    # and stems from ``out / 'trials/*.json'``. Returns a set of existing trial ID strings.
    existing: set[str] = set()
    jsonl_path = out / "trials.jsonl"
    if jsonl_path.exists() and jsonl_path.stat().st_size > 0:
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("trial_id"):
                existing.add(str(record["trial_id"]))
    for trial_file in (out / "trials").glob("*.json"):
        existing.add(trial_file.stem)
    return existing


def write_metrics_table(records: list[dict[str, Any]], path: Path) -> None:
    # Write a Markdown summary table of trial metrics and wall times to ``path``.
    #
    # Expects a list of trial ``records`` returned by ``run_fold`` and destination ``path``.
    # Returns ``None``.
    header = "| trial | family | fold | status | roc_auc | pr_auc | f1 | brier | log_loss | wall_s |"
    lines = [header, "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for record in records:
        metrics = record.get("metrics") or {}
        values = [
            record["trial_id"],
            record["family"],
            str(record["fold"]),
            record["status"],
            f"{metrics.get('roc_auc', float('nan')):.4f}" if metrics else "-",
            f"{metrics.get('pr_auc', float('nan')):.4f}" if metrics else "-",
            f"{metrics.get('f1', float('nan')):.4f}" if metrics else "-",
            f"{metrics.get('brier', float('nan')):.4f}" if metrics else "-",
            f"{metrics.get('log_loss', float('nan')):.4f}" if metrics else "-",
            f"{record['wall_s']:.2f}" if record.get("wall_s") is not None else "-",
        ]
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_matrix(args) -> int:
    # Run the grouped cross-validation matrix across variants, seeds, and folds.
    #
    # Expects CLI ``args`` (``data``, ``out``, ``folds``, ``seed``, ``seeds``, ``family``,
    # ``variant``). Loads development rows, splits via ``StratifiedGroupKFold`` on
    # ``coarse_group_key``, skips any trial IDs already on disk, appends results to
    # ``trials.jsonl``, and updates ``matrix_manifest.json`` and ``last_run_metrics.md``.
    # Returns ``0`` on completion or ``1`` if validation fails or all new trials fail.
    #
    # Invariant: development data only; coarse booker groups never cross train/val folds.
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"BLOCKED: development CSV not found: {data_path}")
        return 1
    frame = load_dev(data_path)

    folds = args.folds
    if folds < 2:
        print("BLOCKED: --folds must be at least 2")
        return 1
    y = frame[TARGET].to_numpy(dtype=int)
    if len(np.unique(y)) != 2:
        print(f"BLOCKED: target {TARGET} is not binary in {data_path}")
        return 1
    X = frame[PREBOOKING_COLUMNS].copy()
    groups = coarse_group_key(frame)
    fine_keys = fine_group_key(frame)

    variants = select_variants(tuple(f for f in args.family if f != "all"), tuple(args.variant))
    if not variants:
        print("BLOCKED: no variants selected")
        return 1

    out = Path(args.out)
    for sub in ("trials", "predictions"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    jsonl_path = out / "trials.jsonl"
    if not jsonl_path.exists():
        jsonl_path.write_text("", encoding="utf-8")

    existing_trial_ids = read_existing_trial_ids(out)

    seeds = [int(value) for value in args.seeds.split(",") if value.strip()] if args.seeds else [args.seed]
    manifest_path = out / "matrix_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    manifest.update(
        {
            "status": "running",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "data": str(data_path),
            "data_sha256": sha256_file(data_path),
            "rows": len(frame),
            "target": TARGET,
            "seeds": seeds,
            "folds": folds,
            "grouped": True,
            "variants": sorted(set(variants) | set(manifest.get("variants", []))),
            "versions": {
                "python": platform.python_version(),
                "sklearn": sklearn.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    records: list[dict[str, Any]] = []
    for seed in seeds:
        # Whole coarse groups (same booker/agent) always stay in one fold.
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        fold_indices = list(splitter.split(X, y, groups))
        for variant in variants:
            for fold, (train_idx, val_idx) in enumerate(fold_indices):
                tid = trial_id(variant, seed, fold)
                if tid in existing_trial_ids:
                    print(f"SKIP {tid}: already exists")
                    continue
                record = run_fold(
                    variant,
                    seed,
                    fold,
                    X.iloc[train_idx],
                    y[train_idx],
                    X.iloc[val_idx],
                    y[val_idx],
                    fine_keys[val_idx],
                    groups[val_idx],
                    out,
                    manifest["data_sha256"],
                )
                records.append(record)
                append_jsonl(jsonl_path, record)
                existing_trial_ids.add(tid)
                metrics = record["metrics"] or {}
                print(
                    f"{record['status'].upper():7} {record['trial_id']:48} "
                    f"roc_auc={metrics.get('roc_auc', float('nan')):.4f} wall={record['wall_s']:.2f}s"
                )
                if record["status"] == "failed":
                    print(f"  error: {record['error']}")

    write_metrics_table(records, out / "last_run_metrics.md")
    manifest["status"] = "complete"
    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    manifest["resumed_existing_trials"] = len(existing_trial_ids) - len(records)
    manifest["trials_this_run"] = len(records)
    manifest["succeeded_this_run"] = sum(1 for record in records if record["status"] == "ok")
    manifest["failed_this_run"] = sum(1 for record in records if record["status"] == "failed")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"trials={len(records)} ok={manifest['succeeded_this_run']} failed={manifest['failed_this_run']} "
        f"resumed={manifest['resumed_existing_trials']}"
    )
    print(f"metrics table -> {out / 'last_run_metrics.md'}")
    if records and manifest["succeeded_this_run"] == 0:
        print("BLOCKED: no successful trials; see trials.jsonl for exact errors")
        return 1
    return 0


def suggest_params(family: str, trial: Any) -> dict[str, Any]:
    # Sample pipeline ``model__...`` hyperparameters from an Optuna ``trial``.
    #
    # Expects model ``family`` (``"logreg"``, ``"rf"``, ``"lgbm"``, or ``"xgboost"``) and
    # an Optuna ``trial``. Returns a parameter dict suitable for ``Pipeline.set_params``,
    # or raises ``ValueError`` for an unrecognized family.
    if family == "logreg":
        penalty = trial.suggest_categorical("penalty", ["l2", "l1"])
        return {
            "model__C": trial.suggest_float("C", 1e-3, 100.0, log=True),
            "model__penalty": penalty,
            "model__solver": "liblinear" if penalty == "l1" else "lbfgs",
        }
    if family == "rf":
        return {
            "model__n_estimators": trial.suggest_int("n_estimators", 200, 500),
            "model__max_depth": trial.suggest_int("max_depth", 10, 30),
            "model__min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 50),
            "model__max_features": trial.suggest_categorical("max_features", ["sqrt", 0.3, 0.5]),
            "model__criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
        }
    if family == "lgbm":
        return {
            "model__n_estimators": trial.suggest_int("n_estimators", 150, 1200),
            "model__learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "model__num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "model__min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
            "model__subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "model__subsample_freq": 1,
            "model__colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "model__reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "model__reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "model__min_data_per_group": trial.suggest_int("min_data_per_group", 50, 300),
            "model__cat_smooth": trial.suggest_float("cat_smooth", 5.0, 80.0),
        }
    if family == "xgboost":
        return {
            "model__n_estimators": trial.suggest_int("n_estimators", 300, 1200, step=100),
            "model__learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "model__max_depth": trial.suggest_int("max_depth", 3, 8),
            "model__min_child_weight": trial.suggest_float("min_child_weight", 1.0, 30.0, log=True),
            "model__subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "model__colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "model__reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "model__reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "model__gamma": trial.suggest_float("gamma", 0.0, 3.0),
        }
    raise ValueError(f"unknown tuning family: {family}")


def cmd_tune(args) -> int:
    # Run per-family Optuna hyperparameter tuning using 5-fold grouped CV on dev data.
    #
    # Expects CLI ``args`` (``data``, ``out``, ``family``, ``folds``, ``seed``, ``trials``,
    # ``fresh``). Optimizes mean out-of-fold ROC-AUC via ``TPESampler`` and
    # ``MedianPruner`` over ``StratifiedGroupKFold(coarse_group_key)`` splits, persisting
    # SQLite studies, ``<family>_optuna.json``, and ``<family>_trials.csv``. Returns ``0``
    # on success or ``1`` if data is missing or zero trials complete.
    #
    # Invariant: CV-only hyperparameter selection on ``train.csv``; study names include the
    # data SHA-256 prefix, fold count, and seed so stale studies are never reused.
    import optuna
    from sklearn.base import clone

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"BLOCKED: development CSV not found: {data_path}")
        return 1
    frame = load_dev(data_path)
    data_hash = sha256_file(data_path)
    X = frame[PREBOOKING_COLUMNS].copy()
    y = frame[TARGET].to_numpy(dtype=int)
    groups = coarse_group_key(frame)
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_indices = list(splitter.split(X, y, groups))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    families = args.family or ["logreg", "rf", "lgbm", "xgboost"]

    for family in families:
        base = build_pipeline(TUNE_BASE_VARIANTS[family], seed=args.seed)
        n_trials = args.trials if args.trials is not None else TUNE_TRIALS[family]

        def objective(trial, base=base, family=family):
            # Evaluate one Optuna ``trial`` across grouped CV folds and return mean ROC-AUC.
            params = suggest_params(family, trial)
            fold_scores: list[float] = []
            for step, (train_idx, val_idx) in enumerate(fold_indices, start=1):
                estimator = clone(base).set_params(**params)
                estimator.fit(X.iloc[train_idx], y[train_idx])
                proba = estimator.predict_proba(X.iloc[val_idx])[:, 1]
                fold_scores.append(float(roc_auc_score(y[val_idx], proba)))
                trial.report(float(np.mean(fold_scores)), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return float(np.mean(fold_scores))

        started = time.perf_counter()
        json_path = out / f"{family}_optuna.json"
        csv_path = out / f"{family}_trials.csv"
        storage_path = out / f"{family}_study.db"
        if getattr(args, "fresh", False) and storage_path.exists():
            storage_path.unlink()

        def persist(study, trial=None):
            # Optuna callback that writes ranked trial results to ``<family>_optuna.json``.
            completed = [t for t in study.trials if t.value is not None]
            if not completed:
                return
            ranked = sorted(completed, key=lambda t: -t.value)
            pruned_count = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
            payload = {
                "engine": "optuna",
                "sampler": "TPESampler(multivariate=True)",
                "pruner": "MedianPruner(n_startup_trials=5, n_warmup_steps=3)",
                "family": family,
                "base_variant": TUNE_BASE_VARIANTS[family],
                "scoring": "row_auc",
                "cv": "StratifiedGroupKFold(coarse_group_key)",
                "data_sha256": data_hash,
                "folds": args.folds,
                "seed": args.seed,
                "n_trials_requested": n_trials,
                "n_trials_completed": len(completed),
                "n_trials_pruned": int(pruned_count),
                "rows": len(frame),
                "elapsed_s": round(time.perf_counter() - started, 2),
                "best_value": float(ranked[0].value),
                "best_params": ranked[0].params,
                "top10": [
                    {"rank": rank, "value": float(t.value), "params": t.params}
                    for rank, t in enumerate(ranked[:10], start=1)
                ],
                "trials": [
                    {"number": t.number, "value": t.value, "state": str(t.state), "params": t.params}
                    for t in study.trials
                ],
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }
            json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        # The study name includes data hash, folds and seed so stale studies are never reused.
        study_name = f"{family}_{data_hash[:8]}_f{args.folds}_s{args.seed}"
        sampler = optuna.samplers.TPESampler(seed=args.seed, multivariate=True, n_startup_trials=8)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3)
        study = optuna.create_study(
            study_name=study_name,
            direction="maximize",
            sampler=sampler,
            pruner=pruner,
            storage=f"sqlite:///{storage_path.as_posix()}",
            load_if_exists=True,
        )
        study.optimize(objective, n_trials=n_trials, callbacks=[persist], catch=(Exception,))
        persist(study)
        study.trials_dataframe(attrs=("number", "state", "value", "duration", "params")).to_csv(csv_path, index=False)

        completed = [trial for trial in study.trials if trial.value is not None]
        if not completed:
            print(f"BLOCKED: no completed trials for {family}")
            return 1
        ranked = sorted(completed, key=lambda trial: -trial.value)
        pruned_count = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
        print(f"== {family} (base {TUNE_BASE_VARIANTS[family]}, row_auc) ==")
        print(
            f"rows={len(frame)} folds={args.folds} completed={len(completed)} "
            f"pruned={pruned_count} elapsed={time.perf_counter() - started:.1f}s"
        )
        print(f"best_cv_row_auc={ranked[0].value:.4f} params={ranked[0].params}")
        print(f"json -> {json_path}")
    return 0


def cmd_dimreduce(args) -> int:
    # Compare raw ``scaled_ohe`` features against PCA (95% variance) and LDA on baselines.
    #
    # Expects CLI ``args`` (``data``, ``out``, ``folds``, ``seed``, ``models``). Fits PCA
    # and LDA strictly inside each ``StratifiedGroupKFold`` training fold on development
    # data, writes ``pca-variance.csv``, ``pca-variance.png``, ``dimreduce_comparison.csv``,
    # and ``dimreduce_summary.json``. Returns ``0``.
    #
    # Invariant: development data only; preprocessors and reducers never see validation rows.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import Pipeline

    data_path = Path(args.data)
    frame = load_dev(data_path)
    X = frame[PREBOOKING_COLUMNS].copy()
    y = frame[TARGET].to_numpy(dtype=int)
    groups = coarse_group_key(frame)
    fine_keys = fine_group_key(frame)
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_indices = list(splitter.split(X, y, groups))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # PCA variance curve: the reducer is fitted per training fold, never on validation rows.
    curves = []
    for train_idx, _ in fold_indices:
        Xt = np.asarray(build_preprocessor("scaled_ohe").fit_transform(X.iloc[train_idx]), dtype=float)
        pca = PCA(n_components=min(Xt.shape[0], Xt.shape[1]), random_state=args.seed)
        pca.fit(Xt)
        curves.append(np.cumsum(pca.explained_variance_ratio_))
    max_n = min(len(curve) for curve in curves)
    mean_curve = np.mean([curve[:max_n] for curve in curves], axis=0)
    grid = sorted({n for n in (5, 10, 20, 30, 50, 75, 100, 150, 200, 300) if n <= max_n} | {max_n})
    pca_rows = [
        {"n_components": n, "cumulative_variance": round(float(mean_curve[n - 1]), 6)}
        for n in grid
    ]
    retained = next((row["n_components"] for row in pca_rows if row["cumulative_variance"] >= 0.95), grid[-1])
    pd.DataFrame(pca_rows).to_csv(out / "pca-variance.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([row["n_components"] for row in pca_rows], [row["cumulative_variance"] for row in pca_rows], marker="o")
    ax.axhline(0.95, linestyle="--", color="red", label="95% threshold")
    ax.axvline(retained, linestyle=":", color="green", label=f"retained n={retained}")
    ax.set_xlabel("n_components")
    ax.set_ylabel("Cumulative explained variance ratio")
    ax.set_title("PCA cumulative explained variance (fitted inside training folds)")
    ax.legend()
    fig.savefig(out / "pca-variance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    def make_pipeline(model_name: str, condition: str) -> Pipeline:
        # Build an unfitted ``scaled_ohe`` pipeline with optional ``raw``, ``pca``, or ``lda`` step.
        steps = [("preprocess", build_preprocessor("scaled_ohe"))]
        if condition == "pca":
            steps.append(("reduce", PCA(n_components=0.95, random_state=args.seed)))
        elif condition == "lda":
            steps.append(("reduce", LinearDiscriminantAnalysis()))
        steps.append(("model", build_model(model_name, args.seed)))
        return Pipeline(steps)

    comparison = []
    for model_name in args.models or DIMREDUCE_MODELS:
        for condition in ("raw", "pca", "lda"):
            rows, blocks, singles, prs, walls = [], [], [], [], []
            n_features = None
            for train_idx, val_idx in fold_indices:
                started = time.perf_counter()
                pipeline = make_pipeline(model_name, condition)
                pipeline.fit(X.iloc[train_idx], y[train_idx])
                proba = pipeline.predict_proba(X.iloc[val_idx])[:, 1]
                views = compute_all_views(y[val_idx], proba, fine_keys[val_idx])
                rows.append(views["row_weighted"]["roc_auc"])
                prs.append(views["row_weighted"]["pr_auc"])
                blocks.append(views["block_uniform"].get("roc_auc", np.nan))
                singles.append(views["singleton_only"].get("roc_auc", np.nan))
                walls.append(time.perf_counter() - started)
                n_features = int(pipeline[:-1].transform(X.iloc[val_idx]).shape[1])
            comparison.append(
                {
                    "condition": condition,
                    "model": model_name,
                    "n_features": n_features,
                    "row_weighted_roc_auc_mean": round(float(np.mean(rows)), 6),
                    "row_weighted_roc_auc_std": round(float(np.std(rows)), 6),
                    "row_weighted_pr_auc_mean": round(float(np.mean(prs)), 6),
                    "block_uniform_roc_auc_mean": round(float(np.nanmean(blocks)), 6),
                    "singleton_roc_auc_mean": round(float(np.nanmean(singles)), 6),
                    "wall_s_mean": round(float(np.mean(walls)), 3),
                }
            )
            print(
                f"{condition:5} {model_name:18} row={np.mean(rows):.4f} "
                f"block={np.nanmean(blocks):.4f} singleton={np.nanmean(singles):.4f} pr={np.mean(prs):.4f}"
            )
    pd.DataFrame(comparison).to_csv(out / "dimreduce_comparison.csv", index=False)

    summary = {
        "status": "complete",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "data": str(data_path),
        "data_sha256": sha256_file(data_path),
        "rows": len(frame),
        "target": TARGET,
        "folds": args.folds,
        "seed": args.seed,
        "cumulative_target": 0.95,
        "retained_n_components": retained,
        "pca_rows": pca_rows,
        "comparison": comparison,
    }
    (out / "dimreduce_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"retained n_components (95% variance): {retained}")
    print(f"outputs -> {out}")
    return 0


def load_predictions(results: Path, variant: str, seed: int) -> dict[str, Any]:
    # Load and concatenate all per-fold out-of-fold ``.npz`` predictions for one variant.
    #
    # Expects ``results`` directory, ``variant`` name, and ``seed``. Returns a dict with
    # concatenated ``y_true``, ``proba``, ``folds`` count, and optional ``fine_keys`` and
    # ``coarse_keys`` (or raises ``SystemExit`` if no matching files exist).
    pattern = f"{variant}__seed{seed}__fold*.npz"
    files = sorted((results / "predictions").glob(pattern))
    if not files:
        raise SystemExit(f"BLOCKED: no prediction files matching {pattern} in {results / 'predictions'}")
    y_parts, p_parts, fine_parts, coarse_parts = [], [], [], []
    for path in files:
        with np.load(path) as data:
            y_parts.append(data["y_true"])
            p_parts.append(data["proba"])
            if "fine_keys" in data:
                fine_parts.append(data["fine_keys"])
            if "coarse_keys" in data:
                coarse_parts.append(data["coarse_keys"])
    return {
        "y_true": np.concatenate(y_parts),
        "proba": np.concatenate(p_parts),
        "folds": len(files),
        "fine_keys": np.concatenate(fine_parts) if fine_parts else None,
        "coarse_keys": np.concatenate(coarse_parts) if coarse_parts else None,
    }


def cmd_sweep(args) -> int:
    # Compute calibration diagnostics and sweep decision thresholds on OOF predictions.
    #
    # Expects CLI ``args`` (``results``, ``out``, ``variant``, ``champion``, ``seed``,
    # ``bookings``). Scores Brier, log-loss, 10-bin ECE, and block-bootstrap CIs for the
    # tuned variants, plots ``calibration_curve.png``, and sweeps thresholds ``0.10..0.90``
    # plus the exact F1-optimal cutoff for ``args.champion``, writing ``calibration.json``,
    # ``threshold_sweep.json``, and ``threshold_sweep.md``. Returns ``0``.
    #
    # Invariant: operates strictly on development out-of-fold predictions; holdout is untouched.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = Path(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    calibration = {}
    for variant in args.variant or [v for v in ("logreg_tuned", "rf_tuned", "lgbm_tuned", "xgboost_tuned")]:
        try:
            prediction = load_predictions(results, variant, args.seed)
        except SystemExit as exc:
            print(str(exc))
            continue
        y_true, proba = prediction["y_true"], prediction["proba"]
        entry = {
            "folds": prediction["folds"],
            "rows": len(y_true),
            "brier": float(brier_score_loss(y_true, proba)),
            "log_loss": float(log_loss(y_true, np.clip(proba, 1e-12, 1 - 1e-12), labels=[0, 1])),
            "ece_10": expected_calibration_error(y_true, proba, bins=10),
        }
        if prediction["fine_keys"] is not None and prediction["coarse_keys"] is not None:
            entry["block_bootstrap_ci"] = block_bootstrap_ci(
                y_true, proba, prediction["fine_keys"], prediction["coarse_keys"]
            )
        calibration[variant] = entry
    (out / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")

    # Reliability diagram: average predicted probability vs observed rate per bucket.
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect")
    for variant in calibration:
        prediction = load_predictions(results, variant, args.seed)
        y_true, proba = prediction["y_true"], prediction["proba"]
        edges = np.linspace(0.0, 1.0, 11)
        index = np.clip(np.digitize(proba, edges[1:-1]), 0, 9)
        xs, ys = [], []
        for bucket in range(10):
            mask = index == bucket
            if mask.any():
                xs.append(float(proba[mask].mean()))
                ys.append(float(y_true[mask].mean()))
        ax.plot(xs, ys, marker="o", label=variant)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed cancellation rate")
    ax.set_title("Calibration (dev out-of-fold)")
    ax.legend(fontsize=7)
    fig.savefig(out / "calibration_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Sweep thresholds on the champion's dev OOF predictions, scaling counts to args.bookings.
    champion = args.champion or (args.variant[0] if args.variant else "lgbm_tuned")
    prediction = load_predictions(results, champion, args.seed)
    y_true, proba, folds = prediction["y_true"], prediction["proba"], prediction["folds"]
    thresholds = [round(t, 2) for t in np.arange(0.10, 0.9001, 0.05)]
    scale = args.bookings / len(y_true)
    rows = []
    for threshold in thresholds:
        pred = (proba >= threshold).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        row = {
            "threshold": threshold,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "caught_per_10k": round(tp * scale, 1),
            "missed_per_10k": round(fn * scale, 1),
            "false_alarms_per_10k": round(fp * scale, 1),
            "flagged_per_10k": round((tp + fp) * scale, 1),
        }
        for label, fn_weight, fp_weight in (("cost_1_2", 1.0, 2.0), ("cost_1_3", 1.0, 3.0)):
            row[label] = round((fn_weight * fn + fp_weight * fp) * scale, 1)
        rows.append(row)
    exact_thr, exact_f1 = find_f1_threshold(y_true, proba)
    best_f1 = max(rows, key=lambda row: row["f1"])
    payload = {
        "results_dir": str(results),
        "variant": champion,
        "seed": args.seed,
        "folds": folds,
        "rows": len(y_true),
        "bookings": args.bookings,
        "best_f1_threshold": round(float(exact_thr), 6),
        "best_f1_exact": round(float(exact_f1), 6),
        "best_f1_grid_threshold": best_f1["threshold"],
        "table": rows,
    }
    (out / "threshold_sweep.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Threshold sweep (development OOF)",
        "",
        f"Variant `{champion}`, seed {args.seed}, {folds} folds, {len(y_true)} rows, scaled to {args.bookings:,} bookings.",
        f"Exact OOF F1-optimal threshold: **{exact_thr:.4f}** (F1={exact_f1:.4f}); best 0.05-grid point: **{best_f1['threshold']:.2f}** (F1={best_f1['f1']:.4f}).",
        "",
        "| thr | precision | recall | F1 | flagged/10k | caught/10k | missed/10k | false alarms/10k | cost FN:FP=1:2 | cost FN:FP=1:3 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['threshold']:.2f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | "
            f"{row['flagged_per_10k']:.0f} | {row['caught_per_10k']:.0f} | {row['missed_per_10k']:.0f} | "
            f"{row['false_alarms_per_10k']:.0f} | {row['cost_1_2']:.0f} | {row['cost_1_3']:.0f} |"
        )
    (out / "threshold_sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"calibration -> {out / 'calibration.json'}")
    print(f"sweep        -> {out / 'threshold_sweep.md'}")
    return 0


def save_curves(y_true: np.ndarray, proba: np.ndarray, out: Path, threshold: float) -> list[str]:
    # Plot and save holdout ROC, precision-recall, and confusion-matrix figures.
    #
    # Expects binary labels ``y_true``, predicted probabilities ``proba``, output directory
    # ``out``, and decision cutoff ``threshold``. Saves ``holdout_roc.png``,
    # ``holdout_pr.png``, and ``holdout_confusion.png`` and returns their file paths.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_curve, roc_curve

    artifacts = []
    fpr, tpr, _ = roc_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label="model")
    ax.plot([0, 1], [0, 1], linestyle="--", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Holdout ROC")
    ax.legend()
    path = out / "holdout_roc.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(str(path))

    precision, recall, _ = precision_recall_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(recall, precision, label="model")
    ax.axhline(y_true.mean(), linestyle="--", label="prevalence")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Holdout PR")
    ax.legend()
    path = out / "holdout_pr.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(str(path))

    matrix = confusion_matrix(y_true, (proba >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay(matrix, display_labels=["not canceled", "canceled"]).plot(ax=ax, colorbar=False)
    ax.set_title(f"Holdout confusion @ {threshold:.2f}")
    path = out / "holdout_confusion.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(str(path))
    return artifacts


def cmd_audit(args) -> int:
    # Run the single, final evaluation of the chosen champion on the locked holdout split.
    #
    # Expects CLI ``args`` (``confirm_final``, ``force_overwrite``, ``results``, ``data``,
    # ``holdout``, ``lock``, ``variant``, ``threshold``, ``seed``, ``n_repeats``). Fits
    # ``args.variant`` once on full development data, scores ``args.holdout``, evaluates
    # metrics at ``0.5`` and ``args.threshold``, computes block-bootstrap CIs, saves curves
    # and permutation importances, and writes ``final_audit/final_audit.json``. Returns
    # ``0`` on success, ``1`` on missing files/variant or lock mismatch, or ``2`` if refused.
    #
    # Invariant: enforces single-use holdout governance — requires ``--confirm-final``,
    # verifies ``holdout.lock.json`` (``LOCKED`` + SHA-256), enforces ``assert_no_leakage``,
    # and refuses to overwrite an existing ``final_audit.json`` without ``--force-overwrite``.
    if not args.confirm_final:
        print("REFUSED: final holdout audit requires --confirm-final. Selection must be finished first.")
        return 2
    out = Path(args.results)
    audit_dir = out / "final_audit"
    audit_path = audit_dir / "final_audit.json"
    if audit_path.exists() and not args.force_overwrite:
        print(f"REFUSED: {audit_path} already exists; the holdout has already been read. Pass --force-overwrite to re-read.")
        return 2

    dev_path = Path(args.data)
    holdout_path = Path(args.holdout)
    lock_path = Path(args.lock)
    for path in (dev_path, holdout_path, lock_path):
        if not path.exists():
            print(f"BLOCKED: required file missing: {path}")
            return 1

    # Verify the holdout file is still locked and unmodified before reading any holdout labels.
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    current_hash = sha256_file(holdout_path)
    if lock.get("status") != "LOCKED" or current_hash != str(lock.get("holdout_sha256", "")):
        print(
            f"BLOCKED: holdout lock mismatch (expected {str(lock.get('holdout_sha256', ''))[:12]}, "
            f"found {current_hash[:12]})"
        )
        return 1

    dev = pd.read_csv(dev_path)
    holdout = pd.read_csv(holdout_path)
    assert_no_leakage([column for column in dev.columns if column != TARGET])
    assert_no_leakage([column for column in holdout.columns if column != TARGET])

    variant = args.variant
    if variant is None:
        print("BLOCKED: --variant is required (choose the champion from the development results)")
        return 1

    # Fit the chosen champion once on all development rows and score the locked holdout once.
    y_dev = dev[TARGET].to_numpy(dtype=int)
    y_hold = holdout[TARGET].to_numpy(dtype=int)
    pipeline = build_pipeline(variant, seed=args.seed)
    pipeline.fit(dev[PREBOOKING_COLUMNS], y_dev)
    proba = pipeline.predict_proba(holdout[PREBOOKING_COLUMNS])[:, 1]

    fine_hold = fine_group_key(holdout)
    coarse_hold = coarse_group_key(holdout)
    audit_dir.mkdir(parents=True, exist_ok=True)
    threshold = float(args.threshold)
    views_at_05 = compute_all_views(y_hold, proba, fine_hold, threshold=0.5)
    views_at_tuned = compute_all_views(y_hold, proba, fine_hold, threshold=threshold)
    bootstrap = block_bootstrap_ci(y_hold, proba, fine_hold, coarse_hold)
    metrics_at_05 = views_at_05["row_weighted"]
    metrics_at_tuned = views_at_tuned["row_weighted"]
    artifacts = save_curves(y_hold, proba, audit_dir, threshold)

    from sklearn.inspection import permutation_importance

    importance = permutation_importance(
        pipeline,
        holdout[PREBOOKING_COLUMNS],
        y_hold,
        scoring="roc_auc",
        n_repeats=max(1, args.n_repeats),
        random_state=args.seed,
        n_jobs=1,
    )
    # Raw column names only, because feature engineering happens inside the pipeline.
    importance_rows = sorted(
        [
            {
                "feature": feature,
                "importance_mean": float(importance.importances_mean[index]),
                "importance_std": float(importance.importances_std[index]),
            }
            for index, feature in enumerate(PREBOOKING_COLUMNS)
        ],
        key=lambda row: row["importance_mean"],
        reverse=True,
    )
    importance_path = audit_dir / "permutation_importance.csv"
    with importance_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("feature", "importance_mean", "importance_std"))
        writer.writeheader()
        writer.writerows(importance_rows)
    artifacts.append(str(importance_path))

    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(y_hold, (proba >= threshold).astype(int), labels=[0, 1])
    matrix_05 = confusion_matrix(y_hold, (proba >= 0.5).astype(int), labels=[0, 1])
    audit = {
        "status": "final_audit_complete",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "confirm_final": True,
        "variant": variant,
        "seed": args.seed,
        "threshold": threshold,
        "dev_rows": len(dev),
        "holdout_rows": len(holdout),
        "dev_sha256": sha256_file(dev_path),
        "holdout_sha256": current_hash,
        "lock_verified": True,
        "metrics_at_0_5": metrics_at_05,
        "metrics_at_tuned_threshold": metrics_at_tuned,
        "views_at_0_5": views_at_05,
        "views_at_tuned_threshold": views_at_tuned,
        "block_bootstrap_ci": bootstrap,
        "confusion_matrix": {
            "tn": int(matrix[0][0]),
            "fp": int(matrix[0][1]),
            "fn": int(matrix[1][0]),
            "tp": int(matrix[1][1]),
        },
        "confusion_matrix_at_0_5": {
            "tn": int(matrix_05[0][0]),
            "fp": int(matrix_05[0][1]),
            "fn": int(matrix_05[1][0]),
            "tp": int(matrix_05[1][1]),
        },
        "top_permutation_importance": importance_rows[:10],
        "artifacts": artifacts,
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    audit_path.write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    summary = {
        key: audit[key]
        for key in (
            "status",
            "variant",
            "metrics_at_0_5",
            "metrics_at_tuned_threshold",
            "confusion_matrix",
            "lock_verified",
        )
    }
    print(json.dumps(summary, indent=2))
    print(f"audit -> {audit_path}")
    return 0


def main(argv=None) -> int:
    # Parse CLI arguments for ``run.py`` and dispatch to the requested experiment subcommand.
    #
    # Optionally accepts ``argv`` (defaults to ``sys.argv``). Supports ``matrix``,
    # ``tune``, ``dimreduce``, ``sweep``, and ``audit``. Returns the integer exit code
    # from the chosen subcommand handler.
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Cross-validation matrix, Optuna tuning, PCA/LDA comparison, threshold sweep, holdout audit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("matrix", help="Run the model x seed x fold matrix on development data.")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", default=None)
    p.add_argument("--family", action="append", choices=list(FAMILIES) + ["all"], default=[])
    p.add_argument("--variant", action="append", default=[])
    p.set_defaults(func=cmd_matrix)

    p = sub.add_parser("tune", help="Optuna search per model family (TPE sampler + median pruner + SQLite).")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(DEFAULT_TUNE_OUT))
    p.add_argument("--family", action="append", choices=list(TUNE_BASE_VARIANTS), default=[])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trials", type=int, default=None, help="Override the per-family trial budget.")
    p.add_argument("--fresh", action="store_true", help="Delete existing SQLite study before searching.")
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("dimreduce", help="Compare raw features, PCA and LDA on baseline models.")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(DEFAULT_DIMREDUCE_OUT))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--models", action="append", default=[])
    p.set_defaults(func=cmd_dimreduce)

    p = sub.add_parser("sweep", help="Calibration and threshold sweep over out-of-fold predictions.")
    p.add_argument("--results", default=str(DEFAULT_OUT))
    p.add_argument("--out", default=str(DEFAULT_SWEEP_OUT))
    p.add_argument("--variant", action="append", default=[])
    p.add_argument("--champion", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bookings", type=int, default=10000)
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("audit", help="Single final holdout audit. Requires --confirm-final.")
    p.add_argument("--confirm-final", action="store_true")
    p.add_argument("--force-overwrite", action="store_true")
    p.add_argument("--results", default=str(DEFAULT_OUT))
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--holdout", default=str(DEFAULT_HOLDOUT))
    p.add_argument("--lock", default=str(DEFAULT_LOCK))
    p.add_argument("--variant", default=None)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-repeats", type=int, default=5)
    p.set_defaults(func=cmd_audit)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
