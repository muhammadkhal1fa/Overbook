"""Experiment runner: matrix, Optuna tuning, PCA/LDA study, dedup ablation, sweep, audit.

Development data only, except ``audit`` which is the single final holdout evaluation.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import platform
import statistics
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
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
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.data import sha256_file
from classification.features import (
    ENGINEERED_CAT_COLS,
    ENGINEERED_NUMERIC_COLS,
    HIGH_CARD_CAT_COLS,
    LOW_CARD_CAT_COLS,
    build_preprocessor,
)
from classification.models import (
    FAMILIES,
    REPRESENTATIONS,
    SMOKE_VARIANTS,
    TARGET,
    TUNED_PARAMS,
    build_pipeline,
    gpu_available,
    lgbm_device,
    missing_dependencies,
    select_variants,
    variant_by_name,
)
from classification.schema import MONTHS, PREBOOKING_COLUMNS, assert_no_leakage, coarse_group_key, fine_group_key

RESULTS = ROOT / "classification" / "experiments" / "results"
DEFAULT_DATA = ROOT / "data" / "processed" / "train.csv"
DEFAULT_OUT = RESULTS
DEFAULT_TUNE_OUT = RESULTS / "tuning"
DEFAULT_DIMREDUCE_OUT = RESULTS / "dimreduce"
DEFAULT_SWEEP_OUT = RESULTS / "sweep"
DEFAULT_HOLDOUT = ROOT / "data" / "processed" / "holdout.csv"
DEFAULT_LOCK = ROOT / "data" / "processed" / "holdout.lock.json"

TUNE_TRIALS = {
    "logreg": 40,
    "rf": 25,
    "lgbm": 60,
    "catboost": 30,
    "xgboost": 50,
    "mlp": 20,
}
TUNE_BASE_VARIANTS = {
    "logreg": "logreg_baseline",
    "rf": "rf_baseline",
    "lgbm": "lgbm_baseline",
    "catboost": "catboost_baseline",
    "xgboost": "xgboost_baseline",
    "mlp": "mlp_baseline",
}
DIMREDUCE_MODELS = ("logreg_baseline", "mlp_baseline", "rf_baseline", "lgbm_baseline")
TREE_DENSE_CONTROL_MODELS = {"rf_baseline", "rf_tuned", "lgbm_baseline", "lgbm_tuned", "catboost_baseline", "catboost_tuned", "xgboost_baseline", "xgboost_tuned"}


def load_dev(path: Path) -> pd.DataFrame:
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


def compute_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    return metric_view(y_true, proba, threshold)


def fine_block_sizes(fine_keys) -> np.ndarray:
    values = pd.Series(np.asarray(fine_keys))
    return values.map(values.value_counts()).to_numpy(dtype=float)


def compute_all_views(y_true, proba, fine_keys, threshold: float = 0.5) -> dict[str, Any]:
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
    """Exact F1-optimal probability threshold from the precision-recall curve."""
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
    drawn = rng.integers(0, n_blocks, size=n_blocks)
    counts = np.bincount(drawn, minlength=n_blocks)
    multiplicity = np.repeat(counts, lengths)
    return np.repeat(order, multiplicity)


def block_bootstrap_ci(y_true, proba, fine_keys, coarse_keys, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Fast vectorized coarse-block bootstrap 95% CIs (default 2,000 replicates)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    weights = 1.0 / fine_block_sizes(fine_keys)
    order, unique_blocks, lengths = _sorted_blocks(np.asarray(coarse_keys))
    n_blocks = int(len(unique_blocks))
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
        arr = np.asarray(values, dtype=float)
        return {
            "mean": float(arr.mean()) if len(arr) else None,
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else None,
            "ci_low": float(np.percentile(arr, 2.5)) if len(arr) else None,
            "ci_high": float(np.percentile(arr, 97.5)) if len(arr) else None,
            "n_boot": int(len(arr)),
        }

    return {
        "n_blocks": n_blocks,
        "n_rows": int(len(y)),
        "row_weighted_roc_auc": ci(row_aucs),
        "block_uniform_roc_auc": ci(block_aucs),
    }


def paired_block_bootstrap(
    y_true,
    prob_left,
    prob_right,
    fine_keys,
    coarse_keys,
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired coarse-block bootstrap for ``left - right`` across row & block-uniform ROC-AUC.

    Resamples whole coarse reservation blocks identically for both models, returning
    the observed delta, 95% percentile CI, and one-sided ``p_direction``.
    """
    y = np.asarray(y_true, dtype=int)
    p_left = np.asarray(prob_left, dtype=float)
    p_right = np.asarray(prob_right, dtype=float)
    weights = 1.0 / fine_block_sizes(fine_keys)
    coarse = np.asarray(coarse_keys)
    if not (len(y) == len(p_left) == len(p_right) == len(coarse)):
        raise ValueError("All arrays must have the same length.")

    obs_row = float(roc_auc_score(y, p_left) - roc_auc_score(y, p_right))
    obs_block = float(
        roc_auc_score(y, p_left, sample_weight=weights)
        - roc_auc_score(y, p_right, sample_weight=weights)
    )
    order, unique_blocks, lengths = _sorted_blocks(coarse)
    n_blocks = int(len(unique_blocks))
    rng = np.random.default_rng(seed)

    row_deltas: list[float] = []
    block_deltas: list[float] = []
    for _ in range(n_boot):
        idx = _resample_block_indices(order, n_blocks, lengths, rng)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        pl, pr, ww = p_left[idx], p_right[idx], weights[idx]
        row_deltas.append(float(roc_auc_score(yy, pl) - roc_auc_score(yy, pr)))
        block_deltas.append(
            float(roc_auc_score(yy, pl, sample_weight=ww) - roc_auc_score(yy, pr, sample_weight=ww))
        )

    def summarise(observed: float, values: list[float]) -> dict[str, Any]:
        arr = np.asarray(values, dtype=float)
        if arr.size == 0:
            return {"observed": observed, "mean": None, "std": None, "ci_low": None, "ci_high": None, "p_direction": None, "n_boot": 0}
        low, high = np.quantile(arr, [alpha / 2.0, 1.0 - alpha / 2.0])
        p_dir = float(np.mean(arr <= 0.0)) if observed > 0 else float(np.mean(arr >= 0.0))
        return {
            "observed": observed,
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "ci_low": float(low),
            "ci_high": float(high),
            "p_direction": p_dir,
            "n_boot": int(arr.size),
        }

    return {
        "n_blocks": n_blocks,
        "n_rows": int(len(y)),
        "alpha": float(alpha),
        "seed": int(seed),
        "row_weighted_roc_auc": summarise(obs_row, row_deltas),
        "block_uniform_roc_auc": summarise(obs_block, block_deltas),
    }


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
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
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def trial_id(variant: str, representation: str, seed: int, fold: int) -> str:
    if representation == "raw":
        return f"{variant}__seed{seed}__fold{fold}"
    return f"{variant}__{representation}__seed{seed}__fold{fold}"


def run_fold(
    variant: Any,
    representation: str,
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
    save_models: bool,
    save_predictions: bool,
) -> dict[str, Any]:
    tid = trial_id(variant.name, representation, seed, fold)
    started = time.perf_counter()
    record: dict[str, Any] = {
        "trial_id": tid,
        "variant": variant.name,
        "representation": representation,
        "family": variant.family,
        "preprocessing": variant.preprocessing if representation == "raw" else "linear_unsupervised",
        "description": variant.description,
        "seed": seed,
        "fold": fold,
        "data_sha256": data_sha256,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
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
        pipeline = build_pipeline(variant.name, seed=seed, representation=representation)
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
            record["bootstrap"] = block_bootstrap_ci(y_val, proba, fine_val, coarse_val)
        record["status"] = "ok"
        if save_predictions:
            pred_path = out / "predictions" / f"{tid}.npz"
            np.savez_compressed(
                pred_path, y_true=y_val, proba=proba,
                fine_keys=np.asarray(fine_val, dtype=np.uint64),
                coarse_keys=np.asarray(coarse_val, dtype=np.uint64),
            )
            record["artifacts"]["predictions"] = str(pred_path)
        if save_models:
            model_path = out / "models" / f"{tid}.joblib"
            joblib.dump(pipeline, model_path, compress=3)
            record["artifacts"]["model"] = str(model_path)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc(limit=6)
    record["wall_s"] = round(time.perf_counter() - started, 3)
    record["finished_at"] = datetime.now(timezone.utc).isoformat()
    trial_path = out / "trials" / f"{tid}.json"
    trial_path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    record["artifacts"]["trial_json"] = str(trial_path)
    return record


def read_existing_trial_ids(out: Path) -> set[str]:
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
    header = "| trial | family | fold | status | roc_auc | pr_auc | f1 | brier | log_loss | wall_s |"
    lines = [header, "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for record in records:
        metrics = record.get("metrics") or {}
        values = [
            record["trial_id"], record["family"], str(record["fold"]), record["status"],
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
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"BLOCKED: development CSV not found: {data_path}")
        return 1
    frame = load_dev(data_path)
    if args.sample is not None and args.sample < len(frame):
        frame = frame.sample(n=args.sample, random_state=args.seed).reset_index(drop=True)
    elif args.smoke:
        frame = frame.sample(n=min(3000, len(frame)), random_state=args.seed).reset_index(drop=True)

    folds = args.folds if args.folds is not None else (2 if args.smoke else 5)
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

    variants = list(select_variants(tuple(f for f in args.family if f != "all"), tuple(args.variant)))
    if args.smoke and not args.variant:
        names = set(SMOKE_VARIANTS) & {v.name for v in variants}
        variants = [variant for variant in variants if variant.name in names] or variants[:4]
    if not variants:
        print("BLOCKED: no variants selected")
        return 1

    out = Path(args.out)
    for sub in ("trials", "predictions", "models"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    jsonl_path = out / "trials.jsonl"
    if not jsonl_path.exists():
        jsonl_path.write_text("", encoding="utf-8")

    existing_trial_ids = read_existing_trial_ids(out)

    seeds = [int(value) for value in args.seeds.split(",") if value.strip()] if args.seeds else [args.seed]
    representations = args.representation or ["raw"]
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
            "rows": int(len(frame)),
            "target": TARGET,
            "seeds": seeds,
            "folds": folds,
            "grouped": bool(not args.no_grouped),
            "smoke": bool(args.smoke),
            "representations": representations,
            "variants": sorted({variant.name for variant in variants} | set(manifest.get("variants", []))),
            "max_trials": args.max_trials,
            "device": {"gpu_available": gpu_available(), "lgbm_device": lgbm_device()},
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
    budget = args.max_trials
    for seed in seeds:
        if args.no_grouped:
            splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            fold_indices = list(splitter.split(X, y))
        else:
            splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
            fold_indices = list(splitter.split(X, y, groups))
        for variant in variants:
            missing = missing_dependencies(variant)
            if missing:
                tid = f"{variant.name}__seed{seed}__skipped"
                if tid in existing_trial_ids:
                    continue
                record = {
                    "trial_id": tid, "variant": variant.name, "representation": "raw",
                    "family": variant.family, "preprocessing": variant.preprocessing,
                    "description": variant.description, "seed": seed, "fold": -1,
                    "n_train": 0, "n_val": 0, "status": "skipped",
                    "error": f"missing package(s): {', '.join(missing)}", "metrics": None,
                    "wall_s": 0.0, "artifacts": {},
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                }
                records.append(record)
                append_jsonl(jsonl_path, record)
                existing_trial_ids.add(tid)
                print(f"SKIP {variant.name}: {record['error']}")
                continue
            for representation in representations:
                for fold, (train_idx, val_idx) in enumerate(fold_indices):
                    if budget is not None and len(records) >= budget:
                        break
                    tid = trial_id(variant.name, representation, seed, fold)
                    if tid in existing_trial_ids:
                        print(f"SKIP {tid}: already exists")
                        continue
                    record = run_fold(
                        variant, representation, seed, fold,
                        X.iloc[train_idx], y[train_idx], X.iloc[val_idx], y[val_idx],
                        fine_keys[val_idx], groups[val_idx],
                        out, manifest["data_sha256"], args.save_models, not args.no_predictions,
                    )
                    records.append(record)
                    append_jsonl(jsonl_path, record)
                    existing_trial_ids.add(tid)
                    metrics = record["metrics"] or {}
                    print(
                        f"{record['status'].upper():7} {record['trial_id']:56} "
                        f"roc_auc={metrics.get('roc_auc', float('nan')):.4f} wall={record['wall_s']:.2f}s"
                    )
                    if record["status"] == "failed":
                        print(f"  error: {record['error']}")
                if budget is not None and len(records) >= budget:
                    break
            if budget is not None and len(records) >= budget:
                break
        if budget is not None and len(records) >= budget:
            break

    write_metrics_table(records, out / "last_run_metrics.md")
    manifest["status"] = "complete"
    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    manifest["resumed_existing_trials"] = len(existing_trial_ids) - len(records)
    manifest["trials_this_run"] = len(records)
    manifest["succeeded_this_run"] = sum(1 for record in records if record["status"] == "ok")
    manifest["failed_this_run"] = sum(1 for record in records if record["status"] == "failed")
    manifest["skipped_this_run"] = sum(1 for record in records if record["status"] == "skipped")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"trials={len(records)} ok={manifest['succeeded_this_run']} failed={manifest['failed_this_run']} "
        f"skipped={manifest['skipped_this_run']} resumed={manifest['resumed_existing_trials']}"
    )
    print(f"metrics table -> {out / 'last_run_metrics.md'}")
    if records and manifest["succeeded_this_run"] == 0:
        print("BLOCKED: no successful trials; see trials.jsonl for exact errors")
        return 1
    return 0


def suggest_params(family: str, trial: Any) -> dict[str, Any]:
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
    if family == "catboost":
        return {
            "model__iterations": trial.suggest_int("iterations", 400, 1200, step=100),
            "model__learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "model__depth": trial.suggest_int("depth", 4, 8),
            "model__l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            "model__random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
            "model__bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "model__border_count": trial.suggest_categorical("border_count", [64, 128, 254]),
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
    if family == "mlp":
        layers = trial.suggest_categorical(
            "hidden_layer_sizes", ["(64,)", "(128,)", "(128, 64)", "(256, 128)", "(128, 64, 32)"]
        )
        return {
            "model__hidden_layer_sizes": eval(layers),
            "model__alpha": trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
            "model__learning_rate_init": trial.suggest_float("learning_rate_init", 3e-4, 5e-3, log=True),
            "model__batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
        }
    raise ValueError(f"unknown tuning family: {family}")


def cmd_tune(args) -> int:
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
    fine_keys = fine_group_key(frame)
    fine_weights = 1.0 / fine_block_sizes(fine_keys)
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_indices = list(splitter.split(X, y, groups))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    families = args.family or ["logreg", "rf", "lgbm", "mlp"]
    objective_metric = getattr(args, "metric", "row_auc")

    for family in families:
        variant = variant_by_name(TUNE_BASE_VARIANTS[family])
        missing = missing_dependencies(variant)
        if missing:
            print(f"SKIP tune/{family}: missing package(s): {', '.join(missing)}")
            continue
        base = build_pipeline(TUNE_BASE_VARIANTS[family], seed=args.seed)
        n_trials = args.trials if args.trials is not None else TUNE_TRIALS[family]

        def objective(trial, base=base, family=family):
            params = suggest_params(family, trial)
            fold_scores: list[float] = []
            for step, (train_idx, val_idx) in enumerate(fold_indices, start=1):
                estimator = clone(base).set_params(**params)
                estimator.fit(X.iloc[train_idx], y[train_idx])
                proba = estimator.predict_proba(X.iloc[val_idx])[:, 1]
                row_auc = float(roc_auc_score(y[val_idx], proba))
                if objective_metric == "block_auc":
                    score = float(roc_auc_score(y[val_idx], proba, sample_weight=fine_weights[val_idx]))
                elif objective_metric == "balanced_auc":
                    blk = float(roc_auc_score(y[val_idx], proba, sample_weight=fine_weights[val_idx]))
                    score = 0.5 * (row_auc + blk)
                else:
                    score = row_auc
                fold_scores.append(score)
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
                "scoring": objective_metric,
                "cv": "StratifiedGroupKFold(coarse_group_key)",
                "data_sha256": data_hash,
                "folds": args.folds,
                "seed": args.seed,
                "n_trials_requested": n_trials,
                "n_trials_completed": len(completed),
                "n_trials_pruned": int(pruned_count),
                "rows": int(len(frame)),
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

        # Fingerprint study_name with data_sha256 + folds + seed + metric so stale studies never mix
        study_name = f"{family}_{objective_metric}_{data_hash[:8]}_f{args.folds}_s{args.seed}"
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
        print(f"== {family} (base {TUNE_BASE_VARIANTS[family]}, {objective_metric}) ==")
        print(f"rows={len(frame)} folds={args.folds} completed={len(completed)} pruned={pruned_count} elapsed={time.perf_counter() - started:.1f}s")
        print(f"best_cv_{objective_metric}={ranked[0].value:.4f} params={ranked[0].params}")
        print(f"json -> {json_path}")
    return 0


def base_feature_name(name: str) -> str:
    if name.startswith("missingindicator_"):
        return name[len("missingindicator_"):]
    if name.endswith("_freq"):
        return name[:-5]
    if name.endswith("_te"):
        return name[:-3]
    for column in sorted(ENGINEERED_CAT_COLS, key=len, reverse=True):
        if name == column or name.startswith(column + "_"):
            return column
    for column in sorted(ENGINEERED_NUMERIC_COLS, key=len, reverse=True):
        if name == column:
            return column
    return name


def cmd_dimreduce(args) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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

    curves = []
    for train_idx, _ in fold_indices:
        pre = build_preprocessor("linear_unsupervised")
        # Strictly unsupervised fit: never pass y to PCA preprocessing
        Xt = pre.fit_transform(X.iloc[train_idx])
        Xt = np.asarray(Xt, dtype=float)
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
    ax.plot([row["n_components"] for row in pca_rows], [row["cumulative_variance"] for row in pca_rows], marker="o", label="mean cumulative explained variance")
    ax.axhline(0.95, linestyle="--", color="red", label="95% threshold")
    ax.axvline(retained, linestyle=":", color="green", label=f"retained n={retained}")
    ax.set_xlabel("n_components")
    ax.set_ylabel("Cumulative explained variance ratio")
    ax.set_title("PCA cumulative explained variance (fitted inside training folds)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(out / "pca-variance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    comparison = []
    for model_name in args.models or DIMREDUCE_MODELS:
        variant = variant_by_name(model_name)
        if missing_dependencies(variant):
            print(f"SKIP dimreduce/{model_name}: missing {', '.join(missing_dependencies(variant))}")
            continue
        # Include dense_control (unsupervised OHE, no PCA) for tree models to isolate encoding vs rotation
        reps = ("raw", "dense_control", "pca", "lda") if model_name in TREE_DENSE_CONTROL_MODELS else ("raw", "pca", "lda")
        for representation in reps:
            rows, blocks, singles, prs, walls = [], [], [], [], []
            n_features = None
            for train_idx, val_idx in fold_indices:
                started = time.perf_counter()
                pipeline = build_pipeline(model_name, seed=args.seed, representation=representation)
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
                    "representation": representation,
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
                f"{representation:13} {model_name:18} row={np.mean(rows):.4f} "
                f"block={np.nanmean(blocks):.4f} singleton={np.nanmean(singles):.4f} pr={np.mean(prs):.4f}"
            )
    pd.DataFrame(comparison).to_csv(out / "dimreduce_comparison.csv", index=False)

    lda_sums: dict[str, float] = {}
    for train_idx, _ in fold_indices:
        pipeline = Pipeline(
            [("preprocess", build_preprocessor("linear_unsupervised")), ("lda", LinearDiscriminantAnalysis())]
        )
        pipeline.fit(X.iloc[train_idx], y[train_idx])
        names = pipeline.named_steps["preprocess"].get_feature_names_out()
        coef = np.abs(pipeline.named_steps["lda"].coef_.ravel())
        for name, weight in zip(names, coef):
            base = base_feature_name(str(name))
            lda_sums[base] = lda_sums.get(base, 0.0) + float(weight) / len(fold_indices)
    lda_rows = sorted(lda_sums.items(), key=lambda item: -item[1])
    with (out / "lda_coefficients.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["base_feature", "abs_coefficient_sum", "rank"])
        for rank, (base, weight) in enumerate(lda_rows, start=1):
            writer.writerow([base, f"{weight:.8f}", rank])

    pca_pipeline = Pipeline(
        [("preprocess", build_preprocessor("linear_unsupervised")), ("pca", PCA(n_components=0.95, random_state=args.seed))]
    )
    # Strictly unsupervised PCA fit (no y)
    pca_pipeline.fit(X)
    joblib.dump(pca_pipeline, out / "pca_pipeline.joblib", compress=3)
    lda_pipeline = Pipeline(
        [("preprocess", build_preprocessor("linear_unsupervised")), ("lda", LinearDiscriminantAnalysis())]
    )
    lda_pipeline.fit(X, y)
    joblib.dump(lda_pipeline, out / "lda_pipeline.joblib", compress=3)

    summary = {
        "status": "complete",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "data": str(data_path),
        "data_sha256": sha256_file(data_path),
        "rows": int(len(frame)),
        "target": TARGET,
        "folds": args.folds,
        "seed": args.seed,
        "cumulative_target": 0.95,
        "retained_n_components": retained,
        "pca_rows": pca_rows,
        "lda_top_features": [(base, round(weight, 6)) for base, weight in lda_rows[:10]],
        "comparison": comparison,
    }
    (out / "dimreduce_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"retained n_components (95% variance): {retained}")
    print(f"outputs -> {out}")
    return 0


def cv_regime(frame: pd.DataFrame, name: str, folds: int, seed: int, mode: str, dedup_train: bool = False) -> dict[str, Any]:
    X = frame[PREBOOKING_COLUMNS]
    y = frame[TARGET].to_numpy(dtype=int)
    if mode == "grouped":
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        fold_indices = list(splitter.split(X, y, coarse_group_key(frame)))
    else:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        fold_indices = list(splitter.split(X, y))
    fine = fine_group_key(frame)
    row_auc, block_auc, singleton_auc, brier = [], [], [], []
    for train_idx, val_idx in fold_indices:
        train_frame = frame.iloc[train_idx]
        if dedup_train:
            keys = pd.Series(fine_group_key(train_frame)).astype(str) + "|" + train_frame[TARGET].astype(str)
            train_frame = train_frame.loc[~keys.duplicated()]
        pipeline = build_pipeline(name, seed=seed)
        pipeline.fit(train_frame[PREBOOKING_COLUMNS], train_frame[TARGET])
        proba = pipeline.predict_proba(X.iloc[val_idx])[:, 1]
        views = compute_all_views(y[val_idx], proba, fine[val_idx])
        row_auc.append(views["row_weighted"]["roc_auc"])
        block_auc.append(views["block_uniform"].get("roc_auc", np.nan))
        singleton_auc.append(views["singleton_only"].get("roc_auc", np.nan))
        brier.append(views["row_weighted"]["brier"])

    def summarise(values) -> dict[str, float]:
        arr = np.asarray(values, dtype=float)
        return {"mean": round(float(np.nanmean(arr)), 6), "std": round(float(np.nanstd(arr)), 6)}

    return {
        "variant": name,
        "rows": int(len(frame)),
        "folds": folds,
        "seed": seed,
        "mode": mode,
        "dedup_train": dedup_train,
        "row_weighted_roc_auc": summarise(row_auc),
        "block_uniform_roc_auc": summarise(block_auc),
        "singleton_roc_auc": summarise(singleton_auc),
        "row_weighted_brier": summarise(brier),
    }


def cmd_dedup_ablation(args) -> int:
    train_path = Path(args.data_dir) / "train.csv"
    if not train_path.exists():
        print(f"BLOCKED: required file missing: {train_path}")
        return 1
    train = pd.read_csv(train_path)
    conditions = [
        ("keep_all_coarse_grouped", cv_regime(train, args.variant, args.folds, args.seed, "grouped", dedup_train=False)),
        ("dedup_train_coarse_grouped", cv_regime(train, args.variant, args.folds, args.seed, "grouped", dedup_train=True)),
        ("keep_all_random", cv_regime(train, args.variant, args.folds, args.seed, "random", dedup_train=False)),
    ]
    payload = {
        "variant": args.variant,
        "folds": args.folds,
        "seed": args.seed,
        "data_dir": str(args.data_dir),
        "train_rows": int(len(train)),
        "conditions": {name: result for name, result in conditions},
        "note": "Dev rows only. The locked holdout is never touched.",
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dedup_ablation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for name, result in conditions:
        row = result["row_weighted_roc_auc"]
        block = result["block_uniform_roc_auc"]
        singleton = result["singleton_roc_auc"]
        print(
            f"{name:28} row={row['mean']:.4f} block={block['mean']:.4f} "
            f"singleton={singleton['mean']:.4f} brier={result['row_weighted_brier']['mean']:.4f}"
        )
    print(f"json -> {out / 'dedup_ablation.json'}")
    return 0


def cmd_feature_ablation(args) -> int:
    """Dev-only 5-fold coarse-grouped ablation: Raw 24 pre-booking vs +Engineered features."""
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"BLOCKED: development CSV not found: {data_path}")
        return 1
    frame = load_dev(data_path)
    X = frame[PREBOOKING_COLUMNS].copy()
    y = frame[TARGET].to_numpy(dtype=int)
    groups = coarse_group_key(frame)
    fine = fine_group_key(frame)
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_indices = list(splitter.split(X, y, groups))

    models = args.models or list(DIMREDUCE_MODELS)
    rows: list[dict[str, Any]] = []
    for model_name in models:
        variant = variant_by_name(model_name)
        missing = missing_dependencies(variant)
        if missing:
            rows.append(
                {
                    "variant": model_name,
                    "feature_set": "skipped",
                    "status": "skipped",
                    "error": f"missing package(s): {', '.join(missing)}",
                }
            )
            print(f"SKIP {model_name}: missing {', '.join(missing)}")
            continue
        for feature_set in ("raw", "engineered"):
            row_aucs, block_aucs, single_aucs, briers, walls = [], [], [], [], []
            for train_idx, val_idx in fold_indices:
                started = time.perf_counter()
                pipeline = build_pipeline(model_name, seed=args.seed, representation="raw", feature_set=feature_set)
                pipeline.fit(X.iloc[train_idx], y[train_idx])
                proba = pipeline.predict_proba(X.iloc[val_idx])[:, 1]
                views = compute_all_views(y[val_idx], proba, fine[val_idx])
                row_aucs.append(views["row_weighted"]["roc_auc"])
                briers.append(views["row_weighted"]["brier"])
                block_aucs.append(views["block_uniform"].get("roc_auc", np.nan))
                single_aucs.append(views["singleton_only"].get("roc_auc", np.nan))
                walls.append(time.perf_counter() - started)
            entry = {
                "variant": model_name,
                "feature_set": feature_set,
                "status": "ok",
                "row_auc_mean": round(float(np.mean(row_aucs)), 6),
                "row_auc_std": round(float(np.std(row_aucs)), 6),
                "block_auc_mean": round(float(np.nanmean(block_aucs)), 6),
                "singleton_auc_mean": round(float(np.nanmean(single_aucs)), 6),
                "brier_mean": round(float(np.mean(briers)), 6),
                "wall_s_mean": round(float(np.mean(walls)), 3),
            }
            rows.append(entry)
            print(
                f"{model_name:18} {feature_set:10} row={entry['row_auc_mean']:.4f} "
                f"block={entry['block_auc_mean']:.4f} singleton={entry['singleton_auc_mean']:.4f} "
                f"brier={entry['brier_mean']:.4f}"
            )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "feature_ablation.csv", index=False)
    payload = {
        "status": "complete",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "data": str(data_path),
        "data_sha256": sha256_file(data_path),
        "rows": int(len(frame)),
        "folds": args.folds,
        "seed": args.seed,
        "results": rows,
    }
    (out / "feature_ablation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"outputs -> {out / 'feature_ablation.csv'}")
    return 0


def cmd_temporal_check(args) -> int:
    frame = load_dev(Path(args.data))
    arrival = pd.to_datetime(
        pd.DataFrame(
            {
                "year": pd.to_numeric(frame["ArrivalDateYear"], errors="coerce"),
                "month": frame["ArrivalDateMonth"].astype("string").str.strip().map(MONTHS),
                "day": pd.to_numeric(frame["ArrivalDateDayOfMonth"], errors="coerce"),
            }
        ),
        errors="coerce",
    )
    cutoff = pd.Timestamp(args.cutoff)
    past = (arrival < cutoff).to_numpy()
    future = (arrival >= cutoff).to_numpy()
    if not past.any() or not future.any():
        print(f"BLOCKED: cutoff {cutoff.date()} leaves an empty side (past={int(past.sum())}, future={int(future.sum())})")
        return 1
    pipeline = build_pipeline(args.variant, seed=args.seed)
    pipeline.fit(frame.loc[past, PREBOOKING_COLUMNS], frame.loc[past, TARGET])
    proba = pipeline.predict_proba(frame.loc[future, PREBOOKING_COLUMNS])[:, 1]
    views = compute_all_views(frame.loc[future, TARGET], proba, fine_group_key(frame)[future])
    payload = {
        "variant": args.variant,
        "cutoff": str(cutoff.date()),
        "train_rows": int(past.sum()),
        "test_rows": int(future.sum()),
        "train_positive_rate": round(float(frame.loc[past, TARGET].mean()), 6),
        "test_positive_rate": round(float(frame.loc[future, TARGET].mean()), 6),
        "views": views,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "temporal_check.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    row = views["row_weighted"]
    block = views["block_uniform"]
    singleton = views["singleton_only"]
    print(
        f"temporal: train<{cutoff.date()} rows={int(past.sum())} test rows={int(future.sum())} "
        f"row_auc={row['roc_auc']:.4f} block_auc={block.get('roc_auc', float('nan')):.4f} "
        f"singleton_auc={singleton.get('roc_auc', float('nan')):.4f}"
    )
    print(f"json -> {out / 'temporal_check.json'}")
    return 0


def load_predictions(results: Path, variant: str, seed: int, representation: str = "raw") -> dict[str, Any]:
    pattern = f"{variant}__seed{seed}__fold*.npz" if representation == "raw" else f"{variant}__{representation}__seed{seed}__fold*.npz"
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
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = Path(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    calibration = {}
    for variant in args.variant or [v for v in ("logreg_tuned", "rf_tuned", "lgbm_tuned", "mlp_tuned")]:
        try:
            prediction = load_predictions(results, variant, args.seed)
        except SystemExit as exc:
            print(str(exc))
            continue
        y_true, proba = prediction["y_true"], prediction["proba"]
        entry = {
            "folds": prediction["folds"],
            "rows": int(len(y_true)),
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
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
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
        "rows": int(len(y_true)),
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
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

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

    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

    matrix = confusion_matrix(y_true, (proba >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay(matrix, display_labels=["not canceled", "canceled"]).plot(ax=ax, colorbar=False)
    ax.set_title(f"Holdout confusion @ {threshold:.2f}")
    path = out / "holdout_confusion.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(str(path))
    return artifacts


def _logit(proba: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(np.asarray(proba, dtype=float), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -50.0, 50.0)))


def cmd_bootstrap(args) -> int:
    """Paired coarse-block bootstrap comparing two variants' pooled OOF predictions."""
    results = Path(args.results)
    left = load_predictions(results, args.left, args.seed, args.left_repr)
    right = load_predictions(results, args.right, args.seed, args.right_repr)
    if not np.array_equal(left["y_true"], right["y_true"]):
        raise SystemExit("BLOCKED: prediction files are not aligned on y_true")
    if left["fine_keys"] is None or left["coarse_keys"] is None:
        raise SystemExit("BLOCKED: prediction .npz files missing fine_keys/coarse_keys")
    if not np.array_equal(left["coarse_keys"], right["coarse_keys"]):
        raise SystemExit("BLOCKED: prediction files are not aligned on coarse_keys")

    result = paired_block_bootstrap(
        left["y_true"],
        left["proba"],
        right["proba"],
        left["fine_keys"],
        left["coarse_keys"],
        n_boot=args.n_boot,
        seed=args.seed,
        alpha=args.alpha,
    )
    payload = {
        "left": f"{args.left} ({args.left_repr})",
        "right": f"{args.right} ({args.right_repr})",
        "results_dir": str(results),
        **result,
    }
    out_path = Path(args.out) if args.out else results / "bootstrap" / f"{args.left}_{args.left_repr}_vs_{args.right}_{args.right_repr}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"json -> {out_path}")
    return 0


def cmd_ensemble(args) -> int:
    """Leakage-free unfitted OOF probability/logit ensemble evaluation (no meta-overfitting)."""
    results = Path(args.results)
    pred_dir = results / "predictions"
    if not pred_dir.exists():
        print(f"BLOCKED: predictions directory not found: {pred_dir}")
        return 1

    variants = list(args.variant)
    if not variants:
        discovered = sorted({
            path.name.split(f"__seed{args.seed}__fold")[0]
            for path in pred_dir.glob(f"*__seed{args.seed}__fold*.npz")
            if "__pca__" not in path.name and "__lda__" not in path.name and "__dense_control__" not in path.name
        })
        variants = discovered
    if len(variants) < 2:
        print(f"BLOCKED: ensemble needs at least 2 raw variants for seed {args.seed}; found {variants}")
        return 1

    loaded: dict[str, dict[str, Any]] = {}
    ref_y = ref_fine = ref_coarse = None
    for name in variants:
        data = load_predictions(results, name, args.seed, "raw")
        if ref_y is None:
            ref_y, ref_fine, ref_coarse = data["y_true"], data["fine_keys"], data["coarse_keys"]
        else:
            if not np.array_equal(ref_y, data["y_true"]):
                raise SystemExit(f"BLOCKED: y_true mismatch for {name}")
            if ref_coarse is not None and data["coarse_keys"] is not None and not np.array_equal(ref_coarse, data["coarse_keys"]):
                raise SystemExit(f"BLOCKED: coarse_keys mismatch for {name}")
        loaded[name] = data

    if ref_fine is None or ref_coarse is None:
        raise SystemExit("BLOCKED: OOF predictions missing fine_keys/coarse_keys")

    single_scores = {}
    for name, data in loaded.items():
        single_scores[name] = float(roc_auc_score(ref_y, data["proba"]))
    best_single = max(single_scores, key=single_scores.get)

    candidates: list[dict[str, Any]] = []
    candidate_probas: dict[str, np.ndarray] = {}
    max_size = min(3, len(variants))
    for size in range(2, max_size + 1):
        for combo in itertools.combinations(variants, size):
            stack_p = np.column_stack([loaded[m]["proba"] for m in combo])
            for kind, proba in (
                ("mean_prob", stack_p.mean(axis=1)),
                ("mean_logit", _sigmoid(np.column_stack([_logit(loaded[m]["proba"]) for m in combo]).mean(axis=1))),
            ):
                cname = f"{kind}__" + "+".join(combo)
                thr, best_f1 = find_f1_threshold(ref_y, proba)
                views = compute_all_views(ref_y, proba, ref_fine, threshold=thr)
                ece = expected_calibration_error(ref_y, proba, bins=10)
                candidate_probas[cname] = proba
                candidates.append(
                    {
                        "candidate": cname,
                        "type": kind,
                        "models": "+".join(combo),
                        "n_models": size,
                        "row_roc_auc": round(views["row_weighted"]["roc_auc"], 6),
                        "block_roc_auc": round(views["block_uniform"].get("roc_auc", float("nan")), 6),
                        "singleton_roc_auc": round(views["singleton_only"].get("roc_auc", float("nan")), 6),
                        "pr_auc": round(views["row_weighted"]["pr_auc"], 6),
                        "brier": round(views["row_weighted"]["brier"], 6),
                        "log_loss": round(views["row_weighted"]["log_loss"], 6),
                        "ece_10": round(ece, 6),
                        "threshold": round(thr, 6),
                        "f1": round(best_f1, 6),
                    }
                )

    candidates.sort(key=lambda r: (r["row_roc_auc"], r["block_roc_auc"]), reverse=True)
    winner = candidates[0]
    boot = paired_block_bootstrap(
        ref_y,
        candidate_probas[winner["candidate"]],
        loaded[best_single]["proba"],
        ref_fine,
        ref_coarse,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(candidates).to_csv(out / "candidate_comparison.csv", index=False)
    np.savez_compressed(
        out / "oof_predictions.npz",
        y_true=ref_y,
        proba=candidate_probas[winner["candidate"]],
        fine_keys=np.asarray(ref_fine, dtype=np.uint64),
        coarse_keys=np.asarray(ref_coarse, dtype=np.uint64),
    )
    summary = {
        "status": "complete",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "results_dir": str(results),
        "seed": args.seed,
        "base_single_row_auc": single_scores,
        "best_single": best_single,
        "winner": winner,
        "paired_bootstrap_vs_best_single": boot,
        "candidates_evaluated": len(candidates),
    }
    (out / "ensemble_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"best_single: {best_single} row_auc={single_scores[best_single]:.4f}")
    print(
        f"winner: {winner['candidate']} row={winner['row_roc_auc']:.4f} "
        f"block={winner['block_roc_auc']:.4f} singleton={winner['singleton_roc_auc']:.4f} "
        f"brier={winner['brier']:.4f} ece={winner['ece_10']:.4f}"
    )
    rb = boot["row_weighted_roc_auc"]
    print(f"paired delta vs {best_single}: {rb['observed']:+.4f} 95% CI ({rb['ci_low']:+.4f}, {rb['ci_high']:+.4f}) p={rb['p_direction']:.4f}")
    print(f"outputs -> {out}")
    return 0


def cmd_audit(args) -> int:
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

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    current_hash = sha256_file(holdout_path)
    if lock.get("status") != "LOCKED" or current_hash != str(lock.get("holdout_sha256", "")):
        print(f"BLOCKED: holdout lock mismatch (expected {str(lock.get('holdout_sha256', ''))[:12]}, found {current_hash[:12]})")
        return 1

    dev = pd.read_csv(dev_path)
    holdout = pd.read_csv(holdout_path)
    assert_no_leakage([column for column in dev.columns if column != TARGET])
    assert_no_leakage([column for column in holdout.columns if column != TARGET])

    variant = args.variant
    if variant is None:
        leaderboard = out / "leaderboard.csv"
        if not leaderboard.exists():
            print("BLOCKED: no --variant given and no leaderboard.csv to pick a champion from")
            return 1
        with leaderboard.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("status") == "OK":
                    variant = row["variant"]
                    break
        if variant is None:
            print("BLOCKED: no OK-ranked variant in leaderboard.csv")
            return 1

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
        pipeline, holdout[PREBOOKING_COLUMNS], y_hold, scoring="roc_auc",
        n_repeats=max(1, args.n_repeats), random_state=args.seed, n_jobs=1,
    )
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
        "dev_rows": int(len(dev)),
        "holdout_rows": int(len(holdout)),
        "dev_sha256": sha256_file(dev_path),
        "holdout_sha256": current_hash,
        "lock_verified": True,
        "metrics_at_0_5": metrics_at_05,
        "metrics_at_tuned_threshold": metrics_at_tuned,
        "views_at_0_5": views_at_05,
        "views_at_tuned_threshold": views_at_tuned,
        "block_bootstrap_ci": bootstrap,
        "confusion_matrix": {
            "tn": int(matrix[0][0]), "fp": int(matrix[0][1]),
            "fn": int(matrix[1][0]), "tp": int(matrix[1][1]),
        },
        "confusion_matrix_at_0_5": {
            "tn": int(matrix_05[0][0]), "fp": int(matrix_05[0][1]),
            "fn": int(matrix_05[1][0]), "tp": int(matrix_05[1][1]),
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
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({key: audit[key] for key in ("status", "variant", "metrics_at_0_5", "metrics_at_tuned_threshold", "confusion_matrix", "lock_verified")}, indent=2))
    print(f"audit -> {audit_path}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="run.py", description="Matrix, tuning, dimreduce, ablation, sweep and final holdout audit.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("matrix", help="Run the model x representation x seed x fold matrix on development data.")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--folds", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", default=None)
    p.add_argument("--sample", type=int, default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--family", action="append", choices=list(FAMILIES) + ["all"], default=[])
    p.add_argument("--variant", action="append", default=[])
    p.add_argument("--representation", action="append", choices=list(REPRESENTATIONS), default=[])
    p.add_argument("--no-grouped", action="store_true", help="Use plain StratifiedKFold instead of coarse-grouped folds.")
    p.add_argument("--max-trials", type=int, default=None)
    p.add_argument("--save-models", action="store_true")
    p.add_argument("--no-predictions", action="store_true")
    p.set_defaults(func=cmd_matrix)

    p = sub.add_parser("tune", help="Optuna (multivariate TPE + MedianPruner + SQLite) search per model family.")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(DEFAULT_TUNE_OUT))
    p.add_argument("--family", action="append", choices=list(TUNE_BASE_VARIANTS), default=[])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trials", type=int, default=None, help="Override the per-family trial budget.")
    p.add_argument("--metric", choices=["row_auc", "block_auc", "balanced_auc"], default="row_auc")
    p.add_argument("--fresh", action="store_true", help="Delete existing SQLite study before searching.")
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("dimreduce", help="Leakage-free PCA/LDA study on development data.")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(DEFAULT_DIMREDUCE_OUT))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--models", action="append", default=[])
    p.set_defaults(func=cmd_dimreduce)

    p = sub.add_parser("dedup-ablation", help="Dev-only duplicate-handling ablation.")
    p.add_argument("--data-dir", default=str(ROOT / "data" / "processed"))
    p.add_argument("--out", default=str(RESULTS / "dedup_ablation"))
    p.add_argument("--variant", default="lgbm_baseline")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_dedup_ablation)

    p = sub.add_parser("feature-ablation", help="Dev-only 5-fold coarse-grouped Raw-24 vs Engineered ablation.")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(RESULTS / "feature_ablation"))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--models", action="append", default=[])
    p.set_defaults(func=cmd_feature_ablation)

    p = sub.add_parser("temporal-check", help="Forward-in-time sanity check on development data.")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(RESULTS / "temporal_check"))
    p.add_argument("--variant", default="lgbm_tuned")
    p.add_argument("--cutoff", default="2017-01-01")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_temporal_check)

    p = sub.add_parser("sweep", help="Calibration and threshold sweep over out-of-fold predictions.")
    p.add_argument("--results", default=str(DEFAULT_OUT))
    p.add_argument("--out", default=str(DEFAULT_SWEEP_OUT))
    p.add_argument("--variant", action="append", default=[])
    p.add_argument("--champion", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bookings", type=int, default=10000)
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("bootstrap", help="Paired coarse-block bootstrap comparing two variants on OOF predictions.")
    p.add_argument("--results", default=str(DEFAULT_OUT))
    p.add_argument("--left", required=True, help="Challenger variant name.")
    p.add_argument("--right", required=True, help="Baseline variant name.")
    p.add_argument("--left-repr", default="raw", choices=list(REPRESENTATIONS))
    p.add_argument("--right-repr", default="raw", choices=list(REPRESENTATIONS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_bootstrap)

    p = sub.add_parser("ensemble", help="Leakage-free unfitted OOF probability/logit ensemble evaluation.")
    p.add_argument("--results", default=str(DEFAULT_OUT))
    p.add_argument("--out", default=str(RESULTS / "ensemble"))
    p.add_argument("--variant", action="append", default=[])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-boot", type=int, default=2000)
    p.set_defaults(func=cmd_ensemble)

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
