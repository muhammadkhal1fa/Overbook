"""Experiment runner: matrix, tuning, threshold sweep and the final holdout audit.

One CLI for every training-side experiment:
    python classification/run.py matrix --data data/processed/train.csv --folds 5
    python classification/run.py tune --trials 48
    python classification/run.py sweep --results classification/experiments/results/next_steps_eval
    python classification/run.py audit --confirm-final

Development data only, except ``audit`` which is the single final holdout evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import platform
import statistics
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
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.data import sha256_file
from classification.serve import group_key
from classification.models import (
    BANNED_COLUMNS,
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    REPRESENTATIONS,
    SMOKE_VARIANTS,
    TARGET,
    build_pipeline,
    missing_dependencies,
    select_variants,
)

RESULTS = ROOT / "classification" / "experiments" / "results"
DEFAULT_DATA = ROOT / "data" / "processed" / "train.csv"
DEFAULT_OUT = RESULTS
DEFAULT_TUNE_OUT = RESULTS / "next_steps" / "tuning"
DEFAULT_SWEEP_OUT = RESULTS / "next_steps"
DEFAULT_HOLDOUT = ROOT / "data" / "processed" / "holdout.csv"
DEFAULT_LOCK = ROOT / "data" / "processed" / "holdout.lock.json"


def compute_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= 0.5).astype(int)
    clipped = np.clip(proba, 1e-12, 1 - 1e-12)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, proba)),
        "log_loss": float(log_loss(y_true, clipped, labels=[0, 1])),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "positive_rate": float(y_true.mean()),
    }


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def run_fold(
    variant: Any,
    representation: str,
    seed: int,
    fold: int,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    out: Path,
    save_models: bool,
    save_predictions: bool,
) -> dict[str, Any]:
    trial_id = f"{variant.name}__seed{seed}__fold{fold}" if representation == "raw" else f"{variant.name}__{representation}__seed{seed}__fold{fold}"
    started = time.perf_counter()
    record: dict[str, Any] = {
        "trial_id": trial_id,
        "variant": variant.name,
        "representation": representation,
        "family": variant.family,
        "preprocessing": variant.preprocessing,
        "description": variant.description,
        "seed": seed,
        "fold": fold,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "status": "failed",
        "error": None,
        "metrics": None,
        "wall_s": None,
        "artifacts": {},
        "finished_at": None,
    }
    try:
        pipeline = build_pipeline(variant.name, seed=seed, representation=representation)
        params = {
            key: value for key, value in pipeline.get_params(deep=False).items()
            if key in ("preprocess", "model")
        }
        record["config"] = {
            "estimator": type(pipeline.named_steps["model"]).__name__,
            "estimator_params": {
                key: value for key, value in pipeline.named_steps["model"].get_params(deep=False).items()
                if not hasattr(value, "fit")
            },
            "pipeline_steps": list(params),
        }
        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_val)[:, 1]
        record["metrics"] = compute_metrics(y_val, proba)
        record["status"] = "ok"

        if save_predictions:
            pred_path = out / "predictions" / f"{trial_id}.npz"
            np.savez_compressed(pred_path, y_true=y_val, proba=proba)
            record["artifacts"]["predictions"] = str(pred_path)
        if save_models:
            import joblib

            model_path = out / "models" / f"{trial_id}.joblib"
            joblib.dump(pipeline, model_path, compress=3)
            record["artifacts"]["model"] = str(model_path)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc(limit=6)
    record["wall_s"] = round(time.perf_counter() - started, 3)
    record["finished_at"] = datetime.now(timezone.utc).isoformat()
    trial_path = out / "trials" / f"{trial_id}.json"
    trial_path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    record["artifacts"]["trial_json"] = str(trial_path)
    return record


def write_metrics_table(records: list[dict[str, Any]], path: Path) -> None:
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
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"BLOCKED: development CSV not found: {data_path}")
        print("Run: python classification/data.py prepare --input <H2.csv> --outdir data/processed --target IsCanceled")
        return 1
    frame = pd.read_csv(data_path)
    missing_columns = [column for column in FEATURES + [args.target] if column not in frame.columns]
    if missing_columns:
        print(f"BLOCKED: columns missing from {data_path}: {missing_columns}")
        return 1
    leaked = sorted(set(FEATURES) & BANNED_COLUMNS)
    if leaked or args.target in FEATURES:
        print(f"BLOCKED: leakage firewall violation in selected features: {leaked or [args.target]}")
        return 1

    if args.sample is not None and args.sample < len(frame):
        frame = frame.sample(n=args.sample, random_state=args.seed).reset_index(drop=True)
    elif args.smoke:
        frame = frame.sample(n=min(3000, len(frame)), random_state=args.seed).reset_index(drop=True)

    folds = args.folds if args.folds is not None else (2 if args.smoke else 3)
    if folds < 2:
        print("BLOCKED: --folds must be at least 2")
        return 1
    y = frame[args.target].to_numpy(dtype=int)
    if len(np.unique(y)) != 2:
        print(f"BLOCKED: target {args.target} is not binary in {data_path}")
        return 1
    X = frame[FEATURES].copy()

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
    for stale in (out / "predictions").glob("*.npz"):
        if not args.no_predictions:
            stale.unlink()
    jsonl_path = out / "trials.jsonl"

    existing_trial_ids: set[str] = set()
    if jsonl_path.exists() and jsonl_path.stat().st_size > 0:
        try:
            with jsonl_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        try:
                            rec = json.loads(line)
                            tid = rec.get("trial_id")
                            if tid:
                                existing_trial_ids.add(tid)
                        except json.JSONDecodeError:
                            pass
        except Exception:
            pass
    if not existing_trial_ids:
        for trial_file in (out / "trials").glob("*.json"):
            tid = trial_file.stem
            if tid:
                existing_trial_ids.add(tid)

    if not jsonl_path.exists():
        jsonl_path.write_text("", encoding="utf-8")

    if args.seeds:
        seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    else:
        seeds = [args.seed]
    if not seeds:
        print("BLOCKED: no seeds parsed from --seeds")
        return 1

    manifest: dict[str, Any] = {
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "data": str(data_path),
        "data_sha256": sha256_file(data_path),
        "rows": int(len(frame)),
        "columns": list(FEATURES),
        "target": args.target,
        "seed": seeds[0],
        "seeds": seeds,
        "folds": folds,
        "smoke": bool(args.smoke),
        "variants": [variant.name for variant in variants],
        "max_trials": args.max_trials,
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    (out / "matrix_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    records: list[dict[str, Any]] = []
    model_artifacts: dict[str, Any] = manifest.setdefault("model_artifacts", {})
    trial_budget = args.max_trials
    representations = args.representation or ["raw"]
    manifest["representations"] = representations
    manifest["grouped"] = bool(args.grouped)
    groups = group_key(frame) if args.grouped else None
    for seed in seeds:
        if args.grouped:
            splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
            fold_indices = list(splitter.split(X, y, groups))
        else:
            splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            fold_indices = list(splitter.split(X, y))
        for variant in variants:
            missing = missing_dependencies(variant)
            if missing:
                record = {
                    "trial_id": f"{variant.name}__seed{seed}__skipped",
                    "variant": variant.name,
                    "family": variant.family,
                    "preprocessing": variant.preprocessing,
                    "description": variant.description,
                    "seed": seed,
                    "fold": -1,
                    "n_train": 0,
                    "n_val": 0,
                    "status": "skipped",
                    "error": f"missing package(s): {', '.join(missing)}",
                    "metrics": None,
                    "wall_s": 0.0,
                    "artifacts": {},
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                }
                records.append(record)
                append_jsonl(jsonl_path, record)
                print(f"SKIP {variant.name}: {record['error']}")
                continue
            for representation in representations:
                for fold, (train_idx, val_idx) in enumerate(fold_indices):
                    if trial_budget is not None and len(records) >= trial_budget:
                        break
                    trial_id = f"{variant.name}__seed{seed}__fold{fold}" if representation == "raw" else f"{variant.name}__{representation}__seed{seed}__fold{fold}"
                    if trial_id in existing_trial_ids:
                        print(f"SKIP {trial_id}: already exists")
                        continue
                    record = run_fold(
                        variant,
                        representation,
                        seed,
                        fold,
                        X.iloc[train_idx],
                        y[train_idx],
                        X.iloc[val_idx],
                        y[val_idx],
                        out,
                        args.save_models,
                        not args.no_predictions,
                    )
                    records.append(record)
                    append_jsonl(jsonl_path, record)
                    model_rel = record["artifacts"].get("model")
                    if model_rel:
                        model_file = Path(model_rel)
                        model_artifacts[record["trial_id"]] = {
                            "variant": variant.name,
                            "representation": representation,
                            "seed": seed,
                            "fold": fold,
                            "path": model_rel,
                            "size_bytes": int(model_file.stat().st_size) if model_file.exists() else None,
                        }
                    metrics = record["metrics"] or {}
                    print(
                        f"{record['status'].upper():7} {record['trial_id']:52} "
                        f"roc_auc={metrics.get('roc_auc', float('nan')):.4f} wall={record['wall_s']:.2f}s"
                    )
                    if record["status"] == "failed":
                        print(f"  error: {record['error']}")
                if trial_budget is not None and len(records) >= trial_budget:
                    break
            if trial_budget is not None and len(records) >= trial_budget:
                break
        if trial_budget is not None and len(records) >= trial_budget:
            break

    write_metrics_table(records, out / "last_run_metrics.md")
    manifest["status"] = "complete"
    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    manifest["trials"] = len(records)
    manifest["succeeded"] = sum(1 for record in records if record["status"] == "ok")
    manifest["failed"] = sum(1 for record in records if record["status"] == "failed")
    manifest["skipped"] = sum(1 for record in records if record["status"] == "skipped")
    (out / "matrix_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"trials={len(records)} ok={manifest['succeeded']} failed={manifest['failed']} skipped={manifest['skipped']}")
    print(f"metrics table -> {out / 'last_run_metrics.md'}")
    if manifest["succeeded"] == 0:
        print("BLOCKED: no successful trials; see trials.jsonl for exact errors")
        return 1
    return 0


TUNE_BASE_VARIANTS = {
    "histgb": "histgb_plain",
    "lgbm": "lgbm_baseline",
    "xgb": "xgb_baseline",
    "catboost": "catboost_baseline",
    "svm": "svm_rbf_baseline",
}


def suggest_params(family: str, trial: Any) -> dict[str, Any]:
    if family == "histgb":
        return {
            "model__max_iter": trial.suggest_int("max_iter", 120, 600),
            "model__learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "model__max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 7, 63),
            "model__max_depth": trial.suggest_int("max_depth", 3, 12),
            "model__min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 80),
            "model__l2_regularization": trial.suggest_float("l2_regularization", 1e-4, 5.0, log=True),
            "model__max_bins": trial.suggest_int("max_bins", 160, 256),
        }
    if family == "lgbm":
        return {
            "model__n_estimators": trial.suggest_int("n_estimators", 100, 1200),
            "model__learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "model__num_leaves": trial.suggest_int("num_leaves", 7, 127),
            "model__min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "model__subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "model__colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "model__reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "model__reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if family == "xgb":
        return {
            "model__n_estimators": trial.suggest_int("n_estimators", 100, 1200),
            "model__max_depth": trial.suggest_int("max_depth", 2, 10),
            "model__learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "model__subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "model__colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "model__min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "model__reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "model__scale_pos_weight": trial.suggest_float("scale_pos_weight", 0.5, 4.0),
        }
    if family == "catboost":
        return {
            "model__iterations": trial.suggest_int("iterations", 200, 1200),
            "model__depth": trial.suggest_int("depth", 4, 10),
            "model__learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "model__l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.5, 20.0, log=True),
        }
    if family == "svm":
        return {
            "model__C": trial.suggest_float("C", 0.01, 100.0, log=True),
            "model__gamma": trial.suggest_float("gamma", 1e-4, 1.0, log=True),
        }
    raise ValueError(f"unknown tuning family: {family}")


def cmd_tune(args) -> int:
    import optuna
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_score

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"BLOCKED: development CSV not found: {data_path}")
        return 1
    frame = pd.read_csv(data_path)
    missing = [column for column in FEATURES + [args.target] if column not in frame.columns]
    if missing:
        print(f"BLOCKED: columns missing from {data_path}: {missing}")
        return 1
    leaked = sorted(set(FEATURES) & BANNED_COLUMNS)
    if leaked or args.target in FEATURES:
        print(f"BLOCKED: leakage firewall violation: {leaked or [args.target]}")
        return 1

    X = frame[FEATURES].copy()
    y = frame[args.target].to_numpy(dtype=int)
    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    families = args.family or ["histgb"]

    for family in families:
        base = build_pipeline(TUNE_BASE_VARIANTS[family], seed=args.seed)

        def objective(trial, base=base, family=family):
            params = suggest_params(family, trial)
            if family == "lgbm":
                params["model__subsample_freq"] = 1
            estimator = clone(base).set_params(**params)
            scores = cross_val_score(estimator, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
            return float(np.mean(scores))

        started = time.perf_counter()
        json_path = out / f"{family}_optuna_search.json"

        def persist(study, trial=None):
            completed = [t for t in study.trials if t.value is not None]
            if not completed:
                return
            ranked = sorted(completed, key=lambda t: -t.value)
            payload = {
                "engine": "optuna",
                "sampler": "TPESampler",
                "family": family,
                "base_variant": TUNE_BASE_VARIANTS[family],
                "scoring": "roc_auc",
                "folds": args.folds,
                "seed": args.seed,
                "n_trials": args.trials,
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

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.seed))
        study.optimize(objective, n_trials=args.trials, callbacks=[persist])
        persist(study)
        elapsed = time.perf_counter() - started

        completed = [trial for trial in study.trials if trial.value is not None]
        ranked = sorted(completed, key=lambda trial: -trial.value)
        if not ranked:
            print(f"BLOCKED: no completed trials for {family}")
            return 1

        print(f"== {family} (base {TUNE_BASE_VARIANTS[family]}) ==")
        print(f"rows={len(frame)} folds={args.folds} trials={len(completed)} elapsed={elapsed:.1f}s")
        print(f"best_cv_roc_auc={ranked[0].value:.4f} params={ranked[0].params}")
        print(f"json -> {json_path}")
    return 0


def load_trials(results: Path) -> list[dict[str, Any]]:
    path = results / "trials.jsonl"
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def best_variant(records: list[dict[str, Any]]) -> str:
    by_variant: dict[str, list[float]] = {}
    for record in records:
        if record.get("status") == "ok" and isinstance(record.get("metrics"), dict):
            by_variant.setdefault(record["variant"], []).append(float(record["metrics"]["roc_auc"]))
    if not by_variant:
        raise SystemExit("BLOCKED: no successful trials in trials.jsonl")
    return max(by_variant.items(), key=lambda item: statistics.fmean(item[1]))[0]


def load_predictions(results: Path, variant: str, seed: int):
    pattern = f"{variant}__seed{seed}__fold*.npz"
    files = sorted((results / "predictions").glob(pattern))
    if not files:
        raise SystemExit(f"BLOCKED: no prediction files matching {pattern} in {results / 'predictions'}")
    y_parts = []
    p_parts = []
    for path in files:
        with np.load(path) as data:
            y_parts.append(data["y_true"])
            p_parts.append(data["proba"])
    return np.concatenate(y_parts), np.concatenate(p_parts), len(files)


def sweep(y_true: np.ndarray, proba: np.ndarray, thresholds: list[float], bookings: int) -> list[dict[str, Any]]:
    scale = bookings / len(y_true)
    positives = int(y_true.sum())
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
        rows.append(
            {
                "threshold": threshold,
                "predicted_positive_rate": float(pred.mean()),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "caught_per_10k": round(tp * scale, 1),
                "missed_per_10k": round(fn * scale, 1),
                "false_alarms_per_10k": round(fp * scale, 1),
                "flagged_per_10k": round((tp + fp) * scale, 1),
                "actual_cancellations_per_10k": round(positives * scale, 1),
            }
        )
    return rows


def render_markdown(variant: str, seed: int, folds: int, rows: list[dict[str, Any]], bookings: int, y_true: np.ndarray) -> str:
    lines = [
        "# Decision threshold sweep (development data only)",
        "",
        f"Variant `{variant}`, seed {seed}, {folds} out-of-fold prediction sets covering all {len(y_true)} development rows.",
        f"Business view scales the development confusion matrix to {bookings:,} bookings "
        f"(base cancellation rate {y_true.mean():.4f}, i.e. {rows[0]['actual_cancellations_per_10k']:.0f} cancellations per {bookings:,}).",
        "",
        "| threshold | precision | recall | F1 | flagged / 10k | caught / 10k | missed / 10k | false alarms / 10k |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['threshold']:.1f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | "
            f"{row['flagged_per_10k']:.0f} | {row['caught_per_10k']:.0f} | {row['missed_per_10k']:.0f} | "
            f"{row['false_alarms_per_10k']:.0f} |"
        )
    lines.append("")
    return "\n".join(lines)


def cmd_sweep(args) -> int:
    results = Path(args.results)
    records = load_trials(results)
    thresholds = [float(value) for value in args.thresholds.split(",") if value.strip()]
    variants = args.variant or [best_variant(records)]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "results_dir": str(results),
        "seed": args.seed,
        "thresholds": thresholds,
        "bookings": args.bookings,
        "variants": {},
    }
    sections = []
    for variant in variants:
        y_true, proba, folds = load_predictions(results, variant, args.seed)
        rows = sweep(y_true, proba, thresholds, args.bookings)
        payload["variants"][variant] = {"folds": folds, "rows": int(len(y_true)), "table": rows}
        sections.append(render_markdown(variant, args.seed, folds, rows, args.bookings, y_true))
        print(f"== {variant} (folds={folds}, rows={len(y_true)}) ==")
        print(f"{'thr':>4} {'prec':>7} {'recall':>7} {'f1':>7} {'caught':>8} {'missed':>8} {'false':>8}")
        for row in rows:
            print(
                f"{row['threshold']:>4.1f} {row['precision']:>7.4f} {row['recall']:>7.4f} {row['f1']:>7.4f} "
                f"{row['caught_per_10k']:>8.0f} {row['missed_per_10k']:>8.0f} {row['false_alarms_per_10k']:>8.0f}"
            )

    markdown_path = out / "threshold_sweep.md"
    json_path = out / "threshold_sweep.json"
    markdown_path.write_text("\n".join(sections), encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"markdown -> {markdown_path}")
    print(f"json     -> {json_path}")
    return 0


def load_leader(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"leaderboard not found: {path}; run report.py first")
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") == "OK":
                return row
    raise RuntimeError("no OK-ranked variant in leaderboard; only a complete variant may be audited")


def save_curves(y_true: np.ndarray, proba: np.ndarray, out: Path) -> list[str]:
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
    roc_path = out / "holdout_roc.png"
    fig.savefig(roc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(str(roc_path))

    precision, recall, _ = precision_recall_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(recall, precision, label="model")
    ax.axhline(y_true.mean(), linestyle="--", label="prevalence")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Holdout PR")
    ax.legend()
    pr_path = out / "holdout_pr.png"
    fig.savefig(pr_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(str(pr_path))
    return artifacts


def cmd_audit(args) -> int:
    if not args.confirm_final:
        print("REFUSED: final holdout audit requires --confirm-final. Selection must be finished first.")
        return 2

    out = Path(args.results)
    audit_dir = out / "final_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    dev_path = Path(args.data)
    holdout_path = Path(args.holdout)
    lock_path = Path(args.lock)
    for path in (dev_path, holdout_path, lock_path, out / "leaderboard.csv"):
        if not path.exists():
            print(f"BLOCKED: required file missing: {path}")
            return 1

    for path in (dev_path, holdout_path):
        frame_columns = pd.read_csv(path, nrows=0).columns
        leaked = sorted(set(FEATURES) & BANNED_COLUMNS)
        if leaked:
            print(f"BLOCKED: leakage firewall violation in selected features for {path}: {leaked}")
            return 1
        missing = [column for column in FEATURES + [args.target] if column not in frame_columns]
        if missing:
            print(f"BLOCKED: columns missing from {path}: {missing}")
            return 1

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    current_hash = sha256_file(holdout_path)
    expected_hash = str(lock.get("holdout_sha256", ""))
    if lock.get("status") != "LOCKED" or current_hash != expected_hash:
        print(f"BLOCKED: holdout lock mismatch (expected {expected_hash[:12]}, found {current_hash[:12]})")
        return 1

    leader = load_leader(out / "leaderboard.csv")
    variant = str(leader["variant"])
    dev = pd.read_csv(dev_path)
    holdout = pd.read_csv(holdout_path)
    y_dev = dev[args.target].to_numpy(dtype=int)
    y_hold = holdout[args.target].to_numpy(dtype=int)
    X_dev = dev[FEATURES].copy()
    X_hold = holdout[FEATURES].copy()

    from sklearn.inspection import permutation_importance
    from sklearn.metrics import classification_report, confusion_matrix

    pipeline = build_pipeline(variant, seed=args.seed)
    pipeline.fit(X_dev, y_dev)
    proba = pipeline.predict_proba(X_hold)[:, 1]
    metrics = compute_metrics(y_hold, proba)
    matrix = confusion_matrix(y_hold, (proba >= 0.5).astype(int), labels=[0, 1])
    report = classification_report(y_hold, (proba >= 0.5).astype(int), output_dict=True, zero_division=0)
    artifacts = save_curves(y_hold, proba, audit_dir)

    importance = permutation_importance(
        pipeline,
        X_hold,
        y_hold,
        scoring="roc_auc",
        n_repeats=max(1, args.n_repeats),
        random_state=args.seed,
        n_jobs=1,
    )
    importance_rows = []
    for index, feature in enumerate(FEATURES):
        importance_rows.append(
            {
                "feature": feature,
                "importance_mean": float(importance.importances_mean[index]),
                "importance_std": float(importance.importances_std[index]),
            }
        )
    importance_rows.sort(key=lambda row: row["importance_mean"], reverse=True)
    importance_path = audit_dir / "permutation_importance.csv"
    with importance_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("feature", "importance_mean", "importance_std"))
        writer.writeheader()
        writer.writerows(importance_rows)
    artifacts.append(str(importance_path))

    audit = {
        "status": "final_audit_complete",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "confirm_final": True,
        "variant": variant,
        "leaderboard_roc_auc_mean": leader.get("roc_auc_mean"),
        "seed": args.seed,
        "threshold": 0.5,
        "dev_rows": int(len(dev)),
        "holdout_rows": int(len(holdout)),
        "dev_sha256": sha256_file(dev_path),
        "holdout_sha256": current_hash,
        "lock_verified": True,
        "metrics": metrics,
        "confusion_matrix": {
            "tn": int(matrix[0][0]),
            "fp": int(matrix[0][1]),
            "fn": int(matrix[1][0]),
            "tp": int(matrix[1][1]),
        },
        "classification_report": report,
        "top_permutation_importance": importance_rows[:10],
        "artifacts": artifacts,
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    audit_path = audit_dir / "final_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({key: audit[key] for key in ("status", "variant", "metrics", "confusion_matrix", "lock_verified")}, indent=2))
    print(f"audit -> {audit_path}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="run.py", description="Matrix, tuning, sweep and final holdout audit.")
    sub = parser.add_subparsers(dest="command", required=True)

    families = sorted({v.family for v in select_variants()})

    p = sub.add_parser("matrix", help="Run the model x preprocessing x fold matrix on development data.")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--target", default=TARGET)
    p.add_argument("--folds", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", default=None)
    p.add_argument("--sample", type=int, default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--family", action="append", choices=families + ["all"], default=[])
    p.add_argument("--variant", action="append", default=[])
    p.add_argument("--representation", action="append", choices=list(REPRESENTATIONS), default=[], help="Projection after preprocessing; repeatable. Default: raw.")
    p.add_argument("--grouped", action="store_true", help="Group folds by booking identity (use on the no-dedup dataset).")
    p.add_argument("--max-trials", type=int, default=None)
    p.add_argument("--save-models", action="store_true")
    p.add_argument("--no-predictions", action="store_true")
    p.set_defaults(func=cmd_matrix)

    p = sub.add_parser("tune", help="Optuna (TPE) hyperparameter search per model family.")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(DEFAULT_TUNE_OUT))
    p.add_argument("--target", default=TARGET)
    p.add_argument("--family", action="append", choices=list(TUNE_BASE_VARIANTS), default=[])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trials", type=int, default=60)
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("sweep", help="Decision-threshold sweep over out-of-fold predictions.")
    p.add_argument("--results", default=str(DEFAULT_SWEEP_OUT))
    p.add_argument("--variant", action="append", default=[])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--thresholds", default="0.3,0.4,0.5,0.6,0.7")
    p.add_argument("--bookings", type=int, default=10000)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("audit", help="Single final holdout audit. Requires --confirm-final.")
    p.add_argument("--confirm-final", action="store_true")
    p.add_argument("--results", default=str(DEFAULT_OUT))
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--holdout", default=str(DEFAULT_HOLDOUT))
    p.add_argument("--lock", default=str(DEFAULT_LOCK))
    p.add_argument("--target", default=TARGET)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-repeats", type=int, default=5)
    p.set_defaults(func=cmd_audit)

    args = parser.parse_args(argv)
    if getattr(args, "out", None) is None and args.command == "sweep":
        args.out = str(DEFAULT_SWEEP_OUT)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
