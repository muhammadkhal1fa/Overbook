from __future__ import annotations

import argparse
import hashlib
import importlib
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
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from classification.experiments.models import (
    BANNED_COLUMNS,
    FEATURES,
    SMOKE_VARIANTS,
    TARGET,
    VARIANT_NAMES,
    build_pipeline,
    missing_dependencies,
    select_variants,
)

DEFAULT_DATA = ROOT / "data" / "processed" / "train.csv"
DEFAULT_OUT = Path(__file__).resolve().parent / "results"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    trial_id = f"{variant.name}__seed{seed}__fold{fold}"
    started = time.perf_counter()
    record: dict[str, Any] = {
        "trial_id": trial_id,
        "variant": variant.name,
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
        pipeline = build_pipeline(variant.name, seed=seed)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the model x preprocessing x stratified-fold matrix on development data only."
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Development CSV from the cleaning pipeline.")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Results directory (gitignored).")
    parser.add_argument("--target", default=TARGET, help="Label column name.")
    parser.add_argument("--folds", type=int, default=None, help="Stratified folds; default 3 (2 with --smoke).")
    parser.add_argument("--seed", type=int, default=42, help="Seed for split and estimators.")
    parser.add_argument("--seeds", default=None, help="Comma-separated seeds; overrides --seed and loops the full matrix per seed.")
    parser.add_argument("--sample", type=int, default=None, help="Optional row cap drawn from development data.")
    parser.add_argument("--smoke", action="store_true", help="Small sample, 2 folds, 4 representative variants.")
    family_action = parser.add_argument("--family", action="append", choices=None, default=[], help="Limit to a model family; repeatable.")
    parser.add_argument("--variant", action="append", default=[], help="Explicit variant name; repeatable.")
    parser.add_argument("--max-trials", type=int, default=None, help="Cap on variant x fold trials.")
    parser.add_argument("--save-models", action="store_true", help="Also pickle each fitted pipeline.")
    parser.add_argument("--no-predictions", action="store_true", help="Do not store fold probabilities as npz.")
    args = parser.parse_args(argv)

    families = sorted({v.family for v in select_variants()})
    family_action.choices = families + ["all"]

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"BLOCKED: development CSV not found: {data_path}")
        print("Run: python classification/data_cleaning/run_cleaning.py --input <H2.csv> --outdir data/processed --target IsCanceled")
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
        "families": families,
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
    for seed in seeds:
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
            for fold, (train_idx, val_idx) in enumerate(fold_indices):
                if trial_budget is not None and len(records) >= trial_budget:
                    break
                trial_id = f"{variant.name}__seed{seed}__fold{fold}"
                if trial_id in existing_trial_ids:
                    print(f"SKIP {trial_id}: already exists")
                    continue
                record = run_fold(
                    variant,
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


if __name__ == "__main__":
    sys.exit(main())
