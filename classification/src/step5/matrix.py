"""Grouped cross-validation matrix runner across variants, seeds, and folds."""
from __future__ import annotations

import json
import platform
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

from classification.src.step1_schema import PREBOOKING_COLUMNS, TARGET, coarse_group_key, fine_group_key
from classification.src.step2_data import sha256_file
from classification.src.step4_models import FAMILY, PREPROCESSING, build_pipeline, select_variants
from classification.src.step5.metrics import block_bootstrap_ci, compute_all_views, load_dev


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one trial metadata dictionary as a single JSON line to ``path``.

    Expects output ``path`` and ``record`` dict (keys are sorted, non-JSON objects fall
    back to ``str``). Returns ``None``.
    """
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def trial_id(variant: str, seed: int, fold: int) -> str:
    """Build the canonical trial identifier ``"{variant}__seed{seed}__fold{fold}"``.

    Expects model ``variant`` name, CV ``seed``, and 0-based ``fold`` index. Returns
    the formatted identifier string used for trial JSON and prediction ``.npz`` files.
    """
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
    """Train one model variant on a single CV fold and save its out-of-fold predictions.

    Builds and fits ``build_pipeline(variant, seed=seed)`` on ``(X_train, y_train)``,
    predicts on ``X_val``, evaluates all three views against ``y_val`` and ``fine_val``,
    computes ``block_bootstrap_ci`` on ``seed == 42``, writes predictions to
    ``out / 'predictions'`` and metadata to ``out / 'trials'``. Returns the trial
    record dict (capturing any exception traceback without crashing the matrix).

    Invariant: preprocessing and estimation are fit exclusively on ``X_train``.
    """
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
    """Collect previously recorded trial IDs from ``out`` so ``matrix`` can resume cleanly.

    Reads ``trial_id`` entries from ``out / 'trials.jsonl'`` (skipping malformed lines)
    and stems from ``out / 'trials/*.json'``. Returns a set of existing trial ID strings.
    """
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
    """Write a Markdown summary table of trial metrics and wall times to ``path``.

    Expects a list of trial ``records`` returned by ``run_fold`` and destination ``path``.
    Returns ``None``.
    """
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
    """Run the grouped cross-validation matrix across variants, seeds, and folds.

    Expects CLI ``args`` (``data``, ``out``, ``folds``, ``seed``, ``seeds``, ``family``,
    ``variant``). Loads development rows, splits via ``StratifiedGroupKFold`` on
    ``coarse_group_key``, skips any trial IDs already on disk, appends results to
    ``trials.jsonl``, and updates ``matrix_manifest.json`` and ``last_run_metrics.md``.
    Returns ``0`` on completion or ``1`` if validation fails or all new trials fail.

    Invariant: development data only; coarse booker groups never cross train/val folds.
    """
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
