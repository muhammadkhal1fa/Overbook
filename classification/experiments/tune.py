from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from classification.experiments.models import (
    BANNED_COLUMNS,
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    build_preprocessor,
)

DEFAULT_DATA = ROOT / "data" / "processed" / "train.csv"
DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "next_steps" / "tuning"


def categorical_indices() -> list[int]:
    return list(range(len(NUMERIC_FEATURES), len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)))


def build_search(seed: int) -> tuple[Pipeline, dict[str, Any]]:
    model = HistGradientBoostingClassifier(
        early_stopping=True,
        validation_fraction=0.1,
        categorical_features=categorical_indices(),
        random_state=seed,
    )
    pipeline = Pipeline([("preprocess", build_preprocessor("ordinal")), ("model", model)])
    space = {
        "model__max_iter": randint(120, 600),
        "model__learning_rate": loguniform(0.01, 0.15),
        "model__max_leaf_nodes": randint(7, 63),
        "model__max_depth": randint(3, 12),
        "model__min_samples_leaf": randint(10, 80),
        "model__l2_regularization": loguniform(1e-4, 5.0),
        "model__max_bins": randint(160, 256),
    }
    return pipeline, space


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Randomised hyperparameter search for the histgb family on development data only.")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)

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
    estimator, space = build_search(args.seed)
    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    search = RandomizedSearchCV(
        estimator,
        param_distributions=space,
        n_iter=args.trials,
        scoring="roc_auc",
        cv=cv,
        random_state=args.seed,
        n_jobs=args.jobs,
        refit=False,
        verbose=0,
        return_train_score=False,
    )

    started = time.perf_counter()
    search.fit(X, y)
    elapsed = time.perf_counter() - started

    results = search.cv_results_
    order = np.argsort(-results["mean_test_score"])
    trials = []
    for rank, index in enumerate(order, start=1):
        trials.append(
            {
                "rank": rank,
                "mean_test_roc_auc": float(results["mean_test_score"][index]),
                "std_test_roc_auc": float(results["std_test_score"][index]),
                "mean_fit_s": float(results["mean_fit_time"][index]),
                "params": {key: float(value) if isinstance(value, (np.floating, float)) else int(value) if isinstance(value, (np.integer, int)) else value for key, value in results["params"][index].items()},
            }
        )

    payload = {
        "search": "RandomizedSearchCV",
        "estimator": "HistGradientBoostingClassifier",
        "preprocessing": "ordinal",
        "scoring": "roc_auc",
        "folds": args.folds,
        "seed": args.seed,
        "n_iter": args.trials,
        "rows": int(len(frame)),
        "trials_ran": len(trials),
        "elapsed_s": round(elapsed, 2),
        "best_mean_test_roc_auc": trials[0]["mean_test_roc_auc"],
        "best_std_test_roc_auc": trials[0]["std_test_roc_auc"],
        "best_params": trials[0]["params"],
        "trials": trials,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "histgb_random_search.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"rows={len(frame)} folds={args.folds} trials={len(trials)} elapsed={elapsed:.1f}s")
    print(f"best_cv_roc_auc={trials[0]['mean_test_roc_auc']:.4f} std={trials[0]['std_test_roc_auc']:.4f}")
    print("best_params:")
    for key, value in trials[0]["params"].items():
        print(f"  {key} = {value}")
    print("top10:")
    for trial in trials[:10]:
        print(f"  {trial['rank']:>2} auc={trial['mean_test_roc_auc']:.4f} std={trial['std_test_roc_auc']:.4f} params={trial['params']}")
    print(f"json -> {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
