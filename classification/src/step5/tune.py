"""Optuna hyperparameter tuning stage on grouped development cross-validation."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from classification.src.step1_schema import PREBOOKING_COLUMNS, TARGET, coarse_group_key
from classification.src.step2_data import sha256_file
from classification.src.step4_models import build_pipeline
from classification.src.step5.metrics import load_dev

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


def suggest_params(family: str, trial: Any) -> dict[str, Any]:
    """Sample pipeline ``model__...`` hyperparameters from an Optuna ``trial``.

    Expects model ``family`` (``"logreg"``, ``"rf"``, ``"lgbm"``, or ``"xgboost"``) and
    an Optuna ``trial``. Returns a parameter dict suitable for ``Pipeline.set_params``,
    or raises ``ValueError`` for an unrecognized family.
    """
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
    """Run per-family Optuna hyperparameter tuning using 5-fold grouped CV on dev data.

    Expects CLI ``args`` (``data``, ``out``, ``family``, ``folds``, ``seed``, ``trials``,
    ``fresh``). Optimizes mean out-of-fold ROC-AUC via ``TPESampler`` and
    ``MedianPruner`` over ``StratifiedGroupKFold(coarse_group_key)`` splits, persisting
    SQLite studies, ``<family>_optuna.json``, and ``<family>_trials.csv``. Returns ``0``
    on success or ``1`` if data is missing or zero trials complete.

    Invariant: CV-only hyperparameter selection on ``train.csv``; study names include the
    data SHA-256 prefix, fold count, and seed so stale studies are never reused.
    """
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
            """Evaluate one Optuna ``trial`` across grouped CV folds and return mean ROC-AUC."""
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
            """Optuna callback that writes ranked trial results to ``<family>_optuna.json``."""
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
