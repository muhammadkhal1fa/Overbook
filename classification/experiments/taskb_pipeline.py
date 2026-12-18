"""Run the full Task B pipeline in the background: tune -> matrix -> sweep -> serve -> audit -> report.

Resumable: completed steps are recorded in taskb_pipeline_state.json and skipped on rerun.
    python -u classification/experiments/taskb_pipeline.py

Tuned hyperparameters are read from ``TUNED_PARAMS`` in ``classification/src/models.py``.
Use ``--stop-after sweep`` to stop before the single-use holdout audit.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.src import report as report_module
from classification.src import run as run_module
from classification.src import serve as serve_module

RESULTS = ROOT / "classification" / "experiments" / "results" / "taskb"
TUNING = RESULTS / "tuning"
STATE_PATH = RESULTS / "taskb_pipeline_state.json"
ARTIFACTS = ROOT / "classification" / "artifacts"
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
FAMILIES = ("logreg", "rf", "lgbm", "xgboost")
VARIANT_NAMES = [f"{family}_{kind}" for family in FAMILIES for kind in ("baseline", "tuned")]
REQUESTED_TRIALS = {"logreg": 40, "rf": 25, "lgbm": 60, "xgboost": 50}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {"steps": {}}
    return {"steps": {}}


def mark(step: str, payload: dict | None = None) -> None:
    state = load_state()
    state.setdefault("steps", {})[step] = payload or {"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def is_done(step: str) -> bool:
    return step in load_state().get("steps", {})


def tuning_payload(family: str) -> dict | None:
    path = TUNING / f"{family}_optuna.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def step_tune() -> None:
    TUNING.mkdir(parents=True, exist_ok=True)
    for family in FAMILIES:
        payload = tuning_payload(family)
        if payload and payload.get("n_trials_completed", 0) >= REQUESTED_TRIALS[family]:
            log(f"tune/{family}: already complete ({payload['n_trials_completed']} trials)")
            continue
        log(f"tune/{family}: starting {REQUESTED_TRIALS[family]} trials")
        run_module.main(["tune", "--family", family, "--out", str(TUNING)])
    mark("tune")


def step_matrix() -> None:
    if is_done("matrix"):
        log("matrix: already complete")
        return
    argv = ["matrix", "--out", str(RESULTS), "--folds", "5", "--seeds", "42,7,2026"]
    for name in VARIANT_NAMES:
        argv.extend(["--variant", name])
    log("matrix: 8 variants x 3 seeds x 5 folds")
    run_module.main(argv)
    mark("matrix")


def champion() -> tuple[str, float]:
    """Pick the variant with the best mean development ROC-AUC across all folds."""
    path = RESULTS / "trials.jsonl"
    scores: dict[str, list[float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") != "ok" or not isinstance(record.get("metrics"), dict):
            continue
        if record.get("variant") not in VARIANT_NAMES:
            continue
        scores.setdefault(record["variant"], []).append(float(record["metrics"]["roc_auc"]))
    if not scores:
        raise RuntimeError("no successful trials to pick a champion from")
    ranked = sorted(((sum(values) / len(values), name) for name, values in scores.items()), reverse=True)
    best_mean, best = ranked[0]
    log(f"champion: {best} mean dev ROC-AUC {best_mean:.4f} over {len(scores[best])} folds")
    return best, best_mean


def step_sweep() -> None:
    if is_done("sweep"):
        log("sweep: already complete")
        return
    best, _ = champion()
    log(f"sweep: calibration + threshold sweep for {best}")
    run_module.main(["sweep", "--results", str(RESULTS), "--out", str(RESULTS / "sweep"), "--champion", best])
    mark("sweep", {"champion": best})


def sweep_threshold() -> float:
    path = RESULTS / "sweep" / "threshold_sweep.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return float(payload["best_f1_threshold"])


def step_serve() -> None:
    if is_done("serve"):
        log("serve: already complete")
        return
    best, _ = champion()
    threshold = sweep_threshold()
    log(f"serve: training artifact for {best} (threshold {threshold})")
    serve_module.main([
        "train", "--data", str(TRAIN_PATH), "--variant", best,
        "--out-dir", str(ARTIFACTS), "--threshold", str(threshold),
    ])
    mark("serve", {"champion": best, "threshold": threshold})


def step_audit() -> None:
    if is_done("audit"):
        log("audit: already complete")
        return
    best, _ = champion()
    threshold = sweep_threshold()
    log(f"audit: single final holdout read for {best} @ threshold {threshold}")
    run_module.main([
        "audit", "--confirm-final", "--results", str(RESULTS),
        "--variant", best, "--threshold", str(threshold),
    ])
    mark("audit", {"champion": best, "threshold": threshold})


def step_report() -> None:
    if is_done("report"):
        log("report: already complete")
        return
    log("report: writing CLASSIFICATION-REPORT.md")
    report_module.main(["write-report", "--results", str(RESULTS)])
    mark("report")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop-after", default=None, choices=["tune", "matrix", "sweep", "serve", "audit", "report"])
    args = parser.parse_args(argv)
    steps = [
        ("tune", step_tune),
        ("matrix", step_matrix),
        ("sweep", step_sweep),
        ("serve", step_serve),
        ("audit", step_audit),
        ("report", step_report),
    ]
    started = time.time()
    for name, function in steps:
        log(f"== step {name} ==")
        try:
            function()
        except Exception:
            log(f"STEP FAILED: {name}")
            traceback.print_exc()
            return 1
        if args.stop_after == name:
            break
    log(f"pipeline finished in {(time.time() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
