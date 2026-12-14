"""Run the full Task B pipeline in the background: tune -> patch -> matrix -> studies -> audit -> report.

Resumable: completed steps are recorded in taskb_pipeline_state.json and skipped on rerun.
    python -u classification/experiments/taskb_pipeline.py
"""
from __future__ import annotations

import argparse
import ast
import importlib
import json
import pprint
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification import run as run_module
from classification import serve as serve_module
from classification import report as report_module

RESULTS = ROOT / "classification" / "experiments" / "results" / "taskb"
TUNING = RESULTS / "tuning"
STATE_PATH = RESULTS / "taskb_pipeline_state.json"
MODELS_PATH = ROOT / "classification" / "models.py"
ARTIFACTS = ROOT / "classification" / "artifacts"
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
FAMILIES = ("logreg", "rf", "lgbm", "mlp")
VARIANT_NAMES = [f"{family}_{kind}" for family in FAMILIES for kind in ("baseline", "tuned")]
REQUESTED_TRIALS = {"logreg": 25, "rf": 15, "lgbm": 35, "mlp": 15}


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


def step_patch_models() -> None:
    if is_done("patch"):
        log("patch: already applied")
        return
    payloads = {}
    for family in FAMILIES:
        payload = tuning_payload(family)
        if not payload:
            raise RuntimeError(f"tuning payload missing for {family}")
        payloads[family] = payload["best_params"]

    logreg = payloads["logreg"]
    lgbm = {key: value for key, value in payloads["lgbm"].items()}
    mlp = payloads["mlp"]
    from classification.models import TUNED_PARAMS as CURRENT_PARAMS

    params = {key: dict(value) for key, value in CURRENT_PARAMS.items()}
    params.update({
        "logreg": {
            "C": logreg["C"],
            "penalty": logreg["penalty"],
            "solver": "liblinear" if logreg["penalty"] == "l1" else "lbfgs",
        },
        "rf": {
            "n_estimators": payloads["rf"]["n_estimators"],
            "max_depth": payloads["rf"]["max_depth"],
            "min_samples_leaf": payloads["rf"]["min_samples_leaf"],
            "max_features": payloads["rf"]["max_features"],
            "criterion": payloads["rf"]["criterion"],
        },
        "lgbm": {
            "n_estimators": lgbm["n_estimators"],
            "learning_rate": lgbm["learning_rate"],
            "num_leaves": lgbm["num_leaves"],
            "min_child_samples": lgbm["min_child_samples"],
            "subsample": lgbm["subsample"],
            "subsample_freq": 1,
            "colsample_bytree": lgbm["colsample_bytree"],
            "reg_alpha": lgbm["reg_alpha"],
            "reg_lambda": lgbm["reg_lambda"],
            "min_data_per_group": lgbm["min_data_per_group"],
            "cat_smooth": lgbm["cat_smooth"],
        },
        "mlp": {
            "hidden_layer_sizes": list(ast.literal_eval(mlp["hidden_layer_sizes"])),
            "alpha": mlp["alpha"],
            "learning_rate_init": mlp["learning_rate_init"],
            "batch_size": mlp["batch_size"],
        },
    })
    text = MODELS_PATH.read_text(encoding="utf-8")
    replacement = "TUNED_PARAMS = " + pprint.pformat(params, sort_dicts=False, width=110)
    updated, count = re.subn(r"TUNED_PARAMS = \{.*?\n\}", replacement, text, count=1, flags=re.S)
    if count != 1 or updated == text:
        raise RuntimeError("could not patch TUNED_PARAMS in models.py")
    MODELS_PATH.write_text(updated, encoding="utf-8")
    import classification.models as models_module

    importlib.reload(models_module)
    log(f"patch: TUNED_PARAMS updated from tuning JSONs -> {json.dumps(params)[:200]}")
    mark("patch", {"params": params})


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


def step_dimreduce() -> None:
    if is_done("dimreduce"):
        log("dimreduce: already complete")
        return
    log("dimreduce: PCA/LDA study")
    run_module.main(["dimreduce", "--out", str(RESULTS / "dimreduce")])
    mark("dimreduce")


def step_dedup_ablation() -> None:
    if is_done("dedup-ablation"):
        log("dedup-ablation: already complete")
        return
    log("dedup-ablation: keep-all grouped vs dedup-train grouped vs keep-all random")
    run_module.main(["dedup-ablation", "--out", str(RESULTS / "dedup_ablation")])
    mark("dedup-ablation")


def step_temporal_check() -> None:
    if is_done("temporal-check"):
        log("temporal-check: already complete")
        return
    log("temporal-check: forward-in-time sanity check")
    run_module.main(["temporal-check", "--out", str(RESULTS / "temporal_check")])
    mark("temporal-check")


def champion() -> tuple[str, float]:
    path = RESULTS / "trials.jsonl"
    scores: dict[str, list[float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") != "ok" or not isinstance(record.get("metrics"), dict):
            continue
        if record.get("representation", "raw") != "raw":
            continue
        if record.get("variant") not in VARIANT_NAMES:
            continue
        scores.setdefault(record["variant"], []).append(float(record["metrics"]["roc_auc"]))
    if not scores:
        raise RuntimeError("no successful raw trials to pick a champion from")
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
    parser.add_argument("--stop-after", default=None, choices=["tune", "patch", "matrix", "dimreduce", "dedup-ablation", "temporal-check", "sweep", "serve", "audit", "report"])
    args = parser.parse_args(argv)
    steps = [
        ("tune", step_tune),
        ("patch", step_patch_models),
        ("matrix", step_matrix),
        ("dimreduce", step_dimreduce),
        ("dedup-ablation", step_dedup_ablation),
        ("temporal-check", step_temporal_check),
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
