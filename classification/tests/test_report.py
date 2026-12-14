from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1]
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

from classification import report


def trial(
    trial_id: str,
    variant: str,
    fold: int,
    status: str = "ok",
    roc_auc: float | None = 0.8,
    brier: float | None = 0.2,
    wall_s: float = 1.0,
    error: str | None = None,
    representation: str = "raw",
    seed: int = 42,
) -> dict:
    metrics = {}
    if status == "ok":
        metrics = {"roc_auc": roc_auc, "pr_auc": 0.7, "f1": 0.6, "brier": brier, "log_loss": 0.5}
    return {
        "trial_id": trial_id,
        "variant": variant,
        "representation": representation,
        "family": "boosting",
        "preprocessing": "native_cat",
        "seed": seed,
        "fold": fold,
        "status": status,
        "metrics": metrics,
        "wall_s": wall_s,
        "error": error,
    }


def write_dir(path: Path, records: list[dict], audit: dict | None = None, manifest: dict | None = None) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "trials.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
    )
    if audit is not None:
        audit_dir = path / "final_audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        (audit_dir / "final_audit.json").write_text(json.dumps(audit), encoding="utf-8")
    if manifest is not None:
        (path / "matrix_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


def run(tmp_path: Path, dirs: list[Path], extra: list[str] | None = None) -> tuple[int, Path]:
    out = tmp_path / "out"
    argv: list[str] = ["compare"]
    for directory in dirs:
        argv.extend(["--results-dir", str(directory)])
    if extra:
        argv.extend(extra)
    old = os.environ.get("COMPARE_OUT_DIR")
    os.environ["COMPARE_OUT_DIR"] = str(out)
    try:
        code = report.main(argv)
    finally:
        if old is None:
            os.environ.pop("COMPARE_OUT_DIR", None)
        else:
            os.environ["COMPARE_OUT_DIR"] = old
    return code, out


def read_summary(out: Path) -> dict:
    return json.loads((out / "summary.json").read_text(encoding="utf-8"))


def test_missing_dirs_blocks(tmp_path: Path):
    code, _ = run(tmp_path, [tmp_path / "does_not_exist"])
    assert code == 1


def test_all_outputs_written(tmp_path: Path):
    directory = write_dir(tmp_path / "r", [trial("v__seed42__fold0", "v", 0)])
    code, out = run(tmp_path, [directory])
    assert code == 0
    for name in ("leaderboard.csv", "leaderboard.md", "summary.json", "README.md"):
        assert (out / name).exists()
    for name in ("roc_auc_ranking.png", "metric_heatmap.png", "walltime_vs_score.png"):
        assert (out / "plots" / name).exists()


def test_duplicate_trials_deduped(tmp_path: Path):
    first = write_dir(tmp_path / "a", [trial("v__seed42__fold0", "v", 0, roc_auc=0.9)])
    second = write_dir(
        tmp_path / "b",
        [trial("v__seed42__fold0", "v", 0, roc_auc=0.1), trial("v__seed42__fold1", "v", 1, roc_auc=0.2)],
    )
    code, out = run(tmp_path, [first, second])
    assert code == 0
    summary = read_summary(out)
    assert summary["counts"]["duplicates_dropped"] == 1
    assert summary["counts"]["unique_trials"] == 2
    variant = next(item for item in summary["variants"] if item["variant"] == "v" and item["representation"] == "raw")
    assert variant["roc_auc_mean"] == 0.55


def test_skipped_trials_not_dropped(tmp_path: Path):
    directory = write_dir(
        tmp_path / "r",
        [
            trial("good__seed42__fold0", "good", 0, roc_auc=0.9),
            trial("dep__seed42__skipped", "dep", -1, status="skipped", error="missing package(s): xgboost"),
        ],
    )
    code, out = run(tmp_path, [directory])
    assert code == 0
    summary = read_summary(out)
    statuses = {item["variant"]: item["status"] for item in summary["variants"]}
    assert statuses["dep"] == "SKIPPED"
    assert statuses["good"] == "OK"
    assert summary["counts"]["flagged_variants"] == 1


def test_holdout_merge_separate(tmp_path: Path):
    audit = {
        "variant": "winner",
        "seed": 42,
        "metrics_at_0_5": {"roc_auc": 0.99, "pr_auc": 0.9, "f1": 0.8, "brier": 0.1, "log_loss": 0.3},
    }
    directory = write_dir(
        tmp_path / "r",
        [trial("winner__seed42__fold0", "winner", 0, roc_auc=0.85)],
        audit=audit,
    )
    code, out = run(tmp_path, [directory])
    assert code == 0
    summary = read_summary(out)
    assert summary["holdout"] is not None
    assert summary["holdout"]["split"] == "holdout"
    assert summary["holdout"]["roc_auc_mean"] == 0.99
    dev = next(item for item in summary["variants"] if item["variant"] == "winner")
    assert dev["roc_auc_mean"] == 0.85


def test_metric_ordering_roc_auc(tmp_path: Path):
    directory = write_dir(
        tmp_path / "r",
        [trial("low__seed42__fold0", "low", 0, roc_auc=0.70), trial("high__seed42__fold0", "high", 0, roc_auc=0.95)],
    )
    code, out = run(tmp_path, [directory])
    assert code == 0
    summary = read_summary(out)
    assert summary["top3"][0]["variant"] == "high"
    assert summary["top3"][1]["variant"] == "low"


def test_metric_ordering_brier_lower_better(tmp_path: Path):
    directory = write_dir(
        tmp_path / "r",
        [trial("worse__seed42__fold0", "worse", 0, brier=0.4), trial("better__seed42__fold0", "better", 0, brier=0.1)],
    )
    code, out = run(tmp_path, [directory], extra=["--metric", "brier"])
    assert code == 0
    summary = read_summary(out)
    assert summary["metric"] == "brier"
    assert summary["top3"][0]["variant"] == "better"
    assert summary["top3"][1]["variant"] == "worse"


def test_unreadable_trials_reported(tmp_path: Path):
    directory = tmp_path / "r"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "trials.jsonl").write_text("{ this is not json\n", encoding="utf-8")
    good = write_dir(tmp_path / "good", [trial("v__seed42__fold0", "v", 0)])
    code, out = run(tmp_path, [directory, good])
    assert code == 0
    summary = read_summary(out)
    assert summary["unreadable_dirs"]
    assert summary["counts"]["unique_trials"] == 1


def test_missing_variant_does_not_crash(tmp_path: Path):
    directory = write_dir(
        tmp_path / "r",
        [trial("v__seed42__fold0", "v", 0)],
        manifest={"variants": ["v", "ghost"], "representations": ["raw"], "folds": 1, "seeds": [42]},
    )
    code, out = run(tmp_path, [directory])
    assert code == 0
    summary = read_summary(out)
    ghost = next(item for item in summary["variants"] if item["variant"] == "ghost")
    assert ghost["status"] == "MISSING"


def test_representation_rows_never_averaged(tmp_path: Path):
    directory = write_dir(
        tmp_path / "r",
        [
            trial("v__seed42__fold0", "v", 0, roc_auc=0.80, representation="raw"),
            trial("v__pca__seed42__fold0", "v", 0, roc_auc=0.70, representation="pca"),
        ],
    )
    code, out = run(tmp_path, [directory])
    assert code == 0
    summary = read_summary(out)
    reps = {item["representation"]: item["roc_auc_mean"] for item in summary["variants"] if item["variant"] == "v"}
    assert reps == {"raw": 0.80, "pca": 0.70}


def test_multiseed_completeness():
    manifest = {"variants": ["v"], "folds": 2, "seeds": [42, 7], "representations": ["raw"]}
    partial = [trial(f"v__seed{s}__fold{f}", "v", f, seed=s) for s in (42, 7) for f in (0,)]
    rows = report.aggregate_leaderboard(partial, manifest)
    assert rows[0]["status"] == "INCOMPLETE"
    complete = [trial(f"v__seed{s}__fold{f}", "v", f, seed=s) for s in (42, 7) for f in (0, 1)]
    rows = report.aggregate_leaderboard(complete, manifest)
    assert rows[0]["status"] == "OK"
    assert rows[0]["expected_trials"] == 4


def test_three_view_columns(tmp_path: Path):
    record = trial("v__seed42__fold0", "v", 0, roc_auc=0.8)
    record["views"] = {
        "row_weighted": record["metrics"],
        "block_uniform": {"roc_auc": 0.75},
        "singleton_only": {"roc_auc": 0.70},
    }
    directory = write_dir(tmp_path / "r", [record])
    code, out = run(tmp_path, [directory])
    assert code == 0
    rows = list(csv.DictReader((out / "leaderboard.csv").open(encoding="utf-8")))
    row = next(item for item in rows if item["variant"] == "v")
    assert row["block_roc_auc_mean"] == "0.7500"
    assert row["singleton_roc_auc_mean"] == "0.7000"


def test_compare_blocks_mixed_data_sha(tmp_path: Path):
    first = write_dir(
        tmp_path / "a",
        [trial("v__seed42__fold0", "v", 0)],
        manifest={"data_sha256": "aaa"},
    )
    second = write_dir(
        tmp_path / "b",
        [trial("w__seed42__fold0", "w", 0)],
        manifest={"data_sha256": "bbb"},
    )
    code, _ = run(tmp_path, [first, second])
    assert code == 2
    code, _ = run(tmp_path, [first, second], extra=["--allow-mixed-data"])
    assert code == 0
