from __future__ import annotations

import json
from pathlib import Path

from classification.src import report


def trial(variant: str, seed: int, fold: int, roc_auc: float, status: str = "ok") -> dict:
    metrics = {"roc_auc": roc_auc, "pr_auc": 0.7, "f1": 0.6, "brier": 0.1, "log_loss": 0.5} if status == "ok" else None
    return {
        "trial_id": f"{variant}__seed{seed}__fold{fold}",
        "variant": variant,
        "family": variant.split("_")[0],
        "seed": seed,
        "fold": fold,
        "status": status,
        "metrics": metrics,
    }


def write_results(path: Path, records: list[dict], extra: dict[str, dict] | None = None) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "trials.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
    )
    for relative, payload in (extra or {}).items():
        target = path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_report(results: Path, tmp_path: Path) -> tuple[int, str]:
    out = tmp_path / "report.md"
    code = report.main(
        [
            "write-report",
            "--results", str(results),
            "--data-dir", str(tmp_path / "data"),
            "--artifacts-dir", str(tmp_path / "artifacts"),
            "--out", str(out),
        ]
    )
    return code, out.read_text(encoding="utf-8")


def test_report_has_all_sections(tmp_path: Path):
    results = write_results(
        tmp_path / "results",
        [
            trial("logreg_baseline", 42, 0, 0.80),
            trial("logreg_tuned", 42, 0, 0.82),
            trial("rf_baseline", 42, 0, 0.90, status="failed"),
        ],
    )
    code, text = write_report(results, tmp_path)
    assert code == 0
    for heading in (
        "## 1. Problem framing",
        "## 2. Data understanding",
        "## 3. Leakage audit",
        "## 4. Features and preprocessing",
        "## 5. Four model families and Optuna tuning",
        "## 6. Baseline vs tuned",
        "## 7. Calibration and threshold optimization",
        "## 8. Champion, final holdout audit and served pipeline",
        "## 9. Limitations and reproduction",
    ):
        assert heading in text
    assert "logreg_baseline" in text and "logreg_tuned" in text
    assert "Full model comparison" in text
    assert "PCA & LDA dimensionality reduction" in text
    for field in ("RequiredCarParkingSpaces", "DepositType", "ArrivalDateYear"):
        assert field in text
    assert "Final holdout audit not run yet." in text
    assert "Threshold sweep not run yet." in text


def test_paired_table_compares_matching_seed_and_fold():
    records = [
        trial("logreg_baseline", 42, 0, 0.80),
        trial("logreg_tuned", 42, 0, 0.82),
        trial("logreg_baseline", 7, 0, 0.84),
        trial("logreg_tuned", 7, 0, 0.81),
    ]
    rows = report.paired_table(records)
    logreg = next(row for row in rows if row["family"] == "logreg")
    assert logreg["status"] == "ok"
    assert logreg["folds"] == 2
    assert logreg["wins"] == 1
    assert abs(logreg["delta_mean"] - (-0.005)) < 1e-9
    rf = next(row for row in rows if row["family"] == "rf")
    assert rf["status"] == "not run"


def test_report_shows_audit_sweep_and_served_artifact(tmp_path: Path):
    results = write_results(
        tmp_path / "results",
        [trial("lgbm_baseline", 42, 0, 0.93), trial("lgbm_tuned", 42, 0, 0.94)],
        extra={
            "sweep/calibration.json": {"lgbm_tuned": {"brier": 0.1005, "log_loss": 0.31, "ece_10": 0.012}},
            "sweep/threshold_sweep.json": {"variant": "lgbm_tuned", "best_f1_threshold": 0.4214, "best_f1_exact": 0.8239},
            "final_audit/final_audit.json": {
                "variant": "lgbm_tuned",
                "holdout_rows": 16134,
                "threshold": 0.4214,
                "metrics_at_0_5": {"roc_auc": 0.94},
                "metrics_at_tuned_threshold": {"roc_auc": 0.94, "f1": 0.82},
                "confusion_matrix": {"tn": 1, "fp": 2, "fn": 3, "tp": 4},
                "top_permutation_importance": [{"feature": "LeadTime", "importance_mean": 0.01}],
            },
        },
    )
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "manifest.json").write_text(
        json.dumps(
            {
                "models": {
                    "lgbm_tuned": {
                        "artifact": "lgbm_tuned.joblib",
                        "algorithm": "LGBMClassifier",
                        "threshold": 0.4214,
                        "sha256": "abcdef0123456789",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    code, text = write_report(results, tmp_path)
    assert code == 0
    assert "Champion `lgbm_tuned`" in text
    assert "Holdout rows: 16134" in text
    assert "best-F1 threshold **0.4214**" in text
    assert "Served artifacts" in text
    assert "`lgbm_tuned.joblib`" in text
