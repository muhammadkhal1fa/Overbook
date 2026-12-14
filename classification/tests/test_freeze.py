import json
from pathlib import Path

import pytest
import yaml

from src.tuning.freeze import build_tuned_config, copy_audit_trail, freeze


def _baseline() -> dict:
    return {
        "experiment": {
            "id": "exp-0001",
            "slug": "exp-0001_logreg_baseline",
            "task": "classification",
            "model": "logistic_regression",
            "variant": "baseline",
            "prediction_point": "confirmation",
            "random_seed": 42,
            "owner": "Ali-Abdelgawad",
            "created_at": "2026-12-11",
            "status": "active",
            "git_commit": "",
        },
        "model": {
            "name": "logistic_regression",
            "params": {
                "C": 1.0,
                "solver": "lbfgs",
                "max_iter": 2000,
                "class_weight": None,
                "random_state": 42,
            },
        },
        "paths": {
            "experiment_dir": "classification/experiments/exp-0001_logreg_baseline",
            "artifacts_dir": "classification/artifacts/experiments/exp-0001_logreg_baseline",
            "report": "classification/reports/exp-0001_logreg_baseline.md",
        },
    }


def _best() -> dict:
    return {
        "model": "logistic_regression",
        "selection_metric": "mean_fold_roc_auc",
        "best_value": 0.9018,
        "best_trial": 12,
        "best_params": {"C": 0.51, "class_weight": "balanced"},
        "mean_fold_auc": 0.9018,
        "std_fold_auc": 0.008,
        "pooled_oof_auc": 0.9019,
        "fold_aucs": [0.9] * 10,
        "trials": 60,
        "pruned": 0,
        "search_time_seconds": 1000.0,
        "gpu": False,
    }


def test_build_tuned_config_only_replaces_searched_params():
    config = build_tuned_config(
        _baseline(),
        _best(),
        experiment_id="exp-0010",
        slug="exp-0010_logreg_tuned",
        created_at="2026-12-14",
        owner="Ali-Abdelgawad",
    )
    params = config["model"]["params"]
    assert params["C"] == 0.51
    assert params["class_weight"] == "balanced"
    # Plumbing that was not searched must survive.
    assert params["solver"] == "lbfgs"
    assert params["max_iter"] == 2000


def test_build_tuned_config_rewrites_identity_and_paths():
    config = build_tuned_config(
        _baseline(),
        _best(),
        experiment_id="exp-0010",
        slug="exp-0010_logreg_tuned",
        created_at="2026-12-14",
        owner="Ali-Abdelgawad",
    )
    assert config["experiment"]["id"] == "exp-0010"
    assert config["experiment"]["slug"] == "exp-0010_logreg_tuned"
    assert config["experiment"]["variant"] == "tuned"
    assert config["experiment"]["created_at"] == "2026-12-14"
    assert config["paths"]["experiment_dir"] == (
        "classification/experiments/exp-0010_logreg_tuned"
    )
    assert config["paths"]["report"] == (
        "classification/reports/exp-0010_logreg_tuned.md"
    )


def test_build_tuned_config_records_the_search_for_the_report():
    config = build_tuned_config(
        _baseline(),
        _best(),
        experiment_id="exp-0010",
        slug="exp-0010_logreg_tuned",
        created_at="2026-12-14",
        owner="Ali-Abdelgawad",
    )
    tuning = config["tuning"]
    assert tuning["best_trial"] == 12
    assert tuning["trials"] == 60
    assert tuning["selection_metric"] == "mean_fold_roc_auc"
    assert tuning["best_value"] == pytest.approx(0.9018)


def test_build_tuned_config_does_not_mutate_the_baseline():
    baseline = _baseline()
    build_tuned_config(
        baseline,
        _best(),
        experiment_id="exp-0010",
        slug="exp-0010_logreg_tuned",
        created_at="2026-12-14",
        owner="Ali-Abdelgawad",
    )
    assert baseline["model"]["params"]["C"] == 1.0
    assert baseline["experiment"]["id"] == "exp-0001"


def test_copy_audit_trail_renames_the_files(tmp_path: Path):
    tuning_root = tmp_path / "tuning"
    study = tuning_root / "logistic_regression"
    study.mkdir(parents=True)
    (study / "best_params.json").write_text(
        json.dumps(_best()), encoding="utf-8"
    )
    (study / "trials.csv").write_text("number,value\n0,0.9\n", encoding="utf-8")

    experiment_dir = tmp_path / "exp-0010_logreg_tuned"
    copied = copy_audit_trail(tuning_root, "logistic_regression", experiment_dir)

    assert {p.name for p in copied} == {
        "tuning_best_params.json",
        "tuning_trials.csv",
    }
    assert (experiment_dir / "tuning_best_params.json").exists()
    assert (experiment_dir / "tuning_trials.csv").exists()


def test_freeze_end_to_end_writes_config_and_audit(
    tmp_path: Path, monkeypatch
):
    tuning_root = tmp_path / "tuning"
    study = tuning_root / "logistic_regression"
    study.mkdir(parents=True)
    (study / "best_params.json").write_text(
        json.dumps(_best()), encoding="utf-8"
    )
    (study / "trials.csv").write_text("number,value\n0,0.9\n", encoding="utf-8")

    baseline_path = tmp_path / "logreg_baseline.yaml"
    baseline_path.write_text(
        yaml.safe_dump(_baseline(), sort_keys=False), encoding="utf-8"
    )

    import src.tuning.freeze as freeze_module

    monkeypatch.setattr(freeze_module, "REPO_ROOT", tmp_path)
    output = tmp_path / "configs" / "logreg_tuned.yaml"
    result = freeze(
        model="logistic_regression",
        baseline_config=baseline_path,
        output_config=output,
        experiment_id="exp-0010",
        slug="exp-0010_logreg_tuned",
        created_at="2026-12-14",
        owner="Ali-Abdelgawad",
        tuning_root=tuning_root,
    )

    assert result == output
    written = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert written["experiment"]["variant"] == "tuned"
    assert written["model"]["params"]["C"] == 0.51
    audit = tmp_path / "classification" / "experiments" / "exp-0010_logreg_tuned"
    assert (audit / "tuning_best_params.json").exists()
