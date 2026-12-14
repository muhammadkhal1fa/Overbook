"""Build the baseline-versus-tuned report from the experiment records.

Reads ``metrics.json`` for each baseline/tuned pair and writes
``reports/tuning.md``. Keeping the report generated rather than hand-written
means the numbers in the text can never drift from the committed metrics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data.split import REPO_ROOT

CLASSIFICATION = REPO_ROOT / "classification"
EXPERIMENTS = CLASSIFICATION / "experiments"
REPORTS = CLASSIFICATION / "reports"

PAIRS = (
    (
        "Logistic regression",
        "exp-0001_logreg_baseline",
        "exp-0010_logreg_tuned",
        "logistic_regression",
    ),
    (
        "CatBoost",
        "exp-0002_catboost_baseline",
        "exp-0013_catboost_tuned",
        "catboost",
    ),
    (
        "LightGBM",
        "exp-0003_lightgbm_baseline",
        "exp-0011_lightgbm_tuned",
        "lightgbm",
    ),
    (
        "XGBoost",
        "exp-0004_xgboost_baseline",
        "exp-0012_xgboost_tuned",
        "xgboost",
    ),
)

SEARCH_SPACE = {
    "logistic_regression": (
        "`C` log-uniform 1e-3..1e2, `class_weight` in {None, balanced}; "
        "lbfgs, max_iter 3000, seed 42"
    ),
    "lightgbm": (
        "`n_estimators` 300..1500, `learning_rate` 0.02..0.15, "
        "`num_leaves` 15..255, `min_child_samples` 10..100, "
        "`feature_fraction` 0.5..1.0, `bagging_fraction` 0.6..1.0, "
        "`reg_lambda` 1e-2..20, `reg_alpha` 1e-3..5"
    ),
    "xgboost": (
        "`n_estimators` 300..1200, `learning_rate` 0.02..0.15, "
        "`max_depth` 3..8, `min_child_weight` 1..30, `subsample` 0.6..1.0, "
        "`colsample_bytree` 0.5..1.0, `reg_lambda` 1e-2..10, "
        "`reg_alpha` 1e-3..5, `gamma` 0..3"
    ),
    "catboost": (
        "`iterations` 400..1200, `learning_rate` 0.02..0.12, `depth` 4..8, "
        "`l2_leaf_reg` 1..20, `random_strength` 0..2, "
        "`bagging_temperature` 0..1, `border_count` in {64, 128, 254}"
    ),
}


def load_metrics(slug: str) -> dict[str, Any]:
    path = EXPERIMENTS / slug / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_tuning(slug: str) -> dict[str, Any]:
    path = EXPERIMENTS / slug / "tuning_best_params.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def _delta(left: float, right: float) -> str:
    return f"{left - right:+.4f}"


def build_report() -> str:
    data = []
    for label, baseline_slug, tuned_slug, model in PAIRS:
        data.append(
            {
                "label": label,
                "model": model,
                "baseline": load_metrics(baseline_slug),
                "tuned": load_metrics(tuned_slug),
                "tuning": load_tuning(tuned_slug),
            }
        )

    lines: list[str] = []
    A = lines.append
    A("# Hyperparameter tuning")
    A("")
    A(
        "Required comparison for CSE382 section 19: every classification "
        "model shown before and after tuning on the same folds, with the "
        "test set used only once."
    )
    A("")
    A("## 1. Protocol")
    A("")
    A("| Item | Value |")
    A("|---|---|")
    A("| Split | `split_v2` 85/15, group-disjoint |")
    A("| CV | 10-fold grouped, identical folds for baseline and tuned |")
    A("| Search | Optuna 5.1.0, TPE sampler (seed 42, multivariate) |")
    A("| Selection metric | mean fold ROC-AUC |")
    A("| Pruner | `MedianPruner(n_startup_trials=5, n_warmup_steps=3)` |")
    A("| Test set | untouched during the search, evaluated once per tuned run |")
    A("")
    A(
        "Selection uses the mean of the ten fold-level ROC-AUC scores, the "
        "same column as `experiments/INDEX.md`, so the search optimises the "
        "quantity the comparison reports. Pooled OOF ROC-AUC is recorded as "
        "a tie-break only."
    )
    A("")
    A("## 2. Search spaces")
    A("")
    A("| Model | Trials | Space |")
    A("|---|---:|---|")
    for _, _, _, model in PAIRS:
        trials = next(
            item["tuning"]["trials"]
            for item in data
            if item["model"] == model
        )
        A(
            f"| {model.replace('_', ' ')} | {trials} | "
            f"{SEARCH_SPACE[model]} |"
        )
    A("")
    A(
        "Ranges include the shipped baseline so the search is not confined "
        "around it. Plumbing parameters that are not tuned (solver, "
        "`tree_method`, native categorical handling, threading) are inherited "
        "from the baseline config, so the pair differs only in tuned values."
    )
    A("")
    A("## 3. Search results")
    A("")
    A("| Model | Trials | Pruned | Best trial | Search time | Best CV ROC-AUC |")
    A("|---|---:|---:|---:|---:|---:|")
    for item in data:
        tuning = item["tuning"]
        minutes = tuning["search_time_seconds"] / 60.0
        A(
            f"| {item['label']} | {tuning['trials']} | {tuning['pruned']} | "
            f"{tuning['best_trial']} | {minutes:.0f} min | "
            f"{_fmt(tuning['mean_fold_auc'])} |"
        )
    A("")
    catboost = next(item for item in data if item["model"] == "catboost")
    if catboost["tuning"].get("gpu"):
        A(
            "CatBoost trials were trained with `task_type=\"GPU\"` on an "
            "RTX 3060 (about 1.9x faster than CPU per fold). The final tuned "
            "experiment runs on CPU like the baseline, so the committed "
            "artefact is not tied to a GPU."
        )
        A("")
    A("## 4. Baseline versus tuned")
    A("")
    A(
        "| Model | Variant | CV ROC-AUC | CV std | OOF ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Threshold |"
    )
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for item in data:
        for variant, key in (("baseline", "baseline"), ("tuned", "tuned")):
            m = item[key]
            A(
                f"| {item['label']} | {variant} | "
                f"{_fmt(m['cv_roc_auc_mean'])} | "
                f"{m['cv_roc_auc_std']:.4f} | "
                f"{_fmt(m['oof']['roc_auc'])} | "
                f"{_fmt(m['roc_auc'])} | {_fmt(m['pr_auc'])} | "
                f"{m['f1']:.4f} | {m['threshold']:.6f} |"
            )
    A("")
    A("### Deltas")
    A("")
    A("| Model | Δ CV ROC-AUC | Δ OOF ROC-AUC | Δ Test ROC-AUC | Δ Test PR-AUC | Δ Test F1 |")
    A("|---|---:|---:|---:|---:|---:|")
    for item in data:
        b = item["baseline"]
        t = item["tuned"]
        A(
            f"| {item['label']} | "
            f"{_delta(t['cv_roc_auc_mean'], b['cv_roc_auc_mean'])} | "
            f"{_delta(t['oof']['roc_auc'], b['oof']['roc_auc'])} | "
            f"{_delta(t['roc_auc'], b['roc_auc'])} | "
            f"{_delta(t['pr_auc'], b['pr_auc'])} | "
            f"{_delta(t['f1'], b['f1'])} |"
        )
    A("")
    A("## 5. Winning parameters")
    A("")
    for item in data:
        tuning = item["tuning"]
        A(f"### {item['label']}")
        A("")
        A("```json")
        A(json.dumps(tuning["best_params"], indent=2, sort_keys=True))
        A("```")
        A("")
    A("## 6. Interpretation")
    A("")
    best_model = max(data, key=lambda item: item["tuned"]["cv_roc_auc_mean"])
    A(
        f"- The best tuned model by CV ROC-AUC is **{best_model['label']}** "
        f"at {_fmt(best_model['tuned']['cv_roc_auc_mean'])}."
    )
    for item in data:
        gap = item["tuned"]["cv_roc_auc_mean"] - item["baseline"]["cv_roc_auc_mean"]
        verdict = "improved" if gap > 0 else "did not improve"
        A(
            f"- {item['label']} {verdict}: {gap:+.4f} CV ROC-AUC, "
            f"{item['tuned']['oof']['roc_auc'] - item['baseline']['oof']['roc_auc']:+.4f} "
            "pooled OOF."
        )
    A("")
    A(
        "Tuning is a within-family adjustment. Gains are small because the "
        "baselines were already in a sensible region of each space; the "
        "spread between model families is much larger than the gain from "
        "tuning any one of them."
    )
    A("")
    A("## 7. Integrity")
    A("")
    A(
        "- Every trial was scored on the same ten group-disjoint folds; no "
        "trial saw the test set."
    )
    A(
        "- Folds are group-aware over the 26-feature block, so duplicates of "
        "a booking never straddle train and validation."
    )
    A(
        "- Pruning uses partial-fold feedback for trials that are clearly "
        "hopeless. Surviving trials always report the full ten-fold mean, so "
        "the ranking itself is not based on partial data. Pruned count is "
        "reported above."
    )
    A(
        "- The tuned experiment writes `tuning_best_params.json` and "
        "`tuning_trials.csv` into its folder, so the search can be audited "
        "without the gitignored Optuna database."
    )
    A("")
    A("## 8. Reproduction")
    A("")
    A("```powershell")
    A("cd classification")
    A("python -m src.tuning.search --model logistic_regression --trials 60 --fresh")
    A("python -m src.tuning.search --model lightgbm --trials 60 --fresh")
    A("python -m src.tuning.search --model xgboost --trials 60 --fresh")
    A("python -m src.tuning.search --model catboost --trials 30 --fresh")
    A("python -m src.tuning.freeze --model logistic_regression --baseline configs/classification/logreg_baseline.yaml --output configs/classification/logreg_tuned.yaml --experiment-id exp-0010 --slug exp-0010_logreg_tuned --created-at 2026-12-14")
    A("python -m src.models.logistic_regression --config configs/classification/logreg_tuned.yaml")
    A("python -m src.models.lightgbm_model --config configs/classification/lightgbm_tuned.yaml")
    A("python -m src.models.xgboost_model --config configs/classification/xgboost_tuned.yaml")
    A("python -m src.models.catboost_model --config configs/classification/catboost_tuned.yaml")
    A("python -m src.evaluation.tuning_report")
    A("```")
    A("")
    A("## 9. Files")
    A("")
    A("| File | Contents |")
    A("|---|---|")
    for item in data:
        A(
            f"| `experiments/{item['tuned']['experiment']}/` | "
            f"{item['label']} tuned run, metrics and audit trail |"
        )
    A("| `configs/classification/*_tuned.yaml` | frozen tuned configs |")
    A("| `src/tuning/search.py` | Optuna search over the shared folds |")
    A("| `src/tuning/freeze.py` | writes a tuned config from a study |")
    A("")
    return "\n".join(lines)


def main() -> None:
    text = build_report()
    output = REPORTS / "tuning.md"
    output.write_text(encoding="utf-8", data=text)
    print(f"wrote {output.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
