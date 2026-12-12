# Classification Phase 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the existing classification harness to six model families × six improvement techniques, run ~300 logged trials on Colab GPU, and generate a submission-ready report.

**Architecture:** Keep `classification/experiments/` as the single harness. `models.py` owns estimators, `techniques.py` owns config overlays, `matrix_config.py` generates the ~300-config manifest, `run_matrix.py` executes and logs trials, `report.py` ranks them. A Colab notebook executes the heavy matrix; results are downloaded back into the gitignored results folder and `report_builder.py` renders the tracked Markdown report.

**Tech Stack:** Python 3.10, scikit-learn 1.7.2, pandas, numpy, XGBoost 2.1.4, Optuna, imbalanced-learn, Colab GPU runtime, Orca CLI.

## Global Constraints

- Work only in `F:/Notes/Projects/GENERAL/Overbook` (Orca worktree `08cca21c-...::F:/Notes/Projects/GENERAL/Overbook`, branch `phase1-classification`).
- No code comments of any kind.
- LAW-4: `H2.csv` stays outside the repo by pointer; never copy it in.
- Fixed seed 42 everywhere; 3 stratified folds; ~300 trials total.
- Feature firewall `BANNED_COLUMNS` from `models.py` is authoritative.
- Locked holdout (`data/processed/holdout.csv`) untouched until the single final audit.
- No commits, pushes or PRs unless explicitly asked.
- Do not fabricate metrics or sources.

---

### Task 1: Add SVM-RBF and XGBoost baseline/tuned variants

**Files:**
- Modify: `classification/experiments/models.py:26` (imports), `:220-232` (`_xgb`), `:279-305` (`VARIANTS`, `FAMILIES`, `SMOKE_VARIANTS`)

**Interfaces:**
- Consumes: existing `Variant`, `build_preprocessor`, `_logreg`, `_rf`, `_histgb`, `_mlp`, `_calibrated`.
- Produces: `CORE_FAMILIES` dict mapping the six families to baseline/tuned variant names; new variant names `svm_rbf_baseline`, `svm_rbf_tuned`, `xgb_baseline`, `xgb_tuned`.

- [ ] **Step 1: Add SVC import and builders**

At line 26, change the import to:

```python
from sklearn.svm import LinearSVC, SVC
```

After `_xgb` (line 232), add:

```python
def _svm_rbf(seed: int, C: float, gamma: str | float) -> SVC:
    return SVC(
        C=C,
        kernel="rbf",
        gamma=gamma,
        probability=True,
        class_weight="balanced",
        random_state=seed,
    )
```

- [ ] **Step 2: Register baseline/tuned variants**

Inside `VARIANTS` (before the closing `)` at line 301), add:

```python
    Variant("svm_rbf_baseline", "kernel", "ohe_scaled", "RBF SVM, C=1, gamma=scale", lambda s: _svm_rbf(s, 1.0, "scale")),
    Variant("svm_rbf_tuned", "kernel", "ohe_scaled", "RBF SVM, C=10, gamma=0.01", lambda s: _svm_rbf(s, 10.0, 0.01)),
    Variant("xgb_baseline", "boosting", "ohe_unscaled", "XGBoost defaults with scale_pos_weight=2", _xgb, ("xgboost",)),
    Variant("xgb_tuned", "boosting", "ohe_unscaled", "XGBoost deeper search result", lambda s: _xgb_tuned(s), ("xgboost",)),
```

Add the `_xgb_tuned` builder next to `_xgb`:

```python
def _xgb_tuned(seed: int) -> Any:
    XGBClassifier = getattr(importlib.import_module("xgboost"), "XGBClassifier")
    return XGBClassifier(
        n_estimators=800,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=2.0,
        scale_pos_weight=2.0,
        tree_method="hist",
        device="cuda",
        eval_metric="logloss",
        n_jobs=2,
        random_state=seed,
    )
```

- [ ] **Step 3: Add the six-family map**

After `VARIANT_NAMES` (line 303), add:

```python
CORE_FAMILIES = {
    "linear": ("logreg_l2_balanced", "logreg_l2_rare100"),
    "bagging": ("rf_250_balanced", "rf_500_depth16"),
    "boosting": ("histgb_plain", "histgb_regularized"),
    "deep": ("mlp_64", "mlp_128_64"),
    "kernel": ("svm_rbf_baseline", "svm_rbf_tuned"),
    "xgboost": ("xgb_baseline", "xgb_tuned"),
}
```

- [ ] **Step 4: Verify**

Run: `python classification/experiments/run_matrix.py --variant svm_rbf_baseline --variant xgb_baseline --smoke --max-trials 2`
Expected: two trials, both `ok` in `results/last_run_metrics.md`; if xgboost is missing, one `skipped` record naming `xgboost`.

---

### Task 2: Create the six technique overlays

**Files:**
- Create: `classification/experiments/techniques.py`

**Interfaces:**
- Consumes: `models.build_pipeline`, `models.PREPROCESSINGS`.
- Produces: `TECHNIQUES`, `build_technique_pipeline(name, config, seed) -> Pipeline`.

- [ ] **Step 1: Write the module**

```python
from __future__ import annotations

from typing import Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.pipeline import Pipeline

from .models import build_pipeline

TECHNIQUES = {
    "hpo": ("none", "random_small", "random_large"),
    "encoding": ("ohe_scaled", "ohe_rare", "ordinal"),
    "imbalance": ("none", "balanced", "balanced_subsample"),
    "calibration": ("none", "sigmoid", "isotonic"),
    "projection": ("raw", "pca", "lda"),
    "ensemble": ("none", "voting", "stacking"),
}


def build_technique_pipeline(variant_name: str, config: dict[str, str], seed: int) -> Any:
    pipeline = build_pipeline(variant_name, seed=seed)
    steps = [("preprocess", pipeline.named_steps["preprocess"])]

    projection = config.get("projection", "raw")
    if projection == "pca":
        steps.append(("projection", PCA(n_components=0.95, random_state=seed)))
    elif projection == "lda":
        steps.append(("projection", LinearDiscriminantAnalysis()))

    base_name = "model"
    model = pipeline.named_steps["model"]
    ensemble = config.get("ensemble", "none")
    if ensemble == "voting":
        from .models import build_pipeline as build
        other = build("rf_250_balanced", seed=seed).named_steps["model"]
        model = VotingClassifier([(base_name, model), ("rf", other)], voting="soft")
    elif ensemble == "stacking":
        from .models import build_pipeline as build
        other = build("histgb_plain", seed=seed).named_steps["model"]
        model = StackingClassifier(
            [(base_name, model), ("histgb", other)],
            final_estimator=None,
            cv=3,
            stack_method="predict_proba",
        )
    steps.append((base_name, model))
    result = Pipeline(steps)

    calibration = config.get("calibration", "none")
    if calibration != "none":
        result = CalibratedClassifierCV(estimator=result, method=calibration, cv=3, ensemble=True)
    return result
```

- [ ] **Step 2: Verify**

Run: `python -c "from classification.experiments.techniques import TECHNIQUES, build_technique_pipeline; print(sorted(TECHNIQUES)); print(build_technique_pipeline('logreg_l2_balanced', {}, 42))"`
Expected: six technique names printed, then a Pipeline repr.

---

### Task 3: Generate the ~300-trial manifest

**Files:**
- Create: `classification/experiments/matrix_config.py`

**Interfaces:**
- Consumes: `models.CORE_FAMILIES`, `techniques.TECHNIQUES`.
- Produces: `build_manifest(seed: int, budget: int) -> list[dict]` and CLI writing `config-manifest.json`.

- [ ] **Step 1: Write the module**

```python
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .models import CORE_FAMILIES
from .techniques import TECHNIQUES


def build_manifest(seed: int = 42, budget: int = 300) -> list[dict]:
    rng = random.Random(seed)
    configs = []
    for family, variants in CORE_FAMILIES.items():
        for variant in variants:
            for _ in range(max(1, budget // (len(CORE_FAMILIES) * 4))):
                config = {
                    "variant": variant,
                    "family": family,
                    "hpo": rng.choice(TECHNIQUES["hpo"]),
                    "encoding": rng.choice(TECHNIQUES["encoding"]),
                    "imbalance": rng.choice(TECHNIQUES["imbalance"]),
                    "calibration": rng.choice(TECHNIQUES["calibration"]),
                    "projection": rng.choice(TECHNIQUES["projection"]),
                    "ensemble": rng.choice(TECHNIQUES["ensemble"]),
                    "reason": f"sampled technique overlay for {variant}",
                }
                configs.append(config)
    rng.shuffle(configs)
    return configs[:budget]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=300)
    parser.add_argument("--output", default="classification/experiments/config-manifest.json")
    args = parser.parse_args()
    configs = build_manifest(args.seed, args.budget)
    Path(args.output).write_text(json.dumps(configs, indent=2), encoding="utf-8")
    print(f"wrote {len(configs)} configs to {args.output}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify**

Run: `python -m classification.experiments.matrix_config --budget 300`
Expected: `wrote 300 configs to classification/experiments/config-manifest.json`.

---

### Task 4: Execute the manifest in the harness

**Files:**
- Modify: `classification/experiments/run_matrix.py:171-230` (CLI and variant selection)

**Interfaces:**
- Consumes: `matrix_config.build_manifest` output, `techniques.build_technique_pipeline`.
- Produces: trial records with a `config` field containing the technique overlay.

- [ ] **Step 1: Add the CLI flag**

At line 184, add:

```python
    parser.add_argument("--config-manifest", default=None, help="JSON manifest from matrix_config.py.")
```

- [ ] **Step 2: Load the manifest and build overlayed pipelines**

After line 222, insert:

```python
    overlay_configs = [{} for _ in variants]
    if args.config_manifest:
        manifest_rows = json.loads(Path(args.config_manifest).read_text(encoding="utf-8"))
        by_variant: dict[str, list[dict]] = {}
        for row in manifest_rows:
            by_variant.setdefault(row["variant"], []).append(row)
        overlay_configs = [by_variant.get(v.name, [{}])[0] for v in variants]
```

At line 111 in `run_fold`, replace `pipeline = build_pipeline(variant.name, seed=seed)` with:

```python
        pipeline = build_technique_pipeline(variant.name, overlay, seed=seed)
```

and add `overlay: dict[str, str]` to `run_fold`'s signature, passing `overlay_configs[index]` at the call site (line 293).

- [ ] **Step 3: Verify**

Run: `python classification/experiments/run_matrix.py --config-manifest classification/experiments/config-manifest.json --smoke --max-trials 4`
Expected: four non-empty rows in `results/last_run_metrics.md` with a `config` object in each trial JSON.

---

### Task 5: Rank by technique axis

**Files:**
- Modify: `classification/experiments/report.py`

**Interfaces:**
- Consumes: `results/trials.jsonl`.
- Produces: leaderboard columns `family` and `technique`, plus a per-technique summary table.

- [ ] **Step 1: Add technique grouping**

In `report.py`, after loading the trial records, build a second index:

```python
def write_technique_leaderboard(records, path):
    from collections import defaultdict
    groups = defaultdict(list)
    for record in records:
        if record.get("status") != "ok":
            continue
        config = record.get("config", {})
        for key in ("hpo", "encoding", "imbalance", "calibration", "projection", "ensemble"):
            value = config.get(key, "none")
            groups[(key, value)].append(record["metrics"]["roc_auc"])
    rows = sorted(
        ((key, value, sum(scores) / len(scores), len(scores)) for (key, value), scores in groups.items()),
        key=lambda row: row[2],
        reverse=True,
    )
    lines = ["| axis | option | mean roc_auc | trials |", "| --- | --- | ---: | ---: |"]
    lines += [f"| {k} | {v} | {mean:.4f} | {n} |" for k, v, mean, n in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
```

Call it after the main leaderboard write with `out / "technique_leaderboard.md"`.

- [ ] **Step 2: Verify**

Run: `python classification/experiments/report.py --top 10`
Expected: `leaderboard.md` and `technique_leaderboard.md` contain rows and no `INCOMPLETE` marker on complete variants.

---

### Task 6: GitHub research worker

**Files:**
- Create: `classification/research/technique-landscape.md`

**Interfaces:**
- Consumes: `gh` CLI and Orca browser.
- Produces: six sections, one per technique, with repo URL, license, version/Python constraints, and the config axis it maps to.

- [ ] **Step 1: Dispatch an Orca worker**

Prompt: research Optuna, category_encoders, imbalanced-learn, sklearn calibration, sklearn PCA/LDA, and sklearn Voting/Stacking on GitHub with `gh api repos/<owner>/<repo>`. Write `classification/research/technique-landscape.md`. Use the browser only to read a README visually. Do not invent links or metrics.

- [ ] **Step 2: Verify**

Run: `rg -c "https://github.com/" classification/research/technique-landscape.md`
Expected: at least six real GitHub URLs.

---

### Task 7: Colab GPU execution and result import

**Files:**
- Create: `docs/colab-runbook.md`

**Interfaces:**
- Consumes: `data/processed/train.csv`, `classification/` harness, Colab `MachineLearning.ipynb`.
- Produces: results in `classification/experiments/results/`.

- [ ] **Step 1: Attach GPU**

In the open Colab tab, click Runtime > Change runtime type > GPU > Save, then Connect. Record the runtime type in the runbook.

- [ ] **Step 2: Upload data and code**

Upload `data/processed/train.csv` into `/content/`, copy `classification/` into `/content/`, and `pip install xgboost==2.1.4 optuna imbalanced-learn category-encoders`.

- [ ] **Step 3: Run the matrix**

`!python classification/experiments/run_matrix.py --config-manifest classification/experiments/config-manifest.json --folds 3 --seed 42`

- [ ] **Step 4: Import results**

Download the results directory into `classification/experiments/results/` locally. Verify the manifest `data_sha256` matches the local `train.csv`.

---

### Task 8: Generate the report

**Files:**
- Create: `classification/report_builder.py`
- Create: `docs/classification-report.md`

**Interfaces:**
- Consumes: leaderboards, research doc, leakage audit JSON.
- Produces: the tracked Markdown report.

- [ ] **Step 1: Write the builder**

```python
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "classification" / "experiments" / "results"
RESEARCH = ROOT / "classification" / "research" / "technique-landscape.md"
LEAKAGE = ROOT / "data" / "processed" / "leakage_audit.json"
OUT = ROOT / "docs" / "classification-report.md"


def read(path):
    return path.read_text(encoding="utf-8") if path.exists() else "_not available_"


def main():
    sections = [
        "# Classification Report",
        "## Problem framing and prediction point",
        "Prediction point: the instant the guest clicks Book Now. Target: IsCanceled.",
        "## Leakage audit",
        read(LEAKAGE),
        "## Model comparison",
        read(RESULTS / "leaderboard.md"),
        "## Technique comparison",
        read(RESULTS / "technique_leaderboard.md"),
        "## Research landscape",
        read(RESEARCH),
        "## Final holdout audit",
        "_filled after the single --confirm-final run_",
    ]
    OUT.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
```

Note: this file intentionally contains no code comments, per the global constraints.

- [ ] **Step 2: Verify**

Run: `python classification/report_builder.py`
Expected: `docs/classification-report.md` exists and contains the headings "Leakage audit", "Baseline vs tuned" and "Final holdout audit".

---

### Task 9: Final audit and verification

**Files:**
- Modify: none (read-only verification)
- 
- [ ] **Step 1: Run smoke and help checks**

Run each new script with `--help`; expect exit 0. Run the 4-trial smoke; expect non-empty metrics.

- [ ] **Step 2: Check the firewall and holdout**

Assert no `BANNED_COLUMNS` entry appears in `FEATURES`; assert `holdout.csv` SHA-256 still matches `holdout.lock.json`.

- [ ] **Step 3: Single final audit**

After model selection, run `python classification/experiments/holdout_audit.py --confirm-final` exactly once and paste the result into the report.
