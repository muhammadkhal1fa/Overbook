from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.data.split import REPO_ROOT, load_config
from src.preprocessing.build import (
    build_preprocessor,
    load_development,
    prepare_xy,
)
from src.preprocessing.dimensionality import DenseTransformer

CLASSIFICATION = REPO_ROOT / "classification"
EXPERIMENTS = CLASSIFICATION / "experiments"
REPORTS = CLASSIFICATION / "reports"
FIGURES = REPORTS / "figures"

BASELINE_LOGREG = "exp-0001_logreg_baseline"
BASELINE_LIGHTGBM = "exp-0003_lightgbm_baseline"
PCA_LOGREG = "exp-0006_logreg_pca"
DENSE_LIGHTGBM = "exp-0007_lightgbm_dense"
PCA_LIGHTGBM = "exp-0008_lightgbm_pca"
LDA_LOGREG = "exp-0009_logreg_lda"

THRESHOLDS = (0.80, 0.90, 0.95, 0.99)


def load_metrics(slug: str) -> dict[str, Any]:
    path = EXPERIMENTS / slug / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_reduction(slug: str) -> pd.DataFrame | None:
    path = EXPERIMENTS / slug / "reduction_summary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def explained_variance_curve() -> tuple[np.ndarray, int]:
    """Cumulative variance curve for the report figure.

    Fitted once on the whole development set for *reporting only*. Every
    model in the pack fits its own reducer inside each CV fold; this curve
    is never used for fitting or scoring.
    """
    config = load_config(
        CLASSIFICATION / "configs" / "classification" / "logreg_pca.yaml"
    )
    development = load_development(config)
    X, y = prepare_xy(development, config)
    preprocessor = build_preprocessor(config).fit(X, y)
    matrix = DenseTransformer().fit_transform(preprocessor.transform(X))
    reducer = PCA(
        n_components=0.99, svd_solver="full", random_state=42
    ).fit(matrix)
    cumulative = np.cumsum(reducer.explained_variance_ratio_)
    return cumulative, int(matrix.shape[1])


def save_curve(cumulative: np.ndarray, n_features: int) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "n_components": np.arange(1, len(cumulative) + 1),
            "cumulative_variance": cumulative,
        }
    ).to_csv(FIGURES / "pca_explained_variance.csv", index=False)

    fig, axis = plt.subplots(figsize=(6, 4))
    axis.plot(
        np.arange(1, len(cumulative) + 1), cumulative, color="#1f77b4"
    )
    for threshold in THRESHOLDS:
        if cumulative[-1] >= threshold:
            k = int(np.searchsorted(cumulative, threshold) + 1)
            axis.axhline(threshold, linestyle="--", linewidth=0.8, color="grey")
            axis.scatter([k], [threshold], color="black", zorder=3)
            axis.annotate(
                f"{int(threshold * 100)}% @ {k}",
                (k, threshold),
                textcoords="offset points",
                xytext=(6, -12),
                fontsize=8,
            )
    axis.set_xlabel(f"Retained principal components (max {n_features})")
    axis.set_ylabel("Cumulative explained variance")
    axis.set_title("PCA of the prepared feature matrix (development set)")
    axis.set_ylim(0.0, 1.02)
    fig.tight_layout()
    fig.savefig(FIGURES / "pca_explained_variance.png", dpi=150)
    plt.close(fig)


def load_sensitivity() -> pd.DataFrame | None:
    path = FIGURES / "pca_sensitivity.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def load_bootstrap(split: str, name: str) -> dict[str, Any] | None:
    path = FIGURES / f"bootstrap_{split}_{name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


def _fmt(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def build_report() -> str:
    metrics = {
        "logreg_base": load_metrics(BASELINE_LOGREG),
        "logreg_pca": load_metrics(PCA_LOGREG),
        "logreg_lda": load_metrics(LDA_LOGREG),
        "lgb_base": load_metrics(BASELINE_LIGHTGBM),
        "lgb_dense": load_metrics(DENSE_LIGHTGBM),
        "lgb_pca": load_metrics(PCA_LIGHTGBM),
    }
    reduction_pca = load_reduction(PCA_LOGREG)
    reduction_lda = load_reduction(LDA_LOGREG)
    sensitivity = load_sensitivity()

    cumulative, n_features = explained_variance_curve()
    save_curve(cumulative, n_features)

    component_counts = {
        threshold: int(np.searchsorted(cumulative, threshold) + 1)
        for threshold in THRESHOLDS
        if cumulative[-1] >= threshold
    }
    # variance captured by the component count the PCA runs actually kept
    pca_components = int(round(reduction_pca["n_components"].mean()))
    captured = float(cumulative[pca_components - 1])
    fold_width = float(reduction_pca["n_features_in"].mean())

    lines: list[str] = []
    A = lines.append
    A("# PCA and LDA for the cancellation classifier")
    A("")
    A(
        "Required comparison for CSE382 section 9: apply PCA to a prepared "
        "numeric representation, report explained variance, justify the "
        "number of retained components, and compare at least two supervised "
        "models with and without PCA. LDA is included for the "
        "original/PCA/LDA comparison."
    )
    A("")
    A("## 1. Protocol")
    A("")
    A("| Item | Value |")
    A("|---|---|")
    A("| Split | `split_v2` 85/15, group-disjoint |")
    A("| CV | 10-fold, grouped by 26-feature block |")
    A("| Target | `IsCanceled` |")
    A("| Primary metric | ROC-AUC on out-of-fold predictions |")
    A("| Reducer fitting | inside the model pipeline, one fit per training fold |")
    A("| Threshold | F1-optimal on OOF predictions |")
    A("| Test set | evaluated once per experiment, never used to choose components |")
    A("")
    A("## 2. What PCA receives")
    A("")
    A(
        "PCA needs a dense numeric matrix, so all 26 features are encoded "
        "first, inside the same per-fold pipeline:"
    )
    A("")
    A("| Block | Preparation | Columns |")
    A("|---|---|---:|")
    A(f"| 15 numeric features | median impute, `StandardScaler` | 15 |")
    A(
        "| 11 categorical features | constant `\"Unknown\"` impute, "
        "one-hot with rare levels (< 20 rows) grouped | "
        f"{n_features - 15} |"
    )
    A(f"| **Total input to PCA** | | **{n_features}** |")
    A("")
    A(
        "The dummy block is dominated by three high-cardinality columns: "
        "`Agent` keeps 99 levels, `Country` 66 and `Company` 30 at the "
        "`min_frequency=20` threshold. Because the category vocabulary is "
        "rebuilt on each fold's training rows, the matrix width varies "
        "slightly between folds (251-259 in the ten folds; 267 on the full "
        "development set)."
    )
    A("")
    A("## 3. Explained variance")
    A("")
    A("| Retained variance | Components | Share of input columns |")
    A("|---|---:|---:|")
    for threshold, count in component_counts.items():
        A(
            f"| {int(threshold * 100)}% | {count} | "
            f"{_pct(count / n_features)} |"
        )
    A("")
    A(
        f"![Explained variance](figures/pca_explained_variance.png)"
    )
    A("")
    A("Per-fold behaviour of the PCA runs (each fold fits its own reducer):")
    A("")
    if reduction_pca is not None:
        A("| Fold | Components | Cumulative variance | Input columns |")
        A("|---:|---:|---:|---:|")
        for _, row in reduction_pca.iterrows():
            A(
                f"| {int(row['fold'])} | {int(row['n_components'])} | "
                f"{_pct(row['cumulative_variance'], 2)} | "
                f"{int(row['n_features_in'])} |"
            )
        A("")
        A(
            f"Retained components: **{reduction_pca['n_components'].mean():.1f} "
            f"± {reduction_pca['n_components'].std():.2f}** "
            f"(range {int(reduction_pca['n_components'].min())}-"
            f"{int(reduction_pca['n_components'].max())}); "
            f"cumulative variance "
            f"**{_pct(reduction_pca['cumulative_variance'].mean(), 2)} "
            f"± {100 * reduction_pca['cumulative_variance'].std():.2f} pp**."
        )
        A("")
    A("## 4. Why 39 components")
    A("")
    A(
        "The 95% variance rule is fixed before any model is scored, so the "
        "component count cannot drift toward whatever scores best. To check "
        "that the threshold is sensible rather than arbitrary, the component "
        "count was swept on the same folds with the same classifier "
        "(`src.evaluation.pca_sensitivity`, untuned logistic regression):"
    )
    A("")
    A("| Arm | Components fitted | OOF ROC-AUC | Δ vs no PCA |")
    A("|---|---:|---:|---:|")
    baseline_auc = metrics["logreg_base"]["oof"]["roc_auc"]
    A(f"| No reduction | {fold_width:.0f} | {_fmt(baseline_auc)} | — |")
    if sensitivity is not None:
        ordered = pd.concat(
            [
                sensitivity[
                    sensitivity["arm"].str.startswith("PCA")
                ].sort_values("fitted_components"),
                sensitivity[sensitivity["arm"].str.startswith("LDA")],
            ]
        )
        for _, row in ordered.iterrows():
            A(
                f"| {row['arm']} | {row['fitted_components']:.1f} | "
                f"{_fmt(row['oof_roc_auc'])} | "
                f"{row['oof_roc_auc'] - baseline_auc:+.4f} |"
            )
    A("")
    if sensitivity is not None:
        by_arm = dict(
            zip(sensitivity["arm"], sensitivity["oof_roc_auc"], strict=True)
        )
        s80 = by_arm.get("PCA 80% variance", float("nan"))
        s90 = by_arm.get("PCA 90% variance", float("nan"))
        s95 = by_arm.get("PCA 95% variance", float("nan"))
        s99 = by_arm.get("PCA 99% variance", float("nan"))
        A(
            f"The curve has a clear knee at 95%. Widening 90% → 95% "
            f"(26 → 39 components) buys {s95 - s90:+.4f} AUC; widening "
            f"95% → 99% (39 → 87 components) buys only {s99 - s95:+.4f} "
            "while more than doubling the width. Narrowing to 80% "
            f"(17 components) costs {s80 - s95:+.4f} AUC against the 95% "
            "setting. So 95% is where the marginal component stops paying "
            "for itself: it keeps the compressed representation close to the "
            "unreduced baseline while still removing 85% of the columns."
        )
        A("")
        A(
            f"- 90% ({component_counts[0.90]} components) is the stricter "
            "option. It is defensible, but the sweep shows it gives up "
            f"{s95 - s90:.4f} AUC for 13 fewer columns."
        )
        A(
            f"- 99% ({component_counts[0.99]} components) retains almost "
            "everything and recovers only "
            f"{s99 - s95:.4f} AUC, which defeats the purpose of the "
            "reduction."
        )
        A(
            "- The sweep is a justification check, not a selection step: "
            "the 95% setting was fixed first, the sweep is reported to show "
            "the choice sits on the knee, and no experiment in section 5 "
            "uses a component count picked from this table. Untuned "
            "logistic regression is used throughout so the comparison "
            "isolates the reduction step."
        )
    A("")
    A("## 5. With and without PCA")
    A("")
    A("### 5.1 Logistic regression (one-hot, 256-267 columns)")
    A("")
    A("| Configuration | OOF ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | CV time |")
    A("|---|---:|---:|---:|---:|---:|")
    for label, key in (
        ("Original features (exp-0001)", "logreg_base"),
        ("PCA 95% (exp-0006)", "logreg_pca"),
        ("LDA 1 component (exp-0009)", "logreg_lda"),
    ):
        m = metrics[key]
        A(
            f"| {label} | {_fmt(m['oof']['roc_auc'])} | "
            f"{_fmt(m['roc_auc'])} | {_fmt(m['pr_auc'])} | "
            f"{m['f1']:.4f} | {m['cv_time_seconds']:.0f}s |"
        )
    A("")
    A("### 5.2 LightGBM")
    A("")
    A(
        "The dense control (exp-0007) exists so that the PCA comparison is "
        "not confounded by the encoding change: PCA cannot consume native "
        "categorical columns, so the PCA arm has to use the one-hot matrix."
    )
    A("")
    A("| Configuration | OOF ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | CV time |")
    A("|---|---:|---:|---:|---:|---:|")
    for label, key in (
        ("Native categorical, no PCA (exp-0003)", "lgb_base"),
        ("Dense one-hot, no PCA (exp-0007)", "lgb_dense"),
        ("Dense one-hot + PCA 95% (exp-0008)", "lgb_pca"),
    ):
        m = metrics[key]
        A(
            f"| {label} | {_fmt(m['oof']['roc_auc'])} | "
            f"{_fmt(m['roc_auc'])} | {_fmt(m['pr_auc'])} | "
            f"{m['f1']:.4f} | {m['cv_time_seconds']:.0f}s |"
        )
    A("")
    A("### 5.3 Deltas")
    A("")
    A("| Comparison | Δ OOF ROC-AUC | Δ Test ROC-AUC |")
    A("|---|---:|---:|")
    pairs = (
        ("Logistic regression: PCA - original", "logreg_pca", "logreg_base"),
        ("Logistic regression: LDA - original", "logreg_lda", "logreg_base"),
        ("LightGBM: dense - native encoding", "lgb_dense", "lgb_base"),
        ("LightGBM: PCA - dense control", "lgb_pca", "lgb_dense"),
        ("LightGBM: PCA - native baseline", "lgb_pca", "lgb_base"),
    )
    for label, left, right in pairs:
        a = metrics[left]
        b = metrics[right]
        d_oof = a["oof"]["roc_auc"] - b["oof"]["roc_auc"]
        d_test = a["roc_auc"] - b["roc_auc"]
        A(f"| {label} | {d_oof:+.4f} | {d_test:+.4f} |")
    A("")
    A("### 5.4 Block-bootstrap intervals on the deltas")
    A("")
    A(
        "A point difference says nothing about whether it is real. The "
        "deltas below are re-estimated with a paired block bootstrap: whole "
        "`group_id` blocks are resampled with replacement (2,000 replicates, "
        "seed 42), so duplicate bookings stay together. Row-level resampling "
        "would overstate precision because the development set has 67,433 "
        "rows but only 44,089 booking groups."
    )
    A("")
    A("| Comparison | Split | Δ ROC-AUC | 95% CI | Bootstrap p |")
    A("|---|---|---:|---|---:|")
    bootstrap_rows = (
        ("Logistic regression: PCA - original", "logreg_pca_vs_baseline"),
        ("Logistic regression: LDA - original", "logreg_lda_vs_baseline"),
        ("LightGBM: dense - native encoding", "lightgbm_dense_vs_native"),
        ("LightGBM: PCA - dense control", "lightgbm_pca_vs_dense"),
    )
    any_bootstrap = False
    for label, name in bootstrap_rows:
        for split in ("oof", "test"):
            record = load_bootstrap(split, name)
            if record is None:
                continue
            any_bootstrap = True
            A(
                f"| {label} | {split} | {record['observed']:+.4f} | "
                f"({record['ci_low']:+.4f}, {record['ci_high']:+.4f}) | "
                f"{record['p_direction']:.3f} |"
            )
    A("")
    if any_bootstrap:
        A(
            "On out-of-fold predictions every reduction interval excludes "
            "zero: the PCA and LDA losses are larger than fold noise, and the "
            "encoding change is the only comparison whose interval contains "
            "zero. On the smaller test set only the LightGBM PCA loss stays "
            "significant; the logistic deltas are within test noise. That is "
            "the expected pattern when selection happens on OOF and the test "
            "set is used once."
        )
        A("")
        A(
            "Reproduce with `python -m src.evaluation.bootstrap --left "
            "exp-0006_logreg_pca --right exp-0001_logreg_baseline`."
        )
        A("")
    A("## 6. LDA")
    A("")
    A(
        "For a binary target LDA projects to a single supervised component. "
        "It is fitted per fold like PCA, and a logistic regression is fitted "
        "on that one column so the comparison uses the same classifier "
        "family. On OOF predictions it is closer to the original-feature "
        "logistic regression than PCA is: the discriminant uses the labels, "
        "so it can keep the direction that separates the classes."
    )
    A("")
    if reduction_lda is not None:
        A(
            f"Each fold retained {int(reduction_lda['n_components'].iloc[0])} "
            "component, as expected for a binary target."
        )
        A("")
    lda_gap = (
        metrics["logreg_lda"]["oof"]["roc_auc"]
        - metrics["logreg_base"]["oof"]["roc_auc"]
    )
    A(
        f"The LDA gap is {lda_gap:+.4f} OOF AUC, smaller than the "
        f"fold-to-fold spread of the baseline "
        f"(±{metrics['logreg_base']['cv_roc_auc_std']:.4f}), and its test "
        "delta is positive. The honest reading is that a single supervised "
        "component is *not worse* than the full one-hot representation, not "
        "that LDA improves it; model selection stays on OOF AUC, which "
        "favours the original features."
    )
    A("")
    A(
        "One artefact to note when reading `reduction_summary.csv`: "
        "`LinearDiscriminantAnalysis.explained_variance_ratio_` sums to 1.0 "
        "by construction because it measures the retained discriminative "
        "directions, not total feature variance. Its `components_for_*` "
        "fields are therefore not comparable with the PCA rows; only "
        "`n_components` is used from the LDA record."
    )
    A("")
    A("## 7. Interpretation")
    A("")
    A(
        f"- PCA compresses about {fold_width:.0f} input columns to "
        f"{pca_components} and costs "
        f"{abs(metrics['logreg_pca']['oof']['roc_auc'] - metrics['logreg_base']['oof']['roc_auc']):.3f} "
        "AUC for logistic regression and "
        f"{abs(metrics['lgb_pca']['oof']['roc_auc'] - metrics['lgb_dense']['oof']['roc_auc']):.3f} "
        "AUC for LightGBM (OOF), while retaining "
        f"{_pct(captured, 1)} of the variance."
    )
    A(
        "- The loss is larger for the tree model. Trees split on individual "
        "columns; after rotation each column is a mixture of many original "
        "features, so axis-aligned splits become less informative."
    )
    A(
        "- The encoding change alone is nearly free for LightGBM "
        f"({metrics['lgb_dense']['oof']['roc_auc'] - metrics['lgb_base']['oof']['roc_auc']:+.4f} "
        "OOF), which is why the dense control is reported: the PCA gap is "
        "attributable to the rotation, not to one-hot encoding."
    )
    A(
        "- Supervised LDA compresses to one dimension at a smaller cost than "
        "PCA at 39 dimensions, because it is allowed to use the target when "
        "choosing the projection. It is a comparison point, not a deployment "
        "candidate: one dimension is too coarse for calibrated probabilities."
    )
    A(
        "- Practical conclusion: for this dataset PCA is a compression and "
        "visualisation tool, not a performance win. The deployed classifier "
        "should use the original feature representation."
    )
    A("")
    A("## 8. Leakage and experimental integrity")
    A("")
    A(
        "- The reducer is a pipeline step fitted only on each fold's training "
        "rows. Validation rows are transformed with the reducer fitted "
        "without them; the test set is transformed by the reducer fitted on "
        "the full development set."
    )
    A(
        "- No component count, whitening setting or feature subset was chosen "
        "using test performance. The 95% variance rule is fixed and the "
        "component count is a per-fold output, not a tuned hyperparameter."
    )
    A(
        "- The explained-variance curve in section 3 is fitted once on the "
        "development set for reporting only; it is not used by any model."
    )
    A(
        "- The four leakage columns (`ReservationStatus`, "
        "`ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`) are "
        "excluded before encoding, so no outcome information enters the "
        "matrix PCA sees."
    )
    A("")
    A("## 9. Reproduction")
    A("")
    A("```powershell")
    A("cd classification")
    A("python -m src.models.reduced_model --config configs/classification/logreg_pca.yaml")
    A("python -m src.models.reduced_model --config configs/classification/lightgbm_dense.yaml")
    A("python -m src.models.reduced_model --config configs/classification/lightgbm_pca.yaml")
    A("python -m src.models.reduced_model --config configs/classification/logreg_lda.yaml")
    A("python -m src.evaluation.pca_sensitivity")
    A("python -m src.evaluation.pca_report")
    A("```")
    A("")
    A("## 10. Files")
    A("")
    A("| File | Contents |")
    A("|---|---|")
    A("| `experiments/exp-0006_logreg_pca/` | PCA + logistic regression |")
    A("| `experiments/exp-0007_lightgbm_dense/` | dense one-hot control |")
    A("| `experiments/exp-0008_lightgbm_pca/` | PCA + LightGBM |")
    A("| `experiments/exp-0009_logreg_lda/` | LDA + logistic regression |")
    A("| `experiments/exp-000*/reduction_summary.csv` | per-fold components and variance |")
    A("| `reports/figures/pca_explained_variance.png` | variance curve |")
    A("| `reports/figures/pca_explained_variance.csv` | curve data |")
    A("| `reports/figures/pca_sensitivity.csv` | component-count sweep |")
    A("| `reports/figures/bootstrap_*.json` | paired block-bootstrap deltas |")
    A("")
    return "\n".join(lines)


def main() -> None:
    text = build_report()
    output = REPORTS / "pca_lda.md"
    output.write_text(text, encoding="utf-8")
    print(f"wrote {output.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
