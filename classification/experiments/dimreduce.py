from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from classification.experiments.models import (
    BANNED_COLUMNS,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
)

DEFAULT_DATA = ROOT / "data" / "processed" / "train.csv"
DEFAULT_OUT = ROOT / "results" / "dimreduce"
N_COMPONENTS_LIST = (2, 5, 10, 20, 30, 50)
CUMULATIVE_TARGET = 0.95
FOLDS = 3
SEED = 42

MODELS = {
    "histgb_plain": lambda seed: HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    ),
    "rf_250_balanced": lambda seed: RandomForestClassifier(
        n_estimators=250,
        max_depth=None,
        max_features="sqrt",
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=seed,
    ),
    "logreg_l2_balanced": lambda seed: LogisticRegression(
        C=1.0,
        penalty="l2",
        solver="lbfgs",
        max_iter=2000,
        class_weight="balanced",
        random_state=seed,
    ),
}


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_data(data_path: Path):
    frame = pd.read_csv(data_path)
    feature_cols = [c for c in frame.columns if c != TARGET and c not in BANNED_COLUMNS]
    missing = [c for c in [TARGET] if c not in frame.columns]
    if missing:
        raise ValueError(f"columns missing from {data_path}: {missing}")
    if not feature_cols:
        raise ValueError(f"no feature columns in {data_path}")
    X = frame[feature_cols].copy()
    y = frame[TARGET].to_numpy(dtype=int)
    return X, y


def _to_numeric(X):
    import pandas as pd

    frame = pd.DataFrame(X)
    converted = frame.apply(pd.to_numeric, errors="coerce")
    mask = converted.isna() & frame.notna()
    if mask.to_numpy().any():
        for column in frame.columns[mask.any()]:
            rows = mask[column]
            parsed = pd.to_datetime(frame.loc[rows, column], errors="coerce")
            recovered = parsed.astype("int64").astype("float64")
            recovered[parsed.isna()] = np.nan
            converted.loc[rows, column] = recovered
    return converted


def split_columns(X_df: pd.DataFrame):
    numeric = []
    categorical = []
    for c in X_df.columns:
        if pd.api.types.is_numeric_dtype(X_df[c]):
            numeric.append(c)
        else:
            conv = _to_numeric(X_df[[c]].to_numpy())
            frac = float(pd.Series(conv.iloc[:, 0]).notna().mean())
            if frac >= 0.8:
                numeric.append(c)
            else:
                categorical.append(c)
    return numeric, categorical


def build_preprocessor(X_df: pd.DataFrame) -> ColumnTransformer:
    numeric_cols, categorical_cols = split_columns(X_df)
    transforms = []
    if numeric_cols:
        transforms.append(
            (
                "num",
                Pipeline(
                    [
                        ("to_numeric", FunctionTransformer(_to_numeric, feature_names_out="one-to-one")),
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transforms.append(
            (
                "cat",
                Pipeline(
                    [
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
                    ]
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(
        transforms,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def cv_scores(estimator_builder, X: np.ndarray, y: np.ndarray, folds: int = FOLDS, seed: int = SEED):
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    roc = []
    pr = []
    for train_idx, val_idx in splitter.split(X, y):
        est = estimator_builder(seed)
        est.fit(X[train_idx], y[train_idx])
        proba = est.predict_proba(X[val_idx])[:, 1]
        roc.append(roc_auc_score(y[val_idx], proba))
        pr.append(average_precision_score(y[val_idx], proba))
    return float(np.mean(roc)), float(np.std(roc)), float(np.mean(pr)), float(np.std(pr))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="PCA/LDA dimensionality study on development data only.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Development CSV (train only).")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Output directory.")
    args = parser.parse_args()

    data_path = Path(args.data)
    out = Path(args.out)
    for sub in ("", ):
        out.mkdir(parents=True, exist_ok=True)

    X_df, y = load_data(data_path)
    pre = build_preprocessor(X_df)
    Xs = pre.fit_transform(X_df)
    feature_names = list(pre.get_feature_names_out())

    pca_rows = []
    pca_models = {}
    max_n = int(Xs.shape[1])
    seen = set()
    for n in N_COMPONENTS_LIST:
        eff = min(n, max_n)
        if eff in seen:
            continue
        seen.add(eff)
        pca = PCA(n_components=eff, random_state=SEED)
        pca.fit(Xs)
        evr = float(pca.explained_variance_ratio_.sum())
        pca_rows.append({"n_components": eff, "explained_variance_ratio": round(evr, 6), "cumulative_variance": round(evr, 6)})
        pca_models[eff] = pca
    pca_csv = out / "pca-variance.csv"
    with pca_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["n_components", "explained_variance_ratio", "cumulative_variance"])
        writer.writeheader()
        writer.writerows(pca_rows)

    retained = None
    for row in pca_rows:
        if row["cumulative_variance"] >= CUMULATIVE_TARGET:
            retained = row["n_components"]
            break
    if retained is None:
        retained = N_COMPONENTS_LIST[-1]
    retained = min(retained, max_n)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ns = [r["n_components"] for r in pca_rows]
    cum = [r["cumulative_variance"] for r in pca_rows]
    ax.plot(ns, cum, marker="o", label="cumulative explained variance")
    ax.axhline(CUMULATIVE_TARGET, linestyle="--", color="red", label=f"{int(CUMULATIVE_TARGET*100)}% threshold")
    if retained in ns:
        ax.axvline(retained, linestyle=":", color="green", label=f"retained n={retained}")
    ax.set_xlabel("n_components")
    ax.set_ylabel("Cumulative explained variance ratio")
    ax.set_title("PCA cumulative explained variance (fit on train only)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(out / "pca-variance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    pca_retained = PCA(n_components=retained, random_state=SEED)
    Xpca = pca_retained.fit_transform(Xs)


    lda = LinearDiscriminantAnalysis()
    lda.fit(Xs, y)
    Xlda = lda.transform(Xs)
    coef = np.abs(lda.coef_.ravel())
    lda_map = {}
    for fname, w in zip(feature_names, coef):
        if fname.startswith("num__"):
            base = fname.split("__", 1)[1]
        elif fname.startswith("cat__"):
            base = fname.split("__", 1)[1].split("=", 1)[0]
        else:
            base = fname
        lda_map[base] = lda_map.get(base, 0.0) + float(w)
    lda_rows = sorted(lda_map.items(), key=lambda kv: -kv[1])
    lda_csv = out / "lda_coefficients.csv"
    with lda_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["base_feature", "abs_coefficient_sum", "rank"])
        for rank, (base, w) in enumerate(lda_rows, start=1):
            writer.writerow([base, f"{w:.8f}", rank])

    lda_separation = float(np.abs(lda.means_[1] - lda.means_[0]).sum())

    comparison = []
    for rep_name, Xmat in (("raw", Xs), ("pca", Xpca), ("lda", Xlda)):
        for model_name, builder in MODELS.items():
            roc_mean, roc_std, pr_mean, pr_std = cv_scores(builder, Xmat, y)
            comparison.append(
                {
                    "representation": rep_name,
                    "model": model_name,
                    "n_features": int(Xmat.shape[1]),
                    "roc_auc_mean": round(roc_mean, 6),
                    "roc_auc_std": round(roc_std, 6),
                    "pr_auc_mean": round(pr_mean, 6),
                    "pr_auc_std": round(pr_std, 6),
                }
            )

    comp_csv = out / "dimreduce_comparison.csv"
    with comp_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["representation", "model", "n_features", "roc_auc_mean", "roc_auc_std", "pr_auc_mean", "pr_auc_std"],
        )
        writer.writeheader()
        writer.writerows(comparison)

    summary = {
        "status": "complete",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "data": str(data_path),
        "data_sha256": sha256_file(data_path),
        "rows": int(len(X_df)),
        "target": TARGET,
        "folds": FOLDS,
        "seed": SEED,
        "cumulative_target": CUMULATIVE_TARGET,
        "retained_n_components": retained,
        "pca_rows": pca_rows,
        "lda_n_components": int(Xlda.shape[1]),
        "lda_separation": round(lda_separation, 6),
        "lda_top_features": [(base, round(w, 6)) for base, w in lda_rows[:10]],
        "comparison": comparison,
        "versions": {
            "python": sys.version.split()[0],
            "sklearn": __import__("sklearn").__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    (out / "dimreduce_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"retained n_components (95% variance): {retained}")
    print(f"lda n_components: {Xlda.shape[1]}  separation: {lda_separation:.4f}")
    print(f"comparison -> {comp_csv}")
    print(f"pca-variance -> {pca_csv}")
    print(f"pca-variance.png -> {out / 'pca-variance.png'}")
    print(f"lda_coefficients -> {lda_csv}")
    print(f"summary -> {out / 'dimreduce_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
