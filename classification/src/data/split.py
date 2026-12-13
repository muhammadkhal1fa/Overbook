from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

from src.preprocessing.normalize import missing_token_replacements

TARGET_COLUMN = "IsCanceled"
MISSING_SENTINEL = "__MISSING__"
SPLIT_ORDER = ("train", "validation", "test")
REPO_ROOT = Path(__file__).resolve().parents[3]


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_dataframe(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _is_text_column(series: pd.Series) -> bool:
    return (
        pd.api.types.is_string_dtype(series.dtype)
        or pd.api.types.is_object_dtype(series.dtype)
    )


def build_group_key(df: pd.DataFrame, config: dict[str, Any]) -> pd.Series:
    target_column = str(config.get("target", TARGET_COLUMN))
    drop_columns = list(config["drop_columns"])
    feature_frame = df.drop(
        columns=[target_column, *drop_columns], errors="ignore"
    ).copy()

    for column in feature_frame.columns:
        if _is_text_column(feature_frame[column]):
            feature_frame[column] = feature_frame[column].astype("string").str.strip()
            feature_frame[column] = feature_frame[column].replace(
                missing_token_replacements()
            )

    feature_frame = feature_frame.astype("string").fillna(MISSING_SENTINEL)
    return feature_frame.agg("|".join, axis=1)


def assign_groups(group_key: pd.Series) -> pd.Series:
    codes, _ = pd.factorize(group_key, sort=True)
    return pd.Series(codes, index=group_key.index, name="group_id", dtype="int64")


def build_split(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    target_column = str(config.get("target", TARGET_COLUMN))
    group_key = build_group_key(df, config)
    group_id = assign_groups(group_key)
    split_config = config["split"]
    n_splits = int(split_config["n_splits"])
    random_state = int(split_config["random_state"])
    shuffle = bool(split_config.get("shuffle", True))

    fold = np.full(len(df), -1, dtype=int)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state,
    )
    for fold_id, (_, test_index) in enumerate(
        splitter.split(np.zeros(len(df)), df[target_column].to_numpy(), group_id.to_numpy())
    ):
        fold[test_index] = fold_id

    if (fold < 0).any():
        raise RuntimeError("Some rows were not assigned to a fold.")

    split = np.full(len(df), "", dtype=object)
    for label, (start, end) in split_config["fold_ranges"].items():
        mask = (fold >= int(start)) & (fold <= int(end))
        if (split[mask] != "").any():
            raise ValueError(f"Fold range for {label!r} overlaps another split.")
        split[mask] = label

    if (split == "").any():
        raise ValueError("Some folds were not assigned to a split.")

    return pd.DataFrame(
        {
            "row_index": np.arange(len(df), dtype=int),
            "group_id": group_id.to_numpy(),
            "group_key": group_key.to_numpy(),
            "fold": fold,
            "split": split,
        }
    )


def summarize_split(
    df: pd.DataFrame, assignment: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    target_column = str(config.get("target", TARGET_COLUMN))
    target = df[target_column].to_numpy()
    group_sets: dict[str, set[int]] = {}
    rows: list[dict[str, Any]] = []

    for label in SPLIT_ORDER:
        mask = assignment["split"].eq(label).to_numpy()
        row_indices = assignment.loc[mask, "row_index"].to_numpy()
        positive_rate = float(target[row_indices].mean() * 100)
        group_sets[label] = set(assignment.loc[mask, "group_id"].tolist())
        rows.append(
            {
                "split": label,
                "rows": int(mask.sum()),
                "row_pct": float(mask.mean() * 100),
                "groups": int(assignment.loc[mask, "group_id"].nunique()),
                "positive_rate_pct": positive_rate,
            }
        )

    group_sizes = assignment.groupby("group_id").size()
    mixed_label_groups = (
        assignment.assign(target=target[assignment["row_index"].to_numpy()])
        .groupby("group_id")["target"]
        .nunique()
        .gt(1)
        .sum()
    )

    return {
        "rows": rows,
        "overlaps": {
            "train_validation": len(
                group_sets["train"] & group_sets["validation"]
            ),
            "train_test": len(group_sets["train"] & group_sets["test"]),
            "validation_test": len(
                group_sets["validation"] & group_sets["test"]
            ),
        },
        "max_splits_per_group": int(
            assignment.groupby("group_id")["split"].nunique().max()
        ),
        "groups_total": int(group_sizes.size),
        "groups_multi": int(group_sizes.gt(1).sum()),
        "rows_in_multi_groups": int(group_sizes[group_sizes.gt(1)].sum()),
        "largest_group": int(group_sizes.max()),
        "mixed_label_groups": int(mixed_label_groups),
        "overall_positive_rate_pct": float(target.mean() * 100),
    }


def validate_split(
    summary: dict[str, Any], config: dict[str, Any]
) -> None:
    if summary["max_splits_per_group"] != 1:
        raise AssertionError("A group appears in more than one split.")

    if any(summary["overlaps"].values()):
        raise AssertionError(f"Group overlap detected: {summary['overlaps']}")

    split_config = config["split"]
    n_splits = int(split_config["n_splits"])
    expected_pct = {
        label: (int(end) - int(start) + 1) / n_splits * 100
        for label, (start, end) in split_config["fold_ranges"].items()
    }
    row_tolerance = float(config.get("tolerances", {}).get("row_pct", 1.0))
    positive_tolerance = float(
        config.get("tolerances", {}).get("positive_rate_pct", 1.0)
    )
    overall_positive = summary["overall_positive_rate_pct"]

    for row in summary["rows"]:
        label = row["split"]
        if abs(row["row_pct"] - expected_pct[label]) > row_tolerance:
            raise AssertionError(
                f"{label} row percentage {row['row_pct']:.4f} is outside "
                f"tolerance of {expected_pct[label]:.4f}."
            )
        if abs(row["positive_rate_pct"] - overall_positive) > positive_tolerance:
            raise AssertionError(
                f"{label} positive rate {row['positive_rate_pct']:.4f} is outside "
                f"tolerance of {overall_positive:.4f}."
            )


def save_artifacts(
    df: pd.DataFrame,
    assignment: pd.DataFrame,
    config: dict[str, Any],
) -> str:
    target_column = str(config.get("target", TARGET_COLUMN))
    paths = config["paths"]
    assignment_path = (REPO_ROOT / paths["assignments"]).resolve()
    groups_path = (REPO_ROOT / paths["groups"]).resolve()
    hash_path = (REPO_ROOT / paths["sha256"]).resolve()

    for path in (assignment_path, groups_path, hash_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    target = df[target_column].to_numpy()
    working = assignment.copy()
    working["target"] = target[working["row_index"].to_numpy()]
    groups = (
        working.groupby("group_id", sort=True)
        .agg(n_rows=("target", "size"), n_positive=("target", "sum"))
        .reset_index()
    )
    groups["positive_rate"] = groups["n_positive"] / groups["n_rows"]
    groups["positive_rate"] = groups["positive_rate"].round(6)

    assignment.to_csv(assignment_path, index=False)
    groups.to_csv(groups_path, index=False)

    digest_source = assignment[["row_index", "group_id", "fold", "split"]].to_csv(
        index=False
    )
    digest = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()
    hash_path.write_text(digest + "\n", encoding="utf-8")
    return digest


def write_report(
    summary: dict[str, Any], digest: str, config: dict[str, Any]
) -> Path:
    report_path = (REPO_ROOT / config["report"]).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Split v1 Summary",
        "",
        f"- Seed: `{config['split']['random_state']}`",
        f"- Fold partition: `{config['split']['n_splits']}` folds",
        f"- Drop columns: `{', '.join(config['drop_columns'])}`",
        f"- Total rows: `{sum(row['rows'] for row in summary['rows'])}`",
        f"- Total groups: `{summary['groups_total']}`",
        f"- Multi-row groups: `{summary['groups_multi']}`",
        f"- Rows in multi-row groups: `{summary['rows_in_multi_groups']}`",
        f"- Largest group: `{summary['largest_group']}` rows",
        f"- Mixed-label groups: `{summary['mixed_label_groups']}`",
        f"- Overall positive rate: `{summary['overall_positive_rate_pct']:.2f}%`",
        "",
        "| Split | Rows | Row % | Groups | Positive rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary["rows"]:
        lines.append(
            f"| {row['split']} | {row['rows']} | {row['row_pct']:.2f}% | "
            f"{row['groups']} | {row['positive_rate_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Group overlap",
            "",
            f"- Train / validation: `{summary['overlaps']['train_validation']}`",
            f"- Train / test: `{summary['overlaps']['train_test']}`",
            f"- Validation / test: `{summary['overlaps']['validation_test']}`",
            "",
            f"- Assignment SHA-256: `{digest}`",
            "",
            "Assignments and group tables are generated under "
            "`classification/artifacts/splits/` and kept out of Git.",
        ]
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="classification/configs/splits/split_v1.yaml",
    )
    parser.add_argument("--data", default=None)
    args = parser.parse_args()

    config_path = (REPO_ROOT / args.config).resolve()
    config = load_config(config_path)
    data_path = (
        Path(args.data).resolve()
        if args.data
        else (REPO_ROOT / config["raw_data"]).resolve()
    )

    df = load_dataframe(data_path)
    assignment = build_split(df, config)
    summary = summarize_split(df, assignment, config)
    validate_split(summary, config)
    digest = save_artifacts(df, assignment, config)
    report_path = write_report(summary, digest, config)

    print(json.dumps(summary, indent=2))
    print(f"sha256: {digest}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
