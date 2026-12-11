from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data.split import (
    REPO_ROOT,
    TARGET_COLUMN,
    build_split,
    load_config,
    load_dataframe,
)

METADATA_COLUMNS = ["row_index", "group_id", "split", "cv_fold"]


def build_development_cv(
    df: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    assignment = build_split(df, config)
    cv_config = config["cv"]
    development_label = str(cv_config["development_label"])
    test_label = str(cv_config["test_label"])
    target_column = str(config.get("target", TARGET_COLUMN))

    development_mask = assignment["split"].eq(development_label).to_numpy()
    test_mask = assignment["split"].eq(test_label).to_numpy()
    if not development_mask.any() or not test_mask.any():
        raise ValueError("Both development and test splits must be non-empty.")

    development_rows = assignment.loc[
        development_mask, ["row_index", "group_id"]
    ].reset_index(drop=True)
    target = df[target_column].to_numpy()
    development_target = target[development_rows["row_index"].to_numpy()]

    splitter = StratifiedGroupKFold(
        n_splits=int(cv_config["n_splits"]),
        shuffle=bool(cv_config.get("shuffle", True)),
        random_state=int(cv_config["random_state"]),
    )

    cv_fold = np.full(len(df), -1, dtype=int)
    development_indices = development_rows["row_index"].to_numpy()
    for fold_id, (_, validation_index) in enumerate(
        splitter.split(
            np.zeros(len(development_rows)),
            development_target,
            development_rows["group_id"].to_numpy(),
        )
    ):
        cv_fold[development_indices[validation_index]] = fold_id

    if (cv_fold[development_mask] < 0).any():
        raise RuntimeError("Some development rows were not assigned to a CV fold.")
    if (cv_fold[test_mask] != -1).any():
        raise RuntimeError("Test rows were assigned to CV folds.")

    result = assignment.copy()
    result["cv_fold"] = cv_fold
    return result


def summarize_protocol(
    df: pd.DataFrame, assignment: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    target_column = str(config.get("target", TARGET_COLUMN))
    target = df[target_column].to_numpy()
    development_label = str(config["cv"]["development_label"])
    test_label = str(config["cv"]["test_label"])
    development_mask = assignment["split"].eq(development_label).to_numpy()
    test_mask = assignment["split"].eq(test_label).to_numpy()

    outer_rows: list[dict[str, Any]] = []
    outer_group_sets: dict[str, set[int]] = {}
    for label in (development_label, test_label):
        mask = assignment["split"].eq(label).to_numpy()
        outer_group_sets[label] = set(
            assignment.loc[mask, "group_id"].tolist()
        )
        outer_rows.append(
            {
                "split": label,
                "rows": int(mask.sum()),
                "row_pct": float(mask.mean() * 100),
                "groups": int(assignment.loc[mask, "group_id"].nunique()),
                "positive_rate_pct": float(
                    target[assignment.loc[mask, "row_index"].to_numpy()].mean()
                    * 100
                ),
            }
        )

    development_rows = int(development_mask.sum())
    cv_folds: list[dict[str, Any]] = []
    for fold_id in range(int(config["cv"]["n_splits"])):
        mask = assignment["cv_fold"].eq(fold_id).to_numpy()
        rows = int(mask.sum())
        cv_folds.append(
            {
                "fold": fold_id,
                "rows": rows,
                "row_pct_of_development": float(
                    rows / development_rows * 100
                ),
                "groups": int(assignment.loc[mask, "group_id"].nunique()),
                "positive_rate_pct": float(
                    target[assignment.loc[mask, "row_index"].to_numpy()].mean()
                    * 100
                ),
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
        "outer_rows": outer_rows,
        "cv_folds": cv_folds,
        "overlaps": {
            "development_test": len(
                outer_group_sets[development_label]
                & outer_group_sets[test_label]
            )
        },
        "max_outer_splits_per_group": int(
            assignment.groupby("group_id")["split"].nunique().max()
        ),
        "max_cv_folds_per_group": int(
            assignment.loc[development_mask]
            .groupby("group_id")["cv_fold"]
            .nunique()
            .max()
        ),
        "development_cv_fold_values": sorted(
            assignment.loc[development_mask, "cv_fold"].unique().tolist()
        ),
        "test_cv_fold_values": sorted(
            assignment.loc[test_mask, "cv_fold"].unique().tolist()
        ),
        "row_index_unique": bool(assignment["row_index"].is_unique),
        "row_index_covers_all": bool(
            set(assignment["row_index"].tolist()) == set(range(len(df)))
        ),
        "groups_total": int(group_sizes.size),
        "groups_multi": int(group_sizes.gt(1).sum()),
        "rows_in_multi_groups": int(group_sizes[group_sizes.gt(1)].sum()),
        "largest_group": int(group_sizes.max()),
        "mixed_label_groups": int(mixed_label_groups),
        "overall_positive_rate_pct": float(target.mean() * 100),
    }


def validate_protocol(
    summary: dict[str, Any], config: dict[str, Any]
) -> None:
    if not summary["row_index_unique"] or not summary["row_index_covers_all"]:
        raise AssertionError("Row indices do not cover the dataset exactly once.")

    if summary["max_outer_splits_per_group"] != 1:
        raise AssertionError("A group appears in more than one outer split.")

    if any(summary["overlaps"].values()):
        raise AssertionError(f"Group overlap detected: {summary['overlaps']}")

    n_splits = int(config["split"]["n_splits"])
    expected_outer_pct = {
        label: (int(end) - int(start) + 1) / n_splits * 100
        for label, (start, end) in config["split"]["fold_ranges"].items()
    }
    row_tolerance = float(config["tolerances"]["row_pct"])
    positive_tolerance = float(
        config["tolerances"]["positive_rate_pct"]
    )
    overall_positive = summary["overall_positive_rate_pct"]

    for row in summary["outer_rows"]:
        label = row["split"]
        if abs(row["row_pct"] - expected_outer_pct[label]) > row_tolerance:
            raise AssertionError(
                f"{label} row percentage {row['row_pct']:.4f} is outside "
                f"tolerance of {expected_outer_pct[label]:.4f}."
            )
        if abs(row["positive_rate_pct"] - overall_positive) > positive_tolerance:
            raise AssertionError(
                f"{label} positive rate {row['positive_rate_pct']:.4f} is outside "
                f"tolerance of {overall_positive:.4f}."
            )

    expected_cv_row_pct = 100.0 / int(config["cv"]["n_splits"])
    cv_row_tolerance = float(config["tolerances"]["cv_fold_row_pct"])
    for fold in summary["cv_folds"]:
        if abs(fold["row_pct_of_development"] - expected_cv_row_pct) > cv_row_tolerance:
            raise AssertionError(
                f"CV fold {fold['fold']} row percentage "
                f"{fold['row_pct_of_development']:.4f} is outside tolerance "
                f"of {expected_cv_row_pct:.4f}."
            )
        if abs(fold["positive_rate_pct"] - overall_positive) > positive_tolerance:
            raise AssertionError(
                f"CV fold {fold['fold']} positive rate "
                f"{fold['positive_rate_pct']:.4f} is outside tolerance of "
                f"{overall_positive:.4f}."
            )

    expected_folds = list(range(int(config["cv"]["n_splits"])))
    if summary["development_cv_fold_values"] != expected_folds:
        raise AssertionError(
            "Development rows do not contain every CV fold exactly."
        )
    if summary["test_cv_fold_values"] != [-1]:
        raise AssertionError("Test rows must all have cv_fold = -1.")
    if summary["max_cv_folds_per_group"] != 1:
        raise AssertionError("A group appears in more than one CV fold.")

    development_rows = next(
        row["rows"]
        for row in summary["outer_rows"]
        if row["split"] == config["cv"]["development_label"]
    )
    if sum(fold["rows"] for fold in summary["cv_folds"]) != development_rows:
        raise AssertionError("CV folds do not cover every development row once.")


def build_output_frames(
    df: pd.DataFrame, assignment: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    drop_columns = list(config["drop_columns"])
    feature_columns = [column for column in df.columns if column not in drop_columns]
    data = df.iloc[assignment["row_index"].to_numpy()][feature_columns].reset_index(
        drop=True
    )
    output = pd.concat(
        [assignment[METADATA_COLUMNS].reset_index(drop=True), data],
        axis=1,
    )
    development_label = str(config["cv"]["development_label"])
    test_label = str(config["cv"]["test_label"])
    development = output.loc[output["split"].eq(development_label)].copy()
    test = output.loc[output["split"].eq(test_label)].copy()
    development = development.sort_values("row_index").reset_index(drop=True)
    test = test.sort_values("row_index").reset_index(drop=True)
    return development, test


def save_outputs(
    development: pd.DataFrame,
    test: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[str, Path, Path]:
    development_path = (REPO_ROOT / config["paths"]["development"]).resolve()
    test_path = (REPO_ROOT / config["paths"]["test"]).resolve()
    hash_path = (REPO_ROOT / config["paths"]["sha256"]).resolve()

    for path in (development_path, test_path, hash_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    development.to_csv(development_path, index=False)
    test.to_csv(test_path, index=False)

    mapping = pd.concat(
        [development[METADATA_COLUMNS], test[METADATA_COLUMNS]],
        ignore_index=True,
    ).sort_values("row_index")
    digest_source = mapping.to_csv(index=False)
    digest = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()
    hash_path.write_text(digest + "\n", encoding="utf-8")
    return digest, development_path, test_path


def write_report(
    summary: dict[str, Any],
    digest: str,
    config: dict[str, Any],
    development_path: Path,
    test_path: Path,
) -> Path:
    report_path = (REPO_ROOT / config["report"]).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Split v2 Summary",
        "",
        "- Protocol: 85% development, 15% test, 10-fold group-aware CV",
        f"- Outer seed: `{config['split']['random_state']}`",
        f"- Outer partition: `{config['split']['n_splits']}` folds",
        f"- Test folds: `{config['split']['fold_ranges']['test']}`",
        f"- CV seed: `{config['cv']['random_state']}`",
        f"- CV folds: `{config['cv']['n_splits']}`",
        f"- Drop columns: `{', '.join(config['drop_columns'])}`",
        f"- Total rows: `{sum(row['rows'] for row in summary['outer_rows'])}`",
        f"- Total groups: `{summary['groups_total']}`",
        f"- Multi-row groups: `{summary['groups_multi']}`",
        f"- Rows in multi-row groups: `{summary['rows_in_multi_groups']}`",
        f"- Largest group: `{summary['largest_group']}` rows",
        f"- Mixed-label groups: `{summary['mixed_label_groups']}`",
        f"- Overall positive rate: `{summary['overall_positive_rate_pct']:.2f}%`",
        "",
        "## Outer split",
        "",
        "| Split | Rows | Row % | Groups | Positive rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary["outer_rows"]:
        lines.append(
            f"| {row['split']} | {row['rows']} | {row['row_pct']:.2f}% | "
            f"{row['groups']} | {row['positive_rate_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Development CV folds",
            "",
            "| Fold | Rows | % of development | Groups | Positive rate |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for fold in summary["cv_folds"]:
        lines.append(
            f"| {fold['fold']} | {fold['rows']} | "
            f"{fold['row_pct_of_development']:.2f}% | {fold['groups']} | "
            f"{fold['positive_rate_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Validation",
            "",
            f"- Development / test group overlap: "
            f"`{summary['overlaps']['development_test']}`",
            f"- Max outer splits per group: "
            f"`{summary['max_outer_splits_per_group']}`",
            f"- Max CV folds per group: `{summary['max_cv_folds_per_group']}`",
            f"- Development CV fold values: "
            f"`{summary['development_cv_fold_values']}`",
            f"- Test CV fold values: `{summary['test_cv_fold_values']}`",
            "",
            "## Files",
            "",
            f"- Development: `{development_path}`",
            f"- Test: `{test_path}`",
            f"- Assignment SHA-256: `{digest}`",
            "",
            "The development CSV contains `cv_fold` values 0-9. The test CSV "
            "uses `cv_fold = -1`. The test set is evaluated once after model "
            "selection, and thresholds are selected from out-of-fold "
            "predictions on the development set.",
        ]
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="classification/configs/splits/split_v2.yaml",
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
    assignment = build_development_cv(df, config)
    summary = summarize_protocol(df, assignment, config)
    validate_protocol(summary, config)
    development, test = build_output_frames(df, assignment, config)
    digest, development_path, test_path = save_outputs(
        development, test, config
    )
    report_path = write_report(
        summary, digest, config, development_path, test_path
    )

    print(json.dumps(summary, indent=2))
    print(f"development: {development_path} ({len(development)} rows)")
    print(f"test: {test_path} ({len(test)} rows)")
    print(f"sha256: {digest}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
