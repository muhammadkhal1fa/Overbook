from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.data.split import REPO_ROOT
from src.preprocessing.build import prepare_xy

RARE_LEVEL_THRESHOLD = 20
AUDIT_REPORT = (
    REPO_ROOT / "classification" / "reports" / "preprocessing_audit.md"
)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _resolve(path: str) -> Path:
    return (REPO_ROOT / path).resolve()


def _padded_count(series: pd.Series) -> int:
    values = series.astype("string")
    return int((values != values.str.strip()).fillna(False).sum())


def _null_token_count(series: pd.Series) -> int:
    values = series.astype("string").str.strip()
    return int(values.eq("NULL").fillna(False).sum())


def _nan_count(series: pd.Series) -> int:
    return int(series.isna().sum())


def raw_categorical_profile(
    development: pd.DataFrame,
    test: pd.DataFrame,
    categorical: list[str],
) -> list[dict[str, Any]]:
    profile: list[dict[str, Any]] = []
    combined = pd.concat([development, test], ignore_index=True)
    for column in categorical:
        profile.append(
            {
                "column": column,
                "padding_dev": _padded_count(development[column]),
                "padding_test": _padded_count(test[column]),
                "null_token_dev": _null_token_count(development[column]),
                "null_token_test": _null_token_count(test[column]),
                "nan_dev": _nan_count(development[column]),
                "nan_test": _nan_count(test[column]),
                "levels_combined": int(
                    combined[column]
                    .astype("string")
                    .str.strip()
                    .nunique(dropna=True)
                ),
            }
        )
    return profile


def prepared_categorical_profile(
    X_development: pd.DataFrame,
    X_test: pd.DataFrame,
    categorical: list[str],
) -> list[dict[str, Any]]:
    profile: list[dict[str, Any]] = []
    for column in categorical:
        dev = X_development[column].astype("string")
        test = X_test[column].astype("string")
        values = dev.value_counts()
        rare = values[values < RARE_LEVEL_THRESHOLD]
        profile.append(
            {
                "column": column,
                "levels_dev": int(dev.nunique(dropna=True)),
                "levels_test": int(test.nunique(dropna=True)),
                "rare_levels": int(rare.size),
                "rows_in_rare_levels": int(rare.sum()),
                "residual_padding": _padded_count(X_development[column])
                + _padded_count(X_test[column]),
                "residual_null_token": _null_token_count(
                    X_development[column]
                )
                + _null_token_count(X_test[column]),
                "prepared_nan": _nan_count(X_development[column])
                + _nan_count(X_test[column]),
                "test_only_levels": sorted(
                    set(test.dropna()) - set(dev.dropna())
                ),
            }
        )
    return profile


def numeric_profile(
    X_development: pd.DataFrame,
    numeric: list[str],
) -> list[dict[str, Any]]:
    profile: list[dict[str, Any]] = []
    for column in numeric:
        values = pd.to_numeric(X_development[column], errors="coerce")
        profile.append(
            {
                "column": column,
                "min": None if values.isna().all() else float(values.min()),
                "max": None if values.isna().all() else float(values.max()),
                "zeros": int(values.eq(0).sum()),
                "negatives": int(values.lt(0).sum()),
                "nan": int(values.isna().sum()),
            }
        )
    return profile


def group_profile(development: pd.DataFrame) -> dict[str, Any]:
    labels = development.assign(
        _target=development["IsCanceled"].astype(int)
    ).groupby("group_id")["_target"]
    mixed = labels.nunique().gt(1)
    group_sizes = labels.size()
    return {
        "rows": int(len(development)),
        "groups": int(labels.ngroups),
        "multi_row_groups": int(group_sizes.gt(1).sum()),
        "rows_in_multi_row_groups": int(group_sizes[group_sizes.gt(1)].sum()),
        "largest_group": int(group_sizes.max()),
        "mixed_label_groups": int(mixed.sum()),
        "rows_in_mixed_label_groups": int(group_sizes[mixed].sum()),
    }


def constant_features(
    X_development: pd.DataFrame,
    features: list[str],
) -> list[str]:
    return [
        column
        for column in features
        if X_development[column].astype("string").nunique(dropna=False) <= 1
    ]


def collect_violations(
    prepared_profile: list[dict[str, Any]],
    config: dict[str, Any],
    features: list[str],
) -> list[str]:
    violations: list[str] = []

    for row in prepared_profile:
        if row["residual_padding"]:
            violations.append(
                f"{row['column']}: {row['residual_padding']} padded values "
                "reached the model matrix"
            )
        if row["residual_null_token"]:
            violations.append(
                f"{row['column']}: {row['residual_null_token']} literal "
                "'NULL' values reached the model matrix"
            )
        if row["prepared_nan"]:
            violations.append(
                f"{row['column']}: {row['prepared_nan']} missing categorical "
                "values reached the model matrix"
            )

    forbidden = set(features) & (
        set(config["data"]["metadata_columns"])
        | set(config["data"]["drop_columns"])
        | {str(config["data"]["target"])}
    )
    if forbidden:
        violations.append(
            f"Features overlap metadata/leakage/target: {sorted(forbidden)}"
        )

    return violations


def write_report(
    path: Path,
    raw_profile: list[dict[str, Any]],
    prepared_profile: list[dict[str, Any]],
    numeric: list[dict[str, Any]],
    groups: dict[str, Any],
    constants: list[str],
    violations: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Preprocessing audit",
        "",
        "Generated by `python -m src.data.audit`.",
        "",
        "## Raw categorical state (as stored in the processed CSVs)",
        "",
        "| Column | Padded dev | Padded test | `NULL` dev | `NULL` test | NaN dev | NaN test | Levels |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in raw_profile:
        lines.append(
            f"| {row['column']} | {row['padding_dev']} | {row['padding_test']} "
            f"| {row['null_token_dev']} | {row['null_token_test']} "
            f"| {row['nan_dev']} | {row['nan_test']} | {row['levels_combined']} |"
        )

    lines.extend(
        [
            "",
            "## Prepared categorical state (after `prepare_xy`)",
            "",
            "| Column | Levels dev | Levels test | Rare (<20) | Rows in rare | Residual padding | Residual `NULL` | Missing |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in prepared_profile:
        lines.append(
            f"| {row['column']} | {row['levels_dev']} | {row['levels_test']} "
            f"| {row['rare_levels']} | {row['rows_in_rare_levels']} "
            f"| {row['residual_padding']} | {row['residual_null_token']} "
            f"| {row['prepared_nan']} |"
        )

    test_only = {
        row["column"]: row["test_only_levels"]
        for row in prepared_profile
        if row["test_only_levels"]
    }
    lines.extend(["", "### Test-only levels (mapped to `Unknown` at prediction)", ""])
    if test_only:
        for column, levels in test_only.items():
            lines.append(f"- `{column}`: {levels}")
    else:
        lines.append("- None")

    lines.extend(
        [
            "",
            "## Numeric ranges (development)",
            "",
            "| Column | Min | Max | Zeros | Negatives | NaN |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in numeric:
        lines.append(
            f"| {row['column']} | {row['min']} | {row['max']} "
            f"| {row['zeros']} | {row['negatives']} | {row['nan']} |"
        )

    lines.extend(
        [
            "",
            "## Group structure (development)",
            "",
            f"- Rows: `{groups['rows']}`",
            f"- Groups: `{groups['groups']}`",
            f"- Multi-row groups: `{groups['multi_row_groups']}`",
            f"- Rows in multi-row groups: `{groups['rows_in_multi_row_groups']}`",
            f"- Largest group: `{groups['largest_group']}` rows",
            f"- Mixed-label groups: `{groups['mixed_label_groups']}` "
            f"({groups['rows_in_mixed_label_groups']} rows)",
            "",
            "## Constant features",
            "",
        ]
    )
    if constants:
        lines.extend(f"- `{column}`" for column in constants)
    else:
        lines.append("- None")

    lines.extend(["", "## Violations", ""])
    if violations:
        lines.extend(f"- {violation}" for violation in violations)
    else:
        lines.append("- None. Model matrices contain no padding, `NULL` tokens, or missing categoricals.")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path, report_path: Path, check: bool) -> dict[str, Any]:
    config = load_yaml(config_path)
    development = pd.read_csv(_resolve(config["data"]["development_path"]))
    test = pd.read_csv(_resolve(config["data"]["test_path"]))

    categorical = list(config["features"]["categorical"])
    numeric = list(config["features"]["numeric"])
    features = numeric + categorical

    X_development, _ = prepare_xy(development, config)
    X_test, _ = prepare_xy(test, config)

    raw_profile = raw_categorical_profile(development, test, categorical)
    prepared_profile = prepared_categorical_profile(
        X_development, X_test, categorical
    )
    numeric_rows = numeric_profile(X_development, numeric)
    groups = group_profile(development)
    constants = constant_features(X_development, features)
    violations = collect_violations(prepared_profile, config, features)

    write_report(
        report_path,
        raw_profile,
        prepared_profile,
        numeric_rows,
        groups,
        constants,
        violations,
    )

    summary = {
        "raw_padding_rows": sum(
            row["padding_dev"] + row["padding_test"] for row in raw_profile
        ),
        "raw_null_tokens": sum(
            row["null_token_dev"] + row["null_token_test"]
            for row in raw_profile
        ),
        "residual_padding": sum(
            row["residual_padding"] for row in prepared_profile
        ),
        "residual_null_tokens": sum(
            row["residual_null_token"] for row in prepared_profile
        ),
        "test_only_levels": {
            row["column"]: row["test_only_levels"]
            for row in prepared_profile
            if row["test_only_levels"]
        },
        "mixed_label_groups": groups["mixed_label_groups"],
        "constant_features": constants,
        "violations": violations,
        "report": str(report_path),
    }
    if check and violations:
        raise SystemExit(1)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit preprocessing invariants for a classification config."
    )
    parser.add_argument(
        "--config",
        default="classification/configs/classification/lightgbm_baseline.yaml",
    )
    parser.add_argument(
        "--output",
        default="classification/reports/preprocessing_audit.md",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if any preprocessing violation is found.",
    )
    args = parser.parse_args()

    summary = run(
        _resolve(args.config),
        _resolve(args.output),
        check=args.check,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
