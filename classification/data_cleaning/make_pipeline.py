from __future__ import annotations

import argparse
import sys

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from _common import LABEL_SOURCE_KEYS, detect_target, load_table, normalize_key, save_json, split_columns


def build_preprocessor(numeric_columns, categorical_columns, scale="standard", drop_first=False, high_cardinality_threshold=100):
    numeric_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler() if scale == "standard" else RobustScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first" if drop_first else None)),
        ]
    )
    transformers = []
    if numeric_columns:
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        transformers.append(("categorical", categorical_pipeline, categorical_columns))
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    spec = {
        "fitted": False,
        "numeric": {
            "columns": list(numeric_columns),
            "steps": ["SimpleImputer(strategy=median)", f"{'Standard' if scale == 'standard' else 'Robust'}Scaler()"],
        },
        "categorical": {
            "columns": list(categorical_columns),
            "steps": [
                "SimpleImputer(strategy=constant, fill_value=__MISSING__)",
                "OneHotEncoder(handle_unknown=ignore, drop=" + ("first" if drop_first else "None") + ")",
            ],
        },
        "remainder": "drop",
        "high_cardinality_recommendation": "frequency encoding or out-of-fold smoothed target encoding",
    }
    return preprocessor, spec


def build_pipeline(preprocessor, estimator=None):
    model = estimator or LogisticRegression(max_iter=1000, random_state=42)
    return Pipeline([("prep", preprocessor), ("model", model)])


def run(input_path, output=None, target=None, scale="standard", drop_first=False, high_cardinality_threshold=100):
    frame = load_table(input_path)
    detected = detect_target(frame, target)
    exclude = [detected] if detected else []
    exclude.extend(column for column in frame.columns if normalize_key(column) in LABEL_SOURCE_KEYS)
    numeric, categorical = split_columns(frame, exclude)
    high_cardinality = [column for column in categorical if frame[column].nunique(dropna=True) > high_cardinality_threshold]
    selected_categorical = [column for column in categorical if column not in high_cardinality]
    preprocessor, spec = build_preprocessor(numeric, selected_categorical, scale, drop_first, high_cardinality_threshold)
    pipeline = build_pipeline(preprocessor)
    spec["source_rows"] = int(len(frame))
    spec["source_columns"] = int(frame.shape[1])
    spec["target"] = detected
    spec["high_cardinality_excluded"] = high_cardinality
    spec["estimator"] = type(pipeline.named_steps["model"]).__name__
    if output:
        save_json(spec, output)
    print(f"make_pipeline: numeric={len(numeric)} categorical_encoded={len(selected_categorical)}")
    print(f"  estimator={spec['estimator']} fitted={spec['fitted']}")
    if high_cardinality:
        print(f"  high_cardinality_excluded={high_cardinality}")
    if output:
        print(f"  spec -> {output}")
    return pipeline, spec


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="make_pipeline.py",
        description="Define a ColumnTransformer/Pipeline; it is never fitted here, only on training folds.",
    )
    parser.add_argument("--input", required=True, help="Input CSV / JSON / parquet file used for schema inference")
    parser.add_argument("--output", help="Write the JSON pipeline specification to this path")
    parser.add_argument("--target", help="Target column name; auto-detected when omitted")
    parser.add_argument("--scale", choices=("standard", "robust"), default="standard", help="Numeric scaler")
    parser.add_argument("--drop-first", action="store_true", help="Use drop=first for linear models")
    parser.add_argument(
        "--high-cardinality-threshold",
        type=int,
        default=100,
        help="Categorical columns above this cardinality are excluded from one-hot",
    )
    args = parser.parse_args(argv)
    run(args.input, args.output, args.target, args.scale, args.drop_first, args.high_cardinality_threshold)
    return 0


if __name__ == "__main__":
    sys.exit(main())
