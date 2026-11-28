from __future__ import annotations

import argparse
import sys

from _common import describe_frame, detect_target, load_table, save_json


def run(input_path, output=None, target=None):
    frame = load_table(input_path)
    detected = detect_target(frame, target)
    profile = describe_frame(frame, detected)
    if output:
        save_json(profile, output)
    print(f"inspect_data: {profile['rows']} rows x {profile['columns']} columns")
    print(f"  numeric={len(profile['numeric_columns'])} categorical={len(profile['categorical_columns'])}")
    print(f"  target={detected or 'NOT FOUND'} duplicate_rows={profile['duplicate_rows']}")
    if detected:
        print(f"  distribution={profile['target_distribution']['counts']}")
    empty = [item["column"] for item in profile["column_details"] if item["nulls"] > 0]
    print(f"  columns_with_nulls={empty}")
    if output:
        print(f"  profile -> {output}")
    return profile


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="inspect_data.py",
        description="Profile a table: schema, dtypes, null counts, cardinality and target distribution.",
    )
    parser.add_argument("--input", required=True, help="Input CSV / JSON / parquet file")
    parser.add_argument("--output", help="Write the JSON profile to this path")
    parser.add_argument("--target", help="Target column name; auto-detected when omitted")
    args = parser.parse_args(argv)
    run(args.input, args.output, args.target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
