from __future__ import annotations

import argparse
import re
import sys

from _common import (
    DIRECT_OUTCOME_KEYS,
    IDENTIFIER_KEYS,
    LABEL_SOURCE_KEYS,
    PII_KEYS,
    POST_BOOKING_KEYS,
    POST_BOOKING_PATTERNS,
    detect_target,
    load_table,
    normalize_key,
    save_csv,
    save_json,
)

REASONS = {
    "target": "Label: keep as y only, never as a model feature.",
    "label_source": "Label source only: used to derive is_cancelled, never as a feature.",
    "identifier": "Row or person identifier; no signal and leaks ordering.",
    "direct_outcome": "Direct outcome recorded after the decision; label leakage.",
    "pii": "Guest PII or free-text identifier; excluded under no-client-data rule.",
    "post_booking": "Generated or mutated after the Book Now prediction point; temporal leakage.",
    "keep": "Known at the Book Now prediction point; eligible feature.",
}


def classify_column(column, target):
    key = normalize_key(column)
    if column == target:
        return "target", REASONS["target"]
    if key in LABEL_SOURCE_KEYS:
        return "label_source", REASONS["label_source"]
    if key in IDENTIFIER_KEYS:
        return "identifier", REASONS["identifier"]
    if key in DIRECT_OUTCOME_KEYS:
        return "direct_outcome", REASONS["direct_outcome"]
    if key in PII_KEYS:
        return "pii", REASONS["pii"]
    if key in POST_BOOKING_KEYS or any(re.search(pattern, key) for pattern in POST_BOOKING_PATTERNS):
        return "post_booking", REASONS["post_booking"]
    return "keep", REASONS["keep"]


def run(input_path, output=None, clean_output=None, target=None, prediction_point=None):
    frame = load_table(input_path)
    detected = detect_target(frame, target)
    point = prediction_point or "the instant the guest clicks Book Now"
    decisions = []
    kept = []
    dropped = []
    for column in frame.columns:
        category, reason = classify_column(column, detected)
        entry = {"column": str(column), "category": category, "reason": reason}
        decisions.append(entry)
        if category in ("keep", "target", "label_source"):
            kept.append(str(column))
        else:
            dropped.append(entry)
    report = {
        "prediction_point": point,
        "target": detected,
        "rows": int(len(frame)),
        "kept_columns": kept,
        "label_source_columns": [entry["column"] for entry in decisions if entry["category"] == "label_source"],
        "feature_columns": [
            entry["column"] for entry in decisions if entry["category"] == "keep"
        ],
        "dropped": dropped,
        "decisions": decisions,
    }
    if output:
        save_json(report, output)
    if clean_output:
        save_csv(frame[kept], clean_output)
    print(f"leakage_audit: prediction point = {point}")
    print(f"  target={detected or 'NOT FOUND'} dropped={len(dropped)} kept={len(kept)}")
    for entry in dropped:
        print(f"  DROP {entry['column']} [{entry['category']}] {entry['reason']}")
    if output:
        print(f"  report -> {output}")
    if clean_output:
        print(f"  filtered -> {clean_output}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="leakage_audit.py",
        description="Apply the Step 2 leakage firewall and emit a drop list with reasons.",
    )
    parser.add_argument("--input", required=True, help="Input CSV / JSON / parquet file")
    parser.add_argument("--output", help="Write the JSON drop list to this path")
    parser.add_argument("--clean-output", help="Write the filtered table (kept columns) to this CSV")
    parser.add_argument("--target", help="Target column name; auto-detected when omitted")
    parser.add_argument("--prediction-point", help="Description of the exact prediction moment")
    args = parser.parse_args(argv)
    run(args.input, args.output, args.clean_output, args.target, args.prediction_point)
    return 0


if __name__ == "__main__":
    sys.exit(main())
