from __future__ import annotations

import argparse
import sys

import pandas as pd

from _common import load_table, save_csv, save_json

SENTINELS = ("?", "N/A", "NA", "unknown", "Unknown", "UNKNOWN", "None", "none", "")

DATE_HINTS = ("date", "_at", "timestamp")

NUMERIC_DERIVED = ("guest_age", "lead_time_days", "length_of_stay", "total_stay_cost")


def strip_object_values(frame):
    result = frame.copy()
    for column in result.columns:
        if result[column].dtype == object:
            result[column] = result[column].map(lambda value: value.strip() if isinstance(value, str) else value)
    return result


def replace_sentinels(frame, sentinels=SENTINELS):
    result = frame.copy()
    for column in result.columns:
        if result[column].dtype == object:
            result[column] = result[column].replace(list(sentinels), pd.NA)
    return result


def coerce_numeric_like(frame, minimum_parse_rate=0.9):
    result = frame.copy()
    converted = []
    for column in result.columns:
        series = result[column]
        if series.dtype == object:
            values = series.dropna().astype(str)
            if len(values) == 0:
                continue
            numeric = pd.Series(pd.to_numeric(values, errors="coerce"))
            if numeric.notna().mean() >= minimum_parse_rate:
                result[column] = pd.to_numeric(series, errors="coerce")
                converted.append(str(column))
    return result, converted


def parse_date_columns(frame):
    result = frame.copy()
    parsed = []
    for column in result.columns:
        lowered = str(column).lower()
        if any(hint in lowered for hint in DATE_HINTS) and not lowered.endswith("_id"):
            converted = pd.to_datetime(result[column], errors="coerce")
            if converted.notna().any():
                result[column] = converted
                parsed.append(str(column))
    return result, parsed


def derive_age(frame, dob_col="date_of_birth", reference_col="booking_date"):
    if dob_col not in frame.columns:
        return frame, False
    reference = frame[reference_col] if reference_col in frame.columns else pd.Timestamp.now()
    delta = pd.to_datetime(reference, errors="coerce") - pd.to_datetime(frame[dob_col], errors="coerce")
    result = frame.copy()
    result["guest_age"] = (delta.dt.days / 365.25).round(1)
    return result, True


def derive_lead_time(frame, booking_col="booking_date", checkin_col="check_in_date"):
    if booking_col not in frame.columns or checkin_col not in frame.columns:
        return frame, False
    result = frame.copy()
    delta = pd.to_datetime(result[checkin_col], errors="coerce") - pd.to_datetime(result[booking_col], errors="coerce")
    result["lead_time_days"] = delta.dt.days
    return result, True


def derive_length_of_stay(frame, checkin_col="check_in_date", checkout_col="check_out_date"):
    if checkin_col not in frame.columns or checkout_col not in frame.columns:
        return frame, False
    result = frame.copy()
    delta = pd.to_datetime(result[checkout_col], errors="coerce") - pd.to_datetime(result[checkin_col], errors="coerce")
    result["length_of_stay"] = delta.dt.days
    return result, True


def derive_total_stay_cost(frame, price_col="price_per_night", stay_col="length_of_stay"):
    if price_col not in frame.columns or stay_col not in frame.columns:
        return frame, False
    result = frame.copy()
    price = pd.Series(pd.to_numeric(result[price_col], errors="coerce"))
    stay = pd.Series(pd.to_numeric(result[stay_col], errors="coerce"))
    result["total_stay_cost"] = price * stay
    return result, True


def build_label(frame, deleted_col="is_deleted", cancellation_col="cancellation_date"):
    result = frame.copy()
    if "is_cancelled" in result.columns:
        return result, "already_present"
    signals = []
    if deleted_col in result.columns:
        values = result[deleted_col]
        if values.dtype == object:
            values = values.astype(str).str.lower().isin(("true", "1", "yes"))
        signals.append(values.fillna(False).astype(bool))
    if cancellation_col in result.columns:
        signals.append(pd.to_datetime(result[cancellation_col], errors="coerce").notna())
    if not signals:
        return result, "not_available"
    label = signals[0]
    for signal in signals[1:]:
        label = label | signal
    result["is_cancelled"] = label.astype(int)
    for column in (deleted_col, cancellation_col, "cancellation_signals"):
        if column in result.columns:
            result = result.drop(columns=[column])
    return result, "derived"


def drop_duplicates(frame):
    result = frame.copy()
    before = len(result)
    result = result.drop_duplicates().reset_index(drop=True)
    return result, before - len(result)


def apply_cleaning(frame):
    report = {"steps": [], "derived": [], "status": "ok"}
    result = strip_object_values(frame)
    report["steps"].append("strip_object_values")
    result = replace_sentinels(result)
    report["steps"].append("replace_sentinels")
    result, converted = coerce_numeric_like(result)
    report["steps"].append("coerce_numeric_like")
    report["coerced_numeric"] = converted
    result, parsed = parse_date_columns(result)
    report["steps"].append("parse_date_columns")
    report["parsed_dates"] = parsed
    for name, function in (
        ("guest_age", derive_age),
        ("lead_time_days", derive_lead_time),
        ("length_of_stay", derive_length_of_stay),
        ("total_stay_cost", derive_total_stay_cost),
    ):
        result, applied = function(result)
        if applied:
            report["derived"].append(name)
    result, label_status = build_label(result)
    report["label_status"] = label_status
    report["steps"].append("build_label")
    result, removed = drop_duplicates(result)
    report["duplicate_rows_removed"] = removed
    report["steps"].append("drop_duplicates")
    report["rows_out"] = int(len(result))
    report["columns_out"] = int(result.shape[1])
    return result, report


def run(input_path, output=None, report_output=None):
    frame = load_table(input_path)
    cleaned, report = apply_cleaning(frame)
    if output:
        save_csv(cleaned, output)
    if report_output:
        save_json(report, report_output)
    print(f"clean_data: {report['rows_out']} rows x {report['columns_out']} columns")
    print(f"  derived={report['derived']} label={report['label_status']}")
    print(f"  duplicates_removed={report['duplicate_rows_removed']}")
    if report["label_status"] == "not_available":
        print("  diagnostic: no cancellation label source columns found; split cannot be stratified")
    if output:
        print(f"  cleaned -> {output}")
    return cleaned, report


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="clean_data.py",
        description="Apply stateless cleaning transforms; no imputer, encoder or scaler is fitted here.",
    )
    parser.add_argument("--input", required=True, help="Input CSV / JSON / parquet file")
    parser.add_argument("--output", help="Write the cleaned table to this CSV")
    parser.add_argument("--report", dest="report_output", help="Write the transform report to this JSON")
    args = parser.parse_args(argv)
    run(args.input, args.output, args.report_output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
