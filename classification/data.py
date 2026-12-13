"""Data pipeline: clean H2, audit leakage, split, and build model features.

One module for every data concern:
* stateless cleaning, inspection, leakage audit, locked split and pipeline spec;
* the classification feature contract (34 features, leakage firewall);
* the sklearn preprocessors used by the experiment harness and the served model.

Classification only. The regression target ADR is never used here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TARGET = "IsCanceled"

SOURCE_COLUMNS = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateMonth",
    "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth", "StaysInWeekendNights",
    "StaysInWeekNights", "Adults", "Children", "Babies", "Meal", "Country",
    "MarketSegment", "DistributionChannel", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled", "ReservedRoomType",
    "AssignedRoomType", "BookingChanges", "DepositType", "Agent", "Company",
    "DaysInWaitingList", "CustomerType", "ADR", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests", "ReservationStatus", "ReservationStatusDate",
]

NUMERIC_SOURCE = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "BookingChanges", "Agent", "Company",
    "DaysInWaitingList", "ADR", "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]

MONTHS = {
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11, "December": 12,
}

NA_MARKERS = {"NULL", "N/A", "NA", "NAN", "NONE", "?", "-", ""}

BANNED = {
    "ReservationStatus",
    "ReservationStatusDate",
    "BookingChanges",
    "DaysInWaitingList",
    "AssignedRoomType",
    "ArrivalDateWeekNumber",
    "Company",
    "IsCanceled",
    "SourceRowNumber",
}

FEATURES = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
    "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled", "ReservedRoomType",
    "DepositType", "Agent", "CustomerType", "ADR", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests", "ArrivalMonthNum", "TotalNights", "TotalGuests",
    "PreviousBookingsTotal", "ArrivalDayOfWeek", "ArrivalWeekISO",
    "IsWeekendArrival", "ArrivalMonthSin", "ArrivalMonthCos", "HasAgent", "HasCompany",
]

NUMERIC_FEATURES = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateDayOfMonth", "StaysInWeekendNights",
    "StaysInWeekNights", "Adults", "Children", "Babies", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled", "ADR",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests", "ArrivalMonthNum",
    "TotalNights", "TotalGuests", "PreviousBookingsTotal", "ArrivalDayOfWeek",
    "ArrivalWeekISO", "IsWeekendArrival", "ArrivalMonthSin", "ArrivalMonthCos",
    "HasAgent", "HasCompany",
]

CATEGORICAL_FEATURES = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "Agent", "CustomerType",
]

TARGET_NAMES = (
    "is_cancelled",
    "is_canceled",
    "cancelled",
    "canceled",
    "booking_status",
    "churn",
    "label",
    "target",
)

DIRECT_OUTCOME_KEYS = {
    "reservationstatus",
    "reservationstatusdate",
    "is_cancelled",
    "is_canceled",
    "cancelled",
    "canceled",
    "cancellation",
    "cancellationdate",
    "canceldate",
    "bookingstatus",
    "isdeleted",
    "deletedat",
    "status",
    "checkedout",
}

POST_BOOKING_KEYS = {
    "assignedroomtype",
    "lastmodified",
    "updatedat",
    "modifiedat",
    "checkinremindersent",
    "remindersent",
    "isavailable",
    "actualcheckin",
    "actualcheckout",
    "checkedin",
    "checkinstatus",
    "cancellationtimestamp",
    "roomchangedate",
    "numberofmodifications",
}

PII_KEYS = {
    "guestfirstname",
    "guestlastname",
    "firstname",
    "lastname",
    "fullname",
    "name",
    "email",
    "phonenumber",
    "phone",
    "idnumber",
    "idphoto",
    "passport",
    "nationalid",
    "address",
    "zipcode",
    "zipcodeid",
    "branchimg",
    "roomimg",
    "image",
    "photo",
    "website",
}

IDENTIFIER_KEYS = {"id", "bookingid", "primarykey", "rowid", "index"}

LABEL_SOURCE_KEYS = {"isdeleted", "cancellationdate", "cancellationsignals"}

POST_BOOKING_PATTERNS = (
    r"^modified",
    r"modification",
    r"^actual",
    r"^post",
    r"reminder",
    r"^assigned",
    r"cancellationdate",
    r"canceldate",
    r"deletedat",
)

SENTINELS = ("?", "N/A", "NA", "unknown", "Unknown", "UNKNOWN", "None", "none", "")

DATE_HINTS = ("date", "_at", "timestamp")

PREDICTION_POINT = "the instant the guest clicks Book Now"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_no_leakage(columns) -> None:
    hit = set(columns) & BANNED
    if hit:
        raise AssertionError(f"leakage: banned column(s) selected -> {sorted(hit)}")


def load_raw(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(SOURCE_COLUMNS) - set(df.columns)
    extra = set(df.columns) - set(SOURCE_COLUMNS)
    if missing:
        raise ValueError(f"missing source columns: {sorted(missing)}")
    if extra:
        raise ValueError(f"unexpected extra columns: {sorted(extra)}")
    return df


def normalise(raw):
    df = raw.copy()
    for c in df.columns:
        df[c] = df[c].astype("string").str.strip()
    df = df.replace(list(NA_MARKERS), np.nan)

    for c in NUMERIC_SOURCE:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in (
        "IsCanceled", "IsRepeatedGuest", "Adults", "Children", "Babies",
        "ArrivalDateYear", "ArrivalDateDayOfMonth", "ArrivalDateWeekNumber",
    ):
        df[c] = df[c].astype("Int64")

    df["ArrivalMonthNum"] = df["ArrivalDateMonth"].map(MONTHS).astype("Int64")
    df["ArrivalDate"] = pd.to_datetime(
        pd.DataFrame(
            {
                "year": df["ArrivalDateYear"].astype("float"),
                "month": df["ArrivalMonthNum"].astype("float"),
                "day": df["ArrivalDateDayOfMonth"].astype("float"),
            }
        ),
        errors="coerce",
    )
    df["ReservationStatusDate"] = pd.to_datetime(
        df["ReservationStatusDate"], errors="coerce"
    )

    df.insert(0, "SourceRowNumber", np.arange(len(df), dtype=np.int64))
    return df


def engineer(df):
    out = df.copy()

    out["TotalNights"] = (
        out["StaysInWeekendNights"].fillna(0) + out["StaysInWeekNights"].fillna(0)
    ).astype("Int64")
    out["TotalGuests"] = (
        out["Adults"].fillna(0) + out["Children"].fillna(0) + out["Babies"].fillna(0)
    ).astype("Int64")
    out["PreviousBookingsTotal"] = (
        out["PreviousCancellations"].fillna(0)
        + out["PreviousBookingsNotCanceled"].fillna(0)
    ).astype("Int64")

    out["ArrivalDayOfWeek"] = out["ArrivalDate"].dt.dayofweek.astype("Int64")
    out["ArrivalWeekISO"] = out["ArrivalDate"].dt.isocalendar().week.astype("Int64")
    out["IsWeekendArrival"] = (out["ArrivalDayOfWeek"] >= 5).astype("Int64")

    angle = 2 * np.pi * (out["ArrivalMonthNum"].astype("float") - 1) / 12.0
    out["ArrivalMonthSin"] = np.sin(angle)
    out["ArrivalMonthCos"] = np.cos(angle)

    out["HasAgent"] = out["Agent"].notna().astype("Int64")
    out["HasCompany"] = out["Company"].notna().astype("Int64")
    return out


def load_classification_frame(path):
    df = engineer(normalise(load_raw(path)))
    df = df.loc[df[TARGET].notna()].reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"engineered feature(s) missing: {missing}")
    assert_no_leakage(FEATURES)
    return df[FEATURES + [TARGET]].copy()


def prepare_inference_frame(frame):
    df = pd.DataFrame(frame)
    source_present = set(SOURCE_COLUMNS) - {"IsCanceled"} <= set(df.columns)
    if source_present and TARGET not in df.columns:
        df = df.copy()
        df[TARGET] = 0
        source_present = True

    if set(SOURCE_COLUMNS).issubset(df.columns):
        engineered = engineer(normalise(df))
        missing = [c for c in FEATURES if c not in engineered.columns]
        if missing:
            raise ValueError(f"engineered feature(s) missing: {missing}")
        return engineered[FEATURES]

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(
            "input needs either the 31 raw H2 columns or the 34 engineered "
            f"feature columns; missing: {missing}"
        )
    return df[FEATURES].copy()


def _to_string(X):
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    return X.astype("string").fillna("Missing").astype(object)


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("to_string", FunctionTransformer(_to_string, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=20,
                    sparse_output=True,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=False,
    )


def ensure_dir(path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def load_table(path):
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Input not found: {source}")
    suffix = source.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(source)
    if suffix in (".json", ".jsonl"):
        return pd.read_json(source)
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(source)
    raise ValueError(f"Unsupported input format: {suffix}")


def save_json(obj, path):
    target = ensure_dir(path)
    target.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return str(target)


def save_csv(df, path):
    target = ensure_dir(path)
    df.to_csv(target, index=False)
    return str(target)


def normalize_key(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def detect_target(df, requested=None):
    if requested:
        if requested in df.columns:
            return requested
        present = {normalize_key(column) for column in df.columns}
        if requested in ("is_cancelled", "is_canceled") and present & LABEL_SOURCE_KEYS:
            return None
        raise KeyError(f"Target column not found: {requested}")
    for name in TARGET_NAMES:
        if name in df.columns:
            return name
    if "ReservationStatus" in df.columns:
        return "ReservationStatus"
    return None


def split_columns(df, exclude=()):
    columns = [column for column in df.columns if column not in exclude]
    numeric = [column for column in columns if pd.api.types.is_numeric_dtype(df[column])]
    categorical = [column for column in columns if column not in numeric]
    return numeric, categorical


def describe_frame(df, target=None):
    numeric, categorical = split_columns(df)
    details = []
    for column in df.columns:
        series = df[column]
        sample = []
        for value in series.dropna().astype(str).unique()[:5]:
            sample.append(value[:60])
        details.append(
            {
                "column": str(column),
                "dtype": str(series.dtype),
                "nulls": int(series.isna().sum()),
                "null_pct": round(float(series.isna().mean() * 100), 2),
                "cardinality": int(series.nunique(dropna=True)),
                "numeric": bool(pd.api.types.is_numeric_dtype(series)),
                "sample_values": sample,
            }
        )
    numeric_summary = {}
    for column in numeric:
        series = pd.to_numeric(df[column], errors="coerce")
        numeric_summary[column] = {}
        for label in ("min", "median", "mean", "max", "std"):
            value = getattr(series, label)()
            numeric_summary[column][label] = float(value) if pd.notna(value) else None
    result = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_details": details,
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "numeric_summary": numeric_summary,
        "duplicate_rows": int(df.duplicated().sum()),
        "target": None,
        "target_distribution": None,
    }
    if target and target in df.columns:
        counts = df[target].value_counts(dropna=False)
        distribution = {str(key): int(value) for key, value in counts.items()}
        positive = None
        for key, value in counts.items():
            if str(key) in ("1", "True", "true", "yes", "canceled", "cancelled"):
                positive = int(value)
        result["target"] = target
        result["target_distribution"] = {
            "counts": distribution,
            "positive_count": positive,
            "positive_rate": round(positive / len(df), 4) if positive is not None and len(df) else None,
        }
    return result


def run_inspect(input_path, output=None, target=None):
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


def run_leakage(input_path, output=None, clean_output=None, target=None, prediction_point=None):
    frame = load_table(input_path)
    detected = detect_target(frame, target)
    point = prediction_point or PREDICTION_POINT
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
            if pd.api.types.is_numeric_dtype(result[column]):
                continue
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


def apply_cleaning(frame, deduplicate=True):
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
    if deduplicate:
        result, removed = drop_duplicates(result)
        report["steps"].append("drop_duplicates")
    else:
        removed = 0
        report["steps"].append("keep_duplicates")
    report["deduplicated"] = bool(deduplicate)
    report["duplicate_rows_removed"] = removed
    report["rows_out"] = int(len(result))
    report["columns_out"] = int(result.shape[1])
    return result, report


def run_clean(input_path, output=None, report_output=None, deduplicate=True):
    frame = load_table(input_path)
    cleaned, report = apply_cleaning(frame, deduplicate=deduplicate)
    if output:
        save_csv(cleaned, output)
    if report_output:
        save_json(report, report_output)
    print(f"clean_data: {report['rows_out']} rows x {report['columns_out']} columns deduplicated={report['deduplicated']}")
    print(f"  derived={report['derived']} label={report['label_status']}")
    print(f"  duplicates_removed={report['duplicate_rows_removed']}")
    if report["label_status"] == "not_available":
        print("  diagnostic: no cancellation label source columns found; split cannot be stratified")
    if output:
        print(f"  cleaned -> {output}")
    return cleaned, report


def release_lock(path):
    try:
        if os.path.exists(path):
            os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    except OSError:
        pass


def apply_lock(path):
    try:
        os.chmod(path, stat.S_IREAD)
    except OSError:
        pass


def run_split(input_path, train_output, holdout_output, output=None, lock_output=None, target=None, test_size=0.2, seed=42):
    frame = load_table(input_path)
    detected = detect_target(frame, target)
    if detected is None:
        diagnostic = {
            "status": "skipped",
            "reason": "No cancellation target column in the input; stratified split cannot be built.",
            "columns_checked": list(frame.columns),
        }
        if output:
            save_json(diagnostic, output)
        print(f"split_data: DIAGNOSTIC - {diagnostic['reason']}")
        if output:
            print(f"  report -> {output}")
        return diagnostic
    counts = frame[detected].value_counts()
    if len(counts) < 2 or counts.min() < 2:
        diagnostic = {
            "status": "skipped",
            "reason": "Target has fewer than two classes with at least two rows each.",
            "counts": {str(key): int(value) for key, value in counts.items()},
        }
        if output:
            save_json(diagnostic, output)
        print(f"split_data: DIAGNOSTIC - {diagnostic['reason']}")
        return diagnostic
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    features = frame.drop(columns=[detected])
    train_index, holdout_index = next(splitter.split(features, frame[detected]))
    train = frame.iloc[train_index].reset_index(drop=True)
    holdout = frame.iloc[holdout_index].reset_index(drop=True)
    release_lock(holdout_output)
    save_csv(train, train_output)
    save_csv(holdout, holdout_output)
    apply_lock(holdout_output)
    lock = {
        "status": "LOCKED",
        "target": detected,
        "rows_train": int(len(train)),
        "rows_holdout": int(len(holdout)),
        "test_size": test_size,
        "seed": seed,
        "holdout_sha256": sha256_file(holdout_output),
        "instruction": "Do not read these rows until the single final holdout audit.",
    }
    if lock_output:
        save_json(lock, lock_output)
    if output:
        save_json(lock, output)
    print(f"split_data: train={len(train)} holdout={len(holdout)} target={detected} seed={seed}")
    print(f"  train -> {train_output}")
    print(f"  holdout -> {holdout_output} (read-only, sha256={lock['holdout_sha256'][:12]}...)")
    if lock_output:
        print(f"  lock -> {lock_output}")
    return lock


def build_spec_preprocessor(numeric_columns, categorical_columns, scale="standard", drop_first=False, high_cardinality_threshold=100):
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


def build_spec_pipeline(preprocessor, estimator=None):
    model = estimator or LogisticRegression(max_iter=1000, random_state=42)
    return Pipeline([("prep", preprocessor), ("model", model)])


def run_pipeline_spec(input_path, output=None, target=None, scale="standard", drop_first=False, high_cardinality_threshold=100):
    frame = load_table(input_path)
    detected = detect_target(frame, target)
    exclude = [detected] if detected else []
    exclude.extend(column for column in frame.columns if normalize_key(column) in LABEL_SOURCE_KEYS)
    numeric, categorical = split_columns(frame, exclude)
    high_cardinality = [column for column in categorical if frame[column].nunique(dropna=True) > high_cardinality_threshold]
    selected_categorical = [column for column in categorical if column not in high_cardinality]
    preprocessor, spec = build_spec_preprocessor(numeric, selected_categorical, scale, drop_first, high_cardinality_threshold)
    pipeline = build_spec_pipeline(preprocessor)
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


def run_cleaning(
    input_path,
    outdir,
    output=None,
    target=None,
    test_size=0.2,
    seed=42,
    scale="standard",
    drop_first=False,
    deduplicate=True,
):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    statuses = []
    blockers = []

    run_inspect(input_path, str(out / "profile.json"), target)
    statuses.append("inspect_data:ok")

    run_leakage(input_path, str(out / "leakage_audit.json"), str(out / "leakage_filtered.csv"), target, PREDICTION_POINT)
    statuses.append("leakage_audit:ok")

    _, clean_report = run_clean(
        str(out / "leakage_filtered.csv"),
        str(out / "clean.csv"),
        str(out / "clean_report.json"),
        deduplicate=deduplicate,
    )
    statuses.append("clean_data:ok")

    split = run_split(
        str(out / "clean.csv"),
        str(out / "train.csv"),
        str(out / "holdout.csv"),
        str(out / "split_manifest.json"),
        str(out / "holdout.lock.json"),
        target,
        test_size,
        seed,
    )
    statuses.append(f"split_data:{split.get('status', 'ok')}")
    if split.get("status") == "skipped":
        blockers.append(split["reason"])

    pipeline_source = str(out / "train.csv") if split.get("status") != "skipped" else str(out / "clean.csv")
    run_pipeline_spec(pipeline_source, str(out / "pipeline_spec.json"), target, scale, drop_first)
    statuses.append("make_pipeline:ok")

    if clean_report.get("label_status") == "not_available":
        blockers.append("No cancellation label source columns found in the input.")

    manifest_path = output or str(out / "run_manifest.json")
    manifest = {
        "input": str(input_path),
        "prediction_point": PREDICTION_POINT,
        "target": target,
        "deduplicated": bool(deduplicate),
        "test_size": test_size,
        "seed": seed,
        "statuses": statuses,
        "blockers": blockers,
        "outputs": [],
    }
    for path in sorted(out.iterdir()):
        if path.is_file() and str(path) != str(manifest_path):
            manifest["outputs"].append(
                {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
    save_json(manifest, manifest_path)
    print(f"run_cleaning: {len(statuses)} steps, {len(manifest['outputs'])} outputs")
    for status in statuses:
        print(f"  {status}")
    for blocker in blockers:
        print(f"  blocker: {blocker}")
    print(f"  manifest -> {manifest_path}")
    print(f"  outputs -> {out}")
    return manifest


def cmd_prepare(args):
    run_cleaning(
        args.input,
        args.outdir,
        args.output,
        args.target,
        args.test_size,
        args.seed,
        args.scale,
        args.drop_first,
        deduplicate=not args.keep_duplicates,
    )
    return 0


def cmd_inspect(args):
    run_inspect(args.input, args.output, args.target)
    return 0


def cmd_leakage(args):
    run_leakage(args.input, args.output, args.clean_output, args.target, args.prediction_point)
    return 0


def cmd_clean(args):
    run_clean(args.input, args.output, args.report, deduplicate=not args.keep_duplicates)
    return 0


def cmd_split(args):
    run_split(
        args.input,
        args.train_output,
        args.holdout_output,
        args.output,
        args.lock_output,
        args.target,
        args.test_size,
        args.seed,
    )
    return 0


def cmd_pipeline_spec(args):
    run_pipeline_spec(args.input, args.output, args.target, args.scale, args.drop_first, args.high_cardinality_threshold)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="data.py",
        description="Clean, audit, split and featurize the H2 booking data.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="Full chain: inspect -> leakage -> clean -> split -> pipeline spec.")
    p.add_argument("--input", required=True)
    p.add_argument("--outdir", default="data/processed")
    p.add_argument("--output", default=None)
    p.add_argument("--target", default=None)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scale", choices=("standard", "robust"), default="standard")
    p.add_argument("--drop-first", action="store_true")
    p.add_argument("--keep-duplicates", action="store_true", help="Skip exact-duplicate removal when cleaning.")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("inspect", help="Profile a table.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--target", default=None)
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("leakage", help="Run the leakage firewall.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--clean-output", default=None)
    p.add_argument("--target", default=None)
    p.add_argument("--prediction-point", default=None)
    p.set_defaults(func=cmd_leakage)

    p = sub.add_parser("clean", help="Stateless cleaning transforms.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--report", default=None)
    p.add_argument("--keep-duplicates", action="store_true")
    p.set_defaults(func=cmd_clean)

    p = sub.add_parser("split", help="Stratified split with a locked holdout.")
    p.add_argument("--input", required=True)
    p.add_argument("--train-output", required=True)
    p.add_argument("--holdout-output", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--lock-output", default=None)
    p.add_argument("--target", default=None)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("pipeline-spec", help="Write a ColumnTransformer/Pipeline specification.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--target", default=None)
    p.add_argument("--scale", choices=("standard", "robust"), default="standard")
    p.add_argument("--drop-first", action="store_true")
    p.add_argument("--high-cardinality-threshold", type=int, default=100)
    p.set_defaults(func=cmd_pipeline_spec)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
