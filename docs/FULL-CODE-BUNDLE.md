# Overbook - full code bundle for review

Project: City Hotel (H2) booking-cancellation classification (binary, target `IsCanceled`).
Prediction point: the instant the guest clicks Book Now; post-booking columns are banned.
Repo layout: five core scripts under `classification/` plus Colab helpers under `colab/`.

Reviewer notes:
- The files are concatenated below in dependency order, each in full, with its path as a heading.
- They are NOT meant to be executed as one file (each has its own imports and CLI entry point).
- Development data: `data/processed/train.csv` (42,064 rows, ~30.1% positive). The holdout is locked
  and read only by the final audit command.
- Please check: correctness, consistency between modules, leakage discipline, and whether the
  architecture is sound.


## classification/data.py

data pipeline: cleaning, leakage audit, split, feature contract, preprocessors

```python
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
```

## classification/models.py

variant registry (47 variants, 8 families), preprocessing branches, representation axis

```python
from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from typing import Any, Callable

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)
from sklearn.svm import LinearSVC, SVC

TARGET = "IsCanceled"

NUMERIC_FEATURES = [
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "Agent",
    "ADR",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

CATEGORICAL_FEATURES = [
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "CustomerType",
]

TARGET_ENCODED_FEATURES = ["Country", "Agent", "MarketSegment"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

BANNED_COLUMNS = {
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "Company",
    "IsCanceled",
    "SourceRowNumber",
}

PREPROCESSINGS = (
    "ohe_scaled",
    "ohe_rare",
    "ohe_robust",
    "ohe_unscaled",
    "ordinal",
    "target_enc",
    "passthrough",
)


@dataclass(frozen=True)
class Variant:
    name: str
    family: str
    preprocessing: str
    description: str
    build: Callable[[int], Any]
    requires: tuple[str, ...] = ()


def _to_string(X: Any) -> Any:
    import pandas as pd

    frame = pd.DataFrame(X)
    return frame.astype("string").fillna("Missing").astype(object)


def _to_numeric(X: Any) -> Any:
    import numpy as np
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


def _passthrough(X: Any) -> Any:
    return X


def build_preprocessor(name: str) -> Any:
    if name not in PREPROCESSINGS:
        raise ValueError(f"unknown preprocessing: {name}")
    if name == "passthrough":
        return FunctionTransformer(_passthrough, feature_names_out="one-to-one")
    min_frequency = 20
    numeric_steps: list[tuple[str, Any]] = [
        ("to_numeric", FunctionTransformer(_to_numeric, feature_names_out="one-to-one"))
    ]
    if name in ("ohe_scaled", "ohe_rare"):
        numeric_steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True)))
        numeric_steps.append(("scale", StandardScaler()))
        if name == "ohe_rare":
            min_frequency = 100
    elif name == "ohe_robust":
        numeric_steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True)))
        numeric_steps.append(("scale", RobustScaler()))
    else:
        numeric_steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True)))

    if name in ("ordinal", "target_enc"):
        categorical_steps = [
            ("to_string", FunctionTransformer(_to_string, feature_names_out="one-to-one")),
            (
                "encode",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
            ),
        ]
    else:
        categorical_steps = [
            ("to_string", FunctionTransformer(_to_string, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_frequency,
                    sparse_output=False,
                ),
            ),
        ]

    if name == "target_enc":
        remaining = [column for column in CATEGORICAL_FEATURES if column not in TARGET_ENCODED_FEATURES]
        target_steps = [
            ("to_string", FunctionTransformer(_to_string, feature_names_out="one-to-one")),
            ("encode", TargetEncoder(cv=5, smooth="auto", shuffle=True, random_state=42)),
        ]
        return ColumnTransformer(
            [
                ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
                ("target", Pipeline(target_steps), TARGET_ENCODED_FEATURES),
                ("cat", Pipeline(categorical_steps), remaining),
            ],
            remainder="drop",
            sparse_threshold=0.0,
            verbose_feature_names_out=False,
        )

    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("cat", Pipeline(categorical_steps), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )


def _logreg(seed: int, penalty: str = "l2", balanced: bool = True) -> LogisticRegression:
    return LogisticRegression(
        C=1.0,
        penalty=penalty,
        solver="liblinear" if penalty == "l1" else "lbfgs",
        max_iter=2000,
        class_weight="balanced" if balanced else None,
        random_state=seed,
    )


def _sgd(seed: int, loss: str) -> SGDClassifier:
    return SGDClassifier(
        loss=loss,
        alpha=0.0001,
        max_iter=2000,
        tol=0.0001,
        class_weight="balanced",
        random_state=seed,
    )


def _rf(seed: int, n_estimators: int, max_depth: int | None, max_features: Any) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        max_features=max_features,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=seed,
    )


def _histgb(seed: int, regularized: bool) -> HistGradientBoostingClassifier:
    if regularized:
        return HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.03,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=seed,
        )
    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )


def _histgb_tuned(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=448,
        learning_rate=0.10265223173044848,
        max_leaf_nodes=45,
        max_depth=7,
        min_samples_leaf=27,
        l2_regularization=0.01560647548530182,
        max_bins=166,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )


def _histgb_class_weighted(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        class_weight="balanced",
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )


def _histgb_shallow(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=7,
        min_samples_leaf=50,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )


def _rf_250_entropy(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=250,
        criterion="entropy",
        max_depth=None,
        max_features="sqrt",
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=seed,
    )


def _extra_trees_300_unweighted(seed: int) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        class_weight=None,
        n_jobs=1,
        random_state=seed,
    )


def _xgb_shallow_unweighted(seed: int) -> Any:
    XGBClassifier = getattr(importlib.import_module("xgboost"), "XGBClassifier")
    return XGBClassifier(
        n_estimators=400,
        max_depth=2,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=1.0,
        eval_metric="logloss",
        n_jobs=2,
        random_state=seed,
    )


def _lgbm_leaf15_unweighted(seed: int) -> Any:
    LGBMClassifier = getattr(importlib.import_module("lightgbm"), "LGBMClassifier")
    return LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=15,
        is_unbalance=False,
        verbosity=-1,
        n_jobs=2,
        random_state=seed,
    )


def _histgb_optuna(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=190,
        learning_rate=0.09126584432164625,
        max_leaf_nodes=58,
        max_depth=12,
        min_samples_leaf=79,
        l2_regularization=0.318343102958083,
        max_bins=238,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )


def _lgbm_optuna(seed: int) -> Any:
    LGBMClassifier = getattr(importlib.import_module("lightgbm"), "LGBMClassifier")
    return LGBMClassifier(
        n_estimators=434,
        learning_rate=0.034646653174710614,
        num_leaves=59,
        min_child_samples=32,
        subsample=0.8059264473611898,
        subsample_freq=1,
        colsample_bytree=0.569746930326021,
        reg_alpha=0.01474275315991467,
        reg_lambda=0.029204338471814112,
        verbosity=-1,
        n_jobs=2,
        random_state=seed,
    )


def _xgb_optuna(seed: int) -> Any:
    XGBClassifier = getattr(importlib.import_module("xgboost"), "XGBClassifier")
    return XGBClassifier(
        n_estimators=171,
        max_depth=10,
        learning_rate=0.17618561667189314,
        subsample=0.9041986740582306,
        colsample_bytree=0.6523068845866853,
        min_child_weight=2,
        reg_lambda=0.5456725485601477,
        scale_pos_weight=2.0405337280886044,
        eval_metric="logloss",
        n_jobs=2,
        random_state=seed,
    )


def _catboost_optuna(seed: int) -> Any:
    CatBoostClassifier = getattr(importlib.import_module("catboost"), "CatBoostClassifier")
    return CatBoostClassifier(
        iterations=574,
        depth=10,
        learning_rate=0.08960785365368121,
        l2_leaf_reg=4.550475813202184,
        verbose=False,
        random_seed=seed,
    )


def _xrfm_d(seed: int) -> Any:
    XRFM_D_Classifier = getattr(importlib.import_module("pytabkit"), "XRFM_D_Classifier")
    return XRFM_D_Classifier(device="cpu", random_state=seed, n_cv=1, n_refit=0)


def _grande_torch(seed: int) -> Any:
    GRANDEClassifier = getattr(importlib.import_module("GRANDE"), "GRANDEClassifier")
    return GRANDEClassifier(random_state=seed)


def _rulefit_300(seed: int) -> Any:
    RuleFitClassifier = getattr(importlib.import_module("imodels"), "RuleFitClassifier")
    return RuleFitClassifier(n_estimators=200, tree_size=4, max_rules=300, cv=True, random_state=seed)


def _ebm_modern(seed: int) -> Any:
    ExplainableBoostingClassifier = getattr(
        importlib.import_module("interpret.glassbox"), "ExplainableBoostingClassifier"
    )
    return ExplainableBoostingClassifier(random_state=seed, interactions=10)


def _hgb_no_interactions(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.1,
        interaction_cst="no_interactions",
        random_state=seed,
    )


def _adaboost_d3(seed: int) -> Any:
    from sklearn.ensemble import AdaBoostClassifier
    from sklearn.tree import DecisionTreeClassifier

    return AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=3),
        n_estimators=300,
        learning_rate=0.5,
        random_state=seed,
    )


def _xgb(seed: int) -> Any:
    XGBClassifier = getattr(importlib.import_module("xgboost"), "XGBClassifier")
    return XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=2.0,
        eval_metric="logloss",
        n_jobs=2,
        random_state=seed,
    )


def _lgbm(seed: int) -> Any:
    LGBMClassifier = getattr(importlib.import_module("lightgbm"), "LGBMClassifier")
    return LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        is_unbalance=True,
        verbosity=-1,
        n_jobs=2,
        random_state=seed,
    )


def _catboost(seed: int) -> Any:
    CatBoostClassifier = getattr(importlib.import_module("catboost"), "CatBoostClassifier")
    return CatBoostClassifier(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        auto_class_weights="Balanced",
        verbose=False,
        thread_count=2,
        random_seed=seed,
    )


def _catboost_tuned(seed: int) -> Any:
    CatBoostClassifier = getattr(importlib.import_module("catboost"), "CatBoostClassifier")
    return CatBoostClassifier(
        iterations=900,
        depth=8,
        learning_rate=0.03,
        l2_leaf_reg=5.0,
        auto_class_weights="Balanced",
        bootstrap_type="Bernoulli",
        subsample=0.9,
        verbose=False,
        thread_count=2,
        random_seed=seed,
    )


def _xgb_tuned(seed: int) -> Any:
    XGBClassifier = getattr(importlib.import_module("xgboost"), "XGBClassifier")
    return XGBClassifier(
        n_estimators=800,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=2.0,
        scale_pos_weight=2.0,
        tree_method="hist",
        eval_metric="logloss",
        n_jobs=2,
        random_state=seed,
    )


def _lgbm_tuned(seed: int) -> Any:
    LGBMClassifier = getattr(importlib.import_module("lightgbm"), "LGBMClassifier")
    return LGBMClassifier(
        n_estimators=700,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=30,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        is_unbalance=True,
        verbosity=-1,
        n_jobs=2,
        random_state=seed,
    )


def _svm_rbf(seed: int, C: float, gamma: str | float) -> SVC:
    return SVC(
        C=C,
        kernel="rbf",
        gamma=gamma,
        probability=True,
        cache_size=300,
        class_weight="balanced",
        random_state=seed,
    )


def _histgb_ordinal(seed: int, regularized: bool) -> HistGradientBoostingClassifier:
    estimator = _histgb(seed, regularized)
    estimator.set_params(categorical_features=list(range(len(NUMERIC_FEATURES), len(FEATURES))))
    return estimator


def _voting_ensemble(seed: int) -> Any:
    from sklearn.ensemble import VotingClassifier

    members = [
        (
            "histgb",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ordinal")),
                    ("model", _histgb_ordinal(seed, False)),
                ]
            ),
        ),
        (
            "rf",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ordinal")),
                    ("model", _rf(seed, 250, None, "sqrt")),
                ]
            ),
        ),
        (
            "logreg",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ohe_scaled")),
                    ("model", _logreg(seed)),
                ]
            ),
        ),
    ]
    return VotingClassifier(members, voting="soft")


def _stacking_ensemble(seed: int) -> Any:
    from sklearn.ensemble import StackingClassifier

    members = [
        (
            "histgb",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ordinal")),
                    ("model", _histgb_ordinal(seed, False)),
                ]
            ),
        ),
        (
            "rf",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ordinal")),
                    ("model", _rf(seed, 250, None, "sqrt")),
                ]
            ),
        ),
        (
            "logreg",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ohe_scaled")),
                    ("model", _logreg(seed)),
                ]
            ),
        ),
    ]
    return StackingClassifier(
        members,
        final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        cv=3,
        stack_method="predict_proba",
        n_jobs=1,
    )


def _stacking_next(seed: int) -> Any:
    from sklearn.ensemble import StackingClassifier

    members = [
        (
            "histgb_plain",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ordinal")),
                    ("model", _histgb_ordinal(seed, False)),
                ]
            ),
        ),
        (
            "rf_250_balanced",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ordinal")),
                    ("model", _rf(seed, 250, None, "sqrt")),
                ]
            ),
        ),
        (
            "histgb_tuned",
            Pipeline(
                [
                    ("preprocess", build_preprocessor("ordinal")),
                    ("model", _histgb_tuned(seed)),
                ]
            ),
        ),
    ]
    return StackingClassifier(
        members,
        final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        cv=3,
        stack_method="predict_proba",
        n_jobs=1,
    )


def _mlp(seed: int, layers: tuple[int, ...], alpha: float, max_iter: int) -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=layers,
        activation="relu",
        alpha=alpha,
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )


def _calibrated(seed: int, estimator: Any, method: str) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(estimator=estimator, method=method, cv=3, ensemble=True)


VARIANTS: tuple[Variant, ...] = (
    Variant("logreg_l2_balanced", "linear", "ohe_scaled", "scaled one-hot L2 logistic regression, balanced classes", lambda s: _logreg(s)),
    Variant("logreg_l2_unweighted", "linear", "ohe_scaled", "same logistic regression without class weights", lambda s: _logreg(s, balanced=False)),
    Variant("logreg_l1_balanced", "linear", "ohe_scaled", "L1 logistic regression with liblinear", lambda s: _logreg(s, penalty="l1")),
    Variant("logreg_l2_rare100", "linear", "ohe_rare", "L2 logistic regression with rare categories pooled at 100", lambda s: _logreg(s)),
    Variant("logreg_l2_robust", "linear", "ohe_robust", "L2 logistic regression with RobustScaler", lambda s: _logreg(s)),
    Variant("sgd_logloss", "linear", "ohe_scaled", "SGDClassifier with log loss", lambda s: _sgd(s, "log_loss")),
    Variant("sgd_modified_huber", "linear", "ohe_scaled", "SGDClassifier with modified Huber loss", lambda s: _sgd(s, "modified_huber")),
    Variant("calibrated_linearsvc", "calibration", "ohe_scaled", "LinearSVC with sigmoid calibration", lambda s: _calibrated(s, LinearSVC(C=0.5, class_weight="balanced", max_iter=5000, random_state=s), "sigmoid")),
    Variant("rf_250_balanced", "bagging", "ordinal", "250 trees, min_samples_leaf=5, balanced subsample", lambda s: _rf(s, 250, None, "sqrt")),
    Variant("rf_500_depth16", "bagging", "ordinal", "500 trees, depth 16, max_features=0.5", lambda s: _rf(s, 500, 16, 0.5)),
    Variant("extra_trees_300", "bagging", "ordinal", "300 extremely randomized trees", lambda s: ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=1, random_state=s)),
    Variant("histgb_plain", "boosting", "ordinal", "sklearn histogram GBDT with early stopping", lambda s: _histgb(s, False)),
    Variant("histgb_regularized", "boosting", "ordinal", "shallow, heavily regularized histogram GBDT", lambda s: _histgb(s, True)),
    Variant("histgb_target_enc", "boosting", "target_enc", "histogram GBDT on cross-fitted target encoding for Country, Agent and MarketSegment", lambda s: _histgb(s, False)),
    Variant("histgb_tuned", "boosting", "ordinal", "histogram GBDT from the 48-trial randomised search (dev CV only)", _histgb_tuned),
    Variant("xgb_hist", "boosting", "ohe_unscaled", "XGBoost histogram boosting, scale_pos_weight=2.0", _xgb, ("xgboost",)),
    Variant("lgbm_gbdt", "boosting", "ordinal", "LightGBM GBDT with is_unbalance", _lgbm, ("lightgbm",)),
    Variant("catboost_ohe", "boosting", "ohe_unscaled", "CatBoost with one-hot inputs and auto class weights", _catboost, ("catboost",)),
    Variant("mlp_64", "deep", "ohe_scaled", "single hidden layer MLP, alpha=1e-3", lambda s: _mlp(s, (64,), 0.001, 40)),
    Variant("mlp_128_64", "deep", "ohe_scaled", "two hidden layer MLP, alpha=1e-2", lambda s: _mlp(s, (128, 64), 0.01, 60)),
    Variant("calibrated_logreg_sigmoid", "calibration", "ohe_scaled", "balanced logistic regression with sigmoid calibration", lambda s: _calibrated(s, _logreg(s), "sigmoid")),
    Variant("calibrated_logreg_isotonic", "calibration", "ohe_scaled", "balanced logistic regression with isotonic calibration", lambda s: _calibrated(s, _logreg(s), "isotonic")),
    Variant("calibrated_histgb_sigmoid", "calibration", "ordinal", "histogram GBDT with sigmoid calibration", lambda s: _calibrated(s, _histgb(s, False), "sigmoid")),
    Variant("svm_rbf_baseline", "kernel", "ohe_scaled", "RBF SVM, C=1, gamma=scale, Platt probabilities", lambda s: _svm_rbf(s, 1.0, "scale")),
    Variant("svm_rbf_tuned", "kernel", "ohe_scaled", "RBF SVM, C=10, gamma=0.01, Platt probabilities", lambda s: _svm_rbf(s, 10.0, 0.01)),
    Variant("xgb_baseline", "boosting", "ohe_unscaled", "XGBoost defaults with scale_pos_weight=2", _xgb, ("xgboost",)),
    Variant("xgb_tuned", "boosting", "ohe_unscaled", "XGBoost deeper regularized search result", _xgb_tuned, ("xgboost",)),
    Variant("lgbm_baseline", "boosting", "ordinal", "LightGBM GBDT baseline with is_unbalance", _lgbm, ("lightgbm",)),
    Variant("lgbm_tuned", "boosting", "ordinal", "LightGBM deeper regularized GBDT", _lgbm_tuned, ("lightgbm",)),
    Variant("catboost_baseline", "boosting", "ohe_unscaled", "CatBoost baseline with auto class weights", _catboost, ("catboost",)),
    Variant("catboost_tuned", "boosting", "ohe_unscaled", "CatBoost deeper regularized with Bernoulli bootstrap", _catboost_tuned, ("catboost",)),
    Variant("calibrated_histgb_isotonic", "calibration", "ordinal", "histogram GBDT with isotonic calibration", lambda s: _calibrated(s, _histgb(s, False), "isotonic")),
    Variant("ensemble_voting", "ensemble", "passthrough", "soft voting over histgb, random forest and logistic regression", _voting_ensemble),
    Variant("ensemble_stacking", "ensemble", "passthrough", "stacking over histgb, random forest and logistic regression", _stacking_ensemble),
    Variant("ensemble_stacking_next", "ensemble", "passthrough", "stacking over histgb_plain, rf_250_balanced and histgb_tuned", _stacking_next),
    Variant("histgb_class_weighted", "boosting", "ordinal", "histogram GBDT with balanced class weights", _histgb_class_weighted),
    Variant("histgb_shallow", "boosting", "ordinal", "shallow histogram GBDT, 7 leaves, min_samples_leaf=50, l2=1", _histgb_shallow),
    Variant("rf_250_entropy", "bagging", "ordinal", "250 trees, entropy splitting, balanced subsample, min_samples_leaf=5", _rf_250_entropy),
    Variant("extra_trees_300_unweighted", "bagging", "ordinal", "300 extremely randomized trees without class weights, min_samples_leaf=3", _extra_trees_300_unweighted),
    Variant("xgb_shallow_unweighted", "boosting", "ohe_unscaled", "XGBoost max_depth=2, no scale_pos_weight, n_estimators=400, lr=0.05", _xgb_shallow_unweighted, ("xgboost",)),
    Variant("lgbm_leaf15_unweighted", "boosting", "ordinal", "LightGBM num_leaves=15, no is_unbalance, n_estimators=400, lr=0.05", _lgbm_leaf15_unweighted, ("lightgbm",)),
    Variant("histgb_optuna", "boosting", "ordinal", "TPE-searched histogram GBDT, 15 Optuna trials", _histgb_optuna),
    Variant("lgbm_optuna", "boosting", "ordinal", "TPE-searched LightGBM, 15 Optuna trials", _lgbm_optuna, ("lightgbm",)),
    Variant("xgb_optuna", "boosting", "ohe_unscaled", "TPE-searched XGBoost, 8 Optuna trials", _xgb_optuna, ("xgboost",)),
    Variant("catboost_optuna", "boosting", "ohe_unscaled", "TPE-searched CatBoost, 4 Optuna trials", _catboost_optuna, ("catboost",)),
    Variant("xrfm_d", "modern", "ordinal", "xRFM feature-learning kernel machine, pytabkit defaults, CPU", _xrfm_d, ("pytabkit",)),
    Variant("grande_torch", "modern", "ordinal", "GRANDE gradient-based axis-aligned tree ensemble (PyTorch)", _grande_torch, ("GRANDE",)),
    Variant("rulefit_300", "modern", "ohe_unscaled", "RuleFit L1 logistic over 200 trees of rules, 300-term budget", _rulefit_300, ("imodels",)),
    Variant("ebm_modern", "modern", "ohe_unscaled", "Explainable Boosting Machine with pairwise interactions", _ebm_modern, ("interpret",)),
    Variant("hgb_no_interactions", "modern", "ordinal", "histogram GBDT restricted to additive effects (interaction_cst)", _hgb_no_interactions),
    Variant("adaboost_d3", "modern", "ordinal", "AdaBoost with depth-3 trees, 300 rounds", _adaboost_d3),
)

VARIANT_NAMES = tuple(v.name for v in VARIANTS)
FAMILIES = tuple(sorted({v.family for v in VARIANTS}))
SMOKE_VARIANTS = ("logreg_l2_balanced", "rf_250_balanced", "histgb_plain", "mlp_64")


def variant_by_name(name: str) -> Variant:
    for variant in VARIANTS:
        if variant.name == name:
            return variant
    raise KeyError(f"unknown variant: {name}; available: {', '.join(VARIANT_NAMES)}")


def missing_dependencies(variant: Variant) -> tuple[str, ...]:
    return tuple(module for module in variant.requires if importlib.util.find_spec(module) is None)


REPRESENTATIONS = ("raw", "pca", "lda")


def _densify(X):
    return X.toarray() if hasattr(X, "toarray") else X


def representation_step(representation: str, seed: int = 42):
    if representation == "raw":
        return None
    if representation == "pca":
        return Pipeline(
            [
                ("densify", FunctionTransformer(_densify)),
                ("pca", PCA(n_components=0.95, random_state=seed)),
            ]
        )
    if representation == "lda":
        return Pipeline(
            [
                ("densify", FunctionTransformer(_densify)),
                ("lda", LinearDiscriminantAnalysis()),
            ]
        )
    raise ValueError(f"unknown representation: {representation}")


def build_pipeline(name: str, seed: int = 42, representation: str = "raw") -> Pipeline:
    variant = variant_by_name(name)
    missing = missing_dependencies(variant)
    if missing:
        raise ImportError(f"{name} needs missing package(s): {', '.join(missing)}")
    estimator = variant.build(seed)
    if isinstance(estimator, HistGradientBoostingClassifier) and variant.preprocessing == "ordinal" and representation == "raw":
        estimator.set_params(categorical_features=list(range(len(NUMERIC_FEATURES), len(FEATURES))))
    steps: list[tuple[str, Any]] = [("preprocess", build_preprocessor(variant.preprocessing))]
    projection = representation_step(representation, seed)
    if projection is not None:
        steps.append(("projection", projection))
    steps.append(("model", estimator))
    return Pipeline(steps)


def select_variants(families: tuple[str, ...] = (), names: tuple[str, ...] = ()) -> tuple[Variant, ...]:
    if names:
        return tuple(variant_by_name(name) for name in names)
    selected = [variant for variant in VARIANTS if not families or variant.family in families]
    if not selected:
        raise ValueError(f"no variants for families: {', '.join(families)}")
    return tuple(selected)
```

## classification/run.py

experiment runner: matrix, Optuna tuning, threshold sweep, final holdout audit

```python
"""Experiment runner: matrix, tuning, threshold sweep and the final holdout audit.

One CLI for every training-side experiment:
    python classification/run.py matrix --data data/processed/train.csv --folds 5
    python classification/run.py tune --trials 48
    python classification/run.py sweep --results classification/experiments/results/next_steps_eval
    python classification/run.py audit --confirm-final

Development data only, except ``audit`` which is the single final holdout evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import platform
import statistics
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.data import sha256_file
from classification.serve import group_key
from classification.models import (
    BANNED_COLUMNS,
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    REPRESENTATIONS,
    SMOKE_VARIANTS,
    TARGET,
    build_pipeline,
    missing_dependencies,
    select_variants,
)

RESULTS = ROOT / "classification" / "experiments" / "results"
DEFAULT_DATA = ROOT / "data" / "processed" / "train.csv"
DEFAULT_OUT = RESULTS
DEFAULT_TUNE_OUT = RESULTS / "next_steps" / "tuning"
DEFAULT_SWEEP_OUT = RESULTS / "next_steps"
DEFAULT_HOLDOUT = ROOT / "data" / "processed" / "holdout.csv"
DEFAULT_LOCK = ROOT / "data" / "processed" / "holdout.lock.json"


def compute_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= 0.5).astype(int)
    clipped = np.clip(proba, 1e-12, 1 - 1e-12)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, proba)),
        "log_loss": float(log_loss(y_true, clipped, labels=[0, 1])),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "positive_rate": float(y_true.mean()),
    }


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def run_fold(
    variant: Any,
    representation: str,
    seed: int,
    fold: int,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    out: Path,
    save_models: bool,
    save_predictions: bool,
) -> dict[str, Any]:
    trial_id = f"{variant.name}__seed{seed}__fold{fold}" if representation == "raw" else f"{variant.name}__{representation}__seed{seed}__fold{fold}"
    started = time.perf_counter()
    record: dict[str, Any] = {
        "trial_id": trial_id,
        "variant": variant.name,
        "representation": representation,
        "family": variant.family,
        "preprocessing": variant.preprocessing,
        "description": variant.description,
        "seed": seed,
        "fold": fold,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "status": "failed",
        "error": None,
        "metrics": None,
        "wall_s": None,
        "artifacts": {},
        "finished_at": None,
    }
    try:
        pipeline = build_pipeline(variant.name, seed=seed, representation=representation)
        params = {
            key: value for key, value in pipeline.get_params(deep=False).items()
            if key in ("preprocess", "model")
        }
        record["config"] = {
            "estimator": type(pipeline.named_steps["model"]).__name__,
            "estimator_params": {
                key: value for key, value in pipeline.named_steps["model"].get_params(deep=False).items()
                if not hasattr(value, "fit")
            },
            "pipeline_steps": list(params),
        }
        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_val)[:, 1]
        record["metrics"] = compute_metrics(y_val, proba)
        record["status"] = "ok"

        if save_predictions:
            pred_path = out / "predictions" / f"{trial_id}.npz"
            np.savez_compressed(pred_path, y_true=y_val, proba=proba)
            record["artifacts"]["predictions"] = str(pred_path)
        if save_models:
            import joblib

            model_path = out / "models" / f"{trial_id}.joblib"
            joblib.dump(pipeline, model_path, compress=3)
            record["artifacts"]["model"] = str(model_path)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc(limit=6)
    record["wall_s"] = round(time.perf_counter() - started, 3)
    record["finished_at"] = datetime.now(timezone.utc).isoformat()
    trial_path = out / "trials" / f"{trial_id}.json"
    trial_path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    record["artifacts"]["trial_json"] = str(trial_path)
    return record


def write_metrics_table(records: list[dict[str, Any]], path: Path) -> None:
    header = "| trial | family | fold | status | roc_auc | pr_auc | f1 | brier | log_loss | wall_s |"
    lines = [header, "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for record in records:
        metrics = record.get("metrics") or {}
        values = [
            record["trial_id"],
            record["family"],
            str(record["fold"]),
            record["status"],
            f"{metrics.get('roc_auc', float('nan')):.4f}" if metrics else "-",
            f"{metrics.get('pr_auc', float('nan')):.4f}" if metrics else "-",
            f"{metrics.get('f1', float('nan')):.4f}" if metrics else "-",
            f"{metrics.get('brier', float('nan')):.4f}" if metrics else "-",
            f"{metrics.get('log_loss', float('nan')):.4f}" if metrics else "-",
            f"{record['wall_s']:.2f}" if record.get("wall_s") is not None else "-",
        ]
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_matrix(args) -> int:
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"BLOCKED: development CSV not found: {data_path}")
        print("Run: python classification/data.py prepare --input <H2.csv> --outdir data/processed --target IsCanceled")
        return 1
    frame = pd.read_csv(data_path)
    missing_columns = [column for column in FEATURES + [args.target] if column not in frame.columns]
    if missing_columns:
        print(f"BLOCKED: columns missing from {data_path}: {missing_columns}")
        return 1
    leaked = sorted(set(FEATURES) & BANNED_COLUMNS)
    if leaked or args.target in FEATURES:
        print(f"BLOCKED: leakage firewall violation in selected features: {leaked or [args.target]}")
        return 1

    if args.sample is not None and args.sample < len(frame):
        frame = frame.sample(n=args.sample, random_state=args.seed).reset_index(drop=True)
    elif args.smoke:
        frame = frame.sample(n=min(3000, len(frame)), random_state=args.seed).reset_index(drop=True)

    folds = args.folds if args.folds is not None else (2 if args.smoke else 3)
    if folds < 2:
        print("BLOCKED: --folds must be at least 2")
        return 1
    y = frame[args.target].to_numpy(dtype=int)
    if len(np.unique(y)) != 2:
        print(f"BLOCKED: target {args.target} is not binary in {data_path}")
        return 1
    X = frame[FEATURES].copy()

    variants = list(select_variants(tuple(f for f in args.family if f != "all"), tuple(args.variant)))
    if args.smoke and not args.variant:
        names = set(SMOKE_VARIANTS) & {v.name for v in variants}
        variants = [variant for variant in variants if variant.name in names] or variants[:4]
    if not variants:
        print("BLOCKED: no variants selected")
        return 1

    out = Path(args.out)
    for sub in ("trials", "predictions", "models"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for stale in (out / "predictions").glob("*.npz"):
        if not args.no_predictions:
            stale.unlink()
    jsonl_path = out / "trials.jsonl"

    existing_trial_ids: set[str] = set()
    if jsonl_path.exists() and jsonl_path.stat().st_size > 0:
        try:
            with jsonl_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        try:
                            rec = json.loads(line)
                            tid = rec.get("trial_id")
                            if tid:
                                existing_trial_ids.add(tid)
                        except json.JSONDecodeError:
                            pass
        except Exception:
            pass
    if not existing_trial_ids:
        for trial_file in (out / "trials").glob("*.json"):
            tid = trial_file.stem
            if tid:
                existing_trial_ids.add(tid)

    if not jsonl_path.exists():
        jsonl_path.write_text("", encoding="utf-8")

    if args.seeds:
        seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    else:
        seeds = [args.seed]
    if not seeds:
        print("BLOCKED: no seeds parsed from --seeds")
        return 1

    manifest: dict[str, Any] = {
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "data": str(data_path),
        "data_sha256": sha256_file(data_path),
        "rows": int(len(frame)),
        "columns": list(FEATURES),
        "target": args.target,
        "seed": seeds[0],
        "seeds": seeds,
        "folds": folds,
        "smoke": bool(args.smoke),
        "variants": [variant.name for variant in variants],
        "max_trials": args.max_trials,
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    (out / "matrix_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    records: list[dict[str, Any]] = []
    model_artifacts: dict[str, Any] = manifest.setdefault("model_artifacts", {})
    trial_budget = args.max_trials
    representations = args.representation or ["raw"]
    manifest["representations"] = representations
    manifest["grouped"] = bool(args.grouped)
    groups = group_key(frame) if args.grouped else None
    for seed in seeds:
        if args.grouped:
            splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
            fold_indices = list(splitter.split(X, y, groups))
        else:
            splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            fold_indices = list(splitter.split(X, y))
        for variant in variants:
            missing = missing_dependencies(variant)
            if missing:
                record = {
                    "trial_id": f"{variant.name}__seed{seed}__skipped",
                    "variant": variant.name,
                    "family": variant.family,
                    "preprocessing": variant.preprocessing,
                    "description": variant.description,
                    "seed": seed,
                    "fold": -1,
                    "n_train": 0,
                    "n_val": 0,
                    "status": "skipped",
                    "error": f"missing package(s): {', '.join(missing)}",
                    "metrics": None,
                    "wall_s": 0.0,
                    "artifacts": {},
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                }
                records.append(record)
                append_jsonl(jsonl_path, record)
                print(f"SKIP {variant.name}: {record['error']}")
                continue
            for representation in representations:
                for fold, (train_idx, val_idx) in enumerate(fold_indices):
                    if trial_budget is not None and len(records) >= trial_budget:
                        break
                    trial_id = f"{variant.name}__seed{seed}__fold{fold}" if representation == "raw" else f"{variant.name}__{representation}__seed{seed}__fold{fold}"
                    if trial_id in existing_trial_ids:
                        print(f"SKIP {trial_id}: already exists")
                        continue
                    record = run_fold(
                        variant,
                        representation,
                        seed,
                        fold,
                        X.iloc[train_idx],
                        y[train_idx],
                        X.iloc[val_idx],
                        y[val_idx],
                        out,
                        args.save_models,
                        not args.no_predictions,
                    )
                    records.append(record)
                    append_jsonl(jsonl_path, record)
                    model_rel = record["artifacts"].get("model")
                    if model_rel:
                        model_file = Path(model_rel)
                        model_artifacts[record["trial_id"]] = {
                            "variant": variant.name,
                            "representation": representation,
                            "seed": seed,
                            "fold": fold,
                            "path": model_rel,
                            "size_bytes": int(model_file.stat().st_size) if model_file.exists() else None,
                        }
                    metrics = record["metrics"] or {}
                    print(
                        f"{record['status'].upper():7} {record['trial_id']:52} "
                        f"roc_auc={metrics.get('roc_auc', float('nan')):.4f} wall={record['wall_s']:.2f}s"
                    )
                    if record["status"] == "failed":
                        print(f"  error: {record['error']}")
                if trial_budget is not None and len(records) >= trial_budget:
                    break
            if trial_budget is not None and len(records) >= trial_budget:
                break
        if trial_budget is not None and len(records) >= trial_budget:
            break

    write_metrics_table(records, out / "last_run_metrics.md")
    manifest["status"] = "complete"
    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    manifest["trials"] = len(records)
    manifest["succeeded"] = sum(1 for record in records if record["status"] == "ok")
    manifest["failed"] = sum(1 for record in records if record["status"] == "failed")
    manifest["skipped"] = sum(1 for record in records if record["status"] == "skipped")
    (out / "matrix_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"trials={len(records)} ok={manifest['succeeded']} failed={manifest['failed']} skipped={manifest['skipped']}")
    print(f"metrics table -> {out / 'last_run_metrics.md'}")
    if manifest["succeeded"] == 0:
        print("BLOCKED: no successful trials; see trials.jsonl for exact errors")
        return 1
    return 0


TUNE_BASE_VARIANTS = {
    "histgb": "histgb_plain",
    "lgbm": "lgbm_baseline",
    "xgb": "xgb_baseline",
    "catboost": "catboost_baseline",
    "svm": "svm_rbf_baseline",
}


def suggest_params(family: str, trial: Any) -> dict[str, Any]:
    if family == "histgb":
        return {
            "model__max_iter": trial.suggest_int("max_iter", 120, 600),
            "model__learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "model__max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 7, 63),
            "model__max_depth": trial.suggest_int("max_depth", 3, 12),
            "model__min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 80),
            "model__l2_regularization": trial.suggest_float("l2_regularization", 1e-4, 5.0, log=True),
            "model__max_bins": trial.suggest_int("max_bins", 160, 256),
        }
    if family == "lgbm":
        return {
            "model__n_estimators": trial.suggest_int("n_estimators", 100, 1200),
            "model__learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "model__num_leaves": trial.suggest_int("num_leaves", 7, 127),
            "model__min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "model__subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "model__colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "model__reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "model__reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if family == "xgb":
        return {
            "model__n_estimators": trial.suggest_int("n_estimators", 100, 1200),
            "model__max_depth": trial.suggest_int("max_depth", 2, 10),
            "model__learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "model__subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "model__colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "model__min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "model__reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "model__scale_pos_weight": trial.suggest_float("scale_pos_weight", 0.5, 4.0),
        }
    if family == "catboost":
        return {
            "model__iterations": trial.suggest_int("iterations", 200, 1200),
            "model__depth": trial.suggest_int("depth", 4, 10),
            "model__learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "model__l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.5, 20.0, log=True),
        }
    if family == "svm":
        return {
            "model__C": trial.suggest_float("C", 0.01, 100.0, log=True),
            "model__gamma": trial.suggest_float("gamma", 1e-4, 1.0, log=True),
        }
    raise ValueError(f"unknown tuning family: {family}")


def cmd_tune(args) -> int:
    import optuna
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_score

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"BLOCKED: development CSV not found: {data_path}")
        return 1
    frame = pd.read_csv(data_path)
    missing = [column for column in FEATURES + [args.target] if column not in frame.columns]
    if missing:
        print(f"BLOCKED: columns missing from {data_path}: {missing}")
        return 1
    leaked = sorted(set(FEATURES) & BANNED_COLUMNS)
    if leaked or args.target in FEATURES:
        print(f"BLOCKED: leakage firewall violation: {leaked or [args.target]}")
        return 1

    X = frame[FEATURES].copy()
    y = frame[args.target].to_numpy(dtype=int)
    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    families = args.family or ["histgb"]

    for family in families:
        base = build_pipeline(TUNE_BASE_VARIANTS[family], seed=args.seed)

        def objective(trial, base=base, family=family):
            params = suggest_params(family, trial)
            if family == "lgbm":
                params["model__subsample_freq"] = 1
            estimator = clone(base).set_params(**params)
            scores = cross_val_score(estimator, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
            return float(np.mean(scores))

        started = time.perf_counter()
        json_path = out / f"{family}_optuna_search.json"

        def persist(study, trial=None):
            completed = [t for t in study.trials if t.value is not None]
            if not completed:
                return
            ranked = sorted(completed, key=lambda t: -t.value)
            payload = {
                "engine": "optuna",
                "sampler": "TPESampler",
                "family": family,
                "base_variant": TUNE_BASE_VARIANTS[family],
                "scoring": "roc_auc",
                "folds": args.folds,
                "seed": args.seed,
                "n_trials": args.trials,
                "rows": int(len(frame)),
                "elapsed_s": round(time.perf_counter() - started, 2),
                "best_value": float(ranked[0].value),
                "best_params": ranked[0].params,
                "top10": [
                    {"rank": rank, "value": float(t.value), "params": t.params}
                    for rank, t in enumerate(ranked[:10], start=1)
                ],
                "trials": [
                    {"number": t.number, "value": t.value, "state": str(t.state), "params": t.params}
                    for t in study.trials
                ],
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }
            json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.seed))
        study.optimize(objective, n_trials=args.trials, callbacks=[persist])
        persist(study)
        elapsed = time.perf_counter() - started

        completed = [trial for trial in study.trials if trial.value is not None]
        ranked = sorted(completed, key=lambda trial: -trial.value)
        if not ranked:
            print(f"BLOCKED: no completed trials for {family}")
            return 1

        print(f"== {family} (base {TUNE_BASE_VARIANTS[family]}) ==")
        print(f"rows={len(frame)} folds={args.folds} trials={len(completed)} elapsed={elapsed:.1f}s")
        print(f"best_cv_roc_auc={ranked[0].value:.4f} params={ranked[0].params}")
        print(f"json -> {json_path}")
    return 0


def load_trials(results: Path) -> list[dict[str, Any]]:
    path = results / "trials.jsonl"
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def best_variant(records: list[dict[str, Any]]) -> str:
    by_variant: dict[str, list[float]] = {}
    for record in records:
        if record.get("status") == "ok" and isinstance(record.get("metrics"), dict):
            by_variant.setdefault(record["variant"], []).append(float(record["metrics"]["roc_auc"]))
    if not by_variant:
        raise SystemExit("BLOCKED: no successful trials in trials.jsonl")
    return max(by_variant.items(), key=lambda item: statistics.fmean(item[1]))[0]


def load_predictions(results: Path, variant: str, seed: int):
    pattern = f"{variant}__seed{seed}__fold*.npz"
    files = sorted((results / "predictions").glob(pattern))
    if not files:
        raise SystemExit(f"BLOCKED: no prediction files matching {pattern} in {results / 'predictions'}")
    y_parts = []
    p_parts = []
    for path in files:
        with np.load(path) as data:
            y_parts.append(data["y_true"])
            p_parts.append(data["proba"])
    return np.concatenate(y_parts), np.concatenate(p_parts), len(files)


def sweep(y_true: np.ndarray, proba: np.ndarray, thresholds: list[float], bookings: int) -> list[dict[str, Any]]:
    scale = bookings / len(y_true)
    positives = int(y_true.sum())
    rows = []
    for threshold in thresholds:
        pred = (proba >= threshold).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "threshold": threshold,
                "predicted_positive_rate": float(pred.mean()),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "caught_per_10k": round(tp * scale, 1),
                "missed_per_10k": round(fn * scale, 1),
                "false_alarms_per_10k": round(fp * scale, 1),
                "flagged_per_10k": round((tp + fp) * scale, 1),
                "actual_cancellations_per_10k": round(positives * scale, 1),
            }
        )
    return rows


def render_markdown(variant: str, seed: int, folds: int, rows: list[dict[str, Any]], bookings: int, y_true: np.ndarray) -> str:
    lines = [
        "# Decision threshold sweep (development data only)",
        "",
        f"Variant `{variant}`, seed {seed}, {folds} out-of-fold prediction sets covering all {len(y_true)} development rows.",
        f"Business view scales the development confusion matrix to {bookings:,} bookings "
        f"(base cancellation rate {y_true.mean():.4f}, i.e. {rows[0]['actual_cancellations_per_10k']:.0f} cancellations per {bookings:,}).",
        "",
        "| threshold | precision | recall | F1 | flagged / 10k | caught / 10k | missed / 10k | false alarms / 10k |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['threshold']:.1f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | "
            f"{row['flagged_per_10k']:.0f} | {row['caught_per_10k']:.0f} | {row['missed_per_10k']:.0f} | "
            f"{row['false_alarms_per_10k']:.0f} |"
        )
    lines.append("")
    return "\n".join(lines)


def cmd_sweep(args) -> int:
    results = Path(args.results)
    records = load_trials(results)
    thresholds = [float(value) for value in args.thresholds.split(",") if value.strip()]
    variants = args.variant or [best_variant(records)]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "results_dir": str(results),
        "seed": args.seed,
        "thresholds": thresholds,
        "bookings": args.bookings,
        "variants": {},
    }
    sections = []
    for variant in variants:
        y_true, proba, folds = load_predictions(results, variant, args.seed)
        rows = sweep(y_true, proba, thresholds, args.bookings)
        payload["variants"][variant] = {"folds": folds, "rows": int(len(y_true)), "table": rows}
        sections.append(render_markdown(variant, args.seed, folds, rows, args.bookings, y_true))
        print(f"== {variant} (folds={folds}, rows={len(y_true)}) ==")
        print(f"{'thr':>4} {'prec':>7} {'recall':>7} {'f1':>7} {'caught':>8} {'missed':>8} {'false':>8}")
        for row in rows:
            print(
                f"{row['threshold']:>4.1f} {row['precision']:>7.4f} {row['recall']:>7.4f} {row['f1']:>7.4f} "
                f"{row['caught_per_10k']:>8.0f} {row['missed_per_10k']:>8.0f} {row['false_alarms_per_10k']:>8.0f}"
            )

    markdown_path = out / "threshold_sweep.md"
    json_path = out / "threshold_sweep.json"
    markdown_path.write_text("\n".join(sections), encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"markdown -> {markdown_path}")
    print(f"json     -> {json_path}")
    return 0


def load_leader(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"leaderboard not found: {path}; run report.py first")
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") == "OK":
                return row
    raise RuntimeError("no OK-ranked variant in leaderboard; only a complete variant may be audited")


def save_curves(y_true: np.ndarray, proba: np.ndarray, out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    artifacts = []
    fpr, tpr, _ = roc_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label="model")
    ax.plot([0, 1], [0, 1], linestyle="--", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Holdout ROC")
    ax.legend()
    roc_path = out / "holdout_roc.png"
    fig.savefig(roc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(str(roc_path))

    precision, recall, _ = precision_recall_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(recall, precision, label="model")
    ax.axhline(y_true.mean(), linestyle="--", label="prevalence")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Holdout PR")
    ax.legend()
    pr_path = out / "holdout_pr.png"
    fig.savefig(pr_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(str(pr_path))
    return artifacts


def cmd_audit(args) -> int:
    if not args.confirm_final:
        print("REFUSED: final holdout audit requires --confirm-final. Selection must be finished first.")
        return 2

    out = Path(args.results)
    audit_dir = out / "final_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    dev_path = Path(args.data)
    holdout_path = Path(args.holdout)
    lock_path = Path(args.lock)
    for path in (dev_path, holdout_path, lock_path, out / "leaderboard.csv"):
        if not path.exists():
            print(f"BLOCKED: required file missing: {path}")
            return 1

    for path in (dev_path, holdout_path):
        frame_columns = pd.read_csv(path, nrows=0).columns
        leaked = sorted(set(FEATURES) & BANNED_COLUMNS)
        if leaked:
            print(f"BLOCKED: leakage firewall violation in selected features for {path}: {leaked}")
            return 1
        missing = [column for column in FEATURES + [args.target] if column not in frame_columns]
        if missing:
            print(f"BLOCKED: columns missing from {path}: {missing}")
            return 1

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    current_hash = sha256_file(holdout_path)
    expected_hash = str(lock.get("holdout_sha256", ""))
    if lock.get("status") != "LOCKED" or current_hash != expected_hash:
        print(f"BLOCKED: holdout lock mismatch (expected {expected_hash[:12]}, found {current_hash[:12]})")
        return 1

    leader = load_leader(out / "leaderboard.csv")
    variant = str(leader["variant"])
    dev = pd.read_csv(dev_path)
    holdout = pd.read_csv(holdout_path)
    y_dev = dev[args.target].to_numpy(dtype=int)
    y_hold = holdout[args.target].to_numpy(dtype=int)
    X_dev = dev[FEATURES].copy()
    X_hold = holdout[FEATURES].copy()

    from sklearn.inspection import permutation_importance
    from sklearn.metrics import classification_report, confusion_matrix

    pipeline = build_pipeline(variant, seed=args.seed)
    pipeline.fit(X_dev, y_dev)
    proba = pipeline.predict_proba(X_hold)[:, 1]
    metrics = compute_metrics(y_hold, proba)
    matrix = confusion_matrix(y_hold, (proba >= 0.5).astype(int), labels=[0, 1])
    report = classification_report(y_hold, (proba >= 0.5).astype(int), output_dict=True, zero_division=0)
    artifacts = save_curves(y_hold, proba, audit_dir)

    importance = permutation_importance(
        pipeline,
        X_hold,
        y_hold,
        scoring="roc_auc",
        n_repeats=max(1, args.n_repeats),
        random_state=args.seed,
        n_jobs=1,
    )
    importance_rows = []
    for index, feature in enumerate(FEATURES):
        importance_rows.append(
            {
                "feature": feature,
                "importance_mean": float(importance.importances_mean[index]),
                "importance_std": float(importance.importances_std[index]),
            }
        )
    importance_rows.sort(key=lambda row: row["importance_mean"], reverse=True)
    importance_path = audit_dir / "permutation_importance.csv"
    with importance_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("feature", "importance_mean", "importance_std"))
        writer.writeheader()
        writer.writerows(importance_rows)
    artifacts.append(str(importance_path))

    audit = {
        "status": "final_audit_complete",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "confirm_final": True,
        "variant": variant,
        "leaderboard_roc_auc_mean": leader.get("roc_auc_mean"),
        "seed": args.seed,
        "threshold": 0.5,
        "dev_rows": int(len(dev)),
        "holdout_rows": int(len(holdout)),
        "dev_sha256": sha256_file(dev_path),
        "holdout_sha256": current_hash,
        "lock_verified": True,
        "metrics": metrics,
        "confusion_matrix": {
            "tn": int(matrix[0][0]),
            "fp": int(matrix[0][1]),
            "fn": int(matrix[1][0]),
            "tp": int(matrix[1][1]),
        },
        "classification_report": report,
        "top_permutation_importance": importance_rows[:10],
        "artifacts": artifacts,
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    audit_path = audit_dir / "final_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({key: audit[key] for key in ("status", "variant", "metrics", "confusion_matrix", "lock_verified")}, indent=2))
    print(f"audit -> {audit_path}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="run.py", description="Matrix, tuning, sweep and final holdout audit.")
    sub = parser.add_subparsers(dest="command", required=True)

    families = sorted({v.family for v in select_variants()})

    p = sub.add_parser("matrix", help="Run the model x preprocessing x fold matrix on development data.")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--target", default=TARGET)
    p.add_argument("--folds", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", default=None)
    p.add_argument("--sample", type=int, default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--family", action="append", choices=families + ["all"], default=[])
    p.add_argument("--variant", action="append", default=[])
    p.add_argument("--representation", action="append", choices=list(REPRESENTATIONS), default=[], help="Projection after preprocessing; repeatable. Default: raw.")
    p.add_argument("--grouped", action="store_true", help="Group folds by booking identity (use on the no-dedup dataset).")
    p.add_argument("--max-trials", type=int, default=None)
    p.add_argument("--save-models", action="store_true")
    p.add_argument("--no-predictions", action="store_true")
    p.set_defaults(func=cmd_matrix)

    p = sub.add_parser("tune", help="Optuna (TPE) hyperparameter search per model family.")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(DEFAULT_TUNE_OUT))
    p.add_argument("--target", default=TARGET)
    p.add_argument("--family", action="append", choices=list(TUNE_BASE_VARIANTS), default=[])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trials", type=int, default=60)
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("sweep", help="Decision-threshold sweep over out-of-fold predictions.")
    p.add_argument("--results", default=str(DEFAULT_SWEEP_OUT))
    p.add_argument("--variant", action="append", default=[])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--thresholds", default="0.3,0.4,0.5,0.6,0.7")
    p.add_argument("--bookings", type=int, default=10000)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("audit", help="Single final holdout audit. Requires --confirm-final.")
    p.add_argument("--confirm-final", action="store_true")
    p.add_argument("--results", default=str(DEFAULT_OUT))
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--holdout", default=str(DEFAULT_HOLDOUT))
    p.add_argument("--lock", default=str(DEFAULT_LOCK))
    p.add_argument("--target", default=TARGET)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-repeats", type=int, default=5)
    p.set_defaults(func=cmd_audit)

    args = parser.parse_args(argv)
    if getattr(args, "out", None) is None and args.command == "sweep":
        args.out = str(DEFAULT_SWEEP_OUT)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
```

## classification/report.py

reporting: leaderboard, compare-all harness, PCA/LDA study

```python
"""Reporting: leaderboard, compare-all harness and the PCA/LDA study.

One CLI for every results view:
    python classification/report.py leaderboard --results classification/experiments/results
    python classification/report.py compare --metric roc_auc
    python classification/report.py dimreduce --data data/processed/train.csv

Dev and holdout scores are always reported separately, never mixed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.data import sha256_file
from classification.models import BANNED_COLUMNS, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET

RESULTS = ROOT / "classification" / "experiments" / "results"
DEFAULT_DIMREDUCE_OUT = ROOT / "results" / "dimreduce"

# ---------------------------------------------------------------------------
# Leaderboard
# ---------------------------------------------------------------------------

METRICS = ("roc_auc", "pr_auc", "f1", "brier", "log_loss", "accuracy", "precision", "recall")
COLUMNS = (
    "rank",
    "variant",
    "family",
    "preprocessing",
    "status",
    "folds_ok",
    "folds_failed",
    "folds_skipped",
    "roc_auc_mean",
    "roc_auc_std",
    "pr_auc_mean",
    "f1_mean",
    "brier_mean",
    "log_loss_mean",
    "wall_s_mean",
    "seed",
)


def load_trials_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            records.append({"variant": "UNPARSEABLE", "status": "failed", "error": line[:200]})
    return records


def fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "-"
        return f"{value:.4f}"
    return str(value)


def aggregate_leaderboard(records: list[dict[str, Any]], manifest: dict[str, Any]) -> list[dict[str, Any]]:
    expected = int(manifest.get("folds", 3))
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_variant.setdefault(str(record.get("variant", "UNKNOWN")), []).append(record)
    for name in manifest.get("variants", []):
        by_variant.setdefault(name, [])

    rows = []
    for name, entries in by_variant.items():
        ok = [entry for entry in entries if entry.get("status") == "ok"]
        failed = [entry for entry in entries if entry.get("status") == "failed"]
        skipped = [entry for entry in entries if entry.get("status") == "skipped"]
        if not entries:
            status = "MISSING"
        elif skipped and not ok and not failed:
            status = "SKIPPED"
        elif ok and not failed and len(ok) >= expected:
            status = "OK"
        else:
            status = "INCOMPLETE"
        sample = entries[0]
        row: dict[str, Any] = {
            "variant": name,
            "family": sample.get("family", "-"),
            "preprocessing": sample.get("preprocessing", "-"),
            "status": status,
            "folds_ok": len(ok),
            "folds_failed": len(failed),
            "folds_skipped": len(skipped),
            "seed": sample.get("seed", manifest.get("seed", "-")),
        }
        for metric in METRICS:
            values = [
                float(entry["metrics"][metric])
                for entry in ok
                if isinstance(entry.get("metrics"), dict) and metric in entry["metrics"]
            ]
            row[f"{metric}_mean"] = statistics.fmean(values) if values else None
            row[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        walls = [float(entry["wall_s"]) for entry in entries if entry.get("wall_s") is not None]
        row["wall_s_mean"] = statistics.fmean(walls) if walls else None
        rows.append(row)

    def key(row: dict[str, Any]) -> tuple[int, float]:
        if row["status"] == "OK":
            return (0, -(row["roc_auc_mean"] or 0.0))
        if row["status"] == "INCOMPLETE":
            return (1, -(row["roc_auc_mean"] or 0.0))
        return (2, 0.0)

    rows.sort(key=key)
    for index, row in enumerate(rows, start=1):
        row["rank"] = index
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], columns: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: fmt(row.get(column)) for column in columns})


def write_leaderboard_markdown(path: Path, rows: list[dict[str, Any]], records: list[dict[str, Any]], manifest: dict[str, Any]) -> None:
    lines = [
        "# Experiment leaderboard",
        "",
        f"Source: `trials.jsonl` ({(manifest.get('rows', '?'))} development rows, "
        f"{manifest.get('folds', '?')} stratified folds, seed {manifest.get('seed', '?')}, "
        f"smoke={manifest.get('smoke', False)}).",
        "",
        "Ranked by mean fold ROC-AUC. Complete variants are ranked first; "
        "INCOMPLETE / SKIPPED / MISSING variants are flagged, not hidden.",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "| " + " | ".join("---" for _ in COLUMNS) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(column)) for column in COLUMNS) + " |")

    lines.extend(["", "## Flagged trials", ""])
    flagged = [record for record in records if record.get("status") != "ok"]
    missing_rows = [row for row in rows if row["status"] == "MISSING"]
    for row in missing_rows:
        lines.append(f"- MISSING variant `{row['variant']}`: no trial records at all.")
    if not flagged and not missing_rows:
        lines.append("- None. Every recorded trial succeeded.")
    for record in flagged:
        lines.append(
            f"- {record.get('status', 'UNKNOWN').upper()} `{record.get('trial_id', '?')}`: "
            f"{str(record.get('error', 'no error recorded'))[:300]}"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def cmd_leaderboard(args) -> int:
    out = Path(args.results)
    jsonl_path = out / "trials.jsonl"
    manifest_path = out / "matrix_manifest.json"
    records = load_trials_jsonl(jsonl_path)
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not records and not manifest:
        print(f"BLOCKED: no results found in {out}; run run.py matrix first")
        return 1

    rows = aggregate_leaderboard(records, manifest)
    write_csv(out / "leaderboard.csv", rows, COLUMNS)
    write_leaderboard_markdown(out / "leaderboard.md", rows, records, manifest)
    failure_columns = ("trial_id", "variant", "family", "fold", "status", "error", "wall_s")
    flagged = [record for record in records if record.get("status") != "ok"]
    write_csv(out / "failures.csv", flagged, failure_columns)

    print(f"ranked {len(rows)} variants from {len(records)} trial records")
    for row in rows[: args.top]:
        print(
            f"{row['rank']:>2} {row['variant']:30} {row['status']:11} "
            f"roc_auc={fmt(row['roc_auc_mean'])} pr_auc={fmt(row['pr_auc_mean'])} "
            f"f1={fmt(row['f1_mean'])} brier={fmt(row['brier_mean'])} log_loss={fmt(row['log_loss_mean'])}"
        )
    print(f"markdown -> {out / 'leaderboard.md'}")
    print(f"csv      -> {out / 'leaderboard.csv'}")
    print(f"flagged  -> {out / 'failures.csv'} ({len(flagged)} trials)")
    return 0


# ---------------------------------------------------------------------------
# Compare-all harness
# ---------------------------------------------------------------------------

PRIMARY = RESULTS
OUT_DIR = PRIMARY / "compare"

METRIC_CHOICES = ("roc_auc", "pr_auc", "f1", "brier", "log_loss")
HIGHER_IS_BETTER = {"roc_auc": True, "pr_auc": True, "f1": True, "brier": False, "log_loss": False}
ALL_METRICS = ("roc_auc", "pr_auc", "f1", "brier", "log_loss")
STATUS_RANK = {"OK": 0, "INCOMPLETE": 1, "FAILED": 2, "SKIPPED": 3, "MISSING": 4}
COMPARE_COLUMNS = (
    "rank",
    "variant",
    "family",
    "preprocessing",
    "split",
    "status",
    "folds_ok",
    "folds_failed",
    "folds_skipped",
    "roc_auc_mean",
    "roc_auc_std",
    "pr_auc_mean",
    "f1_mean",
    "brier_mean",
    "log_loss_mean",
    "wall_s_mean",
    "seed",
    "models_present",
    "models_total",
)


def resolve_default_dirs() -> list[Path]:
    candidates: list[Path] = [PRIMARY]
    for candidate in (ROOT / "results" / "broad", ROOT / "results" / "verify"):
        if candidate.exists():
            candidates.append(candidate)
    if PRIMARY.exists():
        for child in sorted(PRIMARY.iterdir()):
            if child.is_dir() and (child / "trials.jsonl").exists() and child not in candidates:
                candidates.append(child)
    seen: set[Path] = set()
    resolved: list[Path] = []
    for candidate in candidates:
        key = candidate.resolve()
        if key not in seen:
            seen.add(key)
            resolved.append(candidate)
    return resolved


def load_jsonl_tolerant(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    if not path.exists():
        return [], None
    last_error: str | None = None
    for attempt in range(2):
        try:
            text = path.read_text(encoding="utf-8")
            records: list[dict[str, Any]] = []
            for line in text.splitlines():
                if not line.strip():
                    continue
                records.append(json.loads(line))
            return records, None
        except json.JSONDecodeError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt == 0:
                time.sleep(0.2)
    return [], last_error


def normalize(record: dict[str, Any]) -> dict[str, Any]:
    variant = record.get("variant")
    trial_id = record.get("trial_id")
    if not variant and trial_id:
        variant = str(trial_id).split("__")[0]
    if not trial_id and variant is not None:
        trial_id = f"{variant}__seed{record.get('seed', '?')}__fold{record.get('fold', '?')}"
    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        metrics = {}
    status = str(record.get("status", "failed")).lower()
    wall = record.get("wall_s")
    return {
        "trial_id": str(trial_id) if trial_id is not None else "UNKNOWN",
        "variant": str(variant) if variant is not None else "UNKNOWN",
        "family": str(record.get("family", "-")),
        "preprocessing": str(record.get("preprocessing", "-")),
        "seed": record.get("seed"),
        "fold": record.get("fold"),
        "status": status,
        "metrics": metrics,
        "wall_s": float(wall) if isinstance(wall, (int, float)) else None,
        "error": record.get("error"),
    }


def variant_status(entries: list[dict[str, Any]]) -> str:
    if not entries:
        return "MISSING"
    ok = [entry for entry in entries if entry["status"] == "ok"]
    failed = [entry for entry in entries if entry["status"] == "failed"]
    skipped = [entry for entry in entries if entry["status"] == "skipped"]
    if ok and not failed and not skipped:
        return "OK"
    if ok:
        return "INCOMPLETE"
    if failed:
        return "FAILED"
    return "SKIPPED"


def mean_std(values: list[float]) -> tuple[float | None, float]:
    if not values:
        return None, 0.0
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def model_artifact(source: Path, trial_id: str) -> tuple[bool, int | None]:
    for base in (source, PRIMARY):
        candidate = base / "models" / f"{trial_id}.joblib"
        if candidate.exists():
            return True, candidate.stat().st_size
    return False, None


def aggregate_compare(records: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_variant.setdefault(record["variant"], []).append(record)

    rows: list[dict[str, Any]] = []
    for name, entries in by_variant.items():
        ok = [entry for entry in entries if entry["status"] == "ok"]
        failed = [entry for entry in entries if entry["status"] == "failed"]
        skipped = [entry for entry in entries if entry["status"] == "skipped"]
        sample = entries[0]
        row: dict[str, Any] = {
            "variant": name,
            "family": sample["family"],
            "preprocessing": sample["preprocessing"],
            "split": "dev",
            "status": variant_status(entries),
            "folds_ok": len(ok),
            "folds_failed": len(failed),
            "folds_skipped": len(skipped),
            "seed": sample["seed"] if sample["seed"] is not None else "-",
        }
        for name_metric in ALL_METRICS:
            values = [
                float(entry["metrics"][name_metric])
                for entry in ok
                if name_metric in entry["metrics"] and entry["metrics"][name_metric] is not None
            ]
            mean, std = mean_std(values)
            row[f"{name_metric}_mean"] = mean
            row[f"{name_metric}_std"] = std
        walls = [entry["wall_s"] for entry in entries if entry["wall_s"] is not None]
        row["wall_s_mean"] = statistics.fmean(walls) if walls else None
        present = 0
        for entry in entries:
            exists, _ = model_artifact(entry["source"], entry["trial_id"])
            if exists:
                present += 1
        row["models_present"] = present
        row["models_total"] = len(entries)
        row["_trials"] = entries
        rows.append(row)
    return rows


def sort_rows(rows: list[dict[str, Any]], metric: str) -> None:
    higher = HIGHER_IS_BETTER[metric]

    def key(row: dict[str, Any]) -> tuple[Any, ...]:
        mean = row[f"{metric}_mean"]
        std = row[f"{metric}_std"]
        wall = row["wall_s_mean"] if row["wall_s_mean"] is not None else math.inf
        if mean is None:
            metric_key = math.inf
        else:
            metric_key = -mean if higher else mean
        return (STATUS_RANK.get(row["status"], 9), metric_key, std, wall, row["variant"])

    rows.sort(key=key)
    for index, row in enumerate(rows, start=1):
        row["rank"] = index if row["status"] == "OK" else None


def holdout_rows(audit: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not audit:
        return []
    metrics = audit.get("metrics")
    if not isinstance(metrics, dict):
        return []
    row: dict[str, Any] = {
        "rank": None,
        "variant": str(audit.get("variant", "UNKNOWN")),
        "family": "holdout",
        "preprocessing": "-",
        "split": "holdout",
        "status": "OK",
        "folds_ok": 1,
        "folds_failed": 0,
        "folds_skipped": 0,
        "wall_s_mean": None,
        "seed": audit.get("seed", "-"),
        "models_present": 0,
        "models_total": 0,
    }
    for name_metric in ALL_METRICS:
        value = metrics.get(name_metric)
        row[f"{name_metric}_mean"] = float(value) if isinstance(value, (int, float)) else None
        row[f"{name_metric}_std"] = 0.0
    return [row]


def load_holdout(dirs: list[Path]) -> dict[str, Any] | None:
    for directory in dirs:
        candidate = directory / "final_audit" / "final_audit.json"
        if candidate.exists():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None
    return None


def write_compare_markdown(
    path: Path,
    rows: list[dict[str, Any]],
    holdout: list[dict[str, Any]],
    metric: str,
    top: int,
    include_skipped: bool,
) -> None:
    higher = HIGHER_IS_BETTER[metric]
    direction = "higher is better" if higher else "lower is better"
    lines = [
        "# Compare-all leaderboard",
        "",
        f"Ranking metric: `{metric}` ({direction}); ties broken by lower standard deviation, then wall time.",
        "Dev and holdout scores are reported separately and never combined into one score.",
        "",
        "## Dev leaderboard",
        "",
        "| " + " | ".join(COMPARE_COLUMNS) + " |",
        "| " + " | ".join("---" for _ in COMPARE_COLUMNS) + " |",
    ]
    ranked = [row for row in rows if row["status"] == "OK"]
    if include_skipped:
        table_rows = rows[: top] if top and top > 0 else rows
    else:
        table_rows = ranked[: top] if top and top > 0 else ranked
    for row in table_rows:
        lines.append("| " + " | ".join(fmt(row.get(column)) for column in COMPARE_COLUMNS) + " |")

    flagged = [row for row in rows if row["status"] != "OK"]
    lines.extend(["", "## Flagged variants", ""])
    if not flagged:
        lines.append("- None. Every variant is complete.")
    for row in flagged:
        trials = row.get("_trials", [])
        reasons = []
        for entry in trials:
            if entry["status"] != "ok":
                reasons.append(f"{entry['trial_id']}={entry['status']}" + (f" ({entry['error']})" if entry.get("error") else ""))
        detail = "; ".join(reasons) if reasons else "no successful folds"
        lines.append(
            f"- {row['status']} `{row['variant']}`: folds_ok={row['folds_ok']} "
            f"folds_failed={row['folds_failed']} folds_skipped={row['folds_skipped']}: {detail[:400]}"
        )

    lines.extend(["", "## Holdout audit", ""])
    if not holdout:
        lines.append("- No final_audit/final_audit.json found; holdout not scored.")
    for row in holdout:
        lines.append(
            f"- Holdout `{row['variant']}`: roc_auc={fmt(row['roc_auc_mean'])} "
            f"pr_auc={fmt(row['pr_auc_mean'])} f1={fmt(row['f1_mean'])} "
            f"brier={fmt(row['brier_mean'])} log_loss={fmt(row['log_loss_mean'])}"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_compare_readme(path: Path, metric: str, dirs: list[Path]) -> None:
    resolved = "\n".join(f"- `{directory}`" for directory in dirs)
    column_docs = "\n".join(
        f"- `{column}`: {description}"
        for column, description in (
            ("rank", "1-based rank among complete (OK) dev variants by the chosen metric; blank for flagged and holdout rows."),
            ("variant", "Model variant name from the trial registry."),
            ("family", "Model family (linear, bagging, boosting, calibration, deep)."),
            ("preprocessing", "Preprocessing branch used for the variant."),
            ("split", "`dev` for development-fold aggregates, `holdout` for the single final holdout audit."),
            ("status", "OK, INCOMPLETE, FAILED, SKIPPED, or MISSING. Flagged statuses are never dropped."),
            ("folds_ok", "Number of successful development folds."),
            ("folds_failed", "Number of failed development folds."),
            ("folds_skipped", "Number of skipped development folds (missing dependency)."),
            ("roc_auc_mean", "Mean fold ROC-AUC (dev) or holdout ROC-AUC."),
            ("roc_auc_std", "Standard deviation of fold ROC-AUC."),
            ("pr_auc_mean", "Mean fold PR-AUC (average precision)."),
            ("f1_mean", "Mean fold F1 at threshold 0.5."),
            ("brier_mean", "Mean fold Brier score (lower is better)."),
            ("log_loss_mean", "Mean fold log loss (lower is better)."),
            ("wall_s_mean", "Mean per-trial wall time in seconds."),
            ("seed", "Split/estimator seed for the variant."),
            ("models_present", "Trials for the variant with a saved results/models/<trial_id>.joblib artifact."),
            ("models_total", "Total trials aggregated for the variant."),
        )
    )
    text = f"""# Compare-all harness

Single comparison surface across every results directory. Ranking metric: `{metric}`.
Dev and holdout scores are kept in separate rows and never averaged together.

## Exact commands

```sh
python classification/report.py compare
python classification/report.py compare --metric pr_auc --top 10
python classification/report.py compare --results-dir classification/experiments/results --results-dir classification/experiments/results/broad --json
python classification/report.py compare --include-skipped
python -m pytest classification/tests -q
```

## Default results directories

{resolved}

Any directory containing a `trials.jsonl` is loaded. Duplicate trial ids are deduped with the
earliest directory winning. A `trials.jsonl` that is mid-write is retried once, then reported as
unreadable instead of aborting the comparison.

## Outputs

- `leaderboard.csv` - every dev variant plus a separate holdout row.
- `leaderboard.md` - ranked dev table, flagged variants, and holdout audit.
- `summary.json` - machine-readable counts, per-variant detail, per-trial model artifacts, top 3.
- `plots/roc_auc_ranking.png` - ROC-AUC ranking bar chart.
- `plots/metric_heatmap.png` - metric heatmap by variant.
- `plots/walltime_vs_score.png` - wall time versus score scatter.
- `README.md` - this file.

## Column definitions

{column_docs}
"""
    path.write_text(text, encoding="utf-8")


def plot_ranking(path: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    complete = [row for row in rows if row["status"] == "OK" and row["roc_auc_mean"] is not None]
    complete.sort(key=lambda row: row["roc_auc_mean"])
    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(complete) + 1)))
    if complete:
        names = [row["variant"] for row in complete]
        values = [row["roc_auc_mean"] for row in complete]
        ax.barh(names, values, color="#4c72b0")
        ax.set_xlabel("Mean fold ROC-AUC")
        ax.set_title("ROC-AUC ranking (dev)")
        ax.set_xlim(min(values) - 0.02 if values else 0, 1.0)
    else:
        ax.text(0.5, 0.5, "No complete trials", ha="center", va="center")
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_heatmap(path: Path, rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    usable = [row for row in rows if any(row[f"{m}_mean"] is not None for m in ALL_METRICS)]
    fig, ax = plt.subplots(figsize=(7, max(3, 0.4 * len(usable) + 1)))
    if usable:
        matrix = np.zeros((len(usable), len(ALL_METRICS)))
        for i, row in enumerate(usable):
            for j, name_metric in enumerate(ALL_METRICS):
                value = row[f"{name_metric}_mean"]
                matrix[i, j] = value if value is not None else np.nan
        for j in range(len(ALL_METRICS)):
            column = matrix[:, j]
            finite = column[np.isfinite(column)]
            if finite.size and finite.max() > finite.min():
                low, high = finite.min(), finite.max()
                matrix[:, j] = (column - low) / (high - low)
        im = ax.imshow(matrix, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(ALL_METRICS)))
        ax.set_xticklabels(ALL_METRICS, rotation=45, ha="right")
        ax.set_yticks(range(len(usable)))
        ax.set_yticklabels([row["variant"] for row in usable])
        ax.set_title("Metric heatmap by variant (per-column normalized)")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    else:
        ax.text(0.5, 0.5, "No metric data", ha="center", va="center")
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_scatter(path: Path, rows: list[dict[str, Any]], metric: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = [
        row
        for row in rows
        if row["status"] == "OK" and row["wall_s_mean"] is not None and row[f"{metric}_mean"] is not None
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    if points:
        xs = [row["wall_s_mean"] for row in points]
        ys = [row[f"{metric}_mean"] for row in points]
        ax.scatter(xs, ys, color="#c44e52")
        for row in points:
            ax.annotate(row["variant"], (row["wall_s_mean"], row[f"{metric}_mean"]), fontsize=7)
        ax.set_xlabel("Mean wall time (s)")
        ax.set_ylabel(f"Mean {metric}")
        ax.set_title(f"Wall time vs {metric} (dev)")
    else:
        ax.text(0.5, 0.5, "No complete trials", ha="center", va="center")
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def build_summary(
    metric: str,
    dirs: list[Path],
    unreadable: list[str],
    total_records: int,
    duplicates: int,
    rows: list[dict[str, Any]],
    holdout: list[dict[str, Any]],
) -> dict[str, Any]:
    ranked = [row for row in rows if row["status"] == "OK"]
    top3 = [
        {
            "variant": row["variant"],
            "metric": metric,
            "mean": row[f"{metric}_mean"],
            "std": row[f"{metric}_std"],
            "wall_s_mean": row["wall_s_mean"],
        }
        for row in ranked[:3]
    ]
    variants = []
    for row in rows:
        variants.append(
            {
                "variant": row["variant"],
                "family": row["family"],
                "preprocessing": row["preprocessing"],
                "status": row["status"],
                "folds_ok": row["folds_ok"],
                "folds_failed": row["folds_failed"],
                "folds_skipped": row["folds_skipped"],
                f"{metric}_mean": row[f"{metric}_mean"],
                f"{metric}_std": row[f"{metric}_std"],
                "wall_s_mean": row["wall_s_mean"],
                "models_present": row["models_present"],
                "models_total": row["models_total"],
                "trials": [
                    {
                        "trial_id": entry["trial_id"],
                        "status": entry["status"],
                        "model_artifact": model_artifact(entry["source"], entry["trial_id"])[0],
                        "model_bytes": model_artifact(entry["source"], entry["trial_id"])[1],
                    }
                    for entry in row.get("_trials", [])
                ],
            }
        )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metric": metric,
        "results_dirs": [str(directory) for directory in dirs],
        "unreadable_dirs": unreadable,
        "counts": {
            "trial_records": total_records,
            "unique_trials": sum(row["models_total"] for row in rows),
            "duplicates_dropped": duplicates,
            "variants": len(rows),
            "ok_variants": sum(1 for row in rows if row["status"] == "OK"),
            "flagged_variants": sum(1 for row in rows if row["status"] != "OK"),
        },
        "holdout": holdout[0] if holdout else None,
        "top3": top3,
        "variants": variants,
    }


def cmd_compare(args) -> int:
    dirs = [Path(value) for value in args.results_dir] if args.results_dir else resolve_default_dirs()
    existing_dirs = [directory for directory in dirs if directory.exists()]
    if not existing_dirs:
        print(f"BLOCKED: no results directories found among {[str(d) for d in dirs]}")
        return 1

    records: list[dict[str, Any]] = []
    unreadable: list[str] = []
    total_records = 0
    duplicates = 0
    seen: set[str] = set()
    for directory in existing_dirs:
        jsonl_path = directory / "trials.jsonl"
        loaded, error = load_jsonl_tolerant(jsonl_path)
        if error is not None:
            unreadable.append(f"{jsonl_path}: {error}")
            continue
        total_records += len(loaded)
        for raw in loaded:
            record = normalize(raw)
            record["source"] = directory
            if record["trial_id"] in seen:
                duplicates += 1
                continue
            seen.add(record["trial_id"])
            records.append(record)

    if not records:
        print(f"BLOCKED: no trial records readable from {[str(d) for d in existing_dirs]}")
        for note in unreadable:
            print(f"  unreadable: {note}")
        return 1

    rows = aggregate_compare(records, args.metric)
    sort_rows(rows, args.metric)
    holdout = holdout_rows(load_holdout(existing_dirs))

    out_dir = Path(os.environ.get("COMPARE_OUT_DIR", str(OUT_DIR)))
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    all_rows = rows + holdout
    write_csv(out_dir / "leaderboard.csv", all_rows, COMPARE_COLUMNS)
    write_compare_markdown(out_dir / "leaderboard.md", rows, holdout, args.metric, args.top, args.include_skipped)
    summary = build_summary(args.metric, existing_dirs, unreadable, total_records, duplicates, rows, holdout)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    write_compare_readme(out_dir / "README.md", args.metric, existing_dirs)

    plot_ranking(plots_dir / "roc_auc_ranking.png", rows)
    plot_heatmap(plots_dir / "metric_heatmap.png", rows)
    plot_scatter(plots_dir / "walltime_vs_score.png", rows, args.metric)

    if args.json:
        print(json.dumps(summary, indent=2, default=str))
    else:
        ranked = [row for row in rows if row["status"] == "OK"]
        print(f"compared {total_records} trial records ({len(records)} unique, {duplicates} duplicates dropped) across {len(existing_dirs)} dirs")
        print(f"variants={len(rows)} ok={summary['counts']['ok_variants']} flagged={summary['counts']['flagged_variants']}")
        for row in ranked[: args.top]:
            print(
                f"{row['rank']:>2} {row['variant']:30} {args.metric}={fmt(row[f'{args.metric}_mean'])} "
                f"std={fmt(row[f'{args.metric}_std'])} wall={fmt(row['wall_s_mean'])}s"
            )
        for note in unreadable:
            print(f"unreadable: {note}")
        print(f"csv      -> {out_dir / 'leaderboard.csv'}")
        print(f"markdown -> {out_dir / 'leaderboard.md'}")
        print(f"summary  -> {out_dir / 'summary.json'}")
        print(f"readme   -> {out_dir / 'README.md'}")
        print(f"plots    -> {plots_dir}")
    return 0


# ---------------------------------------------------------------------------
# PCA / LDA study
# ---------------------------------------------------------------------------

N_COMPONENTS_LIST = (2, 5, 10, 20, 30, 50)
CUMULATIVE_TARGET = 0.95
FOLDS = 3
SEED = 42

DIMREDUCE_MODELS = {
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


def load_dimreduce_data(data_path: Path):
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


def split_columns_dimreduce(X_df: pd.DataFrame):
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


def build_dimreduce_preprocessor(X_df: pd.DataFrame) -> ColumnTransformer:
    numeric_cols, categorical_cols = split_columns_dimreduce(X_df)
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


def cmd_dimreduce(args) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data_path = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X_df, y = load_dimreduce_data(data_path)
    pre = build_dimreduce_preprocessor(X_df)
    Xs = pre.fit_transform(X_df)
    feature_names = list(pre.get_feature_names_out())

    pca_rows = []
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
        for model_name, builder in DIMREDUCE_MODELS.items():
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="report.py", description="Leaderboard, compare-all and PCA/LDA reporting.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("leaderboard", help="Rank experiment trials by ROC-AUC and flag failed or missing trials.")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--top", type=int, default=20)
    p.set_defaults(func=cmd_leaderboard)

    p = sub.add_parser("compare", help="Compare every model result across all results directories.")
    p.add_argument("--results-dir", action="append", default=[])
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--metric", choices=METRIC_CHOICES, default="roc_auc")
    p.add_argument("--include-skipped", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("dimreduce", help="PCA/LDA dimensionality study on development data only.")
    p.add_argument("--data", default=str(ROOT / "data" / "processed" / "train.csv"))
    p.add_argument("--out", default=str(DEFAULT_DIMREDUCE_OUT))
    p.set_defaults(func=cmd_dimreduce)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
```

## classification/serve.py

served classifier: train/save/load/predict

```python
"""Fit, evaluate, save, load and serve the cancellation classifier.

The library half mirrors the original pipeline module; the CLI half merges the
former train.py and predict.py entry points under one command:
    python classification/serve.py train --data H2.csv
    python classification/serve.py predict --input bookings.csv

Classification only. The target is ``IsCanceled`` (binary 0/1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.data import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    SOURCE_COLUMNS,
    TARGET,
    assert_no_leakage,
    build_preprocessor,
    load_classification_frame,
    prepare_inference_frame,
    sha256_file,
)
from classification.models import VARIANT_NAMES, build_pipeline as build_registry_pipeline

SEED = 42
MODEL_NAME = "logistic_classifier"
MODEL_DESCRIPTION = "scaled L2 logistic regression (binary classifier, balanced class weights)"
DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_ARTIFACT = DEFAULT_ARTIFACT_DIR / "histgb_plain.joblib"


def build_model(seed: int = SEED) -> LogisticRegression:
    return LogisticRegression(
        C=1.0,
        penalty="l2",
        solver="lbfgs",
        max_iter=1000,
        class_weight="balanced",
        random_state=seed,
    )


def build_pipeline(seed: int = SEED) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor()),
            ("model", build_model(seed=seed)),
        ]
    )


def group_key(df: pd.DataFrame) -> np.ndarray:
    source_features = [c for c in FEATURES if c in SOURCE_COLUMNS]
    if not source_features:
        return np.arange(len(df), dtype=np.uint64)
    key = df[source_features].astype("string").fillna("<NA>").agg("|".join, axis=1)
    return pd.util.hash_pandas_object(key, index=False).to_numpy(dtype=np.uint64)


def split_frame(df: pd.DataFrame, seed: int = SEED) -> dict[str, np.ndarray]:
    y = df[TARGET].to_numpy(dtype=int)
    groups = group_key(df)
    X = np.zeros((len(df), 1))

    try:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = [test for _, test in sgkf.split(X, y, groups)]
        if len(folds) != 5:
            raise ValueError("unexpected fold count")
        out = {
            "train": np.concatenate(folds[2:]),
            "val": folds[1],
            "test": folds[0],
        }
    except Exception:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.40, random_state=seed)
        train_idx, temp_idx = next(gss.split(X, y, groups))
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
        val_rel, test_rel = next(gss2.split(X[temp_idx], y[temp_idx], groups[temp_idx]))
        out = {
            "train": np.sort(train_idx),
            "val": np.sort(temp_idx[val_rel]),
            "test": np.sort(temp_idx[test_rel]),
        }

    for name, idx in out.items():
        if len(idx) == 0:
            raise RuntimeError(f"empty {name} split")
    return out


def tune_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    thresholds = np.round(np.linspace(0.05, 0.95, 91), 4)
    best_t, best_score = 0.5, -1.0
    for t in thresholds:
        score = float(f1_score(y_true, (proba >= t).astype(int), zero_division=0))
        if score > best_score + 1e-12:
            best_t, best_score = float(t), score
        elif abs(score - best_score) <= 1e-12 and abs(float(t) - 0.5) < abs(best_t - 0.5):
            best_t = float(t)
    if best_score <= 0.0:
        return 0.5, 0.0
    return best_t, best_score


def classification_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out: dict[str, Any] = {
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, proba))
        out["pr_auc"] = float(average_precision_score(y_true, proba))
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
    return out


def train_classification(
    data_path,
    sample: int | None = None,
    seed: int = SEED,
    save: bool = True,
    out_dir=None,
    variant: str | None = None,
    threshold_override: float | None = None,
) -> dict[str, Any]:
    src = Path(data_path)
    df = load_classification_frame(src)
    if sample is not None and sample < len(df):
        df = df.sample(n=int(sample), random_state=seed).reset_index(drop=True)

    assert_no_leakage(FEATURES)
    split = split_frame(df, seed=seed)
    y = df[TARGET].to_numpy(dtype=int)

    X_train = df.iloc[split["train"]][FEATURES]
    X_val = df.iloc[split["val"]][FEATURES]
    X_test = df.iloc[split["test"]][FEATURES]
    y_train = y[split["train"]]
    y_val = y[split["val"]]
    y_test = y[split["test"]]

    if variant:
        pipe = build_registry_pipeline(variant, seed=seed)
    else:
        pipe = build_pipeline(seed=seed)
    pipe.fit(X_train, y_train)

    val_proba = pipe.predict_proba(X_val)[:, 1]
    tuned_threshold, val_best_f1 = tune_threshold(y_val, val_proba)
    threshold = float(threshold_override) if threshold_override is not None else tuned_threshold
    test_proba = pipe.predict_proba(X_test)[:, 1]

    result: dict[str, Any] = {
        "task": "classification",
        "target": TARGET,
        "model": variant or MODEL_NAME,
        "model_description": MODEL_DESCRIPTION if not variant else f"experiment variant {variant}",
        "seed": seed,
        "rows": int(len(df)),
        "n_features": int(len(FEATURES)),
        "threshold": float(threshold),
        "validation": {
            "at_0_5": classification_metrics(y_val, val_proba, 0.5),
            "at_tuned_threshold": classification_metrics(y_val, val_proba, threshold),
            "best_f1": float(val_best_f1),
        },
        "test": classification_metrics(y_test, test_proba, threshold),
        "feature_columns": FEATURES,
        "numeric_columns": NUMERIC_FEATURES,
        "categorical_columns": CATEGORICAL_FEATURES,
        "split_sizes": {k: int(len(v)) for k, v in split.items()},
        "data_path": str(src),
        "data_sha256": sha256_file(src),
        "sklearn_version": sklearn.__version__,
        "pipeline": pipe,
    }

    if save:
        artifact_path = save_artifact(result, out_dir=out_dir)
        result["artifact_path"] = str(artifact_path)

    return result


def save_artifact(result: dict[str, Any], out_dir=None) -> Path:
    out = Path(out_dir) if out_dir is not None else DEFAULT_ARTIFACT_DIR
    out.mkdir(parents=True, exist_ok=True)
    name = str(result["model"])
    artifact_path = out / f"{name}.joblib"

    payload = {
        "task": "classification",
        "target": TARGET,
        "model_name": name,
        "model_description": MODEL_DESCRIPTION,
        "pipeline": result["pipeline"],
        "threshold": float(result["threshold"]),
        "feature_columns": FEATURES,
        "numeric_columns": NUMERIC_FEATURES,
        "categorical_columns": CATEGORICAL_FEATURES,
        "seed": result["seed"],
        "sklearn_version": result["sklearn_version"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_sha256": result["data_sha256"],
        "metrics": {"validation": result["validation"], "test": result["test"]},
    }
    joblib.dump(payload, artifact_path, compress=3)

    digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    manifest = {
        "task": "classification",
        "target": TARGET,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": {
            name: {
                "artifact": artifact_path.name,
                "sha256": digest,
                "algorithm": "LogisticRegression (binary classifier)",
                "threshold": float(result["threshold"]),
                "features": int(result["n_features"]),
                "rows": int(result["rows"]),
                "split_sizes": result["split_sizes"],
                "sklearn_version": result["sklearn_version"],
                "validation_f1_tuned": result["validation"]["at_tuned_threshold"]["f1"],
                "test_accuracy": result["test"]["accuracy"],
                "test_precision": result["test"]["precision"],
                "test_recall": result["test"]["recall"],
                "test_f1": result["test"]["f1"],
                "test_roc_auc": result["test"].get("roc_auc"),
                "test_pr_auc": result["test"].get("pr_auc"),
                "data_sha256": result["data_sha256"],
            }
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return artifact_path


def load_artifact(path) -> dict[str, Any]:
    artifact = joblib.load(Path(path))
    if artifact.get("task") != "classification":
        raise ValueError(f"not a classification artifact: {path}")
    return artifact


def predict_cancel(artifact, rows, threshold: float | None = None) -> list[dict[str, Any]]:
    art = load_artifact(artifact) if isinstance(artifact, (str, Path)) else artifact
    if isinstance(rows, dict):
        frame = pd.DataFrame([rows])
    elif isinstance(rows, pd.Series):
        frame = rows.to_frame().T
    else:
        frame = pd.DataFrame(rows)

    X = prepare_inference_frame(frame)[art["feature_columns"]]
    assert_no_leakage(X.columns)
    proba = art["pipeline"].predict_proba(X)[:, 1]
    cut = float(art["threshold"] if threshold is None else threshold)
    return [
        {
            "cancel_probability": float(p),
            "is_canceled_pred": int(p >= cut),
            "threshold": cut,
        }
        for p in proba
    ]


def cmd_train(args):
    result = train_classification(
        data_path=args.data,
        sample=args.sample,
        seed=args.seed,
        save=not args.no_save,
        out_dir=args.out_dir,
        variant=args.variant,
        threshold_override=args.threshold,
    )
    summary = {
        "task": result["task"],
        "target": result["target"],
        "model": result["model"],
        "rows": result["rows"],
        "n_features": result["n_features"],
        "threshold": result["threshold"],
        "split_sizes": result["split_sizes"],
        "validation_f1_tuned": result["validation"]["at_tuned_threshold"]["f1"],
        "test": result["test"],
        "artifact": result.get("artifact_path"),
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_predict(args):
    if args.json:
        rows = json.loads(args.json)
    else:
        rows = pd.read_csv(args.input)
    predictions = predict_cancel(args.artifact, rows, threshold=args.threshold)
    print(json.dumps(predictions, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="serve.py", description="Train, save and serve the H2 cancellation classifier.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="Train the classifier on H2.csv and save the artifact.")
    p.add_argument("--data", default="H2.csv")
    p.add_argument("--sample", type=int, default=None)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out-dir", default=str(DEFAULT_ARTIFACT_DIR))
    p.add_argument("--variant", choices=list(VARIANT_NAMES), default=None, help="Experiment variant to serve instead of the logistic baseline.")
    p.add_argument("--threshold", type=float, default=None, help="Override the validation-tuned decision threshold.")
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="Score bookings with the saved classifier. Never retrains.")
    p.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", help="CSV of bookings (raw H2 columns or engineered features).")
    group.add_argument("--json", help="One booking as a JSON object.")
    p.add_argument("--threshold", type=float, default=None)
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
```

## colab/modern_setup.py

Colab helper: install and verify optional modern-family packages

```python
"""Install and verify the optional packages behind the `modern` model family.

Usage on Colab (from the repo root):
    python colab/modern_setup.py --all
    python colab/modern_setup.py --xrfm --rulefit
    python colab/modern_setup.py --check-only
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys

PACKAGES = {
    "xrfm": ("pytabkit", "pytabkit"),
    "grande": ("GRANDE", "git+https://github.com/s-marton/GRANDE.git"),
    "rulefit": ("imodels", "imodels"),
    "ebm": ("interpret", "interpret"),
}

VARIANT_FOR = {
    "xrfm": "xrfm_d",
    "grande": "grande_torch",
    "rulefit": "rulefit_300",
    "ebm": "ebm_modern",
}

SKLEARN_ONLY = {
    "hgb_no_interactions": "additive HistGradientBoosting (interaction_cst)",
    "adaboost_d3": "AdaBoost with depth-3 trees",
}


def installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def install(spec: str) -> int:
    cmd = [sys.executable, "-m", "pip", "install", spec]
    print("running:", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def report() -> None:
    print()
    print(f"{'variant':24s} {'package':10s} status")
    for key, (module, _) in PACKAGES.items():
        print(f"{VARIANT_FOR[key]:24s} {module:10s} {'available' if installed(module) else 'missing'}")
    for name, description in SKLEARN_ONLY.items():
        print(f"{name:24s} {'sklearn':10s} available ({description})")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Install and verify modern-family packages.")
    for key in PACKAGES:
        parser.add_argument(f"--{key}", action="store_true", help=f"Install for {VARIANT_FOR[key]}.")
    parser.add_argument("--all", action="store_true", help="Install every optional package.")
    parser.add_argument("--check-only", action="store_true", help="Only print the availability table.")
    args = parser.parse_args(argv)

    selected = [] if args.check_only else [key for key in PACKAGES if getattr(args, key) or args.all]
    failures = []
    for key in selected:
        module, spec = PACKAGES[key]
        if installed(module):
            print(f"{key}: {module} already installed")
            continue
        code = install(spec)
        if code != 0:
            failures.append((key, module, code))
            print(f"{key}: install FAILED (pip exit {code})")
        else:
            print(f"{key}: installed")

    report()
    if failures:
        print()
        for key, module, code in failures:
            print(f"BLOCKED {VARIANT_FOR[key]}: could not install {module} (exit {code})")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

## colab/modern_run.py

Colab helper: run every runnable modern variant and write the leaderboard

```python
"""Run the `modern` model family on Colab and write its leaderboard.

Usage on Colab (from the repo root, train.csv uploaded):
    python colab/modern_run.py --data train.csv --folds 5 --seeds 42
    python colab/modern_run.py --smoke --sample 3000
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.models import VARIANTS, missing_dependencies


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run every runnable modern-family variant.")
    parser.add_argument("--data", default="/content/train.csv", help="Development CSV (processed train split).")
    parser.add_argument("--out", default="modern_results", help="Results directory.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-leaderboard", action="store_true")
    args = parser.parse_args(argv)

    if not Path(args.data).exists():
        print(f"BLOCKED: data file not found: {args.data}")
        return 1

    modern = [variant for variant in VARIANTS if variant.family == "modern"]
    runnable = []
    for variant in modern:
        missing = missing_dependencies(variant)
        if missing:
            print(f"SKIP {variant.name}: missing package(s): {', '.join(missing)}")
        else:
            runnable.append(variant)

    if not runnable:
        print("BLOCKED: no modern variant is runnable here; run colab/modern_setup.py --all first")
        return 1

    cmd = [
        sys.executable,
        str(ROOT / "classification" / "run.py"),
        "matrix",
        "--data", args.data,
        "--out", args.out,
        "--folds", str(args.folds),
        "--seeds", args.seeds,
        "--no-predictions",
    ]
    for variant in runnable:
        cmd.extend(["--variant", variant.name])
    if args.sample:
        cmd.extend(["--sample", str(args.sample)])
    if args.smoke:
        cmd.append("--smoke")

    print(f"running {len(runnable)} variants: {', '.join(v.name for v in runnable)}", flush=True)
    print("running:", " ".join(cmd), flush=True)
    code = subprocess.call(cmd)
    if code != 0:
        print(f"matrix exited {code}")
        return code

    if not args.no_leaderboard:
        subprocess.call(
            [
                sys.executable,
                str(ROOT / "classification" / "report.py"),
                "leaderboard",
                "--results", args.out,
                "--top", "30",
            ]
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

## classification/tests/test_report.py

unit tests for the compare harness

```python
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1]
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

spec = importlib.util.spec_from_file_location("report", EXPERIMENTS / "report.py")
assert spec is not None and spec.loader is not None
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def trial(
    trial_id: str,
    variant: str,
    fold: int,
    status: str = "ok",
    roc_auc: float | None = 0.8,
    brier: float | None = 0.2,
    wall_s: float = 1.0,
    error: str | None = None,
) -> dict:
    metrics = {}
    if status == "ok":
        metrics = {"roc_auc": roc_auc, "pr_auc": 0.7, "f1": 0.6, "brier": brier, "log_loss": 0.5}
    return {
        "trial_id": trial_id,
        "variant": variant,
        "family": "boosting",
        "preprocessing": "ordinal",
        "seed": 42,
        "fold": fold,
        "status": status,
        "metrics": metrics,
        "wall_s": wall_s,
        "error": error,
    }


def write_dir(path: Path, records: list[dict], audit: dict | None = None) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "trials.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
    )
    if audit is not None:
        audit_dir = path / "final_audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        (audit_dir / "final_audit.json").write_text(json.dumps(audit), encoding="utf-8")
    return path


def run(tmp_path: Path, dirs: list[Path], extra: list[str] | None = None) -> tuple[int, Path]:
    out = tmp_path / "out"
    argv: list[str] = ["compare"]
    for directory in dirs:
        argv.extend(["--results-dir", str(directory)])
    if extra:
        argv.extend(extra)
    old = os.environ.get("COMPARE_OUT_DIR")
    os.environ["COMPARE_OUT_DIR"] = str(out)
    try:
        code = report.main(argv)
    finally:
        if old is None:
            os.environ.pop("COMPARE_OUT_DIR", None)
        else:
            os.environ["COMPARE_OUT_DIR"] = old
    return code, out


def read_summary(out: Path) -> dict:
    return json.loads((out / "summary.json").read_text(encoding="utf-8"))


def test_missing_dirs_blocks(tmp_path: Path):
    code, _ = run(tmp_path, [tmp_path / "does_not_exist"])
    assert code == 1


def test_all_outputs_written(tmp_path: Path):
    directory = write_dir(tmp_path / "r", [trial("v__seed42__fold0", "v", 0)])
    code, out = run(tmp_path, [directory])
    assert code == 0
    for name in ("leaderboard.csv", "leaderboard.md", "summary.json", "README.md"):
        assert (out / name).exists()
    for name in ("roc_auc_ranking.png", "metric_heatmap.png", "walltime_vs_score.png"):
        assert (out / "plots" / name).exists()


def test_duplicate_trials_deduped(tmp_path: Path):
    first = write_dir(tmp_path / "a", [trial("v__seed42__fold0", "v", 0, roc_auc=0.9)])
    second = write_dir(
        tmp_path / "b",
        [trial("v__seed42__fold0", "v", 0, roc_auc=0.1), trial("v__seed42__fold1", "v", 1, roc_auc=0.2)],
    )
    code, out = run(tmp_path, [first, second])
    assert code == 0
    summary = read_summary(out)
    assert summary["counts"]["duplicates_dropped"] == 1
    assert summary["counts"]["unique_trials"] == 2
    variant = next(item for item in summary["variants"] if item["variant"] == "v")
    assert variant["roc_auc_mean"] == 0.55


def test_skipped_trials_not_dropped(tmp_path: Path):
    directory = write_dir(
        tmp_path / "r",
        [
            trial("good__seed42__fold0", "good", 0, roc_auc=0.9),
            trial("dep__seed42__skipped", "dep", -1, status="skipped", error="missing package(s): xgboost"),
        ],
    )
    code, out = run(tmp_path, [directory])
    assert code == 0
    summary = read_summary(out)
    statuses = {item["variant"]: item["status"] for item in summary["variants"]}
    assert statuses["dep"] == "SKIPPED"
    assert statuses["good"] == "OK"
    assert summary["counts"]["flagged_variants"] == 1


def test_holdout_merge_separate(tmp_path: Path):
    audit = {
        "variant": "winner",
        "seed": 42,
        "metrics": {"roc_auc": 0.99, "pr_auc": 0.9, "f1": 0.8, "brier": 0.1, "log_loss": 0.3},
    }
    directory = write_dir(
        tmp_path / "r",
        [trial("winner__seed42__fold0", "winner", 0, roc_auc=0.85)],
        audit=audit,
    )
    code, out = run(tmp_path, [directory])
    assert code == 0
    summary = read_summary(out)
    assert summary["holdout"] is not None
    assert summary["holdout"]["split"] == "holdout"
    assert summary["holdout"]["roc_auc_mean"] == 0.99
    dev = next(item for item in summary["variants"] if item["variant"] == "winner")
    assert dev["roc_auc_mean"] == 0.85


def test_metric_ordering_roc_auc(tmp_path: Path):
    directory = write_dir(
        tmp_path / "r",
        [
            trial("low__seed42__fold0", "low", 0, roc_auc=0.70),
            trial("high__seed42__fold0", "high", 0, roc_auc=0.95),
        ],
    )
    code, out = run(tmp_path, [directory])
    assert code == 0
    summary = read_summary(out)
    assert summary["top3"][0]["variant"] == "high"
    assert summary["top3"][1]["variant"] == "low"


def test_metric_ordering_brier_lower_better(tmp_path: Path):
    directory = write_dir(
        tmp_path / "r",
        [
            trial("worse__seed42__fold0", "worse", 0, brier=0.4),
            trial("better__seed42__fold0", "better", 0, brier=0.1),
        ],
    )
    code, out = run(tmp_path, [directory], extra=["--metric", "brier"])
    assert code == 0
    summary = read_summary(out)
    assert summary["metric"] == "brier"
    assert summary["top3"][0]["variant"] == "better"
    assert summary["top3"][1]["variant"] == "worse"


def test_unreadable_trials_reported(tmp_path: Path):
    directory = tmp_path / "r"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "trials.jsonl").write_text("{ this is not json\n", encoding="utf-8")
    good = write_dir(tmp_path / "good", [trial("v__seed42__fold0", "v", 0)])
    code, out = run(tmp_path, [directory, good])
    assert code == 0
    summary = read_summary(out)
    assert any("unreadable" in note.lower() or "json" in note.lower() for note in summary["unreadable_dirs"])
    assert summary["counts"]["unique_trials"] == 1
```
