from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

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


def ensure_dir(path):
    directory = Path(path).parent
    directory.mkdir(parents=True, exist_ok=True)
    return Path(path)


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


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
