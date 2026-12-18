# Classification - full code (merged)

Single-file dump of the 9 project Python files in `classification/`. Tests are excluded.

## Contents

1. `classification/schema.py` - Column constants, banned-column firewall (BANNED), fine/coarse grouping keys.
2. `classification/data.py` - Clean raw data, profile, leak audit, split, holdout lock, pipeline spec.
3. `classification/features.py` - BookingFeatureEngineer (8 engineered features), RareCategoryGrouper, SignedLog1p, build_preprocessor.
4. `classification/models.py` - 8 variants (4 families x baseline/tuned), TUNED_PARAMS, build_model/build_pipeline.
5. `classification/run.py` - CLI: matrix, tune, dimreduce, sweep, audit.
6. `classification/serve.py` - CLI: train final artifact, predict bookings.
7. `classification/report.py` - CLI: write-report (builds CLASSIFICATION-REPORT.md from results).
8. `classification/export.py` - Export the trained champion into application/models/classification/ for the web app.
9. `classification/experiments/taskb_pipeline.py` - Automation: tune -> matrix -> sweep -> serve -> report.

## Architecture at a glance

```text
Bookings (H2 CSV / 24-field JSON)
        |
        v
Classification UI  --->  FastAPI backend  --->  Predictor
                                                   |
                     +-----------------------------+-----------------------------+
                     |                             |                             |
                     v                             v                             v
              Model registry                Input schema              Training fingerprints
                     |
                     v
            Saved LightGBM pipeline
                     |
                     v
          Feature engineer (24 -> 32)
                     |
                     v
          Preprocessors (native_cat | scaled_ohe)
                     |
                     v
          Threshold policy (0.38416 OOF F1)
                     |
                     v
          Prediction result (probability + label)

Offline: H2 training data -> grouped CV / Optuna / sweep -> Export
         Export -> registry + pipeline + schema + training fingerprints
```

![Classification architecture](../docs/classification-architecture.svg)

The interactive, one-glance architecture diagram is
[docs/classification-architecture.html](../docs/classification-architecture.html).

---

## `classification/schema.py`

Column constants, banned-column firewall (BANNED), fine/coarse grouping keys.

````python
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "IsCanceled"

MONTHS = {
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11, "December": 12,
}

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

RAW_NUMERIC_PREBOOKING = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateDayOfMonth", "StaysInWeekendNights",
    "StaysInWeekNights", "Adults", "Children", "Babies", "ADR", "IsCompany",
]

RAW_CATEGORICAL_PREBOOKING = [
    "ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "Agent", "CustomerType",
]

PREBOOKING_COLUMNS = RAW_NUMERIC_PREBOOKING + RAW_CATEGORICAL_PREBOOKING

NUMERIC_SOURCE_COLUMNS = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "BookingChanges", "DaysInWaitingList", "ADR",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]

NA_MARKERS = {"NULL", "N/A", "NA", "NAN", "NONE", "?", "-", ""}

BANNED = {
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "ArrivalDateWeekNumber",
    "Company",
    "IsCanceled",
    "SourceRowNumber",
    "RequiredCarParkingSpaces",
    "DepositType",
    "TotalOfSpecialRequests",
    "Country",
    "PreviousCancellations",
    "IsRepeatedGuest",
    "PreviousBookingsNotCanceled",
}

AGENCY_SEGMENTS = {"Groups", "Offline TA/TO", "Online TA", "Corporate"}


def assert_no_leakage(columns) -> None:
    hit = set(columns) & BANNED
    if hit:
        raise AssertionError(f"leakage: banned column(s) selected -> {sorted(hit)}")


def clean_agent_id(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.mask(cleaned.isin(NA_MARKERS))
    numeric_string = cleaned.str.fullmatch(r"\d+\.0", na=False)
    cleaned = cleaned.mask(numeric_string, cleaned.str.replace(r"\.0$", "", regex=True))
    return cleaned.astype(object)


def normalise_frame(frame: pd.DataFrame, numeric_columns) -> pd.DataFrame:
    """Strip spaces, turn NA markers into missing values, parse numeric fields."""
    df = pd.DataFrame(frame).copy()
    for column in df.columns:
        df[column] = df[column].astype("string").str.strip()
    df = df.replace(list(NA_MARKERS), np.nan)
    for column in numeric_columns:
        if column in df.columns:
            if column == "IsCompany":
                values = df[column].astype("string").str.lower()
                df[column] = values.replace({"true": "1", "false": "0", "yes": "1", "no": "0"})
            df[column] = pd.to_numeric(df[column], errors="coerce")
    if "Agent" in df.columns:
        df["Agent"] = clean_agent_id(df["Agent"])
    return df


def _hash_strings(values: pd.Series) -> np.ndarray:
    return pd.util.hash_pandas_object(values, index=False).to_numpy(dtype=np.uint64)


def _join_pipe(frame: pd.DataFrame) -> pd.Series:
    cols = list(frame.columns)
    first = frame[cols[0]].astype("string")
    if len(cols) == 1:
        return first
    return first.str.cat([frame[col].astype("string") for col in cols[1:]], sep="|")


def fine_group_key(df: pd.DataFrame) -> np.ndarray:
    missing = [column for column in PREBOOKING_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"fine_group_key needs pre-booking columns; missing: {missing}")
    frame = df[PREBOOKING_COLUMNS].astype("string").fillna("<NA>")
    for column in frame.columns:
        frame[column] = frame[column].str.strip()
    return _hash_strings(_join_pipe(frame))


def coarse_group_key(df: pd.DataFrame) -> np.ndarray:
    missing = [column for column in PREBOOKING_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"coarse_group_key needs pre-booking columns; missing: {missing}")
    fine = fine_group_key(df)

    year = pd.to_numeric(df["ArrivalDateYear"], errors="coerce")
    month = df["ArrivalDateMonth"].astype("string").str.strip().map(MONTHS)
    day = pd.to_numeric(df["ArrivalDateDayOfMonth"], errors="coerce")
    arrival = pd.to_datetime(
        pd.DataFrame({"year": year, "month": pd.to_numeric(month, errors="coerce"), "day": day}),
        errors="coerce",
    )
    lead = pd.to_numeric(df["LeadTime"], errors="coerce")
    booking = arrival - pd.to_timedelta(lead, unit="D")

    agent = clean_agent_id(df["Agent"])
    segment = df["MarketSegment"].astype("string").str.strip()
    is_group = agent.notna() | segment.isin(AGENCY_SEGMENTS)

    parts = pd.DataFrame(
        {
            "agent": agent.astype("string"),
            "arrival": arrival.dt.strftime("%Y-%m-%d").astype("string"),
            "booking": booking.dt.strftime("%Y-%m-%d").astype("string"),
            "segment": segment,
        }
    ).fillna("<NA>")
    coarse_hash = _hash_strings(_join_pipe(parts))
    return np.where(is_group.to_numpy(), coarse_hash, fine)
````

## `classification/data.py`

Clean raw data, profile, leak audit, split, holdout lock, pipeline spec.

````python
"""Build the modelling tables: clean H2, drop impossible glitches, block leakage, split, spec.

``prepare`` is the only data command:
    python classification/data.py prepare --input F:/.../H2.csv --outdir data/processed --target IsCanceled

It keeps every valid room booking and splits train/holdout
by coarse group so the same booker never appears on both sides.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.features import (
    ENGINEERED_CATEGORICAL_COLUMNS,
    ENGINEERED_NUMERIC_COLUMNS,
)
from classification.schema import (
    BANNED,
    NUMERIC_SOURCE_COLUMNS,
    PREBOOKING_COLUMNS,
    SOURCE_COLUMNS,
    TARGET,
    assert_no_leakage,
    coarse_group_key,
    fine_group_key,
    normalise_frame,
)

PREDICTION_POINT = "the instant the guest clicks Book Now"


def ensure_dir(path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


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


def load_raw(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(SOURCE_COLUMNS) - set(df.columns)
    extra = set(df.columns) - set(SOURCE_COLUMNS)
    if missing:
        raise ValueError(f"missing source columns: {sorted(missing)}")
    if extra:
        raise ValueError(f"unexpected extra columns: {sorted(extra)}")
    return df[SOURCE_COLUMNS]


def normalise(raw):
    df = normalise_frame(raw, NUMERIC_SOURCE_COLUMNS)
    df["IsCompany"] = df["Company"].notna().astype(int)
    df = df.loc[df[TARGET].notna()].reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)
    return df


def drop_impossible_glitches(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop only impossible PMS glitch rows while keeping valid edge cases.

    Drops:
    - zero guests (Adults + Children + Babies == 0: nobody in the room)
    - Babies > 4 (typos such as 9 or 10)
    - ADR > 1000 or ADR < 0 (typos such as 5400)

    Keeps:
    - ADR == 0 (real complimentary / package bookings)
    - Adults == 0 with Children + Babies > 0 (family rooms)
    - all valid room bookings (one row = one room booking)
    """
    adults = df["Adults"].fillna(0.0)
    children = df["Children"].fillna(0.0)
    babies = df["Babies"].fillna(0.0)
    adr = df["ADR"]

    zero_guests = (adults + children + babies) <= 0
    anomalous_babies = babies > 4
    extreme_adr = adr > 1000
    negative_adr = adr < 0
    glitch_mask = zero_guests | anomalous_babies | extreme_adr | negative_adr

    cleaned = df.loc[~glitch_mask].reset_index(drop=True)
    report = {
        "rows_before_glitch_filter": len(df),
        "zero_guests_dropped": int(zero_guests.sum()),
        "anomalous_babies_dropped": int(anomalous_babies.sum()),
        "extreme_adr_dropped": int(extreme_adr.sum()),
        "negative_adr_dropped": int(negative_adr.sum()),
        "total_glitches_dropped": int(glitch_mask.sum()),
        "rows_after_glitch_filter": len(cleaned),
    }
    return cleaned, report


def apply_leakage(df):
    """Record the post-booking / leakage columns and remove them from the frame."""
    banned = [column for column in df.columns if column in BANNED]
    dropped = [column for column in banned if column != TARGET]
    kept = [column for column in df.columns if column not in dropped]
    assert_no_leakage([column for column in kept if column != TARGET])
    report = {
        "prediction_point": PREDICTION_POINT,
        "target": TARGET,
        "rows": len(df),
        "banned_columns": banned,
        "dropped": dropped,
        "kept_columns": kept,
        "feature_columns": [column for column in kept if column != TARGET],
    }
    return df[kept].reset_index(drop=True), report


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


def split_grouped(clean, train_output, holdout_output, output=None, lock_output=None, seed=42, n_splits=5):
    """Grouped stratified split: one coarse group is held out, the rest becomes train."""
    y = clean[TARGET].to_numpy(dtype=int)
    coarse = coarse_group_key(clean)
    X = np.zeros((len(clean), 1))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [test for _, test in splitter.split(X, y, coarse)]
    holdout_index = np.sort(folds[0])
    train_index = np.sort(np.concatenate(folds[1:]))
    train = clean.iloc[train_index].reset_index(drop=True)
    holdout = clean.iloc[holdout_index].reset_index(drop=True)

    coarse_overlap = set(coarse_group_key(train).tolist()) & set(coarse_group_key(holdout).tolist())
    if coarse_overlap:
        raise AssertionError(f"coarse_group_key overlap between train and holdout: {len(coarse_overlap)} groups")
    fine_overlap = set(fine_group_key(train).tolist()) & set(fine_group_key(holdout).tolist())
    if fine_overlap:
        raise AssertionError(f"fine_group_key overlap between train and holdout: {len(fine_overlap)} groups")

    release_lock(holdout_output)
    save_csv(train, train_output)
    save_csv(holdout, holdout_output)
    apply_lock(holdout_output)

    def singletons(frame):
        sizes = pd.Series(fine_group_key(frame)).value_counts()
        return int((sizes == 1).sum())

    lock = {
        "status": "LOCKED",
        "target": TARGET,
        "seed": seed,
        "n_splits": n_splits,
        "rows_train": len(train),
        "rows_holdout": len(holdout),
        "positive_rate_train": round(float(train[TARGET].mean()), 6),
        "positive_rate_holdout": round(float(holdout[TARGET].mean()), 6),
        "fine_groups_train": int(pd.Series(fine_group_key(train)).nunique()),
        "fine_groups_holdout": int(pd.Series(fine_group_key(holdout)).nunique()),
        "coarse_groups_train": int(pd.Series(coarse_group_key(train)).nunique()),
        "coarse_groups_holdout": int(pd.Series(coarse_group_key(holdout)).nunique()),
        "singletons_train": singletons(train),
        "singletons_holdout": singletons(holdout),
        "holdout_sha256": sha256_file(holdout_output),
        "instruction": "Do not read these rows until the single final holdout audit.",
    }
    if lock_output:
        save_json(lock, lock_output)
    if output:
        save_json(lock, output)
    return lock


def build_pipeline_spec(train_path, output=None):
    frame = pd.read_csv(train_path)
    missing = [column for column in PREBOOKING_COLUMNS + [TARGET] if column not in frame.columns]
    if missing:
        raise ValueError(f"pipeline spec source missing columns: {missing}")
    assert_no_leakage([column for column in frame.columns if column != TARGET])
    spec = {
        "fitted": False,
        "prediction_point": PREDICTION_POINT,
        "target": TARGET,
        "rows": len(frame),
        "positive_rate": round(float(frame[TARGET].mean()), 6),
        "source_columns": PREBOOKING_COLUMNS,
        "engineered": {
            "numeric": ENGINEERED_NUMERIC_COLUMNS,
            "categorical": ENGINEERED_CATEGORICAL_COLUMNS,
        },
        "preprocessors": {
            "native_cat": "median impute + missing indicator numerics; per-fold RareCategoryGrouper ('Missing' separate from '__OTHER__') to pandas category dtype (LightGBM & XGBoost)",
            "scaled_ohe": "purely unsupervised (zero target encoding): median impute + missing indicator; signed log1p + robust scaling for skewed numerics; standard scaling elsewhere; per-fold RareCategoryGrouper + one-hot (LogisticRegression, RandomForest)",
        },
        "banned_absent": sorted(BANNED - {TARGET}),
        "estimator": "per-variant (see classification/models.py)",
    }
    if output:
        save_json(spec, output)
    return spec


def describe_frame(df, target=None):
    """Basic column-by-column profile (saved as profile.json)."""
    details = []
    for column in df.columns:
        series = df[column]
        details.append(
            {
                "column": str(column),
                "dtype": str(series.dtype),
                "nulls": int(series.isna().sum()),
                "null_pct": round(float(series.isna().mean() * 100), 2),
                "cardinality": int(series.nunique(dropna=True)),
                "sample_values": [str(value)[:60] for value in series.dropna().unique()[:5]],
            }
        )
    result = {
        "rows": len(df),
        "columns": int(df.shape[1]),
        "column_details": details,
        "target": target if target in df.columns else None,
    }
    if target in df.columns:
        counts = df[target].value_counts(dropna=False)
        result["target_distribution"] = {str(key): int(value) for key, value in counts.items()}
    return result


def block_diagnostics(frame):
    """Describe booking group structure: fine/coarse block counts."""
    fine = pd.Series(fine_group_key(frame))
    coarse = pd.Series(coarse_group_key(frame))
    sizes = fine.value_counts()
    y = frame[TARGET].to_numpy(dtype=int)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fine_folds = [test for _, test in splitter.split(np.zeros((len(frame), 1)), y, fine.to_numpy())]
    holdout_coarse = set(coarse.iloc[fine_folds[0]].tolist())
    rest_coarse = set(coarse.iloc[np.concatenate(fine_folds[1:])].tolist())
    return {
        "rows": len(frame),
        "fine_groups": len(sizes),
        "fine_singletons": int((sizes == 1).sum()),
        "fine_max_block_size": int(sizes.max()),
        "rows_in_multi_row_blocks": int(len(frame) - (sizes == 1).sum()),
        "coarse_groups": int(coarse.nunique()),
        "coarse_groups_spanning_fine_only_split": len(holdout_coarse & rest_coarse),
    }


def run_prepare(input_path, outdir, output=None, target=TARGET, seed=42, n_splits=5):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    statuses = []

    raw = load_raw(input_path)
    save_json(describe_frame(raw, target), out / "profile.json")
    statuses.append("inspect:ok")

    frame = normalise(raw)
    rows_after_normalise = len(frame)
    target_rate_raw = round(float(frame[TARGET].mean()), 6)
    frame, glitch_report = drop_impossible_glitches(frame)
    diagnostics = block_diagnostics(frame)
    diagnostics["rows_raw"] = len(raw)
    diagnostics["rows_after_normalise"] = rows_after_normalise
    diagnostics["target_rate_raw"] = target_rate_raw
    diagnostics["target_rate_clean"] = round(float(frame[TARGET].mean()), 6)
    diagnostics["glitch_filter"] = glitch_report
    save_csv(frame, out / "clean_raw.csv")

    clean, leakage_report = apply_leakage(frame)
    clean = clean[PREBOOKING_COLUMNS + [TARGET]]
    save_csv(clean, out / "clean.csv")
    save_json(leakage_report, out / "leakage_audit.json")
    save_json(diagnostics, out / "clean_report.json")
    statuses.append("leakage:ok")

    lock = split_grouped(
        clean,
        out / "train.csv",
        out / "holdout.csv",
        out / "split_manifest.json",
        out / "holdout.lock.json",
        seed=seed,
        n_splits=n_splits,
    )
    statuses.append("split:ok")

    build_pipeline_spec(out / "train.csv", out / "pipeline_spec.json")
    statuses.append("pipeline-spec:ok")

    manifest_path = output or str(out / "run_manifest.json")
    manifest = {
        "input": str(input_path),
        "target": target,
        "prediction_point": PREDICTION_POINT,
        "seed": seed,
        "n_splits": n_splits,
        "statuses": statuses,
        "rows_raw": len(raw),
        "rows_clean": len(clean),
        "rows_train": lock["rows_train"],
        "rows_holdout": lock["rows_holdout"],
        "outputs": [],
    }
    for path in sorted(out.iterdir()):
        if path.is_file() and str(path) != str(manifest_path):
            manifest["outputs"].append(
                {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
    save_json(manifest, manifest_path)

    print(f"prepare: raw={len(raw)} clean={len(clean)} train={lock['rows_train']} holdout={lock['rows_holdout']}")
    print(
        f"  fine_groups={diagnostics['fine_groups']} singletons={diagnostics['fine_singletons']} "
        f"coarse_groups={diagnostics['coarse_groups']} "
        f"coarse_groups_spanning_fine_only_split={diagnostics['coarse_groups_spanning_fine_only_split']}"
    )
    print(
        f"  target_rate={diagnostics['target_rate_raw']:.4f} "
        f"holdout_sha256={lock['holdout_sha256'][:12]}... overlaps=0"
    )
    print(f"  manifest -> {manifest_path}")
    return manifest


def cmd_prepare(args):
    run_prepare(args.input, args.outdir, args.output, args.target, args.seed, args.splits)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="data.py", description="Clean, audit, split and featurize the H2 booking data.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "prepare",
        help="Full chain: inspect -> normalise -> drop glitches -> leakage -> coarse-group split -> spec.",
    )
    p.add_argument("--input", required=True)
    p.add_argument("--outdir", default="data/processed")
    p.add_argument("--output", default=None)
    p.add_argument("--target", default=TARGET)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--splits", type=int, default=5)
    p.set_defaults(func=cmd_prepare)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
````

## `classification/features.py`

BookingFeatureEngineer (8 engineered features), RareCategoryGrouper, SignedLog1p, build_preprocessor.

````python
"""Feature engineering and preprocessing for the Task B cancellation model.

The raw data has 17 pre-booking fields (listed in ``schema.py``): 16 passed
through as model inputs plus ``ArrivalDateYear``, which is used only to derive
``ArrivalDayOfWeek`` and reservation grouping keys. This module does two jobs:

1. ``BookingFeatureEngineer`` turns a booking row into 22 model columns (16 raw
   fields + 6 engineered features):
   - booking totals: ``TotalNights`` (weekend + week nights),
     ``TotalStayCost`` (ADR x TotalNights)
   - seasonality & calendar: ``ArrivalMonthSin`` / ``ArrivalMonthCos`` (month on
     a circle, so December and January sit next to each other) and
     ``ArrivalDayOfWeek`` (0=Monday..6=Sunday derived from arrival date)
   - category pairing: ``Agent_MarketSegment`` so a linear model can learn
     interactions between agent and market segment.

2. ``build_preprocessor`` returns one of two preprocessing branches:

   - ``native_cat`` (LightGBM, XGBoost): median-impute numbers, group rare
     categories with ``RareCategoryGrouper``, keep categories as pandas
     ``category`` dtype so the tree can split on them natively.
   - ``scaled_ohe`` (LogisticRegression, RandomForest): median-impute numbers,
     log-transform skewed money/duration columns then robust-scale them,
     standard-scale the rest, group rare categories and one-hot encode.

Everything that learns from data (medians, scales, category lists) is fitted
inside the training fold only. There is no target encoding anywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from classification.schema import (
    MONTHS,
    PREBOOKING_COLUMNS,
    RAW_CATEGORICAL_PREBOOKING,
    RAW_NUMERIC_PREBOOKING,
    assert_no_leakage,
    normalise_frame,
)

# Extra numeric columns we build from the raw fields.
ENGINEERED_NUMERIC_COLUMNS = [
    "TotalNights",
    "TotalStayCost",
    "ArrivalMonthSin",
    "ArrivalMonthCos",
    "ArrivalDayOfWeek",
]

# Extra categorical columns: <raw category>_MarketSegment.
ENGINEERED_CATEGORICAL_COLUMNS = [
    "Agent_MarketSegment",
]

# Every column the model sees, in order.
# ArrivalDateYear is kept in raw input only to derive ArrivalDayOfWeek and
# reservation grouping keys; excluded from model features because future years are unseen.
MODEL_NUMERIC_COLUMNS = [c for c in RAW_NUMERIC_PREBOOKING if c != "ArrivalDateYear"] + ENGINEERED_NUMERIC_COLUMNS
MODEL_CATEGORICAL_COLUMNS = RAW_CATEGORICAL_PREBOOKING + ENGINEERED_CATEGORICAL_COLUMNS

# Numeric columns that are heavily right-skewed (money and long durations).
# They get a signed log1p transform before robust scaling in ``scaled_ohe``.
SKEWED_NUMERIC_COLUMNS = [
    "LeadTime",
    "ADR",
    "TotalStayCost",
]
OTHER_NUMERIC_COLUMNS = [column for column in MODEL_NUMERIC_COLUMNS if column not in SKEWED_NUMERIC_COLUMNS]

PREPROCESSINGS = ("native_cat", "scaled_ohe")


def _normalise_input(frame: pd.DataFrame) -> pd.DataFrame:
    return normalise_frame(frame, RAW_NUMERIC_PREBOOKING)


class BookingFeatureEngineer(TransformerMixin, BaseEstimator):
    """Turn the 17 pre-booking fields into the model's numeric + categorical columns."""

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.n_features_in_ = frame.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def transform(self, X):
        df = _normalise_input(X)
        missing = [column for column in PREBOOKING_COLUMNS if column not in df.columns]
        if missing:
            raise ValueError(f"pre-booking columns missing: {missing}")
        assert_no_leakage(df.columns)

        out = pd.DataFrame(index=df.index)
        for column in RAW_NUMERIC_PREBOOKING:
            if column != "ArrivalDateYear":
                out[column] = df[column].astype("float64")

        # --- plain booking totals ---------------------------------------
        nights = out["StaysInWeekendNights"].fillna(0.0) + out["StaysInWeekNights"].fillna(0.0)
        out["TotalNights"] = nights
        out["TotalStayCost"] = out["ADR"] * nights

        # --- seasonality & calendar --------------------------------------
        month_number = pd.to_numeric(df["ArrivalDateMonth"].map(MONTHS), errors="coerce")
        angle = 2 * np.pi * (month_number.astype("float64") - 1) / 12.0
        out["ArrivalMonthSin"] = np.sin(angle)
        out["ArrivalMonthCos"] = np.cos(angle)
        arrival_dt = pd.to_datetime(
            pd.DataFrame({
                "year": pd.to_numeric(df["ArrivalDateYear"], errors="coerce"),
                "month": month_number,
                "day": pd.to_numeric(df["ArrivalDateDayOfMonth"], errors="coerce"),
            }),
            errors="coerce",
        )
        out["ArrivalDayOfWeek"] = arrival_dt.dt.dayofweek.astype("float64")

        # --- categories --------------------------------------------------
        for column in RAW_CATEGORICAL_PREBOOKING:
            out[column] = df[column].astype("string").fillna("Missing").astype(str)
        out["Agent_MarketSegment"] = (
            df["Agent"].astype("string").fillna("Missing").astype(str)
            + "_"
            + df["MarketSegment"].astype("string").fillna("Missing").astype(str)
        )

        return out[MODEL_NUMERIC_COLUMNS + MODEL_CATEGORICAL_COLUMNS]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(MODEL_NUMERIC_COLUMNS + MODEL_CATEGORICAL_COLUMNS, dtype=object)


class RareCategoryGrouper(TransformerMixin, BaseEstimator):
    """Replace rare category values with "__OTHER__", keeping "Missing" separate.

    The category counts are learned from the training data only (``fit``), so
    a value that is rare in a training fold is grouped consistently afterwards.
    """

    def __init__(self, min_frequency: int = 10, missing_label: str = "Missing", other_label: str = "__OTHER__"):
        self.min_frequency = min_frequency
        self.missing_label = missing_label
        self.other_label = other_label

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.categories_ = {}
        for column in frame.columns:
            values = frame[column].astype("string").fillna(self.missing_label).astype(str)
            counts = values.value_counts()
            kept = sorted(counts[counts >= self.min_frequency].index)
            extras = [extra for extra in (self.other_label, self.missing_label) if extra not in kept]
            self.categories_[column] = kept + extras
        return self

    def transform(self, X):
        frame = pd.DataFrame(X)
        out = {}
        for column in self.feature_names_in_:
            values = frame[column].astype("string").fillna(self.missing_label).astype(str)
            values = values.where(values.isin(self.categories_[column]), self.other_label)
            out[column] = pd.Categorical(values, categories=self.categories_[column])
        return pd.DataFrame(out, index=frame.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)


class SignedLog1pTransformer(TransformerMixin, BaseEstimator):
    """Apply log(1 + |x|) while keeping the sign; compresses long tails."""

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1] if np.asarray(X).ndim > 1 else 1
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        return np.sign(values) * np.log1p(np.abs(values))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_preprocessor(name: str) -> Pipeline:
    """Return an unfitted pipeline: engineering -> preprocessing branch ``name``."""
    if name == "native_cat":
        columns = ColumnTransformer(
            [
                ("num", SimpleImputer(strategy="median", add_indicator=True), MODEL_NUMERIC_COLUMNS),
                ("cat", RareCategoryGrouper(min_frequency=10), MODEL_CATEGORICAL_COLUMNS),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")
    elif name == "scaled_ohe":
        columns = ColumnTransformer(
            [
                (
                    "num_skew",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                            ("log1p", SignedLog1pTransformer()),
                            ("scale", RobustScaler()),
                        ]
                    ),
                    SKEWED_NUMERIC_COLUMNS,
                ),
                (
                    "num_rest",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    OTHER_NUMERIC_COLUMNS,
                ),
                (
                    "cat_ohe",
                    Pipeline(
                        [
                            ("rare", RareCategoryGrouper(min_frequency=10)),
                            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ]
                    ),
                    MODEL_CATEGORICAL_COLUMNS,
                ),
            ],
            remainder="drop",
            sparse_threshold=0.0,
            verbose_feature_names_out=False,
        )
    else:
        raise ValueError(f"unknown preprocessing: {name}; expected one of {PREPROCESSINGS}")

    return Pipeline([("engineer", BookingFeatureEngineer()), ("columns", columns)])
````

## `classification/models.py`

8 variants (4 families x baseline/tuned), TUNED_PARAMS, build_model/build_pipeline.

````python
"""The eight model variants: four model families, each baseline + tuned.

| family  | model                 | preprocessing |
|---------|-----------------------|---------------|
| logreg  | LogisticRegression    | scaled_ohe    |
| rf      | RandomForestClassifier| scaled_ohe    |
| lgbm    | LightGBMClassifier    | native_cat    |
| xgboost | XGBClassifier         | native_cat    |

Every family has two variants:

- ``<family>_baseline``: simple hand-chosen defaults.
- ``<family>_tuned``: hyperparameters from the Optuna search, stored in
  ``TUNED_PARAMS`` (the ``tune`` step writes them here before the matrix runs).
"""
from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from classification.features import build_preprocessor

VARIANT_NAMES = (
    "logreg_baseline",
    "logreg_tuned",
    "rf_baseline",
    "rf_tuned",
    "lgbm_baseline",
    "lgbm_tuned",
    "xgboost_baseline",
    "xgboost_tuned",
)

FAMILIES = ("linear", "bagging", "boosting")

FAMILY = {
    "logreg_baseline": "linear",
    "logreg_tuned": "linear",
    "rf_baseline": "bagging",
    "rf_tuned": "bagging",
    "lgbm_baseline": "boosting",
    "lgbm_tuned": "boosting",
    "xgboost_baseline": "boosting",
    "xgboost_tuned": "boosting",
}

PREPROCESSING = {
    "logreg_baseline": "scaled_ohe",
    "logreg_tuned": "scaled_ohe",
    "rf_baseline": "scaled_ohe",
    "rf_tuned": "scaled_ohe",
    "lgbm_baseline": "native_cat",
    "lgbm_tuned": "native_cat",
    "xgboost_baseline": "native_cat",
    "xgboost_tuned": "native_cat",
}

# Best hyperparameters found by ``python classification/run.py tune``.
TUNED_PARAMS = {
    "logreg": {"C": 0.054851021564690405, "penalty": "l2", "solver": "lbfgs"},
    "rf": {
        "n_estimators": 312,
        "max_depth": 30,
        "min_samples_leaf": 5,
        "max_features": 0.3,
        "criterion": "gini",
    },
    "lgbm": {
        "n_estimators": 817,
        "learning_rate": 0.012000311789986152,
        "num_leaves": 116,
        "min_child_samples": 23,
        "subsample": 0.9141000229914049,
        "subsample_freq": 1,
        "colsample_bytree": 0.8480131594857981,
        "reg_alpha": 0.006296924866701078,
        "reg_lambda": 0.07314408543803014,
        "min_data_per_group": 128,
        "cat_smooth": 74.70492491112037,
    },
    "xgboost": {
        "n_estimators": 1100,
        "learning_rate": 0.020152131944622776,
        "max_depth": 8,
        "min_child_weight": 4.785672369211071,
        "subsample": 0.9850682749170117,
        "colsample_bytree": 0.5578307199990513,
        "reg_lambda": 1.5040201715590906,
        "reg_alpha": 0.006792828974614087,
        "gamma": 0.23893405032994347,
    },
}


def build_model(name: str, seed: int = 42) -> Any:
    """Create one unfitted classifier for the given variant name."""
    if name == "logreg_baseline":
        return LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=2000, random_state=seed)
    if name == "logreg_tuned":
        params = TUNED_PARAMS["logreg"]
        return LogisticRegression(
            C=params["C"], penalty=params["penalty"], solver=params["solver"], max_iter=2000, random_state=seed
        )
    if name == "rf_baseline":
        return RandomForestClassifier(
            n_estimators=250,
            max_depth=None,
            min_samples_leaf=5,
            max_features="sqrt",
            n_jobs=-1,
            random_state=seed,
        )
    if name == "rf_tuned":
        params = TUNED_PARAMS["rf"]
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            criterion=params["criterion"],
            n_jobs=-1,
            random_state=seed,
        )
    if name == "lgbm_baseline":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            min_data_per_group=100,
            cat_smooth=10.0,
            verbosity=-1,
            n_jobs=4,
            random_state=seed,
        )
    if name == "lgbm_tuned":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(**TUNED_PARAMS["lgbm"], verbosity=-1, n_jobs=4, random_state=seed)
    if name == "xgboost_baseline":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=1000,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=8,
            eval_metric="logloss",
            verbosity=0,
            n_jobs=-1,
            random_state=seed,
        )
    if name == "xgboost_tuned":
        from xgboost import XGBClassifier

        return XGBClassifier(
            **TUNED_PARAMS["xgboost"],
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=8,
            eval_metric="logloss",
            verbosity=0,
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(f"unknown variant: {name}; expected one of {VARIANT_NAMES}")


def build_pipeline(name: str, seed: int = 42) -> Pipeline:
    """Full unfitted pipeline: feature engineering -> preprocessing -> model."""
    if name not in VARIANT_NAMES:
        raise ValueError(f"unknown variant: {name}; expected one of {VARIANT_NAMES}")
    return Pipeline(
        [
            ("preprocess", build_preprocessor(PREPROCESSING[name])),
            ("model", build_model(name, seed)),
        ]
    )


def select_variants(families: tuple[str, ...] = (), names: tuple[str, ...] = ()) -> list[str]:
    """Resolve --family / --variant command-line filters into variant names."""
    if names:
        for name in names:
            if name not in VARIANT_NAMES:
                raise ValueError(f"unknown variant: {name}; expected one of {VARIANT_NAMES}")
        return list(names)
    selected = [name for name in VARIANT_NAMES if not families or FAMILY[name] in families]
    if not selected:
        raise ValueError(f"no variants for families: {', '.join(families)}; expected {FAMILIES}")
    return selected
````

## `classification/run.py`

CLI: matrix, tune, dimreduce, sweep, audit.

````python
"""Experiment runner: cross-validation matrix, Optuna tuning, threshold sweep, holdout audit.

Everything here uses the development data (``data/processed/train.csv``) except
the ``audit`` subcommand, which reads the locked holdout exactly once.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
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
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.data import sha256_file
from classification.features import build_preprocessor
from classification.models import (
    FAMILIES,
    FAMILY,
    PREPROCESSING,
    build_model,
    build_pipeline,
    select_variants,
)
from classification.schema import PREBOOKING_COLUMNS, TARGET, assert_no_leakage, coarse_group_key, fine_group_key

RESULTS = ROOT / "classification" / "experiments" / "results" / "taskb"
DEFAULT_DATA = ROOT / "data" / "processed" / "train.csv"
DEFAULT_OUT = RESULTS
DEFAULT_TUNE_OUT = RESULTS / "tuning"
DEFAULT_SWEEP_OUT = RESULTS / "sweep"
DEFAULT_DIMREDUCE_OUT = RESULTS / "dimreduce"
DEFAULT_HOLDOUT = ROOT / "data" / "processed" / "holdout.csv"
DEFAULT_LOCK = ROOT / "data" / "processed" / "holdout.lock.json"

# Baseline variants compared under raw features, PCA and LDA in ``dimreduce``.
DIMREDUCE_MODELS = ("logreg_baseline", "rf_baseline", "lgbm_baseline", "xgboost_baseline")

# Number of Optuna trials per family (40 + 25 + 60 + 50 = 175 total).
TUNE_TRIALS = {
    "logreg": 40,
    "rf": 25,
    "lgbm": 60,
    "xgboost": 50,
}
TUNE_BASE_VARIANTS = {
    "logreg": "logreg_baseline",
    "rf": "rf_baseline",
    "lgbm": "lgbm_baseline",
    "xgboost": "xgboost_baseline",
}


def load_dev(path: Path) -> pd.DataFrame:
    """Read the development CSV and check the columns we expect."""
    frame = pd.read_csv(path)
    missing = [column for column in PREBOOKING_COLUMNS + [TARGET] if column not in frame.columns]
    if missing:
        raise SystemExit(f"BLOCKED: columns missing from {path}: {missing}")
    assert_no_leakage([column for column in frame.columns if column != TARGET])
    return frame


def metric_view(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float = 0.5,
    sample_weight: np.ndarray | None = None,
) -> dict[str, float]:
    """All metrics for one set of predicted probabilities."""
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    clipped = np.clip(proba, 1e-12, 1 - 1e-12)
    weights = {} if sample_weight is None else {"sample_weight": np.asarray(sample_weight, dtype=float)}
    return {
        "roc_auc": float(roc_auc_score(y_true, proba, **weights)),
        "pr_auc": float(average_precision_score(y_true, proba, **weights)),
        "f1": float(f1_score(y_true, pred, zero_division=0, **weights)),
        "brier": float(brier_score_loss(y_true, proba, **weights)),
        "log_loss": float(log_loss(y_true, clipped, labels=[0, 1], **weights)),
        "accuracy": float(accuracy_score(y_true, pred, **weights)),
        "precision": float(precision_score(y_true, pred, zero_division=0, **weights)),
        "recall": float(recall_score(y_true, pred, zero_division=0, **weights)),
        "positive_rate": float(y_true.mean()),
    }


def fine_block_sizes(fine_keys) -> np.ndarray:
    """How many rows share each fine group key (e.g. a reservation)."""
    values = pd.Series(np.asarray(fine_keys))
    return values.map(values.value_counts()).to_numpy(dtype=float)


def compute_all_views(y_true, proba, fine_keys, threshold: float = 0.5) -> dict[str, Any]:
    """Score predictions three ways.

    - ``row_weighted``: every row counts once.
    - ``block_uniform``: every fine group counts once (weight 1 / group size),
      so one big reservation cannot dominate the score.
    - ``singleton_only``: only rows that appear once in the data.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    sizes = fine_block_sizes(fine_keys)
    views: dict[str, Any] = {"row_weighted": metric_view(y, p, threshold)}
    try:
        views["block_uniform"] = metric_view(y, p, threshold, sample_weight=1.0 / sizes)
    except ValueError as exc:
        views["block_uniform"] = {"error": str(exc)}
    mask = sizes == 1
    n_singletons = int(mask.sum())
    if n_singletons and len(np.unique(y[mask])) == 2:
        views["singleton_only"] = metric_view(y[mask], p[mask], threshold)
    else:
        views["singleton_only"] = {}
    views["singleton_only"]["n_singletons"] = n_singletons
    return views


def find_f1_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """Exact F1-optimal probability threshold from the precision-recall curve."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    if len(np.unique(y)) < 2:
        return 0.5, 0.0
    precision, recall, thresholds = precision_recall_curve(y, p)
    if len(thresholds) == 0:
        return 0.5, 0.0
    numerator = 2.0 * precision[:-1] * recall[:-1]
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx]), float(f1[best_idx])


def _sorted_blocks(coarse_keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(coarse_keys, kind="stable")
    sorted_keys = coarse_keys[order]
    unique, _, lengths = np.unique(sorted_keys, return_index=True, return_counts=True)
    return order, unique, lengths


def _resample_block_indices(
    order: np.ndarray,
    n_blocks: int,
    lengths: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    drawn = rng.integers(0, n_blocks, size=n_blocks)
    counts = np.bincount(drawn, minlength=n_blocks)
    multiplicity = np.repeat(counts, lengths)
    return np.repeat(order, multiplicity)


def block_bootstrap_ci(y_true, proba, fine_keys, coarse_keys, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    """95% confidence intervals by resampling whole coarse groups (e.g. a booker).

    Each bootstrap sample draws coarse groups with replacement, which respects
    the fact that bookings from the same agent/customer are correlated.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    weights = 1.0 / fine_block_sizes(fine_keys)
    order, unique_blocks, lengths = _sorted_blocks(np.asarray(coarse_keys))
    n_blocks = len(unique_blocks)
    rng = np.random.default_rng(seed)
    row_aucs: list[float] = []
    block_aucs: list[float] = []
    for _ in range(n_boot):
        idx = _resample_block_indices(order, n_blocks, lengths, rng)
        yy, pp = y[idx], p[idx]
        if yy.min() == yy.max():
            continue
        row_aucs.append(float(roc_auc_score(yy, pp)))
        block_aucs.append(float(roc_auc_score(yy, pp, sample_weight=weights[idx])))

    def ci(values: list[float]) -> dict[str, Any]:
        arr = np.asarray(values, dtype=float)
        return {
            "mean": float(arr.mean()) if len(arr) else None,
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else None,
            "ci_low": float(np.percentile(arr, 2.5)) if len(arr) else None,
            "ci_high": float(np.percentile(arr, 97.5)) if len(arr) else None,
            "n_boot": len(arr),
        }

    return {
        "n_blocks": n_blocks,
        "n_rows": len(y),
        "row_weighted_roc_auc": ci(row_aucs),
        "block_uniform_roc_auc": ci(block_aucs),
    }


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
    """Average gap between predicted probability and observed cancellation rate."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(proba, edges[1:-1]), 0, bins - 1)
    error = 0.0
    for bucket in range(bins):
        mask = index == bucket
        if not mask.any():
            continue
        error += float(mask.mean()) * abs(float(y_true[mask].mean()) - float(proba[mask].mean()))
    return error


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def trial_id(variant: str, seed: int, fold: int) -> str:
    return f"{variant}__seed{seed}__fold{fold}"


def run_fold(
    variant: str,
    seed: int,
    fold: int,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    fine_val: np.ndarray,
    coarse_val: np.ndarray,
    out: Path,
    data_sha256: str,
) -> dict[str, Any]:
    """Train one variant on one fold and score it on the held-out fold."""
    tid = trial_id(variant, seed, fold)
    started = time.perf_counter()
    record: dict[str, Any] = {
        "trial_id": tid,
        "variant": variant,
        "family": FAMILY[variant],
        "preprocessing": PREPROCESSING[variant],
        "seed": seed,
        "fold": fold,
        "data_sha256": data_sha256,
        "n_train": len(X_train),
        "n_val": len(X_val),
        "status": "failed",
        "error": None,
        "metrics": None,
        "views": None,
        "bootstrap": None,
        "wall_s": None,
        "artifacts": {},
        "finished_at": None,
    }
    try:
        pipeline = build_pipeline(variant, seed=seed)
        record["config"] = {
            "estimator": type(pipeline.named_steps["model"]).__name__,
            "pipeline_steps": list(pipeline.named_steps),
        }
        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_val)[:, 1]
        views = compute_all_views(y_val, proba, fine_val)
        record["views"] = views
        record["metrics"] = views["row_weighted"]
        if seed == 42:
            # Confidence intervals only for the main seed, to keep records small.
            record["bootstrap"] = block_bootstrap_ci(y_val, proba, fine_val, coarse_val)
        record["status"] = "ok"
        pred_path = out / "predictions" / f"{tid}.npz"
        np.savez_compressed(
            pred_path,
            y_true=y_val,
            proba=proba,
            fine_keys=np.asarray(fine_val, dtype=np.uint64),
            coarse_keys=np.asarray(coarse_val, dtype=np.uint64),
        )
        record["artifacts"]["predictions"] = str(pred_path)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc(limit=6)
    record["wall_s"] = round(time.perf_counter() - started, 3)
    record["finished_at"] = datetime.now(timezone.utc).isoformat()
    trial_path = out / "trials" / f"{tid}.json"
    record["artifacts"]["trial_json"] = str(trial_path)
    trial_path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return record


def read_existing_trial_ids(out: Path) -> set[str]:
    """Trial IDs already written, so the matrix can resume where it stopped."""
    existing: set[str] = set()
    jsonl_path = out / "trials.jsonl"
    if jsonl_path.exists() and jsonl_path.stat().st_size > 0:
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("trial_id"):
                existing.add(str(record["trial_id"]))
    for trial_file in (out / "trials").glob("*.json"):
        existing.add(trial_file.stem)
    return existing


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
        return 1
    frame = load_dev(data_path)

    folds = args.folds
    if folds < 2:
        print("BLOCKED: --folds must be at least 2")
        return 1
    y = frame[TARGET].to_numpy(dtype=int)
    if len(np.unique(y)) != 2:
        print(f"BLOCKED: target {TARGET} is not binary in {data_path}")
        return 1
    X = frame[PREBOOKING_COLUMNS].copy()
    groups = coarse_group_key(frame)
    fine_keys = fine_group_key(frame)

    variants = select_variants(tuple(f for f in args.family if f != "all"), tuple(args.variant))
    if not variants:
        print("BLOCKED: no variants selected")
        return 1

    out = Path(args.out)
    for sub in ("trials", "predictions"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    jsonl_path = out / "trials.jsonl"
    if not jsonl_path.exists():
        jsonl_path.write_text("", encoding="utf-8")

    existing_trial_ids = read_existing_trial_ids(out)

    seeds = [int(value) for value in args.seeds.split(",") if value.strip()] if args.seeds else [args.seed]
    manifest_path = out / "matrix_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    manifest.update(
        {
            "status": "running",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "data": str(data_path),
            "data_sha256": sha256_file(data_path),
            "rows": len(frame),
            "target": TARGET,
            "seeds": seeds,
            "folds": folds,
            "grouped": True,
            "variants": sorted(set(variants) | set(manifest.get("variants", []))),
            "versions": {
                "python": platform.python_version(),
                "sklearn": sklearn.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    records: list[dict[str, Any]] = []
    for seed in seeds:
        # Whole coarse groups (same booker/agent) always stay in one fold.
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        fold_indices = list(splitter.split(X, y, groups))
        for variant in variants:
            for fold, (train_idx, val_idx) in enumerate(fold_indices):
                tid = trial_id(variant, seed, fold)
                if tid in existing_trial_ids:
                    print(f"SKIP {tid}: already exists")
                    continue
                record = run_fold(
                    variant,
                    seed,
                    fold,
                    X.iloc[train_idx],
                    y[train_idx],
                    X.iloc[val_idx],
                    y[val_idx],
                    fine_keys[val_idx],
                    groups[val_idx],
                    out,
                    manifest["data_sha256"],
                )
                records.append(record)
                append_jsonl(jsonl_path, record)
                existing_trial_ids.add(tid)
                metrics = record["metrics"] or {}
                print(
                    f"{record['status'].upper():7} {record['trial_id']:48} "
                    f"roc_auc={metrics.get('roc_auc', float('nan')):.4f} wall={record['wall_s']:.2f}s"
                )
                if record["status"] == "failed":
                    print(f"  error: {record['error']}")

    write_metrics_table(records, out / "last_run_metrics.md")
    manifest["status"] = "complete"
    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    manifest["resumed_existing_trials"] = len(existing_trial_ids) - len(records)
    manifest["trials_this_run"] = len(records)
    manifest["succeeded_this_run"] = sum(1 for record in records if record["status"] == "ok")
    manifest["failed_this_run"] = sum(1 for record in records if record["status"] == "failed")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"trials={len(records)} ok={manifest['succeeded_this_run']} failed={manifest['failed_this_run']} "
        f"resumed={manifest['resumed_existing_trials']}"
    )
    print(f"metrics table -> {out / 'last_run_metrics.md'}")
    if records and manifest["succeeded_this_run"] == 0:
        print("BLOCKED: no successful trials; see trials.jsonl for exact errors")
        return 1
    return 0


def suggest_params(family: str, trial: Any) -> dict[str, Any]:
    """Map an Optuna trial to ``model__...`` hyperparameters for one family."""
    if family == "logreg":
        penalty = trial.suggest_categorical("penalty", ["l2", "l1"])
        return {
            "model__C": trial.suggest_float("C", 1e-3, 100.0, log=True),
            "model__penalty": penalty,
            "model__solver": "liblinear" if penalty == "l1" else "lbfgs",
        }
    if family == "rf":
        return {
            "model__n_estimators": trial.suggest_int("n_estimators", 200, 500),
            "model__max_depth": trial.suggest_int("max_depth", 10, 30),
            "model__min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 50),
            "model__max_features": trial.suggest_categorical("max_features", ["sqrt", 0.3, 0.5]),
            "model__criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
        }
    if family == "lgbm":
        return {
            "model__n_estimators": trial.suggest_int("n_estimators", 150, 1200),
            "model__learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "model__num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "model__min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
            "model__subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "model__subsample_freq": 1,
            "model__colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "model__reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "model__reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "model__min_data_per_group": trial.suggest_int("min_data_per_group", 50, 300),
            "model__cat_smooth": trial.suggest_float("cat_smooth", 5.0, 80.0),
        }
    if family == "xgboost":
        return {
            "model__n_estimators": trial.suggest_int("n_estimators", 300, 1200, step=100),
            "model__learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "model__max_depth": trial.suggest_int("max_depth", 3, 8),
            "model__min_child_weight": trial.suggest_float("min_child_weight", 1.0, 30.0, log=True),
            "model__subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "model__colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "model__reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "model__reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "model__gamma": trial.suggest_float("gamma", 0.0, 3.0),
        }
    raise ValueError(f"unknown tuning family: {family}")


def cmd_tune(args) -> int:
    """Search hyperparameters per family with Optuna (TPE sampler, median pruner).

    Objective: mean 5-fold coarse-grouped out-of-fold ROC-AUC on development rows.
    Each family gets its own SQLite study, so an interrupted run resumes.
    """
    import optuna
    from sklearn.base import clone

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"BLOCKED: development CSV not found: {data_path}")
        return 1
    frame = load_dev(data_path)
    data_hash = sha256_file(data_path)
    X = frame[PREBOOKING_COLUMNS].copy()
    y = frame[TARGET].to_numpy(dtype=int)
    groups = coarse_group_key(frame)
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_indices = list(splitter.split(X, y, groups))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    families = args.family or ["logreg", "rf", "lgbm", "xgboost"]

    for family in families:
        base = build_pipeline(TUNE_BASE_VARIANTS[family], seed=args.seed)
        n_trials = args.trials if args.trials is not None else TUNE_TRIALS[family]

        def objective(trial, base=base, family=family):
            params = suggest_params(family, trial)
            fold_scores: list[float] = []
            for step, (train_idx, val_idx) in enumerate(fold_indices, start=1):
                estimator = clone(base).set_params(**params)
                estimator.fit(X.iloc[train_idx], y[train_idx])
                proba = estimator.predict_proba(X.iloc[val_idx])[:, 1]
                fold_scores.append(float(roc_auc_score(y[val_idx], proba)))
                trial.report(float(np.mean(fold_scores)), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return float(np.mean(fold_scores))

        started = time.perf_counter()
        json_path = out / f"{family}_optuna.json"
        csv_path = out / f"{family}_trials.csv"
        storage_path = out / f"{family}_study.db"
        if getattr(args, "fresh", False) and storage_path.exists():
            storage_path.unlink()

        def persist(study, trial=None):
            completed = [t for t in study.trials if t.value is not None]
            if not completed:
                return
            ranked = sorted(completed, key=lambda t: -t.value)
            pruned_count = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
            payload = {
                "engine": "optuna",
                "sampler": "TPESampler(multivariate=True)",
                "pruner": "MedianPruner(n_startup_trials=5, n_warmup_steps=3)",
                "family": family,
                "base_variant": TUNE_BASE_VARIANTS[family],
                "scoring": "row_auc",
                "cv": "StratifiedGroupKFold(coarse_group_key)",
                "data_sha256": data_hash,
                "folds": args.folds,
                "seed": args.seed,
                "n_trials_requested": n_trials,
                "n_trials_completed": len(completed),
                "n_trials_pruned": int(pruned_count),
                "rows": len(frame),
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

        # The study name includes data hash, folds and seed so stale studies are never reused.
        study_name = f"{family}_{data_hash[:8]}_f{args.folds}_s{args.seed}"
        sampler = optuna.samplers.TPESampler(seed=args.seed, multivariate=True, n_startup_trials=8)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3)
        study = optuna.create_study(
            study_name=study_name,
            direction="maximize",
            sampler=sampler,
            pruner=pruner,
            storage=f"sqlite:///{storage_path.as_posix()}",
            load_if_exists=True,
        )
        study.optimize(objective, n_trials=n_trials, callbacks=[persist], catch=(Exception,))
        persist(study)
        study.trials_dataframe(attrs=("number", "state", "value", "duration", "params")).to_csv(csv_path, index=False)

        completed = [trial for trial in study.trials if trial.value is not None]
        if not completed:
            print(f"BLOCKED: no completed trials for {family}")
            return 1
        ranked = sorted(completed, key=lambda trial: -trial.value)
        pruned_count = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
        print(f"== {family} (base {TUNE_BASE_VARIANTS[family]}, row_auc) ==")
        print(
            f"rows={len(frame)} folds={args.folds} completed={len(completed)} "
            f"pruned={pruned_count} elapsed={time.perf_counter() - started:.1f}s"
        )
        print(f"best_cv_row_auc={ranked[0].value:.4f} params={ranked[0].params}")
        print(f"json -> {json_path}")
    return 0


def cmd_dimreduce(args) -> int:
    """Compare raw features, PCA and LDA on the baseline models (dev data only)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import Pipeline

    data_path = Path(args.data)
    frame = load_dev(data_path)
    X = frame[PREBOOKING_COLUMNS].copy()
    y = frame[TARGET].to_numpy(dtype=int)
    groups = coarse_group_key(frame)
    fine_keys = fine_group_key(frame)
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_indices = list(splitter.split(X, y, groups))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # PCA variance curve: the reducer is fitted per training fold, never on validation rows.
    curves = []
    for train_idx, _ in fold_indices:
        Xt = np.asarray(build_preprocessor("scaled_ohe").fit_transform(X.iloc[train_idx]), dtype=float)
        pca = PCA(n_components=min(Xt.shape[0], Xt.shape[1]), random_state=args.seed)
        pca.fit(Xt)
        curves.append(np.cumsum(pca.explained_variance_ratio_))
    max_n = min(len(curve) for curve in curves)
    mean_curve = np.mean([curve[:max_n] for curve in curves], axis=0)
    grid = sorted({n for n in (5, 10, 20, 30, 50, 75, 100, 150, 200, 300) if n <= max_n} | {max_n})
    pca_rows = [
        {"n_components": n, "cumulative_variance": round(float(mean_curve[n - 1]), 6)}
        for n in grid
    ]
    retained = next((row["n_components"] for row in pca_rows if row["cumulative_variance"] >= 0.95), grid[-1])
    pd.DataFrame(pca_rows).to_csv(out / "pca-variance.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([row["n_components"] for row in pca_rows], [row["cumulative_variance"] for row in pca_rows], marker="o")
    ax.axhline(0.95, linestyle="--", color="red", label="95% threshold")
    ax.axvline(retained, linestyle=":", color="green", label=f"retained n={retained}")
    ax.set_xlabel("n_components")
    ax.set_ylabel("Cumulative explained variance ratio")
    ax.set_title("PCA cumulative explained variance (fitted inside training folds)")
    ax.legend()
    fig.savefig(out / "pca-variance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    def make_pipeline(model_name: str, condition: str) -> Pipeline:
        steps = [("preprocess", build_preprocessor("scaled_ohe"))]
        if condition == "pca":
            steps.append(("reduce", PCA(n_components=0.95, random_state=args.seed)))
        elif condition == "lda":
            steps.append(("reduce", LinearDiscriminantAnalysis()))
        steps.append(("model", build_model(model_name, args.seed)))
        return Pipeline(steps)

    comparison = []
    for model_name in args.models or DIMREDUCE_MODELS:
        for condition in ("raw", "pca", "lda"):
            rows, blocks, singles, prs, walls = [], [], [], [], []
            n_features = None
            for train_idx, val_idx in fold_indices:
                started = time.perf_counter()
                pipeline = make_pipeline(model_name, condition)
                pipeline.fit(X.iloc[train_idx], y[train_idx])
                proba = pipeline.predict_proba(X.iloc[val_idx])[:, 1]
                views = compute_all_views(y[val_idx], proba, fine_keys[val_idx])
                rows.append(views["row_weighted"]["roc_auc"])
                prs.append(views["row_weighted"]["pr_auc"])
                blocks.append(views["block_uniform"].get("roc_auc", np.nan))
                singles.append(views["singleton_only"].get("roc_auc", np.nan))
                walls.append(time.perf_counter() - started)
                n_features = int(pipeline[:-1].transform(X.iloc[val_idx]).shape[1])
            comparison.append(
                {
                    "condition": condition,
                    "model": model_name,
                    "n_features": n_features,
                    "row_weighted_roc_auc_mean": round(float(np.mean(rows)), 6),
                    "row_weighted_roc_auc_std": round(float(np.std(rows)), 6),
                    "row_weighted_pr_auc_mean": round(float(np.mean(prs)), 6),
                    "block_uniform_roc_auc_mean": round(float(np.nanmean(blocks)), 6),
                    "singleton_roc_auc_mean": round(float(np.nanmean(singles)), 6),
                    "wall_s_mean": round(float(np.mean(walls)), 3),
                }
            )
            print(
                f"{condition:5} {model_name:18} row={np.mean(rows):.4f} "
                f"block={np.nanmean(blocks):.4f} singleton={np.nanmean(singles):.4f} pr={np.mean(prs):.4f}"
            )
    pd.DataFrame(comparison).to_csv(out / "dimreduce_comparison.csv", index=False)

    summary = {
        "status": "complete",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "data": str(data_path),
        "data_sha256": sha256_file(data_path),
        "rows": len(frame),
        "target": TARGET,
        "folds": args.folds,
        "seed": args.seed,
        "cumulative_target": 0.95,
        "retained_n_components": retained,
        "pca_rows": pca_rows,
        "comparison": comparison,
    }
    (out / "dimreduce_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"retained n_components (95% variance): {retained}")
    print(f"outputs -> {out}")
    return 0


def load_predictions(results: Path, variant: str, seed: int) -> dict[str, Any]:
    """Load and concatenate the out-of-fold predictions of one variant."""
    pattern = f"{variant}__seed{seed}__fold*.npz"
    files = sorted((results / "predictions").glob(pattern))
    if not files:
        raise SystemExit(f"BLOCKED: no prediction files matching {pattern} in {results / 'predictions'}")
    y_parts, p_parts, fine_parts, coarse_parts = [], [], [], []
    for path in files:
        with np.load(path) as data:
            y_parts.append(data["y_true"])
            p_parts.append(data["proba"])
            if "fine_keys" in data:
                fine_parts.append(data["fine_keys"])
            if "coarse_keys" in data:
                coarse_parts.append(data["coarse_keys"])
    return {
        "y_true": np.concatenate(y_parts),
        "proba": np.concatenate(p_parts),
        "folds": len(files),
        "fine_keys": np.concatenate(fine_parts) if fine_parts else None,
        "coarse_keys": np.concatenate(coarse_parts) if coarse_parts else None,
    }


def cmd_sweep(args) -> int:
    """Calibration numbers, calibration curve, and threshold sweep on OOF predictions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = Path(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    calibration = {}
    for variant in args.variant or [v for v in ("logreg_tuned", "rf_tuned", "lgbm_tuned", "xgboost_tuned")]:
        try:
            prediction = load_predictions(results, variant, args.seed)
        except SystemExit as exc:
            print(str(exc))
            continue
        y_true, proba = prediction["y_true"], prediction["proba"]
        entry = {
            "folds": prediction["folds"],
            "rows": len(y_true),
            "brier": float(brier_score_loss(y_true, proba)),
            "log_loss": float(log_loss(y_true, np.clip(proba, 1e-12, 1 - 1e-12), labels=[0, 1])),
            "ece_10": expected_calibration_error(y_true, proba, bins=10),
        }
        if prediction["fine_keys"] is not None and prediction["coarse_keys"] is not None:
            entry["block_bootstrap_ci"] = block_bootstrap_ci(
                y_true, proba, prediction["fine_keys"], prediction["coarse_keys"]
            )
        calibration[variant] = entry
    (out / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")

    # Reliability diagram: average predicted probability vs observed rate per bucket.
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect")
    for variant in calibration:
        prediction = load_predictions(results, variant, args.seed)
        y_true, proba = prediction["y_true"], prediction["proba"]
        edges = np.linspace(0.0, 1.0, 11)
        index = np.clip(np.digitize(proba, edges[1:-1]), 0, 9)
        xs, ys = [], []
        for bucket in range(10):
            mask = index == bucket
            if mask.any():
                xs.append(float(proba[mask].mean()))
                ys.append(float(y_true[mask].mean()))
        ax.plot(xs, ys, marker="o", label=variant)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed cancellation rate")
    ax.set_title("Calibration (dev out-of-fold)")
    ax.legend(fontsize=7)
    fig.savefig(out / "calibration_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    champion = args.champion or (args.variant[0] if args.variant else "lgbm_tuned")
    prediction = load_predictions(results, champion, args.seed)
    y_true, proba, folds = prediction["y_true"], prediction["proba"], prediction["folds"]
    thresholds = [round(t, 2) for t in np.arange(0.10, 0.9001, 0.05)]
    scale = args.bookings / len(y_true)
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
        row = {
            "threshold": threshold,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "caught_per_10k": round(tp * scale, 1),
            "missed_per_10k": round(fn * scale, 1),
            "false_alarms_per_10k": round(fp * scale, 1),
            "flagged_per_10k": round((tp + fp) * scale, 1),
        }
        for label, fn_weight, fp_weight in (("cost_1_2", 1.0, 2.0), ("cost_1_3", 1.0, 3.0)):
            row[label] = round((fn_weight * fn + fp_weight * fp) * scale, 1)
        rows.append(row)
    exact_thr, exact_f1 = find_f1_threshold(y_true, proba)
    best_f1 = max(rows, key=lambda row: row["f1"])
    payload = {
        "results_dir": str(results),
        "variant": champion,
        "seed": args.seed,
        "folds": folds,
        "rows": len(y_true),
        "bookings": args.bookings,
        "best_f1_threshold": round(float(exact_thr), 6),
        "best_f1_exact": round(float(exact_f1), 6),
        "best_f1_grid_threshold": best_f1["threshold"],
        "table": rows,
    }
    (out / "threshold_sweep.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Threshold sweep (development OOF)",
        "",
        f"Variant `{champion}`, seed {args.seed}, {folds} folds, {len(y_true)} rows, scaled to {args.bookings:,} bookings.",
        f"Exact OOF F1-optimal threshold: **{exact_thr:.4f}** (F1={exact_f1:.4f}); best 0.05-grid point: **{best_f1['threshold']:.2f}** (F1={best_f1['f1']:.4f}).",
        "",
        "| thr | precision | recall | F1 | flagged/10k | caught/10k | missed/10k | false alarms/10k | cost FN:FP=1:2 | cost FN:FP=1:3 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['threshold']:.2f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | "
            f"{row['flagged_per_10k']:.0f} | {row['caught_per_10k']:.0f} | {row['missed_per_10k']:.0f} | "
            f"{row['false_alarms_per_10k']:.0f} | {row['cost_1_2']:.0f} | {row['cost_1_3']:.0f} |"
        )
    (out / "threshold_sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"calibration -> {out / 'calibration.json'}")
    print(f"sweep        -> {out / 'threshold_sweep.md'}")
    return 0


def save_curves(y_true: np.ndarray, proba: np.ndarray, out: Path, threshold: float) -> list[str]:
    """Save ROC, precision-recall and confusion-matrix plots for the holdout audit."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_curve, roc_curve

    artifacts = []
    fpr, tpr, _ = roc_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label="model")
    ax.plot([0, 1], [0, 1], linestyle="--", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Holdout ROC")
    ax.legend()
    path = out / "holdout_roc.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(str(path))

    precision, recall, _ = precision_recall_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(recall, precision, label="model")
    ax.axhline(y_true.mean(), linestyle="--", label="prevalence")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Holdout PR")
    ax.legend()
    path = out / "holdout_pr.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(str(path))

    matrix = confusion_matrix(y_true, (proba >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay(matrix, display_labels=["not canceled", "canceled"]).plot(ax=ax, colorbar=False)
    ax.set_title(f"Holdout confusion @ {threshold:.2f}")
    path = out / "holdout_confusion.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(str(path))
    return artifacts


def cmd_audit(args) -> int:
    """Single final evaluation of the chosen variant on the locked holdout.

    Requires ``--confirm-final`` because the holdout is meant to be read once.
    """
    if not args.confirm_final:
        print("REFUSED: final holdout audit requires --confirm-final. Selection must be finished first.")
        return 2
    out = Path(args.results)
    audit_dir = out / "final_audit"
    audit_path = audit_dir / "final_audit.json"
    if audit_path.exists() and not args.force_overwrite:
        print(f"REFUSED: {audit_path} already exists; the holdout has already been read. Pass --force-overwrite to re-read.")
        return 2

    dev_path = Path(args.data)
    holdout_path = Path(args.holdout)
    lock_path = Path(args.lock)
    for path in (dev_path, holdout_path, lock_path):
        if not path.exists():
            print(f"BLOCKED: required file missing: {path}")
            return 1

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    current_hash = sha256_file(holdout_path)
    if lock.get("status") != "LOCKED" or current_hash != str(lock.get("holdout_sha256", "")):
        print(
            f"BLOCKED: holdout lock mismatch (expected {str(lock.get('holdout_sha256', ''))[:12]}, "
            f"found {current_hash[:12]})"
        )
        return 1

    dev = pd.read_csv(dev_path)
    holdout = pd.read_csv(holdout_path)
    assert_no_leakage([column for column in dev.columns if column != TARGET])
    assert_no_leakage([column for column in holdout.columns if column != TARGET])

    variant = args.variant
    if variant is None:
        print("BLOCKED: --variant is required (choose the champion from the development results)")
        return 1

    y_dev = dev[TARGET].to_numpy(dtype=int)
    y_hold = holdout[TARGET].to_numpy(dtype=int)
    pipeline = build_pipeline(variant, seed=args.seed)
    pipeline.fit(dev[PREBOOKING_COLUMNS], y_dev)
    proba = pipeline.predict_proba(holdout[PREBOOKING_COLUMNS])[:, 1]

    fine_hold = fine_group_key(holdout)
    coarse_hold = coarse_group_key(holdout)
    audit_dir.mkdir(parents=True, exist_ok=True)
    threshold = float(args.threshold)
    views_at_05 = compute_all_views(y_hold, proba, fine_hold, threshold=0.5)
    views_at_tuned = compute_all_views(y_hold, proba, fine_hold, threshold=threshold)
    bootstrap = block_bootstrap_ci(y_hold, proba, fine_hold, coarse_hold)
    metrics_at_05 = views_at_05["row_weighted"]
    metrics_at_tuned = views_at_tuned["row_weighted"]
    artifacts = save_curves(y_hold, proba, audit_dir, threshold)

    from sklearn.inspection import permutation_importance

    importance = permutation_importance(
        pipeline,
        holdout[PREBOOKING_COLUMNS],
        y_hold,
        scoring="roc_auc",
        n_repeats=max(1, args.n_repeats),
        random_state=args.seed,
        n_jobs=1,
    )
    # Raw column names only, because feature engineering happens inside the pipeline.
    importance_rows = sorted(
        [
            {
                "feature": feature,
                "importance_mean": float(importance.importances_mean[index]),
                "importance_std": float(importance.importances_std[index]),
            }
            for index, feature in enumerate(PREBOOKING_COLUMNS)
        ],
        key=lambda row: row["importance_mean"],
        reverse=True,
    )
    importance_path = audit_dir / "permutation_importance.csv"
    with importance_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("feature", "importance_mean", "importance_std"))
        writer.writeheader()
        writer.writerows(importance_rows)
    artifacts.append(str(importance_path))

    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(y_hold, (proba >= threshold).astype(int), labels=[0, 1])
    matrix_05 = confusion_matrix(y_hold, (proba >= 0.5).astype(int), labels=[0, 1])
    audit = {
        "status": "final_audit_complete",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "confirm_final": True,
        "variant": variant,
        "seed": args.seed,
        "threshold": threshold,
        "dev_rows": len(dev),
        "holdout_rows": len(holdout),
        "dev_sha256": sha256_file(dev_path),
        "holdout_sha256": current_hash,
        "lock_verified": True,
        "metrics_at_0_5": metrics_at_05,
        "metrics_at_tuned_threshold": metrics_at_tuned,
        "views_at_0_5": views_at_05,
        "views_at_tuned_threshold": views_at_tuned,
        "block_bootstrap_ci": bootstrap,
        "confusion_matrix": {
            "tn": int(matrix[0][0]),
            "fp": int(matrix[0][1]),
            "fn": int(matrix[1][0]),
            "tp": int(matrix[1][1]),
        },
        "confusion_matrix_at_0_5": {
            "tn": int(matrix_05[0][0]),
            "fp": int(matrix_05[0][1]),
            "fn": int(matrix_05[1][0]),
            "tp": int(matrix_05[1][1]),
        },
        "top_permutation_importance": importance_rows[:10],
        "artifacts": artifacts,
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    audit_path.write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    summary = {
        key: audit[key]
        for key in (
            "status",
            "variant",
            "metrics_at_0_5",
            "metrics_at_tuned_threshold",
            "confusion_matrix",
            "lock_verified",
        )
    }
    print(json.dumps(summary, indent=2))
    print(f"audit -> {audit_path}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Cross-validation matrix, Optuna tuning, PCA/LDA comparison, threshold sweep, holdout audit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("matrix", help="Run the model x seed x fold matrix on development data.")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", default=None)
    p.add_argument("--family", action="append", choices=list(FAMILIES) + ["all"], default=[])
    p.add_argument("--variant", action="append", default=[])
    p.set_defaults(func=cmd_matrix)

    p = sub.add_parser("tune", help="Optuna search per model family (TPE sampler + median pruner + SQLite).")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(DEFAULT_TUNE_OUT))
    p.add_argument("--family", action="append", choices=list(TUNE_BASE_VARIANTS), default=[])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trials", type=int, default=None, help="Override the per-family trial budget.")
    p.add_argument("--fresh", action="store_true", help="Delete existing SQLite study before searching.")
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("dimreduce", help="Compare raw features, PCA and LDA on baseline models.")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", default=str(DEFAULT_DIMREDUCE_OUT))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--models", action="append", default=[])
    p.set_defaults(func=cmd_dimreduce)

    p = sub.add_parser("sweep", help="Calibration and threshold sweep over out-of-fold predictions.")
    p.add_argument("--results", default=str(DEFAULT_OUT))
    p.add_argument("--out", default=str(DEFAULT_SWEEP_OUT))
    p.add_argument("--variant", action="append", default=[])
    p.add_argument("--champion", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bookings", type=int, default=10000)
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("audit", help="Single final holdout audit. Requires --confirm-final.")
    p.add_argument("--confirm-final", action="store_true")
    p.add_argument("--force-overwrite", action="store_true")
    p.add_argument("--results", default=str(DEFAULT_OUT))
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--holdout", default=str(DEFAULT_HOLDOUT))
    p.add_argument("--lock", default=str(DEFAULT_LOCK))
    p.add_argument("--variant", default=None)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-repeats", type=int, default=5)
    p.set_defaults(func=cmd_audit)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
````

## `classification/serve.py`

CLI: train final artifact, predict bookings.

````python
"""Train, save, load and serve the cancellation classifier.

    python classification/serve.py train --data data/processed/train.csv --variant lgbm_tuned
    python classification/serve.py predict --json '{"LeadTime": 30, ...}'
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.data import sha256_file
from classification.models import VARIANT_NAMES, build_pipeline
from classification.run import block_bootstrap_ci, compute_all_views, find_f1_threshold
from classification.schema import PREBOOKING_COLUMNS, TARGET, assert_no_leakage, coarse_group_key, fine_group_key

SEED = 42
DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"


def train_classification(
    data_path,
    seed: int = SEED,
    variant: str = "lgbm_tuned",
    out_dir=None,
    save: bool = True,
    threshold: float | None = None,
) -> dict[str, Any]:
    source = Path(data_path)
    frame = pd.read_csv(source)
    missing = [column for column in PREBOOKING_COLUMNS + [TARGET] if column not in frame.columns]
    if missing:
        raise ValueError(f"{source} is not a prepared train.csv; missing: {missing}")
    assert_no_leakage([column for column in frame.columns if column != TARGET])

    X = frame[PREBOOKING_COLUMNS]
    y = frame[TARGET].to_numpy(dtype=int)

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(frame), dtype=float)
    for train_idx, val_idx in splitter.split(X, y, coarse_group_key(frame)):
        fold_pipeline = build_pipeline(variant, seed=seed)
        fold_pipeline.fit(X.iloc[train_idx], y[train_idx])
        oof[val_idx] = fold_pipeline.predict_proba(X.iloc[val_idx])[:, 1]
    oof_threshold, oof_best_f1 = find_f1_threshold(y, oof)
    chosen_threshold = float(oof_threshold if threshold is None else threshold)
    fine_keys = fine_group_key(frame)
    views = compute_all_views(y, oof, fine_keys, chosen_threshold)
    cv_metrics = views["row_weighted"]
    cv_metrics["best_f1"] = float(oof_best_f1)
    cv_metrics["views"] = {name: value for name, value in views.items() if name != "row_weighted"}
    cv_metrics["block_bootstrap_ci"] = block_bootstrap_ci(y, oof, fine_keys, coarse_group_key(frame))

    pipeline = build_pipeline(variant, seed=seed)
    pipeline.fit(X, y)

    result: dict[str, Any] = {
        "task": "classification",
        "target": TARGET,
        "model": variant,
        "algorithm": type(pipeline.named_steps["model"]).__name__,
        "seed": seed,
        "rows": len(frame),
        "feature_columns": PREBOOKING_COLUMNS,
        "threshold": chosen_threshold,
        "oof_best_f1": float(oof_best_f1),
        "cv_metrics": cv_metrics,
        "data_path": str(source),
        "data_sha256": sha256_file(source),
        "sklearn_version": sklearn.__version__,
        "pipeline": pipeline,
    }
    if save:
        result["artifact_path"] = str(save_artifact(result, out_dir=out_dir))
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
        "algorithm": result["algorithm"],
        "pipeline": result["pipeline"],
        "threshold": float(result["threshold"]),
        "feature_columns": PREBOOKING_COLUMNS,
        "seed": result["seed"],
        "sklearn_version": result["sklearn_version"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_sha256": result["data_sha256"],
        "cv_metrics": result["cv_metrics"],
    }
    joblib.dump(payload, artifact_path, compress=3)

    digest = sha256_file(artifact_path)
    manifest = {
        "task": "classification",
        "target": TARGET,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": {
            name: {
                "artifact": artifact_path.name,
                "sha256": digest,
                "algorithm": result["algorithm"],
                "threshold": float(result["threshold"]),
                "features": len(PREBOOKING_COLUMNS),
                "rows": int(result["rows"]),
                "sklearn_version": result["sklearn_version"],
                "cv_roc_auc": result["cv_metrics"]["roc_auc"],
                "cv_f1": result["cv_metrics"]["f1"],
                "cv_brier": result["cv_metrics"]["brier"],
                "cv_log_loss": result["cv_metrics"]["log_loss"],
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
    frame = pd.DataFrame([rows]) if isinstance(rows, dict) else pd.DataFrame(rows)
    assert_no_leakage(frame.columns)
    missing = [column for column in art["feature_columns"] if column not in frame.columns]
    if missing:
        raise ValueError(f"input is missing pre-booking field(s): {missing}")
    X = frame[art["feature_columns"]]
    proba = art["pipeline"].predict_proba(X)[:, 1]
    cut = float(art["threshold"] if threshold is None else threshold)
    return [
        {
            "cancel_probability": float(p),
            "is_canceled_pred": int(p >= cut),
            "threshold": cut,
            "model_name": art["model_name"],
        }
        for p in proba
    ]


def cmd_train(args):
    result = train_classification(
        args.data,
        args.seed,
        args.variant,
        args.out_dir,
        save=not args.no_save,
        threshold=args.threshold,
    )
    summary = {
        "task": result["task"],
        "model": result["model"],
        "algorithm": result["algorithm"],
        "rows": result["rows"],
        "threshold": result["threshold"],
        "cv_metrics": result["cv_metrics"],
        "artifact": result.get("artifact_path"),
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_predict(args):
    rows = json.loads(args.json) if args.json else pd.read_csv(args.input)
    print(json.dumps(predict_cancel(args.artifact, rows, threshold=args.threshold), indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="serve.py", description="Train, save and serve the H2 cancellation classifier.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="Train on data/processed/train.csv and save the artifact + manifest.")
    p.add_argument("--data", default=str(ROOT / "data" / "processed" / "train.csv"))
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out-dir", default=str(DEFAULT_ARTIFACT_DIR))
    p.add_argument("--variant", choices=list(VARIANT_NAMES), default="lgbm_tuned")
    p.add_argument("--threshold", type=float, default=None, help="Optional fixed decision threshold (defaults to OOF F1-optimal).")
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="Score bookings with the saved classifier. Never retrains.")
    p.add_argument("--artifact", default=str(DEFAULT_ARTIFACT_DIR / "lgbm_tuned.joblib"))
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", help="CSV with the 17 pre-booking fields.")
    group.add_argument("--json", help="One booking as a JSON object with the 17 pre-booking fields.")
    p.add_argument("--threshold", type=float, default=None)
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
````

## `classification/report.py`

CLI: write-report (builds CLASSIFICATION-REPORT.md from results).

````python
"""Write CLASSIFICATION-REPORT.md from the files on disk.

    python classification/report.py write-report

Reads the development results in ``classification/experiments/results/taskb``,
the prepared data in ``data/processed``, and the served artifact manifest in
``classification/artifacts``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.features import (
    ENGINEERED_CATEGORICAL_COLUMNS,
    ENGINEERED_NUMERIC_COLUMNS,
    MODEL_CATEGORICAL_COLUMNS,
    MODEL_NUMERIC_COLUMNS,
)
from classification.models import VARIANT_NAMES
from classification.schema import PREBOOKING_COLUMNS

RESULTS = ROOT / "classification" / "experiments" / "results" / "taskb"
DATA_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "classification" / "artifacts"

# Plain-English explanation of each engineered feature, for the report table.
FEATURE_NOTES = {
    "TotalNights": "StaysInWeekendNights + StaysInWeekNights (length of stay)",
    "TotalStayCost": "ADR x TotalNights (total room cost of the booking)",
    "ArrivalMonthSin": "sin of arrival month (December and January are neighbours)",
    "ArrivalMonthCos": "cos of arrival month",
    "ArrivalDayOfWeek": (
        "Day of week of arrival (0=Mon .. 6=Sun) derived from ArrivalDateYear/Month/DayOfMonth; "
        "ArrivalDateYear itself is excluded from model inputs."
    ),
    "Agent_MarketSegment": "Agent + MarketSegment combined into one category",
}

DIMREDUCE_MODELS = ("logreg_baseline", "rf_baseline", "lgbm_baseline", "xgboost_baseline")

FAMILIES = ("logreg", "rf", "lgbm", "xgboost")
FAMILY_LABELS = {
    "logreg": "LogisticRegression",
    "rf": "RandomForestClassifier",
    "lgbm": "LGBMClassifier",
    "xgboost": "XGBClassifier",
}


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def load_trials(results: Path) -> list[dict[str, Any]]:
    path = results / "trials.jsonl"
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def fmt(value: Any, missing: str = "-") -> str:
    if value is None:
        return missing
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return missing
        return f"{value:.4f}"
    return str(value)


def _extract_cm(record: dict[str, Any], metrics: dict[str, Any]) -> tuple[int, int, int, int] | None:
    cm = record.get("confusion_matrix")
    if cm is None:
        cm = metrics.get("confusion_matrix")
    if isinstance(cm, dict):
        if all(k in cm for k in ("tn", "fp", "fn", "tp")):
            return int(cm["tn"]), int(cm["fp"]), int(cm["fn"]), int(cm["tp"])
        if all(k in cm for k in ("TN", "FP", "FN", "TP")):
            return int(cm["TN"]), int(cm["FP"]), int(cm["FN"]), int(cm["TP"])
    if isinstance(cm, (list, tuple)) and len(cm) == 2 and all(
        isinstance(row, (list, tuple)) and len(row) == 2 for row in cm
    ):
        return int(cm[0][0]), int(cm[0][1]), int(cm[1][0]), int(cm[1][1])
    if all(k in metrics for k in ("tn", "fp", "fn", "tp")):
        return int(metrics["tn"]), int(metrics["fp"]), int(metrics["fn"]), int(metrics["tp"])
    return None


def variant_comparison_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate all 8 variants across seeds/folds from ``trials.jsonl`` records."""
    metric_keys = ("roc_auc", "pr_auc", "f1", "accuracy", "precision", "recall", "brier", "log_loss")
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        if record.get("status") != "ok" or not isinstance(record.get("metrics"), dict):
            continue
        variant = record.get("variant")
        if variant:
            grouped.setdefault(str(variant), []).append(record)

    extra_variants = sorted(
        {str(r["variant"]) for r in records if r.get("variant") and str(r["variant"]) not in VARIANT_NAMES}
    )
    variants = list(VARIANT_NAMES) + extra_variants
    rows: list[dict[str, Any]] = []
    for variant in variants:
        ok_records = grouped.get(variant, [])
        row: dict[str, Any] = {"variant": variant}
        for key in metric_keys:
            vals = []
            for rec in ok_records:
                val = rec["metrics"].get(key)
                if val is None:
                    continue
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                if not math.isnan(fval) and not math.isinf(fval):
                    vals.append(fval)
            row[key] = statistics.fmean(vals) if vals else None

        cm_tuples = [cm for rec in ok_records if (cm := _extract_cm(rec, rec["metrics"])) is not None]
        if cm_tuples:
            tn = sum(c[0] for c in cm_tuples)
            fp = sum(c[1] for c in cm_tuples)
            fn = sum(c[2] for c in cm_tuples)
            tp = sum(c[3] for c in cm_tuples)
            row["confusion_matrix"] = f"{tn}/{fp}/{fn}/{tp}"
        else:
            row["confusion_matrix"] = None

        walls = []
        for rec in ok_records:
            w = rec.get("wall_s")
            if w is None:
                continue
            try:
                fw = float(w)
            except (TypeError, ValueError):
                continue
            if not math.isnan(fw) and not math.isinf(fw):
                walls.append(fw)
        row["wall_s"] = statistics.fmean(walls) if walls else None
        rows.append(row)
    return rows


def load_dimreduce_comparison(results: Path, summary: dict[str, Any] | None) -> list[dict[str, Any]]:
    csv_path = results / "dimreduce" / "dimreduce_comparison.csv"
    if csv_path.exists():
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            if rows:
                return rows
        except OSError:
            pass
    if isinstance(summary, dict) and isinstance(summary.get("comparison"), list):
        return summary["comparison"]
    return []


def paired_table(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare each family's tuned variant against its baseline on matching seed/fold."""
    pairs = (
        ("logreg_baseline", "logreg_tuned"),
        ("rf_baseline", "rf_tuned"),
        ("lgbm_baseline", "lgbm_tuned"),
        ("xgboost_baseline", "xgboost_tuned"),
    )
    by_variant: dict[str, dict[tuple[int, int], float]] = {}
    for record in records:
        if record.get("status") != "ok" or not isinstance(record.get("metrics"), dict):
            continue
        key = (int(record.get("seed", 0)), int(record.get("fold", 0)))
        by_variant.setdefault(str(record["variant"]), {})[key] = float(record["metrics"]["roc_auc"])
    rows = []
    for baseline, tuned in pairs:
        family = baseline.split("_")[0]
        if baseline not in by_variant or tuned not in by_variant:
            rows.append({"family": family, "baseline": baseline, "tuned": tuned, "status": "not run"})
            continue
        common = sorted(set(by_variant[baseline]) & set(by_variant[tuned]))
        deltas = [by_variant[tuned][key] - by_variant[baseline][key] for key in common]
        rows.append(
            {
                "family": family,
                "baseline": baseline,
                "tuned": tuned,
                "status": "ok",
                "baseline_mean": statistics.fmean([by_variant[baseline][key] for key in common]) if common else None,
                "tuned_mean": statistics.fmean([by_variant[tuned][key] for key in common]) if common else None,
                "delta_mean": statistics.fmean(deltas) if deltas else None,
                "delta_std": statistics.stdev(deltas) if len(deltas) > 1 else 0.0,
                "wins": sum(1 for delta in deltas if delta > 0),
                "folds": len(deltas),
            }
        )
    return rows


def render_report(results: Path, data_dir: Path, artifacts: Path) -> str:
    clean_report = load_json(data_dir / "clean_report.json", {})
    leakage = load_json(data_dir / "leakage_audit.json", {})
    lock = load_json(data_dir / "holdout.lock.json", {})
    spec = load_json(data_dir / "pipeline_spec.json", {})
    manifest = load_json(results / "matrix_manifest.json", {})
    records = load_trials(results)
    paired = paired_table(records)
    tuning = {family: load_json(results / "tuning" / f"{family}_optuna.json") for family in FAMILIES}
    calibration = load_json(results / "sweep" / "calibration.json", {})
    sweep = load_json(results / "sweep" / "threshold_sweep.json", {})
    audit = load_json(results / "final_audit" / "final_audit.json")
    served = load_json(artifacts / "manifest.json", {})

    lines = ["# CSE382 Task B - City Hotel (H2) Cancellation Classification", ""]

    lines += [
        "## 1. Problem framing and prediction point",
        "",
        "Binary classification of `IsCanceled` (Canceled + No-Show) for the City Hotel H2 dataset.",
        "Only information available when the guest clicks Book Now is used; anything recorded later is banned.",
        f"Prediction point: **{spec.get('prediction_point', 'the instant the guest clicks Book Now')}**.",
        "",
    ]

    glitch = clean_report.get("glitch_filter") or {}
    lines += [
        "## 2. Data understanding and split",
        "",
        f"- Raw rows: {clean_report.get('rows_raw', '?')}",
        f"- Impossible glitch rows dropped: {glitch.get('total_glitches_dropped', 0)} "
        f"(zero guests={glitch.get('zero_guests_dropped', 0)}, babies>4={glitch.get('anomalous_babies_dropped', 0)}, "
        f"ADR>1000={glitch.get('extreme_adr_dropped', 0)}, ADR<0={glitch.get('negative_adr_dropped', 0)})",
        f"- Valid room bookings kept: {clean_report.get('rows', '?')} "
        f"(fine groups={clean_report.get('fine_groups', '?')}, coarse groups={clean_report.get('coarse_groups', '?')})",
        f"- Cancellation rate: raw={clean_report.get('target_rate_raw', '?')} / "
        f"clean={clean_report.get('target_rate_clean', clean_report.get('target_rate_raw', '?'))}",
        f"- Train rows: {lock.get('rows_train', '?')} / locked holdout rows: {lock.get('rows_holdout', '?')}",
        f"- Cancellation rate: train={lock.get('positive_rate_train', '?')} / holdout={lock.get('positive_rate_holdout', '?')}",
        "- Split: 60,000-ish development rows and one held-out fold, grouped by coarse key so the same booker never "
        "appears in both parts. The holdout is read once, at the end.",
        "",
    ]

    banned = leakage.get("banned_columns", [])
    lines += [
        "## 3. Leakage audit",
        "",
        "Banned columns (recorded after the booking, or giving away the answer): "
        + ", ".join(f"`{column}`" for column in banned)
        + ".",
        "",
        f"Kept features ({len(leakage.get('feature_columns', []))}): "
        + ", ".join(f"`{column}`" for column in leakage.get("feature_columns", []))
        + ".",
        "",
        "### Leakage classification & audit notes (CSE382 Section 16)",
        "",
        "**Direct leaks (dropped in `schema.BANNED`):**",
        "- `ReservationStatus`: Post-outcome stay/cancellation status (`Canceled`, `Check-Out`, `No-Show`); directly encodes the target `IsCanceled`.",
        "- `ReservationStatusDate`: Date when the final reservation status was recorded; reveals both the outcome and its timing.",
        "",
        "**Post-booking & PMS-artifact leaks (dropped in `schema.BANNED`):**",
        "- `AssignedRoomType`: Final room type assigned at check-in or allocation, which can reflect post-booking upgrades or check-in events.",
        "- `BookingChanges`: Cumulative count of modifications made over the reservation's lifetime after initial booking.",
        "- `DaysInWaitingList`: Days spent on a waitlist between initial hold and confirmation (post-submission PMS workflow state).",
        "- Also banned in `schema.BANNED`: `ArrivalDateWeekNumber` (calendar mismatch in 53.8% of rows), `Company` (95% missing ID replaced by `IsCompany`), `IsCanceled` (target), and `SourceRowNumber` (row-order identifier).",
        "",
        "**Indirect, temporal, and PMS-artifact risks in pre-booking fields:**",
        "- `RequiredCarParkingSpaces`: Frequently updated at check-in or pre-arrival in PMS exports; non-zero values correlate near-deterministically with non-cancellation and act as a late-stage PMS artifact.",
        "- `DepositType`: `Non Refund` vs. `No Deposit` / `Refundable` reflects hotel payment/policy regimes and batch posting rules that strongly separate cancellation rates.",
        "- `TotalOfSpecialRequests`: Can be appended by guests or staff after booking; higher counts strongly signal engaged guests who rarely cancel.",
        "- `Country`: High-cardinality origin proxy that can encode channel/agent batching and historical regime shifts.",
        "- `PreviousCancellations`, `IsRepeatedGuest`, `PreviousBookingsNotCanceled`: Cumulative customer-history counters in the PMS snapshot; if a guest books multiple times inside the dataset window, snapshot totals can reflect concurrent/future activity (indirect temporal leakage) rather than true point-in-time history.",
        "- `ArrivalDateYear`: Excluded from model inputs (used only to derive `ArrivalDayOfWeek`) because future deployment years are unseen and calendar year memorizes historical regime shifts rather than generalizable behaviour.",
        "- `ADR` (Average Daily Rate): Retained as a valid pre-booking feature because the quoted nightly rate is known when the guest clicks Book Now (impossible PMS glitches `ADR < 0` or `ADR > 1000` are dropped, while `ADR == 0` complimentary/package bookings are kept).",
        "",
    ]

    lines += [
        "## 4. Features and preprocessing",
        "",
        f"Input: {len(PREBOOKING_COLUMNS)} raw pre-booking columns "
        f"({len(MODEL_NUMERIC_COLUMNS) - len(ENGINEERED_NUMERIC_COLUMNS)} numeric, "
        f"{len(MODEL_CATEGORICAL_COLUMNS) - len(ENGINEERED_CATEGORICAL_COLUMNS)} categorical).",
        f"Engineered: {len(ENGINEERED_NUMERIC_COLUMNS)} extra numeric features and "
        f"{len(ENGINEERED_CATEGORICAL_COLUMNS)} cross-category features, so the models see "
        f"{len(MODEL_NUMERIC_COLUMNS) + len(MODEL_CATEGORICAL_COLUMNS)} columns in total.",
        "",
        "| engineered feature | meaning |",
        "| --- | --- |",
    ]
    for feature in ENGINEERED_NUMERIC_COLUMNS + ENGINEERED_CATEGORICAL_COLUMNS:
        lines.append(f"| `{feature}` | {FEATURE_NOTES.get(feature, '')} |")
    lines += [
        "",
        "Six engineered features: two booking totals (`TotalNights`, `TotalStayCost`), "
        "month-on-a-circle seasonality (`ArrivalMonthSin`, `ArrivalMonthCos`), arrival day of week "
        "(`ArrivalDayOfWeek`), and one category pairing (`Agent_MarketSegment`) so the linear model "
        "can learn interactions. `ArrivalDateYear` is used only to derive `ArrivalDayOfWeek` and is "
        "excluded from model features.",
        "",
        "Two preprocessing branches, both fitted inside each training fold only (no target encoding):",
        "",
        "- `native_cat` (LightGBM, XGBoost): median-impute numbers with missing indicators; group rare "
        "categories (`Missing` kept separate) and hand them to the tree model as pandas categories.",
        "- `scaled_ohe` (LogisticRegression, RandomForest): median-impute numbers; signed log1p + robust "
        "scaling for skewed money/duration columns; standard scaling for the rest; rare-category grouping "
        "then one-hot encoding.",
        "",
    ]

    lines += [
        "## 5. Four model families and Optuna tuning",
        "",
        "| family | model | preprocessing | trials completed | best CV ROC-AUC | best params |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    preprocessing_by_family = {"logreg": "scaled_ohe", "rf": "scaled_ohe", "lgbm": "native_cat", "xgboost": "native_cat"}
    for family in FAMILIES:
        payload = tuning.get(family)
        if payload:
            lines.append(
                f"| {family} | {FAMILY_LABELS[family]} | {preprocessing_by_family[family]} | "
                f"{payload.get('n_trials_completed')} | {payload.get('best_value'):.4f} | "
                f"`{json.dumps(payload.get('best_params'))[:160]}` |"
            )
        else:
            lines.append(
                f"| {family} | {FAMILY_LABELS[family]} | {preprocessing_by_family[family]} | - | - | not run |"
            )
    lines += [
        "",
        "Tuning ran on `train.csv` only with 5-fold StratifiedGroupKFold (same coarse groups held "
        "together), scored by mean out-of-fold ROC-AUC, using Optuna's TPE sampler and a median pruner.",
        "",
    ]

    lines += [
        "## 6. Baseline vs tuned (3 seeds x 5 folds on development data)",
    ]
    if manifest:
        seeds = manifest.get("seeds", "?")
        folds = manifest.get("folds", "?")
        lines += [f"Matrix: {manifest.get('rows', '?')} rows, seeds {seeds}, {folds} folds per seed.", ""]
    lines += [
        "| family | baseline | tuned | baseline mean ROC-AUC | tuned mean ROC-AUC | delta | delta std | fold wins |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in paired:
        if row["status"] != "ok":
            lines.append(f"| {row['family']} | {row['baseline']} | {row['tuned']} | - | - | - | - | not run |")
        else:
            lines.append(
                f"| {row['family']} | {row['baseline']} | {row['tuned']} | "
                f"{row['baseline_mean']:.4f} | {row['tuned_mean']:.4f} | "
                f"{row['delta_mean']:+.4f} | {row['delta_std']:.4f} | {row['wins']}/{row['folds']} |"
            )
    lines.append("")

    full_rows = variant_comparison_table(records)
    lines += [
        "### Full model comparison (all 8 variants)",
        "",
        "| Variant | ROC-AUC | PR-AUC | F1 | Accuracy | Precision | Recall | Brier | Log Loss | Confusion Matrix (TN/FP/FN/TP) | Train Time (wall_s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for row in full_rows:
        wall_str = f"{row['wall_s']:.2f}" if row["wall_s"] is not None else "—"
        cm_str = row["confusion_matrix"] if row["confusion_matrix"] is not None else "—"
        lines.append(
            f"| {row['variant']} | {fmt(row['roc_auc'], '—')} | {fmt(row['pr_auc'], '—')} | "
            f"{fmt(row['f1'], '—')} | {fmt(row['accuracy'], '—')} | {fmt(row['precision'], '—')} | "
            f"{fmt(row['recall'], '—')} | {fmt(row['brier'], '—')} | {fmt(row['log_loss'], '—')} | "
            f"{cm_str} | {wall_str} |"
        )
    lines.append("")

    dim_summary = load_json(results / "dimreduce" / "dimreduce_summary.json")
    dim_rows = load_dimreduce_comparison(results, dim_summary)
    lines += ["### PCA & LDA dimensionality reduction", ""]
    if not dim_summary and not dim_rows:
        lines += ["Dimensionality reduction (PCA & LDA) not run yet.", ""]
    else:
        if isinstance(dim_summary, dict):
            retained = dim_summary.get("retained_n_components")
            target_var = dim_summary.get("cumulative_target", 0.95)
            try:
                target_pct = f"{float(target_var) * 100:.0f}%"
            except (TypeError, ValueError):
                target_pct = "95%"
            retained_str = str(retained) if retained is not None else "—"
            lines += [
                f"PCA explained-variance summary: `retained_n_components` = **{retained_str}** "
                f"for {target_pct} cumulative variance.",
                "",
            ]
        if dim_rows:
            by_model_cond: dict[tuple[str, str], dict[str, Any]] = {}
            seen_models: list[str] = []
            for r in dim_rows:
                model_name = str(r.get("model", ""))
                cond = str(r.get("condition", ""))
                if model_name and model_name not in seen_models:
                    seen_models.append(model_name)
                if model_name and cond:
                    by_model_cond[(model_name, cond)] = r
            models_to_show = list(DIMREDUCE_MODELS) + [m for m in seen_models if m not in DIMREDUCE_MODELS]

            def _cell_float(model_name: str, cond: str, field: str) -> str:
                entry = by_model_cond.get((model_name, cond))
                if not entry:
                    return "—"
                val = entry.get(field)
                if val is None or val == "":
                    return "—"
                try:
                    return fmt(float(val), "—")
                except (TypeError, ValueError):
                    return "—"

            def _cell_int(model_name: str, cond: str, field: str) -> str:
                entry = by_model_cond.get((model_name, cond))
                if not entry:
                    return "—"
                val = entry.get(field)
                if val is None or val == "":
                    return "—"
                try:
                    return str(int(float(val)))
                except (TypeError, ValueError):
                    return "—"

            lines += [
                "| Model | Original (`raw`) ROC-AUC | PCA ROC-AUC | LDA ROC-AUC | Original (`raw`) PR-AUC | PCA PR-AUC | LDA PR-AUC | Features (raw / PCA / LDA) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
            for model_name in models_to_show:
                feats = (
                    f"{_cell_int(model_name, 'raw', 'n_features')} / "
                    f"{_cell_int(model_name, 'pca', 'n_features')} / "
                    f"{_cell_int(model_name, 'lda', 'n_features')}"
                )
                lines.append(
                    f"| {model_name} | "
                    f"{_cell_float(model_name, 'raw', 'row_weighted_roc_auc_mean')} | "
                    f"{_cell_float(model_name, 'pca', 'row_weighted_roc_auc_mean')} | "
                    f"{_cell_float(model_name, 'lda', 'row_weighted_roc_auc_mean')} | "
                    f"{_cell_float(model_name, 'raw', 'row_weighted_pr_auc_mean')} | "
                    f"{_cell_float(model_name, 'pca', 'row_weighted_pr_auc_mean')} | "
                    f"{_cell_float(model_name, 'lda', 'row_weighted_pr_auc_mean')} | "
                    f"{feats} |"
                )
            lines.append("")
        else:
            lines += ["Comparison table (`dimreduce_comparison.csv`) not available.", ""]

    lines += ["## 7. Calibration and threshold optimization", ""]
    if calibration:
        lines += [
            "| model | Brier | log-loss | ECE (10 bins) |",
            "| --- | ---: | ---: | ---: |",
        ]
        for name, row in calibration.items():
            lines.append(f"| {name} | {row['brier']:.4f} | {row['log_loss']:.4f} | {row['ece_10']:.4f} |")
        lines.append("")
    if sweep:
        lines += [
            f"Champion `{sweep.get('variant')}`: best-F1 threshold **{sweep.get('best_f1_threshold')}** "
            f"(F1 {sweep.get('best_f1_exact')}). Full threshold table in `threshold_sweep.md`.",
            "",
        ]
    else:
        lines += ["Threshold sweep not run yet.", ""]

    lines += ["## 8. Champion, final holdout audit and served pipeline", ""]
    if audit:
        m05 = audit.get("metrics_at_0_5", {})
        mt = audit.get("metrics_at_tuned_threshold", {})
        lines += [
            f"Champion: `{audit.get('variant')}` (chosen using development folds only). "
            f"Holdout rows: {audit.get('holdout_rows')}, threshold: {audit.get('threshold')}.",
            "",
            "| metric | @0.50 | @tuned threshold |",
            "| --- | ---: | ---: |",
        ]
        for metric in ("roc_auc", "pr_auc", "f1", "brier", "log_loss", "accuracy", "precision", "recall"):
            lines.append(f"| {metric} | {fmt(m05.get(metric))} | {fmt(mt.get(metric))} |")
        lines += [
            "",
            f"Confusion matrix @tuned: {audit.get('confusion_matrix')}.",
            "Top permutation importances (raw input columns): "
            + ", ".join(
                f"`{row['feature']}` ({row['importance_mean']:+.4f})"
                for row in audit.get("top_permutation_importance", [])[:5]
            )
            + ".",
            "",
        ]
    else:
        lines += ["Final holdout audit not run yet.", ""]
    if served:
        lines += ["Served artifacts (in `classification/artifacts/`):", ""]
        for name, entry in served.get("models", {}).items():
            lines.append(
                f"- `{entry.get('artifact')}` - algorithm `{entry.get('algorithm')}`, "
                f"threshold {entry.get('threshold')}, sha256 `{str(entry.get('sha256'))[:12]}...`"
            )
        lines.append("")

    lines += [
        "## 9. Limitations and reproduction",
        "",
        "- This split is a grouped random split, which flatters scores compared with a true future-time split; "
        "treat the locked holdout number as the honest headline for this project.",
        "- The `.joblib` artifacts stay local for the live demo and are not part of the submitted code.",
        "",
        "```sh",
        "python classification/data.py prepare --input F:/Notes/Projects/BUILD_ARTIFACT/cse382-hotel-ml/data/H2.csv --outdir data/processed --target IsCanceled",
        "python classification/run.py tune",
        "python classification/run.py matrix --seeds 42,7,2026 --folds 5",
        "python classification/run.py sweep --champion <champion>",
        "python classification/serve.py train --variant <champion> --threshold <tuned>",
        "python classification/run.py audit --confirm-final --variant <champion> --threshold <tuned>",
        "python classification/report.py write-report",
        "```",
        "",
    ]
    return "\n".join(lines)


def cmd_write_report(args) -> int:
    results = Path(args.results)
    data_dir = Path(args.data_dir)
    artifacts = Path(args.artifacts_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report(results, data_dir, artifacts), encoding="utf-8")
    print(f"report -> {out}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="report.py", description="Write the final classification report.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("write-report", help="Write CLASSIFICATION-REPORT.md from on-disk outputs.")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--artifacts-dir", default=str(ARTIFACT_DIR))
    p.add_argument("--out", default=str(ROOT / "classification" / "CLASSIFICATION-REPORT.md"))
    p.set_defaults(func=cmd_write_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
````

## `classification/export.py`

Export the trained champion into application/models/classification/ for the web app.

````python
"""Export the frozen Task B champion into the web app's model folder.

The app never trains: it reads ``application/models/classification/registry.json`` and
loads the joblib pipeline it points to. This script puts everything there:

  lgbm_tuned.joblib      copy of the trained pipeline (feature engineering + preprocessing + model)
  input_schema.json      the 24 pre-booking columns, their types, allowed values and defaults
  registry.json          the model list the app reads (metrics, threshold, file name)
  training_rows.npy      one fingerprint per training booking, so the app can say
                         whether an uploaded booking was seen during training

It uses only files that already exist: the artifact manifest written by
``classification/serve.py train`` and the development split ``data/processed/train.csv``.
Nothing is tuned, refitted or decided here.

Run from the repository root:

  python classification/export.py
  python classification/export.py --variant lgbm_tuned --threshold 0.38416
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT = PROJECT / "classification" / "experiments" / "results" / "taskb" / "audit" / "final_audit.json"
HOLDOUT_METRIC_KEYS = (
    "roc_auc",
    "pr_auc",
    "f1",
    "brier",
    "log_loss",
    "accuracy",
    "precision",
    "recall",
)
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "application"))

from classification.data import sha256_file  # noqa: E402
from classification.schema import (  # noqa: E402
    PREBOOKING_COLUMNS,
    RAW_CATEGORICAL_PREBOOKING,
    RAW_NUMERIC_PREBOOKING,
    TARGET,
)

DISPLAY = {
    "logreg_baseline": ("Logistic Regression", "Baseline", "linear"),
    "logreg_tuned": ("Logistic Regression", "Tuned", "linear"),
    "rf_baseline": ("Random Forest", "Baseline", "forest"),
    "rf_tuned": ("Random Forest", "Tuned", "forest"),
    "lgbm_baseline": ("LightGBM", "Baseline", "boosting"),
    "lgbm_tuned": ("LightGBM", "Tuned", "boosting"),
    "xgboost_baseline": ("XGBoost", "Baseline", "boosting"),
    "xgboost_tuned": ("XGBoost", "Tuned", "boosting"),
}


def input_schema(train: pd.DataFrame) -> dict:
    """The app's input description, learned from the development training rows only."""
    columns = {}
    for column in RAW_NUMERIC_PREBOOKING:
        values = pd.to_numeric(train[column], errors="coerce")
        columns[column] = {
            "kind": "number",
            "min": float(values.min()),
            "max": float(values.max()),
            "default": float(values.median()),
            "missing": int(values.isna().sum()),
        }
    for column in RAW_CATEGORICAL_PREBOOKING:
        values = train[column].astype("string").fillna("Missing").astype(str)
        counts = values.value_counts()
        columns[column] = {
            "kind": "category",
            "values": [str(v) for v in counts.index],
            "counts": [int(c) for c in counts],
            "default": str(counts.index[0]),
        }
    columns["Agent"]["note"] = "'Missing' = booked without a travel agent (NULL in H2.csv)"
    return {
        "task": "classification",
        "target": TARGET,
        "positive": "canceled",
        "features": list(PREBOOKING_COLUMNS),
        "source": f"development split only: {len(train):,} bookings",
        "columns": columns,
    }


def load_holdout_metrics(audit_path: Path | None) -> tuple[dict, str]:
    """Read locked-holdout metrics from ``final_audit.json`` when available."""
    if audit_path is not None and audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        metrics = audit.get("metrics_at_tuned_threshold")
        if isinstance(metrics, dict) and metrics:
            return {k: metrics[k] for k in HOLDOUT_METRIC_KEYS if k in metrics}, "locked_holdout"
    return {"status": "pending_final_audit"}, "pending_final_audit"


def registry_entry(
    variant: str,
    info: dict,
    threshold: float,
    pr_auc: float | None = None,
    audit_path: Path | None = DEFAULT_AUDIT,
) -> dict:
    name, label, family = DISPLAY.get(variant, (variant, "Tuned", "boosting"))
    cv = {
        "roc_auc": info.get("cv_roc_auc"),
        "f1": info.get("cv_f1"),
        "brier": info.get("cv_brier"),
        "log_loss": info.get("cv_log_loss"),
    }
    if pr_auc is not None:
        cv["pr_auc"] = pr_auc
    test, test_source = load_holdout_metrics(audit_path)
    return {
        "id": variant,
        "name": f"{name} ({label.lower()})",
        "variant": label,
        "family": family,
        "summary": "Predicts whether a booking will be canceled (Canceled or No-Show).",
        "algorithm": info.get("algorithm"),
        "file": f"{variant}.joblib",
        "default": True,
        "threshold": threshold,
        "threshold_note": "chosen on out-of-fold training predictions to maximise F1; the test set was not used",
        "target": TARGET,
        "cv": cv,
        "test": test,
        "test_source": test_source,
        "validation": {"roc_auc": info.get("cv_roc_auc"), "f1": info.get("cv_f1")},
        "training_rows": int(info.get("rows") or 0),
        "features": int(info.get("features") or len(PREBOOKING_COLUMNS)),
        "sklearn_version": info.get("sklearn_version"),
        "data_sha256": info.get("data_sha256"),
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the trained Task B champion into the app's model folder.")
    parser.add_argument("--artifact-dir", default=str(PROJECT / "classification" / "artifacts"))
    parser.add_argument("--data", default=str(PROJECT / "data" / "processed" / "train.csv"))
    parser.add_argument("--out", default=str(PROJECT / "application" / "models" / "classification"))
    parser.add_argument("--audit", default=str(DEFAULT_AUDIT), help="optional final_audit.json with locked holdout metrics")
    parser.add_argument("--variant", default=None, help="model id from the artifact manifest (default: first)")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--pr-auc", type=float, default=None, help="optional PR-AUC for the model card")
    args = parser.parse_args()

    artifact_dir, out_dir = Path(args.artifact_dir), Path(args.out)
    manifest = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    models = manifest.get("models") or {}
    if not models:
        sys.exit("No trained models in the artifact manifest. Run: python classification/serve.py train ...")
    variant = args.variant or next(iter(models))
    if variant not in models:
        sys.exit(f"'{variant}' is not in the manifest. Trained models: {', '.join(models)}")
    info = models[variant]
    source = artifact_dir / info["artifact"]
    if not source.exists():
        sys.exit(f"Artifact file is missing: {source}")

    expected = info.get("sha256")
    if expected and sha256_file(source) != expected:
        sys.exit("Artifact SHA-256 does not match the manifest; refusing to export a different model.")

    train = pd.read_csv(args.data)
    missing = [c for c in PREBOOKING_COLUMNS if c not in train.columns]
    if missing:
        sys.exit(f"Training split is missing columns: {missing}")

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{variant}.joblib"
    shutil.copy2(source, target)

    schema = input_schema(train)
    (out_dir / "input_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    threshold = args.threshold
    if threshold is None:
        threshold = float(info.get("threshold") or 0.5)

    audit_path = Path(args.audit) if args.audit else None
    entry = registry_entry(variant, info, threshold, args.pr_auc, audit_path=audit_path)
    registry_path = out_dir / "registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else []
    registry = [m for m in registry if m.get("id") != variant] + [entry]
    for model in registry:
        model["default"] = model["id"] == variant
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    from backend.core import predictor  # the app's own fingerprint function

    fingerprints = predictor.fingerprints("classification", train[list(PREBOOKING_COLUMNS)])
    np.save(out_dir / "training_rows.npy", fingerprints)

    print(f"exported {variant}: {target.name} ({target.stat().st_size / 1e6:.1f} MB)")
    print(f"  schema     {len(schema['features'])} features -> {out_dir / 'input_schema.json'}")
    print(f"  registry   threshold {threshold:.5f} -> {registry_path}")
    print(f"  training   {len(fingerprints):,} fingerprints -> {out_dir / 'training_rows.npy'}")


if __name__ == "__main__":
    main()
````

## `classification/experiments/taskb_pipeline.py`

Automation: tune -> matrix -> sweep -> serve -> report.

````python
"""Run the full Task B pipeline in the background: tune -> matrix -> sweep -> serve -> audit -> report.

Resumable: completed steps are recorded in taskb_pipeline_state.json and skipped on rerun.
    python -u classification/experiments/taskb_pipeline.py

Tuned hyperparameters are read from ``TUNED_PARAMS`` in ``classification/models.py``.
Use ``--stop-after sweep`` to stop before the single-use holdout audit.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification import report as report_module
from classification import run as run_module
from classification import serve as serve_module

RESULTS = ROOT / "classification" / "experiments" / "results" / "taskb"
TUNING = RESULTS / "tuning"
STATE_PATH = RESULTS / "taskb_pipeline_state.json"
ARTIFACTS = ROOT / "classification" / "artifacts"
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
FAMILIES = ("logreg", "rf", "lgbm", "xgboost")
VARIANT_NAMES = [f"{family}_{kind}" for family in FAMILIES for kind in ("baseline", "tuned")]
REQUESTED_TRIALS = {"logreg": 40, "rf": 25, "lgbm": 60, "xgboost": 50}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {"steps": {}}
    return {"steps": {}}


def mark(step: str, payload: dict | None = None) -> None:
    state = load_state()
    state.setdefault("steps", {})[step] = payload or {"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def is_done(step: str) -> bool:
    return step in load_state().get("steps", {})


def tuning_payload(family: str) -> dict | None:
    path = TUNING / f"{family}_optuna.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def step_tune() -> None:
    TUNING.mkdir(parents=True, exist_ok=True)
    for family in FAMILIES:
        payload = tuning_payload(family)
        if payload and payload.get("n_trials_completed", 0) >= REQUESTED_TRIALS[family]:
            log(f"tune/{family}: already complete ({payload['n_trials_completed']} trials)")
            continue
        log(f"tune/{family}: starting {REQUESTED_TRIALS[family]} trials")
        run_module.main(["tune", "--family", family, "--out", str(TUNING)])
    mark("tune")


def step_matrix() -> None:
    if is_done("matrix"):
        log("matrix: already complete")
        return
    argv = ["matrix", "--out", str(RESULTS), "--folds", "5", "--seeds", "42,7,2026"]
    for name in VARIANT_NAMES:
        argv.extend(["--variant", name])
    log("matrix: 8 variants x 3 seeds x 5 folds")
    run_module.main(argv)
    mark("matrix")


def champion() -> tuple[str, float]:
    """Pick the variant with the best mean development ROC-AUC across all folds."""
    path = RESULTS / "trials.jsonl"
    scores: dict[str, list[float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("status") != "ok" or not isinstance(record.get("metrics"), dict):
            continue
        if record.get("variant") not in VARIANT_NAMES:
            continue
        scores.setdefault(record["variant"], []).append(float(record["metrics"]["roc_auc"]))
    if not scores:
        raise RuntimeError("no successful trials to pick a champion from")
    ranked = sorted(((sum(values) / len(values), name) for name, values in scores.items()), reverse=True)
    best_mean, best = ranked[0]
    log(f"champion: {best} mean dev ROC-AUC {best_mean:.4f} over {len(scores[best])} folds")
    return best, best_mean


def step_sweep() -> None:
    if is_done("sweep"):
        log("sweep: already complete")
        return
    best, _ = champion()
    log(f"sweep: calibration + threshold sweep for {best}")
    run_module.main(["sweep", "--results", str(RESULTS), "--out", str(RESULTS / "sweep"), "--champion", best])
    mark("sweep", {"champion": best})


def sweep_threshold() -> float:
    path = RESULTS / "sweep" / "threshold_sweep.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return float(payload["best_f1_threshold"])


def step_serve() -> None:
    if is_done("serve"):
        log("serve: already complete")
        return
    best, _ = champion()
    threshold = sweep_threshold()
    log(f"serve: training artifact for {best} (threshold {threshold})")
    serve_module.main([
        "train", "--data", str(TRAIN_PATH), "--variant", best,
        "--out-dir", str(ARTIFACTS), "--threshold", str(threshold),
    ])
    mark("serve", {"champion": best, "threshold": threshold})


def step_audit() -> None:
    if is_done("audit"):
        log("audit: already complete")
        return
    best, _ = champion()
    threshold = sweep_threshold()
    log(f"audit: single final holdout read for {best} @ threshold {threshold}")
    run_module.main([
        "audit", "--confirm-final", "--results", str(RESULTS),
        "--variant", best, "--threshold", str(threshold),
    ])
    mark("audit", {"champion": best, "threshold": threshold})


def step_report() -> None:
    if is_done("report"):
        log("report: already complete")
        return
    log("report: writing CLASSIFICATION-REPORT.md")
    report_module.main(["write-report", "--results", str(RESULTS)])
    mark("report")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop-after", default=None, choices=["tune", "matrix", "sweep", "serve", "audit", "report"])
    args = parser.parse_args(argv)
    steps = [
        ("tune", step_tune),
        ("matrix", step_matrix),
        ("sweep", step_sweep),
        ("serve", step_serve),
        ("audit", step_audit),
        ("report", step_report),
    ]
    started = time.time()
    for name, function in steps:
        log(f"== step {name} ==")
        try:
            function()
        except Exception:
            log(f"STEP FAILED: {name}")
            traceback.print_exc()
            return 1
        if args.stop_after == name:
            break
    log(f"pipeline finished in {(time.time() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
````
