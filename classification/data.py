"""Canonical data pipeline: clean H2, drop impossible PMS glitches, firewall leakage, split, spec.

``prepare`` is the only data builder (keeps all valid room rows; no deduplication):
    python classification/data.py prepare --input F:/.../H2.csv --outdir data/processed --target IsCanceled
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

from classification.schema import (
    BANNED,
    BANNED_REASONS,
    NA_MARKERS,
    NUMERIC_SOURCE_COLUMNS,
    PREBOOKING_COLUMNS,
    SOURCE_COLUMNS,
    TARGET,
    assert_no_leakage,
    clean_agent_id,
    coarse_group_key,
    fine_group_key,
)
from classification.features import (
    ENGINEERED_CAT_COLS,
    ENGINEERED_NUMERIC_COLS,
    HIGH_CARD_CAT_COLS,
    LOW_CARD_CAT_COLS,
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


def load_table(path):
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Input not found: {source}")
    return pd.read_csv(source)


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
    df = raw.copy()
    for column in df.columns:
        df[column] = df[column].astype("string").str.strip()
    df = df.replace(list(NA_MARKERS), np.nan)
    df["IsCompany"] = df["Company"].notna().astype(int)
    for column in NUMERIC_SOURCE_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["Agent"] = clean_agent_id(df["Agent"])
    df = df.loc[df[TARGET].notna()].reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)
    return df


def drop_impossible_glitches(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop only impossible PMS glitch rows while preserving valid edge cases.

    Drops:
    - TotalGuests == 0 (Adults + Children + Babies == 0: zero humans in room)
    - Babies > 4 (impossible typo rows such as Babies = 9 or 10)
    - ADR > 1000 or ADR < 0 (impossible rate typo such as ADR = 5400)

    Keeps:
    - ADR == 0 (real complimentary / package bookings)
    - Adults == 0 with Children + Babies > 0 (adjoining family/kids rooms)
    - All valid duplicate room bookings (unit of decision is a room booking)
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
        "rows_before_glitch_filter": int(len(df)),
        "zero_guests_dropped": int(zero_guests.sum()),
        "anomalous_babies_dropped": int(anomalous_babies.sum()),
        "extreme_adr_dropped": int(extreme_adr.sum()),
        "negative_adr_dropped": int(negative_adr.sum()),
        "total_glitches_dropped": int(glitch_mask.sum()),
        "rows_after_glitch_filter": int(len(cleaned)),
    }
    return cleaned, report


def deduplicate(df):
    before = len(df)
    result = df.drop_duplicates().reset_index(drop=True)
    return result, {
        "rows_before": int(before),
        "duplicate_rows_removed": int(before - len(result)),
        "rows_after": int(len(result)),
        "target_rate_before": round(float(df[TARGET].mean()), 6),
        "target_rate_after": round(float(result[TARGET].mean()), 6),
    }


def apply_leakage(df):
    decisions = []
    dropped = []
    for column in df.columns:
        if column not in BANNED_REASONS:
            continue
        category, reason = BANNED_REASONS[column]
        decisions.append({"column": column, "category": category, "reason": reason})
        if column != TARGET:
            dropped.append(column)
    kept = [column for column in df.columns if column not in dropped]
    assert_no_leakage([column for column in kept if column != TARGET])
    report = {
        "prediction_point": PREDICTION_POINT,
        "target": TARGET,
        "rows": int(len(df)),
        "banned_decisions": decisions,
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
        "rows_train": int(len(train)),
        "rows_holdout": int(len(holdout)),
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
    frame = load_table(train_path)
    missing = [column for column in PREBOOKING_COLUMNS + [TARGET] if column not in frame.columns]
    if missing:
        raise ValueError(f"pipeline spec source missing columns: {missing}")
    assert_no_leakage([column for column in frame.columns if column != TARGET])
    spec = {
        "fitted": False,
        "prediction_point": PREDICTION_POINT,
        "target": TARGET,
        "rows": int(len(frame)),
        "positive_rate": round(float(frame[TARGET].mean()), 6),
        "source_columns": PREBOOKING_COLUMNS,
        "engineered": {
            "numeric": ENGINEERED_NUMERIC_COLS,
            "categorical": ENGINEERED_CAT_COLS,
        },
        "high_cardinality_categorical": HIGH_CARD_CAT_COLS,
        "low_cardinality_categorical": LOW_CARD_CAT_COLS,
        "preprocessors": {
            "native_cat": "median impute + missing indicator numerics; per-fold rare-category grouping ('Missing' separate from '__OTHER__') to pandas category dtype (LightGBM native splits)",
            "tree_target_enc": "median impute + missing indicator; coarse-group-aware 5-fold target encoding + frequency encoding for high cardinality; one-hot for low cardinality",
            "linear_neural": "median impute + missing indicator; signed log1p + robust scaling for skewed numerics; standard scaling elsewhere; coarse-group-aware 5-fold target + frequency encoding; one-hot",
            "linear_unsupervised": "purely unsupervised (zero target encoding): median impute + missing indicator; signed log1p + robust scaling for skewed numerics; standard scaling elsewhere; per-fold rare-category grouping + one-hot (for PCA and LDA)",
        },
        "banned_absent": sorted(BANNED - {TARGET}),
        "estimator": "per-variant (see classification/models.py)",
    }
    if output:
        save_json(spec, output)
    return spec


def describe_frame(df, target=None):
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
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_details": details,
        "duplicate_rows": int(df.duplicated().sum()),
        "target": target if target in df.columns else None,
    }
    if target in df.columns:
        counts = df[target].value_counts(dropna=False)
        result["target_distribution"] = {str(key): int(value) for key, value in counts.items()}
    return result


def block_diagnostics(frame):
    fine = pd.Series(fine_group_key(frame))
    coarse = pd.Series(coarse_group_key(frame))
    sizes = fine.value_counts()
    y = frame[TARGET].to_numpy(dtype=int)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fine_folds = [test for _, test in splitter.split(np.zeros((len(frame), 1)), y, fine.to_numpy())]
    holdout_coarse = set(coarse.iloc[fine_folds[0]].tolist())
    rest_coarse = set(coarse.iloc[np.concatenate(fine_folds[1:])].tolist())
    return {
        "rows": int(len(frame)),
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "fine_groups": int(len(sizes)),
        "fine_singletons": int((sizes == 1).sum()),
        "fine_max_block_size": int(sizes.max()),
        "rows_in_multi_row_blocks": int(len(frame) - (sizes == 1).sum()),
        "coarse_groups": int(coarse.nunique()),
        "coarse_groups_spanning_fine_only_split": int(len(holdout_coarse & rest_coarse)),
    }


def run_prepare(input_path, outdir, output=None, target=TARGET, seed=42, n_splits=5):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    statuses = []

    raw = load_raw(input_path)
    save_json(describe_frame(raw, target), out / "profile.json")
    statuses.append("inspect:ok")

    frame = normalise(raw)
    rows_after_normalise = int(len(frame))
    target_rate_raw = round(float(frame[TARGET].mean()), 6)
    frame, glitch_report = drop_impossible_glitches(frame)
    diagnostics = block_diagnostics(frame)
    diagnostics["rows_raw"] = int(len(raw))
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
        "rows_raw": int(len(raw)),
        "rows_clean": int(len(clean)),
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
    print(f"  exact_duplicate_rows={diagnostics['exact_duplicate_rows']} "
          f"fine_groups={diagnostics['fine_groups']} singletons={diagnostics['fine_singletons']} "
          f"coarse_groups={diagnostics['coarse_groups']} "
          f"coarse_groups_spanning_fine_only_split={diagnostics['coarse_groups_spanning_fine_only_split']}")
    print(f"  target_rate={diagnostics['target_rate_raw']:.4f} holdout_sha256={lock['holdout_sha256'][:12]}... overlaps=0")
    print(f"  manifest -> {manifest_path}")
    return manifest


def cmd_prepare(args):
    run_prepare(args.input, args.outdir, args.output, args.target, args.seed, args.splits)
    return 0


def cmd_inspect(args):
    profile = describe_frame(load_table(args.input), args.target)
    if args.output:
        save_json(profile, args.output)
    print(json.dumps({key: profile[key] for key in ("rows", "columns", "duplicate_rows", "target_distribution")}, indent=2))
    return 0


def cmd_leakage(args):
    frame = load_table(args.input)
    kept, report = apply_leakage(frame)
    if args.output:
        save_json(report, args.output)
    if args.clean_output:
        save_csv(kept, args.clean_output)
    print(f"leakage: dropped={report['dropped']} kept={len(report['kept_columns'])}")
    return 0


def cmd_clean(args):
    frame = load_table(args.input)
    if not args.keep_duplicates:
        frame, report = deduplicate(frame)
    else:
        report = {"deduplicated": False, "rows_after": int(len(frame))}
    if args.output:
        save_csv(frame, args.output)
    if args.report:
        save_json(report, args.report)
    print(json.dumps(report, indent=2))
    return 0


def cmd_split(args):
    clean = load_table(args.input)
    lock = split_grouped(clean, args.train_output, args.holdout_output, args.output, args.lock_output, args.seed, args.splits)
    print(f"split: train={lock['rows_train']} holdout={lock['rows_holdout']} sha256={lock['holdout_sha256'][:12]}...")
    return 0


def cmd_pipeline_spec(args):
    build_pipeline_spec(args.input, args.output)
    print(f"pipeline spec -> {args.output}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="data.py", description="Clean, audit, split and featurize the H2 booking data.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="Full chain: inspect -> normalise -> drop glitches -> leakage -> coarse-group split -> spec (keeps all valid room rows).")
    p.add_argument("--input", required=True)
    p.add_argument("--outdir", default="data/processed")
    p.add_argument("--output", default=None)
    p.add_argument("--target", default=TARGET)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--splits", type=int, default=5)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("inspect", help="Profile a table.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--target", default=None)
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("leakage", help="Run the leakage firewall on a table.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--clean-output", default=None)
    p.set_defaults(func=cmd_leakage)

    p = sub.add_parser("clean", help="Strip, normalise and deduplicate a table.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--report", default=None)
    p.add_argument("--keep-duplicates", action="store_true")
    p.set_defaults(func=cmd_clean)

    p = sub.add_parser("split", help="Grouped stratified split with a locked holdout.")
    p.add_argument("--input", required=True)
    p.add_argument("--train-output", required=True)
    p.add_argument("--holdout-output", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--lock-output", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--splits", type=int, default=5)
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("pipeline-spec", help="Write the pipeline specification from train.csv.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default=None)
    p.set_defaults(func=cmd_pipeline_spec)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
