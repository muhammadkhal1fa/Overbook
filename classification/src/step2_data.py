# Build the modelling tables: clean H2, drop impossible glitches, block leakage, split, spec.
#
# ``prepare`` is the only data command:
#     python classification/data.py prepare --input F:/.../H2.csv --outdir data/processed --target IsCanceled
#
# It keeps every valid room booking and splits train/holdout
# by coarse group so the same booker never appears on both sides.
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classification.src.step3_features import (
    ENGINEERED_CATEGORICAL_COLUMNS,
    ENGINEERED_NUMERIC_COLUMNS,
)
from classification.src.step1_schema import (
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
    # Create parent directories for a file path if they do not exist.
    #
    # Args:
    #     path: File path (string or ``Path``) whose parent directory should exist.
    #
    # Returns:
    #     ``Path`` object for ``path``.
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def save_json(obj, path):
    # Serialise a Python object as pretty-printed UTF-8 JSON on disk.
    #
    # Args:
    #     obj: JSON-serialisable object (non-JSON types fall back to ``str``).
    #     path: Destination file path.
    #
    # Returns:
    #     String representation of the written file path.
    target = ensure_dir(path)
    target.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return str(target)


def save_csv(df, path):
    # Write a DataFrame to CSV without the pandas row index.
    #
    # Args:
    #     df: ``pd.DataFrame`` to save.
    #     path: Destination CSV file path.
    #
    # Returns:
    #     String representation of the written file path.
    target = ensure_dir(path)
    df.to_csv(target, index=False)
    return str(target)


def sha256_file(path):
    # Compute the SHA-256 hex digest of a file in 1 MiB chunks.
    #
    # Args:
    #     path: Path to the file to hash.
    #
    # Returns:
    #     Lowercase hexadecimal SHA-256 digest string.
    #
    # Invariant:
    #     Used to fingerprint ``holdout.csv`` and generated artifacts so any
    #     accidental tamper or drift is detectable.
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw(path):
    # Load the raw H2 CSV with every column read verbatim as strings.
    #
    # Args:
    #     path: Path to the raw H2 CSV file.
    #
    # Returns:
    #     ``pd.DataFrame`` containing the exact 31 ``SOURCE_COLUMNS`` in canonical
    #     order. Raises ``ValueError`` if expected columns are missing or extra
    #     columns are present.
    #
    # Invariant:
    #     Reads with ``dtype=str`` and ``keep_default_na=False`` so pandas does
    #     not coerce ``"NA"`` or agent IDs before ``normalise_frame`` runs.
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(SOURCE_COLUMNS) - set(df.columns)
    extra = set(df.columns) - set(SOURCE_COLUMNS)
    if missing:
        raise ValueError(f"missing source columns: {sorted(missing)}")
    if extra:
        raise ValueError(f"unexpected extra columns: {sorted(extra)}")
    return df[SOURCE_COLUMNS]


def normalise(raw):
    # Clean raw H2 rows, derive ``IsCompany``, and cast the target to integers.
    #
    # Args:
    #     raw: Raw string DataFrame returned by ``load_raw``.
    #
    # Returns:
    #     Normalised ``pd.DataFrame`` with numeric columns parsed, ``IsCompany``
    #     encoded as ``0``/``1``, and rows missing the target dropped.
    #
    # Invariant:
    #     ``IsCompany`` is derived from ``Company`` before the leakage firewall
    #     drops the raw ``Company`` identifier (privacy/ID-proxy guard).
    df = normalise_frame(raw, NUMERIC_SOURCE_COLUMNS)
    df["IsCompany"] = df["Company"].notna().astype(int)
    df = df.loc[df[TARGET].notna()].reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)
    return df


def drop_impossible_glitches(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    # Drop only impossible PMS glitch rows while keeping valid edge cases.
    #
    # Drops:
    # - zero guests (``Adults + Children + Babies == 0``: nobody in the room)
    # - ``Babies > 4`` (typos such as 9 or 10)
    # - ``ADR > 1000`` or ``ADR < 0`` (typos such as 5400 or negative rates)
    #
    # Keeps:
    # - ``ADR == 0`` (real complimentary / package bookings)
    # - ``Adults == 0`` with ``Children + Babies > 0`` (family rooms)
    # - all valid room bookings (one row = one room booking)
    #
    # Args:
    #     df: Normalised booking DataFrame from ``normalise``.
    #
    # Returns:
    #     Tuple of ``(cleaned_df, report_dict)`` where ``cleaned_df`` resets its
    #     index and ``report_dict`` records exact dropped counts per rule.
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
    # Record post-booking / leakage columns and remove them from the frame.
    #
    # Args:
    #     df: Cleaned DataFrame containing source columns plus ``IsCompany``.
    #
    # Returns:
    #     Tuple of ``(filtered_df, audit_report)`` where ``filtered_df`` keeps
    #     only pre-booking features and ``TARGET``, and ``audit_report`` lists
    #     every dropped and kept column.
    #
    # Invariant:
    #     Calls ``assert_no_leakage`` on the remaining feature columns so no
    #     ``BANNED`` column can survive into downstream modelling tables.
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
    # Restore read/write permissions on an existing lock-protected file before overwriting.
    #
    # Args:
    #     path: Path to the file (typically ``holdout.csv``) to unlock.
    #
    # Returns:
    #     None. Silently ignores OS permission errors if unsupported.
    try:
        if os.path.exists(path):
            os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    except OSError:
        pass


def apply_lock(path):
    # Mark a file read-only on disk to guard against accidental modification.
    #
    # Args:
    #     path: Path to the file (typically ``holdout.csv``) to lock.
    #
    # Returns:
    #     None. Silently ignores OS permission errors if unsupported.
    try:
        os.chmod(path, stat.S_IREAD)
    except OSError:
        pass


def split_grouped(clean, train_output, holdout_output, output=None, lock_output=None, seed=42, n_splits=5):
    # Split clean bookings into stratified grouped train and holdout CSVs.
    #
    # Runs ``StratifiedGroupKFold`` grouped by ``coarse_group_key``; fold 0
    # becomes the locked holdout set and the remaining ``n_splits - 1`` folds
    # become the training set.
    #
    # Args:
    #     clean: Clean pre-booking DataFrame with ``PREBOOKING_COLUMNS`` and ``TARGET``.
    #     train_output: Output CSV path for the training split.
    #     holdout_output: Output CSV path for the holdout split (set read-only).
    #     output: Optional path to write the split manifest JSON.
    #     lock_output: Optional path to write the holdout lock JSON.
    #     seed: Random seed passed to ``StratifiedGroupKFold``.
    #     n_splits: Number of folds (default 5 -> ~80% train / ~20% holdout).
    #
    # Returns:
    #     Dictionary containing split counts, target rates, group counts,
    #     singleton counts, and the ``holdout.csv`` SHA-256 hash.
    #
    # Invariant:
    #     Asserts zero overlap between train and holdout on both
    #     ``coarse_group_key`` and ``fine_group_key`` before locking holdout.
    y = clean[TARGET].to_numpy(dtype=int)
    coarse = coarse_group_key(clean)
    X = np.zeros((len(clean), 1))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [test for _, test in splitter.split(X, y, coarse)]
    # Fold 0 is held out permanently; folds 1..k-1 form the development train split.
    holdout_index = np.sort(folds[0])
    train_index = np.sort(np.concatenate(folds[1:]))
    train = clean.iloc[train_index].reset_index(drop=True)
    holdout = clean.iloc[holdout_index].reset_index(drop=True)

    # Hard check that neither multi-room agency blocks nor identical rows span the split.
    coarse_overlap = set(coarse_group_key(train).tolist()) & set(coarse_group_key(holdout).tolist())
    if coarse_overlap:
        raise AssertionError(f"coarse_group_key overlap between train and holdout: {len(coarse_overlap)} groups")
    fine_overlap = set(fine_group_key(train).tolist()) & set(fine_group_key(holdout).tolist())
    if fine_overlap:
        raise AssertionError(f"fine_group_key overlap between train and holdout: {len(fine_overlap)} groups")

    # Unlock an earlier holdout file before rewriting, then re-lock read-only.
    release_lock(holdout_output)
    save_csv(train, train_output)
    save_csv(holdout, holdout_output)
    apply_lock(holdout_output)

    def singletons(frame):
        # Count fine-grained booking groups that appear only once in ``frame``.
        #
        # Args:
        #     frame: DataFrame containing ``PREBOOKING_COLUMNS``.
        #
        # Returns:
        #     Integer count of fine groups with size 1.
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
    # Document the unfitted feature and preprocessing contract for ``train.csv``.
    #
    # Args:
    #     train_path: Path to the training CSV produced by ``split_grouped``.
    #     output: Optional JSON path to write ``pipeline_spec.json``.
    #
    # Returns:
    #     Dictionary describing source columns, engineered columns,
    #     preprocessing branches, and absent banned columns (``fitted=False``).
    #
    # Invariant:
    #     Reads only ``train.csv`` (never holdout) and asserts no leakage columns
    #     exist before writing the spec.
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
        "estimator": "per-variant (see classification/src/step4_models.py)",
    }
    if output:
        save_json(spec, output)
    return spec


def describe_frame(df, target=None):
    # Build a column-by-column summary profile of a DataFrame (saved as ``profile.json``).
    #
    # Args:
    #     df: DataFrame to inspect.
    #     target: Optional target column name to include class counts for.
    #
    # Returns:
    #     Dictionary with row/column counts, per-column dtype/null/cardinality
    #     stats, up to 5 sample values per column, and target distribution.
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
    # Measure fine and coarse booking-group structure and fine-only split leakage.
    #
    # Args:
    #     frame: Cleaned booking DataFrame containing ``PREBOOKING_COLUMNS`` and ``TARGET``.
    #
    # Returns:
    #     Dictionary reporting total fine/coarse groups, singleton count, maximum
    #     fine-block size, and how many coarse agency blocks would span a naive
    #     fine-only split (demonstrating why coarse grouping is required).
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
    # Execute the full data-preparation chain from raw CSV to locked splits.
    #
    # Runs in sequence: inspect raw CSV -> normalise types -> drop PMS glitches ->
    # apply leakage firewall -> grouped stratified split -> build pipeline spec ->
    # write SHA-256 ``run_manifest.json``.
    #
    # Args:
    #     input_path: Path to the raw H2 CSV file.
    #     outdir: Output directory for processed CSVs and JSON audit artifacts.
    #     output: Optional override path for ``run_manifest.json``.
    #     target: Name of the binary target column (defaults to ``TARGET``).
    #     seed: Random seed for ``StratifiedGroupKFold``.
    #     n_splits: Number of folds for the grouped train/holdout split.
    #
    # Returns:
    #     Manifest dictionary summarising row counts, statuses, and SHA-256
    #     checksums of every generated file.
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    statuses = []

    # 1. Inspect raw CSV verbatim before any type coercion.
    raw = load_raw(input_path)
    save_json(describe_frame(raw, target), out / "profile.json")
    statuses.append("inspect:ok")

    # 2. Normalise strings/numbers, filter impossible PMS glitches, and save clean_raw.csv.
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

    # 3. Enforce leakage firewall and keep only the 17 pre-booking columns + target.
    clean, leakage_report = apply_leakage(frame)
    clean = clean[PREBOOKING_COLUMNS + [TARGET]]
    save_csv(clean, out / "clean.csv")
    save_json(leakage_report, out / "leakage_audit.json")
    save_json(diagnostics, out / "clean_report.json")
    statuses.append("leakage:ok")

    # 4. Create grouped train/holdout splits and lock holdout.csv read-only.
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

    # 5. Record unfitted pipeline specification from train.csv only.
    build_pipeline_spec(out / "train.csv", out / "pipeline_spec.json")
    statuses.append("pipeline-spec:ok")

    # 6. Inventory all output files with byte sizes and SHA-256 digests.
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
    # CLI handler that forwards parsed ``prepare`` arguments to ``run_prepare``.
    #
    # Args:
    #     args: Parsed ``argparse.Namespace`` for the ``prepare`` subcommand.
    #
    # Returns:
    #     Exit code ``0`` on success.
    run_prepare(args.input, args.outdir, args.output, args.target, args.seed, args.splits)
    return 0


def main(argv=None):
    # Parse CLI arguments and run the requested ``data.py`` subcommand.
    #
    # Args:
    #     argv: Optional list of CLI argument strings (defaults to ``sys.argv``).
    #
    # Returns:
    #     Integer process exit status returned by the subcommand handler.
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
