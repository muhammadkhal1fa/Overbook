from __future__ import annotations

import argparse
import os
import stat
import sys

from sklearn.model_selection import StratifiedShuffleSplit

from _common import detect_target, load_table, save_csv, save_json, sha256_file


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


def run(input_path, train_output, holdout_output, output=None, lock_output=None, target=None, test_size=0.2, seed=42):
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


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="split_data.py",
        description="Stratified 80/20 development/holdout split with a fixed seed and a locked holdout.",
    )
    parser.add_argument("--input", required=True, help="Input CSV / JSON / parquet file")
    parser.add_argument("--train-output", required=True, help="Write the development split to this CSV")
    parser.add_argument("--holdout-output", required=True, help="Write the locked holdout split to this CSV")
    parser.add_argument("--output", help="Write the split manifest to this JSON")
    parser.add_argument("--lock-output", help="Write the holdout lock record to this JSON")
    parser.add_argument("--target", help="Target column name; auto-detected when omitted")
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout fraction (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args(argv)
    run(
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


if __name__ == "__main__":
    sys.exit(main())
