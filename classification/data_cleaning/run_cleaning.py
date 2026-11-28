from __future__ import annotations

import argparse
import sys
from pathlib import Path

import clean_data
import inspect_data
import leakage_audit
import make_pipeline
import split_data
from _common import save_json, sha256_file

PREDICTION_POINT = "the instant the guest clicks Book Now"


def run(input_path, outdir, output=None, target=None, test_size=0.2, seed=42, scale="standard", drop_first=False):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    statuses = []
    blockers = []

    inspect_data.run(input_path, str(out / "profile.json"), target)
    statuses.append("inspect_data:ok")

    leakage_audit.run(input_path, str(out / "leakage_audit.json"), str(out / "leakage_filtered.csv"), target, PREDICTION_POINT)
    statuses.append("leakage_audit:ok")

    _, clean_report = clean_data.run(str(out / "leakage_filtered.csv"), str(out / "clean.csv"), str(out / "clean_report.json"))
    statuses.append("clean_data:ok")

    split = split_data.run(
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
    make_pipeline.run(pipeline_source, str(out / "pipeline_spec.json"), target, scale, drop_first)
    statuses.append("make_pipeline:ok")

    if clean_report.get("label_status") == "not_available":
        blockers.append("No cancellation label source columns found in the input.")

    manifest_path = output or str(out / "run_manifest.json")
    manifest = {
        "input": str(input_path),
        "prediction_point": PREDICTION_POINT,
        "target": target,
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


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="run_cleaning.py",
        description="Run inspect -> leakage audit -> clean -> split -> pipeline spec, writing data/processed outputs.",
    )
    parser.add_argument("--input", required=True, help="Input CSV / JSON / parquet file")
    parser.add_argument("--outdir", default="data/processed", help="Output directory (default: data/processed)")
    parser.add_argument("--output", help="Write the run manifest to this JSON (default: <outdir>/run_manifest.json)")
    parser.add_argument("--target", help="Target column name; auto-detected when omitted")
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout fraction (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--scale", choices=("standard", "robust"), default="standard", help="Numeric scaler")
    parser.add_argument("--drop-first", action="store_true", help="Use drop=first for linear models")
    args = parser.parse_args(argv)
    run(
        args.input,
        args.outdir,
        args.output,
        args.target,
        args.test_size,
        args.seed,
        args.scale,
        args.drop_first,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
