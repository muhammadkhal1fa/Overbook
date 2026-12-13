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
