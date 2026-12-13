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
