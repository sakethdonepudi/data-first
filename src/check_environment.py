"""Check that the DATAFIRST environment is ready.

Run from the repository root:
    .venv/bin/python src/check_environment.py

This is deliberately simple: it prints versions and confirms the folders exist.
It is the first thing to run when a notebook fails for an unclear reason.
"""

import sys
from importlib.metadata import version
from pathlib import Path

# Running this file as a script puts src/ on sys.path automatically, so the
# sibling module `config` can be imported directly.
import config

REQUIRED = [
    "numpy",
    "pandas",
    "scikit-learn",
    "matplotlib",
    "jupyterlab",
    "ipykernel",
]

FOLDERS = [
    config.DATA_RAW,
    config.DATA_PROCESSED,
    config.NOTEBOOKS,
    config.FIGURES,
    config.ROOT / "docs",
    config.ROOT / "references",
]


def main() -> int:
    problems = []

    print(f"Python  {sys.version.split()[0]}  ({sys.executable})")
    if sys.version_info[:2] != (3, 11):
        problems.append("Python is not 3.11.x")

    print("\nPackages")
    for name in REQUIRED:
        try:
            print(f"  {name:<14}{version(name)}")
        except Exception:  # package not installed
            print(f"  {name:<14}MISSING")
            problems.append(f"{name} is not installed")

    print("\nFolders")
    for folder in FOLDERS:
        ok = folder.is_dir()
        print(f"  {'ok     ' if ok else 'MISSING'}  {folder.relative_to(config.ROOT)}")
        if not ok:
            problems.append(f"missing folder: {folder}")

    print("\nDataset")
    if config.RAW_DATA_FILE.exists():
        print(f"  found    {config.RAW_DATA_FILE.relative_to(config.ROOT)}")
    else:
        # Expected until Phase 2 downloads it. Not a failure.
        print("  not yet  data/raw/ai4i2020.csv (Phase 2 will fetch it)")

    print()
    if problems:
        print("Environment is NOT ready:")
        for p in problems:
            print(f"  - {p}")
        return 1

    print("Environment looks ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
