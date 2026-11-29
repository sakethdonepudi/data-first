"""Check that the DATAFIRST environment is ready.

Run from the repository root:

    python -m src.check_environment

This is deliberately simple: it prints versions and confirms the folders and
dataset exist. It is the first thing to run when a notebook fails for an
unclear reason.
"""

from __future__ import annotations

import sys
from importlib.metadata import version

from src import config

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
        except Exception:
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
        from src.data_loader import sha256_of

        digest = sha256_of(config.RAW_DATA_FILE)
        matches = digest == config.RAW_SHA256
        print(f"  {'ok     ' if matches else 'BAD HASH'}  data/raw/ai4i2020.csv")
        if not matches:
            problems.append("dataset checksum does not match the published file")
    else:
        print("  MISSING  data/raw/ai4i2020.csv (run: python -m src.data_loader)")
        problems.append("dataset has not been downloaded")

    print()
    if problems:
        print("Environment is NOT ready:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print("Environment looks ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
