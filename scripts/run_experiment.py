"""List the available experiment areas for a study week.

This utility does not execute experiments. Experiment runners will be added
alongside the corresponding reproducible experiment implementations.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEEKS = {
    "01": ROOT / "experiments" / "week-01-foundations",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week", required=True, choices=sorted(WEEKS))
    args = parser.parse_args()

    week_dir = WEEKS[args.week]
    if not week_dir.is_dir():
        raise SystemExit(f"experiment directory not found: {week_dir}")

    experiments = sorted(path.name for path in week_dir.iterdir() if path.is_dir())
    print(f"Week {args.week} experiment areas:")
    for name in experiments:
        print(f"  - {name}")
    print("\nThese are organisation folders, not executable experiment commands yet.")


if __name__ == "__main__":
    main()
