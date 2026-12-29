"""Copy finished runs into their experiment's results/ folder, ready to commit.

    uv run python scripts/publish_run.py runs/<run_id> [runs/<run_id> ...]

Works the same on every machine: each run is a folder of its own, so
results published in different clones merge without a conflict.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from thunderbolt import monitor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+")
    for run in parser.parse_args().runs:
        print(monitor.publish(run).relative_to(monitor.REPO))


if __name__ == "__main__":
    main()
