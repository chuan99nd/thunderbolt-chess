"""Count a model version's parameters and FLOPs, for its metadata.yaml.

    uv run python scripts/measure_model.py board-transformer/1.0.0

Prints the `measured` section of the version's budget; a test keeps the
section in the file equal to what this prints.
"""

from __future__ import annotations

import argparse

import yaml

from thunderbolt import compute, models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", help="<name>/<MAJOR.MINOR.PATCH>")
    version = models.load(parser.parse_args().version)
    print(yaml.safe_dump(compute.version_card(version), sort_keys=False))


if __name__ == "__main__":
    main()
