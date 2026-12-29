"""Register a recipe: an immutable description of a training set over registered lots.

    uv run python scripts/write_recipe.py CONFIG.yaml DATA_DIR

The config holds the fields of thunderbolt.data.recipes.write_recipe. Writes
DATA_DIR/manifests/recipes/<id>.yaml with every lot's hash pinned, which is
then committed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from thunderbolt.data import recipes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args()

    recipe = recipes.write_recipe(yaml.safe_load(args.config.read_text()), args.data_dir)
    opened = recipes.Recipe(recipe["id"], args.data_dir)  # checks the lots' files too
    print(f"registered {recipe['id']} as {opened.ref}")


if __name__ == "__main__":
    main()
