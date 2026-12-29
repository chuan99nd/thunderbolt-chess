"""Register the files of a finished run as an immutable model in the model store.

    uv run python scripts/register_model.py RUN_DIR SLUG --model NAME/VERSION FILE [FILE ...]

Copies the files into the store, makes them read-only and writes
models/manifests/MDL-nnn-SLUG.yaml, which is then committed. The rules are
in models/README.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from thunderbolt import model_store


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="the record of the run that made the files")
    parser.add_argument("slug", help="short name, lower-case words joined by hyphens")
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument(
        "--model", required=True, help="the version these are weights of, <name>/<version>"
    )
    parser.add_argument("--step", type=int, help="training step of the checkpoint")
    parser.add_argument("--parent", help="the model this one was derived from, as MDL-nnn")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    manifest = model_store.register(
        args.run_dir,
        args.files,
        args.slug,
        model=args.model,
        step=args.step,
        parent=args.parent,
        notes=args.notes,
    )
    print(f"registered {manifest['id']} ({manifest['content_hash'][:12]})")
    print(f"commit models/manifests/{manifest['id']}.yaml")


if __name__ == "__main__":
    main()
