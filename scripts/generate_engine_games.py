"""Generate a lot of games an external engine plays against itself.

    uv run python scripts/generate_engine_games.py CONFIG.yaml DATA_DIR

Writes DATA_DIR/lots/<id>/ and DATA_DIR/manifests/lots/<id>.yaml. The config
holds `id`, a `generation` section (the fields of EngineGamesConfig) and a
`manifest` section copied into the manifest (kind, purpose, source, teacher,
notes).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

from thunderbolt.data.generate import EngineGamesConfig, generate_engine_games
from thunderbolt.hashing import describe_files
from thunderbolt.uci import Engine


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--exploratory", action="store_true", help="allow uncommitted code")
    args = parser.parse_args()

    spec = yaml.safe_load(args.config.read_text())
    config = EngineGamesConfig(**spec["generation"])
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    if dirty and not args.exploratory:
        sys.exit("uncommitted changes: commit them, or pass --exploratory (INV-6)")
    commit = git("rev-parse", "HEAD")  # read now: a long run must not see a later commit (L-011)
    lot_dir = args.data_dir / "lots" / spec["id"]
    manifest_path = args.data_dir / "manifests" / "lots" / f"{spec['id']}.yaml"
    if manifest_path.exists():
        sys.exit(f"{manifest_path} exists: a lot is immutable, take a new ID")

    with Engine(config.engine, config.engine_options) as engine:
        identity = engine.identity
    stats = generate_engine_games(config, lot_dir)
    score = "score for the side to move in centipawns, mates near +-32000, -32768 = none"
    labels = {"move": "the engine's move"} | (
        {"ply.value": score}
        if config.multipv == 1
        else {
            "ply.cand_move": f"the first move of its {config.multipv} best lines, 65535 = none",
            "ply.cand_value": f"their {score}",
        }
    )
    manifest = {
        "id": spec["id"],
        **spec["manifest"],
        "unit": "game",
        "schema": "games-v1",
        "augmentation": [],  # D-028: a lot holds original data only
        "labels": labels,
        "generated_by": {
            "command": " ".join(sys.argv),
            "commit": commit,
            "exploratory": dirty,
            "engine_identity": identity,
            "config": asdict(config),
        },
        "counts": {name: stats[name] for name in ("games", "positions", "unique_positions")}
        | {"labelled_positions": stats["labelled_positions"]},
        "quality": {
            "outcomes": stats["outcomes"],
            "reasons": stats["reasons"],
            "duplicate_rate": round(1 - stats["unique_positions"] / stats["positions"], 4),
            "top_line_is_not_the_move_played": stats["top_line_is_not_the_move_played"],
        },
        "cost": {name: stats[name] for name in ("cpu_hours", "wall_seconds")}
        | {"workers": config.workers},
        **describe_files(lot_dir),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False, width=100))
    print(yaml.safe_dump({k: manifest[k] for k in ("counts", "quality", "cost")}, sort_keys=False))


if __name__ == "__main__":
    main()
