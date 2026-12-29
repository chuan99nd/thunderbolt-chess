"""Play a match between the players a config names and write its run record.

    uv run python scripts/play_match.py CONFIG.yaml RUNS_DIR [--exploratory]

The config is described at thunderbolt.arena.run_match. Every pairing plays
every opening twice, colours swapped; the games are stored in the run
directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from thunderbolt import arena, monitor, rating


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("runs_dir", type=Path)
    parser.add_argument("--exploratory", action="store_true", help="allow uncommitted code")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    run, games = arena.run_match(config, args.runs_dir, exploratory=args.exploratory)
    names = monitor.read_run(run.directory).run["factors"]["model_config"]
    print(f"run {run.run_id}: {len(games)} games")
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            found = rating.estimate(arena.pair_scores(games, a, b))
            low, high = found.score_interval
            print(f"{names[a]}\n  against {names[b]}")
            print(f"  score {found.score:.3f} [{low:.3f}, {high:.3f}] over {found.pairs} pairs")
            if found.elo_interval is None:
                print("  Elo: unbounded, the match was too one-sided to measure")
                continue
            (low, high), (boot_low, boot_high) = found.elo_interval, found.elo_bootstrap
            print(
                f"  Elo {found.elo:+.0f} [{low:+.0f}, {high:+.0f}] by the delta method, "
                f"[{boot_low:+.0f}, {boot_high:+.0f}] by bootstrap"
            )


if __name__ == "__main__":
    main()
