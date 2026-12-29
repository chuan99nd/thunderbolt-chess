"""Generate lots. So far: games an external engine plays against itself."""

from __future__ import annotations

import hashlib
import multiprocessing
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from thunderbolt.data.lots import ADJUDICATED, GamesWriter
from thunderbolt.rules import Outcome, Position, Reason, move_from_text, move_to_text
from thunderbolt.uci import Engine

# Stored in the `value` column where the teacher gave no score: on the random
# opening plies, and where it reported none.
NO_VALUE = -32768


@dataclass(frozen=True)
class EngineGamesConfig:
    """How a lot of engine games is made. Everything that changes the result."""

    engine: list[str]  # the command that starts the engine
    nodes: int  # search budget per move
    games: int
    seed: int
    # Uniformly random legal moves that open each game; odd-numbered games get
    # one more, so that the engine's first move falls to each side equally.
    random_plies: int
    max_plies: int  # a game this long is adjudicated a draw
    workers: int = 1  # does not change the result
    engine_options: dict[str, str | int] = field(default_factory=dict)


def play_game(engine: Engine, config: EngineGamesConfig, index: int) -> dict[str, Any]:
    """Game ``index`` of the lot. Depends only on the config and the index.

    The engine chooses the moves; our rules engine decides when the game is
    over and who won, so the stored result is the one a reader will replay.
    """
    rng = random.Random(f"{config.seed}:{index}")
    engine.new_game()
    position, moves, values, keys = Position(), [], [], []
    random_plies = config.random_plies + index % 2
    outcome, reason = position.outcome()
    while outcome == Outcome.ONGOING and len(moves) < config.max_plies:
        keys.append(position.key)
        if len(moves) < random_plies:
            move, value = rng.choice(position.legal_moves()), None
        else:
            best, value = engine.search([move_to_text(m) for m in moves], config.nodes)
            if best is None:
                raise RuntimeError(f"the engine has no move in {position.fen()}; our rules do")
            move = move_from_text(best)
        position.push(move)  # raises if the engine's move is illegal under our rules
        moves.append(move)
        values.append(NO_VALUE if value is None else value)
        outcome, reason = position.outcome()
    if outcome == Outcome.ONGOING:
        outcome, reason = Outcome.DRAW, ADJUDICATED
    return {"moves": moves, "values": values, "outcome": outcome, "reason": reason, "keys": keys}


_engine: Engine | None = None
_config: EngineGamesConfig | None = None


def _start_worker(config: EngineGamesConfig) -> None:
    global _engine, _config
    _engine, _config = Engine(config.engine, config.engine_options), config


def _play(index: int) -> dict[str, Any]:
    return play_game(_engine, _config, index)


def generate_engine_games(config: EngineGamesConfig, directory: Path) -> dict[str, Any]:
    """Writes a ``games-v1`` lot with a ``value`` column and returns its counts.

    Games are written in index order whatever the number of workers, so the
    files depend only on the config and the engine.
    """
    started = time.time()
    outcomes, reasons, unique, labelled, plies = Counter(), Counter(), set(), 0, 0
    context = multiprocessing.get_context("spawn")
    with (
        GamesWriter(directory, {"value": "<i2"}) as writer,
        context.Pool(config.workers, _start_worker, (config,)) as pool,
    ):
        for game in pool.imap(_play, range(config.games)):
            writer.add(
                game["moves"], game["outcome"], game["reason"], ply={"value": game["values"]}
            )
            outcomes[Outcome(game["outcome"]).name] += 1
            name = "ADJUDICATED" if game["reason"] == ADJUDICATED else Reason(game["reason"]).name
            reasons[name] += 1
            unique.update(game["keys"])
            labelled += sum(value != NO_VALUE for value in game["values"])
            plies += len(game["moves"])
    seconds = time.time() - started
    return {
        "games": config.games,
        "positions": plies,
        "unique_positions": len(unique),
        "labelled_positions": labelled,
        "outcomes": dict(outcomes),
        "reasons": dict(reasons),
        "wall_seconds": round(seconds, 1),
        "cpu_hours": round(seconds * config.workers / 3600, 3),
    }


def describe_files(directory: Path) -> dict[str, Any]:
    """Size and SHA-256 of every file of a lot, and one hash over all of them."""
    files, combined = [], hashlib.sha256()
    for path in sorted(directory.iterdir()):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        files.append({"name": path.name, "bytes": path.stat().st_size, "sha256": digest})
        combined.update(f"{path.name}:{digest}\n".encode())
    return {"files": files, "content_hash": combined.hexdigest()}
