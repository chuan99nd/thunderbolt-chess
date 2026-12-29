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

# Stored where the teacher gave no score or no move: on the random opening
# plies, where it reported none, and to fill a short list of candidates.
NO_VALUE = -32768
NO_MOVE = 65535
_OPENING_TRIES = 200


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
    # Candidate lines kept per ply. With 1 the lot has a `value` column; with
    # more, `cand_move` and `cand_value`, best first. The engine's own
    # MultiPV option is set from this.
    multipv: int = 1
    # Keep an opening only if the engine's first score is within this many
    # centipawns of level; None keeps every opening.
    balance_cp: int | None = None
    engine_options: dict[str, str | int] = field(default_factory=dict)


def _search(engine: Engine, config: EngineGamesConfig, moves: list[int]) -> tuple[int, list]:
    best, lines = engine.search([move_to_text(m) for m in moves], config.nodes)
    if best is None:
        raise RuntimeError(f"the engine has no move after {moves}; our rules do")
    return move_from_text(best), lines


def _opening(engine: Engine, config: EngineGamesConfig, rng: random.Random, plies: int) -> tuple:
    """Random plies, redrawn until the engine finds the position balanced enough."""
    for _ in range(_OPENING_TRIES):
        engine.new_game()
        position, moves = Position(), []
        while len(moves) < plies and position.outcome()[0] == Outcome.ONGOING:
            moves.append(rng.choice(position.legal_moves()))
            position.push(moves[-1])
        if position.outcome()[0] != Outcome.ONGOING:
            continue
        if config.balance_cp is None:
            return position, moves, None
        first = _search(engine, config, moves)
        if first[1] and abs(first[1][0][1]) <= config.balance_cp:
            return position, moves, first
    raise RuntimeError(f"no balanced opening in {_OPENING_TRIES} tries")


def play_game(engine: Engine, config: EngineGamesConfig, index: int) -> dict[str, Any]:
    """Game ``index`` of the lot. Depends only on the config and the index.

    The engine chooses the moves; our rules engine decides when the game is
    over and who won, so the stored result is the one a reader will replay.
    """
    rng = random.Random(f"{config.seed}:{index}")
    position, moves, first = _opening(engine, config, rng, config.random_plies + index % 2)
    keys = _opening_keys(moves)  # every position counts towards the duplicate rate
    empty = [(NO_MOVE, NO_VALUE)] * config.multipv
    candidates = [empty] * len(moves)
    outcome, reason = position.outcome()
    while outcome == Outcome.ONGOING and len(moves) < config.max_plies:
        keys.append(position.key)
        move, lines = first or _search(engine, config, moves)
        first = None
        position.push(move)  # raises if the engine's move is illegal under our rules
        moves.append(move)
        ranked = [(NO_MOVE if m is None else move_from_text(m), score) for m, score in lines]
        candidates.append((ranked + empty)[: config.multipv])
        outcome, reason = position.outcome()
    if outcome == Outcome.ONGOING:
        outcome, reason = Outcome.DRAW, ADJUDICATED
    return {
        "moves": moves,
        "candidates": candidates,
        "outcome": outcome,
        "reason": reason,
        "keys": keys,
    }


def _opening_keys(moves: list[int]) -> list[int]:
    position, keys = Position(), []
    for move in moves:
        keys.append(position.key)
        position.push(move)
    return keys


_engine: Engine | None = None
_config: EngineGamesConfig | None = None


def _start_worker(config: EngineGamesConfig) -> None:
    global _engine, _config
    options = {**config.engine_options, "MultiPV": config.multipv}
    _engine, _config = Engine(config.engine, options), config


def _play(index: int) -> dict[str, Any]:
    return play_game(_engine, _config, index)


def generate_engine_games(config: EngineGamesConfig, directory: Path) -> dict[str, Any]:
    """Writes a ``games-v1`` lot with the engine's labels and returns its counts.

    Games are written in index order whatever the number of workers, so the
    files depend only on the config and the engine.
    """
    started = time.time()
    outcomes, reasons, unique = Counter(), Counter(), set()
    plies = labelled = differs = 0
    k = config.multipv
    columns = (
        {"value": "<i2"} if k == 1 else {"cand_move": f"({k},)<u2", "cand_value": f"({k},)<i2"}
    )
    context = multiprocessing.get_context("spawn")
    with (
        GamesWriter(directory, columns) as writer,
        context.Pool(config.workers, _start_worker, (config,)) as pool,
    ):
        for game in pool.imap(_play, range(config.games)):
            ranked = game["candidates"]
            cand_move = [[move for move, _ in row] for row in ranked]
            cand_value = [[value for _, value in row] for row in ranked]
            ply = (
                {"value": [row[0] for row in cand_value]}
                if k == 1
                else {"cand_move": cand_move, "cand_value": cand_value}
            )
            writer.add(game["moves"], game["outcome"], game["reason"], ply=ply)
            outcomes[Outcome(game["outcome"]).name] += 1
            name = "ADJUDICATED" if game["reason"] == ADJUDICATED else Reason(game["reason"]).name
            reasons[name] += 1
            unique.update(game["keys"])
            plies += len(game["moves"])
            for move, row in zip(game["moves"], ranked, strict=True):
                labelled += row[0][1] != NO_VALUE
                differs += row[0][0] not in (NO_MOVE, move)
    seconds = time.time() - started
    return {
        "games": config.games,
        "positions": plies,
        "unique_positions": len(unique),
        "labelled_positions": labelled,
        "top_line_is_not_the_move_played": differs,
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
