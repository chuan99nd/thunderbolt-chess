"""A person against a machine: who can be played, how hard, and its replies.

Opponents are the arena's players, so a model answers here exactly as it
does in a match. Nothing is recorded: these games are not results.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from thunderbolt import arena, model_store
from thunderbolt.data.lots import ADJUDICATED
from thunderbolt.rules import Outcome, Position, Reason

# For a network, the temperature its policy is sampled at. For an engine, how
# many centipawns below its best line a move may be and still be chosen. Set
# by hand: no level has a measured Elo.
LEVELS = {
    "easy": {"temperature": 1.0, "margin": 300},
    "medium": {"temperature": 0.5, "margin": 100},
    "hard": {"temperature": 0.0, "margin": 0},
}
MOST_NODES = 1_000_000

_UNTRAINED = "untrained:"
_LINES = 8  # candidate lines an engine is asked for when it may choose a lesser one


def _engine(repo: Path) -> Path | None:
    """The newest Pikafish downloaded for this machine, if there is one."""
    found = [
        path for path in sorted((repo / ".tools").glob("pikafish-*/Pikafish-*")) if path.is_file()
    ]
    return found[-1] if found else None


def opponents(repo: Path) -> list[dict[str, Any]]:
    """Everyone who can be played. ``levels`` and ``nodes`` say which settings apply."""
    found = [
        {
            "id": manifest["id"],
            "name": f"{manifest['id']} ({manifest['model']})",
            "note": "Trained network, no search: one evaluation per move.",
            "levels": True,
            "nodes": False,
        }
        for manifest in model_store.manifests(repo)
        if manifest["family"] in arena.ADAPTERS
    ]
    if engine := _engine(repo):
        found.append(
            {
                "id": "pikafish",
                "name": f"Pikafish ({engine.parent.name.removeprefix('pikafish-')})",
                "note": "The teacher engine. More nodes per move make it search deeper.",
                "levels": True,
                "nodes": True,
            }
        )
    for path in sorted((repo / "models").glob("*/*/model.py")):
        ref = path.parent.relative_to(repo / "models").as_posix()
        if ref.split("/")[0] in arena.ADAPTERS:
            found.append(
                {
                    "id": _UNTRAINED + ref,
                    "name": f"{ref}, NOT TRAINED",
                    "note": "Random first weights: it knows nothing yet. It shows that the "
                    "chain from board to move works, not how the design plays.",
                    "levels": True,
                    "nodes": False,
                }
            )
    found.append(
        {
            "id": "random",
            "name": "Random mover",
            "note": "Any legal move, all equally likely.",
            "levels": False,
            "nodes": False,
        }
    )
    return found


def _build(repo: Path, opponent: str, level: str, nodes: int) -> arena.Player:
    if opponent not in {entry["id"] for entry in opponents(repo)}:
        raise ValueError(f"no such opponent: {opponent!r}")
    settings = LEVELS[level]
    seed = time.time_ns() % 2**32  # a game for a person should not repeat itself
    if opponent == "random":
        return arena.build_player({"kind": "random", "seed": seed}, repo)
    if opponent == "pikafish":
        path = _engine(repo)
        options = {"Threads": 1, "Hash": 64, "EvalFile": str(path.with_name("pikafish.nnue"))}
        if settings["margin"]:
            options["MultiPV"] = _LINES
        spec = {"kind": "uci", "command": [str(path)], "nodes": nodes, "options": options}
        return arena.build_player(spec | {"margin": settings["margin"], "seed": seed}, repo)
    chosen = {"temperature": settings["temperature"], "seed": seed}
    if opponent.startswith(_UNTRAINED):
        from thunderbolt import models
        from thunderbolt.policy_player import PolicyPlayer

        version = models.load(opponent.removeprefix(_UNTRAINED), repo)
        return PolicyPlayer(version, version.build(0), **chosen)
    return arena.build_player({"kind": "model", "model": opponent, "settings": chosen}, repo)


class Table:
    """The opponent now at the board, kept between moves; one at a time."""

    def __init__(self, repo: Path) -> None:
        self._repo, self._lock = repo, threading.Lock()
        self._key: tuple[str, str, int] | None = None
        self._player: arena.Player | None = None

    def reply(
        self, opponent: str, level: str, nodes: int, position: Position, moves: Sequence[int]
    ) -> tuple[int, dict[str, Any]]:
        """The opponent's move in ``position``, and what it cost."""
        if level not in LEVELS:
            raise ValueError(f"no such level: {level!r}")
        if not 1 <= nodes <= MOST_NODES:
            raise ValueError(f"nodes must be between 1 and {MOST_NODES}")
        with self._lock:
            key = (opponent, level, nodes)
            if key != self._key:
                self._leave()
                self._player = _build(self._repo, opponent, level, nodes)
                self._key = key
            if len(moves) < 2:
                self._player.new_game()
            started = time.perf_counter()
            try:
                move, spent = self._player.move(position.copy(), tuple(moves))
            except RuntimeError:  # an engine that died is started afresh next time
                self._leave()
                raise
            ms = (time.perf_counter() - started) * 1000
        return move, {"ms": ms, "evaluations": spent.evaluations, "flops": spent.flops}

    def _leave(self) -> None:
        if self._player is not None:
            self._player.close()
        self._key = self._player = None

    def close(self) -> None:
        with self._lock:
            self._leave()


def ending(position: Position) -> str | None:
    """How the game ended, in words; None while it goes on."""
    outcome, reason = position.outcome()
    return None if outcome == Outcome.ONGOING else describe(outcome, reason)


def describe(outcome: int, reason: int) -> str:
    """A result in words, for example ``Red wins: checkmate``."""
    result = {Outcome.RED_WINS: "Red wins", Outcome.BLACK_WINS: "Black wins"}.get(outcome, "Draw")
    why = "adjudicated" if reason == ADJUDICATED else Reason(reason).name.lower().replace("_", " ")
    return f"{result}: {why}"
