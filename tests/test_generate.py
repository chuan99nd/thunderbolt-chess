"""The UCI driver and the engine-game generator, against a deterministic fake engine."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from thunderbolt.data.generate import (
    NO_VALUE,
    EngineGamesConfig,
    describe_files,
    generate_engine_games,
)
from thunderbolt.data.lots import ADJUDICATED, GamesLot
from thunderbolt.rules import Outcome, Position, move_to_text
from thunderbolt.uci import MATE, Engine, EngineError

FAKE = [sys.executable, str(Path(__file__).with_name("fake_engine.py"))]


def expected(position: Position) -> tuple[str, int]:
    """What the fake engine answers, computed here from its stated rule."""
    moves, key = sorted(position.legal_moves()), position.key
    score = key % 201 - 100
    if key % 7 == 0:
        mate = key % 5 - 2 or 3
        score = MATE - mate if mate > 0 else -MATE - mate
    return move_to_text(moves[key % len(moves)]), score


def test_the_driver_reports_the_move_and_the_last_exact_score() -> None:
    with Engine(FAKE, {"Threads": 1}) as engine:
        assert engine.identity == "Fake 1"
        position, played, scores = Position(), [], []
        for _ in range(60):  # long enough to meet mate scores of both signs
            best, score = engine.search(played, nodes=10)
            assert (best, score) == expected(position)
            move = sorted(position.legal_moves())[position.key % 3]
            position.push(move)
            played.append(move_to_text(move))
            scores.append(score)
        assert max(scores) > MATE - 10 and min(scores) < -MATE + 10
        engine.new_game()
        assert engine.search(["h2e2"], nodes=10)[0] is not None


def test_a_dead_engine_raises() -> None:
    with pytest.raises(EngineError):
        Engine([sys.executable, "-c", "pass"])


def config(workers: int) -> EngineGamesConfig:
    return EngineGamesConfig(
        engine=FAKE, nodes=10, games=6, seed=3, random_plies=4, max_plies=30, workers=workers
    )


def test_generated_games_are_valid_and_labelled(tmp_path) -> None:
    stats = generate_engine_games(config(1), tmp_path / "lot")
    lot = GamesLot(tmp_path / "lot")
    assert len(lot) == stats["games"] == 6
    assert stats["positions"] == len(lot.moves)
    values = lot.ply_columns["value"]
    for game in range(len(lot)):
        first, moves = int(lot.offsets[game]), lot.game_moves(game)
        opening = 4 + game % 2  # odd games open with one more random ply
        assert (values[first : first + opening] == NO_VALUE).all()
        position = lot.position(game, opening)
        for ply in range(opening, len(moves)):  # every engine ply carries the engine's answer
            best, score = expected(position)
            assert (move_to_text(int(moves[ply])), int(values[first + ply])) == (best, score)
            position.push(int(moves[ply]))
        record = lot.games[game]
        if len(moves) == 30 and position.outcome()[0] == Outcome.ONGOING:
            assert (record["outcome"], record["reason"]) == (Outcome.DRAW, ADJUDICATED)
    assert stats["labelled_positions"] == int((np.asarray(values) != NO_VALUE).sum())
    assert 0 < stats["unique_positions"] <= stats["positions"]


def test_the_lot_does_not_depend_on_the_number_of_workers(tmp_path) -> None:
    generate_engine_games(config(1), tmp_path / "one")
    generate_engine_games(config(3), tmp_path / "three")
    assert describe_files(tmp_path / "one") == describe_files(tmp_path / "three")
    assert len(describe_files(tmp_path / "one")["files"]) == 5
