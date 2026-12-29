"""The UCI driver and the engine-game generator, against a deterministic fake engine."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from thunderbolt.data.generate import (
    NO_MOVE,
    NO_VALUE,
    EngineGamesConfig,
    generate_engine_games,
)
from thunderbolt.data.lots import ADJUDICATED, GamesLot
from thunderbolt.hashing import describe_files
from thunderbolt.rules import Outcome, Position, move_to_text
from thunderbolt.uci import MATE, Engine, EngineError, parse_lines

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
            best, lines = engine.search(played, nodes=10)
            score = lines[0][1]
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


# Pikafish 2026-09-06, MultiPV 3, `position startpos moves h2e2`, `go nodes 1500`.
TRANSCRIPT = """\
info depth 3 seldepth 4 multipv 1 score cp -22 nodes 938 nps 938000 time 1 pv h9g7
info depth 3 seldepth 5 multipv 2 score cp -50 nodes 938 nps 938000 time 1 pv b7e7 h0g2 h9g7
info depth 3 seldepth 5 multipv 3 score cp -57 nodes 938 nps 938000 time 1 pv c9e7 h0g2
info depth 4 seldepth 6 multipv 1 score cp -50 nodes 1500 nps 1500000 time 1 pv h9g7 h0g2 i9h9
info depth 4 seldepth 8 multipv 2 score cp -52 nodes 1500 nps 1500000 time 1 pv c9e7 h0g2 h9g7
info depth 4 seldepth 5 multipv 3 score cp -66 upperbound nodes 1500 time 1 pv b7e7 h0g2
"""


def test_candidate_lines_are_read_from_a_real_transcript() -> None:
    # Rank 3 ends on a bound, so its last exact line is the older c9e7, which
    # rank 2 now holds: it is dropped rather than listed twice.
    assert parse_lines(TRANSCRIPT.splitlines()) == [("h9g7", -50), ("c9e7", -52)]
    assert parse_lines(["info depth 9 multipv 1 score mate -3 pv a0a1"]) == [("a0a1", -MATE + 3)]
    assert parse_lines(["info string hello", "info depth 1 currmove a0a1"]) == []


PIKAFISH = Path(__file__).parents[1] / ".tools" / "pikafish-2026-09-06"


@pytest.mark.skipif(not PIKAFISH.is_dir(), reason="the teacher engine is not on this machine")
def test_a_lot_with_candidate_lines_from_the_real_engine(tmp_path) -> None:
    settings = EngineGamesConfig(
        engine=[str(PIKAFISH / "Pikafish-MacOS-universal")],
        engine_options={"Threads": 1, "Hash": 16, "EvalFile": str(PIKAFISH / "pikafish.nnue")},
        nodes=2000,
        games=4,
        seed=9,
        random_plies=6,
        max_plies=60,
        workers=2,
        multipv=4,
        balance_cp=100,
    )
    stats = generate_engine_games(settings, tmp_path / "lot")
    lot = GamesLot(tmp_path / "lot")
    moves, values = lot.ply_columns["cand_move"], lot.ply_columns["cand_value"]
    assert moves.shape == values.shape == (stats["positions"], 4)
    for game in range(4):
        opening, first = 6 + game % 2, int(lot.offsets[game])
        assert (moves[first : first + opening] == NO_MOVE).all()
        assert abs(int(values[first + opening, 0])) <= 100  # the opening was kept as balanced
        for ply in range(opening, len(lot.game_moves(game))):
            legal = lot.position(game, ply).legal_moves()
            listed = [int(m) for m in moves[first + ply] if m != NO_MOVE]
            assert listed and set(listed) <= set(legal) and len(set(listed)) == len(listed)
            assert (values[first + ply][: len(listed)] != NO_VALUE).all()
            assert int(lot.game_moves(game)[ply]) in legal
