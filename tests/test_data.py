"""Lots on disk: what is written is what is read, and the fast decode agrees
with a replay under the rules engine and with the reference engine."""

from __future__ import annotations

import json
import random

import numpy as np
import pyffish
import pytest

from thunderbolt import rules
from thunderbolt.data.lots import (
    ADJUDICATED,
    GamesLot,
    GamesWriter,
    PositionsLot,
    PositionsWriter,
)
from thunderbolt.rules import Outcome, Position, Reason

VARIANT = "xiangqi"
ENDGAME = "4k4/9/9/9/9/9/9/9/9/3K1R3 w - - 7 1"
PIECES = " KABNRCP"


def random_game(rng: random.Random, start: str | None = None, limit: int = 90) -> dict:
    position = Position(start) if start else Position()
    moves = []
    while len(moves) < limit and position.outcome()[0] == Outcome.ONGOING:
        moves.append(rng.choice(position.legal_moves()))
        position.push(moves[-1])
    outcome, reason = position.outcome()
    if outcome == Outcome.ONGOING:
        outcome, reason = Outcome.DRAW, ADJUDICATED
    return {"moves": moves, "outcome": outcome, "reason": reason, "start": start}


def to_reference(move: int) -> str:
    """Our ranks run 0-9, the reference's 1-10."""
    text = rules.move_to_text(move)
    return f"{text[0]}{int(text[1]) + 1}{text[2]}{int(text[3]) + 1}"


def board_text(board: np.ndarray) -> str:
    """The placement field of a FEN, built from a decoded board alone."""
    ranks = []
    for rank in range(9, -1, -1):
        text, empty = "", 0
        for piece in board[rank * 9 : rank * 9 + 9]:
            if not piece:
                empty += 1
                continue
            letter = PIECES[piece & 7]
            text += (str(empty) if empty else "") + (letter.lower() if piece & 8 else letter)
            empty = 0
        ranks.append(text + (str(empty) if empty else ""))
    return "/".join(ranks)


@pytest.fixture(scope="module")
def games() -> list[dict]:
    rng = random.Random(20261229)
    return [random_game(rng, ENDGAME if i % 4 == 3 else None) for i in range(40)]


@pytest.fixture(scope="module")
def lot(games: list[dict], tmp_path_factory: pytest.TempPathFactory) -> GamesLot:
    directory = tmp_path_factory.mktemp("lots") / "games"
    with GamesWriter(directory, {"value": "<i2"}, {"tags": "<u2"}) as writer:
        for index, game in enumerate(games):
            values = [(-1) ** ply * ply for ply in range(len(game["moves"]))]
            writer.add(**game, ply={"value": values}, game={"tags": index})
    return GamesLot(directory)


def test_a_games_lot_reads_back_what_was_written(games: list[dict], lot: GamesLot) -> None:
    assert len(lot) == len(games)
    for index, game in enumerate(games):
        assert lot.game_moves(index).tolist() == game["moves"]
        assert (lot.games[index]["outcome"], lot.games[index]["reason"]) == (
            game["outcome"],
            game["reason"],
        )
        first = int(lot.offsets[index])
        assert (
            lot.ply_columns["value"][first : first + 3].tolist() == [0, -1, 2][: len(game["moves"])]
        )
    assert lot.game_columns["tags"].tolist() == list(range(len(games)))


def test_decoded_boards_equal_a_replay_under_the_rules(games: list[dict], lot: GamesLot) -> None:
    samples = [(g, ply) for g, game in enumerate(games) for ply in range(len(game["moves"]) + 1)]
    shuffled = random.Random(1).sample(samples, len(samples))
    for order in (samples, shuffled):  # the sorted path continues; the other replays
        game, ply = np.array(order).T
        boards, turn, rule = lot.boards(game, ply)
        for row, (g, at) in enumerate(order):
            if row % 7 and order is shuffled:
                continue
            position = lot.position(g, at)
            assert boards[row].tolist() == [position.piece_at(sq) for sq in range(90)]
            assert turn[row] == position.turn
            assert rule[row] == int(position.fen().split()[4])


def test_decoded_boards_equal_the_reference_engine(games: list[dict], lot: GamesLot) -> None:
    for g, game in enumerate(games[:12]):
        plies = np.arange(len(game["moves"]) + 1)
        boards, turn, _ = lot.boards(np.full(len(plies), g), plies)
        played = [to_reference(m) for m in game["moves"]]
        start = game["start"] or rules.START_FEN
        for at in range(0, len(plies), 5):
            fields = pyffish.get_fen(VARIANT, start, played[:at]).split()
            assert board_text(boards[at]) == fields[0]
            assert "wb"[turn[at]] == fields[1]


def test_locate_maps_a_move_index_to_its_game_and_ply(games: list[dict], lot: GamesLot) -> None:
    game, ply = lot.locate(np.arange(len(lot.moves)))
    expected = [(g, at) for g, item in enumerate(games) for at in range(len(item["moves"]))]
    assert list(zip(game.tolist(), ply.tolist(), strict=True)) == expected


def test_a_sample_outside_its_game_is_refused(games: list[dict], lot: GamesLot) -> None:
    with pytest.raises(IndexError):
        lot.boards([0], [len(games[0]["moves"]) + 1])
    with pytest.raises(IndexError):
        lot.boards([len(games)], [0])


def test_the_writer_refuses_games_the_rules_do_not_allow(tmp_path) -> None:
    mate = "4k4/R8/9/9/9/9/9/9/9/1R1K5 w - - 0 1"
    with GamesWriter(tmp_path / "lot") as writer:
        with pytest.raises(ValueError):  # an illegal move
            writer.add([rules.move_from_text("a0a5")])
        with pytest.raises(ValueError):  # a result claimed for an open game
            writer.add([rules.move_from_text("h2e2")], Outcome.RED_WINS, Reason.CHECKMATE)
        with pytest.raises(ValueError):  # an adjudication with no result
            writer.add([], Outcome.ONGOING, ADJUDICATED)
        with pytest.raises(ValueError):  # a capture clock that cannot be stored
            writer.add([], start="4k4/9/9/9/9/9/9/9/9/3K1R3 w - - 300 1")
        finished = Position(mate)
        finished.push(rules.move_from_text("b0b9"))
        assert finished.outcome() == (Outcome.RED_WINS, Reason.CHECKMATE)
        with pytest.raises(ValueError):  # the wrong result for a finished game
            writer.add([rules.move_from_text("b0b9")], Outcome.DRAW, ADJUDICATED, start=mate)
        writer.add([rules.move_from_text("b0b9")], Outcome.RED_WINS, Reason.CHECKMATE, start=mate)
        writer.add([rules.move_from_text("h2e2")])  # an opening line, left open
    assert len(GamesLot(tmp_path / "lot")) == 2


def test_a_lot_is_never_overwritten_and_never_read_unfinished(tmp_path) -> None:
    with GamesWriter(tmp_path / "lot") as writer:
        writer.add([])
    with pytest.raises(FileExistsError):
        GamesWriter(tmp_path / "lot")
    with pytest.raises(RuntimeError), GamesWriter(tmp_path / "broken"):
        raise RuntimeError("the build failed half way")
    with pytest.raises(FileNotFoundError):
        GamesLot(tmp_path / "broken")
    with pytest.raises(ValueError):
        PositionsLot(tmp_path / "lot")


def test_a_column_can_hold_several_numbers_per_ply(tmp_path) -> None:
    moves = [rules.move_from_text("h2e2"), rules.move_from_text("h9g7")]
    with GamesWriter(tmp_path / "lot", {"top": "(3,)<i2"}) as writer:
        writer.add(moves, ply={"top": [[1, 2, 3], [-4, -5, -6]]})
        with pytest.raises(ValueError):
            writer.add(moves, ply={"top": [[1, 2], [3, 4]]})
    assert GamesLot(tmp_path / "lot").ply_columns["top"].tolist() == [[1, 2, 3], [-4, -5, -6]]


def test_a_column_value_that_does_not_fit_is_refused(tmp_path) -> None:
    with GamesWriter(tmp_path / "lot", {"value": "<i2"}) as writer:
        with pytest.raises(ValueError):
            writer.add([rules.move_from_text("h2e2")], ply={"value": [40000]})
        with pytest.raises(ValueError):
            writer.add([rules.move_from_text("h2e2")], ply={"value": [1, 2]})


def test_a_positions_lot_round_trips(games: list[dict], tmp_path) -> None:
    fens = []
    for game in games[:10]:
        position = Position(game["start"]) if game["start"] else Position()
        for move in game["moves"]:
            position.push(move)
            fens.append(position.fen())
    with PositionsWriter(tmp_path / "lot", {"best": "<u2", "value": "<i2"}) as writer:
        for index, fen in enumerate(fens):
            writer.add(fen, best=index % 8100, value=-index)
    lot = PositionsLot(tmp_path / "lot")
    assert len(lot) == len(fens)
    assert lot.columns["value"].tolist() == [-i for i in range(len(fens))]
    order = random.Random(2).sample(range(len(fens)), len(fens))
    boards, turn, rule = lot.boards(order)
    for row, index in enumerate(order):
        fields = fens[index].split()
        assert board_text(boards[row]) == fields[0]
        assert ("wb"[turn[row]], str(rule[row])) == (fields[1], fields[4])
        assert lot.position(index).fen().split()[:5] == fields[:5]
    with pytest.raises(IndexError):
        lot.boards([len(fens)])


def test_a_truncated_positions_file_is_refused(tmp_path) -> None:
    with PositionsWriter(tmp_path / "lot") as writer:
        writer.add(ENDGAME)
        writer.add(rules.START_FEN)
    path = tmp_path / "lot" / "positions.bin"
    path.write_bytes(path.read_bytes()[:-3])
    fmt = json.loads((tmp_path / "lot" / "format.json").read_text())
    fmt["positions_bytes"] -= 3
    (tmp_path / "lot" / "format.json").write_text(json.dumps(fmt))
    with pytest.raises(ValueError):
        PositionsLot(tmp_path / "lot")
