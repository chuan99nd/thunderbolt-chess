"""Augmentation against the rules engine: an image must be the same game, seen differently.

The oracle is a position built from a transformed FEN string, so it shares
nothing with the square tables under test.
"""

import random
from pathlib import Path

import numpy as np
import pytest

from thunderbolt.data import augment
from thunderbolt.data.augment import COLOR_SWAP, MIRROR_LR
from thunderbolt.data.lots import GamesLot, GamesWriter
from thunderbolt.rules import Outcome, Position, Reason

METHODS = [MIRROR_LR, COLOR_SWAP]


def image_fen(method: str, fen: str) -> str:
    """The FEN of the image, by rewriting the text."""
    ranks, turn, *rest = fen.split()
    rows = [row[::-1] for row in ranks.split("/")]
    if method == COLOR_SWAP:
        rows, turn = [row.swapcase() for row in rows[::-1]], "b" if turn == "w" else "w"
    return " ".join(["/".join(rows), turn, *rest])


def board_of(position: Position) -> np.ndarray:
    return np.array([[position.piece_at(square) for square in range(90)]], np.uint8)


def random_games(count: int, plies: int, seed: int) -> list[list[int]]:
    rng, games = random.Random(seed), []
    for _ in range(count):
        position, line = Position(), []
        while len(line) < plies and position.outcome()[0] == Outcome.ONGOING:
            line.append(rng.choice(position.legal_moves()))
            position.push(line[-1])
        games.append(line)
    return games


GAMES = random_games(count=6, plies=120, seed=4)


@pytest.mark.parametrize("method", METHODS)
def test_the_image_of_a_position_is_the_position_of_the_image_fen(method: str) -> None:
    for game in GAMES:
        position = Position()
        for move in game:
            position.push(move)
            image = Position(image_fen(method, position.fen()))
            board, turn = augment.boards(method, board_of(position), np.array([position.turn]))
            assert (board == board_of(image)).all() and turn[0] == image.turn
            # the legal moves of the image are the images of the legal moves
            legal = np.array(position.legal_moves(), np.uint16)
            assert sorted(augment.moves(method, legal)) == sorted(image.legal_moves())
            assert position.in_check() == image.in_check()


@pytest.mark.parametrize("method", METHODS)
def test_the_image_of_a_game_is_a_legal_game_with_the_matching_result(method: str) -> None:
    # played to the end, so real results are met; the image starts from the
    # image of the opening array, which for a colour swap has Black to move
    finished = 0
    for game in random_games(count=20, plies=900, seed=9):
        original, image = Position(), Position(image_fen(method, Position().fen()))
        for move, mapped in zip(
            game, augment.moves(method, np.array(game, np.uint16)), strict=True
        ):
            original.push(move)
            image.push(int(mapped))  # push refuses an illegal move
        outcome, reason = original.outcome()
        expected = augment.outcomes(method, np.array([outcome]))[0]
        assert image.outcome() == (expected, reason)
        finished += reason in (Reason.CHECKMATE, Reason.STALEMATE)
    assert finished >= 3


def test_a_colour_swap_hands_the_win_to_the_other_colour() -> None:
    results = np.array([Outcome.ONGOING, Outcome.RED_WINS, Outcome.BLACK_WINS, Outcome.DRAW])
    assert list(augment.outcomes(COLOR_SWAP, results)) == [
        Outcome.ONGOING,
        Outcome.BLACK_WINS,
        Outcome.RED_WINS,
        Outcome.DRAW,
    ]
    assert list(augment.outcomes(MIRROR_LR, results)) == list(results)


def test_known_squares_and_moves() -> None:
    # h2e2, the central cannon opening: from square 2*9+7 to 2*9+4
    h2e2, b2e2 = (2 * 9 + 7) * 90 + 2 * 9 + 4, (2 * 9 + 1) * 90 + 2 * 9 + 4
    h7e7 = (7 * 9 + 1) * 90 + 7 * 9 + 4  # the same move for Black, files counted from Red's left
    found = augment.moves(MIRROR_LR, np.array([h2e2, augment.NO_MOVE], np.uint16))
    assert list(found) == [b2e2, augment.NO_MOVE] and found.dtype == np.uint16
    assert list(augment.moves(COLOR_SWAP, np.array([[h2e2]], np.uint16)).ravel()) == [h7e7]


@pytest.mark.parametrize("method", METHODS)
def test_each_method_undoes_itself_and_the_two_commute(method: str) -> None:
    rng = np.random.default_rng(0)
    codes = np.array([0, *range(1, 8), *range(9, 16)], np.uint8)  # empty, Red, Black
    board = codes[rng.integers(0, 15, (50, 90))]
    turn = rng.integers(0, 2, 50).astype(np.uint8)
    played = rng.integers(0, 8100, (50, 4)).astype(np.uint16)
    once = augment.boards(method, board, turn)
    twice = augment.boards(method, *once)
    assert (twice[0] == board).all() and (twice[1] == turn).all()
    assert not (once[0] == board).all()
    assert (augment.moves(method, augment.moves(method, played)) == played).all()
    other = METHODS[1 - METHODS.index(method)]
    one_way = augment.boards(other, *once)
    other_way = augment.boards(method, *augment.boards(other, board, turn))
    assert (one_way[0] == other_way[0]).all() and (one_way[1] == other_way[1]).all()


def test_the_draw_follows_the_shares_and_the_seed() -> None:
    spec = [{"method": MIRROR_LR, "share": 0.5}, {"method": COLOR_SWAP, "share": 0.25}]
    chosen = augment.draw(np.random.default_rng(3), 40_000, spec)
    again = augment.draw(np.random.default_rng(3), 40_000, spec)
    assert list(chosen) == [MIRROR_LR, COLOR_SWAP]
    assert all((chosen[m] == again[m]).all() for m in chosen)
    # binomial standard errors are 0.25% and 0.22%
    assert chosen[MIRROR_LR].mean() == pytest.approx(0.5, abs=0.01)
    assert chosen[COLOR_SWAP].mean() == pytest.approx(0.25, abs=0.01)
    assert (chosen[MIRROR_LR] & chosen[COLOR_SWAP]).mean() == pytest.approx(0.125, abs=0.01)
    assert augment.draw(np.random.default_rng(3), 5, []) == {}
    assert augment.draw(np.random.default_rng(3), 5, [{"method": MIRROR_LR, "share": 1}])[
        MIRROR_LR
    ].all()


@pytest.mark.parametrize(
    "spec",
    [
        [{"method": "rotate-90", "share": 0.5}],
        [{"method": MIRROR_LR, "share": 0}],
        [{"method": MIRROR_LR, "share": 1.5}],
        [{"method": MIRROR_LR, "share": 0.5}, {"method": MIRROR_LR, "share": 0.5}],
    ],
)
def test_a_bad_augmentation_list_is_refused(spec: list) -> None:
    with pytest.raises(ValueError):
        augment.draw(np.random.default_rng(0), 5, spec)


def test_a_batch_read_from_a_lot_is_augmented_in_place_where_chosen(tmp_path: Path) -> None:
    with GamesWriter(tmp_path / "lot", {"cand_move": "(2,)<u2"}) as writer:
        for game in GAMES:
            candidates = [[move, augment.NO_MOVE] for move in game]
            writer.add(game, ply={"cand_move": candidates})
    lot = GamesLot(tmp_path / "lot")
    index = np.random.default_rng(1).integers(0, len(lot.moves), 300)
    game, ply = lot.locate(index)
    board, turn, _ = lot.boards(game, ply)
    played = np.array(lot.moves[index])
    candidates = np.array(lot.ply_columns["cand_move"][index])
    outcome = np.full(300, Outcome.RED_WINS, np.uint8)
    plain = board.copy(), turn.copy(), played.copy()

    spec = [{"method": MIRROR_LR, "share": 0.5}, {"method": COLOR_SWAP, "share": 0.5}]
    chosen = augment.draw(np.random.default_rng(2), 300, spec)
    augment.apply(chosen, board, turn, [played, candidates], outcome)

    for i in range(300):
        fen = lot.position(int(game[i]), int(ply[i])).fen()
        expected_move = np.array([plain[2][i]], np.uint16)
        for method in METHODS:
            if chosen[method][i]:
                fen = image_fen(method, fen)
                expected_move = augment.moves(method, expected_move)
        image = Position(fen)
        assert (board[i] == board_of(image)[0]).all() and turn[i] == image.turn
        assert played[i] == expected_move[0] and played[i] in image.legal_moves()
        assert list(candidates[i]) == [played[i], augment.NO_MOVE]
        assert outcome[i] == (Outcome.BLACK_WINS if chosen[COLOR_SWAP][i] else Outcome.RED_WINS)
    untouched = ~(chosen[MIRROR_LR] | chosen[COLOR_SWAP])
    assert 40 < untouched.sum() < 110
    assert (board[untouched] == plain[0][untouched]).all()
