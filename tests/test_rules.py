"""Known-answer tests for the rules engine (INV-5).

The oracle is Fairy-Stockfish through ``pyffish``: an independent engine,
queried live, so no expected value here was produced by the code under test.
Slow cases run with ``uv run pytest -m slow``.
"""

import json
import os
import random
import subprocess
import sys

import numpy as np
import pyffish
import pytest

from thunderbolt import rules
from thunderbolt.rules import Outcome, Position, Reason, move_from_text, move_to_text

VARIANT = "xiangqi"


def to_reference(move: int) -> str:
    """Our ranks run 0-9, the reference's 1-10."""
    text = move_to_text(move)
    return f"{text[0]}{int(text[1]) + 1}{text[2]}{int(text[3]) + 1}"


def reference_perft(fen: str, depth: int) -> int:
    moves = pyffish.legal_moves(VARIANT, fen, [])
    if depth == 1:
        return len(moves)
    return sum(reference_perft(pyffish.get_fen(VARIANT, fen, [m]), depth - 1) for m in moves)


def random_game(seed: int, max_plies: int) -> tuple[Position, list[int]]:
    rng = random.Random(seed)
    position, played = Position(), []
    for _ in range(max_plies):
        moves = position.legal_moves()
        if not moves:
            break
        played.append(rng.choice(moves))
        position.push(played[-1])
    return position, played


def test_start_position_matches_reference() -> None:
    assert pyffish.start_fen(VARIANT) == rules.START_FEN
    assert Position().fen() == rules.START_FEN


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_perft_start_position(depth: int) -> None:
    assert Position().perft(depth) == reference_perft(rules.START_FEN, depth)


@pytest.mark.slow
def test_perft_start_position_depth_4() -> None:
    assert Position().perft(4) == reference_perft(rules.START_FEN, 4)


@pytest.mark.parametrize("seed", range(8))
def test_legal_moves_and_fen_match_reference_along_random_games(seed: int) -> None:
    rng = random.Random(seed)
    position, played = Position(), []
    for _ in range(120):
        ours = sorted(to_reference(m) for m in position.legal_moves())
        assert ours == sorted(pyffish.legal_moves(VARIANT, rules.START_FEN, played))
        assert position.fen() == pyffish.get_fen(VARIANT, rules.START_FEN, played)
        if not ours:
            break
        move = rng.choice(position.legal_moves())
        position.push(move)
        played.append(to_reference(move))


@pytest.mark.parametrize("seed", range(100, 108))
def test_perft_depth_2_matches_reference_in_middlegames(seed: int) -> None:
    position, _ = random_game(seed, max_plies=30 + 10 * (seed % 8))
    assert position.perft(2) == reference_perft(position.fen(), 2)


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(200, 230))
def test_perft_depth_3_matches_reference_in_middlegames(seed: int) -> None:
    position, _ = random_game(seed, max_plies=20 + 5 * (seed % 30))
    assert position.perft(3) == reference_perft(position.fen(), 3)


def test_perft_restores_the_position() -> None:
    position, _ = random_game(seed=3, max_plies=40)
    before = (position.fen(), position.key, position.ply)
    position.perft(3)
    assert (position.fen(), position.key, position.ply) == before


def test_push_then_pop_restores_the_position() -> None:
    position, played = random_game(seed=5, max_plies=60)
    for _ in played:
        position.pop()
    assert position.fen() == rules.START_FEN
    assert position.key == Position().key
    with pytest.raises(IndexError):
        position.pop()


def test_key_depends_on_position_not_on_path() -> None:
    a, b = Position(), Position()
    for text in ("h2e2", "h9g7", "b0c2"):
        a.push(move_from_text(text))
    for text in ("b0c2", "h9g7", "h2e2"):
        b.push(move_from_text(text))
    assert a.key == b.key
    assert a.key != Position().key


def test_move_text_round_trip() -> None:
    for move in Position().legal_moves():
        assert move_from_text(move_to_text(move)) == move
    assert move_to_text(move_from_text("h2e2")) == "h2e2"
    with pytest.raises(ValueError):
        move_from_text("e2")


def test_illegal_move_is_refused() -> None:
    position = Position()
    with pytest.raises(ValueError):
        position.push(move_from_text("a0a5"))  # the chariot cannot pass its own soldier
    with pytest.raises(ValueError):
        position.push(8100)
    assert position.fen() == rules.START_FEN


def test_generals_may_not_face_each_other() -> None:
    # Red's horse is the only piece between the generals, and every horse move leaves the file.
    position = Position("4k4/9/9/9/9/9/9/9/4N4/4K4 w - - 0 1")
    moves = [move_to_text(m) for m in position.legal_moves()]
    assert moves
    assert not [m for m in moves if m.startswith("e1")]


@pytest.mark.parametrize(
    "fen",
    [
        "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABN w - - 0 1",  # short rank
        "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBA1ABNR w - - 0 1",  # no Red general
        "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNX w - - 0 1",  # unknown piece
        "4k4/9/9/9/9/9/9/9/9/4K4 w - - 0 1",  # generals facing, side not to move in check
    ],
)
def test_invalid_fen_is_refused(fen: str) -> None:
    with pytest.raises(ValueError):
        Position(fen)


@pytest.mark.parametrize(
    ("fen", "reason"),
    [
        ("3k5/3R5/3K5/9/9/9/9/9/9/9 b - - 0 1", None),  # check, but the chariot can be taken
        ("3k5/9/3PK4/9/9/9/9/9/9/9 b - - 0 1", Reason.STALEMATE),
        ("3k5/9/9/9/9/9/9/9/3R5/3RK4 b - - 0 1", Reason.CHECKMATE),
    ],
)
def test_no_legal_move_loses_as_in_reference(fen: str, reason: Reason | None) -> None:
    position = Position(fen)
    reference_moves = pyffish.legal_moves(VARIANT, fen, [])
    assert len(position.legal_moves()) == len(reference_moves)
    if reason is None:
        assert reference_moves
        assert position.outcome()[1] not in (Reason.CHECKMATE, Reason.STALEMATE)
    else:
        # The reference scores the position for the side to move: a mate score against it.
        assert pyffish.game_result(VARIANT, fen, []) == -pyffish.VALUE_MATE
        assert position.outcome() == (Outcome.RED_WINS, reason)


@pytest.mark.parametrize("clock", [0, 99, 100, 150])
def test_move_limit_draw_matches_reference(clock: int) -> None:
    fen = f"4k4/9/9/9/9/9/9/9/R8/3K5 w - - {clock} 1"
    ended, value = pyffish.is_optional_game_end(VARIANT, fen, [])
    expected = (Outcome.DRAW, Reason.MOVE_LIMIT) if ended else (Outcome.ONGOING, Reason.NONE)
    assert not ended or value == pyffish.VALUE_DRAW
    assert Position(fen).outcome() == expected


@pytest.mark.parametrize(
    "fen",
    [
        "4k4/9/9/9/9/9/9/9/9/3K5 w - - 0 1",
        "2b1k4/9/9/9/9/9/9/9/4A4/3K5 w - - 0 1",
        "4k4/9/9/9/9/9/9/9/4C4/3K5 w - - 0 1",
        "4k4/9/9/9/9/9/9/9/4P4/3K5 w - - 0 1",
        "3nk4/9/9/9/9/9/9/9/4A4/3K5 w - - 0 1",
    ],
)
def test_insufficient_material_matches_reference(fen: str) -> None:
    neither_can_win = all(pyffish.has_insufficient_material(VARIANT, fen, []))
    drawn = Position(fen).outcome() == (Outcome.DRAW, Reason.INSUFFICIENT_MATERIAL)
    assert drawn == neither_can_win


def reference_verdict(position: Position, played: list[str]) -> Outcome:
    """The reference's optional game end, turned from a side-to-move score into an outcome."""
    ended, value = pyffish.is_optional_game_end(VARIANT, rules.START_FEN, played)
    if not ended:
        return Outcome.ONGOING
    if value == pyffish.VALUE_DRAW:
        return Outcome.DRAW
    red_wins = (value > 0) == (position.turn == 0)
    return Outcome.RED_WINS if red_wins else Outcome.BLACK_WINS


@pytest.mark.parametrize(
    ("fen", "lead_in", "cycle", "expected"),
    [
        # Red's chariot checks on every move: Red loses.
        (
            "4k4/9/9/9/9/9/9/9/R8/3K5 w - - 0 1",
            ["a1e1", "e9f9"],
            ["e1f1", "f9e9", "f1e1", "e9f9"],
            Outcome.BLACK_WINS,
        ),
        # The same with colours reversed: Black loses.
        (
            "3k5/r8/9/9/9/9/9/9/9/4K4 b - - 0 1",
            ["a8e8", "e0f0"],
            ["e8f8", "f0e0", "f8e8", "e0f0"],
            Outcome.RED_WINS,
        ),
        # Nobody checks: a draw.
        ("4k4/9/9/9/9/9/P8/9/9/3K5 w - - 0 1", [], ["d0d1", "e9e8", "d1d0", "e8e9"], Outcome.DRAW),
        # A soldier across the river steps sideways and back: repetition survives soldier moves.
        ("4k4/9/9/2P6/9/9/9/9/9/3K5 w - - 0 1", [], ["c6d6", "e9e8", "d6c6", "e8e9"], Outcome.DRAW),
    ],
)
def test_third_occurrence_ends_the_game_as_in_reference(
    fen: str, lead_in: list[str], cycle: list[str], expected: Outcome
) -> None:
    position = Position(fen)
    reference_moves: list[str] = []
    for ply in range(len(lead_in) + 12):
        text = lead_in[ply] if ply < len(lead_in) else cycle[(ply - len(lead_in)) % 4]
        move = move_from_text(text)
        position.push(move)
        reference_moves.append(to_reference(move))
        ended, value = pyffish.is_optional_game_end(VARIANT, fen, reference_moves)
        outcome, reason = position.outcome()
        assert (outcome != Outcome.ONGOING) == ended
        if ended:
            break
    assert outcome == expected
    assert reason == (Reason.REPETITION if expected == Outcome.DRAW else Reason.PERPETUAL_CHECK)
    side_to_move_wins = (expected == Outcome.RED_WINS) == (position.turn == 0)
    assert value == (0 if expected == Outcome.DRAW else (1 if side_to_move_wins else -1) * 32000)


@pytest.mark.parametrize("seed", range(40))
def test_repetition_verdict_matches_reference_on_repeating_games(seed: int) -> None:
    """Random games in which each side often takes its last move back.

    Known gap: the reference also rules on perpetual chase, which is not
    implemented yet. There, and only there, we say draw where it names a loser.
    """
    rng = random.Random(seed)
    position, ours, played = Position(), [], []
    for _ in range(300):
        moves = position.legal_moves()
        outcome, reason = position.outcome()
        if not moves or reason == Reason.INSUFFICIENT_MATERIAL:
            break
        expected = reference_verdict(position, played)
        assert (outcome == Outcome.ONGOING) == (expected == Outcome.ONGOING)
        if outcome != Outcome.ONGOING:
            assert outcome == expected or (reason == Reason.REPETITION and expected != Outcome.DRAW)
            break
        move = rng.choice(moves)
        if len(ours) >= 2 and rng.random() < 0.6:
            origin, target = divmod(ours[-2], 90)
            if target * 90 + origin in moves:
                move = target * 90 + origin
        position.push(move)
        ours.append(move)
        played.append(to_reference(move))


def test_release_build_has_no_instrumentation() -> None:
    assert not rules.debug_enabled()
    Position().perft(2)
    assert set(rules.debug_counters().values()) == {0}


def test_debug_build_counts_work_and_passes_its_self_checks() -> None:
    script = (
        "import json; from thunderbolt import rules;"
        "p = rules.Position(); n = p.perft(3);"
        "print(json.dumps([rules.debug_enabled(), n, rules.debug_counters()]))"
    )
    env = {**os.environ, rules.DEBUG_ENV: "1"}
    done = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
    )
    enabled, nodes, counters = json.loads(done.stdout)
    assert enabled
    assert nodes == Position().perft(3)
    # perft(3) expands the root and its 44 replies, and counts the moves of the 1,920 after that.
    assert counters["nodes"] == 1 + 44 + 1920
    assert counters["legal_moves"] == 44 + 1920 + nodes
    assert counters["self_checks"] > 0
    assert counters["self_check_failures"] == 0


def test_packed_position_bytes_match_a_hand_calculation():
    # Rook a0 (square 0), king d0 (3), black king e9 (85), Black to move, clock 37.
    packed = rules.Position("4k4/9/9/9/9/9/9/9/9/R2K5 b - - 37 9").pack()
    occupancy = [0b0000_1001, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 << (85 - 80), 1 << (90 - 88)]
    # nibbles in square order, low first: rook 5, king 1, black king 9
    assert list(packed) == [*occupancy, 37, 0x15, 0x09]


def test_packing_round_trips_through_random_games():
    rng = random.Random(7)
    assert len(rules.Position().pack()) == 29
    for _ in range(20):
        position = rules.Position()
        for _ in range(120):
            moves = position.legal_moves()
            if not moves:
                break
            position.push(rng.choice(moves))
            again = rules.Position.unpack(position.pack())
            assert again.fen().split()[:5] == position.fen().split()[:5]
            assert again.key == position.key


def test_unpacking_refuses_what_is_not_a_position():
    good = rules.Position().pack()
    for bad in (good[:12], good[:-1], bytes(13), good[:13] + bytes(16)):
        with pytest.raises(ValueError):
            rules.Position.unpack(bad)


def board_of(fen: str) -> tuple[np.ndarray, np.ndarray]:
    """A FEN as a batch of one, read here because ``Position`` refuses some of these boards."""
    placement, side = fen.split()[:2]
    squares: list[int] = []
    for rank in reversed(placement.split("/")):
        for char in rank:
            if char.isdigit():
                squares += [0] * int(char)
            else:
                squares.append("KABNRCP".index(char.upper()) + 1 + 8 * char.islower())
    return np.array([squares], np.uint8), np.array([side == "b"], np.uint8)


def batch_moves(fen: str, **options: bool) -> list[str]:
    row = rules.legal_moves(*board_of(fen), **options)[0]
    return sorted(move_to_text(move) for move in row[row != 65535])


# Black to move on a board where Red's general on f1 stands in check: what is left when the
# turn of a position with the mover in check is changed. The moves are written out by hand:
# "i1": "f1 g1" means i1f1 and i1g1. Black's general on d9 always has d8 and e9.
WAITING_SIDE_IN_CHECK = {
    "rook": (
        "3k5/9/9/9/9/9/9/9/5K2r/9 b - - 0 1",
        {"i1": "f1 g1 h1 i0 i2 i3 i4 i5 i6 i7 i8 i9", "d9": "d8 e9"},
        ["i1f1"],
    ),
    "horse": (
        "3k5/9/9/9/9/9/6n2/9/5K3/9 b - - 0 1",
        {"g3": "f1 h1 e2 e4 i2 i4 f5 h5", "d9": "d8 e9"},
        ["g3f1"],
    ),
    "cannon over a screen": (  # the screen is Red's soldier on f2, which it cannot take
        "3k5/9/9/9/5c3/9/9/5P3/5K3/9 b - - 0 1",
        {"f5": "f1 f3 f4 f6 f7 f8 f9 a5 b5 c5 d5 e5 g5 h5 i5", "d9": "d8 e9"},
        ["f5f1"],
    ),
    "rook and horse together": (
        "3k5/9/9/9/9/9/6n2/9/5K2r/9 b - - 0 1",
        {
            "i1": "f1 g1 h1 i0 i2 i3 i4 i5 i6 i7 i8 i9",
            "g3": "f1 h1 e2 e4 i2 i4 f5 h5",
            "d9": "d8 e9",
        },
        ["g3f1", "i1f1"],
    ),
    "pinned rook": (  # d2 checks f2, but leaving the file uncovers d9 to the rook on d0
        "3k5/9/9/9/9/9/9/3r1K3/9/3R5 b - - 0 1",
        {"d2": "d0 d1 d3 d4 d5 d6 d7 d8", "d9": "d8 e9"},
        [],
    ),
}


@pytest.mark.parametrize("name", WAITING_SIDE_IN_CHECK)
def test_a_waiting_side_in_check_is_accepted_only_on_request(name: str) -> None:
    fen, by_origin, captures = WAITING_SIDE_IN_CHECK[name]
    assert Position(fen.replace(" b ", " w ")).in_check()  # a real position before the change
    with pytest.raises(ValueError, match="board 0 is not a position"):
        batch_moves(fen)
    by_hand = sorted(origin + to for origin, line in by_origin.items() for to in line.split())
    found = batch_moves(fen, allow_waiting_check=True)
    assert found == by_hand
    general = "f2" if name == "pinned rook" else "f1"
    assert [move for move in found if move.endswith(general)] == captures
    reference = pyffish.legal_moves(VARIANT, fen, [])
    assert sorted(to_reference(move_from_text(move)) for move in found) == sorted(reference)


def test_generals_that_face_each_other_are_a_waiting_side_in_check() -> None:
    # Each general checks the other, so the strict call refuses this board whoever moves:
    # no position leads to it by changing the turn. The option accepts it and gives the
    # steps off the file; a general never takes the other, in the reference neither.
    for side, by_hand in (("w", ["e0d0", "e0f0"]), ("b", ["e9d9", "e9f9"])):
        fen = f"4k4/9/9/9/9/9/9/9/9/4K4 {side} - - 0 1"
        with pytest.raises(ValueError, match="not a position"):
            batch_moves(fen)
        assert batch_moves(fen, allow_waiting_check=True) == by_hand
        reference = pyffish.legal_moves(VARIANT, fen, [])
        assert sorted(to_reference(move_from_text(move)) for move in by_hand) == sorted(reference)


def test_the_option_changes_nothing_on_boards_the_strict_call_accepts() -> None:
    boards, turns, expected, refused = [], [], [], 0
    for seed in range(4):
        position, played = random_game(seed, max_plies=100)
        for _ in played:
            position.pop()
            fen = position.fen()
            changed = fen.replace(" w ", " b ") if " w " in fen else fen.replace(" b ", " w ")
            # the turn changed as well, wherever the side to move is not in check
            for text in (fen, changed):
                if text == changed and position.in_check():
                    with pytest.raises(ValueError, match="not a position"):
                        batch_moves(text)
                    refused += 1
                    continue
                board, turn = board_of(text)
                boards.append(board[0])
                turns.append(turn[0])
                expected.append(sorted(pyffish.legal_moves(VARIANT, text, [])))
    assert refused  # the games do hold checks
    strict = rules.legal_moves(np.array(boards), np.array(turns))
    assert [sorted(to_reference(m) for m in row[row != 65535]) for row in strict] == expected
    allowed = rules.legal_moves(np.array(boards), np.array(turns), allow_waiting_check=True)
    assert np.array_equal(strict, allowed)


def test_the_option_accepts_no_other_fault() -> None:
    fen = WAITING_SIDE_IN_CHECK["rook"][0]
    board, turn = board_of(fen)
    no_general, two_generals = board.copy(), board.copy()
    no_general[board == 1] = 0
    two_generals[0, 3] = 1
    faults = [
        (no_general, turn),
        (two_generals, turn),
        (np.zeros_like(board), turn),
        (board, np.array([2], np.uint8)),
    ]
    for bad, side in faults:
        with pytest.raises(ValueError, match="board 1 is not a position"):
            rules.legal_moves(
                np.concatenate([board, bad]),
                np.concatenate([turn, side]),
                allow_waiting_check=True,
            )
