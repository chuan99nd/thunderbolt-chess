"""Augmentation applied while reading: the symmetries of the board (D-028, D-029).

Nothing here is ever written into a lot. The methods are named in
data/README.md; a recipe says which are applied and to what share of the
samples. Both are their own inverse.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from thunderbolt.rules import Outcome

MIRROR_LR = "mirror-lr"
COLOR_SWAP = "color-swap"

NO_MOVE = 65535

_SQUARES = np.arange(90)
# where each square goes: files reversed; and the board turned half a circle
_SQUARE_MAP = {
    MIRROR_LR: (_SQUARES // 9) * 9 + 8 - _SQUARES % 9,
    COLOR_SWAP: 89 - _SQUARES,
}
_MOVE_MAP = {
    name: (squares[:, None] * 90 + squares[None, :]).reshape(-1).astype(np.uint16)
    for name, squares in _SQUARE_MAP.items()
}
_OUTCOME_MAP = np.array(
    [Outcome.ONGOING, Outcome.BLACK_WINS, Outcome.RED_WINS, Outcome.DRAW], np.uint8
)


def _known(method: str) -> str:
    if method not in _SQUARE_MAP:
        raise ValueError(f"unknown augmentation {method!r}; known: {sorted(_SQUARE_MAP)}")
    return method


def boards(method: str, boards: np.ndarray, turn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The images of decoded boards (``n`` by 90 piece codes) and their sides to move."""
    image = boards[:, _SQUARE_MAP[_known(method)]]
    if method == COLOR_SWAP:
        return np.where(image > 0, image ^ 8, 0).astype(boards.dtype), turn ^ 1
    return image, turn.copy()


def moves(method: str, moves: np.ndarray) -> np.ndarray:
    """The images of moves (``from * 90 + to``), in any shape; ``NO_MOVE`` stays."""
    table = _MOVE_MAP[_known(method)]
    moves = np.asarray(moves)
    return np.where(moves == NO_MOVE, NO_MOVE, table[np.minimum(moves, 8099)]).astype(moves.dtype)


def outcomes(method: str, outcomes: np.ndarray) -> np.ndarray:
    """The images of game results: a colour swap hands a win to the other colour.

    A score from the side to move's point of view needs no such function:
    it is the same number in the image.
    """
    return _OUTCOME_MAP[outcomes] if _known(method) == COLOR_SWAP else np.array(outcomes)


def draw(
    rng: np.random.Generator, count: int, augmentation: Sequence[Mapping[str, Any]]
) -> dict[str, np.ndarray]:
    """Which of ``count`` samples get which method, as a recipe's list asks.

    Each entry holds ``method`` and ``share``, the probability that a
    sample is transformed; the methods are drawn independently, in the
    order listed, so the same generator state gives the same choice.
    """
    chosen = {}
    for entry in augmentation:
        if not 0 < entry["share"] <= 1:
            raise ValueError(f"share must be above 0 and at most 1: {dict(entry)}")
        if _known(entry["method"]) in chosen:
            raise ValueError(f"{entry['method']} is listed twice")
        chosen[entry["method"]] = rng.random(count) < entry["share"]
    return chosen


def apply(
    chosen: Mapping[str, np.ndarray],
    board: np.ndarray,
    turn: np.ndarray,
    move_columns: Sequence[np.ndarray] = (),
    outcome: np.ndarray | None = None,
) -> None:
    """Transforms, in place, the samples :func:`draw` chose.

    ``move_columns`` are arrays of moves aligned with the samples, one or
    several moves each: the move played, the teacher's candidates.
    """
    for method, rows in chosen.items():
        board[rows], turn[rows] = boards(method, board[rows], turn[rows])
        for column in move_columns:
            column[rows] = moves(method, column[rows])
        if outcome is not None:
            outcome[rows] = outcomes(method, outcome[rows])
