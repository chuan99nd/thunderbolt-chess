"""The datasets as the dashboard shows them: manifests, and figures counted from the files.

What a manifest states is shown as it stands. What it does not state, such
as how the scores are spread, is counted here from the lot itself. Lots are
immutable, so each is counted once per server.
"""

from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from thunderbolt.dashboard import play
from thunderbolt.data.generate import NO_MOVE, NO_VALUE
from thunderbolt.data.lots import GamesLot
from thunderbolt.rules import Outcome, move_to_text

SCORE_BAND = 100  # centipawns
SCORE_EDGE = 1000  # scores beyond it, mates included, share the two outer bands
LENGTH_BAND = 20  # plies
_CHUNK = 1 << 19  # positions decoded at a time


def _manifests(repo: Path, kind: str) -> list[dict[str, Any]]:
    folder = repo / "data" / "manifests" / kind
    return [
        yaml.safe_load(path.read_text()) | {"path": path.relative_to(repo).as_posix()}
        for path in sorted(folder.glob("*.yaml"))
    ]


def catalogue(repo: Path) -> dict[str, Any]:
    """Every registered lot with its file format, and every recipe."""
    lots = _manifests(repo, "lots")
    for lot in lots:
        lot["format"] = json.loads((lot_folder(repo, lot["id"]) / "format.json").read_text())
    return {"lots": lots, "recipes": _manifests(repo, "recipes")}


def lot_folder(repo: Path, lot: str) -> Path:
    """The files of a registered lot; ``KeyError`` for any other name."""
    if lot not in {path.stem for path in (repo / "data" / "manifests" / "lots").glob("*.yaml")}:
        raise KeyError(lot)
    return repo / "data" / "lots" / lot


def _scores(lot: GamesLot) -> np.ndarray | None:
    """The teacher's scores, one row per ply, best line first; None if the lot has none."""
    for name in ("value", "cand_value"):
        if name in lot.ply_columns:
            return lot.ply_columns[name].reshape(len(lot.moves), -1)
    return None


def _score_figures(lot: GamesLot, scores: np.ndarray, turn: np.ndarray) -> dict[str, Any]:
    best = scores[:, 0]
    known = best != NO_VALUE
    plies = lot.games["plies"]
    outcome = np.repeat(lot.games["outcome"], plies)[known]
    result = np.where(outcome == Outcome.DRAW, 1, np.where(outcome == 1 + turn[known], 0, 2))
    bands = 2 * SCORE_EDGE // SCORE_BAND + 2
    band = np.clip((best[known].astype(int) + SCORE_EDGE) // SCORE_BAND + 1, 0, bands - 1)
    table = np.bincount(band * 3 + result, minlength=bands * 3).reshape(bands, 3)

    # the board where the teacher takes over is what makes two games different
    at = np.flatnonzero(known)
    first = np.searchsorted(at, lot.offsets[:-1])
    inside = first < len(at)
    game = np.flatnonzero(inside)
    ply = at[first[inside]] - lot.offsets[:-1][inside].astype(int)
    own = ply < plies[game]
    boards, side, _ = lot.boards(game[own], ply[own])
    starts = np.unique(np.column_stack([boards, side]), axis=0)
    return {
        "labelled": int(known.sum()),
        "level": int((np.abs(best[known].astype(int)) <= SCORE_BAND).sum()),
        # per band of the score: positions the side to move went on to win, draw, lose
        "score_bands": table.tolist(),
        "openings": len(starts),
        "opened": int(own.sum()),
        "lines": np.bincount(
            (scores[known] != NO_VALUE).sum(1), minlength=scores.shape[1] + 1
        ).tolist(),
    }


@lru_cache(maxsize=32)
def figures(folder: Path) -> dict[str, Any]:
    """What the files of a games lot say about its coverage and its labels."""
    lot = GamesLot(folder)
    plies = lot.games["plies"].astype(int)
    game = np.repeat(np.arange(len(lot)), plies)
    ply = np.arange(len(lot.moves)) - np.repeat(lot.offsets[:-1].astype(int), plies)
    turn, pieces = np.empty(len(game), np.uint8), np.zeros(33, int)
    for at in range(0, len(game), _CHUNK):
        part = slice(at, at + _CHUNK)
        boards, turn[part], _ = lot.boards(game[part], ply[part])
        pieces += np.bincount(np.count_nonzero(boards, axis=1), minlength=33)
    endings = Counter(zip(lot.games["outcome"].tolist(), lot.games["reason"].tolist(), strict=True))
    scores = _scores(lot)
    return {
        "endings": [
            {"outcome": outcome, "text": play.describe(outcome, reason), "games": count}
            for (outcome, reason), count in endings.most_common()
        ],
        "lengths": np.bincount(plies // LENGTH_BAND).tolist(),
        "length_band": LENGTH_BAND,
        "length_quantiles": np.percentile(plies, [10, 50, 90]).tolist(),
        "pieces": pieces.tolist(),
        "score_band": SCORE_BAND,
        "score_edge": SCORE_EDGE,
    } | ({} if scores is None else _score_figures(lot, scores, turn))


def replay(lot: GamesLot, index: int) -> dict[str, Any]:
    """One game, with the board after every ply."""
    if not 0 <= index < len(lot):
        raise KeyError(f"game {index}")
    moves = lot.game_moves(index)
    boards, _, _ = lot.boards(np.full(len(moves) + 1, index), np.arange(len(moves) + 1))
    return {
        "moves": moves.tolist(),
        "played": [move_to_text(int(move)) for move in moves],
        "boards": boards.tolist(),
    }


def game(folder: Path, index: int) -> dict[str, Any]:
    """One game of a lot, with the teacher's lines in front of every move."""
    lot = GamesLot(folder)
    found = replay(lot, index)
    part = slice(int(lot.offsets[index]), int(lot.offsets[index + 1]))
    scores = _scores(lot)
    lines: list[list[dict[str, Any]]] = [[] for _ in found["moves"]]
    if scores is not None:
        # with a single line the teacher's move is the one played
        moves = lot.ply_columns.get("cand_move", lot.moves)[part].reshape(len(lines), -1)
        lines = [
            [
                {"move": None if move == NO_MOVE else move_to_text(int(move)), "score": int(score)}
                for move, score in zip(row, values, strict=True)
                if score != NO_VALUE
            ]
            for row, values in zip(moves, scores[part], strict=True)
        ]
    return found | {
        "ending": play.describe(*(int(lot.games[index][name]) for name in ("outcome", "reason"))),
        "opening_plies": next((ply for ply, row in enumerate(lines) if row), 0),
        "lines": lines,
    }
