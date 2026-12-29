"""The one interface every model version is written against, and its loader (D-037).

A version is ``models/<name>/<version>/model.py``. It must define:

- ``build(hyperparameters) -> torch.nn.Module``: the network, from the
  version's ``hyperparameters``. Its ``forward`` takes what ``encode``
  returns and gives back ``(policy, value)`` as described below;
- ``encode(boards, turn) -> torch.Tensor``: a batch of positions as the
  network's input. ``boards`` is ``n`` by 90 piece codes and ``turn`` the
  side to move, as :meth:`thunderbolt.data.lots.GamesLot.boards` gives them.

``policy`` is ``n`` by 90 by 90: a raw logit for every move, from-point by
to-point, legal or not. ``value`` is ``n`` by 3: raw logits of a win, a draw
and a loss for the side to move, in the order of :class:`Result`. Both are in
the mover's view (D-030); the functions below go into that view, and
:func:`mover_moves` also leads back out of it.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np
import torch

from thunderbolt import model_store
from thunderbolt.data import augment
from thunderbolt.rules import Outcome, Position

# Raised when a change here would break versions written against the old one.
INTERFACE = 1


class Result(IntEnum):
    """The value classes, for the side to move."""

    WIN = 0
    DRAW = 1
    LOSS = 2


def arrays(position: Position) -> tuple[np.ndarray, np.ndarray]:
    """One position as a batch: its board, 1 by 90, and its side to move."""
    squares = [[position.piece_at(square) for square in range(90)]]
    return np.array(squares, np.uint8), np.array([position.turn], np.uint8)


def mover_view(boards: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """Boards as the side to move sees them: its own pieces carry codes 1 to 7, at the bottom."""
    swapped, _ = augment.boards(augment.COLOR_SWAP, boards, turn)
    return np.where(turn[:, None] == 1, swapped, boards)


def mover_moves(moves: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """Moves taken into the mover's view, or back out of it: the map is its own inverse."""
    return np.where(turn == 1, augment.moves(augment.COLOR_SWAP, moves), moves)


def mover_result(outcome: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """Game results as :class:`Result` for the side to move; the game must have one."""
    if np.any(outcome == Outcome.ONGOING):
        raise ValueError("an unfinished game has no result")
    won = np.where(turn == 0, outcome == Outcome.RED_WINS, outcome == Outcome.BLACK_WINS)
    return np.where(outcome == Outcome.DRAW, Result.DRAW, np.where(won, Result.WIN, Result.LOSS))


@dataclass(frozen=True)
class Version:
    """A model version whose code has been imported."""

    ref: str
    metadata: dict[str, Any]
    encode: Callable[[np.ndarray, np.ndarray], torch.Tensor]
    _build: Callable[[Mapping[str, Any]], torch.nn.Module]

    def build(self, seed: int, **changes: Any) -> torch.nn.Module:
        """A new network with initial weights fixed by ``seed``.

        ``changes`` replace hyperparameters, to ask what another shape
        would cost. A network that is trained is built without them:
        another shape is another version.
        """
        hyperparameters = self.metadata["hyperparameters"]
        if unknown := set(changes) - set(hyperparameters):
            raise ValueError(f"{self.ref} has no hyperparameters {sorted(unknown)}")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return self._build({**hyperparameters, **changes})


def load(ref: str, repo: Path = model_store.REPO) -> Version:
    """Imports the version ``<name>/<MAJOR.MINOR.PATCH>`` from its folder."""
    metadata = model_store.version(ref, repo)
    if metadata["code_hash"] is None:
        raise ValueError(f"{ref} is specified but has no code yet")
    if metadata["interface"] != INTERFACE:
        raise ValueError(f"{ref} needs interface {metadata['interface']}, this is {INTERFACE}")
    spec = importlib.util.spec_from_file_location(
        "model_" + "".join(c if c.isalnum() else "_" for c in ref),
        repo / "models" / ref / "model.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return Version(ref, metadata, module.encode, module.build)
