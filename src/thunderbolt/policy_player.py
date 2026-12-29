"""A network as a player: the legal move its policy rates highest, without search.

This is the arena adapter of every model version whose outputs follow
``thunderbolt.models``; it imports PyTorch, so the arena loads it only
when a model plays.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from thunderbolt import compute, model_store, models
from thunderbolt.arena import Spent
from thunderbolt.rules import Position


class PolicyPlayer:
    """One evaluation per move, on the CPU.

    At ``temperature`` 0 it plays the best-rated legal move. Above 0 it
    draws from the policy over the legal moves, flattened as the
    temperature grows, which makes it weaker and less predictable.
    """

    def __init__(
        self,
        version: models.Version,
        network: torch.nn.Module,
        *,
        temperature: float = 0.0,
        seed: int = 0,
    ) -> None:
        if temperature < 0:
            raise ValueError(f"temperature must not be negative: {temperature}")
        self.identity = f"{version.ref}:policy:temperature={temperature}:seed={seed}"
        self._version, self._network = version, network.eval()
        self._temperature, self._rng = temperature, np.random.default_rng(seed)
        self._spent = Spent(1, compute.version_card(version)["flops_per_evaluation"])

    def new_game(self) -> None:
        pass

    def move(self, position: Position, history: Sequence[int]) -> tuple[int, Spent]:
        boards, turn = models.arrays(position)
        with torch.inference_mode():
            policy, _ = self._network(self._version.encode(boards, turn))
        legal = np.array(position.legal_moves(), np.uint16)
        # the table is in the mover's view, the moves are not
        seen = models.mover_moves(legal, np.full(len(legal), position.turn))
        logits = policy[0].flatten().double().numpy()[seen]
        if not np.isfinite(logits).all():
            raise ValueError(f"{self.identity} gives logits that are not numbers")
        if self._temperature:
            odds = np.exp((logits - logits.max()) / self._temperature)
            choice = self._rng.choice(len(legal), p=odds / odds.sum())
        else:
            choice = logits.argmax()
        return int(legal[choice]), self._spent

    def close(self) -> None:
        pass


def from_store(model: model_store.Model, settings: Mapping[str, Any]) -> PolicyPlayer:
    """The player for registered weights: one ``.pt`` file holding the network's state dict."""
    (path,) = model.directory.glob("*.pt")
    version = models.load(model.manifest["model"])
    network = version.build(0)
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return PolicyPlayer(version, network, **settings)
