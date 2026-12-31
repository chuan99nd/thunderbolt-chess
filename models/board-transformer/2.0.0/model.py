"""board-transformer 2.0.0: the control, told by the rules where each piece can move.

The design and its reasons are in README.md; the contract is
``thunderbolt.models``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from thunderbolt.models import mover_moves, mover_view
from thunderbolt.rules import legal_moves

NO_MOVE = 65535


def encode(boards: np.ndarray, turn: np.ndarray) -> Tensor:
    """Per board point a piece code and 14 planes of 0 and 1, in the mover's view (D-030).

    Channel 0 is the code of 1.0.0: 0 empty, 1 to 7 the mover's pieces, 8 to
    14 the opponent's. Channel ``c`` from 1 to 14 is 1 where a piece of code
    ``c`` can go by a legal move; for the opponent, a move it would have if it
    were its turn on the same board.
    """
    view = mover_view(boards, turn)
    codes = view - (view > 8)  # the rules engine never uses 8; the gap is closed
    own = legal_moves(boards, turn)
    # with the turn changed, a mover in check is a waiting side in check
    reply = legal_moves(boards, turn ^ 1, allow_waiting_check=True)
    moves = np.concatenate([own, reply], axis=1)
    row, column = np.nonzero(moves != NO_MOVE)
    origin, target = np.divmod(mover_moves(moves[row, column], turn[row]), 90)
    tokens = np.zeros((*codes.shape, 15), np.uint8)
    tokens[..., 0] = codes
    tokens[row, target, codes[row, origin]] = 1
    return torch.from_numpy(tokens)


class Embedding(nn.Module):
    def __init__(self, codes: int, points: int, planes: int, width: int) -> None:
        super().__init__()
        self.piece = nn.Embedding(codes, width)
        self.point = nn.Embedding(points, width)
        # its default initialization draws random numbers: they are given back,
        # so that every other weight is the base's at the same seed
        with torch.random.fork_rng(devices=[]):
            self.planes = nn.Linear(planes, width, bias=False)
        nn.init.zeros_(self.planes.weight)

    def forward(self, tokens: Tensor) -> Tensor:
        planes = tokens[..., 1:].to(self.planes.weight.dtype)
        return self.piece(tokens[..., 0].long()) + self.point.weight + self.planes(planes)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"width {width} does not divide into {heads} heads")
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.out = nn.Linear(width, width)

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = (
            layer(x).unflatten(-1, (self.heads, -1)).transpose(1, 2)
            for layer in (self.query, self.key, self.value)
        )
        return self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, width: int, heads: int, feed_forward: int) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = Attention(width, heads)
        self.feed_forward_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, feed_forward), nn.GELU(), nn.Linear(feed_forward, width)
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.feed_forward(self.feed_forward_norm(x))


class Policy(nn.Module):
    """A logit for every (from, to) pair of points: a scaled dot product (D-036)."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.origin = nn.Linear(width, width)
        self.target = nn.Linear(width, width)

    def forward(self, x: Tensor) -> Tensor:
        return self.origin(x) @ self.target(x).transpose(1, 2) / math.sqrt(x.shape[-1])


class Value(nn.Module):
    """Win, draw and loss logits from the mean of the tokens."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.out = nn.Linear(width, 3)

    def forward(self, x: Tensor) -> Tensor:
        return self.out(x.mean(dim=1))


class BoardTransformer(nn.Module):
    def __init__(
        self,
        codes: int,
        points: int,
        planes: int,
        layers: int,
        width: int,
        heads: int,
        feed_forward: int,
    ) -> None:
        super().__init__()
        self.embedding = Embedding(codes, points, planes, width)
        self.layers = nn.ModuleList(Block(width, heads, feed_forward) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.policy = Policy(width)
        self.value = Value(width)

    def forward(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        x = self.embedding(tokens)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.policy(x), self.value(x)


def build(hyperparameters: Mapping[str, Any]) -> BoardTransformer:
    h = hyperparameters
    return BoardTransformer(
        codes=h["piece_codes"],
        points=h["board_points"],
        planes=h["input_planes"],
        layers=h["layers"],
        width=h["width"],
        heads=h["heads"],
        feed_forward=h["feed_forward"],
    )
