"""board-transformer 1.1.0: the control with a learned attention bias per pair of points.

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

from thunderbolt.models import mover_view


def encode(boards: np.ndarray, turn: np.ndarray) -> Tensor:
    """One piece code per board point, in the mover's view (D-030, D-036).

    0 is empty, 1 to 7 the mover's pieces, 8 to 14 the opponent's. The rules
    engine numbers the second side 9 to 15 and never uses 8; that gap is closed.
    """
    view = mover_view(boards, turn).astype(np.int64)
    return torch.from_numpy(view - (view > 8))


class Embedding(nn.Module):
    def __init__(self, codes: int, points: int, width: int) -> None:
        super().__init__()
        self.piece = nn.Embedding(codes, width)
        self.point = nn.Embedding(points, width)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.piece(tokens) + self.point.weight


class Attention(nn.Module):
    """Self-attention whose logits get a learned table: head, query point, key point.

    The number of heads is not called ``heads``: by that name
    ``thunderbolt.metal_attention`` would take this layer for one without a
    bias, and its check cannot see a bias that is still zero.
    """

    def __init__(self, points: int, width: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"width {width} does not divide into {heads} heads")
        self.head_count = heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.bias = nn.Parameter(torch.zeros(heads, points, points))

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = (
            layer(x).unflatten(-1, (self.head_count, -1)).transpose(1, 2)
            for layer in (self.query, self.key, self.value)
        )
        # a mask of floats is added to the logits, q.k / sqrt(head width), before the softmax
        heard = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias)
        return self.out(heard.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, points: int, width: int, heads: int, feed_forward: int) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = Attention(points, width, heads)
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
        self, codes: int, points: int, layers: int, width: int, heads: int, feed_forward: int
    ) -> None:
        super().__init__()
        self.embedding = Embedding(codes, points, width)
        self.layers = nn.ModuleList(
            Block(points, width, heads, feed_forward) for _ in range(layers)
        )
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
        layers=h["layers"],
        width=h["width"],
        heads=h["heads"],
        feed_forward=h["feed_forward"],
    )
