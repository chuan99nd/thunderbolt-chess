"""board-transformer 1.2.0: attention biases, a learned table plus one made from the position.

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

CONTROL_FEED_FORWARD = 256  # of board-transformer/1.0.0; see BoardTransformer.__init__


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


class Generator(nn.Module):
    """One vector per head, made from the whole board: what mixes the bias templates."""

    def __init__(
        self, points: int, width: int, heads: int, compressed: int, mixed: int, head_vector: int
    ) -> None:
        super().__init__()
        self.head_count = heads
        self.compress = nn.Linear(width, compressed)
        self.mix = nn.Linear(points * compressed, mixed)
        self.mix_norm = nn.LayerNorm(mixed)
        self.heads = nn.Linear(mixed, heads * head_vector)
        self.heads_norm = nn.LayerNorm(heads * head_vector)

    def forward(self, x: Tensor) -> Tensor:
        board = self.mix_norm(F.gelu(self.mix(self.compress(x).flatten(1))))
        return self.heads_norm(F.gelu(self.heads(board))).unflatten(-1, (self.head_count, -1))


class Attention(nn.Module):
    """The control's attention with a bias on its logits, by head, query point and key point.

    The number of heads is not called ``heads`` as in the control: by that name
    ``thunderbolt.metal_attention`` would take this for a layer without a bias, and
    its check, made while the bias is still zero, would not notice.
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
        self.table = nn.Parameter(torch.zeros(heads, points, points))
        self.generator: Generator  # added by BoardTransformer, after the control's weights

    def forward(self, x: Tensor, templates: nn.Linear) -> Tensor:
        q, k, v = (
            layer(x).unflatten(-1, (self.head_count, -1)).transpose(1, 2)
            for layer in (self.query, self.key, self.value)
        )
        # The shared weights are used, not called as a module: the work is this layer's,
        # and the FLOP counter would otherwise find it in two blocks.
        generated = F.linear(self.generator(x), templates.weight, templates.bias)
        bias = self.table + generated.unflatten(-1, self.table.shape[1:])
        # a float mask is added to the logits, before the softmax
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.out(attended.transpose(1, 2).flatten(2))


def _feed_forward(width: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))


class Block(nn.Module):
    def __init__(self, points: int, width: int, heads: int, feed_forward: int) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = Attention(points, width, heads)
        self.feed_forward_norm = nn.LayerNorm(width)
        self.feed_forward = _feed_forward(width, feed_forward)

    def forward(self, x: Tensor, templates: nn.Linear) -> Tensor:
        x = x + self.attention(self.attention_norm(x), templates)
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
        layers: int,
        width: int,
        heads: int,
        feed_forward: int,
        compressed: int,
        mixed: int,
        head_vector: int,
    ) -> None:
        super().__init__()
        # First the control, whole and in its order, so that each weight shared with it
        # draws the random numbers it draws there: the seed gives the base's weights.
        self.embedding = Embedding(codes, points, width)
        self.layers = nn.ModuleList(
            Block(points, width, heads, CONTROL_FEED_FORWARD) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(width)
        self.policy = Policy(width)
        self.value = Value(width)
        # Then what the control does not have, from random numbers it never reaches.
        for layer in self.layers:
            if feed_forward != CONTROL_FEED_FORWARD:
                layer.feed_forward = _feed_forward(width, feed_forward)
            layer.attention.generator = Generator(
                points, width, heads, compressed, mixed, head_vector
            )
        self.templates = nn.Linear(head_vector, points * points)  # one, for all layers
        nn.init.zeros_(self.templates.weight)
        nn.init.zeros_(self.templates.bias)

    def forward(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        x = self.embedding(tokens)
        for layer in self.layers:
            x = layer(x, self.templates)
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
        compressed=h["generator_compressed"],
        mixed=h["generator_mixed"],
        head_vector=h["generator_head_vector"],
    )
