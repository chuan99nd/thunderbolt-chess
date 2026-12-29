"""board-transformer 1.0.0 against its specification, one decision at a time.

The expected values are written out here from D-030 to D-036 and the
version's README, not read from its metadata or its code.
"""

import math

import numpy as np
import pytest
import torch

from conftest import after
from thunderbolt import models
from thunderbolt.data import augment
from thunderbolt.rules import Position

CONTROL = "board-transformer/1.0.0"


@pytest.fixture(scope="module")
def version() -> models.Version:
    return models.load(CONTROL)


def test_every_weight_has_the_specified_shape(version) -> None:
    # D-032: 6 layers of width 128. D-034: feed-forward 256. D-036: 15 codes, the
    # two policy layers of width 128, three value logits. Nothing else is learned.
    def linear(name: str, out: int, into: int) -> dict[str, tuple[int, ...]]:
        return {f"{name}.weight": (out, into), f"{name}.bias": (out,)}

    def norm(name: str) -> dict[str, tuple[int, ...]]:
        return {f"{name}.weight": (128,), f"{name}.bias": (128,)}

    expected = {"embedding.piece.weight": (15, 128), "embedding.point.weight": (90, 128)}
    for i in range(6):
        expected |= norm(f"layers.{i}.attention_norm") | norm(f"layers.{i}.feed_forward_norm")
        for name in ("query", "key", "value", "out"):
            expected |= linear(f"layers.{i}.attention.{name}", 128, 128)
        expected |= linear(f"layers.{i}.feed_forward.0", 256, 128)
        expected |= linear(f"layers.{i}.feed_forward.2", 128, 256)
    expected |= norm("norm") | linear("policy.origin", 128, 128) | linear("policy.target", 128, 128)
    expected |= linear("value.out", 3, 128)
    network = version.build(seed=0)
    assert {name: tuple(p.shape) for name, p in network.named_parameters()} == expected
    assert not list(network.buffers())


def test_the_input_is_the_pieces_alone(version) -> None:
    # D-036: two orders of the same moves differ in history, not in input
    one = after("a3a4", "h9g7", "i3i4", "b9c7")
    two = after("i3i4", "h9g7", "a3a4", "b9c7")
    tokens = version.encode(*models.arrays(one))
    assert tokens.shape == (1, 90)
    assert torch.equal(tokens, version.encode(*models.arrays(two)))


def test_every_point_hears_every_other(version) -> None:
    # an encoder: attention has no causal mask, so each token depends on all 90
    network = version.build(seed=1).double()
    tokens = version.encode(*models.arrays(Position()))
    heard = {}
    network.norm.register_forward_hook(lambda *call: heard.update(out=call[2]))
    with torch.no_grad():
        network(tokens)
        before = heard["out"][0]
        for point in (0, 45, 89):
            changed = tokens.clone()
            changed[0, point] = (changed[0, point] + 1) % 15
            network(changed)
            assert (heard["out"][0] - before).abs().amax(-1).gt(1e-9).all()


def test_the_place_of_a_piece_matters(version) -> None:
    # D-034: the learned position embedding is the only thing that tells points
    # apart; without it, moving pieces about could not change the pooled value
    network = version.build(seed=1).double()
    tokens = version.encode(*models.arrays(Position()))
    shuffled = tokens[:, torch.randperm(90, generator=torch.Generator().manual_seed(0))]
    with torch.no_grad():
        assert not torch.allclose(network(tokens)[1], network(shuffled)[1])
        network.embedding.point.weight.zero_()
        assert torch.allclose(network(tokens)[1], network(shuffled)[1])


def test_the_network_has_no_dropout_or_batch_effects(version) -> None:
    # EXP-001: no dropout. A position's answer must not depend on its company.
    network = version.build(seed=1).double().train()
    pairs = [models.arrays(p) for p in (Position(), after("h2e2"), after("b2e2", "b9c7"))]
    tokens = version.encode(*(np.concatenate(part) for part in zip(*pairs, strict=True)))
    with torch.no_grad():
        together = network(tokens)
        again = network(tokens)
        alone = [network(row[None]) for row in tokens]
    for i, (policy, value) in enumerate(alone):
        assert torch.allclose(together[0][i], policy[0])
        assert torch.allclose(together[1][i], value[0])
    assert torch.equal(together[0], again[0])


def test_the_input_holds_fifteen_codes_without_a_gap(version) -> None:
    # the 14 pieces and the empty point, all on the board at the start
    tokens = version.encode(*models.arrays(Position()))
    assert sorted(set(tokens[0].tolist())) == list(range(15))
    assert version.metadata["hyperparameters"]["piece_codes"] == 15


def test_a_position_and_its_colour_swapped_image_are_the_same_input(version) -> None:
    # D-030: a fault here would hide in every run alike
    for position in (Position(), after("h2e2"), after("h2e2", "h9g7", "h0g2")):
        board, turn = models.arrays(position)
        image, other = augment.boards(augment.COLOR_SWAP, board, turn)
        assert other[0] != turn[0]
        assert torch.equal(version.encode(board, turn), version.encode(image, other))


def test_outputs_have_the_agreed_shapes_and_every_weight_learns(version) -> None:
    network = version.build(seed=1)
    pairs = [models.arrays(p) for p in (Position(), after("h2e2"))]
    tokens = version.encode(*(np.concatenate(part) for part in zip(*pairs, strict=True)))
    policy, value = network(tokens)
    assert policy.shape == (2, 90, 90) and value.shape == (2, 3)
    (policy.logsumexp((1, 2)).sum() + value.logsumexp(1).sum() + value[:, 0].sum()).backward()
    assert not [n for n, p in network.named_parameters() if p.grad is None or not p.grad.any()]


def test_the_policy_is_indexed_from_point_then_to_point(version) -> None:
    # row = from: moving the "from" bias shifts the logits by b . to(x), equal down a column
    network = version.build(seed=1)
    tokens = version.encode(*models.arrays(Position()))
    with torch.no_grad():
        before = network(tokens)[0]
        network.policy.origin.bias += 1.0
        shift = (network(tokens)[0] - before)[0]
    assert torch.allclose(shift, shift[:1].expand_as(shift), atol=1e-4)
    assert shift[0].std() > 1e-3


def test_the_network_matches_a_plain_calculation_of_its_design(version) -> None:
    # D-034 and D-036 written out with loops over heads, against the module
    network = version.build(seed=3).double()
    tokens = version.encode(*models.arrays(after("h2e2")))
    w = dict(network.named_parameters())

    def linear(name: str, x: torch.Tensor) -> torch.Tensor:
        return x @ w[f"{name}.weight"].T + w[f"{name}.bias"]

    def norm(name: str, x: torch.Tensor) -> torch.Tensor:
        centred = x - x.mean(-1, keepdim=True)
        scale = (centred.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        return centred / scale * w[f"{name}.weight"] + w[f"{name}.bias"]

    x = w["embedding.piece.weight"][tokens[0]] + w["embedding.point.weight"]
    for i in range(6):
        y = norm(f"layers.{i}.attention_norm", x)
        q, k, v = (linear(f"layers.{i}.attention.{n}", y) for n in ("query", "key", "value"))
        heads = []
        for part in range(4):
            at = slice(32 * part, 32 * part + 32)
            weights = (q[:, at] @ k[:, at].T / math.sqrt(32)).softmax(-1)
            heads.append(weights @ v[:, at])
        x = x + linear(f"layers.{i}.attention.out", torch.cat(heads, -1))
        y = linear(f"layers.{i}.feed_forward.0", norm(f"layers.{i}.feed_forward_norm", x))
        gelu = y * 0.5 * (1 + torch.erf(y / math.sqrt(2)))
        x = x + linear(f"layers.{i}.feed_forward.2", gelu)
    x = norm("norm", x)
    policy = linear("policy.origin", x) @ linear("policy.target", x).T / math.sqrt(128)
    value = linear("value.out", x.mean(0))

    got_policy, got_value = network(tokens)
    assert torch.allclose(got_policy[0], policy) and torch.allclose(got_value[0], value)
