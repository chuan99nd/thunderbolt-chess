"""board-transformer 1.1.0, the control with attention bias tables, against its specification.

The expected values are written out here from the plan of EXP-002, section 3,
not read from the version's metadata or its code.
"""

import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from conftest import after
from thunderbolt import compute, metal_attention, models
from thunderbolt.data import augment
from thunderbolt.rules import Position

CONTROL = "board-transformer/1.0.0"
BIAS_TABLE = "board-transformer/1.1.0"
TABLES = [f"layers.{i}.attention.bias" for i in range(6)]


@pytest.fixture(scope="module")
def version() -> models.Version:
    return models.load(BIAS_TABLE)


def tokens_of(version: models.Version, *positions: Position) -> torch.Tensor:
    pairs = [models.arrays(position) for position in positions]
    return version.encode(*(np.concatenate(part) for part in zip(*pairs, strict=True)))


def some_positions() -> list[Position]:
    return [Position(), after("h2e2"), after("b2e2", "b9c7"), after("h2e2", "h9g7", "h0g2")]


def with_random_tables(version: models.Version, seed: int) -> torch.nn.Module:
    """A network in double precision whose tables are as large as the logits they join."""
    network = version.build(seed=seed).double()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name in TABLES:
            network.get_parameter(name).normal_(generator=generator)
    return network


def plain(w: dict[str, torch.Tensor], tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The specified network on one position, written out with loops over heads."""

    def linear(name: str, x: torch.Tensor) -> torch.Tensor:
        return x @ w[f"{name}.weight"].T + w[f"{name}.bias"]

    def norm(name: str, x: torch.Tensor) -> torch.Tensor:
        centred = x - x.mean(-1, keepdim=True)
        scale = (centred.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        return centred / scale * w[f"{name}.weight"] + w[f"{name}.bias"]

    x = w["embedding.piece.weight"][tokens] + w["embedding.point.weight"]
    for i in range(6):
        y = norm(f"layers.{i}.attention_norm", x)
        q, k, v = (linear(f"layers.{i}.attention.{n}", y) for n in ("query", "key", "value"))
        heads = []
        for head in range(4):
            at = slice(32 * head, 32 * head + 32)
            logits = q[:, at] @ k[:, at].T / math.sqrt(32)  # row = query point, column = key point
            logits = logits + w[f"layers.{i}.attention.bias"][head]
            heads.append(logits.softmax(-1) @ v[:, at])
        x = x + linear(f"layers.{i}.attention.out", torch.cat(heads, -1))
        y = linear(f"layers.{i}.feed_forward.0", norm(f"layers.{i}.feed_forward_norm", x))
        gelu = y * 0.5 * (1 + torch.erf(y / math.sqrt(2)))
        x = x + linear(f"layers.{i}.feed_forward.2", gelu)
    x = norm("norm", x)
    policy = linear("policy.origin", x) @ linear("policy.target", x).T / math.sqrt(128)
    return policy, linear("value.out", x.mean(0))


def test_every_weight_has_the_specified_shape(version) -> None:
    def linear(name: str, out: int, into: int) -> dict[str, tuple[int, ...]]:
        return {f"{name}.weight": (out, into), f"{name}.bias": (out,)}

    def norm(name: str) -> dict[str, tuple[int, ...]]:
        return {f"{name}.weight": (128,), f"{name}.bias": (128,)}

    expected = {"embedding.piece.weight": (15, 128), "embedding.point.weight": (90, 128)}
    for i in range(6):
        expected |= norm(f"layers.{i}.attention_norm") | norm(f"layers.{i}.feed_forward_norm")
        for name in ("query", "key", "value", "out"):
            expected |= linear(f"layers.{i}.attention.{name}", 128, 128)
        expected[f"layers.{i}.attention.bias"] = (4, 90, 90)  # the one change
        expected |= linear(f"layers.{i}.feed_forward.0", 256, 128)
        expected |= linear(f"layers.{i}.feed_forward.2", 128, 256)
    expected |= norm("norm") | linear("policy.origin", 128, 128) | linear("policy.target", 128, 128)
    expected |= linear("value.out", 3, 128)
    network = version.build(seed=0)
    assert {name: tuple(p.shape) for name, p in network.named_parameters()} == expected
    assert not list(network.buffers())


def test_it_costs_exactly_what_the_plan_says(version) -> None:
    card = compute.version_card(version)
    assert card["parameters"] == 1_036_387
    assert card["flops_per_evaluation"] == 174_413_568
    # the control's attention has 396,288 parameters and 95,662,080 FLOPs
    assert card["blocks"]["layers.attention"] == {
        "parameters": 396_288 + 194_400,
        "flops": 95_662_080,
    }


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_it_starts_as_the_control_of_the_same_seed(version, seed) -> None:
    control, network = models.load(CONTROL).build(seed), version.build(seed)
    shared, found = control.state_dict(), network.state_dict()
    assert set(found) - set(shared) == set(TABLES) and set(shared) < set(found)
    assert all(torch.equal(found[name], shared[name]) for name in shared)
    assert not any(found[name].any() for name in TABLES)
    tokens = tokens_of(version, *some_positions())
    assert torch.equal(tokens, tokens_of(models.load(CONTROL), *some_positions()))
    with torch.no_grad():
        for got, expected in zip(network.double()(tokens), control.double()(tokens), strict=True):
            assert torch.allclose(got, expected, rtol=0, atol=1e-12)


def test_the_network_matches_a_plain_calculation_of_its_design(version) -> None:
    network = with_random_tables(version, seed=3)
    tokens = tokens_of(version, after("h2e2"))
    w = dict(network.named_parameters())
    policy, value = plain(w, tokens[0])
    got_policy, got_value = network(tokens)
    assert torch.allclose(got_policy[0], policy) and torch.allclose(got_value[0], value)

    # the comparison can tell a wrong table: turned over, heads in another order, layers swapped
    turned = w | {name: w[name].transpose(1, 2) for name in TABLES}
    reordered = w | {name: w[name].flip(0) for name in TABLES}
    swapped = w | {name: w[other] for name, other in zip(TABLES, TABLES[::-1], strict=True)}
    for wrong in (turned, reordered, swapped):
        assert not torch.allclose(got_policy[0], plain(wrong, tokens[0])[0], atol=1e-3)


def test_every_table_gets_the_gradient_of_the_plain_calculation(version) -> None:
    network = with_random_tables(version, seed=2)
    tokens = tokens_of(version, after("h2e2"))
    tables = [network.get_parameter(name) for name in TABLES]

    def loss(policy: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        return policy.flatten().logsumexp(0) + value.flatten()[0]

    found = torch.autograd.grad(loss(*network(tokens)), tables)
    expected = torch.autograd.grad(
        loss(*plain(dict(network.named_parameters()), tokens[0])), tables
    )
    for got, right in zip(found, expected, strict=True):
        assert got.any() and torch.allclose(got, right, rtol=1e-6, atol=1e-12)


def test_every_weight_learns_from_the_first_step(version) -> None:
    network = version.build(seed=1)  # its tables still zero
    policy, value = network(tokens_of(version, Position(), after("h2e2")))
    assert policy.shape == (2, 90, 90) and value.shape == (2, 3)
    (policy.logsumexp((1, 2)).sum() + value.logsumexp(1).sum() + value[:, 0].sum()).backward()
    assert not [n for n, p in network.named_parameters() if p.grad is None or not p.grad.any()]


def test_each_layer_has_its_own_table(version) -> None:
    tokens = tokens_of(version, after("h2e2"))
    table = torch.randn(4, 90, 90, generator=torch.Generator().manual_seed(0)).double()
    answers = []
    for name in TABLES:
        network = version.build(seed=1).double()
        with torch.no_grad():
            network.get_parameter(name).copy_(table)
            assert [n for n in TABLES if network.get_parameter(n).any()] == [name]
            answers.append(network(tokens)[0])
    for i, one in enumerate(answers):
        assert all((one - other).abs().max() > 1e-3 for other in answers[:i])


def test_a_table_entry_moves_one_head_from_query_point_to_key_point(version) -> None:
    # a very large number at (head 2, query 10, key 70): point 10 hears only point 70 there
    layer = version.build(seed=1).double().layers[0].attention
    x = torch.randn(1, 90, 128, generator=torch.Generator().manual_seed(0)).double()
    heard = {}
    layer.out.register_forward_pre_hook(lambda _, inputs: heard.update(heads=inputs[0][0]))
    with torch.no_grad():
        layer(x)
        before = heard["heads"]
        layer.bias[2, 10, 70] = 1e6
        layer(x)
        values = layer.value(x)[0]
    changed = (heard["heads"] - before).abs() > 1e-12
    assert changed[10, 64:96].all() and changed.sum() == 32
    assert torch.allclose(heard["heads"][10, 64:96], values[70, 64:96])


def test_a_position_is_answered_the_same_in_any_company(version) -> None:
    network = with_random_tables(version, seed=1).train()
    tokens = tokens_of(version, *some_positions())
    with torch.no_grad():
        together, again = network(tokens), network(tokens)
        alone = [network(row[None]) for row in tokens]
    for i, (policy, value) in enumerate(alone):
        assert torch.allclose(together[0][i], policy[0])
        assert torch.allclose(together[1][i], value[0])
    assert torch.equal(together[0], again[0])


def test_a_position_and_its_colour_swapped_image_are_the_same_input(version) -> None:
    for position in some_positions():
        board, turn = models.arrays(position)
        image, other = augment.boards(augment.COLOR_SWAP, board, turn)
        assert other[0] != turn[0]
        assert torch.equal(version.encode(board, turn), version.encode(image, other))


def test_the_kernels_without_a_bias_cannot_take_its_place(version) -> None:
    # EXP-002: this version trains with PyTorch's attention. At step 0 the tables are
    # zero and the kernels would agree with it, so it must be refused by its parts.
    with pytest.raises(ValueError, match="no attention layer"):
        metal_attention.check(version.build(seed=1))
    # and if nobody asks for the check, the tables still count
    network = with_random_tables(version, seed=1)
    tokens = tokens_of(version, after("h2e2"))
    with torch.no_grad():
        expected = network(tokens)[0]
        with metal_attention.fast_layers(network):
            assert torch.allclose(network(tokens)[0], expected)


@pytest.mark.slow
def test_it_can_fit_256_positions(version) -> None:
    # INV-9: policy loss under 0.05 nats on a fixed batch. The loop is written out here:
    # EXP-001's loss and optimizer on the CPU, with a schedule short enough for it.
    rng = np.random.default_rng(0)
    positions, legal, played = [], torch.zeros(256, 8100, dtype=torch.bool), []
    while len(positions) < 256:
        position = Position()
        for _ in range(int(rng.integers(0, 60))):
            moves = position.legal_moves()
            if not moves or position.outcome()[0]:
                break
            position.push(moves[rng.integers(len(moves))])
        if moves := position.legal_moves():
            turn = np.full(len(moves), position.turn)
            seen = models.mover_moves(np.array(moves, np.uint16), turn).astype(np.int64)
            legal[len(positions), torch.from_numpy(seen)] = True
            played.append(int(seen[rng.integers(len(seen))]))
            positions.append(position)
    tokens, target = tokens_of(version, *positions), torch.tensor(played)
    result = torch.from_numpy(rng.integers(0, 3, 256))

    steps, warmup, peak = 120, 20, 1e-3
    network = version.build(seed=0).train()
    matrices = [m.weight for m in network.modules() if isinstance(m, torch.nn.Linear)]
    rest = [p for p in network.parameters() if not any(p is m for m in matrices)]
    optimizer = torch.optim.AdamW(
        [{"params": matrices, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}]
    )
    for step in range(steps):
        done = (step - warmup) / (steps - warmup)
        rate = (step + 1) / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * done))
        for group in optimizer.param_groups:
            group["lr"] = peak * rate
        policy, value = network(tokens)
        policy_loss = F.cross_entropy(policy.flatten(1).masked_fill(~legal, -torch.inf), target)
        (policy_loss + F.cross_entropy(value, result)).backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
    assert policy_loss.item() < 0.05
    assert all(network.get_parameter(name).any() for name in TABLES)
