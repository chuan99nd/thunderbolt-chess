"""board-transformer 1.3.0 against its specification: the control, and a reply output.

The expected values are written out from section 3 of the plan of EXP-002,
not read from the version's metadata or its code.
"""

import math

import numpy as np
import pytest
import torch

from conftest import after
from test_train import batches, with_replies
from thunderbolt import compute, models, train
from thunderbolt.rules import Position


@pytest.fixture(scope="module")
def version() -> models.Version:
    return models.load("board-transformer/1.3.0")


@pytest.fixture(scope="module")
def base() -> models.Version:
    return models.load("board-transformer/1.0.0")


@pytest.fixture(scope="module")
def tokens(version) -> torch.Tensor:
    pairs = [models.arrays(p) for p in (Position(), after("h2e2"), after("b2e2", "b9c7"))]
    return version.encode(*(np.concatenate(part) for part in zip(*pairs, strict=True)))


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
        expected |= linear(f"layers.{i}.feed_forward.0", 256, 128)
        expected |= linear(f"layers.{i}.feed_forward.2", 128, 256)
    expected |= norm("norm") | linear("policy.origin", 128, 128) | linear("policy.target", 128, 128)
    expected |= linear("value.out", 3, 128)
    expected |= linear("reply.origin", 32, 128) | linear("reply.target", 32, 128)  # the change
    network = version.build(seed=0)
    assert {name: tuple(p.shape) for name, p in network.named_parameters()} == expected
    assert not list(network.buffers())


def test_it_costs_what_the_plan_counts(version) -> None:
    play = compute.version_card(version)
    assert play["parameters"] == 850_243
    assert play["flops_per_evaluation"] == 174_413_568
    assert play["blocks"]["reply"] == {"parameters": 8_256, "flops": 0}
    training = compute.version_card(version, auxiliary=True)
    assert training["parameters"] == 850_243
    assert training["flops_per_evaluation"] == 176_406_528
    assert training["blocks"]["reply"] == {"parameters": 8_256, "flops": 1_992_960}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_in_play_it_is_the_base_with_the_same_seed(version, base, tokens, seed) -> None:
    ours, control = version.build(seed), base.build(seed)
    weights = ours.state_dict()
    shared = control.state_dict()
    assert set(weights) - set(shared) == {
        "reply.origin.weight", "reply.origin.bias", "reply.target.weight", "reply.target.bias",
    }  # fmt: skip
    assert all(torch.equal(weights[name], shared[name]) for name in shared)
    with torch.no_grad():
        play, expected, training = ours(tokens), control(tokens), ours(tokens, auxiliary=True)
    assert len(play) == 2 and len(training) == 3
    for index in range(2):
        assert torch.equal(play[index], expected[index])
        assert torch.equal(training[index], expected[index])


def test_the_input_is_the_base_s(version, base) -> None:
    for position in (Position(), after("h2e2"), after("h2e2", "h9g7", "h0g2")):
        arrays = models.arrays(position)
        assert torch.equal(version.encode(*arrays), base.encode(*arrays))


def test_the_reply_matches_a_plain_calculation(version, tokens) -> None:
    network = version.build(seed=3).double()
    w, seen = dict(network.named_parameters()), {}
    network.norm.register_forward_hook(lambda *call: seen.update(x=call[2]))
    with torch.no_grad():
        reply = network(tokens, auxiliary=True)[2]
        assert reply.shape == (3, 90, 90)
        for i, x in enumerate(seen["x"]):
            origin = x @ w["reply.origin.weight"].T + w["reply.origin.bias"]
            target = x @ w["reply.target.weight"].T + w["reply.target.bias"]
            for start, stop in ((0, 0), (0, 89), (40, 7), (89, 1)):
                expected = sum(a * b for a, b in zip(origin[start], target[stop], strict=True))
                assert reply[i, start, stop].item() == pytest.approx(
                    expected.item() / math.sqrt(32), rel=1e-9
                )
            assert torch.allclose(reply[i], origin @ target.T / math.sqrt(32))


def test_the_reply_is_indexed_from_point_then_to_point(version, tokens) -> None:
    # moving the "from" bias shifts the logits by b . to(x), equal down a column
    network = version.build(seed=1).double()
    with torch.no_grad():
        before = network(tokens, auxiliary=True)
        network.reply.origin.bias += 1.0
        later = network(tokens, auxiliary=True)
    shift = (later[2] - before[2])[0]
    assert torch.allclose(shift, shift[:1].expand_as(shift))
    assert shift[0].std() > 1e-3
    assert torch.equal(later[0], before[0])  # the policy is another output


def test_play_does_not_run_the_reply_output(version, tokens) -> None:
    network, ran = version.build(seed=1), []
    for module in network.reply.modules():
        module.register_forward_hook(lambda *call: ran.append(call[0]))
    with torch.no_grad():
        network(tokens)
        assert not ran
        network(tokens, auxiliary=True)
    assert len(ran) == 3  # the output and its two linear layers


def test_a_position_s_reply_does_not_depend_on_its_company(version, tokens) -> None:
    network = version.build(seed=1).double().train()
    with torch.no_grad():
        together = network(tokens, auxiliary=True)
        for i, row in enumerate(tokens):
            for whole, alone in zip(together, network(row[None], auxiliary=True), strict=True):
                assert torch.allclose(whole[i], alone[0])


def test_every_weight_learns_from_the_three_outputs(version, tokens) -> None:
    network = version.build(seed=1)
    policy, value, reply = network(tokens, auxiliary=True)
    (policy.logsumexp((1, 2)).sum() + value[:, 0].sum() + reply.logsumexp((1, 2)).sum()).backward()
    assert not [n for n, p in network.named_parameters() if p.grad is None or not p.grad.any()]


@pytest.mark.slow
def test_it_can_fit_256_positions_and_their_replies(version) -> None:
    # INV-9, as for the control: policy loss under 0.05 nats on a fixed batch
    config = train.Config(
        steps=600, batch_size=256, learning_rate=1e-3, warmup=20, reply_weight=0.15
    )
    source = with_replies(batches(256, repeat=True))
    training = train.Training(version, source, config, train.Execution(), seed=0)
    for _ in range(config.steps):
        metrics = training.step()
    assert metrics["train/policy_loss"].item() < 0.05
    assert metrics["train/reply_loss"].item() < 1.0  # from ln(8100) = 9.0
