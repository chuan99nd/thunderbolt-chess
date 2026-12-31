"""board-transformer 1.2.0 against its specification, one decision at a time.

The expected values are written out here from section 3 of
experiments/EXP-002-input-and-attention-arms/plan.md, not read from the
version's metadata or its code.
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

VERSION = "board-transformer/1.2.0"
CONTROL = "board-transformer/1.0.0"


@pytest.fixture(scope="module")
def version() -> models.Version:
    return models.load(VERSION)


def encoded(version: models.Version, *positions: Position) -> torch.Tensor:
    pairs = [models.arrays(position) for position in positions]
    return version.encode(*(np.concatenate(part) for part in zip(*pairs, strict=True)))


def with_biases(version: models.Version, seed: int) -> torch.nn.Module:
    """The network in double precision, its tables and templates no longer zero."""
    network = version.build(seed).double()
    random = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in network.layers:
            layer.attention.table.normal_(0, 1, generator=random)
        network.templates.weight.normal_(0, 0.2, generator=random)
        network.templates.bias.normal_(0, 0.5, generator=random)
    return network


def plain(
    network: torch.nn.Module, tokens: torch.Tensor, wrong: str = ""
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """The specification written out for one position, with loops over layers and heads.

    Returns the policy, the value and each layer's generated bias. ``wrong``
    names one step to do wrongly, to show that a comparison would notice.
    """
    w = network.state_dict()

    def linear(name: str, x: torch.Tensor) -> torch.Tensor:
        return x @ w[f"{name}.weight"].T + w[f"{name}.bias"]

    def norm(name: str, x: torch.Tensor) -> torch.Tensor:
        centred = x - x.mean(-1, keepdim=True)
        scale = (centred.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        return centred / scale * w[f"{name}.weight"] + w[f"{name}.bias"]

    def gelu(x: torch.Tensor) -> torch.Tensor:
        return x * 0.5 * (1 + torch.erf(x / math.sqrt(2)))

    biases = []
    x = w["embedding.piece.weight"][tokens] + w["embedding.point.weight"]
    for i in range(6):
        at = f"layers.{i}.attention"
        y = norm(f"layers.{i}.attention_norm", x)

        # the generator: 8 numbers per token, token after token, 720 in all
        small = [linear(f"{at}.generator.compress", y[point]) for point in range(90)]
        board = torch.stack(small, 1).flatten() if wrong == "flatten" else torch.cat(small)
        assert board.shape == (720,)
        mixed = norm(f"{at}.generator.mix_norm", gelu(linear(f"{at}.generator.mix", board)))
        vectors = norm(f"{at}.generator.heads_norm", gelu(linear(f"{at}.generator.heads", mixed)))
        assert mixed.shape == (32,) and vectors.shape == (128,)
        generated = torch.zeros(4, 90, 90, dtype=x.dtype)
        for head in range(4):
            vector = vectors[head::4] if wrong == "vector" else vectors[32 * head : 32 * head + 32]
            flat = linear("templates", vector)
            for query in range(90):
                generated[head, query] = flat[90 * query : 90 * query + 90]
        biases.append(generated)

        bias = w[f"{at}.table"] + generated
        if wrong == "transposed":
            bias = w[f"{at}.table"] + generated.transpose(1, 2)
        if wrong == "table transposed":
            bias = w[f"{at}.table"].transpose(1, 2) + generated
        if wrong == "heads":
            bias = w[f"{at}.table"] + generated.flip(0)
        q, k, v = (linear(f"{at}.{name}", y) for name in ("query", "key", "value"))
        heads = []
        for head in range(4):
            part = slice(32 * head, 32 * head + 32)
            logits = q[:, part] @ k[:, part].T / math.sqrt(32)
            if wrong == "after the softmax":
                weights = logits.softmax(-1) + bias[head]
            else:
                weights = (logits + bias[head]).softmax(-1)
            heads.append(weights @ v[:, part])
        x = x + linear(f"{at}.out", torch.cat(heads, -1))
        y = linear(f"layers.{i}.feed_forward.0", norm(f"layers.{i}.feed_forward_norm", x))
        assert y.shape == (90, 206)
        x = x + linear(f"layers.{i}.feed_forward.2", gelu(y))
    x = norm("norm", x)
    policy = linear("policy.origin", x) @ linear("policy.target", x).T / math.sqrt(128)
    return policy, linear("value.out", x.mean(0)), biases


def generated_biases(network: torch.nn.Module, tokens: torch.Tensor) -> list[torch.Tensor]:
    """What each layer adds to its logits beyond its table, seen from outside the layer."""
    seen = []
    original = F.scaled_dot_product_attention

    def spy(q, k, v, attn_mask):
        seen.append(attn_mask)
        return original(q, k, v, attn_mask=attn_mask)

    with pytest.MonkeyPatch.context() as patch, torch.no_grad():
        patch.setattr(F, "scaled_dot_product_attention", spy)
        network(tokens)
    assert len(seen) == 6
    return [bias - layer.attention.table for bias, layer in zip(seen, network.layers, strict=True)]


def test_every_weight_has_the_specified_shape(version) -> None:
    def linear(name: str, out: int, into: int) -> dict[str, tuple[int, ...]]:
        return {f"{name}.weight": (out, into), f"{name}.bias": (out,)}

    def norm(name: str, width: int = 128) -> dict[str, tuple[int, ...]]:
        return {f"{name}.weight": (width,), f"{name}.bias": (width,)}

    expected = {"embedding.piece.weight": (15, 128), "embedding.point.weight": (90, 128)}
    for i in range(6):
        expected |= norm(f"layers.{i}.attention_norm") | norm(f"layers.{i}.feed_forward_norm")
        for name in ("query", "key", "value", "out"):
            expected |= linear(f"layers.{i}.attention.{name}", 128, 128)
        expected |= {f"layers.{i}.attention.table": (4, 90, 90)}
        generator = f"layers.{i}.attention.generator"
        expected |= linear(f"{generator}.compress", 8, 128)
        expected |= linear(f"{generator}.mix", 32, 720) | norm(f"{generator}.mix_norm", 32)
        expected |= linear(f"{generator}.heads", 128, 32) | norm(f"{generator}.heads_norm", 128)
        expected |= linear(f"layers.{i}.feed_forward.0", 206, 128)
        expected |= linear(f"layers.{i}.feed_forward.2", 128, 206)
    expected |= norm("norm") | linear("policy.origin", 128, 128) | linear("policy.target", 128, 128)
    expected |= linear("value.out", 3, 128) | linear("templates", 8100, 32)
    network = version.build(seed=0)
    assert {name: tuple(p.shape) for name, p in network.named_parameters()} == expected
    assert {name: tuple(p.shape) for name, p in network.state_dict().items()} == expected


def test_it_costs_exactly_what_the_plan_counted(version) -> None:
    card = compute.version_card(version)
    assert card["parameters"] == 1_398_475
    assert card["flops_per_evaluation"] == 174_462_720
    blocks = {name: (b["parameters"], b["flops"]) for name, b in card["blocks"].items()}
    # control's attention; tables; generators. Then the FLOPs of the plan's four steps.
    assert blocks["layers.attention"] == (
        396_288 + 194_400 + 171_888,
        95_662_080 + 6 * (184_320 + 46_080 + 8_192 + 2_073_600),
    )
    assert blocks["layers.feed_forward"] == (6 * 53_070, 70_778_880 - 6 * 2_304_000)
    assert blocks["templates"] == (267_300, 0)  # held once; its work is in the layers


def test_the_biases_start_at_zero(version) -> None:
    network = version.build(seed=1)
    assert not network.templates.weight.any() and not network.templates.bias.any()
    assert not any(layer.attention.table.any() for layer in network.layers)


def test_at_the_start_it_is_a_plain_encoder_with_feed_forward_206(version) -> None:
    # the control's own code at that width is the plain encoder; it gets this version's weights
    network = version.build(seed=2).double()
    encoder = models.load(CONTROL).build(seed=0, feed_forward=206).double()
    weights = network.state_dict()
    encoder.load_state_dict({name: weights[name] for name in encoder.state_dict()})
    tokens = encoded(version, Position(), after("h2e2"), after("b2e2", "b9c7"))
    with torch.no_grad():
        for found, expected in zip(network(tokens), encoder(tokens), strict=True):
            assert torch.allclose(found, expected, rtol=1e-10, atol=1e-10)


def test_at_the_start_with_the_controls_width_it_is_the_control(version) -> None:
    # plan, section 5: step 0 equals the base's, "with its base's feed-forward width"
    network = version.build(seed=1, feed_forward=256).double()
    control = models.load(CONTROL).build(seed=1).double()
    tokens = encoded(version, Position(), after("h2e2"))
    with torch.no_grad():
        for found, expected in zip(network(tokens), control(tokens), strict=True):
            assert torch.allclose(found, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_seed_gives_the_controls_weights(version, seed) -> None:
    found = version.build(seed).state_dict()
    control = models.load(CONTROL).build(seed).state_dict()
    differ = {name for name, value in control.items() if not torch.equal(found[name], value)}
    # another shape: the two matrices, and the bias of the 206 units. The bias of the
    # 128 outputs keeps its shape, but its range follows the number of units (1/sqrt(206)).
    assert differ == {
        f"layers.{i}.feed_forward.{part}"
        for i in range(6)
        for part in ("0.weight", "0.bias", "2.weight", "2.bias")
    }


@pytest.mark.parametrize("seed", [1, 2])
def test_the_new_weights_are_drawn_as_pytorch_draws_them(version, seed) -> None:
    # a linear layer starts uniform within 1/sqrt(inputs), weight and bias, each layer its own
    network = version.build(seed)
    first = []
    for layer in network.layers:
        generator = layer.attention.generator
        sizes = {generator.compress: 128, generator.mix: 720, generator.heads: 32}
        sizes |= {layer.feed_forward[0]: 128, layer.feed_forward[2]: 206}
        for part, inputs in sizes.items():
            bound = 1 / math.sqrt(inputs)
            assert 0.95 * bound < part.weight.abs().max() <= bound
            assert part.bias.any() and part.bias.abs().max() <= bound
            first.append(part.weight.flatten()[0].item() / bound)
    assert len(set(first)) == 30


def test_the_network_matches_a_plain_calculation_of_its_design(version) -> None:
    network = with_biases(version, seed=3)
    tokens = encoded(version, after("h2e2"))
    policy, value, biases = plain(network, tokens[0])
    with torch.no_grad():
        got_policy, got_value = network(tokens)
    assert torch.allclose(got_policy[0], policy) and torch.allclose(got_value[0], value)
    for found, expected in zip(generated_biases(network, tokens), biases, strict=True):
        assert found.shape == (1, 4, 90, 90)
        assert torch.allclose(found[0], expected)


@pytest.mark.parametrize(
    "wrong",
    ["flatten", "vector", "transposed", "table transposed", "heads", "after the softmax"],
)
def test_the_plain_calculation_can_tell_a_wrong_step(version, wrong) -> None:
    network = with_biases(version, seed=3)
    tokens = encoded(version, after("h2e2"))
    with torch.no_grad():
        got_policy, got_value = network(tokens)
    policy, value, _ = plain(network, tokens[0], wrong)
    assert (got_policy[0] - policy).abs().max() > 1e-2
    assert (got_value[0] - value).abs().max() > 1e-4


def test_one_set_of_templates_serves_every_layer(version) -> None:
    network = with_biases(version, seed=1)
    names = [name for name in network.state_dict() if "templates" in name]
    assert names == ["templates.weight", "templates.bias"]
    tokens = encoded(version, Position())
    before = generated_biases(network, tokens)
    with torch.no_grad():
        network.templates.bias += 1.0  # adds 1 to every generated bias, whatever the input
        after_ = generated_biases(network, tokens)
        network.templates.weight.zero_()
        network.templates.bias.zero_()
    for old, new in zip(before, after_, strict=True):
        assert not torch.allclose(old, new)
    assert not any(bias.any() for bias in generated_biases(network, tokens))


def test_weights_survive_a_save_and_a_load(version, tmp_path) -> None:
    network = with_biases(version, seed=1)
    torch.save(network.state_dict(), tmp_path / "weights.pt")
    other = version.build(seed=2).double()
    other.load_state_dict(torch.load(tmp_path / "weights.pt", weights_only=True))
    tokens = encoded(version, Position())
    with torch.no_grad():
        assert torch.equal(network(tokens)[0], other(tokens)[0])


def test_the_generated_bias_follows_the_position_and_the_table_does_not(version) -> None:
    network = with_biases(version, seed=1)
    tables = [layer.attention.table.clone() for layer in network.layers]
    one = generated_biases(network, encoded(version, Position()))
    two = generated_biases(network, encoded(version, after("h2e2")))
    for a, b in zip(one, two, strict=True):
        assert (a - b).abs().max() > 1e-3
    # without templates what is left is the table, the same in both positions
    with torch.no_grad():
        network.templates.weight.zero_()
        network.templates.bias.zero_()
    for position in (Position(), after("h2e2")):
        assert not any(b.any() for b in generated_biases(network, encoded(version, position)))
    assert all(
        torch.equal(layer.attention.table, table)
        for layer, table in zip(network.layers, tables, strict=True)
    )


def test_the_network_has_no_dropout_or_batch_effects(version) -> None:
    # the generator flattens a board: it must be each sample's own
    network = with_biases(version, seed=1).train()
    tokens = encoded(version, Position(), after("h2e2"), after("b2e2", "b9c7"))
    with torch.no_grad():
        together = network(tokens)
        again = network(tokens)
        alone = [network(row[None]) for row in tokens]
    for i, (policy, value) in enumerate(alone):
        assert torch.allclose(together[0][i], policy[0])
        assert torch.allclose(together[1][i], value[0])
    assert torch.equal(together[0], again[0])


def test_a_position_and_its_colour_swapped_image_are_the_same_input(version) -> None:
    for position in (Position(), after("h2e2"), after("h2e2", "h9g7", "h0g2")):
        board, turn = models.arrays(position)
        image, other = augment.boards(augment.COLOR_SWAP, board, turn)
        assert other[0] != turn[0]
        assert torch.equal(version.encode(board, turn), version.encode(image, other))


def test_the_input_is_the_controls(version) -> None:
    control = models.load(CONTROL)
    for position in (Position(), after("h2e2"), after("h2e2", "h9g7", "h0g2")):
        arrays = models.arrays(position)
        assert torch.equal(version.encode(*arrays), control.encode(*arrays))


def test_outputs_have_the_agreed_shapes_and_every_weight_learns(version) -> None:
    tokens = encoded(version, Position(), after("h2e2"))

    def silent(network: torch.nn.Module) -> set[str]:
        policy, value = network(tokens)
        assert policy.shape == (2, 90, 90) and value.shape == (2, 3)
        (policy.logsumexp((1, 2)).sum() + value.logsumexp(1).sum() + value[:, 0].sum()).backward()
        return {n for n, p in network.named_parameters() if p.grad is None or not p.grad.any()}

    assert not silent(with_biases(version, seed=1))
    # at step 0 the zero templates hide the generators, and only them; the templates
    # themselves get a gradient, so the generators learn from the second step on
    asleep = silent(version.build(seed=1).double())
    assert asleep and all(".attention.generator." in name for name in asleep)


def test_the_metal_kernels_never_drop_the_bias(version) -> None:
    # They know no bias. The check runs before the first step, when the bias is zero and
    # dropping it changes nothing, so it must refuse this network by its form.
    for network in (version.build(seed=1), with_biases(version, seed=1).float()):
        with pytest.raises(ValueError, match="no attention layer"):
            metal_attention.check(network)
    tokens = encoded(version, Position(), after("h2e2"))
    with torch.no_grad():
        expected = network(tokens)
        with metal_attention.fast_layers(network):  # its linear layers alone; they run anywhere
            found = network(tokens)
    assert torch.allclose(found[0], expected[0], rtol=1e-4, atol=1e-4)
    assert torch.allclose(found[1], expected[1], rtol=1e-4, atol=1e-4)
