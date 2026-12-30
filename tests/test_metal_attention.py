"""Our layers for training on the Mac against PyTorch's, both read against double precision."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from thunderbolt import metal_attention, models
from thunderbolt.metal_attention import attention, fast_layers, linear

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a Mac's GPU")


def reference(joined: torch.Tensor, heads: int) -> torch.Tensor:
    split = (x.unflatten(-1, (heads, -1)).transpose(1, 2) for x in joined.chunk(3, -1))
    return F.scaled_dot_product_attention(*split).transpose(1, 2).flatten(2)


def passes(function, inputs, gradient) -> list[torch.Tensor]:
    """The output, and the gradient of every input."""
    inputs = [x.clone().requires_grad_() for x in inputs]
    out = function(*inputs)
    out.backward(gradient)
    return [x.detach().cpu().double() for x in (out, *(x.grad for x in inputs))]


def assert_as_exact(ours, theirs, inputs, gradient) -> None:
    exact = passes(theirs, [x.double() for x in inputs], gradient.double())
    on_gpu = [x.to("mps") for x in inputs], gradient.to("mps")
    for a, b, truth in zip(passes(ours, *on_gpu), passes(theirs, *on_gpu), exact, strict=True):
        assert (a - truth).norm() <= max(2 * (b - truth).norm(), 1e-6 * truth.norm())


@pytest.mark.parametrize(
    ("samples", "heads", "points", "head_width", "size"),
    [
        (5, 4, 90, 32, 1.0),  # the control
        (3, 1, 8, 8, 1.0),
        (2, 3, 17, 16, 1.0),  # points that leave a tile nearly empty
        (2, 2, 7, 24, 1.0),  # fewer points than a tile
        (3, 4, 90, 32, 6.0),  # scores near 200: a softmax that overflows without its maximum
    ],
)
def test_attention_is_as_exact_as_the_reference(samples, heads, points, head_width, size) -> None:
    torch.manual_seed(0)
    width = heads * head_width
    joined, gradient = torch.randn(samples, points, 3 * width), torch.randn(samples, points, width)
    assert_as_exact(
        lambda x: attention(x, heads), lambda x: reference(x, heads), [size * joined], gradient
    )


@pytest.mark.parametrize("points", [90, 17])
def test_rows_whose_scores_are_all_far_below_zero(points: int) -> None:
    # Where points do not fill the last tile, its empty places score 0. Against a
    # maximum under -88 that overflowed, and the gradient was not a number.
    torch.manual_seed(0)
    joined, gradient = torch.randn(2, points, 3 * 128), torch.randn(2, points, 128)
    joined[..., :128] += 5  # queries
    joined[..., 128:256] -= 5  # keys: scores near -140
    assert_as_exact(lambda x: attention(x, 4), lambda x: reference(x, 4), [joined], gradient)


@pytest.mark.parametrize("shape", [(3, 90, 128), (5, 128)])
def test_linear_is_as_exact_as_the_reference(shape) -> None:
    torch.manual_seed(0)
    inputs = [torch.randn(shape), torch.randn(48, 128), torch.randn(48)]
    assert_as_exact(linear, F.linear, inputs, torch.randn(*shape[:-1], 48))


def test_a_network_is_itself_again_after_the_context() -> None:
    network = models.load("board-transformer/1.0.0").build(0).to("mps")
    tokens = torch.zeros(2, 90, dtype=torch.int64, device="mps")
    before = network(tokens)[0]
    with pytest.raises(RuntimeError), fast_layers(network):
        inside = network(tokens)[0]
        raise RuntimeError
    assert torch.allclose(inside, before, atol=1e-5) and not torch.equal(inside, before)
    assert torch.equal(network(tokens)[0], before)
    metal_attention.check(network)


def test_what_it_cannot_do_is_refused() -> None:
    x = torch.randn(1, 9, 48, device="mps")
    for bad in (x[..., :24], x[0], x.cpu(), x.half()):
        with pytest.raises(ValueError, match="needs"):
            attention(bad, heads=2)


def test_an_attention_that_only_looks_the_same_is_refused() -> None:
    class Causal(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.heads = 2
            self.query, self.key, self.value, self.out = (nn.Linear(16, 16) for _ in range(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = (
                layer(x).unflatten(-1, (2, -1)).transpose(1, 2)
                for layer in (self.query, self.key, self.value)
            )
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.out(out.transpose(1, 2).flatten(2))

    with pytest.raises(ValueError, match="something these kernels do not"):
        metal_attention.check(Causal().to("mps"))
    with pytest.raises(ValueError, match="no attention"):
        metal_attention.check(nn.Linear(4, 4))
