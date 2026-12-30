"""Our attention kernels against PyTorch's own, both read against double precision."""

import pytest
import torch
from torch.nn import functional as F

from thunderbolt.metal_attention import TiledAttention, attention

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a Mac's GPU")


def passes(function, inputs, gradient) -> list[torch.Tensor]:
    """The output, and the gradients of query, key and value."""
    inputs = [x.clone().requires_grad_() for x in inputs]
    out = function(*inputs)
    out.backward(gradient)
    return [x.detach().cpu().double() for x in (out, *(x.grad for x in inputs))]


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
def test_it_is_as_exact_as_the_reference(samples, heads, points, head_width, size) -> None:
    torch.manual_seed(0)
    shape = (samples, heads, points, head_width)
    inputs, gradient = [size * torch.randn(shape) for _ in range(3)], torch.randn(shape)
    exact = passes(F.scaled_dot_product_attention, [x.double() for x in inputs], gradient.double())
    on_gpu = [x.to("mps") for x in inputs], gradient.to("mps")
    reference = passes(F.scaled_dot_product_attention, *on_gpu)
    ours = passes(attention, *on_gpu)
    for a, b, truth in zip(ours, reference, exact, strict=True):
        assert (a - truth).norm() <= max(2 * (b - truth).norm(), 1e-6 * truth.norm())


def test_the_context_replaces_attention_and_nothing_else() -> None:
    x = torch.randn(2, 4, 90, 32, device="mps")
    outside = F.scaled_dot_product_attention(x, x, x)
    with TiledAttention():
        inside = F.scaled_dot_product_attention(x, x, x)
        assert torch.equal(x + x, 2 * x)
    assert torch.equal(inside, attention(x, x, x))
    assert torch.equal(outside, F.scaled_dot_product_attention(x, x, x))


def test_what_it_cannot_do_is_refused() -> None:
    x = torch.randn(1, 2, 9, 8, device="mps")
    for bad in ((x, x, x[:, :, :5]), (x[..., :4],) * 3, (x.cpu(),) * 3, (x.half(),) * 3):
        with pytest.raises(ValueError, match="needs"):
            attention(*bad)
    with TiledAttention(), pytest.raises(TypeError):
        F.scaled_dot_product_attention(x, x, x, is_causal=True)
