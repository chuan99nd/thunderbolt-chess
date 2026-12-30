"""Attention and linear layers for training on a Mac's GPU, sparing its memory (D-044).

The same numbers as PyTorch's ``scaled_dot_product_attention``, up to
rounding. PyTorch's backward pass writes and reads the points-by-points table
several times, and on this machine memory costs more than products
(docs/OPTIMIZATION.md section 6). Here the forward pass keeps only each row's
softmax maximum and sum; the backward pass recomputes the table in tiles of
8 x 8 that never leave the registers.

Query, key and value are one product instead of three, and stay in the one
array it writes. Linear layers read their weight in the order it lies in
memory, forward and backward (section 8).

:func:`fast_layers` puts these in a network while it trains. The network's
own code is unchanged, is what plays, and stays the reference.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache, partial
from typing import Any

import torch
from torch import nn

# Arrays are samples x points x width, the heads side by side in the width. Query, key
# and value share an array three widths wide, IN; so do their gradients.
# One simdgroup of 32 lanes computes one tile of rows or columns of one head.
_SOURCE = """
#include <metal_stdlib>
using namespace metal;
typedef simdgroup_matrix<float, 8, 8> tile;
constant int N = POINTS, T = (N + 7) / 8;    // points, and tiles of them
constant int HEADS = HEAD_COUNT, D = HEAD_WIDTH, H = D / 8, W = HEADS * D, IN = 3 * W;

// A lane holds two neighbouring numbers of a tile, at row y, columns x and x + 1.
#define PART(m) reinterpret_cast<thread float2&>(m)
struct Lane { int y, x; };
static inline Lane place(uint i) {
    return {int(i / 16 * 4 + i % 8 / 2), int(i / 8 % 2 * 4 + i % 2 * 2)};
}
// The four lanes that share a tile's row.
static inline float row_sum(float a, uint i) {
    uint r = i & ~9u;
    return simd_shuffle(a, r) + simd_shuffle(a, r + 1) + simd_shuffle(a, r + 8)
         + simd_shuffle(a, r + 9);
}
static inline float row_max(float a, uint i) {
    uint r = i & ~9u;
    return max(max(simd_shuffle(a, r), simd_shuffle(a, r + 1)),
               max(simd_shuffle(a, r + 8), simd_shuffle(a, r + 9)));
}

// The tile of `a` from `row` and `col`, and its transpose; points from N on read as zero.
static inline tile get(device const float *a, int row, int col, Lane l, int w) {
    tile m;
    int r = row + l.y;
    PART(m) = r < N ? float2(a[r * w + col + l.x], a[r * w + col + l.x + 1]) : float2(0);
    return m;
}
static inline tile get_transposed(device const float *a, int row, int col, Lane l, int w) {
    tile m;
    int r = row + l.x;
    PART(m) = float2(r < N ? a[r * w + col + l.y] : 0, r + 1 < N ? a[(r + 1) * w + col + l.y] : 0);
    return m;
}
static inline void put(thread tile &m, device float *a, int row, int col, Lane l, int w) {
    int r = row + l.y;
    if (r >= N) return;
    a[r * w + col + l.x] = PART(m).x;
    a[r * w + col + l.x + 1] = PART(m).y;
}
// The rows held in `a` times the transpose of the 8 rows of `b` from `row`.
static inline tile product(thread const tile *a, device const float *b, int row, Lane l, int w) {
    tile s = tile(0.0f);
    for (int c = 0; c < H; c++)
        simdgroup_multiply_accumulate(s, a[c], get_transposed(b, row, c * 8, l, w), s);
    return s;
}
static inline size_t head_start(uint head, int w) {
    return size_t(head / HEADS) * N * w + (head % HEADS) * D;
}

kernel void forward_pass(
        device const float *q [[buffer(0)]], device float *out [[buffer(1)]],
        device float2 *norm [[buffer(2)]], constant float &scale [[buffer(3)]],
        uint3 at [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    Lane l = place(lane);
    q += head_start(at.z, IN); out += head_start(at.z, W); norm += size_t(at.z) * N;
    device const float *k = q + W, *v = q + 2 * W;
    int i = at.y * 8;
    tile Q[H], O[H];
    for (int c = 0; c < H; c++) { Q[c] = get(q, i, c * 8, l, IN); O[c] = tile(0.0f); }
    float2 s[T];
    float top = -INFINITY, sum = 0;
    for (int j = 0; j < T; j++) {
        tile m = product(Q, k, j * 8, l, IN);
        s[j] = PART(m) * scale;
        if (j * 8 + l.x >= N) s[j].x = -INFINITY;
        if (j * 8 + l.x + 1 >= N) s[j].y = -INFINITY;
        top = max(top, max(s[j].x, s[j].y));
    }
    top = row_max(top, lane);
    for (int j = 0; j < T; j++) { s[j] = exp(s[j] - top); sum += s[j].x + s[j].y; }
    float inverse = 1 / row_sum(sum, lane);
    for (int j = 0; j < T; j++) {
        tile p;
        PART(p) = s[j] * inverse;
        for (int c = 0; c < H; c++)
            simdgroup_multiply_accumulate(O[c], p, get(v, j * 8, c * 8, l, IN), O[c]);
    }
    for (int c = 0; c < H; c++) put(O[c], out, i, c * 8, l, W);
    if (l.x == 0 && i + l.y < N) norm[i + l.y] = float2(top, inverse);
}

// A score less its row's maximum is never above 0, but for the places past the last point:
// they score 0 and can lie far above it. Their share is multiplied by zero, so it has to be
// finite and no more.
static inline float2 share(float2 below) { return exp(min(below, 0.0f)); }

// With P the softmax, G the gradient of the output and X = G Vt, the gradient of the
// table is E = P * (X - mean) * scale, where mean, the sum over a row of P * X, is G . out.
// Then dQ = E K, dK = Et Q, dV = Pt G.
kernel void backward_pass(
        device const float *q [[buffer(0)]], device const float *g [[buffer(1)]],
        device const float2 *norm [[buffer(2)]], device const float *mean [[buffer(3)]],
        device float *dq [[buffer(4)]], constant float &scale [[buffer(5)]],
        uint3 at [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    Lane l = place(lane);
    q += head_start(at.z, IN); dq += head_start(at.z, IN); g += head_start(at.z, W);
    device const float *k = q + W, *v = q + 2 * W;
    device float *dk = dq + W, *dv = dq + 2 * W;
    norm += size_t(at.z) * N; mean += size_t(at.z) * N;
    int i = (at.y % T) * 8;
    tile A[H], B[H], X[H], Y[H];
    for (int c = 0; c < H; c++) { X[c] = tile(0.0f); Y[c] = tile(0.0f); }
    if (at.y < uint(T)) {  // 8 rows of the table: the gradient of q
        for (int c = 0; c < H; c++) {
            A[c] = get(q, i, c * 8, l, IN);
            B[c] = get(g, i, c * 8, l, W);
        }
        int r = i + l.y;
        float2 n = r < N ? norm[r] : float2(0);
        float m = r < N ? mean[r] : 0;
        for (int j = 0; j < T; j++) {
            tile s = product(A, k, j * 8, l, IN), x = product(B, v, j * 8, l, IN), e;
            PART(e) = share(PART(s) * scale - n.x) * n.y * (PART(x) - m) * scale;
            for (int c = 0; c < H; c++)
                simdgroup_multiply_accumulate(X[c], e, get(k, j * 8, c * 8, l, IN), X[c]);
        }
        for (int c = 0; c < H; c++) put(X[c], dq, i, c * 8, l, IN);
    } else {  // 8 of its columns, held transposed: the gradients of k and v
        for (int c = 0; c < H; c++) {
            A[c] = get(k, i, c * 8, l, IN);
            B[c] = get(v, i, c * 8, l, IN);
        }
        for (int j = 0; j < T; j++) {
            tile s = product(A, q, j * 8, l, IN), x = product(B, g, j * 8, l, W), p, e;
            int r = j * 8 + l.x;
            float2 a = r < N ? norm[r] : float2(0), b = r + 1 < N ? norm[r + 1] : float2(0);
            float2 m = float2(r < N ? mean[r] : 0, r + 1 < N ? mean[r + 1] : 0);
            PART(p) = share(PART(s) * scale - float2(a.x, b.x)) * float2(a.y, b.y);
            PART(e) = PART(p) * (PART(x) - m) * scale;
            for (int c = 0; c < H; c++) {
                simdgroup_multiply_accumulate(X[c], e, get(q, j * 8, c * 8, l, IN), X[c]);
                simdgroup_multiply_accumulate(Y[c], p, get(g, j * 8, c * 8, l, W), Y[c]);
            }
        }
        for (int c = 0; c < H; c++) {
            put(X[c], dk, i, c * 8, l, IN);
            put(Y[c], dv, i, c * 8, l, IN);
        }
    }
}
"""


@lru_cache
def _kernels(points: int, heads: int, head_width: int) -> Any:
    source = _SOURCE.replace("POINTS", str(points))
    source = source.replace("HEAD_COUNT", str(heads)).replace("HEAD_WIDTH", str(head_width))
    return torch.mps.compile_shader(source)


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, joined: torch.Tensor, heads: int) -> torch.Tensor:
        joined = joined.contiguous()
        samples, points, width = joined.shape[0], joined.shape[1], joined.shape[2] // 3
        out = joined.new_empty(samples, points, width)
        norm = joined.new_empty(samples * heads, points, 2)
        ctx.heads, ctx.scale = heads, (width // heads) ** -0.5
        ctx.save_for_backward(joined, out, norm)
        _kernels(points, heads, width // heads).forward_pass(
            *(joined, out, norm, ctx.scale),
            threads=(32, (points + 7) // 8, samples * heads),
            group_size=(32, 1, 1),
        )
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        joined, out, norm = ctx.saved_tensors
        samples, points, width = out.shape
        g, heads = gradient.contiguous(), ctx.heads
        mean = (g * out).unflatten(-1, (heads, -1)).sum(-1).transpose(1, 2).contiguous()
        found = torch.empty_like(joined)
        _kernels(points, heads, width // heads).backward_pass(
            *(joined, g, norm, mean, found, ctx.scale),
            threads=(32, 2 * ((points + 7) // 8), samples * heads),
            group_size=(32, 1, 1),
        )
        return found, None


def attention(joined: torch.Tensor, heads: int) -> torch.Tensor:
    """Self-attention without a mask: ``F.scaled_dot_product_attention`` on joined arrays.

    ``joined`` is samples x points x three widths: query, key, value, the
    heads side by side in each. The result is samples x points x width.
    """
    if joined.ndim != 3 or joined.shape[-1] % (3 * heads * 8):
        raise ValueError("needs query, key and value side by side, heads a multiple of 8 wide")
    if joined.device.type != "mps" or joined.dtype != torch.float32:
        raise ValueError("needs a float32 array on the Mac's GPU")
    return _Attention.apply(joined, heads)


class _Linear(torch.autograd.Function):
    """Each product reads the weight in the order it lies in memory: forward a transposed copy,
    backward the weight itself. Left to autograd, the backward pass would read the copy."""

    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        rows = x.reshape(-1, x.shape[-1])
        ctx.save_for_backward(rows, weight)
        return torch.addmm(bias, rows, weight.T.contiguous()).view(*x.shape[:-1], -1)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, ...]:
        rows, weight = ctx.saved_tensors
        g = gradient.reshape(-1, gradient.shape[-1])
        return (g @ weight).view(*gradient.shape[:-1], -1), (rows.T @ g).T, g.sum(0)


def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """``F.linear``, faster on a Mac's GPU."""
    return _Linear.apply(x, weight, bias)


def _attention_layer(layer: Any, x: torch.Tensor) -> torch.Tensor:
    parts = (layer.query, layer.key, layer.value)
    weight, bias = (torch.cat([getattr(p, name) for p in parts]) for name in ("weight", "bias"))
    return layer.out(attention(linear(x, weight, bias), layer.heads))


def _linear_layer(layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    return linear(x, layer.weight, layer.bias)


def _is_attention(module: nn.Module) -> bool:
    parts = (getattr(module, name, None) for name in ("query", "key", "value", "out"))
    return isinstance(getattr(module, "heads", None), int) and all(
        isinstance(part, nn.Linear) and part.bias is not None for part in parts
    )


@contextmanager
def fast_layers(network: nn.Module) -> Iterator[None]:
    """While open, the network's attention and linear layers compute as this module does.

    An attention layer is known by its parts: linear layers ``query``,
    ``key``, ``value`` and ``out``, and a number of ``heads``. One that has
    these and computes something else is caught by :func:`check`.
    """
    changed = []
    for module in network.modules():
        if _is_attention(module):
            module.forward = partial(_attention_layer, module)
        elif type(module) is nn.Linear and module.bias is not None:
            module.forward = partial(_linear_layer, module)
        else:
            continue
        changed.append(module)
    try:
        yield
    finally:
        for module in changed:
            del module.forward


@torch.no_grad()
def check(network: nn.Module) -> None:
    """Refuses a network whose attention :func:`fast_layers` would not compute as written."""
    layers = [module for module in network.modules() if _is_attention(module)]
    if not layers:
        raise ValueError("this network has no attention layer that the kernels know")
    for layer in layers:
        x = torch.randn(2, 90, layer.query.in_features, device=layer.query.weight.device)
        expected = layer(x)
        with fast_layers(layer):
            found = layer(x)
        if not torch.allclose(found, expected, rtol=1e-4, atol=1e-4):
            raise ValueError("an attention layer computes something these kernels do not")
