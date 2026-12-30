"""Attention for training on a Mac's GPU, without its table in memory (D-044).

The same numbers as PyTorch's ``scaled_dot_product_attention``, up to
rounding. PyTorch's backward pass writes and reads the points-by-points table
several times, and on this machine memory costs more than products
(docs/OPTIMIZATION.md section 6). Here the forward pass keeps only each row's
softmax maximum and sum; the backward pass recomputes the table in tiles of
8 x 8 that never leave the registers. PyTorch's version stays the reference.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

# Arrays are samples x points x width, the heads side by side in the width.
# One simdgroup of 32 lanes computes one tile of rows or columns of one head.
_SOURCE = """
#include <metal_stdlib>
using namespace metal;
typedef simdgroup_matrix<float, 8, 8> tile;
constant int N = POINTS, T = (N + 7) / 8;    // points, and tiles of them
constant int HEADS = HEAD_COUNT, D = HEAD_WIDTH, H = D / 8, W = HEADS * D;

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
static inline tile get(device const float *a, int row, int col, Lane l) {
    tile m;
    int r = row + l.y;
    PART(m) = r < N ? float2(a[r * W + col + l.x], a[r * W + col + l.x + 1]) : float2(0);
    return m;
}
static inline tile get_transposed(device const float *a, int row, int col, Lane l) {
    tile m;
    int r = row + l.x;
    PART(m) = float2(r < N ? a[r * W + col + l.y] : 0, r + 1 < N ? a[(r + 1) * W + col + l.y] : 0);
    return m;
}
static inline void put(thread tile &m, device float *a, int row, int col, Lane l) {
    int r = row + l.y;
    if (r >= N) return;
    a[r * W + col + l.x] = PART(m).x;
    a[r * W + col + l.x + 1] = PART(m).y;
}
// The rows held in `a` times the transpose of the 8 rows of `b` from `row`.
static inline tile product(thread const tile *a, device const float *b, int row, Lane l) {
    tile s = tile(0.0f);
    for (int c = 0; c < H; c++)
        simdgroup_multiply_accumulate(s, a[c], get_transposed(b, row, c * 8, l), s);
    return s;
}
static inline size_t head_start(uint head) {
    return size_t(head / HEADS) * N * W + (head % HEADS) * D;
}

kernel void forward_pass(
        device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
        device const float *v [[buffer(2)]], device float *out [[buffer(3)]],
        device float2 *norm [[buffer(4)]], constant float &scale [[buffer(5)]],
        uint3 at [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    Lane l = place(lane);
    size_t start = head_start(at.z);
    q += start; k += start; v += start; out += start; norm += size_t(at.z) * N;
    int i = at.y * 8;
    tile Q[H], O[H];
    for (int c = 0; c < H; c++) { Q[c] = get(q, i, c * 8, l); O[c] = tile(0.0f); }
    float2 s[T];
    float top = -INFINITY, sum = 0;
    for (int j = 0; j < T; j++) {
        tile m = product(Q, k, j * 8, l);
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
            simdgroup_multiply_accumulate(O[c], p, get(v, j * 8, c * 8, l), O[c]);
    }
    for (int c = 0; c < H; c++) put(O[c], out, i, c * 8, l);
    if (l.x == 0 && i + l.y < N) norm[i + l.y] = float2(top, inverse);
}

// With P the softmax, G the gradient of the output and X = G Vt, the gradient of the
// table is E = P * (X - mean) * scale, where mean, the sum over a row of P * X, is G . out.
// Then dQ = E K, dK = Et Q, dV = Pt G.
kernel void backward_pass(
        device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
        device const float *v [[buffer(2)]], device const float *g [[buffer(3)]],
        device const float2 *norm [[buffer(4)]], device const float *mean [[buffer(5)]],
        device float *dq [[buffer(6)]], device float *dk [[buffer(7)]],
        device float *dv [[buffer(8)]], constant float &scale [[buffer(9)]],
        uint3 at [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    Lane l = place(lane);
    size_t start = head_start(at.z);
    q += start; k += start; v += start; g += start; dq += start; dk += start; dv += start;
    norm += size_t(at.z) * N; mean += size_t(at.z) * N;
    int i = (at.y % T) * 8;
    tile A[H], B[H], X[H], Y[H];
    for (int c = 0; c < H; c++) { X[c] = tile(0.0f); Y[c] = tile(0.0f); }
    if (at.y < uint(T)) {  // 8 rows of the table: the gradient of q
        for (int c = 0; c < H; c++) { A[c] = get(q, i, c * 8, l); B[c] = get(g, i, c * 8, l); }
        int r = i + l.y;
        float2 n = r < N ? norm[r] : float2(0);
        float m = r < N ? mean[r] : 0;
        for (int j = 0; j < T; j++) {
            tile s = product(A, k, j * 8, l), x = product(B, v, j * 8, l), e;
            PART(e) = exp(PART(s) * scale - n.x) * n.y * (PART(x) - m) * scale;
            for (int c = 0; c < H; c++)
                simdgroup_multiply_accumulate(X[c], e, get(k, j * 8, c * 8, l), X[c]);
        }
        for (int c = 0; c < H; c++) put(X[c], dq, i, c * 8, l);
    } else {  // 8 of its columns, held transposed: the gradients of k and v
        for (int c = 0; c < H; c++) { A[c] = get(k, i, c * 8, l); B[c] = get(v, i, c * 8, l); }
        for (int j = 0; j < T; j++) {
            tile s = product(A, q, j * 8, l), x = product(B, g, j * 8, l), p, e;
            int r = j * 8 + l.x;
            float2 a = r < N ? norm[r] : float2(0), b = r + 1 < N ? norm[r + 1] : float2(0);
            float2 m = float2(r < N ? mean[r] : 0, r + 1 < N ? mean[r + 1] : 0);
            PART(p) = exp(PART(s) * scale - float2(a.x, b.x)) * float2(a.y, b.y);
            PART(e) = PART(p) * (PART(x) - m) * scale;
            for (int c = 0; c < H; c++) {
                simdgroup_multiply_accumulate(X[c], e, get(q, j * 8, c * 8, l), X[c]);
                simdgroup_multiply_accumulate(Y[c], p, get(g, j * 8, c * 8, l), Y[c]);
            }
        }
        for (int c = 0; c < H; c++) { put(X[c], dk, i, c * 8, l); put(Y[c], dv, i, c * 8, l); }
    }
}
"""


@lru_cache
def _kernels(points: int, heads: int, head_width: int) -> Any:
    source = _SOURCE.replace("POINTS", str(points))
    source = source.replace("HEAD_COUNT", str(heads)).replace("HEAD_WIDTH", str(head_width))
    return torch.mps.compile_shader(source)


class _Attention(torch.autograd.Function):
    """Query, key, value and output are samples x points x (heads * head width)."""

    @staticmethod
    def forward(ctx: Any, heads: int, *inputs: torch.Tensor) -> torch.Tensor:
        q, k, v = (x.contiguous() for x in inputs)
        samples, points, width = q.shape
        out, norm = torch.empty_like(q), q.new_empty(samples * heads, points, 2)
        ctx.heads, ctx.scale = heads, (width // heads) ** -0.5
        ctx.save_for_backward(q, k, v, out, norm)
        _kernels(points, heads, width // heads).forward_pass(
            *(q, k, v, out, norm, ctx.scale),
            threads=(32, (points + 7) // 8, samples * heads),
            group_size=(32, 1, 1),
        )
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        q, k, v, out, norm = ctx.saved_tensors
        samples, points, width = q.shape
        g, heads = gradient.contiguous(), ctx.heads
        mean = (g * out).unflatten(-1, (heads, -1)).sum(-1).transpose(1, 2).contiguous()
        found = tuple(torch.empty_like(q) for _ in range(3))
        _kernels(points, heads, width // heads).backward_pass(
            *(q, k, v, g, norm, mean, *found, ctx.scale),
            threads=(32, 2 * ((points + 7) // 8), samples * heads),
            group_size=(32, 1, 1),
        )
        return None, *found


def attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """``F.scaled_dot_product_attention`` for float32 self-attention without a mask.

    The three are samples x heads x points x head width, of one shape.
    """
    if not (
        query.shape == key.shape == value.shape and query.ndim == 4 and query.shape[-1] % 8 == 0
    ):
        raise ValueError("needs three arrays of one shape, the head width a multiple of 8")
    if any(x.device.type != "mps" or x.dtype != torch.float32 for x in (query, key, value)):
        raise ValueError("needs float32 arrays on the Mac's GPU")
    heads = query.shape[1]
    joined = (x.transpose(1, 2).flatten(2) for x in (query, key, value))
    return _Attention.apply(heads, *joined).unflatten(-1, (heads, -1)).transpose(1, 2)


class TiledAttention(TorchFunctionMode):
    """Inside this context a network runs on :func:`attention`; its code is unchanged."""

    def __torch_function__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        if func is F.scaled_dot_product_attention:
            return attention(*args, **(kwargs or {}))
        return func(*args, **(kwargs or {}))
