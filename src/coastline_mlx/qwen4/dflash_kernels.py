"""Fused Metal Kernels for Qwen4 DFlash2 Block-Diffusion Speculative Drafter.

Clean-room port of `oxil`'s 6 DFlash2 Metal kernels (`kernels_dflash.cpp` &
`dflash_1cb.hpp`) to `mx.fast.metal_kernel`, tuned for Apple Silicon G13 (Apple7 /
M1 Pro: Metal 3.1, <= 512 threads/TG, <= 12 KB TG SRAM, explicit BF16->FP16 clamping
`half(clamp(v, -65504.0f, 65504.0f))` since G13 has no native hardware bfloat MMA):

  1. `dflash_grouped_conv_packed`: 1-launch K-tap grouped causal dynamic convolution
     directly from packed `proj [1, L, 2*TAPS*G]` with optional fused residual add.
  2. `dflash_qkv_prep`: 1-launch fused QKV split + standard (non-zero-centered) RMSNorm
     + NeoX RoPE (`metal::precise::exp2/cos/sin`) + head transpose (`D = 128`).
  3. `dflash_ctx_kv_prep`: 1-launch fused context KV split + K-norm + NeoX RoPE +
     head transpose for sliding-window ring updates (`D = 128`).
  4. `dflash_ring_attn`: hardware `simdgroup_half8x8` MMA GQA=8 circular-ring attention
     (`BK = 16`, `TG = 64` (2 SGs), `9.6 KB` SRAM, `SPLITS = 4` for `ctx_len >= 512`
     + P2 merge, permutation-invariant over `[1, H_kv, capacity, 128]`).
  5. `dflash_pair_from_cands`: 1-launch fused bilinear transition pair scorer avoiding
     2x 127 MB codebook gathers (`grid=(32, ceil(S*K*K/8)*8, 1)`, `tg=(32, 8, 1)`).
  6. `dflash_swiglu_split`: 1-launch fused split + numerically stable `SiLU(gate) * up`.

Controlled dynamically by `COASTLINE_DFLASH_FUSED_KERNELS` (default `"1"`). Every
kernel validates shapes/dtypes and provides an exact non-Metal / CPU MLX fallback.
"""

from __future__ import annotations

import functools
import math
import os
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

_MAX_GRID_Y: int = 65535
_SUPPORTED_FLOAT_DTYPES = (mx.float32, mx.bfloat16, mx.float16)

_DFLASH_COMMON_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

inline float dflash_sigmoid_f32(float x) {
    const float e = metal::exp(-metal::abs(x));
    return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}
"""

_DFLASH_RING_MMA_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

inline half dflash_to_half_clamped(float v) {
    return half(metal::clamp(v, -65504.0f, 65504.0f));
}
"""


def dflash_fused_kernels_enabled() -> bool:
    """Return True unless disabled via `COASTLINE_DFLASH_FUSED_KERNELS=0`."""
    raw = os.environ.get("COASTLINE_DFLASH_FUSED_KERNELS", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _can_use_metal() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


# ==============================================================================
# 1. Packed Grouped Causal Dynamic Convolution (`dflash_grouped_conv_packed`)
# ==============================================================================


@functools.lru_cache(maxsize=2)
def _get_grouped_conv_packed_kernel(has_residual: bool):
    """1-launch Metal K-tap grouped causal dynamic conv directly from packed `proj`."""
    res_block = (
        "acc = float(TX(acc)) + float(residual[ulong(pos) * ulong(H) + ulong(c)]);"
        if has_residual
        else ""
    )
    source = f"""
        const uint pos = threadgroup_position_in_grid.y;
        const uint t = thread_index_in_threadgroup;
        for (uint c = t; c < uint(H); c += 256u) {{
            const uint g = c / uint(GS);
            float acc = 0.0f;
            for (uint j = 0u; j < uint(TAPS); ++j) {{
                if (pos >= j) {{
                    const ulong d_idx =
                        (((ulong(pos) * 2ul + ulong(SIDE)) * ulong(TAPS) + ulong(j)) * ulong(G) + ulong(g));
                    const float coef = base[ulong(j) * ulong(H) + ulong(c)] + float(proj[d_idx]);
                    acc += coef * float(x[ulong(pos - j) * ulong(H) + ulong(c)]);
                }}
            }}
            {res_block}
            out[ulong(pos) * ulong(H) + ulong(c)] = T(acc);
        }}
    """
    in_names = ["x", "proj", "base", "residual"] if has_residual else ["x", "proj", "base"]
    return mx.fast.metal_kernel(
        name=f"coastline_dflash_grouped_conv_packed_res{int(has_residual)}",
        input_names=in_names,
        output_names=["out"],
        source=source,
        header=_DFLASH_COMMON_HEADER,
        ensure_row_contiguous=True,
    )


def _fallback_grouped_conv_packed(
    x: mx.array,
    proj_packed: mx.array,
    base_2d_f32: mx.array,
    side: int,
    *,
    taps: int,
    num_groups: int,
    group_size: int,
    residual: Optional[mx.array],
) -> mx.array:
    seq_len = int(x.shape[1])
    hidden = int(x.shape[2])
    coeffs = proj_packed.astype(mx.float32).reshape(seq_len, 2, taps, num_groups)
    delta_f32 = coeffs[:, side, :, :]  # [L, taps, G]
    base_4d = base_2d_f32.reshape(1, taps, num_groups, group_size)
    x_f32 = x.astype(mx.float32).reshape(seq_len, num_groups, group_size)
    w = base_4d + delta_f32[:, :, :, None]

    if taps == 2:
        if seq_len == 1:
            out = w[:, 0] * x_f32
        else:
            out_0 = w[:1, 0] * x_f32[:1]
            out_rest = w[1:, 0] * x_f32[1:] + w[1:, 1] * x_f32[:-1]
            out = mx.concatenate([out_0, out_rest], axis=0)
    else:
        out = w[:, 0] * x_f32
        for j in range(1, min(taps, seq_len)):
            zeros = mx.zeros((j, num_groups, group_size), dtype=mx.float32)
            shifted_term = mx.concatenate([zeros, w[j:, j] * x_f32[:-j]], axis=0)
            out = out + shifted_term

    y = out.reshape(1, seq_len, hidden).astype(x.dtype)
    if residual is not None:
        return residual + y
    return y


def dflash_grouped_conv_packed(
    x: mx.array,
    proj_packed: mx.array,
    base_f32: mx.array,
    side: int,
    residual: Optional[mx.array] = None,
    *,
    taps: Optional[int] = None,
    num_groups: Optional[int] = None,
    group_size: Optional[int] = None,
) -> mx.array:
    """Fused 1-launch K-tap grouped causal dynamic convolution with optional residual add.

    Args:
      x: `[1, L, H]` input tensor (`bf16` / `fp16` / `fp32`).
      proj_packed: `[1, L, 2 * taps * num_groups]` packed output of `kernel_projection(x)`.
      base_f32: Base conv weights shaped `(1, taps, num_groups, group_size)`, `(taps, H)`,
        or `(2, taps, H)` (automatically sliced by `side`).
      side: `0` (pre-sublayer) or `1` (post-sublayer).
      residual: Optional `[1, L, H]` tensor added to the rounded conv output (`conv(x) + residual`).
    """
    side_i = int(side)
    if side_i not in (0, 1):
        raise ValueError(f"dflash_grouped_conv_packed side must be 0 or 1, got {side_i}")
    if x.ndim != 3 or int(x.shape[0]) != 1:
        raise ValueError(f"dflash_grouped_conv_packed expects x [1, L, H], got {tuple(x.shape)}")
    seq_len = int(x.shape[1])
    hidden = int(x.shape[2])
    if proj_packed.ndim != 3 or int(proj_packed.shape[0]) != 1 or int(proj_packed.shape[1]) != seq_len:
        raise ValueError(
            f"dflash_grouped_conv_packed expects proj_packed [1, {seq_len}, 2*taps*G], "
            f"got {tuple(proj_packed.shape)}"
        )
    if residual is not None and tuple(int(s) for s in residual.shape) != (1, seq_len, hidden):
        raise ValueError(
            f"dflash_grouped_conv_packed residual shape {tuple(residual.shape)} != x shape {tuple(x.shape)}"
        )

    b_arr = base_f32.astype(mx.float32) if base_f32.dtype != mx.float32 else base_f32
    if b_arr.ndim == 4:
        if int(b_arr.shape[0]) != 1:
            raise ValueError(f"Expected 4D base_f32 [1, taps, G, GS], got {tuple(b_arr.shape)}")
        inferred_taps = int(b_arr.shape[1])
        inferred_g = int(b_arr.shape[2])
        inferred_gs = int(b_arr.shape[3])
        base_2d = b_arr.reshape(inferred_taps, inferred_g * inferred_gs)
    elif b_arr.ndim == 3:
        if int(b_arr.shape[0]) != 2 or int(b_arr.shape[2]) != hidden:
            raise ValueError(f"Expected 3D base_f32 [2, taps, {hidden}], got {tuple(b_arr.shape)}")
        inferred_taps = int(b_arr.shape[1])
        base_2d = b_arr[side_i]
        inferred_g = int(proj_packed.shape[2]) // (2 * inferred_taps) if inferred_taps > 0 else 0
        inferred_gs = hidden // inferred_g if inferred_g > 0 else 0
    elif b_arr.ndim == 2:
        if int(b_arr.shape[1]) != hidden:
            raise ValueError(f"Expected 2D base_f32 [taps, {hidden}], got {tuple(b_arr.shape)}")
        inferred_taps = int(b_arr.shape[0])
        base_2d = b_arr
        inferred_g = int(proj_packed.shape[2]) // (2 * inferred_taps) if inferred_taps > 0 else 0
        inferred_gs = hidden // inferred_g if inferred_g > 0 else 0
    else:
        raise ValueError(f"Unsupported base_f32 ndim={b_arr.ndim}, shape={tuple(b_arr.shape)}")

    eff_taps = inferred_taps if taps is None else int(taps)
    eff_g = inferred_g if num_groups is None else int(num_groups)
    eff_gs = inferred_gs if group_size is None else int(group_size)
    if eff_taps <= 0 or eff_g <= 0 or eff_gs <= 0 or eff_g * eff_gs != hidden:
        raise ValueError(
            f"Invalid grouped conv dimensions: H={hidden}, taps={eff_taps}, G={eff_g}, GS={eff_gs}"
        )
    if int(proj_packed.shape[2]) != 2 * eff_taps * eff_g:
        raise ValueError(
            f"proj_packed last dim {int(proj_packed.shape[2])} != 2 * taps * G ({2 * eff_taps * eff_g})"
        )

    out_dt = mx.result_type(x, residual) if residual is not None else x.dtype
    if seq_len == 0:
        return mx.zeros((1, 0, hidden), dtype=out_dt)

    can_metal = (
        _can_use_metal()
        and seq_len <= _MAX_GRID_Y
        and x.dtype in _SUPPORTED_FLOAT_DTYPES
        and proj_packed.dtype in _SUPPORTED_FLOAT_DTYPES
        and out_dt in _SUPPORTED_FLOAT_DTYPES
        and (residual is None or residual.dtype in _SUPPORTED_FLOAT_DTYPES)
    )
    if not can_metal:
        return _fallback_grouped_conv_packed(
            x,
            proj_packed,
            base_2d,
            side_i,
            taps=eff_taps,
            num_groups=eff_g,
            group_size=eff_gs,
            residual=residual,
        )

    has_res = residual is not None
    kernel = _get_grouped_conv_packed_kernel(has_res)
    inputs = [x, proj_packed, base_2d, residual] if has_res else [x, proj_packed, base_2d]
    tmpl = [("T", out_dt)]
    if has_res:
        tmpl.append(("TX", x.dtype))
    tmpl.extend(
        [
            ("H", hidden),
            ("G", eff_g),
            ("GS", eff_gs),
            ("TAPS", eff_taps),
            ("SIDE", side_i),
        ]
    )
    return kernel(
        inputs=inputs,
        template=tmpl,
        grid=(256, seq_len, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, seq_len, hidden)],
        output_dtypes=[out_dt],
    )[0]


# ==============================================================================
# 2. Fused QKV Split + RMSNorm + NeoX RoPE + Transpose (`dflash_qkv_prep`)
# ==============================================================================


@functools.lru_cache(maxsize=1)
def _get_qkv_prep_kernel():
    """1-launch Metal split + standard RMSNorm + NeoX RoPE + transpose (`D = 128`)."""
    source = r"""
        const uint tg = threadgroup_position_in_grid.y;
        const uint tok = threadgroup_position_in_grid.z;
        const uint lane = thread_index_in_simdgroup;
        const int offset_in = params[0];
        const uint l_seq = uint(params[1]);
        const float neg_log2_step = fparams[0];
        const float eps = fparams[1];
        const ulong qkv_w = ulong(NQ + 2 * NKV) * 128ul;
        const device T* src_tok = qkv + ulong(tok) * qkv_w;

        if (tg < uint(NQ + NKV)) {
            const bool is_q = (tg < uint(NQ));
            const uint h = is_q ? tg : (tg - uint(NQ));
            const ulong src_off = ulong(tg) * 128ul;
            const device T* nw = is_q ? q_norm : k_norm;
            float v0 = float(src_tok[src_off + ulong(lane)]);
            float v1 = float(src_tok[src_off + ulong(lane + 32u)]);
            float v2 = float(src_tok[src_off + ulong(lane + 64u)]);
            float v3 = float(src_tok[src_off + ulong(lane + 96u)]);
            const float ss = metal::simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            const float inv = metal::rsqrt(ss / 128.0f + eps);
            v0 = float(T(v0 * inv * float(nw[lane])));
            v1 = float(T(v1 * inv * float(nw[lane + 32u])));
            v2 = float(T(v2 * inv * float(nw[lane + 64u])));
            v3 = float(T(v3 * inv * float(nw[lane + 96u])));

            const float pos = float(offset_in + int(tok));
            const float a0 = pos * metal::precise::exp2(float(lane) * neg_log2_step);
            const float c0 = metal::precise::cos(a0);
            const float s0 = metal::precise::sin(a0);
            const float a1 = pos * metal::precise::exp2(float(lane + 32u) * neg_log2_step);
            const float c1 = metal::precise::cos(a1);
            const float s1 = metal::precise::sin(a1);

            const float r0 = v0 * c0 - v2 * s0;
            const float r2 = v0 * s0 + v2 * c0;
            const float r1 = v1 * c1 - v3 * s1;
            const float r3 = v1 * s1 + v3 * c1;

            device T* dst = (is_q ? q_out : k_out)
                          + (ulong(h) * ulong(l_seq) + ulong(tok)) * 128ul;
            dst[lane] = T(r0);
            dst[lane + 32u] = T(r1);
            dst[lane + 64u] = T(r2);
            dst[lane + 96u] = T(r3);
        } else {
            const uint h = tg - uint(NQ + NKV);
            const ulong src_off = ulong(tg) * 128ul;
            device T* dst = v_out + (ulong(h) * ulong(l_seq) + ulong(tok)) * 128ul;
            dst[lane] = src_tok[src_off + ulong(lane)];
            dst[lane + 32u] = src_tok[src_off + ulong(lane + 32u)];
            dst[lane + 64u] = src_tok[src_off + ulong(lane + 64u)];
            dst[lane + 96u] = src_tok[src_off + ulong(lane + 96u)];
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_dflash_qkv_prep",
        input_names=["qkv", "q_norm", "k_norm", "params", "fparams"],
        output_names=["q_out", "k_out", "v_out"],
        source=source,
        header=_DFLASH_COMMON_HEADER,
        ensure_row_contiguous=True,
    )


def dflash_qkv_prep(
    qkv: mx.array,
    q_norm_w: mx.array,
    k_norm_w: mx.array,
    rope_offset: int,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    rope_theta: float,
    eps: float = 1e-6,
) -> Tuple[mx.array, mx.array, mx.array]:
    """1-launch fused QKV split + standard RMSNorm + NeoX RoPE + head transpose.

    Args:
      qkv: `[1, L, (n_q_heads + 2 * n_kv_heads) * head_dim]`.
      q_norm_w, k_norm_w: `[head_dim]` standard (non-zero-centered) RMSNorm weights.
      rope_offset: Absolute sequence position of token 0.

    Returns:
      `(q_rot [1, n_q_heads, L, head_dim], k_rot [1, n_kv_heads, L, head_dim],
        v_t [1, n_kv_heads, L, head_dim])`.
    """
    nq = int(n_q_heads)
    nkv = int(n_kv_heads)
    d = int(head_dim)
    if nq <= 0 or nkv <= 0 or d <= 0 or (d % 2) != 0:
        raise ValueError(f"Invalid QKV head dims: n_q={nq}, n_kv={nkv}, head_dim={d}")
    if qkv.ndim != 3 or int(qkv.shape[0]) != 1 or int(qkv.shape[2]) != (nq + 2 * nkv) * d:
        raise ValueError(
            f"dflash_qkv_prep expects qkv [1, L, {(nq + 2 * nkv) * d}], got {tuple(qkv.shape)}"
        )
    if q_norm_w.ndim != 1 or int(q_norm_w.shape[0]) != d:
        raise ValueError(f"q_norm_w shape {tuple(q_norm_w.shape)} != ({d},)")
    if k_norm_w.ndim != 1 or int(k_norm_w.shape[0]) != d:
        raise ValueError(f"k_norm_w shape {tuple(k_norm_w.shape)} != ({d},)")
    theta = float(rope_theta)
    if theta <= 0.0:
        raise ValueError(f"rope_theta must be > 0, got {theta}")

    l_seq = int(qkv.shape[1])
    dt = qkv.dtype
    if l_seq == 0:
        return (
            mx.zeros((1, nq, 0, d), dtype=dt),
            mx.zeros((1, nkv, 0, d), dtype=dt),
            mx.zeros((1, nkv, 0, d), dtype=dt),
        )

    qn = q_norm_w if q_norm_w.dtype == dt else q_norm_w.astype(dt)
    kn = k_norm_w if k_norm_w.dtype == dt else k_norm_w.astype(dt)

    can_metal = (
        _can_use_metal()
        and d == 128
        and dt in _SUPPORTED_FLOAT_DTYPES
        and l_seq <= _MAX_GRID_Y
        and (nq + 2 * nkv) <= _MAX_GRID_Y
    )
    if not can_metal:
        q_w = nq * d
        kv_w = nkv * d
        q_raw = qkv[:, :, :q_w].reshape(1, l_seq, nq, d)
        k_raw = qkv[:, :, q_w : q_w + kv_w].reshape(1, l_seq, nkv, d)
        v_raw = qkv[:, :, q_w + kv_w :].reshape(1, l_seq, nkv, d)
        q_rot = mx.fast.rope(
            mx.fast.rms_norm(q_raw, qn, float(eps)).transpose(0, 2, 1, 3),
            dims=d,
            traditional=False,
            base=theta,
            scale=1.0,
            offset=int(rope_offset),
        )
        k_rot = mx.fast.rope(
            mx.fast.rms_norm(k_raw, kn, float(eps)).transpose(0, 2, 1, 3),
            dims=d,
            traditional=False,
            base=theta,
            scale=1.0,
            offset=int(rope_offset),
        )
        v_t = v_raw.transpose(0, 2, 1, 3)
        return q_rot, k_rot, v_t

    params = mx.array([int(rope_offset), l_seq], dtype=mx.int32)
    neg_log2_step = -math.log2(theta) / 64.0
    fparams = mx.array([float(neg_log2_step), float(eps)], dtype=mx.float32)

    kernel = _get_qkv_prep_kernel()
    q_out, k_out, v_out = kernel(
        inputs=[qkv, qn, kn, params, fparams],
        template=[("T", dt), ("NQ", nq), ("NKV", nkv)],
        grid=(32, nq + 2 * nkv, l_seq),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, nq, l_seq, 128), (1, nkv, l_seq, 128), (1, nkv, l_seq, 128)],
        output_dtypes=[dt, dt, dt],
    )
    return q_out, k_out, v_out


# ==============================================================================
# 3. Fused Context KV Split + K-Norm + NeoX RoPE + Transpose (`dflash_ctx_kv_prep`)
# ==============================================================================


@functools.lru_cache(maxsize=1)
def _get_ctx_kv_prep_kernel():
    """1-launch Metal context KV split + standard K-norm + NeoX RoPE + transpose (`D = 128`)."""
    source = r"""
        const uint tg = threadgroup_position_in_grid.y;
        const uint tok = threadgroup_position_in_grid.z;
        const uint lane = thread_index_in_simdgroup;
        const int offset_in = params[0];
        const uint l_seq = uint(params[1]);
        const float neg_log2_step = fparams[0];
        const float eps = fparams[1];
        const ulong kv_w = ulong(2 * NKV) * 128ul;
        const device T* src_tok = kv + ulong(tok) * kv_w;

        if (tg < uint(NKV)) {
            const uint h = tg;
            const ulong src_off = ulong(h) * 128ul;
            float v0 = float(src_tok[src_off + ulong(lane)]);
            float v1 = float(src_tok[src_off + ulong(lane + 32u)]);
            float v2 = float(src_tok[src_off + ulong(lane + 64u)]);
            float v3 = float(src_tok[src_off + ulong(lane + 96u)]);
            const float ss = metal::simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            const float inv = metal::rsqrt(ss / 128.0f + eps);
            v0 = float(T(v0 * inv * float(k_norm[lane])));
            v1 = float(T(v1 * inv * float(k_norm[lane + 32u])));
            v2 = float(T(v2 * inv * float(k_norm[lane + 64u])));
            v3 = float(T(v3 * inv * float(k_norm[lane + 96u])));

            const float pos = float(offset_in + int(tok));
            const float a0 = pos * metal::precise::exp2(float(lane) * neg_log2_step);
            const float c0 = metal::precise::cos(a0);
            const float s0 = metal::precise::sin(a0);
            const float a1 = pos * metal::precise::exp2(float(lane + 32u) * neg_log2_step);
            const float c1 = metal::precise::cos(a1);
            const float s1 = metal::precise::sin(a1);

            device T* dst = k_out + (ulong(h) * ulong(l_seq) + ulong(tok)) * 128ul;
            dst[lane] = T(v0 * c0 - v2 * s0);
            dst[lane + 32u] = T(v1 * c1 - v3 * s1);
            dst[lane + 64u] = T(v0 * s0 + v2 * c0);
            dst[lane + 96u] = T(v1 * s1 + v3 * c1);
        } else {
            const uint h = tg - uint(NKV);
            const ulong src_off = ulong(tg) * 128ul;
            device T* dst = v_out + (ulong(h) * ulong(l_seq) + ulong(tok)) * 128ul;
            dst[lane] = src_tok[src_off + ulong(lane)];
            dst[lane + 32u] = src_tok[src_off + ulong(lane + 32u)];
            dst[lane + 64u] = src_tok[src_off + ulong(lane + 64u)];
            dst[lane + 96u] = src_tok[src_off + ulong(lane + 96u)];
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_dflash_ctx_kv_prep",
        input_names=["kv", "k_norm", "params", "fparams"],
        output_names=["k_out", "v_out"],
        source=source,
        header=_DFLASH_COMMON_HEADER,
        ensure_row_contiguous=True,
    )


def dflash_ctx_kv_prep(
    kv: mx.array,
    k_norm_w: mx.array,
    rope_offset: int,
    n_kv_heads: int,
    head_dim: int,
    rope_theta: float,
    eps: float = 1e-6,
) -> Tuple[mx.array, mx.array]:
    """1-launch fused context KV split + K-norm + NeoX RoPE + transpose for ring updates.

    Args:
      kv: `[1, N, 2 * n_kv_heads * head_dim]` output of `kv_proj(ctx_h)`.
      k_norm_w: `[head_dim]` standard RMSNorm weight.
      rope_offset: Absolute sequence position of token 0.

    Returns:
      `(k_rot [1, n_kv_heads, N, head_dim], v_t [1, n_kv_heads, N, head_dim])`.
    """
    nkv = int(n_kv_heads)
    d = int(head_dim)
    if nkv <= 0 or d <= 0 or (d % 2) != 0:
        raise ValueError(f"Invalid KV head dims: n_kv={nkv}, head_dim={d}")
    if kv.ndim != 3 or int(kv.shape[0]) != 1 or int(kv.shape[2]) != 2 * nkv * d:
        raise ValueError(
            f"dflash_ctx_kv_prep expects kv [1, N, {2 * nkv * d}], got {tuple(kv.shape)}"
        )
    if k_norm_w.ndim != 1 or int(k_norm_w.shape[0]) != d:
        raise ValueError(f"k_norm_w shape {tuple(k_norm_w.shape)} != ({d},)")
    theta = float(rope_theta)
    if theta <= 0.0:
        raise ValueError(f"rope_theta must be > 0, got {theta}")

    n_tok = int(kv.shape[1])
    dt = kv.dtype
    if n_tok == 0:
        return (
            mx.zeros((1, nkv, 0, d), dtype=dt),
            mx.zeros((1, nkv, 0, d), dtype=dt),
        )

    kn = k_norm_w if k_norm_w.dtype == dt else k_norm_w.astype(dt)

    can_metal = (
        _can_use_metal()
        and d == 128
        and dt in _SUPPORTED_FLOAT_DTYPES
        and n_tok <= _MAX_GRID_Y
        and (2 * nkv) <= _MAX_GRID_Y
    )
    if not can_metal:
        kv_w = nkv * d
        k_raw = kv[:, :, :kv_w].reshape(1, n_tok, nkv, d)
        v_raw = kv[:, :, kv_w:].reshape(1, n_tok, nkv, d)
        k_rot = mx.fast.rope(
            mx.fast.rms_norm(k_raw, kn, float(eps)).transpose(0, 2, 1, 3),
            dims=d,
            traditional=False,
            base=theta,
            scale=1.0,
            offset=int(rope_offset),
        )
        v_t = v_raw.transpose(0, 2, 1, 3)
        return k_rot, v_t

    params = mx.array([int(rope_offset), n_tok], dtype=mx.int32)
    neg_log2_step = -math.log2(theta) / 64.0
    fparams = mx.array([float(neg_log2_step), float(eps)], dtype=mx.float32)

    kernel = _get_ctx_kv_prep_kernel()
    k_out, v_out = kernel(
        inputs=[kv, kn, params, fparams],
        template=[("T", dt), ("NKV", nkv)],
        grid=(32, 2 * nkv, n_tok),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, nkv, n_tok, 128), (1, nkv, n_tok, 128)],
        output_dtypes=[dt, dt],
    )
    return k_out, v_out


# ==============================================================================
# 4. Hardware MMA Circular-Ring GQA=8 Attention (`dflash_ring_attn`)
# ==============================================================================


@functools.lru_cache(maxsize=2)
def _get_ring_attn_p1_kernel(is_split: bool):
    """Pass 1 of `simdgroup_half8x8` MMA GQA=8 circular-ring attention (`BK=16, TG=64, 9.6 KB SRAM`)."""
    if not is_split:
        epilogue = r"""
        for (uint r = 0u; r < 8u; ++r) {
            const uint q_h = kv_h * 8u + r;
            const uint g0 = sg * 64u + lane * 2u;
            const float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
            device T* op = out_direct + (ulong(q_idx) * ulong(H_Q) + ulong(q_h)) * ulong(D);
            op[g0] = T(out_s[r * D + g0] * inv_l);
            op[g0 + 1u] = T(out_s[r * D + g0 + 1u] * inv_l);
        }
        """
        out_names = ["out_direct"]
    else:
        epilogue = r"""
        for (uint r = 0u; r < 8u; ++r) {
            const uint q_h = kv_h * 8u + r;
            const uint g0 = sg * 64u + lane * 2u;
            const ulong slot = (ulong(q_h) * ulong(blk_len) + ulong(q_idx)) * ulong(SPLITS) + ulong(sp);
            device float* po = part_o + slot * ulong(D);
            po[g0] = out_s[r * D + g0];
            po[g0 + 1u] = out_s[r * D + g0 + 1u];
            if (tid == 0u) {
                part_m[slot] = row_m[r];
                part_l[slot] = row_l[r];
            }
        }
        """
        out_names = ["part_o", "part_m", "part_l"]

    source = f"""
        constexpr uint D = 128u;
        constexpr uint BK = 16u;
        const int ctx_len = params[0];
        const int cap = params[1];
        const int blk_len = params[2];
        const int is_causal = params[3];
        const float scale = scale_buf[0];

        const uint kv_h = threadgroup_position_in_grid.y;
        const uint q_sp = threadgroup_position_in_grid.z;
        const uint q_idx = q_sp / uint(SPLITS);
        const uint sp = q_sp % uint(SPLITS);
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;

        threadgroup half kv_s[BK * D];       // 4 KB
        threadgroup float s_sg[2 * 8 * BK];  // 1 KB
        threadgroup half p_s[8 * BK];        // 256 B
        threadgroup float diag_m[64];        // 256 B
        threadgroup float out_s[8 * D];      // 4 KB (total ~9.6 KB <= 12 KB)
        threadgroup float row_m[8];
        threadgroup float row_l[8];
        threadgroup atomic_uint need_rescale;

        if (tid < 64u) diag_m[tid] = 0.0f;
        if (tid < 8u) {{
            row_m[tid] = -INFINITY;
            row_l[tid] = 0.0f;
        }}

        for (uint r = 0u; r < 8u; ++r) {{
            const uint q_h = kv_h * 8u + r;
            const device T* qp = q + (ulong(q_h) * ulong(blk_len) + ulong(q_idx)) * ulong(D);
            const uint g0 = sg * 64u + lane * 2u;
            kv_s[r * D + g0] = dflash_to_half_clamped(float(qp[g0]));
            kv_s[r * D + g0 + 1u] = dflash_to_half_clamped(float(qp[g0 + 1u]));
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 q_mat[8];
        simdgroup_float8x8 o_mat[8];
        for (int c = 0; c < 8; ++c) {{
            simdgroup_load(q_mat[c], kv_s + sg * 64u + uint(c) * 8u, D);
            o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }}

        const device T* rk_head = ring_k + ulong(kv_h) * ulong(cap) * ulong(D);
        const device T* rv_head = ring_v + ulong(kv_h) * ulong(cap) * ulong(D);
        const device T* bk_head = blk_k + ulong(kv_h) * ulong(blk_len) * ulong(D);
        const device T* bv_head = blk_v + ulong(kv_h) * ulong(blk_len) * ulong(D);

        const int k_start = (int(sp) * ctx_len) / SPLITS;
        const int k_end = ((int(sp) + 1) * ctx_len) / SPLITS;
        const int n_ring_tiles = (k_end - k_start + 15) / 16;
        const int has_blk = (int(sp) == SPLITS - 1) ? 1 : 0;
        const int total_tiles = n_ring_tiles + has_blk;

        const uint ld_tok = tid >> 2u;   // 0..15
        const uint ld_ch = tid & 3u;     // 0..3 (32 elems each)

        for (int ti = 0; ti < total_tiles; ++ti) {{
            const bool is_blk = (ti == n_ring_tiles);
            const int t0 = is_blk ? 0 : (k_start + ti * 16);
            const int n_valid = is_blk
                ? (is_causal != 0 ? int(q_idx) + 1 : blk_len)
                : min(16, k_end - t0);

            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {{
                atomic_store_explicit(&need_rescale, 0u, memory_order_relaxed);
            }}

            {{
                threadgroup half* dst = kv_s + ld_tok * D + ld_ch * 32u;
                if (int(ld_tok) < n_valid) {{
                    const device T* src = (is_blk ? bk_head : rk_head)
                                        + ulong(t0 + int(ld_tok)) * ulong(D) + ulong(ld_ch * 32u);
                    for (uint i = 0u; i < 32u; ++i) {{
                        dst[i] = dflash_to_half_clamped(float(src[i]));
                    }}
                }} else {{
                    for (uint i = 0u; i < 32u; ++i) {{
                        dst[i] = half(0.0f);
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int c = 0; c < 8; ++c) {{
                simdgroup_half8x8 k0, k1;
                simdgroup_load(k0, kv_s + sg * 64u + uint(c) * 8u, D, ulong2(0, 0), true);
                simdgroup_load(k1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, q_mat[c], k0, s0);
                simdgroup_multiply_accumulate(s1, q_mat[c], k1, s1);
            }}
            simdgroup_store(s0, s_sg + sg * 128u, BK);
            simdgroup_store(s1, s_sg + sg * 128u + 8u, BK);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0u; pass < 2u; ++pass) {{
                const uint r = pass * 4u + (tid >> 4u);
                const uint t = tid & 15u;
                const bool valid = int(t) < n_valid;
                float sc = -INFINITY;
                if (valid) {{
                    const uint idx = r * BK + t;
                    sc = (s_sg[idx] + s_sg[128u + idx]) * scale;
                }}
                float tmax = sc;
                tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, 8));
                tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, 4));
                tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, 2));
                tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, 1));
                const float old_m = row_m[r];
                const float new_m = metal::max(old_m, tmax);
                const float alpha = (old_m == -INFINITY) ? 0.0f : metal::exp(old_m - new_m);
                const float p = (!valid || sc == -INFINITY) ? 0.0f : metal::exp(sc - new_m);
                const half ph = half(p);
                float tsum = float(ph);
                tsum += metal::simd_shuffle_xor(tsum, 8);
                tsum += metal::simd_shuffle_xor(tsum, 4);
                tsum += metal::simd_shuffle_xor(tsum, 2);
                tsum += metal::simd_shuffle_xor(tsum, 1);
                p_s[r * BK + t] = ph;
                if (t == 0u) {{
                    if (old_m != -INFINITY && new_m > old_m) {{
                        atomic_store_explicit(&need_rescale, 1u, memory_order_relaxed);
                    }}
                    diag_m[r * 8u + r] = alpha;
                    row_m[r] = new_m;
                    row_l[r] = row_l[r] * alpha + tsum;
                }}
            }}

            {{
                threadgroup half* dst = kv_s + ld_tok * D + ld_ch * 32u;
                if (int(ld_tok) < n_valid) {{
                    const device T* src = (is_blk ? bv_head : rv_head)
                                        + ulong(t0 + int(ld_tok)) * ulong(D) + ulong(ld_ch * 32u);
                    for (uint i = 0u; i < 32u; ++i) {{
                        dst[i] = dflash_to_half_clamped(float(src[i]));
                    }}
                }} else {{
                    for (uint i = 0u; i < 32u; ++i) {{
                        dst[i] = half(0.0f);
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 p0, p1;
            simdgroup_load(p0, p_s, BK);
            simdgroup_load(p1, p_s + 8u, BK);
            if (atomic_load_explicit(&need_rescale, memory_order_relaxed) != 0u) {{
                simdgroup_float8x8 a_diag;
                simdgroup_load(a_diag, diag_m, 8);
                for (int c = 0; c < 8; ++c) {{
                    simdgroup_float8x8 scaled;
                    simdgroup_multiply(scaled, a_diag, o_mat[c]);
                    o_mat[c] = scaled;
                }}
            }}
            for (int c = 0; c < 8; ++c) {{
                simdgroup_half8x8 v0, v1;
                simdgroup_load(v0, kv_s + sg * 64u + uint(c) * 8u, D);
                simdgroup_load(v1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, D);
                simdgroup_multiply_accumulate(o_mat[c], p0, v0, o_mat[c]);
                simdgroup_multiply_accumulate(o_mat[c], p1, v1, o_mat[c]);
            }}
        }}

        for (int c = 0; c < 8; ++c) {{
            simdgroup_store(o_mat[c], out_s + sg * 64u + uint(c) * 8u, D);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
{epilogue}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_dflash_ring_attn_mma_p1_s{int(is_split)}",
        input_names=["q", "ring_k", "ring_v", "blk_k", "blk_v", "params", "scale_buf"],
        output_names=out_names,
        source=source,
        header=_DFLASH_RING_MMA_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _get_ring_attn_p2_kernel():
    """Pass 2 merge across `SPLITS = 4` partials (`TG = 32`, 1 SIMD-group per `(q_h, q_idx)`)."""
    source = r"""
        constexpr uint D = 128u;
        const uint q_h = threadgroup_position_in_grid.y;
        const uint q_idx = threadgroup_position_in_grid.z;
        const uint lane = thread_index_in_simdgroup;
        const uint blk_len = uint(blk_len_buf[0]);
        const ulong base = (ulong(q_h) * ulong(blk_len) + ulong(q_idx)) * ulong(SPLITS);

        float g_max = -INFINITY;
        for (int sp = 0; sp < SPLITS; ++sp) {
            if (part_l[base + ulong(sp)] > 0.0f) {
                float mv = part_m[base + ulong(sp)];
                if (mv > g_max) {
                    g_max = mv;
                }
            }
        }
        float g_l = 0.0f;
        float4 go = float4(0.0f);
        for (int sp = 0; sp < SPLITS; ++sp) {
            float lv = part_l[base + ulong(sp)];
            if (lv <= 0.0f) continue;
            float w = metal::exp(part_m[base + ulong(sp)] - g_max);
            g_l += w * lv;
            const device float* po = part_o + (base + ulong(sp)) * ulong(D) + ulong(lane) * 4ul;
            go += w * float4(po[0], po[1], po[2], po[3]);
        }
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        const float4 ov = go * inv_l;
        device T* op = out + (ulong(q_idx) * ulong(H_Q) + ulong(q_h)) * ulong(D) + ulong(lane) * 4ul;
        op[0] = T(ov.x);
        op[1] = T(ov.y);
        op[2] = T(ov.z);
        op[3] = T(ov.w);
    """
    return mx.fast.metal_kernel(
        name="coastline_dflash_ring_attn_p2",
        input_names=["part_o", "part_m", "part_l", "blk_len_buf"],
        output_names=["out"],
        source=source,
        header=_DFLASH_COMMON_HEADER,
        ensure_row_contiguous=True,
    )


def dflash_ring_attn(
    q: mx.array,
    ring_k: mx.array,
    ring_v: mx.array,
    blk_k: mx.array,
    blk_v: mx.array,
    ctx_len: int,
    scale: float,
    *,
    is_causal: bool = True,
) -> mx.array:
    """Hardware `simdgroup_half8x8` MMA GQA=8 circular-ring attention returning `[1, B, H_q * D]`.

    Permutation-invariant over circular ring slots `0 ..< ctx_len` (since every block query
    attends to all `ctx_len` context prefix keys). Eliminates full-ring `mx.concatenate` copies,
    uses `SPLITS = 4` for `ctx_len >= 512`, and clamps BF16->FP16 inputs on G13 via
    `half(clamp(v, -65504.0f, 65504.0f))`.
    """
    if (
        q.ndim != 4
        or ring_k.ndim != 4
        or ring_v.ndim != 4
        or blk_k.ndim != 4
        or blk_v.ndim != 4
        or int(q.shape[0]) != 1
    ):
        raise ValueError("dflash_ring_attn expects 4D inputs [1, H, T, D]")
    h_q = int(q.shape[1])
    blk_len = int(q.shape[2])
    d = int(q.shape[3])
    h_kv = int(ring_k.shape[1])
    cap = int(ring_k.shape[2])
    cl = int(ctx_len)

    if (
        h_kv <= 0
        or h_q <= 0
        or (h_q % h_kv) != 0
        or blk_len <= 0
        or cl < 0
        or cl > cap
        or tuple(int(s) for s in ring_k.shape) != (1, h_kv, cap, d)
        or tuple(int(s) for s in ring_v.shape) != (1, h_kv, cap, d)
        or tuple(int(s) for s in blk_k.shape) != (1, h_kv, blk_len, d)
        or tuple(int(s) for s in blk_v.shape) != (1, h_kv, blk_len, d)
    ):
        raise ValueError(
            f"dflash_ring_attn geometry mismatch: q={tuple(q.shape)}, ring={tuple(ring_k.shape)}, "
            f"blk={tuple(blk_k.shape)}, ctx_len={cl}"
        )

    dt = q.dtype
    if (
        ring_k.dtype != dt
        or ring_v.dtype != dt
        or blk_k.dtype != dt
        or blk_v.dtype != dt
    ):
        raise ValueError(
            f"dflash_ring_attn requires matching dtypes, got q={dt}, "
            f"ring=({ring_k.dtype}, {ring_v.dtype}), blk=({blk_k.dtype}, {blk_v.dtype})"
        )

    can_metal = (
        _can_use_metal()
        and d == 128
        and h_q == h_kv * 8
        and blk_len <= 16
        and cap > 0
        and dt in _SUPPORTED_FLOAT_DTYPES
    )
    if not can_metal:
        if cl > 0:
            ck = ring_k[:, :, :cl, :] if cl < cap else ring_k
            cv = ring_v[:, :, :cl, :] if cl < cap else ring_v
            k_full = mx.concatenate([ck, blk_k], axis=2)
            v_full = mx.concatenate([cv, blk_v], axis=2)
        else:
            k_full = blk_k
            v_full = blk_v
        mask = "causal" if is_causal else None
        attn = mx.fast.scaled_dot_product_attention(
            q, k_full, v_full, scale=float(scale), mask=mask
        )
        return attn.transpose(0, 2, 1, 3).reshape(1, blk_len, h_q * d)

    splits = 4 if cl >= 512 else 1
    params = mx.array([cl, cap, blk_len, 1 if is_causal else 0], dtype=mx.int32)
    scale_buf = mx.array([float(scale)], dtype=mx.float32)

    k_p1 = _get_ring_attn_p1_kernel(splits > 1)
    if splits == 1:
        return k_p1(
            inputs=[q, ring_k, ring_v, blk_k, blk_v, params, scale_buf],
            template=[("T", dt), ("SPLITS", 1), ("H_Q", h_q)],
            grid=(32, 2 * h_kv, blk_len),
            threadgroup=(32, 2, 1),
            output_shapes=[(1, blk_len, h_q * 128)],
            output_dtypes=[dt],
        )[0]

    part_o, part_m, part_l = k_p1(
        inputs=[q, ring_k, ring_v, blk_k, blk_v, params, scale_buf],
        template=[("T", dt), ("SPLITS", splits), ("H_Q", h_q)],
        grid=(32, 2 * h_kv, blk_len * splits),
        threadgroup=(32, 2, 1),
        output_shapes=[
            (h_q, blk_len, splits, 128),
            (h_q, blk_len, splits),
            (h_q, blk_len, splits),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    blk_len_buf = mx.array([blk_len], dtype=mx.int32)
    k_p2 = _get_ring_attn_p2_kernel()
    return k_p2(
        inputs=[part_o, part_m, part_l, blk_len_buf],
        template=[("T", dt), ("SPLITS", splits), ("H_Q", h_q)],
        grid=(32, h_q, blk_len),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, blk_len, h_q * 128)],
        output_dtypes=[dt],
    )[0]


# ==============================================================================
# 5. Fused Bilinear Transition Pair Scorer (`dflash_pair_from_cands`)
# ==============================================================================


@functools.lru_cache(maxsize=1)
def _get_pair_from_cands_kernel():
    """1-launch Metal bilinear pair scorer directly reading dense `[V, R]` codebooks."""
    source = r"""
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint idx = threadgroup_position_in_grid.y * 8u + sg;
        const uint total = uint(S * K * K);
        if (idx >= total) return;

        const uint c = idx % uint(K);
        const uint tmp = idx / uint(K);
        const uint p = tmp % uint(K);
        const uint s = tmp / uint(K);

        const ulong pid = (s == 0u)
            ? ulong(anchor_buf[0])
            : ulong(cand_ids[ulong(s - 1u) * ulong(K) + ulong(p)]);
        const ulong sid = ulong(cand_ids[ulong(s) * ulong(K) + ulong(c)]);
        const device T* pr = pred_cb + pid * ulong(R);
        const device T* sr = succ_cb + sid * ulong(R);
        const device T* hp = h_proj + ulong(s) * ulong(R);

        float acc = 0.0f;
        for (uint r = lane; r < uint(R); r += 32u) {
            const float scaled = float(T(float(pr[r]) * float(hp[r])));
            acc += scaled * float(sr[r]);
        }
        acc = metal::simd_sum(acc);
        if (lane == 0u) {
            out[idx] = acc;
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_dflash_pair_from_cands",
        input_names=["cand_ids", "anchor_buf", "h_proj", "pred_cb", "succ_cb"],
        output_names=["out"],
        source=source,
        header=_DFLASH_COMMON_HEADER,
        ensure_row_contiguous=True,
    )


def dflash_pair_from_cands(
    cand_ids: mx.array,
    h_proj: mx.array,
    pred_cb: mx.array,
    succ_cb: mx.array,
    anchor_id: int = 0,
) -> mx.array:
    """1-launch fused bilinear pair scorer avoiding 2x codebook gathers (`[S, K, K]` FP32).

    Args:
      cand_ids: `[S, K]` candidate vocabulary token IDs (`int32` or `uint32`).
      h_proj: `[S, R]` or `[1, S, R]` projected hidden features.
      pred_cb: `[V, R]` predecessor codebook.
      succ_cb: `[V, R]` successor codebook.
      anchor_id: Vocabulary ID of the block anchor token (predecessor for slot 0).
    """
    if cand_ids.ndim != 2:
        raise ValueError(f"dflash_pair_from_cands expects cand_ids [S, K], got {tuple(cand_ids.shape)}")
    s_dim = int(cand_ids.shape[0])
    k_dim = int(cand_ids.shape[1])
    if pred_cb.ndim != 2 or succ_cb.ndim != 2:
        raise ValueError(
            f"dflash_pair_from_cands expects 2D codebooks, got {tuple(pred_cb.shape)}, {tuple(succ_cb.shape)}"
        )
    vocab = int(pred_cb.shape[0])
    rank = int(pred_cb.shape[1])
    if tuple(int(x) for x in succ_cb.shape) != (vocab, rank):
        raise ValueError(
            f"succ_cb shape {tuple(succ_cb.shape)} != pred_cb shape {tuple(pred_cb.shape)}"
        )
    if h_proj.ndim == 3 and int(h_proj.shape[0]) == 1:
        hp = h_proj.reshape(int(h_proj.shape[1]), int(h_proj.shape[2]))
    elif h_proj.ndim == 2:
        hp = h_proj
    else:
        raise ValueError(f"dflash_pair_from_cands expects h_proj [S, R] or [1, S, R], got {tuple(h_proj.shape)}")
    if tuple(int(x) for x in hp.shape) != (s_dim, rank):
        raise ValueError(f"h_proj shape {tuple(hp.shape)} != ({s_dim}, {rank})")
    anc = int(anchor_id)
    if anc < 0 or anc >= vocab:
        raise ValueError(f"anchor_id {anc} out of range 0..<{vocab}")

    if s_dim == 0 or k_dim == 0:
        return mx.zeros((s_dim, k_dim, k_dim), dtype=mx.float32)

    cdt = pred_cb.dtype
    cids = cand_ids if cand_ids.dtype == mx.int32 else cand_ids.astype(mx.int32)
    hp_c = hp if hp.dtype == cdt else hp.astype(cdt)
    succ_c = succ_cb if succ_cb.dtype == cdt else succ_cb.astype(cdt)

    total = s_dim * k_dim * k_dim
    tgs = (total + 7) // 8
    can_metal = (
        _can_use_metal()
        and cdt in _SUPPORTED_FLOAT_DTYPES
        and tgs <= _MAX_GRID_Y
        and rank > 0
    )
    if not can_metal:
        anchor_row = mx.full((1, k_dim), anc, dtype=mx.int32)
        pred_t = mx.concatenate([anchor_row, cids[:-1]], axis=0) if s_dim > 1 else anchor_row
        preds = pred_cb[pred_t]
        succs = succ_c[cids]
        scaled = preds * hp_c.reshape(s_dim, 1, rank)
        return mx.matmul(scaled, succs.transpose(0, 2, 1)).astype(mx.float32)

    anchor_buf = mx.array([anc], dtype=mx.int32)
    kernel = _get_pair_from_cands_kernel()
    return kernel(
        inputs=[cids, anchor_buf, hp_c, pred_cb, succ_c],
        template=[("T", cdt), ("S", s_dim), ("K", k_dim), ("R", rank)],
        grid=(32, tgs * 8, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[(s_dim, k_dim, k_dim)],
        output_dtypes=[mx.float32],
    )[0]


# ==============================================================================
# 6. Fused SwiGLU Split (`dflash_swiglu_split`)
# ==============================================================================


@functools.lru_cache(maxsize=1)
def _get_swiglu_split_kernel():
    """1-launch Metal split + numerically stable `SiLU(gate) * up`."""
    source = r"""
        const uint row = threadgroup_position_in_grid.y;
        const uint idx = threadgroup_position_in_grid.x * 256u + thread_index_in_threadgroup;
        if (idx >= uint(HALF)) return;
        const ulong base = ulong(row) * ulong(HALF * 2);
        const float g = float(gate_up[base + ulong(idx)]);
        const float u = float(gate_up[base + ulong(HALF) + ulong(idx)]);
        const float silu = g * dflash_sigmoid_f32(g);
        out[ulong(row) * ulong(HALF) + ulong(idx)] = T(silu * u);
    """
    return mx.fast.metal_kernel(
        name="coastline_dflash_swiglu_split",
        input_names=["gate_up"],
        output_names=["out"],
        source=source,
        header=_DFLASH_COMMON_HEADER,
        ensure_row_contiguous=True,
    )


def dflash_swiglu_split(gate_up: mx.array) -> mx.array:
    """1-launch fused split + `SiLU(gate) * up` over trailing `2 * I` axis."""
    if gate_up.ndim < 1:
        raise ValueError("dflash_swiglu_split requires an array with ndim >= 1")
    last_dim = int(gate_up.shape[-1])
    if last_dim <= 0 or (last_dim % 2) != 0:
        raise ValueError(f"dflash_swiglu_split requires positive even last dim, got {last_dim}")
    half = last_dim // 2
    out_shape = (*tuple(int(s) for s in gate_up.shape[:-1]), half)
    n_rows = 1
    for s in out_shape[:-1]:
        n_rows *= s
    if n_rows == 0:
        return mx.zeros(out_shape, dtype=gate_up.dtype)

    can_metal = (
        _can_use_metal()
        and gate_up.dtype in _SUPPORTED_FLOAT_DTYPES
        and n_rows <= _MAX_GRID_Y
    )
    if not can_metal:
        gate, up = mx.split(gate_up, 2, axis=-1)
        return nn.silu(gate) * up

    grid_x = ((half + 255) // 256) * 256
    kernel = _get_swiglu_split_kernel()
    return kernel(
        inputs=[gate_up],
        template=[("T", gate_up.dtype), ("HALF", half)],
        grid=(grid_x, n_rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[gate_up.dtype],
    )[0]


__all__ = [
    "dflash_fused_kernels_enabled",
    "dflash_grouped_conv_packed",
    "dflash_qkv_prep",
    "dflash_ctx_kv_prep",
    "dflash_ring_attn",
    "dflash_pair_from_cands",
    "dflash_swiglu_split",
]
