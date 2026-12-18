"""Block-H64 TurboQuant 4-bit KV cache (`TQ4KVCache`) and fused Hadamard-domain Metal attention.

Implements Block-H64 TurboQuant 4-bit KV compression (arXiv:2504.19874, 4.25 bits/dim,
3.765x smaller than BF16 KV) with exact 16-level N(0, 1) Lloyd-Max centroids
(MSE = 0.009501, SNR = 20.222 dB), deterministic Rademacher sign hash, and involutory
orthonormal 64-dim Walsh-Hadamard transform (H_64) in 5 `simd_shuffle_xor` steps:

  - `tq4_pack`:   `[..., D]` (BF16/FP16/FP32, `D % 64 == 0`) -> `(codes [..., D//2] uint8, scales [..., D//64] fp16)`
  - `tq4_unpack`: `(codes, scales)` -> `[..., D]` (BF16/FP16/FP32)
  - `tq4_qsa_attention`: Fused GQA-8 Hadamard-domain online-softmax Metal attention
    directly over 4-bit nibble codes (transforms Q ONCE via H_64, zero inverse FWHT in
    the inner loop, supports causal dense + sparse QSA `top_blocks` + multi-split P1/P2)
  - `TQ4KVCache`: Drop-in `KVCache`-compatible compressed KV cache for Qwen4 QSA layers
"""

from __future__ import annotations

import functools
import os
from typing import Any, Dict, Optional, Tuple

import mlx.core as mx
from mlx_lm.models.base import create_causal_mask

from coastline_mlx._device import resolve_g13_bool_flag

__all__ = [
    "TQ4KVCache",
    "qwen4_qsa_force_fused_enabled",
    "tq4_fast_attn_enabled",
    "tq4_packed_prefill_enabled",
    "_sdpa_prefill_maybe_fused",
    "tq4_pack",
    "tq4_unpack",
    "tq4_qsa_attention",
]


def _parse_bool_env(env_name: str, default: bool = True) -> bool:
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in ("", "auto"):
        return default
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"Invalid {env_name}={raw!r}; expected auto, 1/0, true/false, yes/no, or on/off."
    )


def tq4_fast_attn_enabled() -> bool:
    """Return True unless explicitly disabled via `COASTLINE_TQ4_FAST_ATTN=0`.

    Enables 4-block (16-token) staged loading, coalesced `uint4`/`uint` TG copies,
    `metal::fast::exp2`, higher decode `SPLITS=16`, and fused `output * sigmoid(gate)`.
    """
    return _parse_bool_env("COASTLINE_TQ4_FAST_ATTN", default=True)


def tq4_packed_prefill_enabled() -> bool:
    """Return True unless explicitly disabled via `COASTLINE_TQ4_PACKED_PREFILL=0`.

    Lifts the `L <= 8` restriction on short multi-turn TQ4 continuations (`9 <= L <= 64`,
    `past_len > 0`) when `top_blocks` is provided or dense `128 <= kL <= 2048`. Larger
    prefill chunks (`L > 64`, e.g. `512..1024`) stay on dequant + Steel MMA FlashAttention
    (+15.6% faster at 4K prefill on M1 Pro G13).
    """
    return _parse_bool_env("COASTLINE_TQ4_PACKED_PREFILL", default=True)


def _resolve_tq4_decode_splits(n_iter_est: int) -> int:
    """Resolve `L_q == 1` split count (default `16` for `n_iter >= 128`, optional `COASTLINE_TQ4_DECODE_SPLITS`)."""
    raw = os.environ.get("COASTLINE_TQ4_DECODE_SPLITS")
    if raw is not None and raw.strip():
        val = int(raw.strip())
        if val not in (1, 2, 4, 8, 16, 32):
            raise ValueError(
                f"Invalid COASTLINE_TQ4_DECODE_SPLITS={raw!r}; expected one of 1, 2, 4, 8, 16, 32."
            )
        return val if n_iter_est >= val else (1 if n_iter_est < 32 else 4)
    if n_iter_est < 32:
        return 1
    if n_iter_est < 64:
        return 4
    if n_iter_est < 128:
        return 8
    return 16


def qwen4_qsa_force_fused_enabled() -> bool:
    """Return True when `COASTLINE_QWEN4_QSA_FORCE_FUSED=1` (opt-in; default False until A/B benchmarked)."""
    return resolve_g13_bool_flag("COASTLINE_QWEN4_QSA_FORCE_FUSED", default_on_g13=False)


def _sdpa_prefill_maybe_fused(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    mask: Optional[Any] = None,
) -> mx.array:
    """Run MLX SDPA, passing `force_fused=True` on prefill (`L_q > 8`) when `COASTLINE_QWEN4_QSA_FORCE_FUSED=1`.

    Avoids MLX's `[1, 16, 1024, N]` dense score materialization for `head_dim=256` when supported,
    with safe fallback to standard SDPA if the installed MLX rejects `force_fused` or the mask shape.
    """
    if int(q.shape[2]) > 8 and qwen4_qsa_force_fused_enabled():
        try:
            return mx.fast.scaled_dot_product_attention(
                q, k, v, scale=scale, mask=mask, force_fused=True
            )
        except (TypeError, ValueError, RuntimeError):
            pass
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


# ==============================================================================
# Shared Metal Helpers (Exact Lloyd-Max Centroids + Rademacher Hash + FWHT-64)
# ==============================================================================

_TQ4_HEADER = r"""
#ifndef M_LOG2E_F
#define M_LOG2E_F 1.4426950408889634f
#endif

constant float kTq4Centroids[16] = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
};

inline float tq4_sigmoid_f32(float x) {
  const float y = 1.0f / (1.0f + metal::precise::exp(metal::fabs(x)));
  return (x < 0.0f) ? y : (1.0f - y);
}

inline uint8_t tq4_quantize(float w) {
  const float a = metal::abs(w);
  const uint mag = uint(a >= 0.2582217f) + uint(a >= 0.5224037f) + uint(a >= 0.7995498f)
                 + uint(a >= 1.0992858f) + uint(a >= 1.4371388f) + uint(a >= 1.8435318f)
                 + uint(a >= 2.4008034f);
  return uint8_t((w >= 0.0f) ? (8u + mag) : (7u - mag));
}

inline float tq4_sign(uint idx) {
  uint h = idx * 0x9E3779B9u + 0x7F4A7C15u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  return ((h & 1u) != 0u) ? 1.0f : -1.0f;
}

// Orthonormal involutory 64-dim Walsh-Hadamard transform across 32 lanes (2 elems/lane).
inline void tq4_fwht64(thread float& a, thread float& b, uint lane) {
  const float t0 = a + b;
  const float t1 = a - b;
  a = t0;
  b = t1;
  for (ushort s = 1; s <= 16; s <<= 1) {
    const float oa = metal::simd_shuffle_xor(a, s);
    const float ob = metal::simd_shuffle_xor(b, s);
    const bool hi = (lane & uint(s)) != 0u;
    a = hi ? (oa - a) : (a + oa);
    b = hi ? (ob - b) : (b + ob);
  }
  a *= 0.125f;
  b *= 0.125f;
}
"""


# ==============================================================================
# 1. Block-H64 TQ4 Pack & Unpack Kernels
# ==============================================================================

_TQ4_PACK_SRC = r"""
  const uint blk_id = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint total_blks = uint(params[0]);
  const uint blks_per_vec = uint(params[1]);
  const uint blk_offset = uint(params[2]);
  if (blk_id >= total_blks) return;

  const size_t base = size_t(blk_id) * 64u + size_t(lane) * 2u;
  float a = float(x[base]);
  float b = float(x[base + 1u]);
  const float ss = metal::simd_sum(a * a + b * b);
  const float sigma = metal::sqrt(ss / 64.0f) + 1e-8f;
  const half s_f16 = half(sigma);
  const float inv_s = 1.0f / metal::max(float(s_f16), 1e-6f);

  const uint local_blk = (blk_id % blks_per_vec) + blk_offset;
  const uint g0 = local_blk * 64u + lane * 2u;
  a = a * inv_s * tq4_sign(g0);
  b = b * inv_s * tq4_sign(g0 + 1u);
  tq4_fwht64(a, b, lane);

  const uint8_t c0 = tq4_quantize(a);
  const uint8_t c1 = tq4_quantize(b);
  codes[size_t(blk_id) * 32u + size_t(lane)] = uint8_t(c0 | (c1 << 4));
  if (lane == 0u) scales[size_t(blk_id)] = s_f16;
"""

_TQ4_UNPACK_SRC = r"""
  const uint blk_id = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint total_blks = uint(params[0]);
  const uint blks_per_vec = uint(params[1]);
  const uint blk_offset = uint(params[2]);
  if (blk_id >= total_blks) return;

  const uint8_t packed = codes[size_t(blk_id) * 32u + size_t(lane)];
  const float s = float(scales[size_t(blk_id)]);
  float a = kTq4Centroids[packed & 0x0Fu] * s;
  float b = kTq4Centroids[packed >> 4] * s;
  tq4_fwht64(a, b, lane);

  const uint local_blk = (blk_id % blks_per_vec) + blk_offset;
  const uint g0 = local_blk * 64u + lane * 2u;
  const size_t base = size_t(blk_id) * 64u + size_t(lane) * 2u;
  out[base] = static_cast<T>(a * tq4_sign(g0));
  out[base + 1u] = static_cast<T>(b * tq4_sign(g0 + 1u));
"""


@functools.lru_cache(maxsize=None)
def _get_tq4_pack_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_tq4_pack",
        input_names=["x", "params"],
        output_names=["codes", "scales"],
        source=_TQ4_PACK_SRC,
        header=_TQ4_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_tq4_unpack_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_tq4_unpack",
        input_names=["codes", "scales", "params"],
        output_names=["out"],
        source=_TQ4_UNPACK_SRC,
        header=_TQ4_HEADER,
        ensure_row_contiguous=True,
    )


def tq4_pack(x: mx.array, block_offset: int = 0) -> Tuple[mx.array, mx.array]:
    """Pack `[..., D]` (`D % 64 == 0`, BF16/FP16/FP32) into Block-H64 TQ4 `(codes, scales)`.

    Returns:
      - `codes`:  `[..., D // 2]` uint8 (2x 4-bit Lloyd-Max indices packed per byte)
      - `scales`: `[..., D // 64]` float16 (per-64-dim empirical RMS scale)
    """
    if x.ndim == 0:
        raise ValueError("tq4_pack expects at least a 1D tensor")
    d = int(x.shape[-1])
    if d <= 0 or d % 64 != 0:
        raise ValueError(f"tq4_pack requires last dim > 0 and divisible by 64, got {d}")
    if x.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        raise ValueError(f"tq4_pack expects BF16/FP16/FP32 input, got {x.dtype}")
    blk_off = int(block_offset)
    if blk_off < 0:
        raise ValueError(f"tq4_pack requires block_offset >= 0, got {blk_off}")

    x = mx.contiguous(x)
    blks_per_vec = d // 64
    total_blks = int(x.size) // 64
    lead_shape = tuple(int(s) for s in x.shape[:-1])
    code_shape = (*lead_shape, d // 2)
    scale_shape = (*lead_shape, blks_per_vec)

    if total_blks == 0:
        return (
            mx.zeros(code_shape, dtype=mx.uint8),
            mx.zeros(scale_shape, dtype=mx.float16),
        )

    params = _get_i32_params(total_blks, blks_per_vec, blk_off)
    n_tgs = max(1, (total_blks + 3) // 4)
    k = _get_tq4_pack_kernel()
    codes, scales = k(
        inputs=[x, params],
        output_shapes=[code_shape, scale_shape],
        output_dtypes=[mx.uint8, mx.float16],
        grid=(32, n_tgs * 4, 1),
        threadgroup=(32, 4, 1),
    )
    return codes, scales


def tq4_unpack(
    codes: mx.array,
    scales: mx.array,
    block_offset: int = 0,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Unpack Block-H64 TQ4 `(codes [..., D//2] uint8, scales [..., D//64] fp16)` to `[..., D]`."""
    if codes.ndim == 0 or scales.ndim != codes.ndim:
        raise ValueError(f"tq4_unpack shape mismatch: codes={codes.shape}, scales={scales.shape}")
    if codes.dtype != mx.uint8:
        raise ValueError(f"tq4_unpack expects uint8 codes, got {codes.dtype}")
    if scales.dtype != mx.float16:
        raise ValueError(f"tq4_unpack expects float16 scales, got {scales.dtype}")
    if out_dtype not in (mx.bfloat16, mx.float16, mx.float32):
        raise ValueError(f"tq4_unpack expects BF16/FP16/FP32 out_dtype, got {out_dtype}")

    c_dim = int(codes.shape[-1])
    d = c_dim * 2
    if d <= 0 or d % 64 != 0:
        raise ValueError(f"tq4_unpack requires unpacked dim divisible by 64, got {d}")
    blks_per_vec = d // 64
    lead_shape = tuple(int(s) for s in codes.shape[:-1])
    expected_scale_shape = (*lead_shape, blks_per_vec)
    if tuple(int(s) for s in scales.shape) != expected_scale_shape:
        raise ValueError(
            f"tq4_unpack scales shape {scales.shape} does not match expected {expected_scale_shape}"
        )
    blk_off = int(block_offset)
    if blk_off < 0:
        raise ValueError(f"tq4_unpack requires block_offset >= 0, got {blk_off}")

    out_shape = (*lead_shape, d)
    total_blks = int(scales.size)
    if total_blks == 0:
        return mx.zeros(out_shape, dtype=out_dtype)

    codes = mx.contiguous(codes)
    scales = mx.contiguous(scales)
    params = _get_i32_params(total_blks, blks_per_vec, blk_off)
    n_tgs = max(1, (total_blks + 3) // 4)
    k = _get_tq4_unpack_kernel()
    return k(
        inputs=[codes, scales, params],
        template=[("T", out_dtype)],
        output_shapes=[out_shape],
        output_dtypes=[out_dtype],
        grid=(32, n_tgs * 4, 1),
        threadgroup=(32, 4, 1),
    )[0]


# ==============================================================================
# 2. Fused Hadamard-Domain GQA-8 TQ4 Attention Kernels (Pass 1 + Pass 2)
# ==============================================================================

# Pass 1 (or single-pass when SPLITS == 1):
# Transforms Q ONCE via H_64, then computes K dot products & V accumulation directly on
# 4-bit nibble codes using threadgroup float cb[16] with ZERO inverse FWHT in the inner loop.
# Runtime params = [l_q, k_cap, k_sel, past_len]; scale_arr = [scale].
_TQ4_ATTN_P1_SRC = r"""
  constexpr int GQA = 8;
  constexpr int NB = D / 64;
  constexpr int C_TOK = D / 2;
  const uint l_q = uint(params[0]);
  const uint k_cap = uint(params[1]);
  const int k_sel = params[2];
  const int past_len = params[3];
  const float scale = scale_arr[0];
  const uint kv_h = threadgroup_position_in_grid.y;
  const uint q_sp = threadgroup_position_in_grid.z;
  const uint q_idx = q_sp / uint(SPLITS);
  const uint sp = q_sp % uint(SPLITS);
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint q_h = kv_h * uint(GQA) + sg;

  threadgroup float cb[16];
  threadgroup uint8_t kc[COMPRESS * C_TOK];
  threadgroup uint8_t vc[COMPRESS * C_TOK];
  threadgroup half ks[COMPRESS * NB];
  threadgroup half vs[COMPRESS * NB];
  if (tid < 16u) cb[tid] = kTq4Centroids[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Load query and apply Rademacher signs + orthonormal H_64 ONCE per query.
  const device T* qp = q + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D);
  float qa[NB];
  float qb[NB];
  float acca[NB];
  float accb[NB];
  for (int b = 0; b < NB; ++b) {
    const uint g0 = uint(b) * 64u + lane * 2u;
    qa[b] = float(qp[g0]) * tq4_sign(g0);
    qb[b] = float(qp[g0 + 1u]) * tq4_sign(g0 + 1u);
    tq4_fwht64(qa[b], qb[b], lane);
    acca[b] = 0.0f;
    accb[b] = 0.0f;
  }
  float m = -INFINITY;
  float l = 0.0f;

  const device uint8_t* kc_head = k_codes + size_t(kv_h) * size_t(k_cap) * size_t(C_TOK);
  const device half* ks_head = k_scales + size_t(kv_h) * size_t(k_cap) * size_t(NB);
  const device uint8_t* vc_head = v_codes + size_t(kv_h) * size_t(k_cap) * size_t(C_TOK);
  const device half* vs_head = v_scales + size_t(kv_h) * size_t(k_cap) * size_t(NB);
  const size_t blk_base = size_t(q_idx) * size_t(k_sel);

  // Exact causal boundary for query `q_idx`:
  //   complete blocks: [0 .. complete_blks), strictly disjoint from incomplete tail
  //   incomplete tail: [complete_blks * COMPRESS .. q_end)
  const int q_end = past_len + int(q_idx) + 1;
  const int complete_blks = q_end / COMPRESS;
  const int n_iter = (HAS_SPARSE == 1) ? k_sel : complete_blks;
  const int b_start = (int(sp) * n_iter) / SPLITS;
  const int b_end = ((int(sp) + 1) * n_iter) / SPLITS;

  for (int bi = b_start; bi < b_end; ++bi) {
    const int blk = (HAS_SPARSE == 1) ? top_blocks[blk_base + size_t(bi)] : bi;
    // Skip invalid (-1) sentinels AND any block >= complete_blks (future blocks or
    // the query's own incomplete partial block, which is handled once in the tail).
    if (blk < 0 || blk >= complete_blks) continue;

    for (uint idx = tid; idx < uint(COMPRESS * C_TOK); idx += 256u) {
      const uint lt = idx / uint(C_TOK);
      const uint lo = idx % uint(C_TOK);
      const size_t tok_pos = size_t(blk) * size_t(COMPRESS) + size_t(lt);
      kc[idx] = kc_head[tok_pos * size_t(C_TOK) + size_t(lo)];
      vc[idx] = vc_head[tok_pos * size_t(C_TOK) + size_t(lo)];
    }
    for (uint idx = tid; idx < uint(COMPRESS * NB); idx += 256u) {
      const size_t st = size_t(blk) * size_t(COMPRESS) + size_t(idx / uint(NB));
      const size_t sb = size_t(idx % uint(NB));
      ks[idx] = ks_head[st * size_t(NB) + sb];
      vs[idx] = vs_head[st * size_t(NB) + sb];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < COMPRESS; ++t) {
      float dot = 0.0f;
      for (int b = 0; b < NB; ++b) {
        const uint8_t bk = kc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
        const float sk = float(ks[size_t(t) * size_t(NB) + size_t(b)]);
        dot += (qa[b] * cb[bk & 0x0Fu] + qb[b] * cb[bk >> 4]) * sk;
      }
      dot = metal::simd_sum(dot) * scale;
      const float new_m = metal::max(m, dot);
      const float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - new_m);
      const float p = metal::exp(dot - new_m);
      l = l * alpha + p;
      m = new_m;
      for (int b = 0; b < NB; ++b) {
        const uint8_t bv = vc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
        const float ps = p * float(vs[size_t(t) * size_t(NB) + size_t(b)]);
        acca[b] = acca[b] * alpha + ps * cb[bv & 0x0Fu];
        accb[b] = accb[b] * alpha + ps * cb[bv >> 4];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Last split handles the exact causal incomplete tail [complete_blks * COMPRESS .. q_end).
  if (int(sp) == SPLITS - 1) {
    const int tail_start = complete_blks * COMPRESS;
    const int tail_len = q_end - tail_start;
    if (tail_len > 0) {
      for (uint idx = tid; idx < uint(tail_len * C_TOK); idx += 256u) {
        const uint lt = idx / uint(C_TOK);
        const uint lo = idx % uint(C_TOK);
        const size_t tok_pos = size_t(tail_start) + size_t(lt);
        kc[idx] = kc_head[tok_pos * size_t(C_TOK) + size_t(lo)];
        vc[idx] = vc_head[tok_pos * size_t(C_TOK) + size_t(lo)];
      }
      for (uint idx = tid; idx < uint(tail_len * NB); idx += 256u) {
        const size_t st = size_t(tail_start) + size_t(idx / uint(NB));
        const size_t sb = size_t(idx % uint(NB));
        ks[idx] = ks_head[st * size_t(NB) + sb];
        vs[idx] = vs_head[st * size_t(NB) + sb];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int t = 0; t < tail_len; ++t) {
        float dot = 0.0f;
        for (int b = 0; b < NB; ++b) {
          const uint8_t bk = kc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
          const float sk = float(ks[size_t(t) * size_t(NB) + size_t(b)]);
          dot += (qa[b] * cb[bk & 0x0Fu] + qb[b] * cb[bk >> 4]) * sk;
        }
        dot = metal::simd_sum(dot) * scale;
        const float new_m = metal::max(m, dot);
        const float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - new_m);
        const float p = metal::exp(dot - new_m);
        l = l * alpha + p;
        m = new_m;
        for (int b = 0; b < NB; ++b) {
          const uint8_t bv = vc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
          const float ps = p * float(vs[size_t(t) * size_t(NB) + size_t(b)]);
          acca[b] = acca[b] * alpha + ps * cb[bv & 0x0Fu];
          accb[b] = accb[b] * alpha + ps * cb[bv >> 4];
        }
      }
    }
  }

  if (SPLITS == 1) {
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device T* op = out_direct + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D);
    for (int b = 0; b < NB; ++b) {
      float a = acca[b] * inv_l;
      float bv = accb[b] * inv_l;
      tq4_fwht64(a, bv, lane);
      const uint g0 = uint(b) * 64u + lane * 2u;
      op[g0] = static_cast<T>(a * tq4_sign(g0));
      op[g0 + 1u] = static_cast<T>(bv * tq4_sign(g0 + 1u));
    }
  } else {
    const size_t slot = (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(SPLITS) + size_t(sp);
    device float* po = part_o + slot * size_t(D);
    for (int b = 0; b < NB; ++b) {
      const uint g0 = uint(b) * 64u + lane * 2u;
      po[g0] = acca[b];
      po[g0 + 1u] = accb[b];
    }
    if (lane == 0u) {
      part_m[slot] = m;
      part_l[slot] = l;
    }
  }
"""

# Pass 2: Combines splits in the Hadamard domain and applies ONE inverse H_64 + Rademacher signs.
# 1 TG per (q_h, q_idx) with NB simdgroups (1 simdgroup per 64-dim block).
_TQ4_ATTN_P2_SRC = r"""
  const uint q_h = threadgroup_position_in_grid.y;
  const uint q_idx = threadgroup_position_in_grid.z;
  const uint b = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint l_q = uint(params[0]);
  const size_t base = (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(SPLITS);
  const uint g0 = b * 64u + lane * 2u;

  float g_max = -INFINITY;
  for (int sp = 0; sp < SPLITS; ++sp) {
    float mv = part_m[base + size_t(sp)];
    if (mv > g_max) g_max = mv;
  }
  float g_l = 0.0f;
  float ga = 0.0f;
  float gb = 0.0f;
  for (int sp = 0; sp < SPLITS; ++sp) {
    float lv = part_l[base + size_t(sp)];
    if (lv <= 0.0f) continue;
    float w = metal::exp(part_m[base + size_t(sp)] - g_max);
    g_l += w * lv;
    const size_t off = (base + size_t(sp)) * size_t(D) + size_t(g0);
    ga += w * part_o[off];
    gb += w * part_o[off + 1u];
  }
  const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  ga *= inv_l;
  gb *= inv_l;
  tq4_fwht64(ga, gb, lane);
  device T* op = out + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D);
  op[g0] = static_cast<T>(ga * tq4_sign(g0));
  op[g0 + 1u] = static_cast<T>(gb * tq4_sign(g0 + 1u));
"""


@functools.lru_cache(maxsize=None)
def _get_tq4_attn_p1_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_tq4_attn_p1",
        input_names=[
            "q",
            "k_codes",
            "k_scales",
            "v_codes",
            "v_scales",
            "top_blocks",
            "params",
            "scale_arr",
        ],
        output_names=["out_direct", "part_o", "part_m", "part_l"],
        source=_TQ4_ATTN_P1_SRC,
        header=_TQ4_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_tq4_attn_p2_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_tq4_attn_p2",
        input_names=["part_o", "part_m", "part_l", "params"],
        output_names=["out"],
        source=_TQ4_ATTN_P2_SRC,
        header=_TQ4_HEADER,
        ensure_row_contiguous=True,
    )


# Fast Pass 1 (COASTLINE_TQ4_FAST_ATTN=1):
# 4-block (16-token) staged loading (4.4 KB TG SRAM <= 8 KB on G13, 4x fewer barriers),
# coalesced 128-bit `uint4` / 32-bit `uint` TG loads, `metal::fast::exp2` with
# `scale * M_LOG2E_F`, and optional fused `output * sigmoid(gate)` epilogue writing
# contiguous `[1, L_q, H_q * D]` directly when `HAS_GATE == 1`.
_TQ4_ATTN_P1_FAST_SRC = r"""
  constexpr int GQA = 8;
  constexpr int NB = D / 64;
  constexpr int C_TOK = D / 2;
  constexpr int U4_PER_TOK = C_TOK / 16;
  constexpr int U32_PER_TOK = C_TOK / 4;
  constexpr int STAGE_TOKS = STAGE_BLKS * COMPRESS;

  const uint l_q = uint(params[0]);
  const uint k_cap = uint(params[1]);
  const int k_sel = params[2];
  const int past_len = params[3];
  const float scale_log2 = scale_arr[0] * M_LOG2E_F;
  const uint kv_h = threadgroup_position_in_grid.y;
  const uint q_sp = threadgroup_position_in_grid.z;
  const uint q_idx = q_sp / uint(SPLITS);
  const uint sp = q_sp % uint(SPLITS);
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint q_h = kv_h * uint(GQA) + sg;

  // 16-byte aligned TG staging: for D=256, COMPRESS=4, STAGE_BLKS=4 (16 tokens):
  //   cb: 64 B, kc_u4: 2048 B, vc_u4: 2048 B, ks: 128 B, vs: 128 B => 4,416 B (4.31 KB).
  threadgroup float cb[16];
  threadgroup uint4 kc_u4[STAGE_TOKS * U4_PER_TOK];
  threadgroup uint4 vc_u4[STAGE_TOKS * U4_PER_TOK];
  threadgroup half ks[STAGE_TOKS * NB];
  threadgroup half vs[STAGE_TOKS * NB];
  threadgroup uint* kc_u32 = reinterpret_cast<threadgroup uint*>(kc_u4);
  threadgroup uint* vc_u32 = reinterpret_cast<threadgroup uint*>(vc_u4);
  threadgroup uint8_t* kc = reinterpret_cast<threadgroup uint8_t*>(kc_u4);
  threadgroup uint8_t* vc = reinterpret_cast<threadgroup uint8_t*>(vc_u4);

  if (tid < 16u) cb[tid] = kTq4Centroids[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Load query and apply Rademacher signs + orthonormal H_64 ONCE per query.
  const device T* qp = q + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D);
  float qa[NB];
  float qb[NB];
  float acca[NB];
  float accb[NB];
  MLX_MTL_PRAGMA_UNROLL
  for (int b = 0; b < NB; ++b) {
    const uint g0 = uint(b) * 64u + lane * 2u;
    qa[b] = float(qp[g0]) * tq4_sign(g0);
    qb[b] = float(qp[g0 + 1u]) * tq4_sign(g0 + 1u);
    tq4_fwht64(qa[b], qb[b], lane);
    acca[b] = 0.0f;
    accb[b] = 0.0f;
  }
  float m = -INFINITY;
  float l = 0.0f;

  const device uint8_t* kc_head = k_codes + size_t(kv_h) * size_t(k_cap) * size_t(C_TOK);
  const device half* ks_head = k_scales + size_t(kv_h) * size_t(k_cap) * size_t(NB);
  const device uint8_t* vc_head = v_codes + size_t(kv_h) * size_t(k_cap) * size_t(C_TOK);
  const device half* vs_head = v_scales + size_t(kv_h) * size_t(k_cap) * size_t(NB);
  const bool kv_u4_ok =
      ((reinterpret_cast<ulong>(kc_head) & 15ul) == 0ul)
      && ((reinterpret_cast<ulong>(vc_head) & 15ul) == 0ul);
  const bool kv_u32_ok =
      ((reinterpret_cast<ulong>(kc_head) & 3ul) == 0ul)
      && ((reinterpret_cast<ulong>(vc_head) & 3ul) == 0ul);
  const size_t blk_base = size_t(q_idx) * size_t(k_sel);

  // Exact causal boundary for query `q_idx`:
  //   complete blocks: [0 .. complete_blks), strictly disjoint from incomplete tail
  //   incomplete tail: [complete_blks * COMPRESS .. q_end)
  const int q_end = past_len + int(q_idx) + 1;
  const int complete_blks = q_end / COMPRESS;
  const int n_iter = (HAS_SPARSE == 1) ? k_sel : complete_blks;
  const int b_start = (int(sp) * n_iter) / SPLITS;
  const int b_end = ((int(sp) + 1) * n_iter) / SPLITS;

  for (int bi = b_start; bi < b_end; bi += STAGE_BLKS) {
    int valid_blk[STAGE_BLKS];
    int n_staged = 0;
    for (int sb = 0; sb < STAGE_BLKS; ++sb) {
      const int cur_bi = bi + sb;
      if (cur_bi >= b_end) break;
      const int blk = (HAS_SPARSE == 1) ? top_blocks[blk_base + size_t(cur_bi)] : cur_bi;
      if (blk >= 0 && blk < complete_blks) {
        valid_blk[n_staged++] = blk;
      }
    }
    if (n_staged == 0) continue;
    const int n_toks = n_staged * COMPRESS;

    if (kv_u4_ok) {
      const uint total_u4 = uint(n_toks) * uint(U4_PER_TOK);
      for (uint idx = tid; idx < 2u * total_u4; idx += 256u) {
        const bool is_v = idx >= total_u4;
        const uint local_idx = is_v ? (idx - total_u4) : idx;
        const uint tok_i = local_idx / uint(U4_PER_TOK);
        const uint w4 = local_idx % uint(U4_PER_TOK);
        const uint sb = tok_i / uint(COMPRESS);
        const uint lt = tok_i % uint(COMPRESS);
        const size_t tok_pos = size_t(valid_blk[sb]) * size_t(COMPRESS) + size_t(lt);
        const device uint4* src_u4 = reinterpret_cast<const device uint4*>(
            (is_v ? vc_head : kc_head) + tok_pos * size_t(C_TOK));
        if (is_v) {
          vc_u4[local_idx] = src_u4[w4];
        } else {
          kc_u4[local_idx] = src_u4[w4];
        }
      }
    } else if (kv_u32_ok) {
      const uint total_u32 = uint(n_toks) * uint(U32_PER_TOK);
      for (uint idx = tid; idx < total_u32; idx += 256u) {
        const uint tok_i = idx / uint(U32_PER_TOK);
        const uint w1 = idx % uint(U32_PER_TOK);
        const uint sb = tok_i / uint(COMPRESS);
        const uint lt = tok_i % uint(COMPRESS);
        const size_t tok_pos = size_t(valid_blk[sb]) * size_t(COMPRESS) + size_t(lt);
        kc_u32[idx] = reinterpret_cast<const device uint*>(kc_head + tok_pos * size_t(C_TOK))[w1];
        vc_u32[idx] = reinterpret_cast<const device uint*>(vc_head + tok_pos * size_t(C_TOK))[w1];
      }
    } else {
      const uint total_bytes = uint(n_toks) * uint(C_TOK);
      for (uint idx = tid; idx < total_bytes; idx += 256u) {
        const uint tok_i = idx / uint(C_TOK);
        const uint lo = idx % uint(C_TOK);
        const uint sb = tok_i / uint(COMPRESS);
        const uint lt = tok_i % uint(COMPRESS);
        const size_t tok_pos = size_t(valid_blk[sb]) * size_t(COMPRESS) + size_t(lt);
        kc[idx] = kc_head[tok_pos * size_t(C_TOK) + size_t(lo)];
        vc[idx] = vc_head[tok_pos * size_t(C_TOK) + size_t(lo)];
      }
    }
    const uint total_scales = uint(n_toks) * uint(NB);
    for (uint idx = tid; idx < total_scales; idx += 256u) {
      const uint tok_i = idx / uint(NB);
      const uint sb_dim = idx % uint(NB);
      const uint sb = tok_i / uint(COMPRESS);
      const uint lt = tok_i % uint(COMPRESS);
      const size_t tok_pos = size_t(valid_blk[sb]) * size_t(COMPRESS) + size_t(lt);
      ks[idx] = ks_head[tok_pos * size_t(NB) + size_t(sb_dim)];
      vs[idx] = vs_head[tok_pos * size_t(NB) + size_t(sb_dim)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < n_toks; ++t) {
      float dot = 0.0f;
      MLX_MTL_PRAGMA_UNROLL
      for (int b = 0; b < NB; ++b) {
        const uint8_t bk = kc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
        const float sk = float(ks[size_t(t) * size_t(NB) + size_t(b)]);
        dot = metal::fma(metal::fma(qa[b], cb[bk & 0x0Fu], qb[b] * cb[bk >> 4]), sk, dot);
      }
      dot = metal::simd_sum(dot) * scale_log2;
      const float new_m = metal::max(m, dot);
      const float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - new_m);
      const float p = metal::fast::exp2(dot - new_m);
      l = l * alpha + p;
      m = new_m;
      MLX_MTL_PRAGMA_UNROLL
      for (int b = 0; b < NB; ++b) {
        const uint8_t bv = vc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
        const float ps = p * float(vs[size_t(t) * size_t(NB) + size_t(b)]);
        acca[b] = metal::fma(acca[b], alpha, ps * cb[bv & 0x0Fu]);
        accb[b] = metal::fma(accb[b], alpha, ps * cb[bv >> 4]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Last split handles the exact causal incomplete tail [complete_blks * COMPRESS .. q_end).
  if (int(sp) == SPLITS - 1) {
    const int tail_start = complete_blks * COMPRESS;
    const int tail_len = q_end - tail_start;
    if (tail_len > 0) {
      if (kv_u4_ok) {
        const uint total_u4 = uint(tail_len) * uint(U4_PER_TOK);
        for (uint idx = tid; idx < 2u * total_u4; idx += 256u) {
          const bool is_v = idx >= total_u4;
          const uint local_idx = is_v ? (idx - total_u4) : idx;
          const uint lt = local_idx / uint(U4_PER_TOK);
          const uint w4 = local_idx % uint(U4_PER_TOK);
          const size_t tok_pos = size_t(tail_start) + size_t(lt);
          const device uint4* src_u4 = reinterpret_cast<const device uint4*>(
              (is_v ? vc_head : kc_head) + tok_pos * size_t(C_TOK));
          if (is_v) {
            vc_u4[local_idx] = src_u4[w4];
          } else {
            kc_u4[local_idx] = src_u4[w4];
          }
        }
      } else if (kv_u32_ok) {
        const uint total_u32 = uint(tail_len) * uint(U32_PER_TOK);
        for (uint idx = tid; idx < total_u32; idx += 256u) {
          const uint lt = idx / uint(U32_PER_TOK);
          const uint w1 = idx % uint(U32_PER_TOK);
          const size_t tok_pos = size_t(tail_start) + size_t(lt);
          kc_u32[idx] = reinterpret_cast<const device uint*>(kc_head + tok_pos * size_t(C_TOK))[w1];
          vc_u32[idx] = reinterpret_cast<const device uint*>(vc_head + tok_pos * size_t(C_TOK))[w1];
        }
      } else {
        for (uint idx = tid; idx < uint(tail_len * C_TOK); idx += 256u) {
          const uint lt = idx / uint(C_TOK);
          const uint lo = idx % uint(C_TOK);
          const size_t tok_pos = size_t(tail_start) + size_t(lt);
          kc[idx] = kc_head[tok_pos * size_t(C_TOK) + size_t(lo)];
          vc[idx] = vc_head[tok_pos * size_t(C_TOK) + size_t(lo)];
        }
      }
      for (uint idx = tid; idx < uint(tail_len * NB); idx += 256u) {
        const size_t st = size_t(tail_start) + size_t(idx / uint(NB));
        const size_t sb = size_t(idx % uint(NB));
        ks[idx] = ks_head[st * size_t(NB) + sb];
        vs[idx] = vs_head[st * size_t(NB) + sb];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int t = 0; t < tail_len; ++t) {
        float dot = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (int b = 0; b < NB; ++b) {
          const uint8_t bk = kc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
          const float sk = float(ks[size_t(t) * size_t(NB) + size_t(b)]);
          dot = metal::fma(metal::fma(qa[b], cb[bk & 0x0Fu], qb[b] * cb[bk >> 4]), sk, dot);
        }
        dot = metal::simd_sum(dot) * scale_log2;
        const float new_m = metal::max(m, dot);
        const float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - new_m);
        const float p = metal::fast::exp2(dot - new_m);
        l = l * alpha + p;
        m = new_m;
        MLX_MTL_PRAGMA_UNROLL
        for (int b = 0; b < NB; ++b) {
          const uint8_t bv = vc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
          const float ps = p * float(vs[size_t(t) * size_t(NB) + size_t(b)]);
          acca[b] = metal::fma(acca[b], alpha, ps * cb[bv & 0x0Fu]);
          accb[b] = metal::fma(accb[b], alpha, ps * cb[bv >> 4]);
        }
      }
    }
  }

  if (SPLITS == 1) {
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const uint h_q = uint(q_shape[1]);
    const size_t gate_base = (size_t(q_idx) * size_t(h_q) + size_t(q_h)) * size_t(D);
    device T* op = (HAS_GATE == 1)
        ? (out_direct + gate_base)
        : (out_direct + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D));
    MLX_MTL_PRAGMA_UNROLL
    for (int b = 0; b < NB; ++b) {
      float a = acca[b] * inv_l;
      float bv = accb[b] * inv_l;
      tq4_fwht64(a, bv, lane);
      const uint g0 = uint(b) * 64u + lane * 2u;
      float oa = a * tq4_sign(g0);
      float ob = bv * tq4_sign(g0 + 1u);
      if (HAS_GATE == 1) {
        oa *= tq4_sigmoid_f32(float(gate[gate_base + g0]));
        ob *= tq4_sigmoid_f32(float(gate[gate_base + g0 + 1u]));
      }
      op[g0] = static_cast<T>(oa);
      op[g0 + 1u] = static_cast<T>(ob);
    }
  } else {
    const size_t slot = (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(SPLITS) + size_t(sp);
    device float* po = part_o + slot * size_t(D);
    MLX_MTL_PRAGMA_UNROLL
    for (int b = 0; b < NB; ++b) {
      const uint g0 = uint(b) * 64u + lane * 2u;
      po[g0] = acca[b];
      po[g0 + 1u] = accb[b];
    }
    if (lane == 0u) {
      part_m[slot] = m;
      part_l[slot] = l;
    }
  }
"""

# Fast Pass 2 (COASTLINE_TQ4_FAST_ATTN=1):
# Combines log2-domain splits with `metal::fast::exp2`, applies ONE inverse H_64 +
# Rademacher signs, and optionally fuses `output * sigmoid(gate)` -> `[1, L_q, H_q * D]`.
_TQ4_ATTN_P2_FAST_SRC = r"""
  const uint q_h = threadgroup_position_in_grid.y;
  const uint q_idx = threadgroup_position_in_grid.z;
  const uint b = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint l_q = uint(params[0]);
  const uint h_q = uint(params[1]);
  const size_t base = (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(SPLITS);
  const uint g0 = b * 64u + lane * 2u;

  float g_max = -INFINITY;
  for (int sp = 0; sp < SPLITS; ++sp) {
    float mv = part_m[base + size_t(sp)];
    if (mv > g_max) g_max = mv;
  }
  float g_l = 0.0f;
  float ga = 0.0f;
  float gb = 0.0f;
  for (int sp = 0; sp < SPLITS; ++sp) {
    float lv = part_l[base + size_t(sp)];
    if (lv <= 0.0f) continue;
    float w = metal::fast::exp2(part_m[base + size_t(sp)] - g_max);
    g_l += w * lv;
    const size_t off = (base + size_t(sp)) * size_t(D) + size_t(g0);
    ga = metal::fma(w, part_o[off], ga);
    gb = metal::fma(w, part_o[off + 1u], gb);
  }
  const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  ga *= inv_l;
  gb *= inv_l;
  tq4_fwht64(ga, gb, lane);
  float oa = ga * tq4_sign(g0);
  float ob = gb * tq4_sign(g0 + 1u);
  if (HAS_GATE == 1) {
    const size_t out_base = (size_t(q_idx) * size_t(h_q) + size_t(q_h)) * size_t(D);
    oa *= tq4_sigmoid_f32(float(gate[out_base + g0]));
    ob *= tq4_sigmoid_f32(float(gate[out_base + g0 + 1u]));
    device T* op = out + out_base;
    op[g0] = static_cast<T>(oa);
    op[g0 + 1u] = static_cast<T>(ob);
  } else {
    device T* op = out + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D);
    op[g0] = static_cast<T>(oa);
    op[g0 + 1u] = static_cast<T>(ob);
  }
"""


@functools.lru_cache(maxsize=None)
def _get_tq4_attn_p1_fast_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_tq4_attn_p1_fast",
        input_names=[
            "q",
            "k_codes",
            "k_scales",
            "v_codes",
            "v_scales",
            "top_blocks",
            "gate",
            "params",
            "scale_arr",
        ],
        output_names=["out_direct", "part_o", "part_m", "part_l"],
        source=_TQ4_ATTN_P1_FAST_SRC,
        header=_TQ4_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_tq4_attn_p2_fast_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_tq4_attn_p2_fast",
        input_names=["part_o", "part_m", "part_l", "gate", "params"],
        output_names=["out"],
        source=_TQ4_ATTN_P2_FAST_SRC,
        header=_TQ4_HEADER,
        ensure_row_contiguous=True,
    )


_SCALE_CACHE: Dict[float, mx.array] = {}
_DUMMY_TOP_BLOCKS: Optional[mx.array] = None
_DUMMY_GATE_CACHE: Dict[mx.Dtype, mx.array] = {}


@functools.lru_cache(maxsize=256)
def _get_i32_params(*vals: int) -> mx.array:
    return mx.array(list(vals), dtype=mx.int32)


def _get_scale_arr(scale: float) -> mx.array:
    key = float(scale)
    arr = _SCALE_CACHE.get(key)
    if arr is None:
        arr = mx.array([key], dtype=mx.float32)
        _SCALE_CACHE[key] = arr
    return arr


def _get_dummy_top_blocks() -> mx.array:
    global _DUMMY_TOP_BLOCKS
    if _DUMMY_TOP_BLOCKS is None:
        _DUMMY_TOP_BLOCKS = mx.zeros((1,), dtype=mx.int32)
    return _DUMMY_TOP_BLOCKS


def _get_dummy_gate(dtype: mx.Dtype) -> mx.array:
    arr = _DUMMY_GATE_CACHE.get(dtype)
    if arr is None:
        arr = mx.zeros((1,), dtype=dtype)
        _DUMMY_GATE_CACHE[dtype] = arr
    return arr


def _normalize_tq4_gate(gate: mx.array, l_q: int, h_q: int, d: int) -> mx.array:
    """Validate and reshape `gate` (`(1, L_q, H_q*D)` or `(1, L_q, H_q, D)`) to contiguous `(1, L_q, H_q*D)`."""
    if gate.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        raise ValueError(f"tq4_qsa_attention gate expects BF16/FP16/FP32, got {gate.dtype}")
    if gate.ndim == 4 and tuple(int(s) for s in gate.shape) == (1, l_q, h_q, d):
        return mx.contiguous(gate.reshape(1, l_q, h_q * d))
    if gate.ndim == 3 and tuple(int(s) for s in gate.shape) == (1, l_q, h_q * d):
        return mx.contiguous(gate)
    raise ValueError(
        f"tq4_qsa_attention gate must have shape (1, {l_q}, {h_q * d}) or (1, {l_q}, {h_q}, {d}), "
        f"got {gate.shape}"
    )


def _apply_gate_fallback(attn: mx.array, gate: mx.array, out_dtype: mx.Dtype) -> mx.array:
    """Transpose `(1, H_q, L_q, D)` -> `(1, L_q, H_q*D)` and apply FP32 `attn * sigmoid(gate)`."""
    b, h_q, l_q, d = (int(s) for s in attn.shape)
    flat = attn.transpose(0, 2, 1, 3).reshape(b, l_q, h_q * d)
    g_flat = gate.reshape(b, l_q, h_q * d)
    return (flat.astype(mx.float32) * mx.sigmoid(g_flat.astype(mx.float32))).astype(out_dtype)


def tq4_qsa_attention(
    queries: mx.array,
    k_codes: mx.array,
    k_scales: mx.array,
    v_codes: mx.array,
    v_scales: mx.array,
    *,
    scale: float,
    past_len: int,
    top_blocks: Optional[mx.array] = None,
    compress_ratio: int = 4,
    gate: Optional[mx.array] = None,
) -> mx.array:
    """Fused Hadamard-domain GQA-8 attention directly over packed Block-H64 TQ4 KV buffers.

    When `COASTLINE_TQ4_FAST_ATTN=1` (default), uses 4-block (16-token) staged loading
    (4.3 KB TG SRAM <= 8 KB on G13, 4x fewer barriers), coalesced 128-bit `uint4` / 32-bit
    `uint` TG copies, `metal::fast::exp2`, higher decode `SPLITS=16`, and optional fused
    `output * sigmoid(gate)` epilogue (both `SPLITS == 1` and Pass 2 `SPLITS > 1`).

    Args:
      queries:        `(1, h_q, L_q, D)` BF16/FP16/FP32 (`h_q == 8 * h_kv`, `D % 64 == 0`;
                      Qwen4 uses `(1, 16, L_q, 256)`).
      k_codes/v_codes: `(1, h_kv, k_cap, D // 2)` uint8 pre-allocated TQ4 code buffers.
      k_scales/v_scales: `(1, h_kv, k_cap, D // 64)` float16 pre-allocated TQ4 scale buffers.
      scale:          Attention logit scale (e.g. `1 / sqrt(256)`).
      past_len:       Number of cached tokens preceding `queries[:, :, 0, :]`.
      top_blocks:     Optional `(L_q, k_sel)` or `(1, L_q, k_sel)` int32 selected block indices
                      for sparse QSA (`HAS_SPARSE=1`). When `None`, runs causal dense attention
                      up to `past_len + q_idx + 1` (`HAS_SPARSE=0`).
      compress_ratio: Tokens per QSA compressed block (default `4`).
      gate:           Optional `(1, L_q, h_q * D)` or `(1, L_q, h_q, D)` output gate tensor.
                      When provided, fuses `attn * sigmoid(gate)` and returns contiguous
                      `(1, L_q, h_q * D)` directly (instead of `(1, h_q, L_q, D)`).
    """
    if queries.ndim != 4 or int(queries.shape[0]) != 1:
        raise ValueError(f"tq4_qsa_attention requires queries shape (1, h_q, L_q, D), got {queries.shape}")
    dt = queries.dtype
    if dt not in (mx.bfloat16, mx.float16, mx.float32):
        raise ValueError(f"tq4_qsa_attention expects BF16/FP16/FP32 queries, got {dt}")

    h_q = int(queries.shape[1])
    l_q = int(queries.shape[2])
    d = int(queries.shape[3])
    if d <= 0 or d % 64 != 0:
        raise ValueError(f"tq4_qsa_attention requires D % 64 == 0, got {d}")
    if k_codes.ndim != 4 or int(k_codes.shape[0]) != 1:
        raise ValueError(f"tq4_qsa_attention requires k_codes shape (1, h_kv, k_cap, D//2), got {k_codes.shape}")
    h_kv = int(k_codes.shape[1])
    k_cap = int(k_codes.shape[2])
    if h_q != h_kv * 8:
        raise ValueError(f"tq4_qsa_attention requires GQA=8 (h_q == 8 * h_kv), got h_q={h_q}, h_kv={h_kv}")
    if int(k_codes.shape[3]) != d // 2 or tuple(int(s) for s in v_codes.shape) != tuple(int(s) for s in k_codes.shape):
        raise ValueError(f"Invalid TQ4 code shapes: k_codes={k_codes.shape}, v_codes={v_codes.shape}, D={d}")
    expected_scales = (1, h_kv, k_cap, d // 64)
    if tuple(int(s) for s in k_scales.shape) != expected_scales or tuple(int(s) for s in v_scales.shape) != expected_scales:
        raise ValueError(
            f"Invalid TQ4 scale shapes: k_scales={k_scales.shape}, v_scales={v_scales.shape}, expected={expected_scales}"
        )
    if k_codes.dtype != mx.uint8 or v_codes.dtype != mx.uint8:
        raise ValueError(f"TQ4 codes must be uint8, got k={k_codes.dtype}, v={v_codes.dtype}")
    if k_scales.dtype != mx.float16 or v_scales.dtype != mx.float16:
        raise ValueError(f"TQ4 scales must be float16, got k={k_scales.dtype}, v={v_scales.dtype}")

    comp = int(compress_ratio)
    if comp < 1:
        raise ValueError(f"compress_ratio must be >= 1, got {comp}")
    past = int(past_len)
    if past < 0 or past + l_q > k_cap:
        raise ValueError(f"Invalid past_len={past} for l_q={l_q} and k_cap={k_cap}")

    has_gate = gate is not None
    gate_arg = _normalize_tq4_gate(gate, l_q, h_q, d) if gate is not None else _get_dummy_gate(dt)

    if l_q == 0:
        return mx.zeros((1, 0, h_q * d) if has_gate else (1, h_q, 0, d), dtype=dt)

    if top_blocks is not None:
        tb = top_blocks
        if tb.ndim == 4 and int(tb.shape[0]) == 1 and int(tb.shape[1]) == 1:
            tb = tb[0, 0]
        elif tb.ndim == 3 and int(tb.shape[0]) == 1:
            tb = tb[0]
        if tb.ndim != 2 or int(tb.shape[0]) != l_q:
            raise ValueError(
                f"top_blocks must have shape ({l_q}, k_sel) or (1, {l_q}, k_sel), got {top_blocks.shape}"
            )
        k_sel = int(tb.shape[1])
        has_sparse = True
        tb_arg = mx.contiguous(tb.astype(mx.int32)) if k_sel > 0 else _get_dummy_top_blocks()
        n_iter_est = k_sel
    else:
        tb_arg = _get_dummy_top_blocks()
        k_sel = 1
        has_sparse = False
        n_iter_est = (past + l_q) // comp

    queries = mx.contiguous(queries)
    p1_params = _get_i32_params(l_q, k_cap, k_sel, past)
    scale_arr = _get_scale_arr(scale)
    out_shape = (1, l_q, h_q * d) if has_gate else (1, h_q, l_q, d)

    if tq4_fast_attn_enabled():
        if l_q == 1:
            splits = _resolve_tq4_decode_splits(n_iter_est)
        elif l_q <= 8:
            if n_iter_est < 64:
                splits = 1
            elif n_iter_est < 256:
                splits = 4
            else:
                splits = 8
        else:
            splits = 1

        # Keep TG staging <= 5 KB on G13 (4 blocks = 16 tokens for Qwen4 D=256, compress=4 -> 4.31 KB).
        stage_blks = min(4, max(1, (2048 // (d // 2)) // comp))

        direct_shape = out_shape if splits == 1 else (1,)
        po_shape = (h_q, l_q, splits, d) if splits > 1 else (1,)
        pm_shape = (h_q, l_q, splits) if splits > 1 else (1,)

        k_p1 = _get_tq4_attn_p1_fast_kernel()
        p1 = k_p1(
            inputs=[
                queries,
                k_codes,
                k_scales,
                v_codes,
                v_scales,
                tb_arg,
                gate_arg,
                p1_params,
                scale_arr,
            ],
            template=[
                ("T", dt),
                ("TG", gate_arg.dtype),
                ("D", d),
                ("SPLITS", splits),
                ("COMPRESS", comp),
                ("STAGE_BLKS", stage_blks),
                ("HAS_SPARSE", 1 if has_sparse else 0),
                ("HAS_GATE", 1 if has_gate else 0),
            ],
            output_shapes=[direct_shape, po_shape, pm_shape, pm_shape],
            output_dtypes=[dt, mx.float32, mx.float32, mx.float32],
            grid=(32, 8 * h_kv, l_q * splits),
            threadgroup=(32, 8, 1),
        )
        if splits == 1:
            return p1[0]

        nb = d // 64
        p2_params = _get_i32_params(l_q, h_q)
        k_p2 = _get_tq4_attn_p2_fast_kernel()
        return k_p2(
            inputs=[p1[1], p1[2], p1[3], gate_arg, p2_params],
            template=[
                ("T", dt),
                ("TG", gate_arg.dtype),
                ("D", d),
                ("SPLITS", splits),
                ("HAS_GATE", 1 if has_gate else 0),
            ],
            output_shapes=[out_shape],
            output_dtypes=[dt],
            grid=(32, nb * h_q, l_q),
            threadgroup=(32, nb, 1),
        )[0]

    # Legacy fallback path (`COASTLINE_TQ4_FAST_ATTN=0`)
    if l_q > 8 or n_iter_est < 64:
        splits = 1
    elif n_iter_est < 256:
        splits = 4
    else:
        splits = 8

    direct_shape = (1, h_q, l_q, d) if splits == 1 else (1,)
    po_shape = (h_q, l_q, splits, d) if splits > 1 else (1,)
    pm_shape = (h_q, l_q, splits) if splits > 1 else (1,)

    k_p1 = _get_tq4_attn_p1_kernel()
    p1 = k_p1(
        inputs=[
            queries,
            k_codes,
            k_scales,
            v_codes,
            v_scales,
            tb_arg,
            p1_params,
            scale_arr,
        ],
        template=[
            ("T", dt),
            ("D", d),
            ("SPLITS", splits),
            ("COMPRESS", comp),
            ("HAS_SPARSE", 1 if has_sparse else 0),
        ],
        output_shapes=[direct_shape, po_shape, pm_shape, pm_shape],
        output_dtypes=[dt, mx.float32, mx.float32, mx.float32],
        grid=(32, 8 * h_kv, l_q * splits),
        threadgroup=(32, 8, 1),
    )
    if splits == 1:
        out = p1[0]
    else:
        nb = d // 64
        p2_params = _get_i32_params(l_q)
        k_p2 = _get_tq4_attn_p2_kernel()
        out = k_p2(
            inputs=[p1[1], p1[2], p1[3], p2_params],
            template=[("T", dt), ("D", d), ("SPLITS", splits)],
            output_shapes=[(1, h_q, l_q, d)],
            output_dtypes=[dt],
            grid=(32, nb * h_q, l_q),
            threadgroup=(32, nb, 1),
        )[0]
    if has_gate:
        return _apply_gate_fallback(out, gate_arg, dt)
    return out


# ==============================================================================
# 3. TQ4KVCache (Drop-in KVCache Replacement for Qwen4 QSA Layers)
# ==============================================================================


def _adaptive_capacity(new_len: int, base_step: int) -> int:
    """Grow KV buffer capacity in bounded strides (`step`, `8*step` > `64*step`, `32*step` > `512*step`)."""
    if new_len <= 0:
        return base_step
    if new_len > base_step * 512:
        stride = base_step * 32
    elif new_len > base_step * 64:
        stride = base_step * 8
    else:
        stride = base_step
    return ((new_len + stride - 1) // stride) * stride


class TQ4KVCache:
    """Pre-allocated Block-H64 TurboQuant 4-bit KV cache drop-in compatible with `KVCache`.

    Stores keys and values compressed to 4.25 bits/dim (`3.765x` smaller than BF16):
      - `k_codes`, `v_codes`:   `(B, n_kv, cap, D // 2)` uint8
      - `k_scales`, `v_scales`: `(B, n_kv, cap, D // 64)` float16
    """

    def __init__(self, step: int = 256) -> None:
        step_i = int(step)
        if step_i <= 0:
            raise ValueError(f"TQ4KVCache step must be > 0, got {step}")
        self.offset: int = 0
        self.step: int = step_i
        self.k_codes: Optional[mx.array] = None
        self.k_scales: Optional[mx.array] = None
        self.v_codes: Optional[mx.array] = None
        self.v_scales: Optional[mx.array] = None

    @property
    def state(self) -> Tuple[mx.array, ...]:
        if self.k_codes is None or self.offset == 0:
            return ()
        assert self.k_scales is not None and self.v_codes is not None and self.v_scales is not None
        end = self.offset
        if end == int(self.k_codes.shape[2]):
            return (self.k_codes, self.k_scales, self.v_codes, self.v_scales)
        return (
            self.k_codes[:, :, :end, :],
            self.k_scales[:, :, :end, :],
            self.v_codes[:, :, :end, :],
            self.v_scales[:, :, :end, :],
        )

    @state.setter
    def state(self, v: Any) -> None:
        if v is None or len(v) == 0:
            self.k_codes = None
            self.k_scales = None
            self.v_codes = None
            self.v_scales = None
            self.offset = 0
            return
        if len(v) == 4:
            k_codes, k_scales, v_codes, v_scales = v
            self.k_codes = k_codes
            self.k_scales = k_scales
            self.v_codes = v_codes
            self.v_scales = v_scales
            self.offset = 0 if k_codes is None else int(k_codes.shape[2])
            return
        if len(v) == 5:
            k_codes, k_scales, v_codes, v_scales, offset = v
            off_i = int(offset)
            if off_i < 0 or (k_codes is not None and off_i > int(k_codes.shape[2])):
                cap = 0 if k_codes is None else int(k_codes.shape[2])
                raise ValueError(f"TQ4KVCache.state offset {off_i} out of range [0, {cap}]")
            self.k_codes = k_codes
            self.k_scales = k_scales
            self.v_codes = v_codes
            self.v_scales = v_scales
            self.offset = off_i
            return
        raise ValueError(f"TQ4KVCache.state expects empty, 4-tuple, or 5-tuple, got len={len(v)}")

    @classmethod
    def from_state(cls, state: Any) -> "TQ4KVCache":
        obj = cls()
        obj.state = state
        return obj

    @property
    def nbytes(self) -> int:
        if self.k_codes is None:
            return 0
        assert self.k_scales is not None and self.v_codes is not None and self.v_scales is not None
        return int(
            self.k_codes.nbytes
            + self.k_scales.nbytes
            + self.v_codes.nbytes
            + self.v_scales.nbytes
        )

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.offset == 0

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n_trim = min(self.offset, max(0, int(n)))
        self.offset -= n_trim
        return n_trim

    def make_mask(
        self,
        N: int,
        return_array: bool = False,
        window_size: Optional[int] = None,
    ):
        if window_size is not None:
            return create_causal_mask(N, self.offset, window_size=window_size)
        if N == 1:
            return None
        if return_array:
            return create_causal_mask(N, self.offset, window_size=window_size)
        return "causal"

    def update(self, keys: mx.array, values: mx.array) -> int:
        """Pack `keys` and `values` (`(B, n_kv, L, D)`) into TQ4 buffers and return new `offset`."""
        if keys.ndim != 4 or values.ndim != 4 or tuple(int(s) for s in keys.shape) != tuple(int(s) for s in values.shape):
            raise ValueError(
                f"TQ4KVCache.update expects matching 4D (B, n_kv, L, D) keys & values, "
                f"got keys={keys.shape}, values={values.shape}"
            )
        b, n_kv, seq_len, d = (int(keys.shape[0]), int(keys.shape[1]), int(keys.shape[2]), int(keys.shape[3]))
        if d <= 0 or d % 64 != 0:
            raise ValueError(f"TQ4KVCache requires head_dim divisible by 64, got {d}")
        if seq_len == 0:
            return self.offset

        c_dim = d // 2
        s_dim = d // 64
        k_c, k_s = tq4_pack(keys)
        v_c, v_s = tq4_pack(values)

        prev = self.offset
        new_len = prev + seq_len

        if self.k_codes is None:
            cap = _adaptive_capacity(new_len, self.step)
            self.k_codes = mx.zeros((b, n_kv, cap, c_dim), dtype=mx.uint8)
            self.k_scales = mx.zeros((b, n_kv, cap, s_dim), dtype=mx.float16)
            self.v_codes = mx.zeros((b, n_kv, cap, c_dim), dtype=mx.uint8)
            self.v_scales = mx.zeros((b, n_kv, cap, s_dim), dtype=mx.float16)
        else:
            assert self.k_scales is not None and self.v_codes is not None and self.v_scales is not None
            if (
                int(self.k_codes.shape[0]) != b
                or int(self.k_codes.shape[1]) != n_kv
                or int(self.k_codes.shape[3]) != c_dim
            ):
                raise ValueError(
                    f"TQ4KVCache shape mismatch on update: existing={(int(self.k_codes.shape[0]), int(self.k_codes.shape[1]), int(self.k_codes.shape[3]) * 2)}, "
                    f"new={(b, n_kv, d)}"
                )
            if new_len > int(self.k_codes.shape[2]):
                cap = _adaptive_capacity(new_len, self.step)
                if prev > 0:
                    pad = cap - prev
                    self.k_codes = mx.concatenate(
                        [self.k_codes[..., :prev, :], mx.zeros((b, n_kv, pad, c_dim), dtype=mx.uint8)],
                        axis=2,
                    )
                    self.k_scales = mx.concatenate(
                        [self.k_scales[..., :prev, :], mx.zeros((b, n_kv, pad, s_dim), dtype=mx.float16)],
                        axis=2,
                    )
                    self.v_codes = mx.concatenate(
                        [self.v_codes[..., :prev, :], mx.zeros((b, n_kv, pad, c_dim), dtype=mx.uint8)],
                        axis=2,
                    )
                    self.v_scales = mx.concatenate(
                        [self.v_scales[..., :prev, :], mx.zeros((b, n_kv, pad, s_dim), dtype=mx.float16)],
                        axis=2,
                    )
                else:
                    self.k_codes = mx.zeros((b, n_kv, cap, c_dim), dtype=mx.uint8)
                    self.k_scales = mx.zeros((b, n_kv, cap, s_dim), dtype=mx.float16)
                    self.v_codes = mx.zeros((b, n_kv, cap, c_dim), dtype=mx.uint8)
                    self.v_scales = mx.zeros((b, n_kv, cap, s_dim), dtype=mx.float16)

        self.k_codes[..., prev:new_len, :] = k_c
        self.k_scales[..., prev:new_len, :] = k_s
        self.v_codes[..., prev:new_len, :] = v_c
        self.v_scales[..., prev:new_len, :] = v_s
        self.offset = new_len
        return self.offset

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> Tuple[mx.array, mx.array]:
        """Drop-in `KVCache.update_and_fetch` compatibility wrapper (packs then unpacks)."""
        self.update(keys, values)
        return self.fetch_unpacked(out_dtype=keys.dtype)

    def fetch_unpacked(self, out_dtype: mx.Dtype = mx.bfloat16) -> Tuple[mx.array, mx.array]:
        """Unpack active `[..., :self.offset, :]` KV buffers to `out_dtype`."""
        if self.k_codes is None:
            raise ValueError("TQ4KVCache is empty; cannot fetch unpacked KV before update()")
        assert self.k_scales is not None and self.v_codes is not None and self.v_scales is not None
        end = self.offset
        k_unp = tq4_unpack(self.k_codes[..., :end, :], self.k_scales[..., :end, :], out_dtype=out_dtype)
        v_unp = tq4_unpack(self.v_codes[..., :end, :], self.v_scales[..., :end, :], out_dtype=out_dtype)
        return k_unp, v_unp

    def quantized_sdpa(
        self,
        queries: mx.array,
        *,
        scale: float,
        mask: Optional[Any] = None,
        top_blocks: Optional[mx.array] = None,
        compress_ratio: int = 4,
        raw_kv: Optional[Tuple[mx.array, mx.array]] = None,
        past_len: Optional[int] = None,
        gate: Optional[mx.array] = None,
    ) -> mx.array:
        """Compute attention using fast-paths over TQ4 buffers or raw cold-prefill KV.

        Fast-path 1 (cold prefill, zero overhead):
          When `raw_kv is not None and past_len == 0 and L_q > 8`, runs standard
          `mx.fast.scaled_dot_product_attention` directly on `raw_kv`.
        Fast-path 2 (fused Hadamard-domain Metal decode / verify / multi-turn packed prefill):
          When `B == 1, h_q == 16, h_kv == 2, D == 256` and mask is causal/None or
          `top_blocks` is provided, runs `tq4_qsa_attention` directly on packed 4-bit buffers
          for `L_q <= 8` AND (when `COASTLINE_TQ4_PACKED_PREFILL=1`) for multi-turn prefill
          (`past_len > 0, L_q > 8`) whenever `top_blocks is not None` or dense `128 <= kL <= 2048`.
          When `gate` is provided, fuses `attn * sigmoid(gate)` and returns `(1, L_q, h_q * D)`.
        Fallback (short multi-turn dense / arbitrary mask / B > 1):
          Unpacks active TQ4 KV to `queries.dtype` and runs `mx.fast.scaled_dot_product_attention`.
        """
        l_q = int(queries.shape[2])
        eff_past_len = (self.offset - l_q) if past_len is None else int(past_len)

        # Fast-path 1: Cold prefill directly over unquantized raw_kv (zero unpack overhead)
        if raw_kv is not None and eff_past_len == 0 and l_q > 8:
            out = _sdpa_prefill_maybe_fused(
                queries, raw_kv[0], raw_kv[1], scale=scale, mask=mask
            )
            return _apply_gate_fallback(out, gate, queries.dtype) if gate is not None else out

        # Fast-path 2: Fused Hadamard-domain Metal TQ4 attention (decode, verify, and multi-turn packed prefill)
        mask_ok = (
            mask is None
            or (isinstance(mask, str) and mask == "causal")
            or top_blocks is not None
        )
        total_kv = eff_past_len + l_q
        packed_prefill_ok = (
            8 < l_q <= 64
            and tq4_packed_prefill_enabled()
            and eff_past_len > 0
            and (top_blocks is not None or (128 <= total_kv <= 2048))
        )
        if (
            int(queries.shape[0]) == 1
            and (l_q <= 8 or packed_prefill_ok)
            and int(queries.shape[1]) == 16
            and self.k_codes is not None
            and self.k_scales is not None
            and self.v_codes is not None
            and self.v_scales is not None
            and int(self.k_codes.shape[1]) == 2
            and int(queries.shape[3]) == 256
            and eff_past_len >= 0
            and total_kv <= int(self.k_codes.shape[2])
            and mask_ok
        ):
            return tq4_qsa_attention(
                queries,
                self.k_codes,
                self.k_scales,
                self.v_codes,
                self.v_scales,
                scale=scale,
                past_len=eff_past_len,
                top_blocks=top_blocks,
                compress_ratio=compress_ratio,
                gate=gate,
            )

        # Fallback: unpack active KV and run MLX SDPA
        keys, values = self.fetch_unpacked(out_dtype=queries.dtype)
        out = _sdpa_prefill_maybe_fused(
            queries, keys, values, scale=scale, mask=mask
        )
        return _apply_gate_fallback(out, gate, queries.dtype) if gate is not None else out

    def clone(self) -> "TQ4KVCache":
        """Return an independent copy holding only `[..., :self.offset, :]`."""
        out = TQ4KVCache(step=self.step)
        out.offset = self.offset
        if self.k_codes is not None and self.offset > 0:
            assert self.k_scales is not None and self.v_codes is not None and self.v_scales is not None
            end = self.offset
            out.k_codes = mx.array(mx.contiguous(self.k_codes[..., :end, :]))
            out.k_scales = mx.array(mx.contiguous(self.k_scales[..., :end, :]))
            out.v_codes = mx.array(mx.contiguous(self.v_codes[..., :end, :]))
            out.v_scales = mx.array(mx.contiguous(self.v_scales[..., :end, :]))
        return out
