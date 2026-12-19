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
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import mlx.core as mx
from mlx_lm.models.base import create_causal_mask

from coastline_mlx._device import resolve_g13_bool_flag

__all__ = [
    "TQ4KVCache",
    "qwen4_qsa_force_fused_enabled",
    "resolve_tq4_stage_blks",
    "tq4_exact_cold_parity_enabled",
    "tq4_fast_attn_enabled",
    "tq4_mma_prefill_enabled",
    "tq4_packed_prefill_enabled",
    "_sdpa_prefill_maybe_fused",
    "tq4_pack",
    "tq4_unpack",
    "tq4_qsa_attention",
    "tq4_qsa_attention_mma",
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
    (+15.6% faster at 4K prefill on M1 Pro G13) when dense, or `tq4_qsa_attention_mma` when
    sparse `top_blocks` is supplied.
    """
    return _parse_bool_env("COASTLINE_TQ4_PACKED_PREFILL", default=True)


def tq4_mma_prefill_enabled() -> bool:
    """Return True unless explicitly disabled via `COASTLINE_TQ4_MMA_PREFILL=0`.

    Enables zero-unpack Hadamard-domain `simdgroup_half8x8` MMA TQ4 attention
    (`tq4_qsa_attention_mma`, `10.5 KB` TG SRAM) for sparse prefill (`L_q > 8`,
    `top_blocks is not None`) when falling outside `packed_prefill_ok`.
    In `auto`/unset mode, dispatches MMA for `total_kv > 4096` (the empirically validated
    M1 Pro G13 crossover where O(1) zero-unpack MMA beats O(N) unpack+SDPA by +52% at 7K+).
    Setting `COASTLINE_TQ4_MMA_PREFILL=1` forces MMA at all `total_kv`.
    """
    return _parse_bool_env("COASTLINE_TQ4_MMA_PREFILL", default=True)


def _should_use_tq4_mma_prefill(total_kv: int) -> bool:
    """Return True if `tq4_qsa_attention_mma` should handle sparse prefill at `total_kv`."""
    raw = os.environ.get("COASTLINE_TQ4_MMA_PREFILL")
    if raw is None or raw.strip().lower() in ("", "auto"):
        return int(total_kv) > 4096
    return _parse_bool_env("COASTLINE_TQ4_MMA_PREFILL", default=True)


def tq4_exact_cold_parity_enabled() -> bool:
    """Return True when `COASTLINE_TQ4_EXACT_COLD_PARITY=1` (default False).

    When enabled, skips Fast-path 1 (`raw_kv` unquantized shortcut at `eff_past_len == 0`)
    so cold chunk-0 prefill attends over TQ4-quantized KV and matches chunked/rewound
    TQ4 caches bit-for-bit (porting `oxil` `e291f9c`).
    """
    return _parse_bool_env("COASTLINE_TQ4_EXACT_COLD_PARITY", default=False)


def resolve_tq4_stage_blks(head_dim: int = 256, compress_ratio: int = 4) -> int:
    """Resolve TQ4 KV staging block count (`4` default on Apple7 G13, or `1` via `COASTLINE_TQ4_STAGE_BLKS`).

    - `4` (default): `4.25 KB` TG SRAM, 4-block (16-token) staged loading with 4x fewer barriers
      (validated `+5.4%` on L=1 6K decode and `+1.6%` on L=8 verify on M1 Pro G13).
    - `1`: `1.06 KB` TG SRAM, zero-loop 256-thread parallel KV staging (`tid < 128` loads `kc`,
      `tid >= 128` loads `vc`, 1 coalesced `uint32` load/thread) for A/B benchmarking.
    """
    raw = os.environ.get("COASTLINE_TQ4_STAGE_BLKS")
    if raw is None or raw.strip().lower() in ("", "auto"):
        req = 4
    else:
        val = int(raw.strip())
        if val not in (1, 4):
            raise ValueError(
                f"Invalid COASTLINE_TQ4_STAGE_BLKS={raw!r}; expected 1 or 4 (or auto)."
            )
        req = val
    if req == 1:
        return 1
    c_tok = max(1, int(head_dim) // 2)
    comp = max(1, int(compress_ratio))
    return min(4, max(1, (2048 // c_tok) // comp))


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

constant half kTq4CentroidsH[16] = {
    half(-2.7325896f), half(-2.0690172f), half(-1.6180464f), half(-1.2562312f),
    half(-0.9423405f), half(-0.6567591f), half(-0.3880483f), half(-0.1283950f),
    half( 0.1283950f), half( 0.3880483f), half( 0.6567591f), half( 0.9423405f),
    half( 1.2562312f), half( 1.6180464f), half( 2.0690172f), half( 2.7325896f)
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
# 4-bit nibble codes using `constant float kTq4Centroids[16]` (0 bank conflicts, 0 init barrier),
# zero-loop 256-thread parallel 1-block KV staging (`1.06 KB` TG SRAM), and 4-token block
# online-softmax (1 `fast::exp2` alpha & 1 accumulator rescale per 4 tokens).
# Runtime params = [l_q, k_cap, k_sel, past_len]; scale_arr = [scale].
_TQ4_ATTN_P1_TEMPLATE = r"""
  constexpr int GQA = 8;
  constexpr int NB = D / 64;
  constexpr int C_TOK = D / 2;
  constexpr uint U4_PER_TOK = uint(C_TOK) / 16u;
  constexpr uint U32_PER_TOK = uint(C_TOK) / 4u;
  constexpr uint U32_PER_BLK = uint(COMPRESS * C_TOK) / 4u;
  constexpr uint SCALES_PER_BLK = uint(COMPRESS * NB);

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
__TREE_DECL__

  // 1-block 16B-aligned TG staging (D=256, COMPRESS=4 -> 1,088 B = 1.06 KB SRAM; 0 LUT SRAM!).
  threadgroup uint4 kc_u4[COMPRESS * U4_PER_TOK];
  threadgroup uint4 vc_u4[COMPRESS * U4_PER_TOK];
  threadgroup half ks[COMPRESS * NB];
  threadgroup half vs[COMPRESS * NB];
  threadgroup uint* kc_u32 = reinterpret_cast<threadgroup uint*>(kc_u4);
  threadgroup uint* vc_u32 = reinterpret_cast<threadgroup uint*>(vc_u4);
  threadgroup uint8_t* kc = reinterpret_cast<threadgroup uint8_t*>(kc_u4);
  threadgroup uint8_t* vc = reinterpret_cast<threadgroup uint8_t*>(vc_u4);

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
  const bool kv_u32_ok =
      ((reinterpret_cast<ulong>(kc_head) & 3ul) == 0ul)
      && ((reinterpret_cast<ulong>(vc_head) & 3ul) == 0ul);
  const size_t blk_base = size_t(q_idx) * size_t(k_sel);

  // Exact causal boundary for query `q_idx`:
  //   complete blocks: [0 .. complete_blks), strictly disjoint from incomplete tail
  //   incomplete tail: [complete_blks * COMPRESS .. q_end)
  const int q_end = past_len + int(q_idx) + 1;
__COMPLETE_BLKS__
  const int n_iter = (HAS_SPARSE == 1) ? k_sel : complete_blks;
  const int b_start = (int(sp) * n_iter) / SPLITS;
  const int b_end = ((int(sp) + 1) * n_iter) / SPLITS;

  for (int bi = b_start; bi < b_end; ++bi) {
    const int blk = (HAS_SPARSE == 1) ? top_blocks[blk_base + size_t(bi)] : bi;
    // Skip invalid (-1) sentinels AND any block >= complete_blks (future blocks or
    // the query's own incomplete partial block, which is handled once in the tail).
    if (blk < 0 || blk >= complete_blks) continue;

    if (kv_u32_ok && U32_PER_BLK == 128u) {
      if (tid < 128u) {
        kc_u32[tid] = reinterpret_cast<const device uint*>(kc_head)[size_t(blk) * 128u + size_t(tid)];
      } else {
        const uint u = tid - 128u;
        vc_u32[u] = reinterpret_cast<const device uint*>(vc_head)[size_t(blk) * 128u + size_t(u)];
      }
    } else if (kv_u32_ok) {
      for (uint u = tid; u < U32_PER_BLK; u += 256u) {
        const size_t idx_u32 = size_t(blk) * size_t(U32_PER_BLK) + size_t(u);
        kc_u32[u] = reinterpret_cast<const device uint*>(kc_head)[idx_u32];
        vc_u32[u] = reinterpret_cast<const device uint*>(vc_head)[idx_u32];
      }
    } else {
      for (uint idx = tid; idx < uint(COMPRESS * C_TOK); idx += 256u) {
        const size_t byte_idx = size_t(blk) * size_t(COMPRESS * C_TOK) + size_t(idx);
        kc[idx] = kc_head[byte_idx];
        vc[idx] = vc_head[byte_idx];
      }
    }
    if (SCALES_PER_BLK <= 256u) {
      if (tid < SCALES_PER_BLK) {
        const size_t idx_s = size_t(blk) * size_t(SCALES_PER_BLK) + size_t(tid);
        ks[tid] = ks_head[idx_s];
        vs[tid] = vs_head[idx_s];
      }
    } else {
      for (uint idx = tid; idx < SCALES_PER_BLK; idx += 256u) {
        const size_t idx_s = size_t(blk) * size_t(SCALES_PER_BLK) + size_t(idx);
        ks[idx] = ks_head[idx_s];
        vs[idx] = vs_head[idx_s];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4-token block online-softmax: 1 `alpha` exp2 + 1 accumulator rescale per 4 tokens.
    int t = 0;
    for (; t + 4 <= COMPRESS; t += 4) {
__BLK4_TREE_VIS__
      float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
      MLX_MTL_PRAGMA_UNROLL
      for (int b = 0; b < NB; ++b) {
        const size_t k_off = size_t(b) * 32u + size_t(lane);
        const uint8_t bk0 = kc[size_t(t + 0) * size_t(C_TOK) + k_off];
        const uint8_t bk1 = kc[size_t(t + 1) * size_t(C_TOK) + k_off];
        const uint8_t bk2 = kc[size_t(t + 2) * size_t(C_TOK) + k_off];
        const uint8_t bk3 = kc[size_t(t + 3) * size_t(C_TOK) + k_off];
        const float sk0 = float(ks[size_t(t + 0) * size_t(NB) + size_t(b)]);
        const float sk1 = float(ks[size_t(t + 1) * size_t(NB) + size_t(b)]);
        const float sk2 = float(ks[size_t(t + 2) * size_t(NB) + size_t(b)]);
        const float sk3 = float(ks[size_t(t + 3) * size_t(NB) + size_t(b)]);
        dot0 = metal::fma(metal::fma(qa[b], kTq4Centroids[bk0 & 0x0Fu], qb[b] * kTq4Centroids[bk0 >> 4]), sk0, dot0);
        dot1 = metal::fma(metal::fma(qa[b], kTq4Centroids[bk1 & 0x0Fu], qb[b] * kTq4Centroids[bk1 >> 4]), sk1, dot1);
        dot2 = metal::fma(metal::fma(qa[b], kTq4Centroids[bk2 & 0x0Fu], qb[b] * kTq4Centroids[bk2 >> 4]), sk2, dot2);
        dot3 = metal::fma(metal::fma(qa[b], kTq4Centroids[bk3 & 0x0Fu], qb[b] * kTq4Centroids[bk3 >> 4]), sk3, dot3);
      }
__BLK4_SOFTMAX__
      MLX_MTL_PRAGMA_UNROLL
      for (int b = 0; b < NB; ++b) {
        const size_t v_off = size_t(b) * 32u + size_t(lane);
        const uint8_t bv0 = vc[size_t(t + 0) * size_t(C_TOK) + v_off];
        const uint8_t bv1 = vc[size_t(t + 1) * size_t(C_TOK) + v_off];
        const uint8_t bv2 = vc[size_t(t + 2) * size_t(C_TOK) + v_off];
        const uint8_t bv3 = vc[size_t(t + 3) * size_t(C_TOK) + v_off];
        const float ps0 = p0 * float(vs[size_t(t + 0) * size_t(NB) + size_t(b)]);
        const float ps1 = p1 * float(vs[size_t(t + 1) * size_t(NB) + size_t(b)]);
        const float ps2 = p2 * float(vs[size_t(t + 2) * size_t(NB) + size_t(b)]);
        const float ps3 = p3 * float(vs[size_t(t + 3) * size_t(NB) + size_t(b)]);
        float va = ps0 * kTq4Centroids[bv0 & 0x0Fu];
        va = metal::fma(ps1, kTq4Centroids[bv1 & 0x0Fu], va);
        va = metal::fma(ps2, kTq4Centroids[bv2 & 0x0Fu], va);
        va = metal::fma(ps3, kTq4Centroids[bv3 & 0x0Fu], va);
        float vb = ps0 * kTq4Centroids[bv0 >> 4];
        vb = metal::fma(ps1, kTq4Centroids[bv1 >> 4], vb);
        vb = metal::fma(ps2, kTq4Centroids[bv2 >> 4], vb);
        vb = metal::fma(ps3, kTq4Centroids[bv3 >> 4], vb);
        acca[b] = metal::fma(acca[b], alpha, va);
        accb[b] = metal::fma(accb[b], alpha, vb);
      }
    }
    for (; t < COMPRESS; ++t) {
__BLK1_TREE_SKIP__
      float dot = 0.0f;
      MLX_MTL_PRAGMA_UNROLL
      for (int b = 0; b < NB; ++b) {
        const uint8_t bk = kc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
        const float sk = float(ks[size_t(t) * size_t(NB) + size_t(b)]);
        dot = metal::fma(metal::fma(qa[b], kTq4Centroids[bk & 0x0Fu], qb[b] * kTq4Centroids[bk >> 4]), sk, dot);
      }
      dot = metal::simd_sum(dot) * scale;
      const float new_m = metal::max(m, dot);
      const float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2((m - new_m) * M_LOG2E_F);
      const float p = metal::fast::exp2((dot - new_m) * M_LOG2E_F);
      l = l * alpha + p;
      m = new_m;
      MLX_MTL_PRAGMA_UNROLL
      for (int b = 0; b < NB; ++b) {
        const uint8_t bv = vc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
        const float ps = p * float(vs[size_t(t) * size_t(NB) + size_t(b)]);
        acca[b] = metal::fma(acca[b], alpha, ps * kTq4Centroids[bv & 0x0Fu]);
        accb[b] = metal::fma(accb[b], alpha, ps * kTq4Centroids[bv >> 4]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Last split handles the exact causal incomplete tail [complete_blks * COMPRESS .. q_end).
__TAIL_BLOCK__

  if (SPLITS == 1) {
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device T* op = out_direct + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D);
    MLX_MTL_PRAGMA_UNROLL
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


def _make_tq4_attn_p1_source(has_tree: bool = False) -> str:
    tail_stage = r"""
      const uint tail_u32 = uint(tail_len) * U32_PER_TOK;
      if (kv_u32_ok && U32_PER_BLK == 128u) {
        if (tid < tail_u32) {
          kc_u32[tid] = reinterpret_cast<const device uint*>(kc_head)[size_t(tail_start) * size_t(U32_PER_TOK) + size_t(tid)];
        } else if (tid >= 128u && (tid - 128u) < tail_u32) {
          const uint u = tid - 128u;
          vc_u32[u] = reinterpret_cast<const device uint*>(vc_head)[size_t(tail_start) * size_t(U32_PER_TOK) + size_t(u)];
        }
      } else if (kv_u32_ok) {
        for (uint u = tid; u < tail_u32; u += 256u) {
          const size_t pos_u32 = size_t(tail_start) * size_t(U32_PER_TOK) + size_t(u);
          kc_u32[u] = reinterpret_cast<const device uint*>(kc_head)[pos_u32];
          vc_u32[u] = reinterpret_cast<const device uint*>(vc_head)[pos_u32];
        }
      } else {
        for (uint idx = tid; idx < uint(tail_len * C_TOK); idx += 256u) {
          const size_t byte_idx = size_t(tail_start) * size_t(C_TOK) + size_t(idx);
          kc[idx] = kc_head[byte_idx];
          vc[idx] = vc_head[byte_idx];
        }
      }
      const uint tail_scales = uint(tail_len * NB);
      for (uint idx = tid; idx < tail_scales; idx += 256u) {
        const size_t idx_s = size_t(tail_start) * size_t(NB) + size_t(idx);
        ks[idx] = ks_head[idx_s];
        vs[idx] = vs_head[idx_s];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    """
    tail_step = r"""
        float dot = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (int b = 0; b < NB; ++b) {
          const uint8_t bk = kc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
          const float sk = float(ks[size_t(t) * size_t(NB) + size_t(b)]);
          dot = metal::fma(metal::fma(qa[b], kTq4Centroids[bk & 0x0Fu], qb[b] * kTq4Centroids[bk >> 4]), sk, dot);
        }
        dot = metal::simd_sum(dot) * scale;
        const float new_m = metal::max(m, dot);
        const float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2((m - new_m) * M_LOG2E_F);
        const float p = metal::fast::exp2((dot - new_m) * M_LOG2E_F);
        l = l * alpha + p;
        m = new_m;
        MLX_MTL_PRAGMA_UNROLL
        for (int b = 0; b < NB; ++b) {
          const uint8_t bv = vc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
          const float ps = p * float(vs[size_t(t) * size_t(NB) + size_t(b)]);
          acca[b] = metal::fma(acca[b], alpha, ps * kTq4Centroids[bv & 0x0Fu]);
          accb[b] = metal::fma(accb[b], alpha, ps * kTq4Centroids[bv >> 4]);
        }
    """
    if has_tree:
        tree_decl = "  const uint q_tmask = tree_mask[q_idx];"
        complete_blks = "  const int complete_blks = (HAS_SPARSE == 1) ? (past_len / COMPRESS) : (q_end / COMPRESS);"
        blk4_vis = (
            "      const int tp0 = blk * COMPRESS + t + 0;\n"
            "      const int tp1 = blk * COMPRESS + t + 1;\n"
            "      const int tp2 = blk * COMPRESS + t + 2;\n"
            "      const int tp3 = blk * COMPRESS + t + 3;\n"
            "      const bool v0 = (tp0 < past_len) || ((uint(tp0 - past_len) < 32u) && (((q_tmask >> uint(tp0 - past_len)) & 1u) != 0u));\n"
            "      const bool v1 = (tp1 < past_len) || ((uint(tp1 - past_len) < 32u) && (((q_tmask >> uint(tp1 - past_len)) & 1u) != 0u));\n"
            "      const bool v2 = (tp2 < past_len) || ((uint(tp2 - past_len) < 32u) && (((q_tmask >> uint(tp2 - past_len)) & 1u) != 0u));\n"
            "      const bool v3 = (tp3 < past_len) || ((uint(tp3 - past_len) < 32u) && (((q_tmask >> uint(tp3 - past_len)) & 1u) != 0u));\n"
            "      if (!(v0 || v1 || v2 || v3)) continue;"
        )
        blk4_sm = (
            "      const float d0 = v0 ? (metal::simd_sum(dot0) * scale) : -INFINITY;\n"
            "      const float d1 = v1 ? (metal::simd_sum(dot1) * scale) : -INFINITY;\n"
            "      const float d2 = v2 ? (metal::simd_sum(dot2) * scale) : -INFINITY;\n"
            "      const float d3 = v3 ? (metal::simd_sum(dot3) * scale) : -INFINITY;\n"
            "      const float m4 = metal::max(metal::max(d0, d1), metal::max(d2, d3));\n"
            "      const float new_m = metal::max(m, m4);\n"
            "      const float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2((m - new_m) * M_LOG2E_F);\n"
            "      const float p0 = v0 ? metal::fast::exp2((d0 - new_m) * M_LOG2E_F) : 0.0f;\n"
            "      const float p1 = v1 ? metal::fast::exp2((d1 - new_m) * M_LOG2E_F) : 0.0f;\n"
            "      const float p2 = v2 ? metal::fast::exp2((d2 - new_m) * M_LOG2E_F) : 0.0f;\n"
            "      const float p3 = v3 ? metal::fast::exp2((d3 - new_m) * M_LOG2E_F) : 0.0f;\n"
            "      l = l * alpha + (p0 + p1 + p2 + p3);\n"
            "      m = new_m;"
        )
        blk1_skip = (
            "      const int tpos_b1 = blk * COMPRESS + t;\n"
            "      if (tpos_b1 >= past_len && ((uint(tpos_b1 - past_len) >= 32u) || (((q_tmask >> uint(tpos_b1 - past_len)) & 1u) == 0u))) continue;"
        )
        tail_block = (
            "  if (int(sp) == SPLITS - 1) {\n"
            "    const int tail_start_all = complete_blks * COMPRESS;\n"
            "    const int tail_len_all = q_end - tail_start_all;\n"
            "    for (int t_off = 0; t_off < tail_len_all; t_off += COMPRESS) {\n"
            "      const int tail_start = tail_start_all + t_off;\n"
            "      const int tail_len = metal::min(COMPRESS, tail_len_all - t_off);\n"
            + tail_stage
            + "      for (int t = 0; t < tail_len; ++t) {\n"
            "        const int tpos = tail_start + t;\n"
            "        if (tpos >= past_len && ((uint(tpos - past_len) >= 32u) || (((q_tmask >> uint(tpos - past_len)) & 1u) == 0u))) continue;\n"
            + tail_step
            + "      }\n"
            "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    }\n"
            "  }"
        )
    else:
        tree_decl = ""
        complete_blks = "  const int complete_blks = q_end / COMPRESS;"
        blk4_vis = ""
        blk4_sm = (
            "      const float d0 = metal::simd_sum(dot0) * scale;\n"
            "      const float d1 = metal::simd_sum(dot1) * scale;\n"
            "      const float d2 = metal::simd_sum(dot2) * scale;\n"
            "      const float d3 = metal::simd_sum(dot3) * scale;\n"
            "      const float m4 = metal::max(metal::max(d0, d1), metal::max(d2, d3));\n"
            "      const float new_m = metal::max(m, m4);\n"
            "      const float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2((m - new_m) * M_LOG2E_F);\n"
            "      const float p0 = metal::fast::exp2((d0 - new_m) * M_LOG2E_F);\n"
            "      const float p1 = metal::fast::exp2((d1 - new_m) * M_LOG2E_F);\n"
            "      const float p2 = metal::fast::exp2((d2 - new_m) * M_LOG2E_F);\n"
            "      const float p3 = metal::fast::exp2((d3 - new_m) * M_LOG2E_F);\n"
            "      l = l * alpha + (p0 + p1 + p2 + p3);\n"
            "      m = new_m;"
        )
        blk1_skip = ""
        tail_block = (
            "  if (int(sp) == SPLITS - 1) {\n"
            "    const int tail_start = complete_blks * COMPRESS;\n"
            "    const int tail_len = q_end - tail_start;\n"
            "    if (tail_len > 0) {\n"
            + tail_stage
            + "      for (int t = 0; t < tail_len; ++t) {\n"
            + tail_step
            + "      }\n"
            "    }\n"
            "  }"
        )
    return (
        _TQ4_ATTN_P1_TEMPLATE.replace("__TREE_DECL__", tree_decl)
        .replace("__COMPLETE_BLKS__", complete_blks)
        .replace("__BLK4_TREE_VIS__", blk4_vis)
        .replace("__BLK4_SOFTMAX__", blk4_sm)
        .replace("__BLK1_TREE_SKIP__", blk1_skip)
        .replace("__TAIL_BLOCK__", tail_block)
    )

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
def _get_tq4_attn_p1_kernel(has_tree: bool = False):
    in_names = [
        "q",
        "k_codes",
        "k_scales",
        "v_codes",
        "v_scales",
        "top_blocks",
        "params",
        "scale_arr",
    ]
    if has_tree:
        in_names.append("tree_mask")
    return mx.fast.metal_kernel(
        name="qwen4_tq4_attn_p1_tree" if has_tree else "qwen4_tq4_attn_p1",
        input_names=in_names,
        output_names=["out_direct", "part_o", "part_m", "part_l"],
        source=_make_tq4_attn_p1_source(has_tree=has_tree),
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
# Uses `constant float kTq4Centroids[16]` (0 bank conflicts, 0 init barrier),
# 4-token block online-softmax (1 `fast::exp2` alpha & 1 rescale FMA per 4 tokens),
# selectable `STAGE_BLKS=1` (1.06 KB TG SRAM, zero-loop 256-thread parallel KV staging:
# `tid < 128` -> `kc`, `tid >= 128` -> `vc`, 0 div/mod!) OR `STAGE_BLKS=4` (4.25 KB TG SRAM,
# 16-token `uint4` staging for A/B benchmarking), and optional fused `output * sigmoid(gate)`.
_TQ4_ATTN_P1_FAST_TEMPLATE = r"""
  constexpr int GQA = 8;
  constexpr int NB = D / 64;
  constexpr int C_TOK = D / 2;
  constexpr int U4_PER_TOK = C_TOK / 16;
  constexpr int U32_PER_TOK = C_TOK / 4;
  constexpr uint U32_PER_BLK = uint(COMPRESS * C_TOK) / 4u;
  constexpr uint SCALES_PER_BLK = uint(COMPRESS * NB);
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
__TREE_DECL__

  // 16-byte aligned TG staging (0 B centroid LUT SRAM!):
  //   STAGE_BLKS=1 (D=256, C=4): kc_u4: 512 B, vc_u4: 512 B, ks: 32 B, vs: 32 B => 1,088 B (1.06 KB).
  //   STAGE_BLKS=4 (D=256, C=4): kc_u4: 2048 B, vc_u4: 2048 B, ks: 128 B, vs: 128 B => 4,352 B (4.25 KB).
  threadgroup uint4 kc_u4[STAGE_TOKS * U4_PER_TOK];
  threadgroup uint4 vc_u4[STAGE_TOKS * U4_PER_TOK];
  threadgroup half ks[STAGE_TOKS * NB];
  threadgroup half vs[STAGE_TOKS * NB];
  threadgroup uint* kc_u32 = reinterpret_cast<threadgroup uint*>(kc_u4);
  threadgroup uint* vc_u32 = reinterpret_cast<threadgroup uint*>(vc_u4);
  threadgroup uint8_t* kc = reinterpret_cast<threadgroup uint8_t*>(kc_u4);
  threadgroup uint8_t* vc = reinterpret_cast<threadgroup uint8_t*>(vc_u4);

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
__COMPLETE_BLKS__
  const int n_iter = (HAS_SPARSE == 1) ? k_sel : complete_blks;
  const int b_start = (int(sp) * n_iter) / SPLITS;
  const int b_end = ((int(sp) + 1) * n_iter) / SPLITS;

  if (STAGE_BLKS == 1) {
    for (int bi = b_start; bi < b_end; ++bi) {
      const int blk = (HAS_SPARSE == 1) ? top_blocks[blk_base + size_t(bi)] : bi;
      if (blk < 0 || blk >= complete_blks) continue;

      // Zero-loop 256-thread parallel 1-block KV staging (`tid < 128` -> kc, `tid >= 128` -> vc, 0 div/mod!).
      if (kv_u32_ok && U32_PER_BLK == 128u) {
        if (tid < 128u) {
          kc_u32[tid] = reinterpret_cast<const device uint*>(kc_head)[size_t(blk) * 128u + size_t(tid)];
        } else {
          const uint u = tid - 128u;
          vc_u32[u] = reinterpret_cast<const device uint*>(vc_head)[size_t(blk) * 128u + size_t(u)];
        }
      } else if (kv_u32_ok) {
        for (uint u = tid; u < U32_PER_BLK; u += 256u) {
          const size_t idx_u32 = size_t(blk) * size_t(U32_PER_BLK) + size_t(u);
          kc_u32[u] = reinterpret_cast<const device uint*>(kc_head)[idx_u32];
          vc_u32[u] = reinterpret_cast<const device uint*>(vc_head)[idx_u32];
        }
      } else {
        for (uint idx = tid; idx < uint(COMPRESS * C_TOK); idx += 256u) {
          const size_t byte_idx = size_t(blk) * size_t(COMPRESS * C_TOK) + size_t(idx);
          kc[idx] = kc_head[byte_idx];
          vc[idx] = vc_head[byte_idx];
        }
      }
      if (SCALES_PER_BLK <= 256u) {
        if (tid < SCALES_PER_BLK) {
          const size_t idx_s = size_t(blk) * size_t(SCALES_PER_BLK) + size_t(tid);
          ks[tid] = ks_head[idx_s];
          vs[tid] = vs_head[idx_s];
        }
      } else {
        for (uint idx = tid; idx < SCALES_PER_BLK; idx += 256u) {
          const size_t idx_s = size_t(blk) * size_t(SCALES_PER_BLK) + size_t(idx);
          ks[idx] = ks_head[idx_s];
          vs[idx] = vs_head[idx_s];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 4-token block online-softmax in log2 domain (1 alpha exp2 + 1 rescale per 4 tokens).
      int t = 0;
      for (; t + 4 <= COMPRESS; t += 4) {
__SB1_BLK4_VIS__
        float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (int b = 0; b < NB; ++b) {
          const size_t k_off = size_t(b) * 32u + size_t(lane);
          const uint8_t bk0 = kc[size_t(t + 0) * size_t(C_TOK) + k_off];
          const uint8_t bk1 = kc[size_t(t + 1) * size_t(C_TOK) + k_off];
          const uint8_t bk2 = kc[size_t(t + 2) * size_t(C_TOK) + k_off];
          const uint8_t bk3 = kc[size_t(t + 3) * size_t(C_TOK) + k_off];
          const float sk0 = float(ks[size_t(t + 0) * size_t(NB) + size_t(b)]);
          const float sk1 = float(ks[size_t(t + 1) * size_t(NB) + size_t(b)]);
          const float sk2 = float(ks[size_t(t + 2) * size_t(NB) + size_t(b)]);
          const float sk3 = float(ks[size_t(t + 3) * size_t(NB) + size_t(b)]);
          dot0 = metal::fma(metal::fma(qa[b], kTq4Centroids[bk0 & 0x0Fu], qb[b] * kTq4Centroids[bk0 >> 4]), sk0, dot0);
          dot1 = metal::fma(metal::fma(qa[b], kTq4Centroids[bk1 & 0x0Fu], qb[b] * kTq4Centroids[bk1 >> 4]), sk1, dot1);
          dot2 = metal::fma(metal::fma(qa[b], kTq4Centroids[bk2 & 0x0Fu], qb[b] * kTq4Centroids[bk2 >> 4]), sk2, dot2);
          dot3 = metal::fma(metal::fma(qa[b], kTq4Centroids[bk3 & 0x0Fu], qb[b] * kTq4Centroids[bk3 >> 4]), sk3, dot3);
        }
__BLK4_FAST_SM__
        MLX_MTL_PRAGMA_UNROLL
        for (int b = 0; b < NB; ++b) {
          const size_t v_off = size_t(b) * 32u + size_t(lane);
          const uint8_t bv0 = vc[size_t(t + 0) * size_t(C_TOK) + v_off];
          const uint8_t bv1 = vc[size_t(t + 1) * size_t(C_TOK) + v_off];
          const uint8_t bv2 = vc[size_t(t + 2) * size_t(C_TOK) + v_off];
          const uint8_t bv3 = vc[size_t(t + 3) * size_t(C_TOK) + v_off];
          const float ps0 = p0 * float(vs[size_t(t + 0) * size_t(NB) + size_t(b)]);
          const float ps1 = p1 * float(vs[size_t(t + 1) * size_t(NB) + size_t(b)]);
          const float ps2 = p2 * float(vs[size_t(t + 2) * size_t(NB) + size_t(b)]);
          const float ps3 = p3 * float(vs[size_t(t + 3) * size_t(NB) + size_t(b)]);
          float va = ps0 * kTq4Centroids[bv0 & 0x0Fu];
          va = metal::fma(ps1, kTq4Centroids[bv1 & 0x0Fu], va);
          va = metal::fma(ps2, kTq4Centroids[bv2 & 0x0Fu], va);
          va = metal::fma(ps3, kTq4Centroids[bv3 & 0x0Fu], va);
          float vb = ps0 * kTq4Centroids[bv0 >> 4];
          vb = metal::fma(ps1, kTq4Centroids[bv1 >> 4], vb);
          vb = metal::fma(ps2, kTq4Centroids[bv2 >> 4], vb);
          vb = metal::fma(ps3, kTq4Centroids[bv3 >> 4], vb);
          acca[b] = metal::fma(acca[b], alpha, va);
          accb[b] = metal::fma(accb[b], alpha, vb);
        }
      }
      for (; t < COMPRESS; ++t) {
__SB1_BLK1_SKIP__
        float dot = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (int b = 0; b < NB; ++b) {
          const uint8_t bk = kc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
          const float sk = float(ks[size_t(t) * size_t(NB) + size_t(b)]);
          dot = metal::fma(metal::fma(qa[b], kTq4Centroids[bk & 0x0Fu], qb[b] * kTq4Centroids[bk >> 4]), sk, dot);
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
          acca[b] = metal::fma(acca[b], alpha, ps * kTq4Centroids[bv & 0x0Fu]);
          accb[b] = metal::fma(accb[b], alpha, ps * kTq4Centroids[bv >> 4]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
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

      int t = 0;
      for (; t + 4 <= n_toks; t += 4) {
__SBN_BLK4_VIS__
        float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (int b = 0; b < NB; ++b) {
          const size_t k_off = size_t(b) * 32u + size_t(lane);
          const uint8_t bk0 = kc[size_t(t + 0) * size_t(C_TOK) + k_off];
          const uint8_t bk1 = kc[size_t(t + 1) * size_t(C_TOK) + k_off];
          const uint8_t bk2 = kc[size_t(t + 2) * size_t(C_TOK) + k_off];
          const uint8_t bk3 = kc[size_t(t + 3) * size_t(C_TOK) + k_off];
          const float sk0 = float(ks[size_t(t + 0) * size_t(NB) + size_t(b)]);
          const float sk1 = float(ks[size_t(t + 1) * size_t(NB) + size_t(b)]);
          const float sk2 = float(ks[size_t(t + 2) * size_t(NB) + size_t(b)]);
          const float sk3 = float(ks[size_t(t + 3) * size_t(NB) + size_t(b)]);
          dot0 = metal::fma(metal::fma(qa[b], kTq4Centroids[bk0 & 0x0Fu], qb[b] * kTq4Centroids[bk0 >> 4]), sk0, dot0);
          dot1 = metal::fma(metal::fma(qa[b], kTq4Centroids[bk1 & 0x0Fu], qb[b] * kTq4Centroids[bk1 >> 4]), sk1, dot1);
          dot2 = metal::fma(metal::fma(qa[b], kTq4Centroids[bk2 & 0x0Fu], qb[b] * kTq4Centroids[bk2 >> 4]), sk2, dot2);
          dot3 = metal::fma(metal::fma(qa[b], kTq4Centroids[bk3 & 0x0Fu], qb[b] * kTq4Centroids[bk3 >> 4]), sk3, dot3);
        }
__BLK4_FAST_SM__
        MLX_MTL_PRAGMA_UNROLL
        for (int b = 0; b < NB; ++b) {
          const size_t v_off = size_t(b) * 32u + size_t(lane);
          const uint8_t bv0 = vc[size_t(t + 0) * size_t(C_TOK) + v_off];
          const uint8_t bv1 = vc[size_t(t + 1) * size_t(C_TOK) + v_off];
          const uint8_t bv2 = vc[size_t(t + 2) * size_t(C_TOK) + v_off];
          const uint8_t bv3 = vc[size_t(t + 3) * size_t(C_TOK) + v_off];
          const float ps0 = p0 * float(vs[size_t(t + 0) * size_t(NB) + size_t(b)]);
          const float ps1 = p1 * float(vs[size_t(t + 1) * size_t(NB) + size_t(b)]);
          const float ps2 = p2 * float(vs[size_t(t + 2) * size_t(NB) + size_t(b)]);
          const float ps3 = p3 * float(vs[size_t(t + 3) * size_t(NB) + size_t(b)]);
          float va = ps0 * kTq4Centroids[bv0 & 0x0Fu];
          va = metal::fma(ps1, kTq4Centroids[bv1 & 0x0Fu], va);
          va = metal::fma(ps2, kTq4Centroids[bv2 & 0x0Fu], va);
          va = metal::fma(ps3, kTq4Centroids[bv3 & 0x0Fu], va);
          float vb = ps0 * kTq4Centroids[bv0 >> 4];
          vb = metal::fma(ps1, kTq4Centroids[bv1 >> 4], vb);
          vb = metal::fma(ps2, kTq4Centroids[bv2 >> 4], vb);
          vb = metal::fma(ps3, kTq4Centroids[bv3 >> 4], vb);
          acca[b] = metal::fma(acca[b], alpha, va);
          accb[b] = metal::fma(accb[b], alpha, vb);
        }
      }
      for (; t < n_toks; ++t) {
__SBN_BLK1_SKIP__
        float dot = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (int b = 0; b < NB; ++b) {
          const uint8_t bk = kc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
          const float sk = float(ks[size_t(t) * size_t(NB) + size_t(b)]);
          dot = metal::fma(metal::fma(qa[b], kTq4Centroids[bk & 0x0Fu], qb[b] * kTq4Centroids[bk >> 4]), sk, dot);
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
          acca[b] = metal::fma(acca[b], alpha, ps * kTq4Centroids[bv & 0x0Fu]);
          accb[b] = metal::fma(accb[b], alpha, ps * kTq4Centroids[bv >> 4]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Last split handles the exact causal incomplete tail [complete_blks * COMPRESS .. q_end).
__FAST_TAIL_BLOCK__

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


def _make_tq4_attn_p1_fast_source(has_tree: bool = False) -> str:
    fast_tail_stage = r"""
      if (STAGE_BLKS == 1 && kv_u32_ok && U32_PER_BLK == 128u) {
        const uint tail_u32 = uint(tail_len) * uint(U32_PER_TOK);
        if (tid < tail_u32) {
          kc_u32[tid] = reinterpret_cast<const device uint*>(kc_head)[size_t(tail_start) * size_t(U32_PER_TOK) + size_t(tid)];
        } else if (tid >= 128u && (tid - 128u) < tail_u32) {
          const uint u = tid - 128u;
          vc_u32[u] = reinterpret_cast<const device uint*>(vc_head)[size_t(tail_start) * size_t(U32_PER_TOK) + size_t(u)];
        }
      } else if (kv_u4_ok) {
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
          const size_t pos_u32 = size_t(tail_start) * size_t(U32_PER_TOK) + size_t(idx);
          kc_u32[idx] = reinterpret_cast<const device uint*>(kc_head)[pos_u32];
          vc_u32[idx] = reinterpret_cast<const device uint*>(vc_head)[pos_u32];
        }
      } else {
        for (uint idx = tid; idx < uint(tail_len * C_TOK); idx += 256u) {
          const size_t byte_idx = size_t(tail_start) * size_t(C_TOK) + size_t(idx);
          kc[idx] = kc_head[byte_idx];
          vc[idx] = vc_head[byte_idx];
        }
      }
      for (uint idx = tid; idx < uint(tail_len * NB); idx += 256u) {
        const size_t idx_s = size_t(tail_start) * size_t(NB) + size_t(idx);
        ks[idx] = ks_head[idx_s];
        vs[idx] = vs_head[idx_s];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    """
    fast_tail_step = r"""
        float dot = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (int b = 0; b < NB; ++b) {
          const uint8_t bk = kc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
          const float sk = float(ks[size_t(t) * size_t(NB) + size_t(b)]);
          dot = metal::fma(metal::fma(qa[b], kTq4Centroids[bk & 0x0Fu], qb[b] * kTq4Centroids[bk >> 4]), sk, dot);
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
          acca[b] = metal::fma(acca[b], alpha, ps * kTq4Centroids[bv & 0x0Fu]);
          accb[b] = metal::fma(accb[b], alpha, ps * kTq4Centroids[bv >> 4]);
        }
    """
    if has_tree:
        tree_decl = "  const uint q_tmask = tree_mask[q_idx];"
        # All `complete_blks = past_len / COMPRESS` blocks lie strictly `< past_len` (100% visible!),
        # keeping the hot 4-token block inner loop completely branch-free with zero extra registers;
        # only the short tail `[complete_blks * COMPRESS, q_end)` checks `q_tmask`.
        complete_blks = "  const int complete_blks = past_len / COMPRESS;"
        sb1_blk4_vis = ""
        sb1_blk1_skip = ""
        sbn_blk4_vis = ""
        sbn_blk1_skip = ""
        blk4_fast_sm = (
            "        const float d0 = metal::simd_sum(dot0) * scale_log2;\n"
            "        const float d1 = metal::simd_sum(dot1) * scale_log2;\n"
            "        const float d2 = metal::simd_sum(dot2) * scale_log2;\n"
            "        const float d3 = metal::simd_sum(dot3) * scale_log2;\n"
            "        const float m4 = metal::max(metal::max(d0, d1), metal::max(d2, d3));\n"
            "        const float new_m = metal::max(m, m4);\n"
            "        const float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - new_m);\n"
            "        const float p0 = metal::fast::exp2(d0 - new_m);\n"
            "        const float p1 = metal::fast::exp2(d1 - new_m);\n"
            "        const float p2 = metal::fast::exp2(d2 - new_m);\n"
            "        const float p3 = metal::fast::exp2(d3 - new_m);\n"
            "        l = l * alpha + (p0 + p1 + p2 + p3);\n"
            "        m = new_m;"
        )
        fast_tail_block = (
            "  if (int(sp) == SPLITS - 1) {\n"
            "    const int tail_start_all = complete_blks * COMPRESS;\n"
            "    const int tail_len_all = q_end - tail_start_all;\n"
            "    for (int t_off = 0; t_off < tail_len_all; t_off += COMPRESS) {\n"
            "      const int tail_start = tail_start_all + t_off;\n"
            "      const int tail_len = metal::min(COMPRESS, tail_len_all - t_off);\n"
            + fast_tail_stage
            + "      for (int t = 0; t < tail_len; ++t) {\n"
            "        const int tpos = tail_start + t;\n"
            "        if (tpos >= past_len && ((uint(tpos - past_len) >= 32u) || (((q_tmask >> uint(tpos - past_len)) & 1u) == 0u))) continue;\n"
            + fast_tail_step
            + "      }\n"
            "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    }\n"
            "  }"
        )
    else:
        tree_decl = ""
        complete_blks = "  const int complete_blks = q_end / COMPRESS;"
        sb1_blk4_vis = ""
        sb1_blk1_skip = ""
        sbn_blk4_vis = ""
        sbn_blk1_skip = ""
        blk4_fast_sm = (
            "        const float d0 = metal::simd_sum(dot0) * scale_log2;\n"
            "        const float d1 = metal::simd_sum(dot1) * scale_log2;\n"
            "        const float d2 = metal::simd_sum(dot2) * scale_log2;\n"
            "        const float d3 = metal::simd_sum(dot3) * scale_log2;\n"
            "        const float m4 = metal::max(metal::max(d0, d1), metal::max(d2, d3));\n"
            "        const float new_m = metal::max(m, m4);\n"
            "        const float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - new_m);\n"
            "        const float p0 = metal::fast::exp2(d0 - new_m);\n"
            "        const float p1 = metal::fast::exp2(d1 - new_m);\n"
            "        const float p2 = metal::fast::exp2(d2 - new_m);\n"
            "        const float p3 = metal::fast::exp2(d3 - new_m);\n"
            "        l = l * alpha + (p0 + p1 + p2 + p3);\n"
            "        m = new_m;"
        )
        fast_tail_block = (
            "  if (int(sp) == SPLITS - 1) {\n"
            "    const int tail_start = complete_blks * COMPRESS;\n"
            "    const int tail_len = q_end - tail_start;\n"
            "    if (tail_len > 0) {\n"
            + fast_tail_stage
            + "      for (int t = 0; t < tail_len; ++t) {\n"
            + fast_tail_step
            + "      }\n"
            "    }\n"
            "  }"
        )
    return (
        _TQ4_ATTN_P1_FAST_TEMPLATE.replace("__TREE_DECL__", tree_decl)
        .replace("__COMPLETE_BLKS__", complete_blks)
        .replace("__SB1_BLK4_VIS__", sb1_blk4_vis)
        .replace("__SB1_BLK1_SKIP__", sb1_blk1_skip)
        .replace("__SBN_BLK4_VIS__", sbn_blk4_vis)
        .replace("__SBN_BLK1_SKIP__", sbn_blk1_skip)
        .replace("__BLK4_FAST_SM__", blk4_fast_sm)
        .replace("__FAST_TAIL_BLOCK__", fast_tail_block)
    )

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
def _get_tq4_attn_p1_fast_kernel(has_tree: bool = False):
    in_names = [
        "q",
        "k_codes",
        "k_scales",
        "v_codes",
        "v_scales",
        "top_blocks",
        "gate",
        "params",
        "scale_arr",
    ]
    if has_tree:
        in_names.append("tree_mask")
    return mx.fast.metal_kernel(
        name="qwen4_tq4_attn_p1_fast_tree" if has_tree else "qwen4_tq4_attn_p1_fast",
        input_names=in_names,
        output_names=["out_direct", "part_o", "part_m", "part_l"],
        source=_make_tq4_attn_p1_fast_source(has_tree=has_tree),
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


def _normalize_tq4_tree_mask(tree_mask: Union[mx.array, Sequence[int]], l_q: int) -> mx.array:
    """Validate and normalize `[L_q]` (or `[1, L_q]`) tree ancestor bitmask to contiguous `uint32`."""
    if not isinstance(tree_mask, mx.array):
        seq = [int(x) for x in tree_mask]
        if len(seq) != l_q:
            raise ValueError(f"tree_mask length must be {l_q}, got {len(seq)}")
        return mx.array(seq, dtype=mx.uint32)
    tm = tree_mask
    if tm.ndim == 2 and int(tm.shape[0]) == 1:
        tm = tm[0]
    if tm.ndim != 1 or int(tm.shape[0]) != l_q:
        raise ValueError(f"tree_mask must have shape ({l_q},) or (1, {l_q}), got {tree_mask.shape}")
    return mx.contiguous(tm if tm.dtype == mx.uint32 else tm.astype(mx.uint32))


def _build_tq4_tree_bool_mask(
    tree_mask_u32: mx.array,
    past_len: int,
    l_q: int,
    kv_len: int,
) -> mx.array:
    """Build exact `(1, 1, L_q, kv_len)` boolean visibility mask for tree-masked causal attention."""
    q_abs = mx.arange(past_len, past_len + l_q, dtype=mx.int32)[:, None]
    k_pos = mx.arange(kv_len, dtype=mx.int32)[None, :]
    in_past = k_pos < past_len
    rel = mx.maximum(mx.zeros_like(k_pos), k_pos - past_len)
    in_tree_range = (k_pos >= past_len) & (k_pos <= q_abs) & (rel < 32)
    rel_u32 = mx.minimum(rel, mx.array(31, dtype=mx.int32)).astype(mx.uint32)
    bit_set = ((tree_mask_u32[:, None] >> rel_u32) & mx.array(1, dtype=mx.uint32)) != 0
    return (in_past | (in_tree_range & bit_set))[None, None, :, :]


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
    tree_mask: Optional[Union[mx.array, Sequence[int]]] = None,
) -> mx.array:
    """Fused Hadamard-domain GQA-8 attention directly over packed Block-H64 TQ4 KV buffers.

    When `COASTLINE_TQ4_FAST_ATTN=1` (default), uses 4-block (16-token) staged loading
    (4.3 KB TG SRAM <= 8 KB on G13, 4x fewer barriers), coalesced 128-bit `uint4` / 32-bit
    `uint` TG copies, `metal::fast::exp2`, higher decode `SPLITS=16`, optional fused
    `output * sigmoid(gate)` epilogue (both `SPLITS == 1` and Pass 2 `SPLITS > 1`), and
    optional `[L_q]` 16-bit ancestor bitmask `tree_mask` for `tpos >= past_len`.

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
      tree_mask:      Optional `(L_q,)` uint32/int32 16-bit ancestor bitmask for `tpos >= past_len`
                      (`((tree_mask[q_idx] >> (tpos - past_len)) & 1u) != 0u`). Zero overhead when `None`.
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

    has_tree = tree_mask is not None
    tm_arg = _normalize_tq4_tree_mask(tree_mask, l_q) if tree_mask is not None else None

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

        # Selectable KV staging (`1` default = 1.06 KB TG SRAM on Apple7 G13; `4` = 4.25 KB A/B mode).
        stage_blks = resolve_tq4_stage_blks(d, comp)

        direct_shape = out_shape if splits == 1 else (1,)
        po_shape = (h_q, l_q, splits, d) if splits > 1 else (1,)
        pm_shape = (h_q, l_q, splits) if splits > 1 else (1,)

        k_p1 = _get_tq4_attn_p1_fast_kernel(has_tree=has_tree)
        p1_inputs = [
            queries,
            k_codes,
            k_scales,
            v_codes,
            v_scales,
            tb_arg,
            gate_arg,
            p1_params,
            scale_arr,
        ]
        if tm_arg is not None:
            p1_inputs.append(tm_arg)
        p1 = k_p1(
            inputs=p1_inputs,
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

    k_p1 = _get_tq4_attn_p1_kernel(has_tree=has_tree)
    p1_inputs = [
        queries,
        k_codes,
        k_scales,
        v_codes,
        v_scales,
        tb_arg,
        p1_params,
        scale_arr,
    ]
    if tm_arg is not None:
        p1_inputs.append(tm_arg)
    p1 = k_p1(
        inputs=p1_inputs,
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
# 2B. K5 Zero-Unpack Hadamard-Domain TQ4 MMA Attention (128T / 10.5 KB TG SRAM)
# ==============================================================================

_TQ4_MMA_HEADER = (
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup>\n"
    "#include <metal_simdgroup_matrix>\n"
    "#include <metal_atomic>\n"
    "using namespace metal;\n"
    + _TQ4_HEADER
)

# Zero-unpack GQA=8 `simdgroup_half8x8` MMA TQ4 attention (D=256, COMPRESS=4, BK=16 = 4 blocks).
# 4 simdgroups (128 threads): sg = 0..3 owns Hadamard block b = sg (64 dims = 8 MMA cols).
# TG SRAM: smem[2048] (8 KB) + s_sg (2 KB) + p_s (256 B) + diag_m (256 B) + misc (84 B) = 10.58 KB (< 16 KB!).
# Includes ALL `oxil` `e291f9c` fixes:
#   1. Explicit `threadgroup_barrier` BEFORE `tid == 0` clears `need_rescale = 0` (zero WAR race across SGs).
#   2. `tsum` accumulates `float(half(p))` matching FP16 `p_s` stored for PV MMA.
#   3. Strict causality (`blk >= 0 && blk < complete_blks`) enforced unconditionally in sparse mode.
# Runtime params = [l_q, k_cap, k_sel, past_len]; scale_arr = [scale].
_TQ4_ATTN_MMA_SRC = r"""
  constexpr uint D = 256u;
  constexpr uint BK = 16u;
  const uint l_q = uint(params[0]);
  const uint k_cap = uint(params[1]);
  const int k_sel = params[2];
  const int past_len = params[3];
  const float scale = scale_arr[0];
  const uint kv_h = threadgroup_position_in_grid.y;
  const uint q_sp = threadgroup_position_in_grid.z;
  const uint q_idx = (SPLITS == 1) ? q_sp : (q_sp / uint(SPLITS));
  const uint sp = (SPLITS == 1) ? 0u : (q_sp % uint(SPLITS));
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;

  threadgroup uint32_t smem[2048];      // 8 KB: K[16,256] -> V[16,256] half -> O[8,256] f32
  threadgroup half* kv_s = reinterpret_cast<threadgroup half*>(smem);
  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(smem);
  threadgroup float s_sg[4 * 8 * 16];   // 2 KB: [sg][8][16]
  threadgroup half p_s[8 * 16];         // 256 B
  threadgroup float diag_m[64];         // 256 B (total 10.58 KB < 16 KB G13 2-TG/core sweet spot!)
  threadgroup float row_m[8];
  threadgroup float row_l[8];
  threadgroup int tile_blks[4];
  threadgroup atomic_uint need_rescale;

  if (tid < 64u) diag_m[tid] = 0.0f;
  if (tid < 8u) { row_m[tid] = -INFINITY; row_l[tid] = 0.0f; }

  // Transform Q[0..7, sg*64..sg*64+63] into Hadamard domain once and load into q_mat[0..7].
  for (uint r = 0u; r < 8u; ++r) {
    const uint q_h = kv_h * 8u + r;
    const device T* qp = q + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D);
    const uint g0 = sg * 64u + lane * 2u;
    float qa = float(qp[g0]) * tq4_sign(g0);
    float qb = float(qp[g0 + 1u]) * tq4_sign(g0 + 1u);
    tq4_fwht64(qa, qb, lane);
    kv_s[r * D + g0] = half(qa);
    kv_s[r * D + g0 + 1u] = half(qb);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  metal::simdgroup_half8x8 q_mat[8];
  metal::simdgroup_float8x8 o_mat[8];
  MLX_MTL_PRAGMA_UNROLL
  for (int c = 0; c < 8; ++c) {
    metal::simdgroup_load(q_mat[c], kv_s + sg * 64u + uint(c) * 8u, ulong(D));
    o_mat[c] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const int q_end = past_len + int(q_idx) + 1;
  const int complete_blks = q_end / 4;
  const int tail_start = complete_blks * 4;
  const int tail_len = q_end - tail_start;
  const int n_blks = (HAS_SPARSE == 1) ? k_sel : complete_blks;
  const int n_tiles = (n_blks + 3) / 4;
  const int ti_start = (int(sp) * n_tiles) / SPLITS;
  const int ti_end = ((int(sp) + 1) * n_tiles) / SPLITS;
  const bool run_tail = (int(sp) == SPLITS - 1) && (tail_len > 0);
  const int ti_loop_end = ti_end + (run_tail ? 1 : 0);
  const size_t blk_base = size_t(q_idx) * size_t(k_sel);

  const device uint8_t* kc_head = k_codes + size_t(kv_h) * size_t(k_cap) * 128u;
  const device half* ks_head = k_scales + size_t(kv_h) * size_t(k_cap) * 4u;
  const device uint8_t* vc_head = v_codes + size_t(kv_h) * size_t(k_cap) * 128u;
  const device half* vs_head = v_scales + size_t(kv_h) * size_t(k_cap) * 4u;

  for (int ti = ti_start; ti < ti_loop_end; ++ti) {
    const bool is_tail = run_tail && (ti == ti_end);
    if (tid < 4u) {
      const int bi = ti * 4 + int(tid);
      tile_blks[tid] = is_tail ? 0 : ((bi >= n_blks) ? -1
          : ((HAS_SPARSE == 1) ? top_blocks[blk_base + size_t(bi)] : bi));
    }
    // Synchronize all 4 simdgroups from the previous iteration's `need_rescale` & `kv_s` reads
    // BEFORE tid 0 resets `need_rescale` for this tile (eliminating the WAR race on sg 1..3).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) atomic_store_explicit(&need_rescale, 0u, memory_order_relaxed);

    // Cooperative K unpack directly into FP16 TG SRAM using constant `kTq4CentroidsH`.
    {
      const uint tok = tid >> 3u;
      const uint ch = tid & 7u;
      const int blk = tile_blks[tok >> 2u];
      const bool valid = is_tail
          ? (int(tok) < tail_len)
          : (blk >= 0 && blk < complete_blks);
      const size_t tpos = is_tail
          ? (size_t(tail_start) + size_t(tok))
          : (size_t(blk) * 4u + size_t(tok & 3u));
      threadgroup half* dst = kv_s + tok * D + ch * 32u;
      if (valid) {
        const uint hb = ch >> 1u;
        const uint hhalf = ch & 1u;
        const half sk = ks_head[tpos * 4u + hb];
        const device uchar4* kp = reinterpret_cast<const device uchar4*>(
            kc_head + tpos * 128u + hb * 32u + hhalf * 16u);
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
          uchar4 b4 = kp[j];
          dst[j * 8u + 0u] = kTq4CentroidsH[b4.x & 0x0Fu] * sk;
          dst[j * 8u + 1u] = kTq4CentroidsH[b4.x >> 4] * sk;
          dst[j * 8u + 2u] = kTq4CentroidsH[b4.y & 0x0Fu] * sk;
          dst[j * 8u + 3u] = kTq4CentroidsH[b4.y >> 4] * sk;
          dst[j * 8u + 4u] = kTq4CentroidsH[b4.z & 0x0Fu] * sk;
          dst[j * 8u + 5u] = kTq4CentroidsH[b4.z >> 4] * sk;
          dst[j * 8u + 6u] = kTq4CentroidsH[b4.w & 0x0Fu] * sk;
          dst[j * 8u + 7u] = kTq4CentroidsH[b4.w >> 4] * sk;
        }
      } else {
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 32u; ++i) dst[i] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    metal::simdgroup_float8x8 s0 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 s1 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    MLX_MTL_PRAGMA_UNROLL
    for (int c = 0; c < 8; ++c) {
      metal::simdgroup_half8x8 k0, k1;
      metal::simdgroup_load(k0, kv_s + sg * 64u + uint(c) * 8u, ulong(D), ulong2(0, 0), true);
      metal::simdgroup_load(k1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, ulong(D), ulong2(0, 0), true);
      metal::simdgroup_multiply_accumulate(s0, q_mat[c], k0, s0);
      metal::simdgroup_multiply_accumulate(s1, q_mat[c], k1, s1);
    }
    metal::simdgroup_store(s0, s_sg + sg * 128u, ulong(BK));
    metal::simdgroup_store(s1, s_sg + sg * 128u + 8u, ulong(BK));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact FP32 online softmax (128 threads = 8 rows x 16 cols) + cooperative V unpack.
    {
      const uint r = tid >> 4u;
      const uint t = tid & 15u;
      const int blk = tile_blks[t >> 2u];
      const bool valid = is_tail
          ? (int(t) < tail_len)
          : (blk >= 0 && blk < complete_blks);
      float sc = -INFINITY;
      if (valid) {
        const uint idx = r * BK + t;
        sc = (s_sg[idx] + s_sg[128u + idx] + s_sg[256u + idx] + s_sg[384u + idx]) * scale;
      }
      float tmax = sc;
      tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(8)));
      tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(4)));
      tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
      tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));
      const float old_m = row_m[r];
      const float new_m = metal::max(old_m, tmax);
      const float alpha = (old_m == -INFINITY) ? 0.0f : metal::exp(old_m - new_m);
      const float p = (sc == -INFINITY) ? 0.0f : metal::exp(sc - new_m);
      const half ph = half(p);
      float tsum = float(ph);
      tsum += metal::simd_shuffle_xor(tsum, ushort(8));
      tsum += metal::simd_shuffle_xor(tsum, ushort(4));
      tsum += metal::simd_shuffle_xor(tsum, ushort(2));
      tsum += metal::simd_shuffle_xor(tsum, ushort(1));
      p_s[r * BK + t] = ph;
      if (t == 0u) {
        if (old_m != -INFINITY && new_m > old_m) {
          atomic_store_explicit(&need_rescale, 1u, memory_order_relaxed);
        }
        diag_m[r * 8u + r] = alpha;
        row_m[r] = new_m;
        row_l[r] = row_l[r] * alpha + tsum;
      }
    }
    {
      const uint tok = tid >> 3u;
      const uint ch = tid & 7u;
      const int blk = tile_blks[tok >> 2u];
      const bool valid = is_tail
          ? (int(tok) < tail_len)
          : (blk >= 0 && blk < complete_blks);
      const size_t tpos = is_tail
          ? (size_t(tail_start) + size_t(tok))
          : (size_t(blk) * 4u + size_t(tok & 3u));
      threadgroup half* dst = kv_s + tok * D + ch * 32u;
      if (valid) {
        const uint hb = ch >> 1u;
        const uint hhalf = ch & 1u;
        const half sv = vs_head[tpos * 4u + hb];
        const device uchar4* vp = reinterpret_cast<const device uchar4*>(
            vc_head + tpos * 128u + hb * 32u + hhalf * 16u);
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
          uchar4 b4 = vp[j];
          dst[j * 8u + 0u] = kTq4CentroidsH[b4.x & 0x0Fu] * sv;
          dst[j * 8u + 1u] = kTq4CentroidsH[b4.x >> 4] * sv;
          dst[j * 8u + 2u] = kTq4CentroidsH[b4.y & 0x0Fu] * sv;
          dst[j * 8u + 3u] = kTq4CentroidsH[b4.y >> 4] * sv;
          dst[j * 8u + 4u] = kTq4CentroidsH[b4.z & 0x0Fu] * sv;
          dst[j * 8u + 5u] = kTq4CentroidsH[b4.z >> 4] * sv;
          dst[j * 8u + 6u] = kTq4CentroidsH[b4.w & 0x0Fu] * sv;
          dst[j * 8u + 7u] = kTq4CentroidsH[b4.w >> 4] * sv;
        }
      } else {
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 32u; ++i) dst[i] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    metal::simdgroup_half8x8 p0, p1;
    metal::simdgroup_load(p0, p_s, ulong(BK));
    metal::simdgroup_load(p1, p_s + 8u, ulong(BK));
    const bool do_scale = (atomic_load_explicit(&need_rescale, memory_order_relaxed) != 0u);
    if (do_scale) {
      metal::simdgroup_float8x8 a_diag;
      metal::simdgroup_load(a_diag, diag_m, 8ul);
      MLX_MTL_PRAGMA_UNROLL
      for (int c = 0; c < 8; ++c) {
        metal::simdgroup_float8x8 scaled;
        metal::simdgroup_multiply(scaled, a_diag, o_mat[c]);
        metal::simdgroup_half8x8 v0, v1;
        metal::simdgroup_load(v0, kv_s + sg * 64u + uint(c) * 8u, ulong(D));
        metal::simdgroup_load(v1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, ulong(D));
        metal::simdgroup_multiply_accumulate(scaled, p0, v0, scaled);
        metal::simdgroup_multiply_accumulate(scaled, p1, v1, scaled);
        o_mat[c] = scaled;
      }
    } else {
      MLX_MTL_PRAGMA_UNROLL
      for (int c = 0; c < 8; ++c) {
        metal::simdgroup_half8x8 v0, v1;
        metal::simdgroup_load(v0, kv_s + sg * 64u + uint(c) * 8u, ulong(D));
        metal::simdgroup_load(v1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, ulong(D));
        metal::simdgroup_multiply_accumulate(o_mat[c], p0, v0, o_mat[c]);
        metal::simdgroup_multiply_accumulate(o_mat[c], p1, v1, o_mat[c]);
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (SPLITS == 1) {
    if (tid < 8u) {
      const float lv = row_l[tid];
      diag_m[tid * 8u + tid] = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    metal::simdgroup_float8x8 inv_diag;
    metal::simdgroup_load(inv_diag, diag_m, 8ul);
    MLX_MTL_PRAGMA_UNROLL
    for (int c = 0; c < 8; ++c) {
      metal::simdgroup_float8x8 norm_o;
      metal::simdgroup_multiply(norm_o, inv_diag, o_mat[c]);
      metal::simdgroup_store(norm_o, out_s + sg * 64u + uint(c) * 8u, ulong(D));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint h_q = uint(q_shape[1]);
    for (uint r = 0u; r < 8u; ++r) {
      const uint g0 = sg * 64u + lane * 2u;
      float a = out_s[r * D + g0];
      float b = out_s[r * D + g0 + 1u];
      tq4_fwht64(a, b, lane);
      const uint q_h = kv_h * 8u + r;
      float oa = a * tq4_sign(g0);
      float ob = b * tq4_sign(g0 + 1u);
      if (HAS_GATE == 1) {
        const size_t out_base = (size_t(q_idx) * size_t(h_q) + size_t(q_h)) * size_t(D);
        oa *= tq4_sigmoid_f32(float(gate[out_base + g0]));
        ob *= tq4_sigmoid_f32(float(gate[out_base + g0 + 1u]));
        device T* op = out_direct + out_base;
        op[g0] = static_cast<T>(oa);
        op[g0 + 1u] = static_cast<T>(ob);
      } else {
        device T* op = out_direct + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D);
        op[g0] = static_cast<T>(oa);
        op[g0 + 1u] = static_cast<T>(ob);
      }
    }
  } else {
    MLX_MTL_PRAGMA_UNROLL
    for (int c = 0; c < 8; ++c) {
      metal::simdgroup_store(o_mat[c], out_s + sg * 64u + uint(c) * 8u, ulong(D));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 8u; ++r) {
      const uint q_h = kv_h * 8u + r;
      const size_t slot = (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(SPLITS) + size_t(sp);
      const uint g0 = sg * 64u + lane * 2u;
      device float* po = part_o + slot * size_t(D);
      po[g0] = out_s[r * D + g0];
      po[g0 + 1u] = out_s[r * D + g0 + 1u];
      if (sg == 0u && lane == 0u) {
        part_m[slot] = row_m[r];
        part_l[slot] = row_l[r];
      }
    }
  }
"""

# Pass 2 for split-K MMA (`SPLITS > 1`): natural-log FP32 merge + inverse H_64 + optional gate.
_TQ4_ATTN_MMA_P2_SRC = r"""
  constexpr uint D = 256u;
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
    const float mv = part_m[base + size_t(sp)];
    if (part_l[base + size_t(sp)] > 0.0f && mv > g_max) g_max = mv;
  }
  float g_l = 0.0f;
  float ga = 0.0f;
  float gb = 0.0f;
  for (int sp = 0; sp < SPLITS; ++sp) {
    const float lv = part_l[base + size_t(sp)];
    if (lv <= 0.0f) continue;
    const float w = metal::exp(part_m[base + size_t(sp)] - g_max);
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
def _get_tq4_attn_mma_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_tq4_attn_mma",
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
        source=_TQ4_ATTN_MMA_SRC,
        header=_TQ4_MMA_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_tq4_attn_mma_p2_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_tq4_attn_mma_p2",
        input_names=["part_o", "part_m", "part_l", "gate", "params"],
        output_names=["out"],
        source=_TQ4_ATTN_MMA_P2_SRC,
        header=_TQ4_HEADER,
        ensure_row_contiguous=True,
    )


def tq4_qsa_attention_mma(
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
    splits: Optional[int] = None,
) -> mx.array:
    """Zero-unpack Hadamard-domain `simdgroup_half8x8` MMA TQ4 attention (`10.58 KB` TG SRAM).

    Ports `oxil_qsa_tq4_mma` with all `e291f9c` fixes intact (`need_rescale` WAR-free barrier,
    FP16-matched `tsum = float(half(p))`, unconditional causal guard on sparse blocks, and
    optional fused `output * sigmoid(gate)` epilogue).

    Args:
      queries:        `(1, h_q, L_q, 256)` BF16/FP16/FP32 (`h_q == 8 * h_kv`).
      k_codes/v_codes: `(1, h_kv, k_cap, 128)` uint8 TQ4 code buffers.
      k_scales/v_scales: `(1, h_kv, k_cap, 4)` float16 TQ4 scale buffers.
      scale:          Attention logit scale (e.g. `1 / sqrt(256)`).
      past_len:       Number of cached tokens preceding `queries[:, :, 0, :]`.
      top_blocks:     Optional `(L_q, k_sel)`, `(1, L_q, k_sel)`, or `(1, 1, L_q, k_sel)` int32
                      block indices for sparse QSA (`HAS_SPARSE=1`). `None` -> dense causal.
      compress_ratio: Tokens per compressed block (must be `4`).
      gate:           Optional `(1, L_q, h_q * 256)` or `(1, L_q, h_q, 256)` output gate.
                      When provided, returns contiguous `(1, L_q, h_q * 256)`.
      splits:         Optional split-K count override (`1` default for prefill `L_q >= 9`).
    """
    if queries.ndim != 4 or int(queries.shape[0]) != 1:
        raise ValueError(f"tq4_qsa_attention_mma requires queries shape (1, h_q, L_q, 256), got {queries.shape}")
    dt = queries.dtype
    if dt not in (mx.bfloat16, mx.float16, mx.float32):
        raise ValueError(f"tq4_qsa_attention_mma expects BF16/FP16/FP32 queries, got {dt}")

    h_q = int(queries.shape[1])
    l_q = int(queries.shape[2])
    d = int(queries.shape[3])
    if d != 256:
        raise ValueError(f"tq4_qsa_attention_mma requires head_dim == 256, got {d}")
    if int(compress_ratio) != 4:
        raise ValueError(f"tq4_qsa_attention_mma requires compress_ratio == 4, got {compress_ratio}")
    if k_codes.ndim != 4 or int(k_codes.shape[0]) != 1:
        raise ValueError(f"tq4_qsa_attention_mma requires k_codes shape (1, h_kv, k_cap, 128), got {k_codes.shape}")
    h_kv = int(k_codes.shape[1])
    k_cap = int(k_codes.shape[2])
    if h_q != h_kv * 8:
        raise ValueError(f"tq4_qsa_attention_mma requires GQA=8 (h_q == 8 * h_kv), got h_q={h_q}, h_kv={h_kv}")
    if int(k_codes.shape[3]) != 128 or tuple(int(s) for s in v_codes.shape) != tuple(int(s) for s in k_codes.shape):
        raise ValueError(f"Invalid TQ4 code shapes: k_codes={k_codes.shape}, v_codes={v_codes.shape}")
    expected_scales = (1, h_kv, k_cap, 4)
    if tuple(int(s) for s in k_scales.shape) != expected_scales or tuple(int(s) for s in v_scales.shape) != expected_scales:
        raise ValueError(
            f"Invalid TQ4 scale shapes: k_scales={k_scales.shape}, v_scales={v_scales.shape}, expected={expected_scales}"
        )
    if k_codes.dtype != mx.uint8 or v_codes.dtype != mx.uint8:
        raise ValueError(f"TQ4 codes must be uint8, got k={k_codes.dtype}, v={v_codes.dtype}")
    if k_scales.dtype != mx.float16 or v_scales.dtype != mx.float16:
        raise ValueError(f"TQ4 scales must be float16, got k={k_scales.dtype}, v={v_scales.dtype}")

    past = int(past_len)
    if past < 0 or past + l_q > k_cap:
        raise ValueError(f"Invalid past_len={past} for l_q={l_q} and k_cap={k_cap}")

    has_gate = gate is not None
    gate_arg = _normalize_tq4_gate(gate, l_q, h_q, d) if gate is not None else _get_dummy_gate(dt)
    out_shape = (1, l_q, h_q * d) if has_gate else (1, h_q, l_q, d)
    if l_q == 0:
        return mx.zeros(out_shape, dtype=dt)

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
        n_blks_est = k_sel
    else:
        tb_arg = _get_dummy_top_blocks()
        k_sel = 1
        has_sparse = False
        n_blks_est = (past + l_q) // 4

    if splits is not None:
        eff_splits = int(splits)
        if eff_splits < 1:
            raise ValueError(f"splits must be >= 1, got {splits}")
    else:
        eff_splits = 4 if (l_q <= 8 and n_blks_est >= 64) else 1

    queries = mx.contiguous(queries)
    p1_params = _get_i32_params(l_q, k_cap, k_sel, past)
    scale_arr = _get_scale_arr(scale)

    direct_shape = out_shape if eff_splits == 1 else (1,)
    po_shape = (h_q, l_q, eff_splits, d) if eff_splits > 1 else (1,)
    pm_shape = (h_q, l_q, eff_splits) if eff_splits > 1 else (1,)

    k_mma = _get_tq4_attn_mma_kernel()
    p1 = k_mma(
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
            ("HAS_SPARSE", 1 if has_sparse else 0),
            ("SPLITS", eff_splits),
            ("HAS_GATE", 1 if has_gate else 0),
        ],
        output_shapes=[direct_shape, po_shape, pm_shape, pm_shape],
        output_dtypes=[dt, mx.float32, mx.float32, mx.float32],
        grid=(32, 4 * h_kv, l_q * eff_splits),
        threadgroup=(32, 4, 1),
    )
    if eff_splits == 1:
        return p1[0]

    p2_params = _get_i32_params(l_q, h_q)
    k_p2 = _get_tq4_attn_mma_p2_kernel()
    return k_p2(
        inputs=[p1[1], p1[2], p1[3], gate_arg, p2_params],
        template=[
            ("T", dt),
            ("TG", gate_arg.dtype),
            ("SPLITS", eff_splits),
            ("HAS_GATE", 1 if has_gate else 0),
        ],
        output_shapes=[out_shape],
        output_dtypes=[dt],
        grid=(32, 4 * h_q, l_q),
        threadgroup=(32, 4, 1),
    )[0]


def _build_sparse_qsa_bool_mask(
    top_blocks: mx.array,
    past_len: int,
    l_q: int,
    kv_len: int,
    compress_ratio: int,
    tree_mask_u32: Optional[mx.array] = None,
) -> mx.array:
    """Build exact sparse causal boolean mask `(B, 1, L_q, kv_len)` from `top_blocks` (+ optional tree).

    Honors complete selected blocks `< (past_len + q_idx + 1) // compress_ratio` (or `< past_len // compress_ratio`
    when `tree_mask_u32 is not None`) plus each query's own incomplete causal tail.
    """
    tb = top_blocks
    if tb.ndim == 4 and int(tb.shape[1]) == 1:
        tb = tb[:, 0, :, :]
    elif tb.ndim == 2:
        tb = tb[None, :, :]
    if tb.ndim != 3 or int(tb.shape[1]) != l_q:
        raise ValueError(
            f"top_blocks must have shape ({l_q}, k_sel), (B, {l_q}, k_sel), or "
            f"(B, 1, {l_q}, k_sel); got {top_blocks.shape}"
        )
    b = int(tb.shape[0])
    k_sel = int(tb.shape[2])
    comp = int(compress_ratio)
    tb_i32 = tb.astype(mx.int32)

    q_abs = mx.arange(past_len, past_len + l_q, dtype=mx.int32)[:, None]
    if tree_mask_u32 is not None:
        complete_blks = mx.full((l_q, 1), past_len // comp, dtype=mx.int32)
    else:
        complete_blks = (q_abs + 1) // comp
    n_blocks = kv_len // comp
    k_pos = mx.arange(kv_len, dtype=mx.int32)[None, :]

    if k_sel > 0 and n_blocks > 0:
        valid = (tb_i32 >= 0) & (tb_i32 < complete_blks[None, :, :]) & (tb_i32 < n_blocks)
        safe_idx = mx.where(valid, tb_i32, mx.zeros_like(tb_i32))
        blk_mask = mx.zeros((b, l_q, n_blocks), dtype=mx.int32)
        b_idx = mx.arange(b, dtype=mx.int32)[:, None, None]
        q_idx = mx.arange(l_q, dtype=mx.int32)[None, :, None]
        blk_mask = blk_mask.at[b_idx, q_idx, safe_idx].add(valid.astype(mx.int32))
        tok_mask = mx.repeat(blk_mask > 0, comp, axis=-1)
        if n_blocks * comp < kv_len:
            pad_tail = mx.zeros((b, l_q, kv_len - n_blocks * comp), dtype=mx.bool_)
            tok_mask = mx.concatenate([tok_mask, pad_tail], axis=-1)
    else:
        tok_mask = mx.zeros((b, l_q, kv_len), dtype=mx.bool_)

    tail_mask = (k_pos >= complete_blks * comp) & (k_pos <= q_abs)
    causal_mask = (tok_mask | tail_mask[None, :, :]) & (k_pos <= q_abs)[None, :, :]
    out_mask = causal_mask[:, None, :, :]
    if tree_mask_u32 is not None:
        out_mask = out_mask & _build_tq4_tree_bool_mask(tree_mask_u32, past_len, l_q, kv_len)
    return out_mask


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

    def compact_commit(
        self,
        past_len: int,
        commit_indices: Sequence[int],
        verify_len: int,
    ) -> None:
        """Compact TQ4 buffers along strictly-ascending `commit_indices` and set `offset = past_len + keep`.

        Moves `[..., past_len + idx[i], :]` -> `[..., past_len + i, :]` for `k_codes`, `k_scales`,
        `v_codes`, and `v_scales`. Fast no-op copy when `commit_indices == list(range(keep))`.
        """
        past = int(past_len)
        vlen = int(verify_len)
        indices = [int(idx) for idx in commit_indices]
        keep = len(indices)
        if past < 0 or vlen < 0:
            raise ValueError(f"Invalid past_len={past} or verify_len={vlen}")
        for i, idx in enumerate(indices):
            if idx < 0 or idx >= vlen:
                raise ValueError(
                    f"commit_indices[{i}]={idx} out of range [0, {vlen})"
                )
            if i > 0 and idx <= indices[i - 1]:
                raise ValueError(f"commit_indices must be strictly ascending, got {indices}")

        if keep == 0:
            self.offset = past
            return

        if self.k_codes is None:
            raise ValueError("TQ4KVCache is empty; cannot compact_commit non-empty commit_indices")
        assert self.k_scales is not None and self.v_codes is not None and self.v_scales is not None
        cap = int(self.k_codes.shape[2])
        if past + indices[-1] >= cap:
            raise ValueError(
                f"commit_indices[-1]={indices[-1]} with past_len={past} exceeds capacity {cap}"
            )

        first_diff = next((i for i, idx in enumerate(indices) if idx != i), keep)
        if first_diff < keep:
            src_pos = mx.array([past + idx for idx in indices[first_diff:]], dtype=mx.int32)
            dst_start = past + first_diff
            dst_end = past + keep
            self.k_codes[..., dst_start:dst_end, :] = mx.take(self.k_codes, src_pos, axis=2)
            self.k_scales[..., dst_start:dst_end, :] = mx.take(self.k_scales, src_pos, axis=2)
            self.v_codes[..., dst_start:dst_end, :] = mx.take(self.v_codes, src_pos, axis=2)
            self.v_scales[..., dst_start:dst_end, :] = mx.take(self.v_scales, src_pos, axis=2)

        self.offset = past + keep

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
        tree_mask: Optional[Union[mx.array, Sequence[int]]] = None,
    ) -> mx.array:
        """Compute attention using fast-paths over TQ4 buffers or raw cold-prefill KV.

        Fast-path 1 (cold prefill, zero overhead):
          When `raw_kv is not None and past_len == 0 and L_q > 8 and tree_mask is None` and
          `COASTLINE_TQ4_EXACT_COLD_PARITY=0` (default), runs `_sdpa_prefill_maybe_fused`
          directly on `raw_kv` (honoring `top_blocks` via an exact sparse boolean mask if passed).
        Fast-path 2 (fused Hadamard-domain Metal decode / verify / tree verify / short multi-turn packed prefill):
          When `B == 1, h_q == 16, h_kv == 2, D == 256` and mask is causal/None or
          `top_blocks`/`tree_mask` is provided, runs `tq4_qsa_attention` directly on packed 4-bit buffers
          for `L_q <= 8` (or `L_q <= 16` with `tree_mask`) AND (when `COASTLINE_TQ4_PACKED_PREFILL=1`)
          for short multi-turn prefill (`past_len > 0, 8 < L_q <= 64`) whenever `top_blocks is not None`
          or dense `128 <= kL <= 2048`.
          When `gate` is provided, fuses `attn * sigmoid(gate)` and returns `(1, L_q, h_q * D)`.
        Fast-path 3 (P0.1 sparse prefill `L_q > 8` outside `packed_prefill_ok`, non-tree):
          Never silently discards `top_blocks`! Routes standard Qwen4 QSA geometry (`B=1, 16Q/2KV,
          D=256, compress_ratio=4`) to zero-unpack `tq4_qsa_attention_mma` when
          `COASTLINE_TQ4_MMA_PREFILL=1` (default), or applies the exact sparse boolean mask over
          `fetch_unpacked` + `_sdpa_prefill_maybe_fused` otherwise.
        Fallback (dense prefill / arbitrary mask / non-standard geometry):
          Unpacks active TQ4 KV to `queries.dtype` and runs `_sdpa_prefill_maybe_fused`
          (always building an exact sparse/tree boolean mask if `top_blocks` or `tree_mask` is not None).
        """
        l_q = int(queries.shape[2])
        eff_past_len = (self.offset - l_q) if past_len is None else int(past_len)
        tm_u32 = _normalize_tq4_tree_mask(tree_mask, l_q) if tree_mask is not None else None

        # Fast-path 1: Cold prefill directly over unquantized raw_kv (unless exact TQ4 cold parity or tree requested)
        if (
            raw_kv is not None
            and eff_past_len == 0
            and l_q > 8
            and tm_u32 is None
            and not tq4_exact_cold_parity_enabled()
        ):
            eff_mask = (
                _build_sparse_qsa_bool_mask(
                    top_blocks, eff_past_len, l_q, int(raw_kv[0].shape[2]), compress_ratio
                )
                if top_blocks is not None
                else mask
            )
            out = _sdpa_prefill_maybe_fused(
                queries, raw_kv[0], raw_kv[1], scale=scale, mask=eff_mask
            )
            return _apply_gate_fallback(out, gate, queries.dtype) if gate is not None else out

        # Fast-path 2: Fused Hadamard-domain Metal TQ4 attention (decode, verify, tree verify, short multi-turn packed prefill)
        mask_ok = (
            mask is None
            or (isinstance(mask, str) and mask == "causal")
            or top_blocks is not None
            or tm_u32 is not None
        )
        total_kv = eff_past_len + l_q
        std_tq4_geom = (
            int(queries.shape[0]) == 1
            and int(queries.shape[1]) == 16
            and self.k_codes is not None
            and self.k_scales is not None
            and self.v_codes is not None
            and self.v_scales is not None
            and int(self.k_codes.shape[1]) == 2
            and int(queries.shape[3]) == 256
            and eff_past_len >= 0
            and total_kv <= int(self.k_codes.shape[2])
        )
        packed_prefill_ok = (
            8 < l_q <= 64
            and tq4_packed_prefill_enabled()
            and eff_past_len > 0
            and (top_blocks is not None or (128 <= total_kv <= 2048))
        )
        tree_verify_ok = tm_u32 is not None and l_q <= 16
        if std_tq4_geom and (l_q <= 8 or tree_verify_ok or packed_prefill_ok) and mask_ok:
            assert (
                self.k_codes is not None
                and self.k_scales is not None
                and self.v_codes is not None
                and self.v_scales is not None
            )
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
                tree_mask=tm_u32,
            )

        # Fast-path 3 (P0.1): Sparse prefill (`top_blocks is not None`, `L_q > 8`, outside `packed_prefill_ok`).
        # NEVER silently discard `top_blocks`!
        if top_blocks is not None and l_q > 8:
            if (
                tm_u32 is None
                and _should_use_tq4_mma_prefill(total_kv)
                and std_tq4_geom
                and int(compress_ratio) == 4
            ):
                assert (
                    self.k_codes is not None
                    and self.k_scales is not None
                    and self.v_codes is not None
                    and self.v_scales is not None
                )
                return tq4_qsa_attention_mma(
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
            keys, values = self.fetch_unpacked(out_dtype=queries.dtype)
            sparse_mask = _build_sparse_qsa_bool_mask(
                top_blocks,
                eff_past_len,
                l_q,
                int(keys.shape[2]),
                compress_ratio,
                tree_mask_u32=tm_u32,
            )
            out = _sdpa_prefill_maybe_fused(
                queries, keys, values, scale=scale, mask=sparse_mask
            )
            return _apply_gate_fallback(out, gate, queries.dtype) if gate is not None else out

        # Fallback: unpack active KV and run MLX SDPA (still honoring `top_blocks` and `tree_mask` if non-standard geometry)
        keys, values = self.fetch_unpacked(out_dtype=queries.dtype)
        if top_blocks is not None:
            eff_mask = _build_sparse_qsa_bool_mask(
                top_blocks,
                eff_past_len,
                l_q,
                int(keys.shape[2]),
                compress_ratio,
                tree_mask_u32=tm_u32,
            )
        elif tm_u32 is not None:
            eff_mask = _build_tq4_tree_bool_mask(tm_u32, eff_past_len, l_q, int(keys.shape[2]))
        else:
            eff_mask = mask
        out = _sdpa_prefill_maybe_fused(
            queries, keys, values, scale=scale, mask=eff_mask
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
