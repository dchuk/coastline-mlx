"""Ultra-fast Apple Silicon Metal Coastline GEMV / Small-Batch GEMM Kernel Suite for MLX.

Computes rotated Coastline projections directly from bit-packed L=12 circular cyclic
codebook weights with zero materialized weight matrices for decode (B=1) and small-batch
(2 <= B <= 8), plus coalesced dense-unpack + MLX matmul for large-batch prefill:

    y_rot[b, r] = (sum_{c=0..n-1} x_rot[b, c] * lut[state_idx[r, c]]) * row_alpha[r]

All dot-product accumulations and row_alpha multiplications execute in FP32 (`float`)
with FP16 (`half`) 4,096-entry LUT (exact 8 KB per matrix) and native `extract_bits`
register-window decoding (zero sequential dependency within each 8-weight half-row).

Implemented Kernel Variants:
  - V1 (`cquant_gemv_v1_raw`):         Raw disk `[m*n//256, 56/64]` uint8 baseline + TG LUT.
  - V2 (`cquant_gemv_v2_soa_tg`):      Coalesced SoA uint32 + cooperative 8 KB TG LUT + Split-K.
  - V3 (`cquant_gemv_v3_soa_l1`):      Coalesced SoA uint32 + direct L1/constant LUT + Split-K
                                     (zero TG memory & zero barriers when `num_sg == 1`).
  - V4 (`cquant_gemv_v4_vec`):         Wide coalesced `uint2` (1.75 bpw) / `uint4` (2.00 bpw)
                                     loads + optional TG LUT + Split-K.
  - V5 (`cquant_gemv_v5_hyb_175`,      M4 Max cold-DRAM champion: 0-divergence hybrid paired-LUT
        `cquant_dual_gemv_v5_hyb_175`, dual-pipe (`tg_p1` 32 KB TG SRAM + `p2` 64 KB L1 for 1.75 bpw;
        `cquant_gemv_v5_hyb_200`):     `tg_lut` 8 KB TG SRAM + `p2` 64 KB L1 for 2.00 bpw) with
                                     2-way interleaved `float2` FMA & MT-per-SG / K-split scheduling.
  - Dual (`cquant_dual_gemv_175`):     Legacy fused dual 1.75 bpw GEMV (fallback when `u2` or no paired LUTs).
  - Small-B (`cquant_gemm_small_b`):   Weight-stationary fused GEMM for 2 <= B <= 8
                                     (with V5 `HYB-Paired` dual-pipe path when paired LUTs provided).
  - Prefill (`cquant_unpack_soa_v5_to_dense` / `cquant_unpack_soa_to_dense` /
             `cquant_unpack_raw_to_dense`): Fast vectorized dense unpack into `mx.matmul` + FP32 `row_alpha` for B > 8.
  - Unified (`cquant_linear_rot`):     Automatic shape/batch/layout dispatcher prioritizing V5
                                     `HYB-Paired` on B=1, `small_b` on 2 <= B <= 8, dense on B > 8.
"""

from __future__ import annotations

import functools
from typing import Any, Dict, Optional, Tuple

import mlx.core as mx


# ==============================================================================
# 0. Module-Level Tunable Dispatch Config (Updated by bench_mlx_kernels.py)
# ==============================================================================

DEFAULT_GEMV_CONFIG: Dict[Any, Dict[str, Any]] = {
    # All 9 Qwen3.8-27B backbone shapes (1.75 bpw) + lm_head (2.00 bpw)
    # Keys: (m, n, bpw_int) where bpw_int is 175 (1.75 bpw) or 200 (2.00 bpw)
    (48, 5120, 175): {
        "variant": "v3",
        "num_sg": 5,
        "m_tiles_per_tg": 1,
        "split_k": 1,
        "use_tg_lut": False,
    },
    (1024, 5120, 175): {
        "variant": "v3",
        "num_sg": 2,
        "m_tiles_per_tg": 1,
        "split_k": 2,
        "use_tg_lut": False,
    },
    (5120, 6144, 175): {
        "variant": "v3",
        "num_sg": 4,
        "m_tiles_per_tg": 1,
        "split_k": 1,
        "use_tg_lut": False,
    },
    (6144, 5120, 175): {
        "variant": "v3",
        "num_sg": 2,
        "m_tiles_per_tg": 1,
        "split_k": 1,
        "use_tg_lut": False,
    },
    (10240, 5120, 175): {
        "variant": "v3",
        "num_sg": 2,
        "m_tiles_per_tg": 1,
        "split_k": 1,
        "use_tg_lut": False,
    },
    (12288, 5120, 175): {
        "variant": "v3",
        "num_sg": 2,
        "m_tiles_per_tg": 1,
        "split_k": 1,
        "use_tg_lut": False,
    },
    (17408, 5120, 175): {
        "variant": "v3",
        "num_sg": 2,
        "m_tiles_per_tg": 1,
        "split_k": 1,
        "use_tg_lut": False,
    },
    (5120, 17408, 175): {
        "variant": "v3",
        "num_sg": 2,
        "m_tiles_per_tg": 1,
        "split_k": 1,
        "use_tg_lut": False,
    },
    (248320, 5120, 200): {
        "variant": "v3",
        "num_sg": 2,
        "m_tiles_per_tg": 1,
        "split_k": 1,
        "use_tg_lut": False,
    },
    "default_175": {
        "variant": "v3",
        "num_sg": 2,
        "m_tiles_per_tg": 1,
        "split_k": 1,
        "use_tg_lut": False,
    },
    "default_200": {
        "variant": "v3",
        "num_sg": 2,
        "m_tiles_per_tg": 1,
        "split_k": 1,
        "use_tg_lut": False,
    },
}


def _normalize_bpw(bpw: float) -> int:
    b = round(float(bpw), 3)
    if b == 1.750:
        return 175
    if b == 2.000:
        return 200
    raise ValueError(f"Unsupported Coastline bpw={bpw}; expected 1.75 or 2.00")


def _compile_opts(math_mode: str) -> Optional[Dict[str, str]]:
    if math_mode not in ("safe", "relaxed", "fast"):
        raise ValueError(f"Unsupported math_mode={math_mode!r}; expected 'safe', 'relaxed', or 'fast'")
    return {"math_mode": math_mode}


def _prepare_lut(lut: mx.array) -> mx.array:
    if lut.dtype != mx.float16:
        lut = lut.astype(mx.float16)
    return lut


# ==============================================================================
# 0b. Paired FP16 LUT Builders for V5 HYB-Paired Kernels (Cached Static Indices)
# ==============================================================================

_IDX13: Optional[Tuple[mx.array, mx.array]] = None
_IDX14: Optional[Tuple[mx.array, mx.array]] = None


def _get_idx13() -> Tuple[mx.array, mx.array]:
    global _IDX13
    if _IDX13 is None:
        idx = mx.arange(8192, dtype=mx.int32)
        hi = mx.right_shift(idx, 1)
        lo = mx.bitwise_and(idx, 0xFFF)
        mx.eval(hi, lo)
        _IDX13 = (hi, lo)
    return _IDX13


def _get_idx14() -> Tuple[mx.array, mx.array]:
    global _IDX14
    if _IDX14 is None:
        idx = mx.arange(16384, dtype=mx.int32)
        hi = mx.right_shift(idx, 2)
        lo = mx.bitwise_and(idx, 0xFFF)
        mx.eval(hi, lo)
        _IDX14 = (hi, lo)
    return _IDX14


def build_paired_luts_175(lut: mx.array) -> Tuple[mx.array, mx.array]:
    """Build contiguous paired FP16 LUTs for V5 `HYB-Paired` 1.75 bpw decoding.

    Args:
        lut: `[4096]` FP16 (or castable) base codebook LUT.

    Returns:
        `(lut_p1, lut_p2)`:
          - `lut_p1`: `[8192, 2]` `float16` (`32 KB`, 13-bit pair for `s_t = 1`:
                      `lut_p1[i] = [lut[i >> 1], lut[i & 0xFFF]]`)
          - `lut_p2`: `[16384, 2]` `float16` (`64 KB`, 14-bit pair for `s_t = 2`:
                      `lut_p2[i] = [lut[i >> 2], lut[i & 0xFFF]]`)
    """
    lut_f16 = _prepare_lut(lut).reshape(-1)
    assert lut_f16.shape == (4096,), f"Expected 4096-entry LUT, got shape {lut.shape}"
    hi13, lo13 = _get_idx13()
    hi14, lo14 = _get_idx14()
    lut_p1 = mx.contiguous(mx.stack([lut_f16[hi13], lut_f16[lo13]], axis=-1))
    lut_p2 = mx.contiguous(mx.stack([lut_f16[hi14], lut_f16[lo14]], axis=-1))
    return lut_p1, lut_p2


def build_paired_lut_200(lut: mx.array) -> mx.array:
    """Build contiguous 14-bit paired FP16 LUT (`[16384, 2]`, `64 KB`) for V5 2.00 bpw decoding.

    `lut_p2[i] = [lut[i >> 2], lut[i & 0xFFF]]` for `s_t = 2` transitions.
    """
    lut_f16 = _prepare_lut(lut).reshape(-1)
    assert lut_f16.shape == (4096,), f"Expected 4096-entry LUT, got shape {lut.shape}"
    hi14, lo14 = _get_idx14()
    return mx.contiguous(mx.stack([lut_f16[hi14], lut_f16[lo14]], axis=-1))


# ==============================================================================
# 1. Shared Metal Headers (Bit-Exact Register-Window Coastline L=12 Decoders)
# ==============================================================================

_Coastline_GEMV_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

inline uint32_t cquant_bswap32(uint32_t v) {
    return ((v & 0x000000FFu) << 24) |
           ((v & 0x0000FF00u) <<  8) |
           ((v & 0x00FF0000u) >>  8) |
           ((v & 0xFF000000u) >> 24);
}

// -----------------------------------------------------------------------------
// 1.75 bpw: 8-weight half-row FMA (s_t = [2,2,2,1, 2,2,2,1] -> 14 bits -> w26)
// Two interleaved FMA chains break serial latency while keeping 1 extra reg.
// -----------------------------------------------------------------------------
inline float cquant175_halfrow_tg(
    uint32_t w26,
    const threadgroup half* lut,
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7,
    float acc)
{
    acc = fma(float(lut[extract_bits(w26, 12, 12)]), x0, acc);
    float p1 = float(lut[extract_bits(w26, 10, 12)]) * x1;
    acc = fma(float(lut[extract_bits(w26,  8, 12)]), x2, acc);
    p1  = fma(float(lut[extract_bits(w26,  7, 12)]), x3, p1);
    acc = fma(float(lut[extract_bits(w26,  5, 12)]), x4, acc);
    p1  = fma(float(lut[extract_bits(w26,  3, 12)]), x5, p1);
    acc = fma(float(lut[extract_bits(w26,  1, 12)]), x6, acc);
    p1  = fma(float(lut[w26 & 0xFFFu]),              x7, p1);
    return acc + p1;
}

inline float cquant175_halfrow_dev(
    uint32_t w26,
    const device half* lut,
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7,
    float acc)
{
    acc = fma(float(lut[extract_bits(w26, 12, 12)]), x0, acc);
    float p1 = float(lut[extract_bits(w26, 10, 12)]) * x1;
    acc = fma(float(lut[extract_bits(w26,  8, 12)]), x2, acc);
    p1  = fma(float(lut[extract_bits(w26,  7, 12)]), x3, p1);
    acc = fma(float(lut[extract_bits(w26,  5, 12)]), x4, acc);
    p1  = fma(float(lut[extract_bits(w26,  3, 12)]), x5, p1);
    acc = fma(float(lut[extract_bits(w26,  1, 12)]), x6, acc);
    p1  = fma(float(lut[w26 & 0xFFFu]),              x7, p1);
    return acc + p1;
}

// Decode 8 rows (16 half-rows = 224 bits = 7 uint32 big-endian words u0..u6)
inline void cquant175_8rows_tg(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
    uint32_t u4, uint32_t u5, uint32_t u6,
    thread uint32_t& s,
    const threadgroup half* lut,
    const thread float* x,
    thread float* acc8)
{
    uint32_t w26;
    // Row 0: h=0, h=1
    w26 = ((s & 0xFFFu) << 14) | (u0 >> 18);
    acc8[0] = cquant175_halfrow_tg(w26, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc8[0]);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u0, 4, 14);
    acc8[0] = cquant175_halfrow_tg(w26, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc8[0]);

    // Row 1: h=2, h=3
    w26 = ((w26 & 0xFFFu) << 14) | (((u0 & 0xFu) << 10) | (u1 >> 22));
    acc8[1] = cquant175_halfrow_tg(w26, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc8[1]);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u1, 8, 14);
    acc8[1] = cquant175_halfrow_tg(w26, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc8[1]);

    // Row 2: h=4, h=5
    w26 = ((w26 & 0xFFFu) << 14) | (((u1 & 0xFFu) << 6) | (u2 >> 26));
    acc8[2] = cquant175_halfrow_tg(w26, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc8[2]);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u2, 12, 14);
    acc8[2] = cquant175_halfrow_tg(w26, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc8[2]);

    // Row 3: h=6, h=7
    w26 = ((w26 & 0xFFFu) << 14) | (((u2 & 0xFFFu) << 2) | (u3 >> 30));
    acc8[3] = cquant175_halfrow_tg(w26, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc8[3]);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u3, 16, 14);
    acc8[3] = cquant175_halfrow_tg(w26, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc8[3]);

    // Row 4: h=8, h=9
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u3, 2, 14);
    acc8[4] = cquant175_halfrow_tg(w26, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc8[4]);
    w26 = ((w26 & 0xFFFu) << 14) | (((u3 & 0x3u) << 12) | (u4 >> 20));
    acc8[4] = cquant175_halfrow_tg(w26, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc8[4]);

    // Row 5: h=10, h=11
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u4, 6, 14);
    acc8[5] = cquant175_halfrow_tg(w26, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc8[5]);
    w26 = ((w26 & 0xFFFu) << 14) | (((u4 & 0x3Fu) << 8) | (u5 >> 24));
    acc8[5] = cquant175_halfrow_tg(w26, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc8[5]);

    // Row 6: h=12, h=13
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u5, 10, 14);
    acc8[6] = cquant175_halfrow_tg(w26, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc8[6]);
    w26 = ((w26 & 0xFFFu) << 14) | (((u5 & 0x3FFu) << 4) | (u6 >> 28));
    acc8[6] = cquant175_halfrow_tg(w26, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc8[6]);

    // Row 7: h=14, h=15
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u6, 14, 14);
    acc8[7] = cquant175_halfrow_tg(w26, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc8[7]);
    w26 = ((w26 & 0xFFFu) << 14) | (u6 & 0x3FFFu);
    acc8[7] = cquant175_halfrow_tg(w26, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc8[7]);

    s = w26;
}

inline void cquant175_8rows_dev(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
    uint32_t u4, uint32_t u5, uint32_t u6,
    thread uint32_t& s,
    const device half* lut,
    const thread float* x,
    thread float* acc8)
{
    uint32_t w26;
    // Row 0: h=0, h=1
    w26 = ((s & 0xFFFu) << 14) | (u0 >> 18);
    acc8[0] = cquant175_halfrow_dev(w26, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc8[0]);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u0, 4, 14);
    acc8[0] = cquant175_halfrow_dev(w26, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc8[0]);

    // Row 1: h=2, h=3
    w26 = ((w26 & 0xFFFu) << 14) | (((u0 & 0xFu) << 10) | (u1 >> 22));
    acc8[1] = cquant175_halfrow_dev(w26, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc8[1]);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u1, 8, 14);
    acc8[1] = cquant175_halfrow_dev(w26, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc8[1]);

    // Row 2: h=4, h=5
    w26 = ((w26 & 0xFFFu) << 14) | (((u1 & 0xFFu) << 6) | (u2 >> 26));
    acc8[2] = cquant175_halfrow_dev(w26, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc8[2]);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u2, 12, 14);
    acc8[2] = cquant175_halfrow_dev(w26, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc8[2]);

    // Row 3: h=6, h=7
    w26 = ((w26 & 0xFFFu) << 14) | (((u2 & 0xFFFu) << 2) | (u3 >> 30));
    acc8[3] = cquant175_halfrow_dev(w26, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc8[3]);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u3, 16, 14);
    acc8[3] = cquant175_halfrow_dev(w26, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc8[3]);

    // Row 4: h=8, h=9
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u3, 2, 14);
    acc8[4] = cquant175_halfrow_dev(w26, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc8[4]);
    w26 = ((w26 & 0xFFFu) << 14) | (((u3 & 0x3u) << 12) | (u4 >> 20));
    acc8[4] = cquant175_halfrow_dev(w26, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc8[4]);

    // Row 5: h=10, h=11
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u4, 6, 14);
    acc8[5] = cquant175_halfrow_dev(w26, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc8[5]);
    w26 = ((w26 & 0xFFFu) << 14) | (((u4 & 0x3Fu) << 8) | (u5 >> 24));
    acc8[5] = cquant175_halfrow_dev(w26, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc8[5]);

    // Row 6: h=12, h=13
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u5, 10, 14);
    acc8[6] = cquant175_halfrow_dev(w26, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc8[6]);
    w26 = ((w26 & 0xFFFu) << 14) | (((u5 & 0x3FFu) << 4) | (u6 >> 28));
    acc8[6] = cquant175_halfrow_dev(w26, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc8[6]);

    // Row 7: h=14, h=15
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u6, 14, 14);
    acc8[7] = cquant175_halfrow_dev(w26, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc8[7]);
    w26 = ((w26 & 0xFFFu) << 14) | (u6 & 0x3FFFu);
    acc8[7] = cquant175_halfrow_dev(w26, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc8[7]);

    s = w26;
}

// -----------------------------------------------------------------------------
// 2.00 bpw: 16-weight full-row FMA from 1 uint32 word (s_t = [2]*16 -> two w28)
// -----------------------------------------------------------------------------
inline float cquant200_halfrow_tg(
    uint32_t w28,
    const threadgroup half* lut,
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7,
    float acc)
{
    acc = fma(float(lut[extract_bits(w28, 14, 12)]), x0, acc);
    float p1 = float(lut[extract_bits(w28, 12, 12)]) * x1;
    acc = fma(float(lut[extract_bits(w28, 10, 12)]), x2, acc);
    p1  = fma(float(lut[extract_bits(w28,  8, 12)]), x3, p1);
    acc = fma(float(lut[extract_bits(w28,  6, 12)]), x4, acc);
    p1  = fma(float(lut[extract_bits(w28,  4, 12)]), x5, p1);
    acc = fma(float(lut[extract_bits(w28,  2, 12)]), x6, acc);
    p1  = fma(float(lut[w28 & 0xFFFu]),              x7, p1);
    return acc + p1;
}

inline float cquant200_halfrow_dev(
    uint32_t w28,
    const device half* lut,
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7,
    float acc)
{
    acc = fma(float(lut[extract_bits(w28, 14, 12)]), x0, acc);
    float p1 = float(lut[extract_bits(w28, 12, 12)]) * x1;
    acc = fma(float(lut[extract_bits(w28, 10, 12)]), x2, acc);
    p1  = fma(float(lut[extract_bits(w28,  8, 12)]), x3, p1);
    acc = fma(float(lut[extract_bits(w28,  6, 12)]), x4, acc);
    p1  = fma(float(lut[extract_bits(w28,  4, 12)]), x5, p1);
    acc = fma(float(lut[extract_bits(w28,  2, 12)]), x6, acc);
    p1  = fma(float(lut[w28 & 0xFFFu]),              x7, p1);
    return acc + p1;
}

inline float cquant200_row_tg(
    uint32_t u,
    thread uint32_t& s,
    const threadgroup half* lut,
    const thread float* x,
    float acc)
{
    uint32_t w28 = ((s & 0xFFFu) << 16) | (u >> 16);
    acc = cquant200_halfrow_tg(w28, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc);
    w28 = ((w28 & 0xFFFu) << 16) | (u & 0xFFFFu);
    acc = cquant200_halfrow_tg(w28, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc);
    s = w28;
    return acc;
}

inline float cquant200_row_dev(
    uint32_t u,
    thread uint32_t& s,
    const device half* lut,
    const thread float* x,
    float acc)
{
    uint32_t w28 = ((s & 0xFFFu) << 16) | (u >> 16);
    acc = cquant200_halfrow_dev(w28, lut, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], acc);
    w28 = ((w28 & 0xFFFu) << 16) | (u & 0xFFFFu);
    acc = cquant200_halfrow_dev(w28, lut, x[8], x[9], x[10], x[11], x[12], x[13], x[14], x[15], acc);
    s = w28;
    return acc;
}
"""


_Coastline_V5_HYB_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// -----------------------------------------------------------------------------
// Vectorized 128-bit activation loaders (`xp` is always >= 16B aligned on N%512)
// -----------------------------------------------------------------------------
inline float2 cquant_unpack_bf16x2_to_f32(uint32_t w) {
    ushort2 u = as_type<ushort2>(w);
    return float2(float(as_type<bfloat16_t>(u.x)), float(as_type<bfloat16_t>(u.y)));
}

template <typename T_IN>
inline void cquant_load_x8(
    const device T_IN* xp,
    thread float2& x0, thread float2& x1, thread float2& x2, thread float2& x3)
{
    x0 = float2(float(xp[0]), float(xp[1]));
    x1 = float2(float(xp[2]), float(xp[3]));
    x2 = float2(float(xp[4]), float(xp[5]));
    x3 = float2(float(xp[6]), float(xp[7]));
}

template <>
inline void cquant_load_x8<half>(
    const device half* xp,
    thread float2& x0, thread float2& x1, thread float2& x2, thread float2& x3)
{
    const uint4 q = *(reinterpret_cast<const device uint4*>(xp));
    x0 = float2(as_type<half2>(q.x));
    x1 = float2(as_type<half2>(q.y));
    x2 = float2(as_type<half2>(q.z));
    x3 = float2(as_type<half2>(q.w));
}

template <>
inline void cquant_load_x8<bfloat16_t>(
    const device bfloat16_t* xp,
    thread float2& x0, thread float2& x1, thread float2& x2, thread float2& x3)
{
    const uint4 q = *(reinterpret_cast<const device uint4*>(xp));
    x0 = cquant_unpack_bf16x2_to_f32(q.x);
    x1 = cquant_unpack_bf16x2_to_f32(q.y);
    x2 = cquant_unpack_bf16x2_to_f32(q.z);
    x3 = cquant_unpack_bf16x2_to_f32(q.w);
}

template <>
inline void cquant_load_x8<float>(
    const device float* xp,
    thread float2& x0, thread float2& x1, thread float2& x2, thread float2& x3)
{
    const device float4* f4 = reinterpret_cast<const device float4*>(xp);
    const float4 f0 = f4[0];
    const float4 f1 = f4[1];
    x0 = f0.xy;
    x1 = f0.zw;
    x2 = f1.xy;
    x3 = f1.zw;
}

template <typename T_IN>
inline void cquant_load_x16(
    const device T_IN* xp,
    thread float2& x0, thread float2& x1, thread float2& x2, thread float2& x3,
    thread float2& x4, thread float2& x5, thread float2& x6, thread float2& x7)
{
    cquant_load_x8<T_IN>(xp,      x0, x1, x2, x3);
    cquant_load_x8<T_IN>(xp + 8,  x4, x5, x6, x7);
}

// -----------------------------------------------------------------------------
// V5 HYB-Paired 1.75 bpw: 0-divergence dual-pipe full-row FMA (16 weights)
//   - (t0, t1) & (t4, t5) read UNCONDITIONALLY from 64 KB L1 `p2` (14-bit pair)
//   - (t2, t3) & (t6, t7) read UNCONDITIONALLY from 32 KB TG `tg_p1` (13-bit pair)
//   - 2-way interleaved float2 FMA -> exact FP32 accuracy (~1.9e-6) & peak M4 Max ALU/LSU
// -----------------------------------------------------------------------------
inline float cquant175_row_hyb(
    uint32_t w0,
    uint32_t w1,
    const threadgroup half2* tg_p1,
    const device half2* p2,
    float2 x0, float2 x1, float2 x2, float2 x3,
    float2 x4, float2 x5, float2 x6, float2 x7,
    float acc)
{
    float2 t0 = float2(p2[extract_bits(w0, 10, 14)]) * x0;
    float2 t1 = float2(tg_p1[extract_bits(w0, 7, 13)]) * x1;
    t0 = fma(float2(p2[extract_bits(w0, 3, 14)]), x2, t0);
    t1 = fma(float2(tg_p1[w0 & 0x1FFFu]), x3, t1);

    t0 = fma(float2(p2[extract_bits(w1, 10, 14)]), x4, t0);
    t1 = fma(float2(tg_p1[extract_bits(w1, 7, 13)]), x5, t1);
    t0 = fma(float2(p2[extract_bits(w1, 3, 14)]), x6, t0);
    t1 = fma(float2(tg_p1[w1 & 0x1FFFu]), x7, t1);

    float2 s2 = t0 + t1;
    return acc + s2.x + s2.y;
}

// Scalarized 8-row accumulator decode (explicit scalar float refs avoid AGX array spills)
inline void cquant175_8rows_hyb_scalar(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
    uint32_t u4, uint32_t u5, uint32_t u6,
    thread uint32_t& s,
    const threadgroup half2* tg_p1,
    const device half2* p2,
    float2 x0, float2 x1, float2 x2, float2 x3,
    float2 x4, float2 x5, float2 x6, float2 x7,
    thread float& a0, thread float& a1, thread float& a2, thread float& a3,
    thread float& a4, thread float& a5, thread float& a6, thread float& a7)
{
    uint32_t w0, w1;

    // Row 0: h=0, h=1
    w0 = ((s  & 0xFFFu) << 14) | (u0 >> 18);
    w1 = ((w0 & 0xFFFu) << 14) | extract_bits(u0, 4, 14);
    a0 = cquant175_row_hyb(w0, w1, tg_p1, p2, x0, x1, x2, x3, x4, x5, x6, x7, a0);

    // Row 1: h=2, h=3
    w0 = ((w1 & 0xFFFu) << 14) | (((u0 & 0xFu) << 10) | (u1 >> 22));
    w1 = ((w0 & 0xFFFu) << 14) | extract_bits(u1, 8, 14);
    a1 = cquant175_row_hyb(w0, w1, tg_p1, p2, x0, x1, x2, x3, x4, x5, x6, x7, a1);

    // Row 2: h=4, h=5
    w0 = ((w1 & 0xFFFu) << 14) | (((u1 & 0xFFu) << 6) | (u2 >> 26));
    w1 = ((w0 & 0xFFFu) << 14) | extract_bits(u2, 12, 14);
    a2 = cquant175_row_hyb(w0, w1, tg_p1, p2, x0, x1, x2, x3, x4, x5, x6, x7, a2);

    // Row 3: h=6, h=7
    w0 = ((w1 & 0xFFFu) << 14) | (((u2 & 0xFFFu) << 2) | (u3 >> 30));
    w1 = ((w0 & 0xFFFu) << 14) | extract_bits(u3, 16, 14);
    a3 = cquant175_row_hyb(w0, w1, tg_p1, p2, x0, x1, x2, x3, x4, x5, x6, x7, a3);

    // Row 4: h=8, h=9
    w0 = ((w1 & 0xFFFu) << 14) | extract_bits(u3, 2, 14);
    w1 = ((w0 & 0xFFFu) << 14) | (((u3 & 0x3u) << 12) | (u4 >> 20));
    a4 = cquant175_row_hyb(w0, w1, tg_p1, p2, x0, x1, x2, x3, x4, x5, x6, x7, a4);

    // Row 5: h=10, h=11
    w0 = ((w1 & 0xFFFu) << 14) | extract_bits(u4, 6, 14);
    w1 = ((w0 & 0xFFFu) << 14) | (((u4 & 0x3Fu) << 8) | (u5 >> 24));
    a5 = cquant175_row_hyb(w0, w1, tg_p1, p2, x0, x1, x2, x3, x4, x5, x6, x7, a5);

    // Row 6: h=12, h=13
    w0 = ((w1 & 0xFFFu) << 14) | extract_bits(u5, 10, 14);
    w1 = ((w0 & 0xFFFu) << 14) | (((u5 & 0x3FFu) << 4) | (u6 >> 28));
    a6 = cquant175_row_hyb(w0, w1, tg_p1, p2, x0, x1, x2, x3, x4, x5, x6, x7, a6);

    // Row 7: h=14, h=15
    w0 = ((w1 & 0xFFFu) << 14) | extract_bits(u6, 14, 14);
    w1 = ((w0 & 0xFFFu) << 14) | (u6 & 0x3FFFu);
    a7 = cquant175_row_hyb(w0, w1, tg_p1, p2, x0, x1, x2, x3, x4, x5, x6, x7, a7);

    s = w1;
}

// -----------------------------------------------------------------------------
// V5 HYB-Paired 1.75 bpw Small-Batch (2 <= B <= 8): half-row paired lookup once
// across B_TILE rows + vectorized 128-bit activation loads
// -----------------------------------------------------------------------------
template <typename T_IN, int B_TILE>
inline void cquant175_halfrow_batch_hyb(
    uint32_t w26,
    const threadgroup half2* tg_p1,
    const device half2* p2,
    const device T_IN* x_rot,
    uint B_dim,
    uint N_dim,
    uint b0,
    uint col_off,
    thread float* acc,
    uint row)
{
    const float2 v0 = float2(p2[extract_bits(w26, 10, 14)]);
    const float2 v1 = float2(tg_p1[extract_bits(w26, 7, 13)]);
    const float2 v2 = float2(p2[extract_bits(w26, 3, 14)]);
    const float2 v3 = float2(tg_p1[w26 & 0x1FFFu]);

    MLX_MTL_PRAGMA_UNROLL
    for (int b = 0; b < B_TILE; ++b) {
        uint bi = b0 + uint(b);
        if (bi < B_dim) {
            const device T_IN* xp = x_rot + (size_t)bi * N_dim + col_off;
            float2 x0, x1, x2, x3;
            cquant_load_x8<T_IN>(xp, x0, x1, x2, x3);
            float2 t0 = v0 * x0;
            float2 t1 = v1 * x1;
            t0 = fma(v2, x2, t0);
            t1 = fma(v3, x3, t1);
            float2 s2 = t0 + t1;
            acc[b * 16 + row] += s2.x + s2.y;
        }
    }
}

template <typename T_IN, int B_TILE>
inline void cquant175_8rows_batch_hyb(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
    uint32_t u4, uint32_t u5, uint32_t u6,
    thread uint32_t& s,
    const threadgroup half2* tg_p1,
    const device half2* p2,
    const device T_IN* x_rot,
    uint B_dim, uint N_dim, uint b0, uint col_base,
    thread float* acc,
    uint row_off)
{
    uint32_t w26;
    w26 = ((s & 0xFFFu) << 14) | (u0 >> 18);
    cquant175_halfrow_batch_hyb<T_IN, B_TILE>(w26, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base, acc, row_off + 0u);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u0, 4, 14);
    cquant175_halfrow_batch_hyb<T_IN, B_TILE>(w26, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, row_off + 0u);

    w26 = ((w26 & 0xFFFu) << 14) | (((u0 & 0xFu) << 10) | (u1 >> 22));
    cquant175_halfrow_batch_hyb<T_IN, B_TILE>(w26, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base, acc, row_off + 1u);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u1, 8, 14);
    cquant175_halfrow_batch_hyb<T_IN, B_TILE>(w26, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, row_off + 1u);

    w26 = ((w26 & 0xFFFu) << 14) | (((u1 & 0xFFu) << 6) | (u2 >> 26));
    cquant175_halfrow_batch_hyb<T_IN, B_TILE>(w26, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base, acc, row_off + 2u);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u2, 12, 14);
    cquant175_halfrow_batch_hyb<T_IN, B_TILE>(w26, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, row_off + 2u);

    w26 = ((w26 & 0xFFFu) << 14) | (((u2 & 0xFFFu) << 2) | (u3 >> 30));
    cquant175_halfrow_batch_hyb<T_IN, B_TILE>(w26, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base, acc, row_off + 3u);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u3, 16, 14);
    cquant175_halfrow_batch_hyb<T_IN, B_TILE>(w26, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, row_off + 3u);

    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u3, 2, 14);
    cquant175_halfrow_batch_hyb<T_IN, B_TILE>(w26, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base, acc, row_off + 4u);
    w26 = ((w26 & 0xFFFu) << 14) | (((u3 & 0x3u) << 12) | (u4 >> 20));
    cquant175_halfrow_batch_hyb<T_IN, B_TILE>(w26, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, row_off + 4u);

    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u4, 6, 14);
    cquant175_halfrow_batch_hyb<T_IN, B_TILE>(w26, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base, acc, row_off + 5u);
    w26 = ((w26 & 0xFFFu) << 14) | (((u4 & 0x3Fu) << 8) | (u5 >> 24));
    cquant175_halfrow_batch_hyb<T_IN, B_TILE>(w26, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, row_off + 5u);

    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u5, 10, 14);
    cquant175_halfrow_batch_hyb<T_IN, B_TILE>(w26, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base, acc, row_off + 6u);
    w26 = ((w26 & 0xFFFu) << 14) | (((u5 & 0x3FFu) << 4) | (u6 >> 28));
    cquant175_halfrow_batch_hyb<T_IN, B_TILE>(w26, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, row_off + 6u);

    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u6, 14, 14);
    cquant175_halfrow_batch_hyb<T_IN, B_TILE>(w26, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base, acc, row_off + 7u);
    w26 = ((w26 & 0xFFFu) << 14) | (u6 & 0x3FFFu);
    cquant175_halfrow_batch_hyb<T_IN, B_TILE>(w26, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, row_off + 7u);

    s = w26;
}

// -----------------------------------------------------------------------------
// V5 HYB-Paired 2.00 bpw: 0-divergence dual-pipe full-row FMA (16 weights)
//   - (t0, t1) & (t4, t5) read UNCONDITIONALLY from 64 KB L1 `p2` (14-bit pair)
//   - (t2, t3) & (t6, t7) read UNCONDITIONALLY from 8 KB TG `tg_lut` (12-bit)
// -----------------------------------------------------------------------------
inline float cquant200_row_hyb(
    uint32_t u,
    thread uint32_t& s,
    const threadgroup half* tg_lut,
    const device half2* p2,
    float2 x0, float2 x1, float2 x2, float2 x3,
    float2 x4, float2 x5, float2 x6, float2 x7,
    float acc)
{
    uint32_t w0 = ((s  & 0xFFFu) << 16) | (u >> 16);
    uint32_t w1 = ((w0 & 0xFFFu) << 16) | (u & 0xFFFFu);
    s = w1;

    float2 t0 = float2(p2[extract_bits(w0, 12, 14)]) * x0;
    float2 t1 = float2(float(tg_lut[extract_bits(w0, 10, 12)]),
                       float(tg_lut[extract_bits(w0,  8, 12)])) * x1;
    t0 = fma(float2(p2[extract_bits(w0, 4, 14)]), x2, t0);
    t1 = fma(float2(float(tg_lut[extract_bits(w0, 2, 12)]),
                    float(tg_lut[w0 & 0xFFFu])), x3, t1);

    t0 = fma(float2(p2[extract_bits(w1, 12, 14)]), x4, t0);
    t1 = fma(float2(float(tg_lut[extract_bits(w1, 10, 12)]),
                    float(tg_lut[extract_bits(w1,  8, 12)])), x5, t1);
    t0 = fma(float2(p2[extract_bits(w1, 4, 14)]), x6, t0);
    t1 = fma(float2(float(tg_lut[extract_bits(w1, 2, 12)]),
                    float(tg_lut[w1 & 0xFFFu])), x7, t1);

    float2 s2 = t0 + t1;
    return acc + s2.x + s2.y;
}
"""


_Coastline_SMALLB_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

template <typename T_IN, int B_TILE>
inline void cquant175_halfrow_batch_tg(
    uint32_t w26,
    const threadgroup half* lut,
    const device T_IN* x_rot,
    uint B_dim,
    uint N_dim,
    uint b0,
    uint col_off,
    thread float* acc,
    uint row)
{
    const float w0 = float(lut[extract_bits(w26, 12, 12)]);
    const float w1 = float(lut[extract_bits(w26, 10, 12)]);
    const float w2 = float(lut[extract_bits(w26,  8, 12)]);
    const float w3 = float(lut[extract_bits(w26,  7, 12)]);
    const float w4 = float(lut[extract_bits(w26,  5, 12)]);
    const float w5 = float(lut[extract_bits(w26,  3, 12)]);
    const float w6 = float(lut[extract_bits(w26,  1, 12)]);
    const float w7 = float(lut[w26 & 0xFFFu]);

    MLX_MTL_PRAGMA_UNROLL
    for (int b = 0; b < B_TILE; ++b) {
        uint bi = b0 + uint(b);
        if (bi < B_dim) {
            const device T_IN* xp = x_rot + (size_t)bi * N_dim + col_off;
            float a = acc[b * 16 + row];
            a = fma(w0, float(xp[0]), a);
            float p1 = w1 * float(xp[1]);
            a = fma(w2, float(xp[2]), a);
            p1 = fma(w3, float(xp[3]), p1);
            a = fma(w4, float(xp[4]), a);
            p1 = fma(w5, float(xp[5]), p1);
            a = fma(w6, float(xp[6]), a);
            p1 = fma(w7, float(xp[7]), p1);
            acc[b * 16 + row] = a + p1;
        }
    }
}

template <typename T_IN, int B_TILE>
inline void cquant175_halfrow_batch_dev(
    uint32_t w26,
    const device half* lut,
    const device T_IN* x_rot,
    uint B_dim,
    uint N_dim,
    uint b0,
    uint col_off,
    thread float* acc,
    uint row)
{
    const float w0 = float(lut[extract_bits(w26, 12, 12)]);
    const float w1 = float(lut[extract_bits(w26, 10, 12)]);
    const float w2 = float(lut[extract_bits(w26,  8, 12)]);
    const float w3 = float(lut[extract_bits(w26,  7, 12)]);
    const float w4 = float(lut[extract_bits(w26,  5, 12)]);
    const float w5 = float(lut[extract_bits(w26,  3, 12)]);
    const float w6 = float(lut[extract_bits(w26,  1, 12)]);
    const float w7 = float(lut[w26 & 0xFFFu]);

    MLX_MTL_PRAGMA_UNROLL
    for (int b = 0; b < B_TILE; ++b) {
        uint bi = b0 + uint(b);
        if (bi < B_dim) {
            const device T_IN* xp = x_rot + (size_t)bi * N_dim + col_off;
            float a = acc[b * 16 + row];
            a = fma(w0, float(xp[0]), a);
            float p1 = w1 * float(xp[1]);
            a = fma(w2, float(xp[2]), a);
            p1 = fma(w3, float(xp[3]), p1);
            a = fma(w4, float(xp[4]), a);
            p1 = fma(w5, float(xp[5]), p1);
            a = fma(w6, float(xp[6]), a);
            p1 = fma(w7, float(xp[7]), p1);
            acc[b * 16 + row] = a + p1;
        }
    }
}

template <typename T_IN, int B_TILE>
inline void cquant175_8rows_batch_tg(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
    uint32_t u4, uint32_t u5, uint32_t u6,
    thread uint32_t& s,
    const threadgroup half* lut,
    const device T_IN* x_rot,
    uint B_dim, uint N_dim, uint b0, uint col_base,
    thread float* acc)
{
    uint32_t w26;
    w26 = ((s & 0xFFFu) << 14) | (u0 >> 18);
    cquant175_halfrow_batch_tg<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base, acc, 0u);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u0, 4, 14);
    cquant175_halfrow_batch_tg<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, 0u);

    w26 = ((w26 & 0xFFFu) << 14) | (((u0 & 0xFu) << 10) | (u1 >> 22));
    cquant175_halfrow_batch_tg<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base, acc, 1u);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u1, 8, 14);
    cquant175_halfrow_batch_tg<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, 1u);

    w26 = ((w26 & 0xFFFu) << 14) | (((u1 & 0xFFu) << 6) | (u2 >> 26));
    cquant175_halfrow_batch_tg<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base, acc, 2u);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u2, 12, 14);
    cquant175_halfrow_batch_tg<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, 2u);

    w26 = ((w26 & 0xFFFu) << 14) | (((u2 & 0xFFFu) << 2) | (u3 >> 30));
    cquant175_halfrow_batch_tg<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base, acc, 3u);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u3, 16, 14);
    cquant175_halfrow_batch_tg<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, 3u);

    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u3, 2, 14);
    cquant175_halfrow_batch_tg<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base, acc, 4u);
    w26 = ((w26 & 0xFFFu) << 14) | (((u3 & 0x3u) << 12) | (u4 >> 20));
    cquant175_halfrow_batch_tg<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, 4u);

    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u4, 6, 14);
    cquant175_halfrow_batch_tg<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base, acc, 5u);
    w26 = ((w26 & 0xFFFu) << 14) | (((u4 & 0x3Fu) << 8) | (u5 >> 24));
    cquant175_halfrow_batch_tg<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, 5u);

    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u5, 10, 14);
    cquant175_halfrow_batch_tg<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base, acc, 6u);
    w26 = ((w26 & 0xFFFu) << 14) | (((u5 & 0x3FFu) << 4) | (u6 >> 28));
    cquant175_halfrow_batch_tg<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, 6u);

    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u6, 14, 14);
    cquant175_halfrow_batch_tg<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base, acc, 7u);
    w26 = ((w26 & 0xFFFu) << 14) | (u6 & 0x3FFFu);
    cquant175_halfrow_batch_tg<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, 7u);
    s = w26;
}

template <typename T_IN, int B_TILE>
inline void cquant175_8rows_batch_dev(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
    uint32_t u4, uint32_t u5, uint32_t u6,
    thread uint32_t& s,
    const device half* lut,
    const device T_IN* x_rot,
    uint B_dim, uint N_dim, uint b0, uint col_base,
    thread float* acc)
{
    uint32_t w26;
    w26 = ((s & 0xFFFu) << 14) | (u0 >> 18);
    cquant175_halfrow_batch_dev<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base, acc, 0u);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u0, 4, 14);
    cquant175_halfrow_batch_dev<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, 0u);

    w26 = ((w26 & 0xFFFu) << 14) | (((u0 & 0xFu) << 10) | (u1 >> 22));
    cquant175_halfrow_batch_dev<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base, acc, 1u);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u1, 8, 14);
    cquant175_halfrow_batch_dev<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, 1u);

    w26 = ((w26 & 0xFFFu) << 14) | (((u1 & 0xFFu) << 6) | (u2 >> 26));
    cquant175_halfrow_batch_dev<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base, acc, 2u);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u2, 12, 14);
    cquant175_halfrow_batch_dev<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, 2u);

    w26 = ((w26 & 0xFFFu) << 14) | (((u2 & 0xFFFu) << 2) | (u3 >> 30));
    cquant175_halfrow_batch_dev<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base, acc, 3u);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u3, 16, 14);
    cquant175_halfrow_batch_dev<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, 3u);

    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u3, 2, 14);
    cquant175_halfrow_batch_dev<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base, acc, 4u);
    w26 = ((w26 & 0xFFFu) << 14) | (((u3 & 0x3u) << 12) | (u4 >> 20));
    cquant175_halfrow_batch_dev<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, 4u);

    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u4, 6, 14);
    cquant175_halfrow_batch_dev<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base, acc, 5u);
    w26 = ((w26 & 0xFFFu) << 14) | (((u4 & 0x3Fu) << 8) | (u5 >> 24));
    cquant175_halfrow_batch_dev<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, 5u);

    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u5, 10, 14);
    cquant175_halfrow_batch_dev<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base, acc, 6u);
    w26 = ((w26 & 0xFFFu) << 14) | (((u5 & 0x3FFu) << 4) | (u6 >> 28));
    cquant175_halfrow_batch_dev<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, 6u);

    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u6, 14, 14);
    cquant175_halfrow_batch_dev<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base, acc, 7u);
    w26 = ((w26 & 0xFFFu) << 14) | (u6 & 0x3FFFu);
    cquant175_halfrow_batch_dev<T_IN, B_TILE>(w26, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, 7u);
    s = w26;
}

template <typename T_IN, int B_TILE>
inline void cquant200_halfrow_batch_tg(
    uint32_t w28,
    const threadgroup half* lut,
    const device T_IN* x_rot,
    uint B_dim,
    uint N_dim,
    uint b0,
    uint col_off,
    thread float* acc,
    uint row)
{
    const float w0 = float(lut[extract_bits(w28, 14, 12)]);
    const float w1 = float(lut[extract_bits(w28, 12, 12)]);
    const float w2 = float(lut[extract_bits(w28, 10, 12)]);
    const float w3 = float(lut[extract_bits(w28,  8, 12)]);
    const float w4 = float(lut[extract_bits(w28,  6, 12)]);
    const float w5 = float(lut[extract_bits(w28,  4, 12)]);
    const float w6 = float(lut[extract_bits(w28,  2, 12)]);
    const float w7 = float(lut[w28 & 0xFFFu]);

    MLX_MTL_PRAGMA_UNROLL
    for (int b = 0; b < B_TILE; ++b) {
        uint bi = b0 + uint(b);
        if (bi < B_dim) {
            const device T_IN* xp = x_rot + (size_t)bi * N_dim + col_off;
            float a = acc[b * 16 + row];
            a = fma(w0, float(xp[0]), a);
            float p1 = w1 * float(xp[1]);
            a = fma(w2, float(xp[2]), a);
            p1 = fma(w3, float(xp[3]), p1);
            a = fma(w4, float(xp[4]), a);
            p1 = fma(w5, float(xp[5]), p1);
            a = fma(w6, float(xp[6]), a);
            p1 = fma(w7, float(xp[7]), p1);
            acc[b * 16 + row] = a + p1;
        }
    }
}

template <typename T_IN, int B_TILE>
inline void cquant200_halfrow_batch_dev(
    uint32_t w28,
    const device half* lut,
    const device T_IN* x_rot,
    uint B_dim,
    uint N_dim,
    uint b0,
    uint col_off,
    thread float* acc,
    uint row)
{
    const float w0 = float(lut[extract_bits(w28, 14, 12)]);
    const float w1 = float(lut[extract_bits(w28, 12, 12)]);
    const float w2 = float(lut[extract_bits(w28, 10, 12)]);
    const float w3 = float(lut[extract_bits(w28,  8, 12)]);
    const float w4 = float(lut[extract_bits(w28,  6, 12)]);
    const float w5 = float(lut[extract_bits(w28,  4, 12)]);
    const float w6 = float(lut[extract_bits(w28,  2, 12)]);
    const float w7 = float(lut[w28 & 0xFFFu]);

    MLX_MTL_PRAGMA_UNROLL
    for (int b = 0; b < B_TILE; ++b) {
        uint bi = b0 + uint(b);
        if (bi < B_dim) {
            const device T_IN* xp = x_rot + (size_t)bi * N_dim + col_off;
            float a = acc[b * 16 + row];
            a = fma(w0, float(xp[0]), a);
            float p1 = w1 * float(xp[1]);
            a = fma(w2, float(xp[2]), a);
            p1 = fma(w3, float(xp[3]), p1);
            a = fma(w4, float(xp[4]), a);
            p1 = fma(w5, float(xp[5]), p1);
            a = fma(w6, float(xp[6]), a);
            p1 = fma(w7, float(xp[7]), p1);
            acc[b * 16 + row] = a + p1;
        }
    }
}

template <typename T_IN, int B_TILE>
inline void cquant200_row_batch_tg(
    uint32_t u,
    thread uint32_t& s,
    const threadgroup half* lut,
    const device T_IN* x_rot,
    uint B_dim, uint N_dim, uint b0, uint col_base,
    thread float* acc,
    uint row)
{
    uint32_t w28 = ((s & 0xFFFu) << 16) | (u >> 16);
    cquant200_halfrow_batch_tg<T_IN, B_TILE>(w28, lut, x_rot, B_dim, N_dim, b0, col_base, acc, row);
    w28 = ((w28 & 0xFFFu) << 16) | (u & 0xFFFFu);
    cquant200_halfrow_batch_tg<T_IN, B_TILE>(w28, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, row);
    s = w28;
}

template <typename T_IN, int B_TILE>
inline void cquant200_row_batch_dev(
    uint32_t u,
    thread uint32_t& s,
    const device half* lut,
    const device T_IN* x_rot,
    uint B_dim, uint N_dim, uint b0, uint col_base,
    thread float* acc,
    uint row)
{
    uint32_t w28 = ((s & 0xFFFu) << 16) | (u >> 16);
    cquant200_halfrow_batch_dev<T_IN, B_TILE>(w28, lut, x_rot, B_dim, N_dim, b0, col_base, acc, row);
    w28 = ((w28 & 0xFFFu) << 16) | (u & 0xFFFFu);
    cquant200_halfrow_batch_dev<T_IN, B_TILE>(w28, lut, x_rot, B_dim, N_dim, b0, col_base + 8u, acc, row);
    s = w28;
}
"""


_Coastline_DENSE_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline uint32_t cquant_bswap32_d(uint32_t v) {
    return ((v & 0x000000FFu) << 24) |
           ((v & 0x0000FF00u) <<  8) |
           ((v & 0x00FF0000u) >>  8) |
           ((v & 0xFF000000u) >> 24);
}

// -----------------------------------------------------------------------------
// Vectorized 128-bit dense row-8 stores (`dst` is always >= 16B aligned for N%16)
//   - half:       1 x uint4 store (16B = 8 half)
//   - bfloat16_t: 1 x uint4 store (16B = 8 bfloat16)
//   - float:      2 x float4 stores (32B = 8 float)
// -----------------------------------------------------------------------------
inline uint32_t cquant_pack_bf16x2(half2 v) {
    ushort lo = as_type<ushort>(bfloat16_t(float(v.x)));
    ushort hi = as_type<ushort>(bfloat16_t(float(v.y)));
    return as_type<uint32_t>(ushort2(lo, hi));
}

template <typename T_OUT>
inline void cquant_store_row8(
    device T_OUT* dst, half2 v0, half2 v1, half2 v2, half2 v3)
{
    dst[0] = T_OUT(float(v0.x));
    dst[1] = T_OUT(float(v0.y));
    dst[2] = T_OUT(float(v1.x));
    dst[3] = T_OUT(float(v1.y));
    dst[4] = T_OUT(float(v2.x));
    dst[5] = T_OUT(float(v2.y));
    dst[6] = T_OUT(float(v3.x));
    dst[7] = T_OUT(float(v3.y));
}

template <>
inline void cquant_store_row8<half>(
    device half* dst, half2 v0, half2 v1, half2 v2, half2 v3)
{
    *(reinterpret_cast<device uint4*>(dst)) = uint4(
        as_type<uint32_t>(v0),
        as_type<uint32_t>(v1),
        as_type<uint32_t>(v2),
        as_type<uint32_t>(v3));
}

template <>
inline void cquant_store_row8<bfloat16_t>(
    device bfloat16_t* dst, half2 v0, half2 v1, half2 v2, half2 v3)
{
    *(reinterpret_cast<device uint4*>(dst)) = uint4(
        cquant_pack_bf16x2(v0),
        cquant_pack_bf16x2(v1),
        cquant_pack_bf16x2(v2),
        cquant_pack_bf16x2(v3));
}

template <>
inline void cquant_store_row8<float>(
    device float* dst, half2 v0, half2 v1, half2 v2, half2 v3)
{
    device float4* dst4 = reinterpret_cast<device float4*>(dst);
    dst4[0] = float4(float2(v0), float2(v1));
    dst4[1] = float4(float2(v2), float2(v3));
}

// -----------------------------------------------------------------------------
// V5 HYB-Paired 1.75 bpw dense unpack: 4 half2 lookups per half-row (HALF lookups!)
// + 2 x 128-bit stores per 16-element row (bf16/fp16)
// -----------------------------------------------------------------------------
template <typename T_OUT>
inline void cquant175_store_row_hyb(
    uint32_t w0,
    uint32_t w1,
    const threadgroup half2* tg_p1,
    const device half2* p2,
    device T_OUT* dst)
{
    half2 v0 = p2[extract_bits(w0, 10, 14)];
    half2 v1 = tg_p1[extract_bits(w0, 7, 13)];
    half2 v2 = p2[extract_bits(w0, 3, 14)];
    half2 v3 = tg_p1[w0 & 0x1FFFu];
    cquant_store_row8<T_OUT>(dst, v0, v1, v2, v3);

    half2 v4 = p2[extract_bits(w1, 10, 14)];
    half2 v5 = tg_p1[extract_bits(w1, 7, 13)];
    half2 v6 = p2[extract_bits(w1, 3, 14)];
    half2 v7 = tg_p1[w1 & 0x1FFFu];
    cquant_store_row8<T_OUT>(dst + 8, v4, v5, v6, v7);
}

template <typename T_OUT>
inline void cquant175_store_8rows_hyb(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
    uint32_t u4, uint32_t u5, uint32_t u6,
    thread uint32_t& s,
    const threadgroup half2* tg_p1,
    const device half2* p2,
    device T_OUT* dst_base,
    size_t row_stride)
{
    uint32_t w0, w1;
    device T_OUT* d = dst_base;

    // Row 0: h=0, h=1
    w0 = ((s  & 0xFFFu) << 14) | (u0 >> 18);
    w1 = ((w0 & 0xFFFu) << 14) | extract_bits(u0, 4, 14);
    cquant175_store_row_hyb<T_OUT>(w0, w1, tg_p1, p2, d);

    // Row 1: h=2, h=3
    d += row_stride;
    w0 = ((w1 & 0xFFFu) << 14) | (((u0 & 0xFu) << 10) | (u1 >> 22));
    w1 = ((w0 & 0xFFFu) << 14) | extract_bits(u1, 8, 14);
    cquant175_store_row_hyb<T_OUT>(w0, w1, tg_p1, p2, d);

    // Row 2: h=4, h=5
    d += row_stride;
    w0 = ((w1 & 0xFFFu) << 14) | (((u1 & 0xFFu) << 6) | (u2 >> 26));
    w1 = ((w0 & 0xFFFu) << 14) | extract_bits(u2, 12, 14);
    cquant175_store_row_hyb<T_OUT>(w0, w1, tg_p1, p2, d);

    // Row 3: h=6, h=7
    d += row_stride;
    w0 = ((w1 & 0xFFFu) << 14) | (((u2 & 0xFFFu) << 2) | (u3 >> 30));
    w1 = ((w0 & 0xFFFu) << 14) | extract_bits(u3, 16, 14);
    cquant175_store_row_hyb<T_OUT>(w0, w1, tg_p1, p2, d);

    // Row 4: h=8, h=9
    d += row_stride;
    w0 = ((w1 & 0xFFFu) << 14) | extract_bits(u3, 2, 14);
    w1 = ((w0 & 0xFFFu) << 14) | (((u3 & 0x3u) << 12) | (u4 >> 20));
    cquant175_store_row_hyb<T_OUT>(w0, w1, tg_p1, p2, d);

    // Row 5: h=10, h=11
    d += row_stride;
    w0 = ((w1 & 0xFFFu) << 14) | extract_bits(u4, 6, 14);
    w1 = ((w0 & 0xFFFu) << 14) | (((u4 & 0x3Fu) << 8) | (u5 >> 24));
    cquant175_store_row_hyb<T_OUT>(w0, w1, tg_p1, p2, d);

    // Row 6: h=12, h=13
    d += row_stride;
    w0 = ((w1 & 0xFFFu) << 14) | extract_bits(u5, 10, 14);
    w1 = ((w0 & 0xFFFu) << 14) | (((u5 & 0x3FFu) << 4) | (u6 >> 28));
    cquant175_store_row_hyb<T_OUT>(w0, w1, tg_p1, p2, d);

    // Row 7: h=14, h=15
    d += row_stride;
    w0 = ((w1 & 0xFFFu) << 14) | extract_bits(u6, 14, 14);
    w1 = ((w0 & 0xFFFu) << 14) | (u6 & 0x3FFFu);
    cquant175_store_row_hyb<T_OUT>(w0, w1, tg_p1, p2, d);

    s = w1;
}

template <typename T_OUT>
inline void cquant175_store_halfrow(
    uint32_t w26,
    const device half* lut,
    device T_OUT* dst)
{
    half2 v0 = half2(lut[extract_bits(w26, 12, 12)], lut[extract_bits(w26, 10, 12)]);
    half2 v1 = half2(lut[extract_bits(w26,  8, 12)], lut[extract_bits(w26,  7, 12)]);
    half2 v2 = half2(lut[extract_bits(w26,  5, 12)], lut[extract_bits(w26,  3, 12)]);
    half2 v3 = half2(lut[extract_bits(w26,  1, 12)], lut[w26 & 0xFFFu]);
    cquant_store_row8<T_OUT>(dst, v0, v1, v2, v3);
}

template <typename T_OUT>
inline void cquant175_store_8rows(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
    uint32_t u4, uint32_t u5, uint32_t u6,
    thread uint32_t& s,
    const device half* lut,
    device T_OUT* dst_base,
    size_t row_stride)
{
    uint32_t w26;
    device T_OUT* d;

    d = dst_base;
    w26 = ((s & 0xFFFu) << 14) | (u0 >> 18);
    cquant175_store_halfrow<T_OUT>(w26, lut, d);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u0, 4, 14);
    cquant175_store_halfrow<T_OUT>(w26, lut, d + 8);

    d += row_stride;
    w26 = ((w26 & 0xFFFu) << 14) | (((u0 & 0xFu) << 10) | (u1 >> 22));
    cquant175_store_halfrow<T_OUT>(w26, lut, d);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u1, 8, 14);
    cquant175_store_halfrow<T_OUT>(w26, lut, d + 8);

    d += row_stride;
    w26 = ((w26 & 0xFFFu) << 14) | (((u1 & 0xFFu) << 6) | (u2 >> 26));
    cquant175_store_halfrow<T_OUT>(w26, lut, d);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u2, 12, 14);
    cquant175_store_halfrow<T_OUT>(w26, lut, d + 8);

    d += row_stride;
    w26 = ((w26 & 0xFFFu) << 14) | (((u2 & 0xFFFu) << 2) | (u3 >> 30));
    cquant175_store_halfrow<T_OUT>(w26, lut, d);
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u3, 16, 14);
    cquant175_store_halfrow<T_OUT>(w26, lut, d + 8);

    d += row_stride;
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u3, 2, 14);
    cquant175_store_halfrow<T_OUT>(w26, lut, d);
    w26 = ((w26 & 0xFFFu) << 14) | (((u3 & 0x3u) << 12) | (u4 >> 20));
    cquant175_store_halfrow<T_OUT>(w26, lut, d + 8);

    d += row_stride;
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u4, 6, 14);
    cquant175_store_halfrow<T_OUT>(w26, lut, d);
    w26 = ((w26 & 0xFFFu) << 14) | (((u4 & 0x3Fu) << 8) | (u5 >> 24));
    cquant175_store_halfrow<T_OUT>(w26, lut, d + 8);

    d += row_stride;
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u5, 10, 14);
    cquant175_store_halfrow<T_OUT>(w26, lut, d);
    w26 = ((w26 & 0xFFFu) << 14) | (((u5 & 0x3FFu) << 4) | (u6 >> 28));
    cquant175_store_halfrow<T_OUT>(w26, lut, d + 8);

    d += row_stride;
    w26 = ((w26 & 0xFFFu) << 14) | extract_bits(u6, 14, 14);
    cquant175_store_halfrow<T_OUT>(w26, lut, d);
    w26 = ((w26 & 0xFFFu) << 14) | (u6 & 0x3FFFu);
    cquant175_store_halfrow<T_OUT>(w26, lut, d + 8);

    s = w26;
}

template <typename T_OUT>
inline void cquant200_store_halfrow(
    uint32_t w28,
    const device half* lut,
    device T_OUT* dst)
{
    half2 v0 = half2(lut[extract_bits(w28, 14, 12)], lut[extract_bits(w28, 12, 12)]);
    half2 v1 = half2(lut[extract_bits(w28, 10, 12)], lut[extract_bits(w28,  8, 12)]);
    half2 v2 = half2(lut[extract_bits(w28,  6, 12)], lut[extract_bits(w28,  4, 12)]);
    half2 v3 = half2(lut[extract_bits(w28,  2, 12)], lut[w28 & 0xFFFu]);
    cquant_store_row8<T_OUT>(dst, v0, v1, v2, v3);
}

template <typename T_OUT>
inline void cquant200_store_row(
    uint32_t u,
    thread uint32_t& s,
    const device half* lut,
    device T_OUT* dst)
{
    uint32_t w28 = ((s & 0xFFFu) << 16) | (u >> 16);
    cquant200_store_halfrow<T_OUT>(w28, lut, dst);
    w28 = ((w28 & 0xFFFu) << 16) | (u & 0xFFFFu);
    cquant200_store_halfrow<T_OUT>(w28, lut, dst + 8);
    s = w28;
}
"""


# ==============================================================================
# 2. Variant V1 — Raw Disk Layout Baseline (`uint8`, any n % 16 == 0)
# ==============================================================================

@functools.lru_cache(maxsize=None)
def _build_v1_raw_kernel(bpw_int: int, num_sg: int, use_tg_lut: bool, math_mode: str):
    lut_suffix = "tg" if use_tg_lut else "dev"
    lut_arg = "tg_lut" if use_tg_lut else "lut"
    tg_lut_decl = (
        f"""
    threadgroup uint4 tg_lut_u4[512];
    threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_lut_u4);
    const device uint4* lut_v4 = reinterpret_cast<const device uint4*>(lut);
    for (uint i = tid; i < 512u; i += {num_sg * 32}u) {{
        tg_lut_u4[i] = lut_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
        if use_tg_lut
        else ""
    )

    if bpw_int == 175:
        tile_decode = f"""
        const device uint32_t* w32 = reinterpret_cast<const device uint32_t*>(w_raw) + seq_id * 14u;
        uint32_t u13 = cquant_bswap32(w32[13]);
        uint32_t s = u13 & 0xFFFu;
        uint32_t u0  = cquant_bswap32(w32[0]);
        uint32_t u1  = cquant_bswap32(w32[1]);
        uint32_t u2  = cquant_bswap32(w32[2]);
        uint32_t u3  = cquant_bswap32(w32[3]);
        uint32_t u4  = cquant_bswap32(w32[4]);
        uint32_t u5  = cquant_bswap32(w32[5]);
        uint32_t u6  = cquant_bswap32(w32[6]);
        cquant175_8rows_{lut_suffix}(u0, u1, u2, u3, u4, u5, u6, s, {lut_arg}, x, &acc[0]);
        uint32_t u7  = cquant_bswap32(w32[7]);
        uint32_t u8  = cquant_bswap32(w32[8]);
        uint32_t u9  = cquant_bswap32(w32[9]);
        uint32_t u10 = cquant_bswap32(w32[10]);
        uint32_t u11 = cquant_bswap32(w32[11]);
        uint32_t u12 = cquant_bswap32(w32[12]);
        cquant175_8rows_{lut_suffix}(u7, u8, u9, u10, u11, u12, u13, s, {lut_arg}, x, &acc[8]);
"""
    else:
        tile_decode = f"""
        const device uint32_t* w32 = reinterpret_cast<const device uint32_t*>(w_raw) + seq_id * 16u;
        uint32_t u15 = cquant_bswap32(w32[15]);
        uint32_t s = u15 & 0xFFFu;
        MLX_MTL_PRAGMA_UNROLL
        for (uint r = 0u; r < 15u; ++r) {{
            acc[r] = cquant200_row_{lut_suffix}(cquant_bswap32(w32[r]), s, {lut_arg}, x, acc[r]);
        }}
        acc[15] = cquant200_row_{lut_suffix}(u15, s, {lut_arg}, x, acc[15]);
"""

    if num_sg == 1:
        epilogue = """
    float my_sum = 0.0f;
    MLX_MTL_PRAGMA_UNROLL
    for (uint r = 0u; r < 16u; ++r) {
        float sv = simd_sum(acc[r]);
        if (lane == r) {
            my_sum = sv;
        }
    }
    if (lane < 16u) {
        uint row = mt * 16u + lane;
        out[row] = T_OUT(my_sum * float(row_alpha[row]));
    }
"""
    else:
        epilogue = f"""
    threadgroup float red[{num_sg}][16];
    float my_sum = 0.0f;
    MLX_MTL_PRAGMA_UNROLL
    for (uint r = 0u; r < 16u; ++r) {{
        float sv = simd_sum(acc[r]);
        if (lane == r) {{
            my_sum = sv;
        }}
    }}
    if (lane < 16u) {{
        red[sg_id][lane] = my_sum;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {{
        float total = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint si = 0u; si < {num_sg}u; ++si) {{
            total += red[si][tid];
        }}
        uint row = mt * 16u + tid;
        out[row] = T_OUT(total * float(row_alpha[row]));
    }}
"""

    source = f"""
    const uint mt = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint N_dim = uint(x_rot_shape[1]);
    const uint k_tiles = N_dim >> 4;
{tg_lut_decl}
    float acc[16];
    MLX_MTL_PRAGMA_UNROLL
    for (uint r = 0u; r < 16u; ++r) {{
        acc[r] = 0.0f;
    }}

    for (uint kt = tid; kt < k_tiles; kt += {num_sg * 32}u) {{
        const device T_IN* xp = x_rot + (size_t)kt * 16u;
        float x[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint c = 0u; c < 16u; ++c) {{
            x[c] = float(xp[c]);
        }}
        const size_t seq_id = (size_t)mt * k_tiles + kt;
{tile_decode}
    }}
{epilogue}
"""
    return mx.fast.metal_kernel(
        name=f"cquant_gemv_v1_raw_b{bpw_int}_sg{num_sg}_tg{int(use_tg_lut)}_{math_mode}",
        input_names=["x_rot", "w_raw", "lut", "row_alpha"],
        output_names=["out"],
        source=source,
        header=_Coastline_GEMV_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


def cquant_gemv_v1_raw(
    x_rot: mx.array,
    w_raw: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
    *,
    num_sg: int = 4,
    use_tg_lut: bool = True,
    out_dtype: Optional[mx.Dtype] = None,
    math_mode: str = "fast",
) -> mx.array:
    """Variant V1: Raw disk-layout uint8 Coastline GEMV (`[m*n//256, 56/64]`), works for any n % 16 == 0."""
    bpw_int = _normalize_bpw(bpw)
    assert m % 16 == 0 and n % 16 == 0, f"Coastline tile16x16 requires m%16==0, n%16==0, got ({m}, {n})"
    orig_shape = x_rot.shape
    x_2d = x_rot.reshape(-1, n)
    assert x_2d.shape[0] == 1, f"cquant_gemv_v1_raw expects B==1, got B={x_2d.shape[0]}"
    assert w_raw.dtype == mx.uint8, f"Expected uint8 raw weights, got {w_raw.dtype}"
    bpb = 56 if bpw_int == 175 else 64
    assert w_raw.shape == ((m * n) // 256, bpb), f"Expected raw shape {((m * n) // 256, bpb)}, got {w_raw.shape}"

    lut_f16 = _prepare_lut(lut)
    out_dt = x_rot.dtype if out_dtype is None else out_dtype
    m_tiles = m // 16
    tg_x = 32 * num_sg

    kernel = _build_v1_raw_kernel(bpw_int, num_sg, use_tg_lut, math_mode)
    out = kernel(
        inputs=[x_2d, w_raw, lut_f16, row_alpha],
        template=[("T_IN", x_2d.dtype), ("T_OUT", out_dt), ("T_ALPHA", row_alpha.dtype)],
        grid=(m_tiles * tg_x, 1, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(1, m)],
        output_dtypes=[out_dt],
    )[0]
    return out.reshape(*orig_shape[:-1], m)


# ==============================================================================
# 3. Variants V2, V3, V4 — Coalesced SoA / Vectorized (uint2/uint4) + Split-K
# ==============================================================================

@functools.lru_cache(maxsize=None)
def _build_split_k_reduce_kernel(math_mode: str):
    source = """
    const uint row = thread_position_in_grid.x;
    const uint M_dim = uint(row_alpha_shape[0]);
    const uint SK = uint(partial_shape[0]);
    if (row >= M_dim) {
        return;
    }
    float total = 0.0f;
    for (uint sk = 0u; sk < SK; ++sk) {
        total += partial[(size_t)sk * M_dim + row];
    }
    out[row] = T_OUT(total * float(row_alpha[row]));
"""
    return mx.fast.metal_kernel(
        name=f"cquant_split_k_reduce_alpha_{math_mode}",
        input_names=["partial", "row_alpha"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


def _reduce_split_k_alpha(
    partial: mx.array,
    row_alpha: mx.array,
    out_dtype: mx.Dtype,
    math_mode: str = "fast",
) -> mx.array:
    m = int(row_alpha.shape[0])
    tg_x = min(256, max(32, ((m + 31) // 32) * 32))
    num_tg = (m + tg_x - 1) // tg_x
    kernel = _build_split_k_reduce_kernel(math_mode)
    return kernel(
        inputs=[partial, row_alpha],
        template=[("T_OUT", out_dtype), ("T_ALPHA", row_alpha.dtype)],
        grid=(num_tg * tg_x, 1, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(1, m)],
        output_dtypes=[out_dtype],
    )[0]


def _gen_soa_tile_decode(bpw_int: int, is_vec: bool, lut_suffix: str, lut_arg: str, w_var: str, acc_var: str) -> str:
    """Generate MSL code to decode one 16x16 tile at (mt, kg, lane) into acc_var[0..15]."""
    if bpw_int == 175 and not is_vec:
        return f"""
            const size_t base = ((size_t)mt * k_groups + kg) * (14u * 32u) + lane;
            uint32_t u13 = {w_var}[base + 13u * 32u];
            uint32_t s = u13 & 0xFFFu;
            uint32_t u0  = {w_var}[base +  0u * 32u];
            uint32_t u1  = {w_var}[base +  1u * 32u];
            uint32_t u2  = {w_var}[base +  2u * 32u];
            uint32_t u3  = {w_var}[base +  3u * 32u];
            uint32_t u4  = {w_var}[base +  4u * 32u];
            uint32_t u5  = {w_var}[base +  5u * 32u];
            uint32_t u6  = {w_var}[base +  6u * 32u];
            cquant175_8rows_{lut_suffix}(u0, u1, u2, u3, u4, u5, u6, s, {lut_arg}, x, &{acc_var}[0]);
            uint32_t u7  = {w_var}[base +  7u * 32u];
            uint32_t u8  = {w_var}[base +  8u * 32u];
            uint32_t u9  = {w_var}[base +  9u * 32u];
            uint32_t u10 = {w_var}[base + 10u * 32u];
            uint32_t u11 = {w_var}[base + 11u * 32u];
            uint32_t u12 = {w_var}[base + 12u * 32u];
            cquant175_8rows_{lut_suffix}(u7, u8, u9, u10, u11, u12, u13, s, {lut_arg}, x, &{acc_var}[8]);
"""
    if bpw_int == 175 and is_vec:
        return f"""
            const device uint2* w2 = reinterpret_cast<const device uint2*>({w_var});
            const size_t base2 = ((size_t)mt * k_groups + kg) * (7u * 32u) + lane;
            uint2 p6 = w2[base2 + 6u * 32u];
            uint32_t s = p6.y & 0xFFFu;
            uint2 p0 = w2[base2 + 0u * 32u];
            uint2 p1 = w2[base2 + 1u * 32u];
            uint2 p2 = w2[base2 + 2u * 32u];
            uint2 p3 = w2[base2 + 3u * 32u];
            cquant175_8rows_{lut_suffix}(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, s, {lut_arg}, x, &{acc_var}[0]);
            uint2 p4 = w2[base2 + 4u * 32u];
            uint2 p5 = w2[base2 + 5u * 32u];
            cquant175_8rows_{lut_suffix}(p3.y, p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, s, {lut_arg}, x, &{acc_var}[8]);
"""
    if bpw_int == 200 and not is_vec:
        return f"""
            const size_t base = ((size_t)mt * k_groups + kg) * (16u * 32u) + lane;
            uint32_t u15 = {w_var}[base + 15u * 32u];
            uint32_t s = u15 & 0xFFFu;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < 15u; ++r) {{
                {acc_var}[r] = cquant200_row_{lut_suffix}({w_var}[base + r * 32u], s, {lut_arg}, x, {acc_var}[r]);
            }}
            {acc_var}[15] = cquant200_row_{lut_suffix}(u15, s, {lut_arg}, x, {acc_var}[15]);
"""
    # bpw_int == 200 and is_vec (uint4 loads)
    return f"""
            const device uint4* w4 = reinterpret_cast<const device uint4*>({w_var});
            const size_t base4 = ((size_t)mt * k_groups + kg) * (4u * 32u) + lane;
            uint4 q3 = w4[base4 + 3u * 32u];
            uint32_t s = q3.w & 0xFFFu;
            uint4 q0 = w4[base4 + 0u * 32u];
            {acc_var}[ 0] = cquant200_row_{lut_suffix}(q0.x, s, {lut_arg}, x, {acc_var}[ 0]);
            {acc_var}[ 1] = cquant200_row_{lut_suffix}(q0.y, s, {lut_arg}, x, {acc_var}[ 1]);
            {acc_var}[ 2] = cquant200_row_{lut_suffix}(q0.z, s, {lut_arg}, x, {acc_var}[ 2]);
            {acc_var}[ 3] = cquant200_row_{lut_suffix}(q0.w, s, {lut_arg}, x, {acc_var}[ 3]);
            uint4 q1 = w4[base4 + 1u * 32u];
            {acc_var}[ 4] = cquant200_row_{lut_suffix}(q1.x, s, {lut_arg}, x, {acc_var}[ 4]);
            {acc_var}[ 5] = cquant200_row_{lut_suffix}(q1.y, s, {lut_arg}, x, {acc_var}[ 5]);
            {acc_var}[ 6] = cquant200_row_{lut_suffix}(q1.z, s, {lut_arg}, x, {acc_var}[ 6]);
            {acc_var}[ 7] = cquant200_row_{lut_suffix}(q1.w, s, {lut_arg}, x, {acc_var}[ 7]);
            uint4 q2 = w4[base4 + 2u * 32u];
            {acc_var}[ 8] = cquant200_row_{lut_suffix}(q2.x, s, {lut_arg}, x, {acc_var}[ 8]);
            {acc_var}[ 9] = cquant200_row_{lut_suffix}(q2.y, s, {lut_arg}, x, {acc_var}[ 9]);
            {acc_var}[10] = cquant200_row_{lut_suffix}(q2.z, s, {lut_arg}, x, {acc_var}[10]);
            {acc_var}[11] = cquant200_row_{lut_suffix}(q2.w, s, {lut_arg}, x, {acc_var}[11]);
            {acc_var}[12] = cquant200_row_{lut_suffix}(q3.x, s, {lut_arg}, x, {acc_var}[12]);
            {acc_var}[13] = cquant200_row_{lut_suffix}(q3.y, s, {lut_arg}, x, {acc_var}[13]);
            {acc_var}[14] = cquant200_row_{lut_suffix}(q3.z, s, {lut_arg}, x, {acc_var}[14]);
            {acc_var}[15] = cquant200_row_{lut_suffix}(q3.w, s, {lut_arg}, x, {acc_var}[15]);
"""


@functools.lru_cache(maxsize=None)
def _build_soa_gemv_kernel(
    bpw_int: int,
    num_sg: int,
    m_tiles_per_tg: int,
    use_tg_lut: bool,
    is_vec: bool,
    is_split_k: bool,
    math_mode: str,
):
    lut_suffix = "tg" if use_tg_lut else "dev"
    lut_arg = "tg_lut" if use_tg_lut else "lut"
    tg_lut_decl = (
        f"""
    threadgroup uint4 tg_lut_u4[512];
    threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_lut_u4);
    const device uint4* lut_v4 = reinterpret_cast<const device uint4*>(lut);
    for (uint i = tid; i < 512u; i += {num_sg * 32}u) {{
        tg_lut_u4[i] = lut_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
        if use_tg_lut
        else ""
    )

    if is_split_k:
        kg_range_code = """
    const uint sk = threadgroup_position_in_grid.y;
    const uint base_k = k_groups / uint(SPLIT_K);
    const uint rem_k  = k_groups % uint(SPLIT_K);
    const uint kg_start = sk * base_k + min(sk, rem_k);
    const uint kg_end   = kg_start + base_k + (sk < rem_k ? 1u : 0u);
"""
    else:
        kg_range_code = """
    const uint kg_start = 0u;
    const uint kg_end   = k_groups;
"""

    decode_block = _gen_soa_tile_decode(bpw_int, is_vec, lut_suffix, lut_arg, "w_soa", "acc[tm]")

    if m_tiles_per_tg == 1:
        mt_guard_open = ""
        mt_guard_close = ""
    else:
        mt_guard_open = "if (mt < m_tiles) {"
        mt_guard_close = "}"

    if is_split_k:
        write_stmt_sg1 = """
                const uint row = mt * 16u + lane;
                out[(size_t)sk * (m_tiles * 16u) + row] = my_sum;
"""
        write_stmt_multi = """
                const uint row = mt * 16u + r_local;
                out[(size_t)sk * (m_tiles * 16u) + row] = total;
"""
        input_names = ["x_rot", "w_soa", "lut"]
    else:
        write_stmt_sg1 = """
                const uint row = mt * 16u + lane;
                out[row] = T_OUT(my_sum * float(row_alpha[row]));
"""
        write_stmt_multi = """
                const uint row = mt * 16u + r_local;
                out[row] = T_OUT(total * float(row_alpha[row]));
"""
        input_names = ["x_rot", "w_soa", "lut", "row_alpha"]

    if num_sg == 1:
        epilogue = f"""
    MLX_MTL_PRAGMA_UNROLL
    for (uint tm = 0u; tm < {m_tiles_per_tg}u; ++tm) {{
        const uint mt = mt_base + tm;
        {mt_guard_open}
            float my_sum = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < 16u; ++r) {{
                float sv = simd_sum(acc[tm][r]);
                if (lane == r) {{
                    my_sum = sv;
                }}
            }}
            if (lane < 16u) {{
{write_stmt_sg1}
            }}
        {mt_guard_close}
    }}
"""
    else:
        epilogue = f"""
    threadgroup float red[{num_sg}][{m_tiles_per_tg * 16}];
    MLX_MTL_PRAGMA_UNROLL
    for (uint tm = 0u; tm < {m_tiles_per_tg}u; ++tm) {{
        const uint mt = mt_base + tm;
        {mt_guard_open}
            float my_sum = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < 16u; ++r) {{
                float sv = simd_sum(acc[tm][r]);
                if (lane == r) {{
                    my_sum = sv;
                }}
            }}
            if (lane < 16u) {{
                red[sg_id][tm * 16u + lane] = my_sum;
            }}
        {mt_guard_close}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < {m_tiles_per_tg * 16}u; idx += {num_sg * 32}u) {{
        const uint tm = idx >> 4;
        const uint r_local = idx & 15u;
        const uint mt = mt_base + tm;
        if (mt < m_tiles) {{
            float total = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint si = 0u; si < {num_sg}u; ++si) {{
                total += red[si][idx];
            }}
{write_stmt_multi}
        }}
    }}
"""

    source = f"""
    const uint mt_base = threadgroup_position_in_grid.x * {m_tiles_per_tg}u;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint m_tiles = uint(w_soa_shape[0]);
    const uint k_groups = uint(w_soa_shape[1]);
{tg_lut_decl}
{kg_range_code}
    float acc[{m_tiles_per_tg}][16];
    MLX_MTL_PRAGMA_UNROLL
    for (uint tm = 0u; tm < {m_tiles_per_tg}u; ++tm) {{
        MLX_MTL_PRAGMA_UNROLL
        for (uint r = 0u; r < 16u; ++r) {{
            acc[tm][r] = 0.0f;
        }}
    }}

    for (uint kg = kg_start + sg_id; kg < kg_end; kg += {num_sg}u) {{
        const uint kt = kg * 32u + lane;
        const device T_IN* xp = x_rot + (size_t)kt * 16u;
        float x[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint c = 0u; c < 16u; ++c) {{
            x[c] = float(xp[c]);
        }}

        MLX_MTL_PRAGMA_UNROLL
        for (uint tm = 0u; tm < {m_tiles_per_tg}u; ++tm) {{
            const uint mt = mt_base + tm;
            {mt_guard_open}
{decode_block}
            {mt_guard_close}
        }}
    }}
{epilogue}
"""
    v_tag = "v4vec" if is_vec else ("v2tg" if use_tg_lut else "v3l1")
    return mx.fast.metal_kernel(
        name=f"cquant_gemv_{v_tag}_b{bpw_int}_sg{num_sg}_mt{m_tiles_per_tg}_tg{int(use_tg_lut)}_sk{int(is_split_k)}_{math_mode}",
        input_names=input_names,
        output_names=["out"],
        source=source,
        header=_Coastline_GEMV_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


def _cquant_gemv_soa_dispatch(
    x_rot: mx.array,
    w_soa: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
    *,
    group_size: int = 32,
    num_sg: int = 2,
    m_tiles_per_tg: int = 1,
    split_k: int = 1,
    use_tg_lut: bool = False,
    is_vec: bool = False,
    out_dtype: Optional[mx.Dtype] = None,
    math_mode: str = "fast",
) -> mx.array:
    bpw_int = _normalize_bpw(bpw)
    assert group_size == 32, f"Coalesced SoA GEMV requires group_size==32, got {group_size}"
    assert m % 16 == 0 and n % (16 * group_size) == 0, (
        f"Coalesced SoA GEMV requires m%16==0 and n%512==0, got ({m}, {n})"
    )
    assert num_sg >= 1 and m_tiles_per_tg >= 1 and split_k >= 1
    orig_shape = x_rot.shape
    x_2d = x_rot.reshape(-1, n)
    assert x_2d.shape[0] == 1, f"SoA GEMV expects B==1, got B={x_2d.shape[0]}"
    assert w_soa.dtype == mx.uint32, f"Expected uint32 SoA weights, got {w_soa.dtype}"

    m_tiles = m // 16
    k_groups = (n // 16) // group_size
    if is_vec:
        exp_shape = (m_tiles, k_groups, 7, 32, 2) if bpw_int == 175 else (m_tiles, k_groups, 4, 32, 4)
    else:
        exp_shape = (m_tiles, k_groups, 14, 32) if bpw_int == 175 else (m_tiles, k_groups, 16, 32)
    assert w_soa.shape == exp_shape, f"Expected w_soa shape {exp_shape}, got {w_soa.shape}"

    lut_f16 = _prepare_lut(lut)
    out_dt = x_rot.dtype if out_dtype is None else out_dtype
    eff_split_k = min(int(split_k), k_groups)
    is_split = eff_split_k > 1
    num_tg_x = (m_tiles + m_tiles_per_tg - 1) // m_tiles_per_tg
    tg_x = 32 * num_sg

    kernel = _build_soa_gemv_kernel(
        bpw_int=bpw_int,
        num_sg=num_sg,
        m_tiles_per_tg=m_tiles_per_tg,
        use_tg_lut=use_tg_lut,
        is_vec=is_vec,
        is_split_k=is_split,
        math_mode=math_mode,
    )

    if not is_split:
        out = kernel(
            inputs=[x_2d, w_soa, lut_f16, row_alpha],
            template=[("T_IN", x_2d.dtype), ("T_OUT", out_dt), ("T_ALPHA", row_alpha.dtype)],
            grid=(num_tg_x * tg_x, 1, 1),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[(1, m)],
            output_dtypes=[out_dt],
        )[0]
    else:
        partial = kernel(
            inputs=[x_2d, w_soa, lut_f16],
            template=[("T_IN", x_2d.dtype), ("SPLIT_K", eff_split_k)],
            grid=(num_tg_x * tg_x, eff_split_k, 1),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[(eff_split_k, m)],
            output_dtypes=[mx.float32],
        )[0]
        out = _reduce_split_k_alpha(partial, row_alpha, out_dt, math_mode=math_mode)

    return out.reshape(*orig_shape[:-1], m)


def cquant_gemv_v2_soa_tg(
    x_rot: mx.array,
    w_soa: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
    *,
    group_size: int = 32,
    num_sg: int = 4,
    m_tiles_per_tg: int = 1,
    split_k: int = 1,
    out_dtype: Optional[mx.Dtype] = None,
    math_mode: str = "fast",
) -> mx.array:
    """Variant V2: Coalesced SoA uint32 GEMV with cooperative 8 KB threadgroup `tg_lut[4096]`."""
    return _cquant_gemv_soa_dispatch(
        x_rot, w_soa, lut, row_alpha, m, n, bpw,
        group_size=group_size,
        num_sg=num_sg,
        m_tiles_per_tg=m_tiles_per_tg,
        split_k=split_k,
        use_tg_lut=True,
        is_vec=False,
        out_dtype=out_dtype,
        math_mode=math_mode,
    )


def cquant_gemv_v3_soa_l1(
    x_rot: mx.array,
    w_soa: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
    *,
    group_size: int = 32,
    num_sg: int = 2,
    m_tiles_per_tg: int = 1,
    split_k: int = 1,
    out_dtype: Optional[mx.Dtype] = None,
    math_mode: str = "fast",
) -> mx.array:
    """Variant V3: Coalesced SoA uint32 GEMV reading 8 KB LUT directly from L1/constant cache."""
    return _cquant_gemv_soa_dispatch(
        x_rot, w_soa, lut, row_alpha, m, n, bpw,
        group_size=group_size,
        num_sg=num_sg,
        m_tiles_per_tg=m_tiles_per_tg,
        split_k=split_k,
        use_tg_lut=False,
        is_vec=False,
        out_dtype=out_dtype,
        math_mode=math_mode,
    )


def cquant_gemv_v4_vec(
    x_rot: mx.array,
    w_vec: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
    *,
    group_size: int = 32,
    num_sg: int = 2,
    m_tiles_per_tg: int = 1,
    split_k: int = 1,
    use_tg_lut: bool = False,
    out_dtype: Optional[mx.Dtype] = None,
    math_mode: str = "fast",
) -> mx.array:
    """Variant V4: Wide coalesced `uint2` (1.75 bpw) / `uint4` (2.00 bpw) GEMV + Split-K."""
    return _cquant_gemv_soa_dispatch(
        x_rot, w_vec, lut, row_alpha, m, n, bpw,
        group_size=group_size,
        num_sg=num_sg,
        m_tiles_per_tg=m_tiles_per_tg,
        split_k=split_k,
        use_tg_lut=use_tg_lut,
        is_vec=True,
        out_dtype=out_dtype,
        math_mode=math_mode,
    )


# ==============================================================================
# 4. Fused Dual-GEMV (`cquant_dual_gemv_175`) for `gate_proj + up_proj` etc.
# ==============================================================================

@functools.lru_cache(maxsize=None)
def _build_dual_gemv_175_kernel(
    num_sg: int,
    m_tiles_per_tg: int,
    use_tg_lut: bool,
    is_u2: bool,
    mode: str,
    math_mode: str,
):
    lut_suffix = "tg" if use_tg_lut else "dev"
    mt_guard_open = "" if m_tiles_per_tg == 1 else "if (mt < m_tiles) {"
    mt_guard_close = "" if m_tiles_per_tg == 1 else "}"

    if mode == "grid_y":
        # Doubles grid parallelism (grid_y = 2); tg_y=0 computes A, tg_y=1 computes B.
        # Keeps half the register pressure and half the TG SRAM vs shared_x.
        lut_arg = "tg_lut" if use_tg_lut else "lut_dev"
        tg_lut_decl = (
            f"""
    threadgroup uint4 tg_lut_u4[512];
    threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_lut_u4);
    const device uint4* lut_v4 = reinterpret_cast<const device uint4*>(lut_dev);
    for (uint i = tid; i < 512u; i += {num_sg * 32}u) {{
        tg_lut_u4[i] = lut_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
            if use_tg_lut
            else ""
        )
        decode_block = _gen_soa_tile_decode(175, is_u2, lut_suffix, lut_arg, "w_ptr", "acc[tm]")

        if num_sg == 1:
            epilogue = f"""
    MLX_MTL_PRAGMA_UNROLL
    for (uint tm = 0u; tm < {m_tiles_per_tg}u; ++tm) {{
        const uint mt = mt_base + tm;
        {mt_guard_open}
            float my_sum = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < 16u; ++r) {{
                float sv = simd_sum(acc[tm][r]);
                if (lane == r) my_sum = sv;
            }}
            if (lane < 16u) {{
                const uint row = mt * 16u + lane;
                out_ptr[row] = T_OUT(my_sum * float(alpha_ptr[row]));
            }}
        {mt_guard_close}
    }}
"""
        else:
            epilogue = f"""
    threadgroup float red[{num_sg}][{m_tiles_per_tg * 16}];
    MLX_MTL_PRAGMA_UNROLL
    for (uint tm = 0u; tm < {m_tiles_per_tg}u; ++tm) {{
        const uint mt = mt_base + tm;
        {mt_guard_open}
            float my_sum = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < 16u; ++r) {{
                float sv = simd_sum(acc[tm][r]);
                if (lane == r) my_sum = sv;
            }}
            if (lane < 16u) {{
                red[sg_id][tm * 16u + lane] = my_sum;
            }}
        {mt_guard_close}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < {m_tiles_per_tg * 16}u; idx += {num_sg * 32}u) {{
        const uint tm = idx >> 4;
        const uint r_local = idx & 15u;
        const uint mt = mt_base + tm;
        if (mt < m_tiles) {{
            float total = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint si = 0u; si < {num_sg}u; ++si) {{
                total += red[si][idx];
            }}
            const uint row = mt * 16u + r_local;
            out_ptr[row] = T_OUT(total * float(alpha_ptr[row]));
        }}
    }}
"""

        source = f"""
    const bool is_b = (threadgroup_position_in_grid.y != 0u);
    const device uint32_t* w_ptr = is_b ? w_b : w_a;
    const device half* lut_dev = is_b ? lut_b : lut_a;
    const device T_ALPHA* alpha_ptr = is_b ? alpha_b : alpha_a;
    device T_OUT* out_ptr = is_b ? out_b : out_a;

    const uint mt_base = threadgroup_position_in_grid.x * {m_tiles_per_tg}u;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint m_tiles = uint(w_a_shape[0]);
    const uint k_groups = uint(w_a_shape[1]);
{tg_lut_decl}
    float acc[{m_tiles_per_tg}][16];
    MLX_MTL_PRAGMA_UNROLL
    for (uint tm = 0u; tm < {m_tiles_per_tg}u; ++tm) {{
        MLX_MTL_PRAGMA_UNROLL
        for (uint r = 0u; r < 16u; ++r) {{
            acc[tm][r] = 0.0f;
        }}
    }}

    for (uint kg = sg_id; kg < k_groups; kg += {num_sg}u) {{
        const uint kt = kg * 32u + lane;
        const device T_IN* xp = x_rot + (size_t)kt * 16u;
        float x[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint c = 0u; c < 16u; ++c) {{
            x[c] = float(xp[c]);
        }}
        MLX_MTL_PRAGMA_UNROLL
        for (uint tm = 0u; tm < {m_tiles_per_tg}u; ++tm) {{
            const uint mt = mt_base + tm;
            {mt_guard_open}
{decode_block}
            {mt_guard_close}
        }}
    }}
{epilogue}
"""
    elif mode == "shared_x":
        # Each TG loads x[16] ONCE per kg and accumulates BOTH A and B in one pass.
        lut_a_arg = "tg_lut_a" if use_tg_lut else "lut_a"
        lut_b_arg = "tg_lut_b" if use_tg_lut else "lut_b"
        tg_lut_decl = (
            f"""
    threadgroup uint4 tg_lut_a_u4[512];
    threadgroup uint4 tg_lut_b_u4[512];
    threadgroup half* tg_lut_a = reinterpret_cast<threadgroup half*>(tg_lut_a_u4);
    threadgroup half* tg_lut_b = reinterpret_cast<threadgroup half*>(tg_lut_b_u4);
    const device uint4* la_v4 = reinterpret_cast<const device uint4*>(lut_a);
    const device uint4* lb_v4 = reinterpret_cast<const device uint4*>(lut_b);
    for (uint i = tid; i < 512u; i += {num_sg * 32}u) {{
        tg_lut_a_u4[i] = la_v4[i];
        tg_lut_b_u4[i] = lb_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
            if use_tg_lut
            else ""
        )
        decode_a = _gen_soa_tile_decode(175, is_u2, lut_suffix, lut_a_arg, "w_a", "acc_a[tm]")
        decode_b = _gen_soa_tile_decode(175, is_u2, lut_suffix, lut_b_arg, "w_b", "acc_b[tm]")

        if num_sg == 1:
            epilogue = f"""
    MLX_MTL_PRAGMA_UNROLL
    for (uint tm = 0u; tm < {m_tiles_per_tg}u; ++tm) {{
        const uint mt = mt_base + tm;
        {mt_guard_open}
            float sum_a = 0.0f;
            float sum_b = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < 16u; ++r) {{
                float sva = simd_sum(acc_a[tm][r]);
                float svb = simd_sum(acc_b[tm][r]);
                if (lane == r) {{
                    sum_a = sva;
                    sum_b = svb;
                }}
            }}
            if (lane < 16u) {{
                const uint row = mt * 16u + lane;
                out_a[row] = T_OUT(sum_a * float(alpha_a[row]));
                out_b[row] = T_OUT(sum_b * float(alpha_b[row]));
            }}
        {mt_guard_close}
    }}
"""
        else:
            epilogue = f"""
    threadgroup float red_a[{num_sg}][{m_tiles_per_tg * 16}];
    threadgroup float red_b[{num_sg}][{m_tiles_per_tg * 16}];
    MLX_MTL_PRAGMA_UNROLL
    for (uint tm = 0u; tm < {m_tiles_per_tg}u; ++tm) {{
        const uint mt = mt_base + tm;
        {mt_guard_open}
            float sum_a = 0.0f;
            float sum_b = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < 16u; ++r) {{
                float sva = simd_sum(acc_a[tm][r]);
                float svb = simd_sum(acc_b[tm][r]);
                if (lane == r) {{
                    sum_a = sva;
                    sum_b = svb;
                }}
            }}
            if (lane < 16u) {{
                red_a[sg_id][tm * 16u + lane] = sum_a;
                red_b[sg_id][tm * 16u + lane] = sum_b;
            }}
        {mt_guard_close}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < {m_tiles_per_tg * 16}u; idx += {num_sg * 32}u) {{
        const uint tm = idx >> 4;
        const uint r_local = idx & 15u;
        const uint mt = mt_base + tm;
        if (mt < m_tiles) {{
            float tot_a = 0.0f;
            float tot_b = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint si = 0u; si < {num_sg}u; ++si) {{
                tot_a += red_a[si][idx];
                tot_b += red_b[si][idx];
            }}
            const uint row = mt * 16u + r_local;
            out_a[row] = T_OUT(tot_a * float(alpha_a[row]));
            out_b[row] = T_OUT(tot_b * float(alpha_b[row]));
        }}
    }}
"""

        source = f"""
    const uint mt_base = threadgroup_position_in_grid.x * {m_tiles_per_tg}u;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint m_tiles = uint(w_a_shape[0]);
    const uint k_groups = uint(w_a_shape[1]);
{tg_lut_decl}
    float acc_a[{m_tiles_per_tg}][16];
    float acc_b[{m_tiles_per_tg}][16];
    MLX_MTL_PRAGMA_UNROLL
    for (uint tm = 0u; tm < {m_tiles_per_tg}u; ++tm) {{
        MLX_MTL_PRAGMA_UNROLL
        for (uint r = 0u; r < 16u; ++r) {{
            acc_a[tm][r] = 0.0f;
            acc_b[tm][r] = 0.0f;
        }}
    }}

    for (uint kg = sg_id; kg < k_groups; kg += {num_sg}u) {{
        const uint kt = kg * 32u + lane;
        const device T_IN* xp = x_rot + (size_t)kt * 16u;
        float x[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint c = 0u; c < 16u; ++c) {{
            x[c] = float(xp[c]);
        }}
        MLX_MTL_PRAGMA_UNROLL
        for (uint tm = 0u; tm < {m_tiles_per_tg}u; ++tm) {{
            const uint mt = mt_base + tm;
            {mt_guard_open}
                {{
{decode_a}
                }}
                {{
{decode_b}
                }}
            {mt_guard_close}
        }}
    }}
{epilogue}
"""
    else:
        raise ValueError(f"Unsupported dual GEMV mode={mode!r}; expected 'grid_y' or 'shared_x'")

    return mx.fast.metal_kernel(
        name=f"cquant_dual_gemv_175_{mode}_u2{int(is_u2)}_sg{num_sg}_mt{m_tiles_per_tg}_tg{int(use_tg_lut)}_{math_mode}",
        input_names=["x_rot", "w_a", "lut_a", "alpha_a", "w_b", "lut_b", "alpha_b"],
        output_names=["out_a", "out_b"],
        source=source,
        header=_Coastline_GEMV_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


def cquant_dual_gemv_175(
    x_rot: mx.array,
    w_a: mx.array,
    lut_a: mx.array,
    alpha_a: mx.array,
    w_b: mx.array,
    lut_b: mx.array,
    alpha_b: mx.array,
    m: int,
    n: int,
    *,
    group_size: int = 32,
    is_u2: bool = False,
    num_sg: int = 2,
    m_tiles_per_tg: int = 1,
    use_tg_lut: bool = False,
    mode: str = "grid_y",
    out_dtype: Optional[mx.Dtype] = None,
    math_mode: str = "fast",
) -> Tuple[mx.array, mx.array]:
    """Fused Dual 1.75 bpw Coastline GEMV for paired projections (`gate+up`, `k+v`, `in_proj_a+b`).

    Args:
        mode:
          - `"grid_y"`: Doubles grid parallelism (`grid_y = 2`, `tg_y=0` -> A, `tg_y=1` -> B)
            in a single Metal launch with half the register/SRAM pressure.
          - `"shared_x"`: Loads `x_rot` once per `kg` into registers and computes A and B
            within the same threadgroup.
    """
    if group_size != 32 or (n % 512) != 0:
        y_a = cquant_linear_rot(
            x_rot, w_a, lut_a, alpha_a, m=m, n=n, bpw=1.75,
            group_size=group_size, is_u2_or_u4=bool(is_u2 or w_a.ndim == 5),
            out_dtype=out_dtype, math_mode=math_mode,
        )
        y_b = cquant_linear_rot(
            x_rot, w_b, lut_b, alpha_b, m=m, n=n, bpw=1.75,
            group_size=group_size, is_u2_or_u4=bool(is_u2 or w_b.ndim == 5),
            out_dtype=out_dtype, math_mode=math_mode,
        )
        return y_a, y_b

    orig_shape = x_rot.shape
    x_2d = x_rot.reshape(-1, n)
    assert x_2d.shape[0] == 1, f"cquant_dual_gemv_175 expects B==1, got B={x_2d.shape[0]}"
    assert w_a.shape == w_b.shape, f"w_a and w_b shape mismatch: {w_a.shape} vs {w_b.shape}"
    assert alpha_a.dtype == alpha_b.dtype, f"alpha_a/alpha_b dtype mismatch: {alpha_a.dtype} vs {alpha_b.dtype}"

    eff_is_u2 = bool(is_u2 or w_a.ndim == 5)
    m_tiles = m // 16
    k_groups = (n // 16) // group_size
    exp_shape = (m_tiles, k_groups, 7, 32, 2) if eff_is_u2 else (m_tiles, k_groups, 14, 32)
    assert w_a.shape == exp_shape, f"Expected w_a shape {exp_shape}, got {w_a.shape}"

    lut_a_f16 = _prepare_lut(lut_a)
    lut_b_f16 = _prepare_lut(lut_b)
    out_dt = x_rot.dtype if out_dtype is None else out_dtype
    num_tg_x = (m_tiles + m_tiles_per_tg - 1) // m_tiles_per_tg
    tg_x = 32 * num_sg
    grid_y = 2 if mode == "grid_y" else 1

    kernel = _build_dual_gemv_175_kernel(
        num_sg=num_sg,
        m_tiles_per_tg=m_tiles_per_tg,
        use_tg_lut=use_tg_lut,
        is_u2=eff_is_u2,
        mode=mode,
        math_mode=math_mode,
    )
    out_a, out_b = kernel(
        inputs=[x_2d, w_a, lut_a_f16, alpha_a, w_b, lut_b_f16, alpha_b],
        template=[("T_IN", x_2d.dtype), ("T_OUT", out_dt), ("T_ALPHA", alpha_a.dtype)],
        grid=(num_tg_x * tg_x, grid_y, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(1, m), (1, m)],
        output_dtypes=[out_dt, out_dt],
    )
    return out_a.reshape(*orig_shape[:-1], m), out_b.reshape(*orig_shape[:-1], m)


# ==============================================================================
# 4b. Variant V5 — M4 Max Champion `HYB-Paired` Kernels (1.75 bpw, Dual, 2.00 bpw)
# ==============================================================================

_SCALAR_ACC_DECL = """
    float a0  = 0.0f, a1  = 0.0f, a2  = 0.0f, a3  = 0.0f;
    float a4  = 0.0f, a5  = 0.0f, a6  = 0.0f, a7  = 0.0f;
    float a8  = 0.0f, a9  = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;
"""

_SCALAR_SIMD_RED = """
    float my_sum = 0.0f;
    { float sv = simd_sum(a0);  if (lane ==  0u) my_sum = sv; }
    { float sv = simd_sum(a1);  if (lane ==  1u) my_sum = sv; }
    { float sv = simd_sum(a2);  if (lane ==  2u) my_sum = sv; }
    { float sv = simd_sum(a3);  if (lane ==  3u) my_sum = sv; }
    { float sv = simd_sum(a4);  if (lane ==  4u) my_sum = sv; }
    { float sv = simd_sum(a5);  if (lane ==  5u) my_sum = sv; }
    { float sv = simd_sum(a6);  if (lane ==  6u) my_sum = sv; }
    { float sv = simd_sum(a7);  if (lane ==  7u) my_sum = sv; }
    { float sv = simd_sum(a8);  if (lane ==  8u) my_sum = sv; }
    { float sv = simd_sum(a9);  if (lane ==  9u) my_sum = sv; }
    { float sv = simd_sum(a10); if (lane == 10u) my_sum = sv; }
    { float sv = simd_sum(a11); if (lane == 11u) my_sum = sv; }
    { float sv = simd_sum(a12); if (lane == 12u) my_sum = sv; }
    { float sv = simd_sum(a13); if (lane == 13u) my_sum = sv; }
    { float sv = simd_sum(a14); if (lane == 14u) my_sum = sv; }
    { float sv = simd_sum(a15); if (lane == 15u) my_sum = sv; }
"""


@functools.lru_cache(maxsize=None)
def _build_v5_hyb_175_kernel(num_sg: int, mode: str, math_mode: str):
    if mode not in ("mt_per_sg", "k_split"):
        raise ValueError(f"Unsupported V5 1.75 bpw mode={mode!r}; expected 'mt_per_sg' or 'k_split'")

    tile_body = """
        const uint kt = kg * 32u + lane;
        const device T_IN* xp = x_rot + (size_t)kt * 16u;
        float2 x0, x1, x2, x3, x4, x5, x6, x7;
        cquant_load_x16<T_IN>(xp, x0, x1, x2, x3, x4, x5, x6, x7);

        const size_t base = ((size_t)mt * k_groups + kg) * (14u * 32u) + lane;
        uint32_t u13 = w_soa[base + 13u * 32u];
        uint32_t s = u13 & 0xFFFu;
        uint32_t u0  = w_soa[base +  0u * 32u];
        uint32_t u1  = w_soa[base +  1u * 32u];
        uint32_t u2  = w_soa[base +  2u * 32u];
        uint32_t u3  = w_soa[base +  3u * 32u];
        uint32_t u4  = w_soa[base +  4u * 32u];
        uint32_t u5  = w_soa[base +  5u * 32u];
        uint32_t u6  = w_soa[base +  6u * 32u];
        cquant175_8rows_hyb_scalar(
            u0, u1, u2, u3, u4, u5, u6, s, tg_p1, p2,
            x0, x1, x2, x3, x4, x5, x6, x7,
            a0, a1, a2, a3, a4, a5, a6, a7);
        uint32_t u7  = w_soa[base +  7u * 32u];
        uint32_t u8  = w_soa[base +  8u * 32u];
        uint32_t u9  = w_soa[base +  9u * 32u];
        uint32_t u10 = w_soa[base + 10u * 32u];
        uint32_t u11 = w_soa[base + 11u * 32u];
        uint32_t u12 = w_soa[base + 12u * 32u];
        cquant175_8rows_hyb_scalar(
            u7, u8, u9, u10, u11, u12, u13, s, tg_p1, p2,
            x0, x1, x2, x3, x4, x5, x6, x7,
            a8, a9, a10, a11, a12, a13, a14, a15);
"""

    if mode == "mt_per_sg":
        source = f"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint m_tiles = uint(w_soa_shape[0]);
    const uint k_groups = uint(w_soa_shape[1]);

    threadgroup uint4 tg_p1_u4[2048];
    threadgroup half2* tg_p1 = reinterpret_cast<threadgroup half2*>(tg_p1_u4);
    const device uint4* p1_v4 = reinterpret_cast<const device uint4*>(lut_p1);
    for (uint i = tid; i < 2048u; i += {num_sg * 32}u) {{
        tg_p1_u4[i] = p1_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint mt = threadgroup_position_in_grid.x * {num_sg}u + sg_id;
    if (mt >= m_tiles) {{
        return;
    }}

    const device half2* p2 = reinterpret_cast<const device half2*>(lut_p2);
{_SCALAR_ACC_DECL}
    for (uint kg = 0u; kg < k_groups; ++kg) {{
{tile_body}
    }}
{_SCALAR_SIMD_RED}
    if (lane < 16u) {{
        const uint row = mt * 16u + lane;
        out[row] = T_OUT(my_sum * float(row_alpha[row]));
    }}
"""
    else:
        if num_sg == 1:
            epilogue = """
    if (lane < 16u) {
        const uint row = mt * 16u + lane;
        out[row] = T_OUT(my_sum * float(row_alpha[row]));
    }
"""
        else:
            epilogue = f"""
    // Ensure all SIMD-groups finish reading tg_p1 before aliasing it as scratchpad (<= 32 KB TG SRAM)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red = reinterpret_cast<threadgroup float*>(tg_p1_u4);
    if (lane < 16u) {{
        red[sg_id * 16u + lane] = my_sum;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {{
        float total = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint si = 0u; si < {num_sg}u; ++si) {{
            total += red[si * 16u + tid];
        }}
        const uint row = mt * 16u + tid;
        out[row] = T_OUT(total * float(row_alpha[row]));
    }}
"""
        source = f"""
    const uint mt = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint k_groups = uint(w_soa_shape[1]);

    threadgroup uint4 tg_p1_u4[2048];
    threadgroup half2* tg_p1 = reinterpret_cast<threadgroup half2*>(tg_p1_u4);
    const device uint4* p1_v4 = reinterpret_cast<const device uint4*>(lut_p1);
    for (uint i = tid; i < 2048u; i += {num_sg * 32}u) {{
        tg_p1_u4[i] = p1_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device half2* p2 = reinterpret_cast<const device half2*>(lut_p2);
{_SCALAR_ACC_DECL}
    for (uint kg = sg_id; kg < k_groups; kg += {num_sg}u) {{
{tile_body}
    }}
{_SCALAR_SIMD_RED}{epilogue}
"""

    return mx.fast.metal_kernel(
        name=f"cquant_gemv_v5_hyb_175_{mode}_sg{num_sg}_{math_mode}",
        input_names=["x_rot", "w_soa", "lut_p1", "lut_p2", "row_alpha"],
        output_names=["out"],
        source=source,
        header=_Coastline_V5_HYB_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


def cquant_gemv_v5_hyb_175(
    x_rot: mx.array,
    w_soa: mx.array,
    lut_p1: mx.array,
    lut_p2: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    *,
    num_sg: int = 6,
    mode: str = "mt_per_sg",
    out_dtype: Optional[mx.Dtype] = None,
    math_mode: str = "fast",
) -> mx.array:
    """Variant V5 `HYB-Paired` 1.75 bpw GEMV champion (M4 Max 1.78x cold-DRAM winner).

    Uses 32 KB threadgroup SRAM for `lut_p1` (`[8192, 2]` FP16) + 64 KB L1 cache for
    `lut_p2` (`[16384, 2]` FP16) with 0-divergence dual-pipe 2-way interleaved `float2` FMA.

    Args:
        mode:
          - `"mt_per_sg"`: Each SIMD-group owns one distinct M-tile (`num_sg=6` for `M > 2048`,
            `num_sg=4` for `64 < M <= 2048`), zero K-tail imbalance, zero end barrier.
          - `"k_split"`: `num_sg` SIMD-groups split `k_groups` for small `M` (e.g. `M = 48`),
            reusing `tg_p1` storage as the reduction scratchpad (strictly `<= 32 KB` TG SRAM).
    """
    assert m % 16 == 0 and n % 512 == 0, f"V5 HYB-Paired requires m%16==0 and n%512==0, got ({m}, {n})"
    assert num_sg >= 1, f"Expected num_sg >= 1, got {num_sg}"
    assert mode in ("mt_per_sg", "k_split"), f"Unsupported mode={mode!r}"

    orig_shape = x_rot.shape
    x_2d = x_rot.reshape(-1, n)
    assert x_2d.shape[0] == 1, f"cquant_gemv_v5_hyb_175 expects B==1, got B={x_2d.shape[0]}"
    assert w_soa.dtype == mx.uint32, f"Expected uint32 4D SoA weights, got {w_soa.dtype}"

    m_tiles = m // 16
    k_groups = n // 512
    exp_shape = (m_tiles, k_groups, 14, 32)
    assert w_soa.shape == exp_shape, f"Expected 4D w_soa shape {exp_shape}, got {w_soa.shape}"

    p1_f16 = _prepare_lut(lut_p1)
    p2_f16 = _prepare_lut(lut_p2)
    assert p1_f16.shape == (8192, 2), f"Expected lut_p1 shape (8192, 2), got {p1_f16.shape}"
    assert p2_f16.shape == (16384, 2), f"Expected lut_p2 shape (16384, 2), got {p2_f16.shape}"

    out_dt = x_rot.dtype if out_dtype is None else out_dtype
    tg_x = 32 * num_sg
    num_tg_x = (m_tiles + num_sg - 1) // num_sg if mode == "mt_per_sg" else m_tiles

    kernel = _build_v5_hyb_175_kernel(num_sg=num_sg, mode=mode, math_mode=math_mode)
    out = kernel(
        inputs=[x_2d, w_soa, p1_f16, p2_f16, row_alpha],
        template=[("T_IN", x_2d.dtype), ("T_OUT", out_dt)],
        grid=(num_tg_x * tg_x, 1, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(1, m)],
        output_dtypes=[out_dt],
    )[0]
    return out.reshape(*orig_shape[:-1], m)


@functools.lru_cache(maxsize=None)
def _build_dual_v5_hyb_175_kernel(num_sg: int, mode: str, math_mode: str):
    if mode not in ("mt_per_sg", "k_split"):
        raise ValueError(f"Unsupported dual V5 1.75 bpw mode={mode!r}; expected 'mt_per_sg' or 'k_split'")

    tile_body = """
        const uint kt = kg * 32u + lane;
        const device T_IN* xp = x_rot + (size_t)kt * 16u;
        float2 x0, x1, x2, x3, x4, x5, x6, x7;
        cquant_load_x16<T_IN>(xp, x0, x1, x2, x3, x4, x5, x6, x7);

        const size_t base = ((size_t)mt * k_groups + kg) * (14u * 32u) + lane;
        uint32_t u13 = w_ptr[base + 13u * 32u];
        uint32_t s = u13 & 0xFFFu;
        uint32_t u0  = w_ptr[base +  0u * 32u];
        uint32_t u1  = w_ptr[base +  1u * 32u];
        uint32_t u2  = w_ptr[base +  2u * 32u];
        uint32_t u3  = w_ptr[base +  3u * 32u];
        uint32_t u4  = w_ptr[base +  4u * 32u];
        uint32_t u5  = w_ptr[base +  5u * 32u];
        uint32_t u6  = w_ptr[base +  6u * 32u];
        cquant175_8rows_hyb_scalar(
            u0, u1, u2, u3, u4, u5, u6, s, tg_p1, p2,
            x0, x1, x2, x3, x4, x5, x6, x7,
            a0, a1, a2, a3, a4, a5, a6, a7);
        uint32_t u7  = w_ptr[base +  7u * 32u];
        uint32_t u8  = w_ptr[base +  8u * 32u];
        uint32_t u9  = w_ptr[base +  9u * 32u];
        uint32_t u10 = w_ptr[base + 10u * 32u];
        uint32_t u11 = w_ptr[base + 11u * 32u];
        uint32_t u12 = w_ptr[base + 12u * 32u];
        cquant175_8rows_hyb_scalar(
            u7, u8, u9, u10, u11, u12, u13, s, tg_p1, p2,
            x0, x1, x2, x3, x4, x5, x6, x7,
            a8, a9, a10, a11, a12, a13, a14, a15);
"""

    proj_select = """
    const bool is_b = (threadgroup_position_in_grid.y != 0u);
    const device uint32_t* w_ptr = is_b ? w_b : w_a;
    const device half* p1_dev = is_b ? lut_p1_b : lut_p1_a;
    const device half* p2_dev = is_b ? lut_p2_b : lut_p2_a;
    const device T_ALPHA* alpha_ptr = is_b ? alpha_b : alpha_a;
    device T_OUT* out_ptr = is_b ? out_b : out_a;
"""

    if mode == "mt_per_sg":
        source = f"""
{proj_select}
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint m_tiles = uint(w_a_shape[0]);
    const uint k_groups = uint(w_a_shape[1]);

    threadgroup uint4 tg_p1_u4[2048];
    threadgroup half2* tg_p1 = reinterpret_cast<threadgroup half2*>(tg_p1_u4);
    const device uint4* p1_v4 = reinterpret_cast<const device uint4*>(p1_dev);
    for (uint i = tid; i < 2048u; i += {num_sg * 32}u) {{
        tg_p1_u4[i] = p1_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint mt = threadgroup_position_in_grid.x * {num_sg}u + sg_id;
    if (mt >= m_tiles) {{
        return;
    }}

    const device half2* p2 = reinterpret_cast<const device half2*>(p2_dev);
{_SCALAR_ACC_DECL}
    for (uint kg = 0u; kg < k_groups; ++kg) {{
{tile_body}
    }}
{_SCALAR_SIMD_RED}
    if (lane < 16u) {{
        const uint row = mt * 16u + lane;
        out_ptr[row] = T_OUT(my_sum * float(alpha_ptr[row]));
    }}
"""
    else:
        if num_sg == 1:
            epilogue = """
    if (lane < 16u) {
        const uint row = mt * 16u + lane;
        out_ptr[row] = T_OUT(my_sum * float(alpha_ptr[row]));
    }
"""
        else:
            epilogue = f"""
    // Ensure all SIMD-groups finish reading tg_p1 before aliasing it as scratchpad (<= 32 KB TG SRAM)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red = reinterpret_cast<threadgroup float*>(tg_p1_u4);
    if (lane < 16u) {{
        red[sg_id * 16u + lane] = my_sum;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {{
        float total = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint si = 0u; si < {num_sg}u; ++si) {{
            total += red[si * 16u + tid];
        }}
        const uint row = mt * 16u + tid;
        out_ptr[row] = T_OUT(total * float(alpha_ptr[row]));
    }}
"""
        source = f"""
{proj_select}
    const uint mt = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint k_groups = uint(w_a_shape[1]);

    threadgroup uint4 tg_p1_u4[2048];
    threadgroup half2* tg_p1 = reinterpret_cast<threadgroup half2*>(tg_p1_u4);
    const device uint4* p1_v4 = reinterpret_cast<const device uint4*>(p1_dev);
    for (uint i = tid; i < 2048u; i += {num_sg * 32}u) {{
        tg_p1_u4[i] = p1_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device half2* p2 = reinterpret_cast<const device half2*>(p2_dev);
{_SCALAR_ACC_DECL}
    for (uint kg = sg_id; kg < k_groups; kg += {num_sg}u) {{
{tile_body}
    }}
{_SCALAR_SIMD_RED}{epilogue}
"""

    return mx.fast.metal_kernel(
        name=f"cquant_dual_gemv_v5_hyb_175_{mode}_sg{num_sg}_{math_mode}",
        input_names=[
            "x_rot",
            "w_a",
            "lut_p1_a",
            "lut_p2_a",
            "alpha_a",
            "w_b",
            "lut_p1_b",
            "lut_p2_b",
            "alpha_b",
        ],
        output_names=["out_a", "out_b"],
        source=source,
        header=_Coastline_V5_HYB_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


def cquant_dual_gemv_v5_hyb_175(
    x_rot: mx.array,
    w_a: mx.array,
    lut_p1_a: mx.array,
    lut_p2_a: mx.array,
    alpha_a: mx.array,
    w_b: mx.array,
    lut_p1_b: mx.array,
    lut_p2_b: mx.array,
    alpha_b: mx.array,
    m: int,
    n: int,
    *,
    num_sg: int = 6,
    mode: str = "mt_per_sg",
    out_dtype: Optional[mx.Dtype] = None,
    math_mode: str = "fast",
) -> Tuple[mx.array, mx.array]:
    """Single-launch fused dual V5 `HYB-Paired` 1.75 bpw GEMV (`grid_y = 2`).

    Cuts 128 Metal kernel launches per token across 27B (`64 gate+up`, `16 k+v`, `48 a+b`)
    with zero overhead relative to standalone `cquant_gemv_v5_hyb_175`.
    """
    assert m % 16 == 0 and n % 512 == 0, f"Dual V5 HYB-Paired requires m%16==0 and n%512==0, got ({m}, {n})"
    assert num_sg >= 1, f"Expected num_sg >= 1, got {num_sg}"
    assert mode in ("mt_per_sg", "k_split"), f"Unsupported mode={mode!r}"

    orig_shape = x_rot.shape
    x_2d = x_rot.reshape(-1, n)
    assert x_2d.shape[0] == 1, f"cquant_dual_gemv_v5_hyb_175 expects B==1, got B={x_2d.shape[0]}"
    assert w_a.dtype == mx.uint32 and w_b.dtype == mx.uint32
    assert alpha_a.dtype == alpha_b.dtype, f"alpha_a/alpha_b dtype mismatch: {alpha_a.dtype} vs {alpha_b.dtype}"

    m_tiles = m // 16
    k_groups = n // 512
    exp_shape = (m_tiles, k_groups, 14, 32)
    assert w_a.shape == exp_shape and w_b.shape == exp_shape, (
        f"Expected 4D w_a/w_b shape {exp_shape}, got {w_a.shape} and {w_b.shape}"
    )

    p1_a = _prepare_lut(lut_p1_a)
    p2_a = _prepare_lut(lut_p2_a)
    p1_b = _prepare_lut(lut_p1_b)
    p2_b = _prepare_lut(lut_p2_b)
    assert p1_a.shape == (8192, 2) and p1_b.shape == (8192, 2)
    assert p2_a.shape == (16384, 2) and p2_b.shape == (16384, 2)

    out_dt = x_rot.dtype if out_dtype is None else out_dtype
    tg_x = 32 * num_sg
    num_tg_x = (m_tiles + num_sg - 1) // num_sg if mode == "mt_per_sg" else m_tiles

    kernel = _build_dual_v5_hyb_175_kernel(num_sg=num_sg, mode=mode, math_mode=math_mode)
    out_a, out_b = kernel(
        inputs=[x_2d, w_a, p1_a, p2_a, alpha_a, w_b, p1_b, p2_b, alpha_b],
        template=[("T_IN", x_2d.dtype), ("T_OUT", out_dt), ("T_ALPHA", alpha_a.dtype)],
        grid=(num_tg_x * tg_x, 2, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(1, m), (1, m)],
        output_dtypes=[out_dt, out_dt],
    )
    return out_a.reshape(*orig_shape[:-1], m), out_b.reshape(*orig_shape[:-1], m)


@functools.lru_cache(maxsize=None)
def _build_v5_hyb_200_kernel(num_sg: int, is_u4: bool, math_mode: str):
    if is_u4:
        decode_block = """
        const device uint4* w4 = reinterpret_cast<const device uint4*>(w_soa);
        const size_t base4 = ((size_t)mt * k_groups + kg) * (4u * 32u) + lane;
        uint4 q3 = w4[base4 + 3u * 32u];
        uint32_t s = q3.w & 0xFFFu;
        uint4 q0 = w4[base4 + 0u * 32u];
        a0  = cquant200_row_hyb(q0.x, s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a0);
        a1  = cquant200_row_hyb(q0.y, s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a1);
        a2  = cquant200_row_hyb(q0.z, s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a2);
        a3  = cquant200_row_hyb(q0.w, s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a3);
        uint4 q1 = w4[base4 + 1u * 32u];
        a4  = cquant200_row_hyb(q1.x, s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a4);
        a5  = cquant200_row_hyb(q1.y, s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a5);
        a6  = cquant200_row_hyb(q1.z, s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a6);
        a7  = cquant200_row_hyb(q1.w, s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a7);
        uint4 q2 = w4[base4 + 2u * 32u];
        a8  = cquant200_row_hyb(q2.x, s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a8);
        a9  = cquant200_row_hyb(q2.y, s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a9);
        a10 = cquant200_row_hyb(q2.z, s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a10);
        a11 = cquant200_row_hyb(q2.w, s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a11);
        a12 = cquant200_row_hyb(q3.x, s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a12);
        a13 = cquant200_row_hyb(q3.y, s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a13);
        a14 = cquant200_row_hyb(q3.z, s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a14);
        a15 = cquant200_row_hyb(q3.w, s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a15);
"""
    else:
        decode_block = """
        const size_t base = ((size_t)mt * k_groups + kg) * (16u * 32u) + lane;
        uint32_t u15 = w_soa[base + 15u * 32u];
        uint32_t s = u15 & 0xFFFu;
        a0  = cquant200_row_hyb(w_soa[base +  0u * 32u], s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a0);
        a1  = cquant200_row_hyb(w_soa[base +  1u * 32u], s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a1);
        a2  = cquant200_row_hyb(w_soa[base +  2u * 32u], s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a2);
        a3  = cquant200_row_hyb(w_soa[base +  3u * 32u], s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a3);
        a4  = cquant200_row_hyb(w_soa[base +  4u * 32u], s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a4);
        a5  = cquant200_row_hyb(w_soa[base +  5u * 32u], s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a5);
        a6  = cquant200_row_hyb(w_soa[base +  6u * 32u], s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a6);
        a7  = cquant200_row_hyb(w_soa[base +  7u * 32u], s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a7);
        a8  = cquant200_row_hyb(w_soa[base +  8u * 32u], s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a8);
        a9  = cquant200_row_hyb(w_soa[base +  9u * 32u], s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a9);
        a10 = cquant200_row_hyb(w_soa[base + 10u * 32u], s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a10);
        a11 = cquant200_row_hyb(w_soa[base + 11u * 32u], s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a11);
        a12 = cquant200_row_hyb(w_soa[base + 12u * 32u], s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a12);
        a13 = cquant200_row_hyb(w_soa[base + 13u * 32u], s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a13);
        a14 = cquant200_row_hyb(w_soa[base + 14u * 32u], s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a14);
        a15 = cquant200_row_hyb(u15,                     s, tg_lut, p2, x0, x1, x2, x3, x4, x5, x6, x7, a15);
"""

    source = f"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint m_tiles = uint(w_soa_shape[0]);
    const uint k_groups = uint(w_soa_shape[1]);

    threadgroup uint4 tg_lut_u4[512];
    threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_lut_u4);
    const device uint4* lut_v4 = reinterpret_cast<const device uint4*>(lut);
    for (uint i = tid; i < 512u; i += {num_sg * 32}u) {{
        tg_lut_u4[i] = lut_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint mt = threadgroup_position_in_grid.x * {num_sg}u + sg_id;
    if (mt >= m_tiles) {{
        return;
    }}

    const device half2* p2 = reinterpret_cast<const device half2*>(lut_p2);
{_SCALAR_ACC_DECL}
    for (uint kg = 0u; kg < k_groups; ++kg) {{
        const uint kt = kg * 32u + lane;
        const device T_IN* xp = x_rot + (size_t)kt * 16u;
        float2 x0, x1, x2, x3, x4, x5, x6, x7;
        cquant_load_x16<T_IN>(xp, x0, x1, x2, x3, x4, x5, x6, x7);
{decode_block}
    }}
{_SCALAR_SIMD_RED}
    if (lane < 16u) {{
        const uint row = mt * 16u + lane;
        out[row] = T_OUT(my_sum * float(row_alpha[row]));
    }}
"""
    return mx.fast.metal_kernel(
        name=f"cquant_gemv_v5_hyb_200_u4{int(is_u4)}_sg{num_sg}_{math_mode}",
        input_names=["x_rot", "w_soa", "lut", "lut_p2", "row_alpha"],
        output_names=["out"],
        source=source,
        header=_Coastline_V5_HYB_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


def cquant_gemv_v5_hyb_200(
    x_rot: mx.array,
    w_u4_or_soa: mx.array,
    lut: mx.array,
    lut_p2: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    *,
    num_sg: int = 4,
    is_u4: bool = True,
    out_dtype: Optional[mx.Dtype] = None,
    math_mode: str = "fast",
) -> mx.array:
    """Variant V5 `HYB-Paired` 2.00 bpw GEMV champion for `lm_head` (`[248320, 5120]`).

    Uses 8 KB threadgroup SRAM for `tg_lut[4096]` + 64 KB L1 cache for `lut_p2[16384, 2]`,
    `MT-per-SG` scheduling (`num_sg=4`, zero end barrier), coalesced `uint4` (or 4D SoA)
    loads, and 0-divergence 2-way interleaved `float2` FMA.
    """
    assert m % 16 == 0 and n % 512 == 0, f"V5 HYB-Paired 2.00 bpw requires m%16==0 and n%512==0, got ({m}, {n})"
    assert num_sg >= 1, f"Expected num_sg >= 1, got {num_sg}"

    orig_shape = x_rot.shape
    x_2d = x_rot.reshape(-1, n)
    assert x_2d.shape[0] == 1, f"cquant_gemv_v5_hyb_200 expects B==1, got B={x_2d.shape[0]}"
    assert w_u4_or_soa.dtype == mx.uint32, f"Expected uint32 repacked weights, got {w_u4_or_soa.dtype}"

    m_tiles = m // 16
    k_groups = n // 512
    exp_shape = (m_tiles, k_groups, 4, 32, 4) if is_u4 else (m_tiles, k_groups, 16, 32)
    assert w_u4_or_soa.shape == exp_shape, f"Expected weight shape {exp_shape}, got {w_u4_or_soa.shape}"

    lut_f16 = _prepare_lut(lut).reshape(-1)
    p2_f16 = _prepare_lut(lut_p2)
    assert lut_f16.shape == (4096,), f"Expected 4096-entry lut, got {lut.shape}"
    assert p2_f16.shape == (16384, 2), f"Expected lut_p2 shape (16384, 2), got {p2_f16.shape}"

    out_dt = x_rot.dtype if out_dtype is None else out_dtype
    tg_x = 32 * num_sg
    num_tg_x = (m_tiles + num_sg - 1) // num_sg

    kernel = _build_v5_hyb_200_kernel(num_sg=num_sg, is_u4=bool(is_u4), math_mode=math_mode)
    out = kernel(
        inputs=[x_2d, w_u4_or_soa, lut_f16, p2_f16, row_alpha],
        template=[("T_IN", x_2d.dtype), ("T_OUT", out_dt)],
        grid=(num_tg_x * tg_x, 1, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(1, m)],
        output_dtypes=[out_dt],
    )[0]
    return out.reshape(*orig_shape[:-1], m)


# ==============================================================================
# 5. Small-Batch Fused GEMM (`cquant_gemm_small_b`) for 2 <= B <= 8
# ==============================================================================

@functools.lru_cache(maxsize=None)
def _build_small_b_gemm_kernel(
    bpw_int: int,
    b_tile: int,
    num_sg: int,
    use_tg_lut: bool,
    is_vec: bool,
    math_mode: str,
):
    lut_suffix = "tg" if use_tg_lut else "dev"
    lut_arg = "tg_lut" if use_tg_lut else "lut"
    tg_lut_decl = (
        f"""
    threadgroup uint4 tg_lut_u4[512];
    threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_lut_u4);
    const device uint4* lut_v4 = reinterpret_cast<const device uint4*>(lut);
    for (uint i = tid; i < 512u; i += {num_sg * 32}u) {{
        tg_lut_u4[i] = lut_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
        if use_tg_lut
        else ""
    )

    if bpw_int == 175 and not is_vec:
        decode_block = f"""
        const size_t base = ((size_t)mt * k_groups + kg) * (14u * 32u) + lane;
        uint32_t u13 = w_soa[base + 13u * 32u];
        uint32_t s = u13 & 0xFFFu;
        uint32_t u0  = w_soa[base +  0u * 32u];
        uint32_t u1  = w_soa[base +  1u * 32u];
        uint32_t u2  = w_soa[base +  2u * 32u];
        uint32_t u3  = w_soa[base +  3u * 32u];
        uint32_t u4  = w_soa[base +  4u * 32u];
        uint32_t u5  = w_soa[base +  5u * 32u];
        uint32_t u6  = w_soa[base +  6u * 32u];
        cquant175_8rows_batch_{lut_suffix}<T_IN, {b_tile}>(
            u0, u1, u2, u3, u4, u5, u6, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc);
        uint32_t u7  = w_soa[base +  7u * 32u];
        uint32_t u8  = w_soa[base +  8u * 32u];
        uint32_t u9  = w_soa[base +  9u * 32u];
        uint32_t u10 = w_soa[base + 10u * 32u];
        uint32_t u11 = w_soa[base + 11u * 32u];
        uint32_t u12 = w_soa[base + 12u * 32u];
        cquant175_8rows_batch_{lut_suffix}<T_IN, {b_tile}>(
            u7, u8, u9, u10, u11, u12, u13, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc + 8);
"""
    elif bpw_int == 175 and is_vec:
        decode_block = f"""
        const device uint2* w2 = reinterpret_cast<const device uint2*>(w_soa);
        const size_t base2 = ((size_t)mt * k_groups + kg) * (7u * 32u) + lane;
        uint2 p6 = w2[base2 + 6u * 32u];
        uint32_t s = p6.y & 0xFFFu;
        uint2 p0 = w2[base2 + 0u * 32u];
        uint2 p1 = w2[base2 + 1u * 32u];
        uint2 p2 = w2[base2 + 2u * 32u];
        uint2 p3 = w2[base2 + 3u * 32u];
        cquant175_8rows_batch_{lut_suffix}<T_IN, {b_tile}>(
            p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc);
        uint2 p4 = w2[base2 + 4u * 32u];
        uint2 p5 = w2[base2 + 5u * 32u];
        cquant175_8rows_batch_{lut_suffix}<T_IN, {b_tile}>(
            p3.y, p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc + 8);
"""
    elif bpw_int == 200 and not is_vec:
        decode_block = f"""
        const size_t base = ((size_t)mt * k_groups + kg) * (16u * 32u) + lane;
        uint32_t u15 = w_soa[base + 15u * 32u];
        uint32_t s = u15 & 0xFFFu;
        MLX_MTL_PRAGMA_UNROLL
        for (uint r = 0u; r < 15u; ++r) {{
            cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(
                w_soa[base + r * 32u], s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc, r);
        }}
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(
            u15, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc, 15u);
"""
    else:
        decode_block = f"""
        const device uint4* w4 = reinterpret_cast<const device uint4*>(w_soa);
        const size_t base4 = ((size_t)mt * k_groups + kg) * (4u * 32u) + lane;
        uint4 q3 = w4[base4 + 3u * 32u];
        uint32_t s = q3.w & 0xFFFu;
        uint4 q0 = w4[base4 + 0u * 32u];
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(q0.x, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc,  0u);
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(q0.y, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc,  1u);
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(q0.z, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc,  2u);
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(q0.w, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc,  3u);
        uint4 q1 = w4[base4 + 1u * 32u];
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(q1.x, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc,  4u);
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(q1.y, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc,  5u);
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(q1.z, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc,  6u);
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(q1.w, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc,  7u);
        uint4 q2 = w4[base4 + 2u * 32u];
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(q2.x, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc,  8u);
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(q2.y, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc,  9u);
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(q2.z, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc, 10u);
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(q2.w, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc, 11u);
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(q3.x, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc, 12u);
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(q3.y, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc, 13u);
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(q3.z, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc, 14u);
        cquant200_row_batch_{lut_suffix}<T_IN, {b_tile}>(q3.w, s, {lut_arg}, x_rot, B_dim, N_dim, b0, col_base, acc, 15u);
"""

    if num_sg == 1:
        epilogue = f"""
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < {b_tile}u; ++b) {{
        const uint bi = b0 + b;
        if (bi < B_dim) {{
            float my_sum = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < 16u; ++r) {{
                float sv = simd_sum(acc[b * 16u + r]);
                if (lane == r) my_sum = sv;
            }}
            if (lane < 16u) {{
                const uint row = mt * 16u + lane;
                out[(size_t)bi * M_dim + row] = T_OUT(my_sum * float(row_alpha[row]));
            }}
        }}
    }}
"""
    else:
        epilogue = f"""
    threadgroup float red[{num_sg}][{b_tile * 16}];
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < {b_tile}u; ++b) {{
        const uint bi = b0 + b;
        if (bi < B_dim) {{
            float my_sum = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < 16u; ++r) {{
                float sv = simd_sum(acc[b * 16u + r]);
                if (lane == r) my_sum = sv;
            }}
            if (lane < 16u) {{
                red[sg_id][b * 16u + lane] = my_sum;
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < {b_tile * 16}u; idx += {num_sg * 32}u) {{
        const uint b = idx >> 4;
        const uint r_local = idx & 15u;
        const uint bi = b0 + b;
        if (bi < B_dim) {{
            float total = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint si = 0u; si < {num_sg}u; ++si) {{
                total += red[si][idx];
            }}
            const uint row = mt * 16u + r_local;
            out[(size_t)bi * M_dim + row] = T_OUT(total * float(row_alpha[row]));
        }}
    }}
"""

    source = f"""
    const uint mt = threadgroup_position_in_grid.x;
    const uint b0 = threadgroup_position_in_grid.y * {b_tile}u;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint B_dim = uint(x_rot_shape[0]);
    const uint N_dim = uint(x_rot_shape[1]);
    const uint m_tiles = uint(w_soa_shape[0]);
    const uint k_groups = uint(w_soa_shape[1]);
    const uint M_dim = m_tiles * 16u;
{tg_lut_decl}
    float acc[{b_tile * 16}];
    MLX_MTL_PRAGMA_UNROLL
    for (uint i = 0u; i < {b_tile * 16}u; ++i) {{
        acc[i] = 0.0f;
    }}

    for (uint kg = sg_id; kg < k_groups; kg += {num_sg}u) {{
        const uint kt = kg * 32u + lane;
        const uint col_base = kt * 16u;
{decode_block}
    }}
{epilogue}
"""
    return mx.fast.metal_kernel(
        name=f"cquant_gemm_smallb_b{bpw_int}_bt{b_tile}_sg{num_sg}_vec{int(is_vec)}_tg{int(use_tg_lut)}_{math_mode}",
        input_names=["x_rot", "w_soa", "lut", "row_alpha"],
        output_names=["out"],
        source=source,
        header=_Coastline_SMALLB_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


@functools.lru_cache(maxsize=None)
def _build_small_b_v5_hyb_175_kernel(
    b_tile: int,
    num_sg: int,
    mode: str,
    math_mode: str,
):
    if mode not in ("mt_per_sg", "k_split"):
        raise ValueError(f"Unsupported small-B V5 mode={mode!r}; expected 'mt_per_sg' or 'k_split'")

    decode_block = f"""
        const uint kt = kg * 32u + lane;
        const uint col_base = kt * 16u;
        const size_t base = ((size_t)mt * k_groups + kg) * (14u * 32u) + lane;
        uint32_t u13 = w_soa[base + 13u * 32u];
        uint32_t s = u13 & 0xFFFu;
        uint32_t u0  = w_soa[base +  0u * 32u];
        uint32_t u1  = w_soa[base +  1u * 32u];
        uint32_t u2  = w_soa[base +  2u * 32u];
        uint32_t u3  = w_soa[base +  3u * 32u];
        uint32_t u4  = w_soa[base +  4u * 32u];
        uint32_t u5  = w_soa[base +  5u * 32u];
        uint32_t u6  = w_soa[base +  6u * 32u];
        cquant175_8rows_batch_hyb<T_IN, {b_tile}>(
            u0, u1, u2, u3, u4, u5, u6, s, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base, acc, 0u);
        uint32_t u7  = w_soa[base +  7u * 32u];
        uint32_t u8  = w_soa[base +  8u * 32u];
        uint32_t u9  = w_soa[base +  9u * 32u];
        uint32_t u10 = w_soa[base + 10u * 32u];
        uint32_t u11 = w_soa[base + 11u * 32u];
        uint32_t u12 = w_soa[base + 12u * 32u];
        cquant175_8rows_batch_hyb<T_IN, {b_tile}>(
            u7, u8, u9, u10, u11, u12, u13, s, tg_p1, p2, x_rot, B_dim, N_dim, b0, col_base, acc, 8u);
"""

    if mode == "mt_per_sg":
        source = f"""
    const uint b0 = threadgroup_position_in_grid.y * {b_tile}u;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint B_dim = uint(x_rot_shape[0]);
    const uint N_dim = uint(x_rot_shape[1]);
    const uint m_tiles = uint(w_soa_shape[0]);
    const uint k_groups = uint(w_soa_shape[1]);
    const uint M_dim = m_tiles * 16u;

    threadgroup uint4 tg_p1_u4[2048];
    threadgroup half2* tg_p1 = reinterpret_cast<threadgroup half2*>(tg_p1_u4);
    const device uint4* p1_v4 = reinterpret_cast<const device uint4*>(lut_p1);
    for (uint i = tid; i < 2048u; i += {num_sg * 32}u) {{
        tg_p1_u4[i] = p1_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint mt = threadgroup_position_in_grid.x * {num_sg}u + sg_id;
    if (mt >= m_tiles) {{
        return;
    }}

    const device half2* p2 = reinterpret_cast<const device half2*>(lut_p2);

    float acc[{b_tile * 16}];
    MLX_MTL_PRAGMA_UNROLL
    for (uint i = 0u; i < {b_tile * 16}u; ++i) {{
        acc[i] = 0.0f;
    }}

    for (uint kg = 0u; kg < k_groups; ++kg) {{
{decode_block}
    }}

    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < {b_tile}u; ++b) {{
        const uint bi = b0 + b;
        if (bi < B_dim) {{
            float my_sum = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < 16u; ++r) {{
                float sv = simd_sum(acc[b * 16u + r]);
                if (lane == r) my_sum = sv;
            }}
            if (lane < 16u) {{
                const uint row = mt * 16u + lane;
                out[(size_t)bi * M_dim + row] = T_OUT(my_sum * float(row_alpha[row]));
            }}
        }}
    }}
"""
    else:
        if num_sg == 1:
            epilogue = f"""
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < {b_tile}u; ++b) {{
        const uint bi = b0 + b;
        if (bi < B_dim) {{
            float my_sum = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < 16u; ++r) {{
                float sv = simd_sum(acc[b * 16u + r]);
                if (lane == r) my_sum = sv;
            }}
            if (lane < 16u) {{
                const uint row = mt * 16u + lane;
                out[(size_t)bi * M_dim + row] = T_OUT(my_sum * float(row_alpha[row]));
            }}
        }}
    }}
"""
        else:
            epilogue = f"""
    // Ensure all SIMD-groups finish reading tg_p1 before aliasing it as scratchpad (<= 32 KB TG SRAM)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red = reinterpret_cast<threadgroup float*>(tg_p1_u4);
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < {b_tile}u; ++b) {{
        const uint bi = b0 + b;
        if (bi < B_dim) {{
            float my_sum = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < 16u; ++r) {{
                float sv = simd_sum(acc[b * 16u + r]);
                if (lane == r) my_sum = sv;
            }}
            if (lane < 16u) {{
                red[(sg_id * {b_tile}u + b) * 16u + lane] = my_sum;
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < {b_tile * 16}u; idx += {num_sg * 32}u) {{
        const uint b = idx >> 4;
        const uint r_local = idx & 15u;
        const uint bi = b0 + b;
        if (bi < B_dim) {{
            float total = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint si = 0u; si < {num_sg}u; ++si) {{
                total += red[(si * {b_tile}u + b) * 16u + r_local];
            }}
            const uint row = mt * 16u + r_local;
            out[(size_t)bi * M_dim + row] = T_OUT(total * float(row_alpha[row]));
        }}
    }}
"""
        source = f"""
    const uint mt = threadgroup_position_in_grid.x;
    const uint b0 = threadgroup_position_in_grid.y * {b_tile}u;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint B_dim = uint(x_rot_shape[0]);
    const uint N_dim = uint(x_rot_shape[1]);
    const uint m_tiles = uint(w_soa_shape[0]);
    const uint k_groups = uint(w_soa_shape[1]);
    const uint M_dim = m_tiles * 16u;

    threadgroup uint4 tg_p1_u4[2048];
    threadgroup half2* tg_p1 = reinterpret_cast<threadgroup half2*>(tg_p1_u4);
    const device uint4* p1_v4 = reinterpret_cast<const device uint4*>(lut_p1);
    for (uint i = tid; i < 2048u; i += {num_sg * 32}u) {{
        tg_p1_u4[i] = p1_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device half2* p2 = reinterpret_cast<const device half2*>(lut_p2);

    float acc[{b_tile * 16}];
    MLX_MTL_PRAGMA_UNROLL
    for (uint i = 0u; i < {b_tile * 16}u; ++i) {{
        acc[i] = 0.0f;
    }}

    for (uint kg = sg_id; kg < k_groups; kg += {num_sg}u) {{
{decode_block}
    }}
{epilogue}
"""
    return mx.fast.metal_kernel(
        name=f"cquant_gemm_smallb_v5_hyb_175_{mode}_bt{b_tile}_sg{num_sg}_{math_mode}",
        input_names=["x_rot", "w_soa", "lut_p1", "lut_p2", "row_alpha"],
        output_names=["out"],
        source=source,
        header=_Coastline_V5_HYB_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


_Coastline_QTILE_SMALLB_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

template <typename T_IN>
inline float4 qtile_load_x4(const device T_IN* xp) {
    return float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
}

template <>
inline float4 qtile_load_x4<bfloat16_t>(const device bfloat16_t* xp) {
    return float4(reinterpret_cast<const device bfloat4*>(xp)[0]);
}

template <>
inline float4 qtile_load_x4<half>(const device half* xp) {
    return float4(reinterpret_cast<const device half4*>(xp)[0]);
}

template <>
inline float4 qtile_load_x4<float>(const device float* xp) {
    return reinterpret_cast<const device float4*>(xp)[0];
}
"""


def _emit_qtile_175_row_stream(r: int, wvar: str, B: int) -> str:
    lines = [f"            {{ uint32_t w28 = {wvar};"]
    for g in range(4):
        sh = (3 - g) * 7
        lines.append(f"                uint32_t w19_{g} = (s << 7) | ((w28 >> {sh}u) & 0x7Fu);")
        lines.append(f"                float2 fa_{g} = float2(p2[(w19_{g} >> 3) & 0x3FFFu]);")
        lines.append(f"                float2 fb_{g} = float2(p1[w19_{g} & 0x1FFFu]);")
        lines.append(f"                s = w19_{g} & 0xFFFu;")
        for b in range(B):
            lines.append(
                f"                {{ float4 xv = qtile_load_x4(x_rot + (size_t){b}u * N_dim + col_base + {g*4}u);"
                f" a{r}_{b} = fma(fa_{g}.x, xv.x, fma(fa_{g}.y, xv.y, fma(fb_{g}.x, xv.z, fma(fb_{g}.y, xv.w, a{r}_{b})))); }}"
            )
    lines.append("            }")
    return "\n".join(lines)


@functools.lru_cache(maxsize=None)
def _build_small_b_qtile_v5_175_kernel(
    B: int,
    use_tg_p1: bool,
    num_mt_per_tg: int,
    mt_rep: int,
    math_mode: str,
):
    """Zero-spill Quarter-Tile (4 rows/SG) V5 HYB-Paired Small-B GEMM (single pass for B=2..9)."""
    num_sg = 4 * num_mt_per_tg
    p1_decl = (
        f"""
    threadgroup uint4 tg_p1_u4[2048];
    threadgroup half2* p1 = reinterpret_cast<threadgroup half2*>(tg_p1_u4);
    const device uint4* p1_v4 = reinterpret_cast<const device uint4*>(lut_p1);
    for (uint i = tid; i < 2048u; i += {num_sg * 32}u) {{
        tg_p1_u4[i] = p1_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
        if use_tg_p1
        else "    const device half2* p1 = reinterpret_cast<const device half2*>(lut_p1);\n"
    )

    acc_decls = "\n".join(f"        float a{r}_{b} = 0.0f;" for r in range(4) for b in range(B))
    epilogue_lines = []
    for b in range(B):
        epilogue_lines.append("        { float my_s = 0.0f;")
        for r in range(4):
            epilogue_lines.append(f"          float sv{r} = simd_sum(a{r}_{b}); if (lane == {r}u) my_s = sv{r};")
        epilogue_lines.append(
            f"          if (lane < 4u) {{ uint row = row_base + lane; out[(size_t){b}u * M_dim + row] = T_OUT(my_s * float(row_alpha[row])); }} }}"
        )
    epilogue = "\n".join(epilogue_lines)

    source = f"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint m_tiles = uint(w_soa_shape[0]);
    const uint k_groups = uint(w_soa_shape[1]);
    const uint M_dim = m_tiles * 16u;
    const uint N_dim = k_groups * 512u;
{p1_decl}
    const uint mt_local = sg_id >> 2;
    const uint q = sg_id & 3u;
    const uint mt_tg_base = threadgroup_position_in_grid.x * {num_mt_per_tg * mt_rep}u;
    const device half2* p2 = reinterpret_cast<const device half2*>(lut_p2);

    for (uint rep = 0u; rep < {mt_rep}u; ++rep) {{
        const uint mt = mt_tg_base + rep * {num_mt_per_tg}u + mt_local;
        if (mt >= m_tiles) continue;
        const uint row_base = mt * 16u + q * 4u;
{acc_decls}
        for (uint kg = 0u; kg < k_groups; ++kg) {{
            const uint col_base = (kg * 32u + lane) * 16u;
            const size_t base = ((size_t)mt * k_groups + kg) * (14u * 32u) + lane;
            uint32_t s, rw0, rw1, rw2, rw3;
            if (q == 0u) {{
                s = w_soa[base + 13u * 32u] & 0xFFFu;
                uint32_t w0 = w_soa[base + 0u * 32u];
                uint32_t w1 = w_soa[base + 1u * 32u];
                uint32_t w2 = w_soa[base + 2u * 32u];
                uint32_t w3 = w_soa[base + 3u * 32u];
                rw0 = w0 >> 4;
                rw1 = ((w0 & 0xFu) << 24) | (w1 >> 8);
                rw2 = ((w1 & 0xFFu) << 20) | (w2 >> 12);
                rw3 = ((w2 & 0xFFFu) << 16) | (w3 >> 16);
            }} else if (q == 1u) {{
                uint32_t w3 = w_soa[base + 3u * 32u];
                s = (w3 >> 16) & 0xFFFu;
                uint32_t w4 = w_soa[base + 4u * 32u];
                uint32_t w5 = w_soa[base + 5u * 32u];
                uint32_t w6 = w_soa[base + 6u * 32u];
                rw0 = ((w3 & 0xFFFFu) << 12) | (w4 >> 20);
                rw1 = ((w4 & 0xFFFFFu) << 8) | (w5 >> 24);
                rw2 = ((w5 & 0xFFFFFFu) << 4) | (w6 >> 28);
                rw3 = w6 & 0xFFFFFFFu;
            }} else if (q == 2u) {{
                s = w_soa[base + 6u * 32u] & 0xFFFu;
                uint32_t w7  = w_soa[base + 7u * 32u];
                uint32_t w8  = w_soa[base + 8u * 32u];
                uint32_t w9  = w_soa[base + 9u * 32u];
                uint32_t w10 = w_soa[base + 10u * 32u];
                rw0 = w7 >> 4;
                rw1 = ((w7 & 0xFu) << 24) | (w8 >> 8);
                rw2 = ((w8 & 0xFFu) << 20) | (w9 >> 12);
                rw3 = ((w9 & 0xFFFu) << 16) | (w10 >> 16);
            }} else {{
                uint32_t w10 = w_soa[base + 10u * 32u];
                s = (w10 >> 16) & 0xFFFu;
                uint32_t w11 = w_soa[base + 11u * 32u];
                uint32_t w12 = w_soa[base + 12u * 32u];
                uint32_t w13 = w_soa[base + 13u * 32u];
                rw0 = ((w10 & 0xFFFFu) << 12) | (w11 >> 20);
                rw1 = ((w11 & 0xFFFFFu) << 8) | (w12 >> 24);
                rw2 = ((w12 & 0xFFFFFFu) << 4) | (w13 >> 28);
                rw3 = w13 & 0xFFFFFFFu;
            }}
{_emit_qtile_175_row_stream(0, "rw0", B)}
{_emit_qtile_175_row_stream(1, "rw1", B)}
{_emit_qtile_175_row_stream(2, "rw2", B)}
{_emit_qtile_175_row_stream(3, "rw3", B)}
        }}
{epilogue}
    }}
"""
    return mx.fast.metal_kernel(
        name=f"cquant_smallb_qtile_v5_175_b{B}_tg{int(use_tg_p1)}_mt{num_mt_per_tg}_rep{mt_rep}_{math_mode}",
        input_names=["x_rot", "w_soa", "lut_p1", "lut_p2", "row_alpha"],
        output_names=["out"],
        source=source,
        header=_Coastline_QTILE_SMALLB_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


@functools.lru_cache(maxsize=None)
def _build_dual_small_b_qtile_v5_175_kernel(
    B: int,
    use_tg_p1: bool,
    num_mt_per_tg: int,
    mt_rep: int,
    math_mode: str,
):
    """Fused dual-matrix Quarter-Tile V5 Small-B GEMM (grid_y=2: matrix 0 on y=0, matrix 1 on y=1)."""
    num_sg = 4 * num_mt_per_tg
    p1_decl = (
        f"""
    threadgroup uint4 tg_p1_u4[2048];
    threadgroup half2* p1 = reinterpret_cast<threadgroup half2*>(tg_p1_u4);
    const device uint4* p1_v4 = reinterpret_cast<const device uint4*>(is_second ? lut_p1_b : lut_p1_a);
    for (uint i = tid; i < 2048u; i += {num_sg * 32}u) {{
        tg_p1_u4[i] = p1_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
        if use_tg_p1
        else "    const device half2* p1 = reinterpret_cast<const device half2*>(is_second ? lut_p1_b : lut_p1_a);\n"
    )

    acc_decls = "\n".join(f"        float a{r}_{b} = 0.0f;" for r in range(4) for b in range(B))
    epilogue_lines = []
    for b in range(B):
        epilogue_lines.append("        { float my_s = 0.0f;")
        for r in range(4):
            epilogue_lines.append(f"          float sv{r} = simd_sum(a{r}_{b}); if (lane == {r}u) my_s = sv{r};")
        epilogue_lines.append(
            f"          if (lane < 4u) {{ uint row = row_base + lane; dst[(size_t){b}u * M_dim + row] = T_OUT(my_s * float(alpha[row])); }} }}"
        )
    epilogue = "\n".join(epilogue_lines)

    source = f"""
    const bool is_second = (threadgroup_position_in_grid.y != 0u);
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint m_tiles = uint(w_a_shape[0]);
    const uint k_groups = uint(w_a_shape[1]);
    const uint M_dim = m_tiles * 16u;
    const uint N_dim = k_groups * 512u;
{p1_decl}
    const device uint32_t* w_soa = is_second ? w_b : w_a;
    const device half2* p2 = reinterpret_cast<const device half2*>(is_second ? lut_p2_b : lut_p2_a);
    const device half* alpha = is_second ? alpha_b : alpha_a;
    device T_OUT* dst = is_second ? out_b : out_a;

    const uint mt_local = sg_id >> 2;
    const uint q = sg_id & 3u;
    const uint mt_tg_base = threadgroup_position_in_grid.x * {num_mt_per_tg * mt_rep}u;

    for (uint rep = 0u; rep < {mt_rep}u; ++rep) {{
        const uint mt = mt_tg_base + rep * {num_mt_per_tg}u + mt_local;
        if (mt >= m_tiles) continue;
        const uint row_base = mt * 16u + q * 4u;
{acc_decls}
        for (uint kg = 0u; kg < k_groups; ++kg) {{
            const uint col_base = (kg * 32u + lane) * 16u;
            const size_t base = ((size_t)mt * k_groups + kg) * (14u * 32u) + lane;
            uint32_t s, rw0, rw1, rw2, rw3;
            if (q == 0u) {{
                s = w_soa[base + 13u * 32u] & 0xFFFu;
                uint32_t w0 = w_soa[base + 0u * 32u];
                uint32_t w1 = w_soa[base + 1u * 32u];
                uint32_t w2 = w_soa[base + 2u * 32u];
                uint32_t w3 = w_soa[base + 3u * 32u];
                rw0 = w0 >> 4;
                rw1 = ((w0 & 0xFu) << 24) | (w1 >> 8);
                rw2 = ((w1 & 0xFFu) << 20) | (w2 >> 12);
                rw3 = ((w2 & 0xFFFu) << 16) | (w3 >> 16);
            }} else if (q == 1u) {{
                uint32_t w3 = w_soa[base + 3u * 32u];
                s = (w3 >> 16) & 0xFFFu;
                uint32_t w4 = w_soa[base + 4u * 32u];
                uint32_t w5 = w_soa[base + 5u * 32u];
                uint32_t w6 = w_soa[base + 6u * 32u];
                rw0 = ((w3 & 0xFFFFu) << 12) | (w4 >> 20);
                rw1 = ((w4 & 0xFFFFFu) << 8) | (w5 >> 24);
                rw2 = ((w5 & 0xFFFFFFu) << 4) | (w6 >> 28);
                rw3 = w6 & 0xFFFFFFFu;
            }} else if (q == 2u) {{
                s = w_soa[base + 6u * 32u] & 0xFFFu;
                uint32_t w7  = w_soa[base + 7u * 32u];
                uint32_t w8  = w_soa[base + 8u * 32u];
                uint32_t w9  = w_soa[base + 9u * 32u];
                uint32_t w10 = w_soa[base + 10u * 32u];
                rw0 = w7 >> 4;
                rw1 = ((w7 & 0xFu) << 24) | (w8 >> 8);
                rw2 = ((w8 & 0xFFu) << 20) | (w9 >> 12);
                rw3 = ((w9 & 0xFFFu) << 16) | (w10 >> 16);
            }} else {{
                uint32_t w10 = w_soa[base + 10u * 32u];
                s = (w10 >> 16) & 0xFFFu;
                uint32_t w11 = w_soa[base + 11u * 32u];
                uint32_t w12 = w_soa[base + 12u * 32u];
                uint32_t w13 = w_soa[base + 13u * 32u];
                rw0 = ((w10 & 0xFFFFu) << 12) | (w11 >> 20);
                rw1 = ((w11 & 0xFFFFFu) << 8) | (w12 >> 24);
                rw2 = ((w12 & 0xFFFFFFu) << 4) | (w13 >> 28);
                rw3 = w13 & 0xFFFFFFFu;
            }}
{_emit_qtile_175_row_stream(0, "rw0", B)}
{_emit_qtile_175_row_stream(1, "rw1", B)}
{_emit_qtile_175_row_stream(2, "rw2", B)}
{_emit_qtile_175_row_stream(3, "rw3", B)}
        }}
{epilogue}
    }}
"""
    return mx.fast.metal_kernel(
        name=f"cquant_dual_smallb_qtile_v5_175_b{B}_tg{int(use_tg_p1)}_mt{num_mt_per_tg}_rep{mt_rep}_{math_mode}",
        input_names=["x_rot", "w_a", "lut_p1_a", "lut_p2_a", "alpha_a", "w_b", "lut_p1_b", "lut_p2_b", "alpha_b"],
        output_names=["out_a", "out_b"],
        source=source,
        header=_Coastline_QTILE_SMALLB_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


@functools.lru_cache(maxsize=None)
def _build_small_b_qtile_200_u4_kernel(
    B: int,
    use_tg_lut: bool,
    num_mt_per_tg: int,
    mt_rep: int,
    math_mode: str,
):
    """Zero-spill Quarter-Tile 2.00 bpw u4 Small-B GEMM (single pass for lm_head B=2..9)."""
    num_sg = 4 * num_mt_per_tg
    lut_decl = (
        f"""
    threadgroup uint4 tg_lut_u4[512];
    threadgroup half* tlut = reinterpret_cast<threadgroup half*>(tg_lut_u4);
    const device uint4* lut_v4 = reinterpret_cast<const device uint4*>(lut);
    for (uint i = tid; i < 512u; i += {num_sg * 32}u) {{
        tg_lut_u4[i] = lut_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
        if use_tg_lut
        else "    const device half* tlut = lut;\n"
    )
    acc_decls = "\n".join(f"        float a{r}_{b} = 0.0f;" for r in range(4) for b in range(B))

    def emit_row200(r: int, wvar: str) -> str:
        lines = [f"            {{ uint32_t word = {wvar};"]
        for g in range(4):
            sh0, sh1, sh2, sh3 = 30 - 8 * g, 28 - 8 * g, 26 - 8 * g, 24 - 8 * g
            lines.append(f"                s = ((s << 2) | ((word >> {sh0}u) & 3u)) & 0xFFFu; float v0_{g} = float(tlut[s]);")
            lines.append(f"                s = ((s << 2) | ((word >> {sh1}u) & 3u)) & 0xFFFu; float v1_{g} = float(tlut[s]);")
            lines.append(f"                s = ((s << 2) | ((word >> {sh2}u) & 3u)) & 0xFFFu; float v2_{g} = float(tlut[s]);")
            lines.append(f"                s = ((s << 2) | ((word >> {sh3}u) & 3u)) & 0xFFFu; float v3_{g} = float(tlut[s]);")
            for b in range(B):
                lines.append(
                    f"                {{ float4 xv = qtile_load_x4(x_rot + (size_t){b}u * N_dim + col_base + {g*4}u);"
                    f" a{r}_{b} = fma(v0_{g}, xv.x, fma(v1_{g}, xv.y, fma(v2_{g}, xv.z, fma(v3_{g}, xv.w, a{r}_{b})))); }}"
                )
        lines.append("            }")
        return "\n".join(lines)

    epilogue_lines = []
    for b in range(B):
        epilogue_lines.append("        { float my_s = 0.0f;")
        for r in range(4):
            epilogue_lines.append(f"          float sv{r} = simd_sum(a{r}_{b}); if (lane == {r}u) my_s = sv{r};")
        epilogue_lines.append(
            f"          if (lane < 4u) {{ uint row = row_base + lane; out[(size_t){b}u * M_dim + row] = T_OUT(my_s * float(row_alpha[row])); }} }}"
        )
    epilogue = "\n".join(epilogue_lines)

    source = f"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint m_tiles = uint(w_u4_shape[0]);
    const uint k_groups = uint(w_u4_shape[1]);
    const uint M_dim = m_tiles * 16u;
    const uint N_dim = k_groups * 512u;
{lut_decl}
    const uint mt_local = sg_id >> 2;
    const uint q = sg_id & 3u;
    const uint mt_tg_base = threadgroup_position_in_grid.x * {num_mt_per_tg * mt_rep}u;
    const device uint4* w4 = reinterpret_cast<const device uint4*>(w_u4);
    const uint prev_q = (q + 3u) & 3u;

    for (uint rep = 0u; rep < {mt_rep}u; ++rep) {{
        const uint mt = mt_tg_base + rep * {num_mt_per_tg}u + mt_local;
        if (mt >= m_tiles) continue;
        const uint row_base = mt * 16u + q * 4u;
{acc_decls}
        for (uint kg = 0u; kg < k_groups; ++kg) {{
            const uint col_base = (kg * 32u + lane) * 16u;
            const size_t base4 = ((size_t)mt * k_groups + kg) * (4u * 32u) + lane;
            uint32_t s = w4[base4 + prev_q * 32u].w & 0xFFFu;
            uint4 qw = w4[base4 + q * 32u];
{emit_row200(0, "qw.x")}
{emit_row200(1, "qw.y")}
{emit_row200(2, "qw.z")}
{emit_row200(3, "qw.w")}
        }}
{epilogue}
    }}
"""
    return mx.fast.metal_kernel(
        name=f"cquant_smallb_qtile_200_u4_b{B}_tg{int(use_tg_lut)}_mt{num_mt_per_tg}_rep{mt_rep}_{math_mode}",
        input_names=["x_rot", "w_u4", "lut", "row_alpha"],
        output_names=["out"],
        source=source,
        header=_Coastline_QTILE_SMALLB_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


@functools.lru_cache(maxsize=None)
def _build_shortlist_lm_head_u4_kernel(
    num_sg: int,
    mt_per_tg: int,
    split_k: int,
    use_tg_lut: bool,
    math_mode: str,
):
    """Zero-RAM shortlist-indexed V4_u4 2.00 bpw lm_head GEMV reading directly from `w_u4` via `tile_ids`."""
    lut_suffix = "tg" if use_tg_lut else "dev"
    lut_arg = "tg_lut" if use_tg_lut else "lut"
    tg_lut_decl = (
        f"""
    threadgroup uint4 tg_lut_u4[512];
    threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_lut_u4);
    const device uint4* lut_v4 = reinterpret_cast<const device uint4*>(lut);
    for (uint i = tid; i < 512u; i += {num_sg * 32}u) {{
        tg_lut_u4[i] = lut_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
        if use_tg_lut
        else ""
    )

    if split_k > 1:
        kg_code = f"""
    const uint sk = threadgroup_position_in_grid.y;
    const uint base_k = k_groups / {split_k}u;
    const uint rem_k  = k_groups % {split_k}u;
    const uint kg_start = sk * base_k + min(sk, rem_k);
    const uint kg_end   = kg_start + base_k + (sk < rem_k ? 1u : 0u);
"""
        input_names = ["x_rot", "w_u4", "lut", "tile_ids"]
        out_write_sg1 = "out[(size_t)sk * (n_active * 16u) + (size_t)slot * 16u + lane] = my_sum;"
        out_write_multi = "out[(size_t)sk * (n_active * 16u) + (size_t)slot * 16u + r_local] = total;"
    else:
        kg_code = """
    const uint kg_start = 0u;
    const uint kg_end   = k_groups;
"""
        input_names = ["x_rot", "w_u4", "lut", "row_alpha", "tile_ids"]
        out_write_sg1 = "out[(size_t)slot * 16u + lane] = T_OUT(my_sum * float(row_alpha[(size_t)real_mt * 16u + lane]));"
        out_write_multi = "out[(size_t)slot * 16u + r_local] = T_OUT(total * float(row_alpha[(size_t)real_mt * 16u + r_local]));"

    decode_body = f"""
            const device uint4* w4 = reinterpret_cast<const device uint4*>(w_u4);
            const size_t base4 = ((size_t)real_mt * k_groups + kg) * (4u * 32u) + lane;
            uint4 q3 = w4[base4 + 3u * 32u];
            uint32_t s = q3.w & 0xFFFu;
            uint4 q0 = w4[base4 + 0u * 32u];
            acc[tm][ 0] = cquant200_row_{lut_suffix}(q0.x, s, {lut_arg}, x, acc[tm][ 0]);
            acc[tm][ 1] = cquant200_row_{lut_suffix}(q0.y, s, {lut_arg}, x, acc[tm][ 1]);
            acc[tm][ 2] = cquant200_row_{lut_suffix}(q0.z, s, {lut_arg}, x, acc[tm][ 2]);
            acc[tm][ 3] = cquant200_row_{lut_suffix}(q0.w, s, {lut_arg}, x, acc[tm][ 3]);
            uint4 q1 = w4[base4 + 1u * 32u];
            acc[tm][ 4] = cquant200_row_{lut_suffix}(q1.x, s, {lut_arg}, x, acc[tm][ 4]);
            acc[tm][ 5] = cquant200_row_{lut_suffix}(q1.y, s, {lut_arg}, x, acc[tm][ 5]);
            acc[tm][ 6] = cquant200_row_{lut_suffix}(q1.z, s, {lut_arg}, x, acc[tm][ 6]);
            acc[tm][ 7] = cquant200_row_{lut_suffix}(q1.w, s, {lut_arg}, x, acc[tm][ 7]);
            uint4 q2 = w4[base4 + 2u * 32u];
            acc[tm][ 8] = cquant200_row_{lut_suffix}(q2.x, s, {lut_arg}, x, acc[tm][ 8]);
            acc[tm][ 9] = cquant200_row_{lut_suffix}(q2.y, s, {lut_arg}, x, acc[tm][ 9]);
            acc[tm][10] = cquant200_row_{lut_suffix}(q2.z, s, {lut_arg}, x, acc[tm][10]);
            acc[tm][11] = cquant200_row_{lut_suffix}(q2.w, s, {lut_arg}, x, acc[tm][11]);
            acc[tm][12] = cquant200_row_{lut_suffix}(q3.x, s, {lut_arg}, x, acc[tm][12]);
            acc[tm][13] = cquant200_row_{lut_suffix}(q3.y, s, {lut_arg}, x, acc[tm][13]);
            acc[tm][14] = cquant200_row_{lut_suffix}(q3.z, s, {lut_arg}, x, acc[tm][14]);
            acc[tm][15] = cquant200_row_{lut_suffix}(q3.w, s, {lut_arg}, x, acc[tm][15]);
"""

    if num_sg == 1:
        epilogue = f"""
    MLX_MTL_PRAGMA_UNROLL
    for (uint tm = 0u; tm < {mt_per_tg}u; ++tm) {{
        const uint slot = slot_base + tm;
        if (slot < n_active) {{
            const uint real_mt = tile_ids[slot];
            float my_sum = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < 16u; ++r) {{
                float sv = simd_sum(acc[tm][r]);
                if (lane == r) my_sum = sv;
            }}
            if (lane < 16u) {{
                {out_write_sg1}
            }}
        }}
    }}
"""
    else:
        epilogue = f"""
    threadgroup float red[{num_sg}][{mt_per_tg * 16}];
    MLX_MTL_PRAGMA_UNROLL
    for (uint tm = 0u; tm < {mt_per_tg}u; ++tm) {{
        const uint slot = slot_base + tm;
        if (slot < n_active) {{
            float my_sum = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = 0u; r < 16u; ++r) {{
                float sv = simd_sum(acc[tm][r]);
                if (lane == r) my_sum = sv;
            }}
            if (lane < 16u) {{
                red[sg_id][tm * 16u + lane] = my_sum;
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < {mt_per_tg * 16}u; idx += {num_sg * 32}u) {{
        const uint tm = idx >> 4;
        const uint r_local = idx & 15u;
        const uint slot = slot_base + tm;
        if (slot < n_active) {{
            const uint real_mt = tile_ids[slot];
            float total = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint si = 0u; si < {num_sg}u; ++si) {{
                total += red[si][idx];
            }}
            {out_write_multi}
        }}
    }}
"""

    source = f"""
    const uint slot_base = threadgroup_position_in_grid.x * {mt_per_tg}u;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint n_active = uint(tile_ids_shape[0]);
    const uint k_groups = uint(w_u4_shape[1]);
{tg_lut_decl}
{kg_code}
    float acc[{mt_per_tg}][16];
    MLX_MTL_PRAGMA_UNROLL
    for (uint tm = 0u; tm < {mt_per_tg}u; ++tm) {{
        MLX_MTL_PRAGMA_UNROLL
        for (uint r = 0u; r < 16u; ++r) acc[tm][r] = 0.0f;
    }}
    for (uint kg = kg_start + sg_id; kg < kg_end; kg += {num_sg}u) {{
        const uint kt = kg * 32u + lane;
        const device T_IN* xp = x_rot + (size_t)kt * 16u;
        float x[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint c = 0u; c < 16u; ++c) x[c] = float(xp[c]);
        MLX_MTL_PRAGMA_UNROLL
        for (uint tm = 0u; tm < {mt_per_tg}u; ++tm) {{
            const uint slot = slot_base + tm;
            if (slot < n_active) {{
                const uint real_mt = tile_ids[slot];
{decode_body}
            }}
        }}
    }}
{epilogue}
"""
    return mx.fast.metal_kernel(
        name=f"cquant_shortlist_u4_sg{num_sg}_mt{mt_per_tg}_sk{split_k}_tg{int(use_tg_lut)}_{math_mode}",
        input_names=input_names,
        output_names=["out"],
        source=source,
        header=_Coastline_GEMV_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


@functools.lru_cache(maxsize=None)
def _build_shortlist_sk_reduce_kernel(math_mode: str):
    source = """
    const uint idx = thread_position_in_grid.x;
    const uint n_active = uint(tile_ids_shape[0]);
    const uint total_rows = n_active * 16u;
    if (idx >= total_rows) return;
    const uint SK = uint(partial_shape[0]);
    float total = 0.0f;
    for (uint sk = 0u; sk < SK; ++sk) {
        total += partial[(size_t)sk * total_rows + idx];
    }
    const size_t real_row = (size_t)tile_ids[idx >> 4] * 16u + (idx & 15u);
    out[idx] = T_OUT(total * float(row_alpha[real_row]));
"""
    return mx.fast.metal_kernel(
        name=f"cquant_shortlist_sk_reduce_{math_mode}",
        input_names=["partial", "row_alpha", "tile_ids"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


_SHORTLIST_ARGMAX_CONF_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct sl_f32x8 {
    float v[8];
};

template <typename T>
inline bool sl_ptr_aligned16(const device T* ptr) {
    return (reinterpret_cast<ulong>(ptr) & 15ul) == 0ul;
}

template <typename T>
inline bool sl_ptr_aligned16(const constant T* ptr) {
    return false;
}

template <typename T>
inline sl_f32x8 sl_load_vec8_16b(const device T* ptr) {
    const uint4 w = *(reinterpret_cast<const device uint4*>(ptr));
    const ushort2 h0 = as_type<ushort2>(w.x);
    const ushort2 h1 = as_type<ushort2>(w.y);
    const ushort2 h2 = as_type<ushort2>(w.z);
    const ushort2 h3 = as_type<ushort2>(w.w);
    sl_f32x8 out;
    out.v[0] = static_cast<float>(as_type<T>(h0.x));
    out.v[1] = static_cast<float>(as_type<T>(h0.y));
    out.v[2] = static_cast<float>(as_type<T>(h1.x));
    out.v[3] = static_cast<float>(as_type<T>(h1.y));
    out.v[4] = static_cast<float>(as_type<T>(h2.x));
    out.v[5] = static_cast<float>(as_type<T>(h2.y));
    out.v[6] = static_cast<float>(as_type<T>(h3.x));
    out.v[7] = static_cast<float>(as_type<T>(h3.y));
    return out;
}

template <typename T>
inline sl_f32x8 sl_load_vec8_16b(const constant T* ptr) {
    sl_f32x8 out;
    for (uint k = 0u; k < 8u; ++k) {
        out.v[k] = static_cast<float>(ptr[k]);
    }
    return out;
}

inline float4 sl_load_vec4_f32(const device float* ptr) {
    return *(reinterpret_cast<const device float4*>(ptr));
}

inline float4 sl_load_vec4_f32(const constant float* ptr) {
    return float4(ptr[0], ptr[1], ptr[2], ptr[3]);
}

inline bool sl_is_nan(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

inline bool sl_better(float cur_val, uint cur_idx, float best_val, uint best_idx) {
    if (cur_idx == 0xFFFFFFFFu) return false;
    if (best_idx == 0xFFFFFFFFu) return true;
    bool cur_nan = sl_is_nan(cur_val);
    bool best_nan = sl_is_nan(best_val);
    if (cur_nan) return (!best_nan) || (cur_idx < best_idx);
    if (best_nan) return false;
    return (cur_val > best_val) || ((cur_val == best_val) && (cur_idx < best_idx));
}

inline void sl_top2_insert(
    thread float& v1, thread uint& i1,
    thread float& v2, thread uint& i2,
    float v, uint idx
) {
    if (idx == 0xFFFFFFFFu || idx == i1 || idx == i2) return;
    if (sl_better(v, idx, v1, i1)) {
        v2 = v1; i2 = i1;
        v1 = v;  i1 = idx;
    } else if (sl_better(v, idx, v2, i2)) {
        v2 = v;  i2 = idx;
    }
}
"""


@functools.lru_cache(maxsize=None)
def _build_shortlist_argmax_conf_partial_kernel(
    compute_conf: bool, is_fp32: bool, math_mode: str
):
    """Pass 1 of multi-TG (up to 64 TGs x 128 threads) 1-pass-per-TG online-LSE + argmax + top-2."""
    if compute_conf:
        vec8_lse = r"""
                if (sl_is_nan(v1)) {
                    sum_exp = v1;
                } else if (isfinite(v1)) {
                    if (sum_exp > 0.0f && v1 > prev_m) {
                        sum_exp *= exp(prev_m - v1);
                    }
                    #pragma unroll
                    for (uint k = 0u; k < 8u; ++k) {
                        float vk = blk.v[k];
                        if (vk > -INFINITY) {
                            sum_exp += exp(vk - v1);
                        }
                    }
                } else if (v1 == INFINITY) {
                    sum_exp = as_type<float>(0x7FC00000u);
                }
        """
        vec4_lse = r"""
                if (sl_is_nan(v1)) {
                    sum_exp = v1;
                } else if (isfinite(v1)) {
                    if (sum_exp > 0.0f && v1 > prev_m) {
                        sum_exp *= exp(prev_m - v1);
                    }
                    if (blk.x > -INFINITY) sum_exp += exp(blk.x - v1);
                    if (blk.y > -INFINITY) sum_exp += exp(blk.y - v1);
                    if (blk.z > -INFINITY) sum_exp += exp(blk.z - v1);
                    if (blk.w > -INFINITY) sum_exp += exp(blk.w - v1);
                } else if (v1 == INFINITY) {
                    sum_exp = as_type<float>(0x7FC00000u);
                }
        """
        scalar_lse = r"""
                if (sl_is_nan(v1)) {
                    sum_exp = v1;
                } else if (isfinite(v1)) {
                    if (sum_exp > 0.0f && v1 > prev_m) {
                        sum_exp *= exp(prev_m - v1);
                    }
                    if (v > -INFINITY) {
                        sum_exp += exp(v - v1);
                    }
                } else if (v1 == INFINITY) {
                    sum_exp = as_type<float>(0x7FC00000u);
                }
        """
    else:
        vec8_lse = ""
        vec4_lse = ""
        scalar_lse = ""

    if not is_fp32:
        scan_body = f"""
    const bool aligned16 = sl_ptr_aligned16(logits);
    if (aligned16) {{
        for (uint i0 = start + tid * 8u; i0 < stop; i0 += 1024u) {{
            if (i0 + 8u <= stop) {{
                sl_f32x8 blk = sl_load_vec8_16b<T>(logits + i0);
                const float prev_m = v1;
                #pragma unroll
                for (uint k = 0u; k < 8u; ++k) {{
                    sl_top2_insert(v1, i1, v2, i2, blk.v[k], i0 + k);
                }}
{vec8_lse}
            }} else {{
                for (uint i = i0; i < stop; ++i) {{
                    float v = static_cast<float>(logits[i]);
                    const float prev_m = v1;
                    sl_top2_insert(v1, i1, v2, i2, v, i);
{scalar_lse}
                }}
            }}
        }}
    }} else {{
        for (uint i = start + tid; i < stop; i += 128u) {{
            float v = static_cast<float>(logits[i]);
            const float prev_m = v1;
            sl_top2_insert(v1, i1, v2, i2, v, i);
{scalar_lse}
        }}
    }}
"""
    else:
        scan_body = f"""
    const bool aligned16 = sl_ptr_aligned16(logits);
    if (aligned16) {{
        for (uint i0 = start + tid * 4u; i0 < stop; i0 += 512u) {{
            if (i0 + 4u <= stop) {{
                float4 blk = sl_load_vec4_f32(logits + i0);
                const float prev_m = v1;
                sl_top2_insert(v1, i1, v2, i2, blk.x, i0 + 0u);
                sl_top2_insert(v1, i1, v2, i2, blk.y, i0 + 1u);
                sl_top2_insert(v1, i1, v2, i2, blk.z, i0 + 2u);
                sl_top2_insert(v1, i1, v2, i2, blk.w, i0 + 3u);
{vec4_lse}
            }} else {{
                for (uint i = i0; i < stop; ++i) {{
                    float v = static_cast<float>(logits[i]);
                    const float prev_m = v1;
                    sl_top2_insert(v1, i1, v2, i2, v, i);
{scalar_lse}
                }}
            }}
        }}
    }} else {{
        for (uint i = start + tid; i < stop; i += 128u) {{
            float v = static_cast<float>(logits[i]);
            const float prev_m = v1;
            sl_top2_insert(v1, i1, v2, i2, v, i);
{scalar_lse}
        }}
    }}
"""

    if compute_conf:
        lse_init = "    float sum_exp = 0.0f;"
        lse_save_thread = "    const float my_m = v1;\n    const float my_sum = sum_exp;"
        lse_save_sg = "        const float rm = rv1;"
        sg_lse_reduce = r"""
    const float sg_m = metal::simd_broadcast(v1, 0u);
    float scaled_sum = 0.0f;
    if (sl_is_nan(my_sum) || sl_is_nan(sg_m)) {
        scaled_sum = as_type<float>(0x7FC00000u);
    } else if (my_sum > 0.0f && isfinite(sg_m) && isfinite(my_m)) {
        scaled_sum = my_sum * exp(my_m - sg_m);
    }
    float sg_sum = metal::simd_sum(scaled_sum);
    threadgroup float tg_sum[4];
    if (lane == 0u) tg_sum[sg_id] = sg_sum;
"""
        tg_lse_reduce = r"""
        float rsum = (lane < 4u) ? tg_sum[lane] : 0.0f;
        const float tg_m = metal::simd_broadcast(rv1, 0u);
        float tg_scaled = 0.0f;
        if (lane < 4u) {
            if (sl_is_nan(rsum) || sl_is_nan(tg_m)) {
                tg_scaled = as_type<float>(0x7FC00000u);
            } else if (rsum > 0.0f && isfinite(tg_m) && isfinite(rm)) {
                tg_scaled = rsum * exp(rm - tg_m);
            }
        }
        float final_sum = metal::simd_sum(tg_scaled);
        if (lane == 0u) {
            part_v1[part] = rv1;
            part_i1[part] = ri1;
            part_v2[part] = rv2;
            part_i2[part] = ri2;
            part_sum[part] = final_sum;
        }
"""
        output_names = ["part_v1", "part_i1", "part_v2", "part_i2", "part_sum"]
    else:
        lse_init = ""
        lse_save_thread = ""
        lse_save_sg = ""
        sg_lse_reduce = ""
        tg_lse_reduce = r"""
        if (lane == 0u) {
            part_v1[part] = rv1;
            part_i1[part] = ri1;
            part_v2[part] = rv2;
            part_i2[part] = ri2;
        }
"""
        output_names = ["part_v1", "part_i1", "part_v2", "part_i2"]

    source = f"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint part = threadgroup_position_in_grid.x;
    const uint N = uint(logits_shape[0]);
    const uint chunk = uint(bounds[0]);
    const uint start = part * chunk;
    const uint stop = min(N, start + chunk);

    float v1 = -INFINITY;
    float v2 = -INFINITY;
    uint  i1 = 0xFFFFFFFFu;
    uint  i2 = 0xFFFFFFFFu;
{lse_init}
{scan_body}
{lse_save_thread}

    #pragma unroll
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {{
        float ov1 = metal::simd_shuffle_down(v1, offset);
        uint  oi1 = metal::simd_shuffle_down(i1, offset);
        float ov2 = metal::simd_shuffle_down(v2, offset);
        uint  oi2 = metal::simd_shuffle_down(i2, offset);
        sl_top2_insert(v1, i1, v2, i2, ov1, oi1);
        sl_top2_insert(v1, i1, v2, i2, ov2, oi2);
    }}

    threadgroup float tg_v1[4];
    threadgroup uint  tg_i1[4];
    threadgroup float tg_v2[4];
    threadgroup uint  tg_i2[4];
    if (lane == 0u) {{
        tg_v1[sg_id] = v1;
        tg_i1[sg_id] = i1;
        tg_v2[sg_id] = v2;
        tg_i2[sg_id] = i2;
    }}
{sg_lse_reduce}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {{
        float rv1 = (lane < 4u) ? tg_v1[lane] : -INFINITY;
        uint  ri1 = (lane < 4u) ? tg_i1[lane] : 0xFFFFFFFFu;
        float rv2 = (lane < 4u) ? tg_v2[lane] : -INFINITY;
        uint  ri2 = (lane < 4u) ? tg_i2[lane] : 0xFFFFFFFFu;
{lse_save_sg}
        #pragma unroll
        for (ushort offset = 2u; offset > 0u; offset >>= 1u) {{
            float ov1 = metal::simd_shuffle_down(rv1, offset);
            uint  oi1 = metal::simd_shuffle_down(ri1, offset);
            float ov2 = metal::simd_shuffle_down(rv2, offset);
            uint  oi2 = metal::simd_shuffle_down(ri2, offset);
            sl_top2_insert(rv1, ri1, rv2, ri2, ov1, oi1);
            sl_top2_insert(rv1, ri1, rv2, ri2, ov2, oi2);
        }}
{tg_lse_reduce}
    }}
"""
    dt_tag = "f32" if is_fp32 else "b16"
    return mx.fast.metal_kernel(
        name=f"cquant_shortlist_argmax_conf_p1_c{int(compute_conf)}_{dt_tag}_{math_mode}",
        input_names=["logits", "bounds"],
        output_names=output_names,
        source=source,
        header=_SHORTLIST_ARGMAX_CONF_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


@functools.lru_cache(maxsize=None)
def _build_shortlist_argmax_conf_final_kernel(compute_conf: bool, math_mode: str):
    """Pass 2 (1 SIMD-group, 32 threads): merges 1..64 partials into `(vocab_id[1], conf[3])`."""
    if compute_conf:
        input_names = ["part_v1", "part_i1", "part_v2", "part_i2", "part_sum", "tile_ids"]
        prob_body = r"""
    const float global_m = metal::simd_broadcast(v1, 0u);
    float lsum = 0.0f;
    for (uint p = lane; p < parts; p += 32u) {
        float pm = part_v1[p];
        float ps = part_sum[p];
        if (sl_is_nan(ps) || sl_is_nan(global_m)) {
            lsum = as_type<float>(0x7FC00000u);
        } else if (ps > 0.0f && isfinite(global_m) && isfinite(pm)) {
            lsum += ps * exp(pm - global_m);
        }
    }
    float tot = metal::simd_sum(lsum);
    if (lane == 0u) {
        uint best_idx = (i1 == 0xFFFFFFFFu) ? 0u : i1;
        uint global_id = tile_ids[best_idx >> 4] * 16u + (best_idx & 15u);
        vocab_id[0] = int(global_id);
        conf[0] = v1;
        conf[1] = v2;
        conf[2] = sl_is_nan(tot) ? tot : (1.0f / max(tot, 1e-30f));
    }
"""
    else:
        input_names = ["part_v1", "part_i1", "part_v2", "part_i2", "tile_ids"]
        prob_body = r"""
    if (lane == 0u) {
        uint best_idx = (i1 == 0xFFFFFFFFu) ? 0u : i1;
        uint global_id = tile_ids[best_idx >> 4] * 16u + (best_idx & 15u);
        vocab_id[0] = int(global_id);
        conf[0] = v1;
        conf[1] = v2;
        conf[2] = 1.0f;
    }
"""

    source = f"""
    const uint lane = thread_index_in_simdgroup;
    const uint parts = uint(part_v1_shape[0]);

    float v1 = -INFINITY;
    float v2 = -INFINITY;
    uint  i1 = 0xFFFFFFFFu;
    uint  i2 = 0xFFFFFFFFu;

    for (uint p = lane; p < parts; p += 32u) {{
        sl_top2_insert(v1, i1, v2, i2, part_v1[p], part_i1[p]);
        sl_top2_insert(v1, i1, v2, i2, part_v2[p], part_i2[p]);
    }}

    #pragma unroll
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {{
        float ov1 = metal::simd_shuffle_down(v1, offset);
        uint  oi1 = metal::simd_shuffle_down(i1, offset);
        float ov2 = metal::simd_shuffle_down(v2, offset);
        uint  oi2 = metal::simd_shuffle_down(i2, offset);
        sl_top2_insert(v1, i1, v2, i2, ov1, oi1);
        sl_top2_insert(v1, i1, v2, i2, ov2, oi2);
    }}
{prob_body}
"""
    return mx.fast.metal_kernel(
        name=f"cquant_shortlist_argmax_conf_p2_c{int(compute_conf)}_{math_mode}",
        input_names=input_names,
        output_names=["vocab_id", "conf"],
        source=source,
        header=_SHORTLIST_ARGMAX_CONF_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


@functools.lru_cache(maxsize=None)
def _build_shortlist_argmax_conf_kernel(
    compute_conf: bool, math_mode: str, is_fp32: bool = False
):
    """Return `(pass1_kernel, pass2_kernel)` for multi-TG online-LSE shortlist argmax+conf."""
    return (
        _build_shortlist_argmax_conf_partial_kernel(bool(compute_conf), bool(is_fp32), math_mode),
        _build_shortlist_argmax_conf_final_kernel(bool(compute_conf), math_mode),
    )


def cquant_lm_head_shortlist_gemv(
    x_rot: mx.array,
    w_u4: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    tile_ids: mx.array,
    *,
    num_sg: Optional[int] = None,
    m_tiles_per_tg: Optional[int] = None,
    split_k: Optional[int] = None,
    use_tg_lut: bool = True,
    out_dtype: Optional[mx.Dtype] = None,
    math_mode: str = "fast",
) -> mx.array:
    """Zero-RAM draft-only shortlist `2.00 bpw u4` `lm_head` GEMV (`B == 1`).

    Reads directly from `w_u4` and `row_alpha` at `real_mt = tile_ids[slot]` (0 MB extra
    weight RAM!) and outputs compact `[1, len(tile_ids) * 16]` logits.
    """
    orig_shape = x_rot.shape
    n = int(orig_shape[-1])
    x_2d = x_rot.reshape(-1, n)
    assert int(x_2d.shape[0]) == 1, f"cquant_lm_head_shortlist_gemv expects B==1, got B={x_2d.shape[0]}"
    assert w_u4.ndim == 5 and w_u4.dtype == mx.uint32, f"Expected 5D uint32 u4 lm_head, got {w_u4.shape} {w_u4.dtype}"

    tids = tile_ids.reshape(-1)
    if tids.dtype != mx.uint32:
        tids = tids.astype(mx.uint32)
    n_active = int(tids.shape[0])
    assert n_active >= 1

    # Empirically optimal M4 Max schedules (Stage 1.2 sweep):
    # - 1K tiles (~16K vocab): sg=8, mt=2, sk=1 (0.393 ms synced / ~0.24 ms pipelined)
    # - 2K tiles (~32K vocab): sg=4, mt=1, sk=1 (0.527 ms synced / ~0.37 ms pipelined, 0.0e+00 err, 1 launch)
    # - 3K+ tiles (~48K+):     sg=8, mt=2, sk=1 (0.674 ms synced, 1 launch)
    if num_sg is None or m_tiles_per_tg is None or split_k is None:
        if n_active <= 1400:
            eff_sg, eff_mt, eff_sk = 8, 2, 1
        elif n_active <= 2500:
            eff_sg, eff_mt, eff_sk = 4, 1, 1
        else:
            eff_sg, eff_mt, eff_sk = 8, 2, 1
        if num_sg is not None:
            eff_sg = int(num_sg)
        if m_tiles_per_tg is not None:
            eff_mt = int(m_tiles_per_tg)
        if split_k is not None:
            eff_sk = int(split_k)
    else:
        eff_sg, eff_mt, eff_sk = int(num_sg), int(m_tiles_per_tg), int(split_k)

    lut_f16 = _prepare_lut(lut)
    out_dt = x_rot.dtype if out_dtype is None else out_dtype
    num_tg_x = (n_active + eff_mt - 1) // eff_mt
    tg_x = eff_sg * 32

    kernel = _build_shortlist_lm_head_u4_kernel(eff_sg, eff_mt, eff_sk, use_tg_lut, math_mode)
    if eff_sk == 1:
        out = kernel(
            inputs=[x_2d, w_u4, lut_f16, row_alpha, tids],
            template=[("T_IN", x_2d.dtype), ("T_OUT", out_dt), ("T_ALPHA", row_alpha.dtype)],
            grid=(num_tg_x * tg_x, 1, 1),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[(1, n_active * 16)],
            output_dtypes=[out_dt],
        )[0]
    else:
        part = kernel(
            inputs=[x_2d, w_u4, lut_f16, tids],
            template=[("T_IN", x_2d.dtype)],
            grid=(num_tg_x * tg_x, eff_sk, 1),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[(eff_sk, n_active * 16)],
            output_dtypes=[mx.float32],
        )[0]
        red_k = _build_shortlist_sk_reduce_kernel(math_mode)
        r_tg = 256
        r_ntg = (n_active * 16 + r_tg - 1) // r_tg
        out = red_k(
            inputs=[part, row_alpha, tids],
            template=[("T_OUT", out_dt), ("T_ALPHA", row_alpha.dtype)],
            grid=(r_ntg * r_tg, 1, 1),
            threadgroup=(r_tg, 1, 1),
            output_shapes=[(1, n_active * 16)],
            output_dtypes=[out_dt],
        )[0]
    return out.reshape(*orig_shape[:-1], n_active * 16)


def shortlist_argmax_and_confidence(
    shortlist_logits: mx.array,
    tile_ids: mx.array,
    *,
    compute_conf: bool = True,
    math_mode: str = "fast",
) -> Tuple[mx.array, mx.array]:
    """2-pass multi-TG (up to 64 TGs) online-LSE fused argmax + top-2 + confidence.

    Pass 1 scans `shortlist_logits` ONCE with 16-byte vectorized loads (`uint4`/`float4`)
    across 32-64 threadgroups (for 32K-64K shortlists), maintaining `(max1, idx1, max2,
    idx2, sum_exp)` via online rescaling. Pass 2 merges the tiny partials in 1 SIMD-group
    into exact `(vocab_id[1] int32, conf[3] float32 = [top1_logit, top2_logit, top1_prob])`.
    """
    lg_1d = shortlist_logits.reshape(-1)
    if lg_1d.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        lg_1d = lg_1d.astype(mx.float32)
    tids = tile_ids.reshape(-1)
    if tids.dtype != mx.uint32:
        tids = tids.astype(mx.uint32)

    n_elems = int(lg_1d.shape[0])
    if n_elems <= 1024:
        chunk = 1024
        parts = 1
    elif n_elems <= 65536:
        chunk = 1024
        parts = (n_elems + chunk - 1) // chunk
    else:
        chunk = (((n_elems + 63) // 64) + 15) // 16 * 16
        parts = (n_elems + chunk - 1) // chunk

    is_fp32 = lg_1d.dtype == mx.float32
    eff_conf = bool(compute_conf)
    k_p1, k_p2 = _build_shortlist_argmax_conf_kernel(eff_conf, math_mode, is_fp32=is_fp32)
    bounds = mx.array([chunk], dtype=mx.uint32)
    tmpl = [] if is_fp32 else [("T", lg_1d.dtype)]

    if eff_conf:
        part_v1, part_i1, part_v2, part_i2, part_sum = k_p1(
            inputs=[lg_1d, bounds],
            template=tmpl,
            grid=(parts * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(parts,), (parts,), (parts,), (parts,), (parts,)],
            output_dtypes=[mx.float32, mx.uint32, mx.float32, mx.uint32, mx.float32],
        )
        vocab_id, conf = k_p2(
            inputs=[part_v1, part_i1, part_v2, part_i2, part_sum, tids],
            template=[],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(1,), (3,)],
            output_dtypes=[mx.int32, mx.float32],
        )
    else:
        part_v1, part_i1, part_v2, part_i2 = k_p1(
            inputs=[lg_1d, bounds],
            template=tmpl,
            grid=(parts * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(parts,), (parts,), (parts,), (parts,)],
            output_dtypes=[mx.float32, mx.uint32, mx.float32, mx.uint32],
        )
        vocab_id, conf = k_p2(
            inputs=[part_v1, part_i1, part_v2, part_i2, tids],
            template=[],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(1,), (3,)],
            output_dtypes=[mx.int32, mx.float32],
        )
    return vocab_id, conf


cquant_shortlist_argmax_conf = shortlist_argmax_and_confidence


def _emit_eighth_175_row_stream(r: int, wvar: str, B: int) -> str:
    lines = [f"        {{ uint32_t w28 = {wvar};"]
    for g in range(4):
        sh = (3 - g) * 7
        lines.append(f"            uint32_t w19_{g} = (s << 7) | ((w28 >> {sh}u) & 0x7Fu);")
        lines.append(f"            float2 fa_{g} = float2(p2[(w19_{g} >> 3) & 0x3FFFu]);")
        lines.append(f"            float2 fb_{g} = float2(p1[w19_{g} & 0x1FFFu]);")
        lines.append(f"            s = w19_{g} & 0xFFFu;")
        for b in range(B):
            lines.append(
                f"            {{ float4 xv = qtile_load_x4(x_rot + (size_t){b}u * N_dim + col_base + {g*4}u);"
                f" a{r}_{b} = fma(fa_{g}.x, xv.x, fma(fa_{g}.y, xv.y, fma(fb_{g}.x, xv.z, fma(fb_{g}.y, xv.w, a{r}_{b})))); }}"
            )
    lines.append("        }")
    return "\n".join(lines)


@functools.lru_cache(maxsize=None)
def _build_small_b_eighth_v5_175_kernel(B: int, math_mode: str):
    """2-Row Eighth-Tile V5 Small-B GEMM (8 SGs/TG = 1 mt/TG, only 2*B float accumulators).

    Eliminates Apple GPU register-occupancy spills on B = 7..9 (saving ~7-11.5 ms across 64L MLP).
    """
    acc_decls = "\n".join(f"    float a{r}_{b} = 0.0f;" for r in range(2) for b in range(B))
    epilogue = "\n".join(
        f"    {{ float my_s = 0.0f; float sv0 = simd_sum(a0_{b}); if (lane == 0u) my_s = sv0; "
        f"float sv1 = simd_sum(a1_{b}); if (lane == 1u) my_s = sv1; "
        f"if (lane < 2u) {{ uint row = row_base + lane; out[(size_t){b}u * M_dim + row] = T_OUT(my_s * float(row_alpha[row])); }} }}"
        for b in range(B)
    )
    source = f"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint m_tiles = uint(w_soa_shape[0]);
    const uint k_groups = uint(w_soa_shape[1]);
    const uint M_dim = m_tiles * 16u;
    const uint N_dim = k_groups * 512u;

    threadgroup uint4 tg_p1_u4[2048];
    threadgroup half2* p1 = reinterpret_cast<threadgroup half2*>(tg_p1_u4);
    const device uint4* p1_v4 = reinterpret_cast<const device uint4*>(lut_p1);
    for (uint i = tid; i < 2048u; i += 256u) tg_p1_u4[i] = p1_v4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint mt = threadgroup_position_in_grid.x;
    if (mt >= m_tiles) return;
    const uint half_idx = sg_id >> 2;
    const uint p = sg_id & 3u;
    const uint wb = half_idx * 7u;
    const uint prev_w = (half_idx == 0u) ? 13u : 6u;
    const uint row_base = mt * 16u + sg_id * 2u;
    const device half2* p2 = reinterpret_cast<const device half2*>(lut_p2);

{acc_decls}
    for (uint kg = 0u; kg < k_groups; ++kg) {{
        const uint col_base = (kg * 32u + lane) * 16u;
        const size_t base = ((size_t)mt * k_groups + kg) * (14u * 32u) + lane;
        uint32_t s, rw0, rw1;
        if (p == 0u) {{
            s = w_soa[base + prev_w * 32u] & 0xFFFu;
            uint32_t w0 = w_soa[base + (wb + 0u) * 32u];
            uint32_t w1 = w_soa[base + (wb + 1u) * 32u];
            rw0 = w0 >> 4;
            rw1 = ((w0 & 0xFu) << 24) | (w1 >> 8);
        }} else if (p == 1u) {{
            uint32_t w1 = w_soa[base + (wb + 1u) * 32u];
            uint32_t w2 = w_soa[base + (wb + 2u) * 32u];
            uint32_t w3 = w_soa[base + (wb + 3u) * 32u];
            s = (w1 >> 8) & 0xFFFu;
            rw0 = ((w1 & 0xFFu) << 20) | (w2 >> 12);
            rw1 = ((w2 & 0xFFFu) << 16) | (w3 >> 16);
        }} else if (p == 2u) {{
            uint32_t w3 = w_soa[base + (wb + 3u) * 32u];
            uint32_t w4 = w_soa[base + (wb + 4u) * 32u];
            uint32_t w5 = w_soa[base + (wb + 5u) * 32u];
            s = (w3 >> 16) & 0xFFFu;
            rw0 = ((w3 & 0xFFFFu) << 12) | (w4 >> 20);
            rw1 = ((w4 & 0xFFFFFu) << 8) | (w5 >> 24);
        }} else {{
            uint32_t w4 = w_soa[base + (wb + 4u) * 32u];
            uint32_t w5 = w_soa[base + (wb + 5u) * 32u];
            uint32_t w6 = w_soa[base + (wb + 6u) * 32u];
            s = ((w4 & 0xFu) << 8) | (w5 >> 24);
            rw0 = ((w5 & 0xFFFFFFu) << 4) | (w6 >> 28);
            rw1 = w6 & 0xFFFFFFFu;
        }}
{_emit_eighth_175_row_stream(0, "rw0", B)}
{_emit_eighth_175_row_stream(1, "rw1", B)}
    }}
{epilogue}
"""
    return mx.fast.metal_kernel(
        name=f"cquant_smallb_eighth_v5_175_b{B}_{math_mode}",
        input_names=["x_rot", "w_soa", "lut_p1", "lut_p2", "row_alpha"],
        output_names=["out"],
        source=source,
        header=_Coastline_QTILE_SMALLB_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


@functools.lru_cache(maxsize=None)
def _build_small_b_eighth_200_u4_kernel(B: int, mt_rep: int, math_mode: str):
    """2-Row Eighth-Tile 2.00 bpw u4 lm_head Small-B GEMM (fixes B=6 cliff: 5.88 -> 4.50 ms)."""
    acc_decls = "\n".join(f"        float a{r}_{b} = 0.0f;" for r in range(2) for b in range(B))

    def emit_r200(r: int, wvar: str) -> str:
        lines = [f"            {{ uint32_t word = {wvar};"]
        for g in range(4):
            sh0, sh1, sh2, sh3 = 30 - 8 * g, 28 - 8 * g, 26 - 8 * g, 24 - 8 * g
            lines.append(f"                s = ((s << 2) | ((word >> {sh0}u) & 3u)) & 0xFFFu; float v0_{g} = float(tlut[s]);")
            lines.append(f"                s = ((s << 2) | ((word >> {sh1}u) & 3u)) & 0xFFFu; float v1_{g} = float(tlut[s]);")
            lines.append(f"                s = ((s << 2) | ((word >> {sh2}u) & 3u)) & 0xFFFu; float v2_{g} = float(tlut[s]);")
            lines.append(f"                s = ((s << 2) | ((word >> {sh3}u) & 3u)) & 0xFFFu; float v3_{g} = float(tlut[s]);")
            for b in range(B):
                lines.append(
                    f"                {{ float4 xv = qtile_load_x4(x_rot + (size_t){b}u * N_dim + col_base + {g*4}u);"
                    f" a{r}_{b} = fma(v0_{g}, xv.x, fma(v1_{g}, xv.y, fma(v2_{g}, xv.z, fma(v3_{g}, xv.w, a{r}_{b})))); }}"
                )
        lines.append("            }")
        return "\n".join(lines)

    epilogue = "\n".join(
        f"        {{ float my_s = 0.0f; float sv0 = simd_sum(a0_{b}); if (lane == 0u) my_s = sv0; "
        f"float sv1 = simd_sum(a1_{b}); if (lane == 1u) my_s = sv1; "
        f"if (lane < 2u) {{ uint row = row_base + lane; out[(size_t){b}u * M_dim + row] = T_OUT(my_s * float(row_alpha[row])); }} }}"
        for b in range(B)
    )
    source = f"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint m_tiles = uint(w_u4_shape[0]);
    const uint k_groups = uint(w_u4_shape[1]);
    const uint M_dim = m_tiles * 16u;
    const uint N_dim = k_groups * 512u;

    threadgroup uint4 tg_lut_u4[512];
    threadgroup half* tlut = reinterpret_cast<threadgroup half*>(tg_lut_u4);
    const device uint4* lut_v4 = reinterpret_cast<const device uint4*>(lut);
    for (uint i = tid; i < 512u; i += 256u) tg_lut_u4[i] = lut_v4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint q = sg_id >> 1;
    const uint sub = sg_id & 1u;
    const uint prev_q = (q + 3u) & 3u;
    const uint mt_tg_base = threadgroup_position_in_grid.x * {mt_rep}u;
    const device uint4* w4 = reinterpret_cast<const device uint4*>(w_u4);

    for (uint rep = 0u; rep < {mt_rep}u; ++rep) {{
        const uint mt = mt_tg_base + rep;
        if (mt >= m_tiles) continue;
        const uint row_base = mt * 16u + sg_id * 2u;
{acc_decls}
        for (uint kg = 0u; kg < k_groups; ++kg) {{
            const uint col_base = (kg * 32u + lane) * 16u;
            const size_t base4 = ((size_t)mt * k_groups + kg) * (4u * 32u) + lane;
            uint4 qw = w4[base4 + q * 32u];
            uint32_t s = (sub == 0u) ? (w4[base4 + prev_q * 32u].w & 0xFFFu) : (qw.y & 0xFFFu);
            uint32_t w0 = (sub == 0u) ? qw.x : qw.z;
            uint32_t w1 = (sub == 0u) ? qw.y : qw.w;
{emit_r200(0, "w0")}
{emit_r200(1, "w1")}
        }}
{epilogue}
    }}
"""
    return mx.fast.metal_kernel(
        name=f"cquant_smallb_eighth_200_u4_b{B}_rep{mt_rep}_{math_mode}",
        input_names=["x_rot", "w_u4", "lut", "row_alpha"],
        output_names=["out"],
        source=source,
        header=_Coastline_QTILE_SMALLB_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


def _qtile_175_schedule(m_tiles: int, k_groups: int, B: int) -> Tuple[bool, int, int]:
    """Return empirically optimal `(use_tg_p1, num_mt_per_tg, mt_rep)` for M4 Max Quarter-Tile V5 Small-B."""
    if m_tiles < 16:
        # Tiny M (e.g. in_proj_a/b [48, 5120] -> m_tiles=3): skip 32 KB TG load overhead
        return (False, 1, 1)
    # Cold-DRAM M4 Max winner across all 64 real MLP/GDN/Attn layers: tg1_mt2_rep1
    # (42.4 ms for 64L MLP at B=4 vs 59.2 ms with rep=2; 61.3 ms at B=6 vs 73.6 ms with rep=2)
    return (True, 2, 1)


def cquant_dual_gemm_small_b_175(
    x_rot: mx.array,
    w_soa_a: mx.array,
    lut_p1_a: mx.array,
    lut_p2_a: mx.array,
    row_alpha_a: mx.array,
    w_soa_b: mx.array,
    lut_p1_b: mx.array,
    lut_p2_b: mx.array,
    row_alpha_b: mx.array,
    m: int,
    n: int,
    *,
    out_dtype: Optional[mx.Dtype] = None,
    math_mode: str = "fast",
) -> Tuple[mx.array, mx.array]:
    """Fused dual-matrix Quarter-Tile V5 Small-B GEMM for `2 <= B <= 9` (e.g. MLP gate+up, Attn k+v)."""
    assert m % 16 == 0 and n % 512 == 0, f"Dual small-B requires m%16==0 and n%512==0, got ({m}, {n})"
    orig_shape = x_rot.shape
    x_2d = x_rot.reshape(-1, n)
    B = int(x_2d.shape[0])
    assert 2 <= B <= 9, f"cquant_dual_gemm_small_b_175 expects 2 <= B <= 9, got B={B}"

    m_tiles = m // 16
    k_groups = n // 512
    p1_a = _prepare_lut(lut_p1_a)
    p2_a = _prepare_lut(lut_p2_a)
    p1_b = _prepare_lut(lut_p1_b)
    p2_b = _prepare_lut(lut_p2_b)
    alpha_a = row_alpha_a.astype(mx.float16) if row_alpha_a.dtype != mx.float16 else row_alpha_a
    alpha_b = row_alpha_b.astype(mx.float16) if row_alpha_b.dtype != mx.float16 else row_alpha_b
    out_dt = x_rot.dtype if out_dtype is None else out_dtype

    use_tg, mt_tg, rep = _qtile_175_schedule(m_tiles, k_groups, B)
    step_mt = mt_tg * rep
    num_tg_x = (m_tiles + step_mt - 1) // step_mt
    tg_x = 4 * mt_tg * 32

    kernel = _build_dual_small_b_qtile_v5_175_kernel(
        B=B, use_tg_p1=use_tg, num_mt_per_tg=mt_tg, mt_rep=rep, math_mode=math_mode
    )
    ya, yb = kernel(
        inputs=[x_2d, w_soa_a, p1_a, p2_a, alpha_a, w_soa_b, p1_b, p2_b, alpha_b],
        template=[("T_IN", x_2d.dtype), ("T_OUT", out_dt)],
        grid=(num_tg_x * tg_x, 2, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(B, m), (B, m)],
        output_dtypes=[out_dt, out_dt],
    )
    return ya.reshape(*orig_shape[:-1], m), yb.reshape(*orig_shape[:-1], m)


def cquant_gemm_small_b(
    x_rot: mx.array,
    w_packed: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
    *,
    group_size: int = 32,
    is_u2_or_u4: bool = False,
    lut_p1: Optional[mx.array] = None,
    lut_p2: Optional[mx.array] = None,
    num_sg: int = 4,
    use_tg_lut: bool = False,
    out_dtype: Optional[mx.Dtype] = None,
    math_mode: str = "fast",
) -> mx.array:
    """Weight-stationary fused Coastline GEMM for small batches (2 <= B <= 9, or any B >= 1).

    For `2 <= B <= 9`, uses our zero-spill Quarter-Tile (4 rows/SG) single-pass kernel:
      - `1.75 bpw` 4D SoA + paired LUTs (`lut_p1`/`lut_p2`): V5 `HYB-Paired` Quarter-Tile
        (`grid_y = 1`, `4*B` scalar accumulators, up to `2.82x` faster than legacy small-B).
      - `2.00 bpw` `u4` (`lm_head`): 8 KB TG-LUT Quarter-Tile (`grid_y = 1`, up to `2.75x` faster).
    Falls back cleanly to legacy small-B for `B == 1`, `B > 9`, or non-paired callers.
    """
    bpw_int = _normalize_bpw(bpw)
    assert group_size == 32, f"Small-B GEMM requires group_size==32, got {group_size}"
    assert m % 16 == 0 and n % 512 == 0, f"Small-B GEMM requires m%16==0 and n%512==0, got ({m}, {n})"
    assert w_packed.dtype == mx.uint32, f"Small-B GEMM expects repacked uint32 weights, got {w_packed.dtype}"

    orig_shape = x_rot.shape
    x_2d = x_rot.reshape(-1, n)
    B = int(x_2d.shape[0])
    assert B >= 1

    is_vec = bool(is_u2_or_u4 or w_packed.ndim == 5)
    m_tiles = m // 16
    k_groups = (n // 16) // group_size
    if is_vec:
        exp_shape = (m_tiles, k_groups, 7, 32, 2) if bpw_int == 175 else (m_tiles, k_groups, 4, 32, 4)
    else:
        exp_shape = (m_tiles, k_groups, 14, 32) if bpw_int == 175 else (m_tiles, k_groups, 16, 32)
    assert w_packed.shape == exp_shape, f"Expected weight shape {exp_shape}, got {w_packed.shape}"

    out_dt = x_rot.dtype if out_dtype is None else out_dtype

    # Champion single-pass Zero-Spill V5 path for 1.75 bpw (2 <= B <= 9):
    # - B=2..6 (or tiny m_tiles < 16): Quarter-Tile (4 rows/SG, tg1_mt2_rep1)
    # - B=7..9 (m_tiles >= 16):        2-Row Eighth-Tile (8 SGs/TG, only 2*B float regs -> avoids M4 spill cliff!)
    if 2 <= B <= 9 and bpw_int == 175 and (not is_vec) and lut_p1 is not None and lut_p2 is not None:
        p1_f16 = _prepare_lut(lut_p1)
        p2_f16 = _prepare_lut(lut_p2)
        assert p1_f16.shape == (8192, 2), f"Expected lut_p1 shape (8192, 2), got {p1_f16.shape}"
        assert p2_f16.shape == (16384, 2), f"Expected lut_p2 shape (16384, 2), got {p2_f16.shape}"
        if B >= 7 and m_tiles >= 16:
            kernel = _build_small_b_eighth_v5_175_kernel(B=B, math_mode=math_mode)
            out = kernel(
                inputs=[x_2d, w_packed, p1_f16, p2_f16, row_alpha],
                template=[("T_IN", x_2d.dtype), ("T_OUT", out_dt)],
                grid=(m_tiles * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(B, m)],
                output_dtypes=[out_dt],
            )[0]
            return out.reshape(*orig_shape[:-1], m)

        use_tg, mt_tg, rep = _qtile_175_schedule(m_tiles, k_groups, B)
        step_mt = mt_tg * rep
        num_tg_x = (m_tiles + step_mt - 1) // step_mt
        tg_x = 4 * mt_tg * 32
        kernel = _build_small_b_qtile_v5_175_kernel(
            B=B, use_tg_p1=use_tg, num_mt_per_tg=mt_tg, mt_rep=rep, math_mode=math_mode
        )
        out = kernel(
            inputs=[x_2d, w_packed, p1_f16, p2_f16, row_alpha],
            template=[("T_IN", x_2d.dtype), ("T_OUT", out_dt)],
            grid=(num_tg_x * tg_x, 1, 1),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[(B, m)],
            output_dtypes=[out_dt],
        )[0]
        return out.reshape(*orig_shape[:-1], m)

    # Champion single-pass Zero-Spill path for 2.00 bpw u4 lm_head (2 <= B <= 9):
    # - B == 6 (m_tiles >= 16): 2-Row Eighth-Tile (rep=1) eliminates the 5.88 -> 4.50 ms cliff!
    # - All other B in 2..9:    Quarter-Tile (tg1_mt1_rep4 for B>=4, tg1_mt2_rep2 for B<=3).
    if 2 <= B <= 9 and bpw_int == 200 and is_vec:
        lut_f16 = _prepare_lut(lut)
        if B == 6 and m_tiles >= 16:
            kernel = _build_small_b_eighth_200_u4_kernel(B=B, mt_rep=1, math_mode=math_mode)
            out = kernel(
                inputs=[x_2d, w_packed, lut_f16, row_alpha],
                template=[("T_IN", x_2d.dtype), ("T_OUT", out_dt)],
                grid=(m_tiles * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(B, m)],
                output_dtypes=[out_dt],
            )[0]
            return out.reshape(*orig_shape[:-1], m)

        mt_tg = 1 if B >= 4 else 2
        rep = 4 if mt_tg == 1 else 2
        if m_tiles < 16:
            mt_tg, rep = 1, 1
        step_mt = mt_tg * rep
        num_tg_x = (m_tiles + step_mt - 1) // step_mt
        tg_x = 4 * mt_tg * 32
        kernel = _build_small_b_qtile_200_u4_kernel(
            B=B, use_tg_lut=(m_tiles >= 16), num_mt_per_tg=mt_tg, mt_rep=rep, math_mode=math_mode
        )
        out = kernel(
            inputs=[x_2d, w_packed, lut_f16, row_alpha],
            template=[("T_IN", x_2d.dtype), ("T_OUT", out_dt)],
            grid=(num_tg_x * tg_x, 1, 1),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[(B, m)],
            output_dtypes=[out_dt],
        )[0]
        return out.reshape(*orig_shape[:-1], m)

    if B <= 4:
        b_tile = B
        grid_y = 1
    elif B == 6:
        b_tile = 3
        grid_y = 2
    else:
        b_tile = 4
        grid_y = (B + 3) // 4

    tg_x = 32 * num_sg

    if bpw_int == 175 and (not is_vec) and lut_p1 is not None and lut_p2 is not None:
        p1_f16 = _prepare_lut(lut_p1)
        p2_f16 = _prepare_lut(lut_p2)
        assert p1_f16.shape == (8192, 2), f"Expected lut_p1 shape (8192, 2), got {p1_f16.shape}"
        assert p2_f16.shape == (16384, 2), f"Expected lut_p2 shape (16384, 2), got {p2_f16.shape}"

        v5_mode = "mt_per_sg" if m_tiles >= 128 else "k_split"
        num_tg_x = (m_tiles + num_sg - 1) // num_sg if v5_mode == "mt_per_sg" else m_tiles
        kernel = _build_small_b_v5_hyb_175_kernel(
            b_tile=b_tile,
            num_sg=num_sg,
            mode=v5_mode,
            math_mode=math_mode,
        )
        out = kernel(
            inputs=[x_2d, w_packed, p1_f16, p2_f16, row_alpha],
            template=[("T_IN", x_2d.dtype), ("T_OUT", out_dt)],
            grid=(num_tg_x * tg_x, grid_y, 1),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[(B, m)],
            output_dtypes=[out_dt],
        )[0]
        return out.reshape(*orig_shape[:-1], m)

    lut_f16 = _prepare_lut(lut)
    kernel = _build_small_b_gemm_kernel(
        bpw_int=bpw_int,
        b_tile=b_tile,
        num_sg=num_sg,
        use_tg_lut=use_tg_lut,
        is_vec=is_vec,
        math_mode=math_mode,
    )
    out = kernel(
        inputs=[x_2d, w_packed, lut_f16, row_alpha],
        template=[("T_IN", x_2d.dtype), ("T_OUT", out_dt), ("T_ALPHA", row_alpha.dtype)],
        grid=(m_tiles * tg_x, grid_y, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(B, m)],
        output_dtypes=[out_dt],
    )[0]
    return out.reshape(*orig_shape[:-1], m)


# ==============================================================================
# 6. Fast Dense Unpack Kernels (for Prefill B > 4 / Non-512 K Fallback)
# ==============================================================================

@functools.lru_cache(maxsize=None)
def _build_unpack_soa_to_dense_kernel(bpw_int: int, is_vec: bool, math_mode: str):
    if bpw_int == 175 and not is_vec:
        body = """
    const size_t base = ((size_t)mt * k_groups + kg) * (14u * 32u) + lane;
    uint32_t u13 = w_soa[base + 13u * 32u];
    uint32_t s = u13 & 0xFFFu;
    uint32_t u0  = w_soa[base +  0u * 32u];
    uint32_t u1  = w_soa[base +  1u * 32u];
    uint32_t u2  = w_soa[base +  2u * 32u];
    uint32_t u3  = w_soa[base +  3u * 32u];
    uint32_t u4  = w_soa[base +  4u * 32u];
    uint32_t u5  = w_soa[base +  5u * 32u];
    uint32_t u6  = w_soa[base +  6u * 32u];
    cquant175_store_8rows<T_OUT>(u0, u1, u2, u3, u4, u5, u6, s, lut, dst_base, N_dim);
    uint32_t u7  = w_soa[base +  7u * 32u];
    uint32_t u8  = w_soa[base +  8u * 32u];
    uint32_t u9  = w_soa[base +  9u * 32u];
    uint32_t u10 = w_soa[base + 10u * 32u];
    uint32_t u11 = w_soa[base + 11u * 32u];
    uint32_t u12 = w_soa[base + 12u * 32u];
    cquant175_store_8rows<T_OUT>(u7, u8, u9, u10, u11, u12, u13, s, lut, dst_base + 8u * N_dim, N_dim);
"""
    elif bpw_int == 175 and is_vec:
        body = """
    const device uint2* w2 = reinterpret_cast<const device uint2*>(w_soa);
    const size_t base2 = ((size_t)mt * k_groups + kg) * (7u * 32u) + lane;
    uint2 p6 = w2[base2 + 6u * 32u];
    uint32_t s = p6.y & 0xFFFu;
    uint2 p0 = w2[base2 + 0u * 32u];
    uint2 p1 = w2[base2 + 1u * 32u];
    uint2 p2 = w2[base2 + 2u * 32u];
    uint2 p3 = w2[base2 + 3u * 32u];
    cquant175_store_8rows<T_OUT>(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, s, lut, dst_base, N_dim);
    uint2 p4 = w2[base2 + 4u * 32u];
    uint2 p5 = w2[base2 + 5u * 32u];
    cquant175_store_8rows<T_OUT>(p3.y, p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, s, lut, dst_base + 8u * N_dim, N_dim);
"""
    elif bpw_int == 200 and not is_vec:
        body = """
    const size_t base = ((size_t)mt * k_groups + kg) * (16u * 32u) + lane;
    uint32_t u15 = w_soa[base + 15u * 32u];
    uint32_t s = u15 & 0xFFFu;
    MLX_MTL_PRAGMA_UNROLL
    for (uint r = 0u; r < 15u; ++r) {
        cquant200_store_row<T_OUT>(w_soa[base + r * 32u], s, lut, dst_base + (size_t)r * N_dim);
    }
    cquant200_store_row<T_OUT>(u15, s, lut, dst_base + (size_t)15u * N_dim);
"""
    else:
        body = """
    const device uint4* w4 = reinterpret_cast<const device uint4*>(w_soa);
    const size_t base4 = ((size_t)mt * k_groups + kg) * (4u * 32u) + lane;
    uint4 q3 = w4[base4 + 3u * 32u];
    uint32_t s = q3.w & 0xFFFu;
    uint4 q0 = w4[base4 + 0u * 32u];
    cquant200_store_row<T_OUT>(q0.x, s, lut, dst_base + (size_t) 0u * N_dim);
    cquant200_store_row<T_OUT>(q0.y, s, lut, dst_base + (size_t) 1u * N_dim);
    cquant200_store_row<T_OUT>(q0.z, s, lut, dst_base + (size_t) 2u * N_dim);
    cquant200_store_row<T_OUT>(q0.w, s, lut, dst_base + (size_t) 3u * N_dim);
    uint4 q1 = w4[base4 + 1u * 32u];
    cquant200_store_row<T_OUT>(q1.x, s, lut, dst_base + (size_t) 4u * N_dim);
    cquant200_store_row<T_OUT>(q1.y, s, lut, dst_base + (size_t) 5u * N_dim);
    cquant200_store_row<T_OUT>(q1.z, s, lut, dst_base + (size_t) 6u * N_dim);
    cquant200_store_row<T_OUT>(q1.w, s, lut, dst_base + (size_t) 7u * N_dim);
    uint4 q2 = w4[base4 + 2u * 32u];
    cquant200_store_row<T_OUT>(q2.x, s, lut, dst_base + (size_t) 8u * N_dim);
    cquant200_store_row<T_OUT>(q2.y, s, lut, dst_base + (size_t) 9u * N_dim);
    cquant200_store_row<T_OUT>(q2.z, s, lut, dst_base + (size_t)10u * N_dim);
    cquant200_store_row<T_OUT>(q2.w, s, lut, dst_base + (size_t)11u * N_dim);
    cquant200_store_row<T_OUT>(q3.x, s, lut, dst_base + (size_t)12u * N_dim);
    cquant200_store_row<T_OUT>(q3.y, s, lut, dst_base + (size_t)13u * N_dim);
    cquant200_store_row<T_OUT>(q3.z, s, lut, dst_base + (size_t)14u * N_dim);
    cquant200_store_row<T_OUT>(q3.w, s, lut, dst_base + (size_t)15u * N_dim);
"""

    source = f"""
    const uint mt = threadgroup_position_in_grid.x;
    const uint kg = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint k_groups = uint(w_soa_shape[1]);
    const size_t N_dim = (size_t)k_groups * (32u * 16u);
    const uint kt = kg * 32u + lane;
    device T_OUT* dst_base = out + (size_t)(mt * 16u) * N_dim + (size_t)kt * 16u;
{body}
"""
    return mx.fast.metal_kernel(
        name=f"cquant_unpack_soa_dense_b{bpw_int}_vec{int(is_vec)}_{math_mode}",
        input_names=["w_soa", "lut"],
        output_names=["out"],
        source=source,
        header=_Coastline_DENSE_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


def cquant_unpack_soa_to_dense(
    w_packed: mx.array,
    lut: mx.array,
    m: int,
    n: int,
    bpw: float,
    *,
    group_size: int = 32,
    is_u2_or_u4: bool = False,
    out_dtype: mx.Dtype = mx.bfloat16,
    math_mode: str = "fast",
) -> mx.array:
    """Unpack repacked SoA (or uint2/uint4 vec) weights directly to dense `[m, n]` `out_dtype`."""
    bpw_int = _normalize_bpw(bpw)
    assert group_size == 32 and m % 16 == 0 and n % 512 == 0
    is_vec = bool(is_u2_or_u4 or w_packed.ndim == 5)
    m_tiles = m // 16
    k_groups = (n // 16) // group_size
    lut_f16 = _prepare_lut(lut)
    kernel = _build_unpack_soa_to_dense_kernel(bpw_int, is_vec, math_mode)
    return kernel(
        inputs=[w_packed, lut_f16],
        template=[("T_OUT", out_dtype)],
        grid=(m_tiles * 32, k_groups, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[out_dtype],
    )[0]


@functools.lru_cache(maxsize=None)
def _build_unpack_raw_to_dense_kernel(bpw_int: int, math_mode: str):
    if bpw_int == 175:
        body = """
    const device uint32_t* w32 = reinterpret_cast<const device uint32_t*>(w_raw) + (size_t)seq_id * 14u;
    uint32_t u13 = cquant_bswap32_d(w32[13]);
    uint32_t s = u13 & 0xFFFu;
    uint32_t u0  = cquant_bswap32_d(w32[0]);
    uint32_t u1  = cquant_bswap32_d(w32[1]);
    uint32_t u2  = cquant_bswap32_d(w32[2]);
    uint32_t u3  = cquant_bswap32_d(w32[3]);
    uint32_t u4  = cquant_bswap32_d(w32[4]);
    uint32_t u5  = cquant_bswap32_d(w32[5]);
    uint32_t u6  = cquant_bswap32_d(w32[6]);
    cquant175_store_8rows<T_OUT>(u0, u1, u2, u3, u4, u5, u6, s, lut, dst_base, N_dim);
    uint32_t u7  = cquant_bswap32_d(w32[7]);
    uint32_t u8  = cquant_bswap32_d(w32[8]);
    uint32_t u9  = cquant_bswap32_d(w32[9]);
    uint32_t u10 = cquant_bswap32_d(w32[10]);
    uint32_t u11 = cquant_bswap32_d(w32[11]);
    uint32_t u12 = cquant_bswap32_d(w32[12]);
    cquant175_store_8rows<T_OUT>(u7, u8, u9, u10, u11, u12, u13, s, lut, dst_base + 8u * N_dim, N_dim);
"""
    else:
        body = """
    const device uint32_t* w32 = reinterpret_cast<const device uint32_t*>(w_raw) + (size_t)seq_id * 16u;
    uint32_t u15 = cquant_bswap32_d(w32[15]);
    uint32_t s = u15 & 0xFFFu;
    MLX_MTL_PRAGMA_UNROLL
    for (uint r = 0u; r < 15u; ++r) {
        cquant200_store_row<T_OUT>(cquant_bswap32_d(w32[r]), s, lut, dst_base + (size_t)r * N_dim);
    }
    cquant200_store_row<T_OUT>(u15, s, lut, dst_base + (size_t)15u * N_dim);
"""

    source = f"""
    const uint seq_id = thread_position_in_grid.x;
    const uint num_seqs = uint(w_raw_shape[0]);
    if (seq_id >= num_seqs) {{
        return;
    }}
    const uint k_tiles = uint(K_TILES);
    const size_t N_dim = (size_t)k_tiles * 16u;
    const uint mt = seq_id / k_tiles;
    const uint kt = seq_id % k_tiles;
    device T_OUT* dst_base = out + (size_t)(mt * 16u) * N_dim + (size_t)kt * 16u;
{body}
"""
    return mx.fast.metal_kernel(
        name=f"cquant_unpack_raw_dense_b{bpw_int}_{math_mode}",
        input_names=["w_raw", "lut"],
        output_names=["out"],
        source=source,
        header=_Coastline_DENSE_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


def cquant_unpack_raw_to_dense(
    w_raw: mx.array,
    lut: mx.array,
    m: int,
    n: int,
    bpw: float,
    *,
    out_dtype: mx.Dtype = mx.bfloat16,
    math_mode: str = "fast",
) -> mx.array:
    """Unpack raw `[m*n//256, 56/64]` uint8 disk weights to dense `[m, n]` `out_dtype`."""
    bpw_int = _normalize_bpw(bpw)
    assert m % 16 == 0 and n % 16 == 0
    num_seqs = (m * n) // 256
    lut_f16 = _prepare_lut(lut)
    tg_x = 128
    num_tg = (num_seqs + tg_x - 1) // tg_x
    kernel = _build_unpack_raw_to_dense_kernel(bpw_int, math_mode)
    return kernel(
        inputs=[w_raw, lut_f16],
        template=[("T_OUT", out_dtype), ("K_TILES", n // 16)],
        grid=(num_tg * tg_x, 1, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[out_dtype],
    )[0]


@functools.lru_cache(maxsize=None)
def _build_unpack_soa_v5_to_dense_kernel(num_sg: int, math_mode: str):
    source = f"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_id = simdgroup_index_in_threadgroup;
    const uint m_tiles = uint(w_soa_shape[0]);
    const uint k_groups = uint(w_soa_shape[1]);

    threadgroup uint4 tg_p1_u4[2048];
    threadgroup half2* tg_p1 = reinterpret_cast<threadgroup half2*>(tg_p1_u4);
    const device uint4* p1_v4 = reinterpret_cast<const device uint4*>(lut_p1);
    for (uint i = tid; i < 2048u; i += {num_sg * 32}u) {{
        tg_p1_u4[i] = p1_v4[i];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint mt = threadgroup_position_in_grid.x * {num_sg}u + sg_id;
    if (mt >= m_tiles) {{
        return;
    }}

    const device half2* p2 = reinterpret_cast<const device half2*>(lut_p2);
    const size_t N_dim = (size_t)k_groups * (32u * 16u);
    device T_OUT* row_base = out + (size_t)mt * 16u * N_dim;

    const uint kc = threadgroup_position_in_grid.y;
    const uint base_k = k_groups / uint(K_CHUNKS);
    const uint rem_k  = k_groups % uint(K_CHUNKS);
    const uint kg_start = kc * base_k + min(kc, rem_k);
    const uint kg_end   = kg_start + base_k + (kc < rem_k ? 1u : 0u);

    for (uint kg = kg_start; kg < kg_end; ++kg) {{
        const uint kt = kg * 32u + lane;
        device T_OUT* dst_base = row_base + (size_t)kt * 16u;

        const size_t base = ((size_t)mt * k_groups + kg) * (14u * 32u) + lane;
        uint32_t u13 = w_soa[base + 13u * 32u];
        uint32_t s = u13 & 0xFFFu;
        uint32_t u0  = w_soa[base +  0u * 32u];
        uint32_t u1  = w_soa[base +  1u * 32u];
        uint32_t u2  = w_soa[base +  2u * 32u];
        uint32_t u3  = w_soa[base +  3u * 32u];
        uint32_t u4  = w_soa[base +  4u * 32u];
        uint32_t u5  = w_soa[base +  5u * 32u];
        uint32_t u6  = w_soa[base +  6u * 32u];
        cquant175_store_8rows_hyb<T_OUT>(u0, u1, u2, u3, u4, u5, u6, s, tg_p1, p2, dst_base, N_dim);
        uint32_t u7  = w_soa[base +  7u * 32u];
        uint32_t u8  = w_soa[base +  8u * 32u];
        uint32_t u9  = w_soa[base +  9u * 32u];
        uint32_t u10 = w_soa[base + 10u * 32u];
        uint32_t u11 = w_soa[base + 11u * 32u];
        uint32_t u12 = w_soa[base + 12u * 32u];
        cquant175_store_8rows_hyb<T_OUT>(u7, u8, u9, u10, u11, u12, u13, s, tg_p1, p2, dst_base + (size_t)8u * N_dim, N_dim);
    }}
"""
    return mx.fast.metal_kernel(
        name=f"cquant_unpack_soa_v5_dense_sg{num_sg}_{math_mode}",
        input_names=["w_soa", "lut_p1", "lut_p2"],
        output_names=["out"],
        source=source,
        header=_Coastline_DENSE_HEADER,
        ensure_row_contiguous=True,
        compile_options=_compile_opts(math_mode),
    )


def cquant_unpack_soa_v5_to_dense(
    w_soa: mx.array,
    lut_p1: mx.array,
    lut_p2: mx.array,
    m: int,
    n: int,
    *,
    out_dtype: mx.Dtype = mx.bfloat16,
    num_sg: int = 6,
    math_mode: str = "fast",
) -> mx.array:
    """Ultra-fast V5 `HYB-Paired` dense unpack for 1.75 bpw 4D SoA weights (`pp512` prefill).

    Uses cooperative 32 KB threadgroup SRAM for `lut_p1[8192, 2]` + 64 KB L1 for
    `lut_p2[16384, 2]`, `MT-per-SG` scheduling (`num_sg=6`), 4 `half2` lookups per
    8-weight half-row (HALF the lookups of legacy unpack), and 128-bit vectorized stores
    (`2 x uint4` per 16-element row for `bfloat16`/`float16`, `4 x float4` for `float32`).
    """
    assert m % 16 == 0 and n % 512 == 0, f"V5 dense unpack requires m%16==0 and n%512==0, got ({m}, {n})"
    assert num_sg >= 1, f"Expected num_sg >= 1, got {num_sg}"
    assert w_soa.dtype == mx.uint32, f"Expected uint32 4D SoA weights, got {w_soa.dtype}"

    m_tiles = m // 16
    k_groups = n // 512
    exp_shape = (m_tiles, k_groups, 14, 32)
    assert w_soa.shape == exp_shape, f"Expected 4D w_soa shape {exp_shape}, got {w_soa.shape}"

    p1_f16 = _prepare_lut(lut_p1)
    p2_f16 = _prepare_lut(lut_p2)
    assert p1_f16.shape == (8192, 2), f"Expected lut_p1 shape (8192, 2), got {p1_f16.shape}"
    assert p2_f16.shape == (16384, 2), f"Expected lut_p2 shape (16384, 2), got {p2_f16.shape}"

    tg_x = 32 * num_sg
    num_tg_x = (m_tiles + num_sg - 1) // num_sg
    if num_tg_x >= 80 or k_groups <= 1:
        k_chunks = 1
    else:
        target = (80 + num_tg_x - 1) // num_tg_x
        max_chunks = k_groups if num_tg_x <= 4 else max(1, k_groups // 2)
        k_chunks = max(1, min(target, max_chunks))

    kernel = _build_unpack_soa_v5_to_dense_kernel(num_sg=num_sg, math_mode=math_mode)
    return kernel(
        inputs=[w_soa, p1_f16, p2_f16],
        template=[("T_OUT", out_dtype), ("K_CHUNKS", k_chunks)],
        grid=(num_tg_x * tg_x, k_chunks, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[out_dtype],
    )[0]


def _cquant_dense_matmul_rot(
    x_2d: mx.array,
    w_packed: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
    *,
    group_size: int = 32,
    is_u2_or_u4: bool = False,
    lut_p1: Optional[mx.array] = None,
    lut_p2: Optional[mx.array] = None,
    out_dtype: mx.Dtype,
    math_mode: str = "fast",
) -> mx.array:
    """Prefill / fallback path: unpack Q `[m, n]`, `mx.matmul(x_2d, Q.T)`, FP32 `row_alpha`."""
    bpw_int = _normalize_bpw(bpw)
    is_raw = w_packed.dtype == mx.uint8
    is_vec = (not is_raw) and bool(is_u2_or_u4 or w_packed.ndim == 5)
    k_aligned_soa = (group_size == 32) and ((n % 512) == 0)

    if out_dtype == mx.float32:
        mm_dtype = mx.float32
    else:
        mm_dtype = x_2d.dtype if x_2d.dtype in (mx.bfloat16, mx.float16, mx.float32) else mx.float32

    if is_raw:
        try:
            from coastline_mlx.kernels.decode import unpack_cquant_to_dense_mlx  # type: ignore

            q_mat = unpack_cquant_to_dense_mlx(
                w_packed, _prepare_lut(lut), m, n, bpw, out_dtype=mm_dtype, repacked_soa=False, group_size=group_size
            )
        except Exception:
            q_mat = cquant_unpack_raw_to_dense(w_packed, lut, m, n, bpw, out_dtype=mm_dtype, math_mode=math_mode)
    elif (
        bpw_int == 175
        and (not is_vec)
        and k_aligned_soa
        and lut_p1 is not None
        and lut_p2 is not None
    ):
        # Empirically fastest on real 64-layer 27B pp512 (2 x uint4 128-bit stores + half LUT lookups)
        q_mat = cquant_unpack_soa_v5_to_dense(
            w_packed,
            lut_p1,
            lut_p2,
            m,
            n,
            out_dtype=mm_dtype,
            math_mode=math_mode,
        )
    elif k_aligned_soa:
        q_mat = cquant_unpack_soa_to_dense(
            w_packed, lut, m, n, bpw,
            group_size=group_size,
            is_u2_or_u4=is_vec,
            out_dtype=mm_dtype,
            math_mode=math_mode,
        )
    else:
        from coastline_mlx.kernels.decode import unpack_cquant_to_dense_mlx  # type: ignore

        q_mat = unpack_cquant_to_dense_mlx(
            w_packed, _prepare_lut(lut), m, n, bpw, out_dtype=mm_dtype, repacked_soa=True, group_size=group_size
        )
    y_raw = mx.matmul(x_2d.astype(mm_dtype), q_mat.T)
    y_rot = (y_raw.astype(mx.float32) * row_alpha.astype(mx.float32)).astype(out_dtype)
    return y_rot


# ==============================================================================
# 7. Clean Unified Entry Point (`cquant_linear_rot`)
# ==============================================================================

def _v5_175_dispatch_params(m: int, n: int) -> Tuple[str, int]:
    """Return profiled M4 Max cold-DRAM wave-quantization optimal `(mode, num_sg)`."""
    if m <= 64:
        return ("k_split", 5)
    if m == 5120 and n == 17408:
        return ("k_split", 8)
    if m == 17408 and n == 5120:
        return ("mt_per_sg", 6)
    if m <= 2048:
        return ("mt_per_sg", 4)
    # Covers (5120, 6144), (6144, 5120), (10240, 5120), (12288, 5120), and all other m > 2048
    return ("mt_per_sg", 5)


def cquant_linear_rot(
    x_rot: mx.array,
    w_packed: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
    *,
    variant: str = "auto",
    group_size: int = 32,
    is_repacked: Optional[bool] = None,
    is_u2_or_u4: bool = False,
    lut_p1: Optional[mx.array] = None,
    lut_p2: Optional[mx.array] = None,
    out_dtype: Optional[mx.Dtype] = None,
    num_sg: Optional[int] = None,
    m_tiles_per_tg: Optional[int] = None,
    split_k: Optional[int] = None,
    use_tg_lut: Optional[bool] = None,
    math_mode: str = "fast",
) -> mx.array:
    """Unified Coastline rotated linear projection: `y_rot = (x_rot @ Q.T) * row_alpha`.

    Automatically selects the fastest path based on batch size `B`, weight layout
    (`uint8` raw vs `uint32` SoA vs `uint2`/`uint4` vectorized), paired LUT availability,
    and profiled M4 Max dispatch rules:
      - `B == 1`:     V5 `HYB-Paired` Metal GEMV when paired LUTs are available (or `v1`..`v4`).
      - `2 <= B <= 8`: Weight-stationary fused `cquant_gemm_small_b` (0-TG L1-LUT path for max occupancy).
      - `B > 8`:      Fast V5 `HYB-Paired` 128-bit dense unpack + `mx.matmul` + FP32 `row_alpha`.
    """
    bpw_int = _normalize_bpw(bpw)
    orig_shape = x_rot.shape
    assert orig_shape[-1] == n, f"Expected x_rot.shape[-1]=={n}, got {orig_shape}"
    x_2d = x_rot.reshape(-1, n)
    B = int(x_2d.shape[0])
    out_dt = x_rot.dtype if out_dtype is None else out_dtype

    is_raw = (w_packed.dtype == mx.uint8) if is_repacked is None else (not bool(is_repacked))
    is_vec = (not is_raw) and bool(is_u2_or_u4 or w_packed.ndim == 5)
    k_aligned_soa = (group_size == 32) and (n % (16 * group_size) == 0)

    if variant == "dense":
        y = _cquant_dense_matmul_rot(
            x_2d, w_packed, lut, row_alpha, m, n, bpw,
            group_size=group_size,
            is_u2_or_u4=is_vec,
            lut_p1=lut_p1,
            lut_p2=lut_p2,
            out_dtype=out_dt,
            math_mode=math_mode,
        )
        return y.reshape(*orig_shape[:-1], m)

    if variant == "small_b":
        return cquant_gemm_small_b(
            x_rot, w_packed, lut, row_alpha, m, n, bpw,
            group_size=group_size,
            is_u2_or_u4=is_vec,
            lut_p1=lut_p1,
            lut_p2=lut_p2,
            num_sg=4 if num_sg is None else num_sg,
            use_tg_lut=False if use_tg_lut is None else use_tg_lut,
            out_dtype=out_dt,
            math_mode=math_mode,
        )

    # Non-B==1 auto dispatch
    if B > 1:
        if (not is_raw) and k_aligned_soa and B <= 9 and variant == "auto":
            # Uses zero-spill single-pass Quarter-Tile V5 HYB-Paired (1.75 bpw) or Quarter-Tile u4 (2.00 bpw)
            return cquant_gemm_small_b(
                x_rot, w_packed, lut, row_alpha, m, n, bpw,
                group_size=group_size,
                is_u2_or_u4=is_vec,
                lut_p1=lut_p1,
                lut_p2=lut_p2,
                num_sg=4 if num_sg is None else num_sg,
                use_tg_lut=False if use_tg_lut is None else use_tg_lut,
                out_dtype=out_dt,
                math_mode=math_mode,
            )
        y = _cquant_dense_matmul_rot(
            x_2d, w_packed, lut, row_alpha, m, n, bpw,
            group_size=group_size,
            is_u2_or_u4=is_vec,
            lut_p1=lut_p1,
            lut_p2=lut_p2,
            out_dtype=out_dt,
            math_mode=math_mode,
        )
        return y.reshape(*orig_shape[:-1], m)

    # B == 1 decode GEMV dispatch
    if is_raw or variant == "v1":
        return cquant_gemv_v1_raw(
            x_rot, w_packed, lut, row_alpha, m, n, bpw,
            num_sg=4 if num_sg is None else num_sg,
            use_tg_lut=True if use_tg_lut is None else use_tg_lut,
            out_dtype=out_dt,
            math_mode=math_mode,
        )

    if not k_aligned_soa:
        y = _cquant_dense_matmul_rot(
            x_2d, w_packed, lut, row_alpha, m, n, bpw,
            group_size=group_size,
            is_u2_or_u4=is_vec,
            lut_p1=lut_p1,
            lut_p2=lut_p2,
            out_dtype=out_dt,
            math_mode=math_mode,
        )
        return y.reshape(*orig_shape[:-1], m)

    # V5 HYB-Paired champion path (auto when paired LUTs are supplied, or explicit variant="v5")
    if variant in ("auto", "v5"):
        if bpw_int == 175 and (not is_vec):
            if lut_p1 is not None and lut_p2 is not None:
                p1_use, p2_use = lut_p1, lut_p2
            elif variant == "v5":
                p1_use, p2_use = build_paired_luts_175(lut)
            else:
                p1_use, p2_use = None, None
            if p1_use is not None and p2_use is not None:
                v5_mode, default_v5_sg = _v5_175_dispatch_params(m, n)
                v5_sg = default_v5_sg if num_sg is None else int(num_sg)
                return cquant_gemv_v5_hyb_175(
                    x_rot, w_packed, p1_use, p2_use, row_alpha, m, n,
                    num_sg=v5_sg,
                    mode=v5_mode,
                    out_dtype=out_dt,
                    math_mode=math_mode,
                )
        elif bpw_int == 200:
            if variant == "auto" and is_vec and num_sg is None and m_tiles_per_tg is None and split_k is None:
                # Empirically fastest on real M4 Max lm_head [248320, 5120]: V4 u4 with 8 KB TG LUT (2.71 ms)
                return cquant_gemv_v4_vec(
                    x_rot, w_packed, lut, row_alpha, m, n, bpw,
                    group_size=group_size,
                    num_sg=4,
                    m_tiles_per_tg=2,
                    split_k=1,
                    use_tg_lut=True,
                    out_dtype=out_dt,
                    math_mode=math_mode,
                )
            p2_use = lut_p2 if lut_p2 is not None else (build_paired_lut_200(lut) if variant == "v5" else None)
            if p2_use is not None:
                return cquant_gemv_v5_hyb_200(
                    x_rot, w_packed, lut, p2_use, row_alpha, m, n,
                    num_sg=4 if num_sg is None else int(num_sg),
                    is_u4=is_vec,
                    out_dtype=out_dt,
                    math_mode=math_mode,
                )
        if variant == "v5":
            raise ValueError(
                f"variant='v5' requires 4D SoA weights for 1.75 bpw (got is_vec={is_vec}) "
                f"or 4D/u4 weights for 2.00 bpw"
            )

    default_key = (m, n, bpw_int)
    fallback_key = "default_175" if bpw_int == 175 else "default_200"
    cfg = DEFAULT_GEMV_CONFIG.get(default_key, DEFAULT_GEMV_CONFIG[fallback_key])

    eff_variant = variant if variant != "auto" else ("v4" if is_vec else cfg["variant"])
    eff_num_sg = int(cfg["num_sg"] if num_sg is None else num_sg)
    eff_mt = int(cfg["m_tiles_per_tg"] if m_tiles_per_tg is None else m_tiles_per_tg)
    eff_sk = int(cfg["split_k"] if split_k is None else split_k)
    eff_tg = bool(cfg.get("use_tg_lut", False) if use_tg_lut is None else use_tg_lut)

    # 5D u2/u4 weights: route explicit v2/v3 cleanly through vectorized v4 with matching LUT placement
    if is_vec and eff_variant in ("v2", "v3"):
        return cquant_gemv_v4_vec(
            x_rot, w_packed, lut, row_alpha, m, n, bpw,
            group_size=group_size,
            num_sg=eff_num_sg,
            m_tiles_per_tg=eff_mt,
            split_k=eff_sk,
            use_tg_lut=(eff_variant == "v2"),
            out_dtype=out_dt,
            math_mode=math_mode,
        )

    if eff_variant == "v2":
        return cquant_gemv_v2_soa_tg(
            x_rot, w_packed, lut, row_alpha, m, n, bpw,
            group_size=group_size,
            num_sg=eff_num_sg,
            m_tiles_per_tg=eff_mt,
            split_k=eff_sk,
            out_dtype=out_dt,
            math_mode=math_mode,
        )
    if eff_variant == "v3":
        return cquant_gemv_v3_soa_l1(
            x_rot, w_packed, lut, row_alpha, m, n, bpw,
            group_size=group_size,
            num_sg=eff_num_sg,
            m_tiles_per_tg=eff_mt,
            split_k=eff_sk,
            out_dtype=out_dt,
            math_mode=math_mode,
        )
    if eff_variant == "v4":
        return cquant_gemv_v4_vec(
            x_rot, w_packed, lut, row_alpha, m, n, bpw,
            group_size=group_size,
            num_sg=eff_num_sg,
            m_tiles_per_tg=eff_mt,
            split_k=eff_sk,
            use_tg_lut=eff_tg,
            out_dtype=out_dt,
            math_mode=math_mode,
        )
    raise ValueError(
        f"Unknown Coastline GEMV variant={variant!r}; expected 'auto', 'v1', 'v2', 'v3', 'v4', 'v5', 'small_b', or 'dense'"
    )


__all__ = [
    "DEFAULT_GEMV_CONFIG",
    "build_paired_luts_175",
    "build_paired_lut_200",
    "cquant_gemv_v1_raw",
    "cquant_gemv_v2_soa_tg",
    "cquant_gemv_v3_soa_l1",
    "cquant_gemv_v4_vec",
    "cquant_gemv_v5_hyb_175",
    "cquant_dual_gemv_v5_hyb_175",
    "cquant_gemv_v5_hyb_200",
    "cquant_dual_gemv_175",
    "cquant_dual_gemm_small_b_175",
    "cquant_gemm_small_b",
    "cquant_lm_head_shortlist_gemv",
    "shortlist_argmax_and_confidence",
    "cquant_shortlist_argmax_conf",
    "cquant_unpack_soa_v5_to_dense",
    "cquant_unpack_soa_to_dense",
    "cquant_unpack_raw_to_dense",
    "cquant_linear_rot",
]
