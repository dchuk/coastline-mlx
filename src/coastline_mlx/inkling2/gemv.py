"""Zero-padding variable-rate (0.75-3.00 bpw) Metal GEMV, unpack & embedding kernels for Coastline Inkling-2-Mini.

Hardware design (Apple M4 Max `applegpu_g16s`, 40 cores, 32 KB TG SRAM/core):
  - All 9 rates have an exact 4-weight quad period Q(r) in {3, 4, 5, 6, 7, 8, 9, 10, 12} bits/quad
    (24..96 bytes per 256-weight circular block, always a multiple of 8 bytes).
  - 100% 32-bit bit-extraction path (zero 64-bit variable shifts):
      * 3.00 bpw (rate 8): direct 3-byte/lane + 1 simd_shuffle (compile-time constant shifts)
      * 2.00 bpw (rate 5): direct 2-byte/lane + 1 simd_shuffle (compile-time constant shifts)
      * 1.00 bpw (rate 1): direct 1-byte/lane + 2 simd_shuffles (compile-time constant shifts)
      * 0.75/1.25/1.50/1.75/2.25/2.50 bpw: coalesced 32-bit load + 2 shuffles + 32-bit funnel shift
  - Bit-identical 2-way interleaved `float2 acc0, acc1` FMA accumulation order for BOTH `B = 1`
    and multi-row `B = 2..6` so speculative verification matches single-token decode to 0 ULP.
  - Fused 4-in-1 `qkvg` dense launch and fused 2-in-1 `gate_up` MoE launch minimize serial GPU barriers.
"""

from __future__ import annotations

import functools
from typing import Tuple

import mlx.core as mx
import numpy as np

from coastline_mlx.inkling2.basis import BASIS_METAL_HEADER

# Canonical sorted rate table (rate_id 0..8)
CANONICAL_RATES: Tuple[float, ...] = (0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 3.00)
QUAD_BITS: Tuple[int, ...] = (3, 4, 5, 6, 7, 8, 9, 10, 12)
BYTES_PER_BLOCK: Tuple[int, ...] = (24, 32, 40, 48, 56, 64, 72, 80, 96)

# Checkpoint storage rate-code ordering (append-only v1/v2 format)
FILE_RATE_CODES: Tuple[float, ...] = (1.25, 1.50, 1.75, 2.00, 3.00, 0.75, 1.00, 2.25, 2.50)
FILE_CODE_TO_RATE_ID: Tuple[int, ...] = tuple(
    CANONICAL_RATES.index(r) for r in FILE_RATE_CODES
)


def bpw_to_rate_id(bpw: float) -> int:
    k = round(float(bpw), 2)
    if k not in CANONICAL_RATES:
        raise ValueError(f"Unsupported variable rate {bpw}; expected one of {CANONICAL_RATES}")
    return CANONICAL_RATES.index(k)


def build_expert_arena_index(
    file_rate_codes: np.ndarray,
    m: int,
    n: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Convert checkpoint per-expert rate codes -> (expert_byte_offsets uint32, rate_ids uint8, total_bytes)."""
    n_blocks = (int(m) * int(n)) // 256
    codes = np.asarray(file_rate_codes, dtype=np.int64).reshape(-1)
    n_exp = int(codes.shape[0])
    rate_ids = np.empty(n_exp, dtype=np.uint8)
    offsets = np.empty(n_exp, dtype=np.uint32)
    off = 0
    for e in range(n_exp):
        rid = FILE_CODE_TO_RATE_ID[int(codes[e])]
        rate_ids[e] = rid
        offsets[e] = off
        off += n_blocks * BYTES_PER_BLOCK[rid]
    return offsets, rate_ids, off


# ---------------------------------------------------------------------------
# Shared Metal Header: Pure 32-Bit O(1) Parallel 9-Rate Block Decoder
# ---------------------------------------------------------------------------

VAR_DECODE_METAL_HEADER = r"""
constant uint VAR_RATE_U32[9] = {6u, 8u, 10u, 12u, 14u, 16u, 18u, 20u, 24u};

static inline uint bswap32(uint v) {
    return ((v & 0x000000FFu) << 24) |
           ((v & 0x0000FF00u) << 8)  |
           ((v & 0x00FF0000u) >> 8)  |
           ((v & 0xFF000000u) >> 24);
}

// Compile-time rate traits for rate_id in 0..8
template <uint RATE_ID> struct RateTraits;
template <> struct RateTraits<0u> { enum : uint { Q = 3u,  B0 = 1u }; }; // 0.75 bpw (24B)
template <> struct RateTraits<1u> { enum : uint { Q = 4u,  B0 = 1u }; }; // 1.00 bpw (32B)
template <> struct RateTraits<2u> { enum : uint { Q = 5u,  B0 = 2u }; }; // 1.25 bpw (40B)
template <> struct RateTraits<3u> { enum : uint { Q = 6u,  B0 = 2u }; }; // 1.50 bpw (48B)
template <> struct RateTraits<4u> { enum : uint { Q = 7u,  B0 = 2u }; }; // 1.75 bpw (56B)
template <> struct RateTraits<5u> { enum : uint { Q = 8u,  B0 = 2u }; }; // 2.00 bpw (64B)
template <> struct RateTraits<6u> { enum : uint { Q = 9u,  B0 = 3u }; }; // 2.25 bpw (72B)
template <> struct RateTraits<7u> { enum : uint { Q = 10u, B0 = 3u }; }; // 2.50 bpw (80B)
template <> struct RateTraits<8u> { enum : uint { Q = 12u, B0 = 3u }; }; // 3.00 bpw (96B)

struct LaneBitMap {
    ushort word0;
    ushort word1;
    uint lsh;
    uint rsh_lo;
    uint mask_lo;
};

template <uint RATE_ID>
static inline LaneBitMap make_lane_bitmap(uint lane) {
    constexpr uint Q = RateTraits<RATE_ID>::Q;
    constexpr uint B0 = RateTraits<RATE_ID>::B0;
    constexpr uint BL = 2u * Q;
    constexpr uint TOTAL = 64u * Q;
    constexpr uint N_U32 = 2u * Q;
    uint start_bit = (lane * BL + TOTAL - (12u - B0)) % TOTAL;
    uint w0 = start_bit >> 5;
    uint w1 = (w0 + 1u == N_U32) ? 0u : (w0 + 1u);
    uint bit_off = start_bit & 31u;
    return LaneBitMap{
        ushort(w0),
        ushort(w1),
        bit_off,
        (32u - bit_off) & 31u,
        (bit_off == 0u) ? 0u : 0xFFFFFFFFu
    };
}

// Pure 32-bit decode of 8 12-bit codebook indices for `lane` from one 256-weight circular block.
template <uint RATE_ID>
static inline void decode_block_8idx(
    const device uint* blk_u32,
    uint lane,
    LaneBitMap bm,
    thread uint* idx)
{
    if (RATE_ID == 8u) {
        // 3.00 bpw (96 B = 3 B/lane): zero 64-bit math, zero variable shifts!
        const device uchar* p = reinterpret_cast<const device uchar*>(blk_u32) + lane * 3u;
        uint u = (uint(p[0]) << 16) | (uint(p[1]) << 8) | uint(p[2]);
        uint up = metal::simd_shuffle(u, ushort((lane + 31u) & 31u));
        idx[0] = ((up & 0x1FFu) << 3) | (u >> 21);
        idx[1] = ((up & 0x3Fu)  << 6) | ((u >> 18) & 0x3Fu);
        idx[2] = ((up & 0x7u)   << 9) | ((u >> 15) & 0x1FFu);
        idx[3] = (u >> 12) & 0xFFFu;
        idx[4] = (u >>  9) & 0xFFFu;
        idx[5] = (u >>  6) & 0xFFFu;
        idx[6] = (u >>  3) & 0xFFFu;
        idx[7] =  u        & 0xFFFu;
        return;
    }
    if (RATE_ID == 5u) {
        // 2.00 bpw (64 B = 2 B/lane): 1 coalesced ushort load + 1 shuffle!
        const device uchar* p = reinterpret_cast<const device uchar*>(blk_u32) + lane * 2u;
        uint u = (uint(p[0]) << 8) | uint(p[1]);
        uint up = metal::simd_shuffle(u, ushort((lane + 31u) & 31u));
        uint w26 = ((up & 0x3FFu) << 16) | u;
        idx[0] = (w26 >> 14) & 0xFFFu;
        idx[1] = (w26 >> 12) & 0xFFFu;
        idx[2] = (w26 >> 10) & 0xFFFu;
        idx[3] = (w26 >>  8) & 0xFFFu;
        idx[4] = (w26 >>  6) & 0xFFFu;
        idx[5] = (w26 >>  4) & 0xFFFu;
        idx[6] = (w26 >>  2) & 0xFFFu;
        idx[7] =  w26        & 0xFFFu;
        return;
    }
    if (RATE_ID == 1u) {
        // 1.00 bpw (32 B = 1 B/lane): 1 coalesced uchar load + 2 shuffles!
        const device uchar* p = reinterpret_cast<const device uchar*>(blk_u32);
        uint u = uint(p[lane]);
        uint u1 = metal::simd_shuffle(u, ushort((lane + 31u) & 31u));
        uint u2 = metal::simd_shuffle(u, ushort((lane + 30u) & 31u));
        uint w19 = ((u2 & 0x7u) << 16) | (u1 << 8) | u;
        idx[0] = (w19 >> 7) & 0xFFFu;
        idx[1] = (w19 >> 6) & 0xFFFu;
        idx[2] = (w19 >> 5) & 0xFFFu;
        idx[3] = (w19 >> 4) & 0xFFFu;
        idx[4] = (w19 >> 3) & 0xFFFu;
        idx[5] = (w19 >> 2) & 0xFFFu;
        idx[6] = (w19 >> 1) & 0xFFFu;
        idx[7] =  w19       & 0xFFFu;
        return;
    }

    // All fractional rates (0.75, 1.25, 1.50, 1.75, 2.25, 2.50): W <= 29 -> 100% 32-bit funnel shift!
    constexpr uint Q = RateTraits<RATE_ID>::Q;
    constexpr uint B0 = RateTraits<RATE_ID>::B0;
    constexpr uint N_U32 = 2u * Q;
    constexpr uint W = (12u - B0) + 2u * Q;
    uint w_be = (lane < N_U32) ? bswap32(blk_u32[lane]) : 0u;
    uint hi = metal::simd_shuffle(w_be, bm.word0);
    uint lo = metal::simd_shuffle(w_be, bm.word1);
    uint win = ((hi << bm.lsh) | ((lo >> bm.rsh_lo) & bm.mask_lo)) >> (32u - W);

    if (RATE_ID == 0u) {
        idx[0] = (win >> 5) & 0xFFFu;
        idx[1] = (win >> 4) & 0xFFFu;
        idx[2] = (win >> 3) & 0xFFFu;
        idx[3] = (idx[2] * 2517u + 1365u) & 0xFFFu;
        idx[4] = (win >> 2) & 0xFFFu;
        idx[5] = (win >> 1) & 0xFFFu;
        idx[6] =  win       & 0xFFFu;
        idx[7] = (idx[6] * 2517u + 1365u) & 0xFFFu;
    } else if (RATE_ID == 2u) {
        idx[0] = (win >> 8) & 0xFFFu;
        idx[1] = (win >> 7) & 0xFFFu;
        idx[2] = (win >> 6) & 0xFFFu;
        idx[3] = (win >> 5) & 0xFFFu;
        idx[4] = (win >> 3) & 0xFFFu;
        idx[5] = (win >> 2) & 0xFFFu;
        idx[6] = (win >> 1) & 0xFFFu;
        idx[7] =  win       & 0xFFFu;
    } else if (RATE_ID == 3u) {
        idx[0] = (win >> 10) & 0xFFFu;
        idx[1] = (win >>  9) & 0xFFFu;
        idx[2] = (win >>  7) & 0xFFFu;
        idx[3] = (win >>  6) & 0xFFFu;
        idx[4] = (win >>  4) & 0xFFFu;
        idx[5] = (win >>  3) & 0xFFFu;
        idx[6] = (win >>  1) & 0xFFFu;
        idx[7] =  win        & 0xFFFu;
    } else if (RATE_ID == 4u) {
        idx[0] = (win >> 12) & 0xFFFu;
        idx[1] = (win >> 10) & 0xFFFu;
        idx[2] = (win >>  8) & 0xFFFu;
        idx[3] = (win >>  7) & 0xFFFu;
        idx[4] = (win >>  5) & 0xFFFu;
        idx[5] = (win >>  3) & 0xFFFu;
        idx[6] = (win >>  1) & 0xFFFu;
        idx[7] =  win        & 0xFFFu;
    } else if (RATE_ID == 6u) {
        idx[0] = (win >> 15) & 0xFFFu;
        idx[1] = (win >> 13) & 0xFFFu;
        idx[2] = (win >> 11) & 0xFFFu;
        idx[3] = (win >>  9) & 0xFFFu;
        idx[4] = (win >>  6) & 0xFFFu;
        idx[5] = (win >>  4) & 0xFFFu;
        idx[6] = (win >>  2) & 0xFFFu;
        idx[7] =  win        & 0xFFFu;
    } else {
        idx[0] = (win >> 17) & 0xFFFu;
        idx[1] = (win >> 15) & 0xFFFu;
        idx[2] = (win >> 12) & 0xFFFu;
        idx[3] = (win >> 10) & 0xFFFu;
        idx[4] = (win >>  7) & 0xFFFu;
        idx[5] = (win >>  5) & 0xFFFu;
        idx[6] = (win >>  2) & 0xFFFu;
        idx[7] =  win        & 0xFFFu;
    }
}

// Single-row (B=1) variable-rate tile K-loop using 8 KB TG SRAM codebook (0 B tg_x)
template <uint RATE_ID>
static inline float var_tg8k_kloop_b1(
    const device uint* tile_u32_base,
    uint kt,
    uint lane,
    uint local_c0,
    const threadgroup half* tg_lut,
    const device float* x_row)
{
    constexpr uint N_U32 = 2u * RateTraits<RATE_ID>::Q;
    LaneBitMap bm = make_lane_bitmap<RATE_ID>(lane);
    float2 acc0 = float2(0.0f);
    float2 acc1 = float2(0.0f);
    const device uint* bp = tile_u32_base;
    const device float* xp = x_row + local_c0;
    for (uint k_t = 0u; k_t < kt; ++k_t) {
        uint idx[8];
        decode_block_8idx<RATE_ID>(bp, lane, bm, idx);
        float4 xv0 = *reinterpret_cast<const device float4*>(xp);
        float4 xv1 = *reinterpret_cast<const device float4*>(xp + 4u);
        acc0 = metal::fma(float2(float(tg_lut[idx[0]]), float(tg_lut[idx[1]])), xv0.xy, acc0);
        acc1 = metal::fma(float2(float(tg_lut[idx[2]]), float(tg_lut[idx[3]])), xv0.zw, acc1);
        acc0 = metal::fma(float2(float(tg_lut[idx[4]]), float(tg_lut[idx[5]])), xv1.xy, acc0);
        acc1 = metal::fma(float2(float(tg_lut[idx[6]]), float(tg_lut[idx[7]])), xv1.zw, acc1);
        bp += N_U32;
        xp += 16u;
    }
    float2 s2 = acc0 + acc1;
    float s = s2.x + s2.y;
    return s + metal::simd_shuffle_xor(s, ushort(1));
}

// Zero-spill multi-row (n_rt <= 6) variable-rate tile K-loop: scalar registers only, BIT-IDENTICAL float2 FMA order vs b1!
template <uint RATE_ID>
static inline void var_tg8k_kloop_b2(
    const device uint* tile_u32_base,
    uint kt,
    uint lane,
    uint local_c0,
    const threadgroup half* tg_lut,
    const device float* x0,
    const device float* x1,
    thread float& s0_out,
    thread float& s1_out)
{
    constexpr uint N_U32 = 2u * RateTraits<RATE_ID>::Q;
    LaneBitMap bm = make_lane_bitmap<RATE_ID>(lane);
    float2 a0_0 = float2(0.0f), a1_0 = float2(0.0f);
    float2 a0_1 = float2(0.0f), a1_1 = float2(0.0f);
    const device uint* bp = tile_u32_base;
    const device float* p0 = x0 + local_c0;
    const device float* p1 = x1 + local_c0;
    for (uint k_t = 0u; k_t < kt; ++k_t) {
        uint idx[8];
        decode_block_8idx<RATE_ID>(bp, lane, bm, idx);
        float2 w01 = float2(float(tg_lut[idx[0]]), float(tg_lut[idx[1]]));
        float2 w23 = float2(float(tg_lut[idx[2]]), float(tg_lut[idx[3]]));
        float2 w45 = float2(float(tg_lut[idx[4]]), float(tg_lut[idx[5]]));
        float2 w67 = float2(float(tg_lut[idx[6]]), float(tg_lut[idx[7]]));
        float4 v0a = *reinterpret_cast<const device float4*>(p0);
        float4 v0b = *reinterpret_cast<const device float4*>(p0 + 4u);
        a0_0 = metal::fma(w01, v0a.xy, a0_0); a1_0 = metal::fma(w23, v0a.zw, a1_0);
        a0_0 = metal::fma(w45, v0b.xy, a0_0); a1_0 = metal::fma(w67, v0b.zw, a1_0);
        float4 v1a = *reinterpret_cast<const device float4*>(p1);
        float4 v1b = *reinterpret_cast<const device float4*>(p1 + 4u);
        a0_1 = metal::fma(w01, v1a.xy, a0_1); a1_1 = metal::fma(w23, v1a.zw, a1_1);
        a0_1 = metal::fma(w45, v1b.xy, a0_1); a1_1 = metal::fma(w67, v1b.zw, a1_1);
        bp += N_U32;
        p0 += 16u;
        p1 += 16u;
    }
    float2 r0 = a0_0 + a1_0; float f0 = r0.x + r0.y; s0_out = f0 + metal::simd_shuffle_xor(f0, ushort(1));
    float2 r1 = a0_1 + a1_1; float f1 = r1.x + r1.y; s1_out = f1 + metal::simd_shuffle_xor(f1, ushort(1));
}

template <uint RATE_ID>
static inline void var_tg8k_kloop_multi(
    const device uint* tile_u32_base,
    uint kt,
    uint lane,
    uint local_c0,
    const threadgroup half* tg_lut,
    const device float* x,
    thread const ulong* x_offs,
    uint n_rt,
    thread float* out_sum)
{
    if (n_rt == 1u) {
        out_sum[0] = var_tg8k_kloop_b1<RATE_ID>(tile_u32_base, kt, lane, local_c0, tg_lut, x + x_offs[0]);
        return;
    }
    if (n_rt == 2u) {
        var_tg8k_kloop_b2<RATE_ID>(tile_u32_base, kt, lane, local_c0, tg_lut, x + x_offs[0], x + x_offs[1], out_sum[0], out_sum[1]);
        return;
    }
    constexpr uint N_U32 = 2u * RateTraits<RATE_ID>::Q;
    LaneBitMap bm = make_lane_bitmap<RATE_ID>(lane);
    float2 a0_0 = float2(0.0f), a1_0 = float2(0.0f);
    float2 a0_1 = float2(0.0f), a1_1 = float2(0.0f);
    float2 a0_2 = float2(0.0f), a1_2 = float2(0.0f);
    float2 a0_3 = float2(0.0f), a1_3 = float2(0.0f);
    float2 a0_4 = float2(0.0f), a1_4 = float2(0.0f);
    float2 a0_5 = float2(0.0f), a1_5 = float2(0.0f);
    const device uint* bp = tile_u32_base;
    const device float* p0 = x + x_offs[0] + local_c0;
    const device float* p1 = x + x_offs[1] + local_c0;
    const device float* p2 = x + x_offs[2] + local_c0;
    const device float* p3 = x + (n_rt > 3u ? x_offs[3] : x_offs[0]) + local_c0;
    const device float* p4 = x + (n_rt > 4u ? x_offs[4] : x_offs[0]) + local_c0;
    const device float* p5 = x + (n_rt > 5u ? x_offs[5] : x_offs[0]) + local_c0;
    for (uint k_t = 0u; k_t < kt; ++k_t) {
        uint idx[8];
        decode_block_8idx<RATE_ID>(bp, lane, bm, idx);
        float2 w01 = float2(float(tg_lut[idx[0]]), float(tg_lut[idx[1]]));
        float2 w23 = float2(float(tg_lut[idx[2]]), float(tg_lut[idx[3]]));
        float2 w45 = float2(float(tg_lut[idx[4]]), float(tg_lut[idx[5]]));
        float2 w67 = float2(float(tg_lut[idx[6]]), float(tg_lut[idx[7]]));
        { float4 va = *reinterpret_cast<const device float4*>(p0); float4 vb = *reinterpret_cast<const device float4*>(p0 + 4u);
          a0_0 = metal::fma(w01, va.xy, a0_0); a1_0 = metal::fma(w23, va.zw, a1_0);
          a0_0 = metal::fma(w45, vb.xy, a0_0); a1_0 = metal::fma(w67, vb.zw, a1_0); }
        { float4 va = *reinterpret_cast<const device float4*>(p1); float4 vb = *reinterpret_cast<const device float4*>(p1 + 4u);
          a0_1 = metal::fma(w01, va.xy, a0_1); a1_1 = metal::fma(w23, va.zw, a1_1);
          a0_1 = metal::fma(w45, vb.xy, a0_1); a1_1 = metal::fma(w67, vb.zw, a1_1); }
        { float4 va = *reinterpret_cast<const device float4*>(p2); float4 vb = *reinterpret_cast<const device float4*>(p2 + 4u);
          a0_2 = metal::fma(w01, va.xy, a0_2); a1_2 = metal::fma(w23, va.zw, a1_2);
          a0_2 = metal::fma(w45, vb.xy, a0_2); a1_2 = metal::fma(w67, vb.zw, a1_2); }
        if (n_rt > 3u) { float4 va = *reinterpret_cast<const device float4*>(p3); float4 vb = *reinterpret_cast<const device float4*>(p3 + 4u);
          a0_3 = metal::fma(w01, va.xy, a0_3); a1_3 = metal::fma(w23, va.zw, a1_3);
          a0_3 = metal::fma(w45, vb.xy, a0_3); a1_3 = metal::fma(w67, vb.zw, a1_3); }
        if (n_rt > 4u) { float4 va = *reinterpret_cast<const device float4*>(p4); float4 vb = *reinterpret_cast<const device float4*>(p4 + 4u);
          a0_4 = metal::fma(w01, va.xy, a0_4); a1_4 = metal::fma(w23, va.zw, a1_4);
          a0_4 = metal::fma(w45, vb.xy, a0_4); a1_4 = metal::fma(w67, vb.zw, a1_4); }
        if (n_rt > 5u) { float4 va = *reinterpret_cast<const device float4*>(p5); float4 vb = *reinterpret_cast<const device float4*>(p5 + 4u);
          a0_5 = metal::fma(w01, va.xy, a0_5); a1_5 = metal::fma(w23, va.zw, a1_5);
          a0_5 = metal::fma(w45, vb.xy, a0_5); a1_5 = metal::fma(w67, vb.zw, a1_5); }
        bp += N_U32;
        p0 += 16u; p1 += 16u; p2 += 16u; p3 += 16u; p4 += 16u; p5 += 16u;
    }
    { float2 r = a0_0 + a1_0; float f = r.x + r.y; out_sum[0] = f + metal::simd_shuffle_xor(f, ushort(1)); }
    { float2 r = a0_1 + a1_1; float f = r.x + r.y; out_sum[1] = f + metal::simd_shuffle_xor(f, ushort(1)); }
    { float2 r = a0_2 + a1_2; float f = r.x + r.y; out_sum[2] = f + metal::simd_shuffle_xor(f, ushort(1)); }
    if (n_rt > 3u) { float2 r = a0_3 + a1_3; float f = r.x + r.y; out_sum[3] = f + metal::simd_shuffle_xor(f, ushort(1)); }
    if (n_rt > 4u) { float2 r = a0_4 + a1_4; float f = r.x + r.y; out_sum[4] = f + metal::simd_shuffle_xor(f, ushort(1)); }
    if (n_rt > 5u) { float2 r = a0_5 + a1_5; float f = r.x + r.y; out_sum[5] = f + metal::simd_shuffle_xor(f, ushort(1)); }
}

static inline float var_tg8k_dispatch_b1(
    uint rate_id,
    const device uint* tile_u32_base,
    uint kt,
    uint lane,
    uint local_c0,
    const threadgroup half* tg_lut,
    const device float* x_row)
{
    switch (rate_id) {
        case 0u: return var_tg8k_kloop_b1<0u>(tile_u32_base, kt, lane, local_c0, tg_lut, x_row);
        case 1u: return var_tg8k_kloop_b1<1u>(tile_u32_base, kt, lane, local_c0, tg_lut, x_row);
        case 2u: return var_tg8k_kloop_b1<2u>(tile_u32_base, kt, lane, local_c0, tg_lut, x_row);
        case 3u: return var_tg8k_kloop_b1<3u>(tile_u32_base, kt, lane, local_c0, tg_lut, x_row);
        case 4u: return var_tg8k_kloop_b1<4u>(tile_u32_base, kt, lane, local_c0, tg_lut, x_row);
        case 5u: return var_tg8k_kloop_b1<5u>(tile_u32_base, kt, lane, local_c0, tg_lut, x_row);
        case 6u: return var_tg8k_kloop_b1<6u>(tile_u32_base, kt, lane, local_c0, tg_lut, x_row);
        case 7u: return var_tg8k_kloop_b1<7u>(tile_u32_base, kt, lane, local_c0, tg_lut, x_row);
        default: return var_tg8k_kloop_b1<8u>(tile_u32_base, kt, lane, local_c0, tg_lut, x_row);
    }
}

static inline void var_tg8k_dispatch_multi(
    uint rate_id,
    const device uint* tile_u32_base,
    uint kt,
    uint lane,
    uint local_c0,
    const threadgroup half* tg_lut,
    const device float* x,
    thread const ulong* x_offs,
    uint n_rt,
    thread float* out_sum)
{
    switch (rate_id) {
        case 0u: var_tg8k_kloop_multi<0u>(tile_u32_base, kt, lane, local_c0, tg_lut, x, x_offs, n_rt, out_sum); break;
        case 1u: var_tg8k_kloop_multi<1u>(tile_u32_base, kt, lane, local_c0, tg_lut, x, x_offs, n_rt, out_sum); break;
        case 2u: var_tg8k_kloop_multi<2u>(tile_u32_base, kt, lane, local_c0, tg_lut, x, x_offs, n_rt, out_sum); break;
        case 3u: var_tg8k_kloop_multi<3u>(tile_u32_base, kt, lane, local_c0, tg_lut, x, x_offs, n_rt, out_sum); break;
        case 4u: var_tg8k_kloop_multi<4u>(tile_u32_base, kt, lane, local_c0, tg_lut, x, x_offs, n_rt, out_sum); break;
        case 5u: var_tg8k_kloop_multi<5u>(tile_u32_base, kt, lane, local_c0, tg_lut, x, x_offs, n_rt, out_sum); break;
        case 6u: var_tg8k_kloop_multi<6u>(tile_u32_base, kt, lane, local_c0, tg_lut, x, x_offs, n_rt, out_sum); break;
        case 7u: var_tg8k_kloop_multi<7u>(tile_u32_base, kt, lane, local_c0, tg_lut, x, x_offs, n_rt, out_sum); break;
        default: var_tg8k_kloop_multi<8u>(tile_u32_base, kt, lane, local_c0, tg_lut, x, x_offs, n_rt, out_sum); break;
    }
}

static inline void load_tg_lut_u4(uint tid, uint n_threads, const device half* src, threadgroup half* dst) {
    const device uint4* s4 = reinterpret_cast<const device uint4*>(src);
    threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst);
    for (uint i = tid; i < 512u; i += n_threads) {
        d4[i] = s4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""


# ---------------------------------------------------------------------------
# 1. Bit-Exact Unpack Kernels (Gate I0 verification & fast prefill matmul)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_var_unpack_idx_kernel(rate_id: int):
    n_u32 = 2 * QUAD_BITS[rate_id]
    bpb = BYTES_PER_BLOCK[rate_id]
    src = f"""
        const uint blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint n_blocks = uint(packed_shape[0]) / {bpb}u;
        if (blk >= n_blocks) return;
        const device uint* blk_u32 = reinterpret_cast<const device uint*>(packed) + ulong(blk) * {n_u32}ul;
        LaneBitMap bm = make_lane_bitmap<{rate_id}u>(lane);
        uint idx[8];
        decode_block_8idx<{rate_id}u>(blk_u32, lane, bm, idx);
        ulong out_base = ulong(blk) * 256ul + ulong(lane) * 8ul;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            out[out_base + i] = ushort(idx[i]);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_var_unpack_idx_r{rate_id}",
        input_names=["packed"],
        output_names=["out"],
        source=src,
        header=VAR_DECODE_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def var_unpack_indices(packed: mx.array, rate_id: int, n_blocks: int) -> mx.array:
    k = _get_var_unpack_idx_kernel(int(rate_id))
    n_tg = (n_blocks + 3) // 4
    return k(
        inputs=[packed.reshape(-1)],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_blocks, 256)],
        output_dtypes=[mx.uint16],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_var_unpack_dense_tile16_kernel(rate_id: int):
    n_u32 = 2 * QUAD_BITS[rate_id]
    bpb = BYTES_PER_BLOCK[rate_id]
    src = f"""
        threadgroup half tg_lut[4096];
        const uint tid = thread_position_in_threadgroup.x;
        load_tg_lut_u4(tid, 128u, lut, tg_lut);

        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint m_rows = uint(row_alpha_shape[0]);
        const uint mt = m_rows >> 4;
        const uint n_blocks = uint(packed_shape[0]) / {bpb}u;
        const uint kt = n_blocks / mt;
        const uint n_cols = kt << 4;
        const uint blk = threadgroup_position_in_grid.x * 4u + sg;
        if (blk >= n_blocks) return;

        const uint m_tile = blk / kt;
        const uint k_tile = blk - m_tile * kt;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const uint row = m_tile * 16u + local_r;
        const uint col0 = k_tile * 16u + local_c0;
        const float alpha = float(row_alpha[row]);

        const device uint* blk_u32 = reinterpret_cast<const device uint*>(packed) + ulong(blk) * {n_u32}ul;
        LaneBitMap bm = make_lane_bitmap<{rate_id}u>(lane);
        uint idx[8];
        decode_block_8idx<{rate_id}u>(blk_u32, lane, bm, idx);
        ulong dst = ulong(row) * ulong(n_cols) + ulong(col0);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            out[dst + i] = half(float(tg_lut[idx[i]]) * alpha);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_var_unpack_dense_f16_r{rate_id}",
        input_names=["packed", "lut", "row_alpha"],
        output_names=["out"],
        source=src,
        header=VAR_DECODE_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def var_unpack_dense_tile16(
    packed: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    rate_id: int = 8,
) -> mx.array:
    n_blocks = (m // 16) * (n // 16)
    n_tg = (n_blocks + 3) // 4
    k = _get_var_unpack_dense_tile16_kernel(int(rate_id))
    return k(
        inputs=[packed.reshape(-1), lut.reshape(-1), row_alpha.reshape(-1)],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[mx.float16],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_var_unpack_moe_selected_kernel(has_pass_alpha: bool, n_cols_const: int):
    pass_mul = (
        "alpha *= float(pass_alpha[ulong(exp_id) * ulong(m_rows) + ulong(row)]);"
        if has_pass_alpha
        else ""
    )
    inputs = (
        ["arena", "offsets", "rates", "cids", "luts", "row_alpha", "pass_alpha", "exp_ids"]
        if has_pass_alpha
        else ["arena", "offsets", "rates", "cids", "luts", "row_alpha", "exp_ids"]
    )
    src = f"""
        const uint u_idx = threadgroup_position_in_grid.y;
        const uint exp_id = uint(exp_ids[u_idx]);
        const uint cid = uint(cids[exp_id]);
        const uint rate_id = uint(rates[exp_id]);

        threadgroup half tg_lut[4096];
        const uint tid = thread_position_in_threadgroup.x;
        load_tg_lut_u4(tid, 128u, luts + ulong(cid) * 4096ul, tg_lut);

        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint m_rows = uint(row_alpha_shape[1]);
        const uint n_cols = {n_cols_const}u;
        const uint mt = m_rows >> 4;
        const uint kt = n_cols >> 4;
        const uint blk = threadgroup_position_in_grid.x * 4u + sg;
        if (blk >= mt * kt) return;

        const uint m_tile = blk / kt;
        const uint k_tile = blk - m_tile * kt;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const uint row = m_tile * 16u + local_r;
        const uint col0 = k_tile * 16u + local_c0;
        float alpha = float(row_alpha[ulong(exp_id) * ulong(m_rows) + ulong(row)]);
        {pass_mul}

        const device uint* exp_u32 = reinterpret_cast<const device uint*>(arena + ulong(offsets[exp_id]));
        uint idx[8];
        switch (rate_id) {{
            case 0u: {{ LaneBitMap bm = make_lane_bitmap<0u>(lane); decode_block_8idx<0u>(exp_u32 + ulong(blk) * 6ul,  lane, bm, idx); }} break;
            case 1u: {{ LaneBitMap bm = make_lane_bitmap<1u>(lane); decode_block_8idx<1u>(exp_u32 + ulong(blk) * 8ul,  lane, bm, idx); }} break;
            case 2u: {{ LaneBitMap bm = make_lane_bitmap<2u>(lane); decode_block_8idx<2u>(exp_u32 + ulong(blk) * 10ul, lane, bm, idx); }} break;
            case 3u: {{ LaneBitMap bm = make_lane_bitmap<3u>(lane); decode_block_8idx<3u>(exp_u32 + ulong(blk) * 12ul, lane, bm, idx); }} break;
            case 4u: {{ LaneBitMap bm = make_lane_bitmap<4u>(lane); decode_block_8idx<4u>(exp_u32 + ulong(blk) * 14ul, lane, bm, idx); }} break;
            case 5u: {{ LaneBitMap bm = make_lane_bitmap<5u>(lane); decode_block_8idx<5u>(exp_u32 + ulong(blk) * 16ul, lane, bm, idx); }} break;
            case 6u: {{ LaneBitMap bm = make_lane_bitmap<6u>(lane); decode_block_8idx<6u>(exp_u32 + ulong(blk) * 18ul, lane, bm, idx); }} break;
            case 7u: {{ LaneBitMap bm = make_lane_bitmap<7u>(lane); decode_block_8idx<7u>(exp_u32 + ulong(blk) * 20ul, lane, bm, idx); }} break;
            default: {{ LaneBitMap bm = make_lane_bitmap<8u>(lane); decode_block_8idx<8u>(exp_u32 + ulong(blk) * 24ul, lane, bm, idx); }} break;
        }}
        ulong dst = (ulong(u_idx) * ulong(m_rows) + ulong(row)) * ulong(n_cols) + ulong(col0);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            out[dst + i] = half(float(tg_lut[idx[i]]) * alpha);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_var_unpack_moe_f16_pa{int(has_pass_alpha)}_n{n_cols_const}",
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=VAR_DECODE_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def var_unpack_moe_selected(
    arena: mx.array,
    offsets: mx.array,
    rates: mx.array,
    cids: mx.array,
    luts: mx.array,
    row_alpha: mx.array,
    exp_ids: mx.array,
    m: int,
    n: int,
    pass_alpha: mx.array | None = None,
) -> mx.array:
    u = int(exp_ids.shape[0])
    n_blocks = (m // 16) * (n // 16)
    n_tg = (n_blocks + 3) // 4
    has_pa = pass_alpha is not None
    k = _get_var_unpack_moe_selected_kernel(has_pa, int(n))
    inp = (
        [arena, offsets, rates, cids, luts, row_alpha, pass_alpha, exp_ids.astype(mx.uint32)]
        if has_pa
        else [arena, offsets, rates, cids, luts, row_alpha, exp_ids.astype(mx.uint32)]
    )
    return k(
        inputs=inp,
        grid=(n_tg * 128, u, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(u, m, n)],
        output_dtypes=[mx.float16],
    )[0]


# ---------------------------------------------------------------------------
# 2. Dense 3.00 bpw Multi-Row (B=1..6) `tg8k` GEMV & Fused 4-in-1 QKVG
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_dense300_tg8k_kernel(m_tiles_per_tg: int = 8, softcap_vocab: int = 0):
    """Occupancy-fixed tg8k 3.00 bpw dense GEMV (`8 KB` LUT, `0 B` tg_x, 32-bit only)."""
    threads = m_tiles_per_tg * 32
    if softcap_vocab > 0:
        write_b1 = f"""
            float v = (row < {softcap_vocab}u) ? (30.0f * metal::tanh((sum * a) * (1.0f / 30.0f))) : -INFINITY;
            out[ulong(row)] = v;
        """
        write_bm = f"""
            float v = (row < {softcap_vocab}u) ? (30.0f * metal::tanh((sums[j] * a) * (1.0f / 30.0f))) : -INFINITY;
            out[ulong(j) * ulong(m_rows) + ulong(row)] = v;
        """
    else:
        write_b1 = "out[ulong(row)] = sum * a;"
        write_bm = "out[ulong(j) * ulong(m_rows) + ulong(row)] = sums[j] * a;"

    src = f"""
        threadgroup half tg_lut[4096];
        const uint tid = thread_position_in_threadgroup.x;
        load_tg_lut_u4(tid, {threads}u, lut, tg_lut);

        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint m_tile = threadgroup_position_in_grid.x * {m_tiles_per_tg}u + sg;
        const uint m_rows = uint(row_alpha_shape[0]);
        if (m_tile * 16u >= m_rows) return;

        const uint b_sz = uint(x_shape[0]);
        const uint n_cols = uint(x_shape[1]);
        const uint kt = n_cols >> 4;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const uint row = m_tile * 16u + local_r;
        const device uint* tile_u32 = reinterpret_cast<const device uint*>(packed) + ulong(m_tile) * ulong(kt) * 24ul;

        if (b_sz == 1u) {{
            float sum = var_tg8k_kloop_b1<8u>(tile_u32, kt, lane, local_c0, tg_lut, x);
            if ((lane & 1u) == 0u) {{
                float a = float(row_alpha[row]);
                {write_b1}
            }}
        }} else {{
            const uint n_b = min(b_sz, 6u);
            ulong x_offs[6];
            float sums[6];
            for (uint j = 0u; j < n_b; ++j) x_offs[j] = ulong(j) * ulong(n_cols);
            var_tg8k_kloop_multi<8u>(tile_u32, kt, lane, local_c0, tg_lut, x, x_offs, n_b, sums);
            float a = float(row_alpha[row]);
            if ((lane & 1u) == 0u) {{
                for (uint j = 0u; j < n_b; ++j) {{
                    {write_bm}
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_dense300_tg8k_v2_m{m_tiles_per_tg}_sc{softcap_vocab}",
        input_names=["x", "packed", "lut", "row_alpha"],
        output_names=["out"],
        source=src,
        header=VAR_DECODE_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def var_tg8k_dense_gemv(
    x: mx.array,
    packed: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    *,
    softcap_vocab: int = 0,
) -> mx.array:
    """3.00 bpw dense linear (supports B=1..6 single-stream verify; chunks >6 via fast unpack matmul)."""
    orig = x.shape
    b = x.size // n
    x2 = x.reshape(b, n)
    if b > 6:
        w = var_unpack_dense_tile16(packed, lut, row_alpha, m, n, rate_id=8)
        y = (x2.astype(mx.float16) @ w.T).astype(mx.float32)
        if softcap_vocab > 0:
            if softcap_vocab < m:
                mask = mx.arange(m) < softcap_vocab
                y = mx.where(mask[None, :], y, mx.array(-float("inf"), dtype=mx.float32))
            y = 30.0 * mx.tanh(y * (1.0 / 30.0))
        return y.reshape(*orig[:-1], m)

    m_tiles_per_tg = 8 if m >= 4096 else 4
    mt = m // 16
    grid_x = ((mt + m_tiles_per_tg - 1) // m_tiles_per_tg) * (m_tiles_per_tg * 32)
    k = _get_dense300_tg8k_kernel(m_tiles_per_tg, softcap_vocab)
    out = k(
        inputs=[x2.astype(mx.float32), packed.reshape(-1), lut.reshape(-1), row_alpha.reshape(-1)],
        grid=(grid_x, 1, 1),
        threadgroup=(m_tiles_per_tg * 32, 1, 1),
        output_shapes=[(b, m)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(*orig[:-1], m)


@functools.lru_cache(maxsize=None)
def _get_fused_dense300_qkvg_kernel():
    """Fused 4-in-1 3.00 bpw Q/G/K/V GEMV (`128` TGs x 4 SGs = 512 M-tiles -> 1 launch instead of 4!).

    TG layout:
      tg in [0..47]   -> q_proj (3072 = 192 mt, uses xq)
      tg in [48..95]  -> g_proj (3072 = 192 mt, uses xq)
      tg in [96..111] -> k_proj (1024 =  64 mt, uses xk)
      tg in [112..127]-> v_proj (1024 =  64 mt, uses xv)
    """
    src = r"""
        const uint tg = threadgroup_position_in_grid.x; // 0..127
        const uint tid = thread_position_in_threadgroup.x; // 0..127 (4 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint b_sz = uint(xq_shape[0]);
        const uint kt = 144u; // 2304 / 16
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;

        const device uchar* p_bits;
        const device half* p_lut;
        const device half* p_alpha;
        const device float* x_in;
        device float* y_out;
        uint m_tile, m_rows;

        if (tg < 48u) {
            p_bits = q_bits; p_lut = q_lut; p_alpha = q_alpha; x_in = xq; y_out = q_out;
            m_tile = tg * 4u + sg; m_rows = 3072u;
        } else if (tg < 96u) {
            p_bits = g_bits; p_lut = g_lut; p_alpha = g_alpha; x_in = xq; y_out = g_out;
            m_tile = (tg - 48u) * 4u + sg; m_rows = 3072u;
        } else if (tg < 112u) {
            p_bits = k_bits; p_lut = k_lut; p_alpha = k_alpha; x_in = xk; y_out = k_out;
            m_tile = (tg - 96u) * 4u + sg; m_rows = 1024u;
        } else {
            p_bits = v_bits; p_lut = v_lut; p_alpha = v_alpha; x_in = xv; y_out = v_out;
            m_tile = (tg - 112u) * 4u + sg; m_rows = 1024u;
        }

        threadgroup half tg_lut[4096];
        load_tg_lut_u4(tid, 128u, p_lut, tg_lut);

        const uint row = m_tile * 16u + local_r;
        const device uint* tile_u32 = reinterpret_cast<const device uint*>(p_bits) + ulong(m_tile) * ulong(kt) * 24ul;

        if (b_sz == 1u) {
            float sum = var_tg8k_kloop_b1<8u>(tile_u32, kt, lane, local_c0, tg_lut, x_in);
            if ((lane & 1u) == 0u) {
                y_out[ulong(row)] = sum * float(p_alpha[row]);
            }
        } else {
            const uint n_b = min(b_sz, 6u);
            ulong x_offs[6];
            float sums[6];
            for (uint j = 0u; j < n_b; ++j) x_offs[j] = ulong(j) * 2304ul;
            var_tg8k_kloop_multi<8u>(tile_u32, kt, lane, local_c0, tg_lut, x_in, x_offs, n_b, sums);
            float a = float(p_alpha[row]);
            if ((lane & 1u) == 0u) {
                for (uint j = 0u; j < n_b; ++j) {
                    y_out[ulong(j) * ulong(m_rows) + ulong(row)] = sums[j] * a;
                }
            }
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_dense300_qkvg_fused",
        input_names=[
            "xq", "xk", "xv",
            "q_bits", "q_lut", "q_alpha",
            "g_bits", "g_lut", "g_alpha",
            "k_bits", "k_lut", "k_alpha",
            "v_bits", "v_lut", "v_alpha",
        ],
        output_names=["q_out", "g_out", "k_out", "v_out"],
        source=src,
        header=VAR_DECODE_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def var_tg8k_dense_qkvg(
    xq: mx.array, xk: mx.array, xv: mx.array,
    q_bits: mx.array, q_lut: mx.array, q_alpha: mx.array,
    g_bits: mx.array, g_lut: mx.array, g_alpha: mx.array,
    k_bits: mx.array, k_lut: mx.array, k_alpha: mx.array,
    v_bits: mx.array, v_lut: mx.array, v_alpha: mx.array,
) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    """Fused 4-in-1 3.00 bpw Q/G/K/V GEMV for B in 1..6 (1 launch saturates all 40 M4 Max cores!)."""
    b = int(xq.shape[0])
    k = _get_fused_dense300_qkvg_kernel()
    return k(
        inputs=[
            xq.astype(mx.float32), xk.astype(mx.float32), xv.astype(mx.float32),
            q_bits, q_lut, q_alpha,
            g_bits, g_lut, g_alpha,
            k_bits, k_lut, k_alpha,
            v_bits, v_lut, v_alpha,
        ],
        grid=(128 * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, 3072), (b, 3072), (b, 1024), (b, 1024)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
    )


# ---------------------------------------------------------------------------
# 3. Variable-Rate MoE `tg8k` Kernels: 2D Barrier-Free, Fused Gate+Up, Persistent 80-TG
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_var_moe_2d_kernel(m_tiles_per_tg: int, shared_x: bool, has_pass_alpha: bool):
    threads = m_tiles_per_tg * 32
    x_ptr_expr = (
        "const device float* x_row = x;"
        if shared_x
        else "const device float* x_row = x + ulong(slot) * ulong(n_cols);"
    )
    pass_mul = (
        "a *= float(pass_alpha[ulong(exp_id) * ulong(m_rows) + ulong(row)]);"
        if has_pass_alpha
        else ""
    )
    inputs = (
        ["x", "arena", "offsets", "rates", "cids", "luts", "row_alpha", "pass_alpha", "indices"]
        if has_pass_alpha
        else ["x", "arena", "offsets", "rates", "cids", "luts", "row_alpha", "indices"]
    )
    src = f"""
        const uint slot = threadgroup_position_in_grid.y;
        const uint exp_id = uint(indices[slot]);
        const uint cid = uint(cids[exp_id]);
        const uint rate_id = uint(rates[exp_id]);

        threadgroup half tg_lut[4096];
        const uint tid = thread_position_in_threadgroup.x;
        load_tg_lut_u4(tid, {threads}u, luts + ulong(cid) * 4096ul, tg_lut);

        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint m_tile = threadgroup_position_in_grid.x * {m_tiles_per_tg}u + sg;
        const uint m_rows = uint(row_alpha_shape[1]);
        const uint mt_total = m_rows >> 4;
        if (m_tile >= mt_total) return;

        const uint n_cols = uint(x_shape[{1 if shared_x else 2}]);
        const uint kt = n_cols >> 4;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        {x_ptr_expr}

        const uint n_u32 = VAR_RATE_U32[rate_id];
        const device uint* tile_u32 = reinterpret_cast<const device uint*>(arena + ulong(offsets[exp_id]))
                                    + ulong(m_tile) * ulong(kt) * ulong(n_u32);

        float sum = var_tg8k_dispatch_b1(rate_id, tile_u32, kt, lane, local_c0, tg_lut, x_row);
        if ((lane & 1u) == 0u) {{
            uint row = m_tile * 16u + local_r;
            float a = float(row_alpha[ulong(exp_id) * ulong(m_rows) + ulong(row)]);
            {pass_mul}
            out[ulong(slot) * ulong(m_rows) + ulong(row)] = sum * a;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_var_moe2d_v2_m{m_tiles_per_tg}_sx{int(shared_x)}_pa{int(has_pass_alpha)}",
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=VAR_DECODE_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def var_tg8k_moe_2d(
    x: mx.array,
    arena: mx.array,
    offsets: mx.array,
    rates: mx.array,
    cids: mx.array,
    luts: mx.array,
    row_alpha: mx.array,
    indices: mx.array,
    m: int,
    *,
    shared_x: bool = True,
    pass_alpha: mx.array | None = None,
    m_tiles_per_tg: int = 4,
) -> mx.array:
    has_pa = pass_alpha is not None
    mt = m // 16
    grid_x = ((mt + m_tiles_per_tg - 1) // m_tiles_per_tg) * (m_tiles_per_tg * 32)
    k = _get_var_moe_2d_kernel(m_tiles_per_tg, shared_x, has_pa)
    x_f = x.astype(mx.float32)
    idx_u = indices.reshape(8).astype(mx.uint32)
    inp = (
        [x_f, arena, offsets, rates, cids, luts, row_alpha, pass_alpha, idx_u]
        if has_pa
        else [x_f, arena, offsets, rates, cids, luts, row_alpha, idx_u]
    )
    return k(
        inputs=inp,
        grid=(grid_x, 8, 1),
        threadgroup=(m_tiles_per_tg * 32, 1, 1),
        output_shapes=[(1, 8, m)],
        output_dtypes=[mx.float32],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_var_moe_gate_up_2d_kernel(m_tiles_per_tg: int, has_pass_alpha: bool):
    """Fused 2-in-1 barrier-free 2D (m_tiles, 16 = 8 gate + 8 up) variable-rate MoE `tg8k` launch."""
    threads = m_tiles_per_tg * 32
    pass_mul = (
        "a *= float(p_pa[ulong(exp_id) * 1152ul + ulong(row)]);"
        if has_pass_alpha
        else ""
    )
    inputs = [
        "x",
        "g_arena", "g_offs", "g_rates", "g_cids", "g_luts", "g_alpha",
        "u_arena", "u_offs", "u_rates", "u_cids", "u_luts", "u_alpha",
    ]
    if has_pass_alpha:
        inputs.extend(["g_pa", "u_pa"])
    inputs.append("indices")
    pa_sel = "const device half* p_pa = is_up ? u_pa : g_pa;" if has_pass_alpha else ""

    src = f"""
        const uint y_idx = threadgroup_position_in_grid.y; // 0..15 (0..7 gate, 8..15 up)
        const bool is_up = (y_idx >= 8u);
        const uint slot = y_idx & 7u;
        const uint exp_id = uint(indices[slot]);

        const device uchar* p_arena = is_up ? u_arena : g_arena;
        const device uint*  p_offs  = is_up ? u_offs  : g_offs;
        const device uchar* p_rates = is_up ? u_rates : g_rates;
        const device uchar* p_cids  = is_up ? u_cids  : g_cids;
        const device half*  p_luts  = is_up ? u_luts  : g_luts;
        const device half*  p_alpha = is_up ? u_alpha : g_alpha;
        {pa_sel}
        device float* p_out = is_up ? u_out : g_out;

        const uint cid = uint(p_cids[exp_id]);
        const uint rate_id = uint(p_rates[exp_id]);

        threadgroup half tg_lut[4096];
        const uint tid = thread_position_in_threadgroup.x;
        load_tg_lut_u4(tid, {threads}u, p_luts + ulong(cid) * 4096ul, tg_lut);

        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint m_tile = threadgroup_position_in_grid.x * {m_tiles_per_tg}u + sg;
        if (m_tile >= 72u) return;

        const uint kt = 144u; // 2304 / 16
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const uint n_u32 = VAR_RATE_U32[rate_id];
        const device uint* tile_u32 = reinterpret_cast<const device uint*>(p_arena + ulong(p_offs[exp_id]))
                                    + ulong(m_tile) * ulong(kt) * ulong(n_u32);

        float sum = var_tg8k_dispatch_b1(rate_id, tile_u32, kt, lane, local_c0, tg_lut, x);
        if ((lane & 1u) == 0u) {{
            uint row = m_tile * 16u + local_r;
            float a = float(p_alpha[ulong(exp_id) * 1152ul + ulong(row)]);
            {pass_mul}
            p_out[ulong(slot) * 1152ul + ulong(row)] = sum * a;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_var_moe_gu2d_m{m_tiles_per_tg}_pa{int(has_pass_alpha)}",
        input_names=inputs,
        output_names=["g_out", "u_out"],
        source=src,
        header=VAR_DECODE_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def var_tg8k_moe_gate_up_2d(
    x: mx.array,
    g_arena: mx.array, g_offs: mx.array, g_rates: mx.array, g_cids: mx.array, g_luts: mx.array, g_alpha: mx.array,
    u_arena: mx.array, u_offs: mx.array, u_rates: mx.array, u_cids: mx.array, u_luts: mx.array, u_alpha: mx.array,
    indices: mx.array,
    *,
    g_pa: mx.array | None = None,
    u_pa: mx.array | None = None,
    m_tiles_per_tg: int = 4,
) -> Tuple[mx.array, mx.array]:
    """Fused 2-in-1 gate+up variable-rate MoE `tg8k` launch for B=1."""
    has_pa = g_pa is not None
    mt = 72
    grid_x = ((mt + m_tiles_per_tg - 1) // m_tiles_per_tg) * (m_tiles_per_tg * 32)
    k = _get_var_moe_gate_up_2d_kernel(m_tiles_per_tg, has_pa)
    inp = [
        x.astype(mx.float32),
        g_arena, g_offs, g_rates, g_cids, g_luts, g_alpha,
        u_arena, u_offs, u_rates, u_cids, u_luts, u_alpha,
    ]
    if has_pa:
        inp.extend([g_pa, u_pa])
    inp.append(indices.reshape(8).astype(mx.uint32))
    return k(
        inputs=inp,
        grid=(grid_x, 16, 1),
        threadgroup=(m_tiles_per_tg * 32, 1, 1),
        output_shapes=[(1, 8, 1152), (1, 8, 1152)],
        output_dtypes=[mx.float32, mx.float32],
    )


@functools.lru_cache(maxsize=None)
def _get_var_moe_persistent_80tg_kernel(shared_x: bool, has_pass_alpha: bool):
    x_ptr_expr = (
        "const device float* x_row = x;"
        if shared_x
        else "const device float* x_row = x + ulong(slot) * ulong(n_cols);"
    )
    pass_mul = (
        "a *= float(pass_alpha[ulong(exp_id) * ulong(m_rows) + ulong(row)]);"
        if has_pass_alpha
        else ""
    )
    inputs = (
        ["x", "arena", "offsets", "rates", "cids", "luts", "row_alpha", "pass_alpha", "indices"]
        if has_pass_alpha
        else ["x", "arena", "offsets", "rates", "cids", "luts", "row_alpha", "indices"]
    )
    src = f"""
        const uint tg_id = threadgroup_position_in_grid.x;
        const uint slot = tg_id / 10u;
        const uint chunk = tg_id - slot * 10u;
        const uint exp_id = uint(indices[slot]);
        const uint cid = uint(cids[exp_id]);
        const uint rate_id = uint(rates[exp_id]);

        threadgroup half tg_lut[4096];
        const uint tid = thread_position_in_threadgroup.x;
        load_tg_lut_u4(tid, 128u, luts + ulong(cid) * 4096ul, tg_lut);

        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint m_rows = uint(row_alpha_shape[1]);
        const uint mt_total = m_rows >> 4;
        const uint n_cols = uint(x_shape[{1 if shared_x else 2}]);
        const uint kt = n_cols >> 4;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        {x_ptr_expr}

        const uint n_u32 = VAR_RATE_U32[rate_id];
        const device uint* exp_u32 = reinterpret_cast<const device uint*>(arena + ulong(offsets[exp_id]));

        for (uint m_tile = chunk * 4u + sg; m_tile < mt_total; m_tile += 40u) {{
            const device uint* tile_u32 = exp_u32 + ulong(m_tile) * ulong(kt) * ulong(n_u32);
            float sum = var_tg8k_dispatch_b1(rate_id, tile_u32, kt, lane, local_c0, tg_lut, x_row);
            if ((lane & 1u) == 0u) {{
                uint row = m_tile * 16u + local_r;
                float a = float(row_alpha[ulong(exp_id) * ulong(m_rows) + ulong(row)]);
                {pass_mul}
                out[ulong(slot) * ulong(m_rows) + ulong(row)] = sum * a;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_var_moe80tg_v2_sx{int(shared_x)}_pa{int(has_pass_alpha)}",
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=VAR_DECODE_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def var_tg8k_moe_persistent_80tg(
    x: mx.array,
    arena: mx.array,
    offsets: mx.array,
    rates: mx.array,
    cids: mx.array,
    luts: mx.array,
    row_alpha: mx.array,
    indices: mx.array,
    m: int,
    *,
    shared_x: bool = True,
    pass_alpha: mx.array | None = None,
) -> mx.array:
    has_pa = pass_alpha is not None
    k = _get_var_moe_persistent_80tg_kernel(shared_x, has_pa)
    x_f = x.astype(mx.float32)
    idx_u = indices.reshape(8).astype(mx.uint32)
    inp = (
        [x_f, arena, offsets, rates, cids, luts, row_alpha, pass_alpha, idx_u]
        if has_pa
        else [x_f, arena, offsets, rates, cids, luts, row_alpha, idx_u]
    )
    return k(
        inputs=inp,
        grid=(80 * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, 8, m)],
        output_dtypes=[mx.float32],
    )[0]


# ---------------------------------------------------------------------------
# 4. Unique-Expert Deduplicated Multi-Row (B = 2..6) `tg8k` Verify Kernels
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_gpu_dedup_csr_kernel():
    src = r"""
        const uint tid = thread_position_in_threadgroup.x; // 0..127
        const uint n_rt = uint(indices_shape[0]);          // B * 8 <= 64

        threadgroup uint tg_cnt[128];
        threadgroup uint tg_rts[128 * 8];

        uint cnt = 0u;
        uint my_rts[8];
        for (uint r = 0u; r < n_rt; ++r) {
            if (uint(indices[r]) == tid) {
                if (cnt < 8u) my_rts[cnt] = r;
                cnt++;
            }
        }
        tg_cnt[tid] = cnt;
        for (uint j = 0u; j < min(cnt, 8u); ++j) {
            tg_rts[tid * 8u + j] = my_rts[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint u = 0u;
            uint pos = 0u;
            route_offs[0] = 0u;
            for (uint e = 0u; e < 128u; ++e) {
                uint c = tg_cnt[e];
                if (c > 0u) {
                    uniq_exp[u] = e;
                    for (uint j = 0u; j < c; ++j) {
                        sorted_rt[pos++] = tg_rts[e * 8u + j];
                    }
                    u++;
                    route_offs[u] = pos;
                }
            }
            for (uint k = u; k < n_rt; ++k) {
                uniq_exp[k] = 0xFFFFFFFFu;
                route_offs[k + 1u] = pos;
            }
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_gpu_dedup_csr_smallb",
        input_names=["indices"],
        output_names=["uniq_exp", "route_offs", "sorted_rt"],
        source=src,
        ensure_row_contiguous=True,
    )


def gpu_build_dedup_csr(indices: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
    flat = indices.reshape(-1).astype(mx.uint32)
    n_rt = int(flat.shape[0])
    k = _get_gpu_dedup_csr_kernel()
    return k(
        inputs=[flat],
        grid=(128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_rt,), (n_rt + 1,), (n_rt,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
    )


@functools.lru_cache(maxsize=None)
def _get_var_moe_dedup_smallb_kernel(m_tiles_per_tg: int, shared_x: bool, has_pass_alpha: bool):
    threads = m_tiles_per_tg * 32
    route_to_x = "uint x_idx = rt >> 3;" if shared_x else "uint x_idx = rt;"
    pass_mul = (
        "a *= float(pass_alpha[ulong(exp_id) * ulong(m_rows) + ulong(row)]);"
        if has_pass_alpha
        else ""
    )
    inputs = (
        ["x", "arena", "offsets", "rates", "cids", "luts", "row_alpha", "pass_alpha", "uniq_exp", "route_offs", "sorted_rt"]
        if has_pass_alpha
        else ["x", "arena", "offsets", "rates", "cids", "luts", "row_alpha", "uniq_exp", "route_offs", "sorted_rt"]
    )
    src = f"""
        const uint u_idx = threadgroup_position_in_grid.y;
        const uint exp_id = uint(uniq_exp[u_idx]);
        if (exp_id == 0xFFFFFFFFu) return;

        const uint r_start = uint(route_offs[u_idx]);
        const uint r_end = uint(route_offs[u_idx + 1u]);
        const uint n_rt = min(r_end - r_start, 6u);
        if (n_rt == 0u) return;

        const uint cid = uint(cids[exp_id]);
        const uint rate_id = uint(rates[exp_id]);

        threadgroup half tg_lut[4096];
        const uint tid = thread_position_in_threadgroup.x;
        load_tg_lut_u4(tid, {threads}u, luts + ulong(cid) * 4096ul, tg_lut);

        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint m_tile = threadgroup_position_in_grid.x * {m_tiles_per_tg}u + sg;
        const uint m_rows = uint(row_alpha_shape[1]);
        const uint mt_total = m_rows >> 4;
        if (m_tile >= mt_total) return;

        const uint n_cols = uint(x_shape[1]);
        const uint kt = n_cols >> 4;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;

        uint rts[6];
        ulong x_offs[6];
        for (uint j = 0u; j < n_rt; ++j) {{
            uint rt = uint(sorted_rt[r_start + j]);
            rts[j] = rt;
            {route_to_x}
            x_offs[j] = ulong(x_idx) * ulong(n_cols);
        }}

        const uint n_u32 = VAR_RATE_U32[rate_id];
        const device uint* tile_u32 = reinterpret_cast<const device uint*>(arena + ulong(offsets[exp_id]))
                                    + ulong(m_tile) * ulong(kt) * ulong(n_u32);

        float sums[6];
        var_tg8k_dispatch_multi(rate_id, tile_u32, kt, lane, local_c0, tg_lut, x, x_offs, n_rt, sums);

        if ((lane & 1u) == 0u) {{
            uint row = m_tile * 16u + local_r;
            float a = float(row_alpha[ulong(exp_id) * ulong(m_rows) + ulong(row)]);
            {pass_mul}
            for (uint j = 0u; j < n_rt; ++j) {{
                out[ulong(rts[j]) * ulong(m_rows) + ulong(row)] = sums[j] * a;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_var_moe_dedup_v2_m{m_tiles_per_tg}_sx{int(shared_x)}_pa{int(has_pass_alpha)}",
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=VAR_DECODE_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def var_tg8k_moe_dedup_smallb(
    x: mx.array,
    arena: mx.array,
    offsets: mx.array,
    rates: mx.array,
    cids: mx.array,
    luts: mx.array,
    row_alpha: mx.array,
    uniq_exp: mx.array,
    route_offs: mx.array,
    sorted_rt: mx.array,
    m: int,
    b: int,
    *,
    shared_x: bool = True,
    pass_alpha: mx.array | None = None,
    m_tiles_per_tg: int = 4,
) -> mx.array:
    has_pa = pass_alpha is not None
    mt = m // 16
    grid_x = ((mt + m_tiles_per_tg - 1) // m_tiles_per_tg) * (m_tiles_per_tg * 32)
    max_u = int(uniq_exp.shape[0])
    k = _get_var_moe_dedup_smallb_kernel(m_tiles_per_tg, shared_x, has_pa)
    x2 = x.reshape(-1, x.shape[-1]).astype(mx.float32)
    inp = (
        [x2, arena, offsets, rates, cids, luts, row_alpha, pass_alpha, uniq_exp, route_offs, sorted_rt]
        if has_pa
        else [x2, arena, offsets, rates, cids, luts, row_alpha, uniq_exp, route_offs, sorted_rt]
    )
    out = k(
        inputs=inp,
        grid=(grid_x, max_u, 1),
        threadgroup=(m_tiles_per_tg * 32, 1, 1),
        output_shapes=[(b * 8, m)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(b, 8, m)


@functools.lru_cache(maxsize=None)
def _get_var_moe_gate_up_dedup_kernel(m_tiles_per_tg: int, has_pass_alpha: bool):
    """Fused 2-in-1 deduplicated Small-B gate+up MoE verify launch."""
    threads = m_tiles_per_tg * 32
    pass_mul = (
        "a *= float(p_pa[ulong(exp_id) * 1152ul + ulong(row)]);"
        if has_pass_alpha
        else ""
    )
    pa_sel = "const device half* p_pa = is_up ? u_pa : g_pa;" if has_pass_alpha else ""
    inputs = [
        "x",
        "g_arena", "g_offs", "g_rates", "g_cids", "g_luts", "g_alpha",
        "u_arena", "u_offs", "u_rates", "u_cids", "u_luts", "u_alpha",
    ]
    if has_pass_alpha:
        inputs.extend(["g_pa", "u_pa"])
    inputs.extend(["uniq_exp", "route_offs", "sorted_rt"])

    src = f"""
        const uint max_u = uint(uniq_exp_shape[0]);
        const uint y_idx = threadgroup_position_in_grid.y;
        const bool is_up = (y_idx >= max_u);
        const uint u_idx = is_up ? (y_idx - max_u) : y_idx;
        const uint exp_id = uint(uniq_exp[u_idx]);
        if (exp_id == 0xFFFFFFFFu) return;

        const uint r_start = uint(route_offs[u_idx]);
        const uint r_end = uint(route_offs[u_idx + 1u]);
        const uint n_rt = min(r_end - r_start, 6u);
        if (n_rt == 0u) return;

        const device uchar* p_arena = is_up ? u_arena : g_arena;
        const device uint*  p_offs  = is_up ? u_offs  : g_offs;
        const device uchar* p_rates = is_up ? u_rates : g_rates;
        const device uchar* p_cids  = is_up ? u_cids  : g_cids;
        const device half*  p_luts  = is_up ? u_luts  : g_luts;
        const device half*  p_alpha = is_up ? u_alpha : g_alpha;
        {pa_sel}
        device float* p_out = is_up ? u_out : g_out;

        const uint cid = uint(p_cids[exp_id]);
        const uint rate_id = uint(p_rates[exp_id]);

        threadgroup half tg_lut[4096];
        const uint tid = thread_position_in_threadgroup.x;
        load_tg_lut_u4(tid, {threads}u, p_luts + ulong(cid) * 4096ul, tg_lut);

        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint m_tile = threadgroup_position_in_grid.x * {m_tiles_per_tg}u + sg;
        if (m_tile >= 72u) return;

        const uint kt = 144u;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;

        uint rts[6];
        ulong x_offs[6];
        for (uint j = 0u; j < n_rt; ++j) {{
            uint rt = uint(sorted_rt[r_start + j]);
            rts[j] = rt;
            x_offs[j] = ulong(rt >> 3) * 2304ul;
        }}

        const uint n_u32 = VAR_RATE_U32[rate_id];
        const device uint* tile_u32 = reinterpret_cast<const device uint*>(p_arena + ulong(p_offs[exp_id]))
                                    + ulong(m_tile) * ulong(kt) * ulong(n_u32);

        float sums[6];
        var_tg8k_dispatch_multi(rate_id, tile_u32, kt, lane, local_c0, tg_lut, x, x_offs, n_rt, sums);

        if ((lane & 1u) == 0u) {{
            uint row = m_tile * 16u + local_r;
            float a = float(p_alpha[ulong(exp_id) * 1152ul + ulong(row)]);
            {pass_mul}
            for (uint j = 0u; j < n_rt; ++j) {{
                p_out[ulong(rts[j]) * 1152ul + ulong(row)] = sums[j] * a;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_var_moe_gu_dedup_m{m_tiles_per_tg}_pa{int(has_pass_alpha)}",
        input_names=inputs,
        output_names=["g_out", "u_out"],
        source=src,
        header=VAR_DECODE_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def var_tg8k_moe_gate_up_dedup_smallb(
    x: mx.array,
    g_arena: mx.array, g_offs: mx.array, g_rates: mx.array, g_cids: mx.array, g_luts: mx.array, g_alpha: mx.array,
    u_arena: mx.array, u_offs: mx.array, u_rates: mx.array, u_cids: mx.array, u_luts: mx.array, u_alpha: mx.array,
    uniq_exp: mx.array, route_offs: mx.array, sorted_rt: mx.array,
    b: int,
    *,
    g_pa: mx.array | None = None,
    u_pa: mx.array | None = None,
    m_tiles_per_tg: int = 4,
) -> Tuple[mx.array, mx.array]:
    has_pa = g_pa is not None
    mt = 72
    grid_x = ((mt + m_tiles_per_tg - 1) // m_tiles_per_tg) * (m_tiles_per_tg * 32)
    max_u = int(uniq_exp.shape[0])
    k = _get_var_moe_gate_up_dedup_kernel(m_tiles_per_tg, has_pa)
    inp = [
        x.reshape(b, 2304).astype(mx.float32),
        g_arena, g_offs, g_rates, g_cids, g_luts, g_alpha,
        u_arena, u_offs, u_rates, u_cids, u_luts, u_alpha,
    ]
    if has_pa:
        inp.extend([g_pa, u_pa])
    inp.extend([uniq_exp, route_offs, sorted_rt])
    g_o, u_o = k(
        inputs=inp,
        grid=(grid_x, 2 * max_u, 1),
        threadgroup=(m_tiles_per_tg * 32, 1, 1),
        output_shapes=[(b * 8, 1152), (b * 8, 1152)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return g_o.reshape(b, 8, 1152), u_o.reshape(b, 8, 1152)


# ---------------------------------------------------------------------------
# 5. Fused Variable-Rate Embedding Lookup (2.25 bpw 16-block & 1.75 bpw 8-block)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_var_embed_lookup_kernel(rate_id: int, apply_norm: bool):
    n_u32 = 2 * QUAD_BITS[rate_id]
    u32_per_row = 9 * n_u32
    if apply_norm:
        inputs = ["token_ids", "bits", "luts", "row_alpha", "row_cid", "signs", "embed_norm_w"]
        epilogue = r"""
            float sq = 0.0f;
            float bf_v[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint pos = blk_off + lane * 8u + i;
                float val = float(bfloat16_t(v[i] * signs[pos]));
                bf_v[i] = val;
                sq = metal::fma(val, val, sq);
            }
            sq = metal::simd_sum(sq);
            threadgroup float sm[9];
            if (lane == 0u) sm[sg] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7] + sm[8];
            float inv_r = metal::rsqrt(tot / 2304.0f + 1e-6f);
            ulong out_base = ulong(b) * 2304ul + ulong(blk_off) + ulong(lane) * 8ul;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint pos = blk_off + lane * 8u + i;
                out[out_base + i] = bfloat16_t(bf_v[i] * inv_r * float(embed_norm_w[pos]));
            }
        """
    else:
        inputs = ["token_ids", "bits", "luts", "row_alpha", "row_cid", "signs"]
        epilogue = r"""
            ulong out_base = ulong(b) * 2304ul + ulong(blk_off) + ulong(lane) * 8ul;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint pos = blk_off + lane * 8u + i;
                out[out_base + i] = float(v[i] * signs[pos]);
            }
        """

    src = f"""
        const uint b = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tok = min(uint(token_ids[b]), uint(row_alpha_shape[0]) - 1u);
        const uint cid = uint(row_cid[tok]);
        const float alpha = float(row_alpha[tok]);
        const device half* lut = luts + ulong(cid) * 4096ul;
        const device uint* blk_u32 = reinterpret_cast<const device uint*>(bits)
                                   + ulong(tok) * {u32_per_row}ul + ulong(sg) * {n_u32}ul;

        LaneBitMap bm = make_lane_bitmap<{rate_id}u>(lane);
        uint idx[8];
        decode_block_8idx<{rate_id}u>(blk_u32, lane, bm, idx);
        float v[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            v[i] = float(lut[idx[i]]) * alpha;
        }}
        bfly_256_simd(v, lane);
        const uint blk_off = sg * 256u;
        {epilogue}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_var_embed_v2_r{rate_id}_norm{int(apply_norm)}",
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=VAR_DECODE_METAL_HEADER + "\n" + BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def var_embed_lookup(
    token_ids: mx.array,
    bits: mx.array,
    luts: mx.array,
    row_alpha: mx.array,
    row_cid: mx.array,
    signs: mx.array,
    embed_norm_w: mx.array | None = None,
    *,
    embed_bpw: float = 2.25,
) -> mx.array:
    orig = token_ids.shape
    flat = token_ids.reshape(-1).astype(mx.uint32)
    b = int(flat.shape[0])
    rid = bpw_to_rate_id(embed_bpw)
    apply_norm = embed_norm_w is not None
    k = _get_var_embed_lookup_kernel(rid, apply_norm)
    inp = (
        [flat, bits.reshape(-1), luts, row_alpha, row_cid, signs, embed_norm_w]
        if apply_norm
        else [flat, bits.reshape(-1), luts, row_alpha, row_cid, signs]
    )
    out_dt = mx.bfloat16 if apply_norm else mx.float32
    y = k(
        inputs=inp,
        grid=(288, b, 1),
        threadgroup=(288, 1, 1),
        output_shapes=[(b, 2304)],
        output_dtypes=[out_dt],
    )[0]
    return y.reshape(*orig, 2304)


__all__ = [
    "BYTES_PER_BLOCK",
    "CANONICAL_RATES",
    "FILE_CODE_TO_RATE_ID",
    "FILE_RATE_CODES",
    "QUAD_BITS",
    "VAR_DECODE_METAL_HEADER",
    "bpw_to_rate_id",
    "build_expert_arena_index",
    "gpu_build_dedup_csr",
    "var_embed_lookup",
    "var_tg8k_dense_gemv",
    "var_tg8k_dense_qkvg",
    "var_tg8k_moe_2d",
    "var_tg8k_moe_dedup_smallb",
    "var_tg8k_moe_gate_up_2d",
    "var_tg8k_moe_gate_up_dedup_smallb",
    "var_tg8k_moe_persistent_80tg",
    "var_unpack_dense_tile16",
    "var_unpack_indices",
    "var_unpack_moe_selected",
]
