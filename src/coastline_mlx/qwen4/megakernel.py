"""Stage 2-4 Persistent 40-TG Co-Resident Metal 3.2 Megakernels for Qwen4-35B-A3B (`B = 1` Decode).

Hardware contract (Apple M4 Max `applegpu_g16s`, 40 GPU cores, Metal 3.2):
  - Strictly `N_TG = 40` co-resident threadgroups (`<= 16-32 KB` TG SRAM per TG).
  - Sense-reversing Metal 3.2 `device coherent(device)` + `atomic_thread_fence(mem_device, seq_cst, device)`
    grid barrier (`grid_barrier_40tg`) with mandatory `16,000,000`-spin anti-deadlock watchdog.
  - Stage 1 champion `tg8k` inner loop (`8 KB` TG SRAM `tg_lut`, 2-way interleaved `float2 acc0, acc1`,
    zero paired-LUT RAM bloat, `486 Gweights/s` on M4 Max, `0.00e+00` FP32 parity).
"""
from __future__ import annotations

import functools
import math
import os
from typing import Tuple

import mlx.core as mx

from coastline_mlx.kernels.fused import _FUSED_MATH_HEADER
from coastline_mlx.qwen4.basis import _FWHT_POW2_HEADER
from coastline_mlx.qwen4.decode import is_apple_g13_gpu

_INV_SQRT_2048 = 1.0 / math.sqrt(2048.0)
_INV_SQRT_512 = 1.0 / math.sqrt(512.0)
_INV_SQRT_256 = 1.0 / math.sqrt(256.0)
_INV_SQRT_8192 = 1.0 / math.sqrt(8192.0)
_INV_SQRT_128 = 1.0 / math.sqrt(128.0)

_MEGAKERNEL_HEADER = _FWHT_POW2_HEADER + r"""
// -----------------------------------------------------------------------------
// Metal 3.2 Co-Resident 40-TG Sense-Reversing Grid Barrier with Watchdog
//   bar[0] = arrival counter, bar[1] = sense, bar[2] = watchdog abort flag
// -----------------------------------------------------------------------------
template <uint N_TG>
inline bool grid_barrier_ntg(
    uint tid,
    device atomic_uint* bar,
    thread uint& sense)
{
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        uint target = sense ^ 1u;
        uint arrived = atomic_fetch_add_explicit(&bar[0], 1u, memory_order_relaxed) + 1u;
        if (arrived == N_TG) {
            atomic_store_explicit(&bar[0], 0u, memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_store_explicit(&bar[1], target, memory_order_relaxed);
        } else {
            uint spins = 0u;
            while (atomic_load_explicit(&bar[1], memory_order_relaxed) != target) {
                if (++spins >= 16000000u) {
                    atomic_store_explicit(&bar[2], 1u, memory_order_relaxed);
                    break;
                }
            }
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
        sense = target;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    return atomic_load_explicit(&bar[2], memory_order_relaxed) != 0u;
}

inline bool grid_barrier_40tg(
    uint tid,
    device atomic_uint* bar,
    thread uint& sense)
{
    return grid_barrier_ntg<40u>(tid, bar, sense);
}

// -----------------------------------------------------------------------------
// Stage 1 Champion `tg8k` 2.00 bpw & 3.00 bpw 1-tile (8 weights/lane) FMA
// -----------------------------------------------------------------------------
inline void tg8k_tile_200(
    uint u,
    uint prev_lane,
    const threadgroup half* tg_lut,
    const device float* x_ptr,
    thread float2& acc0,
    thread float2& acc1)
{
    uint up = metal::simd_shuffle(u, ushort(prev_lane));
    uint w26 = ((up & 0x3FFu) << 16) | u;
    float4 xv0 = *reinterpret_cast<const device float4*>(x_ptr);
    float4 xv1 = *reinterpret_cast<const device float4*>(x_ptr + 4u);
    acc0 = metal::fma(float2(float(tg_lut[(w26 >> 14) & 0xFFFu]), float(tg_lut[(w26 >> 12) & 0xFFFu])), xv0.xy, acc0);
    acc1 = metal::fma(float2(float(tg_lut[(w26 >> 10) & 0xFFFu]), float(tg_lut[(w26 >>  8) & 0xFFFu])), xv0.zw, acc1);
    acc0 = metal::fma(float2(float(tg_lut[(w26 >>  6) & 0xFFFu]), float(tg_lut[(w26 >>  4) & 0xFFFu])), xv1.xy, acc0);
    acc1 = metal::fma(float2(float(tg_lut[(w26 >>  2) & 0xFFFu]), float(tg_lut[ w26        & 0xFFFu])), xv1.zw, acc1);
}

inline void tg8k_tile_300(
    uint u,
    uint prev_lane,
    const threadgroup half* tg_lut,
    const device float* x_ptr,
    thread float2& acc0,
    thread float2& acc1)
{
    uint up = metal::simd_shuffle(u, ushort(prev_lane));
    float4 xv0 = *reinterpret_cast<const device float4*>(x_ptr);
    float4 xv1 = *reinterpret_cast<const device float4*>(x_ptr + 4u);
    acc0 = metal::fma(float2(float(tg_lut[((up & 0x1FFu) << 3) | (u >> 21)]),
                             float(tg_lut[((up & 0x3Fu) << 6) | ((u >> 18) & 0x3Fu)])), xv0.xy, acc0);
    acc1 = metal::fma(float2(float(tg_lut[((up & 0x7u) << 9) | ((u >> 15) & 0x1FFu)]),
                             float(tg_lut[(u >> 12) & 0xFFFu])), xv0.zw, acc1);
    acc0 = metal::fma(float2(float(tg_lut[(u >>  9) & 0xFFFu]),
                             float(tg_lut[(u >>  6) & 0xFFFu])), xv1.xy, acc0);
    acc1 = metal::fma(float2(float(tg_lut[(u >>  3) & 0xFFFu]),
                             float(tg_lut[ u        & 0xFFFu])), xv1.zw, acc1);
}

inline void tg8k_tile_200_up(
    uint u,
    uint up,
    const threadgroup half* tg_lut,
    const device float* x_ptr,
    thread float2& acc0,
    thread float2& acc1)
{
    uint w26 = ((up & 0x3FFu) << 16) | u;
    float4 xv0 = *reinterpret_cast<const device float4*>(x_ptr);
    float4 xv1 = *reinterpret_cast<const device float4*>(x_ptr + 4u);
    acc0 = metal::fma(float2(float(tg_lut[(w26 >> 14) & 0xFFFu]), float(tg_lut[(w26 >> 12) & 0xFFFu])), xv0.xy, acc0);
    acc1 = metal::fma(float2(float(tg_lut[(w26 >> 10) & 0xFFFu]), float(tg_lut[(w26 >>  8) & 0xFFFu])), xv0.zw, acc1);
    acc0 = metal::fma(float2(float(tg_lut[(w26 >>  6) & 0xFFFu]), float(tg_lut[(w26 >>  4) & 0xFFFu])), xv1.xy, acc0);
    acc1 = metal::fma(float2(float(tg_lut[(w26 >>  2) & 0xFFFu]), float(tg_lut[ w26        & 0xFFFu])), xv1.zw, acc1);
}

inline float tg8k_block_200(
    const device uint4* p4,
    uint lane,
    uint prev_lane,
    const threadgroup half* tg_lut,
    const device float* x_kb,
    uint local_c0,
    thread float2& acc0,
    thread float2& acc1)
{
    uint4 c0 = p4[0];
    uint4 c1 = p4[32];
    const device float* x0 = x_kb + local_c0;
    // Packed-pair 32-bit shuffles upfront: 8 shuffles per 256-col superblock instead of 16 (bit-exact!)
    uint p0 = metal::simd_shuffle(c0.x, ushort(prev_lane));
    uint p1 = metal::simd_shuffle(c0.y, ushort(prev_lane));
    uint p2 = metal::simd_shuffle(c0.z, ushort(prev_lane));
    uint p3 = metal::simd_shuffle(c0.w, ushort(prev_lane));
    uint p4s = metal::simd_shuffle(c1.x, ushort(prev_lane));
    uint p5 = metal::simd_shuffle(c1.y, ushort(prev_lane));
    uint p6 = metal::simd_shuffle(c1.z, ushort(prev_lane));
    uint p7 = metal::simd_shuffle(c1.w, ushort(prev_lane));
    tg8k_tile_200_up(c0.x >> 16,      p0 >> 16,  tg_lut, x0 +   0u, acc0, acc1);
    tg8k_tile_200_up(c0.x & 0xFFFFu,  p0,        tg_lut, x0 +  16u, acc0, acc1);
    tg8k_tile_200_up(c0.y >> 16,      p1 >> 16,  tg_lut, x0 +  32u, acc0, acc1);
    tg8k_tile_200_up(c0.y & 0xFFFFu,  p1,        tg_lut, x0 +  48u, acc0, acc1);
    tg8k_tile_200_up(c0.z >> 16,      p2 >> 16,  tg_lut, x0 +  64u, acc0, acc1);
    tg8k_tile_200_up(c0.z & 0xFFFFu,  p2,        tg_lut, x0 +  80u, acc0, acc1);
    tg8k_tile_200_up(c0.w >> 16,      p3 >> 16,  tg_lut, x0 +  96u, acc0, acc1);
    tg8k_tile_200_up(c0.w & 0xFFFFu,  p3,        tg_lut, x0 + 112u, acc0, acc1);
    tg8k_tile_200_up(c1.x >> 16,      p4s >> 16, tg_lut, x0 + 128u, acc0, acc1);
    tg8k_tile_200_up(c1.x & 0xFFFFu,  p4s,       tg_lut, x0 + 144u, acc0, acc1);
    tg8k_tile_200_up(c1.y >> 16,      p5 >> 16,  tg_lut, x0 + 160u, acc0, acc1);
    tg8k_tile_200_up(c1.y & 0xFFFFu,  p5,        tg_lut, x0 + 176u, acc0, acc1);
    tg8k_tile_200_up(c1.z >> 16,      p6 >> 16,  tg_lut, x0 + 192u, acc0, acc1);
    tg8k_tile_200_up(c1.z & 0xFFFFu,  p6,        tg_lut, x0 + 208u, acc0, acc1);
    tg8k_tile_200_up(c1.w >> 16,      p7 >> 16,  tg_lut, x0 + 224u, acc0, acc1);
    tg8k_tile_200_up(c1.w & 0xFFFFu,  p7,        tg_lut, x0 + 240u, acc0, acc1);
    return 0.0f;
}

inline void tg8k_block_300(
    const device uint4* p4,
    uint lane,
    uint prev_lane,
    const threadgroup half* tg_lut,
    const device float* x_kb,
    uint local_c0,
    thread float2& acc0,
    thread float2& acc1)
{
    uint4 c0 = p4[0];
    uint4 c1 = p4[32];
    uint4 c2 = p4[64];
    const device float* x0 = x_kb + local_c0;
    tg8k_tile_300(c0.x >> 8,                                prev_lane, tg_lut, x0 +   0u, acc0, acc1);
    tg8k_tile_300(((c0.x & 0xFFu) << 16) | (c0.y >> 16),    prev_lane, tg_lut, x0 +  16u, acc0, acc1);
    tg8k_tile_300(((c0.y & 0xFFFFu) << 8) | (c0.z >> 24),   prev_lane, tg_lut, x0 +  32u, acc0, acc1);
    tg8k_tile_300(c0.z & 0xFFFFFFu,                         prev_lane, tg_lut, x0 +  48u, acc0, acc1);
    tg8k_tile_300(c0.w >> 8,                                prev_lane, tg_lut, x0 +  64u, acc0, acc1);
    tg8k_tile_300(((c0.w & 0xFFu) << 16) | (c1.x >> 16),    prev_lane, tg_lut, x0 +  80u, acc0, acc1);
    tg8k_tile_300(((c1.x & 0xFFFFu) << 8) | (c1.y >> 24),   prev_lane, tg_lut, x0 +  96u, acc0, acc1);
    tg8k_tile_300(c1.y & 0xFFFFFFu,                         prev_lane, tg_lut, x0 + 112u, acc0, acc1);
    tg8k_tile_300(c1.z >> 8,                                prev_lane, tg_lut, x0 + 128u, acc0, acc1);
    tg8k_tile_300(((c1.z & 0xFFu) << 16) | (c1.w >> 16),    prev_lane, tg_lut, x0 + 144u, acc0, acc1);
    tg8k_tile_300(((c1.w & 0xFFFFu) << 8) | (c2.x >> 24),   prev_lane, tg_lut, x0 + 160u, acc0, acc1);
    tg8k_tile_300(c2.x & 0xFFFFFFu,                         prev_lane, tg_lut, x0 + 176u, acc0, acc1);
    tg8k_tile_300(c2.y >> 8,                                prev_lane, tg_lut, x0 + 192u, acc0, acc1);
    tg8k_tile_300(((c2.y & 0xFFu) << 16) | (c2.z >> 16),    prev_lane, tg_lut, x0 + 208u, acc0, acc1);
    tg8k_tile_300(((c2.z & 0xFFFFu) << 8) | (c2.w >> 24),   prev_lane, tg_lut, x0 + 224u, acc0, acc1);
    tg8k_tile_300(c2.w & 0xFFFFFFu,                         prev_lane, tg_lut, x0 + 240u, acc0, acc1);
}

inline void tg8k_tile_200_coh(
    uint u,
    uint prev_lane,
    const threadgroup half* tg_lut,
    const device coherent(device) float* x_ptr,
    thread float2& acc0,
    thread float2& acc1)
{
    uint up = metal::simd_shuffle(u, ushort(prev_lane));
    uint w26 = ((up & 0x3FFu) << 16) | u;
    float2 x0 = float2(x_ptr[0], x_ptr[1]);
    float2 x1 = float2(x_ptr[2], x_ptr[3]);
    float2 x2 = float2(x_ptr[4], x_ptr[5]);
    float2 x3 = float2(x_ptr[6], x_ptr[7]);
    acc0 = metal::fma(float2(float(tg_lut[(w26 >> 14) & 0xFFFu]), float(tg_lut[(w26 >> 12) & 0xFFFu])), x0, acc0);
    acc1 = metal::fma(float2(float(tg_lut[(w26 >> 10) & 0xFFFu]), float(tg_lut[(w26 >>  8) & 0xFFFu])), x1, acc1);
    acc0 = metal::fma(float2(float(tg_lut[(w26 >>  6) & 0xFFFu]), float(tg_lut[(w26 >>  4) & 0xFFFu])), x2, acc0);
    acc1 = metal::fma(float2(float(tg_lut[(w26 >>  2) & 0xFFFu]), float(tg_lut[ w26        & 0xFFFu])), x3, acc1);
}

inline void tg8k_tile_300_coh(
    uint u,
    uint prev_lane,
    const threadgroup half* tg_lut,
    const device coherent(device) float* x_ptr,
    thread float2& acc0,
    thread float2& acc1)
{
    uint up = metal::simd_shuffle(u, ushort(prev_lane));
    float2 x0 = float2(x_ptr[0], x_ptr[1]);
    float2 x1 = float2(x_ptr[2], x_ptr[3]);
    float2 x2 = float2(x_ptr[4], x_ptr[5]);
    float2 x3 = float2(x_ptr[6], x_ptr[7]);
    acc0 = metal::fma(float2(float(tg_lut[((up & 0x1FFu) << 3) | (u >> 21)]),
                             float(tg_lut[((up & 0x3Fu) << 6) | ((u >> 18) & 0x3Fu)])), x0, acc0);
    acc1 = metal::fma(float2(float(tg_lut[((up & 0x7u) << 9) | ((u >> 15) & 0x1FFu)]),
                             float(tg_lut[(u >> 12) & 0xFFFu])), x1, acc1);
    acc0 = metal::fma(float2(float(tg_lut[(u >>  9) & 0xFFFu]),
                             float(tg_lut[(u >>  6) & 0xFFFu])), x2, acc0);
    acc1 = metal::fma(float2(float(tg_lut[(u >>  3) & 0xFFFu]),
                             float(tg_lut[ u        & 0xFFFu])), x3, acc1);
}

inline void tg8k_block_200_coh(
    const device uint4* p4,
    uint lane,
    uint prev_lane,
    const threadgroup half* tg_lut,
    const device coherent(device) float* x_kb,
    uint local_c0,
    thread float2& acc0,
    thread float2& acc1)
{
    uint4 c0 = p4[0];
    uint4 c1 = p4[32];
    const device coherent(device) float* x0 = x_kb + local_c0;
    tg8k_tile_200_coh(c0.x >> 16,      prev_lane, tg_lut, x0 +   0u, acc0, acc1);
    tg8k_tile_200_coh(c0.x & 0xFFFFu,  prev_lane, tg_lut, x0 +  16u, acc0, acc1);
    tg8k_tile_200_coh(c0.y >> 16,      prev_lane, tg_lut, x0 +  32u, acc0, acc1);
    tg8k_tile_200_coh(c0.y & 0xFFFFu,  prev_lane, tg_lut, x0 +  48u, acc0, acc1);
    tg8k_tile_200_coh(c0.z >> 16,      prev_lane, tg_lut, x0 +  64u, acc0, acc1);
    tg8k_tile_200_coh(c0.z & 0xFFFFu,  prev_lane, tg_lut, x0 +  80u, acc0, acc1);
    tg8k_tile_200_coh(c0.w >> 16,      prev_lane, tg_lut, x0 +  96u, acc0, acc1);
    tg8k_tile_200_coh(c0.w & 0xFFFFu,  prev_lane, tg_lut, x0 + 112u, acc0, acc1);
    tg8k_tile_200_coh(c1.x >> 16,      prev_lane, tg_lut, x0 + 128u, acc0, acc1);
    tg8k_tile_200_coh(c1.x & 0xFFFFu,  prev_lane, tg_lut, x0 + 144u, acc0, acc1);
    tg8k_tile_200_coh(c1.y >> 16,      prev_lane, tg_lut, x0 + 160u, acc0, acc1);
    tg8k_tile_200_coh(c1.y & 0xFFFFu,  prev_lane, tg_lut, x0 + 176u, acc0, acc1);
    tg8k_tile_200_coh(c1.z >> 16,      prev_lane, tg_lut, x0 + 192u, acc0, acc1);
    tg8k_tile_200_coh(c1.z & 0xFFFFu,  prev_lane, tg_lut, x0 + 208u, acc0, acc1);
    tg8k_tile_200_coh(c1.w >> 16,      prev_lane, tg_lut, x0 + 224u, acc0, acc1);
    tg8k_tile_200_coh(c1.w & 0xFFFFu,  prev_lane, tg_lut, x0 + 240u, acc0, acc1);
}

inline void tg8k_block_300_coh(
    const device uint4* p4,
    uint lane,
    uint prev_lane,
    const threadgroup half* tg_lut,
    const device coherent(device) float* x_kb,
    uint local_c0,
    thread float2& acc0,
    thread float2& acc1)
{
    uint4 c0 = p4[0];
    uint4 c1 = p4[32];
    uint4 c2 = p4[64];
    const device coherent(device) float* x0 = x_kb + local_c0;
    tg8k_tile_300_coh(c0.x >> 8,                                prev_lane, tg_lut, x0 +   0u, acc0, acc1);
    tg8k_tile_300_coh(((c0.x & 0xFFu) << 16) | (c0.y >> 16),    prev_lane, tg_lut, x0 +  16u, acc0, acc1);
    tg8k_tile_300_coh(((c0.y & 0xFFFFu) << 8) | (c0.z >> 24),   prev_lane, tg_lut, x0 +  32u, acc0, acc1);
    tg8k_tile_300_coh(c0.z & 0xFFFFFFu,                         prev_lane, tg_lut, x0 +  48u, acc0, acc1);
    tg8k_tile_300_coh(c0.w >> 8,                                prev_lane, tg_lut, x0 +  64u, acc0, acc1);
    tg8k_tile_300_coh(((c0.w & 0xFFu) << 16) | (c1.x >> 16),    prev_lane, tg_lut, x0 +  80u, acc0, acc1);
    tg8k_tile_300_coh(((c1.x & 0xFFFFu) << 8) | (c1.y >> 24),   prev_lane, tg_lut, x0 +  96u, acc0, acc1);
    tg8k_tile_300_coh(c1.y & 0xFFFFFFu,                         prev_lane, tg_lut, x0 + 112u, acc0, acc1);
    tg8k_tile_300_coh(c1.z >> 8,                                prev_lane, tg_lut, x0 + 128u, acc0, acc1);
    tg8k_tile_300_coh(((c1.z & 0xFFu) << 16) | (c1.w >> 16),    prev_lane, tg_lut, x0 + 144u, acc0, acc1);
    tg8k_tile_300_coh(((c1.w & 0xFFFFu) << 8) | (c2.x >> 24),   prev_lane, tg_lut, x0 + 160u, acc0, acc1);
    tg8k_tile_300_coh(c2.x & 0xFFFFFFu,                         prev_lane, tg_lut, x0 + 176u, acc0, acc1);
    tg8k_tile_300_coh(c2.y >> 8,                                prev_lane, tg_lut, x0 + 192u, acc0, acc1);
    tg8k_tile_300_coh(((c2.y & 0xFFu) << 16) | (c2.z >> 16),    prev_lane, tg_lut, x0 + 208u, acc0, acc1);
    tg8k_tile_300_coh(((c2.z & 0xFFFFu) << 8) | (c2.w >> 24),   prev_lane, tg_lut, x0 + 224u, acc0, acc1);
    tg8k_tile_300_coh(c2.w & 0xFFFFFFu,                         prev_lane, tg_lut, x0 + 240u, acc0, acc1);
}

inline void tg8k_tile_200_tgx(
    uint u,
    uint prev_lane,
    const threadgroup half* tg_lut,
    const threadgroup float* x_ptr,
    thread float2& acc0,
    thread float2& acc1)
{
    uint up = metal::simd_shuffle(u, ushort(prev_lane));
    uint w26 = ((up & 0x3FFu) << 16) | u;
    float4 xv0 = *reinterpret_cast<const threadgroup float4*>(x_ptr);
    float4 xv1 = *reinterpret_cast<const threadgroup float4*>(x_ptr + 4u);
    acc0 = metal::fma(float2(float(tg_lut[(w26 >> 14) & 0xFFFu]), float(tg_lut[(w26 >> 12) & 0xFFFu])), xv0.xy, acc0);
    acc1 = metal::fma(float2(float(tg_lut[(w26 >> 10) & 0xFFFu]), float(tg_lut[(w26 >>  8) & 0xFFFu])), xv0.zw, acc1);
    acc0 = metal::fma(float2(float(tg_lut[(w26 >>  6) & 0xFFFu]), float(tg_lut[(w26 >>  4) & 0xFFFu])), xv1.xy, acc0);
    acc1 = metal::fma(float2(float(tg_lut[(w26 >>  2) & 0xFFFu]), float(tg_lut[ w26        & 0xFFFu])), xv1.zw, acc1);
}

inline void tg8k_tile_300_tgx(
    uint u,
    uint prev_lane,
    const threadgroup half* tg_lut,
    const threadgroup float* x_ptr,
    thread float2& acc0,
    thread float2& acc1)
{
    uint up = metal::simd_shuffle(u, ushort(prev_lane));
    float4 xv0 = *reinterpret_cast<const threadgroup float4*>(x_ptr);
    float4 xv1 = *reinterpret_cast<const threadgroup float4*>(x_ptr + 4u);
    acc0 = metal::fma(float2(float(tg_lut[((up & 0x1FFu) << 3) | (u >> 21)]),
                             float(tg_lut[((up & 0x3Fu) << 6) | ((u >> 18) & 0x3Fu)])), xv0.xy, acc0);
    acc1 = metal::fma(float2(float(tg_lut[((up & 0x7u) << 9) | ((u >> 15) & 0x1FFu)]),
                             float(tg_lut[(u >> 12) & 0xFFFu])), xv0.zw, acc1);
    acc0 = metal::fma(float2(float(tg_lut[(u >>  9) & 0xFFFu]),
                             float(tg_lut[(u >>  6) & 0xFFFu])), xv1.xy, acc0);
    acc1 = metal::fma(float2(float(tg_lut[(u >>  3) & 0xFFFu]),
                             float(tg_lut[ u        & 0xFFFu])), xv1.zw, acc1);
}

inline void tg8k_block_200_tgx(
    const device uint4* p4,
    uint lane,
    uint prev_lane,
    const threadgroup half* tg_lut,
    const threadgroup float* x_kb,
    uint local_c0,
    thread float2& acc0,
    thread float2& acc1)
{
    uint4 c0 = p4[0];
    uint4 c1 = p4[32];
    const threadgroup float* x0 = x_kb + local_c0;
    tg8k_tile_200_tgx(c0.x >> 16,      prev_lane, tg_lut, x0 +   0u, acc0, acc1);
    tg8k_tile_200_tgx(c0.x & 0xFFFFu,  prev_lane, tg_lut, x0 +  16u, acc0, acc1);
    tg8k_tile_200_tgx(c0.y >> 16,      prev_lane, tg_lut, x0 +  32u, acc0, acc1);
    tg8k_tile_200_tgx(c0.y & 0xFFFFu,  prev_lane, tg_lut, x0 +  48u, acc0, acc1);
    tg8k_tile_200_tgx(c0.z >> 16,      prev_lane, tg_lut, x0 +  64u, acc0, acc1);
    tg8k_tile_200_tgx(c0.z & 0xFFFFu,  prev_lane, tg_lut, x0 +  80u, acc0, acc1);
    tg8k_tile_200_tgx(c0.w >> 16,      prev_lane, tg_lut, x0 +  96u, acc0, acc1);
    tg8k_tile_200_tgx(c0.w & 0xFFFFu,  prev_lane, tg_lut, x0 + 112u, acc0, acc1);
    tg8k_tile_200_tgx(c1.x >> 16,      prev_lane, tg_lut, x0 + 128u, acc0, acc1);
    tg8k_tile_200_tgx(c1.x & 0xFFFFu,  prev_lane, tg_lut, x0 + 144u, acc0, acc1);
    tg8k_tile_200_tgx(c1.y >> 16,      prev_lane, tg_lut, x0 + 160u, acc0, acc1);
    tg8k_tile_200_tgx(c1.y & 0xFFFFu,  prev_lane, tg_lut, x0 + 176u, acc0, acc1);
    tg8k_tile_200_tgx(c1.z >> 16,      prev_lane, tg_lut, x0 + 192u, acc0, acc1);
    tg8k_tile_200_tgx(c1.z & 0xFFFFu,  prev_lane, tg_lut, x0 + 208u, acc0, acc1);
    tg8k_tile_200_tgx(c1.w >> 16,      prev_lane, tg_lut, x0 + 224u, acc0, acc1);
    tg8k_tile_200_tgx(c1.w & 0xFFFFu,  prev_lane, tg_lut, x0 + 240u, acc0, acc1);
}

inline void tg8k_block_300_tgx(
    const device uint4* p4,
    uint lane,
    uint prev_lane,
    const threadgroup half* tg_lut,
    const threadgroup float* x_kb,
    uint local_c0,
    thread float2& acc0,
    thread float2& acc1)
{
    uint4 c0 = p4[0];
    uint4 c1 = p4[32];
    uint4 c2 = p4[64];
    const threadgroup float* x0 = x_kb + local_c0;
    tg8k_tile_300_tgx(c0.x >> 8,                                prev_lane, tg_lut, x0 +   0u, acc0, acc1);
    tg8k_tile_300_tgx(((c0.x & 0xFFu) << 16) | (c0.y >> 16),    prev_lane, tg_lut, x0 +  16u, acc0, acc1);
    tg8k_tile_300_tgx(((c0.y & 0xFFFFu) << 8) | (c0.z >> 24),   prev_lane, tg_lut, x0 +  32u, acc0, acc1);
    tg8k_tile_300_tgx(c0.z & 0xFFFFFFu,                         prev_lane, tg_lut, x0 +  48u, acc0, acc1);
    tg8k_tile_300_tgx(c0.w >> 8,                                prev_lane, tg_lut, x0 +  64u, acc0, acc1);
    tg8k_tile_300_tgx(((c0.w & 0xFFu) << 16) | (c1.x >> 16),    prev_lane, tg_lut, x0 +  80u, acc0, acc1);
    tg8k_tile_300_tgx(((c1.x & 0xFFFFu) << 8) | (c1.y >> 24),   prev_lane, tg_lut, x0 +  96u, acc0, acc1);
    tg8k_tile_300_tgx(c1.y & 0xFFFFFFu,                         prev_lane, tg_lut, x0 + 112u, acc0, acc1);
    tg8k_tile_300_tgx(c1.z >> 8,                                prev_lane, tg_lut, x0 + 128u, acc0, acc1);
    tg8k_tile_300_tgx(((c1.z & 0xFFu) << 16) | (c1.w >> 16),    prev_lane, tg_lut, x0 + 144u, acc0, acc1);
    tg8k_tile_300_tgx(((c1.w & 0xFFFFu) << 8) | (c2.x >> 24),   prev_lane, tg_lut, x0 + 160u, acc0, acc1);
    tg8k_tile_300_tgx(c2.x & 0xFFFFFFu,                         prev_lane, tg_lut, x0 + 176u, acc0, acc1);
    tg8k_tile_300_tgx(c2.y >> 8,                                prev_lane, tg_lut, x0 + 192u, acc0, acc1);
    tg8k_tile_300_tgx(((c2.y & 0xFFu) << 16) | (c2.z >> 16),    prev_lane, tg_lut, x0 + 208u, acc0, acc1);
    tg8k_tile_300_tgx(((c2.z & 0xFFFFu) << 8) | (c2.w >> 24),   prev_lane, tg_lut, x0 + 224u, acc0, acc1);
    tg8k_tile_300_tgx(c2.w & 0xFFFFFFu,                         prev_lane, tg_lut, x0 + 240u, acc0, acc1);
}

inline void load_tg_lut_256(uint tid, const device half* src_lut, threadgroup uint4* tg_u4) {
    const device uint4* s4 = reinterpret_cast<const device uint4*>(src_lut);
    tg_u4[tid]        = s4[tid];
    tg_u4[tid + 256u] = s4[tid + 256u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// -----------------------------------------------------------------------------
// Zero-TG-SRAM Paired-2Way 2.00 bpw (64 KB) & 3.00 bpw (128 KB) Block Helpers
// -----------------------------------------------------------------------------
inline void paired_tile_200(
    uint u, uint prev_lane, const device half2* plut, const device float* x_ptr,
    thread float2& acc0, thread float2& acc1)
{
    uint up = metal::simd_shuffle(u, ushort(prev_lane));
    uint w26 = ((up & 0x3FFu) << 16) | u;
    float4 xv0 = *reinterpret_cast<const device float4*>(x_ptr);
    float4 xv1 = *reinterpret_cast<const device float4*>(x_ptr + 4u);
    acc0 = metal::fma(float2(plut[(w26 >> 12) & 0x3FFFu]), xv0.xy, acc0);
    acc1 = metal::fma(float2(plut[(w26 >>  8) & 0x3FFFu]), xv0.zw, acc1);
    acc0 = metal::fma(float2(plut[(w26 >>  4) & 0x3FFFu]), xv1.xy, acc0);
    acc1 = metal::fma(float2(plut[ w26        & 0x3FFFu]), xv1.zw, acc1);
}

inline void paired_tile_300(
    uint u, uint prev_lane, const device half2* plut, const device float* x_ptr,
    thread float2& acc0, thread float2& acc1)
{
    uint up = metal::simd_shuffle(u, ushort(prev_lane));
    float4 xv0 = *reinterpret_cast<const device float4*>(x_ptr);
    float4 xv1 = *reinterpret_cast<const device float4*>(x_ptr + 4u);
    acc0 = metal::fma(float2(plut[((up & 0x1FFu) << 6) | (u >> 18)]), xv0.xy, acc0);
    acc1 = metal::fma(float2(plut[((up & 0x7u) << 12) | ((u >> 12) & 0xFFFu)]), xv0.zw, acc1);
    acc0 = metal::fma(float2(plut[(u >> 6) & 0x7FFFu]), xv1.xy, acc0);
    acc1 = metal::fma(float2(plut[ u       & 0x7FFFu]), xv1.zw, acc1);
}

inline void paired_block_300(
    const device uint4* p4, uint prev_lane, const device half2* plut,
    const device float* x_kb, uint local_c0, thread float2& acc0, thread float2& acc1)
{
    uint4 c0 = p4[0];
    uint4 c1 = p4[32];
    uint4 c2 = p4[64];
    const device float* x0 = x_kb + local_c0;
    paired_tile_300(c0.x >> 8,                                prev_lane, plut, x0 +   0u, acc0, acc1);
    paired_tile_300(((c0.x & 0xFFu) << 16) | (c0.y >> 16),    prev_lane, plut, x0 +  16u, acc0, acc1);
    paired_tile_300(((c0.y & 0xFFFFu) << 8) | (c0.z >> 24),   prev_lane, plut, x0 +  32u, acc0, acc1);
    paired_tile_300(c0.z & 0xFFFFFFu,                         prev_lane, plut, x0 +  48u, acc0, acc1);
    paired_tile_300(c0.w >> 8,                                prev_lane, plut, x0 +  64u, acc0, acc1);
    paired_tile_300(((c0.w & 0xFFu) << 16) | (c1.x >> 16),    prev_lane, plut, x0 +  80u, acc0, acc1);
    paired_tile_300(((c1.x & 0xFFFFu) << 8) | (c1.y >> 24),   prev_lane, plut, x0 +  96u, acc0, acc1);
    paired_tile_300(c1.y & 0xFFFFFFu,                         prev_lane, plut, x0 + 112u, acc0, acc1);
    paired_tile_300(c1.z >> 8,                                prev_lane, plut, x0 + 128u, acc0, acc1);
    paired_tile_300(((c1.z & 0xFFu) << 16) | (c1.w >> 16),    prev_lane, plut, x0 + 144u, acc0, acc1);
    paired_tile_300(((c1.w & 0xFFFFu) << 8) | (c2.x >> 24),   prev_lane, plut, x0 + 160u, acc0, acc1);
    paired_tile_300(c2.x & 0xFFFFFFu,                         prev_lane, plut, x0 + 176u, acc0, acc1);
    paired_tile_300(c2.y >> 8,                                prev_lane, plut, x0 + 192u, acc0, acc1);
    paired_tile_300(((c2.y & 0xFFu) << 16) | (c2.z >> 16),    prev_lane, plut, x0 + 208u, acc0, acc1);
    paired_tile_300(((c2.z & 0xFFFFu) << 8) | (c2.w >> 24),   prev_lane, plut, x0 + 224u, acc0, acc1);
    paired_tile_300(c2.w & 0xFFFFFFu,                         prev_lane, plut, x0 + 240u, acc0, acc1);
}
"""


# ==============================================================================
# Stage 2: 1-Launch 40-TG Persistent Unified 9-Slot MoE Megakernel
# ==============================================================================
# Scratchpad layout (device coherent(device) float*, 36864 floats = 144 KB):
#   [0 .. 2047]           : x_rot (2048)
#   [2048 .. 2303]        : router_logits (256)
#   [2304 .. 2311]        : exp_ids (8 uint32 bitcast as float)
#   [2312 .. 2320]        : exp_w (9 floats: 0..7 routed, 8 = s_gate)
#   [2560 .. 7167]        : g_rot (9 * 512 = 4608)
#   [7168 .. 11775]       : u_rot (9 * 512 = 4608)
#   [11776 .. 16383]      : mid_rot (9 * 512 = 4608)
#   [16384 .. 34815]      : down_slots (9 * 2048 = 18432)
# ==============================================================================


def _moe_9slot_source() -> str:
    """Body of the 9-slot MoE kernel: six phases separated by grid barriers.

    The persistent kernel runs it as written. The split path cuts it at the barriers
    into one launch per phase.
    """
    source = f"""
        const uint tg_id = threadgroup_position_in_grid.x;   // 0..79
        const uint tid   = thread_position_in_threadgroup.x; // 0..255 (8 SGs)
        const uint sg    = tid >> 5;                         // 0..7
        const uint lane  = tid & 31u;                        // 0..31
        const uint prev_lane = (lane + 31u) & 31u;
        const uint local_r   = lane >> 1;
        const uint local_c0  = (lane & 1u) << 3;

        device float* sc_raw = const_cast<device float*>(scratch_buf);
        device atomic_uint* bar = reinterpret_cast<device atomic_uint*>(sc_raw + 36864u);
        device coherent(device) float* sc = reinterpret_cast<device coherent(device) float*>(sc_raw);

        threadgroup uint4 tg_u4[512]; // 8 KB TG SRAM (tg_lut)
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        threadgroup float* smem_f = reinterpret_cast<threadgroup float*>(tg_u4);
        threadgroup float tg_x[2048]; // 8 KB TG SRAM (x_rot / mid_rot) -> total 16 KB/TG = 32 KB/core!

        uint sense = atomic_load_explicit(&bar[1], memory_order_relaxed);

        // PHASE 0: TG 0 = fwd_Basis_2048; TG 1 = s_gate; TG 2..65 = BF16 router (64 TGs x 4 rows = 256)
        if (tg_id == 0u) {{
            float v[8];
            uint block_off = sg * 256u;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint col = block_off + i * 32u + lane;
                v[i] = float(x_in[col]) * signs_all[col];
            }}
            fwht_256_unscaled(v, lane);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) smem_f[sg * 256u + i * 32u + lane] = v[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float u[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 8u; ++s) u[s] = smem_f[s * 256u + tid];
            fwht_8_in_reg(u);
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 8u; ++s) sc[s * 256u + tid] = u[s] * {_INV_SQRT_2048:.9g}f;
        }} else if (tg_id == 1u) {{
            float acc = 0.0f;
            for (uint c = tid; c < 2048u; c += 256u) {{
                acc = metal::fma(float(x_in[c]), float(shared_gate_w[c]), acc);
            }}
            float s_dot = metal::simd_sum(acc);
            if (lane == 0u) smem_f[sg] = s_dot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {{
                float tot = smem_f[0] + smem_f[1] + smem_f[2] + smem_f[3]
                          + smem_f[4] + smem_f[5] + smem_f[6] + smem_f[7];
                sc[2320u] = 1.0f / (1.0f + metal::exp(-tot));
            }}
        }} else if (tg_id >= 2u && tg_id < 66u) {{
            // 64 TGs x 4 rows = 256 rows; 2 SGs per row (sg 0..7 -> r_local = sg >> 1, half = sg & 1)
            uint r_local = sg >> 1;
            uint half_k  = sg & 1u;
            uint r = (tg_id - 2u) * 4u + r_local;
            const device bfloat16_t* wr = router_w + ulong(r) * 2048ul;
            float acc = 0.0f;
            for (uint c = half_k * 1024u + lane; c < (half_k + 1u) * 1024u; c += 32u) {{
                acc = metal::fma(float(x_in[c]), float(wr[c]), acc);
            }}
            float sum = metal::simd_sum(acc);
            if (lane == 0u) smem_f[sg] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 4u) {{
                sc[2048u + (tg_id - 2u) * 4u + tid] = smem_f[tid * 2u] + smem_f[tid * 2u + 1u];
            }}
        }}

        if (grid_barrier_ntg<80u>(tid, bar, sense)) return;

        // PHASE 1: TG 0 = softmax + exact Top-8 (< 1 us!)
        if (tg_id == 0u) {{
            float logit = sc[2048u + tid];
            float sg_max = metal::simd_max(logit);
            if (lane == 0u) smem_f[sg] = sg_max;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gmax = max(max(max(smem_f[0], smem_f[1]), max(smem_f[2], smem_f[3])),
                             max(max(smem_f[4], smem_f[5]), max(smem_f[6], smem_f[7])));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float ex = metal::exp(logit - gmax);
            float sg_sum = metal::simd_sum(ex);
            if (lane == 0u) smem_f[sg] = sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv_sum = 1.0f / (smem_f[0] + smem_f[1] + smem_f[2] + smem_f[3]
                                  + smem_f[4] + smem_f[5] + smem_f[6] + smem_f[7]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            smem_f[tid] = ex * inv_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {{
                uint top_i[8];
                float top_v[8];
                float w_sum = 0.0f;
                for (uint k = 0u; k < 8u; ++k) {{
                    float best_v = -1.0f;
                    uint best_i = 0u;
                    for (uint e = 0u; e < 256u; ++e) {{
                        float pv = smem_f[e];
                        if (pv > best_v) {{ best_v = pv; best_i = e; }}
                    }}
                    top_i[k] = best_i;
                    top_v[k] = best_v;
                    w_sum += best_v;
                    smem_f[best_i] = -2.0f;
                }}
                float inv_w = 1.0f / w_sum;
                for (uint k = 0u; k < 8u; ++k) {{
                    sc[2304u + k] = as_type<float>(top_i[k]);
                    sc[2312u + k] = top_v[k] * inv_w;
                }}
            }}
        }}

        if (grid_barrier_ntg<80u>(tid, bar, sense)) return;

        // PHASE 2: ALL 9 SLOTS gate + up SIMULTANEOUSLY across 72 TGs (90% GPU!)
        //   TG 0..63  : 8 routed experts x (gate, up) x 4 TGs/proj (2.00 bpw, 1 M-tile/SG)
        //   TG 64..71 : shared_gate (64..67) + shared_up (68..71) (3.00 bpw, 1 M-tile/SG)
        if (tg_id < 64u) {{
            uint pair_id = tg_id >> 2;   // 0..15
            uint chunk   = tg_id & 3u;   // 0..3 (8 M-tiles per TG)
            uint slot    = pair_id & 7u; // 0..7
            bool is_up   = (pair_id >= 8u);
            uint e_idx   = as_type<uint>(sc[2304u + slot]);
            uint cid     = uint(is_up ? up_cid[e_idx] : gate_cid[e_idx]);
            const device half* src_lut = (is_up ? up_luts : gate_luts) + ulong(cid) * 4096ul;
            const device uint32_t* src_soa = is_up ? up_soa : gate_soa;
            const device half* src_alpha = (is_up ? up_alpha : gate_alpha) + ulong(e_idx) * 512ul;
            uint out_base = (is_up ? 7168u : 2560u) + slot * 512u;

            load_tg_lut_256(tid, src_lut, tg_u4);
            for (uint c = tid; c < 2048u; c += 256u) tg_x[c] = sc[c];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint m_tile = chunk * 8u + sg;
            float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
            ulong exp_mt_base = (ulong(e_idx) * 32ul + ulong(m_tile)) * 8ul;
            for (uint kb = 0u; kb < 8u; ++kb) {{
                ulong blk = exp_mt_base + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(src_soa) + (blk * 2ul) * 32ul + ulong(lane);
                tg8k_block_200_tgx(p4, lane, prev_lane, tg_lut, tg_x + kb * 256u, local_c0, acc0, acc1);
            }}
            float2 s2 = acc0 + acc1;
            float acc = s2.x + s2.y;
            acc += metal::simd_shuffle_xor(acc, ushort(1));
            if ((lane & 1u) == 0u) {{
                uint row = m_tile * 16u + local_r;
                sc[out_base + row] = acc * float(src_alpha[row]);
            }}
        }} else if (tg_id < 72u) {{
            bool is_up = (tg_id >= 68u);
            uint chunk = is_up ? (tg_id - 68u) : (tg_id - 64u);
            const device half* src_lut = is_up ? sh_up_lut : sh_gate_lut;
            const device uint32_t* src_soa = is_up ? sh_up_soa : sh_gate_soa;
            const device half* src_alpha = is_up ? sh_up_alpha : sh_gate_alpha;
            uint out_base = is_up ? (7168u + 8u * 512u) : (2560u + 8u * 512u);

            load_tg_lut_256(tid, src_lut, tg_u4);
            for (uint c = tid; c < 2048u; c += 256u) tg_x[c] = sc[c];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint m_tile = chunk * 8u + sg;
            float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
            for (uint kb = 0u; kb < 8u; ++kb) {{
                ulong blk = ulong(m_tile) * 8ul + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(src_soa) + (blk * 3ul) * 32ul + ulong(lane);
                tg8k_block_300_tgx(p4, lane, prev_lane, tg_lut, tg_x + kb * 256u, local_c0, acc0, acc1);
            }}
            float2 s2 = acc0 + acc1;
            float acc = s2.x + s2.y;
            acc += metal::simd_shuffle_xor(acc, ushort(1));
            if ((lane & 1u) == 0u) {{
                uint row = m_tile * 16u + local_r;
                sc[out_base + row] = acc * float(src_alpha[row]);
            }}
        }}

        if (grid_barrier_ntg<80u>(tid, bar, sense)) return;

        // PHASE 3: TG 0..8 (SG 0) = ALL 9 SLOTS inv_Basis_512 + SwiGLU + fwd_Basis_512
        if (tg_id < 9u && sg == 0u) {{
            uint slot = tg_id;
            float vg[16], vu[16];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 16u; ++i) {{
                uint col = i * 32u + lane;
                vg[i] = sc[2560u + slot * 512u + col];
                vu[i] = sc[7168u + slot * 512u + col];
            }}
            fwht_512_unscaled(vg, lane);
            fwht_512_unscaled(vu, lane);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 16u; ++i) {{
                uint col = i * 32u + lane;
                float sl = signs_all[4096u + col] * {_INV_SQRT_512:.9g}f;
                float gv = vg[i] * sl;
                float uv = vu[i] * sl;
                vg[i] = ((gv / (1.0f + metal::exp(-gv))) * uv) * signs_all[4608u + col];
            }}
            fwht_512_unscaled(vg, lane);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 16u; ++i) {{
                uint col = i * 32u + lane;
                sc[11776u + slot * 512u + col] = vg[i] * {_INV_SQRT_512:.9g}f;
            }}
        }}

        if (grid_barrier_ntg<80u>(tid, bar, sense)) return;

        // PHASE 4: TG 0..71 = 9 slots x 8 TGs/slot (16 M-tiles/TG = 2/SG -> 2x occupancy!)
        if (tg_id < 72u) {{
            uint slot  = tg_id >> 3;  // 0..8
            uint chunk = tg_id & 7u;  // 0..7 (16 M-tiles per chunk = 256 rows)
            const device coherent(device) float* mid_ptr = sc + 11776u + slot * 512u;
            uint out_base = 16384u + slot * 2048u;
            tg_x[tid]        = mid_ptr[tid];
            tg_x[tid + 256u] = mid_ptr[tid + 256u];

            if (slot < 8u) {{
                uint e_idx = as_type<uint>(sc[2304u + slot]);
                uint cid   = uint(down_cid[e_idx]);
                load_tg_lut_256(tid, down_luts + ulong(cid) * 4096ul, tg_u4);
                const device half* src_alpha = down_alpha + ulong(e_idx) * 2048ul;
                for (uint mi = 0u; mi < 2u; ++mi) {{
                    uint m_tile = chunk * 16u + mi * 8u + sg;
                    float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
                    ulong exp_mt_base = (ulong(e_idx) * 128ul + ulong(m_tile)) * 2ul;
                    MLX_MTL_PRAGMA_UNROLL
                    for (uint kb = 0u; kb < 2u; ++kb) {{
                        ulong blk = exp_mt_base + ulong(kb);
                        const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk * 3ul) * 32ul + ulong(lane);
                        tg8k_block_300_tgx(p4, lane, prev_lane, tg_lut, tg_x + kb * 256u, local_c0, acc0, acc1);
                    }}
                    float2 s2 = acc0 + acc1;
                    float acc = s2.x + s2.y;
                    acc += metal::simd_shuffle_xor(acc, ushort(1));
                    if ((lane & 1u) == 0u) {{
                        uint row = m_tile * 16u + local_r;
                        sc[out_base + row] = acc * float(src_alpha[row]);
                    }}
                }}
            }} else {{
                load_tg_lut_256(tid, sh_down_lut, tg_u4);
                for (uint mi = 0u; mi < 2u; ++mi) {{
                    uint m_tile = chunk * 16u + mi * 8u + sg;
                    float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
                    MLX_MTL_PRAGMA_UNROLL
                    for (uint kb = 0u; kb < 2u; ++kb) {{
                        ulong blk = ulong(m_tile) * 2ul + ulong(kb);
                        const device uint4* p4 = reinterpret_cast<const device uint4*>(sh_down_soa) + (blk * 3ul) * 32ul + ulong(lane);
                        tg8k_block_300_tgx(p4, lane, prev_lane, tg_lut, tg_x + kb * 256u, local_c0, acc0, acc1);
                    }}
                    float2 s2 = acc0 + acc1;
                    float acc = s2.x + s2.y;
                    acc += metal::simd_shuffle_xor(acc, ushort(1));
                    if ((lane & 1u) == 0u) {{
                        uint row = m_tile * 16u + local_r;
                        sc[out_base + row] = acc * float(sh_down_alpha[row]);
                    }}
                }}
            }}
        }}

        if (grid_barrier_ntg<80u>(tid, bar, sense)) return;

        // PHASE 5: TG 0 = 9-slot weighted sum + inv_Basis_2048 -> out[2048] BF16
        if (tg_id == 0u) {{
            float w[9];
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 9u; ++s) w[s] = sc[2312u + s];

            float v[8];
            uint block_off = sg * 256u;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint col = block_off + i * 32u + lane;
                float sum = 0.0f;
                MLX_MTL_PRAGMA_UNROLL
                for (uint s = 0u; s < 9u; ++s) {{
                    sum = metal::fma(sc[16384u + s * 2048u + col], w[s], sum);
                }}
                v[i] = sum;
            }}
            fwht_256_unscaled(v, lane);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) smem_f[sg * 256u + i * 32u + lane] = v[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float iw0 = float(inj_w[0]), iw1 = float(inj_w[1]), iw2 = float(inj_w[2]), iw3 = float(inj_w[3]);
            float u[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 8u; ++s) u[s] = smem_f[s * 256u + tid];
            fwht_8_in_reg(u);
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 8u; ++s) {{
                uint col = s * 256u + tid;
                float sub_v = float(bfloat16_t(u[s] * {_INV_SQRT_2048:.9g}f * signs_all[2048u + col]));
                hyper_out[0u * 2048u + col] = bfloat16_t(float(hyper_in[0u * 2048u + col]) + sub_v * iw0);
                hyper_out[1u * 2048u + col] = bfloat16_t(float(hyper_in[1u * 2048u + col]) + sub_v * iw1);
                hyper_out[2u * 2048u + col] = bfloat16_t(float(hyper_in[2u * 2048u + col]) + sub_v * iw2);
                hyper_out[3u * 2048u + col] = bfloat16_t(float(hyper_in[3u * 2048u + col]) + sub_v * iw3);
            }}
        }}
    """
    return source


_MOE_INPUT_NAMES = [
    "x_in", "hyper_in", "inj_w",
    "router_w", "shared_gate_w",
    "signs_all",
    "sh_gate_soa", "sh_gate_lut", "sh_gate_alpha",
    "sh_up_soa",   "sh_up_lut",   "sh_up_alpha",
    "sh_down_soa", "sh_down_lut", "sh_down_alpha",
    "gate_soa", "gate_luts", "gate_alpha", "gate_cid",
    "up_soa",   "up_luts",   "up_alpha",   "up_cid",
    "down_soa", "down_luts", "down_alpha", "down_cid",
    "scratch_buf",
]


@functools.lru_cache(maxsize=None)
def _get_megakernel_moe_9slot_80tg():
    """80-TG x 256-thread (2 TGs/core x 8 KB TG SRAM = 16 KB/core -> 100% co-resident on M4 Max!)
    1-launch persistent unified 9-slot MoE megakernel. Doubles occupancy vs 40x256!
    """
    return mx.fast.metal_kernel(
        name="qwen4_megakernel_moe_9slot_80tg_inj_noinit",
        input_names=_MOE_INPUT_NAMES,
        output_names=["hyper_out"],
        source=_moe_9slot_source(),
        header=_MEGAKERNEL_HEADER,
        ensure_row_contiguous=True,
    )


# Threadgroups each phase uses: router (66), top-8 (1), gate/up (72), SwiGLU (9), down (72), combine (1).
_MOE_PHASE_TGS = (66, 1, 72, 9, 72, 1)
_MOE_BAR_DECL = "device atomic_uint* bar = reinterpret_cast<device atomic_uint*>(sc_raw + 36864u);"
_MOE_SENSE_DECL = "uint sense = atomic_load_explicit(&bar[1], memory_order_relaxed);"
_MOE_GRID_BARRIER = "if (grid_barrier_ntg<80u>(tid, bar, sense)) return;"

# Phases 0-4 emit this array and the next phase takes it as an input. It carries no data,
# but the dependency makes MLX put a memory barrier between launches, so each phase sees
# the previous phase's writes to the scratch buffer. 4096 words keeps it out of constant space.
_MOE_DEP_SHAPE = (4096,)


@functools.lru_cache(maxsize=None)
def _get_moe_9slot_phase_kernels() -> Tuple:
    """Six kernels, one per phase of the 9-slot MoE kernel, with no grid barrier.

    Every phase rebuilds its threadgroup memory from the scratch buffer, so the kernel
    splits at its barriers without changing any math.
    """
    head, body = _moe_9slot_source().split(_MOE_SENSE_DECL, 1)
    head = head.replace(_MOE_BAR_DECL, "")
    phases = body.split(_MOE_GRID_BARRIER)
    assert len(phases) == len(_MOE_PHASE_TGS), f"expected 6 MoE phases, found {len(phases)}"
    kernels = []
    for i, phase in enumerate(phases):
        last = i == len(phases) - 1
        kernels.append(mx.fast.metal_kernel(
            name=f"qwen4_moe_9slot_phase{i}",
            input_names=_MOE_INPUT_NAMES + ([] if i == 0 else ["dep_in"]),
            output_names=["hyper_out"] if last else ["dep_out"],
            source=head + phase,
            header=_MEGAKERNEL_HEADER,
            ensure_row_contiguous=True,
        ))
    return tuple(kernels)


_PERSIST_MOE_BUFS: dict[int, mx.array] = {}
_MOE_SIGNS_CACHE: dict[tuple[int, int, int, int], mx.array] = {}


def megakernel_moe_9slot_80tg(
    x_in: mx.array,
    hyper_in: mx.array,
    inj_w: mx.array,
    router_w: mx.array,
    shared_gate_w: mx.array,
    signs_h_right: mx.array,
    signs_h_left: mx.array,
    signs_i_left: mx.array,
    signs_i_right: mx.array,
    sh_gate_soa: mx.array, sh_gate_lut: mx.array, sh_gate_alpha: mx.array,
    sh_up_soa: mx.array,   sh_up_lut: mx.array,   sh_up_alpha: mx.array,
    sh_down_soa: mx.array, sh_down_lut: mx.array, sh_down_alpha: mx.array,
    gate_soa: mx.array, gate_luts: mx.array, gate_alpha: mx.array, gate_cid: mx.array,
    up_soa: mx.array,   up_luts: mx.array,   up_alpha: mx.array,   up_cid: mx.array,
    down_soa: mx.array, down_luts: mx.array, down_alpha: mx.array, down_cid: mx.array,
) -> Tuple[mx.array, mx.array]:
    """80-TG x 256-thread 1-launch persistent unified 9-slot MoE + HC Residual Inject (ZERO init_value=0!)."""
    key = (id(signs_h_right), id(signs_h_left), id(signs_i_left), id(signs_i_right))
    signs_all = _MOE_SIGNS_CACHE.get(key)
    if signs_all is None:
        signs_all = mx.contiguous(mx.concatenate([signs_h_right, signs_h_left, signs_i_left, signs_i_right], axis=0))
        mx.eval(signs_all)
        _MOE_SIGNS_CACHE[key] = signs_all
    lkey = id(gate_soa)
    sc_buf = _PERSIST_MOE_BUFS.get(lkey)
    if sc_buf is None:
        sc_buf = mx.zeros((36868,), dtype=mx.float32)  # > 64 KB -> device space; last 4 words = bar_state!
        mx.eval(sc_buf)
        _PERSIST_MOE_BUFS[lkey] = sc_buf
    k = _get_megakernel_moe_9slot_80tg()
    hyper_out = k(
        inputs=[
            x_in.reshape(2048).astype(mx.bfloat16),
            hyper_in.reshape(8192).astype(mx.bfloat16),
            inj_w.reshape(4).astype(mx.bfloat16),
            router_w,
            shared_gate_w.reshape(2048),
            signs_all,
            sh_gate_soa, sh_gate_lut, sh_gate_alpha,
            sh_up_soa,   sh_up_lut,   sh_up_alpha,
            sh_down_soa, sh_down_lut, sh_down_alpha,
            gate_soa, gate_luts, gate_alpha, gate_cid,
            up_soa,   up_luts,   up_alpha,   up_cid,
            down_soa, down_luts, down_alpha, down_cid,
            sc_buf,
        ],
        grid=(80 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 1, 8192)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return hyper_out, sc_buf


def moe_9slot_split(
    x_in: mx.array,
    hyper_in: mx.array,
    inj_w: mx.array,
    router_w: mx.array,
    shared_gate_w: mx.array,
    signs_h_right: mx.array,
    signs_h_left: mx.array,
    signs_i_left: mx.array,
    signs_i_right: mx.array,
    sh_gate_soa: mx.array, sh_gate_lut: mx.array, sh_gate_alpha: mx.array,
    sh_up_soa: mx.array,   sh_up_lut: mx.array,   sh_up_alpha: mx.array,
    sh_down_soa: mx.array, sh_down_lut: mx.array, sh_down_alpha: mx.array,
    gate_soa: mx.array, gate_luts: mx.array, gate_alpha: mx.array, gate_cid: mx.array,
    up_soa: mx.array,   up_luts: mx.array,   up_alpha: mx.array,   up_cid: mx.array,
    down_soa: mx.array, down_luts: mx.array, down_alpha: mx.array, down_cid: mx.array,
) -> Tuple[mx.array, mx.array]:
    """Same computation as `megakernel_moe_9slot_80tg`, as six chained launches.

    Launch boundaries replace the grid barriers, so no threadgroup waits on another and
    the result does not depend on how many threadgroups the GPU runs at once.
    """
    key = (id(signs_h_right), id(signs_h_left), id(signs_i_left), id(signs_i_right))
    signs_all = _MOE_SIGNS_CACHE.get(key)
    if signs_all is None:
        signs_all = mx.contiguous(mx.concatenate([signs_h_right, signs_h_left, signs_i_left, signs_i_right], axis=0))
        mx.eval(signs_all)
        _MOE_SIGNS_CACHE[key] = signs_all
    # Allocate per-call scratch so two lazy moe_9slot_split invocations sharing the same
    # layer weights never alias or overwrite each other's intermediate activations/routing.
    sc_buf = mx.zeros((36868,), dtype=mx.float32)
    inputs = [
        x_in.reshape(2048).astype(mx.bfloat16),
        hyper_in.reshape(8192).astype(mx.bfloat16),
        inj_w.reshape(4).astype(mx.bfloat16),
        router_w,
        shared_gate_w.reshape(2048),
        signs_all,
        sh_gate_soa, sh_gate_lut, sh_gate_alpha,
        sh_up_soa,   sh_up_lut,   sh_up_alpha,
        sh_down_soa, sh_down_lut, sh_down_alpha,
        gate_soa, gate_luts, gate_alpha, gate_cid,
        up_soa,   up_luts,   up_alpha,   up_cid,
        down_soa, down_luts, down_alpha, down_cid,
        sc_buf,
    ]
    kernels = _get_moe_9slot_phase_kernels()
    dep = None
    for i, (k, n_tg) in enumerate(zip(kernels, _MOE_PHASE_TGS)):
        last = i == len(kernels) - 1
        dep = k(
            inputs=inputs if dep is None else inputs + [dep],
            grid=(n_tg * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, 1, 8192)] if last else [_MOE_DEP_SHAPE],
            output_dtypes=[mx.bfloat16] if last else [mx.uint32],
        )[0]
    return dep, sc_buf


def resolve_moe_kernel_mode() -> str:
    """Resolve `COASTLINE_MOE_KERNEL` (`auto`, `persistent`, `split`, or `split_v2`).

    `auto` (default) selects `split_v2` on Apple M1-family (`applegpu_g13*`) GPUs where the
    persistent 80-TG grid barrier stalls, and `persistent` elsewhere.
    """
    raw = os.environ.get("COASTLINE_MOE_KERNEL", "auto").strip().lower()
    if raw in ("", "auto"):
        return "split_v2" if is_apple_g13_gpu() else "persistent"
    if raw not in ("persistent", "split", "split_v2"):
        raise ValueError(
            f"COASTLINE_MOE_KERNEL must be 'auto', 'persistent', 'split', or 'split_v2', got {raw!r}"
        )
    return raw


def moe_9slot(*args: mx.array) -> Tuple[mx.array, mx.array]:
    """Run the fused 9-slot MoE with the kernel `COASTLINE_MOE_KERNEL` selects.

    `auto` (default) picks `split_v2` on Apple M1-family (`applegpu_g13*`) GPUs and
    `persistent` elsewhere. `split` runs one launch per phase of the original kernel;
    `split_v2` runs the 5-launch non-coherent 8 KB TG-SRAM split pipeline.
    """
    mode = resolve_moe_kernel_mode()
    if mode == "split_v2":
        return moe_9slot_split_v2(*args)
    if mode == "split":
        return moe_9slot_split(*args)
    return megakernel_moe_9slot_80tg(*args)


# ==============================================================================
# Stage 2B: Fast 5-Launch Non-Coherent 8 KB TG-SRAM Split MoE (`split_v2`)
# ==============================================================================

_MOE_SPLIT_V2_HEADER = _MEGAKERNEL_HEADER + r"""
// Fast exact 1-SG (32 lanes x 8 floats = 256) softmax + Top-8 + normalize in registers.
// Supports EARLY_RANKS: non-writer TGs stop after `max_k = slot + 1` passes and skip
// `w_sum` weight normalization while staying 100% bit-exact on `tg_exp_ids[0..max_k-1]`.
inline void sg0_softmax_top8_v2(
    const device float* router_logits,
    uint lane,
    threadgroup uint* tg_exp_ids,
    threadgroup float* tg_exp_w,
    uint max_k = 8u,
    bool need_weights = true)
{
    float lg[8];
    float lmax = -INFINITY;
    MLX_MTL_PRAGMA_UNROLL
    for (uint i = 0u; i < 8u; ++i) {
        float v = router_logits[i * 32u + lane];
        lg[i] = v;
        lmax = max(lmax, v);
    }
    float gmax = metal::simd_max(lmax);
    float lsum = 0.0f;
    MLX_MTL_PRAGMA_UNROLL
    for (uint i = 0u; i < 8u; ++i) {
        float e = metal::exp(lg[i] - gmax);
        lg[i] = e;
        lsum += e;
    }
    float inv_sum = 1.0f / metal::simd_sum(lsum);
    MLX_MTL_PRAGMA_UNROLL
    for (uint i = 0u; i < 8u; ++i) lg[i] *= inv_sum;

    float w_sum = 0.0f;
    for (uint k = 0u; k < max_k; ++k) {
        float bv = -1.0f;
        uint bi = 0u;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            uint idx = i * 32u + lane;
            if (lg[i] > bv) { bv = lg[i]; bi = idx; }
        }
        float gbv = metal::simd_max(bv);
        uint cand = (bv == gbv) ? bi : 0xFFFFFFFFu;
        uint winner = metal::simd_min(cand);
        if (lane == 0u) {
            tg_exp_ids[k] = winner;
            if (need_weights) {
                tg_exp_w[k] = gbv;
            }
        }
        if (need_weights) {
            w_sum += gbv;
        }
        if (k + 1u < max_k) {
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                if (i * 32u + lane == winner) lg[i] = -2.0f;
            }
        }
    }
    if (need_weights && lane == 0u) {
        float inv_w = 1.0f / w_sum;
        for (uint k = 0u; k < 8u; ++k) tg_exp_w[k] *= inv_w;
    }
}
"""


@functools.lru_cache(maxsize=None)
def _get_moe_v2_k0_router_basis():
    """33 TGs x 256 threads, 8 KB TG SRAM: TG0 = fwd_Basis_2048 + s_gate; TG1..32 = vec4 BF16 router (8 rows/TG)."""
    src = f"""
        const uint tg_id = threadgroup_position_in_grid.x;
        const uint tid   = thread_position_in_threadgroup.x;
        const uint sg    = tid >> 5;
        const uint lane  = tid & 31u;

        threadgroup float smem_f[2048];

        if (tg_id == 0u) {{
            float v[8];
            float sg_acc = 0.0f;
            uint block_off = sg * 256u;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint col = block_off + i * 32u + lane;
                float xv = float(x_in[col]);
                v[i] = xv * signs_h_right[col];
                sg_acc = metal::fma(xv, float(shared_gate_w[col]), sg_acc);
            }}
            float s_dot = metal::simd_sum(sg_acc);
            fwht_256_unscaled(v, lane);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) smem_f[sg * 256u + i * 32u + lane] = v[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float u[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 8u; ++s) u[s] = smem_f[s * 256u + tid];
            fwht_8_in_reg(u);
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 8u; ++s) x_rot[s * 256u + tid] = u[s] * {_INV_SQRT_2048:.9g}f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) smem_f[sg] = s_dot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {{
                float tot = smem_f[0] + smem_f[1] + smem_f[2] + smem_f[3]
                          + smem_f[4] + smem_f[5] + smem_f[6] + smem_f[7];
                s_gate[0] = 1.0f / (1.0f + metal::exp(-tot));
            }}
        }} else {{
            uint r = (tg_id - 1u) * 8u + sg;
            const device bfloat16_t* wr = router_w + ulong(r) * 2048ul;
            float4 acc4 = float4(0.0f);
            for (uint c = lane * 4u; c < 2048u; c += 128u) {{
                acc4.x = metal::fma(float(x_in[c + 0u]), float(wr[c + 0u]), acc4.x);
                acc4.y = metal::fma(float(x_in[c + 1u]), float(wr[c + 1u]), acc4.y);
                acc4.z = metal::fma(float(x_in[c + 2u]), float(wr[c + 2u]), acc4.z);
                acc4.w = metal::fma(float(x_in[c + 3u]), float(wr[c + 3u]), acc4.w);
            }}
            float sum = metal::simd_sum((acc4.x + acc4.y) + (acc4.z + acc4.w));
            if (lane == 0u) router_logits[r] = sum;
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_moe_split_v2_k0_rtr",
        input_names=["x_in", "router_w", "shared_gate_w", "signs_h_right"],
        output_names=["x_rot", "router_logits", "s_gate"],
        source=src,
        header=_MOE_SPLIT_V2_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_moe_v2_k0_router_only():
    """32 TGs x 256 threads, 0 B TG SRAM: vec4 BF16 router (256 rows) + s_gate when x_rot is precomputed."""
    src = """
        const uint tg_id = threadgroup_position_in_grid.x; // 0..31
        const uint tid   = thread_position_in_threadgroup.x;
        const uint sg    = tid >> 5;
        const uint lane  = tid & 31u;

        uint r = tg_id * 8u + sg;
        const device bfloat16_t* wr = router_w + ulong(r) * 2048ul;
        float4 acc4 = float4(0.0f);
        for (uint c = lane * 4u; c < 2048u; c += 128u) {
            acc4.x = metal::fma(float(x_in[c + 0u]), float(wr[c + 0u]), acc4.x);
            acc4.y = metal::fma(float(x_in[c + 1u]), float(wr[c + 1u]), acc4.y);
            acc4.z = metal::fma(float(x_in[c + 2u]), float(wr[c + 2u]), acc4.z);
            acc4.w = metal::fma(float(x_in[c + 3u]), float(wr[c + 3u]), acc4.w);
        }
        float sum = metal::simd_sum((acc4.x + acc4.y) + (acc4.z + acc4.w));
        if (lane == 0u) router_logits[r] = sum;

        if (tg_id == 0u && sg == 0u) {
            float4 sg4 = float4(0.0f);
            for (uint c = lane * 4u; c < 2048u; c += 128u) {
                sg4.x = metal::fma(float(x_in[c + 0u]), float(shared_gate_w[c + 0u]), sg4.x);
                sg4.y = metal::fma(float(x_in[c + 1u]), float(shared_gate_w[c + 1u]), sg4.y);
                sg4.z = metal::fma(float(x_in[c + 2u]), float(shared_gate_w[c + 2u]), sg4.z);
                sg4.w = metal::fma(float(x_in[c + 3u]), float(shared_gate_w[c + 3u]), sg4.w);
            }
            float tot = metal::simd_sum((sg4.x + sg4.y) + (sg4.z + sg4.w));
            if (lane == 0u) s_gate[0] = 1.0f / (1.0f + metal::exp(-tot));
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_moe_split_v2_k0_rtr_only",
        input_names=["x_in", "router_w", "shared_gate_w"],
        output_names=["router_logits", "s_gate"],
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_moe_v2_k1_top8_gate_up(num_sg: int = 4, mt_per_sg: int = 1):
    """Fused in-TG Top-8 + 9-slot Gate+Up GEMV (8 KB TG SRAM, non-coherent L1 x_rot)."""
    n_threads = num_sg * 32
    tiles_per_tg = num_sg * mt_per_sg
    src = f"""
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint prev_lane = (lane + 31u) & 31u;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const uint chunk = threadgroup_position_in_grid.x;
        const uint proj_id = threadgroup_position_in_grid.y;

        threadgroup uint4 tg_u4[512];
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        threadgroup uint tg_ids[8];
        threadgroup float tg_ws[8];

        if (sg == 0u && proj_id < 16u) {{
            const bool is_writer = (chunk == 0u && proj_id == 0u);
            const uint slot = proj_id & 7u;
            const uint max_k = is_writer ? 8u : (slot + 1u);
            sg0_softmax_top8_v2(router_logits, lane, tg_ids, tg_ws, max_k, is_writer);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (chunk == 0u && proj_id == 0u && tid < 9u) {{
            if (tid < 8u) {{
                exp_ids[tid] = tg_ids[tid];
                exp_w[tid] = tg_ws[tid];
            }} else {{
                exp_w[8] = s_gate[0];
            }}
        }}

        if (proj_id < 16u) {{
            bool is_up = (proj_id >= 8u);
            uint slot = proj_id & 7u;
            uint e_idx = tg_ids[slot];
            uint cid = uint(is_up ? up_cid[e_idx] : gate_cid[e_idx]);
            const device half* src_lut = (is_up ? up_luts : gate_luts) + ulong(cid) * 4096ul;
            const device uint4* s4 = reinterpret_cast<const device uint4*>(src_lut);
            for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const device uint32_t* src_soa = is_up ? up_soa : gate_soa;
            const device half* src_alpha = (is_up ? up_alpha : gate_alpha) + ulong(e_idx) * 512ul;
            device float* dst = (is_up ? u_out : g_out) + ulong(slot) * 512ul;

            for (uint mi = 0u; mi < {mt_per_sg}u; ++mi) {{
                uint m_tile = chunk * {tiles_per_tg}u + mi * {num_sg}u + sg;
                if (m_tile >= 32u) break;
                float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
                ulong exp_mt_base = (ulong(e_idx) * 32ul + ulong(m_tile)) * 8ul;
                for (uint kb = 0u; kb < 8u; ++kb) {{
                    ulong blk = exp_mt_base + ulong(kb);
                    const device uint4* p4 = reinterpret_cast<const device uint4*>(src_soa) + (blk * 2ul) * 32ul + ulong(lane);
                    tg8k_block_200(p4, lane, prev_lane, tg_lut, x_rot + kb * 256u, local_c0, acc0, acc1);
                }}
                float2 s2 = acc0 + acc1;
                float acc = s2.x + s2.y;
                acc += metal::simd_shuffle_xor(acc, ushort(1));
                if ((lane & 1u) == 0u) {{
                    uint row = m_tile * 16u + local_r;
                    dst[row] = acc * float(src_alpha[row]);
                }}
            }}
        }} else {{
            bool is_up = (proj_id == 17u);
            const device half* src_lut = is_up ? sh_up_lut : sh_gate_lut;
            const device uint4* s4 = reinterpret_cast<const device uint4*>(src_lut);
            for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const device uint32_t* src_soa = is_up ? sh_up_soa : sh_gate_soa;
            const device half* src_alpha = is_up ? sh_up_alpha : sh_gate_alpha;
            device float* dst = (is_up ? u_out : g_out) + 8ul * 512ul;

            for (uint mi = 0u; mi < {mt_per_sg}u; ++mi) {{
                uint m_tile = chunk * {tiles_per_tg}u + mi * {num_sg}u + sg;
                if (m_tile >= 32u) break;
                float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
                for (uint kb = 0u; kb < 8u; ++kb) {{
                    ulong blk = ulong(m_tile) * 8ul + ulong(kb);
                    const device uint4* p4 = reinterpret_cast<const device uint4*>(src_soa) + (blk * 3ul) * 32ul + ulong(lane);
                    tg8k_block_300(p4, lane, prev_lane, tg_lut, x_rot + kb * 256u, local_c0, acc0, acc1);
                }}
                float2 s2 = acc0 + acc1;
                float acc = s2.x + s2.y;
                acc += metal::simd_shuffle_xor(acc, ushort(1));
                if ((lane & 1u) == 0u) {{
                    uint row = m_tile * 16u + local_r;
                    dst[row] = acc * float(src_alpha[row]);
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_split_v2_k1_gu_sg{num_sg}_mt{mt_per_sg}",
        input_names=[
            "x_rot", "router_logits", "s_gate",
            "sh_gate_soa", "sh_gate_lut", "sh_gate_alpha",
            "sh_up_soa",   "sh_up_lut",   "sh_up_alpha",
            "gate_soa", "gate_luts", "gate_alpha", "gate_cid",
            "up_soa",   "up_luts",   "up_alpha",   "up_cid",
        ],
        output_names=["g_out", "u_out", "exp_ids", "exp_w"],
        source=src,
        header=_MOE_SPLIT_V2_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_moe_v2_k2_swiglu():
    """9 TGs x 32 threads, 0 B TG SRAM: 9-slot inv_Basis_512 -> SwiGLU -> fwd_Basis_512."""
    src = f"""
        const uint lane = thread_position_in_threadgroup.x;
        const uint slot = threadgroup_position_in_grid.x;
        ulong base = ulong(slot) * 512ul;
        float vg[16], vu[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint col = i * 32u + lane;
            vg[i] = g_in[base + col];
            vu[i] = u_in[base + col];
        }}
        fwht_512_unscaled(vg, lane);
        fwht_512_unscaled(vu, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint col = i * 32u + lane;
            float sl = signs_i_left[col] * {_INV_SQRT_512:.9g}f;
            float gv = vg[i] * sl;
            float uv = vu[i] * sl;
            vg[i] = ((gv / (1.0f + metal::exp(-gv))) * uv) * signs_i_right[col];
        }}
        fwht_512_unscaled(vg, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint col = i * 32u + lane;
            mid_out[base + col] = vg[i] * {_INV_SQRT_512:.9g}f;
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_moe_split_v2_k2_swiglu",
        input_names=["g_in", "u_in", "signs_i_left", "signs_i_right"],
        output_names=["mid_out"],
        source=src,
        header=_MOE_SPLIT_V2_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_moe_v2_k3_down(num_sg: int = 2, mt_per_sg: int = 1):
    """9-slot Down GEMV (8 KB TG SRAM, non-coherent L1 mid_in)."""
    n_threads = num_sg * 32
    tiles_per_tg = num_sg * mt_per_sg
    src = f"""
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint prev_lane = (lane + 31u) & 31u;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const uint chunk = threadgroup_position_in_grid.x;
        const uint slot = threadgroup_position_in_grid.y;

        threadgroup uint4 tg_u4[512];
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        const device float* mid_ptr = mid_in + ulong(slot) * 512ul;
        device float* dst = down_slots + ulong(slot) * 2048ul;

        if (slot < 8u) {{
            uint e_idx = exp_ids[slot];
            uint cid = uint(down_cid[e_idx]);
            const device uint4* s4 = reinterpret_cast<const device uint4*>(down_luts + ulong(cid) * 4096ul);
            for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const device half* src_alpha = down_alpha + ulong(e_idx) * 2048ul;
            for (uint mi = 0u; mi < {mt_per_sg}u; ++mi) {{
                uint m_tile = chunk * {tiles_per_tg}u + mi * {num_sg}u + sg;
                if (m_tile >= 128u) break;
                float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
                ulong exp_mt_base = (ulong(e_idx) * 128ul + ulong(m_tile)) * 2ul;
                MLX_MTL_PRAGMA_UNROLL
                for (uint kb = 0u; kb < 2u; ++kb) {{
                    ulong blk = exp_mt_base + ulong(kb);
                    const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk * 3ul) * 32ul + ulong(lane);
                    tg8k_block_300(p4, lane, prev_lane, tg_lut, mid_ptr + kb * 256u, local_c0, acc0, acc1);
                }}
                float2 s2 = acc0 + acc1;
                float acc = s2.x + s2.y;
                acc += metal::simd_shuffle_xor(acc, ushort(1));
                if ((lane & 1u) == 0u) {{
                    uint row = m_tile * 16u + local_r;
                    dst[row] = acc * float(src_alpha[row]);
                }}
            }}
        }} else {{
            const device uint4* s4 = reinterpret_cast<const device uint4*>(sh_down_lut);
            for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint mi = 0u; mi < {mt_per_sg}u; ++mi) {{
                uint m_tile = chunk * {tiles_per_tg}u + mi * {num_sg}u + sg;
                if (m_tile >= 128u) break;
                float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
                MLX_MTL_PRAGMA_UNROLL
                for (uint kb = 0u; kb < 2u; ++kb) {{
                    ulong blk = ulong(m_tile) * 2ul + ulong(kb);
                    const device uint4* p4 = reinterpret_cast<const device uint4*>(sh_down_soa) + (blk * 3ul) * 32ul + ulong(lane);
                    tg8k_block_300(p4, lane, prev_lane, tg_lut, mid_ptr + kb * 256u, local_c0, acc0, acc1);
                }}
                float2 s2 = acc0 + acc1;
                float acc = s2.x + s2.y;
                acc += metal::simd_shuffle_xor(acc, ushort(1));
                if ((lane & 1u) == 0u) {{
                    uint row = m_tile * 16u + local_r;
                    dst[row] = acc * float(sh_down_alpha[row]);
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_split_v2_k3_dn_sg{num_sg}_mt{mt_per_sg}",
        input_names=[
            "mid_in", "exp_ids",
            "sh_down_soa", "sh_down_lut", "sh_down_alpha",
            "down_soa", "down_luts", "down_alpha", "down_cid",
        ],
        output_names=["down_slots"],
        source=src,
        header=_MOE_SPLIT_V2_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_moe_v2_k4_combine_inject():
    """1 TG x 256 threads, 8 KB TG SRAM: 9-slot weighted sum + inv_Basis_2048 + HC inject."""
    src = f"""
        const uint tid  = thread_position_in_threadgroup.x;
        const uint sg   = tid >> 5;
        const uint lane = tid & 31u;
        threadgroup float smem_f[2048];

        float w[9];
        MLX_MTL_PRAGMA_UNROLL
        for (uint s = 0u; s < 9u; ++s) w[s] = exp_w[s];

        float v[8];
        uint block_off = sg * 256u;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint col = block_off + i * 32u + lane;
            float sum = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 9u; ++s) {{
                sum = metal::fma(down_slots[s * 2048u + col], w[s], sum);
            }}
            v[i] = sum;
        }}
        fwht_256_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) smem_f[sg * 256u + i * 32u + lane] = v[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float iw0 = float(inj_w[0]), iw1 = float(inj_w[1]), iw2 = float(inj_w[2]), iw3 = float(inj_w[3]);
        float u[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint s = 0u; s < 8u; ++s) u[s] = smem_f[s * 256u + tid];
        fwht_8_in_reg(u);
        MLX_MTL_PRAGMA_UNROLL
        for (uint s = 0u; s < 8u; ++s) {{
            uint col = s * 256u + tid;
            float sub_v = float(bfloat16_t(u[s] * {_INV_SQRT_2048:.9g}f * signs_h_left[col]));
            hyper_out[0u * 2048u + col] = bfloat16_t(float(hyper_in[0u * 2048u + col]) + sub_v * iw0);
            hyper_out[1u * 2048u + col] = bfloat16_t(float(hyper_in[1u * 2048u + col]) + sub_v * iw1);
            hyper_out[2u * 2048u + col] = bfloat16_t(float(hyper_in[2u * 2048u + col]) + sub_v * iw2);
            hyper_out[3u * 2048u + col] = bfloat16_t(float(hyper_in[3u * 2048u + col]) + sub_v * iw3);
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_moe_split_v2_k4_comb",
        input_names=["down_slots", "exp_w", "signs_h_left", "hyper_in", "inj_w"],
        output_names=["hyper_out"],
        source=src,
        header=_MOE_SPLIT_V2_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_moe_v2_k4_comb_hc_prologue():
    """1 TG x 512 threads, 32 KB smem: 9-slot combine + inv_Basis_2048 + HC inject + next HC_prologue_8192."""
    src = f"""
        const uint tid = thread_position_in_threadgroup.x; // 0..511
        const uint sg = tid >> 5;                          // 0..15
        const uint lane = tid & 31u;
        const uint stream = sg >> 2;                       // 0..3
        const uint sub_sg = sg & 3u;                       // 0..3
        const uint block_off = sg * 512u;

        threadgroup float smem[16][512]; // 32 KB

        // Phase 1: 9-slot weighted combine + inv_Basis_2048 using first 8 SGs (tid < 256)
        if (tid < 256u) {{
            float w[9];
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 9u; ++s) w[s] = exp_w[s];
            float v8[8];
            uint off256 = sg * 256u;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint col = off256 + i * 32u + lane;
                float sum = 0.0f;
                MLX_MTL_PRAGMA_UNROLL
                for (uint s = 0u; s < 9u; ++s) {{
                    sum = metal::fma(down_slots[s * 2048u + col], w[s], sum);
                }}
                v8[i] = sum;
            }}
            fwht_256_unscaled(v8, lane);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) smem[sg][i * 32u + lane] = v8[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 256u) {{
            float u8[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 8u; ++s) u8[s] = smem[s][tid];
            fwht_8_in_reg(u8);
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 8u; ++s) {{
                uint col = s * 256u + tid;
                float sub_v = float(bfloat16_t(u8[s] * {_INV_SQRT_2048:.9g}f * signs_h_left[col]));
                smem[8u + (col >> 9)][col & 511u] = sub_v;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: HC residual inject + next 4-stream RMSNorm + fwd_Basis_8192
        float ws = float(inj_w[stream]);
        float raw_v[16];
        float sq_sum = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            float sv = smem[8u + sub_sg][c];
            float hv = float(bfloat16_t(float(hyper_in[col]) + sv * ws));
            hyper_out[col] = bfloat16_t(hv);
            raw_v[i] = hv;
            sq_sum = metal::fma(hv, hv, sq_sum);
        }}
        float s_sq = metal::simd_sum(sq_sum);
        if (lane == 0u) smem[0][stream * 4u + sub_sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float stream_sq = smem[0][stream * 4u + 0u] + smem[0][stream * 4u + 1u] + smem[0][stream * 4u + 2u] + smem[0][stream * 4u + 3u];
        float rrms = metal::rsqrt(stream_sq * (1.0f / 2048.0f) + eps[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float v[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            float nv = float(bfloat16_t(raw_v[i] * rrms * hc_norm_w1[col]));
            normed_out[col] = bfloat16_t(nv);
            v[i] = nv * signs_8192_r[col];
        }}

        fwht_512_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) smem[sg][i * 32u + lane] = v[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float u[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint b = 0u; b < 16u; ++b) u[b] = smem[b][tid];
        fwht_16_in_reg(u);
        MLX_MTL_PRAGMA_UNROLL
        for (uint b = 0u; b < 16u; ++b) {{
            normed_rot[b * 512u + tid] = u[b] * {_INV_SQRT_8192:.9g}f;
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_moe_split_v2_k4_comb_hc_pro",
        input_names=[
            "down_slots", "exp_w", "signs_h_left", "hyper_in", "inj_w",
            "hc_norm_w1", "signs_8192_r", "eps",
        ],
        output_names=["hyper_out", "normed_out", "normed_rot"],
        source=src,
        header=_MOE_SPLIT_V2_HEADER,
        ensure_row_contiguous=True,
    )


def moe_9slot_split_v2(
    x_in: mx.array,
    hyper_in: mx.array,
    inj_w: mx.array,
    router_w: mx.array,
    shared_gate_w: mx.array,
    signs_h_right: mx.array,
    signs_h_left: mx.array,
    signs_i_left: mx.array,
    signs_i_right: mx.array,
    sh_gate_soa: mx.array, sh_gate_lut: mx.array, sh_gate_alpha: mx.array,
    sh_up_soa: mx.array,   sh_up_lut: mx.array,   sh_up_alpha: mx.array,
    sh_down_soa: mx.array, sh_down_lut: mx.array, sh_down_alpha: mx.array,
    gate_soa: mx.array, gate_luts: mx.array, gate_alpha: mx.array, gate_cid: mx.array,
    up_soa: mx.array,   up_luts: mx.array,   up_alpha: mx.array,   up_cid: mx.array,
    down_soa: mx.array, down_luts: mx.array, down_alpha: mx.array, down_cid: mx.array,
    *,
    x_rot_in: mx.array | None = None,
    next_hc_prologue: Tuple[mx.array, mx.array, mx.array] | None = None,
) -> Tuple[mx.array, mx.array] | Tuple[mx.array, Tuple[mx.array, mx.array]]:
    """5-launch non-coherent 8 KB TG-SRAM split 9-slot MoE + HC Residual Inject (with optional next-HC prologue fusion)."""
    x_bf16 = x_in.reshape(2048) if x_in.dtype == mx.bfloat16 else x_in.reshape(2048).astype(mx.bfloat16)
    h_bf16 = hyper_in.reshape(8192) if hyper_in.dtype == mx.bfloat16 else hyper_in.reshape(8192).astype(mx.bfloat16)
    iw_bf16 = inj_w.reshape(4) if inj_w.dtype == mx.bfloat16 else inj_w.reshape(4).astype(mx.bfloat16)

    if x_rot_in is not None:
        x_rot = x_rot_in.reshape(2048) if x_rot_in.dtype == mx.float32 else x_rot_in.reshape(2048).astype(mx.float32)
        r_logits, s_gate = _get_moe_v2_k0_router_only()(
            inputs=[x_bf16, router_w, shared_gate_w.reshape(2048)],
            grid=(32 * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(256,), (1,)],
            output_dtypes=[mx.float32, mx.float32],
        )
    else:
        x_rot, r_logits, s_gate = _get_moe_v2_k0_router_basis()(
            inputs=[x_bf16, router_w, shared_gate_w.reshape(2048), signs_h_right],
            grid=(33 * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(2048,), (256,), (1,)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    g_out, u_out, exp_ids, exp_w = _get_moe_v2_k1_top8_gate_up(4, 1)(
        inputs=[
            x_rot, r_logits, s_gate,
            sh_gate_soa, sh_gate_lut, sh_gate_alpha,
            sh_up_soa,   sh_up_lut,   sh_up_alpha,
            gate_soa, gate_luts, gate_alpha, gate_cid,
            up_soa,   up_luts,   up_alpha,   up_cid,
        ],
        grid=(8 * 128, 18, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(9, 512), (9, 512), (8,), (9,)],
        output_dtypes=[mx.float32, mx.float32, mx.uint32, mx.float32],
    )
    mid_out = _get_moe_v2_k2_swiglu()(
        inputs=[g_out, u_out, signs_i_left, signs_i_right],
        grid=(9 * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(9, 512)],
        output_dtypes=[mx.float32],
    )[0]
    down_slots = _get_moe_v2_k3_down(2, 1)(
        inputs=[
            mid_out, exp_ids,
            sh_down_soa, sh_down_lut, sh_down_alpha,
            down_soa, down_luts, down_alpha, down_cid,
        ],
        grid=(64 * 64, 9, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(9, 2048)],
        output_dtypes=[mx.float32],
    )[0]
    if next_hc_prologue is not None:
        hc_norm_w1, signs_8192_r, eps_mx = next_hc_prologue
        hyper_out, next_normed, next_normed_rot = _get_moe_v2_k4_comb_hc_prologue()(
            inputs=[down_slots, exp_w, signs_h_left, h_bf16, iw_bf16, hc_norm_w1, signs_8192_r, eps_mx],
            grid=(512, 1, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(1, 1, 8192), (8192,), (8192,)],
            output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32],
        )
        return hyper_out, (next_normed, next_normed_rot)
    hyper_out = _get_moe_v2_k4_combine_inject()(
        inputs=[down_slots, exp_w, signs_h_left, h_bf16, iw_bf16],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 1, 8192)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return hyper_out, exp_ids


# ==============================================================================
# Stage 3A: 1-Launch 40-TG Co-Resident HyperConnection Megakernel (`81x` per token)
#   Collapses 5 launches x 81 = 405 launches -> 81 launches (-324 launches!)
#   Scratchpad (17,408 floats = 68 KB):
#     [0 .. 8191]       : normed (8192 FP32)
#     [8192 .. 16383]   : normed_rot / up_rot (8192 FP32)
#     [16384 .. 16639]  : mid_rot (256 FP32)
#     [16640 .. 17151]  : down_split_k partials (2 x 256 = 512 FP32)
# ==============================================================================


@functools.lru_cache(maxsize=None)


def _get_fused_ple_t1_kernel():
    inv_sqrt_2048 = 1.0 / math.sqrt(2048.0)
    source = f"""
        // 1 TG x 256 threads (8 SGs: 2 SGs per 2048-stream for 4 streams = 8192)
        const uint tid  = thread_position_in_threadgroup.x; // 0..255
        const uint sg   = tid >> 5;                         // 0..7
        const uint lane = tid & 31u;                        // 0..31
        const uint stream = sg >> 1;                        // 0..3
        const uint sub_sg = sg & 1u;                        // 0..1
        const uint s_base = stream * 2048u + sub_sg * 1024u;

        threadgroup float smem[32];

        // Step 1: 4-group RMSNorm on key (8192) & query (8192) -> dot product per stream -> gate[4]
        float k_sq = 0.0f, q_sq = 0.0f;
        for (uint c = lane; c < 1024u; c += 32u) {{
            uint col = s_base + c;
            float kv = float(key_raw[col]);
            float qv = float(hidden_in[col]);
            k_sq = metal::fma(kv, kv, k_sq);
            q_sq = metal::fma(qv, qv, q_sq);
        }}
        float sk = metal::simd_sum(k_sq);
        float sq = metal::simd_sum(q_sq);
        if (lane == 0u) {{
            smem[stream * 2u + sub_sg] = sk;
            smem[8u + stream * 2u + sub_sg] = sq;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_rrms = metal::rsqrt((smem[stream * 2u] + smem[stream * 2u + 1u]) * (1.0f / 2048.0f) + eps[0]);
        float q_rrms = metal::rsqrt((smem[8u + stream * 2u] + smem[8u + stream * 2u + 1u]) * (1.0f / 2048.0f) + eps[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot = 0.0f;
        for (uint c = lane; c < 1024u; c += 32u) {{
            uint col = s_base + c;
            float kn = float(bfloat16_t(float(key_raw[col]) * k_rrms * norm_k_w1[col]));
            float qn = float(bfloat16_t(float(hidden_in[col]) * q_rrms * norm_q_w1[col]));
            dot = metal::fma(kn, qn, dot);
        }}
        float s_dot = metal::simd_sum(dot);
        if (lane == 0u) smem[stream * 2u + sub_sg] = s_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g_raw = (smem[stream * 2u] + smem[stream * 2u + 1u]) * {_INV_SQRT_2048:.9g}f;
        float g_sign = (g_raw > 0.0f) ? 1.0f : ((g_raw < 0.0f) ? -1.0f : 0.0f);
        float g_nl = metal::sqrt(max(metal::abs(g_raw), 1e-6f)) * g_sign;
        float g_sig = 1.0f / (1.0f + metal::exp(-g_nl));

        // Step 2: gated_value (8192) = g_sig[stream] * value[col % 2048], then 4-group norm_conv
        float gv_sq = 0.0f;
        for (uint c = lane; c < 1024u; c += 32u) {{
            uint col = s_base + c;
            float gv = float(bfloat16_t(g_sig * float(val_in[col & 2047u])));
            gv_sq = metal::fma(gv, gv, gv_sq);
        }}
        float s_gv = metal::simd_sum(gv_sq);
        if (lane == 0u) smem[16u + stream * 2u + sub_sg] = s_gv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float c_rrms = metal::rsqrt((smem[16u + stream * 2u] + smem[16u + stream * 2u + 1u]) * (1.0f / 2048.0f) + eps[0]);

        // Step 3: Dilated depthwise conv1d (k=4, d=3, state_len=9) + SiLU + residual add + shift conv_state!
        for (uint c = lane; c < 1024u; c += 32u) {{
            uint col = s_base + c;
            float gv = float(bfloat16_t(g_sig * float(val_in[col & 2047u])));
            bfloat16_t nc = bfloat16_t(gv * c_rrms * norm_c_w1[col]);

            // Shift conv_state[0..8, col]: new_state[0..7] = old_state[1..8], new_state[8] = nc
            // Dilated taps: old_state[0], old_state[3], old_state[6], nc
            float s0 = float(conv_state[0ul * 8192ul + ulong(col)]);
            float s3 = float(conv_state[3ul * 8192ul + ulong(col)]);
            float s6 = float(conv_state[6ul * 8192ul + ulong(col)]);
            const device bfloat16_t* cw = conv_w + ulong(col) * 4ul;
            float conv_acc = s0 * float(cw[0]) + s3 * float(cw[1]) + s6 * float(cw[2]) + float(nc) * float(cw[3]);
            float conv_out = float(bfloat16_t(conv_acc / (1.0f + metal::exp(-conv_acc))));

            out_h[col] = bfloat16_t(gv + conv_out);

            MLX_MTL_PRAGMA_UNROLL
            for (uint t = 0u; t < 8u; ++t) {{
                new_conv_state[ulong(t) * 8192ul + ulong(col)] = conv_state[ulong(t + 1u) * 8192ul + ulong(col)];
            }}
            new_conv_state[8ul * 8192ul + ulong(col)] = nc;
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_ple_t1",
        input_names=[
            "hidden_in", "key_raw", "val_in",
            "norm_k_w1", "norm_q_w1", "norm_c_w1",
            "conv_state", "conv_w", "eps",
        ],
        output_names=["out_h", "new_conv_state"],
        source=source,
        ensure_row_contiguous=True,
    )


def fused_ple_gate_conv_t1(
    hidden_in: mx.array,
    key_raw: mx.array,
    val_in: mx.array,
    norm_k_w1: mx.array,
    norm_q_w1: mx.array,
    norm_c_w1: mx.array,
    conv_state: mx.array,
    conv_w: mx.array,
    eps: mx.array,
) -> Tuple[mx.array, mx.array]:
    """1-Launch fused Layer-2 PLE gate + norm_conv + dilated conv1d + residual add (`B=1, T=1`)."""
    k = _get_fused_ple_t1_kernel()
    out_h, new_state = k(
        inputs=[
            hidden_in.reshape(8192).astype(mx.bfloat16),
            key_raw.reshape(8192).astype(mx.bfloat16),
            val_in.reshape(2048).astype(mx.bfloat16),
            norm_k_w1, norm_q_w1, norm_c_w1,
            conv_state.reshape(9, 8192).astype(mx.bfloat16),
            conv_w, eps,
        ],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 1, 8192), (1, 9, 8192)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return out_h, new_state


# ==============================================================================
# Stage 3E: Fused `inv_Basis_2048 + HC residual inject (8192)` (1 TG, 256 threads)
#   Eliminates 40 Metal launches across 30 GDN + 10 QSA layers!
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_fused_inv_basis2048_hc_inject_kernel():
    source = f"""
        const uint tid  = thread_position_in_threadgroup.x; // 0..255 (8 SGs)
        const uint sg   = tid >> 5;                         // 0..7
        const uint lane = tid & 31u;                        // 0..31

        threadgroup float smem[8][256];

        float v[8];
        uint block_off = sg * 256u;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            v[i] = sub_rot[block_off + i * 32u + lane];
        }}
        fwht_256_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            smem[sg][i * 32u + lane] = v[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float w0 = float(inj_w[0]);
        float w1 = float(inj_w[1]);
        float w2 = float(inj_w[2]);
        float w3 = float(inj_w[3]);

        float u[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint s = 0u; s < 8u; ++s) u[s] = smem[s][tid];
        fwht_8_in_reg(u);
        MLX_MTL_PRAGMA_UNROLL
        for (uint s = 0u; s < 8u; ++s) {{
            uint col = s * 256u + tid;
            float sub_v = float(bfloat16_t(u[s] * {_INV_SQRT_2048:.9g}f * signs_2048_l[col]));
            hyper_out[0u * 2048u + col] = bfloat16_t(float(hyper_in[0u * 2048u + col]) + sub_v * w0);
            hyper_out[1u * 2048u + col] = bfloat16_t(float(hyper_in[1u * 2048u + col]) + sub_v * w1);
            hyper_out[2u * 2048u + col] = bfloat16_t(float(hyper_in[2u * 2048u + col]) + sub_v * w2);
            hyper_out[3u * 2048u + col] = bfloat16_t(float(hyper_in[3u * 2048u + col]) + sub_v * w3);
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_inv_basis2048_hc_inject",
        input_names=["sub_rot", "signs_2048_l", "hyper_in", "inj_w"],
        output_names=["hyper_out"],
        source=source,
        header=_MEGAKERNEL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_inv_basis2048_hc_inject(
    sub_rot: mx.array,
    signs_2048_l: mx.array,
    hyper_in: mx.array,
    inj_w: mx.array,
) -> mx.array:
    """1-Launch fused `inv_Basis_2048(sub_rot) -> hyper_in + sub_out * inj_w` -> `(1, 1, 8192)` BF16."""
    k = _get_fused_inv_basis2048_hc_inject_kernel()
    return k(
        inputs=[
            sub_rot.reshape(2048).astype(mx.float32),
            signs_2048_l,
            hyper_in.reshape(8192).astype(mx.bfloat16),
            inj_w.reshape(4).astype(mx.bfloat16),
        ],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 1, 8192)],
        output_dtypes=[mx.bfloat16],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_fused_hc_down_intratg_300_kernel(num_sg: int = 4):
    """16-TG intra-TG K-reduction 3.00 bpw HC_down [256 x 8192] using 8 KB TG SRAM LUT.

    Saturates 14-core M1/M2 GPUs with 16 TGs x `num_sg` SGs and eliminates the separate
    `split_k` reduction kernel launch (`mx.sum`).
    """
    assert num_sg in (2, 4, 8)
    n_threads = num_sg * 32
    kb_per_sg = 32 // num_sg
    source = f"""
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint prev_lane = (lane + 31u) & 31u;
        const uint m_tile = threadgroup_position_in_grid.x; // 0..15

        threadgroup uint4 tg_u4[512]; // 8 KB
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        threadgroup float red[{num_sg}][16];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(lut);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
        uint kb0 = sg * {kb_per_sg}u;
        uint kb1 = kb0 + {kb_per_sg}u;
        for (uint kb = kb0; kb < kb1; ++kb) {{
            ulong blk_idx = ulong(m_tile) * 32ul + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
            tg8k_block_300(p4, lane, prev_lane, tg_lut, x + kb * 256u, local_c0, acc0, acc1);
        }}
        float2 s2 = acc0 + acc1;
        float acc = s2.x + s2.y;
        acc += metal::simd_shuffle_xor(acc, ushort(1));
        if ((lane & 1u) == 0u) red[sg][local_r] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u) {{
            float tot = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < {num_sg}u; ++s) tot += red[s][tid];
            uint row = m_tile * 16u + tid;
            out[row] = tot * float(row_alpha[row]);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_hc_down_intratg_300_sg{num_sg}",
        input_names=["x", "soa", "lut", "row_alpha"],
        output_names=["out"],
        source=source,
        header=_MEGAKERNEL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_hc_down_intratg_300(
    x: mx.array,
    soa: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    num_sg: int = 4,
) -> mx.array:
    """1-Launch intra-TG K-reduction 3.00 bpw HC_down `[256 x 8192]` -> `(256,)` FP32."""
    k = _get_fused_hc_down_intratg_300_kernel(num_sg)
    n_threads = num_sg * 32
    return k(
        inputs=[x.reshape(8192).astype(mx.float32), soa, lut, row_alpha],
        grid=(16 * n_threads, 1, 1),
        threadgroup=(n_threads, 1, 1),
        output_shapes=[(256,)],
        output_dtypes=[mx.float32],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_fused_hc_mid_up_300_kernel(num_sg: int = 4, mt_per_sg: int = 2):
    """Fused `inv_Basis_256 -> silu(x/4) -> fwd_Basis_256` + 3.00 bpw HC_up `[8192 x 256]`.

    Eliminates 81 serial 1-TG `mid_rht256` launches per token using 9 KB TG SRAM (`tg_lut` + `tg_mid`).
    """
    n_threads = num_sg * 32
    source = f"""
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint prev_lane = (lane + 31u) & 31u;
        const uint m_tile_base = (threadgroup_position_in_grid.x * {num_sg}u + sg) * {mt_per_sg}u;

        threadgroup uint4 tg_u4[512]; // 8 KB
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        threadgroup float tg_mid[256]; // 1 KB -> 9 KB total

        const device uint4* s4 = reinterpret_cast<const device uint4*>(lut);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];

        if (sg == 0u) {{
            float v[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) v[i] = down_rot[i * 32u + lane];
            fwht_256_unscaled(v, lane);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint col = i * 32u + lane;
                float xv = (v[i] * 0.0625f * signs_256_l[col]) * 0.25f;
                float act = float(bfloat16_t(xv / (1.0f + metal::exp(-xv))));
                v[i] = act * signs_256_r[col];
            }}
            fwht_256_unscaled(v, lane);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) tg_mid[i * 32u + lane] = v[i] * 0.0625f;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        for (uint mi = 0u; mi < {mt_per_sg}u; ++mi) {{
            uint m_tile = m_tile_base + mi;
            if (m_tile >= 512u) break;
            float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (ulong(m_tile) * 3ul) * 32ul + ulong(lane);
            tg8k_block_300_tgx(p4, lane, prev_lane, tg_lut, tg_mid, local_c0, acc0, acc1);
            float2 s2 = acc0 + acc1;
            float acc = s2.x + s2.y;
            acc += metal::simd_shuffle_xor(acc, ushort(1));
            if ((lane & 1u) == 0u) {{
                uint row = m_tile * 16u + local_r;
                out[row] = acc * float(row_alpha[row]);
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_hc_mid_up_300_sg{num_sg}_mt{mt_per_sg}",
        input_names=["down_rot", "signs_256_l", "signs_256_r", "soa", "lut", "row_alpha"],
        output_names=["out"],
        source=source,
        header=_MEGAKERNEL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_hc_mid_up_300(
    down_rot: mx.array,
    signs_256_l: mx.array,
    signs_256_r: mx.array,
    soa: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    num_sg: int = 4,
    mt_per_sg: int = 2,
) -> mx.array:
    """1-Launch fused `mid_rht256_silu_rht256 + HC_up [8192 x 256]` -> `(8192,)` FP32."""
    k = _get_fused_hc_mid_up_300_kernel(num_sg, mt_per_sg)
    n_threads = num_sg * 32
    n_tg = (512 + num_sg * mt_per_sg - 1) // (num_sg * mt_per_sg)
    return k(
        inputs=[
            down_rot.reshape(256).astype(mx.float32),
            signs_256_l,
            signs_256_r,
            soa,
            lut,
            row_alpha,
        ],
        grid=(n_tg * n_threads, 1, 1),
        threadgroup=(n_threads, 1, 1),
        output_shapes=[(8192,)],
        output_dtypes=[mx.float32],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_fused_hc_inject_weights_kernel(num_sg: int = 8):
    """4-TG vectorized `uint4` dot product `2 * sigmoid((normed @ block_inject_w[j]) / 4)` -> `(4,)` BF16.

    Decouples `block_inject_w` (64 KB) from the single-TG HC prologue so it runs in parallel off the critical path.
    """
    n_threads = num_sg * 32
    source = f"""
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint j = threadgroup_position_in_grid.x; // 0..3
        threadgroup float red[{num_sg}];

        const device uint4* n4 = reinterpret_cast<const device uint4*>(normed);
        const device uint4* w4 = reinterpret_cast<const device uint4*>(block_inject_w + ulong(j) * 8192ul);

        float acc = 0.0f;
        for (uint idx = tid; idx < 1024u; idx += {n_threads}u) {{
            uint4 nv = n4[idx];
            uint4 wv = w4[idx];
            const thread bfloat16_t* nb = reinterpret_cast<const thread bfloat16_t*>(&nv);
            const thread bfloat16_t* wb = reinterpret_cast<const thread bfloat16_t*>(&wv);
            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < 8u; ++k) {{
                acc = metal::fma(float(nb[k]), float(wb[k]), acc);
            }}
        }}
        float s_dot = metal::simd_sum(acc);
        if (lane == 0u) red[sg] = s_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {{
            float tot = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < {num_sg}u; ++s) tot += red[s];
            inj_w[j] = bfloat16_t(2.0f / (1.0f + metal::exp(-(tot * 0.25f))));
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_hc_inject_w_4tg_sg{num_sg}",
        input_names=["normed", "block_inject_w"],
        output_names=["inj_w"],
        source=source,
        ensure_row_contiguous=True,
    )


def fused_hc_inject_weights_8192(normed: mx.array, block_inject_w: mx.array, num_sg: int = 8) -> mx.array:
    """4-TG parallel `block_inject_w` projection `(8192,) x (4, 8192) -> (4,)` BF16."""
    k = _get_fused_hc_inject_weights_kernel(num_sg)
    n_threads = num_sg * 32
    return k(
        inputs=[normed.reshape(8192), block_inject_w],
        grid=(4 * n_threads, 1, 1),
        threadgroup=(n_threads, 1, 1),
        output_shapes=[(4,)],
        output_dtypes=[mx.bfloat16],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_fused_inv_basis2048_inject_hc_prologue_kernel():
    """1-TG (512 threads, 32 KB smem): `inv_Basis_2048 -> HC_inject -> 4-stream RMSNorm -> fwd_Basis_8192`."""
    source = f"""
        const uint tid = thread_position_in_threadgroup.x; // 0..511
        const uint sg = tid >> 5;                          // 0..15
        const uint lane = tid & 31u;
        const uint stream = sg >> 2;                       // 0..3
        const uint sub_sg = sg & 3u;                       // 0..3
        const uint block_off = sg * 512u;

        threadgroup float smem[16][512]; // 32 KB

        if (tid < 256u) {{
            float v8[8];
            uint off256 = sg * 256u;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) v8[i] = sub_rot[off256 + i * 32u + lane];
            fwht_256_unscaled(v8, lane);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) smem[sg][i * 32u + lane] = v8[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 256u) {{
            float u8[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 8u; ++s) u8[s] = smem[s][tid];
            fwht_8_in_reg(u8);
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 8u; ++s) {{
                uint col = s * 256u + tid;
                float sub_v = float(bfloat16_t(u8[s] * {_INV_SQRT_2048:.9g}f * signs_2048_l[col]));
                smem[8u + (col >> 9)][col & 511u] = sub_v;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ws = float(inj_w[stream]);
        float raw_v[16];
        float sq_sum = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            float sv = smem[8u + sub_sg][c];
            float hv = float(bfloat16_t(float(hyper_in[col]) + sv * ws));
            hyper_out[col] = bfloat16_t(hv);
            raw_v[i] = hv;
            sq_sum = metal::fma(hv, hv, sq_sum);
        }}
        float s_sq = metal::simd_sum(sq_sum);
        if (lane == 0u) smem[0][stream * 4u + sub_sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float stream_sq = smem[0][stream * 4u + 0u] + smem[0][stream * 4u + 1u] + smem[0][stream * 4u + 2u] + smem[0][stream * 4u + 3u];
        float rrms = metal::rsqrt(stream_sq * (1.0f / 2048.0f) + eps[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float v[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            float nv = float(bfloat16_t(raw_v[i] * rrms * hc_norm_w1[col]));
            normed_out[col] = bfloat16_t(nv);
            v[i] = nv * signs_8192_r[col];
        }}

        fwht_512_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) smem[sg][i * 32u + lane] = v[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float u[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint b = 0u; b < 16u; ++b) u[b] = smem[b][tid];
        fwht_16_in_reg(u);
        MLX_MTL_PRAGMA_UNROLL
        for (uint b = 0u; b < 16u; ++b) {{
            normed_rot[b * 512u + tid] = u[b] * {_INV_SQRT_8192:.9g}f;
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_inv2048_inj_hc_prologue",
        input_names=["sub_rot", "signs_2048_l", "hyper_in", "inj_w", "hc_norm_w1", "signs_8192_r", "eps"],
        output_names=["hyper_out", "normed_out", "normed_rot"],
        source=source,
        header=_MEGAKERNEL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_inv_basis2048_inject_hc_prologue(
    sub_rot: mx.array,
    signs_2048_l: mx.array,
    hyper_in: mx.array,
    inj_w: mx.array,
    hc_norm_w1: mx.array,
    signs_8192_r: mx.array,
    eps: mx.array,
) -> Tuple[mx.array, mx.array, mx.array]:
    """1-Launch fused Attention `inv_Basis_2048 + HC_inject` + next `HC_prologue_8192`."""
    k = _get_fused_inv_basis2048_inject_hc_prologue_kernel()
    return k(
        inputs=[
            sub_rot.reshape(2048).astype(mx.float32),
            signs_2048_l,
            hyper_in.reshape(8192).astype(mx.bfloat16),
            inj_w.reshape(4).astype(mx.bfloat16),
            hc_norm_w1,
            signs_8192_r,
            eps,
        ],
        grid=(512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(1, 1, 8192), (8192,), (8192,)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32],
    )


@functools.lru_cache(maxsize=None)
def _get_fused_hc_epilogue_basis2048_kernel():
    """1-TG (512 threads, 32 KB smem): `inv_Basis_8192 -> sigmoid*normed -> 4-stream mean -> fwd_Basis_2048`."""
    source = f"""
        const uint tid = thread_position_in_threadgroup.x; // 0..511
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint block_off = sg * 512u;

        threadgroup float smem[16][512];

        float v[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) v[i] = float(up_rot[block_off + i * 32u + lane]);
        fwht_512_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) smem[sg][i * 32u + lane] = v[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float u[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint b = 0u; b < 16u; ++b) u[b] = smem[b][tid];
        fwht_16_in_reg(u);

        float m4[4];
        MLX_MTL_PRAGMA_UNROLL
        for (uint sub = 0u; sub < 4u; ++sub) {{
            float acc = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 4u; ++s) {{
                uint b = s * 4u + sub;
                uint col = b * 512u + tid;
                float up_val = u[b] * {_INV_SQRT_8192:.9g}f * signs_left_8192[col];
                float sig_w = float(bfloat16_t(1.0f / (1.0f + metal::exp(-up_val))));
                acc += float(bfloat16_t(sig_w * float(normed[col])));
            }}
            float mv = float(bfloat16_t(acc * 0.25f));
            uint idx = sub * 512u + tid;
            mixed_out[idx] = bfloat16_t(mv);
            m4[sub] = mv * signs_right_2048[idx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        MLX_MTL_PRAGMA_UNROLL
        for (uint sub = 0u; sub < 4u; ++sub) smem[sub][tid] = m4[sub];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 256u) {{
            float v8[8];
            uint sub = sg >> 1;
            uint half_off = (sg & 1u) * 256u;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) v8[i] = smem[sub][half_off + i * 32u + lane];
            fwht_256_unscaled(v8, lane);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) smem[8u + sg][i * 32u + lane] = v8[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 256u) {{
            float u8[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 8u; ++s) u8[s] = smem[8u + s][tid];
            fwht_8_in_reg(u8);
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 8u; ++s) {{
                mixed_rot[s * 256u + tid] = u8[s] * {_INV_SQRT_2048:.9g}f;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_hc_epilogue_8192_basis2048",
        input_names=["up_rot", "normed", "signs_left_8192", "signs_right_2048"],
        output_names=["mixed_out", "mixed_rot"],
        source=source,
        header=_MEGAKERNEL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_hc_epilogue_rht8192_basis2048(
    up_rot: mx.array,
    normed: mx.array,
    signs_left_8192: mx.array,
    signs_right_2048: mx.array,
) -> Tuple[mx.array, mx.array]:
    """1-Launch fused `HC_epilogue_8192_mix + fwd_Basis_2048` -> `(mixed (1,1,2048) BF16, mixed_rot (1,1,2048) FP32)`."""
    k = _get_fused_hc_epilogue_basis2048_kernel()
    return k(
        inputs=[
            up_rot.reshape(8192).astype(mx.float32),
            normed.reshape(8192),
            signs_left_8192,
            signs_right_2048,
        ],
        grid=(512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(1, 1, 2048), (1, 1, 2048)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )


@functools.lru_cache(maxsize=None)
def _get_fused_gdn_ab_gates_kernel():
    """8 TGs x 4 SGs (32 SGs, 1/head): vectorized `uint4` `in_proj_ab` -> `g, beta` directly (0 slices)."""
    source = """
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint hv = threadgroup_position_in_grid.x * 4u + sg; // 0..31

        const device uint4* x4 = reinterpret_cast<const device uint4*>(x_in);
        const device uint4* wa4 = reinterpret_cast<const device uint4*>(ab_w + ulong(hv) * 2048ul);
        const device uint4* wb4 = reinterpret_cast<const device uint4*>(ab_w + ulong(hv + 32u) * 2048ul);

        float acc_a = 0.0f;
        float acc_b = 0.0f;
        for (uint idx = lane; idx < 256u; idx += 32u) {
            uint4 xv = x4[idx];
            uint4 av = wa4[idx];
            uint4 bv = wb4[idx];
            const thread bfloat16_t* xb = reinterpret_cast<const thread bfloat16_t*>(&xv);
            const thread bfloat16_t* ab = reinterpret_cast<const thread bfloat16_t*>(&av);
            const thread bfloat16_t* bb = reinterpret_cast<const thread bfloat16_t*>(&bv);
            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < 8u; ++k) {
                float xf = float(xb[k]);
                acc_a = metal::fma(xf, float(ab[k]), acc_a);
                acc_b = metal::fma(xf, float(bb[k]), acc_b);
            }
        }
        float a_val = float(bfloat16_t(metal::simd_sum(acc_a)));
        float b_val = float(bfloat16_t(metal::simd_sum(acc_b)));
        if (lane == 0u) {
            float sp = coastline_softplus_f32(a_val + dt_bias[hv]);
            g_out[hv] = metal::exp(-metal::exp(A_log[hv]) * sp);
            beta_out[hv] = coastline_sigmoid_f32(b_val);
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_gdn_ab_gates_8tg",
        input_names=["x_in", "ab_w", "A_log", "dt_bias"],
        output_names=["g_out", "beta_out"],
        source=source,
        header=_FUSED_MATH_HEADER,
        ensure_row_contiguous=True,
    )


def fused_gdn_ab_gates_t1(
    hidden_states: mx.array,
    ab_w: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
) -> Tuple[mx.array, mx.array]:
    """1-Launch fused `in_proj_ab` + `g/beta` decay gates for Qwen4 GDN (`B=1, T=1, H=2048, Hv=32`)."""
    k = _get_fused_gdn_ab_gates_kernel()
    return k(
        inputs=[hidden_states.reshape(2048), ab_w, a_log, dt_bias],
        grid=(8 * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, 1, 32), (1, 1, 32)],
        output_dtypes=[mx.float32, mx.float32],
    )


@functools.lru_cache(maxsize=None)
def _get_fused_gdn_pre_delta_noab_kernel():
    """64 TGs x 32 lanes (16 Q + 16 K + 32 V): conv1d(K=4) + shift + SiLU + Q/K L2-norm (gates precomputed)."""
    source = f"""
        const uint tg_x = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        if (tg_x < 16u) {{
            uint h = tg_x;
            uint ch_base = h * 128u;
            float v[4];
            float lsq = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 4u; ++i) {{
                uint c = i * 32u + lane;
                uint ch = ch_base + c;
                bfloat16_t r0 = conv_state[ch];
                bfloat16_t r1 = conv_state[8192u + ch];
                bfloat16_t r2 = conv_state[16384u + ch];
                bfloat16_t r3 = mixed_qkv[ch];
                new_conv_state[ch] = r1;
                new_conv_state[8192u + ch] = r2;
                new_conv_state[16384u + ch] = r3;
                const device bfloat16_t* cw = conv_w + ulong(ch) * 4ul;
                float acc = float(r0) * float(cw[0]);
                acc = metal::fma(float(r1), float(cw[1]), acc);
                acc = metal::fma(float(r2), float(cw[2]), acc);
                acc = metal::fma(float(r3), float(cw[3]), acc);
                float sv = coastline_silu_f32(acc);
                v[i] = sv;
                lsq = metal::fma(sv, sv, lsq);
            }}
            float inv = metal::rsqrt(metal::simd_sum(lsq) + 1e-6f) * {_INV_SQRT_128:.9g}f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 4u; ++i) q_out[ch_base + i * 32u + lane] = bfloat16_t(v[i] * inv);
        }} else if (tg_x < 32u) {{
            uint h = tg_x - 16u;
            uint ch_base = 2048u + h * 128u;
            float v[4];
            float lsq = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 4u; ++i) {{
                uint c = i * 32u + lane;
                uint ch = ch_base + c;
                bfloat16_t r0 = conv_state[ch];
                bfloat16_t r1 = conv_state[8192u + ch];
                bfloat16_t r2 = conv_state[16384u + ch];
                bfloat16_t r3 = mixed_qkv[ch];
                new_conv_state[ch] = r1;
                new_conv_state[8192u + ch] = r2;
                new_conv_state[16384u + ch] = r3;
                const device bfloat16_t* cw = conv_w + ulong(ch) * 4ul;
                float acc = float(r0) * float(cw[0]);
                acc = metal::fma(float(r1), float(cw[1]), acc);
                acc = metal::fma(float(r2), float(cw[2]), acc);
                acc = metal::fma(float(r3), float(cw[3]), acc);
                float sv = coastline_silu_f32(acc);
                v[i] = sv;
                lsq = metal::fma(sv, sv, lsq);
            }}
            float inv = metal::rsqrt(metal::simd_sum(lsq) + 1e-6f);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 4u; ++i) k_out[h * 128u + i * 32u + lane] = bfloat16_t(v[i] * inv);
        }} else {{
            uint hv = tg_x - 32u;
            uint ch_base = 4096u + hv * 128u;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 4u; ++i) {{
                uint c = i * 32u + lane;
                uint ch = ch_base + c;
                bfloat16_t r0 = conv_state[ch];
                bfloat16_t r1 = conv_state[8192u + ch];
                bfloat16_t r2 = conv_state[16384u + ch];
                bfloat16_t r3 = mixed_qkv[ch];
                new_conv_state[ch] = r1;
                new_conv_state[8192u + ch] = r2;
                new_conv_state[16384u + ch] = r3;
                const device bfloat16_t* cw = conv_w + ulong(ch) * 4ul;
                float acc = float(r0) * float(cw[0]);
                acc = metal::fma(float(r1), float(cw[1]), acc);
                acc = metal::fma(float(r2), float(cw[2]), acc);
                acc = metal::fma(float(r3), float(cw[3]), acc);
                v_out[hv * 128u + c] = bfloat16_t(coastline_silu_f32(acc));
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_gdn_pre_delta_noab_64tg",
        input_names=["mixed_qkv", "conv_state", "conv_w"],
        output_names=["q_out", "k_out", "v_out", "new_conv_state"],
        source=source,
        header=_FUSED_MATH_HEADER,
        ensure_row_contiguous=True,
    )


def fused_gdn_pre_delta_noab_t1(
    mixed_qkv: mx.array,
    conv_state: mx.array,
    conv_w_2d: mx.array,
) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    """64-TG Qwen4 GDN conv1d + shift + SiLU + Q/K L2-norm (`B=1, T=1`, gates computed in parallel)."""
    k = _get_fused_gdn_pre_delta_noab_kernel()
    return k(
        inputs=[mixed_qkv.reshape(8192), conv_state.reshape(3, 8192), conv_w_2d],
        grid=(64 * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, 1, 16, 128), (1, 1, 16, 128), (1, 1, 32, 128), (1, 3, 8192)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16, mx.bfloat16],
    )


@functools.lru_cache(maxsize=None)
def _get_fused_gated_delta_t1_f4_kernel():
    """Coalesced 128-bit `float4` state load/store T=1 gated_delta kernel (`Hv=32, Hk=16, Dk=128, Dv=128`)."""
    source = """
        const uint lane = thread_position_in_threadgroup.x; // 0..31 (4 contiguous floats = float4)
        const uint dv_idx = thread_position_in_grid.y;      // 0..127
        const uint hv_idx = thread_position_in_grid.z;      // 0..31
        const uint hk_idx = hv_idx >> 1;                    // 0..15

        const ulong row_f4 = (ulong(hv_idx) * 128ul + ulong(dv_idx)) * 32ul + ulong(lane);
        float4 st = reinterpret_cast<const device float4*>(state_in)[row_f4];

        const uint k_off = hk_idx * 128u + lane * 4u;
        float4 kv = float4(float(k[k_off]), float(k[k_off + 1u]), float(k[k_off + 2u]), float(k[k_off + 3u]));
        float4 qv = float4(float(q[k_off]), float(q[k_off + 1u]), float(q[k_off + 2u]), float(q[k_off + 3u]));

        float gv = g[hv_idx];
        st *= gv;
        float4 prod = st * kv;
        float kv_mem = metal::simd_sum((prod.x + prod.y) + (prod.z + prod.w));

        float delta = (float(v[hv_idx * 128u + dv_idx]) - kv_mem) * beta[hv_idx];
        st = metal::fma(kv, float4(delta), st);

        float4 oprod = st * qv;
        float out_v = metal::simd_sum((oprod.x + oprod.y) + (oprod.z + oprod.w));
        if (lane == 0u) {
            y[hv_idx * 128u + dv_idx] = bfloat16_t(out_v);
        }
        reinterpret_cast<device float4*>(state_out)[row_f4] = st;
    """
    return mx.fast.metal_kernel(
        name="qwen4_gated_delta_t1_f4_r8",
        input_names=["q", "k", "v", "g", "beta", "state_in"],
        output_names=["y", "state_out"],
        source=source,
        ensure_row_contiguous=True,
    )


def fused_gated_delta_t1_f4(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
) -> Tuple[mx.array, mx.array]:
    """Coalesced `float4` T=1 gated_delta kernel for Qwen4 (`B=1, T=1, Hk=16, Hv=32, D=128`, FP32 state)."""
    kern = _get_fused_gated_delta_t1_f4_kernel()
    return kern(
        inputs=[q, k, v, g, beta, state],
        grid=(32, 128, 32),
        threadgroup=(32, 8, 1),
        output_shapes=[(1, 1, 32, 128), (1, 32, 128, 128)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )

