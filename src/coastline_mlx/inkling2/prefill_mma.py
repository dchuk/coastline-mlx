"""Fused Dequant-in-Register `simdgroup_matrix<half>` Metal MMA Kernels for Inkling-2-Mini Prefill.

Hardware design (Apple Silicon G13 / M1 Pro 14-core GPU & M4 Max, <= 16 KB threadgroup SRAM):
  1. `aosoa_u4_dense_mma_prefill`:
     Fused 3.00 bpw `uint4` AoSoA-32 dense prefill GEMM (`[B, K] @ [M, K]^T -> [B, M] fp32`).
     Reads packed `[mt, n_sb, 3, 32] uint4` weights directly, unpacks `16x16` half tiles inside
     the `BK = 32` K-loop into per-SG threadgroup scratch, executes hardware
     `simdgroup_multiply_accumulate` (`half x half -> float`), multiplies `row_alpha` in FP32,
     and writes `[B, M]` FP32 with ZERO full `[M, K]` FP16 dense weight materialization in RAM.
  2. `var_moe_prefill_mma`:
     Fused grouped variable-rate (`0.75-3.00 bpw`) AoSoA-32 MoE prefill GEMM taking
     `(x_sorted, expert_offsets, active_experts, arena, offsets, rates, cids, luts, row_alpha)`
     (+ optional `pass_alpha`). Loops over each active expert's `[start, end)` token slice
     directly from the compressed AoSoA-32 byte arena with ZERO `[128, M, N]` FP16 buffer
     allocations and ZERO GPU->CPU syncs.
  3. `build_moe_csr_offsets_gpu`:
     Single-launch 1-TG GPU histogram + exclusive prefix sum producing `[E + 1] uint32` CSR
     offsets from sorted expert assignments (zero CPU sync).

Threadgroup SRAM budget (strictly <= 15.0 KB < 16 KB G13 2-TG/core occupancy ceiling):
  - `tg_lut_u4[512]`       =  8,192 B (4,096 half codebook entries, 16-B aligned)
  - `tg_x_u4[TILE_B * 5]`  <= 5,120 B (`TILE_B <= 64`, `LDX = 40` halfs = 5 `uint4`/row)
  - `tg_w_raw[4 * 128]`    =  2,048 B (`4` SGs x `16x16` half tile / `16x8` fp32 epilogue)
  - Peak total             = 15,360 B (15.0 KB)
"""

from __future__ import annotations

import functools
from typing import Optional

import mlx.core as mx

# ---------------------------------------------------------------------------
# Shared Metal Headers
# ---------------------------------------------------------------------------

_DENSE_MMA_HEADER = r"""
#include <metal_simdgroup_matrix>
"""

_VAR_MOE_MMA_HEADER = r"""
#include <metal_simdgroup_matrix>

constant uint MMA_AOSOA_Q[9] = {3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 12u};

template <uint RATE_ID>
static inline void decode_idx8_mma(uint u, ushort prev1, ushort prev2, thread uint* idx) {
    if (RATE_ID == 8u) {
        uint up = metal::simd_shuffle(u, prev1);
        idx[0] = ((up & 0x1FFu) << 3) | (u >> 21);
        idx[1] = ((up & 0x3Fu)  << 6) | ((u >> 18) & 0x3Fu);
        idx[2] = ((up & 0x7u)   << 9) | ((u >> 15) & 0x1FFu);
        idx[3] = (u >> 12) & 0xFFFu; idx[4] = (u >> 9) & 0xFFFu;
        idx[5] = (u >> 6)  & 0xFFFu; idx[6] = (u >> 3) & 0xFFFu; idx[7] = u & 0xFFFu;
    } else if (RATE_ID == 5u) {
        uint up = metal::simd_shuffle(u, prev1);
        uint w = ((up & 0x3FFu) << 16) | u;
        idx[0] = (w >> 14) & 0xFFFu; idx[1] = (w >> 12) & 0xFFFu;
        idx[2] = (w >> 10) & 0xFFFu; idx[3] = (w >> 8)  & 0xFFFu;
        idx[4] = (w >> 6)  & 0xFFFu; idx[5] = (w >> 4)  & 0xFFFu;
        idx[6] = (w >> 2)  & 0xFFFu; idx[7] =  w        & 0xFFFu;
    } else if (RATE_ID == 4u) {
        uint up = metal::simd_shuffle(u, prev1);
        uint w = ((up & 0x3FFu) << 14) | u;
        idx[0] = (w >> 12) & 0xFFFu; idx[1] = (w >> 10) & 0xFFFu;
        idx[2] = (w >> 8)  & 0xFFFu; idx[3] = (w >> 7)  & 0xFFFu;
        idx[4] = (w >> 5)  & 0xFFFu; idx[5] = (w >> 3)  & 0xFFFu;
        idx[6] = (w >> 1)  & 0xFFFu; idx[7] =  w        & 0xFFFu;
    } else if (RATE_ID == 3u) {
        uint up = metal::simd_shuffle(u, prev1);
        uint w = ((up & 0x3FFu) << 12) | u;
        idx[0] = (w >> 10) & 0xFFFu; idx[1] = (w >> 9)  & 0xFFFu;
        idx[2] = (w >> 7)  & 0xFFFu; idx[3] = (w >> 6)  & 0xFFFu;
        idx[4] = (w >> 4)  & 0xFFFu; idx[5] = (w >> 3)  & 0xFFFu;
        idx[6] = (w >> 1)  & 0xFFFu; idx[7] =  w        & 0xFFFu;
    } else if (RATE_ID == 2u) {
        uint up = metal::simd_shuffle(u, prev1);
        uint w = ((up & 0x3FFu) << 10) | u;
        idx[0] = (w >> 8)  & 0xFFFu; idx[1] = (w >> 7)  & 0xFFFu;
        idx[2] = (w >> 6)  & 0xFFFu; idx[3] = (w >> 5)  & 0xFFFu;
        idx[4] = (w >> 3)  & 0xFFFu; idx[5] = (w >> 2)  & 0xFFFu;
        idx[6] = (w >> 1)  & 0xFFFu; idx[7] =  w        & 0xFFFu;
    } else if (RATE_ID == 1u) {
        uint u1 = metal::simd_shuffle(u, prev1);
        uint u2 = metal::simd_shuffle(u, prev2);
        uint w = ((u2 & 0x7u) << 16) | (u1 << 8) | u;
        idx[0] = (w >> 7)  & 0xFFFu; idx[1] = (w >> 6)  & 0xFFFu;
        idx[2] = (w >> 5)  & 0xFFFu; idx[3] = (w >> 4)  & 0xFFFu;
        idx[4] = (w >> 3)  & 0xFFFu; idx[5] = (w >> 2)  & 0xFFFu;
        idx[6] = (w >> 1)  & 0xFFFu; idx[7] =  w        & 0xFFFu;
    } else if (RATE_ID == 0u) {
        uint u1 = metal::simd_shuffle(u, prev1);
        uint u2 = metal::simd_shuffle(u, prev2);
        uint w = ((u2 & 0x1Fu) << 12) | (u1 << 6) | u;
        idx[0] = (w >> 5)  & 0xFFFu; idx[1] = (w >> 4)  & 0xFFFu;
        idx[2] = (w >> 3)  & 0xFFFu; idx[3] = (idx[2] * 2517u + 1365u) & 0xFFFu;
        idx[4] = (w >> 2)  & 0xFFFu; idx[5] = (w >> 1)  & 0xFFFu;
        idx[6] =  w        & 0xFFFu; idx[7] = (idx[6] * 2517u + 1365u) & 0xFFFu;
    } else if (RATE_ID == 6u) {
        uint up = metal::simd_shuffle(u, prev1);
        uint w = ((up & 0x1FFu) << 18) | u;
        idx[0] = (w >> 15) & 0xFFFu; idx[1] = (w >> 13) & 0xFFFu;
        idx[2] = (w >> 11) & 0xFFFu; idx[3] = (w >> 9)  & 0xFFFu;
        idx[4] = (w >> 6)  & 0xFFFu; idx[5] = (w >> 4)  & 0xFFFu;
        idx[6] = (w >> 2)  & 0xFFFu; idx[7] =  w        & 0xFFFu;
    } else {
        uint up = metal::simd_shuffle(u, prev1);
        uint w = ((up & 0x1FFu) << 20) | u;
        idx[0] = (w >> 17) & 0xFFFu; idx[1] = (w >> 15) & 0xFFFu;
        idx[2] = (w >> 12) & 0xFFFu; idx[3] = (w >> 10) & 0xFFFu;
        idx[4] = (w >> 7)  & 0xFFFu; idx[5] = (w >> 5)  & 0xFFFu;
        idx[6] = (w >> 2)  & 0xFFFu; idx[7] =  w        & 0xFFFu;
    }
}

template <uint BL, uint MASK>
static inline uint pop_bits32_mma(thread uint& rem, thread uint& nbits, thread const device uint*& wp) {
    if (nbits >= BL) {
        nbits -= BL;
        return (rem >> nbits) & MASK;
    }
    uint w = *wp;
    wp += 32u;
    uint need = BL - nbits;
    uint u = ((rem << need) | (w >> (32u - need))) & MASK;
    rem = w;
    nbits = 32u - need;
    return u;
}

template <uint BL, uint MASK>
static inline uint pop_bits16_mma(thread uint& rem, thread uint& nbits, thread const device ushort*& wp) {
    if (nbits < BL) {
        rem = (rem << 16) | uint(*wp);
        wp += 32u;
        nbits += 16u;
        if (BL > 16u && nbits < BL) {
            rem = (rem << 16) | uint(*wp);
            wp += 32u;
            nbits += 16u;
        }
    }
    nbits -= BL;
    return (rem >> nbits) & MASK;
}

static inline void decode_next_sb16_idx8(
    uint rid,
    thread uint& rem,
    thread uint& nbits,
    thread const device uint*& wp,
    ushort prev1,
    ushort prev2,
    thread uint* idx)
{
    switch (rid) {
        case 0u: { uint u = pop_bits32_mma<6u,  0x3Fu>(rem, nbits, wp);     decode_idx8_mma<0u>(u, prev1, prev2, idx); } break;
        case 1u: { uint u = pop_bits32_mma<8u,  0xFFu>(rem, nbits, wp);     decode_idx8_mma<1u>(u, prev1, prev2, idx); } break;
        case 2u: { uint u = pop_bits32_mma<10u, 0x3FFu>(rem, nbits, wp);    decode_idx8_mma<2u>(u, prev1, prev2, idx); } break;
        case 3u: { uint u = pop_bits32_mma<12u, 0xFFFu>(rem, nbits, wp);    decode_idx8_mma<3u>(u, prev1, prev2, idx); } break;
        case 4u: { uint u = pop_bits32_mma<14u, 0x3FFFu>(rem, nbits, wp);   decode_idx8_mma<4u>(u, prev1, prev2, idx); } break;
        case 5u: { uint u = pop_bits32_mma<16u, 0xFFFFu>(rem, nbits, wp);   decode_idx8_mma<5u>(u, prev1, prev2, idx); } break;
        case 6u: { uint u = pop_bits32_mma<18u, 0x3FFFFu>(rem, nbits, wp);  decode_idx8_mma<6u>(u, prev1, prev2, idx); } break;
        case 7u: { uint u = pop_bits32_mma<20u, 0xFFFFFu>(rem, nbits, wp);  decode_idx8_mma<7u>(u, prev1, prev2, idx); } break;
        default: { uint u = pop_bits32_mma<24u, 0xFFFFFFu>(rem, nbits, wp); decode_idx8_mma<8u>(u, prev1, prev2, idx); } break;
    }
}

static inline void decode_next_sb8_idx8(
    uint rid,
    thread uint& rem,
    thread uint& nbits,
    thread const device ushort*& wp,
    ushort prev1,
    ushort prev2,
    thread uint* idx)
{
    switch (rid) {
        case 0u: { uint u = pop_bits16_mma<6u,  0x3Fu>(rem, nbits, wp);     decode_idx8_mma<0u>(u, prev1, prev2, idx); } break;
        case 1u: { uint u = pop_bits16_mma<8u,  0xFFu>(rem, nbits, wp);     decode_idx8_mma<1u>(u, prev1, prev2, idx); } break;
        case 2u: { uint u = pop_bits16_mma<10u, 0x3FFu>(rem, nbits, wp);    decode_idx8_mma<2u>(u, prev1, prev2, idx); } break;
        case 3u: { uint u = pop_bits16_mma<12u, 0xFFFu>(rem, nbits, wp);    decode_idx8_mma<3u>(u, prev1, prev2, idx); } break;
        case 4u: { uint u = pop_bits16_mma<14u, 0x3FFFu>(rem, nbits, wp);   decode_idx8_mma<4u>(u, prev1, prev2, idx); } break;
        case 5u: { uint u = pop_bits16_mma<16u, 0xFFFFu>(rem, nbits, wp);   decode_idx8_mma<5u>(u, prev1, prev2, idx); } break;
        case 6u: { uint u = pop_bits16_mma<18u, 0x3FFFFu>(rem, nbits, wp);  decode_idx8_mma<6u>(u, prev1, prev2, idx); } break;
        case 7u: { uint u = pop_bits16_mma<20u, 0xFFFFFu>(rem, nbits, wp);  decode_idx8_mma<7u>(u, prev1, prev2, idx); } break;
        default: { uint u = pop_bits16_mma<24u, 0xFFFFFFu>(rem, nbits, wp); decode_idx8_mma<8u>(u, prev1, prev2, idx); } break;
    }
}
"""


# ---------------------------------------------------------------------------
# 1. Fused Dense 3.00 bpw uint4 AoSoA-32 `simdgroup_matrix<half>` Prefill MMA
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_aosoa_u4_dense_mma_prefill_kernel(nb8: int):
    """Fused 3.00 bpw uint4 AoSoA-32 `simdgroup_matrix<half>` GEMM (4 SGs = 128 threads, <= 15 KB TG SRAM)."""
    nb8_i = int(nb8)
    tile_b = nb8_i * 8
    ldx = 40  # padded row stride in halfs (5 x uint4 = 80 B, 16-B aligned, reduces transpose bank conflicts)
    ldx_u4 = ldx // 8
    src = f"""
        constexpr uint NB8 = {nb8_i}u;
        constexpr uint TILE_B = {tile_b}u;
        constexpr uint LDX = {ldx}u;
        constexpr uint LDX_U4 = {ldx_u4}u;

        const uint b_rows = uint(x_h_shape[0]);
        const uint n_cols = uint(x_h_shape[1]);
        const uint m_rows = uint(row_alpha_shape[0]);
        const uint b_start = threadgroup_position_in_grid.y * TILE_B;
        if (b_start >= b_rows) return;
        const uint n_tok = min(TILE_B, b_rows - b_start);
        const uint n_tok_pad = (n_tok + 7u) & ~7u;
        const uint total_u4 = n_tok_pad * 4u;

        const uint tid = thread_position_in_threadgroup.x; // 0..127 (4 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const ushort prev1 = ushort((lane + 31u) & 31u);

        // Strictly <= 15.0 KB threadgroup SRAM (8 KB LUT + <=5 KB X + 2 KB W/epilogue)
        threadgroup uint4 tg_lut_u4[512];
        threadgroup uint4 tg_x_u4[TILE_B * LDX_U4];
        threadgroup float tg_w_raw[4 * 128];

        const device uint4* lut_s4 = reinterpret_cast<const device uint4*>(lut);
        for (uint i = tid; i < 512u; i += 128u) {{
            tg_lut_u4[i] = lut_s4[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const threadgroup half* tg_lut = reinterpret_cast<const threadgroup half*>(tg_lut_u4);
        threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_x_u4);
        threadgroup float* mo = tg_w_raw + sg * 128u;
        threadgroup half* my_w = reinterpret_cast<threadgroup half*>(mo);

        const uint mt = m_rows >> 4;
        const uint n_sb = n_cols >> 8;
        const uint m_tile = threadgroup_position_in_grid.x * 4u + sg;
        const bool m_tile_valid = (m_tile < mt);
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;

        const device uint4* w4 = reinterpret_cast<const device uint4*>(packed)
            + (m_tile_valid ? (ulong(m_tile) * ulong(n_sb) * 96ul + ulong(lane)) : 0ul);

        simdgroup_matrix<float, 8, 8> acc0[NB8];
        simdgroup_matrix<float, 8, 8> acc1[NB8];
        for (uint b8 = 0u; b8 < NB8; ++b8) {{
            acc0[b8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc1[b8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }}

        for (uint sb = 0u; sb < n_sb; ++sb) {{
            uint xs[12];
            if (m_tile_valid) {{
                uint4 c0 = w4[0];
                uint4 c1 = w4[32];
                uint4 c2 = w4[64];
                w4 += 96u;
                xs[0] = c0.x; xs[1] = c0.y; xs[2] = c0.z; xs[3] = c0.w;
                xs[4] = c1.x; xs[5] = c1.y; xs[6] = c1.z; xs[7] = c1.w;
                xs[8] = c2.x; xs[9] = c2.y; xs[10] = c2.z; xs[11] = c2.w;
            }}

            #pragma clang loop unroll(disable)
            for (uint g = 0u; g < 4u; ++g) {{
                uint x0 = 0u, x1 = 0u, x2 = 0u;
                if (m_tile_valid) {{
                    x0 = xs[g * 3u + 0u];
                    x1 = xs[g * 3u + 1u];
                    x2 = xs[g * 3u + 2u];
                }}

                #pragma clang loop unroll(disable)
                for (uint h = 0u; h < 2u; ++h) {{
                    const uint k_blk = sb * 256u + g * 64u + h * 32u;
                    for (uint i = tid; i < total_u4; i += 128u) {{
                        const uint tr = i >> 2;
                        const uint c4 = i & 3u;
                        const uint dst_idx = tr * LDX_U4 + c4;
                        if (tr < n_tok) {{
                            const device uint4* src_u4 = reinterpret_cast<const device uint4*>(
                                x_h + ulong(b_start + tr) * ulong(n_cols) + ulong(k_blk + (c4 << 3))
                            );
                            tg_x_u4[dst_idx] = *src_u4;
                        }} else {{
                            tg_x_u4[dst_idx] = uint4(0u);
                        }}
                    }}
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (m_tile_valid) {{
                        const uint u0 = (h == 0u) ? (x0 >> 8) : (((x1 & 0xFFFFu) << 8) | (x2 >> 24));
                        const uint u1 = (h == 0u) ? (((x0 & 0xFFu) << 16) | (x1 >> 16)) : (x2 & 0xFFFFFFu);

                        #pragma clang loop unroll(disable)
                        for (uint sub_k = 0u; sub_k < 2u; ++sub_k) {{
                            const uint u = (sub_k == 0u) ? u0 : u1;
                            const uint up = metal::simd_shuffle(u, prev1);
                            threadgroup half4* wd = reinterpret_cast<threadgroup half4*>(
                                my_w + local_r * 16u + local_c0
                            );
                            wd[0] = half4(
                                tg_lut[((up & 0x1FFu) << 3) | (u >> 21)],
                                tg_lut[((up & 0x3Fu)  << 6) | ((u >> 18) & 0x3Fu)],
                                tg_lut[((up & 0x7u)   << 9) | ((u >> 15) & 0x1FFu)],
                                tg_lut[(u >> 12) & 0xFFFu]
                            );
                            wd[1] = half4(
                                tg_lut[(u >> 9) & 0xFFFu],
                                tg_lut[(u >> 6) & 0xFFFu],
                                tg_lut[(u >> 3) & 0xFFFu],
                                tg_lut[ u       & 0xFFFu]
                            );
                            simdgroup_barrier(mem_flags::mem_threadgroup);

                            simdgroup_matrix<half, 8, 8> w00, w01, w10, w11;
                            simdgroup_load(w00, my_w,        16ul);
                            simdgroup_load(w01, my_w + 8u,   16ul);
                            simdgroup_load(w10, my_w + 128u, 16ul);
                            simdgroup_load(w11, my_w + 136u, 16ul);

                            const uint x_k_off = sub_k * 16u;
                            for (uint b8 = 0u; b8 < NB8; ++b8) {{
                                if (b8 * 8u >= n_tok) break;
                                simdgroup_matrix<half, 8, 8> xm0, xm1;
                                const threadgroup half* xb = tg_x + (b8 * 8u) * LDX + x_k_off;
                                simdgroup_load(xm0, xb,      ulong(LDX), ulong2(0, 0), true);
                                simdgroup_load(xm1, xb + 8u, ulong(LDX), ulong2(0, 0), true);
                                simdgroup_multiply_accumulate(acc0[b8], w00, xm0, acc0[b8]);
                                simdgroup_multiply_accumulate(acc0[b8], w01, xm1, acc0[b8]);
                                simdgroup_multiply_accumulate(acc1[b8], w10, xm0, acc1[b8]);
                                simdgroup_multiply_accumulate(acc1[b8], w11, xm1, acc1[b8]);
                            }}
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                        }}
                    }}
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }}
            }}
        }}

        if (m_tile_valid) {{
            const uint r = lane & 15u;
            const uint j0 = lane >> 4;
            const uint row = m_tile * 16u + r;
            const float alpha = float(row_alpha[row]);
            for (uint b8 = 0u; b8 < NB8; ++b8) {{
                const uint tok0 = b8 * 8u;
                if (tok0 >= n_tok) break;
                simdgroup_store(acc0[b8], mo,       8ul);
                simdgroup_store(acc1[b8], mo + 64u, 8ul);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint n_sub = min(8u, n_tok - tok0);
                for (uint j = j0; j < n_sub; j += 2u) {{
                    out[ulong(b_start + tok0 + j) * ulong(m_rows) + ulong(row)] = mo[r * 8u + j] * alpha;
                }}
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_u4_dense_mma_nb{nb8_i}",
        input_names=["x_h", "packed", "lut", "row_alpha"],
        output_names=["out"],
        header=_DENSE_MMA_HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


def aosoa_u4_dense_mma_prefill(
    x: mx.array,
    packed: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    *,
    softcap_vocab: int = 0,
) -> mx.array:
    """Fused dequant-in-register `simdgroup_matrix<half>` 3.00 bpw uint4 AoSoA-32 dense prefill GEMM.

    Computes `x @ W^T` in FP32 without ever materializing an `[M, N]` FP16 dense weight matrix in RAM.
    Requires `m % 16 == 0` and `n % 256 == 0`.
    """
    m_i = int(m)
    n_i = int(n)
    if m_i <= 0 or (m_i % 16) != 0:
        raise ValueError(f"aosoa_u4_dense_mma_prefill requires m > 0 divisible by 16, got m={m}")
    if n_i <= 0 or (n_i % 256) != 0:
        raise ValueError(f"aosoa_u4_dense_mma_prefill requires n > 0 divisible by 256, got n={n}")

    orig_shape = x.shape
    x2 = x.reshape(-1, n_i)
    b = int(x2.shape[0])
    if b == 0:
        return mx.zeros((*orig_shape[:-1], m_i), dtype=mx.float32)

    x_h = x2 if x2.dtype == mx.float16 else x2.astype(mx.float16)
    lut_h = lut if lut.dtype == mx.float16 else lut.astype(mx.float16)
    packed_u8 = packed if packed.dtype == mx.uint8 else packed.astype(mx.uint8)

    if b <= 8:
        nb8 = 1
    elif b <= 16:
        nb8 = 2
    elif b <= 32 or (b <= 64 and m_i <= 1024):
        nb8 = 4
    else:
        nb8 = 8

    tile_b = nb8 * 8
    mt = m_i // 16
    n_tg_m = (mt + 3) // 4
    n_tg_b = (b + tile_b - 1) // tile_b
    k = _get_aosoa_u4_dense_mma_prefill_kernel(nb8)
    out = k(
        inputs=[x_h, packed_u8, lut_h, row_alpha.reshape(-1)],
        grid=(n_tg_m * 128, n_tg_b, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, m_i)],
        output_dtypes=[mx.float32],
    )[0]

    if softcap_vocab > 0:
        if softcap_vocab < m_i:
            idx = mx.arange(m_i, dtype=mx.int32)[None, :]
            out = mx.where(idx < int(softcap_vocab), out, mx.array(-float("inf"), dtype=mx.float32))
        out = 30.0 * mx.tanh(out * (1.0 / 30.0))

    return out.reshape(*orig_shape[:-1], m_i)


# ---------------------------------------------------------------------------
# 2. Single-Launch GPU CSR Expert Offsets Builder (Zero CPU Sync)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_build_moe_csr_offsets_kernel(n_experts: int):
    e = int(n_experts)
    src = f"""
        constexpr uint E = {e}u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint n = uint(sorted_e_shape[0]);

        threadgroup atomic_uint counts[E];
        for (uint b = tid; b < E; b += 256u) {{
            atomic_store_explicit(&counts[b], 0u, memory_order_relaxed);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < n; i += 256u) {{
            const uint key = uint(sorted_e[i]);
            if (key < E) {{
                atomic_fetch_add_explicit(&counts[key], 1u, memory_order_relaxed);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = tid; b <= E; b += 256u) {{
            uint s = 0u;
            for (uint k = 0u; k < b; ++k) {{
                s += atomic_load_explicit(&counts[k], memory_order_relaxed);
            }}
            expert_offsets[b] = s;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_moe_csr_offsets_e{e}",
        input_names=["sorted_e"],
        output_names=["expert_offsets"],
        source=src,
        ensure_row_contiguous=True,
    )


def build_moe_csr_offsets_gpu(sorted_e: mx.array, n_experts: int = 128) -> mx.array:
    """Compute `[n_experts + 1]` uint32 CSR expert offsets on GPU in 1 launch (zero CPU sync)."""
    e = int(n_experts)
    if e < 1 or e > 512:
        raise ValueError(f"build_moe_csr_offsets_gpu requires 1 <= n_experts <= 512, got {n_experts}")
    se = sorted_e.reshape(-1)
    if se.dtype != mx.uint32:
        se = se.astype(mx.uint32)
    if int(se.shape[0]) == 0:
        return mx.zeros((e + 1,), dtype=mx.uint32)
    return _get_build_moe_csr_offsets_kernel(e)(
        inputs=[se],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(e + 1,)],
        output_dtypes=[mx.uint32],
    )[0]


# ---------------------------------------------------------------------------
# 3. Fused Variable-Rate AoSoA-32 Grouped MoE `simdgroup_matrix<half>` MMA
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_var_moe_prefill_mma_kernel(is_sb16: bool, has_pass_alpha: bool, nb8: int):
    """Fused grouped variable-rate (0.75-3.00 bpw) AoSoA-32 MoE MMA (4 SGs, <= 15 KB TG SRAM)."""
    nb8_i = int(nb8)
    tile_b = nb8_i * 8
    ldx = 40
    ldx_u4 = ldx // 8
    sb_cols = 256 if is_sb16 else 128
    n_k32_per_sb = 8 if is_sb16 else 4
    w_ptr_t = "uint" if is_sb16 else "ushort"
    decode_fn = "decode_next_sb16_idx8" if is_sb16 else "decode_next_sb8_idx8"

    inputs = [
        "x_sorted",
        "expert_offsets",
        "active_experts",
        "arena",
        "offsets",
        "rates",
        "cids",
        "luts",
        "row_alpha",
    ]
    if has_pass_alpha:
        inputs.append("pass_alpha")
        pa_mul = " * float(pass_alpha[ulong(e) * ulong(m_rows) + ulong(row)])"
    else:
        pa_mul = ""

    src = f"""
        constexpr uint NB8 = {nb8_i}u;
        constexpr uint TILE_B = {tile_b}u;
        constexpr uint LDX = {ldx}u;
        constexpr uint LDX_U4 = {ldx_u4}u;
        constexpr uint SB_COLS = {sb_cols}u;
        constexpr uint N_K32_PER_SB = {n_k32_per_sb}u;

        const uint sel_idx = threadgroup_position_in_grid.y;
        const uint z_idx = threadgroup_position_in_grid.z;
        const uint n_z = threadgroups_per_grid.z;

        const uint start = uint(expert_offsets[sel_idx]);
        const uint end = uint(expert_offsets[sel_idx + 1u]);
        if (start + z_idx * TILE_B >= end) return;

        const uint e = uint(active_experts[sel_idx]);
        const uint m_rows = uint(row_alpha_shape[1]);
        const uint n_cols = uint(x_sorted_shape[1]);
        const uint mt = m_rows >> 4;
        const uint n_sb = n_cols / SB_COLS;

        const uint tid = thread_position_in_threadgroup.x; // 0..127 (4 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const ushort prev1 = ushort((lane + 31u) & 31u);
        const ushort prev2 = ushort((lane + 30u) & 31u);

        // Strictly <= 15.0 KB threadgroup SRAM (8 KB LUT + <=5 KB X + 2 KB W/epilogue)
        threadgroup uint4 tg_lut_u4[512];
        threadgroup uint4 tg_x_u4[TILE_B * LDX_U4];
        threadgroup float tg_w_raw[4 * 128];

        const device uint4* lut_s4 = reinterpret_cast<const device uint4*>(luts + ulong(cids[e]) * 4096ul);
        for (uint i = tid; i < 512u; i += 128u) {{
            tg_lut_u4[i] = lut_s4[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const threadgroup half* tg_lut = reinterpret_cast<const threadgroup half*>(tg_lut_u4);
        threadgroup half* tg_x = reinterpret_cast<threadgroup half*>(tg_x_u4);
        threadgroup float* mo = tg_w_raw + sg * 128u;
        threadgroup half* my_w = reinterpret_cast<threadgroup half*>(mo);

        const uint m_tile = threadgroup_position_in_grid.x * 4u + sg;
        const bool m_tile_valid = (m_tile < mt);
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;

        const uint rid = uint(rates[e]);
        const uint q_words = MMA_AOSOA_Q[rid];
        const device {w_ptr_t}* sb_base = reinterpret_cast<const device {w_ptr_t}*>(arena + ulong(offsets[e]))
            + (m_tile_valid ? (ulong(m_tile) * ulong(n_sb) * ulong(q_words) * 32ul) : 0ul);

        const uint out_r = lane & 15u;
        const uint out_j0 = lane >> 4;
        const uint row = m_tile * 16u + out_r;
        const float alpha = m_tile_valid
            ? (float(row_alpha[ulong(e) * ulong(m_rows) + ulong(row)]){pa_mul})
            : 0.0f;

        for (uint tok_off = start + z_idx * TILE_B; tok_off < end; tok_off += n_z * TILE_B) {{
            const uint n_tok = min(TILE_B, end - tok_off);
            const uint n_tok_pad = (n_tok + 7u) & ~7u;
            const uint total_u4 = n_tok_pad * 4u;

            simdgroup_matrix<float, 8, 8> acc0[NB8];
            simdgroup_matrix<float, 8, 8> acc1[NB8];
            for (uint b8 = 0u; b8 < NB8; ++b8) {{
                acc0[b8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                acc1[b8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }}

            const device {w_ptr_t}* wp = sb_base + (m_tile_valid ? ulong(lane) : 0ul);

            for (uint sb = 0u; sb < n_sb; ++sb) {{
                uint rem = 0u;
                uint nbits = 0u;
                #pragma clang loop unroll(disable)
                for (uint k2 = 0u; k2 < N_K32_PER_SB; ++k2) {{
                    const uint k_blk = sb * SB_COLS + k2 * 32u;
                    for (uint i = tid; i < total_u4; i += 128u) {{
                        const uint tr = i >> 2;
                        const uint c4 = i & 3u;
                        const uint dst_idx = tr * LDX_U4 + c4;
                        if (tr < n_tok) {{
                            const device uint4* src_u4 = reinterpret_cast<const device uint4*>(
                                x_sorted + ulong(tok_off + tr) * ulong(n_cols) + ulong(k_blk + (c4 << 3))
                            );
                            tg_x_u4[dst_idx] = *src_u4;
                        }} else {{
                            tg_x_u4[dst_idx] = uint4(0u);
                        }}
                    }}
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (m_tile_valid) {{
                        #pragma clang loop unroll(disable)
                        for (uint sub_k = 0u; sub_k < 2u; ++sub_k) {{
                            uint idx[8];
                            {decode_fn}(rid, rem, nbits, wp, prev1, prev2, idx);
                            threadgroup half4* wd = reinterpret_cast<threadgroup half4*>(
                                my_w + local_r * 16u + local_c0
                            );
                            wd[0] = half4(tg_lut[idx[0]], tg_lut[idx[1]], tg_lut[idx[2]], tg_lut[idx[3]]);
                            wd[1] = half4(tg_lut[idx[4]], tg_lut[idx[5]], tg_lut[idx[6]], tg_lut[idx[7]]);
                            simdgroup_barrier(mem_flags::mem_threadgroup);

                            simdgroup_matrix<half, 8, 8> w00, w01, w10, w11;
                            simdgroup_load(w00, my_w,        16ul);
                            simdgroup_load(w01, my_w + 8u,   16ul);
                            simdgroup_load(w10, my_w + 128u, 16ul);
                            simdgroup_load(w11, my_w + 136u, 16ul);

                            const uint x_k_off = sub_k * 16u;
                            for (uint b8 = 0u; b8 < NB8; ++b8) {{
                                if (b8 * 8u >= n_tok) break;
                                simdgroup_matrix<half, 8, 8> xm0, xm1;
                                const threadgroup half* xb = tg_x + (b8 * 8u) * LDX + x_k_off;
                                simdgroup_load(xm0, xb,      ulong(LDX), ulong2(0, 0), true);
                                simdgroup_load(xm1, xb + 8u, ulong(LDX), ulong2(0, 0), true);
                                simdgroup_multiply_accumulate(acc0[b8], w00, xm0, acc0[b8]);
                                simdgroup_multiply_accumulate(acc0[b8], w01, xm1, acc0[b8]);
                                simdgroup_multiply_accumulate(acc1[b8], w10, xm0, acc1[b8]);
                                simdgroup_multiply_accumulate(acc1[b8], w11, xm1, acc1[b8]);
                            }}
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                        }}
                    }}
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }}
            }}

            if (m_tile_valid) {{
                for (uint b8 = 0u; b8 < NB8; ++b8) {{
                    const uint tok0 = b8 * 8u;
                    if (tok0 >= n_tok) break;
                    simdgroup_store(acc0[b8], mo,       8ul);
                    simdgroup_store(acc1[b8], mo + 64u, 8ul);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    const uint n_sub = min(8u, n_tok - tok0);
                    for (uint j = out_j0; j < n_sub; j += 2u) {{
                        out[ulong(tok_off + tok0 + j) * ulong(m_rows) + ulong(row)] = mo[out_r * 8u + j] * alpha;
                    }}
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_var_moe_prefill_mma_sb{16 if is_sb16 else 8}_pa{int(has_pass_alpha)}_nb{nb8_i}",
        input_names=inputs,
        output_names=["out"],
        header=_VAR_MOE_MMA_HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


def var_moe_prefill_mma(
    x_sorted: mx.array,
    expert_offsets: mx.array,
    active_experts: mx.array,
    arena: mx.array,
    offsets: mx.array,
    rates: mx.array,
    cids: mx.array,
    luts: mx.array,
    row_alpha: mx.array,
    *,
    m: Optional[int] = None,
    n: Optional[int] = None,
    pass_alpha: Optional[mx.array] = None,
) -> mx.array:
    """Fused grouped variable-rate AoSoA-32 MoE prefill MMA (`[N_slots, K] -> [N_slots, M] fp32`).

    Loops over each active expert's `[expert_offsets[i], expert_offsets[i + 1])` token slice
    directly from the compressed variable-rate AoSoA-32 arena (`0.75-3.00 bpw`, `S_K=16` or
    `S_K=8`), with ZERO `[E, M, N]` FP16 dense weight materialization and ZERO CPU sync.
    """
    m_i = int(row_alpha.shape[1]) if m is None else int(m)
    n_i = int(x_sorted.shape[-1]) if n is None else int(n)
    if m_i <= 0 or (m_i % 16) != 0:
        raise ValueError(f"var_moe_prefill_mma requires m > 0 divisible by 16, got m={m_i}")
    if n_i <= 0 or (n_i % 128) != 0:
        raise ValueError(f"var_moe_prefill_mma requires n > 0 divisible by 128, got n={n_i}")

    x2 = x_sorted.reshape(-1, n_i)
    n_slots = int(x2.shape[0])
    ae = active_experts.reshape(-1)
    n_active = int(ae.shape[0])
    if n_slots == 0 or n_active == 0:
        return mx.zeros((n_slots, m_i), dtype=mx.float32)

    eo = expert_offsets.reshape(-1)
    if int(eo.shape[0]) != n_active + 1:
        raise ValueError(
            f"expert_offsets length ({int(eo.shape[0])}) must equal len(active_experts) + 1 ({n_active + 1})"
        )

    x_h = x2 if x2.dtype == mx.float16 else x2.astype(mx.float16)
    luts_h = luts if luts.dtype == mx.float16 else luts.astype(mx.float16)
    arena_u8 = arena if arena.dtype == mx.uint8 else arena.astype(mx.uint8)
    if eo.dtype != mx.uint32:
        eo = eo.astype(mx.uint32)
    if ae.dtype != mx.uint32:
        ae = ae.astype(mx.uint32)
    offsets_u32 = offsets if offsets.dtype == mx.uint32 else offsets.astype(mx.uint32)
    rates_u8 = rates if rates.dtype == mx.uint8 else rates.astype(mx.uint8)
    cids_u8 = cids if cids.dtype == mx.uint8 else cids.astype(mx.uint8)

    kt = n_i // 16
    is_sb16 = (kt % 16) == 0
    avg_tok = n_slots / max(1, n_active)
    if avg_tok <= 12.0:
        nb8 = 2
    elif avg_tok <= 28.0:
        nb8 = 4
    else:
        nb8 = 8

    tile_b = nb8 * 8
    mt = m_i // 16
    n_tg_m = (mt + 3) // 4

    # Launch-time Z-parallelism heuristic (no CPU sync): saturate 14-core G13 on small expert counts
    # and split straggler hot experts when average tokens/expert approaches TILE_B.
    if n_active * n_tg_m < 112 and n_slots > n_active * tile_b:
        n_z = min(8, max(1, (n_slots + n_active * tile_b - 1) // (n_active * tile_b)))
    elif avg_tok > tile_b * 0.75:
        n_z = 2
    else:
        n_z = 1

    has_pa = pass_alpha is not None
    inps = [x_h, eo, ae, arena_u8, offsets_u32, rates_u8, cids_u8, luts_h, row_alpha]
    if has_pa:
        assert pass_alpha is not None
        inps.append(pass_alpha)

    k = _get_var_moe_prefill_mma_kernel(is_sb16, has_pa, nb8)
    return k(
        inputs=inps,
        grid=(n_tg_m * 128, n_active, n_z),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_slots, m_i)],
        output_dtypes=[mx.float32],
    )[0]


__all__ = [
    "aosoa_u4_dense_mma_prefill",
    "build_moe_csr_offsets_gpu",
    "var_moe_prefill_mma",
]
