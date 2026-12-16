"""High-performance Apple Silicon Metal kernels for LoyalAI/loyal-6gb (TQ1_0 + Prism Hadamard explicit-post).

Provides:
  1. GPU Metal weight repackers straight from raw GGUF TQ1_0 bytes (~50 ms for 24.3B params):
       - `t2b` mode (default on >=16 GiB Macs): lossless 2-bit IEEE-754 half2 SoA uint4
         layout (`6.27 GB` for 400 linears, ~135.6 GB/s on M1 Pro = 76% DRAM peak).
       - `tq1` mode (ultra-compact): exact 1.6875-bpw TQ1_0 SWAR uint4 SoA layout
         (`5.13 GB` for 400 linears, ~93.5 GB/s on M1 Pro, zero weight bloat).
  2. GEMV (B=1), Small-B GEMM (B=2..8 for MTP verify), and fast FP16 dequant (B>8 prefill)
     for both `t2b` and `tq1` layouts, plus `0x4000` (max-speed) and `0x6400` (exact-FP16) options.
  3. Fused Prism Hadamard `H_1024` (normalized Sylvester Walsh-Hadamard) + `explicit-post`
     signs + per-256 `xsum25` Metal kernels for all 4 prologue/epilogue sites:
       - `fused_rmsnorm_wht1024_signs` (d=5120, optional raw `x_norm` output for GDN alpha/beta)
       - `fused_swiglu_wht1024_signs` (d=17408)
       - `fused_attn_gate_wht1024_signs` (d=6144)
       - `fused_gdn_norm_gate_wht1024_signs` (d=6144)
  4. Exact GGUF `Q2_K` embedding lookup (`417 MB`) and `Q3_K` LM-head GEMV (`546 MB`, with
     optional 16-row shortlist tiles for MTP drafting).
"""

from __future__ import annotations

from typing import Optional, Tuple

import mlx.core as mx


# ==============================================================================
# 1. GPU Metal Weight Repackers (raw GGUF TQ1_0 bytes -> coalesced uint4 SoA)
# ==============================================================================

_KERNEL_REPACK_TQ1_TO_T2B_U4 = mx.fast.metal_kernel(
    name="loyal_repack_tq1_to_t2b_u4",
    input_names=["raw_u8"],
    output_names=["q_u4", "d_f16"],
    source="""
        // One thread per (row, ib) block.
        // raw_u8: [M, NB, 54] uint8  (qs[0..47], qh[48..51], d_fp16[52..53])
        // q_u4:   [M/32, NB, 4, 32, 4] uint32 (each uint32 = 8 half2 pairs: even bits 0..14, odd bits 16..30)
        // d_f16:  [M/32, NB, 32] half
        uint idx = thread_position_in_grid.x;
        uint total = (uint)M * (uint)NB;
        if (idx >= total) return;

        uint row = idx / (uint)NB;
        uint ib  = idx % (uint)NB;
        uint tile = row >> 5;
        uint lane = row & 31u;

        device const uchar* blk = raw_u8 + (ulong)idx * 54ul;

        // Decode 256 trits u in {0, 1, 2} into thread-private array
        uchar u[256];
        const ushort pow3[5] = {1u, 3u, 9u, 27u, 81u};
        for (uint l = 0u; l < 32u; ++l) {
            ushort b = blk[l];
            for (uint n = 0u; n < 5u; ++n) {
                ushort q = (b * pow3[n]) & 0xFFu;
                u[n * 32u + l] = uchar((q * 3u) >> 8);
            }
        }
        for (uint l = 0u; l < 16u; ++l) {
            ushort b = blk[32u + l];
            for (uint n = 0u; n < 5u; ++n) {
                ushort q = (b * pow3[n]) & 0xFFu;
                u[160u + n * 16u + l] = uchar((q * 3u) >> 8);
            }
        }
        for (uint l = 0u; l < 4u; ++l) {
            ushort b = blk[48u + l];
            for (uint n = 0u; n < 4u; ++n) {
                ushort q = (b * pow3[n]) & 0xFFu;
                u[240u + n * 4u + l] = uchar((q * 3u) >> 8);
            }
        }

        // Pack 16 words (4 groups of 4 uint32) into [M/32, NB, 4, 32, 4]
        ulong base_q = ((ulong)tile * (ulong)NB + (ulong)ib) * 512ul;
        for (uint g = 0u; g < 4u; ++g) {
            ulong g_off = base_q + (ulong)g * 128ul + (ulong)lane * 4ul;
            for (uint j = 0u; j < 4u; ++j) {
                uint widx = g * 4u + j;
                uint e0 = widx * 16u;
                uint pk = 0u;
                for (uint p = 0u; p < 8u; ++p) {
                    pk |= (uint(u[e0 + 2u * p])      << (2u * p));
                    pk |= (uint(u[e0 + 2u * p + 1u]) << (16u + 2u * p));
                }
                q_u4[g_off + (ulong)j] = pk;
            }
        }

        // Read fp16 scale d from bytes 52..53
        ushort d_bits = ushort(blk[52]) | (ushort(blk[53]) << 8);
        d_f16[((ulong)tile * (ulong)NB + (ulong)ib) * 32ul + (ulong)lane] = as_type<half>(d_bits);
    """,
)


_KERNEL_REPACK_TQ1_TO_TQ1_U4 = mx.fast.metal_kernel(
    name="loyal_repack_tq1_to_tq1_u4",
    input_names=["raw_u8"],
    output_names=["qs_u4", "qh_u1", "d_f16"],
    source="""
        // Exact 54 bytes/256 (1.6875 bpw, zero extra bytes) coalesced uint4 SoA repack:
        // qs_u4: [M/32, NB, 3, 32, 4] uint32 (bytes 0..47)
        // qh_u1: [M/32, NB, 32] uint32       (bytes 48..51)
        // d_f16: [M/32, NB, 32] half         (bytes 52..53)
        uint idx = thread_position_in_grid.x;
        uint total = (uint)M * (uint)NB;
        if (idx >= total) return;

        uint row = idx / (uint)NB;
        uint ib  = idx % (uint)NB;
        uint tile = row >> 5;
        uint lane = row & 31u;

        device const uchar* blk = raw_u8 + (ulong)idx * 54ul;
        ulong base_qs = ((ulong)tile * (ulong)NB + (ulong)ib) * 384ul;
        for (uint g = 0u; g < 3u; ++g) {
            ulong g_off = base_qs + (ulong)g * 128ul + (ulong)lane * 4ul;
            for (uint j = 0u; j < 4u; ++j) {
                uint bo = (g * 4u + j) * 4u;
                uint pk = uint(blk[bo]) | (uint(blk[bo + 1u]) << 8)
                        | (uint(blk[bo + 2u]) << 16) | (uint(blk[bo + 3u]) << 24);
                qs_u4[g_off + (ulong)j] = pk;
            }
        }
        uint qh = uint(blk[48]) | (uint(blk[49]) << 8) | (uint(blk[50]) << 16) | (uint(blk[51]) << 24);
        ulong off32 = ((ulong)tile * (ulong)NB + (ulong)ib) * 32ul + (ulong)lane;
        qh_u1[off32] = qh;
        ushort d_bits = ushort(blk[52]) | (ushort(blk[53]) << 8);
        d_f16[off32] = as_type<half>(d_bits);
    """,
)


def repack_tq1_raw_to_t2b_u4(raw_u8: mx.array, m: int, k: int) -> Tuple[mx.array, mx.array]:
    """Repack raw GGUF TQ1_0 `[M, K//256, 54]` uint8 -> lossless 2-bit uint4 SoA `(q_u4, d_f16)` on GPU."""
    assert m % 32 == 0 and k % 256 == 0, f"Expected m%32==0 and k%256==0, got ({m}, {k})"
    nb = k // 256
    m32 = m // 32
    total = m * nb
    tg = 256
    grid = ((total + tg - 1) // tg) * tg
    q_u4, d_f16 = _KERNEL_REPACK_TQ1_TO_T2B_U4(
        inputs=[raw_u8],
        template=[("M", m), ("NB", nb)],
        grid=(grid, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m32, nb, 4, 32, 4), (m32, nb, 32)],
        output_dtypes=[mx.uint32, mx.float16],
    )
    return q_u4, d_f16


def repack_tq1_raw_to_tq1_u4(raw_u8: mx.array, m: int, k: int) -> Tuple[mx.array, mx.array, mx.array]:
    """Repack raw GGUF TQ1_0 `[M, K//256, 54]` uint8 -> exact 1.6875-bpw uint4 SoA `(qs_u4, qh_u1, d_f16)` on GPU."""
    assert m % 32 == 0 and k % 256 == 0, f"Expected m%32==0 and k%256==0, got ({m}, {k})"
    nb = k // 256
    m32 = m // 32
    total = m * nb
    tg = 256
    grid = ((total + tg - 1) // tg) * tg
    qs_u4, qh_u1, d_f16 = _KERNEL_REPACK_TQ1_TO_TQ1_U4(
        inputs=[raw_u8],
        template=[("M", m), ("NB", nb)],
        grid=(grid, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m32, nb, 3, 32, 4), (m32, nb, 32), (m32, nb, 32)],
        output_dtypes=[mx.uint32, mx.uint32, mx.float16],
    )
    return qs_u4, qh_u1, d_f16


# ==============================================================================
# 2. Champion 2-bit Lossless Ternary Kernels (`t2b`, 6.27 GB, ~135.6 GB/s)
# ==============================================================================

_KERNEL_T2B_GEMV_4000_U4 = mx.fast.metal_kernel(
    name="loyal_t2b_gemv_4000_u4",
    input_names=["q_u4", "d_f16", "x_f16", "xsum25"],
    output_names=["out"],
    source="""
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint tile = threadgroup_position_in_grid.x * nsg + sg;
        if (tile >= (uint)M32) return;

        device const uint4* q_tile = (device const uint4*)q_u4 + (ulong)tile * (ulong)NB * 128ul + (ulong)lane;
        device const half*  d_tile = d_f16 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;

        float acc = 0.0f;

        #define DO_WORD(PACK, BASE) { \
            uint pk = (PACK); \
            s2a = fma(as_type<half2>(((pk << 8u) & 0x03000300u) | 0x40004000u), xb2[(BASE) + 0u], s2a); \
            s2b = fma(as_type<half2>(((pk << 6u) & 0x03000300u) | 0x40004000u), xb2[(BASE) + 1u], s2b); \
            s2a = fma(as_type<half2>(((pk << 4u) & 0x03000300u) | 0x40004000u), xb2[(BASE) + 2u], s2a); \
            s2b = fma(as_type<half2>(((pk << 2u) & 0x03000300u) | 0x40004000u), xb2[(BASE) + 3u], s2b); \
            s2a = fma(as_type<half2>(( pk        & 0x03000300u) | 0x40004000u), xb2[(BASE) + 4u], s2a); \
            s2b = fma(as_type<half2>(((pk >> 2u) & 0x03000300u) | 0x40004000u), xb2[(BASE) + 5u], s2b); \
            s2a = fma(as_type<half2>(((pk >> 4u) & 0x03000300u) | 0x40004000u), xb2[(BASE) + 6u], s2a); \
            s2b = fma(as_type<half2>(((pk >> 6u) & 0x03000300u) | 0x40004000u), xb2[(BASE) + 7u], s2b); \
        }

        for (int ib = 0; ib < NB; ++ib) {
            device const half2* xb2 = (device const half2*)(x_f16 + (ulong)ib * 256ul);
            device const uint4* qb = q_tile + (ulong)ib * 128ul;
            float s_blk = 0.0f;
            for (uint g = 0u; g < 4u; ++g) {
                uint4 v = qb[g * 32u];
                uint b = g * 32u;
                half2 s2a = half2(0.0h), s2b = half2(0.0h);
                DO_WORD(v.x, b + 0u)
                DO_WORD(v.y, b + 8u)
                DO_WORD(v.z, b + 16u)
                DO_WORD(v.w, b + 24u)
                half2 s2 = s2a + s2b;
                s_blk += float(s2.x) + float(s2.y);
            }
            acc = fma(2.0f * float(d_tile[(ulong)ib * 32ul]), s_blk - xsum25[ib], acc);
        }
        #undef DO_WORD
        out[tile * 32u + lane] = T_OUT(acc);
    """,
)

# Exact-FP16 variant (`0x64006400u - 1025.0h`) using the EXACT same `(q_u4, d_f16)` buffers!
_KERNEL_T2B_GEMV_EXACT_U4 = mx.fast.metal_kernel(
    name="loyal_t2b_gemv_exact_u4",
    input_names=["q_u4", "d_f16", "x_f16"],
    output_names=["out"],
    source="""
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint tile = threadgroup_position_in_grid.x * nsg + sg;
        if (tile >= (uint)M32) return;

        device const uint4* q_tile = (device const uint4*)q_u4 + (ulong)tile * (ulong)NB * 128ul + (ulong)lane;
        device const half*  d_tile = d_f16 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;
        const half2 bias = half2(1025.0h);
        float acc = 0.0f;

        #define DO_WORD_EX(PACK, BASE) { \
            uint pk = (PACK); \
            s2a = fma(as_type<half2>(( pk         & 0x00030003u) | 0x64006400u) - bias, xb2[(BASE) + 0u], s2a); \
            s2b = fma(as_type<half2>(((pk >>  2u) & 0x00030003u) | 0x64006400u) - bias, xb2[(BASE) + 1u], s2b); \
            s2a = fma(as_type<half2>(((pk >>  4u) & 0x00030003u) | 0x64006400u) - bias, xb2[(BASE) + 2u], s2a); \
            s2b = fma(as_type<half2>(((pk >>  6u) & 0x00030003u) | 0x64006400u) - bias, xb2[(BASE) + 3u], s2b); \
            s2a = fma(as_type<half2>(((pk >>  8u) & 0x00030003u) | 0x64006400u) - bias, xb2[(BASE) + 4u], s2a); \
            s2b = fma(as_type<half2>(((pk >> 10u) & 0x00030003u) | 0x64006400u) - bias, xb2[(BASE) + 5u], s2b); \
            s2a = fma(as_type<half2>(((pk >> 12u) & 0x00030003u) | 0x64006400u) - bias, xb2[(BASE) + 6u], s2a); \
            s2b = fma(as_type<half2>(((pk >> 14u) & 0x00030003u) | 0x64006400u) - bias, xb2[(BASE) + 7u], s2b); \
        }

        for (int ib = 0; ib < NB; ++ib) {
            device const half2* xb2 = (device const half2*)(x_f16 + (ulong)ib * 256ul);
            device const uint4* qb = q_tile + (ulong)ib * 128ul;
            float s_blk = 0.0f;
            for (uint g = 0u; g < 4u; ++g) {
                uint4 v = qb[g * 32u];
                uint b = g * 32u;
                half2 s2a = half2(0.0h), s2b = half2(0.0h);
                DO_WORD_EX(v.x, b + 0u)
                DO_WORD_EX(v.y, b + 8u)
                DO_WORD_EX(v.z, b + 16u)
                DO_WORD_EX(v.w, b + 24u)
                half2 s2 = s2a + s2b;
                s_blk += float(s2.x) + float(s2.y);
            }
            acc = fma(float(d_tile[(ulong)ib * 32ul]), s_blk, acc);
        }
        #undef DO_WORD_EX
        out[tile * 32u + lane] = T_OUT(acc);
    """,
)

_KERNEL_T2B_B2_U4X = mx.fast.metal_kernel(
    name="loyal_t2b_b2_u4x",
    input_names=["q_u4", "d_f16", "x_t2", "xsum25"],
    output_names=["out"],
    source="""
        // B=2 zero-spill 128-bit uint4 x_t2 kernel (64 L1 loads/ib, dual accumulators -> 0-ULP match with B=1!)
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint tile = threadgroup_position_in_grid.x * nsg + sg;
        if (tile >= (uint)M32) return;

        device const uint4* q_tile = (device const uint4*)q_u4 + (ulong)tile * (ulong)NB * 128ul + (ulong)lane;
        device const half*  d_tile = d_f16 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;
        float acc0 = 0.0f, acc1 = 0.0f;

        #define PAIR2_U4(T0, T1, X4_IDX) { \
            uint4 xv = x_u4[(X4_IDX)]; \
            half2 ta = (T0); \
            s0a = fma(ta, as_type<half2>(xv.x), s0a); \
            s1a = fma(ta, as_type<half2>(xv.y), s1a); \
            half2 tb = (T1); \
            s0b = fma(tb, as_type<half2>(xv.z), s0b); \
            s1b = fma(tb, as_type<half2>(xv.w), s1b); \
        }
        #define WORD2_U4(PACK, BASE4) { \
            uint pk = (PACK); \
            PAIR2_U4(as_type<half2>(((pk << 8u) & 0x03000300u) | 0x40004000u), \
                     as_type<half2>(((pk << 6u) & 0x03000300u) | 0x40004000u), (BASE4) + 0u) \
            PAIR2_U4(as_type<half2>(((pk << 4u) & 0x03000300u) | 0x40004000u), \
                     as_type<half2>(((pk << 2u) & 0x03000300u) | 0x40004000u), (BASE4) + 1u) \
            PAIR2_U4(as_type<half2>(( pk        & 0x03000300u) | 0x40004000u), \
                     as_type<half2>(((pk >> 2u) & 0x03000300u) | 0x40004000u), (BASE4) + 2u) \
            PAIR2_U4(as_type<half2>(((pk >> 4u) & 0x03000300u) | 0x40004000u), \
                     as_type<half2>(((pk >> 6u) & 0x03000300u) | 0x40004000u), (BASE4) + 3u) \
        }

        for (int ib = 0; ib < NB; ++ib) {
            device const uint4* x_u4 = (device const uint4*)x_t2 + (ulong)ib * 64ul;
            device const uint4* qb   = q_tile + (ulong)ib * 128ul;
            float sb0 = 0.0f, sb1 = 0.0f;
            for (uint g = 0u; g < 4u; ++g) {
                uint4 v = qb[g * 32u];
                uint b4 = g * 16u;
                half2 s0a = half2(0.0h), s0b = half2(0.0h);
                half2 s1a = half2(0.0h), s1b = half2(0.0h);
                WORD2_U4(v.x, b4 +  0u) WORD2_U4(v.y, b4 +  4u)
                WORD2_U4(v.z, b4 +  8u) WORD2_U4(v.w, b4 + 12u)
                half2 r0 = s0a + s0b, r1 = s1a + s1b;
                sb0 += float(r0.x) + float(r0.y);
                sb1 += float(r1.x) + float(r1.y);
            }
            float d2 = 2.0f * float(d_tile[(ulong)ib * 32ul]);
            acc0 = fma(d2, sb0 - xsum25[ib], acc0);
            acc1 = fma(d2, sb1 - xsum25[NB + ib], acc1);
        }
        #undef PAIR2_U4
        #undef WORD2_U4
        ulong row = (ulong)(tile * 32u + lane);
        ulong M = (ulong)(M32 * 32);
        out[row] = T_OUT(acc0);
        out[M + row] = T_OUT(acc1);
    """,
)

_KERNEL_T2B_B3_U4_NOSB = mx.fast.metal_kernel(
    name="loyal_t2b_b3_u4_nosb",
    input_names=["q_u4", "d_f16", "x_t4", "xsum25"],
    output_names=["out"],
    source="""
        // B=3 zero-spill 128-bit uint4 padded-4 x_t4 kernel (1 load/pair, zero inner-block FP32 spill!)
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint tile = threadgroup_position_in_grid.x * nsg + sg;
        if (tile >= (uint)M32) return;

        device const uint4* q_tile = (device const uint4*)q_u4 + (ulong)tile * (ulong)NB * 128ul + (ulong)lane;
        device const half*  d_tile = d_f16 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;

        #define STEP3U(T_EXPR, IDX) { \
            half2 t_ = (T_EXPR); \
            uint4 xv = x_u4[(IDX)]; \
            s0 = fma(t_, as_type<half2>(xv.x), s0); \
            s1 = fma(t_, as_type<half2>(xv.y), s1); \
            s2 = fma(t_, as_type<half2>(xv.z), s2); \
        }
        #define WORD3U(PACK, BASE) { \
            uint pk = (PACK); \
            STEP3U(as_type<half2>(((pk << 8u) & 0x03000300u) | 0x40004000u), (BASE) + 0u) \
            STEP3U(as_type<half2>(((pk << 6u) & 0x03000300u) | 0x40004000u), (BASE) + 1u) \
            STEP3U(as_type<half2>(((pk << 4u) & 0x03000300u) | 0x40004000u), (BASE) + 2u) \
            STEP3U(as_type<half2>(((pk << 2u) & 0x03000300u) | 0x40004000u), (BASE) + 3u) \
            STEP3U(as_type<half2>(( pk        & 0x03000300u) | 0x40004000u), (BASE) + 4u) \
            STEP3U(as_type<half2>(((pk >> 2u) & 0x03000300u) | 0x40004000u), (BASE) + 5u) \
            STEP3U(as_type<half2>(((pk >> 4u) & 0x03000300u) | 0x40004000u), (BASE) + 6u) \
            STEP3U(as_type<half2>(((pk >> 6u) & 0x03000300u) | 0x40004000u), (BASE) + 7u) \
        }

        for (int ib = 0; ib < NB; ++ib) {
            device const uint4* x_u4 = (device const uint4*)x_t4 + (ulong)ib * 128ul;
            device const uint4* qb   = q_tile + (ulong)ib * 128ul;
            half2 s0 = half2(0.0h), s1 = half2(0.0h), s2 = half2(0.0h);
            for (uint g = 0u; g < 4u; ++g) {
                uint4 v = qb[g * 32u];
                uint b = g * 32u;
                WORD3U(v.x, b +  0u) WORD3U(v.y, b +  8u)
                WORD3U(v.z, b + 16u) WORD3U(v.w, b + 24u)
            }
            float d2 = 2.0f * float(d_tile[(ulong)ib * 32ul]);
            acc0 = fma(d2, (float(s0.x) + float(s0.y)) - xsum25[ib], acc0);
            acc1 = fma(d2, (float(s1.x) + float(s1.y)) - xsum25[NB + ib], acc1);
            acc2 = fma(d2, (float(s2.x) + float(s2.y)) - xsum25[2 * NB + ib], acc2);
        }
        #undef STEP3U
        #undef WORD3U
        ulong row = (ulong)(tile * 32u + lane);
        ulong M = (ulong)(M32 * 32);
        out[row] = T_OUT(acc0);
        out[M + row] = T_OUT(acc1);
        out[2ul * M + row] = T_OUT(acc2);
    """,
)

_KERNEL_T2B_B4_U4X = mx.fast.metal_kernel(
    name="loyal_t2b_b4_u4x",
    input_names=["q_u4", "d_f16", "x_t4", "xsum25"],
    output_names=["out"],
    source="""
        // B=4 zero-spill 128-bit uint4 x_t4 kernel (1 single 128-bit load for all 4 cols!)
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint tile = threadgroup_position_in_grid.x * nsg + sg;
        if (tile >= (uint)M32) return;

        device const uint4* q_tile = (device const uint4*)q_u4 + (ulong)tile * (ulong)NB * 128ul + (ulong)lane;
        device const half*  d_tile = d_f16 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        #define STEP4U(T_EXPR, IDX) { \
            half2 t_ = (T_EXPR); \
            uint4 xv = x_u4[(IDX)]; \
            s0 = fma(t_, as_type<half2>(xv.x), s0); \
            s1 = fma(t_, as_type<half2>(xv.y), s1); \
            s2 = fma(t_, as_type<half2>(xv.z), s2); \
            s3 = fma(t_, as_type<half2>(xv.w), s3); \
        }
        #define WORD4U(PACK, BASE) { \
            uint pk = (PACK); \
            STEP4U(as_type<half2>(((pk << 8u) & 0x03000300u) | 0x40004000u), (BASE) + 0u) \
            STEP4U(as_type<half2>(((pk << 6u) & 0x03000300u) | 0x40004000u), (BASE) + 1u) \
            STEP4U(as_type<half2>(((pk << 4u) & 0x03000300u) | 0x40004000u), (BASE) + 2u) \
            STEP4U(as_type<half2>(((pk << 2u) & 0x03000300u) | 0x40004000u), (BASE) + 3u) \
            STEP4U(as_type<half2>(( pk        & 0x03000300u) | 0x40004000u), (BASE) + 4u) \
            STEP4U(as_type<half2>(((pk >> 2u) & 0x03000300u) | 0x40004000u), (BASE) + 5u) \
            STEP4U(as_type<half2>(((pk >> 4u) & 0x03000300u) | 0x40004000u), (BASE) + 6u) \
            STEP4U(as_type<half2>(((pk >> 6u) & 0x03000300u) | 0x40004000u), (BASE) + 7u) \
        }

        for (int ib = 0; ib < NB; ++ib) {
            device const uint4* x_u4 = (device const uint4*)x_t4 + (ulong)ib * 128ul;
            device const uint4* qb   = q_tile + (ulong)ib * 128ul;
            float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;
            for (uint g = 0u; g < 4u; ++g) {
                uint4 v = qb[g * 32u];
                uint b = g * 32u;
                half2 s0 = half2(0.0h), s1 = half2(0.0h), s2 = half2(0.0h), s3 = half2(0.0h);
                WORD4U(v.x, b +  0u) WORD4U(v.y, b +  8u)
                WORD4U(v.z, b + 16u) WORD4U(v.w, b + 24u)
                sb0 += float(s0.x) + float(s0.y);
                sb1 += float(s1.x) + float(s1.y);
                sb2 += float(s2.x) + float(s2.y);
                sb3 += float(s3.x) + float(s3.y);
            }
            float d2 = 2.0f * float(d_tile[(ulong)ib * 32ul]);
            acc0 = fma(d2, sb0 - xsum25[ib], acc0);
            acc1 = fma(d2, sb1 - xsum25[NB + ib], acc1);
            acc2 = fma(d2, sb2 - xsum25[2 * NB + ib], acc2);
            acc3 = fma(d2, sb3 - xsum25[3 * NB + ib], acc3);
        }
        #undef STEP4U
        #undef WORD4U
        ulong row = (ulong)(tile * 32u + lane);
        ulong M = (ulong)(M32 * 32);
        out[row] = T_OUT(acc0);
        out[M + row] = T_OUT(acc1);
        out[2ul * M + row] = T_OUT(acc2);
        out[3ul * M + row] = T_OUT(acc3);
    """,
)

_KERNEL_T2B_B5_NOSB = mx.fast.metal_kernel(
    name="loyal_t2b_b5_nosb",
    input_names=["q_u4", "d_f16", "x_t5", "xsum25"],
    output_names=["out"],
    source="""
        // B=5 zero-spill transposed x_t5 kernel (5 floats + 5 half2 live -> avoids B=5 register spill!)
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint tile = threadgroup_position_in_grid.x * nsg + sg;
        if (tile >= (uint)M32) return;

        device const uint4* q_tile = (device const uint4*)q_u4 + (ulong)tile * (ulong)NB * 128ul + (ulong)lane;
        device const half*  d_tile = d_f16 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f, acc4 = 0.0f;

        #define STEP5(T_EXPR, IDX) { \
            half2 t_ = (T_EXPR); \
            device const half2* xp = x_base + (ulong)(IDX) * 5ul; \
            s0 = fma(t_, xp[0], s0); s1 = fma(t_, xp[1], s1); \
            s2 = fma(t_, xp[2], s2); s3 = fma(t_, xp[3], s3); \
            s4 = fma(t_, xp[4], s4); \
        }
        #define WORD5(PACK, BASE) { \
            uint pk = (PACK); \
            STEP5(as_type<half2>(((pk << 8u) & 0x03000300u) | 0x40004000u), (BASE) + 0u) \
            STEP5(as_type<half2>(((pk << 6u) & 0x03000300u) | 0x40004000u), (BASE) + 1u) \
            STEP5(as_type<half2>(((pk << 4u) & 0x03000300u) | 0x40004000u), (BASE) + 2u) \
            STEP5(as_type<half2>(((pk << 2u) & 0x03000300u) | 0x40004000u), (BASE) + 3u) \
            STEP5(as_type<half2>(( pk        & 0x03000300u) | 0x40004000u), (BASE) + 4u) \
            STEP5(as_type<half2>(((pk >> 2u) & 0x03000300u) | 0x40004000u), (BASE) + 5u) \
            STEP5(as_type<half2>(((pk >> 4u) & 0x03000300u) | 0x40004000u), (BASE) + 6u) \
            STEP5(as_type<half2>(((pk >> 6u) & 0x03000300u) | 0x40004000u), (BASE) + 7u) \
        }

        for (int ib = 0; ib < NB; ++ib) {
            device const half2* x_base = (device const half2*)x_t5 + (ulong)ib * 640ul;
            device const uint4* qb     = q_tile + (ulong)ib * 128ul;
            half2 s0 = half2(0.0h), s1 = half2(0.0h), s2 = half2(0.0h), s3 = half2(0.0h), s4 = half2(0.0h);
            for (uint g = 0u; g < 4u; ++g) {
                uint4 v = qb[g * 32u];
                uint b = g * 32u;
                WORD5(v.x, b +  0u) WORD5(v.y, b +  8u)
                WORD5(v.z, b + 16u) WORD5(v.w, b + 24u)
            }
            float d2 = 2.0f * float(d_tile[(ulong)ib * 32ul]);
            acc0 = fma(d2, (float(s0.x) + float(s0.y)) - xsum25[ib], acc0);
            acc1 = fma(d2, (float(s1.x) + float(s1.y)) - xsum25[NB + ib], acc1);
            acc2 = fma(d2, (float(s2.x) + float(s2.y)) - xsum25[2 * NB + ib], acc2);
            acc3 = fma(d2, (float(s3.x) + float(s3.y)) - xsum25[3 * NB + ib], acc3);
            acc4 = fma(d2, (float(s4.x) + float(s4.y)) - xsum25[4 * NB + ib], acc4);
        }
        #undef STEP5
        #undef WORD5
        ulong row = (ulong)(tile * 32u + lane);
        ulong M = (ulong)(M32 * 32);
        out[row] = T_OUT(acc0);
        out[M + row] = T_OUT(acc1);
        out[2ul * M + row] = T_OUT(acc2);
        out[3ul * M + row] = T_OUT(acc3);
        out[4ul * M + row] = T_OUT(acc4);
    """,
)

_KERNEL_T2B_SMALL_B_4000_U4 = mx.fast.metal_kernel(
    name="loyal_t2b_smallb_4000_u4",
    input_names=["q_u4", "d_f16", "x_f16", "xsum25"],
    output_names=["out"],
    source="""
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint tile = threadgroup_position_in_grid.x * nsg + sg;
        if (tile >= (uint)M32) return;

        device const uint4* q_tile = (device const uint4*)q_u4 + (ulong)tile * (ulong)NB * 128ul + (ulong)lane;
        device const half*  d_tile = d_f16 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;
        ulong K2 = (ulong)NB * 128ul;

        float acc[B_COLS];
        for (int c = 0; c < B_COLS; ++c) acc[c] = 0.0f;

        #define DO_WORD_B(PACK, BASE) { \
            uint pk = (PACK); \
            half2 t0 = as_type<half2>(((pk << 8u) & 0x03000300u) | 0x40004000u); \
            half2 t1 = as_type<half2>(((pk << 6u) & 0x03000300u) | 0x40004000u); \
            half2 t2 = as_type<half2>(((pk << 4u) & 0x03000300u) | 0x40004000u); \
            half2 t3 = as_type<half2>(((pk << 2u) & 0x03000300u) | 0x40004000u); \
            half2 t4 = as_type<half2>(( pk        & 0x03000300u) | 0x40004000u); \
            half2 t5 = as_type<half2>(((pk >> 2u) & 0x03000300u) | 0x40004000u); \
            half2 t6 = as_type<half2>(((pk >> 4u) & 0x03000300u) | 0x40004000u); \
            half2 t7 = as_type<half2>(((pk >> 6u) & 0x03000300u) | 0x40004000u); \
            for (int c = 0; c < B_COLS; ++c) { \
                device const half2* xb2 = (device const half2*)x_f16 + (ulong)c * K2 + (ulong)ib * 128ul + (BASE); \
                s2[c] = fma(t0, xb2[0], s2[c]); \
                s2[c] = fma(t1, xb2[1], s2[c]); \
                s2[c] = fma(t2, xb2[2], s2[c]); \
                s2[c] = fma(t3, xb2[3], s2[c]); \
                s2[c] = fma(t4, xb2[4], s2[c]); \
                s2[c] = fma(t5, xb2[5], s2[c]); \
                s2[c] = fma(t6, xb2[6], s2[c]); \
                s2[c] = fma(t7, xb2[7], s2[c]); \
            } \
        }

        for (int ib = 0; ib < NB; ++ib) {
            device const uint4* qb = q_tile + (ulong)ib * 128ul;
            float s_blk[B_COLS];
            for (int c = 0; c < B_COLS; ++c) s_blk[c] = 0.0f;
            for (uint g = 0u; g < 4u; ++g) {
                uint4 v = qb[g * 32u];
                uint b = g * 32u;
                half2 s2[B_COLS];
                for (int c = 0; c < B_COLS; ++c) s2[c] = half2(0.0h);
                DO_WORD_B(v.x, b + 0u)
                DO_WORD_B(v.y, b + 8u)
                DO_WORD_B(v.z, b + 16u)
                DO_WORD_B(v.w, b + 24u)
                for (int c = 0; c < B_COLS; ++c) {
                    s_blk[c] += float(s2[c].x) + float(s2[c].y);
                }
            }
            float d2 = 2.0f * float(d_tile[(ulong)ib * 32ul]);
            for (int c = 0; c < B_COLS; ++c) {
                acc[c] = fma(d2, s_blk[c] - xsum25[(ulong)c * (ulong)NB + (ulong)ib], acc[c]);
            }
        }
        #undef DO_WORD_B
        ulong row = (ulong)(tile * 32u + lane);
        ulong M = (ulong)(M32 * 32);
        for (int c = 0; c < B_COLS; ++c) {
            out[(ulong)c * M + row] = T_OUT(acc[c]);
        }
    """,
)

_MMA_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"""

# Fused tiled `t2b` simdgroup_matrix (MMA) GEMMs for short/medium prefill & B=6..8 verify (`6 <= L <= 72`):
# Unpacks 2-bit ternary weights directly into padded Threadgroup SRAM (0 bytes of FP16
# weights written to DRAM -> 1.42x faster at L=8 via MMA_64x8, 4.08x at L=16, 2.28x at L=32,
# 1.11x at L=64, and 0.00e+00 bit-exact vs FP32 reference!).
_KERNEL_T2B_MMA_64x8_NT = mx.fast.metal_kernel(
    name="loyal_t2b_mma_64x8_nt",
    input_names=["q_u4", "d_f16", "x_f16"],
    output_names=["out"],
    header=_MMA_HEADER,
    source="""
        uint tid   = thread_position_in_threadgroup.x; // 0..63 (2 SGs)
        uint lane  = tid & 31u;
        uint sg    = tid >> 5;                         // 0..1 (owns 32 rows x 8 tokens)
        uint n_blk = threadgroup_position_in_grid.x;
        uint m_blk = threadgroup_position_in_grid.y;   // 64 rows = 2 M32 tiles
        uint tile0 = m_blk * 2u;
        if (tile0 >= (uint)M32) return;
        uint n0 = n_blk * 8u;
        uint L_u = (uint)x_f16_shape[0];
        if (n0 >= L_u) return;

        threadgroup half sX[8 * 36];    // 576 B
        threadgroup half sWT[32 * 68];  // 4352 B (K=32 x M=64, stride=68 -> 0 bank conflicts)

        const half2 bias = half2(1025.0h);
        simdgroup_float8x8 C[4];
        for (int j = 0; j < 4; ++j)
            C[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint w_tile  = tile0 + sg;
        bool w_valid = w_tile < (uint)M32;
        uint w_col   = sg * 32u + lane;
        device const uint4* q_tile_base = (device const uint4*)q_u4 + (ulong)w_tile * (ulong)NB * 128ul + (ulong)lane;
        device const half*  d_tile_base = d_f16 + (ulong)w_tile * (ulong)NB * 32ul + (ulong)lane;

        bool do_x   = tid < 32u;
        uint x_tok  = tid >> 2;
        uint x_qtr  = tid & 3u;
        bool x_v    = do_x && ((n0 + x_tok) < L_u);
        ulong K_u   = (ulong)NB * 256ul;
        ulong x_off = (ulong)(n0 + x_tok) * K_u + (ulong)x_qtr * 8ul;
        threadgroup uint4* sx_dst = (threadgroup uint4*)(sX + x_tok * 36u + x_qtr * 8u);

        #define STORE_P8(PK_SH, K_ROW) { \
            half2 h_ = (as_type<half2>(((PK_SH) & 0x00030003u) | 0x64006400u) - bias) * d2; \
            sWT[((K_ROW) + 0u) * 68u + w_col] = h_.x; \
            sWT[((K_ROW) + 1u) * 68u + w_col] = h_.y; \
        }
        #define UNPACK_W32_8(P0, P1) { \
            uint p0_ = (P0), p1_ = (P1); \
            STORE_P8(p0_,        0u) STORE_P8(p0_ >>  2u,  2u) STORE_P8(p0_ >>  4u,  4u) STORE_P8(p0_ >>  6u,  6u) \
            STORE_P8(p0_ >>  8u, 8u) STORE_P8(p0_ >> 10u, 10u) STORE_P8(p0_ >> 12u, 12u) STORE_P8(p0_ >> 14u, 14u) \
            STORE_P8(p1_,       16u) STORE_P8(p1_ >>  2u, 18u) STORE_P8(p1_ >>  4u, 20u) STORE_P8(p1_ >>  6u, 22u) \
            STORE_P8(p1_ >>  8u,24u) STORE_P8(p1_ >> 10u, 26u) STORE_P8(p1_ >> 12u, 28u) STORE_P8(p1_ >> 14u, 30u) \
        }
        #define MMA_8() { \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A0, B[4]; \
                simdgroup_load(A0, sX + ks, 36ul); \
                for (uint j = 0u; j < 4u; ++j) \
                    simdgroup_load(B[j], sWT + ks * 68u + (sg * 32u + j * 8u), 68ul); \
                for (uint j = 0u; j < 4u; ++j) \
                    simdgroup_multiply_accumulate(C[j], A0, B[j], C[j]); \
            } \
        }

        for (int ib = 0; ib < NB; ++ib) {
            half2 d2 = w_valid ? half2(d_tile_base[(ulong)ib * 32ul]) : half2(0.0h);
            device const uint4* q_ib = q_tile_base + (ulong)ib * 128ul;
            ulong k_ib = (ulong)ib * 256ul;
            for (uint g = 0u; g < 4u; ++g) {
                uint4 qv = w_valid ? q_ib[g * 32u] : uint4(0u);
                ulong k_g = k_ib + (ulong)(g * 64u);
                if (do_x) *sx_dst = x_v ? *((device const uint4*)(x_f16 + x_off + k_g)) : uint4(0u);
                UNPACK_W32_8(qv.x, qv.y)
                threadgroup_barrier(mem_flags::mem_threadgroup);
                MMA_8()
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (do_x) *sx_dst = x_v ? *((device const uint4*)(x_f16 + x_off + k_g + 32ul)) : uint4(0u);
                UNPACK_W32_8(qv.z, qv.w)
                threadgroup_barrier(mem_flags::mem_threadgroup);
                MMA_8()
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        #undef STORE_P8
        #undef UNPACK_W32_8
        #undef MMA_8

        threadgroup float* myC = (threadgroup float*)sWT + sg * 128u;
        ulong M_u = (ulong)(M32 * 32);
        uint m_base0 = tile0 * 32u + sg * 32u;
        for (uint bj = 0u; bj < 2u; ++bj) {
            simdgroup_store(C[bj*2u+0u], myC + 0u, 16ul);
            simdgroup_store(C[bj*2u+1u], myC + 8u, 16ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint mb_ = m_base0 + bj * 16u;
            for (uint r = 0u; r < 8u; r += 2u) {
                uint lr = r + (lane >> 4);
                uint lc = lane & 15u;
                if ((n0 + lr) < L_u && (mb_ + lc) < (uint)M_u) {
                    out[(ulong)(n0 + lr) * M_u + (ulong)(mb_ + lc)] = T_OUT(myC[lr * 16u + lc]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    """,
)

_KERNEL_T2B_MMA_64x16_NT = mx.fast.metal_kernel(
    name="loyal_t2b_mma_64x16_nt",
    input_names=["q_u4", "d_f16", "x_f16"],
    output_names=["out"],
    header=_MMA_HEADER,
    source="""
        uint tid   = thread_position_in_threadgroup.x; // 0..63 (2 SGs)
        uint lane  = tid & 31u;
        uint sg    = tid >> 5;                         // 0..1 (owns 32 rows x 16 tokens)
        uint n_blk = threadgroup_position_in_grid.x;   // INNER: keeps q_u4 hot in L2!
        uint m_blk = threadgroup_position_in_grid.y;   // 64 rows = 2 M32 tiles
        uint tile0 = m_blk * 2u;
        if (tile0 >= (uint)M32) return;
        uint n0 = n_blk * 16u;
        uint L_u = (uint)x_f16_shape[0];
        if (n0 >= L_u) return;

        threadgroup half sX[16 * 36];   // 1152 B
        threadgroup half sWT[32 * 68];  // 4352 B (K=32 x M=64, stride=68 -> 0 bank conflicts)

        const half2 bias = half2(1025.0h);
        simdgroup_float8x8 C[2][4];
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 4; ++j)
                C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint w_tile  = tile0 + sg;
        bool w_valid = w_tile < (uint)M32;
        uint w_col   = sg * 32u + lane;
        device const uint4* q_tile_base = (device const uint4*)q_u4 + (ulong)w_tile * (ulong)NB * 128ul + (ulong)lane;
        device const half*  d_tile_base = d_f16 + (ulong)w_tile * (ulong)NB * 32ul + (ulong)lane;

        uint x_tok  = tid >> 2;
        uint x_qtr  = tid & 3u;
        bool x_v    = (n0 + x_tok) < L_u;
        ulong K_u   = (ulong)NB * 256ul;
        ulong x_off = (ulong)(n0 + x_tok) * K_u + (ulong)x_qtr * 8ul;
        threadgroup uint4* sx_dst = (threadgroup uint4*)(sX + x_tok * 36u + x_qtr * 8u);

        #define STORE_P16(PK_SH, K_ROW) { \
            half2 h_ = (as_type<half2>(((PK_SH) & 0x00030003u) | 0x64006400u) - bias) * d2; \
            sWT[((K_ROW) + 0u) * 68u + w_col] = h_.x; \
            sWT[((K_ROW) + 1u) * 68u + w_col] = h_.y; \
        }
        #define UNPACK_W32_16(P0, P1) { \
            uint p0_ = (P0), p1_ = (P1); \
            STORE_P16(p0_,        0u) STORE_P16(p0_ >>  2u,  2u) STORE_P16(p0_ >>  4u,  4u) STORE_P16(p0_ >>  6u,  6u) \
            STORE_P16(p0_ >>  8u, 8u) STORE_P16(p0_ >> 10u, 10u) STORE_P16(p0_ >> 12u, 12u) STORE_P16(p0_ >> 14u, 14u) \
            STORE_P16(p1_,       16u) STORE_P16(p1_ >>  2u, 18u) STORE_P16(p1_ >>  4u, 20u) STORE_P16(p1_ >>  6u, 22u) \
            STORE_P16(p1_ >>  8u,24u) STORE_P16(p1_ >> 10u, 26u) STORE_P16(p1_ >> 12u, 28u) STORE_P16(p1_ >> 14u, 30u) \
        }
        #define MMA_16() { \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A0, A1, B[4]; \
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul); \
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul); \
                for (uint j = 0u; j < 4u; ++j) \
                    simdgroup_load(B[j], sWT + ks * 68u + (sg * 32u + j * 8u), 68ul); \
                for (uint j = 0u; j < 4u; ++j) { \
                    simdgroup_multiply_accumulate(C[0][j], A0, B[j], C[0][j]); \
                    simdgroup_multiply_accumulate(C[1][j], A1, B[j], C[1][j]); \
                } \
            } \
        }

        for (int ib = 0; ib < NB; ++ib) {
            half2 d2 = w_valid ? half2(d_tile_base[(ulong)ib * 32ul]) : half2(0.0h);
            device const uint4* q_ib = q_tile_base + (ulong)ib * 128ul;
            ulong k_ib = (ulong)ib * 256ul;
            for (uint g = 0u; g < 4u; ++g) {
                uint4 qv = w_valid ? q_ib[g * 32u] : uint4(0u);
                ulong k_g = k_ib + (ulong)(g * 64u);
                *sx_dst = x_v ? *((device const uint4*)(x_f16 + x_off + k_g)) : uint4(0u);
                UNPACK_W32_16(qv.x, qv.y)
                threadgroup_barrier(mem_flags::mem_threadgroup);
                MMA_16()
                threadgroup_barrier(mem_flags::mem_threadgroup);

                *sx_dst = x_v ? *((device const uint4*)(x_f16 + x_off + k_g + 32ul)) : uint4(0u);
                UNPACK_W32_16(qv.z, qv.w)
                threadgroup_barrier(mem_flags::mem_threadgroup);
                MMA_16()
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        #undef STORE_P16
        #undef UNPACK_W32_16
        #undef MMA_16

        threadgroup float* myC = (threadgroup float*)sWT + sg * 256u;
        ulong M_u = (ulong)(M32 * 32);
        uint m_base0 = tile0 * 32u + sg * 32u;
        for (uint bj = 0u; bj < 2u; ++bj) {
            simdgroup_store(C[0][bj*2u+0u], myC + 0u * 16u + 0u, 16ul);
            simdgroup_store(C[0][bj*2u+1u], myC + 0u * 16u + 8u, 16ul);
            simdgroup_store(C[1][bj*2u+0u], myC + 8u * 16u + 0u, 16ul);
            simdgroup_store(C[1][bj*2u+1u], myC + 8u * 16u + 8u, 16ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint mb_ = m_base0 + bj * 16u;
            for (uint r = 0u; r < 16u; r += 2u) {
                uint lr = r + (lane >> 4);
                uint lc = lane & 15u;
                if ((n0 + lr) < L_u && (mb_ + lc) < (uint)M_u) {
                    out[(ulong)(n0 + lr) * M_u + (ulong)(mb_ + lc)] = T_OUT(myC[lr * 16u + lc]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    """,
)

_KERNEL_T2B_MMA_64x32_NT = mx.fast.metal_kernel(
    name="loyal_t2b_mma_64x32_nt",
    input_names=["q_u4", "d_f16", "x_f16"],
    output_names=["out"],
    header=_MMA_HEADER,
    source="""
        uint tid   = thread_position_in_threadgroup.x; // 0..63 (2 SGs)
        uint lane  = tid & 31u;
        uint sg    = tid >> 5;                         // 0..1 (owns 32 rows x 32 tokens = 16 accs!)
        uint n_blk = threadgroup_position_in_grid.x;   // INNER: keeps q_u4 hot in L2!
        uint m_blk = threadgroup_position_in_grid.y;   // 64 rows = 2 M32 tiles
        uint tile0 = m_blk * 2u;
        if (tile0 >= (uint)M32) return;
        uint n0 = n_blk * 32u;
        uint L_u = (uint)x_f16_shape[0];
        if (n0 >= L_u) return;

        threadgroup half sX[32 * 36];   // 2304 B
        threadgroup half sWT[32 * 68];  // 4352 B (Total = 6.6 KB)

        const half2 bias = half2(1025.0h);
        simdgroup_float8x8 C[4][4];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint w_tile  = tile0 + sg;
        bool w_valid = w_tile < (uint)M32;
        uint w_col   = sg * 32u + lane;
        device const uint4* q_tile_base = (device const uint4*)q_u4 + (ulong)w_tile * (ulong)NB * 128ul + (ulong)lane;
        device const half*  d_tile_base = d_f16 + (ulong)w_tile * (ulong)NB * 32ul + (ulong)lane;

        uint x_tok0 = tid >> 2;
        uint x_tok1 = x_tok0 + 16u;
        uint x_qtr  = tid & 3u;
        bool x_v0   = (n0 + x_tok0) < L_u;
        bool x_v1   = (n0 + x_tok1) < L_u;
        ulong K_u   = (ulong)NB * 256ul;
        ulong x_off0 = (ulong)(n0 + x_tok0) * K_u + (ulong)x_qtr * 8ul;
        ulong x_off1 = (ulong)(n0 + x_tok1) * K_u + (ulong)x_qtr * 8ul;
        threadgroup uint4* sx_dst0 = (threadgroup uint4*)(sX + x_tok0 * 36u + x_qtr * 8u);
        threadgroup uint4* sx_dst1 = (threadgroup uint4*)(sX + x_tok1 * 36u + x_qtr * 8u);

        #define STORE_P32(PK_SH, K_ROW) { \
            half2 h_ = (as_type<half2>(((PK_SH) & 0x00030003u) | 0x64006400u) - bias) * d2; \
            sWT[((K_ROW) + 0u) * 68u + w_col] = h_.x; \
            sWT[((K_ROW) + 1u) * 68u + w_col] = h_.y; \
        }
        #define UNPACK_W32(P0, P1) { \
            uint p0_ = (P0), p1_ = (P1); \
            STORE_P32(p0_,        0u) STORE_P32(p0_ >>  2u,  2u) STORE_P32(p0_ >>  4u,  4u) STORE_P32(p0_ >>  6u,  6u) \
            STORE_P32(p0_ >>  8u, 8u) STORE_P32(p0_ >> 10u, 10u) STORE_P32(p0_ >> 12u, 12u) STORE_P32(p0_ >> 14u, 14u) \
            STORE_P32(p1_,       16u) STORE_P32(p1_ >>  2u, 18u) STORE_P32(p1_ >>  4u, 20u) STORE_P32(p1_ >>  6u, 22u) \
            STORE_P32(p1_ >>  8u,24u) STORE_P32(p1_ >> 10u, 26u) STORE_P32(p1_ >> 12u, 28u) STORE_P32(p1_ >> 14u, 30u) \
        }
        #define MMA_32() { \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A[4], B[4]; \
                for (uint i = 0u; i < 4u; ++i) \
                    simdgroup_load(A[i], sX + (i * 8u) * 36u + ks, 36ul); \
                for (uint j = 0u; j < 4u; ++j) \
                    simdgroup_load(B[j], sWT + ks * 68u + (sg * 32u + j * 8u), 68ul); \
                for (uint i = 0u; i < 4u; ++i) \
                    for (uint j = 0u; j < 4u; ++j) \
                        simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]); \
            } \
        }

        for (int ib = 0; ib < NB; ++ib) {
            half2 d2 = w_valid ? half2(d_tile_base[(ulong)ib * 32ul]) : half2(0.0h);
            device const uint4* q_ib = q_tile_base + (ulong)ib * 128ul;
            ulong k_ib = (ulong)ib * 256ul;
            for (uint g = 0u; g < 4u; ++g) {
                uint4 qv = w_valid ? q_ib[g * 32u] : uint4(0u);
                ulong k_g = k_ib + (ulong)(g * 64u);
                *sx_dst0 = x_v0 ? *((device const uint4*)(x_f16 + x_off0 + k_g)) : uint4(0u);
                *sx_dst1 = x_v1 ? *((device const uint4*)(x_f16 + x_off1 + k_g)) : uint4(0u);
                UNPACK_W32(qv.x, qv.y)
                threadgroup_barrier(mem_flags::mem_threadgroup);
                MMA_32()
                threadgroup_barrier(mem_flags::mem_threadgroup);

                *sx_dst0 = x_v0 ? *((device const uint4*)(x_f16 + x_off0 + k_g + 32ul)) : uint4(0u);
                *sx_dst1 = x_v1 ? *((device const uint4*)(x_f16 + x_off1 + k_g + 32ul)) : uint4(0u);
                UNPACK_W32(qv.z, qv.w)
                threadgroup_barrier(mem_flags::mem_threadgroup);
                MMA_32()
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        #undef STORE_P32
        #undef UNPACK_W32
        #undef MMA_32

        threadgroup float* myC = (threadgroup float*)sWT + sg * 256u;
        ulong M_u = (ulong)(M32 * 32);
        uint m_base0 = tile0 * 32u + sg * 32u;
        for (uint bi = 0u; bi < 2u; ++bi) {
            for (uint bj = 0u; bj < 2u; ++bj) {
                simdgroup_store(C[bi*2u+0u][bj*2u+0u], myC + 0u * 16u + 0u, 16ul);
                simdgroup_store(C[bi*2u+0u][bj*2u+1u], myC + 0u * 16u + 8u, 16ul);
                simdgroup_store(C[bi*2u+1u][bj*2u+0u], myC + 8u * 16u + 0u, 16ul);
                simdgroup_store(C[bi*2u+1u][bj*2u+1u], myC + 8u * 16u + 8u, 16ul);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint nb_ = n0 + bi * 16u;
                uint mb_ = m_base0 + bj * 16u;
                for (uint r = 0u; r < 16u; r += 2u) {
                    uint lr = r + (lane >> 4);
                    uint lc = lane & 15u;
                    if ((nb_ + lr) < L_u && (mb_ + lc) < (uint)M_u) {
                        out[(ulong)(nb_ + lr) * M_u + (ulong)(mb_ + lc)] = T_OUT(myC[lr * 16u + lc]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    """,
)

_KERNEL_T2B_DEQUANT_FP16 = mx.fast.metal_kernel(
    name="loyal_t2b_dequant_fp16",
    input_names=["q_u4", "d_f16"],
    output_names=["w_f16"],
    source="""
        // One thread per (row, ib) block: writes 256 contiguous fp16 elements (`half2` x 128)!
        // 100% bit-exact dequant to {-d, 0, +d} for prefill mx.matmul (3.6+ TFLOPS on M1 Pro).
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint job  = threadgroup_position_in_grid.x * nsg + sg;
        uint total_jobs = (uint)M32 * (uint)NB;
        if (job >= total_jobs) return;

        uint tile = job / (uint)NB;
        uint ib   = job % (uint)NB;
        uint row  = tile * 32u + lane;

        device const uint4* qb = (device const uint4*)q_u4 + (ulong)job * 128ul + (ulong)lane;
        half d = d_f16[(ulong)job * 32ul + (ulong)lane];
        half2 d2 = half2(d);
        const half2 bias = half2(1025.0h);

        ulong K2 = (ulong)NB * 128ul;
        device half2* out2 = (device half2*)w_f16 + (ulong)row * K2 + (ulong)ib * 128ul;

        #define DEQ_WORD(PACK, BASE) { \
            uint pk = (PACK); \
            out2[(BASE) + 0u] = (as_type<half2>(( pk         & 0x00030003u) | 0x64006400u) - bias) * d2; \
            out2[(BASE) + 1u] = (as_type<half2>(((pk >>  2u) & 0x00030003u) | 0x64006400u) - bias) * d2; \
            out2[(BASE) + 2u] = (as_type<half2>(((pk >>  4u) & 0x00030003u) | 0x64006400u) - bias) * d2; \
            out2[(BASE) + 3u] = (as_type<half2>(((pk >>  6u) & 0x00030003u) | 0x64006400u) - bias) * d2; \
            out2[(BASE) + 4u] = (as_type<half2>(((pk >>  8u) & 0x00030003u) | 0x64006400u) - bias) * d2; \
            out2[(BASE) + 5u] = (as_type<half2>(((pk >> 10u) & 0x00030003u) | 0x64006400u) - bias) * d2; \
            out2[(BASE) + 6u] = (as_type<half2>(((pk >> 12u) & 0x00030003u) | 0x64006400u) - bias) * d2; \
            out2[(BASE) + 7u] = (as_type<half2>(((pk >> 14u) & 0x00030003u) | 0x64006400u) - bias) * d2; \
        }

        for (uint g = 0u; g < 4u; ++g) {
            uint4 v = qb[g * 32u];
            uint b = g * 32u;
            DEQ_WORD(v.x, b + 0u)
            DEQ_WORD(v.y, b + 8u)
            DEQ_WORD(v.z, b + 16u)
            DEQ_WORD(v.w, b + 24u)
        }
        #undef DEQ_WORD
    """,
)


# ==============================================================================
# 3. Ultra-Compact Exact TQ1_0 Kernels (`tq1`, 5.13 GB, ~93.5 GB/s, zero bloat)
# ==============================================================================

_KERNEL_TQ1_GEMV_4000_U4 = mx.fast.metal_kernel(
    name="loyal_tq1_gemv_4000_u4",
    input_names=["qs_u4", "qh_u1", "d_f16", "x_f16", "xsum25"],
    output_names=["out"],
    source="""
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint tile = threadgroup_position_in_grid.x * nsg + sg;
        if (tile >= (uint)M32) return;

        device const uint4* qs_tile = (device const uint4*)qs_u4 + (ulong)tile * (ulong)NB * 96ul + (ulong)lane;
        device const uint*  qh_tile = qh_u1 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;
        device const half*  d_tile  = d_f16 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;
        float acc = 0.0f;

        #define SWAR5(P, BASE2, STRIDE2) { \
            uint p = (P) * 3u; \
            s2a = fma(as_type<half2>((p & 0x03000300u) | 0x40004000u), xb2[(BASE2) + 0u * (STRIDE2)], s2a); \
            p = (p & 0x00FF00FFu) * 3u; \
            s2b = fma(as_type<half2>((p & 0x03000300u) | 0x40004000u), xb2[(BASE2) + 1u * (STRIDE2)], s2b); \
            p = (p & 0x00FF00FFu) * 3u; \
            s2a = fma(as_type<half2>((p & 0x03000300u) | 0x40004000u), xb2[(BASE2) + 2u * (STRIDE2)], s2a); \
            p = (p & 0x00FF00FFu) * 3u; \
            s2b = fma(as_type<half2>((p & 0x03000300u) | 0x40004000u), xb2[(BASE2) + 3u * (STRIDE2)], s2b); \
            p = (p & 0x00FF00FFu) * 3u; \
            s2a = fma(as_type<half2>((p & 0x03000300u) | 0x40004000u), xb2[(BASE2) + 4u * (STRIDE2)], s2a); \
        }
        #define DO_PACK5(PACK, BASE2, STRIDE2) { \
            uint pk = (PACK); \
            SWAR5((pk & 0x000000FFu) | ((pk & 0x0000FF00u) << 8u), (BASE2), (STRIDE2)) \
            SWAR5(((pk >> 16u) & 0x000000FFu) | ((pk >> 8u) & 0x00FF0000u), (BASE2) + 1u, (STRIDE2)) \
        }

        for (int ib = 0; ib < NB; ++ib) {
            device const half2* xb2 = (device const half2*)(x_f16 + (ulong)ib * 256ul);
            device const uint4* qsb = qs_tile + (ulong)ib * 96ul;
            float s_blk = 0.0f;
            {
                uint4 v = qsb[0];
                half2 s2a = half2(0.0h), s2b = half2(0.0h);
                DO_PACK5(v.x, 0u, 16u) DO_PACK5(v.y, 2u, 16u) DO_PACK5(v.z, 4u, 16u) DO_PACK5(v.w, 6u, 16u)
                half2 s2 = s2a + s2b; s_blk += float(s2.x) + float(s2.y);
            }
            {
                uint4 v = qsb[32];
                half2 s2a = half2(0.0h), s2b = half2(0.0h);
                DO_PACK5(v.x, 8u, 16u) DO_PACK5(v.y, 10u, 16u) DO_PACK5(v.z, 12u, 16u) DO_PACK5(v.w, 14u, 16u)
                half2 s2 = s2a + s2b; s_blk += float(s2.x) + float(s2.y);
            }
            {
                uint4 v = qsb[64];
                half2 s2a = half2(0.0h), s2b = half2(0.0h);
                DO_PACK5(v.x, 80u, 8u) DO_PACK5(v.y, 82u, 8u) DO_PACK5(v.z, 84u, 8u) DO_PACK5(v.w, 86u, 8u)
                uint pk = qh_tile[(ulong)ib * 32ul];
                uint p = ((pk & 0x000000FFu) | ((pk & 0x0000FF00u) << 8u)) * 3u;
                s2a = fma(as_type<half2>((p & 0x03000300u) | 0x40004000u), xb2[120u], s2a);
                p = (p & 0x00FF00FFu) * 3u;
                s2b = fma(as_type<half2>((p & 0x03000300u) | 0x40004000u), xb2[122u], s2b);
                p = (p & 0x00FF00FFu) * 3u;
                s2a = fma(as_type<half2>((p & 0x03000300u) | 0x40004000u), xb2[124u], s2a);
                p = (p & 0x00FF00FFu) * 3u;
                s2b = fma(as_type<half2>((p & 0x03000300u) | 0x40004000u), xb2[126u], s2b);
                p = (((pk >> 16u) & 0x000000FFu) | ((pk >> 8u) & 0x00FF0000u)) * 3u;
                s2a = fma(as_type<half2>((p & 0x03000300u) | 0x40004000u), xb2[121u], s2a);
                p = (p & 0x00FF00FFu) * 3u;
                s2b = fma(as_type<half2>((p & 0x03000300u) | 0x40004000u), xb2[123u], s2b);
                p = (p & 0x00FF00FFu) * 3u;
                s2a = fma(as_type<half2>((p & 0x03000300u) | 0x40004000u), xb2[125u], s2a);
                p = (p & 0x00FF00FFu) * 3u;
                s2b = fma(as_type<half2>((p & 0x03000300u) | 0x40004000u), xb2[127u], s2b);
                half2 s2 = s2a + s2b; s_blk += float(s2.x) + float(s2.y);
            }
            acc = fma(2.0f * float(d_tile[(ulong)ib * 32ul]), s_blk - xsum25[ib], acc);
        }
        #undef SWAR5
        #undef DO_PACK5
        out[tile * 32u + lane] = T_OUT(acc);
    """,
)

_KERNEL_TQ1_SMALL_B_4000_U4 = mx.fast.metal_kernel(
    name="loyal_tq1_smallb_4000_u4",
    input_names=["qs_u4", "qh_u1", "d_f16", "x_f16", "xsum25"],
    output_names=["out"],
    source="""
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint tile = threadgroup_position_in_grid.x * nsg + sg;
        if (tile >= (uint)M32) return;

        device const uint4* qs_tile = (device const uint4*)qs_u4 + (ulong)tile * (ulong)NB * 96ul + (ulong)lane;
        device const uint*  qh_tile = qh_u1 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;
        device const half*  d_tile  = d_f16 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;
        ulong K2 = (ulong)NB * 128ul;

        float acc[B_COLS];
        for (int c = 0; c < B_COLS; ++c) acc[c] = 0.0f;

        #define SWAR5_B(P, BASE2, STRIDE2) { \
            uint p = (P) * 3u; \
            { half2 t = as_type<half2>((p & 0x03000300u) | 0x40004000u); \
              for (int c = 0; c < B_COLS; ++c) { device const half2* xb2 = (device const half2*)x_f16 + (ulong)c * K2 + (ulong)ib * 128ul; s2[c] = fma(t, xb2[(BASE2) + 0u * (STRIDE2)], s2[c]); } } \
            p = (p & 0x00FF00FFu) * 3u; \
            { half2 t = as_type<half2>((p & 0x03000300u) | 0x40004000u); \
              for (int c = 0; c < B_COLS; ++c) { device const half2* xb2 = (device const half2*)x_f16 + (ulong)c * K2 + (ulong)ib * 128ul; s2[c] = fma(t, xb2[(BASE2) + 1u * (STRIDE2)], s2[c]); } } \
            p = (p & 0x00FF00FFu) * 3u; \
            { half2 t = as_type<half2>((p & 0x03000300u) | 0x40004000u); \
              for (int c = 0; c < B_COLS; ++c) { device const half2* xb2 = (device const half2*)x_f16 + (ulong)c * K2 + (ulong)ib * 128ul; s2[c] = fma(t, xb2[(BASE2) + 2u * (STRIDE2)], s2[c]); } } \
            p = (p & 0x00FF00FFu) * 3u; \
            { half2 t = as_type<half2>((p & 0x03000300u) | 0x40004000u); \
              for (int c = 0; c < B_COLS; ++c) { device const half2* xb2 = (device const half2*)x_f16 + (ulong)c * K2 + (ulong)ib * 128ul; s2[c] = fma(t, xb2[(BASE2) + 3u * (STRIDE2)], s2[c]); } } \
            p = (p & 0x00FF00FFu) * 3u; \
            { half2 t = as_type<half2>((p & 0x03000300u) | 0x40004000u); \
              for (int c = 0; c < B_COLS; ++c) { device const half2* xb2 = (device const half2*)x_f16 + (ulong)c * K2 + (ulong)ib * 128ul; s2[c] = fma(t, xb2[(BASE2) + 4u * (STRIDE2)], s2[c]); } } \
        }
        #define DO_PACK5_B(PACK, BASE2, STRIDE2) { \
            uint pk = (PACK); \
            SWAR5_B((pk & 0x000000FFu) | ((pk & 0x0000FF00u) << 8u), (BASE2), (STRIDE2)) \
            SWAR5_B(((pk >> 16u) & 0x000000FFu) | ((pk >> 8u) & 0x00FF0000u), (BASE2) + 1u, (STRIDE2)) \
        }

        for (int ib = 0; ib < NB; ++ib) {
            device const uint4* qsb = qs_tile + (ulong)ib * 96ul;
            float s_blk[B_COLS];
            for (int c = 0; c < B_COLS; ++c) s_blk[c] = 0.0f;
            {
                uint4 v = qsb[0];
                half2 s2[B_COLS]; for (int c = 0; c < B_COLS; ++c) s2[c] = half2(0.0h);
                DO_PACK5_B(v.x, 0u, 16u) DO_PACK5_B(v.y, 2u, 16u) DO_PACK5_B(v.z, 4u, 16u) DO_PACK5_B(v.w, 6u, 16u)
                for (int c = 0; c < B_COLS; ++c) s_blk[c] += float(s2[c].x) + float(s2[c].y);
            }
            {
                uint4 v = qsb[32];
                half2 s2[B_COLS]; for (int c = 0; c < B_COLS; ++c) s2[c] = half2(0.0h);
                DO_PACK5_B(v.x, 8u, 16u) DO_PACK5_B(v.y, 10u, 16u) DO_PACK5_B(v.z, 12u, 16u) DO_PACK5_B(v.w, 14u, 16u)
                for (int c = 0; c < B_COLS; ++c) s_blk[c] += float(s2[c].x) + float(s2[c].y);
            }
            {
                uint4 v = qsb[64];
                half2 s2[B_COLS]; for (int c = 0; c < B_COLS; ++c) s2[c] = half2(0.0h);
                DO_PACK5_B(v.x, 80u, 8u) DO_PACK5_B(v.y, 82u, 8u) DO_PACK5_B(v.z, 84u, 8u) DO_PACK5_B(v.w, 86u, 8u)
                uint pk = qh_tile[(ulong)ib * 32ul];
                uint p0 = (pk & 0x000000FFu) | ((pk & 0x0000FF00u) << 8u);
                uint p1 = ((pk >> 16u) & 0x000000FFu) | ((pk >> 8u) & 0x00FF0000u);
                for (uint st = 0u; st < 4u; ++st) {
                    p0 = (st == 0u ? p0 : (p0 & 0x00FF00FFu)) * 3u;
                    p1 = (st == 0u ? p1 : (p1 & 0x00FF00FFu)) * 3u;
                    half2 t0 = as_type<half2>((p0 & 0x03000300u) | 0x40004000u);
                    half2 t1 = as_type<half2>((p1 & 0x03000300u) | 0x40004000u);
                    for (int c = 0; c < B_COLS; ++c) {
                        device const half2* xb2 = (device const half2*)x_f16 + (ulong)c * K2 + (ulong)ib * 128ul;
                        s2[c] = fma(t0, xb2[120u + st * 2u], s2[c]);
                        s2[c] = fma(t1, xb2[121u + st * 2u], s2[c]);
                    }
                }
                for (int c = 0; c < B_COLS; ++c) s_blk[c] += float(s2[c].x) + float(s2[c].y);
            }
            float d2 = 2.0f * float(d_tile[(ulong)ib * 32ul]);
            for (int c = 0; c < B_COLS; ++c) {
                acc[c] = fma(d2, s_blk[c] - xsum25[(ulong)c * (ulong)NB + (ulong)ib], acc[c]);
            }
        }
        #undef SWAR5_B
        #undef DO_PACK5_B
        ulong row = (ulong)(tile * 32u + lane);
        ulong M = (ulong)(M32 * 32);
        for (int c = 0; c < B_COLS; ++c) {
            out[(ulong)c * M + row] = T_OUT(acc[c]);
        }
    """,
)

_KERNEL_TQ1_DEQUANT_FP16 = mx.fast.metal_kernel(
    name="loyal_tq1_dequant_fp16",
    input_names=["qs_u4", "qh_u1", "d_f16"],
    output_names=["w_f16"],
    source="""
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint job  = threadgroup_position_in_grid.x * nsg + sg;
        uint total_jobs = (uint)M32 * (uint)NB;
        if (job >= total_jobs) return;

        uint tile = job / (uint)NB;
        uint ib   = job % (uint)NB;
        uint row  = tile * 32u + lane;

        device const uint4* qsb = (device const uint4*)qs_u4 + (ulong)job * 96ul + (ulong)lane;
        uint qh = qh_u1[(ulong)job * 32ul + (ulong)lane];
        half2 d2 = half2(d_f16[(ulong)job * 32ul + (ulong)lane]);
        const half2 bias = half2(1025.0h);

        ulong K2 = (ulong)NB * 128ul;
        device half2* out2 = (device half2*)w_f16 + (ulong)row * K2 + (ulong)ib * 128ul;

        #define DEQ_SWAR5(P, BASE2, STRIDE2) { \
            uint p = (P) * 3u; \
            out2[(BASE2) + 0u * (STRIDE2)] = (as_type<half2>(((p >> 8u) & 0x00030003u) | 0x64006400u) - bias) * d2; \
            p = (p & 0x00FF00FFu) * 3u; \
            out2[(BASE2) + 1u * (STRIDE2)] = (as_type<half2>(((p >> 8u) & 0x00030003u) | 0x64006400u) - bias) * d2; \
            p = (p & 0x00FF00FFu) * 3u; \
            out2[(BASE2) + 2u * (STRIDE2)] = (as_type<half2>(((p >> 8u) & 0x00030003u) | 0x64006400u) - bias) * d2; \
            p = (p & 0x00FF00FFu) * 3u; \
            out2[(BASE2) + 3u * (STRIDE2)] = (as_type<half2>(((p >> 8u) & 0x00030003u) | 0x64006400u) - bias) * d2; \
            p = (p & 0x00FF00FFu) * 3u; \
            out2[(BASE2) + 4u * (STRIDE2)] = (as_type<half2>(((p >> 8u) & 0x00030003u) | 0x64006400u) - bias) * d2; \
        }
        #define DEQ_PACK5(PACK, BASE2, STRIDE2) { \
            uint pk = (PACK); \
            DEQ_SWAR5((pk & 0x000000FFu) | ((pk & 0x0000FF00u) << 8u), (BASE2), (STRIDE2)) \
            DEQ_SWAR5(((pk >> 16u) & 0x000000FFu) | ((pk >> 8u) & 0x00FF0000u), (BASE2) + 1u, (STRIDE2)) \
        }

        {
            uint4 v = qsb[0];
            DEQ_PACK5(v.x, 0u, 16u) DEQ_PACK5(v.y, 2u, 16u) DEQ_PACK5(v.z, 4u, 16u) DEQ_PACK5(v.w, 6u, 16u)
        }
        {
            uint4 v = qsb[32];
            DEQ_PACK5(v.x, 8u, 16u) DEQ_PACK5(v.y, 10u, 16u) DEQ_PACK5(v.z, 12u, 16u) DEQ_PACK5(v.w, 14u, 16u)
        }
        {
            uint4 v = qsb[64];
            DEQ_PACK5(v.x, 80u, 8u) DEQ_PACK5(v.y, 82u, 8u) DEQ_PACK5(v.z, 84u, 8u) DEQ_PACK5(v.w, 86u, 8u)
        }
        {
            uint p0 = (qh & 0x000000FFu) | ((qh & 0x0000FF00u) << 8u);
            uint p1 = ((qh >> 16u) & 0x000000FFu) | ((qh >> 8u) & 0x00FF0000u);
            for (uint st = 0u; st < 4u; ++st) {
                p0 = (st == 0u ? p0 : (p0 & 0x00FF00FFu)) * 3u;
                p1 = (st == 0u ? p1 : (p1 & 0x00FF00FFu)) * 3u;
                out2[120u + st * 2u] = (as_type<half2>(((p0 >> 8u) & 0x00030003u) | 0x64006400u) - bias) * d2;
                out2[121u + st * 2u] = (as_type<half2>(((p1 >> 8u) & 0x00030003u) | 0x64006400u) - bias) * d2;
            }
        }
        #undef DEQ_SWAR5
        #undef DEQ_PACK5
    """,
)


# ==============================================================================
# 4. Python Wrappers for Ternary Linear Forward (B=1, B=2..8, B>8 prefill)
# ==============================================================================

def _pack_x_t(x2: mx.array, pad_to: int) -> mx.array:
    """Pack `[B, K]` float16 -> `[K//2, pad_to, 2]` float16 (contiguous half2 across columns)."""
    b, k = x2.shape
    if pad_to > b:
        x2 = mx.concatenate([x2, mx.zeros((pad_to - b, k), dtype=x2.dtype)], axis=0)
        b = pad_to
    return mx.contiguous(x2.reshape(b, k // 2, 2).transpose(1, 0, 2))


def t2b_pack_cols(n_tok: int) -> int:
    """Return packed `x_t` column stride for `t2b_linear` (0 = standard `[..., K]` layout)."""
    if n_tok == 2:
        return 2
    if n_tok in (3, 4):
        return 4
    if n_tok == 5:
        return 5
    return 0


def t2b_linear(
    x_rot_f16: mx.array,
    xsum25: mx.array,
    q_u4: mx.array,
    d_f16: mx.array,
    *,
    out_dtype: mx.Dtype = mx.bfloat16,
    exact_fp16: bool = False,
    nsg: Optional[int] = None,
    prefill_chunk_tiles: int = 544,
    x_is_packed: bool = False,
) -> mx.array:
    """Compute `x_rot @ W^T` for a lossless 2-bit ternary matrix `q_u4 [M/32, NB, 4, 32, 4]`.

    - `N == 1`: 135-157 GB/s fused Metal GEMV (adaptive `nsg=2` for `M<=6144` avoids 14-core tail waves).
    - `2 <= N <= 5`: zero-spill 128-bit `uint4` transposed-X Metal Small-B GEMM (accepts pre-packed
      `[K/2, PACK_B, 2]` directly from fused WHT-1024 kernels at zero extra transpose cost!).
    - `N > 5`: fast chunked Metal FP16 dequant + MLX `simdgroup_matrix` matmul (3.6+ TFLOPS,
      peak transient buffer capped at `prefill_chunk_tiles * 32 * K * 2 <= 178 MB`).
    """
    m32 = q_u4.shape[0]
    nb = q_u4.shape[1]
    m = m32 * 32
    k = nb * 256
    orig_prefix = xsum25.shape[:-1]
    n_tok = int(xsum25.size // nb)

    if n_tok == 1:
        eff_nsg = int(nsg) if nsg is not None else (2 if m <= 6144 else 8)
        x1 = x_rot_f16.reshape(k)
        grid_x = ((m32 + eff_nsg - 1) // eff_nsg) * (eff_nsg * 32)
        if exact_fp16:
            y = _KERNEL_T2B_GEMV_EXACT_U4(
                inputs=[q_u4, d_f16, x1],
                template=[("M32", m32), ("NB", nb), ("T_OUT", out_dtype)],
                grid=(grid_x, 1, 1),
                threadgroup=(eff_nsg * 32, 1, 1),
                output_shapes=[(m,)],
                output_dtypes=[out_dtype],
            )[0]
        else:
            y = _KERNEL_T2B_GEMV_4000_U4(
                inputs=[q_u4, d_f16, x1, xsum25.reshape(nb)],
                template=[("M32", m32), ("NB", nb), ("T_OUT", out_dtype)],
                grid=(grid_x, 1, 1),
                threadgroup=(eff_nsg * 32, 1, 1),
                output_shapes=[(m,)],
                output_dtypes=[out_dtype],
            )[0]
        return y.reshape(*orig_prefix, m)

    if 2 <= n_tok <= 5 and not exact_fp16:
        xs2 = xsum25.reshape(n_tok, nb)
        pack_b = t2b_pack_cols(n_tok)
        xt = x_rot_f16 if x_is_packed else _pack_x_t(x_rot_f16.reshape(n_tok, k), pack_b)
        if n_tok == 2:
            eff_nsg = int(nsg) if nsg is not None else 2
            kern = _KERNEL_T2B_B2_U4X
        elif n_tok == 3:
            eff_nsg = int(nsg) if nsg is not None else 2
            kern = _KERNEL_T2B_B3_U4_NOSB
        elif n_tok == 4:
            eff_nsg = int(nsg) if nsg is not None else (2 if m <= 6144 else 4)
            kern = _KERNEL_T2B_B4_U4X
        else:
            eff_nsg = int(nsg) if nsg is not None else (2 if m <= 6144 else 4)
            kern = _KERNEL_T2B_B5_NOSB
        grid_x = ((m32 + eff_nsg - 1) // eff_nsg) * (eff_nsg * 32)
        y = kern(
            inputs=[q_u4, d_f16, xt, xs2],
            template=[("M32", m32), ("NB", nb), ("T_OUT", out_dtype)],
            grid=(grid_x, 1, 1),
            threadgroup=(eff_nsg * 32, 1, 1),
            output_shapes=[(n_tok, m)],
            output_dtypes=[out_dtype],
        )[0]
        return y.reshape(*orig_prefix, m)

    x2 = x_rot_f16.reshape(n_tok, k)

    # Short/medium prefill & B=6..8 verify (6 <= N <= 72, or exact_fp16 2 <= N <= 72):
    # fused tiled simdgroup_matrix MMA (zero FP16 weight DRAM round-trip, 0.00e+00 parity).
    if 2 <= n_tok <= 72:
        gm = (m32 + 1) // 2
        if n_tok <= 8:
            gn = (n_tok + 7) // 8
            y = _KERNEL_T2B_MMA_64x8_NT(
                inputs=[q_u4, d_f16, x2],
                template=[("M32", m32), ("NB", nb), ("T_OUT", out_dtype)],
                grid=(gn * 64, gm, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(n_tok, m)],
                output_dtypes=[out_dtype],
            )[0]
        elif n_tok <= 16:
            gn = (n_tok + 15) // 16
            y = _KERNEL_T2B_MMA_64x16_NT(
                inputs=[q_u4, d_f16, x2],
                template=[("M32", m32), ("NB", nb), ("T_OUT", out_dtype)],
                grid=(gn * 64, gm, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(n_tok, m)],
                output_dtypes=[out_dtype],
            )[0]
        else:
            gn = (n_tok + 31) // 32
            y = _KERNEL_T2B_MMA_64x32_NT(
                inputs=[q_u4, d_f16, x2],
                template=[("M32", m32), ("NB", nb), ("T_OUT", out_dtype)],
                grid=(gn * 64, gm, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(n_tok, m)],
                output_dtypes=[out_dtype],
            )[0]
        return y.reshape(*orig_prefix, m)

    # Long prefill (N > 72): chunked Metal FP16 dequant + MLX steel::gemm (3.65+ TFLOPS)!
    def _deq(q_slice: mx.array, d_slice: mx.array) -> mx.array:
        cm32 = q_slice.shape[0]
        jobs = cm32 * nb
        grid_x = ((jobs + 4 - 1) // 4) * 128
        return _KERNEL_T2B_DEQUANT_FP16(
            inputs=[q_slice, d_slice],
            template=[("M32", cm32), ("NB", nb)],
            grid=(grid_x, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(cm32 * 32, k)],
            output_dtypes=[mx.float16],
        )[0]

    if m32 <= prefill_chunk_tiles:
        w_f16 = _deq(q_u4, d_f16)
        y = mx.matmul(x2, w_f16.T)
    else:
        parts = []
        for t0 in range(0, m32, prefill_chunk_tiles):
            t1 = min(t0 + prefill_chunk_tiles, m32)
            w_f16 = _deq(q_u4[t0:t1], d_f16[t0:t1])
            parts.append(mx.matmul(x2, w_f16.T))
        y = mx.concatenate(parts, axis=-1)
    if y.dtype != out_dtype:
        y = y.astype(out_dtype)
    return y.reshape(*orig_prefix, m)


def tq1_linear(
    x_rot_f16: mx.array,
    xsum25: mx.array,
    qs_u4: mx.array,
    qh_u1: mx.array,
    d_f16: mx.array,
    *,
    out_dtype: mx.Dtype = mx.float16,
    nsg: int = 4,
    prefill_chunk_tiles: int = 544,
) -> mx.array:
    """Compute `x_rot @ W^T` for an exact 1.6875-bpw TQ1_0 matrix (`5.13 GB` total model weights)."""
    orig_shape = x_rot_f16.shape
    k = orig_shape[-1]
    n_tok = int(x_rot_f16.size // k)
    m32 = qs_u4.shape[0]
    nb = qs_u4.shape[1]
    m = m32 * 32

    if n_tok == 1:
        x1 = x_rot_f16.reshape(k)
        grid_x = ((m32 + nsg - 1) // nsg) * (nsg * 32)
        y = _KERNEL_TQ1_GEMV_4000_U4(
            inputs=[qs_u4, qh_u1, d_f16, x1, xsum25.reshape(nb)],
            template=[("M32", m32), ("NB", nb), ("T_OUT", out_dtype)],
            grid=(grid_x, 1, 1),
            threadgroup=(nsg * 32, 1, 1),
            output_shapes=[(m,)],
            output_dtypes=[out_dtype],
        )[0]
        return y.reshape(*orig_shape[:-1], m)

    x2 = x_rot_f16.reshape(n_tok, k)
    if n_tok <= 4:
        grid_x = ((m32 + 4 - 1) // 4) * 128
        y = _KERNEL_TQ1_SMALL_B_4000_U4(
            inputs=[qs_u4, qh_u1, d_f16, x2, xsum25.reshape(n_tok, nb)],
            template=[("M32", m32), ("NB", nb), ("B_COLS", n_tok), ("T_OUT", out_dtype)],
            grid=(grid_x, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_tok, m)],
            output_dtypes=[out_dtype],
        )[0]
        return y.reshape(*orig_shape[:-1], m)

    def _deq(qs_s: mx.array, qh_s: mx.array, d_s: mx.array) -> mx.array:
        cm32 = qs_s.shape[0]
        jobs = cm32 * nb
        grid_x = ((jobs + 4 - 1) // 4) * 128
        return _KERNEL_TQ1_DEQUANT_FP16(
            inputs=[qs_s, qh_s, d_s],
            template=[("M32", cm32), ("NB", nb)],
            grid=(grid_x, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(cm32 * 32, k)],
            output_dtypes=[mx.float16],
        )[0]

    if m32 <= prefill_chunk_tiles:
        w_f16 = _deq(qs_u4, qh_u1, d_f16)
        y = mx.matmul(x2, w_f16.T)
    else:
        parts = []
        for t0 in range(0, m32, prefill_chunk_tiles):
            t1 = min(t0 + prefill_chunk_tiles, m32)
            w_f16 = _deq(qs_u4[t0:t1], qh_u1[t0:t1], d_f16[t0:t1])
            parts.append(mx.matmul(x2, w_f16.T))
        y = mx.concatenate(parts, axis=-1)
    if y.dtype != out_dtype:
        y = y.astype(out_dtype)
    return y.reshape(*orig_shape[:-1], m)


# ==============================================================================
# 5. Fused Prism Hadamard H_1024 + explicit-post signs + xsum25 Metal Kernels
# ==============================================================================
# Shared WHT-1024 helper (512 threads/TG, 4 KB TG SRAM):
#   - 10 stages (half = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
#   - Normalized by 1 / sqrt(1024) = 0.03125f
#   - Multiplied by explicit-post signs (+1.0f / -1.0f)
#   - Outputs fp16 x_rot AND per-256 fp32 xsum25 = 2.5 * sum(fp16(x_rot))!
#     (Note: summing the quantized fp16 values ensures xsum25 matches xb2 in GEMV to 0 ULP!)

_WHT1024_BODY = """
        // s[0..1023] already loaded in FP32 by 512 threads (tid and tid+512).
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < 10u; ++k) {
            uint half_sz = 1u << k;
            uint blk = (tid >> k) << (k + 1u);
            uint off = tid & (half_sz - 1u);
            uint i0 = blk + off;
            uint i1 = i0 + half_sz;
            float a = s[i0];
            float b = s[i1];
            s[i0] = a + b;
            s[i1] = a - b;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Apply 1/32 scale + explicit-post sign, convert to fp16, store, and compute exact xsum25!
        uint c0 = chunk * 1024u + tid;
        uint c1 = chunk * 1024u + tid + 512u;
        half h0 = half(s[tid]        * 0.03125f * signs[c0]);
        half h1 = half(s[tid + 512u] * 0.03125f * signs[c1]);
        if (PACK_B > 0) {
            out_rot[((ulong)(c0 >> 1) * (ulong)PACK_B + (ulong)tok) * 2ul + (ulong)(c0 & 1u)] = h0;
            out_rot[((ulong)(c1 >> 1) * (ulong)PACK_B + (ulong)tok) * 2ul + (ulong)(c1 & 1u)] = h1;
        } else {
            out_rot[(ulong)tok * (ulong)D + (ulong)c0] = h0;
            out_rot[(ulong)tok * (ulong)D + (ulong)c1] = h1;
        }

        // Reduce per-256 block sums into out_xsum25[tok, chunk*4 + {0,1,2,3}]:
        // tid 0..255 -> blk0 (sg 0..7), tid 256..511 -> blk1 (sg 8..15);
        // tid+512: 512..767 -> blk2 (tid 0..255), 768..1023 -> blk3 (tid 256..511)!
        float wht_sum0 = simd_sum(float(h0));
        float wht_sum1 = simd_sum(float(h1));
        uint wht_sg = tid >> 5;
        uint wht_lane = tid & 31u;
        threadgroup float sg_s0[16];
        threadgroup float sg_s1[16];
        if (wht_lane == 0u) {
            sg_s0[wht_sg] = wht_sum0;
            sg_s1[wht_sg] = wht_sum1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4u) {
            float tot = 0.0f;
            if (tid == 0u) { for (uint j = 0u; j < 8u; ++j) tot += sg_s0[j]; }
            else if (tid == 1u) { for (uint j = 8u; j < 16u; ++j) tot += sg_s0[j]; }
            else if (tid == 2u) { for (uint j = 0u; j < 8u; ++j) tot += sg_s1[j]; }
            else { for (uint j = 8u; j < 16u; ++j) tot += sg_s1[j]; }
            out_xsum25[(ulong)tok * (ulong)(D / 256) + (ulong)(chunk * 4u + tid)] = 2.5f * tot;
        }
"""

_KERNEL_FUSED_RMSNORM_WHT1024 = mx.fast.metal_kernel(
    name="loyal_fused_rmsnorm_wht1024_signs",
    input_names=["x", "w", "signs", "eps_arr"],
    output_names=["out_rot", "out_xsum25", "out_norm"],
    source="""
        // Grid: (N_CHUNKS * 512, N_TOK, 1), TG: (512, 1, 1).
        // Each TG computes RMS across full D (fast L1 read of D=5120 -> 10 elems/thread!)
        // and runs WHT-1024 + explicit-post signs on its assigned 1024-element chunk!
        uint tid   = thread_position_in_threadgroup.x;
        uint chunk = threadgroup_position_in_grid.x;
        uint tok   = threadgroup_position_in_grid.y;
        uint sg    = tid >> 5;
        uint lane  = tid & 31u;

        device const T_IN* x_row = x + (ulong)tok * (ulong)D;
        float sq = 0.0f;
        for (uint i = tid; i < (uint)D; i += 512u) {
            float v = float(x_row[i]);
            sq = fma(v, v, sq);
        }
        float sg_sq = simd_sum(sq);
        threadgroup float sg_red[16];
        if (lane == 0u) sg_red[sg] = sg_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float s_inv_rms;
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint j = 0u; j < 16u; ++j) tot += sg_red[j];
            s_inv_rms = rsqrt(tot / float(D) + eps_arr[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = s_inv_rms;

        threadgroup float s[1024];
        uint base = chunk * 1024u;
        float n0 = float(x_row[base + tid])        * inv_rms * float(w[base + tid]);
        float n1 = float(x_row[base + tid + 512u]) * inv_rms * float(w[base + tid + 512u]);
        s[tid]        = n0;
        s[tid + 512u] = n1;
        out_norm[(ulong)tok * (ulong)D + (ulong)(base + tid)]        = half(n0);
        out_norm[(ulong)tok * (ulong)D + (ulong)(base + tid + 512u)] = half(n1);
    """ + _WHT1024_BODY,
)

_KERNEL_FUSED_ADD_RMSNORM_WHT1024 = mx.fast.metal_kernel(
    name="loyal_fused_add_rmsnorm_wht1024_signs",
    input_names=["x", "r", "w", "signs", "eps_arr"],
    output_names=["out_h", "out_rot", "out_xsum25"],
    source="""
        // Fused residual add `h = x + r` + RMSNorm(h, w, eps) + WHT-1024 + explicit-post signs!
        // Eliminates 128 serial mx.add launches across 64 layers (and skips unused out_norm writes).
        uint tid   = thread_position_in_threadgroup.x;
        uint chunk = threadgroup_position_in_grid.x;
        uint tok   = threadgroup_position_in_grid.y;
        uint sg    = tid >> 5;
        uint lane  = tid & 31u;

        device const T_IN* x_row = x + (ulong)tok * (ulong)D;
        device const T_IN* r_row = r + (ulong)tok * (ulong)D;
        float sq = 0.0f;
        for (uint i = tid; i < (uint)D; i += 512u) {
            float v = float(x_row[i]) + float(r_row[i]);
            sq = fma(v, v, sq);
        }
        float sg_sq = simd_sum(sq);
        threadgroup float sg_red[16];
        if (lane == 0u) sg_red[sg] = sg_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float s_inv_rms;
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint j = 0u; j < 16u; ++j) tot += sg_red[j];
            s_inv_rms = rsqrt(tot / float(D) + eps_arr[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = s_inv_rms;

        threadgroup float s[1024];
        uint base = chunk * 1024u;
        ulong off0 = (ulong)tok * (ulong)D + (ulong)(base + tid);
        ulong off1 = off0 + 512ul;
        float h0_f = float(x_row[base + tid])        + float(r_row[base + tid]);
        float h1_f = float(x_row[base + tid + 512u]) + float(r_row[base + tid + 512u]);
        out_h[off0] = T_IN(h0_f);
        out_h[off1] = T_IN(h1_f);
        s[tid]        = h0_f * inv_rms * float(w[base + tid]);
        s[tid + 512u] = h1_f * inv_rms * float(w[base + tid + 512u]);
    """ + _WHT1024_BODY,
)

_KERNEL_FUSED_ADD_RMSNORM_WHT1024_WITH_NORM = mx.fast.metal_kernel(
    name="loyal_fused_add_rmsnorm_wht1024_signs_norm",
    input_names=["x", "r", "w", "signs", "eps_arr"],
    output_names=["out_h", "out_rot", "out_xsum25", "out_norm"],
    source="""
        // Same as above, plus writes `out_norm` (fp16) for GDN layers' alpha/beta projection.
        uint tid   = thread_position_in_threadgroup.x;
        uint chunk = threadgroup_position_in_grid.x;
        uint tok   = threadgroup_position_in_grid.y;
        uint sg    = tid >> 5;
        uint lane  = tid & 31u;

        device const T_IN* x_row = x + (ulong)tok * (ulong)D;
        device const T_IN* r_row = r + (ulong)tok * (ulong)D;
        float sq = 0.0f;
        for (uint i = tid; i < (uint)D; i += 512u) {
            float v = float(x_row[i]) + float(r_row[i]);
            sq = fma(v, v, sq);
        }
        float sg_sq = simd_sum(sq);
        threadgroup float sg_red[16];
        if (lane == 0u) sg_red[sg] = sg_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float s_inv_rms;
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint j = 0u; j < 16u; ++j) tot += sg_red[j];
            s_inv_rms = rsqrt(tot / float(D) + eps_arr[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = s_inv_rms;

        threadgroup float s[1024];
        uint base = chunk * 1024u;
        ulong off0 = (ulong)tok * (ulong)D + (ulong)(base + tid);
        ulong off1 = off0 + 512ul;
        float h0_f = float(x_row[base + tid])        + float(r_row[base + tid]);
        float h1_f = float(x_row[base + tid + 512u]) + float(r_row[base + tid + 512u]);
        out_h[off0] = T_IN(h0_f);
        out_h[off1] = T_IN(h1_f);
        float n0 = h0_f * inv_rms * float(w[base + tid]);
        float n1 = h1_f * inv_rms * float(w[base + tid + 512u]);
        s[tid]        = n0;
        s[tid + 512u] = n1;
        out_norm[off0] = half(n0);
        out_norm[off1] = half(n1);
    """ + _WHT1024_BODY,
)

_KERNEL_FUSED_SWIGLU_WHT1024 = mx.fast.metal_kernel(
    name="loyal_fused_swiglu_wht1024_signs",
    input_names=["gate_up", "signs"],
    output_names=["out_rot", "out_xsum25"],
    source="""
        // gate_up: [N_TOK, 2 * D] (concatenated [gate, up] from single fused projection!)
        // Grid: ((D/1024) * 512, N_TOK, 1), TG: (512, 1, 1).
        uint tid   = thread_position_in_threadgroup.x;
        uint chunk = threadgroup_position_in_grid.x;
        uint tok   = threadgroup_position_in_grid.y;

        device const T_IN* g_row = gate_up + (ulong)tok * (ulong)(2 * D);
        device const T_IN* u_row = g_row + (ulong)D;

        threadgroup float s[1024];
        uint base = chunk * 1024u;
        float g0 = float(g_row[base + tid]);
        float g1 = float(g_row[base + tid + 512u]);
        s[tid]        = (g0 / (1.0f + exp(-g0))) * float(u_row[base + tid]);
        s[tid + 512u] = (g1 / (1.0f + exp(-g1))) * float(u_row[base + tid + 512u]);
    """ + _WHT1024_BODY,
)

_KERNEL_FUSED_ATTN_GATE_WHT1024 = mx.fast.metal_kernel(
    name="loyal_fused_attn_gate_wht1024_signs",
    input_names=["attn", "gate", "signs"],
    output_names=["out_rot", "out_xsum25"],
    source="""
        // attn, gate: [N_TOK, D] (D=6144 = 6 * 1024)
        uint tid   = thread_position_in_threadgroup.x;
        uint chunk = threadgroup_position_in_grid.x;
        uint tok   = threadgroup_position_in_grid.y;

        device const T_IN* a_row = attn + (ulong)tok * (ulong)D;
        device const T_IN* g_row = gate + (ulong)tok * (ulong)D;

        threadgroup float s[1024];
        uint base = chunk * 1024u;
        float g0 = float(g_row[base + tid]);
        float g1 = float(g_row[base + tid + 512u]);
        s[tid]        = float(a_row[base + tid])        * (1.0f / (1.0f + exp(-g0)));
        s[tid + 512u] = float(a_row[base + tid + 512u]) * (1.0f / (1.0f + exp(-g1)));
    """ + _WHT1024_BODY,
)

_KERNEL_FUSED_GDN_NORM_GATE_WHT1024 = mx.fast.metal_kernel(
    name="loyal_fused_gdn_norm_gate_wht1024_signs",
    input_names=["y", "z", "w", "signs", "eps_arr"],
    output_names=["out_rot", "out_xsum25"],
    source="""
        // y, z: [N_TOK, 48 * 128 = 6144], w: [128] (head_v_dim = 128!).
        // 1024 elements = 8 consecutive GDN value heads of 128 elements!
        // Within 512 threads: each group of 64 threads owns 1 head (elements 0..63 and 64..127 -> wait:
        // tid 0..511 covers 0..511 (4 heads) and tid+512 covers 512..1023 (4 heads)!).
        // Even cleaner: 4 simdgroups (128 threads) = 1 head of 128 elements!
        //   - First half (0..511):  sg 0..3 -> head 0, sg 4..7 -> head 1, sg 8..11 -> head 2, sg 12..15 -> head 3
        //   - Second half (512..1023): sg 0..3 -> head 4, sg 4..7 -> head 5, sg 8..11 -> head 6, sg 12..15 -> head 7
        uint tid   = thread_position_in_threadgroup.x;
        uint chunk = threadgroup_position_in_grid.x;
        uint tok   = threadgroup_position_in_grid.y;
        uint sg    = tid >> 5;
        uint lane  = tid & 31u;

        device const T_IN* y_row = y + (ulong)tok * (ulong)D;
        device const T_IN* z_row = z + (ulong)tok * (ulong)D;

        uint base = chunk * 1024u;
        uint idx0 = base + tid;
        uint idx1 = base + tid + 512u;
        float y0 = float(y_row[idx0]);
        float y1 = float(y_row[idx1]);
        float z0 = float(z_row[idx0]);
        float z1 = float(z_row[idx1]);

        float sq0 = simd_sum(y0 * y0);
        float sq1 = simd_sum(y1 * y1);
        threadgroup float sg_sq0[16];
        threadgroup float sg_sq1[16];
        if (lane == 0u) {
            sg_sq0[sg] = sq0;
            sg_sq1[sg] = sq1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint hd_grp = sg & ~3u;  // 0, 4, 8, or 12 (each group of 4 sgs = 128 elems = 1 head!)
        float sum0 = sg_sq0[hd_grp] + sg_sq0[hd_grp + 1u] + sg_sq0[hd_grp + 2u] + sg_sq0[hd_grp + 3u];
        float sum1 = sg_sq1[hd_grp] + sg_sq1[hd_grp + 1u] + sg_sq1[hd_grp + 2u] + sg_sq1[hd_grp + 3u];
        float eps = eps_arr[0];
        float inv0 = rsqrt(sum0 * (1.0f / 128.0f) + eps);
        float inv1 = rsqrt(sum1 * (1.0f / 128.0f) + eps);

        uint hd_off = tid & 127u;
        float w_val = float(w[hd_off]);

        threadgroup float s[1024];
        s[tid]        = (y0 * inv0 * w_val) * (z0 / (1.0f + exp(-z0)));
        s[tid + 512u] = (y1 * inv1 * w_val) * (z1 / (1.0f + exp(-z1)));
    """ + _WHT1024_BODY,
)


_EPS_CACHE: dict[float, mx.array] = {}


def _eps_scalar(eps: float) -> mx.array:
    key = float(eps)
    arr = _EPS_CACHE.get(key)
    if arr is None:
        arr = mx.array([key], dtype=mx.float32)
        mx.eval(arr)
        _EPS_CACHE[key] = arr
    return arr


def fused_rmsnorm_wht1024_signs(
    x: mx.array,
    weight: mx.array,
    signs: mx.array,
    eps: float = 1e-6,
    *,
    pack_b: int = 0,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Fused `RMSNorm(x, weight, eps) -> H_1024 -> * signs` + per-256 `xsum25` + `x_norm_f16`."""
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % 1024 == 0
    n_tok = int(x.size // d)
    n_chunks = d // 1024
    x2 = x.reshape(n_tok, d)
    rot_shape = (d // 2, pack_b, 2) if pack_b > 0 else (n_tok, d)
    out_rot, out_xs, out_norm = _KERNEL_FUSED_RMSNORM_WHT1024(
        inputs=[x2, weight, signs, _eps_scalar(eps)],
        template=[("D", d), ("T_IN", x.dtype), ("PACK_B", pack_b)],
        grid=(n_chunks * 512, n_tok, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[rot_shape, (n_tok, d // 256), (n_tok, d)],
        output_dtypes=[mx.float16, mx.float32, mx.float16],
    )
    return (
        out_rot if pack_b > 0 else out_rot.reshape(*orig_shape),
        out_xs.reshape(*orig_shape[:-1], d // 256),
        out_norm.reshape(*orig_shape),
    )


def fused_add_rmsnorm_wht1024_signs(
    x: mx.array,
    r: mx.array,
    weight: mx.array,
    signs: mx.array,
    eps: float = 1e-6,
    *,
    return_norm: bool = False,
    pack_b: int = 0,
):
    """Fused `(h = x + r) -> RMSNorm(h, weight, eps) -> H_1024 -> * signs` + `xsum25`."""
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % 1024 == 0
    n_tok = int(x.size // d)
    n_chunks = d // 1024
    x2 = x.reshape(n_tok, d)
    r2 = r.reshape(n_tok, d)
    rot_shape = (d // 2, pack_b, 2) if pack_b > 0 else (n_tok, d)
    if return_norm:
        out_h, out_rot, out_xs, out_norm = _KERNEL_FUSED_ADD_RMSNORM_WHT1024_WITH_NORM(
            inputs=[x2, r2, weight, signs, _eps_scalar(eps)],
            template=[("D", d), ("T_IN", x.dtype), ("PACK_B", pack_b)],
            grid=(n_chunks * 512, n_tok, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(n_tok, d), rot_shape, (n_tok, d // 256), (n_tok, d)],
            output_dtypes=[x.dtype, mx.float16, mx.float32, mx.float16],
        )
        return (
            out_h.reshape(*orig_shape),
            out_rot if pack_b > 0 else out_rot.reshape(*orig_shape),
            out_xs.reshape(*orig_shape[:-1], d // 256),
            out_norm.reshape(*orig_shape),
        )
    out_h, out_rot, out_xs = _KERNEL_FUSED_ADD_RMSNORM_WHT1024(
        inputs=[x2, r2, weight, signs, _eps_scalar(eps)],
        template=[("D", d), ("T_IN", x.dtype), ("PACK_B", pack_b)],
        grid=(n_chunks * 512, n_tok, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(n_tok, d), rot_shape, (n_tok, d // 256)],
        output_dtypes=[x.dtype, mx.float16, mx.float32],
    )
    return (
        out_h.reshape(*orig_shape),
        out_rot if pack_b > 0 else out_rot.reshape(*orig_shape),
        out_xs.reshape(*orig_shape[:-1], d // 256),
    )


def fused_swiglu_wht1024_signs(
    gate_up: mx.array,
    signs: mx.array,
    *,
    pack_b: int = 0,
) -> Tuple[mx.array, mx.array]:
    """Fused `silu(gate) * up -> H_1024 -> * signs` + `xsum25` from concatenated `[..., 2*D]`."""
    orig_shape = gate_up.shape
    d2 = orig_shape[-1]
    d = d2 // 2
    assert d % 1024 == 0
    n_tok = int(gate_up.size // d2)
    n_chunks = d // 1024
    rot_shape = (d // 2, pack_b, 2) if pack_b > 0 else (n_tok, d)
    out_rot, out_xs = _KERNEL_FUSED_SWIGLU_WHT1024(
        inputs=[gate_up.reshape(n_tok, d2), signs],
        template=[("D", d), ("T_IN", gate_up.dtype), ("PACK_B", pack_b)],
        grid=(n_chunks * 512, n_tok, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[rot_shape, (n_tok, d // 256)],
        output_dtypes=[mx.float16, mx.float32],
    )
    return (
        out_rot if pack_b > 0 else out_rot.reshape(*orig_shape[:-1], d),
        out_xs.reshape(*orig_shape[:-1], d // 256),
    )


def fused_attn_gate_wht1024_signs(
    attn: mx.array,
    gate: mx.array,
    signs: mx.array,
    *,
    pack_b: int = 0,
) -> Tuple[mx.array, mx.array]:
    """Fused `attn * sigmoid(gate) -> H_1024 -> * signs` + `xsum25` for `d=6144`."""
    orig_shape = attn.shape
    d = orig_shape[-1]
    assert d % 1024 == 0
    n_tok = int(attn.size // d)
    n_chunks = d // 1024
    rot_shape = (d // 2, pack_b, 2) if pack_b > 0 else (n_tok, d)
    out_rot, out_xs = _KERNEL_FUSED_ATTN_GATE_WHT1024(
        inputs=[attn.reshape(n_tok, d), gate.reshape(n_tok, d), signs],
        template=[("D", d), ("T_IN", attn.dtype), ("PACK_B", pack_b)],
        grid=(n_chunks * 512, n_tok, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[rot_shape, (n_tok, d // 256)],
        output_dtypes=[mx.float16, mx.float32],
    )
    return (
        out_rot if pack_b > 0 else out_rot.reshape(*orig_shape),
        out_xs.reshape(*orig_shape[:-1], d // 256),
    )


def fused_gdn_norm_gate_wht1024_signs(
    y: mx.array,
    z: mx.array,
    ssm_norm_w: mx.array,
    signs: mx.array,
    eps: float = 1e-6,
    *,
    pack_b: int = 0,
) -> Tuple[mx.array, mx.array]:
    """Fused `rms_norm(y, ssm_norm_w, eps) * silu(z) -> H_1024 -> * signs` + `xsum25` (`d=6144`)."""
    orig_shape = y.shape[:-2] + (y.shape[-2] * y.shape[-1],) if y.ndim >= 3 and y.shape[-1] == 128 else y.shape
    d = orig_shape[-1]
    assert d % 1024 == 0
    n_tok = int(y.size // d)
    n_chunks = d // 1024
    rot_shape = (d // 2, pack_b, 2) if pack_b > 0 else (n_tok, d)
    out_rot, out_xs = _KERNEL_FUSED_GDN_NORM_GATE_WHT1024(
        inputs=[y.reshape(n_tok, d), z.reshape(n_tok, d), ssm_norm_w, signs, _eps_scalar(eps)],
        template=[("D", d), ("T_IN", y.dtype), ("PACK_B", pack_b)],
        grid=(n_chunks * 512, n_tok, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[rot_shape, (n_tok, d // 256)],
        output_dtypes=[mx.float16, mx.float32],
    )
    return (
        out_rot if pack_b > 0 else out_rot.reshape(*orig_shape),
        out_xs.reshape(*orig_shape[:-1], d // 256),
    )


# ==============================================================================
# 6. Exact GGUF Q2_K Embedding Lookup (417 MB) & Q3_K LM Head GEMV (546 MB)
# ==============================================================================

_KERNEL_Q2K_EMBED = mx.fast.metal_kernel(
    name="loyal_q2k_embed_gather",
    input_names=["raw_u8", "ids"],
    output_names=["out"],
    source="""
        // raw_u8: [VOCAB, NB, 84] uint8 (block_q2_K: scales[16], qs[64], d[2], dmin[2])
        // ids:    [N_TOK] int32
        // Grid:   (NB * 256, N_TOK, 1), TG: (256, 1, 1).
        // Each thread decodes 1 element of a 256-element block (exact dequantize_row_q2_K!).
        uint r   = thread_position_in_threadgroup.x; // 0..255
        uint ib  = threadgroup_position_in_grid.x;
        uint tok = threadgroup_position_in_grid.y;

        int tid_val = ids[tok];
        ulong blk_off = ((ulong)tid_val * (ulong)NB + (ulong)ib) * 84ul;
        device const uchar* blk = raw_u8 + blk_off;

        ushort d_bits    = ushort(blk[80]) | (ushort(blk[81]) << 8);
        ushort dmin_bits = ushort(blk[82]) | (ushort(blk[83]) << 8);
        float d    = float(as_type<half>(d_bits));
        float dmin = float(as_type<half>(dmin_bits));

        // Element r in 0..255:
        //   n_half = r >> 7 (0 or 1, selects q += 32)
        //   rem    = r & 127 (0..127)
        //   j      = rem >> 5 (0..3, shift = 2*j)
        //   sub    = (rem >> 4) & 1 (0 -> q[l], 1 -> q[l+16])
        //   l      = rem & 15
        uint n_half = r >> 7;
        uint rem    = r & 127u;
        uint j      = rem >> 5;
        uint sub    = (rem >> 4) & 1u;
        uint l      = rem & 15u;
        uint is_idx = n_half * 8u + j * 2u + sub;

        uchar sc = blk[is_idx];
        float dl = d * float(sc & 0xFu);
        float ml = dmin * float(sc >> 4);
        uchar qbyte = blk[16u + n_half * 32u + sub * 16u + l];
        int qval = int((qbyte >> (j * 2u)) & 3u);
        float val = dl * float(qval) - ml;

        out[(ulong)tok * (ulong)(NB * 256) + (ulong)(ib * 256u + r)] = T_OUT(val);
    """,
)


def q2k_embed_gather(
    raw_u8: mx.array,
    ids: mx.array,
    *,
    out_dtype: mx.Dtype = mx.float16,
) -> mx.array:
    """Bit-exact GGUF Q2_K embedding lookup (`[vocab, NB, 84]` uint8 -> `[..., NB*256]`)."""
    orig_shape = ids.shape
    n_tok = int(ids.size)
    nb = raw_u8.shape[1]
    d = nb * 256
    ids_i32 = ids.reshape(n_tok).astype(mx.int32)
    out = _KERNEL_Q2K_EMBED(
        inputs=[raw_u8, ids_i32],
        template=[("NB", nb), ("T_OUT", out_dtype)],
        grid=(nb * 256, n_tok, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_tok, d)],
        output_dtypes=[out_dtype],
    )[0]
    return out.reshape(*orig_shape, d)


# ==============================================================================
# 7. Vectorized 1-Lane-Per-Row Q3_K LM Head Kernels (`q4nib` 158.7 GB/s & `q3k_soa32` 546 MB)
# ==============================================================================

_KERNEL_REPACK_Q3K_TO_Q4NIB_SOA32 = mx.fast.metal_kernel(
    name="loyal_q3k_repack_q4nib_soa32",
    input_names=["raw_u8"],
    output_names=["q4_u4", "sc_u3", "d_f16"],
    source="""
        // Exact lossless Q3_K -> 4-bit nibbles SoA32 (705 MB, 158.7 GB/s = 4.44 ms on M1 Pro!).
        uint idx = thread_position_in_grid.x;
        uint total = (uint)M * (uint)NB;
        if (idx >= total) return;
        uint row = idx / (uint)NB;
        uint ib  = idx % (uint)NB;
        uint tile = row >> 5;
        uint lane = row & 31u;

        device const uchar* blk = raw_u8 + (ulong)idx * 110ul;
        device const uchar* hm  = blk;
        device const uchar* qs  = blk + 32;

        uchar q3[256];
        uint out_p = 0u;
        uint m_bit = 1u;
        for (uint nh = 0u; nh < 2u; ++nh) {
            device const uchar* q = qs + nh * 32u;
            for (uint j = 0u; j < 4u; ++j) {
                uint sh = j * 2u;
                for (uint l = 0u; l < 16u; ++l) {
                    q3[out_p++] = uchar(((q[l] >> sh) & 3u) | ((hm[l] & m_bit) ? 4u : 0u));
                }
                for (uint l = 0u; l < 16u; ++l) {
                    q3[out_p++] = uchar(((q[l + 16u] >> sh) & 3u) | ((hm[l + 16u] & m_bit) ? 4u : 0u));
                }
                m_bit <<= 1u;
            }
        }
        ulong q_base = ((ulong)tile * (ulong)NB + (ulong)ib) * 1024ul;
        for (uint g = 0u; g < 8u; ++g) {
            ulong off = q_base + (ulong)g * 128ul + (ulong)lane * 4ul;
            for (uint j = 0u; j < 4u; ++j) {
                uint e0 = (g * 4u + j) * 8u;
                uint pk = 0u;
                for (uint p = 0u; p < 4u; ++p) {
                    pk |= (uint(q3[e0 + 2u * p])      << (4u * p));
                    pk |= (uint(q3[e0 + 2u * p + 1u]) << (16u + 4u * p));
                }
                q4_u4[off + j] = pk;
            }
        }
        ulong sc_base = ((ulong)tile * (ulong)NB + (ulong)ib) * 96ul + (ulong)lane;
        for (uint j = 0u; j < 3u; ++j) {
            uint b = 96u + j * 4u;
            sc_u3[sc_base + (ulong)j * 32ul] = uint(blk[b]) | (uint(blk[b+1]) << 8) | (uint(blk[b+2]) << 16) | (uint(blk[b+3]) << 24);
        }
        ushort db = ushort(blk[108]) | (ushort(blk[109]) << 8);
        d_f16[((ulong)tile * (ulong)NB + (ulong)ib) * 32ul + (ulong)lane] = as_type<half>(db);
    """,
)

_KERNEL_Q3K_Q4NIB_GEMV = mx.fast.metal_kernel(
    name="loyal_q3k_q4nib_gemv_lane32",
    input_names=["q4_u4", "sc_u3", "d_f16", "x_f16"],
    output_names=["out"],
    source="""
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint tile = threadgroup_position_in_grid.x * nsg + sg;
        uint tok  = threadgroup_position_in_grid.y;
        if (tile >= (uint)M32) return;

        device const uint4* q_tile  = (device const uint4*)q4_u4 + (ulong)tile * (ulong)NB * 256ul + (ulong)lane;
        device const uint*  sc_tile = sc_u3 + (ulong)tile * (ulong)NB * 96ul + (ulong)lane;
        device const half*  d_tile  = d_f16 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;
        device const half*  x_row   = x_f16 + (ulong)tok * (ulong)(NB * 256);

        const half2 bias = half2(1028.0h);
        const uint kmask1 = 0x03030303u;
        const uint kmask2 = 0x0f0f0f0fu;
        float acc = 0.0f;

        #define NIB8(PK, BASE, S) { \
            uint pk = (PK); \
            S = fma(as_type<half2>(( pk         & 0x00070007u) | 0x64006400u) - bias, xb2[(BASE) + 0u], S); \
            S = fma(as_type<half2>(((pk >>  4u) & 0x00070007u) | 0x64006400u) - bias, xb2[(BASE) + 1u], S); \
            S = fma(as_type<half2>(((pk >>  8u) & 0x00070007u) | 0x64006400u) - bias, xb2[(BASE) + 2u], S); \
            S = fma(as_type<half2>(((pk >> 12u) & 0x00070007u) | 0x64006400u) - bias, xb2[(BASE) + 3u], S); \
        }
        #define DO_PAIR_SUB16(G, X0, S0, S1) { \
            uint4 v = qb[(G) * 32u]; \
            half2 sa = half2(0.0h), sb = half2(0.0h); \
            NIB8(v.x, (X0) + 0u, sa) NIB8(v.y, (X0) + 4u, sa) \
            NIB8(v.z, (X0) + 8u, sb) NIB8(v.w, (X0) + 12u, sb) \
            blk_sum = fma(S0, float(sa.x) + float(sa.y), blk_sum); \
            blk_sum = fma(S1, float(sb.x) + float(sb.y), blk_sum); \
        }

        for (int ib = 0; ib < NB; ++ib) {
            device const half2* xb2 = (device const half2*)(x_row + (ulong)ib * 256ul);
            device const uint4* qb  = q_tile + (ulong)ib * 256ul;
            device const uint*  scb = sc_tile + (ulong)ib * 96ul;

            uint a0 = scb[0], a1 = scb[32], tmp = scb[64];
            uint u0 = (a0 & kmask2) | (((tmp >> 0u) & kmask1) << 4u);
            uint u1 = (a1 & kmask2) | (((tmp >> 2u) & kmask1) << 4u);
            uint u2 = ((a0 >> 4u) & kmask2) | (((tmp >> 4u) & kmask1) << 4u);
            uint u3 = ((a1 >> 4u) & kmask2) | (((tmp >> 6u) & kmask1) << 4u);

            float blk_sum = 0.0f;
            DO_PAIR_SUB16(0u,   0u, float(int((u0 >>  0u) & 0xFFu) - 32), float(int((u0 >>  8u) & 0xFFu) - 32))
            DO_PAIR_SUB16(1u,  16u, float(int((u0 >> 16u) & 0xFFu) - 32), float(int((u0 >> 24u) & 0xFFu) - 32))
            DO_PAIR_SUB16(2u,  32u, float(int((u1 >>  0u) & 0xFFu) - 32), float(int((u1 >>  8u) & 0xFFu) - 32))
            DO_PAIR_SUB16(3u,  48u, float(int((u1 >> 16u) & 0xFFu) - 32), float(int((u1 >> 24u) & 0xFFu) - 32))
            DO_PAIR_SUB16(4u,  64u, float(int((u2 >>  0u) & 0xFFu) - 32), float(int((u2 >>  8u) & 0xFFu) - 32))
            DO_PAIR_SUB16(5u,  80u, float(int((u2 >> 16u) & 0xFFu) - 32), float(int((u2 >> 24u) & 0xFFu) - 32))
            DO_PAIR_SUB16(6u,  96u, float(int((u3 >>  0u) & 0xFFu) - 32), float(int((u3 >>  8u) & 0xFFu) - 32))
            DO_PAIR_SUB16(7u, 112u, float(int((u3 >> 16u) & 0xFFu) - 32), float(int((u3 >> 24u) & 0xFFu) - 32))
            acc = fma(float(d_tile[(ulong)ib * 32ul]), blk_sum, acc);
        }
        #undef NIB8
        #undef DO_PAIR_SUB16
        out[(ulong)tok * (ulong)(M32 * 32) + (ulong)(tile * 32u + lane)] = acc;
    """,
)

_KERNEL_Q3K_Q4NIB_SMALLB = mx.fast.metal_kernel(
    name="loyal_q3k_q4nib_smallb",
    input_names=["q4_u4", "sc_u3", "d_f16", "x_t"],
    output_names=["out"],
    source="""
        // Single-pass Small-B (B=2..5) Q3_K q4nib LM head (reads 705 MB ONCE instead of B times!).
        // Uses 64-bit half4 / 128-bit uint4 x_t loads for B<=4 to stay DRAM-bound (~4.8-7.5 ms!).
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint tile = threadgroup_position_in_grid.x * nsg + sg;
        if (tile >= (uint)M32) return;

        device const uint4* q_tile  = (device const uint4*)q4_u4 + (ulong)tile * (ulong)NB * 256ul + (ulong)lane;
        device const uint*  sc_tile = sc_u3 + (ulong)tile * (ulong)NB * 96ul + (ulong)lane;
        device const half*  d_tile  = d_f16 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;

        const half2 bias = half2(1028.0h);
        const uint kmask1 = 0x03030303u;
        const uint kmask2 = 0x0f0f0f0fu;

        float acc[B_COLS];
        for (int c = 0; c < B_COLS; ++c) acc[c] = 0.0f;

        #define NIB_PAIR(T_VAL, K2_IDX, S_ARR) { \
            half2 t_ = (T_VAL); \
            if (B_COLS == 2) { \
                uint2 xv = ((device const uint2*)x_base)[(K2_IDX)]; \
                S_ARR[0] = fma(t_, as_type<half2>(xv.x), S_ARR[0]); \
                S_ARR[1] = fma(t_, as_type<half2>(xv.y), S_ARR[1]); \
            } else if (B_COLS == 3) { \
                uint4 xv = ((device const uint4*)x_base)[(K2_IDX)]; \
                S_ARR[0] = fma(t_, as_type<half2>(xv.x), S_ARR[0]); \
                S_ARR[1] = fma(t_, as_type<half2>(xv.y), S_ARR[1]); \
                S_ARR[2] = fma(t_, as_type<half2>(xv.z), S_ARR[2]); \
            } else if (B_COLS == 4) { \
                uint4 xv = ((device const uint4*)x_base)[(K2_IDX)]; \
                S_ARR[0] = fma(t_, as_type<half2>(xv.x), S_ARR[0]); \
                S_ARR[1] = fma(t_, as_type<half2>(xv.y), S_ARR[1]); \
                S_ARR[2] = fma(t_, as_type<half2>(xv.z), S_ARR[2]); \
                S_ARR[3] = fma(t_, as_type<half2>(xv.w), S_ARR[3]); \
            } else { \
                device const half2* xp = x_base + (ulong)(K2_IDX) * (ulong)PACK_B; \
                for (int c = 0; c < B_COLS; ++c) S_ARR[c] = fma(t_, xp[c], S_ARR[c]); \
            } \
        }
        #define NIB8_B(PK, BASE, S_ARR) { \
            uint pk = (PK); \
            NIB_PAIR(as_type<half2>(( pk         & 0x00070007u) | 0x64006400u) - bias, (BASE) + 0u, S_ARR) \
            NIB_PAIR(as_type<half2>(((pk >>  4u) & 0x00070007u) | 0x64006400u) - bias, (BASE) + 1u, S_ARR) \
            NIB_PAIR(as_type<half2>(((pk >>  8u) & 0x00070007u) | 0x64006400u) - bias, (BASE) + 2u, S_ARR) \
            NIB_PAIR(as_type<half2>(((pk >> 12u) & 0x00070007u) | 0x64006400u) - bias, (BASE) + 3u, S_ARR) \
        }
        #define DO_PAIR_SUB16_B(G, X0, S0, S1) { \
            uint4 v = qb[(G) * 32u]; \
            half2 sa[B_COLS]; \
            for (int c = 0; c < B_COLS; ++c) sa[c] = half2(0.0h); \
            NIB8_B(v.x, (X0) + 0u, sa) NIB8_B(v.y, (X0) + 4u, sa) \
            for (int c = 0; c < B_COLS; ++c) { \
                blk_sum[c] = fma(S0, float(sa[c].x) + float(sa[c].y), blk_sum[c]); \
                sa[c] = half2(0.0h); \
            } \
            NIB8_B(v.z, (X0) + 8u, sa) NIB8_B(v.w, (X0) + 12u, sa) \
            for (int c = 0; c < B_COLS; ++c) { \
                blk_sum[c] = fma(S1, float(sa[c].x) + float(sa[c].y), blk_sum[c]); \
            } \
        }

        for (int ib = 0; ib < NB; ++ib) {
            device const half2* x_base = (device const half2*)x_t + (ulong)ib * 128ul * (ulong)PACK_B;
            device const uint4* qb  = q_tile + (ulong)ib * 256ul;
            device const uint*  scb = sc_tile + (ulong)ib * 96ul;

            uint a0 = scb[0], a1 = scb[32], tmp = scb[64];
            uint u0 = (a0 & kmask2) | (((tmp >> 0u) & kmask1) << 4u);
            uint u1 = (a1 & kmask2) | (((tmp >> 2u) & kmask1) << 4u);
            uint u2 = ((a0 >> 4u) & kmask2) | (((tmp >> 4u) & kmask1) << 4u);
            uint u3 = ((a1 >> 4u) & kmask2) | (((tmp >> 6u) & kmask1) << 4u);

            float blk_sum[B_COLS];
            for (int c = 0; c < B_COLS; ++c) blk_sum[c] = 0.0f;

            DO_PAIR_SUB16_B(0u,   0u, float(int((u0 >>  0u) & 0xFFu) - 32), float(int((u0 >>  8u) & 0xFFu) - 32))
            DO_PAIR_SUB16_B(1u,  16u, float(int((u0 >> 16u) & 0xFFu) - 32), float(int((u0 >> 24u) & 0xFFu) - 32))
            DO_PAIR_SUB16_B(2u,  32u, float(int((u1 >>  0u) & 0xFFu) - 32), float(int((u1 >>  8u) & 0xFFu) - 32))
            DO_PAIR_SUB16_B(3u,  48u, float(int((u1 >> 16u) & 0xFFu) - 32), float(int((u1 >> 24u) & 0xFFu) - 32))
            DO_PAIR_SUB16_B(4u,  64u, float(int((u2 >>  0u) & 0xFFu) - 32), float(int((u2 >>  8u) & 0xFFu) - 32))
            DO_PAIR_SUB16_B(5u,  80u, float(int((u2 >> 16u) & 0xFFu) - 32), float(int((u2 >> 24u) & 0xFFu) - 32))
            DO_PAIR_SUB16_B(6u,  96u, float(int((u3 >>  0u) & 0xFFu) - 32), float(int((u3 >>  8u) & 0xFFu) - 32))
            DO_PAIR_SUB16_B(7u, 112u, float(int((u3 >> 16u) & 0xFFu) - 32), float(int((u3 >> 24u) & 0xFFu) - 32))

            float df = float(d_tile[(ulong)ib * 32ul]);
            for (int c = 0; c < B_COLS; ++c) acc[c] = fma(df, blk_sum[c], acc[c]);
        }
        #undef NIB_PAIR
        #undef NIB8_B
        #undef DO_PAIR_SUB16_B
        ulong row = (ulong)(tile * 32u + lane);
        ulong M = (ulong)(M32 * 32);
        for (int c = 0; c < B_COLS; ++c) {
            out[(ulong)c * M + row] = acc[c];
        }
    """,
)

_KERNEL_Q3K_Q4NIB_SHORTLIST = mx.fast.metal_kernel(
    name="loyal_q3k_q4nib_shortlist",
    input_names=["q4_u4", "sc_u3", "d_f16", "x_f16", "tile_ids"],
    output_names=["out"],
    source="""
        // Each 16 threads computes one 16-row shortlist tile (`tile_ids[M_TILES]`).
        // Reuses the exact q4nib_soa32 buffers (0 extra RAM, ~0.55 ms for 32K shortlist!).
        uint gid     = thread_position_in_grid.x;
        uint tok     = threadgroup_position_in_grid.y;
        uint m_out   = (uint)tile_ids_shape[0] * 16u;
        if (gid >= m_out) return;

        uint tid16   = tile_ids[gid >> 4];
        uint row     = tid16 * 16u + (gid & 15u);
        if (row >= (uint)VOCAB) {
            out[(ulong)tok * (ulong)m_out + (ulong)gid] = -1e9f;
            return;
        }
        uint tile = row >> 5;
        uint lane = row & 31u;

        device const uint4* q_tile  = (device const uint4*)q4_u4 + (ulong)tile * (ulong)NB * 256ul + (ulong)lane;
        device const uint*  sc_tile = sc_u3 + (ulong)tile * (ulong)NB * 96ul + (ulong)lane;
        device const half*  d_tile  = d_f16 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;
        device const half*  x_row   = x_f16 + (ulong)tok * (ulong)(NB * 256);

        const half2 bias = half2(1028.0h);
        const uint kmask1 = 0x03030303u;
        const uint kmask2 = 0x0f0f0f0fu;
        float acc = 0.0f;

        #define NIB8(PK, BASE, S) { \
            uint pk = (PK); \
            S = fma(as_type<half2>(( pk         & 0x00070007u) | 0x64006400u) - bias, xb2[(BASE) + 0u], S); \
            S = fma(as_type<half2>(((pk >>  4u) & 0x00070007u) | 0x64006400u) - bias, xb2[(BASE) + 1u], S); \
            S = fma(as_type<half2>(((pk >>  8u) & 0x00070007u) | 0x64006400u) - bias, xb2[(BASE) + 2u], S); \
            S = fma(as_type<half2>(((pk >> 12u) & 0x00070007u) | 0x64006400u) - bias, xb2[(BASE) + 3u], S); \
        }
        #define DO_PAIR_SUB16(G, X0, S0, S1) { \
            uint4 v = qb[(G) * 32u]; \
            half2 sa = half2(0.0h), sb = half2(0.0h); \
            NIB8(v.x, (X0) + 0u, sa) NIB8(v.y, (X0) + 4u, sa) \
            NIB8(v.z, (X0) + 8u, sb) NIB8(v.w, (X0) + 12u, sb) \
            blk_sum = fma(S0, float(sa.x) + float(sa.y), blk_sum); \
            blk_sum = fma(S1, float(sb.x) + float(sb.y), blk_sum); \
        }

        for (int ib = 0; ib < NB; ++ib) {
            device const half2* xb2 = (device const half2*)(x_row + (ulong)ib * 256ul);
            device const uint4* qb  = q_tile + (ulong)ib * 256ul;
            device const uint*  scb = sc_tile + (ulong)ib * 96ul;

            uint a0 = scb[0], a1 = scb[32], tmp = scb[64];
            uint u0 = (a0 & kmask2) | (((tmp >> 0u) & kmask1) << 4u);
            uint u1 = (a1 & kmask2) | (((tmp >> 2u) & kmask1) << 4u);
            uint u2 = ((a0 >> 4u) & kmask2) | (((tmp >> 4u) & kmask1) << 4u);
            uint u3 = ((a1 >> 4u) & kmask2) | (((tmp >> 6u) & kmask1) << 4u);

            float blk_sum = 0.0f;
            DO_PAIR_SUB16(0u,   0u, float(int((u0 >>  0u) & 0xFFu) - 32), float(int((u0 >>  8u) & 0xFFu) - 32))
            DO_PAIR_SUB16(1u,  16u, float(int((u0 >> 16u) & 0xFFu) - 32), float(int((u0 >> 24u) & 0xFFu) - 32))
            DO_PAIR_SUB16(2u,  32u, float(int((u1 >>  0u) & 0xFFu) - 32), float(int((u1 >>  8u) & 0xFFu) - 32))
            DO_PAIR_SUB16(3u,  48u, float(int((u1 >> 16u) & 0xFFu) - 32), float(int((u1 >> 24u) & 0xFFu) - 32))
            DO_PAIR_SUB16(4u,  64u, float(int((u2 >>  0u) & 0xFFu) - 32), float(int((u2 >>  8u) & 0xFFu) - 32))
            DO_PAIR_SUB16(5u,  80u, float(int((u2 >> 16u) & 0xFFu) - 32), float(int((u2 >> 24u) & 0xFFu) - 32))
            DO_PAIR_SUB16(6u,  96u, float(int((u3 >>  0u) & 0xFFu) - 32), float(int((u3 >>  8u) & 0xFFu) - 32))
            DO_PAIR_SUB16(7u, 112u, float(int((u3 >> 16u) & 0xFFu) - 32), float(int((u3 >> 24u) & 0xFFu) - 32))
            acc = fma(float(d_tile[(ulong)ib * 32ul]), blk_sum, acc);
        }
        #undef NIB8
        #undef DO_PAIR_SUB16
        out[(ulong)tok * (ulong)m_out + (ulong)gid] = acc;
    """,
)

_KERNEL_REPACK_Q3K_SOA32 = mx.fast.metal_kernel(
    name="loyal_q3k_repack_soa32",
    input_names=["raw_u8"],
    output_names=["hm_u4", "qs_u4", "sc_u3", "d_f16"],
    source="""
        // Exact 546.3 MB (zero extra bytes) Q3_K SoA32 for ultra-low-RAM `tq1` mode (6.19 ms).
        uint idx = thread_position_in_grid.x;
        uint total = (uint)M * (uint)NB;
        if (idx >= total) return;
        uint row = idx / (uint)NB;
        uint ib  = idx % (uint)NB;
        uint tile = row >> 5;
        uint lane = row & 31u;

        device const uchar* blk = raw_u8 + (ulong)idx * 110ul;
        ulong hm_base = ((ulong)tile * (ulong)NB + (ulong)ib) * 256ul;
        for (uint g = 0u; g < 2u; ++g) {
            ulong off = hm_base + (ulong)g * 128ul + (ulong)lane * 4ul;
            for (uint j = 0u; j < 4u; ++j) {
                uint b = (g * 4u + j) * 4u;
                hm_u4[off + j] = uint(blk[b]) | (uint(blk[b+1]) << 8) | (uint(blk[b+2]) << 16) | (uint(blk[b+3]) << 24);
            }
        }
        ulong qs_base = ((ulong)tile * (ulong)NB + (ulong)ib) * 512ul;
        for (uint g = 0u; g < 4u; ++g) {
            ulong off = qs_base + (ulong)g * 128ul + (ulong)lane * 4ul;
            for (uint j = 0u; j < 4u; ++j) {
                uint b = 32u + (g * 4u + j) * 4u;
                qs_u4[off + j] = uint(blk[b]) | (uint(blk[b+1]) << 8) | (uint(blk[b+2]) << 16) | (uint(blk[b+3]) << 24);
            }
        }
        ulong sc_base = ((ulong)tile * (ulong)NB + (ulong)ib) * 96ul + (ulong)lane;
        for (uint j = 0u; j < 3u; ++j) {
            uint b = 96u + j * 4u;
            sc_u3[sc_base + (ulong)j * 32ul] = uint(blk[b]) | (uint(blk[b+1]) << 8) | (uint(blk[b+2]) << 16) | (uint(blk[b+3]) << 24);
        }
        ushort db = ushort(blk[108]) | (ushort(blk[109]) << 8);
        d_f16[((ulong)tile * (ulong)NB + (ulong)ib) * 32ul + (ulong)lane] = as_type<half>(db);
    """,
)

_KERNEL_Q3K_SOA32_GEMV = mx.fast.metal_kernel(
    name="loyal_q3k_soa32_gemv",
    input_names=["hm_u4", "qs_u4", "sc_u3", "d_f16", "x_f16"],
    output_names=["out"],
    source="""
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint tile = threadgroup_position_in_grid.x * nsg + sg;
        uint tok  = threadgroup_position_in_grid.y;
        if (tile >= (uint)M32) return;

        device const uint4* hm_tile = (device const uint4*)hm_u4 + (ulong)tile * (ulong)NB * 64ul  + (ulong)lane;
        device const uint4* qs_tile = (device const uint4*)qs_u4 + (ulong)tile * (ulong)NB * 128ul + (ulong)lane;
        device const uint*  sc_tile = sc_u3 + (ulong)tile * (ulong)NB * 96ul + (ulong)lane;
        device const half*  d_tile  = d_f16 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;
        device const half*  x_row   = x_f16 + (ulong)tok * (ulong)(NB * 256);

        const half2 bias = half2(1028.0h);
        const uint kmask1 = 0x03030303u;
        const uint kmask2 = 0x0f0f0f0fu;
        float acc = 0.0f;

        #define DOT4(QW, HW, SH, HB, XB2, S) { \
            uint q_p0 = (((QW) >> (SH)) & 0x00000003u) | ((((QW) >> ((SH) + 8u)) & 0x00000003u) << 16u); \
            uint h_p0 = ((((HW) >> (HB)) & 0x00000001u) << 2u) | ((((HW) >> ((HB) + 8u)) & 0x00000001u) << 18u); \
            S = fma(as_type<half2>((q_p0 | h_p0) | 0x64006400u) - bias, (XB2)[0], S); \
            uint q_p1 = (((QW) >> ((SH) + 16u)) & 0x00000003u) | ((((QW) >> ((SH) + 24u)) & 0x00000003u) << 16u); \
            uint h_p1 = ((((HW) >> ((HB) + 16u)) & 0x00000001u) << 2u) | ((((HW) >> ((HB) + 24u)) & 0x00000001u) << 18u); \
            S = fma(as_type<half2>((q_p1 | h_p1) | 0x64006400u) - bias, (XB2)[1], S); \
        }
        #define SUB16(QV, HV, SH, HB, XBASE, SC_VAL) { \
            half2 s2 = half2(0.0h); \
            DOT4((QV).x, (HV).x, SH, HB, xb2 + (XBASE) + 0u, s2) \
            DOT4((QV).y, (HV).y, SH, HB, xb2 + (XBASE) + 2u, s2) \
            DOT4((QV).z, (HV).z, SH, HB, xb2 + (XBASE) + 4u, s2) \
            DOT4((QV).w, (HV).w, SH, HB, xb2 + (XBASE) + 6u, s2) \
            blk_sum = fma(SC_VAL, float(s2.x) + float(s2.y), blk_sum); \
        }

        for (int ib = 0; ib < NB; ++ib) {
            device const half2* xb2 = (device const half2*)(x_row + (ulong)ib * 256ul);
            device const uint4* hmb = hm_tile + (ulong)ib * 64ul;
            device const uint4* qsb = qs_tile + (ulong)ib * 128ul;
            device const uint*  scb = sc_tile + (ulong)ib * 96ul;

            uint a0 = scb[0], a1 = scb[32], tmp = scb[64];
            uint u0 = (a0 & kmask2) | (((tmp >> 0u) & kmask1) << 4u);
            uint u1 = (a1 & kmask2) | (((tmp >> 2u) & kmask1) << 4u);
            uint u2 = ((a0 >> 4u) & kmask2) | (((tmp >> 4u) & kmask1) << 4u);
            uint u3 = ((a1 >> 4u) & kmask2) | (((tmp >> 6u) & kmask1) << 4u);

            uint4 hm0 = hmb[0], hm1 = hmb[32];
            float blk_sum = 0.0f;
            {
                uint4 q0 = qsb[0], q1 = qsb[32];
                SUB16(q0, hm0, 0u, 0u,  0u, float(int((u0 >>  0u) & 0xFFu) - 32))
                SUB16(q1, hm1, 0u, 0u,  8u, float(int((u0 >>  8u) & 0xFFu) - 32))
                SUB16(q0, hm0, 2u, 1u, 16u, float(int((u0 >> 16u) & 0xFFu) - 32))
                SUB16(q1, hm1, 2u, 1u, 24u, float(int((u0 >> 24u) & 0xFFu) - 32))
                SUB16(q0, hm0, 4u, 2u, 32u, float(int((u1 >>  0u) & 0xFFu) - 32))
                SUB16(q1, hm1, 4u, 2u, 40u, float(int((u1 >>  8u) & 0xFFu) - 32))
                SUB16(q0, hm0, 6u, 3u, 48u, float(int((u1 >> 16u) & 0xFFu) - 32))
                SUB16(q1, hm1, 6u, 3u, 56u, float(int((u1 >> 24u) & 0xFFu) - 32))
            }
            {
                uint4 q2 = qsb[64], q3 = qsb[96];
                SUB16(q2, hm0, 0u, 4u,  64u, float(int((u2 >>  0u) & 0xFFu) - 32))
                SUB16(q3, hm1, 0u, 4u,  72u, float(int((u2 >>  8u) & 0xFFu) - 32))
                SUB16(q2, hm0, 2u, 5u,  80u, float(int((u2 >> 16u) & 0xFFu) - 32))
                SUB16(q3, hm1, 2u, 5u,  88u, float(int((u2 >> 24u) & 0xFFu) - 32))
                SUB16(q2, hm0, 4u, 6u,  96u, float(int((u3 >>  0u) & 0xFFu) - 32))
                SUB16(q3, hm1, 4u, 6u, 104u, float(int((u3 >>  8u) & 0xFFu) - 32))
                SUB16(q2, hm0, 6u, 7u, 112u, float(int((u3 >> 16u) & 0xFFu) - 32))
                SUB16(q3, hm1, 6u, 7u, 120u, float(int((u3 >> 24u) & 0xFFu) - 32))
            }
            acc = fma(float(d_tile[(ulong)ib * 32ul]), blk_sum, acc);
        }
        #undef DOT4
        #undef SUB16
        out[(ulong)tok * (ulong)(M32 * 32) + (ulong)(tile * 32u + lane)] = acc;
    """,
)

_KERNEL_Q3K_SOA32_SMALLB = mx.fast.metal_kernel(
    name="loyal_q3k_soa32_smallb",
    input_names=["hm_u4", "qs_u4", "sc_u3", "d_f16", "x_t"],
    output_names=["out"],
    source="""
        // Single-pass Small-B (B=2..5) Q3_K SoA32 LM head (546 MB, reads weights ONCE!).
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint tile = threadgroup_position_in_grid.x * nsg + sg;
        if (tile >= (uint)M32) return;

        device const uint4* hm_tile = (device const uint4*)hm_u4 + (ulong)tile * (ulong)NB * 64ul  + (ulong)lane;
        device const uint4* qs_tile = (device const uint4*)qs_u4 + (ulong)tile * (ulong)NB * 128ul + (ulong)lane;
        device const uint*  sc_tile = sc_u3 + (ulong)tile * (ulong)NB * 96ul + (ulong)lane;
        device const half*  d_tile  = d_f16 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;

        const half2 bias = half2(1028.0h);
        const uint kmask1 = 0x03030303u;
        const uint kmask2 = 0x0f0f0f0fu;

        float acc[B_COLS];
        for (int c = 0; c < B_COLS; ++c) acc[c] = 0.0f;

        #define SOA_PAIR(T_VAL, K2_IDX, S_ARR) { \
            half2 t_ = (T_VAL); \
            if (B_COLS == 2) { \
                uint2 xv = ((device const uint2*)x_base)[(K2_IDX)]; \
                S_ARR[0] = fma(t_, as_type<half2>(xv.x), S_ARR[0]); \
                S_ARR[1] = fma(t_, as_type<half2>(xv.y), S_ARR[1]); \
            } else if (B_COLS == 3) { \
                uint4 xv = ((device const uint4*)x_base)[(K2_IDX)]; \
                S_ARR[0] = fma(t_, as_type<half2>(xv.x), S_ARR[0]); \
                S_ARR[1] = fma(t_, as_type<half2>(xv.y), S_ARR[1]); \
                S_ARR[2] = fma(t_, as_type<half2>(xv.z), S_ARR[2]); \
            } else if (B_COLS == 4) { \
                uint4 xv = ((device const uint4*)x_base)[(K2_IDX)]; \
                S_ARR[0] = fma(t_, as_type<half2>(xv.x), S_ARR[0]); \
                S_ARR[1] = fma(t_, as_type<half2>(xv.y), S_ARR[1]); \
                S_ARR[2] = fma(t_, as_type<half2>(xv.z), S_ARR[2]); \
                S_ARR[3] = fma(t_, as_type<half2>(xv.w), S_ARR[3]); \
            } else { \
                device const half2* xp = x_base + (ulong)(K2_IDX) * (ulong)PACK_B; \
                for (int c = 0; c < B_COLS; ++c) S_ARR[c] = fma(t_, xp[c], S_ARR[c]); \
            } \
        }
        #define DOT4_B(QW, HW, SH, HB, K2_0, S_ARR) { \
            uint q_p0 = (((QW) >> (SH)) & 0x00000003u) | ((((QW) >> ((SH) + 8u)) & 0x00000003u) << 16u); \
            uint h_p0 = ((((HW) >> (HB)) & 0x00000001u) << 2u) | ((((HW) >> ((HB) + 8u)) & 0x00000001u) << 18u); \
            SOA_PAIR(as_type<half2>((q_p0 | h_p0) | 0x64006400u) - bias, (K2_0) + 0u, S_ARR) \
            uint q_p1 = (((QW) >> ((SH) + 16u)) & 0x00000003u) | ((((QW) >> ((SH) + 24u)) & 0x00000003u) << 16u); \
            uint h_p1 = ((((HW) >> ((HB) + 16u)) & 0x00000001u) << 2u) | ((((HW) >> ((HB) + 24u)) & 0x00000001u) << 18u); \
            SOA_PAIR(as_type<half2>((q_p1 | h_p1) | 0x64006400u) - bias, (K2_0) + 1u, S_ARR) \
        }
        #define SUB16_B(QV, HV, SH, HB, XBASE, SC_VAL) { \
            half2 s2[B_COLS]; for (int c = 0; c < B_COLS; ++c) s2[c] = half2(0.0h); \
            DOT4_B((QV).x, (HV).x, SH, HB, (XBASE) + 0u, s2) \
            DOT4_B((QV).y, (HV).y, SH, HB, (XBASE) + 2u, s2) \
            DOT4_B((QV).z, (HV).z, SH, HB, (XBASE) + 4u, s2) \
            DOT4_B((QV).w, (HV).w, SH, HB, (XBASE) + 6u, s2) \
            float scv = (SC_VAL); \
            for (int c = 0; c < B_COLS; ++c) blk_sum[c] = fma(scv, float(s2[c].x) + float(s2[c].y), blk_sum[c]); \
        }

        for (int ib = 0; ib < NB; ++ib) {
            device const half2* x_base = (device const half2*)x_t + (ulong)ib * 128ul * (ulong)PACK_B;
            device const uint4* hmb = hm_tile + (ulong)ib * 64ul;
            device const uint4* qsb = qs_tile + (ulong)ib * 128ul;
            device const uint*  scb = sc_tile + (ulong)ib * 96ul;

            uint a0 = scb[0], a1 = scb[32], tmp = scb[64];
            uint u0 = (a0 & kmask2) | (((tmp >> 0u) & kmask1) << 4u);
            uint u1 = (a1 & kmask2) | (((tmp >> 2u) & kmask1) << 4u);
            uint u2 = ((a0 >> 4u) & kmask2) | (((tmp >> 4u) & kmask1) << 4u);
            uint u3 = ((a1 >> 4u) & kmask2) | (((tmp >> 6u) & kmask1) << 4u);

            uint4 hm0 = hmb[0], hm1 = hmb[32];
            float blk_sum[B_COLS];
            for (int c = 0; c < B_COLS; ++c) blk_sum[c] = 0.0f;
            {
                uint4 q0 = qsb[0], q1 = qsb[32];
                SUB16_B(q0, hm0, 0u, 0u,  0u, float(int((u0 >>  0u) & 0xFFu) - 32))
                SUB16_B(q1, hm1, 0u, 0u,  8u, float(int((u0 >>  8u) & 0xFFu) - 32))
                SUB16_B(q0, hm0, 2u, 1u, 16u, float(int((u0 >> 16u) & 0xFFu) - 32))
                SUB16_B(q1, hm1, 2u, 1u, 24u, float(int((u0 >> 24u) & 0xFFu) - 32))
                SUB16_B(q0, hm0, 4u, 2u, 32u, float(int((u1 >>  0u) & 0xFFu) - 32))
                SUB16_B(q1, hm1, 4u, 2u, 40u, float(int((u1 >>  8u) & 0xFFu) - 32))
                SUB16_B(q0, hm0, 6u, 3u, 48u, float(int((u1 >> 16u) & 0xFFu) - 32))
                SUB16_B(q1, hm1, 6u, 3u, 56u, float(int((u1 >> 24u) & 0xFFu) - 32))
            }
            {
                uint4 q2 = qsb[64], q3 = qsb[96];
                SUB16_B(q2, hm0, 0u, 4u,  64u, float(int((u2 >>  0u) & 0xFFu) - 32))
                SUB16_B(q3, hm1, 0u, 4u,  72u, float(int((u2 >>  8u) & 0xFFu) - 32))
                SUB16_B(q2, hm0, 2u, 5u,  80u, float(int((u2 >> 16u) & 0xFFu) - 32))
                SUB16_B(q3, hm1, 2u, 5u,  88u, float(int((u2 >> 24u) & 0xFFu) - 32))
                SUB16_B(q2, hm0, 4u, 6u,  96u, float(int((u3 >>  0u) & 0xFFu) - 32))
                SUB16_B(q3, hm1, 4u, 6u, 104u, float(int((u3 >>  8u) & 0xFFu) - 32))
                SUB16_B(q2, hm0, 6u, 7u, 112u, float(int((u3 >> 16u) & 0xFFu) - 32))
                SUB16_B(q3, hm1, 6u, 7u, 120u, float(int((u3 >> 24u) & 0xFFu) - 32))
            }
            float df = float(d_tile[(ulong)ib * 32ul]);
            for (int c = 0; c < B_COLS; ++c) acc[c] = fma(df, blk_sum[c], acc[c]);
        }
        #undef SOA_PAIR
        #undef DOT4_B
        #undef SUB16_B
        ulong row = (ulong)(tile * 32u + lane);
        ulong M = (ulong)(M32 * 32);
        for (int c = 0; c < B_COLS; ++c) {
            out[(ulong)c * M + row] = acc[c];
        }
    """,
)

_KERNEL_Q3K_SOA32_SHORTLIST = mx.fast.metal_kernel(
    name="loyal_q3k_soa32_shortlist",
    input_names=["hm_u4", "qs_u4", "sc_u3", "d_f16", "x_f16", "tile_ids"],
    output_names=["out"],
    source="""
        uint gid     = thread_position_in_grid.x;
        uint tok     = threadgroup_position_in_grid.y;
        uint m_out   = (uint)tile_ids_shape[0] * 16u;
        if (gid >= m_out) return;

        uint tid16   = tile_ids[gid >> 4];
        uint row     = tid16 * 16u + (gid & 15u);
        if (row >= (uint)VOCAB) {
            out[(ulong)tok * (ulong)m_out + (ulong)gid] = -1e9f;
            return;
        }
        uint tile = row >> 5;
        uint lane = row & 31u;

        device const uint4* hm_tile = (device const uint4*)hm_u4 + (ulong)tile * (ulong)NB * 64ul  + (ulong)lane;
        device const uint4* qs_tile = (device const uint4*)qs_u4 + (ulong)tile * (ulong)NB * 128ul + (ulong)lane;
        device const uint*  sc_tile = sc_u3 + (ulong)tile * (ulong)NB * 96ul + (ulong)lane;
        device const half*  d_tile  = d_f16 + (ulong)tile * (ulong)NB * 32ul + (ulong)lane;
        device const half*  x_row   = x_f16 + (ulong)tok * (ulong)(NB * 256);

        const half2 bias = half2(1028.0h);
        const uint kmask1 = 0x03030303u;
        const uint kmask2 = 0x0f0f0f0fu;
        float acc = 0.0f;

        #define DOT4(QW, HW, SH, HB, XB2, S) { \
            uint q_p0 = (((QW) >> (SH)) & 0x00000003u) | ((((QW) >> ((SH) + 8u)) & 0x00000003u) << 16u); \
            uint h_p0 = ((((HW) >> (HB)) & 0x00000001u) << 2u) | ((((HW) >> ((HB) + 8u)) & 0x00000001u) << 18u); \
            S = fma(as_type<half2>((q_p0 | h_p0) | 0x64006400u) - bias, (XB2)[0], S); \
            uint q_p1 = (((QW) >> ((SH) + 16u)) & 0x00000003u) | ((((QW) >> ((SH) + 24u)) & 0x00000003u) << 16u); \
            uint h_p1 = ((((HW) >> ((HB) + 16u)) & 0x00000001u) << 2u) | ((((HW) >> ((HB) + 24u)) & 0x00000001u) << 18u); \
            S = fma(as_type<half2>((q_p1 | h_p1) | 0x64006400u) - bias, (XB2)[1], S); \
        }
        #define SUB16(QV, HV, SH, HB, XBASE, SC_VAL) { \
            half2 s2 = half2(0.0h); \
            DOT4((QV).x, (HV).x, SH, HB, xb2 + (XBASE) + 0u, s2) \
            DOT4((QV).y, (HV).y, SH, HB, xb2 + (XBASE) + 2u, s2) \
            DOT4((QV).z, (HV).z, SH, HB, xb2 + (XBASE) + 4u, s2) \
            DOT4((QV).w, (HV).w, SH, HB, xb2 + (XBASE) + 6u, s2) \
            blk_sum = fma(SC_VAL, float(s2.x) + float(s2.y), blk_sum); \
        }

        for (int ib = 0; ib < NB; ++ib) {
            device const half2* xb2 = (device const half2*)(x_row + (ulong)ib * 256ul);
            device const uint4* hmb = hm_tile + (ulong)ib * 64ul;
            device const uint4* qsb = qs_tile + (ulong)ib * 128ul;
            device const uint*  scb = sc_tile + (ulong)ib * 96ul;

            uint a0 = scb[0], a1 = scb[32], tmp = scb[64];
            uint u0 = (a0 & kmask2) | (((tmp >> 0u) & kmask1) << 4u);
            uint u1 = (a1 & kmask2) | (((tmp >> 2u) & kmask1) << 4u);
            uint u2 = ((a0 >> 4u) & kmask2) | (((tmp >> 4u) & kmask1) << 4u);
            uint u3 = ((a1 >> 4u) & kmask2) | (((tmp >> 6u) & kmask1) << 4u);

            uint4 hm0 = hmb[0], hm1 = hmb[32];
            float blk_sum = 0.0f;
            {
                uint4 q0 = qsb[0], q1 = qsb[32];
                SUB16(q0, hm0, 0u, 0u,  0u, float(int((u0 >>  0u) & 0xFFu) - 32))
                SUB16(q1, hm1, 0u, 0u,  8u, float(int((u0 >>  8u) & 0xFFu) - 32))
                SUB16(q0, hm0, 2u, 1u, 16u, float(int((u0 >> 16u) & 0xFFu) - 32))
                SUB16(q1, hm1, 2u, 1u, 24u, float(int((u0 >> 24u) & 0xFFu) - 32))
                SUB16(q0, hm0, 4u, 2u, 32u, float(int((u1 >>  0u) & 0xFFu) - 32))
                SUB16(q1, hm1, 4u, 2u, 40u, float(int((u1 >>  8u) & 0xFFu) - 32))
                SUB16(q0, hm0, 6u, 3u, 48u, float(int((u1 >> 16u) & 0xFFu) - 32))
                SUB16(q1, hm1, 6u, 3u, 56u, float(int((u1 >> 24u) & 0xFFu) - 32))
            }
            {
                uint4 q2 = qsb[64], q3 = qsb[96];
                SUB16(q2, hm0, 0u, 4u,  64u, float(int((u2 >>  0u) & 0xFFu) - 32))
                SUB16(q3, hm1, 0u, 4u,  72u, float(int((u2 >>  8u) & 0xFFu) - 32))
                SUB16(q2, hm0, 2u, 5u,  80u, float(int((u2 >> 16u) & 0xFFu) - 32))
                SUB16(q3, hm1, 2u, 5u,  88u, float(int((u2 >> 24u) & 0xFFu) - 32))
                SUB16(q2, hm0, 4u, 6u,  96u, float(int((u3 >>  0u) & 0xFFu) - 32))
                SUB16(q3, hm1, 4u, 6u, 104u, float(int((u3 >>  8u) & 0xFFu) - 32))
                SUB16(q2, hm0, 6u, 7u, 112u, float(int((u3 >> 16u) & 0xFFu) - 32))
                SUB16(q3, hm1, 6u, 7u, 120u, float(int((u3 >> 24u) & 0xFFu) - 32))
            }
            acc = fma(float(d_tile[(ulong)ib * 32ul]), blk_sum, acc);
        }
        #undef DOT4
        #undef SUB16
        out[(ulong)tok * (ulong)m_out + (ulong)gid] = acc;
    """,
)


def repack_q3k_to_q4nib_soa32(raw_u8: mx.array, m: int, k: int) -> Tuple[mx.array, mx.array, mx.array]:
    assert m % 32 == 0 and k % 256 == 0
    nb = k // 256
    m32 = m // 32
    total = m * nb
    grid = ((total + 255) // 256) * 256
    return _KERNEL_REPACK_Q3K_TO_Q4NIB_SOA32(
        inputs=[raw_u8],
        template=[("M", m), ("NB", nb)],
        grid=(grid, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m32, nb, 8, 32, 4), (m32, nb, 3, 32), (m32, nb, 32)],
        output_dtypes=[mx.uint32, mx.uint32, mx.float16],
    )


def repack_q3k_soa32(raw_u8: mx.array, m: int, k: int) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    assert m % 32 == 0 and k % 256 == 0
    nb = k // 256
    m32 = m // 32
    total = m * nb
    grid = ((total + 255) // 256) * 256
    return _KERNEL_REPACK_Q3K_SOA32(
        inputs=[raw_u8],
        template=[("M", m), ("NB", nb)],
        grid=(grid, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m32, nb, 2, 32, 4), (m32, nb, 4, 32, 4), (m32, nb, 3, 32), (m32, nb, 32)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.float16],
    )


def q3k_q4nib_lm_head_gemv(
    x: mx.array,
    q4_u4: mx.array,
    sc_u3: mx.array,
    d_f16: mx.array,
    *,
    tile_ids: Optional[mx.array] = None,
    nsg: int = 4,
) -> mx.array:
    orig_shape = x.shape
    k = orig_shape[-1]
    n_tok = int(x.size // k)
    m32 = q4_u4.shape[0]
    nb = q4_u4.shape[1]
    vocab = m32 * 32
    x_f16 = x.reshape(n_tok, k).astype(mx.float16)

    if tile_ids is not None:
        m_tiles = int(tile_ids.size)
        m_out = m_tiles * 16
        grid_x = ((m_out + 127) // 128) * 128
        out = _KERNEL_Q3K_Q4NIB_SHORTLIST(
            inputs=[q4_u4, sc_u3, d_f16, x_f16, tile_ids.astype(mx.uint32)],
            template=[("VOCAB", vocab), ("NB", nb)],
            grid=(grid_x, n_tok, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_tok, m_out)],
            output_dtypes=[mx.float32],
        )[0]
        return out.reshape(*orig_shape[:-1], m_out)

    grid_x = ((m32 + nsg - 1) // nsg) * (nsg * 32)
    if 2 <= n_tok <= 5:
        pack_b = t2b_pack_cols(n_tok)
        xt = _pack_x_t(x_f16, pack_b)
        out = _KERNEL_Q3K_Q4NIB_SMALLB(
            inputs=[q4_u4, sc_u3, d_f16, xt],
            template=[("M32", m32), ("NB", nb), ("B_COLS", n_tok), ("PACK_B", pack_b)],
            grid=(grid_x, 1, 1),
            threadgroup=(nsg * 32, 1, 1),
            output_shapes=[(n_tok, vocab)],
            output_dtypes=[mx.float32],
        )[0]
        return out.reshape(*orig_shape[:-1], vocab)
    if 6 <= n_tok <= 8:
        p1 = q3k_q4nib_lm_head_gemv(x_f16[:4], q4_u4, sc_u3, d_f16, nsg=nsg)
        p2 = q3k_q4nib_lm_head_gemv(x_f16[4:], q4_u4, sc_u3, d_f16, nsg=nsg)
        return mx.concatenate([p1, p2], axis=0).reshape(*orig_shape[:-1], vocab)

    out = _KERNEL_Q3K_Q4NIB_GEMV(
        inputs=[q4_u4, sc_u3, d_f16, x_f16],
        template=[("M32", m32), ("NB", nb)],
        grid=(grid_x, n_tok, 1),
        threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(n_tok, vocab)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(*orig_shape[:-1], vocab)


def q3k_soa32_lm_head_gemv(
    x: mx.array,
    hm_u4: mx.array,
    qs_u4: mx.array,
    sc_u3: mx.array,
    d_f16: mx.array,
    *,
    tile_ids: Optional[mx.array] = None,
    nsg: int = 4,
) -> mx.array:
    orig_shape = x.shape
    k = orig_shape[-1]
    n_tok = int(x.size // k)
    m32 = hm_u4.shape[0]
    nb = hm_u4.shape[1]
    vocab = m32 * 32
    x_f16 = x.reshape(n_tok, k).astype(mx.float16)

    if tile_ids is not None:
        m_tiles = int(tile_ids.size)
        m_out = m_tiles * 16
        grid_x = ((m_out + 127) // 128) * 128
        out = _KERNEL_Q3K_SOA32_SHORTLIST(
            inputs=[hm_u4, qs_u4, sc_u3, d_f16, x_f16, tile_ids.astype(mx.uint32)],
            template=[("VOCAB", vocab), ("NB", nb)],
            grid=(grid_x, n_tok, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_tok, m_out)],
            output_dtypes=[mx.float32],
        )[0]
        return out.reshape(*orig_shape[:-1], m_out)

    grid_x = ((m32 + nsg - 1) // nsg) * (nsg * 32)
    if 2 <= n_tok <= 5:
        pack_b = t2b_pack_cols(n_tok)
        xt = _pack_x_t(x_f16, pack_b)
        out = _KERNEL_Q3K_SOA32_SMALLB(
            inputs=[hm_u4, qs_u4, sc_u3, d_f16, xt],
            template=[("M32", m32), ("NB", nb), ("B_COLS", n_tok), ("PACK_B", pack_b)],
            grid=(grid_x, 1, 1),
            threadgroup=(nsg * 32, 1, 1),
            output_shapes=[(n_tok, vocab)],
            output_dtypes=[mx.float32],
        )[0]
        return out.reshape(*orig_shape[:-1], vocab)

    out = _KERNEL_Q3K_SOA32_GEMV(
        inputs=[hm_u4, qs_u4, sc_u3, d_f16, x_f16],
        template=[("M32", m32), ("NB", nb)],
        grid=(grid_x, n_tok, 1),
        threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(n_tok, vocab)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(*orig_shape[:-1], vocab)


# Legacy row-major Q3_K repack/gemv kept for exact CPU-reference unit tests
_KERNEL_REPACK_Q3K = mx.fast.metal_kernel(
    name="loyal_repack_q3k_aligned",
    input_names=["raw_u8"],
    output_names=["hm_u32", "qs_u32", "sc_u32", "d_f16"],
    source="""
        uint idx = thread_position_in_grid.x;
        uint total = (uint)M * (uint)NB;
        if (idx >= total) return;

        device const uchar* blk = raw_u8 + (ulong)idx * 110ul;
        ulong hm_off = (ulong)idx * 8ul;
        for (uint i = 0u; i < 8u; ++i) {
            uint b = i * 4u;
            hm_u32[hm_off + i] = uint(blk[b]) | (uint(blk[b+1]) << 8) | (uint(blk[b+2]) << 16) | (uint(blk[b+3]) << 24);
        }
        ulong qs_off = (ulong)idx * 16ul;
        for (uint i = 0u; i < 16u; ++i) {
            uint b = 32u + i * 4u;
            qs_u32[qs_off + i] = uint(blk[b]) | (uint(blk[b+1]) << 8) | (uint(blk[b+2]) << 16) | (uint(blk[b+3]) << 24);
        }
        ulong sc_off = (ulong)idx * 3ul;
        for (uint i = 0u; i < 3u; ++i) {
            uint b = 96u + i * 4u;
            sc_u32[sc_off + i] = uint(blk[b]) | (uint(blk[b+1]) << 8) | (uint(blk[b+2]) << 16) | (uint(blk[b+3]) << 24);
        }
        ushort d_bits = ushort(blk[108]) | (ushort(blk[109]) << 8);
        d_f16[idx] = as_type<half>(d_bits);
    """,
)


def repack_q3k_aligned(raw_u8: mx.array, m: int, k: int) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    """Repack raw GGUF Q3_K `[M, K//256, 110]` uint8 -> 4-byte-aligned `(hm_u32, qs_u32, sc_u32, d_f16)`."""
    nb = k // 256
    total = m * nb
    tg = 256
    grid = ((total + tg - 1) // tg) * tg
    return _KERNEL_REPACK_Q3K(
        inputs=[raw_u8],
        template=[("M", m), ("NB", nb)],
        grid=(grid, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(m, nb, 8), (m, nb, 16), (m, nb, 3), (m, nb)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.float16],
    )


# Fast Q3_K Metal GEMV (exact dequantize_row_q3_K!):
# Each simdgroup (32 threads) computes 2 output rows (lane 0..15 -> sub-blocks 0..15 of 16 elements?
# Even better: 32 lanes handle 16 elements x 2 half-blocks -> 8 elems per lane per 256-block!):
# Specifically: lane l in 0..31 handles:
#   - hmask byte l (all 8 bits = 8 elements at positions l, l+32, l+64, l+96, l+128, l+160, l+192, l+224!)
#   - qs byte l (first 128 elems: shifts 0,2,4,6 -> pos l, l+32, l+64, l+96!)
#   - qs byte 32+l (second 128 elems: shifts 0,2,4,6 -> pos 128+l, 160+l, 192+l, 224+l!)
# Look how clean & 100% coalesced that is!!
#   - Every lane l reads hm[l] (1 byte, 32 contiguous bytes across warp!), qs[l] (32 contiguous bytes!), qs[32+l] (32 contiguous bytes!)
#   - Sub-block index for position (n_half*128 + j*32 + l) is: is_idx = n_half*8 + j*2 + (l >> 4)!
_KERNEL_Q3K_GEMV = mx.fast.metal_kernel(
    name="loyal_q3k_gemv",
    input_names=["hm_u32", "qs_u32", "sc_u32", "d_f16", "x_f32"],
    output_names=["out"],
    source="""
        // Each simdgroup (32 threads) computes 1 output row per grid-x simdgroup; grid.y = N_TOK.
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint row  = threadgroup_position_in_grid.x * nsg + sg;
        uint tok  = threadgroup_position_in_grid.y;
        if (row >= (uint)M) return;

        uint sub = lane >> 4; // 0 for lanes 0..15, 1 for lanes 16..31
        device const float* x_row = x_f32 + (ulong)tok * (ulong)(NB * 256);
        ulong row_blk0 = (ulong)row * (ulong)NB;

        float acc = 0.0f;
        const uint kmask1 = 0x03030303u;
        const uint kmask2 = 0x0f0f0f0fu;

        for (uint ib = 0u; ib < (uint)NB; ++ib) {
            ulong bidx = row_blk0 + (ulong)ib;
            device const uchar* hm = (device const uchar*)(hm_u32 + bidx * 8ul);
            device const uchar* qs = (device const uchar*)(qs_u32 + bidx * 16ul);
            device const uint*  sc = sc_u32 + bidx * 3ul;

            uint a0 = sc[0], a1 = sc[1], tmp = sc[2];
            uint u0 = (a0 & kmask2) | (((tmp >> 0u) & kmask1) << 4u);
            uint u1 = (a1 & kmask2) | (((tmp >> 2u) & kmask1) << 4u);
            uint u2 = ((a0 >> 4u) & kmask2) | (((tmp >> 4u) & kmask1) << 4u);
            uint u3 = ((a1 >> 4u) & kmask2) | (((tmp >> 6u) & kmask1) << 4u);

            // Extract 8 scales for this lane's half (sub=0 -> even bytes of u0..u3, sub=1 -> odd bytes!)
            uint s_sh = sub * 8u;
            float sc0 = float(int((u0 >> (s_sh +  0u)) & 0xFFu) - 32);
            float sc1 = float(int((u0 >> (s_sh + 16u)) & 0xFFu) - 32);
            float sc2 = float(int((u1 >> (s_sh +  0u)) & 0xFFu) - 32);
            float sc3 = float(int((u1 >> (s_sh + 16u)) & 0xFFu) - 32);
            float sc4 = float(int((u2 >> (s_sh +  0u)) & 0xFFu) - 32);
            float sc5 = float(int((u2 >> (s_sh + 16u)) & 0xFFu) - 32);
            float sc6 = float(int((u3 >> (s_sh +  0u)) & 0xFFu) - 32);
            float sc7 = float(int((u3 >> (s_sh + 16u)) & 0xFFu) - 32);

            uchar h = hm[lane];
            uchar q0 = qs[lane];
            uchar q1 = qs[32u + lane];

            device const float* xb = x_row + (ulong)ib * 256ul + (ulong)lane;
            float s = 0.0f;
            s = fma(sc0 * float(int((q0 >> 0u) & 3u) - ((h &   1u) ? 0 : 4)), xb[  0u], s);
            s = fma(sc1 * float(int((q0 >> 2u) & 3u) - ((h &   2u) ? 0 : 4)), xb[ 32u], s);
            s = fma(sc2 * float(int((q0 >> 4u) & 3u) - ((h &   4u) ? 0 : 4)), xb[ 64u], s);
            s = fma(sc3 * float(int((q0 >> 6u) & 3u) - ((h &   8u) ? 0 : 4)), xb[ 96u], s);
            s = fma(sc4 * float(int((q1 >> 0u) & 3u) - ((h &  16u) ? 0 : 4)), xb[128u], s);
            s = fma(sc5 * float(int((q1 >> 2u) & 3u) - ((h &  32u) ? 0 : 4)), xb[160u], s);
            s = fma(sc6 * float(int((q1 >> 4u) & 3u) - ((h &  64u) ? 0 : 4)), xb[192u], s);
            s = fma(sc7 * float(int((q1 >> 6u) & 3u) - ((h & 128u) ? 0 : 4)), xb[224u], s);

            acc = fma(float(d_f16[bidx]), s, acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            out[(ulong)tok * (ulong)M + (ulong)row] = acc;
        }
    """,
)

_KERNEL_Q3K_SHORTLIST_GEMV = mx.fast.metal_kernel(
    name="loyal_q3k_shortlist_gemv",
    input_names=["hm_u32", "qs_u32", "sc_u32", "d_f16", "x_f32", "tile_ids"],
    output_names=["out"],
    source="""
        // Shortlist Q3_K LM-head GEMV over 16-row tile IDs (`tile_ids[M_TILES]` uint32).
        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg   = tid >> 5;
        uint nsg  = threads_per_threadgroup.x >> 5;
        uint out_row = threadgroup_position_in_grid.x * nsg + sg;
        uint tok  = threadgroup_position_in_grid.y;
        uint m_out = (uint)tile_ids_shape[0] * 16u;
        if (out_row >= m_out) return;

        uint tile_id = tile_ids[out_row >> 4];
        uint row = tile_id * 16u + (out_row & 15u);
        if (row >= (uint)VOCAB) {
            if (lane == 0u) out[(ulong)tok * (ulong)m_out + (ulong)out_row] = -1e9f;
            return;
        }

        uint sub = lane >> 4;
        device const float* x_row = x_f32 + (ulong)tok * (ulong)(NB * 256);
        ulong row_blk0 = (ulong)row * (ulong)NB;

        float acc = 0.0f;
        const uint kmask1 = 0x03030303u;
        const uint kmask2 = 0x0f0f0f0fu;

        for (uint ib = 0u; ib < (uint)NB; ++ib) {
            ulong bidx = row_blk0 + (ulong)ib;
            device const uchar* hm = (device const uchar*)(hm_u32 + bidx * 8ul);
            device const uchar* qs = (device const uchar*)(qs_u32 + bidx * 16ul);
            device const uint*  sc = sc_u32 + bidx * 3ul;

            uint a0 = sc[0], a1 = sc[1], tmp = sc[2];
            uint u0 = (a0 & kmask2) | (((tmp >> 0u) & kmask1) << 4u);
            uint u1 = (a1 & kmask2) | (((tmp >> 2u) & kmask1) << 4u);
            uint u2 = ((a0 >> 4u) & kmask2) | (((tmp >> 4u) & kmask1) << 4u);
            uint u3 = ((a1 >> 4u) & kmask2) | (((tmp >> 6u) & kmask1) << 4u);

            uint s_sh = sub * 8u;
            float sc0 = float(int((u0 >> (s_sh +  0u)) & 0xFFu) - 32);
            float sc1 = float(int((u0 >> (s_sh + 16u)) & 0xFFu) - 32);
            float sc2 = float(int((u1 >> (s_sh +  0u)) & 0xFFu) - 32);
            float sc3 = float(int((u1 >> (s_sh + 16u)) & 0xFFu) - 32);
            float sc4 = float(int((u2 >> (s_sh +  0u)) & 0xFFu) - 32);
            float sc5 = float(int((u2 >> (s_sh + 16u)) & 0xFFu) - 32);
            float sc6 = float(int((u3 >> (s_sh +  0u)) & 0xFFu) - 32);
            float sc7 = float(int((u3 >> (s_sh + 16u)) & 0xFFu) - 32);

            uchar h = hm[lane];
            uchar q0 = qs[lane];
            uchar q1 = qs[32u + lane];

            device const float* xb = x_row + (ulong)ib * 256ul + (ulong)lane;
            float s = 0.0f;
            s = fma(sc0 * float(int((q0 >> 0u) & 3u) - ((h &   1u) ? 0 : 4)), xb[  0u], s);
            s = fma(sc1 * float(int((q0 >> 2u) & 3u) - ((h &   2u) ? 0 : 4)), xb[ 32u], s);
            s = fma(sc2 * float(int((q0 >> 4u) & 3u) - ((h &   4u) ? 0 : 4)), xb[ 64u], s);
            s = fma(sc3 * float(int((q0 >> 6u) & 3u) - ((h &   8u) ? 0 : 4)), xb[ 96u], s);
            s = fma(sc4 * float(int((q1 >> 0u) & 3u) - ((h &  16u) ? 0 : 4)), xb[128u], s);
            s = fma(sc5 * float(int((q1 >> 2u) & 3u) - ((h &  32u) ? 0 : 4)), xb[160u], s);
            s = fma(sc6 * float(int((q1 >> 4u) & 3u) - ((h &  64u) ? 0 : 4)), xb[192u], s);
            s = fma(sc7 * float(int((q1 >> 6u) & 3u) - ((h & 128u) ? 0 : 4)), xb[224u], s);

            acc = fma(float(d_f16[bidx]), s, acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            out[(ulong)tok * (ulong)m_out + (ulong)out_row] = acc;
        }
    """,
)


def q3k_lm_head_gemv(
    x: mx.array,
    hm_u32: mx.array,
    qs_u32: mx.array,
    sc_u32: mx.array,
    d_f16: mx.array,
    *,
    tile_ids: Optional[mx.array] = None,
    nsg: int = 4,
) -> mx.array:
    """Bit-exact GGUF Q3_K LM-head GEMV (`[..., 5120] -> [..., vocab]`, fp32 logits)."""
    orig_shape = x.shape
    k = orig_shape[-1]
    n_tok = int(x.size // k)
    vocab = hm_u32.shape[0]
    nb = hm_u32.shape[1]
    x_f32 = x.reshape(n_tok, k).astype(mx.float32)

    if tile_ids is not None:
        m_tiles = int(tile_ids.size)
        m_out = m_tiles * 16
        grid_x = ((m_out + nsg - 1) // nsg) * (nsg * 32)
        out = _KERNEL_Q3K_SHORTLIST_GEMV(
            inputs=[hm_u32, qs_u32, sc_u32, d_f16, x_f32, tile_ids.astype(mx.uint32)],
            template=[("VOCAB", vocab), ("NB", nb)],
            grid=(grid_x, n_tok, 1),
            threadgroup=(nsg * 32, 1, 1),
            output_shapes=[(n_tok, m_out)],
            output_dtypes=[mx.float32],
        )[0]
        return out.reshape(*orig_shape[:-1], m_out)

    grid_x = ((vocab + nsg - 1) // nsg) * (nsg * 32)
    out = _KERNEL_Q3K_GEMV(
        inputs=[hm_u32, qs_u32, sc_u32, d_f16, x_f32],
        template=[("M", vocab), ("NB", nb)],
        grid=(grid_x, n_tok, 1),
        threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(n_tok, vocab)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(*orig_shape[:-1], vocab)
