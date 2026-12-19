"""Apple Silicon Metal Coastline 2.00 / 3.00 bpw GEMV, Small-Batch GEMM & Indexed MoE Kernels for Qwen4-35B-A3B.

Implements:
  1. Rung 0 Raw GEMV (`cquant_gemv_raw`): direct `[mt*kt, 64/96]` uint8 tile16x16 GEMV
  2. Rung 1 Zero-Bloat Lane-Disjoint SoA GEMV (`cquant_gemv_soa`) with 3 LUT hierarchy variants:
       - `l1_8k`        (K_L1_8K: 8 KB FP16 LUT in L1/constant, 0 B TG SRAM)
       - `tg_32k_4bank` (K_TG_32K_4Bank: 4-way bank-replicated 32 KB TG SRAM)
       - `paired`       (K_Paired_64K for 2.00 bpw / K_Paired_128K for 3.00 bpw: half2 LUT)
     plus configurable `split_k in {1, 2, 4}` and `m_tiles_per_tg in {1, 2}`
  3. Rung 2 Single-Launch Indexed MoE Pipeline:
       - `fused_moe_router_topk8`: [256 x 2048] BF16 GEMV + softmax + top-8 + normalize in 1 TG
       - `cquant_moe_indexed_gate_up_soa`: 1 Metal launch for all 8 active experts x (gate, up)
       - `cquant_moe_indexed_down_reduce_soa`: Variant A (1-TG-per-16-rows looping 8 experts in regs)
       - `cquant_moe_indexed_down_2d_soa`: Variant B (2D (128, 8) grid + weighted sum)
  4. Rung 4 Small-Batch (`2 <= B <= 8`) weight-stationary SoA GEMM & fast dense prefill unpack
"""

from __future__ import annotations

import functools
import math
from typing import Dict, Optional, Tuple

import mlx.core as mx

from coastline_mlx._device import resolve_g13_bool_flag
from coastline_mlx.qwen4.basis import _FWHT_POW2_HEADER
from coastline_mlx.qwen4.decode import unpack_cquant_to_dense_mlx, unpack_soa_to_dense_mlx
from coastline_mlx.qwen4.prefill_mma import (
    cquant_prefill_mma_soa,
    qwen4_fused_prefill_mma_enabled,
)

_FP16_SAFE_MAX: float = 65280.0


def qwen4_fp16_prefill_enabled() -> bool:
    """Return True when native FP16 dense prefill matmuls should be used (`COASTLINE_QWEN4_FP16_PREFILL`; auto: True on Apple G13, False on M2+)."""
    return resolve_g13_bool_flag("COASTLINE_QWEN4_FP16_PREFILL")


def qwen4_verify_moe_4row_enabled() -> bool:
    """Return True when `COASTLINE_QWEN4_VERIFY_MOE_4ROW` is enabled (opt-in 4-row weight reuse in `B=2..8` MoE verify; default False on G13)."""
    return resolve_g13_bool_flag("COASTLINE_QWEN4_VERIFY_MOE_4ROW", default_on_g13=False)


def qwen4_hc_small_b_enabled() -> bool:
    """Return True when `COASTLINE_QWEN4_HC_SMALL_B` is enabled (fused `B=2..8` HyperConnection kernels; auto -> True on G13)."""
    return resolve_g13_bool_flag("COASTLINE_QWEN4_HC_SMALL_B", default_on_g13=True)


def qwen4_hc_prefill_fused_enabled() -> bool:
    """Return True when `COASTLINE_QWEN4_HC_PREFILL_FUSED` is enabled (fused prefill HC + double-inject; default `'1'`)."""
    return resolve_g13_bool_flag(
        "COASTLINE_QWEN4_HC_PREFILL_FUSED",
        default_on_g13=True,
        detector=lambda: True,
    )


def qwen4_fused_lm_head_argmax_enabled() -> bool:
    """Wave 4 (K1): Opt-in `COASTLINE_QWEN4_FUSED_LM_HEAD_ARGMAX=1` (default `'0'` on G13: unfused trellis LM head + `parallel_argmax_top2` is +41.9% faster at B=1 and +9.1% faster at B=8)."""
    return resolve_g13_bool_flag(
        "COASTLINE_QWEN4_FUSED_LM_HEAD_ARGMAX",
        default_on_g13=False,
    )


def qwen4_smallb_1acc_enabled() -> bool:
    """Wave 4 (K7): Return True when `COASTLINE_QWEN4_SMALLB_1ACC=1` (benchmark-gated 1-acc/SG Apple7 small-B GEMM; default `'0'`)."""
    return resolve_g13_bool_flag(
        "COASTLINE_QWEN4_SMALLB_1ACC",
        default_on_g13=False,
    )


def verify_fp32_parity_enabled() -> bool:
    """Wave 4 (K7): Return True when `COASTLINE_VERIFY_FP32_PARITY=1` (pure-FP32 `l_tile=4` non-MMA dense GEMM bit-exact with `L=1`; default `'0'`)."""
    return resolve_g13_bool_flag(
        "COASTLINE_VERIFY_FP32_PARITY",
        default_on_g13=False,
    )


def _safe_fp16_cast(x: mx.array) -> mx.array:
    """Cast `x` safely to `mx.float16`, clamping to `[-65280, 65280]` (exact in BF16/FP16/FP32) to prevent Inf/NaN."""
    if x.dtype == mx.float16:
        return x
    return mx.clip(x, -_FP16_SAFE_MAX, _FP16_SAFE_MAX).astype(mx.float16)


# ==============================================================================
# 0. Paired Half2 LUT Builders (2.00 bpw -> 16384 x half2 = 64 KB; 3.00 bpw -> 32768 x half2 = 128 KB)
# ==============================================================================

_IDX14_PAIR: Optional[Tuple[mx.array, mx.array]] = None
_IDX15_PAIR: Optional[Tuple[mx.array, mx.array]] = None


def build_paired_lut_200(lut_fp16: mx.array) -> mx.array:
    """Build `[..., 16384, 2]` FP16 paired LUT for 2.00 bpw (64 KB per LUT)."""
    global _IDX14_PAIR
    if _IDX14_PAIR is None:
        idx = mx.arange(16384, dtype=mx.uint32)
        _IDX14_PAIR = ((idx >> 2) & 0xFFF, idx & 0xFFF)
    i0, i1 = _IDX14_PAIR
    lut_h = lut_fp16 if lut_fp16.dtype == mx.float16 else lut_fp16.astype(mx.float16)
    return mx.stack([lut_h[..., i0], lut_h[..., i1]], axis=-1)


def build_paired_lut_300(lut_fp16: mx.array) -> mx.array:
    """Build `[..., 32768, 2]` FP16 paired LUT for 3.00 bpw (128 KB per LUT)."""
    global _IDX15_PAIR
    if _IDX15_PAIR is None:
        idx = mx.arange(32768, dtype=mx.uint32)
        _IDX15_PAIR = ((idx >> 3) & 0xFFF, idx & 0xFFF)
    i0, i1 = _IDX15_PAIR
    lut_h = lut_fp16 if lut_fp16.dtype == mx.float16 else lut_fp16.astype(mx.float16)
    return mx.stack([lut_h[..., i0], lut_h[..., i1]], axis=-1)


# ==============================================================================
# 1. Rung 0 Raw Tile16x16 GEMV (2.00 & 3.00 bpw, B = 1..8)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_gemv_raw_kernel(bpw_int: int):
    """Exact raw `[mt*kt, 64/96]` uint8 GEMV for B >= 1 (1 SIMD-group per 16 rows)."""
    if bpw_int == 200:
        bpb = 64
        decode_step = r"""
            ulong pbase = ulong(seq_idx) * 64ul + ulong(lane) * 2ul;
            uint u16 = (uint(packed[pbase]) << 8) | uint(packed[pbase + 1ul]);
            uint u16_prev = metal::simd_shuffle(u16, ushort((lane + 31u) & 31u));
            uint w26 = ((u16_prev & 0x3FFu) << 16) | u16;
            float w0 = float(lut[(w26 >> 14) & 0xFFFu]);
            float w1 = float(lut[(w26 >> 12) & 0xFFFu]);
            float w2 = float(lut[(w26 >> 10) & 0xFFFu]);
            float w3 = float(lut[(w26 >>  8) & 0xFFFu]);
            float w4 = float(lut[(w26 >>  6) & 0xFFFu]);
            float w5 = float(lut[(w26 >>  4) & 0xFFFu]);
            float w6 = float(lut[(w26 >>  2) & 0xFFFu]);
            float w7 = float(lut[ w26        & 0xFFFu]);
        """
    elif bpw_int == 300:
        bpb = 96
        decode_step = r"""
            ulong pbase = ulong(seq_idx) * 96ul + ulong(lane) * 3ul;
            uint u24 = (uint(packed[pbase]) << 16) | (uint(packed[pbase + 1ul]) << 8) | uint(packed[pbase + 2ul]);
            uint u24_prev = metal::simd_shuffle(u24, ushort((lane + 31u) & 31u));
            ulong w33 = (ulong(u24_prev & 0x1FFu) << 24) | ulong(u24);
            float w0 = float(lut[(w33 >> 21) & 0xFFFul]);
            float w1 = float(lut[(w33 >> 18) & 0xFFFul]);
            float w2 = float(lut[(w33 >> 15) & 0xFFFul]);
            float w3 = float(lut[(w33 >> 12) & 0xFFFul]);
            float w4 = float(lut[(w33 >>  9) & 0xFFFul]);
            float w5 = float(lut[(w33 >>  6) & 0xFFFul]);
            float w6 = float(lut[(w33 >>  3) & 0xFFFul]);
            float w7 = float(lut[ w33        & 0xFFFul]);
        """
    else:
        raise ValueError(f"Unsupported bpw_int={bpw_int}")

    source = f"""
        uint lane = thread_position_in_threadgroup.x; // 0..31
        uint m_tile = threadgroup_position_in_grid.x;
        uint b_idx = threadgroup_position_in_grid.y;
        uint n_cols = uint(x_shape[1]);
        uint kt = n_cols >> 4;
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;

        const device float* x_row = x + ulong(b_idx) * ulong(n_cols);
        float acc = 0.0f;
        uint seq_base = m_tile * kt;
        for (uint k_t = 0u; k_t < kt; ++k_t) {{
            uint seq_idx = seq_base + k_t;
            {decode_step}
            uint col0 = k_t * 16u + local_c0;
            float4 xv0 = *reinterpret_cast<const device float4*>(x_row + col0);
            float4 xv1 = *reinterpret_cast<const device float4*>(x_row + col0 + 4u);
            acc = metal::fma(w0, xv0.x, acc);
            acc = metal::fma(w1, xv0.y, acc);
            acc = metal::fma(w2, xv0.z, acc);
            acc = metal::fma(w3, xv0.w, acc);
            acc = metal::fma(w4, xv1.x, acc);
            acc = metal::fma(w5, xv1.y, acc);
            acc = metal::fma(w6, xv1.z, acc);
            acc = metal::fma(w7, xv1.w, acc);
        }}
        acc += metal::simd_shuffle_xor(acc, ushort(1));
        if ((lane & 1u) == 0u) {{
            uint row = m_tile * 16u + local_r;
            uint m_rows = uint(row_alpha_shape[0]);
            out[ulong(b_idx) * ulong(m_rows) + ulong(row)] = acc * float(row_alpha[row]);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_gemv_raw_{bpw_int}",
        input_names=["x", "packed", "lut", "row_alpha"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_gemv_raw(
    x_rot: mx.array,
    packed: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
) -> mx.array:
    """Raw `[mt*kt, 64/96]` uint8 GEMV returning FP32 `(*batch, m)`."""
    orig_shape = x_rot.shape
    b = x_rot.size // n
    x2 = x_rot.reshape(b, n).astype(mx.float32)
    lut_h = lut if lut.dtype == mx.float16 else lut.astype(mx.float16)
    ra_h = row_alpha if row_alpha.dtype == mx.float16 else row_alpha.astype(mx.float16)
    bpw_int = int(round(float(bpw) * 100))
    k = _get_gemv_raw_kernel(bpw_int)
    out = k(
        inputs=[x2, packed, lut_h, ra_h],
        grid=((m // 16) * 32, b, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b, m)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(*orig_shape[:-1], m)


# ==============================================================================
# 2. Rung 1 Zero-Bloat Lane-Disjoint SoA GEMV (L1-8K / TG-32K-4Bank / Paired-Half2 + Split-K)
# ==============================================================================


def _soa_tile_fma_snippet(bpw_int: int, lut_mode: str, u_expr: str, col_expr: str) -> str:
    """Generate MSL snippet to decode 1 tile (8 weights/lane) from `u_expr` and FMA with `x_row + col_expr`."""
    if bpw_int == 200:
        if lut_mode == "tg8k":
            return f"""{{
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                uint _w26 = ((_up & 0x3FFu) << 16) | _u;
                float4 _xv0 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}));
                float4 _xv1 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}) + 4u);
                acc0 = metal::fma(float2(float(tg_lut[(_w26 >> 14) & 0xFFFu]), float(tg_lut[(_w26 >> 12) & 0xFFFu])), _xv0.xy, acc0);
                acc1 = metal::fma(float2(float(tg_lut[(_w26 >> 10) & 0xFFFu]), float(tg_lut[(_w26 >>  8) & 0xFFFu])), _xv0.zw, acc1);
                acc0 = metal::fma(float2(float(tg_lut[(_w26 >>  6) & 0xFFFu]), float(tg_lut[(_w26 >>  4) & 0xFFFu])), _xv1.xy, acc0);
                acc1 = metal::fma(float2(float(tg_lut[(_w26 >>  2) & 0xFFFu]), float(tg_lut[ _w26        & 0xFFFu])), _xv1.zw, acc1);
            }}"""
        if lut_mode == "paired":
            return f"""{{
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                uint _w26 = ((_up & 0x3FFu) << 16) | _u;
                const device half2* _plut = reinterpret_cast<const device half2*>(lut);
                float4 _xv0 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}));
                float4 _xv1 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}) + 4u);
                acc0 = metal::fma(float2(_plut[(_w26 >> 12) & 0x3FFFu]), _xv0.xy, acc0);
                acc1 = metal::fma(float2(_plut[(_w26 >>  8) & 0x3FFFu]), _xv0.zw, acc1);
                acc0 = metal::fma(float2(_plut[(_w26 >>  4) & 0x3FFFu]), _xv1.xy, acc0);
                acc1 = metal::fma(float2(_plut[ _w26        & 0x3FFFu]), _xv1.zw, acc1);
            }}"""
        lut_ref = "tg_lut[bank]" if lut_mode == "tg_32k_4bank" else "lut"
        return f"""{{
            uint _u = ({u_expr});
            uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
            uint _w26 = ((_up & 0x3FFu) << 16) | _u;
            float4 _xv0 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}));
            float4 _xv1 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}) + 4u);
            acc = metal::fma(float({lut_ref}[(_w26 >> 14) & 0xFFFu]), _xv0.x, acc);
            acc = metal::fma(float({lut_ref}[(_w26 >> 12) & 0xFFFu]), _xv0.y, acc);
            acc = metal::fma(float({lut_ref}[(_w26 >> 10) & 0xFFFu]), _xv0.z, acc);
            acc = metal::fma(float({lut_ref}[(_w26 >>  8) & 0xFFFu]), _xv0.w, acc);
            acc = metal::fma(float({lut_ref}[(_w26 >>  6) & 0xFFFu]), _xv1.x, acc);
            acc = metal::fma(float({lut_ref}[(_w26 >>  4) & 0xFFFu]), _xv1.y, acc);
            acc = metal::fma(float({lut_ref}[(_w26 >>  2) & 0xFFFu]), _xv1.z, acc);
            acc = metal::fma(float({lut_ref}[ _w26        & 0xFFFu]), _xv1.w, acc);
        }}"""
    elif bpw_int == 300:
        if lut_mode == "tg8k":
            return f"""{{
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                float4 _xv0 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}));
                float4 _xv1 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}) + 4u);
                acc0 = metal::fma(float2(float(tg_lut[((_up & 0x1FFu) << 3) | (_u >> 21)]),
                                         float(tg_lut[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)])), _xv0.xy, acc0);
                acc1 = metal::fma(float2(float(tg_lut[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)]),
                                         float(tg_lut[(_u >> 12) & 0xFFFu])), _xv0.zw, acc1);
                acc0 = metal::fma(float2(float(tg_lut[(_u >>  9) & 0xFFFu]),
                                         float(tg_lut[(_u >>  6) & 0xFFFu])), _xv1.xy, acc0);
                acc1 = metal::fma(float2(float(tg_lut[(_u >>  3) & 0xFFFu]),
                                         float(tg_lut[ _u        & 0xFFFu])), _xv1.zw, acc1);
            }}"""
        if lut_mode == "paired":
            return f"""{{
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                const device half2* _plut = reinterpret_cast<const device half2*>(lut);
                float4 _xv0 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}));
                float4 _xv1 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}) + 4u);
                uint _p0 = ((_up & 0x1FFu) << 6) | (_u >> 18);
                uint _p1 = ((_up & 0x7u) << 12) | ((_u >> 12) & 0xFFFu);
                uint _p2 = (_u >> 6) & 0x7FFFu;
                uint _p3 = _u & 0x7FFFu;
                acc0 = metal::fma(float2(_plut[_p0]), _xv0.xy, acc0);
                acc1 = metal::fma(float2(_plut[_p1]), _xv0.zw, acc1);
                acc0 = metal::fma(float2(_plut[_p2]), _xv1.xy, acc0);
                acc1 = metal::fma(float2(_plut[_p3]), _xv1.zw, acc1);
            }}"""
        lut_ref = "tg_lut[bank]" if lut_mode == "tg_32k_4bank" else "lut"
        return f"""{{
            uint _u = ({u_expr});
            uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
            float4 _xv0 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}));
            float4 _xv1 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}) + 4u);
            acc = metal::fma(float({lut_ref}[((_up & 0x1FFu) << 3) | (_u >> 21)]), _xv0.x, acc);
            acc = metal::fma(float({lut_ref}[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)]), _xv0.y, acc);
            acc = metal::fma(float({lut_ref}[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)]), _xv0.z, acc);
            acc = metal::fma(float({lut_ref}[(_u >> 12) & 0xFFFu]), _xv0.w, acc);
            acc = metal::fma(float({lut_ref}[(_u >>  9) & 0xFFFu]), _xv1.x, acc);
            acc = metal::fma(float({lut_ref}[(_u >>  6) & 0xFFFu]), _xv1.y, acc);
            acc = metal::fma(float({lut_ref}[(_u >>  3) & 0xFFFu]), _xv1.z, acc);
            acc = metal::fma(float({lut_ref}[ _u        & 0xFFFu]), _xv1.w, acc);
        }}"""
    raise ValueError(f"Unsupported bpw_int={bpw_int}")


@functools.lru_cache(maxsize=None)
def _get_gemv_soa_kernel(bpw_int: int, lut_mode: str, split_k: int, num_sg: int, mt_per_sg: int = 1, pack6: bool = False):
    """Coalesced lane-disjoint SoA GEMV kernel (`l1_8k` / `tg_32k_4bank` / `paired`, `split_k`, `num_sg`, `mt_per_sg`).

    - `num_sg` SIMD-groups per TG: each SG handles `mt_per_sg` distinct M-tiles (`num_sg * mt_per_sg * 16` rows per TG)
      so there is ZERO inter-SG reduction barrier and TG LUT load is amortized over `mt_per_sg` M-tiles!
    - `split_k > 1`: `threadgroup_position_in_grid.y` splits K-superblocks into `split_k` partitions.
    """
    assert lut_mode in ("l1_8k", "tg_32k_4bank", "paired", "tg8k")
    assert split_k in (1, 2, 4)
    assert num_sg in (1, 2, 4, 8)
    assert mt_per_sg in (1, 2, 4)

    tg_setup = ""
    if lut_mode == "tg8k":
        n_threads = num_sg * 32
        tg_setup = f"""
        threadgroup uint4 tg_lut_u4[512];
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_lut_u4);
        const device uint4* lut_v4 = reinterpret_cast<const device uint4*>(lut);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) {{
            tg_lut_u4[idx] = lut_v4[idx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
    elif lut_mode == "tg_32k_4bank":
        n_threads = num_sg * 32
        tg_setup = f"""
        threadgroup half tg_lut[4][4096];
        for (uint idx = tid; idx < 4096u; idx += {n_threads}u) {{
            half lv = lut[idx];
            tg_lut[0][idx] = lv;
            tg_lut[1][idx] = lv;
            tg_lut[2][idx] = lv;
            tg_lut[3][idx] = lv;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint bank = lane & 3u;
        """

    if bpw_int == 200 and lut_mode == "tg8k":
        def _t200_up(u_expr: str, up_expr: str, col_expr: str) -> str:
            return f"""{{
                uint _w26 = ((({up_expr}) & 0x3FFu) << 16) | ({u_expr});
                float4 _xv0 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}));
                float4 _xv1 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}) + 4u);
                acc0 = metal::fma(float2(float(tg_lut[(_w26 >> 14) & 0xFFFu]), float(tg_lut[(_w26 >> 12) & 0xFFFu])), _xv0.xy, acc0);
                acc1 = metal::fma(float2(float(tg_lut[(_w26 >> 10) & 0xFFFu]), float(tg_lut[(_w26 >>  8) & 0xFFFu])), _xv0.zw, acc1);
                acc0 = metal::fma(float2(float(tg_lut[(_w26 >>  6) & 0xFFFu]), float(tg_lut[(_w26 >>  4) & 0xFFFu])), _xv1.xy, acc0);
                acc1 = metal::fma(float2(float(tg_lut[(_w26 >>  2) & 0xFFFu]), float(tg_lut[ _w26        & 0xFFFu])), _xv1.zw, acc1);
            }}"""
        inner_body = f"""
            ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 2ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint k0 = kb * 256u + local_c0;
            uint _p0 = metal::simd_shuffle(c0.x, ushort(prev_lane));
            uint _p1 = metal::simd_shuffle(c0.y, ushort(prev_lane));
            uint _p2 = metal::simd_shuffle(c0.z, ushort(prev_lane));
            uint _p3 = metal::simd_shuffle(c0.w, ushort(prev_lane));
            uint _p4 = metal::simd_shuffle(c1.x, ushort(prev_lane));
            uint _p5 = metal::simd_shuffle(c1.y, ushort(prev_lane));
            uint _p6 = metal::simd_shuffle(c1.z, ushort(prev_lane));
            uint _p7 = metal::simd_shuffle(c1.w, ushort(prev_lane));
            {_t200_up("c0.x >> 16",     "_p0 >> 16", "k0 +   0u")}
            {_t200_up("c0.x & 0xFFFFu", "_p0",       "k0 +  16u")}
            {_t200_up("c0.y >> 16",     "_p1 >> 16", "k0 +  32u")}
            {_t200_up("c0.y & 0xFFFFu", "_p1",       "k0 +  48u")}
            {_t200_up("c0.z >> 16",     "_p2 >> 16", "k0 +  64u")}
            {_t200_up("c0.z & 0xFFFFu", "_p2",       "k0 +  80u")}
            {_t200_up("c0.w >> 16",     "_p3 >> 16", "k0 +  96u")}
            {_t200_up("c0.w & 0xFFFFu", "_p3",       "k0 + 112u")}
            {_t200_up("c1.x >> 16",     "_p4 >> 16", "k0 + 128u")}
            {_t200_up("c1.x & 0xFFFFu", "_p4",       "k0 + 144u")}
            {_t200_up("c1.y >> 16",     "_p5 >> 16", "k0 + 160u")}
            {_t200_up("c1.y & 0xFFFFu", "_p5",       "k0 + 176u")}
            {_t200_up("c1.z >> 16",     "_p6 >> 16", "k0 + 192u")}
            {_t200_up("c1.z & 0xFFFFu", "_p6",       "k0 + 208u")}
            {_t200_up("c1.w >> 16",     "_p7 >> 16", "k0 + 224u")}
            {_t200_up("c1.w & 0xFFFFu", "_p7",       "k0 + 240u")}
        """
    elif bpw_int == 200:
        inner_body = f"""
            ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 2ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint k0 = kb * 256u + local_c0;
            {_soa_tile_fma_snippet(200, lut_mode, "c0.x >> 16",      "k0 +   0u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.x & 0xFFFFu",  "k0 +  16u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.y >> 16",      "k0 +  32u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.y & 0xFFFFu",  "k0 +  48u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.z >> 16",      "k0 +  64u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.z & 0xFFFFu",  "k0 +  80u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.w >> 16",      "k0 +  96u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.w & 0xFFFFu",  "k0 + 112u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.x >> 16",      "k0 + 128u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.x & 0xFFFFu",  "k0 + 144u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.y >> 16",      "k0 + 160u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.y & 0xFFFFu",  "k0 + 176u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.z >> 16",      "k0 + 192u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.z & 0xFFFFu",  "k0 + 208u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.w >> 16",      "k0 + 224u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.w & 0xFFFFu",  "k0 + 240u")}
        """
    elif lut_mode == "tg8k" and pack6:
        def _t300_up(u_expr: str, up_expr: str, col_expr: str) -> str:
            return f"""{{
                uint _u = ({u_expr});
                uint _up = ({up_expr});
                float4 _xv0 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}));
                float4 _xv1 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}) + 4u);
                acc0 = metal::fma(float2(float(tg_lut[((_up & 0x1FFu) << 3) | (_u >> 21)]),
                                         float(tg_lut[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)])), _xv0.xy, acc0);
                acc1 = metal::fma(float2(float(tg_lut[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)]),
                                         float(tg_lut[(_u >> 12) & 0xFFFu])), _xv0.zw, acc1);
                acc0 = metal::fma(float2(float(tg_lut[(_u >>  9) & 0xFFFu]),
                                         float(tg_lut[(_u >>  6) & 0xFFFu])), _xv1.xy, acc0);
                acc1 = metal::fma(float2(float(tg_lut[(_u >>  3) & 0xFFFu]),
                                         float(tg_lut[ _u        & 0xFFFu])), _xv1.zw, acc1);
            }}"""
        inner_body = f"""
            ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint4 c2 = p4[64];
            uint k0 = kb * 256u + local_c0;
            // Packed 3x9-bit prev-lane shuffles upfront: 6 shuffles per 256-col superblock instead of 16 (bit-exact!)
            uint _p0 = metal::simd_shuffle(((c0.x >> 8) & 0x1FFu) | (((c0.y >> 16) & 0x1FFu) << 9) | ((((c0.y & 1u) << 8) | (c0.z >> 24)) << 18), ushort(prev_lane));
            uint _p1 = metal::simd_shuffle((c0.z & 0x1FFu) | (((c0.w >> 8) & 0x1FFu) << 9) | (((c1.x >> 16) & 0x1FFu) << 18), ushort(prev_lane));
            uint _p2 = metal::simd_shuffle((((c1.x & 1u) << 8) | (c1.y >> 24)) | ((c1.y & 0x1FFu) << 9) | (((c1.z >> 8) & 0x1FFu) << 18), ushort(prev_lane));
            uint _p3 = metal::simd_shuffle(((c1.w >> 16) & 0x1FFu) | ((((c1.w & 1u) << 8) | (c2.x >> 24)) << 9) | ((c2.x & 0x1FFu) << 18), ushort(prev_lane));
            uint _p4 = metal::simd_shuffle(((c2.y >> 8) & 0x1FFu) | (((c2.z >> 16) & 0x1FFu) << 9) | ((((c2.z & 1u) << 8) | (c2.w >> 24)) << 18), ushort(prev_lane));
            uint _p5 = metal::simd_shuffle(c2.w & 0x1FFu, ushort(prev_lane));
            {_t300_up("c0.x >> 8",                              "_p0",       "k0 +   0u")}
            {_t300_up("((c0.x & 0xFFu) << 16) | (c0.y >> 16)",  "_p0 >> 9",  "k0 +  16u")}
            {_t300_up("((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", "_p0 >> 18", "k0 +  32u")}
            {_t300_up("c0.z & 0xFFFFFFu",                       "_p1",       "k0 +  48u")}
            {_t300_up("c0.w >> 8",                              "_p1 >> 9",  "k0 +  64u")}
            {_t300_up("((c0.w & 0xFFu) << 16) | (c1.x >> 16)",  "_p1 >> 18", "k0 +  80u")}
            {_t300_up("((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", "_p2",       "k0 +  96u")}
            {_t300_up("c1.y & 0xFFFFFFu",                       "_p2 >> 9",  "k0 + 112u")}
            {_t300_up("c1.z >> 8",                              "_p2 >> 18", "k0 + 128u")}
            {_t300_up("((c1.z & 0xFFu) << 16) | (c1.w >> 16)",  "_p3",       "k0 + 144u")}
            {_t300_up("((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", "_p3 >> 9",  "k0 + 160u")}
            {_t300_up("c2.x & 0xFFFFFFu",                       "_p3 >> 18", "k0 + 176u")}
            {_t300_up("c2.y >> 8",                              "_p4",       "k0 + 192u")}
            {_t300_up("((c2.y & 0xFFu) << 16) | (c2.z >> 16)",  "_p4 >> 9",  "k0 + 208u")}
            {_t300_up("((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", "_p4 >> 18", "k0 + 224u")}
            {_t300_up("c2.w & 0xFFFFFFu",                       "_p5",       "k0 + 240u")}
        """
    else:
        inner_body = f"""
            ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint4 c2 = p4[64];
            uint k0 = kb * 256u + local_c0;
            // Group 0: c0.x, c0.y, c0.z
            {_soa_tile_fma_snippet(300, lut_mode, "c0.x >> 8",                                "k0 +   0u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.x & 0xFFu) << 16) | (c0.y >> 16)",    "k0 +  16u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)",   "k0 +  32u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c0.z & 0xFFFFFFu",                         "k0 +  48u")}
            // Group 1: c0.w, c1.x, c1.y
            {_soa_tile_fma_snippet(300, lut_mode, "c0.w >> 8",                                "k0 +  64u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.w & 0xFFu) << 16) | (c1.x >> 16)",    "k0 +  80u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)",   "k0 +  96u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c1.y & 0xFFFFFFu",                         "k0 + 112u")}
            // Group 2: c1.z, c1.w, c2.x
            {_soa_tile_fma_snippet(300, lut_mode, "c1.z >> 8",                                "k0 + 128u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.z & 0xFFu) << 16) | (c1.w >> 16)",    "k0 + 144u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)",   "k0 + 160u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c2.x & 0xFFFFFFu",                         "k0 + 176u")}
            // Group 3: c2.y, c2.z, c2.w
            {_soa_tile_fma_snippet(300, lut_mode, "c2.y >> 8",                                "k0 + 192u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c2.y & 0xFFu) << 16) | (c2.z >> 16)",    "k0 + 208u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)",   "k0 + 224u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c2.w & 0xFFFFFFu",                         "k0 + 240u")}
        """

    if lut_mode in ("tg8k", "paired"):
        acc_init = "float2 acc0 = float2(0.0f); float2 acc1 = float2(0.0f);"
        acc_finish = "float2 _as = acc0 + acc1; float acc = _as.x + _as.y;"
    else:
        acc_init = "float acc = 0.0f;"
        acc_finish = ""
    write_expr = (
        "out[ulong(sk) * ulong(m_rows) + ulong(row)] = acc * float(row_alpha[row]);"
        if split_k > 1
        else "out[row] = acc * float(row_alpha[row]);"
    )

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint m_tile_base = (threadgroup_position_in_grid.x * {num_sg}u + sg) * {mt_per_sg}u;
        uint sk = threadgroup_position_in_grid.y;
        uint m_tiles_total = uint(soa_shape[0]);
        uint kb_total = uint(soa_shape[1]);

        {tg_setup}

        uint kb_per = (kb_total + {split_k}u - 1u) / {split_k}u;
        uint kb_start = sk * kb_per;
        uint kb_end = min(kb_start + kb_per, kb_total);

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        const device float* x_row = x;

        for (uint mt_i = 0u; mt_i < {mt_per_sg}u; ++mt_i) {{
            uint m_tile = m_tile_base + mt_i;
            if (m_tile >= m_tiles_total) break;
            {acc_init}

            for (uint kb = kb_start; kb < kb_end; ++kb) {{
                {inner_body}
            }}

            {acc_finish}
            acc += metal::simd_shuffle_xor(acc, ushort(1));
            if ((lane & 1u) == 0u) {{
                uint row = m_tile * 16u + local_r;
                uint m_rows = m_tiles_total * 16u;
                {write_expr}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_gemv_soa_{bpw_int}_{lut_mode}_sk{split_k}_sg{num_sg}_mt{mt_per_sg}{'_p6' if pack6 else ''}",
        input_names=["x", "soa", "lut", "row_alpha"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_gemv_soa(
    x_rot: mx.array,
    soa: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
    lut_mode: str = "l1_8k",
    split_k: int = 1,
    num_sg: int = 2,
    mt_per_sg: int = 1,
) -> mx.array:
    """Coalesced lane-disjoint SoA GEMV for B=1 returning FP32 `(*batch, m)`."""
    orig_shape = x_rot.shape
    x1 = x_rot.reshape(n).astype(mx.float32)
    lut_h = lut if lut.dtype == mx.float16 else lut.astype(mx.float16)
    ra_h = row_alpha if row_alpha.dtype == mx.float16 else row_alpha.astype(mx.float16)
    bpw_int = int(round(float(bpw) * 100))
    mt = m // 16
    kb_total = n // 256
    sk = min(split_k, kb_total)
    if sk not in (1, 2, 4):
        sk = 1
    use_pack6 = (bpw_int == 300 and lut_mode == "tg8k" and m >= 32768)
    k = _get_gemv_soa_kernel(bpw_int, lut_mode, sk, num_sg, mt_per_sg, use_pack6)
    tiles_per_tg = num_sg * mt_per_sg
    n_tg_x = (mt + tiles_per_tg - 1) // tiles_per_tg
    out_shape = (sk, m) if sk > 1 else (m,)
    out = k(
        inputs=[x1, soa, lut_h, ra_h],
        grid=(n_tg_x * num_sg * 32, sk, 1),
        threadgroup=(num_sg * 32, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[mx.float32],
    )[0]
    if sk > 1:
        out = mx.sum(out, axis=0)
    return out.reshape(*orig_shape[:-1], m)


@functools.lru_cache(maxsize=None)
def _get_dual_gemv_300_soa_kernel(lut_mode: str, num_sg: int):
    """Single-launch 2D dual 3.00 bpw GEMV (e.g. shared_expert gate+up `[512 x 2048]` x 2)."""
    assert lut_mode in ("l1_8k", "paired")
    if lut_mode in ("tg8k", "paired"):
        acc_init = "float2 acc0 = float2(0.0f); float2 acc1 = float2(0.0f);"
        acc_finish = "float2 _as = acc0 + acc1; float acc = _as.x + _as.y;"
    else:
        acc_init = "float acc = 0.0f;"
        acc_finish = ""
    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        uint branch = threadgroup_position_in_grid.y; // 0 = A, 1 = B
        uint m_tiles_total = uint(soa_a_shape[0]);
        uint kb_total = uint(soa_a_shape[1]);
        if (m_tile >= m_tiles_total) return;

        const device uint32_t* soa = (branch == 0u) ? soa_a : soa_b;
        const device half* lut = (branch == 0u) ? lut_a : lut_b;
        const device half* row_alpha = (branch == 0u) ? alpha_a : alpha_b;

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        const device float* x_row = x;
        {acc_init}

        for (uint kb = 0u; kb < kb_total; ++kb) {{
            ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint4 c2 = p4[64];
            uint k0 = kb * 256u + local_c0;
            {_soa_tile_fma_snippet(300, lut_mode, "c0.x >> 8",                              "k0 +   0u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.x & 0xFFu) << 16) | (c0.y >> 16)",  "k0 +  16u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", "k0 +  32u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c0.z & 0xFFFFFFu",                       "k0 +  48u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c0.w >> 8",                              "k0 +  64u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.w & 0xFFu) << 16) | (c1.x >> 16)",  "k0 +  80u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", "k0 +  96u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c1.y & 0xFFFFFFu",                       "k0 + 112u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c1.z >> 8",                              "k0 + 128u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.z & 0xFFu) << 16) | (c1.w >> 16)",  "k0 + 144u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", "k0 + 160u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c2.x & 0xFFFFFFu",                       "k0 + 176u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c2.y >> 8",                              "k0 + 192u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c2.y & 0xFFu) << 16) | (c2.z >> 16)",  "k0 + 208u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", "k0 + 224u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c2.w & 0xFFFFFFu",                       "k0 + 240u")}
        }}
        {acc_finish}
        acc += metal::simd_shuffle_xor(acc, ushort(1));
        if ((lane & 1u) == 0u) {{
            uint row = m_tile * 16u + local_r;
            float val = acc * float(row_alpha[row]);
            if (branch == 0u) out_a[row] = val;
            else out_b[row] = val;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_dual_gemv_300_{lut_mode}_sg{num_sg}",
        input_names=["x", "soa_a", "lut_a", "alpha_a", "soa_b", "lut_b", "alpha_b"],
        output_names=["out_a", "out_b"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_dual_gemv_300_soa(
    x_rot: mx.array,
    soa_a: mx.array,
    lut_a: mx.array,
    alpha_a: mx.array,
    soa_b: mx.array,
    lut_b: mx.array,
    alpha_b: mx.array,
    m: int,
    n: int,
    lut_mode: str = "l1_8k",
    num_sg: int = 1,
) -> Tuple[mx.array, mx.array]:
    """Single-launch dual 3.00 bpw SoA GEMV for B=1 -> `(out_a[1, m], out_b[1, m])` FP32."""
    k = _get_dual_gemv_300_soa_kernel(lut_mode, num_sg)
    mt = m // 16
    n_tg_x = (mt + num_sg - 1) // num_sg
    oa, ob = k(
        inputs=[x_rot.reshape(n).astype(mx.float32), soa_a, lut_a, alpha_a, soa_b, lut_b, alpha_b],
        grid=(n_tg_x * num_sg * 32, 2, 1),
        threadgroup=(num_sg * 32, 1, 1),
        output_shapes=[(1, m), (1, m)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return oa, ob


# ==============================================================================
# 3. Rung 2 Single-Launch Indexed MoE Pipeline (Router + Gate/Up + Down)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_fused_moe_router_topk8_kernel():
    """Single-TG [256 x 2048] BF16 router GEMV + FP32 softmax + top-8 + norm (zero CPU sync!)."""
    source = r"""
        // 8 SIMD-groups (256 threads): 1 thread per expert (256 experts)!
        uint tid = thread_position_in_threadgroup.x; // 0..255 = expert e
        uint sg = tid >> 5;
        uint lane = tid & 31u;

        // Load x (2048 floats) cooperatively into TG SRAM (8 KB)
        threadgroup float xs[2048];
        for (uint i = tid; i < 2048u; i += 256u) {
            xs[i] = float(x[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute dot product for expert `tid` (2048 BF16 weights)
        const device bfloat16_t* w_row = router_w + ulong(tid) * 2048ul;
        float acc = 0.0f;
        for (uint i = 0u; i < 2048u; i += 4u) {
            acc = metal::fma(float(w_row[i + 0u]), xs[i + 0u], acc);
            acc = metal::fma(float(w_row[i + 1u]), xs[i + 1u], acc);
            acc = metal::fma(float(w_row[i + 2u]), xs[i + 2u], acc);
            acc = metal::fma(float(w_row[i + 3u]), xs[i + 3u], acc);
        }

        // Round router logit to BF16 to match PyTorch/MLX BF16 linear -> FP32 softmax exactly!
        acc = float(bfloat16_t(acc));

        // Softmax across 256 experts in TG SRAM
        threadgroup float logits[256];
        logits[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mx_v = metal::simd_max(acc);
        threadgroup float sg_max[8];
        if (lane == 0u) sg_max[sg] = mx_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g_max = sg_max[0];
        MLX_MTL_PRAGMA_UNROLL
        for (uint s = 1u; s < 8u; ++s) g_max = max(g_max, sg_max[s]);

        float ex = metal::exp(acc - g_max);
        float sg_s = metal::simd_sum(ex);
        threadgroup float sg_sum[8];
        if (lane == 0u) sg_sum[sg] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g_sum = sg_sum[0];
        MLX_MTL_PRAGMA_UNROLL
        for (uint s = 1u; s < 8u; ++s) g_sum += sg_sum[s];

        float prob = ex / g_sum;
        logits[tid] = prob;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Top-8 selection on lane 0 (256 floats in TG SRAM -> 8 passes, < 0.5 us)
        if (tid == 0u) {
            uint top_idx[8];
            float top_val[8];
            float sum_top = 0.0f;
            uint used_small_mask = 0u;
            for (uint k = 0u; k < 8u; ++k) {
                float best_v = -1.0f;
                uint best_i = 0u;
                for (uint e = 0u; e < 256u; ++e) {
                    float v = logits[e];
                    if (metal::isfinite(v) && v > best_v) {
                        best_v = v;
                        best_i = e;
                    }
                }
                if (!(metal::isfinite(best_v) && best_v >= 0.0f)) {
                    best_i = k;
                    for (uint cand_e = 0u; cand_e < 8u; ++cand_e) {
                        if ((used_small_mask & (1u << cand_e)) == 0u) {
                            best_i = cand_e;
                            break;
                        }
                    }
                    best_v = 0.0f;
                }
                if (best_i < 8u) {
                    used_small_mask |= (1u << best_i);
                }
                top_idx[k] = best_i;
                top_val[k] = best_v;
                sum_top += best_v;
                logits[best_i] = -2.0f;
            }
            float inv_sum = (sum_top > 0.0f) ? (1.0f / sum_top) : 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                expert_ids[k] = uint16_t(top_idx[k]);
                expert_weights[k] = top_val[k] * inv_sum;
            }
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_moe_router_topk8",
        input_names=["x", "router_w"],
        output_names=["expert_ids", "expert_weights"],
        source=source,
        ensure_row_contiguous=True,
    )


def fused_moe_router_topk8(x: mx.array, router_w: mx.array) -> Tuple[mx.array, mx.array]:
    """Single-TG B=1 router GEMV + softmax + top-8 + norm -> `(expert_ids[8] uint16, weights[8] fp32)`."""
    k = _get_fused_moe_router_topk8_kernel()
    return k(
        inputs=[x.reshape(2048), router_w],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(8,), (8,)],
        output_dtypes=[mx.uint16, mx.float32],
    )


@functools.lru_cache(maxsize=None)
def _get_moe_indexed_gate_up_soa_kernel(lut_mode: str, num_sg: int):
    """Single-launch 2D indexed 2.00 bpw gate + up GEMV across all 8 active experts!

    Grid:
      - x: `m_tiles = 32` (`512 / 16`) divided by `num_sg`
      - y: `16` slots (`0..7` = gate for experts `0..7`, `8..15` = up for experts `0..7`)
    Total TGs at `num_sg=1`: `32 * 16 = 512` TGs -> saturates all 40 M4 Max GPU cores!
    """
    assert lut_mode in ("l1_8k", "paired")
    if lut_mode in ("tg8k", "paired"):
        acc_init = "float2 acc0 = float2(0.0f); float2 acc1 = float2(0.0f);"
        acc_finish = "float2 _as = acc0 + acc1; float acc = _as.x + _as.y;"
    else:
        acc_init = "float acc = 0.0f;"
        acc_finish = ""
    lut_stride = 16384 * 2 if lut_mode == "paired" else 4096

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        uint slot_gu = threadgroup_position_in_grid.y; // 0..7 gate, 8..15 up
        if (m_tile >= 32u) return;

        bool is_up = (slot_gu >= 8u);
        uint slot = slot_gu & 7u;
        uint e_idx = uint(expert_ids[slot]);

        const device uint32_t* soa_base = is_up ? up_soa : gate_soa;
        const device half* alpha_base = is_up ? up_alpha : gate_alpha;
        uint cid = uint(is_up ? up_cid[e_idx] : gate_cid[e_idx]);
        const device half* lut = (is_up ? up_luts : gate_luts) + ulong(cid) * {lut_stride}ul;

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        const device float* x_row = x_rot;
        {acc_init}

        // Each expert has 32 m_tiles x 8 kb_total (K=2048 -> 8 superblocks of 256)
        ulong exp_mt_base = (ulong(e_idx) * 32ul + ulong(m_tile)) * 8ul;
        for (uint kb = 0u; kb < 8u; ++kb) {{
            ulong blk_idx = exp_mt_base + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa_base) + (blk_idx * 2ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint k0 = kb * 256u + local_c0;
            {_soa_tile_fma_snippet(200, lut_mode, "c0.x >> 16",      "k0 +   0u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.x & 0xFFFFu",  "k0 +  16u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.y >> 16",      "k0 +  32u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.y & 0xFFFFu",  "k0 +  48u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.z >> 16",      "k0 +  64u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.z & 0xFFFFu",  "k0 +  80u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.w >> 16",      "k0 +  96u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c0.w & 0xFFFFu",  "k0 + 112u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.x >> 16",      "k0 + 128u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.x & 0xFFFFu",  "k0 + 144u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.y >> 16",      "k0 + 160u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.y & 0xFFFFu",  "k0 + 176u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.z >> 16",      "k0 + 192u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.z & 0xFFFFu",  "k0 + 208u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.w >> 16",      "k0 + 224u")}
            {_soa_tile_fma_snippet(200, lut_mode, "c1.w & 0xFFFFu",  "k0 + 240u")}
        }}

        {acc_finish}
        acc += metal::simd_shuffle_xor(acc, ushort(1));
        if ((lane & 1u) == 0u) {{
            uint row = m_tile * 16u + local_r;
            float val = acc * float(alpha_base[ulong(e_idx) * 512ul + ulong(row)]);
            if (is_up) {{
                up_out[ulong(slot) * 512ul + ulong(row)] = val;
            }} else {{
                gate_out[ulong(slot) * 512ul + ulong(row)] = val;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_idx_gu_200_{lut_mode}_sg{num_sg}",
        input_names=[
            "x_rot", "expert_ids",
            "gate_soa", "gate_luts", "gate_alpha", "gate_cid",
            "up_soa", "up_luts", "up_alpha", "up_cid",
        ],
        output_names=["gate_out", "up_out"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_moe_indexed_gate_up_soa(
    x_rot: mx.array,
    expert_ids: mx.array,
    gate_soa: mx.array,
    gate_luts: mx.array,
    gate_alpha: mx.array,
    gate_cid: mx.array,
    up_soa: mx.array,
    up_luts: mx.array,
    up_alpha: mx.array,
    up_cid: mx.array,
    lut_mode: str = "l1_8k",
    num_sg: int = 1,
) -> Tuple[mx.array, mx.array]:
    """Single-launch indexed 2.00 bpw gate + up GEMV for 8 active experts -> `(gate[8,512], up[8,512])`."""
    k = _get_moe_indexed_gate_up_soa_kernel(lut_mode, num_sg)
    n_tg_x = (32 + num_sg - 1) // num_sg
    return k(
        inputs=[
            x_rot.reshape(2048).astype(mx.float32),
            expert_ids.astype(mx.uint16),
            gate_soa, gate_luts, gate_alpha, gate_cid,
            up_soa, up_luts, up_alpha, up_cid,
        ],
        grid=(n_tg_x * num_sg * 32, 16, 1),
        threadgroup=(num_sg * 32, 1, 1),
        output_shapes=[(8, 512), (8, 512)],
        output_dtypes=[mx.float32, mx.float32],
    )


@functools.lru_cache(maxsize=None)
def _get_moe_indexed_down_reduce_soa_kernel(lut_mode: str, num_sg: int):
    """Variant A: 1 SIMD-group per 16 rows loops over all 8 active experts in registers & accumulates weighted sum!

    `down_proj` is `[2048 x 512]` @ 3.00 bpw (`128` M-tiles x `2` K-superblocks of 256).
    128 M-tiles across 40 cores = zero `[8, 2048]` HBM intermediate!
    """
    assert lut_mode in ("l1_8k", "paired")
    lut_stride = 32768 * 2 if lut_mode == "paired" else 4096
    if lut_mode in ("tg8k", "paired"):
        acc_init = "float2 acc0 = float2(0.0f); float2 acc1 = float2(0.0f);"
        acc_finish = "float2 _as = acc0 + acc1; float acc = _as.x + _as.y;"
    else:
        acc_init = "float acc = 0.0f;"
        acc_finish = ""

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        if (m_tile >= 128u) return;

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        uint row = m_tile * 16u + local_r;
        float total_acc = 0.0f;

        for (uint slot = 0u; slot < 8u; ++slot) {{
            uint e_idx = uint(expert_ids[slot]);
            float w_exp = expert_weights[slot];
            uint cid = uint(down_cid[e_idx]);
            const device half* lut = down_luts + ulong(cid) * {lut_stride}ul;
            const device float* x_row = mid_rot + ulong(slot) * 512ul;
            {acc_init}

            ulong exp_mt_base = (ulong(e_idx) * 128ul + ulong(m_tile)) * 2ul;
            MLX_MTL_PRAGMA_UNROLL
            for (uint kb = 0u; kb < 2u; ++kb) {{
                ulong blk_idx = exp_mt_base + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
                uint4 c0 = p4[0];
                uint4 c1 = p4[32];
                uint4 c2 = p4[64];
                uint k0 = kb * 256u + local_c0;
                {_soa_tile_fma_snippet(300, lut_mode, "c0.x >> 8",                                "k0 +   0u")}
                {_soa_tile_fma_snippet(300, lut_mode, "((c0.x & 0xFFu) << 16) | (c0.y >> 16)",    "k0 +  16u")}
                {_soa_tile_fma_snippet(300, lut_mode, "((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)",   "k0 +  32u")}
                {_soa_tile_fma_snippet(300, lut_mode, "c0.z & 0xFFFFFFu",                         "k0 +  48u")}
                {_soa_tile_fma_snippet(300, lut_mode, "c0.w >> 8",                                "k0 +  64u")}
                {_soa_tile_fma_snippet(300, lut_mode, "((c0.w & 0xFFu) << 16) | (c1.x >> 16)",    "k0 +  80u")}
                {_soa_tile_fma_snippet(300, lut_mode, "((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)",   "k0 +  96u")}
                {_soa_tile_fma_snippet(300, lut_mode, "c1.y & 0xFFFFFFu",                         "k0 + 112u")}
                {_soa_tile_fma_snippet(300, lut_mode, "c1.z >> 8",                                "k0 + 128u")}
                {_soa_tile_fma_snippet(300, lut_mode, "((c1.z & 0xFFu) << 16) | (c1.w >> 16)",    "k0 + 144u")}
                {_soa_tile_fma_snippet(300, lut_mode, "((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)",   "k0 + 160u")}
                {_soa_tile_fma_snippet(300, lut_mode, "c2.x & 0xFFFFFFu",                         "k0 + 176u")}
                {_soa_tile_fma_snippet(300, lut_mode, "c2.y >> 8",                                "k0 + 192u")}
                {_soa_tile_fma_snippet(300, lut_mode, "((c2.y & 0xFFu) << 16) | (c2.z >> 16)",    "k0 + 208u")}
                {_soa_tile_fma_snippet(300, lut_mode, "((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)",   "k0 + 224u")}
                {_soa_tile_fma_snippet(300, lut_mode, "c2.w & 0xFFFFFFu",                         "k0 + 240u")}
            }}
            {acc_finish}
            acc += metal::simd_shuffle_xor(acc, ushort(1));
            float alpha = float(down_alpha[ulong(e_idx) * 2048ul + ulong(row)]);
            total_acc = metal::fma(acc * alpha, w_exp, total_acc);
        }}

        if ((lane & 1u) == 0u) {{
            out[row] = total_acc;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_idx_dn_red_300_{lut_mode}_sg{num_sg}",
        input_names=["mid_rot", "expert_ids", "expert_weights", "down_soa", "down_luts", "down_alpha", "down_cid"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_moe_indexed_down_reduce_soa(
    mid_rot: mx.array,
    expert_ids: mx.array,
    expert_weights: mx.array,
    down_soa: mx.array,
    down_luts: mx.array,
    down_alpha: mx.array,
    down_cid: mx.array,
    lut_mode: str = "l1_8k",
    num_sg: int = 1,
) -> mx.array:
    """Variant A: single-launch indexed 3.00 bpw down_proj + weighted sum -> `(2048,)` FP32."""
    k = _get_moe_indexed_down_reduce_soa_kernel(lut_mode, num_sg)
    n_tg_x = (128 + num_sg - 1) // num_sg
    return k(
        inputs=[
            mid_rot.reshape(8, 512).astype(mx.float32),
            expert_ids.astype(mx.uint16),
            expert_weights.astype(mx.float32),
            down_soa, down_luts, down_alpha, down_cid,
        ],
        grid=(n_tg_x * num_sg * 32, 1, 1),
        threadgroup=(num_sg * 32, 1, 1),
        output_shapes=[(2048,)],
        output_dtypes=[mx.float32],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_moe_indexed_down_2d_soa_kernel(lut_mode: str, num_sg: int):
    """Variant B: 2D `(128, 8)` grid writing weighted `[8, 2048]` FP32 for fast parallel reduction."""
    assert lut_mode in ("l1_8k", "paired")
    lut_stride = 32768 * 2 if lut_mode == "paired" else 4096
    if lut_mode in ("tg8k", "paired"):
        acc_init = "float2 acc0 = float2(0.0f); float2 acc1 = float2(0.0f);"
        acc_finish = "float2 _as = acc0 + acc1; float acc = _as.x + _as.y;"
    else:
        acc_init = "float acc = 0.0f;"
        acc_finish = ""

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        uint slot = threadgroup_position_in_grid.y;
        if (m_tile >= 128u) return;

        uint e_idx = uint(expert_ids[slot]);
        float w_exp = expert_weights[slot];
        uint cid = uint(down_cid[e_idx]);
        const device half* lut = down_luts + ulong(cid) * {lut_stride}ul;
        const device float* x_row = mid_rot + ulong(slot) * 512ul;

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        {acc_init}

        ulong exp_mt_base = (ulong(e_idx) * 128ul + ulong(m_tile)) * 2ul;
        MLX_MTL_PRAGMA_UNROLL
        for (uint kb = 0u; kb < 2u; ++kb) {{
            ulong blk_idx = exp_mt_base + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint4 c2 = p4[64];
            uint k0 = kb * 256u + local_c0;
            {_soa_tile_fma_snippet(300, lut_mode, "c0.x >> 8",                                "k0 +   0u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.x & 0xFFu) << 16) | (c0.y >> 16)",    "k0 +  16u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)",   "k0 +  32u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c0.z & 0xFFFFFFu",                         "k0 +  48u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c0.w >> 8",                                "k0 +  64u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c0.w & 0xFFu) << 16) | (c1.x >> 16)",    "k0 +  80u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)",   "k0 +  96u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c1.y & 0xFFFFFFu",                         "k0 + 112u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c1.z >> 8",                                "k0 + 128u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.z & 0xFFu) << 16) | (c1.w >> 16)",    "k0 + 144u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)",   "k0 + 160u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c2.x & 0xFFFFFFu",                         "k0 + 176u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c2.y >> 8",                                "k0 + 192u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c2.y & 0xFFu) << 16) | (c2.z >> 16)",    "k0 + 208u")}
            {_soa_tile_fma_snippet(300, lut_mode, "((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)",   "k0 + 224u")}
            {_soa_tile_fma_snippet(300, lut_mode, "c2.w & 0xFFFFFFu",                         "k0 + 240u")}
        }}
        {acc_finish}
        acc += metal::simd_shuffle_xor(acc, ushort(1));
        if ((lane & 1u) == 0u) {{
            uint row = m_tile * 16u + local_r;
            float alpha = float(down_alpha[ulong(e_idx) * 2048ul + ulong(row)]);
            out[ulong(slot) * 2048ul + ulong(row)] = acc * alpha * w_exp;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_idx_dn_2d_300_{lut_mode}_sg{num_sg}",
        input_names=["mid_rot", "expert_ids", "expert_weights", "down_soa", "down_luts", "down_alpha", "down_cid"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_moe_indexed_down_2d_soa(
    mid_rot: mx.array,
    expert_ids: mx.array,
    expert_weights: mx.array,
    down_soa: mx.array,
    down_luts: mx.array,
    down_alpha: mx.array,
    down_cid: mx.array,
    lut_mode: str = "l1_8k",
    num_sg: int = 1,
) -> mx.array:
    """Variant B: 2D `(128, 8)` indexed down_proj + reduction -> `(2048,)` FP32."""
    k = _get_moe_indexed_down_2d_soa_kernel(lut_mode, num_sg)
    n_tg_x = (128 + num_sg - 1) // num_sg
    part = k(
        inputs=[
            mid_rot.reshape(8, 512).astype(mx.float32),
            expert_ids.astype(mx.uint16),
            expert_weights.astype(mx.float32),
            down_soa, down_luts, down_alpha, down_cid,
        ],
        grid=(n_tg_x * num_sg * 32, 8, 1),
        threadgroup=(num_sg * 32, 1, 1),
        output_shapes=[(8, 2048)],
        output_dtypes=[mx.float32],
    )[0]
    return mx.sum(part, axis=0)


# ==============================================================================
# 4. Small-Batch (2 <= B <= 8) Weight-Stationary SoA GEMM & Unified Linear Dispatch
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_gemm_small_b_sgmm_soa_kernel(bpw_int: int, num_sg: int, mt_per_sg: int = 1, split_k: int = 1):
    """Fused TG8K SoA decode -> hardware simdgroup_half8x8 MMA (FP32 acc) for 1 <= B <= 8 (reads weights ONCE!)."""
    assert bpw_int in (200, 300)
    assert split_k in (1, 2, 4, 8)
    assert mt_per_sg in (1, 2, 4)
    n_threads = num_sg * 32
    tiles_per_tg = num_sg * mt_per_sg

    def _tile_sgmm(u_expr: str, k_off: int) -> str:
        if bpw_int == 200:
            dec = f"""
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                uint _w26 = ((_up & 0x3FFu) << 16) | _u;
                threadgroup half* _wp = w_sg + local_r * 16u + local_c0;
                _wp[0] = tg_lut[(_w26 >> 14) & 0xFFFu];
                _wp[1] = tg_lut[(_w26 >> 12) & 0xFFFu];
                _wp[2] = tg_lut[(_w26 >> 10) & 0xFFFu];
                _wp[3] = tg_lut[(_w26 >>  8) & 0xFFFu];
                _wp[4] = tg_lut[(_w26 >>  6) & 0xFFFu];
                _wp[5] = tg_lut[(_w26 >>  4) & 0xFFFu];
                _wp[6] = tg_lut[(_w26 >>  2) & 0xFFFu];
                _wp[7] = tg_lut[ _w26        & 0xFFFu];
            """
        else:
            dec = f"""
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                threadgroup half* _wp = w_sg + local_r * 16u + local_c0;
                _wp[0] = tg_lut[((_up & 0x1FFu) << 3) | (_u >> 21)];
                _wp[1] = tg_lut[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)];
                _wp[2] = tg_lut[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)];
                _wp[3] = tg_lut[(_u >> 12) & 0xFFFu];
                _wp[4] = tg_lut[(_u >>  9) & 0xFFFu];
                _wp[5] = tg_lut[(_u >>  6) & 0xFFFu];
                _wp[6] = tg_lut[(_u >>  3) & 0xFFFu];
                _wp[7] = tg_lut[ _u        & 0xFFFu];
            """
        return f"""{{
            {dec}
            *reinterpret_cast<threadgroup half4*>(x_sg + x_r * 16u + x_c) = x_valid
                ? *reinterpret_cast<const device half4*>(x_lane_row + ulong(kb * 256u + {k_off}u + x_c))
                : half4(half(0.0f));
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            // Wave 4 (K7): reuse 2 weight fragments + 1 activation fragment (3 live half8x8 vs 6) to cut Apple7 register pressure.
            metal::simdgroup_half8x8 xa, wb0, wb1;
            metal::simdgroup_load(xa,  x_sg + 0u,   16ul);
            metal::simdgroup_load(wb0, w_sg + 0u,   16ul, ulong2(0, 0), true);
            metal::simdgroup_load(wb1, w_sg + 128u, 16ul, ulong2(0, 0), true);
            metal::simdgroup_multiply_accumulate(acc0, xa, wb0, acc0);
            metal::simdgroup_multiply_accumulate(acc1, xa, wb1, acc1);
            metal::simdgroup_load(xa,  x_sg + 8u,   16ul);
            metal::simdgroup_load(wb0, w_sg + 8u,   16ul, ulong2(0, 0), true);
            metal::simdgroup_load(wb1, w_sg + 136u, 16ul, ulong2(0, 0), true);
            metal::simdgroup_multiply_accumulate(acc0, xa, wb0, acc0);
            metal::simdgroup_multiply_accumulate(acc1, xa, wb1, acc1);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }}"""

    if bpw_int == 200:
        inner = f"""
            ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 2ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            {_tile_sgmm("c0.x >> 16", 0)}     {_tile_sgmm("c0.x & 0xFFFFu", 16)}
            {_tile_sgmm("c0.y >> 16", 32)}    {_tile_sgmm("c0.y & 0xFFFFu", 48)}
            {_tile_sgmm("c0.z >> 16", 64)}    {_tile_sgmm("c0.z & 0xFFFFu", 80)}
            {_tile_sgmm("c0.w >> 16", 96)}    {_tile_sgmm("c0.w & 0xFFFFu", 112)}
            {_tile_sgmm("c1.x >> 16", 128)}   {_tile_sgmm("c1.x & 0xFFFFu", 144)}
            {_tile_sgmm("c1.y >> 16", 160)}   {_tile_sgmm("c1.y & 0xFFFFu", 176)}
            {_tile_sgmm("c1.z >> 16", 192)}   {_tile_sgmm("c1.z & 0xFFFFu", 208)}
            {_tile_sgmm("c1.w >> 16", 224)}   {_tile_sgmm("c1.w & 0xFFFFu", 240)}
        """
    else:
        inner = f"""
            ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint4 c2 = p4[64];
            {_tile_sgmm("c0.x >> 8", 0)}
            {_tile_sgmm("((c0.x & 0xFFu) << 16) | (c0.y >> 16)", 16)}
            {_tile_sgmm("((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", 32)}
            {_tile_sgmm("c0.z & 0xFFFFFFu", 48)}
            {_tile_sgmm("c0.w >> 8", 64)}
            {_tile_sgmm("((c0.w & 0xFFu) << 16) | (c1.x >> 16)", 80)}
            {_tile_sgmm("((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", 96)}
            {_tile_sgmm("c1.y & 0xFFFFFFu", 112)}
            {_tile_sgmm("c1.z >> 8", 128)}
            {_tile_sgmm("((c1.z & 0xFFu) << 16) | (c1.w >> 16)", 144)}
            {_tile_sgmm("((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", 160)}
            {_tile_sgmm("c2.x & 0xFFFFFFu", 176)}
            {_tile_sgmm("c2.y >> 8", 192)}
            {_tile_sgmm("((c2.y & 0xFFu) << 16) | (c2.z >> 16)", 208)}
            {_tile_sgmm("((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", 224)}
            {_tile_sgmm("c2.w & 0xFFFFFFu", 240)}
        """

    out_offset = (
        "(ulong(sk) * ulong(batch_b) + ulong(_br)) * ulong(m_rows) + ulong(_row)"
        if split_k > 1
        else "ulong(_br) * ulong(m_rows) + ulong(_row)"
    )

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint chunk = threadgroup_position_in_grid.x;
        uint sk = threadgroup_position_in_grid.y;
        uint m_tiles_total = uint(soa_shape[0]);
        uint kb_total = uint(soa_shape[1]);
        uint batch_b = uint(x_shape[0]);

        threadgroup uint4 tg_u4[512]; // 8 KB LUT
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        alignas(16) threadgroup half w_tg[{num_sg}][256];
        threadgroup half4 x_tg_h4[{num_sg}][32]; // 256 B/SG guarded 8x16 activation tile (no mx.pad!)
        const device uint4* s4 = reinterpret_cast<const device uint4*>(lut);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint kb_per = (kb_total + {split_k}u - 1u) / {split_k}u;
        uint kb_start = sk * kb_per;
        uint kb_end = min(kb_start + kb_per, kb_total);

        uint n_cols = kb_total * 256u;
        uint m_rows = m_tiles_total * 16u;
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        uint x_r = lane >> 2;
        uint x_c = (lane & 3u) << 2;
        bool x_valid = (x_r < batch_b);
        const device half* x_lane_row = x_valid ? (x + ulong(x_r) * ulong(n_cols)) : x;
        threadgroup half* w_sg = w_tg[sg];
        threadgroup half* x_sg = reinterpret_cast<threadgroup half*>(x_tg_h4[sg]);
        threadgroup float* c_sg = reinterpret_cast<threadgroup float*>(w_sg);

        for (uint mi = 0u; mi < {mt_per_sg}u; ++mi) {{
            uint m_tile = chunk * {tiles_per_tg}u + mi * {num_sg}u + sg;
            if (m_tile >= m_tiles_total) break;

            metal::simdgroup_float8x8 acc0 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            metal::simdgroup_float8x8 acc1 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint kb = kb_start; kb < kb_end; ++kb) {{
                {inner}
            }}

            metal::simdgroup_store(acc0, c_sg, 8ul);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (uint _i = lane; _i < 64u; _i += 32u) {{
                uint _br = _i >> 3;
                if (_br < batch_b) {{
                    uint _row = m_tile * 16u + (_i & 7u);
                    out[{out_offset}] = c_sg[_i] * float(row_alpha[_row]);
                }}
            }}
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            metal::simdgroup_store(acc1, c_sg, 8ul);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (uint _i = lane; _i < 64u; _i += 32u) {{
                uint _br = _i >> 3;
                if (_br < batch_b) {{
                    uint _row = m_tile * 16u + 8u + (_i & 7u);
                    out[{out_offset}] = c_sg[_i] * float(row_alpha[_row]);
                }}
            }}
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_gemm_smallb_sgmm_{bpw_int}_sg{num_sg}_mt{mt_per_sg}_sk{split_k}",
        input_names=["x", "soa", "lut", "row_alpha"],
        output_names=["out"],
        source=source,
        header="#include <metal_simdgroup_matrix>\n",
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_gemm_small_b_sgmm_1acc_soa_kernel(bpw_int: int, num_pairs: int, mt_per_pair: int = 1, split_k: int = 1):
    """Wave 4 (K7): 1-acc/SG cooperative 16x16 decode small-B GEMM (`COASTLINE_QWEN4_SMALLB_1ACC=1`).

    Pairs of SGs cooperate on 1 `m_tile` (16 rows): `half_m == 0` owns rows `0..7` and decodes even K-tiles,
    `half_m == 1` owns rows `8..15` and decodes odd K-tiles. Each SG holds ONLY ONE `simdgroup_float8x8 acc`
    and 2 `simdgroup_half8x8` fragments (`xa, wb`) to test Apple7 1-acc occupancy, and is bit-exact with 2-acc SGMM.
    """
    assert bpw_int in (200, 300)
    assert num_pairs in (1, 2)
    assert mt_per_pair in (1, 2, 4)
    assert split_k in (1, 2, 4, 8)
    num_sg = num_pairs * 2
    n_threads = num_sg * 32
    tiles_per_tg = num_pairs * mt_per_pair

    def _pair_1acc(u_even: str, u_odd: str, k_even: int) -> str:
        if bpw_int == 200:
            dec = """
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                uint _w26 = ((_up & 0x3FFu) << 16) | _u;
                threadgroup half* _wp = w_dec_dst + local_r * 16u + local_c0;
                _wp[0] = tg_lut[(_w26 >> 14) & 0xFFFu];
                _wp[1] = tg_lut[(_w26 >> 12) & 0xFFFu];
                _wp[2] = tg_lut[(_w26 >> 10) & 0xFFFu];
                _wp[3] = tg_lut[(_w26 >>  8) & 0xFFFu];
                _wp[4] = tg_lut[(_w26 >>  6) & 0xFFFu];
                _wp[5] = tg_lut[(_w26 >>  4) & 0xFFFu];
                _wp[6] = tg_lut[(_w26 >>  2) & 0xFFFu];
                _wp[7] = tg_lut[ _w26        & 0xFFFu];
            """
        else:
            dec = """
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                threadgroup half* _wp = w_dec_dst + local_r * 16u + local_c0;
                _wp[0] = tg_lut[((_up & 0x1FFu) << 3) | (_u >> 21)];
                _wp[1] = tg_lut[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)];
                _wp[2] = tg_lut[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)];
                _wp[3] = tg_lut[(_u >> 12) & 0xFFFu];
                _wp[4] = tg_lut[(_u >>  9) & 0xFFFu];
                _wp[5] = tg_lut[(_u >>  6) & 0xFFFu];
                _wp[6] = tg_lut[(_u >>  3) & 0xFFFu];
                _wp[7] = tg_lut[ _u        & 0xFFFu];
            """
        return f"""{{
            if (m_valid) {{
                uint _u = (half_m == 0u) ? ({u_even}) : ({u_odd});
                {dec}
            }}
            if (pair == 0u) {{
                x_tg_h4[half_m][lane] = x_valid
                    ? *reinterpret_cast<const device half4*>(x_lane_row + ulong(kb * 256u + {k_even}u + half_m * 16u + x_c))
                    : half4(half(0.0f));
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (m_valid) {{
                threadgroup half* _w0 = w_tg[pair][0] + half_m * 128u;
                threadgroup half* _w1 = w_tg[pair][1] + half_m * 128u;
                metal::simdgroup_half8x8 xa, wb;
                metal::simdgroup_load(xa, x_sg0 + 0u, 16ul);
                metal::simdgroup_load(wb, _w0 + 0u,   16ul, ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc, xa, wb, acc);
                metal::simdgroup_load(xa, x_sg0 + 8u, 16ul);
                metal::simdgroup_load(wb, _w0 + 8u,   16ul, ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc, xa, wb, acc);
                metal::simdgroup_load(xa, x_sg1 + 0u, 16ul);
                metal::simdgroup_load(wb, _w1 + 0u,   16ul, ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc, xa, wb, acc);
                metal::simdgroup_load(xa, x_sg1 + 8u, 16ul);
                metal::simdgroup_load(wb, _w1 + 8u,   16ul, ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc, xa, wb, acc);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}"""

    if bpw_int == 200:
        inner = f"""
            uint4 c0 = uint4(0u);
            uint4 c1 = uint4(0u);
            if (m_valid) {{
                ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 2ul) * 32ul + ulong(lane);
                c0 = p4[0];
                c1 = p4[32];
            }}
            {_pair_1acc("c0.x >> 16", "c0.x & 0xFFFFu", 0)}
            {_pair_1acc("c0.y >> 16", "c0.y & 0xFFFFu", 32)}
            {_pair_1acc("c0.z >> 16", "c0.z & 0xFFFFu", 64)}
            {_pair_1acc("c0.w >> 16", "c0.w & 0xFFFFu", 96)}
            {_pair_1acc("c1.x >> 16", "c1.x & 0xFFFFu", 128)}
            {_pair_1acc("c1.y >> 16", "c1.y & 0xFFFFu", 160)}
            {_pair_1acc("c1.z >> 16", "c1.z & 0xFFFFu", 192)}
            {_pair_1acc("c1.w >> 16", "c1.w & 0xFFFFu", 224)}
        """
    else:
        inner = f"""
            uint4 c0 = uint4(0u);
            uint4 c1 = uint4(0u);
            uint4 c2 = uint4(0u);
            if (m_valid) {{
                ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
                c0 = p4[0];
                c1 = p4[32];
                c2 = p4[64];
            }}
            {_pair_1acc("c0.x >> 8", "((c0.x & 0xFFu) << 16) | (c0.y >> 16)", 0)}
            {_pair_1acc("((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", "c0.z & 0xFFFFFFu", 32)}
            {_pair_1acc("c0.w >> 8", "((c0.w & 0xFFu) << 16) | (c1.x >> 16)", 64)}
            {_pair_1acc("((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", "c1.y & 0xFFFFFFu", 96)}
            {_pair_1acc("c1.z >> 8", "((c1.z & 0xFFu) << 16) | (c1.w >> 16)", 128)}
            {_pair_1acc("((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", "c2.x & 0xFFFFFFu", 160)}
            {_pair_1acc("c2.y >> 8", "((c2.y & 0xFFu) << 16) | (c2.z >> 16)", 192)}
            {_pair_1acc("((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", "c2.w & 0xFFFFFFu", 224)}
        """

    out_offset = (
        "(ulong(sk) * ulong(batch_b) + ulong(_br)) * ulong(m_rows) + ulong(_row)"
        if split_k > 1
        else "ulong(_br) * ulong(m_rows) + ulong(_row)"
    )

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint pair = sg >> 1;
        uint half_m = sg & 1u;
        uint chunk = threadgroup_position_in_grid.x;
        uint sk = threadgroup_position_in_grid.y;
        uint m_tiles_total = uint(soa_shape[0]);
        uint kb_total = uint(soa_shape[1]);
        uint batch_b = uint(x_shape[0]);

        threadgroup uint4 tg_u4[512]; // 8 KB LUT
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        alignas(16) threadgroup half w_tg[{num_pairs}][2][256];
        threadgroup half4 x_tg_h4[2][32]; // 512 B shared activation pair
        const device uint4* s4 = reinterpret_cast<const device uint4*>(lut);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint kb_per = (kb_total + {split_k}u - 1u) / {split_k}u;
        uint kb_start = sk * kb_per;
        uint kb_end = min(kb_start + kb_per, kb_total);

        uint n_cols = kb_total * 256u;
        uint m_rows = m_tiles_total * 16u;
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        uint x_r = lane >> 2;
        uint x_c = (lane & 3u) << 2;
        bool x_valid = (x_r < batch_b);
        const device half* x_lane_row = x_valid ? (x + ulong(x_r) * ulong(n_cols)) : x;
        threadgroup half* w_dec_dst = w_tg[pair][half_m];
        threadgroup half* x_sg0 = reinterpret_cast<threadgroup half*>(x_tg_h4[0]);
        threadgroup half* x_sg1 = reinterpret_cast<threadgroup half*>(x_tg_h4[1]);
        threadgroup float* c_sg = reinterpret_cast<threadgroup float*>(w_tg[pair][half_m]);

        for (uint mi = 0u; mi < {mt_per_pair}u; ++mi) {{
            uint m_tile_base = chunk * {tiles_per_tg}u + mi * {num_pairs}u;
            if (m_tile_base >= m_tiles_total) break;
            uint m_tile = m_tile_base + pair;
            bool m_valid = (m_tile < m_tiles_total);

            metal::simdgroup_float8x8 acc = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint kb = kb_start; kb < kb_end; ++kb) {{
                {inner}
            }}

            if (m_valid) {{
                metal::simdgroup_store(acc, c_sg, 8ul);
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                for (uint _i = lane; _i < 64u; _i += 32u) {{
                    uint _br = _i >> 3;
                    if (_br < batch_b) {{
                        uint _row = m_tile * 16u + half_m * 8u + (_i & 7u);
                        out[{out_offset}] = c_sg[_i] * float(row_alpha[_row]);
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_gemm_smallb_sgmm1acc_{bpw_int}_p{num_pairs}_mt{mt_per_pair}_sk{split_k}",
        input_names=["x", "soa", "lut", "row_alpha"],
        output_names=["out"],
        source=source,
        header="#include <metal_simdgroup_matrix>\n",
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_gemm_small_b_fp32_parity_soa_kernel(bpw_int: int, num_sg: int, mt_per_sg: int = 1, split_k: int = 1):
    """Wave 4 (K7): Pure-FP32 `l_tile=4` non-MMA SoA dense GEMM (`COASTLINE_VERIFY_FP32_PARITY=1`).

    Uses the EXACT `float2 acc0, acc1` FP32 FMA tree of `L=1` `qwen4_gemv_soa_*_tg8k` across
    up to 4 tokens per pass, achieving 0.0 ULP bit-exact parity with `L=1` `cquant_gemv_soa`.
    TG SRAM: strictly 8 KB (LUT only).
    """
    assert bpw_int in (200, 300)
    assert split_k in (1, 2, 4, 8)
    assert num_sg in (1, 2, 4)
    assert mt_per_sg in (1, 2, 4)
    n_threads = num_sg * 32
    tiles_per_tg = num_sg * mt_per_sg

    def _tile_fp32(n_rows: int):
        def _fn(u_expr: str, up_expr: Optional[str], col_expr: str) -> str:
            if bpw_int == 200:
                up_stmt = f"uint _up = ({up_expr});" if up_expr is not None else "uint _up = metal::simd_shuffle(_u, ushort(prev_lane));"
                w_dec = f"""
                    uint _u = ({u_expr});
                    {up_stmt}
                    uint _w26 = ((_up & 0x3FFu) << 16) | _u;
                    float2 w01 = float2(float(tg_lut[(_w26 >> 14) & 0xFFFu]), float(tg_lut[(_w26 >> 12) & 0xFFFu]));
                    float2 w23 = float2(float(tg_lut[(_w26 >> 10) & 0xFFFu]), float(tg_lut[(_w26 >>  8) & 0xFFFu]));
                    float2 w45 = float2(float(tg_lut[(_w26 >>  6) & 0xFFFu]), float(tg_lut[(_w26 >>  4) & 0xFFFu]));
                    float2 w67 = float2(float(tg_lut[(_w26 >>  2) & 0xFFFu]), float(tg_lut[ _w26        & 0xFFFu]));
                """
            else:
                w_dec = f"""
                    uint _u = ({u_expr});
                    uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                    float2 w01 = float2(float(tg_lut[((_up & 0x1FFu) << 3) | (_u >> 21)]),
                                        float(tg_lut[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)]));
                    float2 w23 = float2(float(tg_lut[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)]),
                                        float(tg_lut[(_u >> 12) & 0xFFFu]));
                    float2 w45 = float2(float(tg_lut[(_u >>  9) & 0xFFFu]),
                                        float(tg_lut[(_u >>  6) & 0xFFFu]));
                    float2 w67 = float2(float(tg_lut[(_u >>  3) & 0xFFFu]),
                                        float(tg_lut[ _u        & 0xFFFu]));
                """
            row_ops = "\n".join(
                f"""                {{
                    float4 _xv0 = *reinterpret_cast<const device float4*>(x{r} + ({col_expr}));
                    float4 _xv1 = *reinterpret_cast<const device float4*>(x{r} + ({col_expr}) + 4u);
                    acc0_{r} = metal::fma(w01, _xv0.xy, acc0_{r});
                    acc1_{r} = metal::fma(w23, _xv0.zw, acc1_{r});
                    acc0_{r} = metal::fma(w45, _xv1.xy, acc0_{r});
                    acc1_{r} = metal::fma(w67, _xv1.zw, acc1_{r});
                }}"""
                for r in range(n_rows)
            )
            return f"""{{
                {w_dec}
{row_ops}
            }}"""
        return _fn

    def _kb_body(n_rows: int) -> str:
        fn = _tile_fp32(n_rows)
        if bpw_int == 200:
            pairs = [
                ("c0.x", 0, 16), ("c0.y", 32, 48), ("c0.z", 64, 80), ("c0.w", 96, 112),
                ("c1.x", 128, 144), ("c1.y", 160, 176), ("c1.z", 192, 208), ("c1.w", 224, 240),
            ]
            blocks = "\n".join(
                f"""{{
                    uint _p = metal::simd_shuffle({w}, ushort(prev_lane));
                    {fn(f"{w} >> 16", "_p >> 16", f"k0 + {kh}u")}
                    {fn(f"{w} & 0xFFFFu", "_p", f"k0 + {kl}u")}
                }}"""
                for w, kh, kl in pairs
            )
            return f"""
                ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 2ul) * 32ul + ulong(lane);
                uint4 c0 = p4[0]; uint4 c1 = p4[32];
                uint k0 = kb * 256u + local_c0;
                {blocks}
            """
        tiles = "\n".join([
            fn("c0.x >> 8", None, "k0 +   0u"),
            fn("((c0.x & 0xFFu) << 16) | (c0.y >> 16)", None, "k0 +  16u"),
            fn("((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", None, "k0 +  32u"),
            fn("c0.z & 0xFFFFFFu", None, "k0 +  48u"),
            fn("c0.w >> 8", None, "k0 +  64u"),
            fn("((c0.w & 0xFFu) << 16) | (c1.x >> 16)", None, "k0 +  80u"),
            fn("((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", None, "k0 +  96u"),
            fn("c1.y & 0xFFFFFFu", None, "k0 + 112u"),
            fn("c1.z >> 8", None, "k0 + 128u"),
            fn("((c1.z & 0xFFu) << 16) | (c1.w >> 16)", None, "k0 + 144u"),
            fn("((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", None, "k0 + 160u"),
            fn("c2.x & 0xFFFFFFu", None, "k0 + 176u"),
            fn("c2.y >> 8", None, "k0 + 192u"),
            fn("((c2.y & 0xFFu) << 16) | (c2.z >> 16)", None, "k0 + 208u"),
            fn("((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", None, "k0 + 224u"),
            fn("c2.w & 0xFFFFFFu", None, "k0 + 240u"),
        ])
        return f"""
            ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0]; uint4 c1 = p4[32]; uint4 c2 = p4[64];
            uint k0 = kb * 256u + local_c0;
            {tiles}
        """

    def _out_off(b_expr: str) -> str:
        if split_k > 1:
            return f"(ulong(sk) * ulong(batch_b) + ulong({b_expr})) * ulong(m_rows) + ulong(row)"
        return f"ulong({b_expr}) * ulong(m_rows) + ulong(row)"

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint chunk = threadgroup_position_in_grid.x;
        uint sk = threadgroup_position_in_grid.y;
        uint m_tiles_total = uint(soa_shape[0]);
        uint kb_total = uint(soa_shape[1]);
        uint batch_b = uint(x_shape[0]);

        threadgroup uint4 tg_u4[512]; // 8 KB LUT ONLY
        const threadgroup half* tg_lut = reinterpret_cast<const threadgroup half*>(tg_u4);
        const device uint4* s4 = reinterpret_cast<const device uint4*>(lut);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint kb_per = (kb_total + {split_k}u - 1u) / {split_k}u;
        uint kb_start = sk * kb_per;
        uint kb_end = min(kb_start + kb_per, kb_total);

        uint n_cols = kb_total * 256u;
        uint m_rows = m_tiles_total * 16u;
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;

        for (uint mi = 0u; mi < {mt_per_sg}u; ++mi) {{
            uint m_tile = chunk * {tiles_per_tg}u + mi * {num_sg}u + sg;
            if (m_tile >= m_tiles_total) break;
            uint row = m_tile * 16u + local_r;
            float alpha = float(row_alpha[row]);

            for (uint b0 = 0u; b0 < batch_b; b0 += 4u) {{
                uint rem = batch_b - b0;
                if (rem <= 2u) {{
                    const device float* x0 = x + ulong(b0) * ulong(n_cols);
                    const device float* x1 = x + ulong((rem == 2u) ? (b0 + 1u) : b0) * ulong(n_cols);
                    float2 acc0_0 = float2(0.0f), acc1_0 = float2(0.0f);
                    float2 acc0_1 = float2(0.0f), acc1_1 = float2(0.0f);
                    for (uint kb = kb_start; kb < kb_end; ++kb) {{
                        {_kb_body(2)}
                    }}
                    float2 _as0 = acc0_0 + acc1_0;
                    float s0 = _as0.x + _as0.y;
                    s0 += metal::simd_shuffle_xor(s0, ushort(1));
                    if ((lane & 1u) == 0u) out[{_out_off("b0")}] = s0 * alpha;
                    if (rem == 2u) {{
                        float2 _as1 = acc0_1 + acc1_1;
                        float s1 = _as1.x + _as1.y;
                        s1 += metal::simd_shuffle_xor(s1, ushort(1));
                        if ((lane & 1u) == 0u) out[{_out_off("b0 + 1u")}] = s1 * alpha;
                    }}
                }} else {{
                    const device float* x0 = x + ulong(b0) * ulong(n_cols);
                    const device float* x1 = x + ulong(b0 + 1u) * ulong(n_cols);
                    const device float* x2 = x + ulong(b0 + 2u) * ulong(n_cols);
                    const device float* x3 = x + ulong((rem >= 4u) ? (b0 + 3u) : b0) * ulong(n_cols);
                    float2 acc0_0 = float2(0.0f), acc1_0 = float2(0.0f);
                    float2 acc0_1 = float2(0.0f), acc1_1 = float2(0.0f);
                    float2 acc0_2 = float2(0.0f), acc1_2 = float2(0.0f);
                    float2 acc0_3 = float2(0.0f), acc1_3 = float2(0.0f);
                    for (uint kb = kb_start; kb < kb_end; ++kb) {{
                        {_kb_body(4)}
                    }}
                    float2 _as0 = acc0_0 + acc1_0; float s0 = _as0.x + _as0.y;
                    s0 += metal::simd_shuffle_xor(s0, ushort(1));
                    if ((lane & 1u) == 0u) out[{_out_off("b0")}] = s0 * alpha;
                    float2 _as1 = acc0_1 + acc1_1; float s1 = _as1.x + _as1.y;
                    s1 += metal::simd_shuffle_xor(s1, ushort(1));
                    if ((lane & 1u) == 0u) out[{_out_off("b0 + 1u")}] = s1 * alpha;
                    float2 _as2 = acc0_2 + acc1_2; float s2 = _as2.x + _as2.y;
                    s2 += metal::simd_shuffle_xor(s2, ushort(1));
                    if ((lane & 1u) == 0u) out[{_out_off("b0 + 2u")}] = s2 * alpha;
                    if (rem >= 4u) {{
                        float2 _as3 = acc0_3 + acc1_3; float s3 = _as3.x + _as3.y;
                        s3 += metal::simd_shuffle_xor(s3, ushort(1));
                        if ((lane & 1u) == 0u) out[{_out_off("b0 + 3u")}] = s3 * alpha;
                    }}
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_gemm_smallb_fp32par_{bpw_int}_sg{num_sg}_mt{mt_per_sg}_sk{split_k}",
        input_names=["x", "soa", "lut", "row_alpha"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_gemm_small_b_soa(
    x_rot: mx.array,
    soa: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
    num_sg: int = 2,
    *,
    split_k: Optional[int] = None,
    return_partials: bool = False,
) -> mx.array:
    """Weight-stationary TG8K SoA GEMM for `1 <= B <= 8` -> FP32 `(*batch, m)` (or `[sk, B, m]` when `return_partials=True` and `sk > 1`).

    Supports:
      - Safe clamped FP16 activation conversion (`_safe_fp16_cast`).
      - Optional `split_k in {1, 2, 4, 8}` and `return_partials=True` for fused downstream Split-K reduce.
      - Benchmark-gated `COASTLINE_VERIFY_FP32_PARITY=1` (pure-FP32 `l_tile=4` non-MMA bit-exact with `L=1`).
      - Benchmark-gated `COASTLINE_QWEN4_SMALLB_1ACC=1` (1-acc/SG cooperative Apple7 MMA).
    """
    orig_shape = x_rot.shape
    b = x_rot.size // n
    assert 1 <= b <= 8, f"Expected 1 <= B <= 8, got B={b}"
    x_2d = x_rot.reshape(b, n)
    lut_h = lut if lut.dtype == mx.float16 else lut.astype(mx.float16)
    ra_h = row_alpha if row_alpha.dtype == mx.float16 else row_alpha.astype(mx.float16)
    bpw_int = int(round(float(bpw) * 100))
    mt = m // 16
    kb_total = n // 256
    # Balance GPU core utilization (split_k for small-M tall-K like HC_down 256x8192)
    # against 8 KB LUT amortization (mt_per_sg=4 ONLY for tiny-K like HC_up 8192x256).
    # For kb_total >= 4 (GDN, QSA, LM Head), mt_per_sg=1 maximizes TG wave occupancy.
    if mt <= 32 and kb_total >= 16:
        eff_sg, mt_per_sg, sk_auto = 2, 1, 4
    elif mt <= 16:
        eff_sg, mt_per_sg, sk_auto = 1, 1, 2 if kb_total >= 4 else 1
    elif mt >= 128 and kb_total <= 2:
        eff_sg, mt_per_sg, sk_auto = 4, 4, 1
    elif mt >= 128:
        eff_sg, mt_per_sg, sk_auto = 4, 1, 1
    else:
        eff_sg, mt_per_sg, sk_auto = max(2, min(int(num_sg), 4)), 1, 1

    use_fp32_parity = verify_fp32_parity_enabled()
    if split_k is not None:
        req_sk = min(int(split_k), kb_total)
        sk = 1
        for cand in (8, 4, 2, 1):
            if cand <= req_sk:
                sk = cand
                break
    elif use_fp32_parity and not return_partials:
        # Match L=1 cquant_gemv_soa(..., split_k=1) bit-for-bit without Split-K reassociation.
        sk = 1
    else:
        sk = sk_auto

    out_shape = (sk, b, m) if sk > 1 else (b, m)
    if use_fp32_parity:
        x_f32 = x_2d if x_2d.dtype == mx.float32 else x_2d.astype(mx.float32)
        k = _get_gemm_small_b_fp32_parity_soa_kernel(bpw_int, eff_sg, mt_per_sg, sk)
        tiles_per_tg = eff_sg * mt_per_sg
        n_tg_x = (mt + tiles_per_tg - 1) // tiles_per_tg
        out = k(
            inputs=[x_f32, soa, lut_h, ra_h],
            grid=(n_tg_x * eff_sg * 32, sk, 1),
            threadgroup=(eff_sg * 32, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[mx.float32],
        )[0]
    elif qwen4_smallb_1acc_enabled():
        x_h = _safe_fp16_cast(x_2d)
        num_pairs = 2 if eff_sg >= 2 else 1
        mt_per_pair = mt_per_sg
        k = _get_gemm_small_b_sgmm_1acc_soa_kernel(bpw_int, num_pairs, mt_per_pair, sk)
        tiles_per_tg = num_pairs * mt_per_pair
        n_tg_x = (mt + tiles_per_tg - 1) // tiles_per_tg
        eff_threads = num_pairs * 2 * 32
        out = k(
            inputs=[x_h, soa, lut_h, ra_h],
            grid=(n_tg_x * eff_threads, sk, 1),
            threadgroup=(eff_threads, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[mx.float32],
        )[0]
    else:
        x_h = _safe_fp16_cast(x_2d)
        k = _get_gemm_small_b_sgmm_soa_kernel(bpw_int, eff_sg, mt_per_sg, sk)
        tiles_per_tg = eff_sg * mt_per_sg
        n_tg_x = (mt + tiles_per_tg - 1) // tiles_per_tg
        out = k(
            inputs=[x_h, soa, lut_h, ra_h],
            grid=(n_tg_x * eff_sg * 32, sk, 1),
            threadgroup=(eff_sg * 32, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[mx.float32],
        )[0]

    if sk > 1:
        if return_partials:
            return out
        out = mx.sum(out, axis=0)
    return out.reshape(*orig_shape[:-1], m)


# ==============================================================================
# 4b. Wave 4 (K1): 2-Stage Fused Greedy LM-Head Top-2 Argmax (1 <= B <= 16, 3.00 bpw)
# ==============================================================================

_LM_HEAD_ARGMAX_HEADER = r"""
#include <metal_simdgroup_matrix>

inline bool coastline_is_nan_f32(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

inline bool coastline_argmax_better(
    float cur_val,
    uint cur_idx,
    float best_val,
    uint best_idx
) {
    if (cur_idx == 0xFFFFFFFFu) {
        return false;
    }
    if (best_idx == 0xFFFFFFFFu) {
        return true;
    }
    bool cur_nan = coastline_is_nan_f32(cur_val);
    bool best_nan = coastline_is_nan_f32(best_val);
    if (cur_nan) {
        return (!best_nan) || (cur_idx < best_idx);
    }
    if (best_nan) {
        return false;
    }
    return (cur_val > best_val) || ((cur_val == best_val) && (cur_idx < best_idx));
}

inline void coastline_top2_insert(
    thread float& v1,
    thread uint& i1,
    thread float& v2,
    thread uint& i2,
    float v,
    uint idx
) {
    if (idx == 0xFFFFFFFFu || idx == i1 || idx == i2) {
        return;
    }
    if (coastline_argmax_better(v, idx, v1, i1)) {
        v2 = v1;
        i2 = i1;
        v1 = v;
        i1 = idx;
    } else if (coastline_argmax_better(v, idx, v2, i2)) {
        v2 = v;
        i2 = idx;
    }
}
"""

_LM_HEAD_BOUNDS_CACHE: Dict[int, mx.array] = {}


def _get_lm_head_bounds_u32(valid_vocab: int) -> mx.array:
    arr = _LM_HEAD_BOUNDS_CACHE.get(valid_vocab)
    if arr is None:
        arr = mx.array([int(valid_vocab)], dtype=mx.uint32)
        _LM_HEAD_BOUNDS_CACHE[valid_vocab] = arr
    return arr


@functools.lru_cache(maxsize=1)
def _get_lm_head_argmax_top2_l1_kernel():
    """Stage 1 (`L=1`): 3.00-bpw `tg8k` pack6 GEMV + in-register top-2 reduction (`num_sg=4, 64 rows/TG`).

    Aliases dead 8 KB `tg_lut_u4` for cross-SG reduction (exact 8 KB TG SRAM total).
    Emits `(tile_v1 [1, n_tg], tile_i1 [1, n_tg], tile_v2 [1, n_tg])` (46.6 KB for Qwen4).
    """
    def _t300_up(u_expr: str, up_expr: str, col_expr: str) -> str:
        return f"""{{
            uint _u = ({u_expr});
            uint _up = ({up_expr});
            float4 _xv0 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}));
            float4 _xv1 = *reinterpret_cast<const device float4*>(x_row + ({col_expr}) + 4u);
            acc0 = metal::fma(float2(float(tg_lut[((_up & 0x1FFu) << 3) | (_u >> 21)]),
                                     float(tg_lut[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)])), _xv0.xy, acc0);
            acc1 = metal::fma(float2(float(tg_lut[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)]),
                                     float(tg_lut[(_u >> 12) & 0xFFFu])), _xv0.zw, acc1);
            acc0 = metal::fma(float2(float(tg_lut[(_u >>  9) & 0xFFFu]),
                                     float(tg_lut[(_u >>  6) & 0xFFFu])), _xv1.xy, acc0);
            acc1 = metal::fma(float2(float(tg_lut[(_u >>  3) & 0xFFFu]),
                                     float(tg_lut[ _u        & 0xFFFu])), _xv1.zw, acc1);
        }}"""

    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint sg = tid >> 5;                          // 0..3
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint tg_x = threadgroup_position_in_grid.x;
        uint valid_vocab = bounds[0];
        uint tg_row_base = tg_x * 64u;
        if (tg_row_base >= valid_vocab) {{
            if (tid == 0u) {{
                tile_v1[tg_x] = as_type<float>(0xFF800000u);
                tile_i1[tg_x] = 0xFFFFFFFFu;
                tile_v2[tg_x] = as_type<float>(0xFF800000u);
            }}
            return;
        }}

        uint m_tiles_total = uint(soa_shape[0]);
        uint kb_total = uint(soa_shape[1]);
        uint m_tile = tg_x * 4u + sg;

        threadgroup uint4 tg_lut_u4[512]; // 8 KB LUT, aliased for SG reduction after K-loop
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_lut_u4);
        const device uint4* lut_v4 = reinterpret_cast<const device uint4*>(lut);
        for (uint idx = tid; idx < 512u; idx += 128u) {{
            tg_lut_u4[idx] = lut_v4[idx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float v1 = as_type<float>(0xFF800000u);
        uint  i1 = 0xFFFFFFFFu;
        float v2 = as_type<float>(0xFF800000u);
        uint  i2 = 0xFFFFFFFFu;

        if (m_tile < m_tiles_total) {{
            uint local_r = lane >> 1;
            uint local_c0 = (lane & 1u) << 3;
            const device float* x_row = x;
            float2 acc0 = float2(0.0f);
            float2 acc1 = float2(0.0f);

            for (uint kb = 0u; kb < kb_total; ++kb) {{
                ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
                uint4 c0 = p4[0];
                uint4 c1 = p4[32];
                uint4 c2 = p4[64];
                uint k0 = kb * 256u + local_c0;
                uint _p0 = metal::simd_shuffle(((c0.x >> 8) & 0x1FFu) | (((c0.y >> 16) & 0x1FFu) << 9) | ((((c0.y & 1u) << 8) | (c0.z >> 24)) << 18), ushort(prev_lane));
                uint _p1 = metal::simd_shuffle((c0.z & 0x1FFu) | (((c0.w >> 8) & 0x1FFu) << 9) | (((c1.x >> 16) & 0x1FFu) << 18), ushort(prev_lane));
                uint _p2 = metal::simd_shuffle((((c1.x & 1u) << 8) | (c1.y >> 24)) | ((c1.y & 0x1FFu) << 9) | (((c1.z >> 8) & 0x1FFu) << 18), ushort(prev_lane));
                uint _p3 = metal::simd_shuffle(((c1.w >> 16) & 0x1FFu) | ((((c1.w & 1u) << 8) | (c2.x >> 24)) << 9) | ((c2.x & 0x1FFu) << 18), ushort(prev_lane));
                uint _p4 = metal::simd_shuffle(((c2.y >> 8) & 0x1FFu) | (((c2.z >> 16) & 0x1FFu) << 9) | ((((c2.z & 1u) << 8) | (c2.w >> 24)) << 18), ushort(prev_lane));
                uint _p5 = metal::simd_shuffle(c2.w & 0x1FFu, ushort(prev_lane));
                {_t300_up("c0.x >> 8",                              "_p0",       "k0 +   0u")}
                {_t300_up("((c0.x & 0xFFu) << 16) | (c0.y >> 16)",  "_p0 >> 9",  "k0 +  16u")}
                {_t300_up("((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", "_p0 >> 18", "k0 +  32u")}
                {_t300_up("c0.z & 0xFFFFFFu",                       "_p1",       "k0 +  48u")}
                {_t300_up("c0.w >> 8",                              "_p1 >> 9",  "k0 +  64u")}
                {_t300_up("((c0.w & 0xFFu) << 16) | (c1.x >> 16)",  "_p1 >> 18", "k0 +  80u")}
                {_t300_up("((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", "_p2",       "k0 +  96u")}
                {_t300_up("c1.y & 0xFFFFFFu",                       "_p2 >> 9",  "k0 + 112u")}
                {_t300_up("c1.z >> 8",                              "_p2 >> 18", "k0 + 128u")}
                {_t300_up("((c1.z & 0xFFu) << 16) | (c1.w >> 16)",  "_p3",       "k0 + 144u")}
                {_t300_up("((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", "_p3 >> 9",  "k0 + 160u")}
                {_t300_up("c2.x & 0xFFFFFFu",                       "_p3 >> 18", "k0 + 176u")}
                {_t300_up("c2.y >> 8",                              "_p4",       "k0 + 192u")}
                {_t300_up("((c2.y & 0xFFu) << 16) | (c2.z >> 16)",  "_p4 >> 9",  "k0 + 208u")}
                {_t300_up("((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", "_p4 >> 18", "k0 + 224u")}
                {_t300_up("c2.w & 0xFFFFFFu",                       "_p5",       "k0 + 240u")}
            }}

            float2 _as = acc0 + acc1;
            float acc = _as.x + _as.y;
            acc += metal::simd_shuffle_xor(acc, ushort(1));
            if ((lane & 1u) == 0u) {{
                uint row = m_tile * 16u + local_r;
                if (row < valid_vocab) {{
                    v1 = acc * float(row_alpha[row]);
                    i1 = row;
                }}
            }}
        }}

        // Intra-SG top-2 reduction across the 16 even lanes -> lane 0
        #pragma unroll
        for (ushort offset = 16u; offset >= 2u; offset >>= 1u) {{
            float ov1 = metal::simd_shuffle_down(v1, offset);
            uint  oi1 = metal::simd_shuffle_down(i1, offset);
            float ov2 = metal::simd_shuffle_down(v2, offset);
            uint  oi2 = metal::simd_shuffle_down(i2, offset);
            coastline_top2_insert(v1, i1, v2, i2, ov1, oi1);
            coastline_top2_insert(v1, i1, v2, i2, ov2, oi2);
        }}

        // Alias dead tg_lut_u4 for 4-SG cross-reduction (0 extra TG SRAM!)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_v1 = reinterpret_cast<threadgroup float*>(tg_lut_u4);
        threadgroup uint*  sg_i1 = reinterpret_cast<threadgroup uint*>(tg_lut_u4) + 4u;
        threadgroup float* sg_v2 = reinterpret_cast<threadgroup float*>(tg_lut_u4) + 8u;
        threadgroup uint*  sg_i2 = reinterpret_cast<threadgroup uint*>(tg_lut_u4) + 12u;
        if (lane == 0u) {{
            sg_v1[sg] = v1;
            sg_i1[sg] = i1;
            sg_v2[sg] = v2;
            sg_i2[sg] = i2;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {{
            float rv1 = (lane < 4u) ? sg_v1[lane] : as_type<float>(0xFF800000u);
            uint  ri1 = (lane < 4u) ? sg_i1[lane] : 0xFFFFFFFFu;
            float rv2 = (lane < 4u) ? sg_v2[lane] : as_type<float>(0xFF800000u);
            uint  ri2 = (lane < 4u) ? sg_i2[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (ushort offset = 2u; offset > 0u; offset >>= 1u) {{
                float ov1 = metal::simd_shuffle_down(rv1, offset);
                uint  oi1 = metal::simd_shuffle_down(ri1, offset);
                float ov2 = metal::simd_shuffle_down(rv2, offset);
                uint  oi2 = metal::simd_shuffle_down(ri2, offset);
                coastline_top2_insert(rv1, ri1, rv2, ri2, ov1, oi1);
                coastline_top2_insert(rv1, ri1, rv2, ri2, ov2, oi2);
            }}
            if (lane == 0u) {{
                tile_v1[tg_x] = rv1;
                tile_i1[tg_x] = ri1;
                tile_v2[tg_x] = rv2;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_lm_head_argmax_top2_300_l1",
        input_names=["x", "soa", "lut", "row_alpha", "bounds"],
        output_names=["tile_v1", "tile_i1", "tile_v2"],
        source=source,
        header=_LM_HEAD_ARGMAX_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _get_lm_head_argmax_top2_smallb_kernel():
    """Stage 1 (`2 <= L <= 8`): 3.00-bpw TG8K SGMM + fused 64-row top-2 reduction (`num_sg=4, 3880 TGs`).

    Stores all 4 SGs' `(acc0, acc1)` into `w_tg[4][256]` (512 floats) and reduces 64 rows per token
    in parallel across 4 SGs with 1 single epilogue barrier. Emits `(B, n_tg_x)` `v1, i1, v2` (372.5 KB for L=8).
    """
    def _tile_sgmm(u_expr: str, k_off: int) -> str:
        return f"""{{
            uint _u = ({u_expr});
            uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
            threadgroup half* _wp = w_sg + local_r * 16u + local_c0;
            _wp[0] = tg_lut[((_up & 0x1FFu) << 3) | (_u >> 21)];
            _wp[1] = tg_lut[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)];
            _wp[2] = tg_lut[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)];
            _wp[3] = tg_lut[(_u >> 12) & 0xFFFu];
            _wp[4] = tg_lut[(_u >>  9) & 0xFFFu];
            _wp[5] = tg_lut[(_u >>  6) & 0xFFFu];
            _wp[6] = tg_lut[(_u >>  3) & 0xFFFu];
            _wp[7] = tg_lut[ _u        & 0xFFFu];
            *reinterpret_cast<threadgroup half4*>(x_sg + x_r * 16u + x_c) = x_valid
                ? *reinterpret_cast<const device half4*>(x_lane_row + ulong(kb * 256u + {k_off}u + x_c))
                : half4(half(0.0f));
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            metal::simdgroup_half8x8 xa, wb0, wb1;
            metal::simdgroup_load(xa,  x_sg + 0u,   16ul);
            metal::simdgroup_load(wb0, w_sg + 0u,   16ul, ulong2(0, 0), true);
            metal::simdgroup_load(wb1, w_sg + 128u, 16ul, ulong2(0, 0), true);
            metal::simdgroup_multiply_accumulate(acc0, xa, wb0, acc0);
            metal::simdgroup_multiply_accumulate(acc1, xa, wb1, acc1);
            metal::simdgroup_load(xa,  x_sg + 8u,   16ul);
            metal::simdgroup_load(wb0, w_sg + 8u,   16ul, ulong2(0, 0), true);
            metal::simdgroup_load(wb1, w_sg + 136u, 16ul, ulong2(0, 0), true);
            metal::simdgroup_multiply_accumulate(acc0, xa, wb0, acc0);
            metal::simdgroup_multiply_accumulate(acc1, xa, wb1, acc1);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }}"""

    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint sg = tid >> 5;                          // 0..3
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint tg_x = threadgroup_position_in_grid.x;
        uint m_tiles_total = uint(soa_shape[0]);
        uint kb_total = uint(soa_shape[1]);
        uint batch_b = uint(x_shape[0]);
        uint valid_vocab = bounds[0];
        uint n_tg_x = (m_tiles_total + 3u) >> 2;
        uint tg_row_base = tg_x * 64u;

        if (tg_row_base >= valid_vocab) {{
            if (tid < batch_b) {{
                ulong off = ulong(tid) * ulong(n_tg_x) + ulong(tg_x);
                tile_v1[off] = as_type<float>(0xFF800000u);
                tile_i1[off] = 0xFFFFFFFFu;
                tile_v2[off] = as_type<float>(0xFF800000u);
            }}
            return;
        }}

        threadgroup uint4 tg_u4[512]; // 8 KB LUT
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        alignas(16) threadgroup half w_tg[4][256]; // 2 KB (also 512 floats for epilogue!)
        threadgroup half4 x_tg_h4[4][32];          // 1 KB
        const device uint4* s4 = reinterpret_cast<const device uint4*>(lut);
        for (uint idx = tid; idx < 512u; idx += 128u) tg_u4[idx] = s4[idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint n_cols = kb_total * 256u;
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        uint x_r = lane >> 2;
        uint x_c = (lane & 3u) << 2;
        bool x_valid = (x_r < batch_b);
        const device half* x_lane_row = x_valid ? (x + ulong(x_r) * ulong(n_cols)) : x;
        threadgroup half* w_sg = w_tg[sg];
        threadgroup half* x_sg = reinterpret_cast<threadgroup half*>(x_tg_h4[sg]);
        threadgroup float* c_sg = reinterpret_cast<threadgroup float*>(w_sg);

        uint m_tile = tg_x * 4u + sg;
        if (m_tile < m_tiles_total) {{
            metal::simdgroup_float8x8 acc0 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            metal::simdgroup_float8x8 acc1 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint kb = 0u; kb < kb_total; ++kb) {{
                ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
                uint4 c0 = p4[0];
                uint4 c1 = p4[32];
                uint4 c2 = p4[64];
                {_tile_sgmm("c0.x >> 8", 0)}
                {_tile_sgmm("((c0.x & 0xFFu) << 16) | (c0.y >> 16)", 16)}
                {_tile_sgmm("((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", 32)}
                {_tile_sgmm("c0.z & 0xFFFFFFu", 48)}
                {_tile_sgmm("c0.w >> 8", 64)}
                {_tile_sgmm("((c0.w & 0xFFu) << 16) | (c1.x >> 16)", 80)}
                {_tile_sgmm("((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", 96)}
                {_tile_sgmm("c1.y & 0xFFFFFFu", 112)}
                {_tile_sgmm("c1.z >> 8", 128)}
                {_tile_sgmm("((c1.z & 0xFFu) << 16) | (c1.w >> 16)", 144)}
                {_tile_sgmm("((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", 160)}
                {_tile_sgmm("c2.x & 0xFFFFFFu", 176)}
                {_tile_sgmm("c2.y >> 8", 192)}
                {_tile_sgmm("((c2.y & 0xFFu) << 16) | (c2.z >> 16)", 208)}
                {_tile_sgmm("((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", 224)}
                {_tile_sgmm("c2.w & 0xFFFFFFu", 240)}
            }}

            metal::simdgroup_store(acc0, c_sg, 8ul);
            metal::simdgroup_store(acc1, c_sg + 64u, 8ul);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const threadgroup float* all_c = reinterpret_cast<const threadgroup float*>(w_tg);
        uint row_a = tg_row_base + lane;
        uint row_b = tg_row_base + lane + 32u;
        float alpha_a = (row_a < valid_vocab) ? float(row_alpha[row_a]) : 0.0f;
        float alpha_b = (row_b < valid_vocab) ? float(row_alpha[row_b]) : 0.0f;
        uint c_off_a = (lane >> 4) * 128u + ((lane >> 3) & 1u) * 64u + (lane & 7u);
        uint c_off_b = ((lane + 32u) >> 4) * 128u + (((lane + 32u) >> 3) & 1u) * 64u + (lane & 7u);

        for (uint tok = sg; tok < batch_b; tok += 4u) {{
            float v1 = as_type<float>(0xFF800000u);
            uint  i1 = 0xFFFFFFFFu;
            float v2 = as_type<float>(0xFF800000u);
            uint  i2 = 0xFFFFFFFFu;
            if (row_a < valid_vocab) {{
                coastline_top2_insert(v1, i1, v2, i2, all_c[c_off_a + tok * 8u] * alpha_a, row_a);
            }}
            if (row_b < valid_vocab) {{
                coastline_top2_insert(v1, i1, v2, i2, all_c[c_off_b + tok * 8u] * alpha_b, row_b);
            }}
            #pragma unroll
            for (ushort offset = 16u; offset > 0u; offset >>= 1u) {{
                float ov1 = metal::simd_shuffle_down(v1, offset);
                uint  oi1 = metal::simd_shuffle_down(i1, offset);
                float ov2 = metal::simd_shuffle_down(v2, offset);
                uint  oi2 = metal::simd_shuffle_down(i2, offset);
                coastline_top2_insert(v1, i1, v2, i2, ov1, oi1);
                coastline_top2_insert(v1, i1, v2, i2, ov2, oi2);
            }}
            if (lane == 0u) {{
                ulong off = ulong(tok) * ulong(n_tg_x) + ulong(tg_x);
                tile_v1[off] = v1;
                tile_i1[off] = i1;
                tile_v2[off] = v2;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_lm_head_argmax_top2_300_smallb",
        input_names=["x", "soa", "lut", "row_alpha", "bounds"],
        output_names=["tile_v1", "tile_i1", "tile_v2"],
        source=source,
        header=_LM_HEAD_ARGMAX_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _get_lm_head_argmax_top2_l16_kernel():
    """Stage 1 (`9 <= L <= 16`): 4 SGs cooperate on 2 `m_tile`s (32 rows/TG, 7,760 tiles for Qwen4).

    SG 0 & SG 2 compute `tok 0..7` for `m_local=0, 1`; SG 1 & SG 3 compute `tok 8..15` for `m_local=0, 1`.
    Double-pumped K-pair decode means each weight tile is decoded ONCE across the TG with <= 2 accs/SG
    and strictly 11.0 KB TG SRAM. Emits `(B, n_tg_x)` `v1, i1, v2`.
    """
    def _pair_l16(u_even: str, u_odd: str, k_even: int) -> str:
        return f"""{{
            if (m_valid) {{
                uint _u = (k_sub == 0u) ? ({u_even}) : ({u_odd});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                threadgroup half* _wp = w_dec_dst + local_r * 16u + local_c0;
                _wp[0] = tg_lut[((_up & 0x1FFu) << 3) | (_u >> 21)];
                _wp[1] = tg_lut[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)];
                _wp[2] = tg_lut[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)];
                _wp[3] = tg_lut[(_u >> 12) & 0xFFFu];
                _wp[4] = tg_lut[(_u >>  9) & 0xFFFu];
                _wp[5] = tg_lut[(_u >>  6) & 0xFFFu];
                _wp[6] = tg_lut[(_u >>  3) & 0xFFFu];
                _wp[7] = tg_lut[ _u        & 0xFFFu];
            }}
            x_tg_h4[x_load_tok_half][x_load_k_sub][lane] = x_load_valid
                ? *reinterpret_cast<const device half4*>(x_load_ptr + ulong(kb * 256u + {k_even}u + x_load_k_sub * 16u + x_load_c))
                : half4(half(0.0f));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (m_valid) {{
                threadgroup half* _w0 = w_tg[m_local][0];
                threadgroup half* _w1 = w_tg[m_local][1];
                metal::simdgroup_half8x8 xa, wb0, wb1;
                // Sub-tile 0 (k_even)
                metal::simdgroup_load(xa,  x_mma0 + 0u,  16ul);
                metal::simdgroup_load(wb0, _w0 + 0u,     16ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb1, _w0 + 128u,   16ul, ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc0, xa, wb0, acc0);
                metal::simdgroup_multiply_accumulate(acc1, xa, wb1, acc1);
                metal::simdgroup_load(xa,  x_mma0 + 8u,  16ul);
                metal::simdgroup_load(wb0, _w0 + 8u,     16ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb1, _w0 + 136u,   16ul, ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc0, xa, wb0, acc0);
                metal::simdgroup_multiply_accumulate(acc1, xa, wb1, acc1);
                // Sub-tile 1 (k_odd)
                metal::simdgroup_load(xa,  x_mma1 + 0u,  16ul);
                metal::simdgroup_load(wb0, _w1 + 0u,     16ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb1, _w1 + 128u,   16ul, ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc0, xa, wb0, acc0);
                metal::simdgroup_multiply_accumulate(acc1, xa, wb1, acc1);
                metal::simdgroup_load(xa,  x_mma1 + 8u,  16ul);
                metal::simdgroup_load(wb0, _w1 + 8u,     16ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb1, _w1 + 136u,   16ul, ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc0, xa, wb0, acc0);
                metal::simdgroup_multiply_accumulate(acc1, xa, wb1, acc1);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}"""

    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint sg = tid >> 5;                          // 0..3
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint tg_x = threadgroup_position_in_grid.x;
        uint m_tiles_total = uint(soa_shape[0]);
        uint kb_total = uint(soa_shape[1]);
        uint batch_b = uint(x_shape[0]);
        uint valid_vocab = bounds[0];
        uint n_tg_x = (m_tiles_total + 1u) >> 1;
        uint tg_row_base = tg_x * 32u;

        if (tg_row_base >= valid_vocab) {{
            if (tid < batch_b) {{
                ulong off = ulong(tid) * ulong(n_tg_x) + ulong(tg_x);
                tile_v1[off] = as_type<float>(0xFF800000u);
                tile_i1[off] = 0xFFFFFFFFu;
                tile_v2[off] = as_type<float>(0xFF800000u);
            }}
            return;
        }}

        threadgroup uint4 tg_u4[512]; // 8 KB LUT
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        alignas(16) threadgroup half w_tg[2][2][256]; // 2 KB (also 512 floats for epilogue!)
        threadgroup half4 x_tg_h4[2][2][32];          // 1 KB ([tok_half][k_sub][32])
        const device uint4* s4 = reinterpret_cast<const device uint4*>(lut);
        for (uint idx = tid; idx < 512u; idx += 128u) tg_u4[idx] = s4[idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint n_cols = kb_total * 256u;
        uint m_local = sg >> 1;   // 0 for SG 0,1; 1 for SG 2,3
        uint tok_half = sg & 1u;  // 0 for tok 0..7 (SG 0,2); 1 for tok 8..15 (SG 1,3)
        uint k_sub = tok_half;    // SG 0,2 decode k_even; SG 1,3 decode k_odd
        uint m_tile = tg_x * 2u + m_local;
        bool m_valid = (m_tile < m_tiles_total);

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        uint x_load_tok_half = sg & 1u;
        uint x_load_k_sub = sg >> 1;
        uint x_load_row = x_load_tok_half * 8u + (lane >> 2);
        uint x_load_c = (lane & 3u) << 2;
        bool x_load_valid = (x_load_row < batch_b);
        const device half* x_load_ptr = x_load_valid ? (x + ulong(x_load_row) * ulong(n_cols)) : x;

        threadgroup half* w_dec_dst = w_tg[m_local][k_sub];
        threadgroup half* x_mma0 = reinterpret_cast<threadgroup half*>(x_tg_h4[tok_half][0]);
        threadgroup half* x_mma1 = reinterpret_cast<threadgroup half*>(x_tg_h4[tok_half][1]);

        metal::simdgroup_float8x8 acc0 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        metal::simdgroup_float8x8 acc1 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kb = 0u; kb < kb_total; ++kb) {{
            uint4 c0 = uint4(0u);
            uint4 c1 = uint4(0u);
            uint4 c2 = uint4(0u);
            if (m_valid) {{
                ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
                c0 = p4[0];
                c1 = p4[32];
                c2 = p4[64];
            }}
            {_pair_l16("c0.x >> 8", "((c0.x & 0xFFu) << 16) | (c0.y >> 16)", 0)}
            {_pair_l16("((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", "c0.z & 0xFFFFFFu", 32)}
            {_pair_l16("c0.w >> 8", "((c0.w & 0xFFu) << 16) | (c1.x >> 16)", 64)}
            {_pair_l16("((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", "c1.y & 0xFFFFFFu", 96)}
            {_pair_l16("c1.z >> 8", "((c1.z & 0xFFu) << 16) | (c1.w >> 16)", 128)}
            {_pair_l16("((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", "c2.x & 0xFFFFFFu", 160)}
            {_pair_l16("c2.y >> 8", "((c2.y & 0xFFu) << 16) | (c2.z >> 16)", 192)}
            {_pair_l16("((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", "c2.w & 0xFFFFFFu", 224)}
        }}

        threadgroup float* all_c = reinterpret_cast<threadgroup float*>(w_tg);
        if (m_valid) {{
            threadgroup float* c_sg = all_c + sg * 128u;
            metal::simdgroup_store(acc0, c_sg, 8ul);
            metal::simdgroup_store(acc1, c_sg + 64u, 8ul);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint row = tg_row_base + lane;
        float my_alpha = (row < valid_vocab) ? float(row_alpha[row]) : 0.0f;
        uint r_m = lane >> 4;
        uint r_hi = (lane >> 3) & 1u;
        uint r_lo = lane & 7u;

        for (uint tok = sg; tok < batch_b; tok += 4u) {{
            uint tok_h = tok >> 3;
            uint tok_l = tok & 7u;
            uint src_sg = r_m * 2u + tok_h;
            float v1 = as_type<float>(0xFF800000u);
            uint  i1 = 0xFFFFFFFFu;
            float v2 = as_type<float>(0xFF800000u);
            uint  i2 = 0xFFFFFFFFu;
            if (row < valid_vocab) {{
                v1 = all_c[src_sg * 128u + r_hi * 64u + tok_l * 8u + r_lo] * my_alpha;
                i1 = row;
            }}
            #pragma unroll
            for (ushort offset = 16u; offset > 0u; offset >>= 1u) {{
                float ov1 = metal::simd_shuffle_down(v1, offset);
                uint  oi1 = metal::simd_shuffle_down(i1, offset);
                float ov2 = metal::simd_shuffle_down(v2, offset);
                uint  oi2 = metal::simd_shuffle_down(i2, offset);
                coastline_top2_insert(v1, i1, v2, i2, ov1, oi1);
                coastline_top2_insert(v1, i1, v2, i2, ov2, oi2);
            }}
            if (lane == 0u) {{
                ulong off = ulong(tok) * ulong(n_tg_x) + ulong(tg_x);
                tile_v1[off] = v1;
                tile_i1[off] = i1;
                tile_v2[off] = v2;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_lm_head_argmax_top2_300_l16",
        input_names=["x", "soa", "lut", "row_alpha", "bounds"],
        output_names=["tile_v1", "tile_i1", "tile_v2"],
        source=source,
        header=_LM_HEAD_ARGMAX_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _get_lm_head_argmax_top2_stage2_kernel():
    """Stage 2 (`Grid=(256, B, 1), TG=(256, 1, 1)`): exact global top-2 reduction from Stage 1 tile outputs."""
    source = r"""
        const uint tid = thread_position_in_threadgroup.x; // 0..255
        const uint sg = tid >> 5;                          // 0..7
        const uint lane = tid & 31u;                       // 0..31
        const uint row = threadgroup_position_in_grid.y;   // 0..B-1
        const uint n_tiles = uint(tile_v1_shape[1]);
        const ulong base = ulong(row) * ulong(n_tiles);

        float v1 = as_type<float>(0xFF800000u);
        uint  i1 = 0xFFFFFFFFu;
        float v2 = as_type<float>(0xFF800000u);
        uint  i2 = 0xFFFFFFFFu;

        for (uint p = tid; p < n_tiles; p += 256u) {
            uint idx1 = tile_i1[base + ulong(p)];
            if (idx1 != 0xFFFFFFFFu) {
                float val1 = tile_v1[base + ulong(p)];
                float val2 = tile_v2[base + ulong(p)];
                coastline_top2_insert(v1, i1, v2, i2, val1, idx1);
                coastline_top2_insert(v1, i1, v2, i2, val2, 0x80000000u | p);
            }
        }

        #pragma unroll
        for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
            float ov1 = metal::simd_shuffle_down(v1, offset);
            uint  oi1 = metal::simd_shuffle_down(i1, offset);
            float ov2 = metal::simd_shuffle_down(v2, offset);
            uint  oi2 = metal::simd_shuffle_down(i2, offset);
            coastline_top2_insert(v1, i1, v2, i2, ov1, oi1);
            coastline_top2_insert(v1, i1, v2, i2, ov2, oi2);
        }

        threadgroup float sg_v1[8];
        threadgroup uint  sg_i1[8];
        threadgroup float sg_v2[8];
        threadgroup uint  sg_i2[8];
        if (lane == 0u) {
            sg_v1[sg] = v1;
            sg_i1[sg] = i1;
            sg_v2[sg] = v2;
            sg_i2[sg] = i2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float rv1 = (lane < 8u) ? sg_v1[lane] : as_type<float>(0xFF800000u);
            uint  ri1 = (lane < 8u) ? sg_i1[lane] : 0xFFFFFFFFu;
            float rv2 = (lane < 8u) ? sg_v2[lane] : as_type<float>(0xFF800000u);
            uint  ri2 = (lane < 8u) ? sg_i2[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (ushort offset = 4u; offset > 0u; offset >>= 1u) {
                float ov1 = metal::simd_shuffle_down(rv1, offset);
                uint  oi1 = metal::simd_shuffle_down(ri1, offset);
                float ov2 = metal::simd_shuffle_down(rv2, offset);
                uint  oi2 = metal::simd_shuffle_down(ri2, offset);
                coastline_top2_insert(rv1, ri1, rv2, ri2, ov1, oi1);
                coastline_top2_insert(rv1, ri1, rv2, ri2, ov2, oi2);
            }
            if (lane == 0u) {
                top1_idx[row] = ri1;
                top1_val[row] = rv1;
                top2_val[row] = rv2;
            }
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_lm_head_argmax_top2_stage2",
        input_names=["tile_v1", "tile_i1", "tile_v2"],
        output_names=["top1_idx", "top1_val", "top2_val"],
        source=source,
        header=_LM_HEAD_ARGMAX_HEADER,
        ensure_row_contiguous=True,
    )


def cquant_lm_head_argmax_top2_soa(
    x_rot: mx.array,
    soa: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    *,
    valid_vocab: Optional[int] = None,
    bpw: float = 3.0,
) -> Tuple[mx.array, mx.array, mx.array]:
    """2-stage fused 3.00-bpw SoA LM head returning `(top1_idx [B] uint32, top1_val [B] float32, top2_val [B] float32)`.

    Eliminates materializing `[B, 248320]` logits in DRAM while masking `row < valid_vocab`
    in-register and preserving exact tie/NaN/top-2 bit-parity with dense `cquant_gemv_soa`
    (`L=1`) / `cquant_gemm_small_b_soa` (`L=2..16`) + `parallel_argmax_top2`.

    Args:
        x_rot: `(*batch, n)` rotated hidden states (`1 <= B <= 16`).
        soa: `[m // 16, n // 256, ...]` 3.00-bpw lane-disjoint SoA weights.
        lut: `[4096]` FP16 LUT.
        row_alpha: `[m]` FP16 row scale vector.
        m: Full padded vocab size (multiple of 16, e.g. `248320`).
        n: Hidden dimension (multiple of 256, e.g. `2048`).
        valid_vocab: Optional active vocab size (`<= m`, e.g. `248077` for Qwen4). Defaults to `m`.
        bpw: Must be `3.0` (`300`).

    Returns:
        `(top1_idx [B] uint32, top1_val [B] float32, top2_val [B] float32)`.
    """
    bpw_int = int(round(float(bpw) * 100))
    assert bpw_int == 300, f"cquant_lm_head_argmax_top2_soa requires 3.00 bpw, got {bpw}"
    assert m > 0 and m % 16 == 0, f"Expected m % 16 == 0, got m={m}"
    assert n > 0 and n % 256 == 0, f"Expected n % 256 == 0, got n={n}"
    b = x_rot.size // n
    assert 1 <= b <= 16, f"Expected 1 <= B <= 16, got B={b}"

    eff_valid = m if valid_vocab is None else max(1, min(int(valid_vocab), m))
    bounds = _get_lm_head_bounds_u32(eff_valid)
    lut_h = lut if lut.dtype == mx.float16 else lut.astype(mx.float16)
    ra_h = row_alpha if row_alpha.dtype == mx.float16 else row_alpha.astype(mx.float16)
    mt = m // 16

    if b == 1:
        n_tg_x = (mt + 3) // 4
        x1 = x_rot.reshape(n).astype(mx.float32)
        k1 = _get_lm_head_argmax_top2_l1_kernel()
        tile_v1, tile_i1, tile_v2 = k1(
            inputs=[x1, soa, lut_h, ra_h, bounds],
            grid=(n_tg_x * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, n_tg_x), (1, n_tg_x), (1, n_tg_x)],
            output_dtypes=[mx.float32, mx.uint32, mx.float32],
        )
    elif b <= 8:
        n_tg_x = (mt + 3) // 4
        x_h = _safe_fp16_cast(x_rot.reshape(b, n))
        k1 = _get_lm_head_argmax_top2_smallb_kernel()
        tile_v1, tile_i1, tile_v2 = k1(
            inputs=[x_h, soa, lut_h, ra_h, bounds],
            grid=(n_tg_x * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(b, n_tg_x), (b, n_tg_x), (b, n_tg_x)],
            output_dtypes=[mx.float32, mx.uint32, mx.float32],
        )
    else:
        n_tg_x = (mt + 1) // 2
        x_h = _safe_fp16_cast(x_rot.reshape(b, n))
        k1 = _get_lm_head_argmax_top2_l16_kernel()
        tile_v1, tile_i1, tile_v2 = k1(
            inputs=[x_h, soa, lut_h, ra_h, bounds],
            grid=(n_tg_x * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(b, n_tg_x), (b, n_tg_x), (b, n_tg_x)],
            output_dtypes=[mx.float32, mx.uint32, mx.float32],
        )

    k2 = _get_lm_head_argmax_top2_stage2_kernel()
    top1_idx, top1_val, top2_val = k2(
        inputs=[tile_v1, tile_i1, tile_v2],
        grid=(256, b, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b,), (b,), (b,)],
        output_dtypes=[mx.uint32, mx.float32, mx.float32],
    )
    return top1_idx, top1_val, top2_val


def cquant_linear_rot(
    x_rot: mx.array,
    packed: Optional[mx.array],
    soa: Optional[mx.array],
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
    lut_mode: str = "l1_8k",
    paired_lut: Optional[mx.array] = None,
    split_k: int = 1,
    num_sg: int = 2,
    mt_per_sg: int = 1,
) -> mx.array:
    """Unified rotated Coastline linear `(x_rot @ Q^T) * row_alpha` returning FP32 `(*batch, m)`."""
    orig_shape = x_rot.shape
    b = x_rot.size // n
    if b == 1:
        if soa is not None:
            use_lut = paired_lut if (lut_mode == "paired" and paired_lut is not None) else lut
            use_mode = lut_mode if (lut_mode != "paired" or paired_lut is not None) else "l1_8k"
            return cquant_gemv_soa(x_rot, soa, use_lut, row_alpha, m, n, bpw, use_mode, split_k, num_sg, mt_per_sg)
        assert packed is not None
        return cquant_gemv_raw(x_rot, packed, lut, row_alpha, m, n, bpw)
    if 2 <= b <= 8 and soa is not None:
        return cquant_gemm_small_b_soa(x_rot, soa, lut, row_alpha, m, n, bpw, num_sg=num_sg)
    if (
        b > 8
        and soa is not None
        and qwen4_fused_prefill_mma_enabled()
        and round(float(bpw), 2) in (2.0, 3.0)
        and m % 16 == 0
        and n % 256 == 0
    ):
        return cquant_prefill_mma_soa(x_rot, soa, lut, row_alpha, m, n, bpw)
    # Prefill (B > 8): native FP16 matmul on Apple G13 (when enabled), else BF16 -> FP32 row_alpha
    use_fp16 = (b > 8) and qwen4_fp16_prefill_enabled()
    mm_dtype = mx.float16 if use_fp16 else mx.bfloat16
    if soa is not None:
        q_mat = unpack_soa_to_dense_mlx(soa, lut, m, n, bpw, out_dtype=mm_dtype)
    else:
        assert packed is not None, "Either soa or raw packed tensor required for prefill"
        q_mat = unpack_cquant_to_dense_mlx(packed, lut, m, n, bpw, out_dtype=mm_dtype)
    x2 = x_rot.reshape(b, n)
    x_mm = _safe_fp16_cast(x2) if use_fp16 else (x2 if x2.dtype == mx.bfloat16 else x2.astype(mx.bfloat16))
    y_raw = mx.matmul(x_mm, q_mat.T).astype(mx.float32)
    y_rot = y_raw * row_alpha.astype(mx.float32)
    return y_rot.reshape(*orig_shape[:-1], m)


# ==============================================================================
# 6. Hybrid Grouped MoE Prefill Kernels (Small Register-Pure 1..4 + Fused SGMM8)
# ==============================================================================

_MOE_SGMM_HEADER = """
#include <metal_simdgroup_matrix>
"""


_MOE_PF_SMALL_HEADER = """
template <uint B>
inline void moe_pf_tile_200(
    uint u, uint prev_lane, const threadgroup half* tg_lut,
    const device half* x_base, uint n_cols, uint c_off, thread float (&acc)[B])
{
    uint up = metal::simd_shuffle(u, ushort(prev_lane));
    uint w26 = ((up & 0x3FFu) << 16) | u;
    float w0 = float(tg_lut[(w26 >> 14) & 0xFFFu]);
    float w1 = float(tg_lut[(w26 >> 12) & 0xFFFu]);
    float w2 = float(tg_lut[(w26 >> 10) & 0xFFFu]);
    float w3 = float(tg_lut[(w26 >>  8) & 0xFFFu]);
    float w4 = float(tg_lut[(w26 >>  6) & 0xFFFu]);
    float w5 = float(tg_lut[(w26 >>  4) & 0xFFFu]);
    float w6 = float(tg_lut[(w26 >>  2) & 0xFFFu]);
    float w7 = float(tg_lut[ w26        & 0xFFFu]);
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < B; ++b) {
        const device half* xr = x_base + ulong(b) * ulong(n_cols) + c_off;
        float4 v0 = float4(*reinterpret_cast<const device half4*>(xr));
        float4 v1 = float4(*reinterpret_cast<const device half4*>(xr + 4u));
        acc[b] = metal::fma(w0, v0.x, acc[b]); acc[b] = metal::fma(w1, v0.y, acc[b]);
        acc[b] = metal::fma(w2, v0.z, acc[b]); acc[b] = metal::fma(w3, v0.w, acc[b]);
        acc[b] = metal::fma(w4, v1.x, acc[b]); acc[b] = metal::fma(w5, v1.y, acc[b]);
        acc[b] = metal::fma(w6, v1.z, acc[b]); acc[b] = metal::fma(w7, v1.w, acc[b]);
    }
}

template <uint B>
inline void moe_pf_run_200(
    const device uint32_t* src_soa, ulong exp_mt_base, uint kb_total,
    uint lane, uint prev_lane, uint local_c0,
    const threadgroup half* tg_lut, const device half* x_base, uint n_cols,
    device float* dst, uint t_off, uint m_rows, uint row, float alpha)
{
    float acc[B];
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < B; ++b) acc[b] = 0.0f;
    for (uint kb = 0u; kb < kb_total; ++kb) {
        ulong blk = exp_mt_base + ulong(kb);
        const device uint4* p4 = reinterpret_cast<const device uint4*>(src_soa) + (blk * 2ul) * 32ul + ulong(lane);
        uint4 c0 = p4[0]; uint4 c1 = p4[32];
        uint k0 = kb * 256u + local_c0;
        moe_pf_tile_200<B>(c0.x >> 16,     prev_lane, tg_lut, x_base, n_cols, k0 +   0u, acc);
        moe_pf_tile_200<B>(c0.x & 0xFFFFu, prev_lane, tg_lut, x_base, n_cols, k0 +  16u, acc);
        moe_pf_tile_200<B>(c0.y >> 16,     prev_lane, tg_lut, x_base, n_cols, k0 +  32u, acc);
        moe_pf_tile_200<B>(c0.y & 0xFFFFu, prev_lane, tg_lut, x_base, n_cols, k0 +  48u, acc);
        moe_pf_tile_200<B>(c0.z >> 16,     prev_lane, tg_lut, x_base, n_cols, k0 +  64u, acc);
        moe_pf_tile_200<B>(c0.z & 0xFFFFu, prev_lane, tg_lut, x_base, n_cols, k0 +  80u, acc);
        moe_pf_tile_200<B>(c0.w >> 16,     prev_lane, tg_lut, x_base, n_cols, k0 +  96u, acc);
        moe_pf_tile_200<B>(c0.w & 0xFFFFu, prev_lane, tg_lut, x_base, n_cols, k0 + 112u, acc);
        moe_pf_tile_200<B>(c1.x >> 16,     prev_lane, tg_lut, x_base, n_cols, k0 + 128u, acc);
        moe_pf_tile_200<B>(c1.x & 0xFFFFu, prev_lane, tg_lut, x_base, n_cols, k0 + 144u, acc);
        moe_pf_tile_200<B>(c1.y >> 16,     prev_lane, tg_lut, x_base, n_cols, k0 + 160u, acc);
        moe_pf_tile_200<B>(c1.y & 0xFFFFu, prev_lane, tg_lut, x_base, n_cols, k0 + 176u, acc);
        moe_pf_tile_200<B>(c1.z >> 16,     prev_lane, tg_lut, x_base, n_cols, k0 + 192u, acc);
        moe_pf_tile_200<B>(c1.z & 0xFFFFu, prev_lane, tg_lut, x_base, n_cols, k0 + 208u, acc);
        moe_pf_tile_200<B>(c1.w >> 16,     prev_lane, tg_lut, x_base, n_cols, k0 + 224u, acc);
        moe_pf_tile_200<B>(c1.w & 0xFFFFu, prev_lane, tg_lut, x_base, n_cols, k0 + 240u, acc);
    }
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < B; ++b) {
        acc[b] += metal::simd_shuffle_xor(acc[b], ushort(1));
        if ((lane & 1u) == 0u) dst[ulong(t_off + b) * ulong(m_rows) + ulong(row)] = acc[b] * alpha;
    }
}

template <uint B>
inline void moe_pf_tile_300(
    uint u, uint prev_lane, const threadgroup half* tg_lut,
    const device half* x_base, uint n_cols, uint c_off, thread float (&acc)[B])
{
    uint up = metal::simd_shuffle(u, ushort(prev_lane));
    float w0 = float(tg_lut[((up & 0x1FFu) << 3) | (u >> 21)]);
    float w1 = float(tg_lut[((up & 0x3Fu) << 6) | ((u >> 18) & 0x3Fu)]);
    float w2 = float(tg_lut[((up & 0x7u) << 9) | ((u >> 15) & 0x1FFu)]);
    float w3 = float(tg_lut[(u >> 12) & 0xFFFu]);
    float w4 = float(tg_lut[(u >>  9) & 0xFFFu]);
    float w5 = float(tg_lut[(u >>  6) & 0xFFFu]);
    float w6 = float(tg_lut[(u >>  3) & 0xFFFu]);
    float w7 = float(tg_lut[ u        & 0xFFFu]);
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < B; ++b) {
        const device half* xr = x_base + ulong(b) * ulong(n_cols) + c_off;
        float4 v0 = float4(*reinterpret_cast<const device half4*>(xr));
        float4 v1 = float4(*reinterpret_cast<const device half4*>(xr + 4u));
        acc[b] = metal::fma(w0, v0.x, acc[b]); acc[b] = metal::fma(w1, v0.y, acc[b]);
        acc[b] = metal::fma(w2, v0.z, acc[b]); acc[b] = metal::fma(w3, v0.w, acc[b]);
        acc[b] = metal::fma(w4, v1.x, acc[b]); acc[b] = metal::fma(w5, v1.y, acc[b]);
        acc[b] = metal::fma(w6, v1.z, acc[b]); acc[b] = metal::fma(w7, v1.w, acc[b]);
    }
}

template <uint B>
inline void moe_pf_run_300(
    const device uint32_t* down_soa, ulong exp_mt_base, uint kb_total,
    uint lane, uint prev_lane, uint local_c0,
    const threadgroup half* tg_lut, const device half* x_base, uint n_cols,
    device float* d_out, uint t_off, uint m_rows, uint row, float alpha)
{
    float acc[B];
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < B; ++b) acc[b] = 0.0f;
    for (uint kb = 0u; kb < kb_total; ++kb) {
        ulong blk = exp_mt_base + ulong(kb);
        const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk * 3ul) * 32ul + ulong(lane);
        uint4 c0 = p4[0]; uint4 c1 = p4[32]; uint4 c2 = p4[64];
        uint k0 = kb * 256u + local_c0;
        moe_pf_tile_300<B>(c0.x >> 8,                              prev_lane, tg_lut, x_base, n_cols, k0 +   0u, acc);
        moe_pf_tile_300<B>(((c0.x & 0xFFu) << 16) | (c0.y >> 16),  prev_lane, tg_lut, x_base, n_cols, k0 +  16u, acc);
        moe_pf_tile_300<B>(((c0.y & 0xFFFFu) << 8) | (c0.z >> 24), prev_lane, tg_lut, x_base, n_cols, k0 +  32u, acc);
        moe_pf_tile_300<B>(c0.z & 0xFFFFFFu,                       prev_lane, tg_lut, x_base, n_cols, k0 +  48u, acc);
        moe_pf_tile_300<B>(c0.w >> 8,                              prev_lane, tg_lut, x_base, n_cols, k0 +  64u, acc);
        moe_pf_tile_300<B>(((c0.w & 0xFFu) << 16) | (c1.x >> 16),  prev_lane, tg_lut, x_base, n_cols, k0 +  80u, acc);
        moe_pf_tile_300<B>(((c1.x & 0xFFFFu) << 8) | (c1.y >> 24), prev_lane, tg_lut, x_base, n_cols, k0 +  96u, acc);
        moe_pf_tile_300<B>(c1.y & 0xFFFFFFu,                       prev_lane, tg_lut, x_base, n_cols, k0 + 112u, acc);
        moe_pf_tile_300<B>(c1.z >> 8,                              prev_lane, tg_lut, x_base, n_cols, k0 + 128u, acc);
        moe_pf_tile_300<B>(((c1.z & 0xFFu) << 16) | (c1.w >> 16),  prev_lane, tg_lut, x_base, n_cols, k0 + 144u, acc);
        moe_pf_tile_300<B>(((c1.w & 0xFFFFu) << 8) | (c2.x >> 24), prev_lane, tg_lut, x_base, n_cols, k0 + 160u, acc);
        moe_pf_tile_300<B>(c2.x & 0xFFFFFFu,                       prev_lane, tg_lut, x_base, n_cols, k0 + 176u, acc);
        moe_pf_tile_300<B>(c2.y >> 8,                              prev_lane, tg_lut, x_base, n_cols, k0 + 192u, acc);
        moe_pf_tile_300<B>(((c2.y & 0xFFu) << 16) | (c2.z >> 16),  prev_lane, tg_lut, x_base, n_cols, k0 + 208u, acc);
        moe_pf_tile_300<B>(((c2.z & 0xFFFFu) << 8) | (c2.w >> 24), prev_lane, tg_lut, x_base, n_cols, k0 + 224u, acc);
        moe_pf_tile_300<B>(c2.w & 0xFFFFFFu,                       prev_lane, tg_lut, x_base, n_cols, k0 + 240u, acc);
    }
    MLX_MTL_PRAGMA_UNROLL
    for (uint b = 0u; b < B; ++b) {
        acc[b] += metal::simd_shuffle_xor(acc[b], ushort(1));
        if ((lane & 1u) == 0u) d_out[ulong(t_off + b) * ulong(m_rows) + ulong(row)] = acc[b] * alpha;
    }
}
"""


@functools.lru_cache(maxsize=None)
def _get_moe_prefill_small_reg_gu_kernel(num_sg: int = 4, mt_per_sg: int = 1):
    """Weight-stationary TG8K 2-bit Gate+Up for 1..4 tokens/expert (zero dense weight expansion, pure registers)."""
    n_threads = num_sg * 32
    tiles_per_tg = num_sg * mt_per_sg
    src = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint chunk = threadgroup_position_in_grid.x;
        uint g_gu = threadgroup_position_in_grid.y;
        uint n_tiles = uint(tile_e_shape[0]);
        bool is_up = (g_gu >= n_tiles);
        uint g = is_up ? (g_gu - n_tiles) : g_gu;
        uint e_idx = uint(tile_e[g]);
        uint t_off = tile_off[g];
        uint t_len = uint(tile_len[g]);

        uint mt_total = uint(gate_soa_shape[1]);
        uint kb_total = uint(gate_soa_shape[2]);
        uint m_rows = mt_total * 16u;
        uint n_cols = kb_total * 256u;

        uint cid = uint(is_up ? up_cid[e_idx] : gate_cid[e_idx]);
        threadgroup uint4 tg_u4[512];
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        const device uint4* s4 = reinterpret_cast<const device uint4*>((is_up ? up_luts : gate_luts) + ulong(cid) * 4096ul);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        const device uint32_t* src_soa = is_up ? up_soa : gate_soa;
        const device half* src_alpha = (is_up ? up_alpha : gate_alpha) + ulong(e_idx) * ulong(m_rows);
        const device half* x_base = x_sorted + ulong(t_off) * ulong(n_cols);
        device float* dst = is_up ? u_out : g_out;

        for (uint mi = 0u; mi < {mt_per_sg}u; ++mi) {{
            uint m_tile = chunk * {tiles_per_tg}u + mi * {num_sg}u + sg;
            if (m_tile >= mt_total) break;
            uint row = m_tile * 16u + local_r;
            float alpha = float(src_alpha[row]);
            ulong exp_mt_base = (ulong(e_idx) * ulong(mt_total) + ulong(m_tile)) * ulong(kb_total);
            if (t_len == 1u) moe_pf_run_200<1>(src_soa, exp_mt_base, kb_total, lane, prev_lane, local_c0, tg_lut, x_base, n_cols, dst, t_off, m_rows, row, alpha);
            else if (t_len == 2u) moe_pf_run_200<2>(src_soa, exp_mt_base, kb_total, lane, prev_lane, local_c0, tg_lut, x_base, n_cols, dst, t_off, m_rows, row, alpha);
            else if (t_len == 3u) moe_pf_run_200<3>(src_soa, exp_mt_base, kb_total, lane, prev_lane, local_c0, tg_lut, x_base, n_cols, dst, t_off, m_rows, row, alpha);
            else moe_pf_run_200<4>(src_soa, exp_mt_base, kb_total, lane, prev_lane, local_c0, tg_lut, x_base, n_cols, dst, t_off, m_rows, row, alpha);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_pf_small_gu_sg{num_sg}_mt{mt_per_sg}",
        input_names=[
            "x_sorted", "tile_e", "tile_off", "tile_len",
            "gate_soa", "gate_luts", "gate_alpha", "gate_cid",
            "up_soa", "up_luts", "up_alpha", "up_cid",
        ],
        output_names=["g_out", "u_out"],
        source=src,
        header=_MOE_PF_SMALL_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_moe_prefill_small_reg_dn_kernel(num_sg: int = 4, mt_per_sg: int = 2):
    """Weight-stationary TG8K 3-bit Down for 1..4 tokens/expert (zero dense weight expansion, pure registers)."""
    n_threads = num_sg * 32
    tiles_per_tg = num_sg * mt_per_sg
    src = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint chunk = threadgroup_position_in_grid.x;
        uint g = threadgroup_position_in_grid.y;
        uint e_idx = uint(tile_e[g]);
        uint t_off = tile_off[g];
        uint t_len = uint(tile_len[g]);

        uint mt_total = uint(down_soa_shape[1]);
        uint kb_total = uint(down_soa_shape[2]);
        uint m_rows = mt_total * 16u;
        uint n_cols = kb_total * 256u;

        uint cid = uint(down_cid[e_idx]);
        threadgroup uint4 tg_u4[512];
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        const device uint4* s4 = reinterpret_cast<const device uint4*>(down_luts + ulong(cid) * 4096ul);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        const device half* src_alpha = down_alpha + ulong(e_idx) * ulong(m_rows);
        const device half* x_base = mid_sorted + ulong(t_off) * ulong(n_cols);

        for (uint mi = 0u; mi < {mt_per_sg}u; ++mi) {{
            uint m_tile = chunk * {tiles_per_tg}u + mi * {num_sg}u + sg;
            if (m_tile >= mt_total) break;
            uint row = m_tile * 16u + local_r;
            float alpha = float(src_alpha[row]);
            ulong exp_mt_base = (ulong(e_idx) * ulong(mt_total) + ulong(m_tile)) * ulong(kb_total);
            if (t_len == 1u) moe_pf_run_300<1>(down_soa, exp_mt_base, kb_total, lane, prev_lane, local_c0, tg_lut, x_base, n_cols, d_out, t_off, m_rows, row, alpha);
            else if (t_len == 2u) moe_pf_run_300<2>(down_soa, exp_mt_base, kb_total, lane, prev_lane, local_c0, tg_lut, x_base, n_cols, d_out, t_off, m_rows, row, alpha);
            else if (t_len == 3u) moe_pf_run_300<3>(down_soa, exp_mt_base, kb_total, lane, prev_lane, local_c0, tg_lut, x_base, n_cols, d_out, t_off, m_rows, row, alpha);
            else moe_pf_run_300<4>(down_soa, exp_mt_base, kb_total, lane, prev_lane, local_c0, tg_lut, x_base, n_cols, d_out, t_off, m_rows, row, alpha);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_pf_small_dn_sg{num_sg}_mt{mt_per_sg}",
        input_names=["mid_sorted", "tile_e", "tile_off", "tile_len", "down_soa", "down_luts", "down_alpha", "down_cid"],
        output_names=["d_out"],
        source=src,
        header=_MOE_PF_SMALL_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_moe_prefill_sgmm8_gu_kernel(num_sg: int = 4, mt_per_sg: int = 1):
    """Fused TG8K 2-bit decode -> simdgroup_half8x8 GEMM (FP32 acc) for moderate expert tiles (<= 8 rows/tile)."""
    n_threads = num_sg * 32
    tiles_per_tg = num_sg * mt_per_sg

    def _tile_sgmm(u_expr: str, k_off: int) -> str:
        return f"""{{
            uint _u = ({u_expr});
            uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
            uint _w26 = ((_up & 0x3FFu) << 16) | _u;
            threadgroup half* _wp = w_sg + local_r * 16u + local_c0;
            _wp[0] = tg_lut[(_w26 >> 14) & 0xFFFu];
            _wp[1] = tg_lut[(_w26 >> 12) & 0xFFFu];
            _wp[2] = tg_lut[(_w26 >> 10) & 0xFFFu];
            _wp[3] = tg_lut[(_w26 >>  8) & 0xFFFu];
            _wp[4] = tg_lut[(_w26 >>  6) & 0xFFFu];
            _wp[5] = tg_lut[(_w26 >>  4) & 0xFFFu];
            _wp[6] = tg_lut[(_w26 >>  2) & 0xFFFu];
            _wp[7] = tg_lut[ _w26        & 0xFFFu];
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            metal::simdgroup_half8x8 wb00, wb01, wb10, wb11, xa0, xa1;
            metal::simdgroup_load(wb00, w_sg + 0u,   16ul, ulong2(0, 0), true);
            metal::simdgroup_load(wb01, w_sg + 8u,   16ul, ulong2(0, 0), true);
            metal::simdgroup_load(wb10, w_sg + 128u, 16ul, ulong2(0, 0), true);
            metal::simdgroup_load(wb11, w_sg + 136u, 16ul, ulong2(0, 0), true);
            const device half* _xbase = x_sorted + ulong(t_off) * ulong(n_cols) + ulong(kb * 256u + {k_off}u);
            metal::simdgroup_load(xa0, _xbase, ulong(n_cols));
            metal::simdgroup_load(xa1, _xbase + 8ul, ulong(n_cols));
            metal::simdgroup_multiply_accumulate(acc0, xa0, wb00, acc0);
            metal::simdgroup_multiply_accumulate(acc1, xa0, wb10, acc1);
            metal::simdgroup_multiply_accumulate(acc0, xa1, wb01, acc0);
            metal::simdgroup_multiply_accumulate(acc1, xa1, wb11, acc1);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }}"""

    src = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint chunk = threadgroup_position_in_grid.x;
        uint g_gu = threadgroup_position_in_grid.y;
        uint n_tiles = uint(tile_e_shape[0]);
        bool is_up = (g_gu >= n_tiles);
        uint g = is_up ? (g_gu - n_tiles) : g_gu;
        uint e_idx = uint(tile_e[g]);
        uint t_off = tile_off[g];
        uint t_len = uint(tile_len[g]);

        uint mt_total = uint(gate_soa_shape[1]);
        uint kb_total = uint(gate_soa_shape[2]);
        uint m_rows = mt_total * 16u;
        uint n_cols = kb_total * 256u;

        uint cid = uint(is_up ? up_cid[e_idx] : gate_cid[e_idx]);
        threadgroup uint4 tg_u4[512];
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        threadgroup half w_tg[{num_sg}][256];
        const device uint4* s4 = reinterpret_cast<const device uint4*>((is_up ? up_luts : gate_luts) + ulong(cid) * 4096ul);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        threadgroup half* w_sg = w_tg[sg];
        threadgroup float* c_sg = reinterpret_cast<threadgroup float*>(w_sg);
        const device uint32_t* src_soa = is_up ? up_soa : gate_soa;
        const device half* src_alpha = (is_up ? up_alpha : gate_alpha) + ulong(e_idx) * ulong(m_rows);
        device float* dst = is_up ? u_out : g_out;

        for (uint mi = 0u; mi < {mt_per_sg}u; ++mi) {{
            uint m_tile = chunk * {tiles_per_tg}u + mi * {num_sg}u + sg;
            if (m_tile >= mt_total) break;
            metal::simdgroup_float8x8 acc0 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            metal::simdgroup_float8x8 acc1 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            ulong exp_mt_base = (ulong(e_idx) * ulong(mt_total) + ulong(m_tile)) * ulong(kb_total);
            for (uint kb = 0u; kb < kb_total; ++kb) {{
                ulong blk = exp_mt_base + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(src_soa) + (blk * 2ul) * 32ul + ulong(lane);
                uint4 c0 = p4[0];
                uint4 c1 = p4[32];
                {_tile_sgmm("c0.x >> 16", 0)}     {_tile_sgmm("c0.x & 0xFFFFu", 16)}
                {_tile_sgmm("c0.y >> 16", 32)}    {_tile_sgmm("c0.y & 0xFFFFu", 48)}
                {_tile_sgmm("c0.z >> 16", 64)}    {_tile_sgmm("c0.z & 0xFFFFu", 80)}
                {_tile_sgmm("c0.w >> 16", 96)}    {_tile_sgmm("c0.w & 0xFFFFu", 112)}
                {_tile_sgmm("c1.x >> 16", 128)}   {_tile_sgmm("c1.x & 0xFFFFu", 144)}
                {_tile_sgmm("c1.y >> 16", 160)}   {_tile_sgmm("c1.y & 0xFFFFu", 176)}
                {_tile_sgmm("c1.z >> 16", 192)}   {_tile_sgmm("c1.z & 0xFFFFu", 208)}
                {_tile_sgmm("c1.w >> 16", 224)}   {_tile_sgmm("c1.w & 0xFFFFu", 240)}
            }}
            metal::simdgroup_store(acc0, c_sg, 8ul);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (uint _i = lane; _i < 64u; _i += 32u) {{
                uint _br = _i >> 3;
                if (_br < t_len) {{
                    uint _row = m_tile * 16u + (_i & 7u);
                    dst[ulong(t_off + _br) * ulong(m_rows) + ulong(_row)] = c_sg[_i] * float(src_alpha[_row]);
                }}
            }}
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            metal::simdgroup_store(acc1, c_sg, 8ul);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (uint _i = lane; _i < 64u; _i += 32u) {{
                uint _br = _i >> 3;
                if (_br < t_len) {{
                    uint _row = m_tile * 16u + 8u + (_i & 7u);
                    dst[ulong(t_off + _br) * ulong(m_rows) + ulong(_row)] = c_sg[_i] * float(src_alpha[_row]);
                }}
            }}
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_pf_sgmm8_gu_sg{num_sg}_mt{mt_per_sg}",
        input_names=[
            "x_sorted", "tile_e", "tile_off", "tile_len",
            "gate_soa", "gate_luts", "gate_alpha", "gate_cid",
            "up_soa", "up_luts", "up_alpha", "up_cid",
        ],
        output_names=["g_out", "u_out"],
        source=src,
        header=_MOE_SGMM_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_moe_prefill_sgmm8_dn_kernel(num_sg: int = 4, mt_per_sg: int = 2):
    """Fused TG8K 3-bit decode -> simdgroup_half8x8 GEMM (FP32 acc) for moderate Down expert tiles (<= 8 rows/tile)."""
    n_threads = num_sg * 32
    tiles_per_tg = num_sg * mt_per_sg

    def _tile_sgmm(u_expr: str, k_off: int) -> str:
        return f"""{{
            uint _u = ({u_expr});
            uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
            threadgroup half* _wp = w_sg + local_r * 16u + local_c0;
            _wp[0] = tg_lut[((_up & 0x1FFu) << 3) | (_u >> 21)];
            _wp[1] = tg_lut[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)];
            _wp[2] = tg_lut[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)];
            _wp[3] = tg_lut[(_u >> 12) & 0xFFFu];
            _wp[4] = tg_lut[(_u >>  9) & 0xFFFu];
            _wp[5] = tg_lut[(_u >>  6) & 0xFFFu];
            _wp[6] = tg_lut[(_u >>  3) & 0xFFFu];
            _wp[7] = tg_lut[ _u        & 0xFFFu];
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            metal::simdgroup_half8x8 wb00, wb01, wb10, wb11, xa0, xa1;
            metal::simdgroup_load(wb00, w_sg + 0u,   16ul, ulong2(0, 0), true);
            metal::simdgroup_load(wb01, w_sg + 8u,   16ul, ulong2(0, 0), true);
            metal::simdgroup_load(wb10, w_sg + 128u, 16ul, ulong2(0, 0), true);
            metal::simdgroup_load(wb11, w_sg + 136u, 16ul, ulong2(0, 0), true);
            const device half* _xbase = mid_sorted + ulong(t_off) * ulong(n_cols) + ulong(kb * 256u + {k_off}u);
            metal::simdgroup_load(xa0, _xbase, ulong(n_cols));
            metal::simdgroup_load(xa1, _xbase + 8ul, ulong(n_cols));
            metal::simdgroup_multiply_accumulate(acc0, xa0, wb00, acc0);
            metal::simdgroup_multiply_accumulate(acc1, xa0, wb10, acc1);
            metal::simdgroup_multiply_accumulate(acc0, xa1, wb01, acc0);
            metal::simdgroup_multiply_accumulate(acc1, xa1, wb11, acc1);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }}"""

    src = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint chunk = threadgroup_position_in_grid.x;
        uint g = threadgroup_position_in_grid.y;
        uint e_idx = uint(tile_e[g]);
        uint t_off = tile_off[g];
        uint t_len = uint(tile_len[g]);

        uint mt_total = uint(down_soa_shape[1]);
        uint kb_total = uint(down_soa_shape[2]);
        uint m_rows = mt_total * 16u;
        uint n_cols = kb_total * 256u;

        uint cid = uint(down_cid[e_idx]);
        threadgroup uint4 tg_u4[512];
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        threadgroup half w_tg[{num_sg}][256];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(down_luts + ulong(cid) * 4096ul);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        threadgroup half* w_sg = w_tg[sg];
        threadgroup float* c_sg = reinterpret_cast<threadgroup float*>(w_sg);
        const device half* src_alpha = down_alpha + ulong(e_idx) * ulong(m_rows);

        for (uint mi = 0u; mi < {mt_per_sg}u; ++mi) {{
            uint m_tile = chunk * {tiles_per_tg}u + mi * {num_sg}u + sg;
            if (m_tile >= mt_total) break;
            metal::simdgroup_float8x8 acc0 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            metal::simdgroup_float8x8 acc1 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            ulong exp_mt_base = (ulong(e_idx) * ulong(mt_total) + ulong(m_tile)) * ulong(kb_total);
            for (uint kb = 0u; kb < kb_total; ++kb) {{
                ulong blk = exp_mt_base + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk * 3ul) * 32ul + ulong(lane);
                uint4 c0 = p4[0];
                uint4 c1 = p4[32];
                uint4 c2 = p4[64];
                {_tile_sgmm("c0.x >> 8", 0)}
                {_tile_sgmm("((c0.x & 0xFFu) << 16) | (c0.y >> 16)", 16)}
                {_tile_sgmm("((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", 32)}
                {_tile_sgmm("c0.z & 0xFFFFFFu", 48)}
                {_tile_sgmm("c0.w >> 8", 64)}
                {_tile_sgmm("((c0.w & 0xFFu) << 16) | (c1.x >> 16)", 80)}
                {_tile_sgmm("((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", 96)}
                {_tile_sgmm("c1.y & 0xFFFFFFu", 112)}
                {_tile_sgmm("c1.z >> 8", 128)}
                {_tile_sgmm("((c1.z & 0xFFu) << 16) | (c1.w >> 16)", 144)}
                {_tile_sgmm("((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", 160)}
                {_tile_sgmm("c2.x & 0xFFFFFFu", 176)}
                {_tile_sgmm("c2.y >> 8", 192)}
                {_tile_sgmm("((c2.y & 0xFFu) << 16) | (c2.z >> 16)", 208)}
                {_tile_sgmm("((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", 224)}
                {_tile_sgmm("c2.w & 0xFFFFFFu", 240)}
            }}
            metal::simdgroup_store(acc0, c_sg, 8ul);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (uint _i = lane; _i < 64u; _i += 32u) {{
                uint _br = _i >> 3;
                if (_br < t_len) {{
                    uint _row = m_tile * 16u + (_i & 7u);
                    d_out[ulong(t_off + _br) * ulong(m_rows) + ulong(_row)] = c_sg[_i] * float(src_alpha[_row]);
                }}
            }}
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            metal::simdgroup_store(acc1, c_sg, 8ul);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (uint _i = lane; _i < 64u; _i += 32u) {{
                uint _br = _i >> 3;
                if (_br < t_len) {{
                    uint _row = m_tile * 16u + 8u + (_i & 7u);
                    d_out[ulong(t_off + _br) * ulong(m_rows) + ulong(_row)] = c_sg[_i] * float(src_alpha[_row]);
                }}
            }}
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_pf_sgmm8_dn_sg{num_sg}_mt{mt_per_sg}",
        input_names=["mid_sorted", "tile_e", "tile_off", "tile_len", "down_soa", "down_luts", "down_alpha", "down_cid"],
        output_names=["d_out"],
        source=src,
        header=_MOE_SGMM_HEADER,
        ensure_row_contiguous=True,
    )


def cquant_moe_prefill_small_reg_gate_up_soa(
    x_sorted: mx.array,
    tile_e: mx.array,
    tile_off: mx.array,
    tile_len: mx.array,
    gate_soa: mx.array,
    gate_luts: mx.array,
    gate_alpha: mx.array,
    gate_cid: mx.array,
    up_soa: mx.array,
    up_luts: mx.array,
    up_alpha: mx.array,
    up_cid: mx.array,
    num_sg: int = 4,
    mt_per_sg: int = 1,
) -> Tuple[mx.array, mx.array]:
    """Single-launch 2-bit Gate+Up for small expert groups (1..4 tokens/tile) with zero dense weight unpack."""
    p_rows = int(x_sorted.shape[0])
    mt_total = int(gate_soa.shape[1])
    m_rows = mt_total * 16
    g_tiles = int(tile_e.shape[0])
    gx = (mt_total + num_sg * mt_per_sg - 1) // (num_sg * mt_per_sg)
    k = _get_moe_prefill_small_reg_gu_kernel(num_sg, mt_per_sg)
    return k(
        inputs=[
            x_sorted, tile_e, tile_off, tile_len,
            gate_soa, gate_luts, gate_alpha, gate_cid,
            up_soa, up_luts, up_alpha, up_cid,
        ],
        grid=(gx * num_sg * 32, 2 * g_tiles, 1),
        threadgroup=(num_sg * 32, 1, 1),
        output_shapes=[(p_rows, m_rows), (p_rows, m_rows)],
        output_dtypes=[mx.float32, mx.float32],
    )


def cquant_moe_prefill_small_reg_down_soa(
    mid_sorted: mx.array,
    tile_e: mx.array,
    tile_off: mx.array,
    tile_len: mx.array,
    down_soa: mx.array,
    down_luts: mx.array,
    down_alpha: mx.array,
    down_cid: mx.array,
    num_sg: int = 4,
    mt_per_sg: int = 2,
) -> mx.array:
    """Single-launch 3-bit Down for small expert groups (1..4 tokens/tile) with zero dense weight unpack."""
    p_rows = int(mid_sorted.shape[0])
    mt_total = int(down_soa.shape[1])
    m_rows = mt_total * 16
    g_tiles = int(tile_e.shape[0])
    gx = (mt_total + num_sg * mt_per_sg - 1) // (num_sg * mt_per_sg)
    k = _get_moe_prefill_small_reg_dn_kernel(num_sg, mt_per_sg)
    return k(
        inputs=[mid_sorted, tile_e, tile_off, tile_len, down_soa, down_luts, down_alpha, down_cid],
        grid=(gx * num_sg * 32, g_tiles, 1),
        threadgroup=(num_sg * 32, 1, 1),
        output_shapes=[(p_rows, m_rows)],
        output_dtypes=[mx.float32],
    )[0]


def cquant_moe_prefill_sgmm8_gate_up_soa(
    x_sorted_padded: mx.array,
    p_rows: int,
    tile_e: mx.array,
    tile_off: mx.array,
    tile_len: mx.array,
    gate_soa: mx.array,
    gate_luts: mx.array,
    gate_alpha: mx.array,
    gate_cid: mx.array,
    up_soa: mx.array,
    up_luts: mx.array,
    up_alpha: mx.array,
    up_cid: mx.array,
    num_sg: int = 4,
    mt_per_sg: int = 1,
) -> Tuple[mx.array, mx.array]:
    """Fused TG8K 2-bit decode -> simdgroup_half8x8 Gate+Up for moderate expert tiles (<= 8 rows/tile)."""
    mt_total = int(gate_soa.shape[1])
    m_rows = mt_total * 16
    g_tiles = int(tile_e.shape[0])
    gx = (mt_total + num_sg * mt_per_sg - 1) // (num_sg * mt_per_sg)
    k = _get_moe_prefill_sgmm8_gu_kernel(num_sg, mt_per_sg)
    return k(
        inputs=[
            x_sorted_padded, tile_e, tile_off, tile_len,
            gate_soa, gate_luts, gate_alpha, gate_cid,
            up_soa, up_luts, up_alpha, up_cid,
        ],
        grid=(gx * num_sg * 32, 2 * g_tiles, 1),
        threadgroup=(num_sg * 32, 1, 1),
        output_shapes=[(p_rows, m_rows), (p_rows, m_rows)],
        output_dtypes=[mx.float32, mx.float32],
    )


def cquant_moe_prefill_sgmm8_down_soa(
    mid_sorted_padded: mx.array,
    p_rows: int,
    tile_e: mx.array,
    tile_off: mx.array,
    tile_len: mx.array,
    down_soa: mx.array,
    down_luts: mx.array,
    down_alpha: mx.array,
    down_cid: mx.array,
    num_sg: int = 4,
    mt_per_sg: int = 2,
) -> mx.array:
    """Fused TG8K 3-bit decode -> simdgroup_half8x8 Down for moderate expert tiles (<= 8 rows/tile)."""
    mt_total = int(down_soa.shape[1])
    m_rows = mt_total * 16
    g_tiles = int(tile_e.shape[0])
    gx = (mt_total + num_sg * mt_per_sg - 1) // (num_sg * mt_per_sg)
    k = _get_moe_prefill_sgmm8_dn_kernel(num_sg, mt_per_sg)
    return k(
        inputs=[mid_sorted_padded, tile_e, tile_off, tile_len, down_soa, down_luts, down_alpha, down_cid],
        grid=(gx * num_sg * 32, g_tiles, 1),
        threadgroup=(num_sg * 32, 1, 1),
        output_shapes=[(p_rows, m_rows)],
        output_dtypes=[mx.float32],
    )[0]


# ==============================================================================
# 7. Zero-Sync Pure-GPU Small-B (2 <= N_tok <= 8) MoE Kernels (for DFlash2 Verify)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_moe_smallb_bucket_kernel():
    """1-TG (256 threads) zero-sync GPU router bucketing for 1 <= N_tok <= 16, top_k=8, 256 experts."""
    src = """
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint n_tok = uint(top_idx_shape[0]);
        uint total_pairs = n_tok * 8u;

        threadgroup uint16_t s_idx[128];
        threadgroup uint sg_slot_sums[8];
        threadgroup uint sg_slot_offs[8];
        threadgroup uint sg_row_sums[8];
        threadgroup uint sg_row_offs[8];

        if (tid < total_pairs) {
            s_idx[tid] = uint16_t(top_idx[tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint8_t my_pairs[16];
        uint8_t my_toks[16];
        uint cnt = 0u;
        for (uint i = 0u; i < total_pairs; ++i) {
            if (uint(s_idx[i]) == tid && cnt < 16u) {
                my_pairs[cnt] = uint8_t(i);
                my_toks[cnt] = uint8_t(i >> 3);
                cnt += 1u;
            }
        }

        uint active = (cnt > 0u) ? 1u : 0u;
        uint slot_excl = metal::simd_prefix_exclusive_sum(active);
        uint slot_tot = metal::simd_sum(active);
        uint row_excl = metal::simd_prefix_exclusive_sum(cnt);
        uint row_tot = metal::simd_sum(cnt);
        if (lane == 0u) {
            sg_slot_sums[sg] = slot_tot;
            sg_row_sums[sg] = row_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            uint sv = (lane < 8u) ? sg_slot_sums[lane] : 0u;
            uint so = metal::simd_prefix_exclusive_sum(sv);
            uint rv = (lane < 8u) ? sg_row_sums[lane] : 0u;
            uint ro = metal::simd_prefix_exclusive_sum(rv);
            if (lane < 8u) {
                sg_slot_offs[lane] = so;
                sg_row_offs[lane] = ro;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint slot = sg_slot_offs[sg] + slot_excl;
        uint row_off = sg_row_offs[sg] + row_excl;
        if (tid == 0u) {
            n_active_out[0] = sg_slot_offs[7] + sg_slot_sums[7];
        }
        if (active != 0u) {
            slot_e[slot] = uint16_t(tid);
            slot_off[slot] = uint16_t(row_off);
            slot_cnt[slot] = uint16_t(cnt);
            for (uint k = 0u; k < cnt; ++k) {
                uint r = row_off + k;
                sorted_tok[r] = my_toks[k];
                tok_row_map[my_pairs[k]] = uint8_t(r);
            }
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_moe_smallb_bucket_256_l16",
        input_names=["top_idx"],
        output_names=["n_active_out", "slot_e", "slot_off", "slot_cnt", "sorted_tok", "tok_row_map"],
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_moe_smallb_gu_kernel(num_sg: int = 4, mt_per_sg: int = 1, enable_4row: bool = True):
    """Lean 8KB-TGEM, canonical-reduction zero-sync pure-GPU 2-bit Gate+Up for 2 <= N_tok <= 8.

    All occupancy branches (1-row singleton, 2-row paired, and optional 4-row weight reuse)
    use the EXACT SAME canonical per-token `float2` FP32 FMA reduction tree so earlier tokens
    are 100% bit-invariant to suffix co-routing. TG SRAM stays strictly 8 KB (LUT only).
    """
    n_threads = num_sg * 32
    tiles_per_tg = num_sg * mt_per_sg

    def _t200_canon(n_rows: int):
        def _tile(u: str, up: str, k: str) -> str:
            row_ops = "\n".join(
                f"""            {{
                float4 a{r} = float4(*reinterpret_cast<const device half4*>(x{r} + {k}));
                float4 b{r} = float4(*reinterpret_cast<const device half4*>(x{r} + {k} + 4u));
                acc{r} = metal::fma(w01, a{r}.xy, acc{r}); acc{r} = metal::fma(w23, a{r}.zw, acc{r});
                acc{r} = metal::fma(w45, b{r}.xy, acc{r}); acc{r} = metal::fma(w67, b{r}.zw, acc{r});
            }}"""
                for r in range(n_rows)
            )
            return f"""{{
                uint _w = ((({up}) & 0x3FFu) << 16) | ({u});
                float2 w01 = float2(float(tg_lut[(_w >> 14) & 0xFFFu]), float(tg_lut[(_w >> 12) & 0xFFFu]));
                float2 w23 = float2(float(tg_lut[(_w >> 10) & 0xFFFu]), float(tg_lut[(_w >>  8) & 0xFFFu]));
                float2 w45 = float2(float(tg_lut[(_w >>  6) & 0xFFFu]), float(tg_lut[(_w >>  4) & 0xFFFu]));
                float2 w67 = float2(float(tg_lut[(_w >>  2) & 0xFFFu]), float(tg_lut[ _w        & 0xFFFu]));
{row_ops}
            }}"""
        return _tile

    def _body_upfront(fn) -> str:
        return "\n".join([
            fn("c0.x >> 16",     "_p0 >> 16", "k0 +   0u"),
            fn("c0.x & 0xFFFFu", "_p0",       "k0 +  16u"),
            fn("c0.y >> 16",     "_p1 >> 16", "k0 +  32u"),
            fn("c0.y & 0xFFFFu", "_p1",       "k0 +  48u"),
            fn("c0.z >> 16",     "_p2 >> 16", "k0 +  64u"),
            fn("c0.z & 0xFFFFu", "_p2",       "k0 +  80u"),
            fn("c0.w >> 16",     "_p3 >> 16", "k0 +  96u"),
            fn("c0.w & 0xFFFFu", "_p3",       "k0 + 112u"),
            fn("c1.x >> 16",     "_p4 >> 16", "k0 + 128u"),
            fn("c1.x & 0xFFFFu", "_p4",       "k0 + 144u"),
            fn("c1.y >> 16",     "_p5 >> 16", "k0 + 160u"),
            fn("c1.y & 0xFFFFu", "_p5",       "k0 + 176u"),
            fn("c1.z >> 16",     "_p6 >> 16", "k0 + 192u"),
            fn("c1.z & 0xFFFFu", "_p6",       "k0 + 208u"),
            fn("c1.w >> 16",     "_p7 >> 16", "k0 + 224u"),
            fn("c1.w & 0xFFFFu", "_p7",       "k0 + 240u"),
        ])

    def _body_jit(fn) -> str:
        # Pair-wise shuffle keeps register footprint clean on the 4-row weight-reuse branch.
        pairs = [
            ("c0.x", 0, 16), ("c0.y", 32, 48), ("c0.z", 64, 80), ("c0.w", 96, 112),
            ("c1.x", 128, 144), ("c1.y", 160, 176), ("c1.z", 192, 208), ("c1.w", 224, 240),
        ]
        blocks = []
        for word, k_hi, k_lo in pairs:
            blocks.append(f"""{{
                uint _p = metal::simd_shuffle({word}, ushort(prev_lane));
                {fn(f"{word} >> 16", "_p >> 16", f"k0 + {k_hi}u")}
                {fn(f"{word} & 0xFFFFu", "_p", f"k0 + {k_lo}u")}
            }}""")
        return "\n".join(blocks)

    t200_1 = _t200_canon(1)
    t200_2 = _t200_canon(2)
    t200_4 = _t200_canon(4)

    if enable_4row:
        multi_branch = f"""
                uint bo = 0u;
                while (bo < t_len) {{
                    uint rem = t_len - bo;
                    if (rem >= 3u) {{
                        uint b0 = t_off + bo;
                        uint b1 = t_off + bo + 1u;
                        uint b2 = t_off + bo + 2u;
                        uint b3 = (rem >= 4u) ? (t_off + bo + 3u) : b0;
                        const device half* x0 = x_all + ulong(sorted_tok[b0]) * ulong(n_cols);
                        const device half* x1 = x_all + ulong(sorted_tok[b1]) * ulong(n_cols);
                        const device half* x2 = x_all + ulong(sorted_tok[b2]) * ulong(n_cols);
                        const device half* x3 = x_all + ulong(sorted_tok[b3]) * ulong(n_cols);
                        float2 acc0 = float2(0.0f); float2 acc1 = float2(0.0f);
                        float2 acc2 = float2(0.0f); float2 acc3 = float2(0.0f);
                        for (uint kb = 0u; kb < kb_total; ++kb) {{
                            ulong blk = exp_mt_base + ulong(kb);
                            const device uint4* p4 = reinterpret_cast<const device uint4*>(src_soa) + (blk * 2ul) * 32ul + ulong(lane);
                            uint4 c0 = p4[0]; uint4 c1 = p4[32];
                            uint k0 = kb * 256u + local_c0;
                            {_body_jit(t200_4)}
                        }}
                        float s0 = acc0.x + acc0.y; s0 += metal::simd_shuffle_xor(s0, ushort(1));
                        if ((lane & 1u) == 0u) dst[ulong(b0) * ulong(m_rows) + ulong(row)] = s0 * alpha;
                        float s1 = acc1.x + acc1.y; s1 += metal::simd_shuffle_xor(s1, ushort(1));
                        if ((lane & 1u) == 0u) dst[ulong(b1) * ulong(m_rows) + ulong(row)] = s1 * alpha;
                        float s2 = acc2.x + acc2.y; s2 += metal::simd_shuffle_xor(s2, ushort(1));
                        if ((lane & 1u) == 0u) dst[ulong(b2) * ulong(m_rows) + ulong(row)] = s2 * alpha;
                        if (rem >= 4u) {{
                            float s3 = acc3.x + acc3.y; s3 += metal::simd_shuffle_xor(s3, ushort(1));
                            if ((lane & 1u) == 0u) dst[ulong(b3) * ulong(m_rows) + ulong(row)] = s3 * alpha;
                        }}
                        bo += 4u;
                    }} else if (rem == 2u) {{
                        uint b0 = t_off + bo;
                        uint b1 = t_off + bo + 1u;
                        const device half* x0 = x_all + ulong(sorted_tok[b0]) * ulong(n_cols);
                        const device half* x1 = x_all + ulong(sorted_tok[b1]) * ulong(n_cols);
                        float2 acc0 = float2(0.0f); float2 acc1 = float2(0.0f);
                        for (uint kb = 0u; kb < kb_total; ++kb) {{
                            ulong blk = exp_mt_base + ulong(kb);
                            const device uint4* p4 = reinterpret_cast<const device uint4*>(src_soa) + (blk * 2ul) * 32ul + ulong(lane);
                            uint4 c0 = p4[0]; uint4 c1 = p4[32];
                            uint _p0 = metal::simd_shuffle(c0.x, ushort(prev_lane));
                            uint _p1 = metal::simd_shuffle(c0.y, ushort(prev_lane));
                            uint _p2 = metal::simd_shuffle(c0.z, ushort(prev_lane));
                            uint _p3 = metal::simd_shuffle(c0.w, ushort(prev_lane));
                            uint _p4 = metal::simd_shuffle(c1.x, ushort(prev_lane));
                            uint _p5 = metal::simd_shuffle(c1.y, ushort(prev_lane));
                            uint _p6 = metal::simd_shuffle(c1.z, ushort(prev_lane));
                            uint _p7 = metal::simd_shuffle(c1.w, ushort(prev_lane));
                            uint k0 = kb * 256u + local_c0;
                            {_body_upfront(t200_2)}
                        }}
                        float s0 = acc0.x + acc0.y; s0 += metal::simd_shuffle_xor(s0, ushort(1));
                        if ((lane & 1u) == 0u) dst[ulong(b0) * ulong(m_rows) + ulong(row)] = s0 * alpha;
                        float s1 = acc1.x + acc1.y; s1 += metal::simd_shuffle_xor(s1, ushort(1));
                        if ((lane & 1u) == 0u) dst[ulong(b1) * ulong(m_rows) + ulong(row)] = s1 * alpha;
                        bo += 2u;
                    }} else {{
                        uint b0 = t_off + bo;
                        const device half* x0 = x_all + ulong(sorted_tok[b0]) * ulong(n_cols);
                        float2 acc0 = float2(0.0f);
                        for (uint kb = 0u; kb < kb_total; ++kb) {{
                            ulong blk = exp_mt_base + ulong(kb);
                            const device uint4* p4 = reinterpret_cast<const device uint4*>(src_soa) + (blk * 2ul) * 32ul + ulong(lane);
                            uint4 c0 = p4[0]; uint4 c1 = p4[32];
                            uint _p0 = metal::simd_shuffle(c0.x, ushort(prev_lane));
                            uint _p1 = metal::simd_shuffle(c0.y, ushort(prev_lane));
                            uint _p2 = metal::simd_shuffle(c0.z, ushort(prev_lane));
                            uint _p3 = metal::simd_shuffle(c0.w, ushort(prev_lane));
                            uint _p4 = metal::simd_shuffle(c1.x, ushort(prev_lane));
                            uint _p5 = metal::simd_shuffle(c1.y, ushort(prev_lane));
                            uint _p6 = metal::simd_shuffle(c1.z, ushort(prev_lane));
                            uint _p7 = metal::simd_shuffle(c1.w, ushort(prev_lane));
                            uint k0 = kb * 256u + local_c0;
                            {_body_upfront(t200_1)}
                        }}
                        float s0 = acc0.x + acc0.y; s0 += metal::simd_shuffle_xor(s0, ushort(1));
                        if ((lane & 1u) == 0u) dst[ulong(b0) * ulong(m_rows) + ulong(row)] = s0 * alpha;
                        bo += 1u;
                    }}
                }}
        """
    else:
        multi_branch = f"""
                for (uint bo = 0u; bo < t_len; bo += 2u) {{
                    uint b0 = t_off + bo;
                    uint b1 = (bo + 1u < t_len) ? (t_off + bo + 1u) : b0;
                    const device half* x0 = x_all + ulong(sorted_tok[b0]) * ulong(n_cols);
                    const device half* x1 = x_all + ulong(sorted_tok[b1]) * ulong(n_cols);
                    float2 acc0 = float2(0.0f); float2 acc1 = float2(0.0f);
                    for (uint kb = 0u; kb < kb_total; ++kb) {{
                        ulong blk = exp_mt_base + ulong(kb);
                        const device uint4* p4 = reinterpret_cast<const device uint4*>(src_soa) + (blk * 2ul) * 32ul + ulong(lane);
                        uint4 c0 = p4[0]; uint4 c1 = p4[32];
                        uint _p0 = metal::simd_shuffle(c0.x, ushort(prev_lane));
                        uint _p1 = metal::simd_shuffle(c0.y, ushort(prev_lane));
                        uint _p2 = metal::simd_shuffle(c0.z, ushort(prev_lane));
                        uint _p3 = metal::simd_shuffle(c0.w, ushort(prev_lane));
                        uint _p4 = metal::simd_shuffle(c1.x, ushort(prev_lane));
                        uint _p5 = metal::simd_shuffle(c1.y, ushort(prev_lane));
                        uint _p6 = metal::simd_shuffle(c1.z, ushort(prev_lane));
                        uint _p7 = metal::simd_shuffle(c1.w, ushort(prev_lane));
                        uint k0 = kb * 256u + local_c0;
                        {_body_upfront(t200_2)}
                    }}
                    float s0 = acc0.x + acc0.y; s0 += metal::simd_shuffle_xor(s0, ushort(1));
                    if ((lane & 1u) == 0u) dst[ulong(b0) * ulong(m_rows) + ulong(row)] = s0 * alpha;
                    if (bo + 1u < t_len) {{
                        float s1 = acc1.x + acc1.y; s1 += metal::simd_shuffle_xor(s1, ushort(1));
                        if ((lane & 1u) == 0u) dst[ulong(b1) * ulong(m_rows) + ulong(row)] = s1 * alpha;
                    }}
                }}
        """

    src = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint chunk = threadgroup_position_in_grid.x;
        uint g_gu = threadgroup_position_in_grid.y;
        uint g = g_gu >> 1;
        bool is_up = (g_gu & 1u) != 0u;
        if (g >= n_active_buf[0]) return;

        uint e_idx = uint(slot_e[g]);
        uint t_off = uint(slot_off[g]);
        uint t_len = uint(slot_cnt[g]);

        uint mt_total = uint(gate_soa_shape[1]);
        uint kb_total = uint(gate_soa_shape[2]);
        uint m_rows = mt_total * 16u;
        uint n_cols = kb_total * 256u;

        uint cid = uint(is_up ? up_cid[e_idx] : gate_cid[e_idx]);
        threadgroup uint4 tg_u4[512]; // 8 KB LUT ONLY
        const threadgroup half* tg_lut = reinterpret_cast<const threadgroup half*>(tg_u4);
        const device uint4* s4 = reinterpret_cast<const device uint4*>((is_up ? up_luts : gate_luts) + ulong(cid) * 4096ul);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        const device uint32_t* src_soa = is_up ? up_soa : gate_soa;
        const device half* src_alpha = (is_up ? up_alpha : gate_alpha) + ulong(e_idx) * ulong(m_rows);
        device float* dst = is_up ? u_out : g_out;

        for (uint mi = 0u; mi < {mt_per_sg}u; ++mi) {{
            uint m_tile = chunk * {tiles_per_tg}u + mi * {num_sg}u + sg;
            if (m_tile >= mt_total) break;
            uint row = m_tile * 16u + local_r;
            float alpha = float(src_alpha[row]);
            ulong exp_mt_base = (ulong(e_idx) * ulong(mt_total) + ulong(m_tile)) * ulong(kb_total);
            if (t_len == 1u) {{
                const device half* x0 = x_all + ulong(sorted_tok[t_off]) * ulong(n_cols);
                float2 acc0 = float2(0.0f);
                for (uint kb = 0u; kb < kb_total; ++kb) {{
                    ulong blk = exp_mt_base + ulong(kb);
                    const device uint4* p4 = reinterpret_cast<const device uint4*>(src_soa) + (blk * 2ul) * 32ul + ulong(lane);
                    uint4 c0 = p4[0]; uint4 c1 = p4[32];
                    uint _p0 = metal::simd_shuffle(c0.x, ushort(prev_lane));
                    uint _p1 = metal::simd_shuffle(c0.y, ushort(prev_lane));
                    uint _p2 = metal::simd_shuffle(c0.z, ushort(prev_lane));
                    uint _p3 = metal::simd_shuffle(c0.w, ushort(prev_lane));
                    uint _p4 = metal::simd_shuffle(c1.x, ushort(prev_lane));
                    uint _p5 = metal::simd_shuffle(c1.y, ushort(prev_lane));
                    uint _p6 = metal::simd_shuffle(c1.z, ushort(prev_lane));
                    uint _p7 = metal::simd_shuffle(c1.w, ushort(prev_lane));
                    uint k0 = kb * 256u + local_c0;
                    {_body_upfront(t200_1)}
                }}
                float s0 = acc0.x + acc0.y;
                s0 += metal::simd_shuffle_xor(s0, ushort(1));
                if ((lane & 1u) == 0u) dst[ulong(t_off) * ulong(m_rows) + ulong(row)] = s0 * alpha;
            }} else {{
                {multi_branch}
            }}
        }}
    """
    tag = "4r" if enable_4row else "2r"
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_smallb_gpu_gu_canon_{tag}_sg{num_sg}_mt{mt_per_sg}",
        input_names=[
            "x_all", "n_active_buf", "slot_e", "slot_off", "slot_cnt", "sorted_tok",
            "gate_soa", "gate_luts", "gate_alpha", "gate_cid",
            "up_soa", "up_luts", "up_alpha", "up_cid",
        ],
        output_names=["g_out", "u_out"],
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_moe_smallb_dn_kernel(num_sg: int = 2, mt_per_sg: int = 1, enable_4row: bool = True):
    """Lean 8KB-TGEM, canonical-reduction zero-sync pure-GPU 3-bit Down for 2 <= N_tok <= 8.

    Uses the exact same per-token `float2` FP32 FMA reduction tree across 1-row, 2-row,
    and optional 4-row weight-reuse branches so prefix tokens are 100% suffix-invariant.
    """
    n_threads = num_sg * 32
    tiles_per_tg = num_sg * mt_per_sg

    def _t300_canon(n_rows: int):
        def _tile(u: str, k: str) -> str:
            row_ops = "\n".join(
                f"""            {{
                float4 a{r} = float4(*reinterpret_cast<const device half4*>(x{r} + {k}));
                float4 b{r} = float4(*reinterpret_cast<const device half4*>(x{r} + {k} + 4u));
                acc{r} = metal::fma(w01, a{r}.xy, acc{r}); acc{r} = metal::fma(w23, a{r}.zw, acc{r});
                acc{r} = metal::fma(w45, b{r}.xy, acc{r}); acc{r} = metal::fma(w67, b{r}.zw, acc{r});
            }}"""
                for r in range(n_rows)
            )
            return f"""{{
                uint _u = ({u});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                float2 w01 = float2(float(tg_lut[((_up & 0x1FFu) << 3) | (_u >> 21)]), float(tg_lut[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)]));
                float2 w23 = float2(float(tg_lut[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)]), float(tg_lut[(_u >> 12) & 0xFFFu]));
                float2 w45 = float2(float(tg_lut[(_u >>  9) & 0xFFFu]), float(tg_lut[(_u >>  6) & 0xFFFu]));
                float2 w67 = float2(float(tg_lut[(_u >>  3) & 0xFFFu]), float(tg_lut[ _u        & 0xFFFu]));
{row_ops}
            }}"""
        return _tile

    def _body(fn) -> str:
        return "\n".join([
            fn("c0.x >> 8",                              "k0 +   0u"),
            fn("((c0.x & 0xFFu) << 16) | (c0.y >> 16)",  "k0 +  16u"),
            fn("((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", "k0 +  32u"),
            fn("c0.z & 0xFFFFFFu",                       "k0 +  48u"),
            fn("c0.w >> 8",                              "k0 +  64u"),
            fn("((c0.w & 0xFFu) << 16) | (c1.x >> 16)",  "k0 +  80u"),
            fn("((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", "k0 +  96u"),
            fn("c1.y & 0xFFFFFFu",                       "k0 + 112u"),
            fn("c1.z >> 8",                              "k0 + 128u"),
            fn("((c1.z & 0xFFu) << 16) | (c1.w >> 16)",  "k0 + 144u"),
            fn("((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", "k0 + 160u"),
            fn("c2.x & 0xFFFFFFu",                       "k0 + 176u"),
            fn("c2.y >> 8",                              "k0 + 192u"),
            fn("((c2.y & 0xFFu) << 16) | (c2.z >> 16)",  "k0 + 208u"),
            fn("((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", "k0 + 224u"),
            fn("c2.w & 0xFFFFFFu",                       "k0 + 240u"),
        ])

    t300_1 = _t300_canon(1)
    t300_2 = _t300_canon(2)
    t300_4 = _t300_canon(4)

    if enable_4row:
        multi_branch = f"""
                uint bo = 0u;
                while (bo < t_len) {{
                    uint rem = t_len - bo;
                    if (rem >= 3u) {{
                        const device half* x0 = x_base + ulong(bo) * ulong(n_cols);
                        const device half* x1 = x0 + ulong(n_cols);
                        const device half* x2 = x1 + ulong(n_cols);
                        const device half* x3 = (rem >= 4u) ? (x2 + ulong(n_cols)) : x0;
                        float2 acc0 = float2(0.0f); float2 acc1 = float2(0.0f);
                        float2 acc2 = float2(0.0f); float2 acc3 = float2(0.0f);
                        for (uint kb = 0u; kb < kb_total; ++kb) {{
                            ulong blk = exp_mt_base + ulong(kb);
                            const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk * 3ul) * 32ul + ulong(lane);
                            uint4 c0 = p4[0]; uint4 c1 = p4[32]; uint4 c2 = p4[64];
                            uint k0 = kb * 256u + local_c0;
                            {_body(t300_4)}
                        }}
                        float s0 = acc0.x + acc0.y; s0 += metal::simd_shuffle_xor(s0, ushort(1));
                        if ((lane & 1u) == 0u) d_out[ulong(t_off + bo) * ulong(m_rows) + ulong(row)] = s0 * alpha;
                        float s1 = acc1.x + acc1.y; s1 += metal::simd_shuffle_xor(s1, ushort(1));
                        if ((lane & 1u) == 0u) d_out[ulong(t_off + bo + 1u) * ulong(m_rows) + ulong(row)] = s1 * alpha;
                        float s2 = acc2.x + acc2.y; s2 += metal::simd_shuffle_xor(s2, ushort(1));
                        if ((lane & 1u) == 0u) d_out[ulong(t_off + bo + 2u) * ulong(m_rows) + ulong(row)] = s2 * alpha;
                        if (rem >= 4u) {{
                            float s3 = acc3.x + acc3.y; s3 += metal::simd_shuffle_xor(s3, ushort(1));
                            if ((lane & 1u) == 0u) d_out[ulong(t_off + bo + 3u) * ulong(m_rows) + ulong(row)] = s3 * alpha;
                        }}
                        bo += 4u;
                    }} else if (rem == 2u) {{
                        const device half* x0 = x_base + ulong(bo) * ulong(n_cols);
                        const device half* x1 = x0 + ulong(n_cols);
                        float2 acc0 = float2(0.0f); float2 acc1 = float2(0.0f);
                        for (uint kb = 0u; kb < kb_total; ++kb) {{
                            ulong blk = exp_mt_base + ulong(kb);
                            const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk * 3ul) * 32ul + ulong(lane);
                            uint4 c0 = p4[0]; uint4 c1 = p4[32]; uint4 c2 = p4[64];
                            uint k0 = kb * 256u + local_c0;
                            {_body(t300_2)}
                        }}
                        float s0 = acc0.x + acc0.y; s0 += metal::simd_shuffle_xor(s0, ushort(1));
                        if ((lane & 1u) == 0u) d_out[ulong(t_off + bo) * ulong(m_rows) + ulong(row)] = s0 * alpha;
                        float s1 = acc1.x + acc1.y; s1 += metal::simd_shuffle_xor(s1, ushort(1));
                        if ((lane & 1u) == 0u) d_out[ulong(t_off + bo + 1u) * ulong(m_rows) + ulong(row)] = s1 * alpha;
                        bo += 2u;
                    }} else {{
                        const device half* x0 = x_base + ulong(bo) * ulong(n_cols);
                        float2 acc0 = float2(0.0f);
                        for (uint kb = 0u; kb < kb_total; ++kb) {{
                            ulong blk = exp_mt_base + ulong(kb);
                            const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk * 3ul) * 32ul + ulong(lane);
                            uint4 c0 = p4[0]; uint4 c1 = p4[32]; uint4 c2 = p4[64];
                            uint k0 = kb * 256u + local_c0;
                            {_body(t300_1)}
                        }}
                        float s0 = acc0.x + acc0.y; s0 += metal::simd_shuffle_xor(s0, ushort(1));
                        if ((lane & 1u) == 0u) d_out[ulong(t_off + bo) * ulong(m_rows) + ulong(row)] = s0 * alpha;
                        bo += 1u;
                    }}
                }}
        """
    else:
        multi_branch = f"""
                for (uint bo = 0u; bo < t_len; bo += 2u) {{
                    const device half* x0 = x_base + ulong(bo) * ulong(n_cols);
                    const device half* x1 = x_base + ulong((bo + 1u < t_len) ? (bo + 1u) : bo) * ulong(n_cols);
                    float2 acc0 = float2(0.0f); float2 acc1 = float2(0.0f);
                    for (uint kb = 0u; kb < kb_total; ++kb) {{
                        ulong blk = exp_mt_base + ulong(kb);
                        const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk * 3ul) * 32ul + ulong(lane);
                        uint4 c0 = p4[0]; uint4 c1 = p4[32]; uint4 c2 = p4[64];
                        uint k0 = kb * 256u + local_c0;
                        {_body(t300_2)}
                    }}
                    float s0 = acc0.x + acc0.y; s0 += metal::simd_shuffle_xor(s0, ushort(1));
                    if ((lane & 1u) == 0u) d_out[ulong(t_off + bo) * ulong(m_rows) + ulong(row)] = s0 * alpha;
                    if (bo + 1u < t_len) {{
                        float s1 = acc1.x + acc1.y; s1 += metal::simd_shuffle_xor(s1, ushort(1));
                        if ((lane & 1u) == 0u) d_out[ulong(t_off + bo + 1u) * ulong(m_rows) + ulong(row)] = s1 * alpha;
                    }}
                }}
        """

    src = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint chunk = threadgroup_position_in_grid.x;
        uint g = threadgroup_position_in_grid.y;
        if (g >= n_active_buf[0]) return;

        uint e_idx = uint(slot_e[g]);
        uint t_off = uint(slot_off[g]);
        uint t_len = uint(slot_cnt[g]);

        uint mt_total = uint(down_soa_shape[1]);
        uint kb_total = uint(down_soa_shape[2]);
        uint m_rows = mt_total * 16u;
        uint n_cols = kb_total * 256u;

        uint cid = uint(down_cid[e_idx]);
        threadgroup uint4 tg_u4[512]; // 8 KB LUT ONLY
        const threadgroup half* tg_lut = reinterpret_cast<const threadgroup half*>(tg_u4);
        const device uint4* s4 = reinterpret_cast<const device uint4*>(down_luts + ulong(cid) * 4096ul);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        const device half* src_alpha = down_alpha + ulong(e_idx) * ulong(m_rows);
        const device half* x_base = mid_sorted + ulong(t_off) * ulong(n_cols);

        for (uint mi = 0u; mi < {mt_per_sg}u; ++mi) {{
            uint m_tile = chunk * {tiles_per_tg}u + mi * {num_sg}u + sg;
            if (m_tile >= mt_total) break;
            uint row = m_tile * 16u + local_r;
            float alpha = float(src_alpha[row]);
            ulong exp_mt_base = (ulong(e_idx) * ulong(mt_total) + ulong(m_tile)) * ulong(kb_total);
            if (t_len == 1u) {{
                const device half* x0 = x_base;
                float2 acc0 = float2(0.0f);
                for (uint kb = 0u; kb < kb_total; ++kb) {{
                    ulong blk = exp_mt_base + ulong(kb);
                    const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk * 3ul) * 32ul + ulong(lane);
                    uint4 c0 = p4[0]; uint4 c1 = p4[32]; uint4 c2 = p4[64];
                    uint k0 = kb * 256u + local_c0;
                    {_body(t300_1)}
                }}
                float s0 = acc0.x + acc0.y;
                s0 += metal::simd_shuffle_xor(s0, ushort(1));
                if ((lane & 1u) == 0u) d_out[ulong(t_off) * ulong(m_rows) + ulong(row)] = s0 * alpha;
            }} else {{
                {multi_branch}
            }}
        }}
    """
    tag = "4r" if enable_4row else "2r"
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_smallb_gpu_dn_canon_{tag}_sg{num_sg}_mt{mt_per_sg}",
        input_names=[
            "mid_sorted", "n_active_buf", "slot_e", "slot_off", "slot_cnt",
            "down_soa", "down_luts", "down_alpha", "down_cid",
        ],
        output_names=["d_out"],
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_moe_smallb_reduce_kernel():
    """Deterministic weighted top-8 reduction `(N_tok * 8, H) -> (N_tok, H)` with zero atomics."""
    src = """
        uint col = thread_position_in_grid.x;
        uint tok = thread_position_in_grid.y;
        uint m_rows = uint(d_out_shape[1]);
        if (col >= m_rows) return;
        float acc = 0.0f;
        uint base_r = tok * 8u;
        MLX_MTL_PRAGMA_UNROLL
        for (uint r = 0u; r < 8u; ++r) {
            uint row = uint(tok_row_map[base_r + r]);
            float w = top_val[base_r + r];
            acc = metal::fma(d_out[ulong(row) * ulong(m_rows) + ulong(col)], w, acc);
        }
        out[ulong(tok) * ulong(m_rows) + ulong(col)] = acc;
    """
    return mx.fast.metal_kernel(
        name="qwen4_moe_smallb_reduce_k8",
        input_names=["d_out", "tok_row_map", "top_val"],
        output_names=["out"],
        source=src,
        ensure_row_contiguous=True,
    )


def cquant_moe_small_b_gpu_soa(
    x_rot_h: mx.array,
    top_idx: Optional[mx.array],
    top_val: mx.array,
    signs_i_left: mx.array,
    signs_i_right: mx.array,
    gate_soa: mx.array,
    gate_luts: mx.array,
    gate_alpha: mx.array,
    gate_cid: mx.array,
    up_soa: mx.array,
    up_luts: mx.array,
    up_alpha: mx.array,
    up_cid: mx.array,
    down_soa: mx.array,
    down_luts: mx.array,
    down_alpha: mx.array,
    down_cid: mx.array,
    *,
    buckets: Optional[Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]] = None,
    return_d_out: bool = False,
) -> mx.array:
    """Zero-sync, 100%-deterministic pure-GPU routed MoE for `1 <= N_tok <= 16, top_k=8, 256 experts`.

    Args:
        buckets: optional precomputed `(n_active_out, slot_e, slot_off, slot_cnt, sorted_tok, tok_row_map)`
            from `qwen4_moe_smallb_route_and_bucket` (skips the bucketing launch; `top_idx` may be `None`).
        return_d_out: when True, return raw `[N_tok*8, m_dn]` FP32 down outputs directly so callers
            can fuse `reduce_k8 + shared + inv_Basis_2048 + HC inject` in a single launch.
    """
    from coastline_mlx.qwen4.basis import fused_moe_rht512_swiglu_rht512

    n_tok = int(x_rot_h.shape[0])
    assert 1 <= n_tok <= 16 and int(gate_soa.shape[0]) == 256, f"Expected 1 <= B <= 16 and E=256, got B={n_tok}, E={gate_soa.shape[0]}"
    p_rows = n_tok * 8
    max_slots = p_rows  # at most N_tok * 8 <= 128 unique active experts
    mt_gu = int(gate_soa.shape[1])
    m_gu = mt_gu * 16
    mt_dn = int(down_soa.shape[1])
    m_dn = mt_dn * 16

    # 1. 1-TG pure-GPU expert bucketing (or reuse precomputed Wave 2.1 fused route+bucket!)
    if buckets is not None:
        n_active_buf, slot_e, slot_off, slot_cnt, sorted_tok, tok_row_map = buckets
    else:
        assert top_idx is not None and int(top_idx.shape[1]) == 8
        kb = _get_moe_smallb_bucket_kernel()
        n_active_buf, slot_e, slot_off, slot_cnt, sorted_tok, tok_row_map = kb(
            inputs=[top_idx.astype(mx.int32)],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1,), (max_slots,), (max_slots,), (max_slots,), (p_rows,), (p_rows,)],
            output_dtypes=[mx.uint32, mx.uint16, mx.uint16, mx.uint16, mx.uint8, mx.uint8],
        )

    use_4row = qwen4_verify_moe_4row_enabled()

    # 2. Lean 8KB-TGEM Gate + Up (interleaved Gate/Up, canonical reduction + optional 4-row reuse)
    gu_sg, gu_mt = 4, 1
    gx_gu = (mt_gu + gu_sg * gu_mt - 1) // (gu_sg * gu_mt)
    k_gu = _get_moe_smallb_gu_kernel(gu_sg, gu_mt, enable_4row=use_4row)
    g_rot, u_rot = k_gu(
        inputs=[
            x_rot_h, n_active_buf, slot_e, slot_off, slot_cnt, sorted_tok,
            gate_soa, gate_luts, gate_alpha, gate_cid,
            up_soa, up_luts, up_alpha, up_cid,
        ],
        grid=(gx_gu * gu_sg * 32, 2 * max_slots, 1),
        threadgroup=(gu_sg * 32, 1, 1),
        output_shapes=[(p_rows, m_gu), (p_rows, m_gu)],
        output_dtypes=[mx.float32, mx.float32],
    )

    # 3. Fused RHT-512 + SwiGLU + RHT-512 over exact `p_rows` (<= 64 rows, zero padding!)
    mid_rot = fused_moe_rht512_swiglu_rht512(g_rot, u_rot, signs_i_left, signs_i_right, out_dtype=mx.float16)

    # 4. Lean 8KB-TGEM 3-bit Down (canonical reduction + optional 4-row weight reuse)
    dn_sg, dn_mt = 2, 1
    gx_dn = (mt_dn + dn_sg * dn_mt - 1) // (dn_sg * dn_mt)
    k_dn = _get_moe_smallb_dn_kernel(dn_sg, dn_mt, enable_4row=use_4row)
    d_out = k_dn(
        inputs=[
            mid_rot, n_active_buf, slot_e, slot_off, slot_cnt,
            down_soa, down_luts, down_alpha, down_cid,
        ],
        grid=(gx_dn * dn_sg * 32, max_slots, 1),
        threadgroup=(dn_sg * 32, 1, 1),
        output_shapes=[(p_rows, m_dn)],
        output_dtypes=[mx.float32],
    )[0]

    if return_d_out:
        return d_out

    # 5. Deterministic weighted top-8 reduce (zero atomics!)
    k_red = _get_moe_smallb_reduce_kernel()
    return k_red(
        inputs=[d_out, tok_row_map, top_val.reshape(p_rows).astype(mx.float32)],
        grid=(m_dn, n_tok, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(n_tok, m_dn)],
        output_dtypes=[mx.float32],
    )[0]


# ==============================================================================
# 8. Fused Multi-Row (1 <= N_tok <= 4096) HyperConnection Kernels (Verify & Prefill)
# ==============================================================================

_HC_SMALL_B_EPS_CACHE: Dict[float, mx.array] = {}


def _get_hc_small_b_eps(eps: float) -> mx.array:
    arr = _HC_SMALL_B_EPS_CACHE.get(eps)
    if arr is None:
        arr = mx.array([eps], dtype=mx.float32)
        _HC_SMALL_B_EPS_CACHE[eps] = arr
    return arr


@functools.lru_cache(maxsize=None)
def _get_fused_hc_prologue_8192_small_b_kernel(
    with_inject: bool,
    out_fp16: bool,
    with_pending: bool = False,
    write_hyper: bool = False,
    fp32_inject_mul: bool = False,
):
    """Multi-row (`grid.y = N_tok`, 512 threads/TG, 32 KB TG SRAM) fused HC prologue for `1 <= N_tok <= 4096`:
      0. Optional: pending 4-stream BF16 residual inject `h = bfloat16_t(hyper_in + pending_branch * pending_inj)`
         (writes `hyper_out` only when `write_hyper=True`; `write_hyper=False` skips the 8 MiB DRAM write!)
      1. 4-group (group_size=2048) zero-centered FP32 RMSNorm -> `normed_out[row, 8192]` BF16
      2. Optional: `inj_w[row, s] = 2 * sigmoid((normed_out[row] @ block_inject_w[s]) / 4)` -> BF16
      3. `fwd_Basis_8192(normed_out[row])` -> `normed_rot[row, 8192]` FP16 (or FP32)
    """
    scale_8192 = 1.0 / math.sqrt(8192.0)
    if with_pending:
        pending_setup = """
        const device bfloat16_t* pb_row = pending_branch + size_t(row) * 2048ul;
        const float pend_g = float(pending_inj[size_t(row) * 4ul + stream]);
        """
        if write_hyper:
            pending_setup += "        device bfloat16_t* h_out = hyper_out + base_8192;\n"
            store_h = "            h_out[col] = bfloat16_t(xv);\n"
        else:
            store_h = ""
        if fp32_inject_mul:
            add_expr = "float xv = float(bfloat16_t(float(h_in[col]) + float(pb_row[b_col]) * pend_g));"
        else:
            add_expr = (
                "float w_add = float(bfloat16_t(float(pb_row[b_col]) * pend_g));\n"
                "            float xv = float(bfloat16_t(float(h_in[col]) + w_add));"
            )
        load_raw = f"""
        float raw_v[16];
        float sq_sum = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            uint b_col = sub_sg * 512u + c;
            {add_expr}
{store_h}            raw_v[i] = xv;
            sq_sum = metal::fma(xv, xv, sq_sum);
        }}
        """
    else:
        pending_setup = ""
        load_raw = """
        float raw_v[16];
        float sq_sum = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {
            uint c = i * 32u + lane;
            float xv = float(h_in[block_off + c]);
            raw_v[i] = xv;
            sq_sum = metal::fma(xv, xv, sq_sum);
        }
        """

    if with_inject:
        inject_body = """
        device bfloat16_t* iw_row = inj_w + size_t(row) * 4ul;
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            float d_acc = 0.0f;
            const device bfloat16_t* wj = block_inject_w + size_t(j) * 8192ul + size_t(block_off);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 16u; ++i) {
                uint c = i * 32u + lane;
                d_acc = metal::fma(norm_v[i], float(wj[c]), d_acc);
            }
            float s_dot = metal::simd_sum(d_acc);
            if (lane == 0u) smem[0][j * 16u + sg] = s_dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4u) {
            float tot = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 16u; ++s) tot += smem[0][tid * 16u + s];
            float val = 2.0f / (1.0f + metal::exp(-(tot * 0.25f)));
            iw_row[tid] = bfloat16_t(val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
    else:
        inject_body = ""

    if out_fp16:
        store_rot = f"nr_out[b * 512u + tid] = half(metal::clamp(u[b] * {scale_8192:.9g}f, -65280.0f, 65280.0f));"
    else:
        store_rot = f"nr_out[b * 512u + tid] = u[b] * {scale_8192:.9g}f;"

    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..511
        uint row = threadgroup_position_in_grid.y;   // 0..N_tok-1
        uint sg = tid >> 5;                          // 0..15 (4 SGs per 2048-stream)
        uint lane = tid & 31u;
        uint stream = sg >> 2;                       // 0..3
        uint sub_sg = sg & 3u;                       // 0..3 within stream
        uint block_off = sg * 512u;

        size_t base_8192 = size_t(row) * 8192ul;
        const device bfloat16_t* h_in = hyper_in + base_8192;
        device bfloat16_t* n_out = normed_out + base_8192;
        auto nr_out = normed_rot + base_8192;
        {pending_setup}

        threadgroup float smem[16][512]; // 32 KB (reused for reductions before FWHT)
        {load_raw}
        float s_sq = metal::simd_sum(sq_sum);
        if (lane == 0u) smem[0][stream * 4u + sub_sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float stream_sq = smem[0][stream * 4u + 0u] + smem[0][stream * 4u + 1u] + smem[0][stream * 4u + 2u] + smem[0][stream * 4u + 3u];
        float rrms = metal::rsqrt(stream_sq * (1.0f / 2048.0f) + eps[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float norm_v[16];
        float v[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            float nv = float(bfloat16_t(raw_v[i] * rrms * float(hc_norm_w1[col])));
            norm_v[i] = nv;
            n_out[col] = bfloat16_t(nv);
            v[i] = nv * float(signs_8192[col]);
        }}
        {inject_body}

        fwht_512_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            smem[sg][c] = v[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float u[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint b = 0u; b < 16u; ++b) u[b] = smem[b][tid];
        fwht_16_in_reg(u);
        MLX_MTL_PRAGMA_UNROLL
        for (uint b = 0u; b < 16u; ++b) {{
            {store_rot}
        }}
    """
    in_names = ["hyper_in", "hc_norm_w1", "signs_8192", "eps"]
    out_names = []
    if with_pending:
        in_names.extend(["pending_branch", "pending_inj"])
        if write_hyper:
            out_names.append("hyper_out")
    out_names.extend(["normed_out", "normed_rot"])
    if with_inject:
        in_names.append("block_inject_w")
        out_names.append("inj_w")
    pend_tag = ("_pw" if write_hyper else "_pno") if with_pending else ""
    mul_tag = "_fp32mul" if (with_pending and fp32_inject_mul) else ""
    return mx.fast.metal_kernel(
        name=f"qwen4_fused_hc_prologue_8192_smallb_{'inj' if with_inject else 'noinj'}_{'f16' if out_fp16 else 'f32'}{pend_tag}{mul_tag}",
        input_names=in_names,
        output_names=out_names,
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


def fused_hc_prologue_8192_small_b(
    hyper_in: mx.array,
    hc_norm_w1: mx.array,
    signs_8192: mx.array,
    eps: float,
    block_inject_w: Optional[mx.array] = None,
    *,
    rot_dtype: mx.Dtype = mx.float16,
    pending_branch: Optional[mx.array] = None,
    pending_inj: Optional[mx.array] = None,
    write_hyper: bool = True,
    fp32_inject_mul: bool = False,
):
    """Multi-row fused HC norm + optional pending inject + optional inject weights + `fwd_Basis_8192` for `1 <= N_tok <= 4096`.

    When `pending_branch` and `pending_inj` are omitted, returns `(normed_out, normed_rot, inj_w)`
    (100% backward-compatible). When `pending_branch` + `pending_inj` are provided:
      - `write_hyper=False` (norm-only mode for Attn HC paired with `fused_hc_double_inject_prologue_8192`):
        applies the pending injection in registers without writing `hyper_out` and returns
        `(normed_out, normed_rot, inj_w)`.
      - `write_hyper=True`: writes `hyper_out` and returns `(hyper_out, normed_out, normed_rot, inj_w)`.
      - `fp32_inject_mul=True`: uses `bfloat16_t(h + pb * g)` in FP32 without intermediate BF16 round
        on `pb * g`, matching `megakernel.py` bit-for-bit (default `False`).
    """
    assert (pending_branch is None) == (pending_inj is None), (
        "pending_branch and pending_inj must be provided together or both omitted"
    )
    orig_shape = hyper_in.shape
    n_tok = hyper_in.size // 8192
    assert 1 <= n_tok <= 4096 and int(orig_shape[-1]) == 8192
    out_fp16 = rot_dtype == mx.float16
    eps_arr = _get_hc_small_b_eps(eps)
    x2 = hyper_in.reshape(n_tok, 8192)
    if x2.dtype != mx.bfloat16:
        x2 = x2.astype(mx.bfloat16)
    rot_dt = mx.float16 if out_fp16 else mx.float32

    with_pending = pending_branch is not None
    emit_hyper = with_pending and bool(write_hyper)
    inputs = [x2, hc_norm_w1, signs_8192, eps_arr]
    out_shapes = []
    out_dtypes = []
    if with_pending:
        assert pending_branch is not None and pending_inj is not None
        pb = pending_branch.reshape(n_tok, 2048)
        if pb.dtype != mx.bfloat16:
            pb = pb.astype(mx.bfloat16)
        pi = pending_inj.reshape(n_tok, 4)
        if pi.dtype != mx.bfloat16:
            pi = pi.astype(mx.bfloat16)
        inputs.extend([pb, pi])
        if emit_hyper:
            out_shapes.append((n_tok, 8192))
            out_dtypes.append(mx.bfloat16)
    out_shapes.extend([(n_tok, 8192), (n_tok, 8192)])
    out_dtypes.extend([mx.bfloat16, rot_dt])
    with_inject = block_inject_w is not None
    if with_inject:
        assert block_inject_w is not None
        bw = block_inject_w if block_inject_w.dtype == mx.bfloat16 else block_inject_w.astype(mx.bfloat16)
        inputs.append(bw)
        out_shapes.append((n_tok, 4))
        out_dtypes.append(mx.bfloat16)

    k = _get_fused_hc_prologue_8192_small_b_kernel(
        with_inject,
        out_fp16,
        with_pending=with_pending,
        write_hyper=emit_hyper,
        fp32_inject_mul=bool(fp32_inject_mul),
    )
    res = k(
        inputs=inputs,
        grid=(512, n_tok, 1),
        threadgroup=(512, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    idx = 0
    hyper_out = None
    if emit_hyper:
        hyper_out = res[idx].reshape(orig_shape)
        idx += 1
    normed_out = res[idx]
    normed_rot = res[idx + 1]
    inj_w = res[idx + 2].reshape(*orig_shape[:-1], 4) if with_inject else None
    if emit_hyper:
        return hyper_out, normed_out, normed_rot, inj_w
    return normed_out, normed_rot, inj_w


@functools.lru_cache(maxsize=None)
def _get_fused_hc_double_inject_prologue_8192_kernel(
    with_inject: bool,
    out_fp16: bool,
    fp32_inject_mul: bool = False,
):
    """Multi-row (`grid.y = N_tok`, 512 threads/TG, 32 KB TG SRAM) double-inject HC prologue for `1 <= N_tok <= 4096`.

    Ports `Qwen4ExpHCFused`'s `doubleInject` pattern:
      1. Reads `hyper_in`, `(branch1, inj1)`, `(branch2, inj2)`
      2. Applies BOTH sequential BF16 injections in registers (`fp32_inject_mul=True` matches `megakernel.py`)
      3. Writes `hyper_out = h2` ONCE (eliminates intermediate 8 MiB write + 8 MiB read per layer!)
      4. Computes 4-group zero-centered RMSNorm (`normed_out`), optional `inj_w`, and `fwd_Basis_8192` (`normed_rot`).
    """
    scale_8192 = 1.0 / math.sqrt(8192.0)
    if with_inject:
        inject_body = """
        device bfloat16_t* iw_row = inj_w + size_t(row) * 4ul;
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            float d_acc = 0.0f;
            const device bfloat16_t* wj = block_inject_w + size_t(j) * 8192ul + size_t(block_off);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 16u; ++i) {
                uint c = i * 32u + lane;
                d_acc = metal::fma(norm_v[i], float(wj[c]), d_acc);
            }
            float s_dot = metal::simd_sum(d_acc);
            if (lane == 0u) smem[0][j * 16u + sg] = s_dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4u) {
            float tot = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 16u; ++s) tot += smem[0][tid * 16u + s];
            float val = 2.0f / (1.0f + metal::exp(-(tot * 0.25f)));
            iw_row[tid] = bfloat16_t(val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
    else:
        inject_body = ""

    if out_fp16:
        store_rot = f"nr_out[b * 512u + tid] = half(metal::clamp(u[b] * {scale_8192:.9g}f, -65280.0f, 65280.0f));"
    else:
        store_rot = f"nr_out[b * 512u + tid] = u[b] * {scale_8192:.9g}f;"

    if fp32_inject_mul:
        double_add_body = """
            float h1 = float(bfloat16_t(float(h_in[col]) + float(b1_row[b_col]) * g1));
            float h2 = float(bfloat16_t(h1 + float(b2_row[b_col]) * g2));"""
    else:
        double_add_body = """
            float w1 = float(bfloat16_t(float(b1_row[b_col]) * g1));
            float h1 = float(bfloat16_t(float(h_in[col]) + w1));
            float w2 = float(bfloat16_t(float(b2_row[b_col]) * g2));
            float h2 = float(bfloat16_t(h1 + w2));"""

    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..511
        uint row = threadgroup_position_in_grid.y;   // 0..N_tok-1
        uint sg = tid >> 5;                          // 0..15 (4 SGs per 2048-stream)
        uint lane = tid & 31u;
        uint stream = sg >> 2;                       // 0..3
        uint sub_sg = sg & 3u;                       // 0..3 within stream
        uint block_off = sg * 512u;

        size_t base_8192 = size_t(row) * 8192ul;
        size_t base_2048 = size_t(row) * 2048ul;
        size_t base_4 = size_t(row) * 4ul;
        const device bfloat16_t* h_in = hyper_in + base_8192;
        const device bfloat16_t* b1_row = branch1 + base_2048;
        const device bfloat16_t* b2_row = branch2 + base_2048;
        device bfloat16_t* h_out = hyper_out + base_8192;
        device bfloat16_t* n_out = normed_out + base_8192;
        auto nr_out = normed_rot + base_8192;

        const float g1 = float(inj1[base_4 + stream]);
        const float g2 = float(inj2[base_4 + stream]);

        threadgroup float smem[16][512]; // 32 KB (reused for reductions before FWHT)

        float raw_v[16];
        float sq_sum = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            uint b_col = sub_sg * 512u + c;
            {double_add_body}
            h_out[col] = bfloat16_t(h2);
            raw_v[i] = h2;
            sq_sum = metal::fma(h2, h2, sq_sum);
        }}
        float s_sq = metal::simd_sum(sq_sum);
        if (lane == 0u) smem[0][stream * 4u + sub_sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float stream_sq = smem[0][stream * 4u + 0u] + smem[0][stream * 4u + 1u] + smem[0][stream * 4u + 2u] + smem[0][stream * 4u + 3u];
        float rrms = metal::rsqrt(stream_sq * (1.0f / 2048.0f) + eps[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float norm_v[16];
        float v[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            float nv = float(bfloat16_t(raw_v[i] * rrms * float(norm_w[col])));
            norm_v[i] = nv;
            n_out[col] = bfloat16_t(nv);
            v[i] = nv * float(signs_8192[col]);
        }}
        {inject_body}

        fwht_512_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            smem[sg][c] = v[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float u[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint b = 0u; b < 16u; ++b) u[b] = smem[b][tid];
        fwht_16_in_reg(u);
        MLX_MTL_PRAGMA_UNROLL
        for (uint b = 0u; b < 16u; ++b) {{
            {store_rot}
        }}
    """
    in_names = ["hyper_in", "branch1", "inj1", "branch2", "inj2", "norm_w", "signs_8192", "eps"]
    out_names = ["hyper_out", "normed_out", "normed_rot"]
    if with_inject:
        in_names.append("block_inject_w")
        out_names.append("inj_w")
    mul_tag = "_fp32mul" if fp32_inject_mul else ""
    return mx.fast.metal_kernel(
        name=f"qwen4_fused_hc_double_inject_prologue_8192_{'inj' if with_inject else 'noinj'}_{'f16' if out_fp16 else 'f32'}{mul_tag}",
        input_names=in_names,
        output_names=out_names,
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


def fused_hc_double_inject_prologue_8192(
    hyper_in: mx.array,
    branch1: mx.array,
    inj1: mx.array,
    branch2: mx.array,
    inj2: mx.array,
    norm_w: mx.array,
    signs_right_8192: mx.array,
    eps: float = 1e-6,
    out_fp16: bool = False,
    *,
    block_inject_w: Optional[mx.array] = None,
    fp32_inject_mul: bool = False,
):
    """Fused double-inject + 4-group zero-centered RMSNorm + `fwd_Basis_8192` for `1 <= N_tok <= 4096`.

    When `fp32_inject_mul=True`, applies `bfloat16_t(h + b * g)` in FP32 without intermediate
    BF16 rounding on `b * g`, matching `megakernel.py` bit-for-bit (default `False`).

    Note: `norm_w` is the pre-shifted `1.0 + weight` vector (`hc_norm.weight_plus_1`),
    matching `fused_hc_prologue_8192_small_b` and `Qwen4ZeroCenteredRMSNorm`.

    Returns:
      - `(hyper_out, normed_out, normed_rot)` when `block_inject_w is None`
      - `(hyper_out, normed_out, normed_rot, inj_w)` when `block_inject_w is not None`
    """
    orig_shape = hyper_in.shape
    n_tok = hyper_in.size // 8192
    assert 1 <= n_tok <= 4096 and int(orig_shape[-1]) == 8192
    eps_arr = _get_hc_small_b_eps(eps)
    h2 = hyper_in.reshape(n_tok, 8192)
    if h2.dtype != mx.bfloat16:
        h2 = h2.astype(mx.bfloat16)
    b1 = branch1.reshape(n_tok, 2048)
    if b1.dtype != mx.bfloat16:
        b1 = b1.astype(mx.bfloat16)
    i1 = inj1.reshape(n_tok, 4)
    if i1.dtype != mx.bfloat16:
        i1 = i1.astype(mx.bfloat16)
    b2 = branch2.reshape(n_tok, 2048)
    if b2.dtype != mx.bfloat16:
        b2 = b2.astype(mx.bfloat16)
    i2 = inj2.reshape(n_tok, 4)
    if i2.dtype != mx.bfloat16:
        i2 = i2.astype(mx.bfloat16)

    rot_dt = mx.float16 if out_fp16 else mx.float32
    with_inject = block_inject_w is not None
    inputs = [h2, b1, i1, b2, i2, norm_w, signs_right_8192, eps_arr]
    out_shapes = [(n_tok, 8192), (n_tok, 8192), (n_tok, 8192)]
    out_dtypes = [mx.bfloat16, mx.bfloat16, rot_dt]
    if with_inject:
        assert block_inject_w is not None
        bw = block_inject_w if block_inject_w.dtype == mx.bfloat16 else block_inject_w.astype(mx.bfloat16)
        inputs.append(bw)
        out_shapes.append((n_tok, 4))
        out_dtypes.append(mx.bfloat16)

    k = _get_fused_hc_double_inject_prologue_8192_kernel(
        with_inject, bool(out_fp16), fp32_inject_mul=bool(fp32_inject_mul)
    )
    res = k(
        inputs=inputs,
        grid=(512, n_tok, 1),
        threadgroup=(512, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    hyper_out = res[0].reshape(orig_shape)
    normed_out = res[1]
    normed_rot = res[2]
    if with_inject:
        return hyper_out, normed_out, normed_rot, res[3].reshape(*orig_shape[:-1], 4)
    return hyper_out, normed_out, normed_rot


@functools.lru_cache(maxsize=None)
def _get_fused_hc_mid_rht256_silu_rht256_small_b_kernel(out_fp16: bool):
    """Multi-row (`grid.y = N_tok`, 1-SG/row, 0 B TG SRAM) `inv_Basis_256 -> silu(x/4) -> fwd_Basis_256`."""
    store_expr = (
        "out[base_256 + col] = half(metal::clamp(v[i] * 0.0625f, -65280.0f, 65280.0f));"
        if out_fp16
        else "out[base_256 + col] = v[i] * 0.0625f;"
    )
    source = f"""
        uint lane = thread_position_in_threadgroup.x; // 0..31 (8 floats/lane)
        uint row = threadgroup_position_in_grid.y;    // 0..N_tok-1
        size_t base_256 = size_t(row) * 256ul;
        float v[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint col = i * 32u + lane;
            v[i] = float(down_rot[base_256 + col]);
        }}
        fwht_256_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint col = i * 32u + lane;
            float x = (v[i] * 0.0625f * float(signs_left[col])) * 0.25f;
            float act = float(bfloat16_t(x / (1.0f + metal::exp(-x))));
            v[i] = act * float(signs_right[col]);
        }}
        fwht_256_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint col = i * 32u + lane;
            {store_expr}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_fused_hc_mid_256_smallb_{'f16' if out_fp16 else 'f32'}",
        input_names=["down_rot", "signs_left", "signs_right"],
        output_names=["out"],
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


def fused_hc_mid_rht256_silu_rht256_small_b(
    down_rot: mx.array,
    signs_left: mx.array,
    signs_right: mx.array,
    *,
    out_dtype: mx.Dtype = mx.float16,
) -> mx.array:
    """Multi-row fused `inv_Basis_256 -> silu(x / 4) -> BF16 -> fwd_Basis_256` for `1 <= N_tok <= 4096`."""
    n_tok = down_rot.size // 256
    assert 1 <= n_tok <= 4096
    out_fp16 = out_dtype == mx.float16
    k = _get_fused_hc_mid_rht256_silu_rht256_small_b_kernel(out_fp16)
    d2 = down_rot.reshape(n_tok, 256)
    d_in = d2 if d2.dtype == mx.float32 else d2.astype(mx.float32)
    return k(
        inputs=[d_in, signs_left, signs_right],
        grid=(32, n_tok, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(n_tok, 256)],
        output_dtypes=[mx.float16 if out_fp16 else mx.float32],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_fused_hc_mid_rht256_silu_rht256_splitk_small_b_kernel(out_fp16: bool):
    """Wave 4 (P1.1): 1-SG/row fused Split-K reduce + `inv_Basis_256 -> silu(x/4) -> fwd_Basis_256` (0 B TG SRAM).

    Accepts `[SK, N_tok, 256]` FP32 partial sums from `cquant_gemm_small_b_soa(..., split_k=SK, return_partials=True)`
    and sums all `SK` splits in-register before `FWHT_256 + SiLU + FWHT_256` -> `[N_tok, 256]`,
    eliminating 81 `mx.sum` launches per verify step.
    """
    store_expr = (
        "out[row_off + col] = half(metal::clamp(v[i] * 0.0625f, -65280.0f, 65280.0f));"
        if out_fp16
        else "out[row_off + col] = v[i] * 0.0625f;"
    )
    source = f"""
        uint lane = thread_position_in_threadgroup.x; // 0..31 (8 floats/lane)
        uint row = threadgroup_position_in_grid.y;    // 0..N_tok-1
        uint sk_cnt = uint(down_parts_shape[0]);
        uint n_tok = uint(down_parts_shape[1]);
        size_t sk_stride = size_t(n_tok) * 256ul;
        size_t row_off = size_t(row) * 256ul;

        float v[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint col = i * 32u + lane;
            float acc = 0.0f;
            for (uint s = 0u; s < sk_cnt; ++s) {{
                acc += float(down_parts[size_t(s) * sk_stride + row_off + size_t(col)]);
            }}
            v[i] = acc;
        }}
        fwht_256_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint col = i * 32u + lane;
            float x = (v[i] * 0.0625f * float(signs_left[col])) * 0.25f;
            float act = float(bfloat16_t(x / (1.0f + metal::exp(-x))));
            v[i] = act * float(signs_right[col]);
        }}
        fwht_256_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint col = i * 32u + lane;
            {store_expr}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_fused_hc_mid_256_splitk_smallb_{'f16' if out_fp16 else 'f32'}",
        input_names=["down_parts", "signs_left", "signs_right"],
        output_names=["out"],
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


def fused_hc_mid_rht256_silu_rht256_splitk_small_b(
    down_parts: mx.array,
    signs_left: mx.array,
    signs_right: mx.array,
    *,
    out_dtype: mx.Dtype = mx.float16,
) -> mx.array:
    """Wave 4 (P1.1): Multi-row fused Split-K reduce + `inv_Basis_256 -> silu(x / 4) -> BF16 -> fwd_Basis_256`.

    Accepts either:
      - `[SK, B, 256]` (or `[SK, ..., 256]`) partial sums from `cquant_gemm_small_b_soa(..., split_k=SK, return_partials=True)`
      - `[B, 256]` (2D, `SK=1` already reduced)
    Returns `[B, 256]` in `out_dtype` (`mx.float16` or `mx.float32`).
    """
    assert int(down_parts.shape[-1]) == 256, f"Expected trailing dim 256, got {down_parts.shape}"
    if down_parts.ndim == 2:
        return fused_hc_mid_rht256_silu_rht256_small_b(
            down_parts, signs_left, signs_right, out_dtype=out_dtype
        )
    assert down_parts.ndim >= 3, f"Expected [SK, B, 256] or [B, 256], got {down_parts.shape}"
    sk = int(down_parts.shape[0])
    n_tok = down_parts.size // (sk * 256)
    assert 1 <= n_tok <= 4096, f"Expected 1 <= B <= 4096, got B={n_tok}"
    if sk == 1:
        return fused_hc_mid_rht256_silu_rht256_small_b(
            down_parts.reshape(n_tok, 256), signs_left, signs_right, out_dtype=out_dtype
        )
    out_fp16 = out_dtype == mx.float16
    k = _get_fused_hc_mid_rht256_silu_rht256_splitk_small_b_kernel(out_fp16)
    d3 = down_parts.reshape(sk, n_tok, 256)
    d_in = d3 if d3.dtype == mx.float32 else d3.astype(mx.float32)
    return k(
        inputs=[d_in, signs_left, signs_right],
        grid=(32, n_tok, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(n_tok, 256)],
        output_dtypes=[mx.float16 if out_fp16 else mx.float32],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_fused_hc_epilogue_rht8192_mix_small_b_kernel():
    """Multi-row (`grid.y = N_tok`, 512 threads/TG, 32 KB TG SRAM): `inv_Basis_8192 -> sigmoid * normed -> 4-stream mean`."""
    scale_8192 = 1.0 / math.sqrt(8192.0)
    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..511
        uint row = threadgroup_position_in_grid.y;   // 0..N_tok-1
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint block_off = sg * 512u;

        size_t base_8192 = size_t(row) * 8192ul;
        size_t base_2048 = size_t(row) * 2048ul;
        const device float* u_row = up_rot + base_8192;
        const device bfloat16_t* n_row = normed + base_8192;
        device bfloat16_t* m_row = mixed_out + base_2048;

        threadgroup float smem[16][512];

        float v[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            v[i] = float(u_row[block_off + c]);
        }}
        fwht_512_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            smem[sg][c] = v[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float u[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint b = 0u; b < 16u; ++b) u[b] = smem[b][tid];
        fwht_16_in_reg(u);

        MLX_MTL_PRAGMA_UNROLL
        for (uint sub = 0u; sub < 4u; ++sub) {{
            float acc = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 4u; ++s) {{
                uint b = s * 4u + sub;
                uint col = b * 512u + tid;
                float up_val = u[b] * {scale_8192:.9g}f * float(signs_left_8192[col]);
                float sig_w = float(bfloat16_t(1.0f / (1.0f + metal::exp(-up_val))));
                acc += float(bfloat16_t(sig_w * float(n_row[col])));
            }}
            m_row[sub * 512u + tid] = bfloat16_t(acc * 0.25f);
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_hc_epilogue_8192_mix_smallb",
        input_names=["up_rot", "normed", "signs_left_8192"],
        output_names=["mixed_out"],
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


def fused_hc_epilogue_rht8192_mix_small_b(
    up_rot: mx.array,
    normed: mx.array,
    signs_left_8192: mx.array,
    out_batch_shape: Tuple[int, ...],
) -> mx.array:
    """Multi-row fused `inv_Basis_8192 -> sigmoid(up) * normed -> 4-stream mean` returning `(*out_batch_shape, 2048)` BF16 for `1 <= N_tok <= 4096`."""
    n_tok = up_rot.size // 8192
    assert 1 <= n_tok <= 4096
    k = _get_fused_hc_epilogue_rht8192_mix_small_b_kernel()
    u2 = up_rot.reshape(n_tok, 8192)
    u_in = u2 if u2.dtype == mx.float32 else u2.astype(mx.float32)
    n2 = normed.reshape(n_tok, 8192)
    n_in = n2 if n2.dtype == mx.bfloat16 else n2.astype(mx.bfloat16)
    out = k(
        inputs=[u_in, n_in, signs_left_8192],
        grid=(512, n_tok, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(n_tok, 2048)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out.reshape(*out_batch_shape, 2048)


@functools.lru_cache(maxsize=None)
def _get_fused_hc_residual_inject_8192_small_b_kernel(fp32_inject_mul: bool = False):
    """Multi-row (`grid.y = N_tok`) 4-stream BF16 residual update `hyper_in + sub_out * inj_w`."""
    if fp32_inject_mul:
        body = r"""
        hyper_out[h_base + 0ul * 2048ul + idx] = bfloat16_t(float(hyper_in[h_base + 0ul * 2048ul + idx]) + sub * w0);
        hyper_out[h_base + 1ul * 2048ul + idx] = bfloat16_t(float(hyper_in[h_base + 1ul * 2048ul + idx]) + sub * w1);
        hyper_out[h_base + 2ul * 2048ul + idx] = bfloat16_t(float(hyper_in[h_base + 2ul * 2048ul + idx]) + sub * w2);
        hyper_out[h_base + 3ul * 2048ul + idx] = bfloat16_t(float(hyper_in[h_base + 3ul * 2048ul + idx]) + sub * w3);"""
    else:
        body = r"""
        hyper_out[h_base + 0ul * 2048ul + idx] = bfloat16_t(float(hyper_in[h_base + 0ul * 2048ul + idx]) + float(bfloat16_t(sub * w0)));
        hyper_out[h_base + 1ul * 2048ul + idx] = bfloat16_t(float(hyper_in[h_base + 1ul * 2048ul + idx]) + float(bfloat16_t(sub * w1)));
        hyper_out[h_base + 2ul * 2048ul + idx] = bfloat16_t(float(hyper_in[h_base + 2ul * 2048ul + idx]) + float(bfloat16_t(sub * w2)));
        hyper_out[h_base + 3ul * 2048ul + idx] = bfloat16_t(float(hyper_in[h_base + 3ul * 2048ul + idx]) + float(bfloat16_t(sub * w3)));"""

    source = f"""
        uint idx = thread_position_in_grid.x; // 0..2047
        uint row = thread_position_in_grid.y; // 0..N_tok-1
        size_t h_base = size_t(row) * 8192ul;
        size_t s_base = size_t(row) * 2048ul;
        size_t w_base = size_t(row) * 4ul;
        float sub = float(sub_out[s_base + idx]);
        float w0 = float(inj_w[w_base + 0u]);
        float w1 = float(inj_w[w_base + 1u]);
        float w2 = float(inj_w[w_base + 2u]);
        float w3 = float(inj_w[w_base + 3u]);
        {body}
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_hc_residual_8192_smallb_fp32mul" if fp32_inject_mul else "qwen4_fused_hc_residual_8192_smallb",
        input_names=["hyper_in", "sub_out", "inj_w"],
        output_names=["hyper_out"],
        source=source,
        ensure_row_contiguous=True,
    )


def fused_hc_residual_inject_8192_small_b(
    hyper_in: mx.array,
    sub_out: mx.array,
    inj_w: mx.array,
    *,
    fp32_inject_mul: bool = False,
) -> mx.array:
    """Multi-row fused 4-stream residual injection `(*batch, 8192)` BF16 for `1 <= N_tok <= 4096`.

    When `fp32_inject_mul=True`, uses `bfloat16_t(h + sub * w)` in FP32 without intermediate
    BF16 rounding on `sub * w`, matching `megakernel.py` bit-for-bit (default `False`).
    """
    orig_shape = hyper_in.shape
    n_tok = hyper_in.size // 8192
    assert 1 <= n_tok <= 4096
    k = _get_fused_hc_residual_inject_8192_small_b_kernel(fp32_inject_mul=bool(fp32_inject_mul))
    h_in = hyper_in.reshape(n_tok, 8192)
    s_in = sub_out.reshape(n_tok, 2048)
    w_in = inj_w.reshape(n_tok, 4)
    if h_in.dtype != mx.bfloat16:
        h_in = h_in.astype(mx.bfloat16)
    if s_in.dtype != mx.bfloat16:
        s_in = s_in.astype(mx.bfloat16)
    if w_in.dtype != mx.bfloat16:
        w_in = w_in.astype(mx.bfloat16)
    out = k(
        inputs=[h_in, s_in, w_in],
        grid=(2048, n_tok, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_tok, 8192)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out.reshape(orig_shape)
