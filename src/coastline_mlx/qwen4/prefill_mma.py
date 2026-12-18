"""Fused Dequant-in-Register `simdgroup_matrix<half>` Metal Prefill MMA Kernels for Qwen4-35B-A3B.

Eliminates the temporary dense `[M, N]` FP16/BF16 weight allocation and unified RAM
write+read round-trip during prompt prefill (`B > 8`) for Coastline 2.00 / 3.00 bpw
zero-bloat lane-disjoint SoA tensors:

  1. Dense Prefill MMA (`cquant_prefill_mma_soa`, gated by `COASTLINE_QWEN4_FUSED_PREFILL_MMA`):
       - `64x64x16` (4 SGs, 14.0 KB TG SRAM): 0 redundant SoA loads, 4x4 acc/SG, 100% coalesced store
       - `32x32x32` (4 SGs, 13.0 KB TG SRAM): high grid occupancy for small `B` (9..63) or small `M`
       - Handles arbitrary `B >= 1`, `M % 16 == 0`, `N % 256 == 0` with FP32 accumulation & `row_alpha`
  2. Zero-Sync Grouped MoE Prefill MMA (`cquant_moe_prefill_mma_soa`, gated by `COASTLINE_QWEN4_FUSED_MOE_MMA`):
       - 1-TG 256-thread GPU binary-search tile scheduler (`BM=32`, 0 CPU sync)
       - Single-launch fused 2.00 bpw Gate + Up `32x64x16` MMA (12.6 KB TG SRAM, direct `sorted_tok` gather)
       - Single-launch fused 3.00 bpw Down `32x64x16` MMA (12.5 KB TG SRAM)
"""

from __future__ import annotations

import functools
import os
from typing import Optional, Tuple

import mlx.core as mx

from coastline_mlx._device import resolve_g13_bool_flag
from coastline_mlx.qwen4.moe_opt_kernels import (
    qwen4_moe_prefill_counting_sort_tiles,
    qwen4_prefill_count_sort_enabled,
)

_FP16_SAFE_MAX: float = 65280.0


def qwen4_fused_prefill_mma_enabled() -> bool:
    """Return True when `COASTLINE_QWEN4_FUSED_PREFILL_MMA=1` (opt-in; default False)."""
    return resolve_g13_bool_flag("COASTLINE_QWEN4_FUSED_PREFILL_MMA", default_on_g13=False)


def qwen4_fused_moe_mma_enabled() -> bool:
    """Return True when `COASTLINE_QWEN4_FUSED_MOE_MMA` is enabled (defaults ON on Apple G13: -1.17 GB peak RAM & faster steady prefill).

    Respects `COASTLINE_QWEN4_GPU_MOE_PREFILL=0` as a master kill-switch when `COASTLINE_QWEN4_FUSED_MOE_MMA`
    is unset/auto; explicit `COASTLINE_QWEN4_FUSED_MOE_MMA=1` still overrides.
    """
    raw = os.environ.get("COASTLINE_QWEN4_FUSED_MOE_MMA")
    if raw is None or raw.strip().lower() in ("", "auto"):
        gpu_moe_raw = os.environ.get("COASTLINE_QWEN4_GPU_MOE_PREFILL")
        if gpu_moe_raw is not None and gpu_moe_raw.strip().lower() in ("0", "false", "no", "off"):
            return False
    return resolve_g13_bool_flag("COASTLINE_QWEN4_FUSED_MOE_MMA", default_on_g13=True)


def qwen4_moe_var_tiles_enabled() -> bool:
    """Return True when `COASTLINE_QWEN4_MOE_VAR_TILES` is enabled (`BM=32` + `BM=16` tails; auto -> True on G13)."""
    return resolve_g13_bool_flag("COASTLINE_QWEN4_MOE_VAR_TILES", default_on_g13=True)


def resolve_qwen4_moe_mma_chain(kind: str = "dn") -> int:
    """Resolve `COASTLINE_QWEN4_MOE_MMA_CHAIN` (`1`, `2`, or `4`; default `'2'` for `dn`, `'1'` for `gu`)."""
    raw = os.environ.get("COASTLINE_QWEN4_MOE_MMA_CHAIN")
    if raw is None or raw.strip().lower() in ("", "auto"):
        return 2 if kind == "dn" else 1
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid COASTLINE_QWEN4_MOE_MMA_CHAIN={raw!r}; expected 1, 2, 4, or auto."
        ) from exc
    if val not in (1, 2, 4):
        raise ValueError(
            f"Invalid COASTLINE_QWEN4_MOE_MMA_CHAIN={raw!r}; expected 1, 2, or 4."
        )
    return val


def qwen4_moe_mma_prefetch_enabled() -> bool:
    """Return True when `COASTLINE_QWEN4_MOE_MMA_PREFETCH=1` (opt-in `kb+1` SoA word prefetch on `BM=16`; default `'0'`)."""
    return resolve_g13_bool_flag("COASTLINE_QWEN4_MOE_MMA_PREFETCH", default_on_g13=False)


def resolve_qwen4_dense_mma_band() -> int:
    """Resolve `COASTLINE_QWEN4_DENSE_MMA_BAND` (`1`, `2`, or `4`; default `'1'`, benchmark-gated grid swizzle)."""
    raw = os.environ.get("COASTLINE_QWEN4_DENSE_MMA_BAND")
    if raw is None or raw.strip().lower() in ("", "auto"):
        return 1
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Invalid COASTLINE_QWEN4_DENSE_MMA_BAND={raw!r}; expected 1, 2, 4, or auto."
        ) from exc
    if val not in (1, 2, 4):
        raise ValueError(
            f"Invalid COASTLINE_QWEN4_DENSE_MMA_BAND={raw!r}; expected 1, 2, or 4."
        )
    return val


def _safe_fp16(x: mx.array) -> mx.array:
    """Cast `x` to `mx.float16` with finite range clamping (`[-65280, 65280]`, exact in BF16/FP16/FP32)."""
    if x.dtype == mx.float16:
        return x
    return mx.clip(x, -_FP16_SAFE_MAX, _FP16_SAFE_MAX).astype(mx.float16)


# ==============================================================================
# Shared Metal Header: Lane-Disjoint SoA Tile Dequantization into TG Staging
# ==============================================================================

_PREFILL_MMA_HEADER = r"""
#include <metal_simdgroup_matrix>

// Decode one 16x16 2.00 bpw Coastline tile (32 lanes x 8 weights/lane) into TG half staging.
// `w_tile_base` must be 16-byte aligned and `w_stride` a multiple of 8 halfs (16 bytes).
inline void q4_decode_tile_200_to_tg(
    uint u,
    uint prev_lane,
    uint local_r,
    uint local_c0,
    const threadgroup half* tg_lut,
    threadgroup half* w_tile_base,
    uint w_stride)
{
    uint up = metal::simd_shuffle(u, ushort(prev_lane));
    uint w26 = ((up & 0x3FFu) << 16) | u;
    threadgroup half* wp = w_tile_base + local_r * w_stride + local_c0;
    *reinterpret_cast<threadgroup half4*>(wp) = half4(
        tg_lut[(w26 >> 14) & 0xFFFu],
        tg_lut[(w26 >> 12) & 0xFFFu],
        tg_lut[(w26 >> 10) & 0xFFFu],
        tg_lut[(w26 >>  8) & 0xFFFu]);
    *reinterpret_cast<threadgroup half4*>(wp + 4u) = half4(
        tg_lut[(w26 >>  6) & 0xFFFu],
        tg_lut[(w26 >>  4) & 0xFFFu],
        tg_lut[(w26 >>  2) & 0xFFFu],
        tg_lut[ w26        & 0xFFFu]);
}

// Decode one 16x16 3.00 bpw Coastline tile (32 lanes x 8 weights/lane) into TG half staging.
// Caller guarantees upper 8 bits of `u` are zero (24-bit payload).
inline void q4_decode_tile_300_to_tg(
    uint u,
    uint prev_lane,
    uint local_r,
    uint local_c0,
    const threadgroup half* tg_lut,
    threadgroup half* w_tile_base,
    uint w_stride)
{
    uint up = metal::simd_shuffle(u, ushort(prev_lane));
    threadgroup half* wp = w_tile_base + local_r * w_stride + local_c0;
    *reinterpret_cast<threadgroup half4*>(wp) = half4(
        tg_lut[((up & 0x1FFu) << 3) | (u >> 21)],
        tg_lut[((up & 0x3Fu) << 6) | ((u >> 18) & 0x3Fu)],
        tg_lut[((up & 0x7u) << 9) | ((u >> 15) & 0x1FFu)],
        tg_lut[(u >> 12) & 0xFFFu]);
    *reinterpret_cast<threadgroup half4*>(wp + 4u) = half4(
        tg_lut[(u >>  9) & 0xFFFu],
        tg_lut[(u >>  6) & 0xFFFu],
        tg_lut[(u >>  3) & 0xFFFu],
        tg_lut[ u        & 0xFFFu]);
}

inline void q4_zero_tile_to_tg(
    uint local_r,
    uint local_c0,
    threadgroup half* w_tile_base,
    uint w_stride)
{
    threadgroup half* wp = w_tile_base + local_r * w_stride + local_c0;
    *reinterpret_cast<threadgroup half4*>(wp) = half4(half(0.0f));
    *reinterpret_cast<threadgroup half4*>(wp + 4u) = half4(half(0.0f));
}
"""


def _soa_tile_u_exprs(bpw_int: int) -> Tuple[str, ...]:
    """Return the 16 compile-time MSL expressions extracting each K-tile word from `c0, c1 (, c2)`."""
    if bpw_int == 200:
        return (
            "c0.x >> 16",
            "c0.x & 0xFFFFu",
            "c0.y >> 16",
            "c0.y & 0xFFFFu",
            "c0.z >> 16",
            "c0.z & 0xFFFFu",
            "c0.w >> 16",
            "c0.w & 0xFFFFu",
            "c1.x >> 16",
            "c1.x & 0xFFFFu",
            "c1.y >> 16",
            "c1.y & 0xFFFFu",
            "c1.z >> 16",
            "c1.z & 0xFFFFu",
            "c1.w >> 16",
            "c1.w & 0xFFFFu",
        )
    if bpw_int == 300:
        return (
            "c0.x >> 8",
            "((c0.x & 0xFFu) << 16) | (c0.y >> 16)",
            "((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)",
            "c0.z & 0xFFFFFFu",
            "c0.w >> 8",
            "((c0.w & 0xFFu) << 16) | (c1.x >> 16)",
            "((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)",
            "c1.y & 0xFFFFFFu",
            "c1.z >> 8",
            "((c1.z & 0xFFu) << 16) | (c1.w >> 16)",
            "((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)",
            "c2.x & 0xFFFFFFu",
            "c2.y >> 8",
            "((c2.y & 0xFFu) << 16) | (c2.z >> 16)",
            "((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)",
            "c2.w & 0xFFFFFFu",
        )
    raise ValueError(f"Unsupported bpw_int={bpw_int}; expected 200 or 300")


# ==============================================================================
# 1. Dense Fused Dequant-in-Register Prefill MMA Kernels (64x64x16 & 32x32x32)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_dense_prefill_mma_64x64_kernel(bpw_int: int, band: int = 1):
    """Fused 2/3-bit SoA dequant -> `simdgroup_matrix<half>` GEMM (`BM=64, BN=64, BK=16`, 14 KB TG SRAM).

    - 4 simdgroups (128 threads), arranged as a 2x2 SG output grid (each SG owns 32x32 = 4x4 of 8x8).
    - Each SG decodes its own distinct `16`-row `m_tile` (0 redundant SoA loads across SGs).
    - TG memory: 8 KB `tg_u4` (LUT, reused for FP32 epilogue) + 3 KB `x_s` (64x24) + 3 KB `w_s` (64x24) = 14 KB.
    - Optional `band in (1, 2, 4)` grid swizzle walks `band` neighbouring weight blocks per `x` tile.
    """
    assert bpw_int in (200, 300)
    assert band in (1, 2, 4)
    u_exprs = _soa_tile_u_exprs(bpw_int)

    if bpw_int == 200:
        soa_load = """
            uint4 c0 = uint4(0u), c1 = uint4(0u);
            if (valid_mt) {
                ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 2ul) * 32ul + ulong(lane);
                c0 = p4[0];
                c1 = p4[32];
            }
        """
    else:
        soa_load = """
            uint4 c0 = uint4(0u), c1 = uint4(0u), c2 = uint4(0u);
            if (valid_mt) {
                ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
                c0 = p4[0];
                c1 = p4[32];
                c2 = p4[64];
            }
        """

    def _step(u_expr: str, k_off: int) -> str:
        return f"""{{
            uint k_base = kb * 256u + {k_off}u;
            if (valid_b) {{
                *reinterpret_cast<threadgroup uint4*>(x_s + xr * 24u + xc) =
                    *reinterpret_cast<const device uint4*>(x_row_ptr + ulong(k_base + xc));
            }} else {{
                *reinterpret_cast<threadgroup uint4*>(x_s + xr * 24u + xc) = uint4(0u);
            }}
            if (valid_mt) {{
                q4_decode_tile_{bpw_int}_to_tg({u_expr}, prev_lane, local_r, local_c0, tg_lut, w_sg_dst, 24u);
            }} else {{
                q4_zero_tile_to_tg(local_r, local_c0, w_sg_dst, 24u);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MLX_MTL_PRAGMA_UNROLL
            for (uint kk = 0u; kk < 16u; kk += 8u) {{
                metal::simdgroup_half8x8 xa0, xa1, xa2, xa3;
                metal::simdgroup_half8x8 wb0, wb1, wb2, wb3;
                metal::simdgroup_load(xa0, x_s + (sg_m * 32u +  0u) * 24u + kk, 24ul);
                metal::simdgroup_load(xa1, x_s + (sg_m * 32u +  8u) * 24u + kk, 24ul);
                metal::simdgroup_load(xa2, x_s + (sg_m * 32u + 16u) * 24u + kk, 24ul);
                metal::simdgroup_load(xa3, x_s + (sg_m * 32u + 24u) * 24u + kk, 24ul);
                metal::simdgroup_load(wb0, w_s + (sg_n * 32u +  0u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb1, w_s + (sg_n * 32u +  8u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb2, w_s + (sg_n * 32u + 16u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb3, w_s + (sg_n * 32u + 24u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc[0][0], xa0, wb0, acc[0][0]);
                metal::simdgroup_multiply_accumulate(acc[0][1], xa0, wb1, acc[0][1]);
                metal::simdgroup_multiply_accumulate(acc[0][2], xa0, wb2, acc[0][2]);
                metal::simdgroup_multiply_accumulate(acc[0][3], xa0, wb3, acc[0][3]);
                metal::simdgroup_multiply_accumulate(acc[1][0], xa1, wb0, acc[1][0]);
                metal::simdgroup_multiply_accumulate(acc[1][1], xa1, wb1, acc[1][1]);
                metal::simdgroup_multiply_accumulate(acc[1][2], xa1, wb2, acc[1][2]);
                metal::simdgroup_multiply_accumulate(acc[1][3], xa1, wb3, acc[1][3]);
                metal::simdgroup_multiply_accumulate(acc[2][0], xa2, wb0, acc[2][0]);
                metal::simdgroup_multiply_accumulate(acc[2][1], xa2, wb1, acc[2][1]);
                metal::simdgroup_multiply_accumulate(acc[2][2], xa2, wb2, acc[2][2]);
                metal::simdgroup_multiply_accumulate(acc[2][3], xa2, wb3, acc[2][3]);
                metal::simdgroup_multiply_accumulate(acc[3][0], xa3, wb0, acc[3][0]);
                metal::simdgroup_multiply_accumulate(acc[3][1], xa3, wb1, acc[3][1]);
                metal::simdgroup_multiply_accumulate(acc[3][2], xa3, wb2, acc[3][2]);
                metal::simdgroup_multiply_accumulate(acc[3][3], xa3, wb3, acc[3][3]);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}"""

    steps_src = "\n".join(_step(u_exprs[t], t * 16) for t in range(16))

    band_swizzle = (
        f"""
        uint gx_tg = threadgroups_per_grid.x;
        uint gy_tg = threadgroups_per_grid.y;
        uint lin_tg = n_blk * gx_tg + m_blk;
        uint first_n = (lin_tg / ({band}u * gx_tg)) * {band}u;
        uint width_n = min({band}u, gy_tg - first_n);
        uint rem_tg = lin_tg - first_n * gx_tg;
        n_blk = first_n + (rem_tg % width_n);
        m_blk = rem_tg / width_n;
        """
        if band > 1
        else ""
    )

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint sg_m = sg >> 1;
        uint sg_n = sg & 1u;
        uint m_blk = threadgroup_position_in_grid.x;
        uint n_blk = threadgroup_position_in_grid.y;
        {band_swizzle}
        uint b_base = m_blk * 64u;
        uint n_base = n_blk * 64u;

        uint batch_b = uint(x_shape[0]);
        uint mt_total = uint(soa_shape[0]);
        uint kb_total = uint(soa_shape[1]);
        uint m_rows = mt_total * 16u;
        uint n_cols = kb_total * 256u;

        threadgroup uint4 tg_u4[512];  // 8 KB LUT (reused as FP32 epilogue buffer)
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        threadgroup uint4 x_s_u4[192]; // 64 x 24 halfs = 3 KB
        threadgroup half* x_s = reinterpret_cast<threadgroup half*>(x_s_u4);
        threadgroup uint4 w_s_u4[192]; // 64 x 24 halfs = 3 KB
        threadgroup half* w_s = reinterpret_cast<threadgroup half*>(w_s_u4);

        const device uint4* lut4 = reinterpret_cast<const device uint4*>(lut);
        for (uint idx = tid; idx < 512u; idx += 128u) {{
            tg_u4[idx] = lut4[idx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        metal::simdgroup_float8x8 acc[4][4];
        MLX_MTL_PRAGMA_UNROLL
        for (uint mi = 0u; mi < 4u; ++mi) {{
            MLX_MTL_PRAGMA_UNROLL
            for (uint ni = 0u; ni < 4u; ++ni) {{
                acc[mi][ni] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }}
        }}

        uint xr = tid >> 1;
        uint xc = (tid & 1u) << 3;
        uint global_b = b_base + xr;
        bool valid_b = (global_b < batch_b);
        const device half* x_row_ptr = valid_b ? (x + ulong(global_b) * ulong(n_cols)) : x;

        uint m_tile = n_blk * 4u + sg;
        bool valid_mt = (m_tile < mt_total);
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        threadgroup half* w_sg_dst = w_s + (sg * 16u) * 24u;

        for (uint kb = 0u; kb < kb_total; ++kb) {{
            {soa_load}
            {steps_src}
        }}

        threadgroup float* c_sg = reinterpret_cast<threadgroup float*>(tg_u4) + sg * 256u;
        uint out_col = n_base + sg_n * 32u + lane;
        bool valid_col = (out_col < m_rows);
        float alpha = valid_col ? float(row_alpha[out_col]) : 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint mi = 0u; mi < 4u; ++mi) {{
            metal::simdgroup_store(acc[mi][0], c_sg +  0u, 32ul);
            metal::simdgroup_store(acc[mi][1], c_sg +  8u, 32ul);
            metal::simdgroup_store(acc[mi][2], c_sg + 16u, 32ul);
            metal::simdgroup_store(acc[mi][3], c_sg + 24u, 32ul);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (valid_col) {{
                uint br0 = b_base + sg_m * 32u + mi * 8u;
                MLX_MTL_PRAGMA_UNROLL
                for (uint r = 0u; r < 8u; ++r) {{
                    uint br = br0 + r;
                    if (br < batch_b) {{
                        out[ulong(br) * ulong(m_rows) + ulong(out_col)] = c_sg[r * 32u + lane] * alpha;
                    }}
                }}
            }}
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_prefill_mma_64x64_{bpw_int}" + (f"_b{band}" if band > 1 else ""),
        input_names=["x", "soa", "lut", "row_alpha"],
        output_names=["out"],
        source=source,
        header=_PREFILL_MMA_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_dense_prefill_mma_32x32_kernel(bpw_int: int, band: int = 1):
    """Fused 2/3-bit SoA dequant -> `simdgroup_matrix<half>` GEMM (`BM=32, BN=32, BK=32`, 13 KB TG SRAM).

    - 4 simdgroups (128 threads), 2x2 SG output grid (each SG owns 16x16 = 2x2 of 8x8).
    - All 4 SGs decode 2 `m_tile`s x 2 K-tiles (`BK=32`) in parallel per barrier (8 steps per `kb`).
    - TG memory: 8 KB `tg_u4` (LUT, reused for FP32 epilogue) + 2.5 KB `x_s` (32x40) + 2.5 KB `w_s` (32x40) = 13 KB.
    - Optional `band in (1, 2, 4)` grid swizzle walks `band` neighbouring weight blocks per `x` tile.
    """
    assert bpw_int in (200, 300)
    assert band in (1, 2, 4)
    u_exprs = _soa_tile_u_exprs(bpw_int)

    if bpw_int == 200:
        soa_load = """
            uint4 c0 = uint4(0u), c1 = uint4(0u);
            if (valid_mt) {
                ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 2ul) * 32ul + ulong(lane);
                c0 = p4[0];
                c1 = p4[32];
            }
        """
    else:
        soa_load = """
            uint4 c0 = uint4(0u), c1 = uint4(0u), c2 = uint4(0u);
            if (valid_mt) {
                ulong blk_idx = ulong(m_tile) * ulong(kb_total) + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (blk_idx * 3ul) * 32ul + ulong(lane);
                c0 = p4[0];
                c1 = p4[32];
                c2 = p4[64];
            }
        """

    def _step(u_even: str, u_odd: str, k_off: int) -> str:
        return f"""{{
            uint k_base = kb * 256u + {k_off}u;
            if (valid_b) {{
                *reinterpret_cast<threadgroup uint4*>(x_s + xr * 40u + xc) =
                    *reinterpret_cast<const device uint4*>(x_row_ptr + ulong(k_base + xc));
            }} else {{
                *reinterpret_cast<threadgroup uint4*>(x_s + xr * 40u + xc) = uint4(0u);
            }}
            if (valid_mt) {{
                uint _u = is_odd_k ? ({u_odd}) : ({u_even});
                q4_decode_tile_{bpw_int}_to_tg(_u, prev_lane, local_r, local_c0, tg_lut, w_sg_dst, 40u);
            }} else {{
                q4_zero_tile_to_tg(local_r, local_c0, w_sg_dst, 40u);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MLX_MTL_PRAGMA_UNROLL
            for (uint kk = 0u; kk < 32u; kk += 8u) {{
                metal::simdgroup_half8x8 xa0, xa1, wb0, wb1;
                metal::simdgroup_load(xa0, x_s + (sg_m * 16u + 0u) * 40u + kk, 40ul);
                metal::simdgroup_load(xa1, x_s + (sg_m * 16u + 8u) * 40u + kk, 40ul);
                metal::simdgroup_load(wb0, w_s + (sg_n * 16u + 0u) * 40u + kk, 40ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb1, w_s + (sg_n * 16u + 8u) * 40u + kk, 40ul, ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc[0][0], xa0, wb0, acc[0][0]);
                metal::simdgroup_multiply_accumulate(acc[0][1], xa0, wb1, acc[0][1]);
                metal::simdgroup_multiply_accumulate(acc[1][0], xa1, wb0, acc[1][0]);
                metal::simdgroup_multiply_accumulate(acc[1][1], xa1, wb1, acc[1][1]);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}"""

    steps_src = "\n".join(_step(u_exprs[2 * s], u_exprs[2 * s + 1], s * 32) for s in range(8))

    band_swizzle = (
        f"""
        uint gx_tg = threadgroups_per_grid.x;
        uint gy_tg = threadgroups_per_grid.y;
        uint lin_tg = n_blk * gx_tg + m_blk;
        uint first_n = (lin_tg / ({band}u * gx_tg)) * {band}u;
        uint width_n = min({band}u, gy_tg - first_n);
        uint rem_tg = lin_tg - first_n * gx_tg;
        n_blk = first_n + (rem_tg % width_n);
        m_blk = rem_tg / width_n;
        """
        if band > 1
        else ""
    )

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint sg_m = sg >> 1;
        uint sg_n = sg & 1u;
        uint m_blk = threadgroup_position_in_grid.x;
        uint n_blk = threadgroup_position_in_grid.y;
        {band_swizzle}
        uint b_base = m_blk * 32u;
        uint n_base = n_blk * 32u;

        uint batch_b = uint(x_shape[0]);
        uint mt_total = uint(soa_shape[0]);
        uint kb_total = uint(soa_shape[1]);
        uint m_rows = mt_total * 16u;
        uint n_cols = kb_total * 256u;

        threadgroup uint4 tg_u4[512];  // 8 KB LUT (reused as FP32 epilogue buffer)
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        threadgroup uint4 x_s_u4[160]; // 32 x 40 halfs = 2.5 KB
        threadgroup half* x_s = reinterpret_cast<threadgroup half*>(x_s_u4);
        threadgroup uint4 w_s_u4[160]; // 32 x 40 halfs = 2.5 KB
        threadgroup half* w_s = reinterpret_cast<threadgroup half*>(w_s_u4);

        const device uint4* lut4 = reinterpret_cast<const device uint4*>(lut);
        for (uint idx = tid; idx < 512u; idx += 128u) {{
            tg_u4[idx] = lut4[idx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        metal::simdgroup_float8x8 acc[2][2];
        acc[0][0] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[0][1] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[1][0] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[1][1] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint xr = tid >> 2;
        uint xc = (tid & 3u) << 3;
        uint global_b = b_base + xr;
        bool valid_b = (global_b < batch_b);
        const device half* x_row_ptr = valid_b ? (x + ulong(global_b) * ulong(n_cols)) : x;

        uint m_tile = n_blk * 2u + (sg >> 1);
        bool is_odd_k = ((sg & 1u) != 0u);
        bool valid_mt = (m_tile < mt_total);
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        threadgroup half* w_sg_dst = w_s + ((sg >> 1) * 16u) * 40u + ((sg & 1u) * 16u);

        for (uint kb = 0u; kb < kb_total; ++kb) {{
            {soa_load}
            {steps_src}
        }}

        threadgroup float* c_sg = reinterpret_cast<threadgroup float*>(tg_u4) + sg * 256u;
        metal::simdgroup_store(acc[0][0], c_sg +   0u, 16ul);
        metal::simdgroup_store(acc[0][1], c_sg +   8u, 16ul);
        metal::simdgroup_store(acc[1][0], c_sg + 128u, 16ul);
        metal::simdgroup_store(acc[1][1], c_sg + 136u, 16ul);
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint lc = lane & 15u;
        uint lr0 = lane >> 4;
        uint out_col = n_base + sg_n * 16u + lc;
        if (out_col < m_rows) {{
            float alpha = float(row_alpha[out_col]);
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = lr0; r < 16u; r += 2u) {{
                uint br = b_base + sg_m * 16u + r;
                if (br < batch_b) {{
                    out[ulong(br) * ulong(m_rows) + ulong(out_col)] = c_sg[r * 16u + lc] * alpha;
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_prefill_mma_32x32_{bpw_int}" + (f"_b{band}" if band > 1 else ""),
        input_names=["x", "soa", "lut", "row_alpha"],
        output_names=["out"],
        source=source,
        header=_PREFILL_MMA_HEADER,
        ensure_row_contiguous=True,
    )


def cquant_prefill_mma_soa(
    x_rot: mx.array,
    soa: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    bpw: float,
    *,
    tile_mode: str = "auto",
    band: Optional[int] = None,
) -> mx.array:
    """Fused dequant-in-register `simdgroup_matrix<half>` prefill GEMM returning FP32 `(*batch, m)`.

    Computes `(x_rot @ Q^T) * row_alpha` directly from zero-bloat lane-disjoint SoA weights
    without materializing a dense `[m, n]` FP16/BF16 weight tensor in unified memory.
    """
    assert m % 16 == 0 and n % 256 == 0, f"Expected m%16==0 and n%256==0, got ({m}, {n})"
    orig_shape = x_rot.shape
    b = x_rot.size // n
    assert b >= 1
    x_h = _safe_fp16(x_rot.reshape(b, n))
    lut_h = lut if lut.dtype == mx.float16 else lut.astype(mx.float16)
    ra_h = row_alpha if row_alpha.dtype == mx.float16 else row_alpha.astype(mx.float16)
    bpw_int = int(round(float(bpw) * 100))
    eff_band = resolve_qwen4_dense_mma_band() if band is None else int(band)
    assert eff_band in (1, 2, 4), f"Unsupported band={eff_band}; expected 1, 2, or 4"

    if tile_mode == "auto":
        n_tg_m_64 = (b + 63) // 64
        n_tg_n_64 = (m + 63) // 64
        use_64 = (b >= 64) and (n_tg_m_64 * n_tg_n_64 >= 28)
    elif tile_mode == "64x64":
        use_64 = True
    elif tile_mode == "32x32":
        use_64 = False
    else:
        raise ValueError(f"Unsupported tile_mode={tile_mode!r}; expected 'auto', '64x64', or '32x32'")

    if use_64:
        n_tg_m = (b + 63) // 64
        n_tg_n = (m + 63) // 64
        k = _get_dense_prefill_mma_64x64_kernel(bpw_int, eff_band)
    else:
        n_tg_m = (b + 31) // 32
        n_tg_n = (m + 31) // 32
        k = _get_dense_prefill_mma_32x32_kernel(bpw_int, eff_band)

    out = k(
        inputs=[x_h, soa, lut_h, ra_h],
        grid=(n_tg_m * 128, n_tg_n, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, m)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(*orig_shape[:-1], m)


# ==============================================================================
# 2. Zero-Sync Pure-GPU Grouped MoE Prefill MMA (Tile Scheduler + Gate/Up + Down)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_moe_prefill_build_tiles_kernel():
    """1-TG (256-thread) zero-sync GPU binary-search tile scheduler (`BM=32`, up to 256 experts)."""
    source = r"""
        uint tid = thread_position_in_threadgroup.x; // 0..255
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint p_total = uint(sorted_e_shape[0]);
        uint n_experts = uint(N_EXPERTS);

        uint lo = 0u;
        uint hi = 0u;
        if (tid < n_experts) {
            uint l = 0u;
            uint r = p_total;
            while (l < r) {
                uint mid = (l + r) >> 1;
                if (uint(sorted_e[mid]) < tid) {
                    l = mid + 1u;
                } else {
                    r = mid;
                }
            }
            lo = l;
            l = lo;
            r = p_total;
            uint target = tid + 1u;
            while (l < r) {
                uint mid = (l + r) >> 1;
                if (uint(sorted_e[mid]) < target) {
                    l = mid + 1u;
                } else {
                    r = mid;
                }
            }
            hi = l;
        }
        uint cnt = hi - lo;
        uint n_t = (cnt + 31u) >> 5; // ceil(cnt / 32)

        uint t_excl = metal::simd_prefix_exclusive_sum(n_t);
        uint t_sg_tot = metal::simd_sum(n_t);
        threadgroup uint sg_sums[8];
        threadgroup uint sg_offs[8];
        if (lane == 0u) sg_sums[sg] = t_sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            uint v = (lane < 8u) ? sg_sums[lane] : 0u;
            uint o = metal::simd_prefix_exclusive_sum(v);
            if (lane < 8u) sg_offs[lane] = o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tile_base = sg_offs[sg] + t_excl;
        if (tid == 0u) {
            n_tiles_out[0] = sg_offs[7] + sg_sums[7];
        }
        for (uint j = 0u; j < n_t; ++j) {
            uint off = lo + (j << 5);
            uint rem = cnt - (j << 5);
            tile_e[tile_base + j] = uint16_t(tid);
            tile_off[tile_base + j] = off;
            tile_len[tile_base + j] = uint16_t((rem < 32u) ? rem : 32u);
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_moe_prefill_build_tiles_bm32",
        input_names=["sorted_e"],
        output_names=["n_tiles_out", "tile_e", "tile_off", "tile_len"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_moe_prefill_build_tiles(
    sorted_e: mx.array,
    num_experts: int,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, int]:
    """Build `BM=32` expert tiles on GPU from ascending `sorted_e` (`uint16`) with zero CPU sync."""
    assert 1 <= num_experts <= 256, f"Expected 1 <= num_experts <= 256, got {num_experts}"
    p_total = int(sorted_e.shape[0])
    # Tight proven upper bound: sum_e ceil(cnt_e / 32) <= min(P, min(E, P) + P // 32)
    max_tiles = max(1, min(p_total, min(num_experts, p_total) + (p_total // 32)))
    k = _get_moe_prefill_build_tiles_kernel()
    n_tiles_buf, tile_e, tile_off, tile_len = k(
        inputs=[sorted_e.astype(mx.uint16)],
        template=[("N_EXPERTS", int(num_experts))],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1,), (max_tiles,), (max_tiles,), (max_tiles,)],
        output_dtypes=[mx.uint32, mx.uint16, mx.uint32, mx.uint16],
    )
    return n_tiles_buf, tile_e, tile_off, tile_len, max_tiles


@functools.lru_cache(maxsize=None)
def _get_moe_prefill_mma_gu_kernel():
    """Single-launch fused 2.00 bpw MoE Gate+Up `32x64x16` `simdgroup_matrix<half>` GEMM (12.6 KB TG SRAM).

    Reads `x_rot` directly via `tg_tok[32]` (`sorted_tok`), eliminating both the `[P, H]`
    gathered activation buffer and the `[256, 512, 2048]` dense unpacked weight buffers.
    """
    u_exprs = _soa_tile_u_exprs(200)

    def _step(u_expr: str, k_off: int) -> str:
        return f"""{{
            uint k_base = kb * 256u + {k_off}u;
            if (tid < 64u) {{
                uint xr = tid >> 1;
                uint xc = (tid & 1u) << 3;
                if (xr < t_len) {{
                    uint tok = tg_tok[xr];
                    *reinterpret_cast<threadgroup uint4*>(x_s + xr * 24u + xc) =
                        *reinterpret_cast<const device uint4*>(x_rot + ulong(tok) * ulong(n_cols) + ulong(k_base + xc));
                }} else {{
                    *reinterpret_cast<threadgroup uint4*>(x_s + xr * 24u + xc) = uint4(0u);
                }}
            }}
            if (valid_mt) {{
                q4_decode_tile_200_to_tg({u_expr}, prev_lane, local_r, local_c0, tg_lut, w_sg_dst, 24u);
            }} else {{
                q4_zero_tile_to_tg(local_r, local_c0, w_sg_dst, 24u);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MLX_MTL_PRAGMA_UNROLL
            for (uint kk = 0u; kk < 16u; kk += 8u) {{
                metal::simdgroup_half8x8 xa0, xa1;
                metal::simdgroup_half8x8 wb0, wb1, wb2, wb3;
                metal::simdgroup_load(xa0, x_s + (sg_m * 16u + 0u) * 24u + kk, 24ul);
                metal::simdgroup_load(xa1, x_s + (sg_m * 16u + 8u) * 24u + kk, 24ul);
                metal::simdgroup_load(wb0, w_s + (sg_n * 32u +  0u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb1, w_s + (sg_n * 32u +  8u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb2, w_s + (sg_n * 32u + 16u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb3, w_s + (sg_n * 32u + 24u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc[0][0], xa0, wb0, acc[0][0]);
                metal::simdgroup_multiply_accumulate(acc[0][1], xa0, wb1, acc[0][1]);
                metal::simdgroup_multiply_accumulate(acc[0][2], xa0, wb2, acc[0][2]);
                metal::simdgroup_multiply_accumulate(acc[0][3], xa0, wb3, acc[0][3]);
                metal::simdgroup_multiply_accumulate(acc[1][0], xa1, wb0, acc[1][0]);
                metal::simdgroup_multiply_accumulate(acc[1][1], xa1, wb1, acc[1][1]);
                metal::simdgroup_multiply_accumulate(acc[1][2], xa1, wb2, acc[1][2]);
                metal::simdgroup_multiply_accumulate(acc[1][3], xa1, wb3, acc[1][3]);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}"""

    steps_src = "\n".join(_step(u_exprs[t], t * 16) for t in range(16))

    source = f"""
        uint g_gu = threadgroup_position_in_grid.y;
        uint g = g_gu >> 1;
        bool is_up = (g_gu & 1u) != 0u;
        if (g >= n_tiles_buf[0]) return;

        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint sg_m = sg >> 1;
        uint sg_n = sg & 1u;
        uint n_blk = threadgroup_position_in_grid.x;
        uint n_base = n_blk * 64u;

        uint e_idx = uint(tile_e[g]);
        uint t_off = tile_off[g];
        uint t_len = uint(tile_len[g]);
        uint mt_total = uint(gate_soa_shape[1]);
        uint kb_total = uint(gate_soa_shape[2]);
        uint m_rows = mt_total * 16u;
        uint n_cols = kb_total * 256u;

        threadgroup uint4 tg_u4[512];  // 8 KB LUT (reused for FP32 epilogue)
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        threadgroup uint tg_tok[32];   // 128 B tile token IDs
        threadgroup uint4 x_s_u4[96];  // 32 x 24 halfs = 1.5 KB
        threadgroup half* x_s = reinterpret_cast<threadgroup half*>(x_s_u4);
        threadgroup uint4 w_s_u4[192]; // 64 x 24 halfs = 3.0 KB
        threadgroup half* w_s = reinterpret_cast<threadgroup half*>(w_s_u4);

        uint cid = uint(is_up ? up_cid[e_idx] : gate_cid[e_idx]);
        const device uint4* s4 = reinterpret_cast<const device uint4*>(
            (is_up ? up_luts : gate_luts) + ulong(cid) * 4096ul
        );
        for (uint idx = tid; idx < 512u; idx += 128u) {{
            tg_u4[idx] = s4[idx];
        }}
        if (tid < t_len) {{
            tg_tok[tid] = sorted_tok[t_off + tid];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        metal::simdgroup_float8x8 acc[2][4];
        MLX_MTL_PRAGMA_UNROLL
        for (uint mi = 0u; mi < 2u; ++mi) {{
            MLX_MTL_PRAGMA_UNROLL
            for (uint ni = 0u; ni < 4u; ++ni) {{
                acc[mi][ni] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }}
        }}

        const device uint32_t* src_soa = is_up ? up_soa : gate_soa;
        const device half* src_alpha = (is_up ? up_alpha : gate_alpha) + ulong(e_idx) * ulong(m_rows);
        device float* dst = is_up ? u_out : g_out;

        uint m_tile = n_blk * 4u + sg;
        bool valid_mt = (m_tile < mt_total);
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        threadgroup half* w_sg_dst = w_s + (sg * 16u) * 24u;
        ulong exp_mt_base = (ulong(e_idx) * ulong(mt_total) + ulong(m_tile)) * ulong(kb_total);

        for (uint kb = 0u; kb < kb_total; ++kb) {{
            uint4 c0 = uint4(0u), c1 = uint4(0u);
            if (valid_mt) {{
                ulong blk = exp_mt_base + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(src_soa) + (blk * 2ul) * 32ul + ulong(lane);
                c0 = p4[0];
                c1 = p4[32];
            }}
            {steps_src}
        }}

        threadgroup float* c_sg = reinterpret_cast<threadgroup float*>(tg_u4) + sg * 256u;
        uint out_col = n_base + sg_n * 32u + lane;
        bool valid_col = (out_col < m_rows);
        float alpha = valid_col ? float(src_alpha[out_col]) : 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint mi = 0u; mi < 2u; ++mi) {{
            metal::simdgroup_store(acc[mi][0], c_sg +  0u, 32ul);
            metal::simdgroup_store(acc[mi][1], c_sg +  8u, 32ul);
            metal::simdgroup_store(acc[mi][2], c_sg + 16u, 32ul);
            metal::simdgroup_store(acc[mi][3], c_sg + 24u, 32ul);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (valid_col) {{
                uint lr0 = sg_m * 16u + mi * 8u;
                MLX_MTL_PRAGMA_UNROLL
                for (uint r = 0u; r < 8u; ++r) {{
                    uint lr = lr0 + r;
                    if (lr < t_len) {{
                        dst[ulong(t_off + lr) * ulong(m_rows) + ulong(out_col)] = c_sg[r * 32u + lane] * alpha;
                    }}
                }}
            }}
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_moe_prefill_mma_gu_32x64_200",
        input_names=[
            "x_rot", "n_tiles_buf", "tile_e", "tile_off", "tile_len", "sorted_tok",
            "gate_soa", "gate_luts", "gate_alpha", "gate_cid",
            "up_soa", "up_luts", "up_alpha", "up_cid",
        ],
        output_names=["g_out", "u_out"],
        source=source,
        header=_PREFILL_MMA_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_moe_prefill_mma_dn_kernel():
    """Single-launch fused 3.00 bpw MoE Down `32x64x16` `simdgroup_matrix<half>` GEMM (12.5 KB TG SRAM)."""
    u_exprs = _soa_tile_u_exprs(300)

    def _step(u_expr: str, k_off: int) -> str:
        return f"""{{
            uint k_base = kb * 256u + {k_off}u;
            if (tid < 64u) {{
                uint xr = tid >> 1;
                uint xc = (tid & 1u) << 3;
                if (xr < t_len) {{
                    *reinterpret_cast<threadgroup uint4*>(x_s + xr * 24u + xc) =
                        *reinterpret_cast<const device uint4*>(mid_rot + ulong(t_off + xr) * ulong(n_cols) + ulong(k_base + xc));
                }} else {{
                    *reinterpret_cast<threadgroup uint4*>(x_s + xr * 24u + xc) = uint4(0u);
                }}
            }}
            if (valid_mt) {{
                q4_decode_tile_300_to_tg({u_expr}, prev_lane, local_r, local_c0, tg_lut, w_sg_dst, 24u);
            }} else {{
                q4_zero_tile_to_tg(local_r, local_c0, w_sg_dst, 24u);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MLX_MTL_PRAGMA_UNROLL
            for (uint kk = 0u; kk < 16u; kk += 8u) {{
                metal::simdgroup_half8x8 xa0, xa1;
                metal::simdgroup_half8x8 wb0, wb1, wb2, wb3;
                metal::simdgroup_load(xa0, x_s + (sg_m * 16u + 0u) * 24u + kk, 24ul);
                metal::simdgroup_load(xa1, x_s + (sg_m * 16u + 8u) * 24u + kk, 24ul);
                metal::simdgroup_load(wb0, w_s + (sg_n * 32u +  0u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb1, w_s + (sg_n * 32u +  8u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb2, w_s + (sg_n * 32u + 16u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb3, w_s + (sg_n * 32u + 24u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc[0][0], xa0, wb0, acc[0][0]);
                metal::simdgroup_multiply_accumulate(acc[0][1], xa0, wb1, acc[0][1]);
                metal::simdgroup_multiply_accumulate(acc[0][2], xa0, wb2, acc[0][2]);
                metal::simdgroup_multiply_accumulate(acc[0][3], xa0, wb3, acc[0][3]);
                metal::simdgroup_multiply_accumulate(acc[1][0], xa1, wb0, acc[1][0]);
                metal::simdgroup_multiply_accumulate(acc[1][1], xa1, wb1, acc[1][1]);
                metal::simdgroup_multiply_accumulate(acc[1][2], xa1, wb2, acc[1][2]);
                metal::simdgroup_multiply_accumulate(acc[1][3], xa1, wb3, acc[1][3]);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}"""

    steps_src = "\n".join(_step(u_exprs[t], t * 16) for t in range(16))

    source = f"""
        uint g = threadgroup_position_in_grid.y;
        if (g >= n_tiles_buf[0]) return;

        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint sg_m = sg >> 1;
        uint sg_n = sg & 1u;
        uint n_blk = threadgroup_position_in_grid.x;
        uint n_base = n_blk * 64u;

        uint e_idx = uint(tile_e[g]);
        uint t_off = tile_off[g];
        uint t_len = uint(tile_len[g]);
        uint mt_total = uint(down_soa_shape[1]);
        uint kb_total = uint(down_soa_shape[2]);
        uint m_rows = mt_total * 16u;
        uint n_cols = kb_total * 256u;

        threadgroup uint4 tg_u4[512];  // 8 KB LUT (reused for FP32 epilogue)
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        threadgroup uint4 x_s_u4[96];  // 32 x 24 halfs = 1.5 KB
        threadgroup half* x_s = reinterpret_cast<threadgroup half*>(x_s_u4);
        threadgroup uint4 w_s_u4[192]; // 64 x 24 halfs = 3.0 KB
        threadgroup half* w_s = reinterpret_cast<threadgroup half*>(w_s_u4);

        uint cid = uint(down_cid[e_idx]);
        const device uint4* s4 = reinterpret_cast<const device uint4*>(down_luts + ulong(cid) * 4096ul);
        for (uint idx = tid; idx < 512u; idx += 128u) {{
            tg_u4[idx] = s4[idx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        metal::simdgroup_float8x8 acc[2][4];
        MLX_MTL_PRAGMA_UNROLL
        for (uint mi = 0u; mi < 2u; ++mi) {{
            MLX_MTL_PRAGMA_UNROLL
            for (uint ni = 0u; ni < 4u; ++ni) {{
                acc[mi][ni] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }}
        }}

        const device half* src_alpha = down_alpha + ulong(e_idx) * ulong(m_rows);

        uint m_tile = n_blk * 4u + sg;
        bool valid_mt = (m_tile < mt_total);
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        threadgroup half* w_sg_dst = w_s + (sg * 16u) * 24u;
        ulong exp_mt_base = (ulong(e_idx) * ulong(mt_total) + ulong(m_tile)) * ulong(kb_total);

        for (uint kb = 0u; kb < kb_total; ++kb) {{
            uint4 c0 = uint4(0u), c1 = uint4(0u), c2 = uint4(0u);
            if (valid_mt) {{
                ulong blk = exp_mt_base + ulong(kb);
                const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk * 3ul) * 32ul + ulong(lane);
                c0 = p4[0];
                c1 = p4[32];
                c2 = p4[64];
            }}
            {steps_src}
        }}

        threadgroup float* c_sg = reinterpret_cast<threadgroup float*>(tg_u4) + sg * 256u;
        uint out_col = n_base + sg_n * 32u + lane;
        bool valid_col = (out_col < m_rows);
        float alpha = valid_col ? float(src_alpha[out_col]) : 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint mi = 0u; mi < 2u; ++mi) {{
            metal::simdgroup_store(acc[mi][0], c_sg +  0u, 32ul);
            metal::simdgroup_store(acc[mi][1], c_sg +  8u, 32ul);
            metal::simdgroup_store(acc[mi][2], c_sg + 16u, 32ul);
            metal::simdgroup_store(acc[mi][3], c_sg + 24u, 32ul);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (valid_col) {{
                uint lr0 = sg_m * 16u + mi * 8u;
                MLX_MTL_PRAGMA_UNROLL
                for (uint r = 0u; r < 8u; ++r) {{
                    uint lr = lr0 + r;
                    if (lr < t_len) {{
                        d_out[ulong(t_off + lr) * ulong(m_rows) + ulong(out_col)] = c_sg[r * 32u + lane] * alpha;
                    }}
                }}
            }}
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_moe_prefill_mma_dn_32x64_300",
        input_names=[
            "mid_rot", "n_tiles_buf", "tile_e", "tile_off", "tile_len",
            "down_soa", "down_luts", "down_alpha", "down_cid",
        ],
        output_names=["d_out"],
        source=source,
        header=_PREFILL_MMA_HEADER,
        ensure_row_contiguous=True,
    )


def cquant_moe_prefill_mma_gate_up_soa(
    x_rot_h: mx.array,
    n_tiles_buf: mx.array,
    tile_e: mx.array,
    tile_off: mx.array,
    tile_len: mx.array,
    sorted_tok: mx.array,
    gate_soa: mx.array,
    gate_luts: mx.array,
    gate_alpha: mx.array,
    gate_cid: mx.array,
    up_soa: mx.array,
    up_luts: mx.array,
    up_alpha: mx.array,
    up_cid: mx.array,
    p_rows: int,
    max_tiles: int,
) -> Tuple[mx.array, mx.array]:
    """Single-launch fused 2.00 bpw MoE Gate+Up MMA returning `(g_rot[p_rows, m], u_rot[p_rows, m])` FP32."""
    m_rows = int(gate_soa.shape[1]) * 16
    n_cols = int(gate_soa.shape[2]) * 256
    assert int(x_rot_h.shape[-1]) == n_cols, f"Expected x_rot last dim {n_cols}, got {x_rot_h.shape}"
    n_tg_n = (m_rows + 63) // 64
    gl = gate_luts if gate_luts.dtype == mx.float16 else gate_luts.astype(mx.float16)
    ga = gate_alpha if gate_alpha.dtype == mx.float16 else gate_alpha.astype(mx.float16)
    gc = gate_cid if gate_cid.dtype == mx.uint8 else gate_cid.astype(mx.uint8)
    ul = up_luts if up_luts.dtype == mx.float16 else up_luts.astype(mx.float16)
    ua = up_alpha if up_alpha.dtype == mx.float16 else up_alpha.astype(mx.float16)
    uc = up_cid if up_cid.dtype == mx.uint8 else up_cid.astype(mx.uint8)
    k = _get_moe_prefill_mma_gu_kernel()
    return k(
        inputs=[
            _safe_fp16(x_rot_h), n_tiles_buf, tile_e, tile_off, tile_len, sorted_tok.astype(mx.uint32),
            gate_soa, gl, ga, gc,
            up_soa, ul, ua, uc,
        ],
        grid=(n_tg_n * 128, 2 * max_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(p_rows, m_rows), (p_rows, m_rows)],
        output_dtypes=[mx.float32, mx.float32],
    )


def cquant_moe_prefill_mma_down_soa(
    mid_rot_h: mx.array,
    n_tiles_buf: mx.array,
    tile_e: mx.array,
    tile_off: mx.array,
    tile_len: mx.array,
    down_soa: mx.array,
    down_luts: mx.array,
    down_alpha: mx.array,
    down_cid: mx.array,
    p_rows: int,
    max_tiles: int,
) -> mx.array:
    """Single-launch fused 3.00 bpw MoE Down MMA returning `d_rot[p_rows, m]` FP32."""
    m_rows = int(down_soa.shape[1]) * 16
    n_cols = int(down_soa.shape[2]) * 256
    assert int(mid_rot_h.shape[-1]) == n_cols, f"Expected mid_rot last dim {n_cols}, got {mid_rot_h.shape}"
    n_tg_n = (m_rows + 63) // 64
    dl = down_luts if down_luts.dtype == mx.float16 else down_luts.astype(mx.float16)
    da = down_alpha if down_alpha.dtype == mx.float16 else down_alpha.astype(mx.float16)
    dc = down_cid if down_cid.dtype == mx.uint8 else down_cid.astype(mx.uint8)
    k = _get_moe_prefill_mma_dn_kernel()
    return k(
        inputs=[
            _safe_fp16(mid_rot_h), n_tiles_buf, tile_e, tile_off, tile_len,
            down_soa, dl, da, dc,
        ],
        grid=(n_tg_n * 128, max_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(p_rows, m_rows)],
        output_dtypes=[mx.float32],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_moe_prefill_prepare_perm_kernel():
    """1-launch GPU permutation helper: builds `sorted_e`, `sorted_tok`, and `inv_order` without a 2nd `argsort()`."""
    source = r"""
        uint i = thread_position_in_grid.x;
        uint p_total = uint(order_shape[0]);
        if (i < p_total) {
            uint orig = order[i];
            sorted_e[i] = uint16_t(flat_e[orig]);
            sorted_tok[i] = orig / uint(EFF_TOP_K);
            inv_order[orig] = i;
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_moe_prefill_prepare_perm",
        input_names=["flat_e", "order"],
        output_names=["sorted_e", "sorted_tok", "inv_order"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_moe_prefill_prepare_perm(
    flat_e: mx.array,
    order: mx.array,
    eff_top_k: int,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Compute `(sorted_e[P] u16, sorted_tok[P] u32, inv_order[P] u32)` in 1 GPU launch (eliminates 2nd `argsort()`)."""
    p_rows = int(order.shape[0])
    assert p_rows > 0 and eff_top_k >= 1
    k = _get_moe_prefill_prepare_perm_kernel()
    order_u32 = order if order.dtype == mx.uint32 else order.astype(mx.uint32)
    grid_x = ((p_rows + 255) // 256) * 256
    sorted_e, sorted_tok, inv_order = k(
        inputs=[flat_e, order_u32],
        template=[("EFF_TOP_K", int(eff_top_k))],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(p_rows,), (p_rows,), (p_rows,)],
        output_dtypes=[mx.uint16, mx.uint32, mx.uint32],
    )
    return sorted_e, sorted_tok, inv_order


@functools.lru_cache(maxsize=None)
def _get_moe_prefill_weighted_reduce_kernel(with_shared: bool = False):
    """1-launch fused indirect weighted gather-reduce (+ optional `sh_down_rot * s_gate` combine)."""
    shared_op = (
        """
        const device float4* sh4 = reinterpret_cast<const device float4*>(sh_down_rot);
        float sg_w = float(s_gate[tok]);
        acc = metal::fma(sh4[ulong(tok) * ulong(h4) + ulong(c4)], float4(sg_w), acc);
        """
        if with_shared
        else ""
    )
    source = f"""
        uint c4 = thread_position_in_grid.x;
        uint tok = thread_position_in_grid.y;
        uint h4 = uint(d_rot_shape[1]) >> 2;
        if (c4 >= h4) return;
        uint base_p = tok * uint(EFF_TOP_K);
        const device float4* d4 = reinterpret_cast<const device float4*>(d_rot);
        device float4* o4 = reinterpret_cast<device float4*>(out);
        float4 acc = float4(0.0f);
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < uint(EFF_TOP_K); ++k) {{
            uint row = inv_order[base_p + k];
            float w = top_val[base_p + k];
            acc = metal::fma(d4[ulong(row) * ulong(h4) + ulong(c4)], float4(w), acc);
        }}
        {shared_op}
        o4[ulong(tok) * ulong(h4) + ulong(c4)] = acc;
    """
    inputs = ["d_rot", "inv_order", "top_val"]
    if with_shared:
        inputs.extend(["sh_down_rot", "s_gate"])
    return mx.fast.metal_kernel(
        name="qwen4_moe_prefill_weighted_reduce_f4_sh" if with_shared else "qwen4_moe_prefill_weighted_reduce_f4",
        input_names=inputs,
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_moe_prefill_weighted_reduce(
    d_rot: mx.array,
    inv_order: mx.array,
    top_val: mx.array,
    sh_down_rot: Optional[mx.array] = None,
    s_gate: Optional[mx.array] = None,
) -> mx.array:
    """Fused indirect gather + routing weight multiply + exact-order FP32 sum (+ optional shared combine) into `[N_tok, H]`."""
    assert (sh_down_rot is None) == (s_gate is None), (
        "sh_down_rot and s_gate must be provided together or both omitted"
    )
    n_tok = int(top_val.shape[0])
    eff_top_k = int(top_val.shape[1])
    h_dim = int(d_rot.shape[1])
    p_rows = n_tok * eff_top_k
    assert int(d_rot.shape[0]) == p_rows and int(inv_order.shape[0]) == p_rows
    if h_dim % 4 != 0 or n_tok > 65535:
        res = mx.sum(
            d_rot[inv_order].reshape(n_tok, eff_top_k, h_dim) * top_val.astype(mx.float32)[:, :, None],
            axis=1,
        )
        if sh_down_rot is not None and s_gate is not None:
            res = res + sh_down_rot.reshape(n_tok, h_dim).astype(mx.float32) * s_gate.reshape(n_tok, 1).astype(mx.float32)
        return res
    d_f32 = d_rot if d_rot.dtype == mx.float32 else d_rot.astype(mx.float32)
    inv_u32 = inv_order if inv_order.dtype == mx.uint32 else inv_order.astype(mx.uint32)
    val_f32 = top_val.reshape(p_rows).astype(mx.float32)
    h4 = h_dim // 4
    tg_x = 128 if h4 >= 128 else (64 if h4 >= 64 else 32)
    grid_x = ((h4 + tg_x - 1) // tg_x) * tg_x
    if sh_down_rot is not None and s_gate is not None:
        sh_f32 = sh_down_rot.reshape(n_tok, h_dim)
        if sh_f32.dtype != mx.float32:
            sh_f32 = sh_f32.astype(mx.float32)
        sg_f32 = s_gate.reshape(n_tok)
        if sg_f32.dtype != mx.float32:
            sg_f32 = sg_f32.astype(mx.float32)
        k = _get_moe_prefill_weighted_reduce_kernel(with_shared=True)
        return k(
            inputs=[d_f32, inv_u32, val_f32, sh_f32, sg_f32],
            template=[("EFF_TOP_K", int(eff_top_k))],
            grid=(grid_x, n_tok, 1),
            threadgroup=(tg_x, 1, 1),
            output_shapes=[(n_tok, h_dim)],
            output_dtypes=[mx.float32],
        )[0]
    k = _get_moe_prefill_weighted_reduce_kernel(with_shared=False)
    return k(
        inputs=[d_f32, inv_u32, val_f32],
        template=[("EFF_TOP_K", int(eff_top_k))],
        grid=(grid_x, n_tok, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(n_tok, h_dim)],
        output_dtypes=[mx.float32],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_moe_prefill_build_var_tiles_kernel():
    """1-TG (256-thread) zero-sync two-class GPU binary-search tile scheduler (`BM=32` full + `BM=16` residual tails).

    Packs all `BM=32` tiles (`len in 17..32`) into `[0 .. total_32)` and all `BM=16` residual tail
    tiles (`len in 1..16`) into `[total_32 .. total_32 + total_16)` so `n_tiles_out = [total_32, total_16]`
    preserves the exact tight upper bound `total_32 + total_16 == sum_e ceil(cnt_e / 32) <= max_tiles`.
    """
    source = r"""
        uint tid = thread_position_in_threadgroup.x; // 0..255
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint p_total = uint(sorted_e_shape[0]);
        uint n_experts = uint(N_EXPERTS);

        uint lo = 0u;
        uint hi = 0u;
        if (tid < n_experts) {
            uint l = 0u;
            uint r = p_total;
            while (l < r) {
                uint mid = (l + r) >> 1;
                if (uint(sorted_e[mid]) < tid) {
                    l = mid + 1u;
                } else {
                    r = mid;
                }
            }
            lo = l;
            l = lo;
            r = p_total;
            uint target = tid + 1u;
            while (l < r) {
                uint mid = (l + r) >> 1;
                if (uint(sorted_e[mid]) < target) {
                    l = mid + 1u;
                } else {
                    r = mid;
                }
            }
            hi = l;
        }
        uint cnt = hi - lo;
        uint full32 = cnt >> 5;
        uint rem = cnt & 31u;
        uint n32 = full32 + ((rem > 16u) ? 1u : 0u);
        uint n16 = ((rem > 0u) && (rem <= 16u)) ? 1u : 0u;

        uint e32 = metal::simd_prefix_exclusive_sum(n32);
        uint s32 = metal::simd_sum(n32);
        uint e16 = metal::simd_prefix_exclusive_sum(n16);
        uint s16 = metal::simd_sum(n16);

        threadgroup uint sg_s32[8];
        threadgroup uint sg_o32[8];
        threadgroup uint sg_s16[8];
        threadgroup uint sg_o16[8];
        if (lane == 0u) {
            sg_s32[sg] = s32;
            sg_s16[sg] = s16;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            uint v32 = (lane < 8u) ? sg_s32[lane] : 0u;
            uint o32 = metal::simd_prefix_exclusive_sum(v32);
            uint v16 = (lane < 8u) ? sg_s16[lane] : 0u;
            uint o16 = metal::simd_prefix_exclusive_sum(v16);
            if (lane < 8u) {
                sg_o32[lane] = o32;
                sg_o16[lane] = o16;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint total_32 = sg_o32[7] + sg_s32[7];
        uint total_16 = sg_o16[7] + sg_s16[7];
        if (tid == 0u) {
            n_tiles_out[0] = total_32;
            n_tiles_out[1] = total_16;
        }

        uint base32 = sg_o32[sg] + e32;
        for (uint j = 0u; j < n32; ++j) {
            uint off = lo + (j << 5);
            uint left = cnt - (j << 5);
            tile_e[base32 + j] = uint16_t(tid);
            tile_off[base32 + j] = off;
            tile_len[base32 + j] = uint16_t((left < 32u) ? left : 32u);
        }
        if (n16 != 0u) {
            uint idx16 = total_32 + sg_o16[sg] + e16;
            tile_e[idx16] = uint16_t(tid);
            tile_off[idx16] = lo + (full32 << 5);
            tile_len[idx16] = uint16_t(rem);
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_moe_prefill_build_tiles_var_bm32_16",
        input_names=["sorted_e"],
        output_names=["n_tiles_out", "tile_e", "tile_off", "tile_len"],
        source=source,
        ensure_row_contiguous=True,
    )


def cquant_moe_prefill_build_var_tiles(
    sorted_e: mx.array,
    num_experts: int,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, int]:
    """Build two-class (`BM=32` full + `BM=16` residual tail) tiles on GPU with zero CPU sync.

    Returns `(n_tiles_buf[2] = [n32, n16], tile_e, tile_off, tile_len, max_tiles)`.
    """
    assert 1 <= num_experts <= 256, f"Expected 1 <= num_experts <= 256, got {num_experts}"
    p_total = int(sorted_e.shape[0])
    max_tiles = max(1, min(p_total, min(num_experts, p_total) + (p_total // 32)))
    k = _get_moe_prefill_build_var_tiles_kernel()
    n_tiles_buf, tile_e, tile_off, tile_len = k(
        inputs=[sorted_e if sorted_e.dtype == mx.uint16 else sorted_e.astype(mx.uint16)],
        template=[("N_EXPERTS", int(num_experts))],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(2,), (max_tiles,), (max_tiles,), (max_tiles,)],
        output_dtypes=[mx.uint32, mx.uint16, mx.uint32, mx.uint16],
    )
    return n_tiles_buf, tile_e, tile_off, tile_len, max_tiles


@functools.lru_cache(maxsize=None)
def _get_moe_prefill_mma_gu_var_kernel(chain: int = 1, prefetch: bool = False):
    """Single-launch two-class fused 2.00 bpw MoE Gate+Up MMA (`32x64x16` full + `16x64x16` tail, 12.6 KB TG SRAM).

    - Interleaves Gate & Up in `grid.y` (`g = g_gu >> 1; is_up = (g_gu & 1u) != 0u`) for L1/L2 `x_rot` reuse.
    - Supports `chain in (1, 2, 4)` column-block chaining reusing the 8 KB `tg_u4` LUT (epilogue reuses `xw_u4`, 0 B extra TG SRAM!).
    - Optional `prefetch=True`: 1-step-ahead `kb+1` SoA word prefetch on the `BM=16` branch.
    """
    assert chain in (1, 2, 4)
    u_exprs = _soa_tile_u_exprs(200)

    def _step32(u_expr: str, k_off: int) -> str:
        return f"""{{
            uint k_base = kb * 256u + {k_off}u;
            if (tid < 64u) {{
                uint xr = tid >> 1;
                uint xc = (tid & 1u) << 3;
                if (xr < t_len) {{
                    uint tok = tg_tok[xr];
                    *reinterpret_cast<threadgroup uint4*>(x_s + xr * 24u + xc) =
                        *reinterpret_cast<const device uint4*>(x_rot + ulong(tok) * ulong(n_cols) + ulong(k_base + xc));
                }} else {{
                    *reinterpret_cast<threadgroup uint4*>(x_s + xr * 24u + xc) = uint4(0u);
                }}
            }}
            if (valid_mt) {{
                q4_decode_tile_200_to_tg({u_expr}, prev_lane, local_r, local_c0, tg_lut, w_sg_dst, 24u);
            }} else {{
                q4_zero_tile_to_tg(local_r, local_c0, w_sg_dst, 24u);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MLX_MTL_PRAGMA_UNROLL
            for (uint kk = 0u; kk < 16u; kk += 8u) {{
                metal::simdgroup_half8x8 xa0, xa1;
                metal::simdgroup_half8x8 wb0, wb1, wb2, wb3;
                metal::simdgroup_load(xa0, x_s + (sg_m * 16u + 0u) * 24u + kk, 24ul);
                metal::simdgroup_load(xa1, x_s + (sg_m * 16u + 8u) * 24u + kk, 24ul);
                metal::simdgroup_load(wb0, w_s + (sg_n * 32u +  0u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb1, w_s + (sg_n * 32u +  8u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb2, w_s + (sg_n * 32u + 16u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb3, w_s + (sg_n * 32u + 24u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc[0][0], xa0, wb0, acc[0][0]);
                metal::simdgroup_multiply_accumulate(acc[0][1], xa0, wb1, acc[0][1]);
                metal::simdgroup_multiply_accumulate(acc[0][2], xa0, wb2, acc[0][2]);
                metal::simdgroup_multiply_accumulate(acc[0][3], xa0, wb3, acc[0][3]);
                metal::simdgroup_multiply_accumulate(acc[1][0], xa1, wb0, acc[1][0]);
                metal::simdgroup_multiply_accumulate(acc[1][1], xa1, wb1, acc[1][1]);
                metal::simdgroup_multiply_accumulate(acc[1][2], xa1, wb2, acc[1][2]);
                metal::simdgroup_multiply_accumulate(acc[1][3], xa1, wb3, acc[1][3]);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}"""

    def _step16(u_expr: str, k_off: int) -> str:
        return f"""{{
            uint k_base = kb * 256u + {k_off}u;
            if (tid < 32u) {{
                uint xr = tid >> 1;
                uint xc = (tid & 1u) << 3;
                if (xr < t_len) {{
                    uint tok = tg_tok[xr];
                    *reinterpret_cast<threadgroup uint4*>(x_s + xr * 24u + xc) =
                        *reinterpret_cast<const device uint4*>(x_rot + ulong(tok) * ulong(n_cols) + ulong(k_base + xc));
                }} else {{
                    *reinterpret_cast<threadgroup uint4*>(x_s + xr * 24u + xc) = uint4(0u);
                }}
            }}
            if (valid_mt) {{
                q4_decode_tile_200_to_tg({u_expr}, prev_lane, local_r, local_c0, tg_lut, w_sg_dst, 24u);
            }} else {{
                q4_zero_tile_to_tg(local_r, local_c0, w_sg_dst, 24u);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MLX_MTL_PRAGMA_UNROLL
            for (uint kk = 0u; kk < 16u; kk += 8u) {{
                metal::simdgroup_half8x8 xa0, xa1;
                metal::simdgroup_half8x8 wb0, wb1;
                metal::simdgroup_load(xa0, x_s + 0u * 24u + kk, 24ul);
                metal::simdgroup_load(xa1, x_s + 8u * 24u + kk, 24ul);
                metal::simdgroup_load(wb0, w_s + (sg * 16u + 0u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb1, w_s + (sg * 16u + 8u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc16[0][0], xa0, wb0, acc16[0][0]);
                metal::simdgroup_multiply_accumulate(acc16[0][1], xa0, wb1, acc16[0][1]);
                metal::simdgroup_multiply_accumulate(acc16[1][0], xa1, wb0, acc16[1][0]);
                metal::simdgroup_multiply_accumulate(acc16[1][1], xa1, wb1, acc16[1][1]);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}"""

    steps32_src = "\n".join(_step32(u_exprs[t], t * 16) for t in range(16))
    steps16_src = "\n".join(_step16(u_exprs[t], t * 16) for t in range(16))

    if prefetch:
        bm16_kloop = f"""
                uint4 n0 = uint4(0u), n1 = uint4(0u);
                if (valid_mt && kb_total > 0u) {{
                    const device uint4* p4 = reinterpret_cast<const device uint4*>(src_soa) + (exp_mt_base * 2ul) * 32ul + ulong(lane);
                    n0 = p4[0];
                    n1 = p4[32];
                }}
                for (uint kb = 0u; kb < kb_total; ++kb) {{
                    uint4 c0 = n0, c1 = n1;
                    if (valid_mt && (kb + 1u < kb_total)) {{
                        ulong blk_next = exp_mt_base + ulong(kb + 1u);
                        const device uint4* p4 = reinterpret_cast<const device uint4*>(src_soa) + (blk_next * 2ul) * 32ul + ulong(lane);
                        n0 = p4[0];
                        n1 = p4[32];
                    }}
                    {steps16_src}
                }}
        """
    else:
        bm16_kloop = f"""
                for (uint kb = 0u; kb < kb_total; ++kb) {{
                    uint4 c0 = uint4(0u), c1 = uint4(0u);
                    if (valid_mt) {{
                        ulong blk = exp_mt_base + ulong(kb);
                        const device uint4* p4 = reinterpret_cast<const device uint4*>(src_soa) + (blk * 2ul) * 32ul + ulong(lane);
                        c0 = p4[0];
                        c1 = p4[32];
                    }}
                    {steps16_src}
                }}
        """

    chain_sync = "threadgroup_barrier(mem_flags::mem_threadgroup);" if chain > 1 else ""

    source = f"""
        uint g_gu = threadgroup_position_in_grid.y;
        uint g = g_gu >> 1;
        bool is_up = (g_gu & 1u) != 0u;
        uint n32 = n_tiles_buf[0];
        uint n_tot = n32 + n_tiles_buf[1];
        if (g >= n_tot) return;
        bool is_bm16 = (g >= n32);

        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint sg_m = sg >> 1;
        uint sg_n = sg & 1u;

        uint e_idx = uint(tile_e[g]);
        uint t_off = tile_off[g];
        uint t_len = uint(tile_len[g]);
        uint mt_total = uint(gate_soa_shape[1]);
        uint kb_total = uint(gate_soa_shape[2]);
        uint m_rows = mt_total * 16u;
        uint n_cols = kb_total * 256u;
        uint n_blocks_total = (mt_total + 3u) >> 2;
        uint n_blk_0 = threadgroup_position_in_grid.x * {chain}u;

        threadgroup uint4 tg_u4[512];  // 8.0 KB LUT (kept intact across CHAIN blocks!)
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        threadgroup uint tg_tok[32];   // 128 B tile token IDs
        threadgroup uint4 xw_u4[288];  // 4.5 KB: x_s[0..95] (1.5 KB) + w_s[96..287] (3.0 KB); reused as 4 KB FP32 epilogue!
        threadgroup half* x_s = reinterpret_cast<threadgroup half*>(xw_u4);
        threadgroup half* w_s = reinterpret_cast<threadgroup half*>(xw_u4 + 96);

        uint cid = uint(is_up ? up_cid[e_idx] : gate_cid[e_idx]);
        const device uint4* s4 = reinterpret_cast<const device uint4*>(
            (is_up ? up_luts : gate_luts) + ulong(cid) * 4096ul
        );
        for (uint idx = tid; idx < 512u; idx += 128u) {{
            tg_u4[idx] = s4[idx];
        }}
        if (tid < t_len) {{
            tg_tok[tid] = sorted_tok[t_off + tid];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device uint32_t* src_soa = is_up ? up_soa : gate_soa;
        const device half* src_alpha = (is_up ? up_alpha : gate_alpha) + ulong(e_idx) * ulong(m_rows);
        device float* dst = is_up ? u_out : g_out;

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        threadgroup half* w_sg_dst = w_s + (sg * 16u) * 24u;
        threadgroup float* c_sg = reinterpret_cast<threadgroup float*>(xw_u4) + sg * 256u;

        for (uint ch = 0u; ch < {chain}u; ++ch) {{
            uint n_blk = n_blk_0 + ch;
            if (n_blk >= n_blocks_total) break;
            uint n_base = n_blk * 64u;
            uint m_tile = n_blk * 4u + sg;
            bool valid_mt = (m_tile < mt_total);
            ulong exp_mt_base = (ulong(e_idx) * ulong(mt_total) + ulong(m_tile)) * ulong(kb_total);

            if (!is_bm16) {{
                metal::simdgroup_float8x8 acc[2][4];
                MLX_MTL_PRAGMA_UNROLL
                for (uint mi = 0u; mi < 2u; ++mi) {{
                    MLX_MTL_PRAGMA_UNROLL
                    for (uint ni = 0u; ni < 4u; ++ni) {{
                        acc[mi][ni] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    }}
                }}
                for (uint kb = 0u; kb < kb_total; ++kb) {{
                    uint4 c0 = uint4(0u), c1 = uint4(0u);
                    if (valid_mt) {{
                        ulong blk = exp_mt_base + ulong(kb);
                        const device uint4* p4 = reinterpret_cast<const device uint4*>(src_soa) + (blk * 2ul) * 32ul + ulong(lane);
                        c0 = p4[0];
                        c1 = p4[32];
                    }}
                    {steps32_src}
                }}

                uint out_col = n_base + sg_n * 32u + lane;
                bool valid_col = (out_col < m_rows);
                float alpha = valid_col ? float(src_alpha[out_col]) : 0.0f;
                MLX_MTL_PRAGMA_UNROLL
                for (uint mi = 0u; mi < 2u; ++mi) {{
                    metal::simdgroup_store(acc[mi][0], c_sg +  0u, 32ul);
                    metal::simdgroup_store(acc[mi][1], c_sg +  8u, 32ul);
                    metal::simdgroup_store(acc[mi][2], c_sg + 16u, 32ul);
                    metal::simdgroup_store(acc[mi][3], c_sg + 24u, 32ul);
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                    if (valid_col) {{
                        uint lr0 = sg_m * 16u + mi * 8u;
                        MLX_MTL_PRAGMA_UNROLL
                        for (uint r = 0u; r < 8u; ++r) {{
                            uint lr = lr0 + r;
                            if (lr < t_len) {{
                                dst[ulong(t_off + lr) * ulong(m_rows) + ulong(out_col)] = c_sg[r * 32u + lane] * alpha;
                            }}
                        }}
                    }}
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }}
            }} else {{
                metal::simdgroup_float8x8 acc16[2][2];
                acc16[0][0] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                acc16[0][1] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                acc16[1][0] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                acc16[1][1] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                {bm16_kloop}

                metal::simdgroup_store(acc16[0][0], c_sg +   0u, 16ul);
                metal::simdgroup_store(acc16[0][1], c_sg +   8u, 16ul);
                metal::simdgroup_store(acc16[1][0], c_sg + 128u, 16ul);
                metal::simdgroup_store(acc16[1][1], c_sg + 136u, 16ul);
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

                uint lc = lane & 15u;
                uint lr0 = lane >> 4;
                uint out_col = n_base + sg * 16u + lc;
                if (out_col < m_rows) {{
                    float alpha = float(src_alpha[out_col]);
                    MLX_MTL_PRAGMA_UNROLL
                    for (uint r = lr0; r < 16u; r += 2u) {{
                        if (r < t_len) {{
                            dst[ulong(t_off + r) * ulong(m_rows) + ulong(out_col)] = c_sg[r * 16u + lc] * alpha;
                        }}
                    }}
                }}
            }}
            {chain_sync}
        }}
    """
    pf_tag = "_pf" if prefetch else ""
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_prefill_mma_gu_var_32_16x64_200_c{chain}{pf_tag}",
        input_names=[
            "x_rot", "n_tiles_buf", "tile_e", "tile_off", "tile_len", "sorted_tok",
            "gate_soa", "gate_luts", "gate_alpha", "gate_cid",
            "up_soa", "up_luts", "up_alpha", "up_cid",
        ],
        output_names=["g_out", "u_out"],
        source=source,
        header=_PREFILL_MMA_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_moe_prefill_mma_dn_var_kernel(chain: int = 2, prefetch: bool = False):
    """Single-launch two-class fused 3.00 bpw MoE Down MMA (`32x64x16` full + `16x64x16` tail, 12.5 KB TG SRAM).

    - Supports `chain in (1, 2, 4)` column-block chaining reusing the 8 KB `tg_u4` LUT (epilogue reuses `xw_u4`, 0 B extra TG SRAM!).
    - Cuts `dn_var` 8 KB LUT reload overhead by 2x-4x across 32 output blocks!
    - Optional `prefetch=True`: 1-step-ahead `kb+1` SoA word prefetch on the `BM=16` branch.
    """
    assert chain in (1, 2, 4)
    u_exprs = _soa_tile_u_exprs(300)

    def _step32(u_expr: str, k_off: int) -> str:
        return f"""{{
            uint k_base = kb * 256u + {k_off}u;
            if (tid < 64u) {{
                uint xr = tid >> 1;
                uint xc = (tid & 1u) << 3;
                if (xr < t_len) {{
                    *reinterpret_cast<threadgroup uint4*>(x_s + xr * 24u + xc) =
                        *reinterpret_cast<const device uint4*>(mid_rot + ulong(t_off + xr) * ulong(n_cols) + ulong(k_base + xc));
                }} else {{
                    *reinterpret_cast<threadgroup uint4*>(x_s + xr * 24u + xc) = uint4(0u);
                }}
            }}
            if (valid_mt) {{
                q4_decode_tile_300_to_tg({u_expr}, prev_lane, local_r, local_c0, tg_lut, w_sg_dst, 24u);
            }} else {{
                q4_zero_tile_to_tg(local_r, local_c0, w_sg_dst, 24u);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MLX_MTL_PRAGMA_UNROLL
            for (uint kk = 0u; kk < 16u; kk += 8u) {{
                metal::simdgroup_half8x8 xa0, xa1;
                metal::simdgroup_half8x8 wb0, wb1, wb2, wb3;
                metal::simdgroup_load(xa0, x_s + (sg_m * 16u + 0u) * 24u + kk, 24ul);
                metal::simdgroup_load(xa1, x_s + (sg_m * 16u + 8u) * 24u + kk, 24ul);
                metal::simdgroup_load(wb0, w_s + (sg_n * 32u +  0u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb1, w_s + (sg_n * 32u +  8u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb2, w_s + (sg_n * 32u + 16u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb3, w_s + (sg_n * 32u + 24u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc[0][0], xa0, wb0, acc[0][0]);
                metal::simdgroup_multiply_accumulate(acc[0][1], xa0, wb1, acc[0][1]);
                metal::simdgroup_multiply_accumulate(acc[0][2], xa0, wb2, acc[0][2]);
                metal::simdgroup_multiply_accumulate(acc[0][3], xa0, wb3, acc[0][3]);
                metal::simdgroup_multiply_accumulate(acc[1][0], xa1, wb0, acc[1][0]);
                metal::simdgroup_multiply_accumulate(acc[1][1], xa1, wb1, acc[1][1]);
                metal::simdgroup_multiply_accumulate(acc[1][2], xa1, wb2, acc[1][2]);
                metal::simdgroup_multiply_accumulate(acc[1][3], xa1, wb3, acc[1][3]);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}"""

    def _step16(u_expr: str, k_off: int) -> str:
        return f"""{{
            uint k_base = kb * 256u + {k_off}u;
            if (tid < 32u) {{
                uint xr = tid >> 1;
                uint xc = (tid & 1u) << 3;
                if (xr < t_len) {{
                    *reinterpret_cast<threadgroup uint4*>(x_s + xr * 24u + xc) =
                        *reinterpret_cast<const device uint4*>(mid_rot + ulong(t_off + xr) * ulong(n_cols) + ulong(k_base + xc));
                }} else {{
                    *reinterpret_cast<threadgroup uint4*>(x_s + xr * 24u + xc) = uint4(0u);
                }}
            }}
            if (valid_mt) {{
                q4_decode_tile_300_to_tg({u_expr}, prev_lane, local_r, local_c0, tg_lut, w_sg_dst, 24u);
            }} else {{
                q4_zero_tile_to_tg(local_r, local_c0, w_sg_dst, 24u);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MLX_MTL_PRAGMA_UNROLL
            for (uint kk = 0u; kk < 16u; kk += 8u) {{
                metal::simdgroup_half8x8 xa0, xa1;
                metal::simdgroup_half8x8 wb0, wb1;
                metal::simdgroup_load(xa0, x_s + 0u * 24u + kk, 24ul);
                metal::simdgroup_load(xa1, x_s + 8u * 24u + kk, 24ul);
                metal::simdgroup_load(wb0, w_s + (sg * 16u + 0u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_load(wb1, w_s + (sg * 16u + 8u) * 24u + kk, 24ul, ulong2(0, 0), true);
                metal::simdgroup_multiply_accumulate(acc16[0][0], xa0, wb0, acc16[0][0]);
                metal::simdgroup_multiply_accumulate(acc16[0][1], xa0, wb1, acc16[0][1]);
                metal::simdgroup_multiply_accumulate(acc16[1][0], xa1, wb0, acc16[1][0]);
                metal::simdgroup_multiply_accumulate(acc16[1][1], xa1, wb1, acc16[1][1]);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}"""

    steps32_src = "\n".join(_step32(u_exprs[t], t * 16) for t in range(16))
    steps16_src = "\n".join(_step16(u_exprs[t], t * 16) for t in range(16))

    if prefetch:
        bm16_kloop = f"""
                uint4 n0 = uint4(0u), n1 = uint4(0u), n2 = uint4(0u);
                if (valid_mt && kb_total > 0u) {{
                    const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (exp_mt_base * 3ul) * 32ul + ulong(lane);
                    n0 = p4[0];
                    n1 = p4[32];
                    n2 = p4[64];
                }}
                for (uint kb = 0u; kb < kb_total; ++kb) {{
                    uint4 c0 = n0, c1 = n1, c2 = n2;
                    if (valid_mt && (kb + 1u < kb_total)) {{
                        ulong blk_next = exp_mt_base + ulong(kb + 1u);
                        const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk_next * 3ul) * 32ul + ulong(lane);
                        n0 = p4[0];
                        n1 = p4[32];
                        n2 = p4[64];
                    }}
                    {steps16_src}
                }}
        """
    else:
        bm16_kloop = f"""
                for (uint kb = 0u; kb < kb_total; ++kb) {{
                    uint4 c0 = uint4(0u), c1 = uint4(0u), c2 = uint4(0u);
                    if (valid_mt) {{
                        ulong blk = exp_mt_base + ulong(kb);
                        const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk * 3ul) * 32ul + ulong(lane);
                        c0 = p4[0];
                        c1 = p4[32];
                        c2 = p4[64];
                    }}
                    {steps16_src}
                }}
        """

    chain_sync = "threadgroup_barrier(mem_flags::mem_threadgroup);" if chain > 1 else ""

    source = f"""
        uint g = threadgroup_position_in_grid.y;
        uint n32 = n_tiles_buf[0];
        uint n_tot = n32 + n_tiles_buf[1];
        if (g >= n_tot) return;
        bool is_bm16 = (g >= n32);

        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint sg_m = sg >> 1;
        uint sg_n = sg & 1u;

        uint e_idx = uint(tile_e[g]);
        uint t_off = tile_off[g];
        uint t_len = uint(tile_len[g]);
        uint mt_total = uint(down_soa_shape[1]);
        uint kb_total = uint(down_soa_shape[2]);
        uint m_rows = mt_total * 16u;
        uint n_cols = kb_total * 256u;
        uint n_blocks_total = (mt_total + 3u) >> 2;
        uint n_blk_0 = threadgroup_position_in_grid.x * {chain}u;

        threadgroup uint4 tg_u4[512];  // 8.0 KB LUT (kept intact across CHAIN blocks!)
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        threadgroup uint4 xw_u4[288];  // 4.5 KB: x_s[0..95] (1.5 KB) + w_s[96..287] (3.0 KB); reused as 4 KB FP32 epilogue!
        threadgroup half* x_s = reinterpret_cast<threadgroup half*>(xw_u4);
        threadgroup half* w_s = reinterpret_cast<threadgroup half*>(xw_u4 + 96);

        uint cid = uint(down_cid[e_idx]);
        const device uint4* s4 = reinterpret_cast<const device uint4*>(down_luts + ulong(cid) * 4096ul);
        for (uint idx = tid; idx < 512u; idx += 128u) {{
            tg_u4[idx] = s4[idx];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device half* src_alpha = down_alpha + ulong(e_idx) * ulong(m_rows);

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        threadgroup half* w_sg_dst = w_s + (sg * 16u) * 24u;
        threadgroup float* c_sg = reinterpret_cast<threadgroup float*>(xw_u4) + sg * 256u;

        for (uint ch = 0u; ch < {chain}u; ++ch) {{
            uint n_blk = n_blk_0 + ch;
            if (n_blk >= n_blocks_total) break;
            uint n_base = n_blk * 64u;
            uint m_tile = n_blk * 4u + sg;
            bool valid_mt = (m_tile < mt_total);
            ulong exp_mt_base = (ulong(e_idx) * ulong(mt_total) + ulong(m_tile)) * ulong(kb_total);

            if (!is_bm16) {{
                metal::simdgroup_float8x8 acc[2][4];
                MLX_MTL_PRAGMA_UNROLL
                for (uint mi = 0u; mi < 2u; ++mi) {{
                    MLX_MTL_PRAGMA_UNROLL
                    for (uint ni = 0u; ni < 4u; ++ni) {{
                        acc[mi][ni] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    }}
                }}
                for (uint kb = 0u; kb < kb_total; ++kb) {{
                    uint4 c0 = uint4(0u), c1 = uint4(0u), c2 = uint4(0u);
                    if (valid_mt) {{
                        ulong blk = exp_mt_base + ulong(kb);
                        const device uint4* p4 = reinterpret_cast<const device uint4*>(down_soa) + (blk * 3ul) * 32ul + ulong(lane);
                        c0 = p4[0];
                        c1 = p4[32];
                        c2 = p4[64];
                    }}
                    {steps32_src}
                }}

                uint out_col = n_base + sg_n * 32u + lane;
                bool valid_col = (out_col < m_rows);
                float alpha = valid_col ? float(src_alpha[out_col]) : 0.0f;
                MLX_MTL_PRAGMA_UNROLL
                for (uint mi = 0u; mi < 2u; ++mi) {{
                    metal::simdgroup_store(acc[mi][0], c_sg +  0u, 32ul);
                    metal::simdgroup_store(acc[mi][1], c_sg +  8u, 32ul);
                    metal::simdgroup_store(acc[mi][2], c_sg + 16u, 32ul);
                    metal::simdgroup_store(acc[mi][3], c_sg + 24u, 32ul);
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                    if (valid_col) {{
                        uint lr0 = sg_m * 16u + mi * 8u;
                        MLX_MTL_PRAGMA_UNROLL
                        for (uint r = 0u; r < 8u; ++r) {{
                            uint lr = lr0 + r;
                            if (lr < t_len) {{
                                d_out[ulong(t_off + lr) * ulong(m_rows) + ulong(out_col)] = c_sg[r * 32u + lane] * alpha;
                            }}
                        }}
                    }}
                    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                }}
            }} else {{
                metal::simdgroup_float8x8 acc16[2][2];
                acc16[0][0] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                acc16[0][1] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                acc16[1][0] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                acc16[1][1] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                {bm16_kloop}

                metal::simdgroup_store(acc16[0][0], c_sg +   0u, 16ul);
                metal::simdgroup_store(acc16[0][1], c_sg +   8u, 16ul);
                metal::simdgroup_store(acc16[1][0], c_sg + 128u, 16ul);
                metal::simdgroup_store(acc16[1][1], c_sg + 136u, 16ul);
                metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

                uint lc = lane & 15u;
                uint lr0 = lane >> 4;
                uint out_col = n_base + sg * 16u + lc;
                if (out_col < m_rows) {{
                    float alpha = float(src_alpha[out_col]);
                    MLX_MTL_PRAGMA_UNROLL
                    for (uint r = lr0; r < 16u; r += 2u) {{
                        if (r < t_len) {{
                            d_out[ulong(t_off + r) * ulong(m_rows) + ulong(out_col)] = c_sg[r * 16u + lc] * alpha;
                        }}
                    }}
                }}
            }}
            {chain_sync}
        }}
    """
    pf_tag = "_pf" if prefetch else ""
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_prefill_mma_dn_var_32_16x64_300_c{chain}{pf_tag}",
        input_names=[
            "mid_rot", "n_tiles_buf", "tile_e", "tile_off", "tile_len",
            "down_soa", "down_luts", "down_alpha", "down_cid",
        ],
        output_names=["d_out"],
        source=source,
        header=_PREFILL_MMA_HEADER,
        ensure_row_contiguous=True,
    )


def cquant_moe_prefill_mma_gate_up_var_soa(
    x_rot_h: mx.array,
    n_tiles_buf: mx.array,
    tile_e: mx.array,
    tile_off: mx.array,
    tile_len: mx.array,
    sorted_tok: mx.array,
    gate_soa: mx.array,
    gate_luts: mx.array,
    gate_alpha: mx.array,
    gate_cid: mx.array,
    up_soa: mx.array,
    up_luts: mx.array,
    up_alpha: mx.array,
    up_cid: mx.array,
    p_rows: int,
    max_tiles: int,
    *,
    chain: Optional[int] = None,
    prefetch: Optional[bool] = None,
) -> Tuple[mx.array, mx.array]:
    """Single-launch two-class (`BM=32` + `BM=16`) 2.00 bpw MoE Gate+Up MMA -> `(g_rot, u_rot)` FP32."""
    m_rows = int(gate_soa.shape[1]) * 16
    n_cols = int(gate_soa.shape[2]) * 256
    assert int(x_rot_h.shape[-1]) == n_cols, f"Expected x_rot last dim {n_cols}, got {x_rot_h.shape}"
    eff_chain = resolve_qwen4_moe_mma_chain("gu") if chain is None else int(chain)
    eff_prefetch = qwen4_moe_mma_prefetch_enabled() if prefetch is None else bool(prefetch)
    assert eff_chain in (1, 2, 4), f"Unsupported chain={eff_chain}; expected 1, 2, or 4"
    n_blocks = (m_rows + 63) // 64
    n_tg_n = (n_blocks + eff_chain - 1) // eff_chain
    gl = gate_luts if gate_luts.dtype == mx.float16 else gate_luts.astype(mx.float16)
    ga = gate_alpha if gate_alpha.dtype == mx.float16 else gate_alpha.astype(mx.float16)
    gc = gate_cid if gate_cid.dtype == mx.uint8 else gate_cid.astype(mx.uint8)
    ul = up_luts if up_luts.dtype == mx.float16 else up_luts.astype(mx.float16)
    ua = up_alpha if up_alpha.dtype == mx.float16 else up_alpha.astype(mx.float16)
    uc = up_cid if up_cid.dtype == mx.uint8 else up_cid.astype(mx.uint8)
    k = _get_moe_prefill_mma_gu_var_kernel(chain=eff_chain, prefetch=eff_prefetch)
    return k(
        inputs=[
            _safe_fp16(x_rot_h), n_tiles_buf, tile_e, tile_off, tile_len,
            sorted_tok if sorted_tok.dtype == mx.uint32 else sorted_tok.astype(mx.uint32),
            gate_soa, gl, ga, gc,
            up_soa, ul, ua, uc,
        ],
        grid=(n_tg_n * 128, 2 * max_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(p_rows, m_rows), (p_rows, m_rows)],
        output_dtypes=[mx.float32, mx.float32],
    )


def cquant_moe_prefill_mma_down_var_soa(
    mid_rot_h: mx.array,
    n_tiles_buf: mx.array,
    tile_e: mx.array,
    tile_off: mx.array,
    tile_len: mx.array,
    down_soa: mx.array,
    down_luts: mx.array,
    down_alpha: mx.array,
    down_cid: mx.array,
    p_rows: int,
    max_tiles: int,
    *,
    chain: Optional[int] = None,
    prefetch: Optional[bool] = None,
) -> mx.array:
    """Single-launch two-class (`BM=32` + `BM=16`) 3.00 bpw MoE Down MMA -> `d_rot[p_rows, m]` FP32."""
    m_rows = int(down_soa.shape[1]) * 16
    n_cols = int(down_soa.shape[2]) * 256
    assert int(mid_rot_h.shape[-1]) == n_cols, f"Expected mid_rot last dim {n_cols}, got {mid_rot_h.shape}"
    eff_chain = resolve_qwen4_moe_mma_chain("dn") if chain is None else int(chain)
    eff_prefetch = qwen4_moe_mma_prefetch_enabled() if prefetch is None else bool(prefetch)
    assert eff_chain in (1, 2, 4), f"Unsupported chain={eff_chain}; expected 1, 2, or 4"
    n_blocks = (m_rows + 63) // 64
    n_tg_n = (n_blocks + eff_chain - 1) // eff_chain
    dl = down_luts if down_luts.dtype == mx.float16 else down_luts.astype(mx.float16)
    da = down_alpha if down_alpha.dtype == mx.float16 else down_alpha.astype(mx.float16)
    dc = down_cid if down_cid.dtype == mx.uint8 else down_cid.astype(mx.uint8)
    k = _get_moe_prefill_mma_dn_var_kernel(chain=eff_chain, prefetch=eff_prefetch)
    return k(
        inputs=[
            _safe_fp16(mid_rot_h), n_tiles_buf, tile_e, tile_off, tile_len,
            down_soa, dl, da, dc,
        ],
        grid=(n_tg_n * 128, max_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(p_rows, m_rows)],
        output_dtypes=[mx.float32],
    )[0]


def cquant_moe_prefill_mma_soa(
    x_rot: mx.array,
    top_idx: mx.array,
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
    sh_down_rot: Optional[mx.array] = None,
    s_gate: Optional[mx.array] = None,
) -> mx.array:
    """Zero-sync pure-GPU fused dequant-in-register MoE prefill returning `final_rot[N_tok, H]` FP32.

    Supports arbitrary `N_tok >= 1`, `eff_top_k >= 1`, and `1 <= num_experts <= 256` with
    zero dense `[E, M, N]` weight expansion, 1-TG zero-atomic counting sort + var-tile build
    (`COASTLINE_QWEN4_PREFILL_COUNT_SORT=1`), `CHAIN` LUT amortization, interleaved Gate/Up,
    optional `BM=16` `kb+1` prefetch, optional fused `sh_down_rot * s_gate` combine, and zero CPU sync.
    """
    from coastline_mlx.qwen4.basis import fused_moe_rht512_swiglu_rht512

    n_tok = int(x_rot.shape[0])
    eff_top_k = int(top_idx.shape[1])
    num_experts = int(gate_soa.shape[0])
    p_rows = n_tok * eff_top_k
    assert p_rows > 0 and 1 <= num_experts <= 256

    x_rot_h = _safe_fp16(x_rot)
    use_var_tiles = qwen4_moe_var_tiles_enabled()

    if use_var_tiles:
        if (
            qwen4_prefill_count_sort_enabled()
            and num_experts == 256
            and 1 <= eff_top_k <= 8
            and p_rows < 65536
        ):
            sorted_tok, inv_order, n_tiles_buf, tile_e, tile_off, tile_len, max_tiles = (
                qwen4_moe_prefill_counting_sort_tiles(top_idx, num_experts=num_experts)
            )
        else:
            flat_e = top_idx.reshape(-1)
            order = mx.argsort(flat_e)
            sorted_e, sorted_tok, inv_order = cquant_moe_prefill_prepare_perm(flat_e, order, eff_top_k)
            n_tiles_buf, tile_e, tile_off, tile_len, max_tiles = cquant_moe_prefill_build_var_tiles(
                sorted_e, num_experts
            )
        g_rot, u_rot = cquant_moe_prefill_mma_gate_up_var_soa(
            x_rot_h, n_tiles_buf, tile_e, tile_off, tile_len, sorted_tok,
            gate_soa, gate_luts, gate_alpha, gate_cid,
            up_soa, up_luts, up_alpha, up_cid,
            p_rows, max_tiles,
        )
        mid_rot = fused_moe_rht512_swiglu_rht512(
            g_rot, u_rot, signs_i_left, signs_i_right, out_dtype=mx.float16
        )
        d_rot = cquant_moe_prefill_mma_down_var_soa(
            mid_rot, n_tiles_buf, tile_e, tile_off, tile_len,
            down_soa, down_luts, down_alpha, down_cid,
            p_rows, max_tiles,
        )
    else:
        flat_e = top_idx.reshape(-1)
        order = mx.argsort(flat_e)
        sorted_e, sorted_tok, inv_order = cquant_moe_prefill_prepare_perm(flat_e, order, eff_top_k)
        n_tiles_buf, tile_e, tile_off, tile_len, max_tiles = cquant_moe_prefill_build_tiles(
            sorted_e, num_experts
        )
        g_rot, u_rot = cquant_moe_prefill_mma_gate_up_soa(
            x_rot_h, n_tiles_buf, tile_e, tile_off, tile_len, sorted_tok,
            gate_soa, gate_luts, gate_alpha, gate_cid,
            up_soa, up_luts, up_alpha, up_cid,
            p_rows, max_tiles,
        )
        mid_rot = fused_moe_rht512_swiglu_rht512(
            g_rot, u_rot, signs_i_left, signs_i_right, out_dtype=mx.float16
        )
        d_rot = cquant_moe_prefill_mma_down_soa(
            mid_rot, n_tiles_buf, tile_e, tile_off, tile_len,
            down_soa, down_luts, down_alpha, down_cid,
            p_rows, max_tiles,
        )

    return cquant_moe_prefill_weighted_reduce(
        d_rot, inv_order, top_val, sh_down_rot=sh_down_rot, s_gate=s_gate
    )


__all__ = [
    "qwen4_fused_prefill_mma_enabled",
    "qwen4_fused_moe_mma_enabled",
    "qwen4_moe_var_tiles_enabled",
    "resolve_qwen4_moe_mma_chain",
    "qwen4_moe_mma_prefetch_enabled",
    "resolve_qwen4_dense_mma_band",
    "cquant_prefill_mma_soa",
    "cquant_moe_prefill_prepare_perm",
    "cquant_moe_prefill_weighted_reduce",
    "cquant_moe_prefill_build_tiles",
    "cquant_moe_prefill_build_var_tiles",
    "cquant_moe_prefill_mma_gate_up_soa",
    "cquant_moe_prefill_mma_down_soa",
    "cquant_moe_prefill_mma_gate_up_var_soa",
    "cquant_moe_prefill_mma_down_var_soa",
    "cquant_moe_prefill_mma_soa",
]
