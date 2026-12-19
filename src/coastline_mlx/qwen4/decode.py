"""Bit-Exact Metal Unpackers, Lane-Disjoint SoA Repackers, Embed & Q4_0 Engram Kernels for Qwen4-35B-A3B.

Supports:
  - Coastline L=12 2.00 bpw (64 B / 256 weights) & 3.00 bpw (96 B / 256 weights)
  - Bit-exact sequence & matrix (`tile16x16` and `row256`) state-index unpacking (Gate Q0: 0/35B mismatches)
  - Zero-bloat lane-disjoint coalesced SoA repacking on GPU (Rung 1):
      * 2.00 bpw: 16 rows x 16 bits/lane -> 2 x uint4 per lane (1.000x size, 0 byte bloat)
      * 3.00 bpw: 16 rows x 24 bits/lane -> 3 x uint4 per lane (1.000x size, 0 byte bloat)
  - Direct packed -> dense BF16/FP32 dequantization (zero intermediate uint16 buffer, for prefill)
  - Sparse 2.00 bpw `row256` `embed_tokens` lookup (reads 512 B/token at d=2048)
  - Zero-copy Metal `Q4_0` Layer-2 Engram gather + dequant (`160M x 128`, 72 B/row)
"""

from __future__ import annotations

import functools
import os
from typing import Optional

import mlx.core as mx

from coastline_mlx._device import is_apple_g13_gpu, resolve_g13_bool_flag


# ==============================================================================
# 1. Bit-Exact Sequence Unpackers (2.00 bpw & 3.00 bpw)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_unpack_200_seq_kernel():
    """Unpack (N, 64) uint8 -> (N, 256) uint16 using 1 SIMD-group (32 lanes x 8 weights/lane)."""
    source = r"""
        uint lane = thread_position_in_threadgroup.x; // 0..31 (group g = lane)
        uint seq_idx = threadgroup_position_in_grid.x;
        uint n_seq = uint(packed_shape[0]);
        if (seq_idx >= n_seq) return;

        ulong base = ulong(seq_idx) * 64ul + ulong(lane) * 2ul;
        uint u16 = (uint(packed[base]) << 8) | uint(packed[base + 1ul]);
        uint u16_prev = metal::simd_shuffle(u16, ushort((lane + 31u) & 31u));
        uint w26 = ((u16_prev & 0x3FFu) << 16) | u16;

        ulong obase = ulong(seq_idx) * 256ul + ulong(lane) * 8ul;
        out[obase + 0ul] = uint16_t((w26 >> 14) & 0xFFFu);
        out[obase + 1ul] = uint16_t((w26 >> 12) & 0xFFFu);
        out[obase + 2ul] = uint16_t((w26 >> 10) & 0xFFFu);
        out[obase + 3ul] = uint16_t((w26 >>  8) & 0xFFFu);
        out[obase + 4ul] = uint16_t((w26 >>  6) & 0xFFFu);
        out[obase + 5ul] = uint16_t((w26 >>  4) & 0xFFFu);
        out[obase + 6ul] = uint16_t((w26 >>  2) & 0xFFFu);
        out[obase + 7ul] = uint16_t( w26        & 0xFFFu);
    """
    return mx.fast.metal_kernel(
        name="qwen4_unpack_200_seq",
        input_names=["packed"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_unpack_300_seq_kernel():
    """Unpack (N, 96) uint8 -> (N, 256) uint16 using 1 SIMD-group (32 lanes x 8 weights/lane)."""
    source = r"""
        uint lane = thread_position_in_threadgroup.x; // 0..31 (group g = lane)
        uint seq_idx = threadgroup_position_in_grid.x;
        uint n_seq = uint(packed_shape[0]);
        if (seq_idx >= n_seq) return;

        ulong base = ulong(seq_idx) * 96ul + ulong(lane) * 3ul;
        uint u24 = (uint(packed[base]) << 16) | (uint(packed[base + 1ul]) << 8) | uint(packed[base + 2ul]);
        uint u24_prev = metal::simd_shuffle(u24, ushort((lane + 31u) & 31u));
        ulong w33 = (ulong(u24_prev & 0x1FFu) << 24) | ulong(u24);

        ulong obase = ulong(seq_idx) * 256ul + ulong(lane) * 8ul;
        out[obase + 0ul] = uint16_t((w33 >> 21) & 0xFFFul);
        out[obase + 1ul] = uint16_t((w33 >> 18) & 0xFFFul);
        out[obase + 2ul] = uint16_t((w33 >> 15) & 0xFFFul);
        out[obase + 3ul] = uint16_t((w33 >> 12) & 0xFFFul);
        out[obase + 4ul] = uint16_t((w33 >>  9) & 0xFFFul);
        out[obase + 5ul] = uint16_t((w33 >>  6) & 0xFFFul);
        out[obase + 6ul] = uint16_t((w33 >>  3) & 0xFFFul);
        out[obase + 7ul] = uint16_t( w33        & 0xFFFul);
    """
    return mx.fast.metal_kernel(
        name="qwen4_unpack_300_seq",
        input_names=["packed"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def unpack_200_sequences_mlx(packed: mx.array) -> mx.array:
    """Bit-exact Metal unpack `(N, 64) uint8 -> (N, 256) uint16` for 2.00 bpw."""
    assert packed.ndim == 2 and packed.shape[1] == 64
    n_seq = int(packed.shape[0])
    k = _get_unpack_200_seq_kernel()
    return k(
        inputs=[packed],
        grid=(n_seq * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(n_seq, 256)],
        output_dtypes=[mx.uint16],
    )[0]


def unpack_300_sequences_mlx(packed: mx.array) -> mx.array:
    """Bit-exact Metal unpack `(N, 96) uint8 -> (N, 256) uint16` for 3.00 bpw."""
    assert packed.ndim == 2 and packed.shape[1] == 96
    n_seq = int(packed.shape[0])
    k = _get_unpack_300_seq_kernel()
    return k(
        inputs=[packed],
        grid=(n_seq * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(n_seq, 256)],
        output_dtypes=[mx.uint16],
    )[0]


def unpack_matrix_state_idx_mlx(
    packed: mx.array,
    m: int,
    n: int,
    bpw: float,
    layout: str = "tile16x16",
) -> mx.array:
    """Bit-exact Metal unpack `(N_seq, bpb) uint8 -> (m, n) uint16`."""
    b_round = round(float(bpw), 3)
    if b_round == 2.000:
        seqs = unpack_200_sequences_mlx(packed)
    elif b_round == 3.000:
        seqs = unpack_300_sequences_mlx(packed)
    else:
        raise ValueError(f"Unsupported Qwen4 bpw={bpw}; expected 2.00 or 3.00")

    if layout == "tile16x16":
        return seqs.reshape(m // 16, n // 16, 16, 16).transpose(0, 2, 1, 3).reshape(m, n)
    if layout == "row256":
        return seqs.reshape(m, n)
    raise ValueError(f"Unsupported layout={layout!r}")


# ==============================================================================
# 2. Direct Packed -> Dense Dequantization (Prefill GEMM, Zero Intermediate uint16)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_unpack_tile_to_dense_kernel(bpw_int: int):
    """Unpack raw (N_seq, 64/96) uint8 tile16x16 + FP16 LUT directly to (m, n) BF16/FP32."""
    if bpw_int == 200:
        decode_block = r"""
        ulong base = ulong(seq_idx) * 64ul + ulong(lane) * 2ul;
        uint u16 = (uint(packed[base]) << 8) | uint(packed[base + 1ul]);
        uint u16_prev = metal::simd_shuffle(u16, ushort((lane + 31u) & 31u));
        uint w26 = ((u16_prev & 0x3FFu) << 16) | u16;
        uint st0 = (w26 >> 14) & 0xFFFu;
        uint st1 = (w26 >> 12) & 0xFFFu;
        uint st2 = (w26 >> 10) & 0xFFFu;
        uint st3 = (w26 >>  8) & 0xFFFu;
        uint st4 = (w26 >>  6) & 0xFFFu;
        uint st5 = (w26 >>  4) & 0xFFFu;
        uint st6 = (w26 >>  2) & 0xFFFu;
        uint st7 =  w26        & 0xFFFu;
        """
    elif bpw_int == 300:
        decode_block = r"""
        ulong base = ulong(seq_idx) * 96ul + ulong(lane) * 3ul;
        uint u24 = (uint(packed[base]) << 16) | (uint(packed[base + 1ul]) << 8) | uint(packed[base + 2ul]);
        uint u24_prev = metal::simd_shuffle(u24, ushort((lane + 31u) & 31u));
        ulong w33 = (ulong(u24_prev & 0x1FFu) << 24) | ulong(u24);
        uint st0 = uint((w33 >> 21) & 0xFFFul);
        uint st1 = uint((w33 >> 18) & 0xFFFul);
        uint st2 = uint((w33 >> 15) & 0xFFFul);
        uint st3 = uint((w33 >> 12) & 0xFFFul);
        uint st4 = uint((w33 >>  9) & 0xFFFul);
        uint st5 = uint((w33 >>  6) & 0xFFFul);
        uint st6 = uint((w33 >>  3) & 0xFFFul);
        uint st7 = uint( w33        & 0xFFFul);
        """
    else:
        raise ValueError(f"Unsupported bpw_int={bpw_int}")

    source = f"""
        uint lane = thread_position_in_threadgroup.x;
        uint seq_idx = threadgroup_position_in_grid.x;
        uint n_cols = uint(N_COLS);
        uint nb_cols = n_cols >> 4;
        uint tile_r = seq_idx / nb_cols;
        uint tile_c = seq_idx - tile_r * nb_cols;

        {decode_block}

        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        ulong row_off = ulong(tile_r * 16u + local_r) * ulong(n_cols) + ulong(tile_c * 16u + local_c0);
        out[row_off + 0ul] = static_cast<T>(lut[st0]);
        out[row_off + 1ul] = static_cast<T>(lut[st1]);
        out[row_off + 2ul] = static_cast<T>(lut[st2]);
        out[row_off + 3ul] = static_cast<T>(lut[st3]);
        out[row_off + 4ul] = static_cast<T>(lut[st4]);
        out[row_off + 5ul] = static_cast<T>(lut[st5]);
        out[row_off + 6ul] = static_cast<T>(lut[st6]);
        out[row_off + 7ul] = static_cast<T>(lut[st7]);
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_unpack_tile_{bpw_int}_to_dense",
        input_names=["packed", "lut"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def unpack_cquant_to_dense_mlx(
    packed: mx.array,
    lut: mx.array,
    m: int,
    n: int,
    bpw: float,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Direct Metal dequant `(N_seq, 64/96) uint8 + (4096,) fp16 -> (m, n) out_dtype`."""
    bpw_int = int(round(float(bpw) * 100))
    n_seq = (m // 16) * (n // 16)
    k = _get_unpack_tile_to_dense_kernel(bpw_int)
    lut_h = lut if lut.dtype == mx.float16 else lut.astype(mx.float16)
    return k(
        inputs=[packed, lut_h],
        template=[("T", out_dtype), ("N_COLS", n)],
        grid=(n_seq * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[out_dtype],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_unpack_soa_to_dense_kernel(bpw_int: int):
    """Direct Metal dequant from zero-bloat lane-disjoint SoA `(mt, kt/16, 2/3, 32, 4)` uint32 -> `(m, n)`."""
    if bpw_int == 200:
        def _emit(u_expr: str, t_idx: int) -> str:
            return f"""{{
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                uint _w26 = ((_up & 0x3FFu) << 16) | _u;
                ulong _ro = row_base + ulong(kb * 256u + {t_idx * 16}u + local_c0);
                out[_ro + 0ul] = static_cast<T>(lut[(_w26 >> 14) & 0xFFFu]);
                out[_ro + 1ul] = static_cast<T>(lut[(_w26 >> 12) & 0xFFFu]);
                out[_ro + 2ul] = static_cast<T>(lut[(_w26 >> 10) & 0xFFFu]);
                out[_ro + 3ul] = static_cast<T>(lut[(_w26 >>  8) & 0xFFFu]);
                out[_ro + 4ul] = static_cast<T>(lut[(_w26 >>  6) & 0xFFFu]);
                out[_ro + 5ul] = static_cast<T>(lut[(_w26 >>  4) & 0xFFFu]);
                out[_ro + 6ul] = static_cast<T>(lut[(_w26 >>  2) & 0xFFFu]);
                out[_ro + 7ul] = static_cast<T>(lut[ _w26        & 0xFFFu]);
            }}"""
        body = f"""
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (ulong(blk_idx) * 2ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            {_emit("c0.x >> 16", 0)} {_emit("c0.x & 0xFFFFu", 1)}
            {_emit("c0.y >> 16", 2)} {_emit("c0.y & 0xFFFFu", 3)}
            {_emit("c0.z >> 16", 4)} {_emit("c0.z & 0xFFFFu", 5)}
            {_emit("c0.w >> 16", 6)} {_emit("c0.w & 0xFFFFu", 7)}
            {_emit("c1.x >> 16", 8)} {_emit("c1.x & 0xFFFFu", 9)}
            {_emit("c1.y >> 16", 10)} {_emit("c1.y & 0xFFFFu", 11)}
            {_emit("c1.z >> 16", 12)} {_emit("c1.z & 0xFFFFu", 13)}
            {_emit("c1.w >> 16", 14)} {_emit("c1.w & 0xFFFFu", 15)}
        """
    elif bpw_int == 300:
        def _emit(u_expr: str, t_idx: int) -> str:
            return f"""{{
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                ulong _w33 = (ulong(_up & 0x1FFu) << 24) | ulong(_u);
                ulong _ro = row_base + ulong(kb * 256u + {t_idx * 16}u + local_c0);
                out[_ro + 0ul] = static_cast<T>(lut[uint((_w33 >> 21) & 0xFFFul)]);
                out[_ro + 1ul] = static_cast<T>(lut[uint((_w33 >> 18) & 0xFFFul)]);
                out[_ro + 2ul] = static_cast<T>(lut[uint((_w33 >> 15) & 0xFFFul)]);
                out[_ro + 3ul] = static_cast<T>(lut[uint((_w33 >> 12) & 0xFFFul)]);
                out[_ro + 4ul] = static_cast<T>(lut[uint((_w33 >>  9) & 0xFFFul)]);
                out[_ro + 5ul] = static_cast<T>(lut[uint((_w33 >>  6) & 0xFFFul)]);
                out[_ro + 6ul] = static_cast<T>(lut[uint((_w33 >>  3) & 0xFFFul)]);
                out[_ro + 7ul] = static_cast<T>(lut[uint( _w33        & 0xFFFul)]);
            }}"""
        body = f"""
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (ulong(blk_idx) * 3ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint4 c2 = p4[64];
            {_emit("c0.x >> 8", 0)}
            {_emit("((c0.x & 0xFFu) << 16) | (c0.y >> 16)", 1)}
            {_emit("((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", 2)}
            {_emit("c0.z & 0xFFFFFFu", 3)}
            {_emit("c0.w >> 8", 4)}
            {_emit("((c0.w & 0xFFu) << 16) | (c1.x >> 16)", 5)}
            {_emit("((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", 6)}
            {_emit("c1.y & 0xFFFFFFu", 7)}
            {_emit("c1.z >> 8", 8)}
            {_emit("((c1.z & 0xFFu) << 16) | (c1.w >> 16)", 9)}
            {_emit("((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", 10)}
            {_emit("c2.x & 0xFFFFFFu", 11)}
            {_emit("c2.y >> 8", 12)}
            {_emit("((c2.y & 0xFFu) << 16) | (c2.z >> 16)", 13)}
            {_emit("((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", 14)}
            {_emit("c2.w & 0xFFFFFFu", 15)}
        """
    else:
        raise ValueError(f"Unsupported bpw_int={bpw_int}")

    source = f"""
        uint lane = thread_position_in_threadgroup.x;
        uint prev_lane = (lane + 31u) & 31u;
        uint blk_idx = threadgroup_position_in_grid.x;
        uint kb_total = uint(soa_shape[1]);
        uint m_tile = blk_idx / kb_total;
        uint kb = blk_idx - m_tile * kb_total;
        uint n_cols = kb_total * 256u;
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        ulong row_base = ulong(m_tile * 16u + local_r) * ulong(n_cols);
        {body}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_unpack_soa_{bpw_int}_to_dense",
        input_names=["soa", "lut"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def resolve_qwen4_opt_flag(env_name: str, *, default_on_g13: bool = True) -> bool:
    """Resolve an optimization env toggle (`1`/`0`/`auto`; defaults on for `applegpu_g13*`)."""
    return resolve_g13_bool_flag(env_name, default_on_g13=default_on_g13, detector=is_apple_g13_gpu)


def _use_unpack_tg8k(use_tg8k: Optional[bool]) -> bool:
    if use_tg8k is not None:
        return bool(use_tg8k)
    return resolve_qwen4_opt_flag("COASTLINE_QWEN4_UNPACK_TG8K")


@functools.lru_cache(maxsize=None)
def _get_unpack_soa_to_dense_tg8k_kernel(bpw_int: int, num_sg: int = 4):
    """8 KB TG-SRAM LUT direct Metal dequant from SoA `(mt, kb, 2/3, 32, 4)` uint32 -> `(m, n)` (bit-exact)."""
    n_threads = num_sg * 32
    if bpw_int == 200:
        def _emit(u_expr: str, t_idx: int) -> str:
            return f"""{{
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                uint _w26 = ((_up & 0x3FFu) << 16) | _u;
                ulong _ro = row_base + ulong(kb * 256u + {t_idx * 16}u + local_c0);
                out[_ro + 0ul] = static_cast<T>(tg_lut[(_w26 >> 14) & 0xFFFu]);
                out[_ro + 1ul] = static_cast<T>(tg_lut[(_w26 >> 12) & 0xFFFu]);
                out[_ro + 2ul] = static_cast<T>(tg_lut[(_w26 >> 10) & 0xFFFu]);
                out[_ro + 3ul] = static_cast<T>(tg_lut[(_w26 >>  8) & 0xFFFu]);
                out[_ro + 4ul] = static_cast<T>(tg_lut[(_w26 >>  6) & 0xFFFu]);
                out[_ro + 5ul] = static_cast<T>(tg_lut[(_w26 >>  4) & 0xFFFu]);
                out[_ro + 6ul] = static_cast<T>(tg_lut[(_w26 >>  2) & 0xFFFu]);
                out[_ro + 7ul] = static_cast<T>(tg_lut[ _w26        & 0xFFFu]);
            }}"""
        body = f"""
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (ulong(blk_idx) * 2ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            {_emit("c0.x >> 16", 0)} {_emit("c0.x & 0xFFFFu", 1)}
            {_emit("c0.y >> 16", 2)} {_emit("c0.y & 0xFFFFu", 3)}
            {_emit("c0.z >> 16", 4)} {_emit("c0.z & 0xFFFFu", 5)}
            {_emit("c0.w >> 16", 6)} {_emit("c0.w & 0xFFFFu", 7)}
            {_emit("c1.x >> 16", 8)} {_emit("c1.x & 0xFFFFu", 9)}
            {_emit("c1.y >> 16", 10)} {_emit("c1.y & 0xFFFFu", 11)}
            {_emit("c1.z >> 16", 12)} {_emit("c1.z & 0xFFFFu", 13)}
            {_emit("c1.w >> 16", 14)} {_emit("c1.w & 0xFFFFu", 15)}
        """
    elif bpw_int == 300:
        def _emit(u_expr: str, t_idx: int) -> str:
            return f"""{{
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                ulong _ro = row_base + ulong(kb * 256u + {t_idx * 16}u + local_c0);
                out[_ro + 0ul] = static_cast<T>(tg_lut[((_up & 0x1FFu) << 3) | (_u >> 21)]);
                out[_ro + 1ul] = static_cast<T>(tg_lut[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)]);
                out[_ro + 2ul] = static_cast<T>(tg_lut[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)]);
                out[_ro + 3ul] = static_cast<T>(tg_lut[(_u >> 12) & 0xFFFu]);
                out[_ro + 4ul] = static_cast<T>(tg_lut[(_u >>  9) & 0xFFFu]);
                out[_ro + 5ul] = static_cast<T>(tg_lut[(_u >>  6) & 0xFFFu]);
                out[_ro + 6ul] = static_cast<T>(tg_lut[(_u >>  3) & 0xFFFu]);
                out[_ro + 7ul] = static_cast<T>(tg_lut[ _u        & 0xFFFu]);
            }}"""
        body = f"""
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (ulong(blk_idx) * 3ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint4 c2 = p4[64];
            {_emit("c0.x >> 8", 0)}
            {_emit("((c0.x & 0xFFu) << 16) | (c0.y >> 16)", 1)}
            {_emit("((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", 2)}
            {_emit("c0.z & 0xFFFFFFu", 3)}
            {_emit("c0.w >> 8", 4)}
            {_emit("((c0.w & 0xFFu) << 16) | (c1.x >> 16)", 5)}
            {_emit("((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", 6)}
            {_emit("c1.y & 0xFFFFFFu", 7)}
            {_emit("c1.z >> 8", 8)}
            {_emit("((c1.z & 0xFFu) << 16) | (c1.w >> 16)", 9)}
            {_emit("((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", 10)}
            {_emit("c2.x & 0xFFFFFFu", 11)}
            {_emit("c2.y >> 8", 12)}
            {_emit("((c2.y & 0xFFu) << 16) | (c2.z >> 16)", 13)}
            {_emit("((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", 14)}
            {_emit("c2.w & 0xFFFFFFu", 15)}
        """
    else:
        raise ValueError(f"Unsupported bpw_int={bpw_int}")

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint mt_total = uint(soa_shape[0]);
        uint kb_total = uint(soa_shape[1]);
        uint total_blks = mt_total * kb_total;
        uint blk_idx = threadgroup_position_in_grid.x * {num_sg}u + sg;

        threadgroup uint4 tg_u4[512]; // 8 KB
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        const device uint4* s4 = reinterpret_cast<const device uint4*>(lut);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (blk_idx >= total_blks) return;
        uint m_tile = blk_idx / kb_total;
        uint kb = blk_idx - m_tile * kb_total;
        uint n_cols = kb_total * 256u;
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        ulong row_base = ulong(m_tile * 16u + local_r) * ulong(n_cols);
        {body}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_unpack_soa_{bpw_int}_to_dense_tg8k_sg{num_sg}",
        input_names=["soa", "lut"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def unpack_soa_to_dense_mlx(
    soa: mx.array,
    lut: mx.array,
    m: int,
    n: int,
    bpw: float,
    out_dtype: mx.Dtype = mx.bfloat16,
    use_tg8k: Optional[bool] = None,
) -> mx.array:
    """Direct Metal dequant from SoA `(mt, kt/16, 2/3, 32, 4)` uint32 -> `(m, n)` out_dtype."""
    bpw_int = int(round(float(bpw) * 100))
    mt = m // 16
    kb_total = n // 256
    lut_h = lut if lut.dtype == mx.float16 else lut.astype(mx.float16)
    if _use_unpack_tg8k(use_tg8k):
        num_sg = 4
        total_blks = mt * kb_total
        n_tg = (total_blks + num_sg - 1) // num_sg
        k = _get_unpack_soa_to_dense_tg8k_kernel(bpw_int, num_sg)
        return k(
            inputs=[soa, lut_h],
            template=[("T", out_dtype)],
            grid=(n_tg * num_sg * 32, 1, 1),
            threadgroup=(num_sg * 32, 1, 1),
            output_shapes=[(m, n)],
            output_dtypes=[out_dtype],
        )[0]
    k = _get_unpack_soa_to_dense_kernel(bpw_int)
    return k(
        inputs=[soa, lut_h],
        template=[("T", out_dtype)],
        grid=(mt * kb_total * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[out_dtype],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_unpack_soa_experts_batch_kernel(bpw_int: int):
    """Unpack a batch of `C` active experts directly from `[E, mt, kb, 2/3, 32, 4]` SoA -> `[C, m, n]` BF16.

    Also applies `row_alpha[e, row]` fused into the unpacked BF16 weight matrix so `mx.gather_mm`
    produces the exact scaled rotated output directly!
    """
    if bpw_int == 200:
        def _emit(u_expr: str, t_idx: int) -> str:
            return f"""{{
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                uint _w26 = ((_up & 0x3FFu) << 16) | _u;
                ulong _ro = row_base + ulong(kb * 256u + {t_idx * 16}u + local_c0);
                out[_ro + 0ul] = static_cast<T>(float(lut[(_w26 >> 14) & 0xFFFu]) * alpha);
                out[_ro + 1ul] = static_cast<T>(float(lut[(_w26 >> 12) & 0xFFFu]) * alpha);
                out[_ro + 2ul] = static_cast<T>(float(lut[(_w26 >> 10) & 0xFFFu]) * alpha);
                out[_ro + 3ul] = static_cast<T>(float(lut[(_w26 >>  8) & 0xFFFu]) * alpha);
                out[_ro + 4ul] = static_cast<T>(float(lut[(_w26 >>  6) & 0xFFFu]) * alpha);
                out[_ro + 5ul] = static_cast<T>(float(lut[(_w26 >>  4) & 0xFFFu]) * alpha);
                out[_ro + 6ul] = static_cast<T>(float(lut[(_w26 >>  2) & 0xFFFu]) * alpha);
                out[_ro + 7ul] = static_cast<T>(float(lut[ _w26        & 0xFFFu]) * alpha);
            }}"""
        body = f"""
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (ulong(blk_idx) * 2ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            {_emit("c0.x >> 16", 0)} {_emit("c0.x & 0xFFFFu", 1)}
            {_emit("c0.y >> 16", 2)} {_emit("c0.y & 0xFFFFu", 3)}
            {_emit("c0.z >> 16", 4)} {_emit("c0.z & 0xFFFFu", 5)}
            {_emit("c0.w >> 16", 6)} {_emit("c0.w & 0xFFFFu", 7)}
            {_emit("c1.x >> 16", 8)} {_emit("c1.x & 0xFFFFu", 9)}
            {_emit("c1.y >> 16", 10)} {_emit("c1.y & 0xFFFFu", 11)}
            {_emit("c1.z >> 16", 12)} {_emit("c1.z & 0xFFFFu", 13)}
            {_emit("c1.w >> 16", 14)} {_emit("c1.w & 0xFFFFu", 15)}
        """
    else:
        def _emit(u_expr: str, t_idx: int) -> str:
            return f"""{{
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                ulong _ro = row_base + ulong(kb * 256u + {t_idx * 16}u + local_c0);
                out[_ro + 0ul] = static_cast<T>(float(lut[((_up & 0x1FFu) << 3) | (_u >> 21)]) * alpha);
                out[_ro + 1ul] = static_cast<T>(float(lut[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)]) * alpha);
                out[_ro + 2ul] = static_cast<T>(float(lut[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)]) * alpha);
                out[_ro + 3ul] = static_cast<T>(float(lut[(_u >> 12) & 0xFFFu]) * alpha);
                out[_ro + 4ul] = static_cast<T>(float(lut[(_u >>  9) & 0xFFFu]) * alpha);
                out[_ro + 5ul] = static_cast<T>(float(lut[(_u >>  6) & 0xFFFu]) * alpha);
                out[_ro + 6ul] = static_cast<T>(float(lut[(_u >>  3) & 0xFFFu]) * alpha);
                out[_ro + 7ul] = static_cast<T>(float(lut[ _u        & 0xFFFu]) * alpha);
            }}"""
        body = f"""
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (ulong(blk_idx) * 3ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint4 c2 = p4[64];
            {_emit("c0.x >> 8", 0)}
            {_emit("((c0.x & 0xFFu) << 16) | (c0.y >> 16)", 1)}
            {_emit("((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", 2)}
            {_emit("c0.z & 0xFFFFFFu", 3)}
            {_emit("c0.w >> 8", 4)}
            {_emit("((c0.w & 0xFFu) << 16) | (c1.x >> 16)", 5)}
            {_emit("((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", 6)}
            {_emit("c1.y & 0xFFFFFFu", 7)}
            {_emit("c1.z >> 8", 8)}
            {_emit("((c1.z & 0xFFu) << 16) | (c1.w >> 16)", 9)}
            {_emit("((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", 10)}
            {_emit("c2.x & 0xFFFFFFu", 11)}
            {_emit("c2.y >> 8", 12)}
            {_emit("((c2.y & 0xFFu) << 16) | (c2.z >> 16)", 13)}
            {_emit("((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", 14)}
            {_emit("c2.w & 0xFFFFFFu", 15)}
        """

    source = f"""
        uint lane = thread_position_in_threadgroup.x;
        uint prev_lane = (lane + 31u) & 31u;
        uint local_blk = threadgroup_position_in_grid.x;
        uint c_idx = threadgroup_position_in_grid.y;
        uint mt_total = uint(soa_shape[1]);
        uint kb_total = uint(soa_shape[2]);
        uint m_tile = local_blk / kb_total;
        uint kb = local_blk - m_tile * kb_total;
        uint e_idx = uint(expert_ids[c_idx]);
        uint cid = uint(cids[e_idx]);
        const device half* lut = luts + ulong(cid) * 4096ul;

        uint m_rows = mt_total * 16u;
        uint n_cols = kb_total * 256u;
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        uint row = m_tile * 16u + local_r;
        float alpha = float(alphas[ulong(e_idx) * ulong(m_rows) + ulong(row)]);

        ulong blk_idx = (ulong(e_idx) * ulong(mt_total) + ulong(m_tile)) * ulong(kb_total) + ulong(kb);
        ulong row_base = (ulong(c_idx) * ulong(m_rows) + ulong(row)) * ulong(n_cols);
        {body}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_unpack_soa_exp_batch_{bpw_int}",
        input_names=["soa", "luts", "alphas", "cids", "expert_ids"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_unpack_soa_experts_batch_tg8k_kernel(bpw_int: int, num_sg: int = 4):
    """8 KB TG-SRAM LUT batch expert unpack from `[E, mt, kb, 2/3, 32, 4]` SoA -> `[C, m, n]` (bit-exact)."""
    n_threads = num_sg * 32
    if bpw_int == 200:
        def _emit(u_expr: str, t_idx: int) -> str:
            return f"""{{
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                uint _w26 = ((_up & 0x3FFu) << 16) | _u;
                ulong _ro = row_base + ulong(kb * 256u + {t_idx * 16}u + local_c0);
                out[_ro + 0ul] = static_cast<T>(float(tg_lut[(_w26 >> 14) & 0xFFFu]) * alpha);
                out[_ro + 1ul] = static_cast<T>(float(tg_lut[(_w26 >> 12) & 0xFFFu]) * alpha);
                out[_ro + 2ul] = static_cast<T>(float(tg_lut[(_w26 >> 10) & 0xFFFu]) * alpha);
                out[_ro + 3ul] = static_cast<T>(float(tg_lut[(_w26 >>  8) & 0xFFFu]) * alpha);
                out[_ro + 4ul] = static_cast<T>(float(tg_lut[(_w26 >>  6) & 0xFFFu]) * alpha);
                out[_ro + 5ul] = static_cast<T>(float(tg_lut[(_w26 >>  4) & 0xFFFu]) * alpha);
                out[_ro + 6ul] = static_cast<T>(float(tg_lut[(_w26 >>  2) & 0xFFFu]) * alpha);
                out[_ro + 7ul] = static_cast<T>(float(tg_lut[ _w26        & 0xFFFu]) * alpha);
            }}"""
        body = f"""
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (ulong(blk_idx) * 2ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            {_emit("c0.x >> 16", 0)} {_emit("c0.x & 0xFFFFu", 1)}
            {_emit("c0.y >> 16", 2)} {_emit("c0.y & 0xFFFFu", 3)}
            {_emit("c0.z >> 16", 4)} {_emit("c0.z & 0xFFFFu", 5)}
            {_emit("c0.w >> 16", 6)} {_emit("c0.w & 0xFFFFu", 7)}
            {_emit("c1.x >> 16", 8)} {_emit("c1.x & 0xFFFFu", 9)}
            {_emit("c1.y >> 16", 10)} {_emit("c1.y & 0xFFFFu", 11)}
            {_emit("c1.z >> 16", 12)} {_emit("c1.z & 0xFFFFu", 13)}
            {_emit("c1.w >> 16", 14)} {_emit("c1.w & 0xFFFFu", 15)}
        """
    else:
        def _emit(u_expr: str, t_idx: int) -> str:
            return f"""{{
                uint _u = ({u_expr});
                uint _up = metal::simd_shuffle(_u, ushort(prev_lane));
                ulong _ro = row_base + ulong(kb * 256u + {t_idx * 16}u + local_c0);
                out[_ro + 0ul] = static_cast<T>(float(tg_lut[((_up & 0x1FFu) << 3) | (_u >> 21)]) * alpha);
                out[_ro + 1ul] = static_cast<T>(float(tg_lut[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)]) * alpha);
                out[_ro + 2ul] = static_cast<T>(float(tg_lut[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)]) * alpha);
                out[_ro + 3ul] = static_cast<T>(float(tg_lut[(_u >> 12) & 0xFFFu]) * alpha);
                out[_ro + 4ul] = static_cast<T>(float(tg_lut[(_u >>  9) & 0xFFFu]) * alpha);
                out[_ro + 5ul] = static_cast<T>(float(tg_lut[(_u >>  6) & 0xFFFu]) * alpha);
                out[_ro + 6ul] = static_cast<T>(float(tg_lut[(_u >>  3) & 0xFFFu]) * alpha);
                out[_ro + 7ul] = static_cast<T>(float(tg_lut[ _u        & 0xFFFu]) * alpha);
            }}"""
        body = f"""
            const device uint4* p4 = reinterpret_cast<const device uint4*>(soa) + (ulong(blk_idx) * 3ul) * 32ul + ulong(lane);
            uint4 c0 = p4[0];
            uint4 c1 = p4[32];
            uint4 c2 = p4[64];
            {_emit("c0.x >> 8", 0)}
            {_emit("((c0.x & 0xFFu) << 16) | (c0.y >> 16)", 1)}
            {_emit("((c0.y & 0xFFFFu) << 8) | (c0.z >> 24)", 2)}
            {_emit("c0.z & 0xFFFFFFu", 3)}
            {_emit("c0.w >> 8", 4)}
            {_emit("((c0.w & 0xFFu) << 16) | (c1.x >> 16)", 5)}
            {_emit("((c1.x & 0xFFFFu) << 8) | (c1.y >> 24)", 6)}
            {_emit("c1.y & 0xFFFFFFu", 7)}
            {_emit("c1.z >> 8", 8)}
            {_emit("((c1.z & 0xFFu) << 16) | (c1.w >> 16)", 9)}
            {_emit("((c1.w & 0xFFFFu) << 8) | (c2.x >> 24)", 10)}
            {_emit("c2.x & 0xFFFFFFu", 11)}
            {_emit("c2.y >> 8", 12)}
            {_emit("((c2.y & 0xFFu) << 16) | (c2.z >> 16)", 13)}
            {_emit("((c2.z & 0xFFFFu) << 8) | (c2.w >> 24)", 14)}
            {_emit("c2.w & 0xFFFFFFu", 15)}
        """

    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint prev_lane = (lane + 31u) & 31u;
        uint c_idx = threadgroup_position_in_grid.y;
        uint mt_total = uint(soa_shape[1]);
        uint kb_total = uint(soa_shape[2]);
        uint total_blks = mt_total * kb_total;
        uint local_blk = threadgroup_position_in_grid.x * {num_sg}u + sg;

        uint e_idx = uint(expert_ids[c_idx]);
        uint cid = uint(cids[e_idx]);
        threadgroup uint4 tg_u4[512]; // 8 KB
        threadgroup half* tg_lut = reinterpret_cast<threadgroup half*>(tg_u4);
        const device uint4* s4 = reinterpret_cast<const device uint4*>(luts + ulong(cid) * 4096ul);
        for (uint idx = tid; idx < 512u; idx += {n_threads}u) tg_u4[idx] = s4[idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (local_blk >= total_blks) return;
        uint m_tile = local_blk / kb_total;
        uint kb = local_blk - m_tile * kb_total;

        uint m_rows = mt_total * 16u;
        uint n_cols = kb_total * 256u;
        uint local_r = lane >> 1;
        uint local_c0 = (lane & 1u) << 3;
        uint row = m_tile * 16u + local_r;
        float alpha = float(alphas[ulong(e_idx) * ulong(m_rows) + ulong(row)]);

        ulong blk_idx = (ulong(e_idx) * ulong(mt_total) + ulong(m_tile)) * ulong(kb_total) + ulong(kb);
        ulong row_base = (ulong(c_idx) * ulong(m_rows) + ulong(row)) * ulong(n_cols);
        {body}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_unpack_soa_exp_batch_{bpw_int}_tg8k_sg{num_sg}",
        input_names=["soa", "luts", "alphas", "cids", "expert_ids"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def unpack_soa_experts_batch_to_dense_mlx(
    soa: mx.array,
    luts: mx.array,
    alphas: mx.array,
    cids: mx.array,
    expert_ids: mx.array,
    m: int,
    n: int,
    bpw: float,
    out_dtype: mx.Dtype = mx.bfloat16,
    use_tg8k: Optional[bool] = None,
) -> mx.array:
    """Batch-unpack `C` active experts from `[E, mt, kb, 2/3, 32, 4]` SoA -> `[C, m, n]` scaled BF16."""
    C = int(expert_ids.shape[0])
    mt = m // 16
    kb_total = n // 256
    bpw_int = int(round(float(bpw) * 100))
    if _use_unpack_tg8k(use_tg8k):
        num_sg = 4
        total_blks = mt * kb_total
        n_tg_x = (total_blks + num_sg - 1) // num_sg
        k = _get_unpack_soa_experts_batch_tg8k_kernel(bpw_int, num_sg)
        return k(
            inputs=[soa, luts, alphas, cids, expert_ids.astype(mx.uint16)],
            template=[("T", out_dtype)],
            grid=(n_tg_x * num_sg * 32, C, 1),
            threadgroup=(num_sg * 32, 1, 1),
            output_shapes=[(C, m, n)],
            output_dtypes=[out_dtype],
        )[0]
    k = _get_unpack_soa_experts_batch_kernel(bpw_int)
    return k(
        inputs=[soa, luts, alphas, cids, expert_ids.astype(mx.uint16)],
        template=[("T", out_dtype)],
        grid=(mt * kb_total * 32, C, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(C, m, n)],
        output_dtypes=[out_dtype],
    )[0]


# ==============================================================================
# 3. Zero-Bloat Lane-Disjoint Coalesced SoA Repackers (Rung 1)
# ==============================================================================
# For a matrix of shape (M, N) with tile16x16 blocks:
#   mt_total = M // 16, kt_total = N // 16
# Each K-group of 16 tiles (covering K = 256 = 16 tiles of 16 cols) has 16 tiles for a given m_tile!
# Wait: for 2.00 bpw, each tile has 32 lanes x 16 bits = 64 B.
#   Across 8 consecutive K-tiles (covering 128 cols), each lane owns 8 x 16 bits = 128 bits = 1 x uint4!
#   Across 16 consecutive K-tiles (covering 256 cols), each lane owns 16 x 16 bits = 256 bits = 2 x uint4!
# For 3.00 bpw, each tile has 32 lanes x 24 bits = 96 B.
#   Across 16 consecutive K-tiles (covering 256 cols), each lane owns 16 x 24 bits = 384 bits = 3 x uint4!
# So for BOTH 2.00 and 3.00 bpw, a K-superblock of 256 columns (16 K-tiles) packs into:
#   - 2.00 bpw: [mt, kt//16, 2, 32, 4] uint32  (each lane reads 2 coalesced uint4s = 32 B -> 1.000x size!)
#   - 3.00 bpw: [mt, kt//16, 3, 32, 4] uint32  (each lane reads 3 coalesced uint4s = 48 B -> 1.000x size!)
# Every quantized Qwen4 matrix has N >= 256 and N % 256 == 0 (256, 512, 2048, 4096, 8192)!
# Exact 1.000x storage (ZERO bytes bloat) and 100% coalesced 128-bit uint4 transactions!


@functools.lru_cache(maxsize=None)
def _get_repack_200_lane_soa_kernel():
    """Repack (mt * kt, 64) uint8 -> (mt, kt//16, 2, 32, 4) uint32 (zero bloat, 100% coalesced uint4)."""
    source = r"""
        uint lane = thread_position_in_threadgroup.x; // 0..31
        uint blk_idx = threadgroup_position_in_grid.x; // 0 .. mt*(kt/16)-1
        uint kt_16 = uint(KT_16);
        uint mt_idx = blk_idx / kt_16;
        uint kb_idx = blk_idx - mt_idx * kt_16;
        uint kt = kt_16 * 16u;

        // 16 K-tiles per superblock -> 16 x u16 = 8 x u32 = 2 x uint4 per lane
        uint w[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint p = 0u; p < 8u; ++p) {
            uint seq0 = mt_idx * kt + kb_idx * 16u + (p * 2u);
            uint seq1 = seq0 + 1u;
            ulong b0 = ulong(seq0) * 64ul + ulong(lane) * 2ul;
            ulong b1 = ulong(seq1) * 64ul + ulong(lane) * 2ul;
            uint u0 = (uint(packed[b0]) << 8) | uint(packed[b0 + 1ul]);
            uint u1 = (uint(packed[b1]) << 8) | uint(packed[b1 + 1ul]);
            w[p] = (u0 << 16) | u1;
        }
        // Write 2 coalesced uint4 chunks: chunk 0 = w[0..3], chunk 1 = w[4..7]
        ulong obase0 = ((ulong(blk_idx) * 2ul + 0ul) * 32ul + ulong(lane)) * 4ul;
        ulong obase1 = ((ulong(blk_idx) * 2ul + 1ul) * 32ul + ulong(lane)) * 4ul;
        out[obase0 + 0ul] = w[0]; out[obase0 + 1ul] = w[1]; out[obase0 + 2ul] = w[2]; out[obase0 + 3ul] = w[3];
        out[obase1 + 0ul] = w[4]; out[obase1 + 1ul] = w[5]; out[obase1 + 2ul] = w[6]; out[obase1 + 3ul] = w[7];
    """
    return mx.fast.metal_kernel(
        name="qwen4_repack_200_lane_soa",
        input_names=["packed"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_repack_300_lane_soa_kernel():
    """Repack (mt * kt, 96) uint8 -> (mt, kt//16, 3, 32, 4) uint32 (zero bloat, 100% coalesced uint4)."""
    source = r"""
        uint lane = thread_position_in_threadgroup.x; // 0..31
        uint blk_idx = threadgroup_position_in_grid.x; // 0 .. mt*(kt/16)-1
        uint kt_16 = uint(KT_16);
        uint mt_idx = blk_idx / kt_16;
        uint kb_idx = blk_idx - mt_idx * kt_16;
        uint kt = kt_16 * 16u;

        // 16 K-tiles per superblock -> 4 groups of 4 tiles (4 x 24 bits = 96 bits = 3 x uint32)
        // Total = 12 x uint32 = 3 x uint4 per lane!
        uint w[12];
        MLX_MTL_PRAGMA_UNROLL
        for (uint g = 0u; g < 4u; ++g) {
            uint u[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint t = 0u; t < 4u; ++t) {
                uint seq = mt_idx * kt + kb_idx * 16u + g * 4u + t;
                ulong b = ulong(seq) * 96ul + ulong(lane) * 3ul;
                u[t] = (uint(packed[b]) << 16) | (uint(packed[b + 1ul]) << 8) | uint(packed[b + 2ul]);
            }
            // Pack 4 x 24-bit values into 3 x 32-bit words cleanly:
            //   w0 = (u0 << 8) | (u1 >> 16)
            //   w1 = (u1 << 16) | (u2 >> 8)
            //   w2 = (u2 << 24) | u3
            w[g * 3u + 0u] = (u[0] << 8) | (u[1] >> 16);
            w[g * 3u + 1u] = (u[1] << 16) | (u[2] >> 8);
            w[g * 3u + 2u] = (u[2] << 24) | u[3];
        }
        ulong obase0 = ((ulong(blk_idx) * 3ul + 0ul) * 32ul + ulong(lane)) * 4ul;
        ulong obase1 = ((ulong(blk_idx) * 3ul + 1ul) * 32ul + ulong(lane)) * 4ul;
        ulong obase2 = ((ulong(blk_idx) * 3ul + 2ul) * 32ul + ulong(lane)) * 4ul;
        out[obase0 + 0ul] = w[0]; out[obase0 + 1ul] = w[1]; out[obase0 + 2ul] = w[2];  out[obase0 + 3ul] = w[3];
        out[obase1 + 0ul] = w[4]; out[obase1 + 1ul] = w[5]; out[obase1 + 2ul] = w[6];  out[obase1 + 3ul] = w[7];
        out[obase2 + 0ul] = w[8]; out[obase2 + 1ul] = w[9]; out[obase2 + 2ul] = w[10]; out[obase2 + 3ul] = w[11];
    """
    return mx.fast.metal_kernel(
        name="qwen4_repack_300_lane_soa",
        input_names=["packed"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def repack_lane_soa_mlx(packed: mx.array, m: int, n: int, bpw: float) -> mx.array:
    """Zero-bloat GPU repack of single or batched `(..., mt*kt, 64/96)` uint8 -> `(..., mt, kt//16, 2/3, 32, 4)` uint32."""
    assert m % 16 == 0 and n % 256 == 0, f"Expected m%16==0 and n%256==0, got ({m}, {n})"
    mt = m // 16
    kt_16 = n // 256
    bpw_int = int(round(float(bpw) * 100))

    if packed.ndim == 2:
        k = _get_repack_200_lane_soa_kernel() if bpw_int == 200 else _get_repack_300_lane_soa_kernel()
        n_chunks = 2 if bpw_int == 200 else 3
        return k(
            inputs=[packed],
            template=[("KT_16", kt_16)],
            grid=(mt * kt_16 * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(mt, kt_16, n_chunks, 32, 4)],
            output_dtypes=[mx.uint32],
        )[0]
    elif packed.ndim == 3:
        # Batched experts: (E, mt*kt, bpb) -> flatten E*mt as mt_all!
        E = int(packed.shape[0])
        flat = packed.reshape(E * mt * (n // 16), int(packed.shape[2]))
        out = repack_lane_soa_mlx(flat, E * m, n, bpw)
        n_chunks = 2 if bpw_int == 200 else 3
        return out.reshape(E, mt, kt_16, n_chunks, 32, 4)
    raise ValueError(f"Expected 2D or 3D packed tensor, got shape {packed.shape}")


# ==============================================================================
# 4. Sparse 2.00 bpw Row256 Embedding Lookup (512 B/token at d=2048)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_embed_lookup_200_kernel():
    """Gather & decode 2.00 bpw row256 embed_tokens for token_ids -> FP32 (N_tok, d)."""
    source = r"""
        uint lane = thread_position_in_threadgroup.x; // 0..31 (8 weights per lane)
        uint blk_in_row = threadgroup_position_in_grid.x;
        uint tok_idx = threadgroup_position_in_grid.y;
        uint d = uint(HIDDEN_DIM);
        uint blocks_per_row = d >> 8;

        uint tid = uint(token_ids[tok_idx]);
        ulong obase = ulong(tok_idx) * ulong(d) + ulong(blk_in_row) * 256ul + ulong(lane) * 8ul;
        uint vocab = uint(row_alpha_shape[0]);
        if (tid >= vocab) {
            out[obase + 0ul] = 0.0f;
            out[obase + 1ul] = 0.0f;
            out[obase + 2ul] = 0.0f;
            out[obase + 3ul] = 0.0f;
            out[obase + 4ul] = 0.0f;
            out[obase + 5ul] = 0.0f;
            out[obase + 6ul] = 0.0f;
            out[obase + 7ul] = 0.0f;
            return;
        }
        uint seq_idx = tid * blocks_per_row + blk_in_row;
        float alpha = float(row_alpha[tid]);

        ulong base = ulong(seq_idx) * 64ul + ulong(lane) * 2ul;
        uint u16 = (uint(packed[base]) << 8) | uint(packed[base + 1ul]);
        uint u16_prev = metal::simd_shuffle(u16, ushort((lane + 31u) & 31u));
        uint w26 = ((u16_prev & 0x3FFu) << 16) | u16;

        out[obase + 0ul] = float(lut[(w26 >> 14) & 0xFFFu]) * alpha;
        out[obase + 1ul] = float(lut[(w26 >> 12) & 0xFFFu]) * alpha;
        out[obase + 2ul] = float(lut[(w26 >> 10) & 0xFFFu]) * alpha;
        out[obase + 3ul] = float(lut[(w26 >>  8) & 0xFFFu]) * alpha;
        out[obase + 4ul] = float(lut[(w26 >>  6) & 0xFFFu]) * alpha;
        out[obase + 5ul] = float(lut[(w26 >>  4) & 0xFFFu]) * alpha;
        out[obase + 6ul] = float(lut[(w26 >>  2) & 0xFFFu]) * alpha;
        out[obase + 7ul] = float(lut[ w26        & 0xFFFu]) * alpha;
    """
    return mx.fast.metal_kernel(
        name="qwen4_embed_lookup_200",
        input_names=["packed", "lut", "row_alpha", "token_ids"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def embed_lookup_cquant_200_mlx(
    packed: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    token_ids: mx.array,
    hidden_size: int = 2048,
) -> mx.array:
    """Sparse 2.00 bpw row256 embedding lookup returning rotated FP32 `(*S, hidden_size)`."""
    orig_shape = token_ids.shape
    flat_ids = token_ids.reshape(-1).astype(mx.uint32)
    n_tok = int(flat_ids.shape[0])
    blocks_per_row = hidden_size // 256
    lut_h = lut if lut.dtype == mx.float16 else lut.astype(mx.float16)
    ra_h = row_alpha if row_alpha.dtype == mx.float16 else row_alpha.astype(mx.float16)
    k = _get_embed_lookup_200_kernel()
    out = k(
        inputs=[packed, lut_h, ra_h, flat_ids],
        template=[("HIDDEN_DIM", hidden_size)],
        grid=(blocks_per_row * 32, n_tok, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(n_tok, hidden_size)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(*orig_shape, hidden_size)


# ==============================================================================
# 5. Zero-Copy Metal Q4_0 Layer-2 Engram Gather + Dequant (160M x 128)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_q4_0_engram_gather_kernel():
    """Gather & dequant Q4_0 rows `(V, 4, 16) uint8 + (V, 4) fp16` for arbitrary `indices`."""
    source = r"""
        // 64 threads per row: 4 groups x 16 bytes -> each thread decodes 2 weights (128 weights total)!
        uint tid = thread_position_in_threadgroup.x; // 0..63
        uint row_idx = threadgroup_position_in_grid.x;
        uint g = tid >> 4;        // 0..3
        uint b = tid & 15u;       // 0..15

        ulong src_row = ulong(indices[row_idx]);
        uint8_t byte_val = q_packed[src_row * 64ul + ulong(tid)];
        float sc = float(scales[src_row * 4ul + ulong(g)]);

        float lo = (float(byte_val & 0x0Fu) - 8.0f) * sc;
        float hi = (float(byte_val >> 4) - 8.0f) * sc;

        ulong out_base = ulong(row_idx) * 128ul + ulong(g) * 32ul + ulong(b) * 2ul;
        out[out_base + 0ul] = static_cast<T>(lo);
        out[out_base + 1ul] = static_cast<T>(hi);
    """
    return mx.fast.metal_kernel(
        name="qwen4_q4_0_engram_gather",
        input_names=["q_packed", "scales", "indices"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def q4_0_engram_gather_mlx(
    q_packed: mx.array,
    scales: mx.array,
    indices: mx.array,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Gather & dequantize Q4_0 Engram rows on Metal GPU (`(*S,) -> (*S, 128)`)."""
    orig_shape = indices.shape
    flat_idx = indices.reshape(-1).astype(mx.uint32)
    n_rows = int(flat_idx.shape[0])
    k = _get_q4_0_engram_gather_kernel()
    out = k(
        inputs=[q_packed, scales, flat_idx],
        template=[("T", out_dtype)],
        grid=(n_rows * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(n_rows, 128)],
        output_dtypes=[out_dtype],
    )[0]
    return out.reshape(*orig_shape, 128)
