"""Block-H64 TurboQuant 4-bit KV cache (`TQ4VisitKVCache`) and fused Metal kernels for Inkling-2-Mini.

Compresses Inkling-2-Mini's 8 global attention visits (`L5, 3xL11, 3xL17, L23`, `n_kv=8, head_dim=128`)
directly in unified Metal RAM while matching exact Inkling-2-Mini attention semantics:

  - Reuses the verified Block-H64 TurboQuant 4-bit primitives (`_TQ4_HEADER`, `tq4_pack`, `tq4_unpack`)
    from `coastline_mlx.qwen4.tq4` with zero duplicated Lloyd-Max centroids, thresholds, Rademacher
    sign hash, or 64-dim orthonormal Walsh-Hadamard transform (`H_64`).
  - Compression vs FP16 `VisitKVCache` (512 B/head/tok for K+V):
      * Default (`use_qjl=False`): 64 B codes + 4 B fp16 scales per K/V head = 136 B/head/tok
        (`3.765x` smaller, `0.2656x` FP16).
      * Optional 1-bit QJL key residual (`use_qjl=True`): adds 16 B sign bits + 4 B fp16 norms on K
        = 156 B/head/tok (`3.282x` smaller, `0.3047x` FP16), yielding a structured lower-variance
        residual inner-product correction.
  - `TQ4VisitKVCache.decode_attention`: Fused Shared-KV (`GQA=3`) Split-K (`BS=256, SG=8`)
    Hadamard-domain Metal decode kernel reading packed 4-bit buffers directly (zero full-context FP16
    dequant), with exact causal masking, on-the-fly L2-clipped + log-scaled 1024-band `rel_proj_t`
    bias, per-query zero-value `sinks`, `sigmoid(g_lin)` output gate (`[B, 3072]` bf16), and exact
    `B=1 == B=6` bit-identity across the 256-key Split-K boundary.
    When `COASTLINE_INKLING_TQ4_V2` is active (default `auto` -> `1` on Apple G13), runs the
    pre-rotated query preparation kernel (`tq4_prepare_queries`) ONCE per `(B, 24)` heads, splits
    the Split-K scan into a zero-branch historical-only fast loop (`dist >= rel_extent`) and a
    relative-band loop (`0 <= dist < rel_extent`), and shares decoded K/V vectors across multi-query
    verify tiles (`BQ = 2..3` for `B = 2..7`, strictly `< 15 KB` TG SRAM) with 0.0 bit-identity vs
    the legacy kernel.
  - `TQ4VisitKVCache.prefill_attention`: Fused Hadamard-domain `simdgroup_matrix` Flash Prefill
    kernel reading packed 4-bit buffers directly into `BK=16` threadgroup tiles (zero full-context
    FP16 dequant, O(T) temporary memory), with exact causal masking, 1024-band `rel_logits`, and
    per-query zero-value `sinks` (`[T, 3072]` bf16 pre-gate, matching `flash_prefill_gqa_rel_sink`).
  - O(1) zero-COW rollback (`offset` rewind + overwrite) and `WarmDiskCache` persistence
    (`to_disk_arrays` / `from_disk_arrays`).
"""

from __future__ import annotations

import functools
import os
from typing import Dict, List, Optional, Tuple

import mlx.core as mx

from coastline_mlx._device import resolve_g13_bool_flag
from coastline_mlx.qwen4.tq4 import (
    _TQ4_HEADER,
    tq4_pack,
    tq4_unpack,
)

__all__ = [
    "TQ4VisitKVCache",
    "tq4_pack",
    "tq4_unpack",
    "tq4_pack_k_qjl",
    "tq4_prepare_queries",
    "tq4_inkling_decode",
    "tq4_inkling_decode_v2",
    "tq4_inkling_prefill",
]


# ==============================================================================
# Shared Metal Headers (Reusing Exact Qwen4 TQ4 Centroids / Sign Hash / FWHT-64)
# ==============================================================================

_TQ4_INKLING_HEADER = (
    _TQ4_HEADER
    + r"""
// Independent deterministic Rademacher sign hash for optional 1-bit QJL residual projection.
inline float tq4_qjl_sign(uint idx) {
  return tq4_sign(idx ^ 0x5A3C96E1u);
}
"""
)

_TQ4_FLASH_HEADER = "#include <metal_simdgroup_matrix>\n" + _TQ4_INKLING_HEADER

_TQ4_SPLITK_BS = 256
_TQ4_SPLITK_SG = 8


def _resolve_tq4_fast_flag() -> bool:
    """Resolve `COASTLINE_TQ4_FAST` (default `'0'` on M1 Pro G13 where baseline TQ4 beats TK=4 prefetch; set `'1'` to opt in)."""
    raw = os.environ.get("COASTLINE_TQ4_FAST")
    if raw is None:
        return False
    norm = raw.strip().lower()
    if norm in ("", "auto", "0", "false", "no", "off"):
        return False
    if norm in ("1", "true", "yes", "on"):
        return True
    raise ValueError(
        f"Invalid COASTLINE_TQ4_FAST={raw!r}; expected auto, 1/0, true/false, yes/no, or on/off."
    )


def _resolve_tq4_v2_flag() -> bool:
    """Resolve `COASTLINE_INKLING_TQ4_V2` (`auto` -> `1` on Apple G13, `0` = legacy kernel for A/B)."""
    return resolve_g13_bool_flag("COASTLINE_INKLING_TQ4_V2", default_on_g13=True)


# ==============================================================================
# 1. Optional Fused Block-H64 TQ4 + 1-Bit QJL Key Pack Kernel
# ==============================================================================

_TQ4_PACK_K_QJL_SRC = r"""
  const uint blk_id = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint total_blks = uint(params[0]);
  const uint blks_per_vec = uint(params[1]);
  const uint blk_offset = uint(params[2]);
  if (blk_id >= total_blks) return;

  // Step 1: Identical Block-H64 PolarQuant pack as coastline_mlx.qwen4.tq4.tq4_pack.
  const size_t base = size_t(blk_id) * 64u + size_t(lane) * 2u;
  float a = float(x[base]);
  float b = float(x[base + 1u]);
  const float ss = metal::simd_sum(a * a + b * b);
  const float sigma = metal::sqrt(ss / 64.0f) + 1e-8f;
  const half s_f16 = half(sigma);
  const float sf = float(s_f16);
  const float inv_s = 1.0f / metal::max(sf, 1e-6f);

  const uint local_blk = (blk_id % blks_per_vec) + blk_offset;
  const uint g0 = local_blk * 64u + lane * 2u;
  a = a * inv_s * tq4_sign(g0);
  b = b * inv_s * tq4_sign(g0 + 1u);
  tq4_fwht64(a, b, lane);

  const uint8_t c0 = tq4_quantize(a);
  const uint8_t c1 = tq4_quantize(b);
  codes[size_t(blk_id) * 32u + size_t(lane)] = uint8_t(c0 | (c1 << 4));
  if (lane == 0u) scales[size_t(blk_id)] = s_f16;

  // Step 2: 1-bit QJL residual projection in rotated domain: Q_2 = H_64 * D_qjl.
  float ra = (a - kTq4Centroids[c0]) * sf;
  float rb = (b - kTq4Centroids[c1]) * sf;
  const float r_norm = metal::sqrt(metal::simd_sum(ra * ra + rb * rb));

  ra *= tq4_qjl_sign(g0);
  rb *= tq4_qjl_sign(g0 + 1u);
  tq4_fwht64(ra, rb, lane);

  uint mask_a = (ra >= 0.0f) ? (1u << lane) : 0u;
  uint mask_b = (rb >= 0.0f) ? (1u << lane) : 0u;
  for (ushort s = 1u; s <= 16u; s <<= 1) {
    mask_a |= metal::simd_shuffle_xor(mask_a, s);
    mask_b |= metal::simd_shuffle_xor(mask_b, s);
  }
  if (lane == 0u) {
    qjl_bits[size_t(blk_id) * 2u + 0u] = mask_a;
    qjl_bits[size_t(blk_id) * 2u + 1u] = mask_b;
    // Pre-multiply sqrt(pi / 2) / sqrt(64) = 0.1566642672f into the stored residual norm.
    qjl_norms[size_t(blk_id)] = half(r_norm * 0.1566642672f);
  }
"""


@functools.lru_cache(maxsize=None)
def _get_tq4_pack_k_qjl_kernel():
    return mx.fast.metal_kernel(
        name="inkling2_tq4_pack_k_qjl",
        input_names=["x", "params"],
        output_names=["codes", "scales", "qjl_bits", "qjl_norms"],
        source=_TQ4_PACK_K_QJL_SRC,
        header=_TQ4_INKLING_HEADER,
        ensure_row_contiguous=True,
    )


def tq4_pack_k_qjl(
    x: mx.array,
    block_offset: int = 0,
) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    """Pack `[..., D]` (`D % 64 == 0`, BF16/FP16/FP32) into TQ4 + 1-bit QJL `(codes, scales, qjl_bits, qjl_norms)`.

    Produces bit-identical `(codes, scales)` to `tq4_pack`, plus 1-bit QJL residual sign bits
    (`[..., D // 32]` uint32) and pre-scaled residual norms (`[..., D // 64]` float16).
    """
    if x.ndim == 0:
        raise ValueError("tq4_pack_k_qjl expects at least a 1D tensor")
    d = int(x.shape[-1])
    if d <= 0 or d % 64 != 0:
        raise ValueError(f"tq4_pack_k_qjl requires last dim > 0 and divisible by 64, got {d}")
    if x.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        raise ValueError(f"tq4_pack_k_qjl expects BF16/FP16/FP32 input, got {x.dtype}")
    blk_off = int(block_offset)
    if blk_off < 0:
        raise ValueError(f"tq4_pack_k_qjl requires block_offset >= 0, got {blk_off}")

    x = mx.contiguous(x)
    blks_per_vec = d // 64
    total_blks = int(x.size) // 64
    lead_shape = tuple(int(s) for s in x.shape[:-1])
    code_shape = (*lead_shape, d // 2)
    scale_shape = (*lead_shape, blks_per_vec)
    bits_shape = (*lead_shape, d // 32)

    if total_blks == 0:
        return (
            mx.zeros(code_shape, dtype=mx.uint8),
            mx.zeros(scale_shape, dtype=mx.float16),
            mx.zeros(bits_shape, dtype=mx.uint32),
            mx.zeros(scale_shape, dtype=mx.float16),
        )

    params = mx.array([total_blks, blks_per_vec, blk_off], dtype=mx.int32)
    n_tgs = max(1, (total_blks + 3) // 4)
    k = _get_tq4_pack_k_qjl_kernel()
    codes, scales, qjl_bits, qjl_norms = k(
        inputs=[x, params],
        output_shapes=[code_shape, scale_shape, bits_shape, scale_shape],
        output_dtypes=[mx.uint8, mx.float16, mx.uint32, mx.float16],
        grid=(32, n_tgs * 4, 1),
        threadgroup=(32, 4, 1),
    )
    return codes, scales, qjl_bits, qjl_norms


# ==============================================================================
# 2. Fused Shared-KV Split-K Hadamard-Domain GQA Decode Kernels (B = 1..7)
# ==============================================================================


def _tq4_decode_body(single_block: bool, use_qjl: bool) -> str:
    """Shared-KV (GQA=3: 24Q / 8KV) Hadamard-domain TQ4 decode body with on-the-fly dot16 rel bias."""
    if single_block:
        blk_hdr = """
        const uint kv_head = threadgroup_position_in_grid.x; // 0..7
        const uint t_idx = threadgroup_position_in_grid.y;   // 0..B-1
        const int start = 0;
        """
        end_expr = "max_ki"
        epilogue = f"""
        if (sg < 6u) {{
            const uint gh = sg >> 1;      // 0..2
            const uint b = sg & 1u;       // 0..1
            const uint g0 = b * 64u + lane * 2u;
            float M0 = -INFINITY;
            for (uint s = 0u; s < {_TQ4_SPLITK_SG}u; ++s) {{
                if (tl[s][gh] > 0.0f) M0 = max(M0, tm[s][gh]);
            }}
            float L0 = 0.0f, Aa = 0.0f, Ab = 0.0f;
            for (uint s = 0u; s < {_TQ4_SPLITK_SG}u; ++s) {{
                if (tl[s][gh] > 0.0f) {{
                    const float w = metal::exp(tm[s][gh] - M0);
                    L0 = metal::fma(tl[s][gh], w, L0);
                    Aa = metal::fma(ta[s][gh][g0],      w, Aa);
                    Ab = metal::fma(ta[s][gh][g0 + 1u], w, Ab);
                }}
            }}
            const uint head = h0 + gh;
            const float sink = sinks[ulong(t_idx) * 24ul + ulong(head)];
            const float M = (L0 > 0.0f) ? max(sink, M0) : sink;
            float L = metal::exp(sink - M);
            float ga = 0.0f;
            float gb = 0.0f;
            if (L0 > 0.0f) {{
                const float w = metal::exp(M0 - M);
                L  = metal::fma(L0, w, L);
                ga = metal::fma(Aa, w, ga);
                gb = metal::fma(Ab, w, gb);
            }}
            const float inv_l = 1.0f / L;
            ga *= inv_l;
            gb *= inv_l;
            tq4_fwht64(ga, gb, lane);
            const float va = float(bfloat16_t(ga * tq4_sign(g0)));
            const float vb = float(bfloat16_t(gb * tq4_sign(g0 + 1u)));
            const ulong g_off = ulong(t_idx) * 3072ul + ulong(head) * 128ul + ulong(g0);
            const float sig_a = 1.0f / (1.0f + metal::exp(-float(gate[g_off])));
            const float sig_b = 1.0f / (1.0f + metal::exp(-float(gate[g_off + 1u])));
            out[g_off]      = bfloat16_t(va * sig_a);
            out[g_off + 1u] = bfloat16_t(vb * sig_b);
        }}
        """
    else:
        blk_hdr = f"""
        const uint blk = threadgroup_position_in_grid.x;
        const uint kv_head = threadgroup_position_in_grid.y; // 0..7
        const uint t_idx = threadgroup_position_in_grid.z;   // 0..B-1
        const int start = int(blk) * {_TQ4_SPLITK_BS};
        """
        end_expr = f"min(start + {_TQ4_SPLITK_BS}, max_ki)"
        epilogue = f"""
        const uint nblocks = threadgroups_per_grid.x;
        for (uint c = tid; c < 384u; c += {_TQ4_SPLITK_SG * 32}u) {{
            const uint gh = c >> 7;
            const uint d = c & 127u;
            float M0 = -INFINITY;
            for (uint s = 0u; s < {_TQ4_SPLITK_SG}u; ++s) {{
                if (tl[s][gh] > 0.0f) M0 = max(M0, tm[s][gh]);
            }}
            float L0 = 0.0f, A0 = 0.0f;
            for (uint s = 0u; s < {_TQ4_SPLITK_SG}u; ++s) {{
                if (tl[s][gh] > 0.0f) {{
                    const float w = metal::exp(tm[s][gh] - M0);
                    L0 = metal::fma(tl[s][gh], w, L0);
                    A0 = metal::fma(ta[s][gh][d], w, A0);
                }}
            }}
            const ulong row = (ulong(t_idx) * ulong(nblocks) + ulong(blk)) * 24ul + ulong(h0 + gh);
            part_acc[row * 128ul + ulong(d)] = A0;
            if (d == 0u) {{
                part_max[row] = M0;
                part_sum[row] = L0;
            }}
        }}
        """

    if use_qjl:
        qjl_q_prep = """
        const float qsg0a = tq4_qjl_sign(g0_0);
        const float qsg0b = tq4_qjl_sign(g0_0 + 1u);
        const float qsg1a = tq4_qjl_sign(g0_1);
        const float qsg1b = tq4_qjl_sign(g0_1 + 1u);

        float j0a0 = q0a0 * qsg0a, j0b0 = q0b0 * qsg0b;
        float j0a1 = q0a1 * qsg1a, j0b1 = q0b1 * qsg1b;
        tq4_fwht64(j0a0, j0b0, lane);
        tq4_fwht64(j0a1, j0b1, lane);

        float j1a0 = q1a0 * qsg0a, j1b0 = q1b0 * qsg0b;
        float j1a1 = q1a1 * qsg1a, j1b1 = q1b1 * qsg1b;
        tq4_fwht64(j1a0, j1b0, lane);
        tq4_fwht64(j1a1, j1b1, lane);

        float j2a0 = q2a0 * qsg0a, j2b0 = q2b0 * qsg0b;
        float j2a1 = q2a1 * qsg1a, j2b1 = q2b1 * qsg1b;
        tq4_fwht64(j2a0, j2b0, lane);
        tq4_fwht64(j2a1, j2b1, lane);
        """
        qjl_inner = """
            const ulong qb_off = (ulong(ki) * 8ul + ulong(kv_head)) * 4ul;
            const uint m0a = k_qjl_bits[qb_off + 0ul];
            const uint m0b = k_qjl_bits[qb_off + 1ul];
            const uint m1a = k_qjl_bits[qb_off + 2ul];
            const uint m1b = k_qjl_bits[qb_off + 3ul];
            const float gq0 = float(k_qjl_norms[ks_off]);
            const float gq1 = float(k_qjl_norms[ks_off + 1ul]);
            const float s0a = ((m0a >> lane) & 1u) ? gq0 : -gq0;
            const float s0b = ((m0b >> lane) & 1u) ? gq0 : -gq0;
            const float s1a = ((m1a >> lane) & 1u) ? gq1 : -gq1;
            const float s1b = ((m1b >> lane) & 1u) ? gq1 : -gq1;
            p0 += j0a0 * s0a + j0b0 * s0b + j0a1 * s1a + j0b1 * s1b;
            p1 += j1a0 * s0a + j1b0 * s0b + j1a1 * s1a + j1b1 * s1b;
            p2 += j2a0 * s0a + j2b0 * s0b + j2a1 * s1a + j2b1 * s1b;
        """
    else:
        qjl_q_prep = ""
        qjl_inner = ""

    return f"""
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = thread_position_in_threadgroup.x;

        threadgroup float cb[16];
        threadgroup float tm[{_TQ4_SPLITK_SG}][3];
        threadgroup float tl[{_TQ4_SPLITK_SG}][3];
        threadgroup float ta[{_TQ4_SPLITK_SG}][3][128];
        if (tid < 16u) cb[tid] = kTq4Centroids[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int n_valid = meta[0];
        const int k_start_abs = meta[3];
        {blk_hdr}
        const int q_abs = meta[2] + int(t_idx);
        const int max_ki = max(0, min(n_valid, q_abs - k_start_abs + 1));
        const int end = {end_expr};
        const int rel_ext = int(rel_proj_t_shape[0]);
        const uint h0 = kv_head * 3u;

        // Exact Inkling global L2-clipped + log-scaled relative-position query r[3, 16] in lanes 0..15.
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
        if (lane < 16u) {{
            const ulong r_base = (ulong(t_idx) * 24ul + ulong(h0)) * 16ul + ulong(lane);
            const ulong s_base = ulong(h0) * 16ul + ulong(lane);
            r0 = float(r_raw[r_base])        * rel_scale[s_base];
            r1 = float(r_raw[r_base + 16ul]) * rel_scale[s_base + 16ul];
            r2 = float(r_raw[r_base + 32ul]) * rel_scale[s_base + 32ul];
        }}
        const float f0 = min(8.0f / (metal::sqrt(metal::simd_sum(r0 * r0)) + 1e-6f), 1.0f);
        const float f1 = min(8.0f / (metal::sqrt(metal::simd_sum(r1 * r1)) + 1e-6f), 1.0f);
        const float f2 = min(8.0f / (metal::sqrt(metal::simd_sum(r2 * r2)) + 1e-6f), 1.0f);
        if (lane < 16u) {{
            r0 = float(bfloat16_t(r0 * f0));
            r1 = float(bfloat16_t(r1 * f1));
            r2 = float(bfloat16_t(r2 * f2));
            const float pos_f = float(q_abs) + 1.0f;
            const float tau = 1.0f + 0.1f * metal::log(max(pos_f * (1.0f / 8192.0f), 1.0f));
            r0 = float(bfloat16_t(r0 * tau));
            r1 = float(bfloat16_t(r1 * tau));
            r2 = float(bfloat16_t(r2 * tau));
        }}

        // Scale and rotate the 3 GQA queries ONCE into Block-H64 Hadamard domain.
        const float scale = 0.08838834764831845f; // 1 / sqrt(128)
        const ulong q_base = (ulong(t_idx) * 24ul + ulong(h0)) * 128ul;
        const uint g0_0 = lane * 2u;
        const uint g0_1 = 64u + lane * 2u;
        const float sg0a = tq4_sign(g0_0);
        const float sg0b = tq4_sign(g0_0 + 1u);
        const float sg1a = tq4_sign(g0_1);
        const float sg1b = tq4_sign(g0_1 + 1u);

        float q0a0 = float(q[q_base + ulong(g0_0)])      * scale * sg0a;
        float q0b0 = float(q[q_base + ulong(g0_0 + 1u)]) * scale * sg0b;
        float q0a1 = float(q[q_base + ulong(g0_1)])      * scale * sg1a;
        float q0b1 = float(q[q_base + ulong(g0_1 + 1u)]) * scale * sg1b;
        tq4_fwht64(q0a0, q0b0, lane);
        tq4_fwht64(q0a1, q0b1, lane);

        float q1a0 = float(q[q_base + 128ul + ulong(g0_0)])      * scale * sg0a;
        float q1b0 = float(q[q_base + 128ul + ulong(g0_0 + 1u)]) * scale * sg0b;
        float q1a1 = float(q[q_base + 128ul + ulong(g0_1)])      * scale * sg1a;
        float q1b1 = float(q[q_base + 128ul + ulong(g0_1 + 1u)]) * scale * sg1b;
        tq4_fwht64(q1a0, q1b0, lane);
        tq4_fwht64(q1a1, q1b1, lane);

        float q2a0 = float(q[q_base + 256ul + ulong(g0_0)])      * scale * sg0a;
        float q2b0 = float(q[q_base + 256ul + ulong(g0_0 + 1u)]) * scale * sg0b;
        float q2a1 = float(q[q_base + 256ul + ulong(g0_1)])      * scale * sg1a;
        float q2b1 = float(q[q_base + 256ul + ulong(g0_1 + 1u)]) * scale * sg1b;
        tq4_fwht64(q2a0, q2b0, lane);
        tq4_fwht64(q2a1, q2b1, lane);
        {qjl_q_prep}

        float m0 = -INFINITY, l0 = 0.0f, o0a0 = 0.0f, o0b0 = 0.0f, o0a1 = 0.0f, o0b1 = 0.0f;
        float m1 = -INFINITY, l1 = 0.0f, o1a0 = 0.0f, o1b0 = 0.0f, o1a1 = 0.0f, o1b1 = 0.0f;
        float m2 = -INFINITY, l2 = 0.0f, o2a0 = 0.0f, o2b0 = 0.0f, o2a1 = 0.0f, o2b1 = 0.0f;

        for (int ki = start + int(sg); ki < end; ki += {_TQ4_SPLITK_SG}) {{
            const int dist = q_abs - (k_start_abs + ki);
            const ulong kc_off = (ulong(ki) * 8ul + ulong(kv_head)) * 64ul;
            const ulong ks_off = (ulong(ki) * 8ul + ulong(kv_head)) * 2ul;

            const uint8_t bk0 = k_codes[kc_off + ulong(lane)];
            const uint8_t bk1 = k_codes[kc_off + 32ul + ulong(lane)];
            const float sk0 = float(k_scales[ks_off]);
            const float sk1 = float(k_scales[ks_off + 1ul]);
            const float ka0 = cb[bk0 & 0x0Fu] * sk0;
            const float kb0 = cb[bk0 >> 4]    * sk0;
            const float ka1 = cb[bk1 & 0x0Fu] * sk1;
            const float kb1 = cb[bk1 >> 4]    * sk1;

            float p0 = q0a0 * ka0 + q0b0 * kb0 + q0a1 * ka1 + q0b1 * kb1;
            float p1 = q1a0 * ka0 + q1b0 * kb0 + q1a1 * ka1 + q1b1 * kb1;
            float p2 = q2a0 * ka0 + q2b0 * kb0 + q2a1 * ka1 + q2b1 * kb1;
            {qjl_inner}
            if (dist >= 0 && dist < rel_ext && lane < 16u) {{
                const float rp = rel_proj_t[ulong(dist) * 16ul + ulong(lane)];
                p0 = metal::fma(r0, rp, p0);
                p1 = metal::fma(r1, rp, p1);
                p2 = metal::fma(r2, rp, p2);
            }}
            const float s0 = metal::simd_sum(p0);
            const float s1 = metal::simd_sum(p1);
            const float s2 = metal::simd_sum(p2);

            const uint8_t bv0 = v_codes[kc_off + ulong(lane)];
            const uint8_t bv1 = v_codes[kc_off + 32ul + ulong(lane)];
            const float sv0 = float(v_scales[ks_off]);
            const float sv1 = float(v_scales[ks_off + 1ul]);
            const float va0 = cb[bv0 & 0x0Fu] * sv0;
            const float vb0 = cb[bv0 >> 4]    * sv0;
            const float va1 = cb[bv1 & 0x0Fu] * sv1;
            const float vb1 = cb[bv1 >> 4]    * sv1;

            const float nm0 = max(m0, s0);
            const float a0 = (l0 > 0.0f) ? metal::exp(m0 - nm0) : 0.0f;
            const float w0 = metal::exp(s0 - nm0);
            l0 = l0 * a0 + w0;
            o0a0 = metal::fma(w0, va0, o0a0 * a0); o0b0 = metal::fma(w0, vb0, o0b0 * a0);
            o0a1 = metal::fma(w0, va1, o0a1 * a0); o0b1 = metal::fma(w0, vb1, o0b1 * a0);
            m0 = nm0;

            const float nm1 = max(m1, s1);
            const float a1 = (l1 > 0.0f) ? metal::exp(m1 - nm1) : 0.0f;
            const float w1 = metal::exp(s1 - nm1);
            l1 = l1 * a1 + w1;
            o1a0 = metal::fma(w1, va0, o1a0 * a1); o1b0 = metal::fma(w1, vb0, o1b0 * a1);
            o1a1 = metal::fma(w1, va1, o1a1 * a1); o1b1 = metal::fma(w1, vb1, o1b1 * a1);
            m1 = nm1;

            const float nm2 = max(m2, s2);
            const float a2 = (l2 > 0.0f) ? metal::exp(m2 - nm2) : 0.0f;
            const float w2 = metal::exp(s2 - nm2);
            l2 = l2 * a2 + w2;
            o2a0 = metal::fma(w2, va0, o2a0 * a2); o2b0 = metal::fma(w2, vb0, o2b0 * a2);
            o2a1 = metal::fma(w2, va1, o2a1 * a2); o2b1 = metal::fma(w2, vb1, o2b1 * a2);
            m2 = nm2;
        }}

        if (lane == 0u) {{
            tm[sg][0] = m0; tm[sg][1] = m1; tm[sg][2] = m2;
            tl[sg][0] = l0; tl[sg][1] = l1; tl[sg][2] = l2;
        }}
        ta[sg][0][g0_0] = o0a0; ta[sg][0][g0_0 + 1u] = o0b0;
        ta[sg][0][g0_1] = o0a1; ta[sg][0][g0_1 + 1u] = o0b1;
        ta[sg][1][g0_0] = o1a0; ta[sg][1][g0_0 + 1u] = o1b0;
        ta[sg][1][g0_1] = o1a1; ta[sg][1][g0_1 + 1u] = o1b1;
        ta[sg][2][g0_0] = o2a0; ta[sg][2][g0_0 + 1u] = o2b0;
        ta[sg][2][g0_1] = o2a1; ta[sg][2][g0_1 + 1u] = o2b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {epilogue}
    """


def _tq4_decode_fast_body(single_block: bool, use_qjl: bool) -> str:
    """Fast Shared-KV (GQA=3) Hadamard-domain TQ4 decode: HW `fast::exp2`, coalesced `ushort` loads, TK prefetch."""
    tk = 2 if use_qjl else 4
    if single_block:
        blk_hdr = """
        const uint kv_head = threadgroup_position_in_grid.x; // 0..7
        const uint t_idx = threadgroup_position_in_grid.y;   // 0..B-1
        const int start = 0;
        """
        end_expr = "max_ki"
        epilogue = f"""
        if (sg < 6u) {{
            const uint gh = sg >> 1;      // 0..2
            const uint b = sg & 1u;       // 0..1
            const uint g0 = b * 64u + lane * 2u;
            float M0 = -INFINITY;
            for (uint s = 0u; s < {_TQ4_SPLITK_SG}u; ++s) {{
                if (tl[s][gh] > 0.0f) M0 = max(M0, tm[s][gh]);
            }}
            float L0 = 0.0f, Aa = 0.0f, Ab = 0.0f;
            for (uint s = 0u; s < {_TQ4_SPLITK_SG}u; ++s) {{
                if (tl[s][gh] > 0.0f) {{
                    const float w = metal::fast::exp2(tm[s][gh] - M0);
                    L0 = metal::fma(tl[s][gh], w, L0);
                    Aa = metal::fma(ta[s][gh][g0],      w, Aa);
                    Ab = metal::fma(ta[s][gh][g0 + 1u], w, Ab);
                }}
            }}
            const uint head = h0 + gh;
            const float sink = sinks[ulong(t_idx) * 24ul + ulong(head)] * LOG2E;
            const float M = (L0 > 0.0f) ? max(sink, M0) : sink;
            float L = metal::fast::exp2(sink - M);
            float ga = 0.0f;
            float gb = 0.0f;
            if (L0 > 0.0f) {{
                const float w = metal::fast::exp2(M0 - M);
                L  = metal::fma(L0, w, L);
                ga = metal::fma(Aa, w, ga);
                gb = metal::fma(Ab, w, gb);
            }}
            const float inv_l = 1.0f / L;
            ga *= inv_l;
            gb *= inv_l;
            tq4_fwht64(ga, gb, lane);
            const float va = float(bfloat16_t(ga * tq4_sign(g0)));
            const float vb = float(bfloat16_t(gb * tq4_sign(g0 + 1u)));
            const ulong g_off = ulong(t_idx) * 3072ul + ulong(head) * 128ul + ulong(g0);
            const float sig_a = 1.0f / (1.0f + metal::fast::exp2(-float(gate[g_off]) * LOG2E));
            const float sig_b = 1.0f / (1.0f + metal::fast::exp2(-float(gate[g_off + 1u]) * LOG2E));
            out[g_off]      = bfloat16_t(va * sig_a);
            out[g_off + 1u] = bfloat16_t(vb * sig_b);
        }}
        """
    else:
        blk_hdr = f"""
        const uint blk = threadgroup_position_in_grid.x;
        const uint kv_head = threadgroup_position_in_grid.y; // 0..7
        const uint t_idx = threadgroup_position_in_grid.z;   // 0..B-1
        const int start = int(blk) * {_TQ4_SPLITK_BS};
        """
        end_expr = f"min(start + {_TQ4_SPLITK_BS}, max_ki)"
        epilogue = f"""
        const uint nblocks = threadgroups_per_grid.x;
        for (uint c = tid; c < 384u; c += {_TQ4_SPLITK_SG * 32}u) {{
            const uint gh = c >> 7;
            const uint d = c & 127u;
            float M0 = -INFINITY;
            for (uint s = 0u; s < {_TQ4_SPLITK_SG}u; ++s) {{
                if (tl[s][gh] > 0.0f) M0 = max(M0, tm[s][gh]);
            }}
            float L0 = 0.0f, A0 = 0.0f;
            for (uint s = 0u; s < {_TQ4_SPLITK_SG}u; ++s) {{
                if (tl[s][gh] > 0.0f) {{
                    const float w = metal::fast::exp2(tm[s][gh] - M0);
                    L0 = metal::fma(tl[s][gh], w, L0);
                    A0 = metal::fma(ta[s][gh][d], w, A0);
                }}
            }}
            const ulong row = (ulong(t_idx) * ulong(nblocks) + ulong(blk)) * 24ul + ulong(h0 + gh);
            part_acc[row * 128ul + ulong(d)] = A0;
            if (d == 0u) {{
                part_max[row] = M0;
                part_sum[row] = L0;
            }}
        }}
        """

    if use_qjl:
        qjl_q_prep = """
        const float qsg0a = tq4_qjl_sign(g0_0);
        const float qsg0b = tq4_qjl_sign(g0_0 + 1u);
        const float qsg1a = tq4_qjl_sign(g0_1);
        const float qsg1b = tq4_qjl_sign(g0_1 + 1u);

        float j0a0 = q0a0 * qsg0a, j0b0 = q0b0 * qsg0b;
        float j0a1 = q0a1 * qsg1a, j0b1 = q0b1 * qsg1b;
        tq4_fwht64(j0a0, j0b0, lane);
        tq4_fwht64(j0a1, j0b1, lane);

        float j1a0 = q1a0 * qsg0a, j1b0 = q1b0 * qsg0b;
        float j1a1 = q1a1 * qsg1a, j1b1 = q1b1 * qsg1b;
        tq4_fwht64(j1a0, j1b0, lane);
        tq4_fwht64(j1a1, j1b1, lane);

        float j2a0 = q2a0 * qsg0a, j2b0 = q2b0 * qsg0b;
        float j2a1 = q2a1 * qsg1a, j2b1 = q2b1 * qsg1b;
        tq4_fwht64(j2a0, j2b0, lane);
        tq4_fwht64(j2a1, j2b1, lane);

        simdgroup_barrier(mem_flags::mem_threadgroup);
        ta[sg][0][g0_0] = j0a0; ta[sg][0][g0_0 + 1u] = j0b0;
        ta[sg][0][g0_1] = j0a1; ta[sg][0][g0_1 + 1u] = j0b1;
        ta[sg][1][g0_0] = j1a0; ta[sg][1][g0_0 + 1u] = j1b0;
        ta[sg][1][g0_1] = j1a1; ta[sg][1][g0_1 + 1u] = j1b1;
        ta[sg][2][g0_0] = j2a0; ta[sg][2][g0_0 + 1u] = j2b0;
        ta[sg][2][g0_1] = j2a1; ta[sg][2][g0_1 + 1u] = j2b1;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint sub_bit0 = (lane & 15u) * 2u;
        const uint sub_bit1 = sub_bit0 + 1u;
        const float j0_0 = ta[sg][0][d4],      j0_1 = ta[sg][0][d4 + 1u],
                    j0_2 = ta[sg][0][d4 + 2u], j0_3 = ta[sg][0][d4 + 3u];
        const float j1_0 = ta[sg][1][d4],      j1_1 = ta[sg][1][d4 + 1u],
                    j1_2 = ta[sg][1][d4 + 2u], j1_3 = ta[sg][1][d4 + 3u];
        const float j2_0 = ta[sg][2][d4],      j2_1 = ta[sg][2][d4 + 1u],
                    j2_2 = ta[sg][2][d4 + 2u], j2_3 = ta[sg][2][d4 + 3u];
        """
        qjl_pf_decl = "uint2 qm_r[TK]; half qn_r[TK];"
        qjl_pf_load = """
                const ulong qb_off = (ulong(kt) * 8ul + ulong(kv_head)) * 4ul + ulong(blk_lane) * 2ul;
                qm_r[t_step] = *reinterpret_cast<const device uint2*>(k_qjl_bits + qb_off);
                qn_r[t_step] = k_qjl_norms[ks_off];
        """
        qjl_pf_dot = """
                const uint ma = qm_r[t_step].x;
                const uint mb = qm_r[t_step].y;
                const float gq = float(qn_r[t_step]);
                const float qs0 = ((ma >> sub_bit0) & 1u) ? gq : -gq;
                const float qs1 = ((mb >> sub_bit0) & 1u) ? gq : -gq;
                const float qs2 = ((ma >> sub_bit1) & 1u) ? gq : -gq;
                const float qs3 = ((mb >> sub_bit1) & 1u) ? gq : -gq;
                p0 += j0_0 * qs0 + j0_1 * qs1 + j0_2 * qs2 + j0_3 * qs3;
                p1 += j1_0 * qs0 + j1_1 * qs1 + j1_2 * qs2 + j1_3 * qs3;
                p2 += j2_0 * qs0 + j2_1 * qs1 + j2_2 * qs2 + j2_3 * qs3;
        """
        qjl_tail_load = """
            const ulong qb_off = (ulong(ki) * 8ul + ulong(kv_head)) * 4ul + ulong(blk_lane) * 2ul;
            const uint2 qm = *reinterpret_cast<const device uint2*>(k_qjl_bits + qb_off);
            const half qn = k_qjl_norms[ks_off];
        """
        qjl_tail_dot = """
            const uint ma = qm.x;
            const uint mb = qm.y;
            const float gq = float(qn);
            const float qs0 = ((ma >> sub_bit0) & 1u) ? gq : -gq;
            const float qs1 = ((mb >> sub_bit0) & 1u) ? gq : -gq;
            const float qs2 = ((ma >> sub_bit1) & 1u) ? gq : -gq;
            const float qs3 = ((mb >> sub_bit1) & 1u) ? gq : -gq;
            p0 += j0_0 * qs0 + j0_1 * qs1 + j0_2 * qs2 + j0_3 * qs3;
            p1 += j1_0 * qs0 + j1_1 * qs1 + j1_2 * qs2 + j1_3 * qs3;
            p2 += j2_0 * qs0 + j2_1 * qs1 + j2_2 * qs2 + j2_3 * qs3;
        """
    else:
        qjl_q_prep = ""
        qjl_pf_decl = ""
        qjl_pf_load = ""
        qjl_pf_dot = ""
        qjl_tail_load = ""
        qjl_tail_dot = ""

    return f"""
        constexpr float LOG2E = 1.4426950408889634f;
        constexpr int TK = {tk};
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = thread_position_in_threadgroup.x;

        threadgroup float cb[16];
        threadgroup float tm[{_TQ4_SPLITK_SG}][3];
        threadgroup float tl[{_TQ4_SPLITK_SG}][3];
        threadgroup float ta[{_TQ4_SPLITK_SG}][3][128];
        if (tid < 16u) cb[tid] = kTq4Centroids[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int n_valid = meta[0];
        const int k_start_abs = meta[3];
        {blk_hdr}
        const int q_abs = meta[2] + int(t_idx);
        const int max_ki = max(0, min(n_valid, q_abs - k_start_abs + 1));
        const int end = {end_expr};
        const int rel_ext = int(rel_proj_t_shape[0]);
        const uint h0 = kv_head * 3u;

        // Exact Inkling global L2-clipped + log-scaled relative-position query r[3, 16] in lanes 0..15,
        // pre-scaled by LOG2E so inner loop runs hardware metal::fast::exp2 directly.
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
        if (lane < 16u) {{
            const ulong r_base = (ulong(t_idx) * 24ul + ulong(h0)) * 16ul + ulong(lane);
            const ulong s_base = ulong(h0) * 16ul + ulong(lane);
            r0 = float(r_raw[r_base])        * rel_scale[s_base];
            r1 = float(r_raw[r_base + 16ul]) * rel_scale[s_base + 16ul];
            r2 = float(r_raw[r_base + 32ul]) * rel_scale[s_base + 32ul];
        }}
        const float f0 = min(8.0f / (metal::sqrt(metal::simd_sum(r0 * r0)) + 1e-6f), 1.0f);
        const float f1 = min(8.0f / (metal::sqrt(metal::simd_sum(r1 * r1)) + 1e-6f), 1.0f);
        const float f2 = min(8.0f / (metal::sqrt(metal::simd_sum(r2 * r2)) + 1e-6f), 1.0f);
        if (lane < 16u) {{
            r0 = float(bfloat16_t(r0 * f0));
            r1 = float(bfloat16_t(r1 * f1));
            r2 = float(bfloat16_t(r2 * f2));
            const float pos_f = float(q_abs) + 1.0f;
            const float tau = 1.0f + 0.1f * metal::log(max(pos_f * (1.0f / 8192.0f), 1.0f));
            r0 = float(bfloat16_t(r0 * tau)) * LOG2E;
            r1 = float(bfloat16_t(r1 * tau)) * LOG2E;
            r2 = float(bfloat16_t(r2 * tau)) * LOG2E;
        }}

        // Scale (with LOG2E baked in) and rotate the 3 GQA queries ONCE into Block-H64 Hadamard domain.
        const float scale = 0.08838834764831845f * LOG2E; // (1 / sqrt(128)) * log2(e)
        const ulong q_base = (ulong(t_idx) * 24ul + ulong(h0)) * 128ul;
        const uint g0_0 = lane * 2u;
        const uint g0_1 = 64u + lane * 2u;
        const float sg0a = tq4_sign(g0_0);
        const float sg0b = tq4_sign(g0_0 + 1u);
        const float sg1a = tq4_sign(g0_1);
        const float sg1b = tq4_sign(g0_1 + 1u);

        float q0a0 = float(q[q_base + ulong(g0_0)])      * scale * sg0a;
        float q0b0 = float(q[q_base + ulong(g0_0 + 1u)]) * scale * sg0b;
        float q0a1 = float(q[q_base + ulong(g0_1)])      * scale * sg1a;
        float q0b1 = float(q[q_base + ulong(g0_1 + 1u)]) * scale * sg1b;
        tq4_fwht64(q0a0, q0b0, lane);
        tq4_fwht64(q0a1, q0b1, lane);

        float q1a0 = float(q[q_base + 128ul + ulong(g0_0)])      * scale * sg0a;
        float q1b0 = float(q[q_base + 128ul + ulong(g0_0 + 1u)]) * scale * sg0b;
        float q1a1 = float(q[q_base + 128ul + ulong(g0_1)])      * scale * sg1a;
        float q1b1 = float(q[q_base + 128ul + ulong(g0_1 + 1u)]) * scale * sg1b;
        tq4_fwht64(q1a0, q1b0, lane);
        tq4_fwht64(q1a1, q1b1, lane);

        float q2a0 = float(q[q_base + 256ul + ulong(g0_0)])      * scale * sg0a;
        float q2b0 = float(q[q_base + 256ul + ulong(g0_0 + 1u)]) * scale * sg0b;
        float q2a1 = float(q[q_base + 256ul + ulong(g0_1)])      * scale * sg1a;
        float q2b1 = float(q[q_base + 256ul + ulong(g0_1 + 1u)]) * scale * sg1b;
        tq4_fwht64(q2a0, q2b0, lane);
        tq4_fwht64(q2a1, q2b1, lane);

        // Repack rotated Q so lane l owns 4 contiguous dims [4l .. 4l+3] -> 1 single 64B coalesced
        // ushort load per K/V vector across the 32 lanes (half the memory load instructions!).
        ta[sg][0][g0_0] = q0a0; ta[sg][0][g0_0 + 1u] = q0b0;
        ta[sg][0][g0_1] = q0a1; ta[sg][0][g0_1 + 1u] = q0b1;
        ta[sg][1][g0_0] = q1a0; ta[sg][1][g0_0 + 1u] = q1b0;
        ta[sg][1][g0_1] = q1a1; ta[sg][1][g0_1 + 1u] = q1b1;
        ta[sg][2][g0_0] = q2a0; ta[sg][2][g0_0 + 1u] = q2b0;
        ta[sg][2][g0_1] = q2a1; ta[sg][2][g0_1 + 1u] = q2b1;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint d4 = lane * 4u;
        const uint blk_lane = lane >> 4; // 0 for lanes 0..15 (Block 0), 1 for lanes 16..31 (Block 1)
        const float q0_0 = ta[sg][0][d4],      q0_1 = ta[sg][0][d4 + 1u],
                    q0_2 = ta[sg][0][d4 + 2u], q0_3 = ta[sg][0][d4 + 3u];
        const float q1_0 = ta[sg][1][d4],      q1_1 = ta[sg][1][d4 + 1u],
                    q1_2 = ta[sg][1][d4 + 2u], q1_3 = ta[sg][1][d4 + 3u];
        const float q2_0 = ta[sg][2][d4],      q2_1 = ta[sg][2][d4 + 1u],
                    q2_2 = ta[sg][2][d4 + 2u], q2_3 = ta[sg][2][d4 + 3u];
        {qjl_q_prep}
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float m0 = -INFINITY, l0 = 0.0f, o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
        float m1 = -INFINITY, l1 = 0.0f, o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;
        float m2 = -INFINITY, l2 = 0.0f, o2_0 = 0.0f, o2_1 = 0.0f, o2_2 = 0.0f, o2_3 = 0.0f;

        int ki = start + int(sg);
        for (; ki + (TK - 1) * {_TQ4_SPLITK_SG} < end; ki += {_TQ4_SPLITK_SG} * TK) {{
            ushort bk_r[TK];
            ushort bv_r[TK];
            half sk_r[TK];
            half sv_r[TK];
            {qjl_pf_decl}
            for (int t_step = 0; t_step < TK; ++t_step) {{
                const int kt = ki + t_step * {_TQ4_SPLITK_SG};
                const ulong kc_off = (ulong(kt) * 8ul + ulong(kv_head)) * 64ul;
                const ulong ks_off = (ulong(kt) * 8ul + ulong(kv_head)) * 2ul + ulong(blk_lane);
                bk_r[t_step] = reinterpret_cast<const device ushort*>(k_codes + kc_off)[lane];
                sk_r[t_step] = k_scales[ks_off];
                {qjl_pf_load}
            }}
            for (int t_step = 0; t_step < TK; ++t_step) {{
                const int kt = ki + t_step * {_TQ4_SPLITK_SG};
                const ulong kc_off = (ulong(kt) * 8ul + ulong(kv_head)) * 64ul;
                const ulong ks_off = (ulong(kt) * 8ul + ulong(kv_head)) * 2ul + ulong(blk_lane);
                bv_r[t_step] = reinterpret_cast<const device ushort*>(v_codes + kc_off)[lane];
                sv_r[t_step] = v_scales[ks_off];
            }}
            for (int t_step = 0; t_step < TK; ++t_step) {{
                const int kt = ki + t_step * {_TQ4_SPLITK_SG};
                const int dist = q_abs - (k_start_abs + kt);
                const ushort bk = bk_r[t_step];
                const float sk = float(sk_r[t_step]);
                const float k0 = cb[bk & 0x0Fu]        * sk;
                const float k1 = cb[(bk >> 4) & 0x0Fu] * sk;
                const float k2 = cb[(bk >> 8) & 0x0Fu] * sk;
                const float k3 = cb[bk >> 12]          * sk;

                float p0 = q0_0 * k0 + q0_1 * k1 + q0_2 * k2 + q0_3 * k3;
                float p1 = q1_0 * k0 + q1_1 * k1 + q1_2 * k2 + q1_3 * k3;
                float p2 = q2_0 * k0 + q2_1 * k1 + q2_2 * k2 + q2_3 * k3;
                {qjl_pf_dot}
                if (dist >= 0 && dist < rel_ext && lane < 16u) {{
                    const float rp = rel_proj_t[ulong(dist) * 16ul + ulong(lane)];
                    p0 = metal::fma(r0, rp, p0);
                    p1 = metal::fma(r1, rp, p1);
                    p2 = metal::fma(r2, rp, p2);
                }}
                const float s0 = metal::simd_sum(p0);
                const float s1 = metal::simd_sum(p1);
                const float s2 = metal::simd_sum(p2);

                const ushort bv = bv_r[t_step];
                const float sv = float(sv_r[t_step]);
                const float v0 = cb[bv & 0x0Fu]        * sv;
                const float v1 = cb[(bv >> 4) & 0x0Fu] * sv;
                const float v2 = cb[(bv >> 8) & 0x0Fu] * sv;
                const float v3 = cb[bv >> 12]          * sv;

                const float nm0 = max(m0, s0);
                const float a0 = (l0 > 0.0f) ? metal::fast::exp2(m0 - nm0) : 0.0f;
                const float w0 = metal::fast::exp2(s0 - nm0);
                l0 = l0 * a0 + w0;
                o0_0 = metal::fma(w0, v0, o0_0 * a0); o0_1 = metal::fma(w0, v1, o0_1 * a0);
                o0_2 = metal::fma(w0, v2, o0_2 * a0); o0_3 = metal::fma(w0, v3, o0_3 * a0);
                m0 = nm0;

                const float nm1 = max(m1, s1);
                const float a1 = (l1 > 0.0f) ? metal::fast::exp2(m1 - nm1) : 0.0f;
                const float w1 = metal::fast::exp2(s1 - nm1);
                l1 = l1 * a1 + w1;
                o1_0 = metal::fma(w1, v0, o1_0 * a1); o1_1 = metal::fma(w1, v1, o1_1 * a1);
                o1_2 = metal::fma(w1, v2, o1_2 * a1); o1_3 = metal::fma(w1, v3, o1_3 * a1);
                m1 = nm1;

                const float nm2 = max(m2, s2);
                const float a2 = (l2 > 0.0f) ? metal::fast::exp2(m2 - nm2) : 0.0f;
                const float w2 = metal::fast::exp2(s2 - nm2);
                l2 = l2 * a2 + w2;
                o2_0 = metal::fma(w2, v0, o2_0 * a2); o2_1 = metal::fma(w2, v1, o2_1 * a2);
                o2_2 = metal::fma(w2, v2, o2_2 * a2); o2_3 = metal::fma(w2, v3, o2_3 * a2);
                m2 = nm2;
            }}
        }}

        for (; ki < end; ki += {_TQ4_SPLITK_SG}) {{
            const int dist = q_abs - (k_start_abs + ki);
            const ulong kc_off = (ulong(ki) * 8ul + ulong(kv_head)) * 64ul;
            const ulong ks_off = (ulong(ki) * 8ul + ulong(kv_head)) * 2ul + ulong(blk_lane);

            const ushort bk = reinterpret_cast<const device ushort*>(k_codes + kc_off)[lane];
            const half sk_h = k_scales[ks_off];
            {qjl_tail_load}
            const ushort bv = reinterpret_cast<const device ushort*>(v_codes + kc_off)[lane];
            const half sv_h = v_scales[ks_off];

            const float sk = float(sk_h);
            const float k0 = cb[bk & 0x0Fu]        * sk;
            const float k1 = cb[(bk >> 4) & 0x0Fu] * sk;
            const float k2 = cb[(bk >> 8) & 0x0Fu] * sk;
            const float k3 = cb[bk >> 12]          * sk;

            float p0 = q0_0 * k0 + q0_1 * k1 + q0_2 * k2 + q0_3 * k3;
            float p1 = q1_0 * k0 + q1_1 * k1 + q1_2 * k2 + q1_3 * k3;
            float p2 = q2_0 * k0 + q2_1 * k1 + q2_2 * k2 + q2_3 * k3;
            {qjl_tail_dot}
            if (dist >= 0 && dist < rel_ext && lane < 16u) {{
                const float rp = rel_proj_t[ulong(dist) * 16ul + ulong(lane)];
                p0 = metal::fma(r0, rp, p0);
                p1 = metal::fma(r1, rp, p1);
                p2 = metal::fma(r2, rp, p2);
            }}
            const float s0 = metal::simd_sum(p0);
            const float s1 = metal::simd_sum(p1);
            const float s2 = metal::simd_sum(p2);

            const float sv = float(sv_h);
            const float v0 = cb[bv & 0x0Fu]        * sv;
            const float v1 = cb[(bv >> 4) & 0x0Fu] * sv;
            const float v2 = cb[(bv >> 8) & 0x0Fu] * sv;
            const float v3 = cb[bv >> 12]          * sv;

            const float nm0 = max(m0, s0);
            const float a0 = (l0 > 0.0f) ? metal::fast::exp2(m0 - nm0) : 0.0f;
            const float w0 = metal::fast::exp2(s0 - nm0);
            l0 = l0 * a0 + w0;
            o0_0 = metal::fma(w0, v0, o0_0 * a0); o0_1 = metal::fma(w0, v1, o0_1 * a0);
            o0_2 = metal::fma(w0, v2, o0_2 * a0); o0_3 = metal::fma(w0, v3, o0_3 * a0);
            m0 = nm0;

            const float nm1 = max(m1, s1);
            const float a1 = (l1 > 0.0f) ? metal::fast::exp2(m1 - nm1) : 0.0f;
            const float w1 = metal::fast::exp2(s1 - nm1);
            l1 = l1 * a1 + w1;
            o1_0 = metal::fma(w1, v0, o1_0 * a1); o1_1 = metal::fma(w1, v1, o1_1 * a1);
            o1_2 = metal::fma(w1, v2, o1_2 * a1); o1_3 = metal::fma(w1, v3, o1_3 * a1);
            m1 = nm1;

            const float nm2 = max(m2, s2);
            const float a2 = (l2 > 0.0f) ? metal::fast::exp2(m2 - nm2) : 0.0f;
            const float w2 = metal::fast::exp2(s2 - nm2);
            l2 = l2 * a2 + w2;
            o2_0 = metal::fma(w2, v0, o2_0 * a2); o2_1 = metal::fma(w2, v1, o2_1 * a2);
            o2_2 = metal::fma(w2, v2, o2_2 * a2); o2_3 = metal::fma(w2, v3, o2_3 * a2);
            m2 = nm2;
        }}

        if (lane == 0u) {{
            tm[sg][0] = m0; tm[sg][1] = m1; tm[sg][2] = m2;
            tl[sg][0] = l0; tl[sg][1] = l1; tl[sg][2] = l2;
        }}
        ta[sg][0][d4] = o0_0; ta[sg][0][d4 + 1u] = o0_1; ta[sg][0][d4 + 2u] = o0_2; ta[sg][0][d4 + 3u] = o0_3;
        ta[sg][1][d4] = o1_0; ta[sg][1][d4 + 1u] = o1_1; ta[sg][1][d4 + 2u] = o1_2; ta[sg][1][d4 + 3u] = o1_3;
        ta[sg][2][d4] = o2_0; ta[sg][2][d4 + 1u] = o2_1; ta[sg][2][d4 + 2u] = o2_2; ta[sg][2][d4 + 3u] = o2_3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {epilogue}
    """


@functools.lru_cache(maxsize=None)
def _get_tq4_decode_single_kernel(use_qjl: bool, fast_mode: bool = False):
    inputs = ["q", "k_codes", "k_scales"]
    if use_qjl:
        inputs.extend(["k_qjl_bits", "k_qjl_norms"])
    inputs.extend(["v_codes", "v_scales", "r_raw", "rel_scale", "rel_proj_t", "sinks", "gate", "meta"])
    body = (
        _tq4_decode_fast_body(single_block=True, use_qjl=use_qjl)
        if fast_mode
        else _tq4_decode_body(single_block=True, use_qjl=use_qjl)
    )
    tag = "fast_" if fast_mode else ""
    return mx.fast.metal_kernel(
        name=f"inkling2_tq4_decode_{tag}1l_qjl{int(use_qjl)}",
        input_names=inputs,
        output_names=["out"],
        source=body,
        header=_TQ4_INKLING_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_tq4_decode_splitk_partials_kernel(use_qjl: bool, fast_mode: bool = False):
    inputs = ["q", "k_codes", "k_scales"]
    if use_qjl:
        inputs.extend(["k_qjl_bits", "k_qjl_norms"])
    inputs.extend(["v_codes", "v_scales", "r_raw", "rel_scale", "rel_proj_t", "meta"])
    body = (
        _tq4_decode_fast_body(single_block=False, use_qjl=use_qjl)
        if fast_mode
        else _tq4_decode_body(single_block=False, use_qjl=use_qjl)
    )
    tag = "fast_" if fast_mode else ""
    return mx.fast.metal_kernel(
        name=f"inkling2_tq4_decode_{tag}sk_p_qjl{int(use_qjl)}",
        input_names=inputs,
        output_names=["part_max", "part_sum", "part_acc"],
        source=body,
        header=_TQ4_INKLING_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_tq4_decode_splitk_combine_kernel(fast_mode: bool = False):
    if fast_mode:
        src = r"""
        constexpr float LOG2E = 1.4426950408889634f;
        const uint head = threadgroup_position_in_grid.x;  // 0..23
        const uint t_idx = threadgroup_position_in_grid.y; // 0..B-1
        const uint b = simdgroup_index_in_threadgroup;     // 0..1 (64-dim block)
        const uint lane = thread_index_in_simdgroup;       // 0..31
        const uint nblocks = uint(part_max_shape[1]);
        const uint g0 = b * 64u + lane * 2u;

        const float sink = sinks[ulong(t_idx) * 24ul + ulong(head)] * LOG2E;
        float M = sink;
        for (uint bk = 0u; bk < nblocks; ++bk) {
            const ulong row = (ulong(t_idx) * ulong(nblocks) + ulong(bk)) * 24ul + ulong(head);
            if (part_sum[row] > 0.0f) M = max(M, part_max[row]);
        }
        float L = metal::fast::exp2(sink - M);
        float ga = 0.0f;
        float gb = 0.0f;
        for (uint bk = 0u; bk < nblocks; ++bk) {
            const ulong row = (ulong(t_idx) * ulong(nblocks) + ulong(bk)) * 24ul + ulong(head);
            const float ps = part_sum[row];
            if (ps > 0.0f) {
                const float w = metal::fast::exp2(part_max[row] - M);
                L = metal::fma(ps, w, L);
                const ulong a_off = row * 128ul + ulong(g0);
                ga = metal::fma(part_acc[a_off],      w, ga);
                gb = metal::fma(part_acc[a_off + 1u], w, gb);
            }
        }
        const float inv_l = 1.0f / L;
        ga *= inv_l;
        gb *= inv_l;
        tq4_fwht64(ga, gb, lane);
        const float va = float(bfloat16_t(ga * tq4_sign(g0)));
        const float vb = float(bfloat16_t(gb * tq4_sign(g0 + 1u)));
        const ulong g_off = ulong(t_idx) * 3072ul + ulong(head) * 128ul + ulong(g0);
        const float sig_a = 1.0f / (1.0f + metal::fast::exp2(-float(gate[g_off]) * LOG2E));
        const float sig_b = 1.0f / (1.0f + metal::fast::exp2(-float(gate[g_off + 1u]) * LOG2E));
        out[g_off]      = bfloat16_t(va * sig_a);
        out[g_off + 1u] = bfloat16_t(vb * sig_b);
        """
    else:
        src = r"""
        const uint head = threadgroup_position_in_grid.x;  // 0..23
        const uint t_idx = threadgroup_position_in_grid.y; // 0..B-1
        const uint b = simdgroup_index_in_threadgroup;     // 0..1 (64-dim block)
        const uint lane = thread_index_in_simdgroup;       // 0..31
        const uint nblocks = uint(part_max_shape[1]);
        const uint g0 = b * 64u + lane * 2u;

        const float sink = sinks[ulong(t_idx) * 24ul + ulong(head)];
        float M = sink;
        for (uint bk = 0u; bk < nblocks; ++bk) {
            const ulong row = (ulong(t_idx) * ulong(nblocks) + ulong(bk)) * 24ul + ulong(head);
            if (part_sum[row] > 0.0f) M = max(M, part_max[row]);
        }
        float L = metal::exp(sink - M);
        float ga = 0.0f;
        float gb = 0.0f;
        for (uint bk = 0u; bk < nblocks; ++bk) {
            const ulong row = (ulong(t_idx) * ulong(nblocks) + ulong(bk)) * 24ul + ulong(head);
            const float ps = part_sum[row];
            if (ps > 0.0f) {
                const float w = metal::exp(part_max[row] - M);
                L = metal::fma(ps, w, L);
                const ulong a_off = row * 128ul + ulong(g0);
                ga = metal::fma(part_acc[a_off],      w, ga);
                gb = metal::fma(part_acc[a_off + 1u], w, gb);
            }
        }
        const float inv_l = 1.0f / L;
        ga *= inv_l;
        gb *= inv_l;
        tq4_fwht64(ga, gb, lane);
        const float va = float(bfloat16_t(ga * tq4_sign(g0)));
        const float vb = float(bfloat16_t(gb * tq4_sign(g0 + 1u)));
        const ulong g_off = ulong(t_idx) * 3072ul + ulong(head) * 128ul + ulong(g0);
        const float sig_a = 1.0f / (1.0f + metal::exp(-float(gate[g_off])));
        const float sig_b = 1.0f / (1.0f + metal::exp(-float(gate[g_off + 1u])));
        out[g_off]      = bfloat16_t(va * sig_a);
        out[g_off + 1u] = bfloat16_t(vb * sig_b);
        """
    return mx.fast.metal_kernel(
        name="inkling2_tq4_decode_fast_sk_comb" if fast_mode else "inkling2_tq4_decode_sk_comb",
        input_names=["part_max", "part_sum", "part_acc", "sinks", "gate"],
        output_names=["out"],
        source=src,
        header=_TQ4_INKLING_HEADER,
        ensure_row_contiguous=True,
    )


# ==============================================================================
# 2b. Astra TQ4 V2 Decode/Verify: Pre-Rotated Queries + Historical Fast Loop + Multi-Query Shared KV
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_tq4_prepare_queries_kernel(use_qjl: bool):
    """Run query L2-clip/log-scale + Rademacher sign + 2x FWHT-64 ONCE per `(B, 24)` heads."""
    qjl_code = r"""
    float ja0 = qa0 * tq4_qjl_sign(g0_0);
    float jb0 = qb0 * tq4_qjl_sign(g0_0 + 1u);
    float ja1 = qa1 * tq4_qjl_sign(g0_1);
    float jb1 = qb1 * tq4_qjl_sign(g0_1 + 1u);
    tq4_fwht64(ja0, jb0, lane);
    tq4_fwht64(ja1, jb1, lane);
    q_qjl[q_base + ulong(g0_0)]      = ja0;
    q_qjl[q_base + ulong(g0_0 + 1u)] = jb0;
    q_qjl[q_base + ulong(g0_1)]      = ja1;
    q_qjl[q_base + ulong(g0_1 + 1u)] = jb1;
    """ if use_qjl else ""

    src = f"""
    const uint head_flat = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint total_heads = uint(q_shape[0]) * 24u;
    if (head_flat >= total_heads) return;

    const uint t_idx = head_flat / 24u;
    const uint head = head_flat - t_idx * 24u;
    const int q_abs = meta[2] + int(t_idx);

    // 1) Exact Inkling global L2-clipped + log-scaled relative-position query r[16] in lanes 0..15.
    float r = 0.0f;
    if (lane < 16u) {{
        const ulong r_off = (ulong(t_idx) * 24ul + ulong(head)) * 16ul + ulong(lane);
        const ulong s_off = ulong(head) * 16ul + ulong(lane);
        r = float(r_raw[r_off]) * rel_scale[s_off];
    }}
    const float f = min(8.0f / (metal::sqrt(metal::simd_sum(r * r)) + 1e-6f), 1.0f);
    if (lane < 16u) {{
        r = float(bfloat16_t(r * f));
        const float pos_f = float(q_abs) + 1.0f;
        const float tau = 1.0f + 0.1f * metal::log(max(pos_f * (1.0f / 8192.0f), 1.0f));
        r = float(bfloat16_t(r * tau));
        q_rel[(ulong(t_idx) * 24ul + ulong(head)) * 16ul + ulong(lane)] = r;
    }}

    // 2) Scale by 1/sqrt(128), apply Rademacher signs, and run 2x FWHT-64 in FP32.
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    const ulong q_base = (ulong(t_idx) * 24ul + ulong(head)) * 128ul;
    const uint g0_0 = lane * 2u;
    const uint g0_1 = 64u + lane * 2u;
    float qa0 = float(q[q_base + ulong(g0_0)])      * scale * tq4_sign(g0_0);
    float qb0 = float(q[q_base + ulong(g0_0 + 1u)]) * scale * tq4_sign(g0_0 + 1u);
    float qa1 = float(q[q_base + ulong(g0_1)])      * scale * tq4_sign(g0_1);
    float qb1 = float(q[q_base + ulong(g0_1 + 1u)]) * scale * tq4_sign(g0_1 + 1u);
    tq4_fwht64(qa0, qb0, lane);
    tq4_fwht64(qa1, qb1, lane);
    q_rot[q_base + ulong(g0_0)]      = qa0;
    q_rot[q_base + ulong(g0_0 + 1u)] = qb0;
    q_rot[q_base + ulong(g0_1)]      = qa1;
    q_rot[q_base + ulong(g0_1 + 1u)] = qb1;
    {qjl_code}
    """
    outputs = ["q_rot", "q_rel", "q_qjl"] if use_qjl else ["q_rot", "q_rel"]
    return mx.fast.metal_kernel(
        name=f"inkling2_tq4_v2_prep_q_qjl{int(use_qjl)}",
        input_names=["q", "r_raw", "rel_scale", "meta"],
        output_names=outputs,
        source=src,
        header=_TQ4_INKLING_HEADER,
        ensure_row_contiguous=True,
    )


def tq4_prepare_queries(
    q_h: mx.array,
    r_raw: mx.array,
    rel_scale: mx.array,
    *,
    q_start_abs: int = 0,
    meta_mx: Optional[mx.array] = None,
    use_qjl: bool = False,
) -> Tuple[mx.array, mx.array, Optional[mx.array]]:
    """Prepare Hadamard-rotated FP32 queries + L2-clipped/log-scaled relative queries ONCE per `(B, 24)` heads.

    Returns `(q_rot_fp32 [B, 24, 128], q_rel_scaled [B, 24, 16], q_qjl_fp32_or_None)`.
    Matches legacy `tq4_inkling_decode` FP32 query-prep arithmetic bit-for-bit.
    """
    b = int(q_h.shape[0])
    if b == 0:
        return (
            mx.zeros((0, 24, 128), dtype=mx.float32),
            mx.zeros((0, 24, 16), dtype=mx.float32),
            mx.zeros((0, 24, 128), dtype=mx.float32) if use_qjl else None,
        )
    q_in = q_h.reshape(b, 24, 128)
    r_in = r_raw.reshape(b, 24, 16)
    rs_in = rel_scale.reshape(24, 16)
    if rs_in.dtype != mx.float32:
        rs_in = rs_in.astype(mx.float32)
    if meta_mx is not None:
        meta = meta_mx.reshape(4)
        if meta.dtype != mx.int32:
            meta = meta.astype(mx.int32)
    else:
        meta = mx.array([0, 0, int(q_start_abs), 0], dtype=mx.int32)

    k = _get_tq4_prepare_queries_kernel(bool(use_qjl))
    if use_qjl:
        q_rot, q_rel, q_qjl = k(
            inputs=[q_in, r_in, rs_in, meta],
            output_shapes=[(b, 24, 128), (b, 24, 16), (b, 24, 128)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
            grid=(32, b * 24, 1),
            threadgroup=(32, 4, 1),
        )
        return q_rot, q_rel, q_qjl
    q_rot, q_rel = k(
        inputs=[q_in, r_in, rs_in, meta],
        output_shapes=[(b, 24, 128), (b, 24, 16)],
        output_dtypes=[mx.float32, mx.float32],
        grid=(32, b * 24, 1),
        threadgroup=(32, 4, 1),
    )
    return q_rot, q_rel, None


def _tq4_v2_decode_b1_body(single_block: bool, use_qjl: bool) -> str:
    """TQ4 V2 `BQ=1` decode body: pre-rotated Q (0 FWHT in Split-K) + historical-only vs rel-band split."""
    if single_block:
        blk_hdr = """
        const uint kv_head = threadgroup_position_in_grid.x; // 0..7
        const uint t_idx = threadgroup_position_in_grid.y;   // 0..B-1
        const int start = 0;
        """
        end_expr = "max_ki"
        epilogue = f"""
        if (sg < 6u) {{
            const uint gh = sg >> 1;      // 0..2
            const uint b = sg & 1u;       // 0..1
            const uint g0 = b * 64u + lane * 2u;
            float M0 = -INFINITY;
            for (uint s = 0u; s < {_TQ4_SPLITK_SG}u; ++s) {{
                if (tl[s][gh] > 0.0f) M0 = max(M0, tm[s][gh]);
            }}
            float L0 = 0.0f, Aa = 0.0f, Ab = 0.0f;
            for (uint s = 0u; s < {_TQ4_SPLITK_SG}u; ++s) {{
                if (tl[s][gh] > 0.0f) {{
                    const float w = metal::exp(tm[s][gh] - M0);
                    L0 = metal::fma(tl[s][gh], w, L0);
                    Aa = metal::fma(ta[s][gh][g0],      w, Aa);
                    Ab = metal::fma(ta[s][gh][g0 + 1u], w, Ab);
                }}
            }}
            const uint head = h0 + gh;
            const float sink = sinks[ulong(t_idx) * 24ul + ulong(head)];
            const float M = (L0 > 0.0f) ? max(sink, M0) : sink;
            float L = metal::exp(sink - M);
            float ga = 0.0f;
            float gb = 0.0f;
            if (L0 > 0.0f) {{
                const float w = metal::exp(M0 - M);
                L  = metal::fma(L0, w, L);
                ga = metal::fma(Aa, w, ga);
                gb = metal::fma(Ab, w, gb);
            }}
            const float inv_l = 1.0f / L;
            ga *= inv_l;
            gb *= inv_l;
            tq4_fwht64(ga, gb, lane);
            const float va = float(bfloat16_t(ga * tq4_sign(g0)));
            const float vb = float(bfloat16_t(gb * tq4_sign(g0 + 1u)));
            const ulong g_off = ulong(t_idx) * 3072ul + ulong(head) * 128ul + ulong(g0);
            const float sig_a = 1.0f / (1.0f + metal::exp(-float(gate[g_off])));
            const float sig_b = 1.0f / (1.0f + metal::exp(-float(gate[g_off + 1u])));
            out[g_off]      = bfloat16_t(va * sig_a);
            out[g_off + 1u] = bfloat16_t(vb * sig_b);
        }}
        """
    else:
        blk_hdr = f"""
        const uint blk = threadgroup_position_in_grid.x;
        const uint kv_head = threadgroup_position_in_grid.y; // 0..7
        const uint t_idx = threadgroup_position_in_grid.z;   // 0..B-1
        const int start = int(blk) * {_TQ4_SPLITK_BS};
        """
        end_expr = f"min(start + {_TQ4_SPLITK_BS}, max_ki)"
        epilogue = f"""
        const uint nblocks = threadgroups_per_grid.x;
        for (uint c = tid; c < 384u; c += {_TQ4_SPLITK_SG * 32}u) {{
            const uint gh = c >> 7;
            const uint d = c & 127u;
            float M0 = -INFINITY;
            for (uint s = 0u; s < {_TQ4_SPLITK_SG}u; ++s) {{
                if (tl[s][gh] > 0.0f) M0 = max(M0, tm[s][gh]);
            }}
            float L0 = 0.0f, A0 = 0.0f;
            for (uint s = 0u; s < {_TQ4_SPLITK_SG}u; ++s) {{
                if (tl[s][gh] > 0.0f) {{
                    const float w = metal::exp(tm[s][gh] - M0);
                    L0 = metal::fma(tl[s][gh], w, L0);
                    A0 = metal::fma(ta[s][gh][d], w, A0);
                }}
            }}
            const ulong row = (ulong(t_idx) * ulong(nblocks) + ulong(blk)) * 24ul + ulong(h0 + gh);
            part_acc[row * 128ul + ulong(d)] = A0;
            if (d == 0u) {{
                part_max[row] = M0;
                part_sum[row] = L0;
            }}
        }}
        """

    if use_qjl:
        qjl_q_load = """
        const float j0a0 = q_qjl[q_base + ulong(g0_0)];
        const float j0b0 = q_qjl[q_base + ulong(g0_0 + 1u)];
        const float j0a1 = q_qjl[q_base + ulong(g0_1)];
        const float j0b1 = q_qjl[q_base + ulong(g0_1 + 1u)];

        const float j1a0 = q_qjl[q_base + 128ul + ulong(g0_0)];
        const float j1b0 = q_qjl[q_base + 128ul + ulong(g0_0 + 1u)];
        const float j1a1 = q_qjl[q_base + 128ul + ulong(g0_1)];
        const float j1b1 = q_qjl[q_base + 128ul + ulong(g0_1 + 1u)];

        const float j2a0 = q_qjl[q_base + 256ul + ulong(g0_0)];
        const float j2b0 = q_qjl[q_base + 256ul + ulong(g0_0 + 1u)];
        const float j2a1 = q_qjl[q_base + 256ul + ulong(g0_1)];
        const float j2b1 = q_qjl[q_base + 256ul + ulong(g0_1 + 1u)];
        """
        qjl_inner = """
            const ulong qb_off = (ulong(ki) * 8ul + ulong(kv_head)) * 4ul;
            const uint m0a = k_qjl_bits[qb_off + 0ul];
            const uint m0b = k_qjl_bits[qb_off + 1ul];
            const uint m1a = k_qjl_bits[qb_off + 2ul];
            const uint m1b = k_qjl_bits[qb_off + 3ul];
            const float gq0 = float(k_qjl_norms[ks_off]);
            const float gq1 = float(k_qjl_norms[ks_off + 1ul]);
            const float s0a = ((m0a >> lane) & 1u) ? gq0 : -gq0;
            const float s0b = ((m0b >> lane) & 1u) ? gq0 : -gq0;
            const float s1a = ((m1a >> lane) & 1u) ? gq1 : -gq1;
            const float s1b = ((m1b >> lane) & 1u) ? gq1 : -gq1;
            p0 += j0a0 * s0a + j0b0 * s0b + j0a1 * s1a + j0b1 * s1b;
            p1 += j1a0 * s0a + j1b0 * s0b + j1a1 * s1a + j1b1 * s1b;
            p2 += j2a0 * s0a + j2b0 * s0b + j2a1 * s1a + j2b1 * s1b;
        """
    else:
        qjl_q_load = ""
        qjl_inner = ""

    return f"""
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = thread_position_in_threadgroup.x;

        // 12,544 B TG SRAM (< 15 KB, preserves G13 2-TG/core occupancy)
        threadgroup float cb[16];
        threadgroup float tm[{_TQ4_SPLITK_SG}][3];
        threadgroup float tl[{_TQ4_SPLITK_SG}][3];
        threadgroup float ta[{_TQ4_SPLITK_SG}][3][128];
        if (tid < 16u) cb[tid] = kTq4Centroids[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int n_valid = meta[0];
        const int k_start_abs = meta[3];
        {blk_hdr}
        const int q_abs = meta[2] + int(t_idx);
        const int max_ki = max(0, min(n_valid, q_abs - k_start_abs + 1));
        const int end = {end_expr};
        const int rel_ext = int(rel_proj_t_shape[0]);
        const uint h0 = kv_head * 3u;

        // Directly load pre-prepared q_rel & q_rot (ZERO FWHT-64 / L2-clip / log-scale per Split-K block!).
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
        if (lane < 16u) {{
            const ulong r_base = (ulong(t_idx) * 24ul + ulong(h0)) * 16ul + ulong(lane);
            r0 = q_rel[r_base];
            r1 = q_rel[r_base + 16ul];
            r2 = q_rel[r_base + 32ul];
        }}
        const ulong q_base = (ulong(t_idx) * 24ul + ulong(h0)) * 128ul;
        const uint g0_0 = lane * 2u;
        const uint g0_1 = 64u + lane * 2u;

        const float q0a0 = q_rot[q_base + ulong(g0_0)];
        const float q0b0 = q_rot[q_base + ulong(g0_0 + 1u)];
        const float q0a1 = q_rot[q_base + ulong(g0_1)];
        const float q0b1 = q_rot[q_base + ulong(g0_1 + 1u)];

        const float q1a0 = q_rot[q_base + 128ul + ulong(g0_0)];
        const float q1b0 = q_rot[q_base + 128ul + ulong(g0_0 + 1u)];
        const float q1a1 = q_rot[q_base + 128ul + ulong(g0_1)];
        const float q1b1 = q_rot[q_base + 128ul + ulong(g0_1 + 1u)];

        const float q2a0 = q_rot[q_base + 256ul + ulong(g0_0)];
        const float q2b0 = q_rot[q_base + 256ul + ulong(g0_0 + 1u)];
        const float q2a1 = q_rot[q_base + 256ul + ulong(g0_1)];
        const float q2b1 = q_rot[q_base + 256ul + ulong(g0_1 + 1u)];
        {qjl_q_load}

        float m0 = -INFINITY, l0 = 0.0f, o0a0 = 0.0f, o0b0 = 0.0f, o0a1 = 0.0f, o0b1 = 0.0f;
        float m1 = -INFINITY, l1 = 0.0f, o1a0 = 0.0f, o1b0 = 0.0f, o1a1 = 0.0f, o1b1 = 0.0f;
        float m2 = -INFINITY, l2 = 0.0f, o2a0 = 0.0f, o2b0 = 0.0f, o2a1 = 0.0f, o2b1 = 0.0f;

        // Split block cleanly into [start, hist_end) (historical-only, dist >= rel_ext)
        // and [hist_end, end) (relative-band, 0 <= dist < rel_ext guaranteed).
        const int hist_end = (rel_ext > 0)
            ? min(end, max(start, q_abs - k_start_abs - rel_ext + 1))
            : end;
        int ki = start + int(sg);

        // Phase 1: Pure historical-only fast loop (ZERO rel_proj_t loads, dist checks, or FMAs!)
        for (; ki < hist_end; ki += {_TQ4_SPLITK_SG}) {{
            const ulong kc_off = (ulong(ki) * 8ul + ulong(kv_head)) * 64ul;
            const ulong ks_off = (ulong(ki) * 8ul + ulong(kv_head)) * 2ul;

            const uint8_t bk0 = k_codes[kc_off + ulong(lane)];
            const uint8_t bk1 = k_codes[kc_off + 32ul + ulong(lane)];
            const float sk0 = float(k_scales[ks_off]);
            const float sk1 = float(k_scales[ks_off + 1ul]);
            const float ka0 = cb[bk0 & 0x0Fu] * sk0;
            const float kb0 = cb[bk0 >> 4]    * sk0;
            const float ka1 = cb[bk1 & 0x0Fu] * sk1;
            const float kb1 = cb[bk1 >> 4]    * sk1;

            float p0 = q0a0 * ka0 + q0b0 * kb0 + q0a1 * ka1 + q0b1 * kb1;
            float p1 = q1a0 * ka0 + q1b0 * kb0 + q1a1 * ka1 + q1b1 * kb1;
            float p2 = q2a0 * ka0 + q2b0 * kb0 + q2a1 * ka1 + q2b1 * kb1;
            {qjl_inner}
            const float s0 = metal::simd_sum(p0);
            const float s1 = metal::simd_sum(p1);
            const float s2 = metal::simd_sum(p2);

            const uint8_t bv0 = v_codes[kc_off + ulong(lane)];
            const uint8_t bv1 = v_codes[kc_off + 32ul + ulong(lane)];
            const float sv0 = float(v_scales[ks_off]);
            const float sv1 = float(v_scales[ks_off + 1ul]);
            const float va0 = cb[bv0 & 0x0Fu] * sv0;
            const float vb0 = cb[bv0 >> 4]    * sv0;
            const float va1 = cb[bv1 & 0x0Fu] * sv1;
            const float vb1 = cb[bv1 >> 4]    * sv1;

            const float nm0 = max(m0, s0);
            const float a0 = (l0 > 0.0f) ? metal::exp(m0 - nm0) : 0.0f;
            const float w0 = metal::exp(s0 - nm0);
            l0 = l0 * a0 + w0;
            o0a0 = metal::fma(w0, va0, o0a0 * a0); o0b0 = metal::fma(w0, vb0, o0b0 * a0);
            o0a1 = metal::fma(w0, va1, o0a1 * a0); o0b1 = metal::fma(w0, vb1, o0b1 * a0);
            m0 = nm0;

            const float nm1 = max(m1, s1);
            const float a1 = (l1 > 0.0f) ? metal::exp(m1 - nm1) : 0.0f;
            const float w1 = metal::exp(s1 - nm1);
            l1 = l1 * a1 + w1;
            o1a0 = metal::fma(w1, va0, o1a0 * a1); o1b0 = metal::fma(w1, vb0, o1b0 * a1);
            o1a1 = metal::fma(w1, va1, o1a1 * a1); o1b1 = metal::fma(w1, vb1, o1b1 * a1);
            m1 = nm1;

            const float nm2 = max(m2, s2);
            const float a2 = (l2 > 0.0f) ? metal::exp(m2 - nm2) : 0.0f;
            const float w2 = metal::exp(s2 - nm2);
            l2 = l2 * a2 + w2;
            o2a0 = metal::fma(w2, va0, o2a0 * a2); o2b0 = metal::fma(w2, vb0, o2b0 * a2);
            o2a1 = metal::fma(w2, va1, o2a1 * a2); o2b1 = metal::fma(w2, vb1, o2b1 * a2);
            m2 = nm2;
        }}

        // Phase 2: Relative-band loop (0 <= dist < rel_ext guaranteed -> no dist bounds branch!)
        for (; ki < end; ki += {_TQ4_SPLITK_SG}) {{
            const int dist = q_abs - (k_start_abs + ki);
            const ulong kc_off = (ulong(ki) * 8ul + ulong(kv_head)) * 64ul;
            const ulong ks_off = (ulong(ki) * 8ul + ulong(kv_head)) * 2ul;

            const uint8_t bk0 = k_codes[kc_off + ulong(lane)];
            const uint8_t bk1 = k_codes[kc_off + 32ul + ulong(lane)];
            const float sk0 = float(k_scales[ks_off]);
            const float sk1 = float(k_scales[ks_off + 1ul]);
            const float ka0 = cb[bk0 & 0x0Fu] * sk0;
            const float kb0 = cb[bk0 >> 4]    * sk0;
            const float ka1 = cb[bk1 & 0x0Fu] * sk1;
            const float kb1 = cb[bk1 >> 4]    * sk1;

            float p0 = q0a0 * ka0 + q0b0 * kb0 + q0a1 * ka1 + q0b1 * kb1;
            float p1 = q1a0 * ka0 + q1b0 * kb0 + q1a1 * ka1 + q1b1 * kb1;
            float p2 = q2a0 * ka0 + q2b0 * kb0 + q2a1 * ka1 + q2b1 * kb1;
            {qjl_inner}
            if (lane < 16u) {{
                const float rp = rel_proj_t[ulong(dist) * 16ul + ulong(lane)];
                p0 = metal::fma(r0, rp, p0);
                p1 = metal::fma(r1, rp, p1);
                p2 = metal::fma(r2, rp, p2);
            }}
            const float s0 = metal::simd_sum(p0);
            const float s1 = metal::simd_sum(p1);
            const float s2 = metal::simd_sum(p2);

            const uint8_t bv0 = v_codes[kc_off + ulong(lane)];
            const uint8_t bv1 = v_codes[kc_off + 32ul + ulong(lane)];
            const float sv0 = float(v_scales[ks_off]);
            const float sv1 = float(v_scales[ks_off + 1ul]);
            const float va0 = cb[bv0 & 0x0Fu] * sv0;
            const float vb0 = cb[bv0 >> 4]    * sv0;
            const float va1 = cb[bv1 & 0x0Fu] * sv1;
            const float vb1 = cb[bv1 >> 4]    * sv1;

            const float nm0 = max(m0, s0);
            const float a0 = (l0 > 0.0f) ? metal::exp(m0 - nm0) : 0.0f;
            const float w0 = metal::exp(s0 - nm0);
            l0 = l0 * a0 + w0;
            o0a0 = metal::fma(w0, va0, o0a0 * a0); o0b0 = metal::fma(w0, vb0, o0b0 * a0);
            o0a1 = metal::fma(w0, va1, o0a1 * a0); o0b1 = metal::fma(w0, vb1, o0b1 * a0);
            m0 = nm0;

            const float nm1 = max(m1, s1);
            const float a1 = (l1 > 0.0f) ? metal::exp(m1 - nm1) : 0.0f;
            const float w1 = metal::exp(s1 - nm1);
            l1 = l1 * a1 + w1;
            o1a0 = metal::fma(w1, va0, o1a0 * a1); o1b0 = metal::fma(w1, vb0, o1b0 * a1);
            o1a1 = metal::fma(w1, va1, o1a1 * a1); o1b1 = metal::fma(w1, vb1, o1b1 * a1);
            m1 = nm1;

            const float nm2 = max(m2, s2);
            const float a2 = (l2 > 0.0f) ? metal::exp(m2 - nm2) : 0.0f;
            const float w2 = metal::exp(s2 - nm2);
            l2 = l2 * a2 + w2;
            o2a0 = metal::fma(w2, va0, o2a0 * a2); o2b0 = metal::fma(w2, vb0, o2b0 * a2);
            o2a1 = metal::fma(w2, va1, o2a1 * a2); o2b1 = metal::fma(w2, vb1, o2b1 * a2);
            m2 = nm2;
        }}

        if (lane == 0u) {{
            tm[sg][0] = m0; tm[sg][1] = m1; tm[sg][2] = m2;
            tl[sg][0] = l0; tl[sg][1] = l1; tl[sg][2] = l2;
        }}
        ta[sg][0][g0_0] = o0a0; ta[sg][0][g0_0 + 1u] = o0b0;
        ta[sg][0][g0_1] = o0a1; ta[sg][0][g0_1 + 1u] = o0b1;
        ta[sg][1][g0_0] = o1a0; ta[sg][1][g0_0 + 1u] = o1b0;
        ta[sg][1][g0_1] = o1a1; ta[sg][1][g0_1 + 1u] = o1b1;
        ta[sg][2][g0_0] = o2a0; ta[sg][2][g0_0 + 1u] = o2b0;
        ta[sg][2][g0_1] = o2a1; ta[sg][2][g0_1 + 1u] = o2b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {epilogue}
    """


def _tq4_v2_decode_multi_body(single_block: bool, use_qjl: bool, bq_tile: int) -> str:
    """TQ4 V2 Multi-Query (`BQ=2..3`) shared KV scan kernel (< 13.2 KB TG SRAM, 0.0 bit-exact vs B=1).

    Each threadgroup loads & decodes each K/V vector ONCE and scores it against `BQ` consecutive
    query rows (`BQ * 3` GQA query heads) simultaneously. Aliases a single 12,288 B `smem[3072]`
    buffer across Phase A (bank-conflict-free pre-rotated Q + optional QJL Q) and Phase B (per-query
    SIMD-group reduction scratch `ta[8][3][128]`), keeping total TG SRAM strictly <= 13,120 B
    (< 15 KB / G13 16 KB 2-TG/core occupancy cliff).
    """
    assert bq_tile in (2, 3), f"bq_tile must be 2 or 3, got {bq_tile}"
    if single_block:
        blk_hdr = f"""
        const uint kv_head = threadgroup_position_in_grid.x;        // 0..7
        const uint t_base = threadgroup_position_in_grid.y * {bq_tile}u;
        const int start = 0;
        """
        end_min_expr = "max_ki_arr[0]"
        end_max_expr = f"max_ki_arr[{bq_tile - 1}u]"
        epilogue_inner = f"""
            if (sg < 6u) {{
                const uint gh = sg >> 1;      // 0..2
                const uint b = sg & 1u;       // 0..1
                const uint g0 = b * 64u + lane * 2u;
                float M0 = -INFINITY;
                for (uint s = 0u; s < {_TQ4_SPLITK_SG}u; ++s) {{
                    if (tl[s][gh] > 0.0f) M0 = max(M0, tm[s][gh]);
                }}
                float L0 = 0.0f, Aa = 0.0f, Ab = 0.0f;
                for (uint s = 0u; s < {_TQ4_SPLITK_SG}u; ++s) {{
                    if (tl[s][gh] > 0.0f) {{
                        const float w = metal::exp(tm[s][gh] - M0);
                        L0 = metal::fma(tl[s][gh], w, L0);
                        const uint s_off = s * 384u + gh * 128u + g0;
                        Aa = metal::fma(smem[s_off],      w, Aa);
                        Ab = metal::fma(smem[s_off + 1u], w, Ab);
                    }}
                }}
                const uint head = h0 + gh;
                const float sink = sinks[ulong(t_idx) * 24ul + ulong(head)];
                const float M = (L0 > 0.0f) ? max(sink, M0) : sink;
                float L = metal::exp(sink - M);
                float ga = 0.0f;
                float gb = 0.0f;
                if (L0 > 0.0f) {{
                    const float w = metal::exp(M0 - M);
                    L  = metal::fma(L0, w, L);
                    ga = metal::fma(Aa, w, ga);
                    gb = metal::fma(Ab, w, gb);
                }}
                const float inv_l = 1.0f / L;
                ga *= inv_l;
                gb *= inv_l;
                tq4_fwht64(ga, gb, lane);
                const float va = float(bfloat16_t(ga * tq4_sign(g0)));
                const float vb = float(bfloat16_t(gb * tq4_sign(g0 + 1u)));
                const ulong g_off = ulong(t_idx) * 3072ul + ulong(head) * 128ul + ulong(g0);
                const float sig_a = 1.0f / (1.0f + metal::exp(-float(gate[g_off])));
                const float sig_b = 1.0f / (1.0f + metal::exp(-float(gate[g_off + 1u])));
                out[g_off]      = bfloat16_t(va * sig_a);
                out[g_off + 1u] = bfloat16_t(vb * sig_b);
            }}
        """
    else:
        blk_hdr = f"""
        const uint blk = threadgroup_position_in_grid.x;
        const uint kv_head = threadgroup_position_in_grid.y;        // 0..7
        const uint t_base = threadgroup_position_in_grid.z * {bq_tile}u;
        const int start = int(blk) * {_TQ4_SPLITK_BS};
        """
        end_min_expr = f"min(start + {_TQ4_SPLITK_BS}, max_ki_arr[0])"
        end_max_expr = f"min(start + {_TQ4_SPLITK_BS}, max_ki_arr[{bq_tile - 1}u])"
        epilogue_inner = f"""
            const uint nblocks = threadgroups_per_grid.x;
            for (uint c = tid; c < 384u; c += {_TQ4_SPLITK_SG * 32}u) {{
                const uint gh = c >> 7;
                const uint d = c & 127u;
                float M0 = -INFINITY;
                for (uint s = 0u; s < {_TQ4_SPLITK_SG}u; ++s) {{
                    if (tl[s][gh] > 0.0f) M0 = max(M0, tm[s][gh]);
                }}
                float L0 = 0.0f, A0 = 0.0f;
                for (uint s = 0u; s < {_TQ4_SPLITK_SG}u; ++s) {{
                    if (tl[s][gh] > 0.0f) {{
                        const float w = metal::exp(tm[s][gh] - M0);
                        L0 = metal::fma(tl[s][gh], w, L0);
                        A0 = metal::fma(smem[s * 384u + gh * 128u + d], w, A0);
                    }}
                }}
                const ulong row = (ulong(t_idx) * ulong(nblocks) + ulong(blk)) * 24ul + ulong(h0 + gh);
                part_acc[row * 128ul + ulong(d)] = A0;
                if (d == 0u) {{
                    part_max[row] = M0;
                    part_sum[row] = L0;
                }}
            }}
        """

    if use_qjl:
        qjl_stage = f"""
        for (uint qh = sg; qh < {bq_tile * 3}u; qh += {_TQ4_SPLITK_SG}u) {{
            const uint ql = qh / 3u;
            const uint gh = qh - ql * 3u;
            const uint t_c = min(t_base + ql, B_tot - 1u);
            const ulong qb = (ulong(t_c) * 24ul + ulong(h0 + gh)) * 128ul;
            const uint jb = {bq_tile * 384}u + qh * 128u;
            smem[jb +  0u + lane] = q_qjl[qb + ulong(g0_0)];
            smem[jb + 32u + lane] = q_qjl[qb + ulong(g0_0 + 1u)];
            smem[jb + 64u + lane] = q_qjl[qb + ulong(g0_1)];
            smem[jb + 96u + lane] = q_qjl[qb + ulong(g0_1 + 1u)];
        }}
        """
        qjl_load_once = """
            const ulong qb_off = (ulong(ki) * 8ul + ulong(kv_head)) * 4ul;
            const uint m0a = k_qjl_bits[qb_off + 0ul];
            const uint m0b = k_qjl_bits[qb_off + 1ul];
            const uint m1a = k_qjl_bits[qb_off + 2ul];
            const uint m1b = k_qjl_bits[qb_off + 3ul];
            const float gq0 = float(k_qjl_norms[ks_off]);
            const float gq1 = float(k_qjl_norms[ks_off + 1ul]);
            const float s0a = ((m0a >> lane) & 1u) ? gq0 : -gq0;
            const float s0b = ((m0b >> lane) & 1u) ? gq0 : -gq0;
            const float s1a = ((m1a >> lane) & 1u) ? gq1 : -gq1;
            const float s1b = ((m1b >> lane) & 1u) ? gq1 : -gq1;
        """
        qjl_dot_sb = f"""
                    const uint jb = {bq_tile * 384}u + sb;
                    p += smem[jb + lane] * s0a + smem[jb + 32u + lane] * s0b
                       + smem[jb + 64u + lane] * s1a + smem[jb + 96u + lane] * s1b;
        """
    else:
        qjl_stage = ""
        qjl_load_once = ""
        qjl_dot_sb = ""

    return f"""
        constexpr uint BQ = {bq_tile}u;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = thread_position_in_threadgroup.x;

        // Total TG SRAM: 64 + 96 + 96 + (BQ*192) + 12,288 <= 13,120 B (< 15 KB G13 occupancy limit!)
        threadgroup float cb[16];
        threadgroup float tm[{_TQ4_SPLITK_SG}][3];
        threadgroup float tl[{_TQ4_SPLITK_SG}][3];
        threadgroup float r_s[BQ][3][16];
        threadgroup float smem[3072];

        const uint B_tot = uint(q_rot_shape[0]);
        const int n_valid = meta[0];
        const int k_start_abs = meta[3];
        const int rel_ext = int(rel_proj_t_shape[0]);
        {blk_hdr}
        const uint h0 = kv_head * 3u;
        const uint g0_0 = lane * 2u;
        const uint g0_1 = 64u + lane * 2u;

        // Phase A cooperative stage: cb[16], r_s[BQ][3][16], and bank-conflict-free q_rot (+ q_qjl) in smem.
        if (tid < 16u) cb[tid] = kTq4Centroids[tid];
        for (uint i = tid; i < BQ * 48u; i += {_TQ4_SPLITK_SG * 32}u) {{
            const uint ql = i / 48u;
            const uint rem = i - ql * 48u;
            const uint gh = rem >> 4;
            const uint d = rem & 15u;
            const uint t_c = min(t_base + ql, B_tot - 1u);
            r_s[ql][gh][d] = q_rel[(ulong(t_c) * 24ul + ulong(h0 + gh)) * 16ul + ulong(d)];
        }}
        for (uint qh = sg; qh < BQ * 3u; qh += {_TQ4_SPLITK_SG}u) {{
            const uint ql = qh / 3u;
            const uint gh = qh - ql * 3u;
            const uint t_c = min(t_base + ql, B_tot - 1u);
            const ulong qb = (ulong(t_c) * 24ul + ulong(h0 + gh)) * 128ul;
            const uint sb = qh * 128u;
            smem[sb +  0u + lane] = q_rot[qb + ulong(g0_0)];
            smem[sb + 32u + lane] = q_rot[qb + ulong(g0_0 + 1u)];
            smem[sb + 64u + lane] = q_rot[qb + ulong(g0_1)];
            smem[sb + 96u + lane] = q_rot[qb + ulong(g0_1 + 1u)];
        }}
        {qjl_stage}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int q_abs_arr[BQ];
        int max_ki_arr[BQ];
        #pragma unroll
        for (uint ql = 0u; ql < BQ; ++ql) {{
            const uint t_c = min(t_base + ql, B_tot - 1u);
            q_abs_arr[ql] = meta[2] + int(t_c);
            max_ki_arr[ql] = max(0, min(n_valid, q_abs_arr[ql] - k_start_abs + 1));
        }}
        const int end_min = {end_min_expr};
        const int end_max = {end_max_expr};
        const int hist_end = (rel_ext > 0)
            ? min(end_min, max(start, q_abs_arr[0] - k_start_abs - rel_ext + 1))
            : end_min;

        float m[BQ][3];
        float l[BQ][3];
        float oa0[BQ][3], ob0[BQ][3], oa1[BQ][3], ob1[BQ][3];
        #pragma unroll
        for (uint ql = 0u; ql < BQ; ++ql) {{
            #pragma unroll
            for (uint gh = 0u; gh < 3u; ++gh) {{
                m[ql][gh] = -INFINITY;
                l[ql][gh] = 0.0f;
                oa0[ql][gh] = 0.0f; ob0[ql][gh] = 0.0f;
                oa1[ql][gh] = 0.0f; ob1[ql][gh] = 0.0f;
            }}
        }}

        int ki = start + int(sg);

        // Loop 1: Pure historical-only shared KV scan (all BQ queries visible, dist >= rel_ext for all!)
        for (; ki < hist_end; ki += {_TQ4_SPLITK_SG}) {{
            const ulong kc_off = (ulong(ki) * 8ul + ulong(kv_head)) * 64ul;
            const ulong ks_off = (ulong(ki) * 8ul + ulong(kv_head)) * 2ul;

            const uint8_t bk0 = k_codes[kc_off + ulong(lane)];
            const uint8_t bk1 = k_codes[kc_off + 32ul + ulong(lane)];
            const float sk0 = float(k_scales[ks_off]);
            const float sk1 = float(k_scales[ks_off + 1ul]);
            const float ka0 = cb[bk0 & 0x0Fu] * sk0;
            const float kb0 = cb[bk0 >> 4]    * sk0;
            const float ka1 = cb[bk1 & 0x0Fu] * sk1;
            const float kb1 = cb[bk1 >> 4]    * sk1;
            {qjl_load_once}

            float scores[BQ][3];
            #pragma unroll
            for (uint ql = 0u; ql < BQ; ++ql) {{
                #pragma unroll
                for (uint gh = 0u; gh < 3u; ++gh) {{
                    const uint sb = (ql * 3u + gh) * 128u;
                    float p = smem[sb + lane] * ka0 + smem[sb + 32u + lane] * kb0
                            + smem[sb + 64u + lane] * ka1 + smem[sb + 96u + lane] * kb1;
                    {qjl_dot_sb}
                    scores[ql][gh] = metal::simd_sum(p);
                }}
            }}

            const uint8_t bv0 = v_codes[kc_off + ulong(lane)];
            const uint8_t bv1 = v_codes[kc_off + 32ul + ulong(lane)];
            const float sv0 = float(v_scales[ks_off]);
            const float sv1 = float(v_scales[ks_off + 1ul]);
            const float va0 = cb[bv0 & 0x0Fu] * sv0;
            const float vb0 = cb[bv0 >> 4]    * sv0;
            const float va1 = cb[bv1 & 0x0Fu] * sv1;
            const float vb1 = cb[bv1 >> 4]    * sv1;

            #pragma unroll
            for (uint ql = 0u; ql < BQ; ++ql) {{
                #pragma unroll
                for (uint gh = 0u; gh < 3u; ++gh) {{
                    const float sc = scores[ql][gh];
                    const float nm = max(m[ql][gh], sc);
                    const float a = (l[ql][gh] > 0.0f) ? metal::exp(m[ql][gh] - nm) : 0.0f;
                    const float w = metal::exp(sc - nm);
                    l[ql][gh] = l[ql][gh] * a + w;
                    oa0[ql][gh] = metal::fma(w, va0, oa0[ql][gh] * a);
                    ob0[ql][gh] = metal::fma(w, vb0, ob0[ql][gh] * a);
                    oa1[ql][gh] = metal::fma(w, va1, oa1[ql][gh] * a);
                    ob1[ql][gh] = metal::fma(w, vb1, ob1[ql][gh] * a);
                    m[ql][gh] = nm;
                }}
            }}
        }}

        // Loop 2: Relative-band common-visible shared KV scan (all BQ queries visible, dist >= 0 guaranteed)
        for (; ki < end_min; ki += {_TQ4_SPLITK_SG}) {{
            const ulong kc_off = (ulong(ki) * 8ul + ulong(kv_head)) * 64ul;
            const ulong ks_off = (ulong(ki) * 8ul + ulong(kv_head)) * 2ul;

            const uint8_t bk0 = k_codes[kc_off + ulong(lane)];
            const uint8_t bk1 = k_codes[kc_off + 32ul + ulong(lane)];
            const float sk0 = float(k_scales[ks_off]);
            const float sk1 = float(k_scales[ks_off + 1ul]);
            const float ka0 = cb[bk0 & 0x0Fu] * sk0;
            const float kb0 = cb[bk0 >> 4]    * sk0;
            const float ka1 = cb[bk1 & 0x0Fu] * sk1;
            const float kb1 = cb[bk1 >> 4]    * sk1;
            {qjl_load_once}

            float scores[BQ][3];
            #pragma unroll
            for (uint ql = 0u; ql < BQ; ++ql) {{
                const int dist = q_abs_arr[ql] - (k_start_abs + ki);
                const bool has_rel = (dist < rel_ext) && (lane < 16u);
                const float rp = has_rel ? rel_proj_t[ulong(dist) * 16ul + ulong(lane)] : 0.0f;
                #pragma unroll
                for (uint gh = 0u; gh < 3u; ++gh) {{
                    const uint sb = (ql * 3u + gh) * 128u;
                    float p = smem[sb + lane] * ka0 + smem[sb + 32u + lane] * kb0
                            + smem[sb + 64u + lane] * ka1 + smem[sb + 96u + lane] * kb1;
                    {qjl_dot_sb}
                    if (has_rel) {{
                        p = metal::fma(r_s[ql][gh][lane], rp, p);
                    }}
                    scores[ql][gh] = metal::simd_sum(p);
                }}
            }}

            const uint8_t bv0 = v_codes[kc_off + ulong(lane)];
            const uint8_t bv1 = v_codes[kc_off + 32ul + ulong(lane)];
            const float sv0 = float(v_scales[ks_off]);
            const float sv1 = float(v_scales[ks_off + 1ul]);
            const float va0 = cb[bv0 & 0x0Fu] * sv0;
            const float vb0 = cb[bv0 >> 4]    * sv0;
            const float va1 = cb[bv1 & 0x0Fu] * sv1;
            const float vb1 = cb[bv1 >> 4]    * sv1;

            #pragma unroll
            for (uint ql = 0u; ql < BQ; ++ql) {{
                #pragma unroll
                for (uint gh = 0u; gh < 3u; ++gh) {{
                    const float sc = scores[ql][gh];
                    const float nm = max(m[ql][gh], sc);
                    const float a = (l[ql][gh] > 0.0f) ? metal::exp(m[ql][gh] - nm) : 0.0f;
                    const float w = metal::exp(sc - nm);
                    l[ql][gh] = l[ql][gh] * a + w;
                    oa0[ql][gh] = metal::fma(w, va0, oa0[ql][gh] * a);
                    ob0[ql][gh] = metal::fma(w, vb0, ob0[ql][gh] * a);
                    oa1[ql][gh] = metal::fma(w, va1, oa1[ql][gh] * a);
                    ob1[ql][gh] = metal::fma(w, vb1, ob1[ql][gh] * a);
                    m[ql][gh] = nm;
                }}
            }}
        }}

        // Loop 3: Causal tail (at most BQ - 1 <= 2 keys in the final Split-K block)
        for (; ki < end_max; ki += {_TQ4_SPLITK_SG}) {{
            const ulong kc_off = (ulong(ki) * 8ul + ulong(kv_head)) * 64ul;
            const ulong ks_off = (ulong(ki) * 8ul + ulong(kv_head)) * 2ul;

            const uint8_t bk0 = k_codes[kc_off + ulong(lane)];
            const uint8_t bk1 = k_codes[kc_off + 32ul + ulong(lane)];
            const float sk0 = float(k_scales[ks_off]);
            const float sk1 = float(k_scales[ks_off + 1ul]);
            const float ka0 = cb[bk0 & 0x0Fu] * sk0;
            const float kb0 = cb[bk0 >> 4]    * sk0;
            const float ka1 = cb[bk1 & 0x0Fu] * sk1;
            const float kb1 = cb[bk1 >> 4]    * sk1;
            {qjl_load_once}

            const uint8_t bv0 = v_codes[kc_off + ulong(lane)];
            const uint8_t bv1 = v_codes[kc_off + 32ul + ulong(lane)];
            const float sv0 = float(v_scales[ks_off]);
            const float sv1 = float(v_scales[ks_off + 1ul]);
            const float va0 = cb[bv0 & 0x0Fu] * sv0;
            const float vb0 = cb[bv0 >> 4]    * sv0;
            const float va1 = cb[bv1 & 0x0Fu] * sv1;
            const float vb1 = cb[bv1 >> 4]    * sv1;

            #pragma unroll
            for (uint ql = 0u; ql < BQ; ++ql) {{
                // `ki` and `max_ki_arr[ql]` are uniform across all 32 lanes of the SIMD group.
                if (ki < max_ki_arr[ql]) {{
                    const int dist = q_abs_arr[ql] - (k_start_abs + ki);
                    const bool has_rel = (dist >= 0) && (dist < rel_ext) && (lane < 16u);
                    const float rp = has_rel ? rel_proj_t[ulong(dist) * 16ul + ulong(lane)] : 0.0f;
                    #pragma unroll
                    for (uint gh = 0u; gh < 3u; ++gh) {{
                        const uint sb = (ql * 3u + gh) * 128u;
                        float p = smem[sb + lane] * ka0 + smem[sb + 32u + lane] * kb0
                                + smem[sb + 64u + lane] * ka1 + smem[sb + 96u + lane] * kb1;
                        {qjl_dot_sb}
                        if (has_rel) {{
                            p = metal::fma(r_s[ql][gh][lane], rp, p);
                        }}
                        const float sc = metal::simd_sum(p);
                        const float nm = max(m[ql][gh], sc);
                        const float a = (l[ql][gh] > 0.0f) ? metal::exp(m[ql][gh] - nm) : 0.0f;
                        const float w = metal::exp(sc - nm);
                        l[ql][gh] = l[ql][gh] * a + w;
                        oa0[ql][gh] = metal::fma(w, va0, oa0[ql][gh] * a);
                        ob0[ql][gh] = metal::fma(w, vb0, ob0[ql][gh] * a);
                        oa1[ql][gh] = metal::fma(w, va1, oa1[ql][gh] * a);
                        ob1[ql][gh] = metal::fma(w, vb1, ob1[ql][gh] * a);
                        m[ql][gh] = nm;
                    }}
                }}
            }}
        }}

        // Phase B: Sequential epilogue per query in tile, reusing smem[3072] as ta[8][3][128].
        for (uint ql = 0u; ql < BQ; ++ql) {{
            const uint t_idx = t_base + ql;
            if (t_idx >= B_tot) break;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) {{
                tm[sg][0] = m[ql][0]; tm[sg][1] = m[ql][1]; tm[sg][2] = m[ql][2];
                tl[sg][0] = l[ql][0]; tl[sg][1] = l[ql][1]; tl[sg][2] = l[ql][2];
            }}
            const uint ta_base = sg * 384u;
            smem[ta_base +   0u + g0_0]      = oa0[ql][0];
            smem[ta_base +   0u + g0_0 + 1u] = ob0[ql][0];
            smem[ta_base +   0u + g0_1]      = oa1[ql][0];
            smem[ta_base +   0u + g0_1 + 1u] = ob1[ql][0];
            smem[ta_base + 128u + g0_0]      = oa0[ql][1];
            smem[ta_base + 128u + g0_0 + 1u] = ob0[ql][1];
            smem[ta_base + 128u + g0_1]      = oa1[ql][1];
            smem[ta_base + 128u + g0_1 + 1u] = ob1[ql][1];
            smem[ta_base + 256u + g0_0]      = oa0[ql][2];
            smem[ta_base + 256u + g0_0 + 1u] = ob0[ql][2];
            smem[ta_base + 256u + g0_1]      = oa1[ql][2];
            smem[ta_base + 256u + g0_1 + 1u] = ob1[ql][2];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {epilogue_inner}
        }}
    """


_TQ4_V2_DECODE_P1_SRC = _tq4_v2_decode_b1_body(single_block=False, use_qjl=False)


@functools.lru_cache(maxsize=None)
def _get_tq4_v2_decode_single_kernel(use_qjl: bool, bq_tile: int):
    inputs = ["q_rot"]
    if use_qjl:
        inputs.append("q_qjl")
    inputs.extend(["q_rel", "k_codes", "k_scales"])
    if use_qjl:
        inputs.extend(["k_qjl_bits", "k_qjl_norms"])
    inputs.extend(["v_codes", "v_scales", "rel_proj_t", "sinks", "gate", "meta"])
    body = (
        _tq4_v2_decode_b1_body(single_block=True, use_qjl=use_qjl)
        if bq_tile == 1
        else _tq4_v2_decode_multi_body(single_block=True, use_qjl=use_qjl, bq_tile=bq_tile)
    )
    return mx.fast.metal_kernel(
        name=f"inkling2_tq4_v2_dec_1l_bq{bq_tile}_qjl{int(use_qjl)}",
        input_names=inputs,
        output_names=["out"],
        source=body,
        header=_TQ4_INKLING_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_tq4_v2_decode_splitk_partials_kernel(use_qjl: bool, bq_tile: int):
    inputs = ["q_rot"]
    if use_qjl:
        inputs.append("q_qjl")
    inputs.extend(["q_rel", "k_codes", "k_scales"])
    if use_qjl:
        inputs.extend(["k_qjl_bits", "k_qjl_norms"])
    inputs.extend(["v_codes", "v_scales", "rel_proj_t", "meta"])
    body = (
        _tq4_v2_decode_b1_body(single_block=False, use_qjl=use_qjl)
        if bq_tile == 1
        else _tq4_v2_decode_multi_body(single_block=False, use_qjl=use_qjl, bq_tile=bq_tile)
    )
    return mx.fast.metal_kernel(
        name=f"inkling2_tq4_v2_dec_sk_p_bq{bq_tile}_qjl{int(use_qjl)}",
        input_names=inputs,
        output_names=["part_max", "part_sum", "part_acc"],
        source=body,
        header=_TQ4_INKLING_HEADER,
        ensure_row_contiguous=True,
    )


def tq4_inkling_decode_v2(
    q_h: mx.array,
    k_codes: mx.array,
    k_scales: mx.array,
    v_codes: mx.array,
    v_scales: mx.array,
    r_raw: mx.array,
    rel_scale: mx.array,
    rel_proj_t: mx.array,
    sinks: mx.array,
    g_lin: mx.array,
    *,
    n_valid: int,
    q_start_abs: int,
    k_start_abs: int = 0,
    meta_mx: Optional[mx.array] = None,
    k_qjl_bits: Optional[mx.array] = None,
    k_qjl_norms: Optional[mx.array] = None,
) -> mx.array:
    """Astra TQ4 V2 decode/verify: pre-rotated Q + historical-only fast loop + multi-query KV sharing.

    Matches legacy `tq4_inkling_decode` bit-for-bit (0.0 max diff) across `B=1..7`, `S=1..131072`,
    and both `use_qjl=False` and `use_qjl=True`.
    """
    b = int(q_h.shape[0])
    if b == 0:
        return mx.zeros((0, 3072), dtype=mx.bfloat16)

    use_qjl = (k_qjl_bits is not None) and (k_qjl_norms is not None)
    if (k_qjl_bits is None) != (k_qjl_norms is None):
        raise ValueError("k_qjl_bits and k_qjl_norms must either both be provided or both be None")

    q_in = q_h.reshape(b, 24, 128)
    r_in = r_raw.reshape(b, 24, 16)
    rs_in = rel_scale.reshape(24, 16)
    if rs_in.dtype != mx.float32:
        rs_in = rs_in.astype(mx.float32)
    rp_in = rel_proj_t if rel_proj_t.dtype == mx.float32 else rel_proj_t.astype(mx.float32)
    sinks_in = sinks.reshape(b, 24)
    if sinks_in.dtype != mx.float32:
        sinks_in = sinks_in.astype(mx.float32)
    gate_in = g_lin.reshape(b, 3072)

    if meta_mx is not None:
        meta = meta_mx.reshape(4)
        if meta.dtype != mx.int32:
            meta = meta.astype(mx.int32)
        max_keys_py = int(n_valid)
    else:
        meta = mx.array([int(n_valid), 0, int(q_start_abs), int(k_start_abs)], dtype=mx.int32)
        max_keys_py = min(int(n_valid), max(0, int(q_start_abs) - int(k_start_abs) + b))

    # 1) Pre-rotate queries + prepare relative queries ONCE per (B, 24) heads!
    q_rot, q_rel, q_qjl = tq4_prepare_queries(
        q_in, r_in, rs_in, q_start_abs=int(q_start_abs), meta_mx=meta, use_qjl=use_qjl
    )

    if b == 1:
        bq_tile = 1
    elif b in (2, 4):
        bq_tile = 2
    else:
        bq_tile = 3
    n_q_tiles = (b + bq_tile - 1) // bq_tile

    nt = _TQ4_SPLITK_SG * 32
    v2_inps: List[mx.array] = [q_rot]
    if use_qjl:
        assert q_qjl is not None and k_qjl_bits is not None and k_qjl_norms is not None
        v2_inps.extend([q_qjl, q_rel, k_codes, k_scales, k_qjl_bits, k_qjl_norms])
    else:
        v2_inps.extend([q_rel, k_codes, k_scales])
    v2_inps.extend([v_codes, v_scales, rp_in])

    if max_keys_py <= _TQ4_SPLITK_BS:
        k1 = _get_tq4_v2_decode_single_kernel(use_qjl, bq_tile)
        return k1(
            inputs=[*v2_inps, sinks_in, gate_in, meta],
            grid=(8 * nt, n_q_tiles, 1),
            threadgroup=(nt, 1, 1),
            output_shapes=[(b, 3072)],
            output_dtypes=[mx.bfloat16],
        )[0]

    nblocks = (max_keys_py + _TQ4_SPLITK_BS - 1) // _TQ4_SPLITK_BS
    kp = _get_tq4_v2_decode_splitk_partials_kernel(use_qjl, bq_tile)
    pm, ps, pa = kp(
        inputs=[*v2_inps, meta],
        grid=(nblocks * nt, 8, n_q_tiles),
        threadgroup=(nt, 1, 1),
        output_shapes=[(b, nblocks, 24), (b, nblocks, 24), (b, nblocks, 24, 128)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    kc = _get_tq4_decode_splitk_combine_kernel(fast_mode=False)
    return kc(
        inputs=[pm, ps, pa, sinks_in, gate_in],
        grid=(24 * 64, b, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(b, 3072)],
        output_dtypes=[mx.bfloat16],
    )[0]


def tq4_inkling_decode(
    q_h: mx.array,
    k_codes: mx.array,
    k_scales: mx.array,
    v_codes: mx.array,
    v_scales: mx.array,
    r_raw: mx.array,
    rel_scale: mx.array,
    rel_proj_t: mx.array,
    sinks: mx.array,
    g_lin: mx.array,
    *,
    n_valid: int,
    q_start_abs: int,
    k_start_abs: int = 0,
    meta_mx: Optional[mx.array] = None,
    k_qjl_bits: Optional[mx.array] = None,
    k_qjl_norms: Optional[mx.array] = None,
) -> mx.array:
    """Fused Hadamard-domain Inkling global GQA decode directly over packed TQ4 KV buffers.

    Returns `[B, 3072]` bfloat16 (post-sigmoid gate), matching `gqa_online_decode_rel` math.
    Dispatches to Astra TQ4 V2 (`COASTLINE_INKLING_TQ4_V2`, default `auto` -> `1` on G13) unless
    `COASTLINE_TQ4_FAST=1` or `COASTLINE_INKLING_TQ4_V2=0`.
    """
    b = int(q_h.shape[0])
    if b == 0:
        return mx.zeros((0, 3072), dtype=mx.bfloat16)

    fast_mode = _resolve_tq4_fast_flag()
    if not fast_mode and _resolve_tq4_v2_flag():
        return tq4_inkling_decode_v2(
            q_h,
            k_codes,
            k_scales,
            v_codes,
            v_scales,
            r_raw,
            rel_scale,
            rel_proj_t,
            sinks,
            g_lin,
            n_valid=n_valid,
            q_start_abs=q_start_abs,
            k_start_abs=k_start_abs,
            meta_mx=meta_mx,
            k_qjl_bits=k_qjl_bits,
            k_qjl_norms=k_qjl_norms,
        )

    use_qjl = (k_qjl_bits is not None) and (k_qjl_norms is not None)
    if (k_qjl_bits is None) != (k_qjl_norms is None):
        raise ValueError("k_qjl_bits and k_qjl_norms must either both be provided or both be None")

    q_in = q_h.reshape(b, 24, 128)
    r_in = r_raw.reshape(b, 24, 16)
    rs_in = rel_scale.reshape(24, 16)
    if rs_in.dtype != mx.float32:
        rs_in = rs_in.astype(mx.float32)
    rp_in = rel_proj_t if rel_proj_t.dtype == mx.float32 else rel_proj_t.astype(mx.float32)
    sinks_in = sinks.reshape(b, 24)
    if sinks_in.dtype != mx.float32:
        sinks_in = sinks_in.astype(mx.float32)
    gate_in = g_lin.reshape(b, 3072)

    if meta_mx is not None:
        meta = meta_mx.reshape(4)
        if meta.dtype != mx.int32:
            meta = meta.astype(mx.int32)
        max_keys_py = int(n_valid)
    else:
        meta = mx.array([int(n_valid), 0, int(q_start_abs), int(k_start_abs)], dtype=mx.int32)
        max_keys_py = min(int(n_valid), max(0, int(q_start_abs) - int(k_start_abs) + b))

    nt = _TQ4_SPLITK_SG * 32
    kv_inps: List[mx.array] = [q_in, k_codes, k_scales]
    if use_qjl:
        assert k_qjl_bits is not None and k_qjl_norms is not None
        kv_inps.extend([k_qjl_bits, k_qjl_norms])
    kv_inps.extend([v_codes, v_scales, r_in, rs_in, rp_in])

    if max_keys_py <= _TQ4_SPLITK_BS:
        k1 = _get_tq4_decode_single_kernel(use_qjl, fast_mode=fast_mode)
        return k1(
            inputs=[*kv_inps, sinks_in, gate_in, meta],
            grid=(8 * nt, b, 1),
            threadgroup=(nt, 1, 1),
            output_shapes=[(b, 3072)],
            output_dtypes=[mx.bfloat16],
        )[0]

    nblocks = (max_keys_py + _TQ4_SPLITK_BS - 1) // _TQ4_SPLITK_BS
    kp = _get_tq4_decode_splitk_partials_kernel(use_qjl, fast_mode=fast_mode)
    pm, ps, pa = kp(
        inputs=[*kv_inps, meta],
        grid=(nblocks * nt, 8, b),
        threadgroup=(nt, 1, 1),
        output_shapes=[(b, nblocks, 24), (b, nblocks, 24), (b, nblocks, 24, 128)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    kc = _get_tq4_decode_splitk_combine_kernel(fast_mode=fast_mode)
    return kc(
        inputs=[pm, ps, pa, sinks_in, gate_in],
        grid=(24 * 64, b, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(b, 3072)],
        output_dtypes=[mx.bfloat16],
    )[0]


# ==============================================================================
# 3. Fused Hadamard-Domain Flash Prefill GQA Kernels (Zero Full-S FP16 Dequant)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_tq4_rotate_fwd_kernel(use_qjl: bool):
    qjl_code = r"""
  float ja = a * tq4_qjl_sign(g0);
  float jb = b * tq4_qjl_sign(g0 + 1u);
  tq4_fwht64(ja, jb, lane);
  out_qjl[base]      = half(ja);
  out_qjl[base + 1u] = half(jb);
    """ if use_qjl else ""
    src = f"""
  const uint blk_id = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint total_blks = uint(params[0]);
  if (blk_id >= total_blks) return;

  const uint local_blk = blk_id & 1u;
  const uint g0 = local_blk * 64u + lane * 2u;
  const size_t base = size_t(blk_id) * 64u + size_t(lane) * 2u;
  float a = float(x[base]) * tq4_sign(g0);
  float b = float(x[base + 1u]) * tq4_sign(g0 + 1u);
  tq4_fwht64(a, b, lane);
  out_rot[base]      = half(a);
  out_rot[base + 1u] = half(b);
  {qjl_code}
"""
    outputs = ["out_rot", "out_qjl"] if use_qjl else ["out_rot"]
    return mx.fast.metal_kernel(
        name=f"inkling2_tq4_rot_fwd_qjl{int(use_qjl)}",
        input_names=["x", "params"],
        output_names=outputs,
        source=src,
        header=_TQ4_INKLING_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_tq4_rotate_inv_kernel():
    src = r"""
  const uint blk_id = threadgroup_position_in_grid.y * 4u + simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint total_blks = uint(params[0]);
  if (blk_id >= total_blks) return;

  const uint local_blk = blk_id & 1u;
  const uint g0 = local_blk * 64u + lane * 2u;
  const size_t base = size_t(blk_id) * 64u + size_t(lane) * 2u;
  float a = x[base];
  float b = x[base + 1u];
  tq4_fwht64(a, b, lane);
  out[base]      = bfloat16_t(a * tq4_sign(g0));
  out[base + 1u] = bfloat16_t(b * tq4_sign(g0 + 1u));
"""
    return mx.fast.metal_kernel(
        name="inkling2_tq4_rot_inv_bf16",
        input_names=["x", "params"],
        output_names=["out"],
        source=src,
        header=_TQ4_INKLING_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_tq4_flash_prefill_kernel(use_qjl: bool):
    inputs = ["q_rot"]
    if use_qjl:
        inputs.append("q_qjl")
    inputs.extend(["k_codes", "k_scales"])
    if use_qjl:
        inputs.extend(["k_qjl_bits", "k_qjl_norms"])
    inputs.extend(["v_codes", "v_scales", "rel", "sinks", "sizes"])

    qjl_q_load = r"""
    simdgroup_half8x8 q_qjl_frag[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        half2 qv = half2(0.0h);
        if (row_ok) {
            const device half* qp = q_qjl + (size_t(row) * HQ + head) * D + db * 8 + fn;
            qv = half2(qp[0], qp[1]);
        }
        q_qjl_frag[db].thread_elements()[0] = qv.x;
        q_qjl_frag[db].thread_elements()[1] = qv.y;
    }
    """ if use_qjl else ""

    qjl_tile_step = r"""
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = int(tid); c < BK * 16; c += TG) {
            const int r = c >> 4;
            const int chunk = c & 15;
            const int blk = chunk >> 3;
            const int col = chunk * 8;
            const int key = k0 + r;
            half kf[8] = {0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h};
            if (key < S) {
                const size_t base_q = (size_t(key) * HKV + kv_head) * 4u + size_t(blk * 2);
                const size_t base_s = (size_t(key) * HKV + kv_head) * 2u + size_t(blk);
                const uint ma = k_qjl_bits[base_q];
                const uint mb = k_qjl_bits[base_q + 1u];
                const half gq = k_qjl_norms[base_s];
                const half ngq = -gq;
                const uint lane_base = uint((chunk & 7) * 4);
                for (int j = 0; j < 4; ++j) {
                    const uint ln = lane_base + uint(j);
                    kf[2 * j]     = ((ma >> ln) & 1u) ? gq : ngq;
                    kf[2 * j + 1] = ((mb >> ln) & 1u) ? gq : ngq;
                }
            }
            for (int j = 0; j < 8; ++j) {
                Ks[(col + j) * LDK + r] = kf[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {
            for (int kb = 0; kb < BK / 8; ++kb) {
                for (int db = 0; db < D / 8; ++db) {
                    simdgroup_half8x8 k_frag;
                    simdgroup_load(k_frag, Ks + db * 8 * LDK + kb * 8, LDK);
                    simdgroup_multiply_accumulate(scores[kb], q_qjl_frag[db], k_frag, scores[kb]);
                }
            }
        }
    """ if use_qjl else ""

    src = f"""
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int BQ = 32;
    constexpr int BK = 16;
    constexpr int TG = 128;
    constexpr int D = 128;
    constexpr int HQ = 24;
    constexpr int HKV = 8;
    constexpr int LDK = BK + 8;
    constexpr int LDV = D + 8;

    const int L = sizes[0];
    const int S = sizes[1];
    const int q_minus_k = sizes[2];
    const int R = sizes[3];
    const int rel_stride = sizes[4];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int head = int(threadgroup_position_in_grid.y);
    const int kv_head = head / 3;
    const int q0 = int(threadgroup_position_in_grid.x) * BQ;
    const float qscale = 0.08838834764831845f * LOG2E; // (1 / sqrt(128)) * log2(e)

    // Apple Silicon simdgroup_matrix 8x8 lane mapping (matches flash_prefill_gqa_rel_sink).
    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + int(sg) * 8 + fm;
    const bool row_ok = row < L;
    const bool sg_active = (q0 + int(sg) * 8) < L;
    const int diag = q_minus_k + row;

    threadgroup float cb[16];
    threadgroup half Ks[D * LDK];
    threadgroup half Vs[BK * LDV];
    if (tid < 16u) cb[tid] = kTq4Centroids[tid];

    simdgroup_half8x8 q_frag[D / 8];
    for (int db = 0; db < D / 8; ++db) {{
        half2 qv = half2(0.0h);
        if (row_ok) {{
            const device half* qp = q_rot + (size_t(row) * HQ + head) * D + db * 8 + fn;
            qv = half2(qp[0], qp[1]);
        }}
        q_frag[db].thread_elements()[0] = qv.x;
        q_frag[db].thread_elements()[1] = qv.y;
    }}
    {qjl_q_load}

    simdgroup_float8x8 acc[D / 8];
    for (int db = 0; db < D / 8; ++db) {{
        acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }}

    float row_max = row_ok ? sinks[size_t(row) * HQ + head] * LOG2E : 0.0f;
    float row_sum = 1.0f;
    const int bias_row = row_ok ? row : 0;
    const device float* bias = rel + (size_t(bias_row) * HQ + head) * size_t(rel_stride);

    const int last_diag = min(S - 1, q_minus_k + min(q0 + BQ, L) - 1);

    for (int k0 = 0; k0 <= last_diag; k0 += BK) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = int(tid); c < BK * 16; c += TG) {{
            const int r = c >> 4;
            const int chunk = c & 15;
            const int blk = chunk >> 3;
            const int col = chunk * 8;
            const int key = k0 + r;
            half kf[8] = {{0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h}};
            half vf[8] = {{0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h}};
            if (key < S) {{
                const size_t base_c = (size_t(key) * HKV + kv_head) * 64u + size_t(chunk * 4);
                const size_t base_s = (size_t(key) * HKV + kv_head) * 2u + size_t(blk);
                const float sk = float(k_scales[base_s]);
                const float sv = float(v_scales[base_s]);
                for (int j = 0; j < 4; ++j) {{
                    const uint8_t bk = k_codes[base_c + j];
                    const uint8_t bv = v_codes[base_c + j];
                    kf[2 * j]     = half(cb[bk & 0x0Fu] * sk);
                    kf[2 * j + 1] = half(cb[bk >> 4]    * sk);
                    vf[2 * j]     = half(cb[bv & 0x0Fu] * sv);
                    vf[2 * j + 1] = half(cb[bv >> 4]    * sv);
                }}
            }}
            for (int j = 0; j < 8; ++j) {{
                Ks[(col + j) * LDK + r] = kf[j];
                Vs[r * LDV + col + j] = vf[j];
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 scores[BK / 8];
        if (sg_active) {{
            for (int kb = 0; kb < BK / 8; ++kb) {{
                scores[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int db = 0; db < D / 8; ++db) {{
                    simdgroup_half8x8 k_frag;
                    simdgroup_load(k_frag, Ks + db * 8 * LDK + kb * 8, LDK);
                    simdgroup_multiply_accumulate(scores[kb], q_frag[db], k_frag, scores[kb]);
                }}
            }}
        }}
        {qjl_tile_step}
        if (sg_active) {{
            float tile_max = -INFINITY;
            for (int kb = 0; kb < BK / 8; ++kb) {{
                for (int e = 0; e < 2; ++e) {{
                    const int key = k0 + kb * 8 + fn + e;
                    const int d = diag - key;
                    const bool visible = row_ok && key < S && d >= 0;
                    float s = -INFINITY;
                    if (visible) {{
                        s = scores[kb].thread_elements()[e] * qscale;
                        if (R > 0 && d < R) {{
                            s += bias[d] * LOG2E;
                        }}
                    }}
                    scores[kb].thread_elements()[e] = s;
                    tile_max = max(tile_max, s);
                }}
            }}
            tile_max = max(tile_max, metal::simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = max(tile_max, metal::simd_shuffle_xor(tile_max, ushort(8)));
            const float new_max = max(row_max, tile_max);
            const float factor = metal::fast::exp2(row_max - new_max);
            float tile_sum = 0.0f;
            simdgroup_half8x8 probs[BK / 8];
            for (int kb = 0; kb < BK / 8; ++kb) {{
                for (int e = 0; e < 2; ++e) {{
                    const float p = metal::fast::exp2(scores[kb].thread_elements()[e] - new_max);
                    probs[kb].thread_elements()[e] = half(p);
                    tile_sum += p;
                }}
            }}
            tile_sum += metal::simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += metal::simd_shuffle_xor(tile_sum, ushort(8));
            row_sum = row_sum * factor + tile_sum;
            row_max = new_max;

            for (int db = 0; db < D / 8; ++db) {{
                acc[db].thread_elements()[0] *= factor;
                acc[db].thread_elements()[1] *= factor;
                for (int kb = 0; kb < BK / 8; ++kb) {{
                    simdgroup_half8x8 v_frag;
                    simdgroup_load(v_frag, Vs + kb * 8 * LDV + db * 8, LDV);
                    simdgroup_multiply_accumulate(acc[db], probs[kb], v_frag, acc[db]);
                }}
            }}
        }}
    }}

    if (row_ok) {{
        device float* op = out_rot + (size_t(row) * HQ + head) * D;
        const float inv_s = 1.0f / row_sum;
        for (int db = 0; db < D / 8; ++db) {{
            op[db * 8 + fn]     = acc[db].thread_elements()[0] * inv_s;
            op[db * 8 + fn + 1] = acc[db].thread_elements()[1] * inv_s;
        }}
    }}
"""
    return mx.fast.metal_kernel(
        name=f"inkling2_tq4_flash_prefill_qjl{int(use_qjl)}",
        input_names=inputs,
        output_names=["out_rot"],
        source=src,
        header=_TQ4_FLASH_HEADER,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_tq4_flash_prefill_fused_kernel(use_qjl: bool):
    """Single-launch fused TQ4 Flash Prefill: on-chip Q fwd H_64 + coalesced `uint2`/`half4` tile load + HW `fast::exp2` + on-chip inv H_64."""
    inputs = ["q", "k_codes", "k_scales"]
    if use_qjl:
        inputs.extend(["k_qjl_bits", "k_qjl_norms"])
    inputs.extend(["v_codes", "v_scales", "rel", "sinks", "sizes"])

    qjl_q_prep = r"""
    simdgroup_half8x8 q_qjl_frag[D / 8];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r_loc = 0; r_loc < 8; ++r_loc) {
        const int q_row = q0 + int(sg) * 8 + r_loc;
        threadgroup half* qdst = Qs + (int(sg) * 8 + r_loc) * D;
        if (q_row < L) {
            const size_t q_base = (size_t(q_row) * HQ + head) * D;
            float a0 = float(q[q_base + lane * 2u])            * tq4_sign(lane * 2u);
            float b0 = float(q[q_base + lane * 2u + 1u])       * tq4_sign(lane * 2u + 1u);
            tq4_fwht64(a0, b0, lane);
            a0 *= tq4_qjl_sign(lane * 2u);
            b0 *= tq4_qjl_sign(lane * 2u + 1u);
            tq4_fwht64(a0, b0, lane);

            float a1 = float(q[q_base + 64u + lane * 2u])      * tq4_sign(64u + lane * 2u);
            float b1 = float(q[q_base + 64u + lane * 2u + 1u]) * tq4_sign(64u + lane * 2u + 1u);
            tq4_fwht64(a1, b1, lane);
            a1 *= tq4_qjl_sign(64u + lane * 2u);
            b1 *= tq4_qjl_sign(64u + lane * 2u + 1u);
            tq4_fwht64(a1, b1, lane);

            qdst[lane * 2u]            = half(a0);
            qdst[lane * 2u + 1u]       = half(b0);
            qdst[64u + lane * 2u]      = half(a1);
            qdst[64u + lane * 2u + 1u] = half(b1);
        } else {
            qdst[lane * 2u] = 0.0h; qdst[lane * 2u + 1u] = 0.0h;
            qdst[64u + lane * 2u] = 0.0h; qdst[64u + lane * 2u + 1u] = 0.0h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int db = 0; db < D / 8; ++db) {
        simdgroup_load(q_qjl_frag[db], Qs + int(sg) * 8 * D + db * 8, ulong(D));
    }
    """ if use_qjl else ""

    qjl_tile_step = r"""
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const int r = int(tid >> 3);
            const int chunk = int(tid & 7u);
            const int blk = chunk >> 2;
            const int col = chunk * 16;
            const int key = k0 + r;
            half kf[16] = {
                0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h,
                0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h
            };
            if (key < S) {
                const size_t base_q = (size_t(key) * HKV + kv_head) * 4u + size_t(blk * 2);
                const size_t base_s = (size_t(key) * HKV + kv_head) * 2u + size_t(blk);
                const uint2 qm = *reinterpret_cast<const device uint2*>(k_qjl_bits + base_q);
                const half gq = k_qjl_norms[base_s];
                const half ngq = -gq;
                const uint lane_base = uint((chunk & 3) * 8);
                for (int j = 0; j < 8; ++j) {
                    const uint ln = lane_base + uint(j);
                    kf[2 * j]     = ((qm.x >> ln) & 1u) ? gq : ngq;
                    kf[2 * j + 1] = ((qm.y >> ln) & 1u) ? gq : ngq;
                }
            }
            for (int j = 0; j < 16; ++j) {
                Ks[(col + j) * LDK + r] = kf[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {
            for (int kb = 0; kb < BK / 8; ++kb) {
                for (int db = 0; db < D / 8; ++db) {
                    simdgroup_half8x8 k_frag;
                    simdgroup_load(k_frag, Ks + db * 8 * LDK + kb * 8, ulong(LDK));
                    simdgroup_multiply_accumulate(scores[kb], q_qjl_frag[db], k_frag, scores[kb]);
                }
            }
        }
    """ if use_qjl else ""

    src = f"""
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int BQ = 32;
    constexpr int BK = 16;
    constexpr int D = 128;
    constexpr int HQ = 24;
    constexpr int HKV = 8;
    constexpr int LDK = BK + 8;
    constexpr int LDV = D + 8;

    const int L = sizes[0];
    const int S = sizes[1];
    const int q_minus_k = sizes[2];
    const int R = sizes[3];
    const int rel_stride = sizes[4];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int head = int(threadgroup_position_in_grid.y);
    const int kv_head = head / 3;
    const int q0 = int(threadgroup_position_in_grid.x) * BQ;
    const float qscale = 0.08838834764831845f * LOG2E; // (1 / sqrt(128)) * log2(e)

    // Apple Silicon simdgroup_matrix 8x8 lane mapping (matches flash_prefill_gqa_rel_sink).
    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + int(sg) * 8 + fm;
    const bool row_ok = row < L;
    const bool sg_active = (q0 + int(sg) * 8) < L;
    const int diag = q_minus_k + row;

    // Zero extra TG SRAM: reuse 10,496 B smem_f32 across Qs (prologue) -> Ks+Vs (main) -> sg_buf (epilogue).
    threadgroup half cb_h[16];
    threadgroup float smem_f32[2624];
    threadgroup half* Ks = reinterpret_cast<threadgroup half*>(smem_f32);
    threadgroup half* Vs = Ks + 3072;
    threadgroup half* Qs = Ks;
    if (tid < 16u) cb_h[tid] = half(kTq4Centroids[tid]);

    // 1) Fused on-chip forward Block-H64 Hadamard rotation of BQ=32 queries directly into Qs.
    for (int r_loc = 0; r_loc < 8; ++r_loc) {{
        const int q_row = q0 + int(sg) * 8 + r_loc;
        threadgroup half* qdst = Qs + (int(sg) * 8 + r_loc) * D;
        if (q_row < L) {{
            const size_t q_base = (size_t(q_row) * HQ + head) * D;
            float a0 = float(q[q_base + lane * 2u])            * tq4_sign(lane * 2u);
            float b0 = float(q[q_base + lane * 2u + 1u])       * tq4_sign(lane * 2u + 1u);
            tq4_fwht64(a0, b0, lane);
            float a1 = float(q[q_base + 64u + lane * 2u])      * tq4_sign(64u + lane * 2u);
            float b1 = float(q[q_base + 64u + lane * 2u + 1u]) * tq4_sign(64u + lane * 2u + 1u);
            tq4_fwht64(a1, b1, lane);
            qdst[lane * 2u]            = half(a0);
            qdst[lane * 2u + 1u]       = half(b0);
            qdst[64u + lane * 2u]      = half(a1);
            qdst[64u + lane * 2u + 1u] = half(b1);
        }} else {{
            qdst[lane * 2u] = 0.0h; qdst[lane * 2u + 1u] = 0.0h;
            qdst[64u + lane * 2u] = 0.0h; qdst[64u + lane * 2u + 1u] = 0.0h;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_frag[D / 8];
    for (int db = 0; db < D / 8; ++db) {{
        simdgroup_load(q_frag[db], Qs + int(sg) * 8 * D + db * 8, ulong(D));
    }}
    {qjl_q_prep}

    simdgroup_float8x8 acc[D / 8];
    for (int db = 0; db < D / 8; ++db) {{
        acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }}

    float row_max = row_ok ? sinks[size_t(row) * HQ + head] * LOG2E : 0.0f;
    float row_sum = 1.0f;
    const int bias_row = row_ok ? row : 0;
    const device float* bias = rel + (size_t(bias_row) * HQ + head) * size_t(rel_stride);

    const int last_diag = min(S - 1, q_minus_k + min(q0 + BQ, L) - 1);

    // 2) Tiled Flash Prefill with 1-shot coalesced uint2 (8B/thread = 64B/row) K/V loads & half4 dequant.
    for (int k0 = 0; k0 <= last_diag; k0 += BK) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {{
            const int r = int(tid >> 3);     // 0..15 (key row in BK=16 tile)
            const int chunk = int(tid & 7u); // 0..7  (16 dims = 8 code bytes per thread)
            const int blk = chunk >> 2;      // 0 or 1
            const int col = chunk * 16;
            const int key = k0 + r;

            uint2 k_u2 = uint2(0u, 0u);
            uint2 v_u2 = uint2(0u, 0u);
            half sk = 0.0h;
            half sv = 0.0h;
            if (key < S) {{
                const size_t base_c = (size_t(key) * HKV + kv_head) * 64u + size_t(chunk * 8);
                const size_t base_s = (size_t(key) * HKV + kv_head) * 2u + size_t(blk);
                k_u2 = *reinterpret_cast<const device uint2*>(k_codes + base_c);
                v_u2 = *reinterpret_cast<const device uint2*>(v_codes + base_c);
                sk = k_scales[base_s];
                sv = v_scales[base_s];
            }}
            const half4 sk4 = half4(sk);
            const half4 sv4 = half4(sv);
            const uint kw0 = k_u2.x, kw1 = k_u2.y;
            const uint vw0 = v_u2.x, vw1 = v_u2.y;

            const half4 k0_4 = half4(cb_h[kw0 & 0xFu],         cb_h[(kw0 >> 4) & 0xFu],
                                     cb_h[(kw0 >> 8) & 0xFu],  cb_h[(kw0 >> 12) & 0xFu]) * sk4;
            const half4 k1_4 = half4(cb_h[(kw0 >> 16) & 0xFu], cb_h[(kw0 >> 20) & 0xFu],
                                     cb_h[(kw0 >> 24) & 0xFu], cb_h[kw0 >> 28]) * sk4;
            const half4 k2_4 = half4(cb_h[kw1 & 0xFu],         cb_h[(kw1 >> 4) & 0xFu],
                                     cb_h[(kw1 >> 8) & 0xFu],  cb_h[(kw1 >> 12) & 0xFu]) * sk4;
            const half4 k3_4 = half4(cb_h[(kw1 >> 16) & 0xFu], cb_h[(kw1 >> 20) & 0xFu],
                                     cb_h[(kw1 >> 24) & 0xFu], cb_h[kw1 >> 28]) * sk4;

            Ks[(col +  0) * LDK + r] = k0_4.x; Ks[(col +  1) * LDK + r] = k0_4.y;
            Ks[(col +  2) * LDK + r] = k0_4.z; Ks[(col +  3) * LDK + r] = k0_4.w;
            Ks[(col +  4) * LDK + r] = k1_4.x; Ks[(col +  5) * LDK + r] = k1_4.y;
            Ks[(col +  6) * LDK + r] = k1_4.z; Ks[(col +  7) * LDK + r] = k1_4.w;
            Ks[(col +  8) * LDK + r] = k2_4.x; Ks[(col +  9) * LDK + r] = k2_4.y;
            Ks[(col + 10) * LDK + r] = k2_4.z; Ks[(col + 11) * LDK + r] = k2_4.w;
            Ks[(col + 12) * LDK + r] = k3_4.x; Ks[(col + 13) * LDK + r] = k3_4.y;
            Ks[(col + 14) * LDK + r] = k3_4.z; Ks[(col + 15) * LDK + r] = k3_4.w;

            threadgroup half4* vdst = reinterpret_cast<threadgroup half4*>(Vs + r * LDV + col);
            vdst[0] = half4(cb_h[vw0 & 0xFu],         cb_h[(vw0 >> 4) & 0xFu],
                            cb_h[(vw0 >> 8) & 0xFu],  cb_h[(vw0 >> 12) & 0xFu]) * sv4;
            vdst[1] = half4(cb_h[(vw0 >> 16) & 0xFu], cb_h[(vw0 >> 20) & 0xFu],
                            cb_h[(vw0 >> 24) & 0xFu], cb_h[vw0 >> 28]) * sv4;
            vdst[2] = half4(cb_h[vw1 & 0xFu],         cb_h[(vw1 >> 4) & 0xFu],
                            cb_h[(vw1 >> 8) & 0xFu],  cb_h[(vw1 >> 12) & 0xFu]) * sv4;
            vdst[3] = half4(cb_h[(vw1 >> 16) & 0xFu], cb_h[(vw1 >> 20) & 0xFu],
                            cb_h[(vw1 >> 24) & 0xFu], cb_h[vw1 >> 28]) * sv4;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 scores[BK / 8];
        if (sg_active) {{
            for (int kb = 0; kb < BK / 8; ++kb) {{
                scores[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int db = 0; db < D / 8; ++db) {{
                    simdgroup_half8x8 k_frag;
                    simdgroup_load(k_frag, Ks + db * 8 * LDK + kb * 8, ulong(LDK));
                    simdgroup_multiply_accumulate(scores[kb], q_frag[db], k_frag, scores[kb]);
                }}
            }}
        }}
        {qjl_tile_step}
        if (sg_active) {{
            float tile_max = -INFINITY;
            for (int kb = 0; kb < BK / 8; ++kb) {{
                for (int e = 0; e < 2; ++e) {{
                    const int key = k0 + kb * 8 + fn + e;
                    const int d = diag - key;
                    const bool visible = row_ok && key < S && d >= 0;
                    float s = -INFINITY;
                    if (visible) {{
                        s = scores[kb].thread_elements()[e] * qscale;
                        if (R > 0 && d < R) {{
                            s += bias[d] * LOG2E;
                        }}
                    }}
                    scores[kb].thread_elements()[e] = s;
                    tile_max = max(tile_max, s);
                }}
            }}
            tile_max = max(tile_max, metal::simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = max(tile_max, metal::simd_shuffle_xor(tile_max, ushort(8)));
            const float new_max = max(row_max, tile_max);
            const float factor = metal::fast::exp2(row_max - new_max);
            float tile_sum = 0.0f;
            simdgroup_half8x8 probs[BK / 8];
            for (int kb = 0; kb < BK / 8; ++kb) {{
                for (int e = 0; e < 2; ++e) {{
                    const float p = metal::fast::exp2(scores[kb].thread_elements()[e] - new_max);
                    probs[kb].thread_elements()[e] = half(p);
                    tile_sum += p;
                }}
            }}
            tile_sum += metal::simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += metal::simd_shuffle_xor(tile_sum, ushort(8));
            row_sum = row_sum * factor + tile_sum;
            row_max = new_max;

            for (int db = 0; db < D / 8; ++db) {{
                acc[db].thread_elements()[0] *= factor;
                acc[db].thread_elements()[1] *= factor;
                for (int kb = 0; kb < BK / 8; ++kb) {{
                    simdgroup_half8x8 v_frag;
                    simdgroup_load(v_frag, Vs + kb * 8 * LDV + db * 8, ulong(LDV));
                    simdgroup_multiply_accumulate(acc[db], probs[kb], v_frag, acc[db]);
                }}
            }}
        }}
    }}

    // 3) Fused on-chip normalization + inverse Block-H64 Hadamard rotation -> [T, 3072] bf16.
    if (sg_active) {{
        const float inv_s = 1.0f / row_sum;
        for (int db = 0; db < D / 8; ++db) {{
            acc[db].thread_elements()[0] *= inv_s;
            acc[db].thread_elements()[1] *= inv_s;
        }}
    }}
    for (uint phase = 0u; phase < 2u; ++phase) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active && ((sg >> 1) == phase)) {{
            threadgroup float* sg_buf = smem_f32 + (sg & 1u) * (8u * uint(D));
            for (int db = 0; db < D / 8; ++db) {{
                simdgroup_store(acc[db], sg_buf + db * 8, ulong(D));
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int r_loc = 0; r_loc < 8; ++r_loc) {{
                const int out_row = q0 + int(sg) * 8 + r_loc;
                if (out_row < L) {{
                    const threadgroup float* src_r = sg_buf + r_loc * D;
                    float a0 = src_r[lane * 2u];
                    float b0 = src_r[lane * 2u + 1u];
                    tq4_fwht64(a0, b0, lane);
                    float a1 = src_r[64u + lane * 2u];
                    float b1 = src_r[64u + lane * 2u + 1u];
                    tq4_fwht64(a1, b1, lane);
                    device bfloat16_t* dst = out + (size_t(out_row) * HQ + head) * D;
                    dst[lane * 2u]            = bfloat16_t(a0 * tq4_sign(lane * 2u));
                    dst[lane * 2u + 1u]       = bfloat16_t(b0 * tq4_sign(lane * 2u + 1u));
                    dst[64u + lane * 2u]      = bfloat16_t(a1 * tq4_sign(64u + lane * 2u));
                    dst[64u + lane * 2u + 1u] = bfloat16_t(b1 * tq4_sign(64u + lane * 2u + 1u));
                }}
            }}
        }}
    }}
"""
    return mx.fast.metal_kernel(
        name=f"inkling2_tq4_flash_prefill_fast_qjl{int(use_qjl)}",
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=_TQ4_FLASH_HEADER,
        ensure_row_contiguous=True,
    )


def tq4_inkling_prefill(
    q_h: mx.array,
    k_codes: mx.array,
    k_scales: mx.array,
    v_codes: mx.array,
    v_scales: mx.array,
    rel_logits: mx.array,
    sinks: mx.array,
    *,
    n_valid: int,
    q_start_abs: int,
    rel_extent: int = 1024,
    k_qjl_bits: Optional[mx.array] = None,
    k_qjl_norms: Optional[mx.array] = None,
) -> mx.array:
    """Fused Hadamard-domain Flash Prefill GQA directly over packed TQ4 KV buffers.

    Peak temporary memory is strictly O(T) (never dequantizes the cached history to FP16).
    Returns `[T, 3072]` bfloat16 (pre-gate, matching `flash_prefill_gqa_rel_sink`).
    """
    t = int(q_h.shape[0])
    if t == 0:
        return mx.zeros((0, 3072), dtype=mx.bfloat16)

    use_qjl = (k_qjl_bits is not None) and (k_qjl_norms is not None)
    if (k_qjl_bits is None) != (k_qjl_norms is None):
        raise ValueError("k_qjl_bits and k_qjl_norms must either both be provided or both be None")

    q_in = mx.contiguous(q_h.reshape(t, 24, 128))
    rel_in = rel_logits if rel_logits.dtype == mx.float32 else rel_logits.astype(mx.float32)
    rel_stride = int(rel_in.shape[-1])
    rel_in = rel_in.reshape(t, 24, rel_stride)
    eff_rel_ext = min(int(rel_extent), rel_stride)
    sinks_in = sinks.reshape(t, 24)
    if sinks_in.dtype != mx.float32:
        sinks_in = sinks_in.astype(mx.float32)

    s_vis = min(int(n_valid), max(0, int(q_start_abs) + t))

    if _resolve_tq4_fast_flag():
        sizes = mx.array([t, s_vis, int(q_start_abs), eff_rel_ext, rel_stride], dtype=mx.int32)
        fast_inps: List[mx.array] = [q_in, k_codes, k_scales]
        if use_qjl:
            assert k_qjl_bits is not None and k_qjl_norms is not None
            fast_inps.extend([k_qjl_bits, k_qjl_norms])
        fast_inps.extend([v_codes, v_scales, rel_in, sinks_in, sizes])
        k_fast = _get_tq4_flash_prefill_fused_kernel(use_qjl)
        return k_fast(
            inputs=fast_inps,
            grid=(((t + 31) // 32) * 128, 24, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(t, 3072)],
            output_dtypes=[mx.bfloat16],
        )[0]

    # 1) Rotate queries ONCE into Block-H64 Hadamard domain (O(T) buffer).
    total_blks = t * 24 * 2
    n_tgs = max(1, (total_blks + 3) // 4)
    rot_params = mx.array([total_blks], dtype=mx.int32)
    k_fwd = _get_tq4_rotate_fwd_kernel(use_qjl)
    if use_qjl:
        q_rot, q_qjl = k_fwd(
            inputs=[q_in, rot_params],
            output_shapes=[(t, 24, 128), (t, 24, 128)],
            output_dtypes=[mx.float16, mx.float16],
            grid=(32, n_tgs * 4, 1),
            threadgroup=(32, 4, 1),
        )
    else:
        q_rot = k_fwd(
            inputs=[q_in, rot_params],
            output_shapes=[(t, 24, 128)],
            output_dtypes=[mx.float16],
            grid=(32, n_tgs * 4, 1),
            threadgroup=(32, 4, 1),
        )[0]
        q_qjl = None

    # 2) Tiled Flash Prefill reading packed 4-bit codes directly into BK=16 SRAM tiles.
    sizes = mx.array([t, s_vis, int(q_start_abs), eff_rel_ext, rel_stride], dtype=mx.int32)
    flash_inps: List[mx.array] = [q_rot]
    if use_qjl:
        assert q_qjl is not None and k_qjl_bits is not None and k_qjl_norms is not None
        flash_inps.extend([q_qjl, k_codes, k_scales, k_qjl_bits, k_qjl_norms])
    else:
        flash_inps.extend([k_codes, k_scales])
    flash_inps.extend([v_codes, v_scales, rel_in, sinks_in, sizes])

    k_flash = _get_tq4_flash_prefill_kernel(use_qjl)
    out_rot = k_flash(
        inputs=flash_inps,
        grid=(((t + 31) // 32) * 128, 24, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t, 24, 128)],
        output_dtypes=[mx.float32],
    )[0]

    # 3) Rotate accumulated V sum back ONCE into standard basis -> [T, 3072] bf16.
    k_inv = _get_tq4_rotate_inv_kernel()
    return k_inv(
        inputs=[out_rot, rot_params],
        output_shapes=[(t, 3072)],
        output_dtypes=[mx.bfloat16],
        grid=(32, n_tgs * 4, 1),
        threadgroup=(32, 4, 1),
    )[0]


# ==============================================================================
# 4. TQ4VisitKVCache (Drop-In Global VisitKVCache Replacement for Inkling-2-Mini)
# ==============================================================================


class TQ4VisitKVCache:
    """Block-H64 TurboQuant 4-bit KV cache for Inkling-2-Mini's 8 global attention visits.

    Matches the `VisitKVCache` contract (`is_ring=False`, `window=0`, `n_kv=8`, `head_dim=128`,
    `offset`, `ring_ptr=0`, `STEP=256`, `append` returning `(n_valid, 0, q_start_abs, 0)`) and
    supports O(1) zero-COW rollback by setting `self.offset = old_off`.
    """

    STEP = 256

    def __init__(
        self,
        is_ring: bool = False,
        window: int = 0,
        n_kv: int = 8,
        head_dim: int = 128,
        *,
        use_qjl: bool = False,
        step: int = STEP,
    ) -> None:
        if bool(is_ring):
            raise ValueError("TQ4VisitKVCache only supports global (non-ring) attention visits")
        n_kv_i = int(n_kv)
        head_dim_i = int(head_dim)
        step_i = int(step)
        if n_kv_i <= 0:
            raise ValueError(f"TQ4VisitKVCache requires n_kv > 0, got {n_kv}")
        if head_dim_i <= 0 or head_dim_i % 64 != 0:
            raise ValueError(f"TQ4VisitKVCache requires head_dim divisible by 64, got {head_dim}")
        if step_i <= 0:
            raise ValueError(f"TQ4VisitKVCache requires step > 0, got {step}")

        self.is_ring: bool = False
        self.window: int = 0
        self.n_kv: int = n_kv_i
        self.head_dim: int = head_dim_i
        self.use_qjl: bool = bool(use_qjl)
        self.STEP: int = step_i
        self.offset: int = 0
        self.ring_ptr: int = 0

        self._alloc_empty(step_i)

    def _alloc_empty(self, cap: int) -> None:
        c_dim = self.head_dim // 2
        s_dim = self.head_dim // 64
        self.k_codes: mx.array = mx.zeros((cap, self.n_kv, c_dim), dtype=mx.uint8)
        self.k_scales: mx.array = mx.zeros((cap, self.n_kv, s_dim), dtype=mx.float16)
        self.v_codes: mx.array = mx.zeros((cap, self.n_kv, c_dim), dtype=mx.uint8)
        self.v_scales: mx.array = mx.zeros((cap, self.n_kv, s_dim), dtype=mx.float16)
        if self.use_qjl:
            qjl_words = self.head_dim // 32
            self.k_qjl_bits: Optional[mx.array] = mx.zeros((cap, self.n_kv, qjl_words), dtype=mx.uint32)
            self.k_qjl_norms: Optional[mx.array] = mx.zeros((cap, self.n_kv, s_dim), dtype=mx.float16)
        else:
            self.k_qjl_bits = None
            self.k_qjl_norms = None

    @property
    def state(self) -> List[mx.array]:
        """All active backing MLX arrays (for batched `mx.eval(*cache.state)`)."""
        arrs: List[mx.array] = [self.k_codes, self.k_scales, self.v_codes, self.v_scales]
        if self.use_qjl:
            assert self.k_qjl_bits is not None and self.k_qjl_norms is not None
            arrs.append(self.k_qjl_bits)
            arrs.append(self.k_qjl_norms)
        return arrs

    @property
    def approx_bytes(self) -> int:
        """Total allocated bytes across all backing TQ4 buffers."""
        return sum(int(a.nbytes) for a in self.state)

    @property
    def nbytes(self) -> int:
        """Alias for `approx_bytes`."""
        return self.approx_bytes

    def _grow_capacity(self, new_cap: int) -> None:
        cap = int(self.k_codes.shape[0])
        if new_cap <= cap:
            return
        if self.offset == 0:
            self._alloc_empty(new_cap)
            return
        pad = new_cap - cap
        c_dim = self.head_dim // 2
        s_dim = self.head_dim // 64
        self.k_codes = mx.concatenate(
            [self.k_codes, mx.zeros((pad, self.n_kv, c_dim), dtype=mx.uint8)], axis=0
        )
        self.k_scales = mx.concatenate(
            [self.k_scales, mx.zeros((pad, self.n_kv, s_dim), dtype=mx.float16)], axis=0
        )
        self.v_codes = mx.concatenate(
            [self.v_codes, mx.zeros((pad, self.n_kv, c_dim), dtype=mx.uint8)], axis=0
        )
        self.v_scales = mx.concatenate(
            [self.v_scales, mx.zeros((pad, self.n_kv, s_dim), dtype=mx.float16)], axis=0
        )
        if self.use_qjl:
            assert self.k_qjl_bits is not None and self.k_qjl_norms is not None
            qjl_words = self.head_dim // 32
            self.k_qjl_bits = mx.concatenate(
                [self.k_qjl_bits, mx.zeros((pad, self.n_kv, qjl_words), dtype=mx.uint32)], axis=0
            )
            self.k_qjl_norms = mx.concatenate(
                [self.k_qjl_norms, mx.zeros((pad, self.n_kv, s_dim), dtype=mx.float16)], axis=0
            )

    def reserve(self, target_len: int) -> int:
        """Pre-allocate backing TQ4 buffers to `ceil_to_step(target_len)` tokens.

        Eliminates repeated 142-570 MB `mx.concatenate` copies before a long prefill or decode
        burst. Returns the resulting buffer capacity in tokens.
        """
        target = int(target_len)
        cap = int(self.k_codes.shape[0])
        if target <= cap:
            return cap
        step = self.STEP
        new_cap = ((target + step - 1) // step) * step
        self._grow_capacity(new_cap)
        return new_cap

    def trim(self, n: int) -> int:
        """O(1) rollback by `n` tokens (zero copy-on-write)."""
        n_trim = min(self.offset, max(0, int(n)))
        self.offset -= n_trim
        return n_trim

    def append(self, k_new: mx.array, v_new: mx.array) -> Tuple[int, int, int, int]:
        """Quantize and append `[T, n_kv, head_dim]` K/V and return `(n_valid, 0, q_start_abs, 0)`."""
        if (
            k_new.ndim != 3
            or v_new.ndim != 3
            or tuple(int(s) for s in k_new.shape) != tuple(int(s) for s in v_new.shape)
        ):
            raise ValueError(
                f"TQ4VisitKVCache.append expects matching 3D [T, {self.n_kv}, {self.head_dim}] K/V, "
                f"got k={k_new.shape}, v={v_new.shape}"
            )
        t, n_kv, d = (int(k_new.shape[0]), int(k_new.shape[1]), int(k_new.shape[2]))
        if n_kv != self.n_kv or d != self.head_dim:
            raise ValueError(
                f"TQ4VisitKVCache.append shape mismatch: expected (*, {self.n_kv}, {self.head_dim}), "
                f"got {k_new.shape}"
            )

        q_start_abs = self.offset
        if t == 0:
            return self.offset, 0, q_start_abs, 0

        if self.use_qjl:
            k_c, k_s, k_qb, k_qn = tq4_pack_k_qjl(k_new)
        else:
            k_c, k_s = tq4_pack(k_new)
            k_qb = k_qn = None
        v_c, v_s = tq4_pack(v_new)

        need = q_start_abs + t
        cap = int(self.k_codes.shape[0])
        if need > cap:
            step = self.STEP
            grow_by = min(max(step, 2048), max(step, cap // 2))
            target_cap = max(need, cap + grow_by)
            new_cap = ((target_cap + step - 1) // step) * step
            self._grow_capacity(new_cap)

        self.k_codes[q_start_abs:need] = k_c
        self.k_scales[q_start_abs:need] = k_s
        self.v_codes[q_start_abs:need] = v_c
        self.v_scales[q_start_abs:need] = v_s
        if self.use_qjl:
            assert (
                self.k_qjl_bits is not None
                and self.k_qjl_norms is not None
                and k_qb is not None
                and k_qn is not None
            )
            self.k_qjl_bits[q_start_abs:need] = k_qb
            self.k_qjl_norms[q_start_abs:need] = k_qn

        self.offset = need
        return self.offset, 0, q_start_abs, 0

    def fetch_unpacked(self, out_dtype: mx.Dtype = mx.float16) -> Tuple[mx.array, mx.array]:
        """Unpack active `[:self.offset]` K/V into `[offset, n_kv, head_dim]` (for diagnostics/fallback)."""
        if self.offset == 0:
            empty = mx.zeros((0, self.n_kv, self.head_dim), dtype=out_dtype)
            return empty, empty
        end = self.offset
        k_unp = tq4_unpack(self.k_codes[:end], self.k_scales[:end], out_dtype=out_dtype)
        v_unp = tq4_unpack(self.v_codes[:end], self.v_scales[:end], out_dtype=out_dtype)
        return k_unp, v_unp

    def fetch_chronological(self, out_dtype: mx.Dtype = mx.float16) -> Tuple[mx.array, mx.array]:
        """Compatibility alias for `fetch_unpacked` matching `VisitKVCache.fetch_chronological`."""
        return self.fetch_unpacked(out_dtype=out_dtype)

    def decode_attention(
        self,
        q_h: mx.array,
        r_raw: mx.array,
        rel_scale: mx.array,
        rel_proj_t: mx.array,
        sinks: mx.array,
        g_lin: mx.array,
        *,
        q_start_abs: int,
        meta_mx: Optional[mx.array] = None,
    ) -> mx.array:
        """Exact Inkling global GQA decode (`B = 1..7`) directly over packed TQ4 buffers -> `[B, 3072]` bf16."""
        if self.n_kv != 8 or self.head_dim != 128:
            raise ValueError(
                f"TQ4VisitKVCache.decode_attention specializes on n_kv=8, head_dim=128; "
                f"got n_kv={self.n_kv}, head_dim={self.head_dim}"
            )
        return tq4_inkling_decode(
            q_h,
            self.k_codes,
            self.k_scales,
            self.v_codes,
            self.v_scales,
            r_raw,
            rel_scale,
            rel_proj_t,
            sinks,
            g_lin,
            n_valid=self.offset,
            q_start_abs=int(q_start_abs),
            k_start_abs=0,
            meta_mx=meta_mx,
            k_qjl_bits=self.k_qjl_bits if self.use_qjl else None,
            k_qjl_norms=self.k_qjl_norms if self.use_qjl else None,
        )

    def prefill_attention(
        self,
        q_h: mx.array,
        rel_logits: mx.array,
        sinks: mx.array,
        *,
        q_start_abs: int,
        rel_extent: int = 1024,
    ) -> mx.array:
        """Exact Inkling global GQA prefill (`T > 7`) directly over packed TQ4 buffers -> `[T, 3072]` bf16.

        Must be called AFTER `append(k_h, v_h)` so the cache already holds `[0 .. q_start_abs + T - 1]`.
        """
        if self.n_kv != 8 or self.head_dim != 128:
            raise ValueError(
                f"TQ4VisitKVCache.prefill_attention specializes on n_kv=8, head_dim=128; "
                f"got n_kv={self.n_kv}, head_dim={self.head_dim}"
            )
        return tq4_inkling_prefill(
            q_h,
            self.k_codes,
            self.k_scales,
            self.v_codes,
            self.v_scales,
            rel_logits,
            sinks,
            n_valid=self.offset,
            q_start_abs=int(q_start_abs),
            rel_extent=int(rel_extent),
            k_qjl_bits=self.k_qjl_bits if self.use_qjl else None,
            k_qjl_norms=self.k_qjl_norms if self.use_qjl else None,
        )

    def to_disk_arrays(self, offset: Optional[int] = None) -> Dict[str, mx.array]:
        """Extract compact `[:offset]` contiguous arrays for `WarmDiskCache` persistence."""
        off = self.offset if offset is None else int(offset)
        if off < 0 or off > self.offset:
            raise ValueError(f"Invalid disk slice offset={off} for cache offset={self.offset}")
        if off == 0:
            return {}
        out: Dict[str, mx.array] = {
            "k_codes": mx.contiguous(self.k_codes[:off]),
            "k_scales": mx.contiguous(self.k_scales[:off]),
            "v_codes": mx.contiguous(self.v_codes[:off]),
            "v_scales": mx.contiguous(self.v_scales[:off]),
        }
        if self.use_qjl:
            assert self.k_qjl_bits is not None and self.k_qjl_norms is not None
            out["k_qjl_bits"] = mx.contiguous(self.k_qjl_bits[:off])
            out["k_qjl_norms"] = mx.contiguous(self.k_qjl_norms[:off])
        return out

    def from_disk_arrays(self, data: Dict[str, mx.array], offset: int) -> None:
        """Hydrate backing step-aligned TQ4 buffers from `to_disk_arrays()` (fail-closed validation)."""
        off = int(offset)
        if off < 0:
            raise ValueError(f"Invalid restored offset={off}")
        self.ring_ptr = 0
        if off == 0:
            self._alloc_empty(self.STEP)
            self.offset = 0
            return

        required = ("k_codes", "k_scales", "v_codes", "v_scales")
        for key in required:
            if key not in data:
                raise ValueError(f"Missing required TQ4 disk tensor '{key}'")

        has_qjl_keys = ("k_qjl_bits" in data) or ("k_qjl_norms" in data)
        if self.use_qjl:
            if "k_qjl_bits" not in data or "k_qjl_norms" not in data:
                raise ValueError("TQ4VisitKVCache(use_qjl=True) requires 'k_qjl_bits' and 'k_qjl_norms'")
        elif has_qjl_keys:
            raise ValueError("Unexpected QJL tensors provided for TQ4VisitKVCache(use_qjl=False)")

        c_dim = self.head_dim // 2
        s_dim = self.head_dim // 64
        qjl_words = self.head_dim // 32

        k_c = mx.contiguous(data["k_codes"])
        k_s = mx.contiguous(data["k_scales"])
        v_c = mx.contiguous(data["v_codes"])
        v_s = mx.contiguous(data["v_scales"])

        if tuple(int(s) for s in k_c.shape) != (off, self.n_kv, c_dim) or k_c.dtype != mx.uint8:
            raise ValueError(
                f"Invalid k_codes shape/dtype: got {k_c.shape}/{k_c.dtype}, "
                f"expected {(off, self.n_kv, c_dim)}/uint8"
            )
        if tuple(int(s) for s in v_c.shape) != (off, self.n_kv, c_dim) or v_c.dtype != mx.uint8:
            raise ValueError(
                f"Invalid v_codes shape/dtype: got {v_c.shape}/{v_c.dtype}, "
                f"expected {(off, self.n_kv, c_dim)}/uint8"
            )
        if tuple(int(s) for s in k_s.shape) != (off, self.n_kv, s_dim) or k_s.dtype != mx.float16:
            raise ValueError(
                f"Invalid k_scales shape/dtype: got {k_s.shape}/{k_s.dtype}, "
                f"expected {(off, self.n_kv, s_dim)}/float16"
            )
        if tuple(int(s) for s in v_s.shape) != (off, self.n_kv, s_dim) or v_s.dtype != mx.float16:
            raise ValueError(
                f"Invalid v_scales shape/dtype: got {v_s.shape}/{v_s.dtype}, "
                f"expected {(off, self.n_kv, s_dim)}/float16"
            )

        k_qb = k_qn = None
        if self.use_qjl:
            k_qb = mx.contiguous(data["k_qjl_bits"])
            k_qn = mx.contiguous(data["k_qjl_norms"])
            if tuple(int(s) for s in k_qb.shape) != (off, self.n_kv, qjl_words) or k_qb.dtype != mx.uint32:
                raise ValueError(
                    f"Invalid k_qjl_bits shape/dtype: got {k_qb.shape}/{k_qb.dtype}, "
                    f"expected {(off, self.n_kv, qjl_words)}/uint32"
                )
            if tuple(int(s) for s in k_qn.shape) != (off, self.n_kv, s_dim) or k_qn.dtype != mx.float16:
                raise ValueError(
                    f"Invalid k_qjl_norms shape/dtype: got {k_qn.shape}/{k_qn.dtype}, "
                    f"expected {(off, self.n_kv, s_dim)}/float16"
                )

        cap = max(self.STEP, ((off + self.STEP - 1) // self.STEP) * self.STEP)
        if cap > off:
            pad = cap - off
            self.k_codes = mx.concatenate([k_c, mx.zeros((pad, self.n_kv, c_dim), dtype=mx.uint8)], axis=0)
            self.k_scales = mx.concatenate([k_s, mx.zeros((pad, self.n_kv, s_dim), dtype=mx.float16)], axis=0)
            self.v_codes = mx.concatenate([v_c, mx.zeros((pad, self.n_kv, c_dim), dtype=mx.uint8)], axis=0)
            self.v_scales = mx.concatenate([v_s, mx.zeros((pad, self.n_kv, s_dim), dtype=mx.float16)], axis=0)
            if self.use_qjl:
                assert k_qb is not None and k_qn is not None
                self.k_qjl_bits = mx.concatenate(
                    [k_qb, mx.zeros((pad, self.n_kv, qjl_words), dtype=mx.uint32)], axis=0
                )
                self.k_qjl_norms = mx.concatenate(
                    [k_qn, mx.zeros((pad, self.n_kv, s_dim), dtype=mx.float16)], axis=0
                )
        else:
            # Copy to ensure restored cache buffers do not alias caller's dict arrays.
            self.k_codes = mx.array(k_c)
            self.k_scales = mx.array(k_s)
            self.v_codes = mx.array(v_c)
            self.v_scales = mx.array(v_s)
            if self.use_qjl:
                assert k_qb is not None and k_qn is not None
                self.k_qjl_bits = mx.array(k_qb)
                self.k_qjl_norms = mx.array(k_qn)

        self.offset = off
