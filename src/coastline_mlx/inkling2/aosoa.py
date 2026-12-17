"""Zero-Padding Lane-Disjoint AoSoA-32 Variable-Rate (0.75-3.00 bpw) Metal Engine for Inkling-2-Mini.

Hardware architecture (Apple M4 Max `applegpu_g16s`, 40 GPU cores, 32 KB TG SRAM/core):
  - Dense 3.00 bpw (`q, g, k, v, o`, `lm_head`): zero-padding load-time GPU repack into
    `[mt, n_sb, 3, 32, 4]` (`3 x uint4`/lane = 128-B coalesced warp loads, `0 B` padding) with
    `8`-SG `tg8k` kernels (`~142-154 GB/s`) and fused on-chip `lm_head` softcap+argmax (`0` DRAM
    full-logit writes).
  - MoE variable-rate (`0.75-3.00 bpw`): zero-padding load-time GPU repack into `S_K = 16`
    (`K = 2304`, `[mt, 9, Q(r), 32]` `uint32`) and `S_K = 8` (`K = 1152`, `[mt, 9, Q(r), 32]`
    `uint16`) arenas with compact 32-bit shift-buffer decoding (`b1` / `b2` / `bm` scalar-reg
    paths, `0.000000` bit-identical across `B = 1..7`).
  - Also includes `AoSoA-32` unpackers for `T > 7` prefill (`mx.matmul` / `mx.gather_mm`) so raw
    packed buffers are freed immediately after load-time GPU repack (`active Metal RAM <= 5.75 GB`).
"""

from __future__ import annotations

import functools
import os
from typing import Optional, Tuple

import mlx.core as mx

from coastline_mlx.inkling2.gemv import (
    BYTES_PER_BLOCK,
    QUAD_BITS,
    VAR_DECODE_METAL_HEADER,
)
from coastline_mlx._device import resolve_g13_bool_flag


def resolve_inkling_opt_flag(env_name: str, *, default_on_g13: bool = True) -> bool:
    """Resolve an Inkling M1/G13 optimization flag (`auto`/unset, `1`/`0`, `true`/`false`, `on`/`off`)."""
    return resolve_g13_bool_flag(env_name, default_on_g13=default_on_g13)


def resolve_inkling_unpack_sb() -> int:
    """Resolve `COASTLINE_INKLING_UNPACK_SB` (superblocks/TG for LUT unpack; default 4, benchmark-gated on G13)."""
    raw = os.environ.get("COASTLINE_INKLING_UNPACK_SB")
    if raw is None:
        return 4
    norm = raw.strip().lower()
    if norm in ("", "auto"):
        return 4
    try:
        val = int(norm)
    except ValueError as exc:
        raise ValueError(
            f"Invalid COASTLINE_INKLING_UNPACK_SB={raw!r}; expected auto or multiple of 4 in 4..128."
        ) from exc
    if val < 4 or val > 128 or (val % 4) != 0:
        raise ValueError(
            f"Invalid COASTLINE_INKLING_UNPACK_SB={raw!r}; expected multiple of 4 in 4..128."
        )
    return val

# ---------------------------------------------------------------------------
# 1. Zero-Padding Load-Time GPU Repack Kernels (~135 ms for full 5.49 GB)
# ---------------------------------------------------------------------------

_REPACK_HEADER = VAR_DECODE_METAL_HEADER + r"""
template <uint RATE_ID>
static inline uint extract_lane_own_bits(const device uint* blk_u32, uint lane) {
    if (RATE_ID == 8u) {
        const device uchar* p = reinterpret_cast<const device uchar*>(blk_u32) + lane * 3u;
        return (uint(p[0]) << 16) | (uint(p[1]) << 8) | uint(p[2]);
    }
    if (RATE_ID == 5u) {
        const device uchar* p = reinterpret_cast<const device uchar*>(blk_u32) + lane * 2u;
        return (uint(p[0]) << 8) | uint(p[1]);
    }
    if (RATE_ID == 1u) {
        const device uchar* p = reinterpret_cast<const device uchar*>(blk_u32);
        return uint(p[lane]);
    }
    constexpr uint Q = RateTraits<RATE_ID>::Q;
    constexpr uint BL = 2u * Q;
    constexpr uint N_U32 = 2u * Q;
    uint bit_pos = lane * BL;
    uint w0 = bit_pos >> 5;
    uint w1 = (w0 + 1u == N_U32) ? 0u : (w0 + 1u);
    uint bo = bit_pos & 31u;
    uint hi = bswap32(blk_u32[w0]);
    uint lo = bswap32(blk_u32[w1]);
    uint rsh_lo = (32u - bo) & 31u;
    uint mask_lo = (bo == 0u) ? 0u : 0xFFFFFFFFu;
    return ((hi << bo) | ((lo >> rsh_lo) & mask_lo)) >> (32u - BL);
}

template <uint RATE_ID>
static inline void repack_sb16_u32(const device uint* src_sb_u32, device uint* dst_sb_u32, uint lane) {
    constexpr uint BL = 2u * RateTraits<RATE_ID>::Q;
    constexpr uint N_U32 = 2u * RateTraits<RATE_ID>::Q;
    ulong acc = 0ul;
    uint nbits = 0u;
    uint w_out = 0u;
    for (uint t = 0u; t < 16u; ++t) {
        uint u = extract_lane_own_bits<RATE_ID>(src_sb_u32 + ulong(t) * N_U32, lane);
        acc = (acc << BL) | ulong(u);
        nbits += BL;
        if (nbits >= 32u) {
            nbits -= 32u;
            dst_sb_u32[ulong(w_out) * 32ul + ulong(lane)] = uint(acc >> nbits);
            w_out++;
        }
    }
}

// Direct 1-pass repack for 3.00 bpw (rate_id=8) into [sb, 3, 32] uint4 (0 B padding!)
static inline void repack_sb16_300_u4(const device uint* src_sb_u32, device uint4* dst_sb_u4, uint lane) {
    uint w[12];
    ulong acc = 0ul;
    uint nbits = 0u;
    uint w_out = 0u;
    for (uint t = 0u; t < 16u; ++t) {
        uint u = extract_lane_own_bits<8u>(src_sb_u32 + ulong(t) * 24ul, lane);
        acc = (acc << 24) | ulong(u);
        nbits += 24u;
        if (nbits >= 32u) {
            nbits -= 32u;
            w[w_out++] = uint(acc >> nbits);
        }
    }
    dst_sb_u4[0u  + lane] = uint4(w[0], w[1], w[2],  w[3]);
    dst_sb_u4[32u + lane] = uint4(w[4], w[5], w[6],  w[7]);
    dst_sb_u4[64u + lane] = uint4(w[8], w[9], w[10], w[11]);
}

template <uint RATE_ID>
static inline void repack_sb8_u16(const device uint* src_sb_u32, device ushort* dst_sb_u16, uint lane) {
    constexpr uint BL = 2u * RateTraits<RATE_ID>::Q;
    constexpr uint N_U32 = 2u * RateTraits<RATE_ID>::Q;
    ulong acc = 0ul;
    uint nbits = 0u;
    uint w_out = 0u;
    for (uint t = 0u; t < 8u; ++t) {
        uint u = extract_lane_own_bits<RATE_ID>(src_sb_u32 + ulong(t) * N_U32, lane);
        acc = (acc << BL) | ulong(u);
        nbits += BL;
        while (nbits >= 16u) {
            nbits -= 16u;
            dst_sb_u16[ulong(w_out) * 32ul + ulong(lane)] = ushort((acc >> nbits) & 0xFFFFul);
            w_out++;
        }
    }
}
"""


@functools.lru_cache(maxsize=None)
def _get_repack_dense_300_u4_kernel():
    src = r"""
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const ulong n_sb = ulong(src_shape[0]) / 1536ul;
        const ulong sb_idx = ulong(threadgroup_position_in_grid.x) * 4ul + ulong(sg);
        if (sb_idx >= n_sb) return;
        const device uint* src_u32 = reinterpret_cast<const device uint*>(src) + sb_idx * 384ul;
        device uint4* dst_u4 = reinterpret_cast<device uint4*>(dst) + sb_idx * 96ul;
        repack_sb16_300_u4(src_u32, dst_u4, lane);
    """
    return mx.fast.metal_kernel(
        name="coastline_repack_dense_300_u4",
        input_names=["src"],
        output_names=["dst"],
        source=src,
        header=_REPACK_HEADER,
        ensure_row_contiguous=True,
    )


def repack_dense_300_u4(packed: mx.array, m: int, n: int) -> mx.array:
    """1-pass zero-padding GPU repack of raw 3.00 bpw `[mt*kt*96]` uint8 -> `[mt, kt/16, 3, 32] uint4` (as uint8)."""
    mt = m // 16
    kt = n // 16
    assert kt % 16 == 0, f"Dense 3.00 bpw requires kt divisible by 16, got kt={kt}"
    n_sb = mt * (kt // 16)
    n_tg = (n_sb + 3) // 4
    flat = packed.reshape(-1)
    return _get_repack_dense_300_u4_kernel()(
        inputs=[flat],
        grid=(n_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[flat.shape],
        output_dtypes=[mx.uint8],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_repack_moe_arena_aosoa_kernel(mt: int, kt: int, sk_group: int):
    n_sb_per_exp = mt * (kt // sk_group)
    fn_name = "repack_sb16_u32" if sk_group == 16 else "repack_sb8_u16"
    dst_cast = (
        "device uint* d_base = reinterpret_cast<device uint*>(dst + off) + sb_idx * ulong(q) * 32ul;"
        if sk_group == 16
        else "device ushort* d_base = reinterpret_cast<device ushort*>(dst + off) + sb_idx * ulong(q) * 32ul;"
    )
    cases = "\n            ".join(
        f"case {rid}u: {fn_name}<{rid}u>(s_base + sb_idx * {sk_group * 2 * QUAD_BITS[rid]}ul, d_base, lane); break;"
        for rid in range(9)
    )
    src = f"""
        const uint e = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const ulong sb_idx = ulong(threadgroup_position_in_grid.x) * 4ul + ulong(sg);
        if (sb_idx >= {n_sb_per_exp}ul) return;

        const uint rate_id = uint(rates[e]);
        const uint q = VAR_RATE_U32[rate_id] >> 1;
        const ulong off = ulong(offsets[e]);
        const device uint* s_base = reinterpret_cast<const device uint*>(src + off);
        {dst_cast}
        switch (rate_id) {{
            {cases}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_repack_moe_aosoa_mt{mt}_kt{kt}_sk{sk_group}",
        input_names=["src", "offsets", "rates"],
        output_names=["dst"],
        source=src,
        header=_REPACK_HEADER,
        ensure_row_contiguous=True,
    )


def repack_moe_arena_aosoa32(
    arena: mx.array,
    offsets: mx.array,
    rates: mx.array,
    m: int,
    n: int,
) -> mx.array:
    """Zero-padding GPU repack of a 128-expert mixed-rate arena (exact same byte size & offsets!)."""
    mt = m // 16
    kt = n // 16
    sk_group = 16 if (kt % 16 == 0) else 8
    assert kt % sk_group == 0
    n_exp = int(rates.shape[0])
    n_sb = mt * (kt // sk_group)
    n_tg = (n_sb + 3) // 4
    flat = arena.reshape(-1)
    return _get_repack_moe_arena_aosoa_kernel(mt, kt, sk_group)(
        inputs=[flat, offsets, rates],
        grid=(n_tg * 128, n_exp, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[flat.shape],
        output_dtypes=[mx.uint8],
    )[0]


# ---------------------------------------------------------------------------
# 2. Dense 3.00 bpw uint4 `tg8k` Kernels (`qkvg`, `o_proj`, `lm_head`, argmax)
# ---------------------------------------------------------------------------


def _build_u4_300_step4_helper(b_const: int) -> str:
    """Inline 4-tile helper for 3.00 bpw `uint4` AoSoA (pairwise float2 FMA order, `0.000000` B=1..7 exact)."""
    inits = ", ".join(f"thread float2& a0_{j}, thread float2& a1_{j}" for j in range(b_const))
    ptrs = ", ".join(f"const device float* p{j}" for j in range(b_const))

    def one(u_expr: str, k_off: int) -> str:
        if b_const == 1:
            return f"""{{
                uint _u = ({u_expr}); uint _up = metal::simd_shuffle(_u, prev1);
                float4 va = *reinterpret_cast<const device float4*>(p0 + {k_off}u);
                float4 vb = *reinterpret_cast<const device float4*>(p0 + {k_off + 4}u);
                a0_0 = metal::fma(float2(float(lp[((_up & 0x1FFu) << 3) | (_u >> 21)]), float(lp[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)])), va.xy, a0_0);
                a1_0 = metal::fma(float2(float(lp[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)]), float(lp[(_u >> 12) & 0xFFFu])), va.zw, a1_0);
                a0_0 = metal::fma(float2(float(lp[(_u >>  9) & 0xFFFu]), float(lp[(_u >>  6) & 0xFFFu])), vb.xy, a0_0);
                a1_0 = metal::fma(float2(float(lp[(_u >>  3) & 0xFFFu]), float(lp[ _u        & 0xFFFu])), vb.zw, a1_0);
            }}"""
        lines = [
            f"uint _u = ({u_expr}); uint _up = metal::simd_shuffle(_u, prev1);",
            "float2 w01 = float2(float(lp[((_up & 0x1FFu) << 3) | (_u >> 21)]), float(lp[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)]));",
            "float2 w23 = float2(float(lp[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)]), float(lp[(_u >> 12) & 0xFFFu]));",
            "float2 w45 = float2(float(lp[(_u >>  9) & 0xFFFu]), float(lp[(_u >>  6) & 0xFFFu]));",
            "float2 w67 = float2(float(lp[(_u >>  3) & 0xFFFu]), float(lp[ _u        & 0xFFFu]));",
        ]
        for j in range(b_const):
            lines.append(
                f"{{ float4 va = *reinterpret_cast<const device float4*>(p{j} + {k_off}u); "
                f"float4 vb = *reinterpret_cast<const device float4*>(p{j} + {k_off + 4}u); "
                f"a0_{j} = metal::fma(w01, va.xy, a0_{j}); a1_{j} = metal::fma(w23, va.zw, a1_{j}); "
                f"a0_{j} = metal::fma(w45, vb.xy, a0_{j}); a1_{j} = metal::fma(w67, vb.zw, a1_{j}); }}"
            )
        return "{\n" + "\n".join(lines) + "\n}"

    return f"""
static inline void step4_u4_b{b_const}(
    uint x0, uint x1, uint x2, ushort prev1, const threadgroup half* lp,
    {ptrs}, {inits})
{{
    {one("x0 >> 8", 0)}
    {one("((x0 & 0xFFu) << 16) | (x1 >> 16)", 16)}
    {one("((x1 & 0xFFFFu) << 8) | (x2 >> 24)", 32)}
    {one("x2 & 0xFFFFFFu", 48)}
}}
"""


@functools.lru_cache(maxsize=None)
def _get_aosoa_u4_dense_gemv_kernel(b_const: int, num_sg: int, softcap_vocab: int):
    nt = num_sg * 32
    inits = "\n".join(f"float2 a0_{j} = float2(0.0f), a1_{j} = float2(0.0f);" for j in range(b_const))
    ptrs = "\n".join(f"const device float* p{j} = x + ulong({j}) * ulong(n_cols) + local_c0;" for j in range(b_const))
    a_args = ", ".join(f"a0_{j}, a1_{j}" for j in range(b_const))
    p_args0 = ", ".join(f"p{j}" for j in range(b_const))
    p_args1 = ", ".join(f"p{j} + 64u" for j in range(b_const))
    p_args2 = ", ".join(f"p{j} + 128u" for j in range(b_const))
    p_args3 = ", ".join(f"p{j} + 192u" for j in range(b_const))
    adv = " ".join(f"p{j} += 256u;" for j in range(b_const))
    if softcap_vocab > 0:
        cap_expr = f"(row >= {softcap_vocab}u) ? -INFINITY : (30.0f * metal::precise::tanh(val * (1.0f / 30.0f)))"
    else:
        cap_expr = "val"
    writes = "\n".join(
        f"{{ float2 s2 = a0_{j} + a1_{j}; float s = s2.x + s2.y; s += metal::simd_shuffle_xor(s, ushort(1)); "
        f"if ((lane & 1u) == 0u) {{ float val = s * alpha; out[ulong({j}) * ulong(m_rows) + ulong(row)] = {cap_expr}; }} }}"
        for j in range(b_const)
    )
    src = f"""
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const ushort prev1 = ushort((lane + 31u) & 31u);
        threadgroup half tg_lut[4096];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(lut);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += {nt}u) d4[i] = s4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        const uint m_rows = uint(row_alpha_shape[0]);
        if (m_tile * 16u >= m_rows) return;
        const uint n_cols = uint(x_shape[1]);
        const uint n_sb = n_cols >> 8;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const uint row = m_tile * 16u + local_r;
        {inits}
        {ptrs}
        const device uint4* w4 = reinterpret_cast<const device uint4*>(packed) + ulong(m_tile) * ulong(n_sb) * 96ul + ulong(lane);
        for (uint sb = 0u; sb < n_sb; ++sb) {{
            uint4 c0 = w4[0]; uint4 c1 = w4[32]; uint4 c2 = w4[64];
            step4_u4_b{b_const}(c0.x, c0.y, c0.z, prev1, tg_lut, {p_args0}, {a_args});
            step4_u4_b{b_const}(c0.w, c1.x, c1.y, prev1, tg_lut, {p_args1}, {a_args});
            step4_u4_b{b_const}(c1.z, c1.w, c2.x, prev1, tg_lut, {p_args2}, {a_args});
            step4_u4_b{b_const}(c2.y, c2.z, c2.w, prev1, tg_lut, {p_args3}, {a_args});
            {adv}
            w4 += 96u;
        }}
        float alpha = float(row_alpha[row]);
        {writes}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_u4_dense_b{b_const}_sg{num_sg}_sc{softcap_vocab}",
        input_names=["x", "packed", "lut", "row_alpha"],
        output_names=["out"],
        header=_build_u4_300_step4_helper(b_const),
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_aosoa_u4_unpack_dense_kernel(n_cols: int):
    n_sb = n_cols >> 8
    src = f"""
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const ushort prev1 = ushort((lane + 31u) & 31u);
        threadgroup half tg_lut[4096];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(lut);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += 128u) d4[i] = s4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m_tile = threadgroup_position_in_grid.y;
        const uint sb = threadgroup_position_in_grid.x * 4u + sg;
        if (sb >= {n_sb}u) return;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const uint row = m_tile * 16u + local_r;
        const float alpha = float(row_alpha[row]);

        const device uint4* w4 = reinterpret_cast<const device uint4*>(packed) + (ulong(m_tile) * {n_sb}ul + ulong(sb)) * 96ul + ulong(lane);
        uint4 c0 = w4[0]; uint4 c1 = w4[32]; uint4 c2 = w4[64];
        uint xs[12] = {{c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w, c2.x, c2.y, c2.z, c2.w}};
        device half* dst = out + ulong(row) * {n_cols}ul + ulong(sb) * 256ul + ulong(local_c0);
        for (uint g = 0u; g < 4u; ++g) {{
            uint x0 = xs[g * 3u], x1 = xs[g * 3u + 1u], x2 = xs[g * 3u + 2u];
            uint us[4] = {{
                x0 >> 8,
                ((x0 & 0xFFu) << 16) | (x1 >> 16),
                ((x1 & 0xFFFFu) << 8) | (x2 >> 24),
                x2 & 0xFFFFFFu
            }};
            for (uint t = 0u; t < 4u; ++t) {{
                uint u = us[t];
                uint up = metal::simd_shuffle(u, prev1);
                dst[0] = half(float(tg_lut[((up & 0x1FFu) << 3) | (u >> 21)]) * alpha);
                dst[1] = half(float(tg_lut[((up & 0x3Fu)  << 6) | ((u >> 18) & 0x3Fu)]) * alpha);
                dst[2] = half(float(tg_lut[((up & 0x7u)   << 9) | ((u >> 15) & 0x1FFu)]) * alpha);
                dst[3] = half(float(tg_lut[(u >> 12) & 0xFFFu]) * alpha);
                dst[4] = half(float(tg_lut[(u >>  9) & 0xFFFu]) * alpha);
                dst[5] = half(float(tg_lut[(u >>  6) & 0xFFFu]) * alpha);
                dst[6] = half(float(tg_lut[(u >>  3) & 0xFFFu]) * alpha);
                dst[7] = half(float(tg_lut[ u        & 0xFFFu]) * alpha);
                dst += 16u;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_u4_unpack_dense_f16_n{n_cols}",
        input_names=["packed", "lut", "row_alpha"],
        output_names=["out"],
        source=src,
        ensure_row_contiguous=True,
    )


def aosoa_u4_unpack_dense_f16(packed: mx.array, lut: mx.array, row_alpha: mx.array, m: int, n: int) -> mx.array:
    """Unpack `[M, N]` FP16 dense matrix directly from `uint4` AoSoA-32 (used for `T > 7` prefill)."""
    mt = m // 16
    n_sb = (n // 16) // 16
    n_tg_x = (n_sb + 3) // 4
    return _get_aosoa_u4_unpack_dense_kernel(int(n))(
        inputs=[packed, lut, row_alpha],
        grid=(n_tg_x * 128, mt, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[mx.float16],
    )[0]


_U4_300_STEP4_COMPACT_HEADER = r"""
template <uint B>
static inline void step4_u4_1ptr(
    uint x0, uint x1, uint x2, ushort prev1, const threadgroup half* lp,
    const device float* x_base, uint k_base, uint n_cols,
    thread float2* a0, thread float2* a1)
{
    uint us[4] = {
        x0 >> 8,
        ((x0 & 0xFFu) << 16) | (x1 >> 16),
        ((x1 & 0xFFFFu) << 8) | (x2 >> 24),
        x2 & 0xFFFFFFu
    };
    #pragma clang loop unroll(disable)
    for (uint t = 0u; t < 4u; ++t) {
        uint _u = us[t];
        uint _up = metal::simd_shuffle(_u, prev1);
        half2 w01 = half2(lp[((_up & 0x1FFu) << 3) | (_u >> 21)], lp[((_up & 0x3Fu) << 6) | ((_u >> 18) & 0x3Fu)]);
        half2 w23 = half2(lp[((_up & 0x7u) << 9) | ((_u >> 15) & 0x1FFu)], lp[(_u >> 12) & 0xFFFu]);
        half2 w45 = half2(lp[(_u >> 9) & 0xFFFu], lp[(_u >> 6) & 0xFFFu]);
        half2 w67 = half2(lp[(_u >> 3) & 0xFFFu], lp[_u & 0xFFFu]);
        uint ko = k_base + t * 16u;
        for (uint j = 0u; j < B; ++j) {
            const device float* pj = x_base + ulong(j) * ulong(n_cols) + ulong(ko);
            float4 va = *reinterpret_cast<const device float4*>(pj);
            float4 vb = *reinterpret_cast<const device float4*>(pj + 4u);
            a0[j] = metal::fma(float2(w01), va.xy, a0[j]);
            a1[j] = metal::fma(float2(w23), va.zw, a1[j]);
            a0[j] = metal::fma(float2(w45), vb.xy, a0[j]);
            a1[j] = metal::fma(float2(w67), vb.zw, a1[j]);
        }
    }
}
"""


@functools.lru_cache(maxsize=None)
def _get_aosoa_u4_dense_gemv_compact_kernel(b_const: int, num_sg: int, softcap_vocab: int):
    """Low-register 1-pointer compact `t=0..3` AoSoA-32 3.00 bpw GEMV (0.00e+00 exact, avoids G13 register spill)."""
    nt = num_sg * 32
    if softcap_vocab > 0:
        cap_expr = f"(row >= {softcap_vocab}u) ? -INFINITY : (30.0f * metal::precise::tanh(val * (1.0f / 30.0f)))"
    else:
        cap_expr = "val"
    src = f"""
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const ushort prev1 = ushort((lane + 31u) & 31u);
        threadgroup half tg_lut[4096];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(lut);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += {nt}u) d4[i] = s4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        const uint m_rows = uint(row_alpha_shape[0]);
        if (m_tile * 16u >= m_rows) return;
        const uint n_cols = uint(x_shape[1]);
        const uint n_sb = n_cols >> 8;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const uint row = m_tile * 16u + local_r;
        float2 a0[{b_const}], a1[{b_const}];
        for (uint j = 0u; j < {b_const}u; ++j) {{ a0[j] = 0.0f; a1[j] = 0.0f; }}
        const device float* xb = x + local_c0;
        const device uint4* w4 = reinterpret_cast<const device uint4*>(packed) + ulong(m_tile) * ulong(n_sb) * 96ul + ulong(lane);
        for (uint sb = 0u; sb < n_sb; ++sb) {{
            uint4 c0 = w4[0]; uint4 c1 = w4[32]; uint4 c2 = w4[64];
            uint k_sb = sb * 256u;
            step4_u4_1ptr<{b_const}u>(c0.x, c0.y, c0.z, prev1, tg_lut, xb, k_sb,        n_cols, a0, a1);
            step4_u4_1ptr<{b_const}u>(c0.w, c1.x, c1.y, prev1, tg_lut, xb, k_sb +  64u, n_cols, a0, a1);
            step4_u4_1ptr<{b_const}u>(c1.z, c1.w, c2.x, prev1, tg_lut, xb, k_sb + 128u, n_cols, a0, a1);
            step4_u4_1ptr<{b_const}u>(c2.y, c2.z, c2.w, prev1, tg_lut, xb, k_sb + 192u, n_cols, a0, a1);
            w4 += 96u;
        }}
        float alpha = float(row_alpha[row]);
        for (uint j = 0u; j < {b_const}u; ++j) {{
            float2 s2 = a0[j] + a1[j];
            float s = s2.x + s2.y;
            s += metal::simd_shuffle_xor(s, ushort(1));
            if ((lane & 1u) == 0u) {{
                float val = s * alpha;
                out[ulong(j) * ulong(m_rows) + ulong(row)] = {cap_expr};
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_u4_dense_1ptr_b{b_const}_sg{num_sg}_sc{softcap_vocab}",
        input_names=["x", "packed", "lut", "row_alpha"],
        output_names=["out"],
        header=_U4_300_STEP4_COMPACT_HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


def aosoa_u4_dense_gemv(
    x: mx.array,
    packed: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    m: int,
    n: int,
    *,
    softcap_vocab: int = 0,
) -> mx.array:
    """Fast `uint4` AoSoA-32 3.00 bpw dense projection (`B = 1..7` fused `tg8k`, `T > 7` unpack+matmul)."""
    orig_shape = x.shape
    x2 = x.reshape(-1, n)
    b = int(x2.shape[0])
    if b <= 7:
        x32 = x2 if x2.dtype == mx.float32 else x2.astype(mx.float32)
        use_g13 = resolve_inkling_opt_flag("COASTLINE_INKLING_G13_DENSE")
        if use_g13 and b >= 2:
            if m <= 4096:
                num_sg = 4 if b <= 2 else 8
            else:
                num_sg = 4
            k = _get_aosoa_u4_dense_gemv_compact_kernel(b, num_sg, int(softcap_vocab))
        elif use_g13 and b == 1 and m > 4096:
            num_sg = 4
            k = _get_aosoa_u4_dense_gemv_kernel(1, num_sg, int(softcap_vocab))
        else:
            num_sg = 8 if m <= 4096 else 2
            k = _get_aosoa_u4_dense_gemv_kernel(b, num_sg, int(softcap_vocab))
        n_mt = m // 16
        n_tg = (n_mt + num_sg - 1) // num_sg
        nt = num_sg * 32
        out = k(
            inputs=[x32, packed, lut, row_alpha],
            grid=(n_tg * nt, 1, 1),
            threadgroup=(nt, 1, 1),
            output_shapes=[(b, m)],
            output_dtypes=[mx.float32],
        )[0]
    else:
        if softcap_vocab == 0 and resolve_inkling_opt_flag("COASTLINE_INKLING_FUSED_PREFILL_MMA", default_on_g13=False):
            from coastline_mlx.inkling2.prefill_mma import aosoa_u4_dense_mma_prefill

            out = aosoa_u4_dense_mma_prefill(x2, packed, lut, row_alpha, m, n)
        else:
            w = aosoa_u4_unpack_dense_f16(packed, lut, row_alpha, m, n)
            out = mx.matmul(x2.astype(mx.float16), w.T).astype(mx.float32)
            if softcap_vocab > 0:
                if softcap_vocab < m:
                    idx = mx.arange(m, dtype=mx.int32)[None, :]
                    out = mx.where(idx < softcap_vocab, out, mx.array(-float("inf"), dtype=mx.float32))
                out = 30.0 * mx.tanh(out * (1.0 / 30.0))
    return out.reshape(*orig_shape[:-1], m)


@functools.lru_cache(maxsize=None)
def _get_aosoa_u4_qkvg_kernel(b_const: int, num_sg: int):
    nt = num_sg * 32
    tg_q = (192 + num_sg - 1) // num_sg
    tg_k = (64 + num_sg - 1) // num_sg
    inits = "\n".join(f"float2 a0_{j} = float2(0.0f), a1_{j} = float2(0.0f);" for j in range(b_const))
    ptrs = "\n".join(f"const device float* p{j} = x_in + ulong({j}) * 2304ul + local_c0;" for j in range(b_const))
    a_args = ", ".join(f"a0_{j}, a1_{j}" for j in range(b_const))
    p_args0 = ", ".join(f"p{j}" for j in range(b_const))
    p_args1 = ", ".join(f"p{j} + 64u" for j in range(b_const))
    p_args2 = ", ".join(f"p{j} + 128u" for j in range(b_const))
    p_args3 = ", ".join(f"p{j} + 192u" for j in range(b_const))
    adv = " ".join(f"p{j} += 256u;" for j in range(b_const))
    writes = "\n".join(
        f"{{ float2 s2 = a0_{j} + a1_{j}; float s = s2.x + s2.y; s += metal::simd_shuffle_xor(s, ushort(1)); "
        f"if ((lane & 1u) == 0u) out_p[ulong({j}) * ulong(m_rows) + ulong(row)] = s * alpha; }}"
        for j in range(b_const)
    )
    src = f"""
        const uint tgx = threadgroup_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const ushort prev1 = ushort((lane + 31u) & 31u);
        uint local_tg; uint m_rows;
        const device float* x_in; const device uchar* pk; const device half* pl; const device half* pa; device float* out_p;
        if (tgx < {tg_q}u) {{
            local_tg = tgx; m_rows = 3072u; x_in = xq; pk = qb; pl = ql; pa = qa; out_p = q_out;
        }} else if (tgx < {2 * tg_q}u) {{
            local_tg = tgx - {tg_q}u; m_rows = 3072u; x_in = xq; pk = gb; pl = gl; pa = ga; out_p = g_out;
        }} else if (tgx < {2 * tg_q + tg_k}u) {{
            local_tg = tgx - {2 * tg_q}u; m_rows = 1024u; x_in = xk; pk = kb; pl = kl; pa = ka; out_p = k_out;
        }} else {{
            local_tg = tgx - {2 * tg_q + tg_k}u; m_rows = 1024u; x_in = xv; pk = vb; pl = vl; pa = va; out_p = v_out;
        }}
        threadgroup half tg_lut[4096];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(pl);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += {nt}u) d4[i] = s4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m_tile = local_tg * {num_sg}u + sg;
        if (m_tile * 16u >= m_rows) return;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const uint row = m_tile * 16u + local_r;
        {inits}
        {ptrs}
        const device uint4* w4 = reinterpret_cast<const device uint4*>(pk) + ulong(m_tile) * 9ul * 96ul + ulong(lane);
        for (uint sb = 0u; sb < 9u; ++sb) {{
            uint4 c0 = w4[0]; uint4 c1 = w4[32]; uint4 c2 = w4[64];
            step4_u4_b{b_const}(c0.x, c0.y, c0.z, prev1, tg_lut, {p_args0}, {a_args});
            step4_u4_b{b_const}(c0.w, c1.x, c1.y, prev1, tg_lut, {p_args1}, {a_args});
            step4_u4_b{b_const}(c1.z, c1.w, c2.x, prev1, tg_lut, {p_args2}, {a_args});
            step4_u4_b{b_const}(c2.y, c2.z, c2.w, prev1, tg_lut, {p_args3}, {a_args});
            {adv}
            w4 += 96u;
        }}
        float alpha = float(pa[row]);
        {writes}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_u4_qkvg_b{b_const}_sg{num_sg}",
        input_names=["xq", "xk", "xv", "qb", "ql", "qa", "gb", "gl", "ga", "kb", "kl", "ka", "vb", "vl", "va"],
        output_names=["q_out", "g_out", "k_out", "v_out"],
        header=_build_u4_300_step4_helper(b_const),
        source=src,
        ensure_row_contiguous=True,
    ), (2 * tg_q + 2 * tg_k)


def aosoa_u4_dense_qkvg(
    xq: mx.array, xk: mx.array, xv: mx.array,
    qb: mx.array, ql: mx.array, qa: mx.array,
    gb: mx.array, gl: mx.array, ga: mx.array,
    kb: mx.array, kl: mx.array, ka: mx.array,
    vb: mx.array, vl: mx.array, va: mx.array,
) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    """Single-launch `uint4` AoSoA-32 Q+G+K+V projection (`B = 1..7`, ~142 GB/s on M4 Max)."""
    b = int(xq.shape[0])
    num_sg = 8
    nt = num_sg * 32
    k, tot_tg = _get_aosoa_u4_qkvg_kernel(b, num_sg)
    q, g, kk, v = k(
        inputs=[xq, xk, xv, qb, ql, qa, gb, gl, ga, kb, kl, ka, vb, vl, va],
        grid=(tot_tg * nt, 1, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(b, 3072), (b, 3072), (b, 1024), (b, 1024)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
    )
    return q, g, kk, v


@functools.lru_cache(maxsize=None)
def _get_aosoa_u4_qkvg_rel_sink_kernel(b_const: int, num_sg: int):
    """Heterogeneous 1-launch 3.00 bpw Q+G+K+V (64 TGs) + BF16 RelLinear/Sink (51 TGs = 408 rows)."""
    nt = num_sg * 32
    tg_q = (192 + num_sg - 1) // num_sg  # 24 for sg=8
    tg_k = (64 + num_sg - 1) // num_sg   # 8 for sg=8
    tg_qkvg = 2 * tg_q + 2 * tg_k        # 64 for sg=8
    tg_rs = (408 + num_sg - 1) // num_sg # 51 for sg=8 (exact 51*8 = 408!)
    tot_tg = tg_qkvg + tg_rs             # 115 TGs

    inits = "\n".join(f"float2 a0_{j} = float2(0.0f), a1_{j} = float2(0.0f);" for j in range(b_const))
    ptrs = "\n".join(f"const device float* p{j} = x_in + ulong({j}) * 2304ul + local_c0;" for j in range(b_const))
    a_args = ", ".join(f"a0_{j}, a1_{j}" for j in range(b_const))
    p_args0 = ", ".join(f"p{j}" for j in range(b_const))
    p_args1 = ", ".join(f"p{j} + 64u" for j in range(b_const))
    p_args2 = ", ".join(f"p{j} + 128u" for j in range(b_const))
    p_args3 = ", ".join(f"p{j} + 192u" for j in range(b_const))
    adv = " ".join(f"p{j} += 256u;" for j in range(b_const))
    writes = "\n".join(
        f"{{ float2 s2 = a0_{j} + a1_{j}; float s = s2.x + s2.y; s += metal::simd_shuffle_xor(s, ushort(1)); "
        f"if ((lane & 1u) == 0u) out_p[ulong({j}) * ulong(m_rows) + ulong(row)] = s * alpha; }}"
        for j in range(b_const)
    )

    rs_inits = "\n".join(f"float2 r0_{j} = float2(0.0f), r1_{j} = float2(0.0f);" for j in range(b_const))
    rs_ptrs = "\n".join(f"const device bfloat16_t* qp{j} = q_raw + ulong({j}) * 2304ul;" for j in range(b_const))
    rs_fmas = "\n".join(
        f"""{{
            const device bfloat16_t* qx = qp{j} + c;
            r0_{j} = metal::fma(float2(float(qx[0]), float(qx[1])), w01, r0_{j});
            r1_{j} = metal::fma(float2(float(qx[2]), float(qx[3])), w23, r1_{j});
        }}"""
        for j in range(b_const)
    )
    rs_writes = "\n".join(
        f"""{{
            float2 s2 = r0_{j} + r1_{j};
            float dot = metal::simd_sum(s2.x + s2.y);
            if (lane == 0u) {{
                bfloat16_t bv = bfloat16_t(dot);
                if (rs_row < 384u) r_raw[ulong({j}) * 384ul + ulong(rs_row)] = bv;
                else sinks[ulong({j}) * 24ul + ulong(rs_row - 384u)] = float(bv);
            }}
        }}"""
        for j in range(b_const)
    )

    src = f"""
        const uint tgx = threadgroup_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;

        if (tgx >= {tg_qkvg}u) {{
            // Trailing BF16 RelLinear (0..383) + Sink (384..407) rows (1 SG per row, 0 tg_lut!)
            const uint rs_row = (tgx - {tg_qkvg}u) * {num_sg}u + sg;
            if (rs_row >= 408u) return;
            const device bfloat16_t* wr = rel_sink_w + ulong(rs_row) * 2304ul;
            {rs_inits}
            {rs_ptrs}
            for (uint c = lane * 4u; c < 2304u; c += 128u) {{
                float2 w01 = float2(float(wr[c]), float(wr[c + 1u]));
                float2 w23 = float2(float(wr[c + 2u]), float(wr[c + 3u]));
                {rs_fmas}
            }}
            {rs_writes}
            return;
        }}

        const ushort prev1 = ushort((lane + 31u) & 31u);
        uint local_tg; uint m_rows;
        const device float* x_in; const device uchar* pk; const device half* pl; const device half* pa; device float* out_p;
        if (tgx < {tg_q}u) {{
            local_tg = tgx; m_rows = 3072u; x_in = xq; pk = qb; pl = ql; pa = qa; out_p = q_out;
        }} else if (tgx < {2 * tg_q}u) {{
            local_tg = tgx - {tg_q}u; m_rows = 3072u; x_in = xq; pk = gb; pl = gl; pa = ga; out_p = g_out;
        }} else if (tgx < {2 * tg_q + tg_k}u) {{
            local_tg = tgx - {2 * tg_q}u; m_rows = 1024u; x_in = xk; pk = kb; pl = kl; pa = ka; out_p = k_out;
        }} else {{
            local_tg = tgx - {2 * tg_q + tg_k}u; m_rows = 1024u; x_in = xv; pk = vb; pl = vl; pa = va; out_p = v_out;
        }}
        threadgroup half tg_lut[4096];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(pl);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += {nt}u) d4[i] = s4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m_tile = local_tg * {num_sg}u + sg;
        if (m_tile * 16u >= m_rows) return;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const uint row = m_tile * 16u + local_r;
        {inits}
        {ptrs}
        const device uint4* w4 = reinterpret_cast<const device uint4*>(pk) + ulong(m_tile) * 9ul * 96ul + ulong(lane);
        for (uint sb = 0u; sb < 9u; ++sb) {{
            uint4 c0 = w4[0]; uint4 c1 = w4[32]; uint4 c2 = w4[64];
            step4_u4_b{b_const}(c0.x, c0.y, c0.z, prev1, tg_lut, {p_args0}, {a_args});
            step4_u4_b{b_const}(c0.w, c1.x, c1.y, prev1, tg_lut, {p_args1}, {a_args});
            step4_u4_b{b_const}(c1.z, c1.w, c2.x, prev1, tg_lut, {p_args2}, {a_args});
            step4_u4_b{b_const}(c2.y, c2.z, c2.w, prev1, tg_lut, {p_args3}, {a_args});
            {adv}
            w4 += 96u;
        }}
        float alpha = float(pa[row]);
        {writes}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_u4_qkvg_rs_b{b_const}_sg{num_sg}",
        input_names=[
            "xq", "xk", "xv", "q_raw", "rel_sink_w",
            "qb", "ql", "qa", "gb", "gl", "ga", "kb", "kl", "ka", "vb", "vl", "va",
        ],
        output_names=["q_out", "g_out", "k_out", "v_out", "r_raw", "sinks"],
        header=_build_u4_300_step4_helper(b_const),
        source=src,
        ensure_row_contiguous=True,
    ), tot_tg


@functools.lru_cache(maxsize=None)
def _get_aosoa_u4_qkvg_compact_kernel(b_const: int, num_sg: int):
    """Low-register 1-pointer compact Q+G+K+V kernel for G13 (`B = 2..7`, avoids 6-ptr register spill)."""
    nt = num_sg * 32
    tg_q = (192 + num_sg - 1) // num_sg
    tg_k = (64 + num_sg - 1) // num_sg
    tot_tg = 2 * tg_q + 2 * tg_k
    src = f"""
        const uint tgx = threadgroup_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const ushort prev1 = ushort((lane + 31u) & 31u);
        uint local_tg; uint m_rows;
        const device float* x_in; const device uchar* pk; const device half* pl; const device half* pa; device float* out_p;
        if (tgx < {tg_q}u) {{
            local_tg = tgx; m_rows = 3072u; x_in = xq; pk = qb; pl = ql; pa = qa; out_p = q_out;
        }} else if (tgx < {2 * tg_q}u) {{
            local_tg = tgx - {tg_q}u; m_rows = 3072u; x_in = xq; pk = gb; pl = gl; pa = ga; out_p = g_out;
        }} else if (tgx < {2 * tg_q + tg_k}u) {{
            local_tg = tgx - {2 * tg_q}u; m_rows = 1024u; x_in = xk; pk = kb; pl = kl; pa = ka; out_p = k_out;
        }} else {{
            local_tg = tgx - {2 * tg_q + tg_k}u; m_rows = 1024u; x_in = xv; pk = vb; pl = vl; pa = va; out_p = v_out;
        }}
        threadgroup half tg_lut[4096];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(pl);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += {nt}u) d4[i] = s4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m_tile = local_tg * {num_sg}u + sg;
        if (m_tile * 16u >= m_rows) return;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const uint row = m_tile * 16u + local_r;
        float2 a0[{b_const}], a1[{b_const}];
        for (uint j = 0u; j < {b_const}u; ++j) {{ a0[j] = 0.0f; a1[j] = 0.0f; }}
        const device float* xb = x_in + local_c0;
        const device uint4* w4 = reinterpret_cast<const device uint4*>(pk) + ulong(m_tile) * 9ul * 96ul + ulong(lane);
        for (uint sb = 0u; sb < 9u; ++sb) {{
            uint4 c0 = w4[0]; uint4 c1 = w4[32]; uint4 c2 = w4[64];
            uint k_sb = sb * 256u;
            step4_u4_1ptr<{b_const}u>(c0.x, c0.y, c0.z, prev1, tg_lut, xb, k_sb,        2304u, a0, a1);
            step4_u4_1ptr<{b_const}u>(c0.w, c1.x, c1.y, prev1, tg_lut, xb, k_sb +  64u, 2304u, a0, a1);
            step4_u4_1ptr<{b_const}u>(c1.z, c1.w, c2.x, prev1, tg_lut, xb, k_sb + 128u, 2304u, a0, a1);
            step4_u4_1ptr<{b_const}u>(c2.y, c2.z, c2.w, prev1, tg_lut, xb, k_sb + 192u, 2304u, a0, a1);
            w4 += 96u;
        }}
        float alpha = float(pa[row]);
        for (uint j = 0u; j < {b_const}u; ++j) {{
            float2 s2 = a0[j] + a1[j];
            float s = s2.x + s2.y;
            s += metal::simd_shuffle_xor(s, ushort(1));
            if ((lane & 1u) == 0u) out_p[ulong(j) * ulong(m_rows) + ulong(row)] = s * alpha;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_u4_qkvg_1ptr_b{b_const}_sg{num_sg}",
        input_names=["xq", "xk", "xv", "qb", "ql", "qa", "gb", "gl", "ga", "kb", "kl", "ka", "vb", "vl", "va"],
        output_names=["q_out", "g_out", "k_out", "v_out"],
        header=_U4_300_STEP4_COMPACT_HEADER,
        source=src,
        ensure_row_contiguous=True,
    ), tot_tg


@functools.lru_cache(maxsize=None)
def _get_rel_sink_bf16_kernel(b_const: int, num_sg: int = 8):
    """Dedicated 0-TG-SRAM BF16 RelLinear+Sink GEMV (0.00e+00 bit-identical across B=1..7!)."""
    tg_rs = (408 + num_sg - 1) // num_sg
    rs_inits = "\n".join(f"float2 r0_{j} = float2(0.0f), r1_{j} = float2(0.0f);" for j in range(b_const))
    rs_fmas = "\n".join(
        f"""{{
            const device bfloat16_t* qx = q_raw + ulong({j}) * 2304ul + c;
            r0_{j} = metal::fma(float2(float(qx[0]), float(qx[1])), w01, r0_{j});
            r1_{j} = metal::fma(float2(float(qx[2]), float(qx[3])), w23, r1_{j});
        }}"""
        for j in range(b_const)
    )
    rs_writes = "\n".join(
        f"""{{
            float2 s2 = r0_{j} + r1_{j};
            float dot = metal::simd_sum(s2.x + s2.y);
            if (lane == 0u) {{
                bfloat16_t bv = bfloat16_t(dot);
                if (rs_row < 384u) r_raw[ulong({j}) * 384ul + ulong(rs_row)] = bv;
                else sinks[ulong({j}) * 24ul + ulong(rs_row - 384u)] = float(bv);
            }}
        }}"""
        for j in range(b_const)
    )
    src = f"""
        const uint tgx = threadgroup_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint rs_row = tgx * {num_sg}u + sg;
        if (rs_row >= 408u) return;
        const device bfloat16_t* wr = rel_sink_w + ulong(rs_row) * 2304ul;
        {rs_inits}
        for (uint c = lane * 4u; c < 2304u; c += 128u) {{
            float2 w01 = float2(float(wr[c]), float(wr[c + 1u]));
            float2 w23 = float2(float(wr[c + 2u]), float(wr[c + 3u]));
            {rs_fmas}
        }}
        {rs_writes}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_rel_sink_bf16_b{b_const}_sg{num_sg}",
        input_names=["q_raw", "rel_sink_w"],
        output_names=["r_raw", "sinks"],
        source=src,
        ensure_row_contiguous=True,
    ), tg_rs


def aosoa_u4_dense_qkvg_rel_sink(
    xq: mx.array, xk: mx.array, xv: mx.array,
    q_raw: mx.array, rel_sink_w: mx.array,
    qb: mx.array, ql: mx.array, qa: mx.array,
    gb: mx.array, gl: mx.array, ga: mx.array,
    kb: mx.array, kl: mx.array, ka: mx.array,
    vb: mx.array, vl: mx.array, va: mx.array,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Single-launch heterogeneous Q+G+K+V (3.00 bpw) + RelLinear/Sink (BF16) for B = 1..7."""
    b = int(xq.shape[0])
    num_sg = 8
    nt = num_sg * 32
    if b >= 2 and resolve_inkling_opt_flag("COASTLINE_INKLING_G13_DENSE"):
        # On Apple G13 (M1), decoupling rel_sink (0 TG SRAM, bit-exact across B=1..7)
        # and using compact 1-pointer QKVG for B >= 2 cuts B=2..6 QKVG+RelSink latency dramatically.
        k, tot_tg = _get_aosoa_u4_qkvg_compact_kernel(b, num_sg)
        q, g, kk, v = k(
            inputs=[xq, xk, xv, qb, ql, qa, gb, gl, ga, kb, kl, ka, vb, vl, va],
            grid=(tot_tg * nt, 1, 1),
            threadgroup=(nt, 1, 1),
            output_shapes=[(b, 3072), (b, 3072), (b, 1024), (b, 1024)],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
        )
        k_rs, tg_rs = _get_rel_sink_bf16_kernel(b, 8)
        r_raw, sinks = k_rs(
            inputs=[q_raw, rel_sink_w],
            grid=(tg_rs * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(b, 24, 16), (b, 24)],
            output_dtypes=[mx.bfloat16, mx.float32],
        )
        return q, g, kk, v, r_raw, sinks
    k, tot_tg = _get_aosoa_u4_qkvg_rel_sink_kernel(b, num_sg)
    q, g, kk, v, r_raw, sinks = k(
        inputs=[xq, xk, xv, q_raw, rel_sink_w, qb, ql, qa, gb, gl, ga, kb, kl, ka, vb, vl, va],
        grid=(tot_tg * nt, 1, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(b, 3072), (b, 3072), (b, 1024), (b, 1024), (b, 24, 16), (b, 24)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.bfloat16, mx.float32],
    )
    return q, g, kk, v, r_raw, sinks


# On-chip fused `lm_head` softcap + argmax (0 DRAM full-logit writes for greedy B = 1..7!)
@functools.lru_cache(maxsize=None)
def _get_aosoa_u4_lm_head_argmax_stage1(b_const: int, num_sg: int, softcap_vocab: int):
    nt = num_sg * 32
    inits = "\n".join(f"float2 a0_{j} = float2(0.0f), a1_{j} = float2(0.0f);" for j in range(b_const))
    ptrs = "\n".join(f"const device float* p{j} = x + ulong({j}) * 2304ul + local_c0;" for j in range(b_const))
    a_args = ", ".join(f"a0_{j}, a1_{j}" for j in range(b_const))
    p_args0 = ", ".join(f"p{j}" for j in range(b_const))
    p_args1 = ", ".join(f"p{j} + 64u" for j in range(b_const))
    p_args2 = ", ".join(f"p{j} + 128u" for j in range(b_const))
    p_args3 = ", ".join(f"p{j} + 192u" for j in range(b_const))
    adv = " ".join(f"p{j} += 256u;" for j in range(b_const))

    reduce_blocks = []
    for j in range(b_const):
        reduce_blocks.append(f"""{{
            float2 s2 = a0_{j} + a1_{j};
            float s = s2.x + s2.y;
            s += metal::simd_shuffle_xor(s, ushort(1));
            float val = -INFINITY;
            uint rid = 0xFFFFFFFFu;
            if ((lane & 1u) == 0u && valid_row) {{
                float z = s * alpha;
                val = 30.0f * metal::precise::tanh(z * (1.0f / 30.0f));
                rid = row;
            }}
            float smax = metal::simd_max(val);
            uint cand = (val == smax) ? rid : 0xFFFFFFFFu;
            uint sidx = metal::simd_min(cand);
            if (lane == 0u) {{ sh_v[sg] = smax; sh_i[sg] = sidx; }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {{
                float bv = sh_v[0]; uint bi = sh_i[0];
                for (uint s_i = 1u; s_i < {num_sg}u; ++s_i) {{
                    if (sh_v[s_i] > bv || (sh_v[s_i] == bv && sh_i[s_i] < bi)) {{
                        bv = sh_v[s_i]; bi = sh_i[s_i];
                    }}
                }}
                part_val[ulong({j}) * ulong(n_tg) + ulong(tgx)] = bv;
                part_idx[ulong({j}) * ulong(n_tg) + ulong(tgx)] = bi;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}""")

    src = f"""
        const uint tgx = threadgroup_position_in_grid.x;
        const uint n_tg = threadgroups_per_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const ushort prev1 = ushort((lane + 31u) & 31u);
        const uint n_tiles = uint(row_alpha_shape[0]) >> 4;
        threadgroup half tg_lut[4096];
        threadgroup float sh_v[{num_sg}];
        threadgroup uint sh_i[{num_sg}];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(lut);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += {nt}u) d4[i] = s4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m_tile = tgx * {num_sg}u + sg;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const uint row = m_tile * 16u + local_r;
        const bool valid_row = (m_tile < n_tiles) && (row < {softcap_vocab}u);
        {inits}
        float alpha = 0.0f;
        if (m_tile < n_tiles) {{
            {ptrs}
            const device uint4* w4 = reinterpret_cast<const device uint4*>(packed) + ulong(m_tile) * 9ul * 96ul + ulong(lane);
            for (uint sb = 0u; sb < 9u; ++sb) {{
                uint4 c0 = w4[0]; uint4 c1 = w4[32]; uint4 c2 = w4[64];
                step4_u4_b{b_const}(c0.x, c0.y, c0.z, prev1, tg_lut, {p_args0}, {a_args});
                step4_u4_b{b_const}(c0.w, c1.x, c1.y, prev1, tg_lut, {p_args1}, {a_args});
                step4_u4_b{b_const}(c1.z, c1.w, c2.x, prev1, tg_lut, {p_args2}, {a_args});
                step4_u4_b{b_const}(c2.y, c2.z, c2.w, prev1, tg_lut, {p_args3}, {a_args});
                {adv}
                w4 += 96u;
            }}
            alpha = float(row_alpha[row]);
        }}
        {"".join(reduce_blocks)}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_u4_lmhead_argmax1_b{b_const}_sg{num_sg}_v{softcap_vocab}",
        input_names=["x", "packed", "lut", "row_alpha"],
        output_names=["part_val", "part_idx"],
        header=_build_u4_300_step4_helper(b_const),
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_argmax_stage2_kernel():
    src = r"""
        const uint b = threadgroup_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = tid & 31u;
        const uint sg = tid >> 5;
        const uint n_part = uint(part_val_shape[1]);
        const device float* pv = part_val + ulong(b) * ulong(n_part);
        const device uint* pi = part_idx + ulong(b) * ulong(n_part);
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint i = tid; i < n_part; i += 256u) {
            float v = pv[i];
            uint idx = pi[i];
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        }
        float smax = metal::simd_max(bv);
        uint sidx = metal::simd_min((bv == smax) ? bi : 0xFFFFFFFFu);
        threadgroup float sh_v[8];
        threadgroup uint sh_i[8];
        if (lane == 0u) { sh_v[sg] = smax; sh_i[sg] = sidx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float fv = sh_v[0]; uint fi = sh_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sh_v[s] > fv || (sh_v[s] == fv && sh_i[s] < fi)) { fv = sh_v[s]; fi = sh_i[s]; }
            }
            out_idx[b] = fi;
            out_val[b] = fv;
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_aosoa_u4_lmhead_argmax2",
        input_names=["part_val", "part_idx"],
        output_names=["out_idx", "out_val"],
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_aosoa_u4_lm_head_argmax_compact_stage1(b_const: int, num_sg: int, softcap_vocab: int):
    """Low-register 1-pointer compact fused lm_head + softcap + argmax stage 1 (`0.00e+00` exact, ~3x faster B=6 on G13)."""
    nt = num_sg * 32
    src = f"""
        const uint tgx = threadgroup_position_in_grid.x;
        const uint n_tg = threadgroups_per_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const ushort prev1 = ushort((lane + 31u) & 31u);
        const uint n_tiles = uint(row_alpha_shape[0]) >> 4;
        threadgroup half tg_lut[4096];
        threadgroup float sh_v[{num_sg}];
        threadgroup uint sh_i[{num_sg}];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(lut);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += {nt}u) d4[i] = s4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m_tile = tgx * {num_sg}u + sg;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const uint row = m_tile * 16u + local_r;
        const bool valid_row = (m_tile < n_tiles) && (row < {softcap_vocab}u);
        float2 a0[{b_const}], a1[{b_const}];
        for (uint j = 0u; j < {b_const}u; ++j) {{ a0[j] = 0.0f; a1[j] = 0.0f; }}
        float alpha = 0.0f;
        if (m_tile < n_tiles) {{
            const device float* xb = x + local_c0;
            const device uint4* w4 = reinterpret_cast<const device uint4*>(packed) + ulong(m_tile) * 9ul * 96ul + ulong(lane);
            for (uint sb = 0u; sb < 9u; ++sb) {{
                uint4 c0 = w4[0]; uint4 c1 = w4[32]; uint4 c2 = w4[64];
                uint k_sb = sb * 256u;
                step4_u4_1ptr<{b_const}u>(c0.x, c0.y, c0.z, prev1, tg_lut, xb, k_sb,        2304u, a0, a1);
                step4_u4_1ptr<{b_const}u>(c0.w, c1.x, c1.y, prev1, tg_lut, xb, k_sb +  64u, 2304u, a0, a1);
                step4_u4_1ptr<{b_const}u>(c1.z, c1.w, c2.x, prev1, tg_lut, xb, k_sb + 128u, 2304u, a0, a1);
                step4_u4_1ptr<{b_const}u>(c2.y, c2.z, c2.w, prev1, tg_lut, xb, k_sb + 192u, 2304u, a0, a1);
                w4 += 96u;
            }}
            alpha = float(row_alpha[row]);
        }}
        for (uint j = 0u; j < {b_const}u; ++j) {{
            float2 s2 = a0[j] + a1[j];
            float s = s2.x + s2.y;
            s += metal::simd_shuffle_xor(s, ushort(1));
            float val = -INFINITY;
            uint rid = 0xFFFFFFFFu;
            if ((lane & 1u) == 0u && valid_row) {{
                float z = s * alpha;
                val = 30.0f * metal::precise::tanh(z * (1.0f / 30.0f));
                rid = row;
            }}
            float smax = metal::simd_max(val);
            uint cand = (val == smax) ? rid : 0xFFFFFFFFu;
            uint sidx = metal::simd_min(cand);
            if (lane == 0u) {{ sh_v[sg] = smax; sh_i[sg] = sidx; }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {{
                float bv = sh_v[0]; uint bi = sh_i[0];
                for (uint s_i = 1u; s_i < {num_sg}u; ++s_i) {{
                    if (sh_v[s_i] > bv || (sh_v[s_i] == bv && sh_i[s_i] < bi)) {{
                        bv = sh_v[s_i]; bi = sh_i[s_i];
                    }}
                }}
                part_val[ulong(j) * ulong(n_tg) + ulong(tgx)] = bv;
                part_idx[ulong(j) * ulong(n_tg) + ulong(tgx)] = bi;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_u4_lmhead_argmax1_1ptr_b{b_const}_sg{num_sg}_v{softcap_vocab}",
        input_names=["x", "packed", "lut", "row_alpha"],
        output_names=["part_val", "part_idx"],
        header=_U4_300_STEP4_COMPACT_HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


def aosoa_u4_lm_head_argmax(
    x: mx.array,
    packed: mx.array,
    lut: mx.array,
    row_alpha: mx.array,
    *,
    unpadded_vocab: int = 200058,
) -> Tuple[mx.array, mx.array]:
    """Fused on-chip `lm_head` + softcap + argmax for `B = 1..7` (0 full-vocab DRAM writes!)."""
    x2 = x.reshape(-1, 2304)
    if x2.dtype != mx.float32:
        x2 = x2.astype(mx.float32)
    b = int(x2.shape[0])
    padded_rows = int(row_alpha.shape[0])
    if padded_rows <= 0 or (padded_rows % 16) != 0:
        raise ValueError(f"row_alpha length ({padded_rows}) must be a positive multiple of 16.")
    v_valid = int(unpadded_vocab)
    if not (0 < v_valid <= padded_rows):
        raise ValueError(f"unpadded_vocab ({v_valid}) must satisfy 0 < unpadded_vocab <= {padded_rows}.")
    n_tiles = padded_rows // 16
    expected_bytes = n_tiles * 9 * 3 * 32 * 16  # 144 K-tiles * 96 B/block = 13,824 B/tile
    if int(packed.nbytes) != expected_bytes:
        raise ValueError(
            f"packed lm_head buffer size ({packed.nbytes} B) does not match {padded_rows} rows ({expected_bytes} B)."
        )
    if resolve_inkling_opt_flag("COASTLINE_INKLING_G13_DENSE"):
        num_sg = 4
        if b == 1:
            k1 = _get_aosoa_u4_lm_head_argmax_stage1(1, num_sg, v_valid)
        else:
            k1 = _get_aosoa_u4_lm_head_argmax_compact_stage1(b, num_sg, v_valid)
    else:
        num_sg = 2 if b == 1 else 4
        k1 = _get_aosoa_u4_lm_head_argmax_stage1(b, num_sg, v_valid)
    n_tg = (n_tiles + num_sg - 1) // num_sg
    nt = num_sg * 32
    pv, pi = k1(
        inputs=[x2, packed, lut, row_alpha],
        grid=(n_tg * nt, 1, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(b, n_tg), (b, n_tg)],
        output_dtypes=[mx.float32, mx.uint32],
    )
    out_idx, out_val = _get_argmax_stage2_kernel()(
        inputs=[pv, pi],
        grid=(b * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b,), (b,)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    return out_idx, out_val


# ---------------------------------------------------------------------------
# 3. MoE Variable-Rate Compact 32-Bit AoSoA-32 `tg8k` Kernels (`B = 1..7`)
# ---------------------------------------------------------------------------

_MOE_AOSOA_HEADER = r"""
constant uint AOSOA_Q[9] = {3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 12u};

template <uint RATE_ID> struct AosoaRate;
template <> struct AosoaRate<0u> { enum : uint { Q = 3u,  BL = 6u,  MASK = 0x3Fu }; };
template <> struct AosoaRate<1u> { enum : uint { Q = 4u,  BL = 8u,  MASK = 0xFFu }; };
template <> struct AosoaRate<2u> { enum : uint { Q = 5u,  BL = 10u, MASK = 0x3FFu }; };
template <> struct AosoaRate<3u> { enum : uint { Q = 6u,  BL = 12u, MASK = 0xFFFu }; };
template <> struct AosoaRate<4u> { enum : uint { Q = 7u,  BL = 14u, MASK = 0x3FFFu }; };
template <> struct AosoaRate<5u> { enum : uint { Q = 8u,  BL = 16u, MASK = 0xFFFFu }; };
template <> struct AosoaRate<6u> { enum : uint { Q = 9u,  BL = 18u, MASK = 0x3FFFFu }; };
template <> struct AosoaRate<7u> { enum : uint { Q = 10u, BL = 20u, MASK = 0xFFFFFu }; };
template <> struct AosoaRate<8u> { enum : uint { Q = 12u, BL = 24u, MASK = 0xFFFFFFu }; };

template <uint RATE_ID>
static inline void decode_idx8(uint u, ushort prev1, ushort prev2, thread uint* idx) {
    if (RATE_ID == 8u) {
        uint up = metal::simd_shuffle(u, prev1);
        idx[0] = ((up & 0x1FFu) << 3) | (u >> 21);
        idx[1] = ((up & 0x3Fu)  << 6) | ((u >> 18) & 0x3Fu);
        idx[2] = ((up & 0x7u)   << 9) | ((u >> 15) & 0x1FFu);
        idx[3] = (u >> 12) & 0xFFFu; idx[4] = (u >> 9) & 0xFFFu;
        idx[5] = (u >> 6)  & 0xFFFu; idx[6] = (u >> 3) & 0xFFFu; idx[7] = u & 0xFFFu;
    } else if (RATE_ID == 5u) {
        uint up = metal::simd_shuffle(u, prev1); uint w = ((up & 0x3FFu) << 16) | u;
        idx[0]=(w>>14)&0xFFFu; idx[1]=(w>>12)&0xFFFu; idx[2]=(w>>10)&0xFFFu; idx[3]=(w>>8)&0xFFFu;
        idx[4]=(w>>6)&0xFFFu;  idx[5]=(w>>4)&0xFFFu;  idx[6]=(w>>2)&0xFFFu;  idx[7]=w&0xFFFu;
    } else if (RATE_ID == 4u) {
        uint up = metal::simd_shuffle(u, prev1); uint w = ((up & 0x3FFu) << 14) | u;
        idx[0]=(w>>12)&0xFFFu; idx[1]=(w>>10)&0xFFFu; idx[2]=(w>>8)&0xFFFu; idx[3]=(w>>7)&0xFFFu;
        idx[4]=(w>>5)&0xFFFu;  idx[5]=(w>>3)&0xFFFu;  idx[6]=(w>>1)&0xFFFu; idx[7]=w&0xFFFu;
    } else if (RATE_ID == 3u) {
        uint up = metal::simd_shuffle(u, prev1); uint w = ((up & 0x3FFu) << 12) | u;
        idx[0]=(w>>10)&0xFFFu; idx[1]=(w>>9)&0xFFFu; idx[2]=(w>>7)&0xFFFu; idx[3]=(w>>6)&0xFFFu;
        idx[4]=(w>>4)&0xFFFu;  idx[5]=(w>>3)&0xFFFu; idx[6]=(w>>1)&0xFFFu; idx[7]=w&0xFFFu;
    } else if (RATE_ID == 2u) {
        uint up = metal::simd_shuffle(u, prev1); uint w = ((up & 0x3FFu) << 10) | u;
        idx[0]=(w>>8)&0xFFFu; idx[1]=(w>>7)&0xFFFu; idx[2]=(w>>6)&0xFFFu; idx[3]=(w>>5)&0xFFFu;
        idx[4]=(w>>3)&0xFFFu; idx[5]=(w>>2)&0xFFFu; idx[6]=(w>>1)&0xFFFu; idx[7]=w&0xFFFu;
    } else if (RATE_ID == 1u) {
        uint u1 = metal::simd_shuffle(u, prev1); uint u2 = metal::simd_shuffle(u, prev2);
        uint w = ((u2 & 0x7u) << 16) | (u1 << 8) | u;
        idx[0]=(w>>7)&0xFFFu; idx[1]=(w>>6)&0xFFFu; idx[2]=(w>>5)&0xFFFu; idx[3]=(w>>4)&0xFFFu;
        idx[4]=(w>>3)&0xFFFu; idx[5]=(w>>2)&0xFFFu; idx[6]=(w>>1)&0xFFFu; idx[7]=w&0xFFFu;
    } else if (RATE_ID == 0u) {
        uint u1 = metal::simd_shuffle(u, prev1); uint u2 = metal::simd_shuffle(u, prev2);
        uint w = ((u2 & 0x1Fu) << 12) | (u1 << 6) | u;
        idx[0]=(w>>5)&0xFFFu; idx[1]=(w>>4)&0xFFFu; idx[2]=(w>>3)&0xFFFu; idx[3]=(idx[2]*2517u+1365u)&0xFFFu;
        idx[4]=(w>>2)&0xFFFu; idx[5]=(w>>1)&0xFFFu; idx[6]=w&0xFFFu;      idx[7]=(idx[6]*2517u+1365u)&0xFFFu;
    } else if (RATE_ID == 6u) {
        uint up = metal::simd_shuffle(u, prev1); uint w = ((up & 0x1FFu) << 18) | u;
        idx[0]=(w>>15)&0xFFFu; idx[1]=(w>>13)&0xFFFu; idx[2]=(w>>11)&0xFFFu; idx[3]=(w>>9)&0xFFFu;
        idx[4]=(w>>6)&0xFFFu;  idx[5]=(w>>4)&0xFFFu;  idx[6]=(w>>2)&0xFFFu;  idx[7]=w&0xFFFu;
    } else {
        uint up = metal::simd_shuffle(u, prev1); uint w = ((up & 0x1FFu) << 20) | u;
        idx[0]=(w>>17)&0xFFFu; idx[1]=(w>>15)&0xFFFu; idx[2]=(w>>12)&0xFFFu; idx[3]=(w>>10)&0xFFFu;
        idx[4]=(w>>7)&0xFFFu;  idx[5]=(w>>5)&0xFFFu;  idx[6]=(w>>2)&0xFFFu;  idx[7]=w&0xFFFu;
    }
}

template <uint BL, uint MASK>
static inline uint pop_bits32(thread uint& rem, thread uint& nbits, thread const device uint*& wp) {
    if (nbits >= BL) { nbits -= BL; return (rem >> nbits) & MASK; }
    uint w = *wp; wp += 32u;
    uint need = BL - nbits;
    uint u = ((rem << need) | (w >> (32u - need))) & MASK;
    rem = w; nbits = 32u - need;
    return u;
}

template <uint BL, uint MASK>
static inline uint pop_bits16(thread uint& rem, thread uint& nbits, thread const device ushort*& wp) {
    if (nbits < BL) {
        rem = (rem << 16) | uint(*wp); wp += 32u; nbits += 16u;
        if (BL > 16u && nbits < BL) {
            rem = (rem << 16) | uint(*wp); wp += 32u; nbits += 16u;
        }
    }
    nbits -= BL;
    return (rem >> nbits) & MASK;
}

#define FMA8_PAIR(P, A0, A1, W01, W23, W45, W67) { \
    float4 va = *reinterpret_cast<const device float4*>(P); \
    float4 vb = *reinterpret_cast<const device float4*>((P) + 4u); \
    A0 = metal::fma(W01, va.xy, A0); A1 = metal::fma(W23, va.zw, A1); \
    A0 = metal::fma(W45, vb.xy, A0); A1 = metal::fma(W67, vb.zw, A1); \
}

template <uint RATE_ID>
static inline float sb16_b1(const device uint* sb_base, uint n_sb, uint lane, uint local_c0,
                            const threadgroup half* lp, const device float* x) {
    constexpr uint BL = AosoaRate<RATE_ID>::BL;
    constexpr uint MASK = AosoaRate<RATE_ID>::MASK;
    const ushort prev1 = ushort((lane + 31u) & 31u);
    const ushort prev2 = ushort((lane + 30u) & 31u);
    float2 a0 = float2(0.0f), a1 = float2(0.0f);
    const device uint* wp = sb_base + lane;
    const device float* xp = x + local_c0;
    for (uint sb = 0u; sb < n_sb; ++sb) {
        uint rem = 0u, nbits = 0u;
        for (uint t = 0u; t < 16u; ++t) {
            uint u = pop_bits32<BL, MASK>(rem, nbits, wp);
            uint idx[8]; decode_idx8<RATE_ID>(u, prev1, prev2, idx);
            FMA8_PAIR(xp, a0, a1,
                float2(float(lp[idx[0]]), float(lp[idx[1]])),
                float2(float(lp[idx[2]]), float(lp[idx[3]])),
                float2(float(lp[idx[4]]), float(lp[idx[5]])),
                float2(float(lp[idx[6]]), float(lp[idx[7]])));
            xp += 16u;
        }
    }
    float2 r = a0 + a1; float s = r.x + r.y;
    return s + metal::simd_shuffle_xor(s, ushort(1));
}

template <uint RATE_ID>
static inline void sb16_b2(const device uint* sb_base, uint n_sb, uint lane, uint local_c0,
                           const threadgroup half* lp, const device float* p0, const device float* p1,
                           thread float* out_sum) {
    constexpr uint BL = AosoaRate<RATE_ID>::BL;
    constexpr uint MASK = AosoaRate<RATE_ID>::MASK;
    const ushort prev1 = ushort((lane + 31u) & 31u);
    const ushort prev2 = ushort((lane + 30u) & 31u);
    float2 a0_0 = 0.0f, a1_0 = 0.0f, a0_1 = 0.0f, a1_1 = 0.0f;
    const device uint* wp = sb_base + lane;
    p0 += local_c0; p1 += local_c0;
    for (uint sb = 0u; sb < n_sb; ++sb) {
        uint rem = 0u, nbits = 0u;
        for (uint t = 0u; t < 16u; ++t) {
            uint u = pop_bits32<BL, MASK>(rem, nbits, wp);
            uint idx[8]; decode_idx8<RATE_ID>(u, prev1, prev2, idx);
            float2 w01 = float2(float(lp[idx[0]]), float(lp[idx[1]]));
            float2 w23 = float2(float(lp[idx[2]]), float(lp[idx[3]]));
            float2 w45 = float2(float(lp[idx[4]]), float(lp[idx[5]]));
            float2 w67 = float2(float(lp[idx[6]]), float(lp[idx[7]]));
            FMA8_PAIR(p0, a0_0, a1_0, w01, w23, w45, w67);
            FMA8_PAIR(p1, a0_1, a1_1, w01, w23, w45, w67);
            p0 += 16u; p1 += 16u;
        }
    }
    { float2 r = a0_0 + a1_0; float s = r.x + r.y; out_sum[0] = s + metal::simd_shuffle_xor(s, ushort(1)); }
    { float2 r = a0_1 + a1_1; float s = r.x + r.y; out_sum[1] = s + metal::simd_shuffle_xor(s, ushort(1)); }
}

template <uint RATE_ID>
static inline void sb16_bm(const device uint* sb_base, uint n_sb, uint lane, uint local_c0,
                           const threadgroup half* lp, const device float* x,
                           thread const ulong* x_offs, uint n_rt, thread float* out_sum) {
    if (n_rt == 1u) { out_sum[0] = sb16_b1<RATE_ID>(sb_base, n_sb, lane, local_c0, lp, x + x_offs[0]); return; }
    if (n_rt == 2u) { sb16_b2<RATE_ID>(sb_base, n_sb, lane, local_c0, lp, x + x_offs[0], x + x_offs[1], out_sum); return; }
    constexpr uint BL = AosoaRate<RATE_ID>::BL;
    constexpr uint MASK = AosoaRate<RATE_ID>::MASK;
    const ushort prev1 = ushort((lane + 31u) & 31u);
    const ushort prev2 = ushort((lane + 30u) & 31u);
    float2 a0_0=0,a1_0=0, a0_1=0,a1_1=0, a0_2=0,a1_2=0, a0_3=0,a1_3=0, a0_4=0,a1_4=0, a0_5=0,a1_5=0, a0_6=0,a1_6=0;
    const device float* p0 = x + x_offs[0] + local_c0;
    const device float* p1 = x + x_offs[1] + local_c0;
    const device float* p2 = x + x_offs[2] + local_c0;
    const device float* p3 = x + (n_rt > 3u ? x_offs[3] : x_offs[0]) + local_c0;
    const device float* p4 = x + (n_rt > 4u ? x_offs[4] : x_offs[0]) + local_c0;
    const device float* p5 = x + (n_rt > 5u ? x_offs[5] : x_offs[0]) + local_c0;
    const device float* p6 = x + (n_rt > 6u ? x_offs[6] : x_offs[0]) + local_c0;
    const device uint* wp = sb_base + lane;
    for (uint sb = 0u; sb < n_sb; ++sb) {
        uint rem = 0u, nbits = 0u;
        for (uint t = 0u; t < 16u; ++t) {
            uint u = pop_bits32<BL, MASK>(rem, nbits, wp);
            uint idx[8]; decode_idx8<RATE_ID>(u, prev1, prev2, idx);
            float2 w01 = float2(float(lp[idx[0]]), float(lp[idx[1]]));
            float2 w23 = float2(float(lp[idx[2]]), float(lp[idx[3]]));
            float2 w45 = float2(float(lp[idx[4]]), float(lp[idx[5]]));
            float2 w67 = float2(float(lp[idx[6]]), float(lp[idx[7]]));
            FMA8_PAIR(p0, a0_0, a1_0, w01, w23, w45, w67);
            FMA8_PAIR(p1, a0_1, a1_1, w01, w23, w45, w67);
            FMA8_PAIR(p2, a0_2, a1_2, w01, w23, w45, w67);
            if (n_rt > 3u) FMA8_PAIR(p3, a0_3, a1_3, w01, w23, w45, w67);
            if (n_rt > 4u) FMA8_PAIR(p4, a0_4, a1_4, w01, w23, w45, w67);
            if (n_rt > 5u) FMA8_PAIR(p5, a0_5, a1_5, w01, w23, w45, w67);
            if (n_rt > 6u) FMA8_PAIR(p6, a0_6, a1_6, w01, w23, w45, w67);
            p0 += 16u; p1 += 16u; p2 += 16u; p3 += 16u; p4 += 16u; p5 += 16u; p6 += 16u;
        }
    }
    #define RED2(I, A0, A1) { float2 r = (A0) + (A1); float s = r.x + r.y; out_sum[I] = s + metal::simd_shuffle_xor(s, ushort(1)); }
    RED2(0, a0_0, a1_0); RED2(1, a0_1, a1_1); RED2(2, a0_2, a1_2);
    if (n_rt > 3u) RED2(3, a0_3, a1_3);
    if (n_rt > 4u) RED2(4, a0_4, a1_4);
    if (n_rt > 5u) RED2(5, a0_5, a1_5);
    if (n_rt > 6u) RED2(6, a0_6, a1_6);
}

template <uint RATE_ID>
static inline float sb8_b1(const device ushort* sb_base, uint n_sb, uint lane, uint local_c0,
                           const threadgroup half* lp, const device float* x) {
    constexpr uint BL = AosoaRate<RATE_ID>::BL;
    constexpr uint MASK = AosoaRate<RATE_ID>::MASK;
    const ushort prev1 = ushort((lane + 31u) & 31u);
    const ushort prev2 = ushort((lane + 30u) & 31u);
    float2 a0 = float2(0.0f), a1 = float2(0.0f);
    const device ushort* wp = sb_base + lane;
    const device float* xp = x + local_c0;
    for (uint sb = 0u; sb < n_sb; ++sb) {
        uint rem = 0u, nbits = 0u;
        for (uint t = 0u; t < 8u; ++t) {
            uint u = pop_bits16<BL, MASK>(rem, nbits, wp);
            uint idx[8]; decode_idx8<RATE_ID>(u, prev1, prev2, idx);
            FMA8_PAIR(xp, a0, a1,
                float2(float(lp[idx[0]]), float(lp[idx[1]])),
                float2(float(lp[idx[2]]), float(lp[idx[3]])),
                float2(float(lp[idx[4]]), float(lp[idx[5]])),
                float2(float(lp[idx[6]]), float(lp[idx[7]])));
            xp += 16u;
        }
    }
    float2 r = a0 + a1; float s = r.x + r.y;
    return s + metal::simd_shuffle_xor(s, ushort(1));
}

template <uint RATE_ID>
static inline void sb8_b2(const device ushort* sb_base, uint n_sb, uint lane, uint local_c0,
                          const threadgroup half* lp, const device float* p0, const device float* p1,
                          thread float* out_sum) {
    constexpr uint BL = AosoaRate<RATE_ID>::BL;
    constexpr uint MASK = AosoaRate<RATE_ID>::MASK;
    const ushort prev1 = ushort((lane + 31u) & 31u);
    const ushort prev2 = ushort((lane + 30u) & 31u);
    float2 a0_0 = 0.0f, a1_0 = 0.0f, a0_1 = 0.0f, a1_1 = 0.0f;
    const device ushort* wp = sb_base + lane;
    p0 += local_c0; p1 += local_c0;
    for (uint sb = 0u; sb < n_sb; ++sb) {
        uint rem = 0u, nbits = 0u;
        for (uint t = 0u; t < 8u; ++t) {
            uint u = pop_bits16<BL, MASK>(rem, nbits, wp);
            uint idx[8]; decode_idx8<RATE_ID>(u, prev1, prev2, idx);
            float2 w01 = float2(float(lp[idx[0]]), float(lp[idx[1]]));
            float2 w23 = float2(float(lp[idx[2]]), float(lp[idx[3]]));
            float2 w45 = float2(float(lp[idx[4]]), float(lp[idx[5]]));
            float2 w67 = float2(float(lp[idx[6]]), float(lp[idx[7]]));
            FMA8_PAIR(p0, a0_0, a1_0, w01, w23, w45, w67);
            FMA8_PAIR(p1, a0_1, a1_1, w01, w23, w45, w67);
            p0 += 16u; p1 += 16u;
        }
    }
    { float2 r = a0_0 + a1_0; float s = r.x + r.y; out_sum[0] = s + metal::simd_shuffle_xor(s, ushort(1)); }
    { float2 r = a0_1 + a1_1; float s = r.x + r.y; out_sum[1] = s + metal::simd_shuffle_xor(s, ushort(1)); }
}

template <uint RATE_ID>
static inline void sb8_bm(const device ushort* sb_base, uint n_sb, uint lane, uint local_c0,
                          const threadgroup half* lp, const device float* x,
                          thread const ulong* x_offs, uint n_rt, thread float* out_sum) {
    if (n_rt == 1u) { out_sum[0] = sb8_b1<RATE_ID>(sb_base, n_sb, lane, local_c0, lp, x + x_offs[0]); return; }
    if (n_rt == 2u) { sb8_b2<RATE_ID>(sb_base, n_sb, lane, local_c0, lp, x + x_offs[0], x + x_offs[1], out_sum); return; }
    constexpr uint BL = AosoaRate<RATE_ID>::BL;
    constexpr uint MASK = AosoaRate<RATE_ID>::MASK;
    const ushort prev1 = ushort((lane + 31u) & 31u);
    const ushort prev2 = ushort((lane + 30u) & 31u);
    float2 a0_0=0,a1_0=0, a0_1=0,a1_1=0, a0_2=0,a1_2=0, a0_3=0,a1_3=0, a0_4=0,a1_4=0, a0_5=0,a1_5=0, a0_6=0,a1_6=0;
    const device float* p0 = x + x_offs[0] + local_c0;
    const device float* p1 = x + x_offs[1] + local_c0;
    const device float* p2 = x + x_offs[2] + local_c0;
    const device float* p3 = x + (n_rt > 3u ? x_offs[3] : x_offs[0]) + local_c0;
    const device float* p4 = x + (n_rt > 4u ? x_offs[4] : x_offs[0]) + local_c0;
    const device float* p5 = x + (n_rt > 5u ? x_offs[5] : x_offs[0]) + local_c0;
    const device float* p6 = x + (n_rt > 6u ? x_offs[6] : x_offs[0]) + local_c0;
    const device ushort* wp = sb_base + lane;
    for (uint sb = 0u; sb < n_sb; ++sb) {
        uint rem = 0u, nbits = 0u;
        for (uint t = 0u; t < 8u; ++t) {
            uint u = pop_bits16<BL, MASK>(rem, nbits, wp);
            uint idx[8]; decode_idx8<RATE_ID>(u, prev1, prev2, idx);
            float2 w01 = float2(float(lp[idx[0]]), float(lp[idx[1]]));
            float2 w23 = float2(float(lp[idx[2]]), float(lp[idx[3]]));
            float2 w45 = float2(float(lp[idx[4]]), float(lp[idx[5]]));
            float2 w67 = float2(float(lp[idx[6]]), float(lp[idx[7]]));
            FMA8_PAIR(p0, a0_0, a1_0, w01, w23, w45, w67);
            FMA8_PAIR(p1, a0_1, a1_1, w01, w23, w45, w67);
            FMA8_PAIR(p2, a0_2, a1_2, w01, w23, w45, w67);
            if (n_rt > 3u) FMA8_PAIR(p3, a0_3, a1_3, w01, w23, w45, w67);
            if (n_rt > 4u) FMA8_PAIR(p4, a0_4, a1_4, w01, w23, w45, w67);
            if (n_rt > 5u) FMA8_PAIR(p5, a0_5, a1_5, w01, w23, w45, w67);
            if (n_rt > 6u) FMA8_PAIR(p6, a0_6, a1_6, w01, w23, w45, w67);
            p0 += 16u; p1 += 16u; p2 += 16u; p3 += 16u; p4 += 16u; p5 += 16u; p6 += 16u;
        }
    }
    RED2(0, a0_0, a1_0); RED2(1, a0_1, a1_1); RED2(2, a0_2, a1_2);
    if (n_rt > 3u) RED2(3, a0_3, a1_3);
    if (n_rt > 4u) RED2(4, a0_4, a1_4);
    if (n_rt > 5u) RED2(5, a0_5, a1_5);
    if (n_rt > 6u) RED2(6, a0_6, a1_6);
    #undef RED2
}
"""

# Compact unroll-disabled MoE header for Apple G13 (M1 Pro): cuts LLVM register pressure
# and code bloat across the 9-rate switch while staying 0.000000 bit-exact.
_MOE_AOSOA_COMPACT_HEADER = _MOE_AOSOA_HEADER.replace(
    "for (uint t = 0u; t < 16u; ++t) {",
    "#pragma clang loop unroll(disable)\n        for (uint t = 0u; t < 16u; ++t) {",
).replace(
    "for (uint t = 0u; t < 8u; ++t) {",
    "#pragma clang loop unroll(disable)\n        for (uint t = 0u; t < 8u; ++t) {",
)
assert _MOE_AOSOA_COMPACT_HEADER.count("#pragma clang loop unroll(disable)") == 6


@functools.lru_cache(maxsize=None)
def _get_aosoa_moe_gu_b1_kernel(has_pass_alpha: bool, num_sg: int = 6, compact: bool = False):
    nt = num_sg * 32
    inputs = ["x", "ga", "go", "gr", "gc", "gl", "gal", "ua", "uo", "ur", "uc", "ul", "ual", "idx"]
    if has_pass_alpha:
        inputs.extend(["gpa", "upa"])
        pa_sel = "const device half* ppa = is_up ? upa : gpa;"
        pa_mul = " * float(ppa[ulong(e) * 1152ul + ulong(row)])"
    else:
        pa_sel = ""
        pa_mul = ""
    src = f"""
        const uint y = threadgroup_position_in_grid.y;
        const bool is_up = y >= 8u;
        const uint slot = y & 7u;
        const uint e = uint(idx[slot]);
        const device uchar* pa = is_up ? ua : ga; const device uint* po = is_up ? uo : go;
        const device uchar* pr = is_up ? ur : gr; const device uchar* pc = is_up ? uc : gc;
        const device half* pl = is_up ? ul : gl;  const device half* pal = is_up ? ual : gal;
        {pa_sel}
        device float* pout = is_up ? u_out : g_out;
        const uint tid = thread_position_in_threadgroup.x;
        threadgroup half tg_lut[4096];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(pl + ulong(pc[e]) * 4096ul);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += {nt}u) d4[i] = s4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        if (m_tile >= 72u) return;
        const uint rid = uint(pr[e]);
        const uint q = AOSOA_Q[rid];
        const device uint* sb = reinterpret_cast<const device uint*>(pa + ulong(po[e])) + ulong(m_tile) * 9ul * ulong(q) * 32ul;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        float sum = 0.0f;
        switch (rid) {{
            case 0u: sum = sb16_b1<0u>(sb, 9u, lane, local_c0, tg_lut, x); break;
            case 1u: sum = sb16_b1<1u>(sb, 9u, lane, local_c0, tg_lut, x); break;
            case 2u: sum = sb16_b1<2u>(sb, 9u, lane, local_c0, tg_lut, x); break;
            case 3u: sum = sb16_b1<3u>(sb, 9u, lane, local_c0, tg_lut, x); break;
            case 4u: sum = sb16_b1<4u>(sb, 9u, lane, local_c0, tg_lut, x); break;
            case 5u: sum = sb16_b1<5u>(sb, 9u, lane, local_c0, tg_lut, x); break;
            case 6u: sum = sb16_b1<6u>(sb, 9u, lane, local_c0, tg_lut, x); break;
            case 7u: sum = sb16_b1<7u>(sb, 9u, lane, local_c0, tg_lut, x); break;
            default: sum = sb16_b1<8u>(sb, 9u, lane, local_c0, tg_lut, x); break;
        }}
        if ((lane & 1u) == 0u) {{
            uint row = m_tile * 16u + local_r;
            float alpha = float(pal[ulong(e) * 1152ul + ulong(row)]){pa_mul};
            pout[ulong(slot) * 1152ul + ulong(row)] = sum * alpha;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_moe_gu_b1_pa{int(has_pass_alpha)}_sg{num_sg}_c{int(compact)}",
        input_names=inputs,
        output_names=["g_out", "u_out"],
        header=_MOE_AOSOA_COMPACT_HEADER if compact else _MOE_AOSOA_HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


def aosoa_moe_gate_up_b1(
    x: mx.array,
    ga: mx.array, go: mx.array, gr: mx.array, gc: mx.array, gl: mx.array, gal: mx.array,
    ua: mx.array, uo: mx.array, ur: mx.array, uc: mx.array, ul: mx.array, ual: mx.array,
    indices: mx.array,
    *,
    g_pa: Optional[mx.array] = None,
    u_pa: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    has_pa = (g_pa is not None) and (u_pa is not None)
    g13_moe = resolve_inkling_opt_flag("COASTLINE_INKLING_G13_MOE")
    num_sg = 8 if g13_moe else 3
    nt = num_sg * 32
    n_tg = (72 + num_sg - 1) // num_sg
    k = _get_aosoa_moe_gu_b1_kernel(has_pa, num_sg, compact=g13_moe)
    inps = [x, ga, go, gr, gc, gl, gal, ua, uo, ur, uc, ul, ual, indices.reshape(-1).astype(mx.uint32)]
    if has_pa:
        inps.extend([g_pa, u_pa])
    g, u = k(
        inputs=inps,
        grid=(n_tg * nt, 16, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(1, 8, 1152), (1, 8, 1152)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return g, u


@functools.lru_cache(maxsize=None)
def _get_aosoa_moe_gu_bm_kernel(has_pass_alpha: bool, num_sg: int = 4):
    nt = num_sg * 32
    inputs = ["x", "ga", "go", "gr", "gc", "gl", "gal", "ua", "uo", "ur", "uc", "ul", "ual", "ue", "ro", "srt"]
    if has_pass_alpha:
        inputs.extend(["gpa", "upa"])
        pa_sel = "const device half* ppa = is_up ? upa : gpa;"
        pa_mul = " * float(ppa[ulong(e) * 1152ul + ulong(row)])"
    else:
        pa_sel = ""
        pa_mul = ""
    src = f"""
        const uint max_u = uint(ue_shape[0]);
        const uint y = threadgroup_position_in_grid.y;
        const bool is_up = y >= max_u;
        const uint u_idx = is_up ? (y - max_u) : y;
        const uint start = ro[u_idx];
        const uint end = ro[u_idx + 1u];
        const uint n_rt = end - start;
        if (n_rt == 0u) return;
        const uint e = uint(ue[u_idx]);
        const device uchar* pa = is_up ? ua : ga; const device uint* po = is_up ? uo : go;
        const device uchar* pr = is_up ? ur : gr; const device uchar* pc = is_up ? uc : gc;
        const device half* pl = is_up ? ul : gl;  const device half* pal = is_up ? ual : gal;
        {pa_sel}
        device float* pout = is_up ? u_out : g_out;
        const uint tid = thread_position_in_threadgroup.x;
        threadgroup half tg_lut[4096];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(pl + ulong(pc[e]) * 4096ul);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += {nt}u) d4[i] = s4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        if (m_tile >= 72u) return;
        uint rts[7]; ulong x_offs[7];
        for (uint i = 0u; i < n_rt; ++i) {{ rts[i] = srt[start + i]; x_offs[i] = ulong(rts[i] >> 3) * 2304ul; }}
        const uint rid = uint(pr[e]);
        const uint q = AOSOA_Q[rid];
        const device uint* sb = reinterpret_cast<const device uint*>(pa + ulong(po[e])) + ulong(m_tile) * 9ul * ulong(q) * 32ul;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        float sums[7];
        switch (rid) {{
            case 0u: sb16_bm<0u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
            case 1u: sb16_bm<1u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
            case 2u: sb16_bm<2u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
            case 3u: sb16_bm<3u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
            case 4u: sb16_bm<4u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
            case 5u: sb16_bm<5u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
            case 6u: sb16_bm<6u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
            case 7u: sb16_bm<7u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
            default: sb16_bm<8u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
        }}
        if ((lane & 1u) == 0u) {{
            uint row = m_tile * 16u + local_r;
            float alpha = float(pal[ulong(e) * 1152ul + ulong(row)]){pa_mul};
            for (uint i = 0u; i < n_rt; ++i) pout[ulong(rts[i]) * 1152ul + ulong(row)] = sums[i] * alpha;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_moe_gu_bm_pa{int(has_pass_alpha)}_sg{num_sg}",
        input_names=inputs,
        output_names=["g_out", "u_out"],
        header=_MOE_AOSOA_HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_aosoa_moe_gu_chunk2_kernel(has_pass_alpha: bool, num_sg: int = 6):
    """Max-2-route chunked AoSoA MoE gate+up kernel (compiles only b1+b2, zero 7-ptr register spill on G13!)."""
    nt = num_sg * 32
    inputs = ["x", "ga", "go", "gr", "gc", "gl", "gal", "ua", "uo", "ur", "uc", "ul", "ual", "ue", "ro", "srt"]
    if has_pass_alpha:
        inputs.extend(["gpa", "upa"])
        pa_sel = "const device half* ppa = is_up ? upa : gpa;"
        pa_mul = " * float(ppa[ulong(e) * 1152ul + ulong(row)])"
    else:
        pa_sel = ""
        pa_mul = ""
    src = f"""
        const uint max_u = uint(ue_shape[0]);
        const uint y = threadgroup_position_in_grid.y;
        const bool is_up = y >= max_u;
        const uint u_idx = is_up ? (y - max_u) : y;
        const uint start = ro[u_idx];
        const uint end = ro[u_idx + 1u];
        const uint cs = start + threadgroup_position_in_grid.z * 2u;
        if (cs >= end) return;
        const uint cn = min(2u, end - cs);
        const uint e = uint(ue[u_idx]);
        const device uchar* pa = is_up ? ua : ga; const device uint* po = is_up ? uo : go;
        const device uchar* pr = is_up ? ur : gr; const device uchar* pc = is_up ? uc : gc;
        const device half* pl = is_up ? ul : gl;  const device half* pal = is_up ? ual : gal;
        {pa_sel}
        device float* pout = is_up ? u_out : g_out;
        const uint tid = thread_position_in_threadgroup.x;
        threadgroup half tg_lut[4096];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(pl + ulong(pc[e]) * 4096ul);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += {nt}u) d4[i] = s4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        if (m_tile >= 72u) return;
        const uint rid = uint(pr[e]);
        const uint q = AOSOA_Q[rid];
        const device uint* sb = reinterpret_cast<const device uint*>(pa + ulong(po[e])) + ulong(m_tile) * 9ul * ulong(q) * 32ul;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const uint r0 = srt[cs];
        const device float* p0 = x + ulong(r0 >> 3) * 2304ul;
        if (cn == 1u) {{
            float sum = 0.0f;
            switch (rid) {{
                case 0u: sum = sb16_b1<0u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
                case 1u: sum = sb16_b1<1u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
                case 2u: sum = sb16_b1<2u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
                case 3u: sum = sb16_b1<3u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
                case 4u: sum = sb16_b1<4u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
                case 5u: sum = sb16_b1<5u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
                case 6u: sum = sb16_b1<6u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
                case 7u: sum = sb16_b1<7u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
                default: sum = sb16_b1<8u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
            }}
            if ((lane & 1u) == 0u) {{
                uint row = m_tile * 16u + local_r;
                float alpha = float(pal[ulong(e) * 1152ul + ulong(row)]){pa_mul};
                pout[ulong(r0) * 1152ul + ulong(row)] = sum * alpha;
            }}
        }} else {{
            const uint r1 = srt[cs + 1u];
            const device float* p1 = x + ulong(r1 >> 3) * 2304ul;
            float sums[2];
            switch (rid) {{
                case 0u: sb16_b2<0u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
                case 1u: sb16_b2<1u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
                case 2u: sb16_b2<2u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
                case 3u: sb16_b2<3u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
                case 4u: sb16_b2<4u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
                case 5u: sb16_b2<5u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
                case 6u: sb16_b2<6u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
                case 7u: sb16_b2<7u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
                default: sb16_b2<8u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
            }}
            if ((lane & 1u) == 0u) {{
                uint row = m_tile * 16u + local_r;
                float alpha = float(pal[ulong(e) * 1152ul + ulong(row)]){pa_mul};
                pout[ulong(r0) * 1152ul + ulong(row)] = sums[0] * alpha;
                pout[ulong(r1) * 1152ul + ulong(row)] = sums[1] * alpha;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_moe_gu_chunk2_pa{int(has_pass_alpha)}_sg{num_sg}",
        input_names=inputs,
        output_names=["g_out", "u_out"],
        header=_MOE_AOSOA_COMPACT_HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


def aosoa_moe_gate_up_dedup_smallb(
    x: mx.array,
    ga: mx.array, go: mx.array, gr: mx.array, gc: mx.array, gl: mx.array, gal: mx.array,
    ua: mx.array, uo: mx.array, ur: mx.array, uc: mx.array, ul: mx.array, ual: mx.array,
    uniq_exp: mx.array, route_offs: mx.array, sorted_rt: mx.array, b: int,
    *,
    g_pa: Optional[mx.array] = None,
    u_pa: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    has_pa = (g_pa is not None) and (u_pa is not None)
    max_u = int(uniq_exp.shape[0])
    inps = [x, ga, go, gr, gc, gl, gal, ua, uo, ur, uc, ul, ual, uniq_exp, route_offs, sorted_rt]
    if has_pa:
        inps.extend([g_pa, u_pa])
    if resolve_inkling_opt_flag("COASTLINE_INKLING_G13_MOE"):
        num_sg = 6
        nt = num_sg * 32
        n_tg = (72 + num_sg - 1) // num_sg
        n_z = (b + 1) // 2
        k = _get_aosoa_moe_gu_chunk2_kernel(has_pa, num_sg)
        g, u = k(
            inputs=inps,
            grid=(n_tg * nt, 2 * max_u, n_z),
            threadgroup=(nt, 1, 1),
            output_shapes=[(b, 8, 1152), (b, 8, 1152)],
            output_dtypes=[mx.float32, mx.float32],
        )
        return g, u
    num_sg = 4
    nt = num_sg * 32
    n_tg = (72 + num_sg - 1) // num_sg
    k = _get_aosoa_moe_gu_bm_kernel(has_pa, num_sg)
    g, u = k(
        inputs=inps,
        grid=(n_tg * nt, 2 * max_u, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(b, 8, 1152), (b, 8, 1152)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return g, u


@functools.lru_cache(maxsize=None)
def _get_aosoa_moe_down_b1_kernel(has_pass_alpha: bool, num_sg: int = 6, compact: bool = False):
    nt = num_sg * 32
    inputs = ["x", "da", "doff", "dr", "dc", "dl", "dal", "idx"]
    if has_pass_alpha:
        inputs.append("dpa")
        pa_mul = " * float(dpa[ulong(e) * 2304ul + ulong(row)])"
    else:
        pa_mul = ""
    src = f"""
        const uint slot = threadgroup_position_in_grid.y;
        const uint e = uint(idx[slot]);
        const uint tid = thread_position_in_threadgroup.x;
        threadgroup half tg_lut[4096];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(dl + ulong(dc[e]) * 4096ul);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += {nt}u) d4[i] = s4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        if (m_tile >= 144u) return;
        const uint rid = uint(dr[e]);
        const uint q = AOSOA_Q[rid];
        const device ushort* sb = reinterpret_cast<const device ushort*>(da + ulong(doff[e])) + ulong(m_tile) * 9ul * ulong(q) * 32ul;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const device float* x_slot = x + ulong(slot) * 1152ul;
        float sum = 0.0f;
        switch (rid) {{
            case 0u: sum = sb8_b1<0u>(sb, 9u, lane, local_c0, tg_lut, x_slot); break;
            case 1u: sum = sb8_b1<1u>(sb, 9u, lane, local_c0, tg_lut, x_slot); break;
            case 2u: sum = sb8_b1<2u>(sb, 9u, lane, local_c0, tg_lut, x_slot); break;
            case 3u: sum = sb8_b1<3u>(sb, 9u, lane, local_c0, tg_lut, x_slot); break;
            case 4u: sum = sb8_b1<4u>(sb, 9u, lane, local_c0, tg_lut, x_slot); break;
            case 5u: sum = sb8_b1<5u>(sb, 9u, lane, local_c0, tg_lut, x_slot); break;
            case 6u: sum = sb8_b1<6u>(sb, 9u, lane, local_c0, tg_lut, x_slot); break;
            case 7u: sum = sb8_b1<7u>(sb, 9u, lane, local_c0, tg_lut, x_slot); break;
            default: sum = sb8_b1<8u>(sb, 9u, lane, local_c0, tg_lut, x_slot); break;
        }}
        if ((lane & 1u) == 0u) {{
            uint row = m_tile * 16u + local_r;
            float alpha = float(dal[ulong(e) * 2304ul + ulong(row)]){pa_mul};
            out[ulong(slot) * 2304ul + ulong(row)] = sum * alpha;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_moe_dn_b1_pa{int(has_pass_alpha)}_sg{num_sg}_c{int(compact)}",
        input_names=inputs,
        output_names=["out"],
        header=_MOE_AOSOA_COMPACT_HEADER if compact else _MOE_AOSOA_HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


def aosoa_moe_down_b1(
    x: mx.array,
    da: mx.array, doff: mx.array, dr: mx.array, dc: mx.array, dl: mx.array, dal: mx.array,
    indices: mx.array,
    *,
    pass_alpha: Optional[mx.array] = None,
) -> mx.array:
    has_pa = pass_alpha is not None
    g13_moe = resolve_inkling_opt_flag("COASTLINE_INKLING_G13_MOE")
    num_sg = 6 if g13_moe else 3
    nt = num_sg * 32
    n_tg = (144 + num_sg - 1) // num_sg
    k = _get_aosoa_moe_down_b1_kernel(has_pa, num_sg, compact=g13_moe)
    inps = [x, da, doff, dr, dc, dl, dal, indices.reshape(-1).astype(mx.uint32)]
    if has_pa:
        inps.append(pass_alpha)
    return k(
        inputs=inps,
        grid=(n_tg * nt, 8, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(1, 8, 2304)],
        output_dtypes=[mx.float32],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_aosoa_moe_down_bm_kernel(has_pass_alpha: bool, num_sg: int = 4):
    nt = num_sg * 32
    inputs = ["x", "da", "doff", "dr", "dc", "dl", "dal", "ue", "ro", "srt"]
    if has_pass_alpha:
        inputs.append("dpa")
        pa_mul = " * float(dpa[ulong(e) * 2304ul + ulong(row)])"
    else:
        pa_mul = ""
    src = f"""
        const uint u_idx = threadgroup_position_in_grid.y;
        const uint start = ro[u_idx];
        const uint end = ro[u_idx + 1u];
        const uint n_rt = end - start;
        if (n_rt == 0u) return;
        const uint e = uint(ue[u_idx]);
        const uint tid = thread_position_in_threadgroup.x;
        threadgroup half tg_lut[4096];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(dl + ulong(dc[e]) * 4096ul);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += {nt}u) d4[i] = s4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        if (m_tile >= 144u) return;
        uint rts[7]; ulong x_offs[7];
        for (uint i = 0u; i < n_rt; ++i) {{ rts[i] = srt[start + i]; x_offs[i] = ulong(rts[i]) * 1152ul; }}
        const uint rid = uint(dr[e]);
        const uint q = AOSOA_Q[rid];
        const device ushort* sb = reinterpret_cast<const device ushort*>(da + ulong(doff[e])) + ulong(m_tile) * 9ul * ulong(q) * 32ul;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        float sums[7];
        switch (rid) {{
            case 0u: sb8_bm<0u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
            case 1u: sb8_bm<1u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
            case 2u: sb8_bm<2u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
            case 3u: sb8_bm<3u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
            case 4u: sb8_bm<4u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
            case 5u: sb8_bm<5u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
            case 6u: sb8_bm<6u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
            case 7u: sb8_bm<7u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
            default: sb8_bm<8u>(sb, 9u, lane, local_c0, tg_lut, x, x_offs, n_rt, sums); break;
        }}
        if ((lane & 1u) == 0u) {{
            uint row = m_tile * 16u + local_r;
            float alpha = float(dal[ulong(e) * 2304ul + ulong(row)]){pa_mul};
            for (uint i = 0u; i < n_rt; ++i) out[ulong(rts[i]) * 2304ul + ulong(row)] = sums[i] * alpha;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_moe_dn_bm_pa{int(has_pass_alpha)}_sg{num_sg}",
        input_names=inputs,
        output_names=["out"],
        header=_MOE_AOSOA_HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_aosoa_moe_down_chunk2_kernel(has_pass_alpha: bool, num_sg: int = 4):
    """Max-2-route chunked AoSoA MoE down kernel (compiles only b1+b2, zero 7-ptr register spill on G13!)."""
    nt = num_sg * 32
    inputs = ["x", "da", "doff", "dr", "dc", "dl", "dal", "ue", "ro", "srt"]
    if has_pass_alpha:
        inputs.append("dpa")
        pa_mul = " * float(dpa[ulong(e) * 2304ul + ulong(row)])"
    else:
        pa_mul = ""
    src = f"""
        const uint u_idx = threadgroup_position_in_grid.y;
        const uint start = ro[u_idx];
        const uint end = ro[u_idx + 1u];
        const uint cs = start + threadgroup_position_in_grid.z * 2u;
        if (cs >= end) return;
        const uint cn = min(2u, end - cs);
        const uint e = uint(ue[u_idx]);
        const uint tid = thread_position_in_threadgroup.x;
        threadgroup half tg_lut[4096];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(dl + ulong(dc[e]) * 4096ul);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += {nt}u) d4[i] = s4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        if (m_tile >= 144u) return;
        const uint rid = uint(dr[e]);
        const uint q = AOSOA_Q[rid];
        const device ushort* sb = reinterpret_cast<const device ushort*>(da + ulong(doff[e])) + ulong(m_tile) * 9ul * ulong(q) * 32ul;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        const uint r0 = srt[cs];
        const device float* p0 = x + ulong(r0) * 1152ul;
        if (cn == 1u) {{
            float sum = 0.0f;
            switch (rid) {{
                case 0u: sum = sb8_b1<0u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
                case 1u: sum = sb8_b1<1u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
                case 2u: sum = sb8_b1<2u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
                case 3u: sum = sb8_b1<3u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
                case 4u: sum = sb8_b1<4u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
                case 5u: sum = sb8_b1<5u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
                case 6u: sum = sb8_b1<6u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
                case 7u: sum = sb8_b1<7u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
                default: sum = sb8_b1<8u>(sb, 9u, lane, local_c0, tg_lut, p0); break;
            }}
            if ((lane & 1u) == 0u) {{
                uint row = m_tile * 16u + local_r;
                float alpha = float(dal[ulong(e) * 2304ul + ulong(row)]){pa_mul};
                out[ulong(r0) * 2304ul + ulong(row)] = sum * alpha;
            }}
        }} else {{
            const uint r1 = srt[cs + 1u];
            const device float* p1 = x + ulong(r1) * 1152ul;
            float sums[2];
            switch (rid) {{
                case 0u: sb8_b2<0u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
                case 1u: sb8_b2<1u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
                case 2u: sb8_b2<2u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
                case 3u: sb8_b2<3u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
                case 4u: sb8_b2<4u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
                case 5u: sb8_b2<5u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
                case 6u: sb8_b2<6u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
                case 7u: sb8_b2<7u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
                default: sb8_b2<8u>(sb, 9u, lane, local_c0, tg_lut, p0, p1, sums); break;
            }}
            if ((lane & 1u) == 0u) {{
                uint row = m_tile * 16u + local_r;
                float alpha = float(dal[ulong(e) * 2304ul + ulong(row)]){pa_mul};
                out[ulong(r0) * 2304ul + ulong(row)] = sums[0] * alpha;
                out[ulong(r1) * 2304ul + ulong(row)] = sums[1] * alpha;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_moe_dn_chunk2_pa{int(has_pass_alpha)}_sg{num_sg}",
        input_names=inputs,
        output_names=["out"],
        header=_MOE_AOSOA_COMPACT_HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


def aosoa_moe_down_dedup_smallb(
    x: mx.array,
    da: mx.array, doff: mx.array, dr: mx.array, dc: mx.array, dl: mx.array, dal: mx.array,
    uniq_exp: mx.array, route_offs: mx.array, sorted_rt: mx.array, b: int,
    *,
    pass_alpha: Optional[mx.array] = None,
) -> mx.array:
    has_pa = pass_alpha is not None
    max_u = int(uniq_exp.shape[0])
    inps = [x, da, doff, dr, dc, dl, dal, uniq_exp, route_offs, sorted_rt]
    if has_pa:
        inps.append(pass_alpha)
    if resolve_inkling_opt_flag("COASTLINE_INKLING_G13_MOE"):
        num_sg = 4
        nt = num_sg * 32
        n_tg = (144 + num_sg - 1) // num_sg
        n_z = (b + 1) // 2
        k = _get_aosoa_moe_down_chunk2_kernel(has_pa, num_sg)
        return k(
            inputs=inps,
            grid=(n_tg * nt, max_u, n_z),
            threadgroup=(nt, 1, 1),
            output_shapes=[(b, 8, 2304)],
            output_dtypes=[mx.float32],
        )[0]
    num_sg = 4
    nt = num_sg * 32
    n_tg = (144 + num_sg - 1) // num_sg
    k = _get_aosoa_moe_down_bm_kernel(has_pa, num_sg)
    return k(
        inputs=inps,
        grid=(n_tg * nt, max_u, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(b, 8, 2304)],
        output_dtypes=[mx.float32],
    )[0]


# ---------------------------------------------------------------------------
# 4. AoSoA-32 MoE Unpacker (for `T > 7` Prefill & Gate T0 Bit-Exact Audit)
# ---------------------------------------------------------------------------

_MOE_UNPACK_HEADER = _MOE_AOSOA_HEADER + r"""
template <uint RATE_ID, bool IS_SB16>
static inline void unpack_aosoa_sb(
    const device uchar* arena_e,
    uint m_tile,
    uint sb,
    uint n_sb,
    uint lane,
    const threadgroup half* lp,
    float alpha,
    device half* dst_row)
{
    constexpr uint Q = AosoaRate<RATE_ID>::Q;
    constexpr uint BL = AosoaRate<RATE_ID>::BL;
    constexpr uint MASK = AosoaRate<RATE_ID>::MASK;
    const ushort prev1 = ushort((lane + 31u) & 31u);
    const ushort prev2 = ushort((lane + 30u) & 31u);
    const uint local_c0 = (lane & 1u) << 3;
    if (IS_SB16) {
        const device uint* wp = reinterpret_cast<const device uint*>(arena_e)
            + (ulong(m_tile) * ulong(n_sb) + ulong(sb)) * ulong(Q) * 32ul + ulong(lane);
        device half* dst = dst_row + ulong(sb) * 256ul + ulong(local_c0);
        uint rem = 0u, nbits = 0u;
        for (uint t = 0u; t < 16u; ++t) {
            uint u = pop_bits32<BL, MASK>(rem, nbits, wp);
            uint idx[8]; decode_idx8<RATE_ID>(u, prev1, prev2, idx);
            *reinterpret_cast<device half4*>(dst) = half4(
                half(float(lp[idx[0]]) * alpha),
                half(float(lp[idx[1]]) * alpha),
                half(float(lp[idx[2]]) * alpha),
                half(float(lp[idx[3]]) * alpha));
            *reinterpret_cast<device half4*>(dst + 4u) = half4(
                half(float(lp[idx[4]]) * alpha),
                half(float(lp[idx[5]]) * alpha),
                half(float(lp[idx[6]]) * alpha),
                half(float(lp[idx[7]]) * alpha));
            dst += 16u;
        }
    } else {
        const device ushort* wp = reinterpret_cast<const device ushort*>(arena_e)
            + (ulong(m_tile) * ulong(n_sb) + ulong(sb)) * ulong(Q) * 32ul + ulong(lane);
        device half* dst = dst_row + ulong(sb) * 128ul + ulong(local_c0);
        uint rem = 0u, nbits = 0u;
        for (uint t = 0u; t < 8u; ++t) {
            uint u = pop_bits16<BL, MASK>(rem, nbits, wp);
            uint idx[8]; decode_idx8<RATE_ID>(u, prev1, prev2, idx);
            *reinterpret_cast<device half4*>(dst) = half4(
                half(float(lp[idx[0]]) * alpha),
                half(float(lp[idx[1]]) * alpha),
                half(float(lp[idx[2]]) * alpha),
                half(float(lp[idx[3]]) * alpha));
            *reinterpret_cast<device half4*>(dst + 4u) = half4(
                half(float(lp[idx[4]]) * alpha),
                half(float(lp[idx[5]]) * alpha),
                half(float(lp[idx[6]]) * alpha),
                half(float(lp[idx[7]]) * alpha));
            dst += 16u;
        }
    }
}

template <uint RATE_ID, bool IS_SB16, bool HAS_PA, uint N_SB, uint ITERS>
static inline void unpack_aosoa_panel_sbs(
    const device uchar* arena_e,
    const device half* row_alpha_e,
    const device half* pass_alpha_e,
    uint mt_start,
    uint lin_start,
    uint total_sb,
    uint lane,
    const threadgroup half* lp,
    device half* out_e,
    ulong n_cols)
{
    const uint local_r = lane >> 1;
    uint cached_mt = 0xFFFFFFFFu;
    float alpha = 0.0f;
    for (uint rep = 0u; rep < ITERS; ++rep) {
        const uint lin = lin_start + rep;
        if (lin >= total_sb) break;
        const uint rel_mt = lin / N_SB;
        const uint sb = lin - rel_mt * N_SB;
        const uint m_tile = mt_start + rel_mt;
        const uint rel_row = rel_mt * 16u + local_r;
        if (m_tile != cached_mt) {
            const uint abs_row = m_tile * 16u + local_r;
            alpha = float(row_alpha_e[abs_row]);
            if (HAS_PA) {
                alpha *= float(pass_alpha_e[abs_row]);
            }
            cached_mt = m_tile;
        }
        device half* dst_row = out_e + ulong(rel_row) * n_cols;
        unpack_aosoa_sb<RATE_ID, IS_SB16>(arena_e, m_tile, sb, N_SB, lane, lp, alpha, dst_row);
    }
}
"""


@functools.lru_cache(maxsize=None)
def _get_var_moe_unpack_panel_f16_kernel(m: int, n: int, has_pass_alpha: bool, sb_per_tg: int):
    kt = n // 16
    is_sb16 = (kt % 16) == 0
    n_sb = kt // (16 if is_sb16 else 8)
    sb_flag = "true" if is_sb16 else "false"
    pa_flag = "true" if has_pass_alpha else "false"
    iters = sb_per_tg // 4
    inputs = ["arena", "offsets", "rates", "cids", "luts", "row_alpha", "exp_ids", "params"]
    if has_pass_alpha:
        inputs.append("pass_alpha")
        pa_ptr_expr = f"pass_alpha + ulong(e) * {m}ul"
    else:
        pa_ptr_expr = "row_alpha_e"
    cases = "\n        ".join(
        f"case {rid}u: unpack_aosoa_panel_sbs<{rid}u, {sb_flag}, {pa_flag}, {n_sb}u, {iters}u>("
        f"arena_e, row_alpha_e, pass_alpha_e, mt_start, lin_start, total_sb, lane, tg_lut, out_e, {n}ul); break;"
        for rid in range(9)
    )
    src = f"""
        const uint sel_idx = threadgroup_position_in_grid.y;
        const uint e = uint(exp_ids[sel_idx]);
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint mt_start = params[0];
        const uint mt_panel = params[1];
        const uint total_sb = mt_panel * {n_sb}u;
        const uint lin_start = (threadgroup_position_in_grid.x * 4u + sg) * {iters}u;
        if (threadgroup_position_in_grid.x * {sb_per_tg}u >= total_sb) return;

        threadgroup half tg_lut[4096];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(luts + ulong(cids[e]) * 4096ul);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += 128u) d4[i] = s4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lin_start >= total_sb) return;
        const device uchar* arena_e = arena + ulong(offsets[e]);
        const device half* row_alpha_e = row_alpha + ulong(e) * {m}ul;
        const device half* pass_alpha_e = {pa_ptr_expr};
        const uint row_count = mt_panel * 16u;
        device half* out_e = out + ulong(sel_idx) * ulong(row_count) * {n}ul;
        const uint rid = uint(rates[e]);
        switch (rid) {{
            {cases}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_unpack_moe_panel_m{m}_n{n}_pa{int(has_pass_alpha)}_sb{sb_per_tg}",
        input_names=inputs,
        output_names=["out"],
        header=_MOE_UNPACK_HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


def var_moe_unpack_panel_f16(
    arena: mx.array,
    offsets: mx.array,
    rates: mx.array,
    cids: mx.array,
    luts: mx.array,
    row_alpha: mx.array,
    exp_ids: Optional[mx.array],
    m: int,
    n: int,
    row_start: int,
    row_count: int,
    *,
    pass_alpha: Optional[mx.array] = None,
    sb_per_tg: Optional[int] = None,
) -> mx.array:
    """Unpack output-row panel `[row_start : row_start + row_count]` for selected experts `[E_sel, row_count, N]` FP16.

    Each threadgroup stages its 8 KB LUT once and processes `sb_per_tg` consecutive superblocks
    (default 16 via `COASTLINE_INKLING_UNPACK_SB`, cutting logical LUT staging by 75%) while
    preserving exact `half(float(lut[idx]) * alpha)` arithmetic.
    """
    m_i = int(m)
    n_i = int(n)
    r0 = int(row_start)
    rc = int(row_count)
    if m_i <= 0 or (m_i % 16) != 0:
        raise ValueError(f"var_moe_unpack_panel_f16 requires positive m divisible by 16, got {m}")
    if n_i <= 0 or (n_i % 16) != 0:
        raise ValueError(f"var_moe_unpack_panel_f16 requires positive n divisible by 16, got {n}")
    kt = n_i // 16
    if (kt % 16) != 0 and (kt % 8) != 0:
        raise ValueError(f"var_moe_unpack_panel_f16 requires n/16 divisible by 8 or 16, got n={n}")
    if r0 < 0 or rc <= 0 or (r0 % 16) != 0 or (rc % 16) != 0 or (r0 + rc) > m_i:
        raise ValueError(
            f"var_moe_unpack_panel_f16 requires 16-aligned row_start={r0}, row_count={rc} within m={m_i}"
        )
    exp_u32 = mx.arange(int(rates.shape[0]), dtype=mx.uint32) if exp_ids is None else exp_ids.astype(mx.uint32)
    e_sel = int(exp_u32.shape[0])
    if e_sel == 0:
        return mx.zeros((0, rc, n_i), dtype=mx.float16)

    sb = resolve_inkling_unpack_sb() if sb_per_tg is None else int(sb_per_tg)
    if sb < 4 or sb > 128 or (sb % 4) != 0:
        raise ValueError(f"sb_per_tg must be a multiple of 4 in 4..128, got {sb}")

    mt_start = r0 // 16
    mt_panel = rc // 16
    n_sb = kt // (16 if (kt % 16 == 0) else 8)
    total_sb = mt_panel * n_sb
    n_tg_x = (total_sb + sb - 1) // sb
    has_pa = pass_alpha is not None
    params = mx.array([mt_start, mt_panel], dtype=mx.uint32)
    inps = [arena, offsets, rates, cids, luts, row_alpha, exp_u32, params]
    if has_pa:
        inps.append(pass_alpha)
    return _get_var_moe_unpack_panel_f16_kernel(m_i, n_i, has_pa, sb)(
        inputs=inps,
        grid=(n_tg_x * 128, e_sel, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(e_sel, rc, n_i)],
        output_dtypes=[mx.float16],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_var_moe_unpack_gate_up_panel_f16_kernel(
    m: int,
    n: int,
    has_g_pa: bool,
    has_u_pa: bool,
    sb_per_tg: int,
):
    kt = n // 16
    is_sb16 = (kt % 16) == 0
    n_sb = kt // (16 if is_sb16 else 8)
    sb_flag = "true" if is_sb16 else "false"
    iters = sb_per_tg // 4
    inputs = [
        "ga", "go", "gr", "gc", "gl", "gal",
        "ua", "uo", "ur", "uc", "ul", "ual",
        "exp_ids", "params",
    ]
    if has_g_pa:
        inputs.append("gpa")
    if has_u_pa:
        inputs.append("upa")

    def _switch_block(pa_bool_str: str) -> str:
        cases = "\n            ".join(
            f"case {rid}u: unpack_aosoa_panel_sbs<{rid}u, {sb_flag}, {pa_bool_str}, {n_sb}u, {iters}u>("
            f"arena_e, row_alpha_e, pass_alpha_e, mt_start, lin_start, total_sb, lane, tg_lut, out_e, {n}ul); break;"
            for rid in range(9)
        )
        return f"switch (rid) {{\n            {cases}\n        }}"

    if has_g_pa and has_u_pa:
        pa_setup = f"const device half* pass_alpha_e = (is_up ? upa : gpa) + ulong(e) * {m}ul;"
        dispatch_code = _switch_block("true")
    elif (not has_g_pa) and (not has_u_pa):
        pa_setup = "const device half* pass_alpha_e = row_alpha_e;"
        dispatch_code = _switch_block("false")
    else:
        g_pa_expr = f"gpa + ulong(e) * {m}ul" if has_g_pa else "row_alpha_e"
        u_pa_expr = f"upa + ulong(e) * {m}ul" if has_u_pa else "row_alpha_e"
        use_pa_expr = "is_up" if has_u_pa else "(!is_up)"
        pa_setup = f"const device half* pass_alpha_e = is_up ? ({u_pa_expr}) : ({g_pa_expr});"
        dispatch_code = f"if ({use_pa_expr}) {{\n            {_switch_block('true')}\n        }} else {{\n            {_switch_block('false')}\n        }}"

    src = f"""
        const uint e_sel = uint(exp_ids_shape[0]);
        const uint y = threadgroup_position_in_grid.y;
        const bool is_up = y >= e_sel;
        const uint sel_idx = is_up ? (y - e_sel) : y;
        const uint e = uint(exp_ids[sel_idx]);
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint mt_start = params[0];
        const uint mt_panel = params[1];
        const uint total_sb = mt_panel * {n_sb}u;
        const uint lin_start = (threadgroup_position_in_grid.x * 4u + sg) * {iters}u;
        if (threadgroup_position_in_grid.x * {sb_per_tg}u >= total_sb) return;

        const device uchar* pa = is_up ? ua : ga;
        const device uint* po = is_up ? uo : go;
        const device uchar* pr = is_up ? ur : gr;
        const device uchar* pc = is_up ? uc : gc;
        const device half* pl = is_up ? ul : gl;
        const device half* pal = is_up ? ual : gal;

        threadgroup half tg_lut[4096];
        const device uint4* s4 = reinterpret_cast<const device uint4*>(pl + ulong(pc[e]) * 4096ul);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += 128u) d4[i] = s4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lin_start >= total_sb) return;
        const device uchar* arena_e = pa + ulong(po[e]);
        const device half* row_alpha_e = pal + ulong(e) * {m}ul;
        {pa_setup}
        const uint row_count = mt_panel * 16u;
        device half* out_e = out + (ulong(sel_idx) * ulong(2u * row_count) + (is_up ? ulong(row_count) : 0ul)) * {n}ul;
        const uint rid = uint(pr[e]);
        {dispatch_code}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_unpack_moe_gu_panel_m{m}_n{n}_gp{int(has_g_pa)}_up{int(has_u_pa)}_sb{sb_per_tg}",
        input_names=inputs,
        output_names=["out"],
        header=_MOE_UNPACK_HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


def var_moe_unpack_gate_up_panel_f16(
    ga: mx.array, go: mx.array, gr: mx.array, gc: mx.array, gl: mx.array, gal: mx.array,
    ua: mx.array, uo: mx.array, ur: mx.array, uc: mx.array, ul: mx.array, ual: mx.array,
    exp_ids: Optional[mx.array],
    m: int,
    n: int,
    row_start: int,
    row_count: int,
    *,
    g_pa: Optional[mx.array] = None,
    u_pa: Optional[mx.array] = None,
    sb_per_tg: Optional[int] = None,
) -> mx.array:
    """Unpack combined Gate+Up output-row panel into ONE `[E_sel, 2 * row_count, N]` FP16 tensor.

    Rows `[0 : row_count]` hold Gate rows `[row_start : row_start + row_count]` and
    rows `[row_count : 2 * row_count]` hold Up rows `[row_start : row_start + row_count]`,
    enabling a single `mx.gather_mm` across both projections with zero concatenation copy.
    """
    m_i = int(m)
    n_i = int(n)
    r0 = int(row_start)
    rc = int(row_count)
    if m_i <= 0 or (m_i % 16) != 0:
        raise ValueError(f"var_moe_unpack_gate_up_panel_f16 requires positive m divisible by 16, got {m}")
    if n_i <= 0 or (n_i % 16) != 0:
        raise ValueError(f"var_moe_unpack_gate_up_panel_f16 requires positive n divisible by 16, got {n}")
    kt = n_i // 16
    if (kt % 16) != 0 and (kt % 8) != 0:
        raise ValueError(f"var_moe_unpack_gate_up_panel_f16 requires n/16 divisible by 8 or 16, got n={n}")
    if r0 < 0 or rc <= 0 or (r0 % 16) != 0 or (rc % 16) != 0 or (r0 + rc) > m_i:
        raise ValueError(
            f"var_moe_unpack_gate_up_panel_f16 requires 16-aligned row_start={r0}, row_count={rc} within m={m_i}"
        )
    exp_u32 = mx.arange(int(gr.shape[0]), dtype=mx.uint32) if exp_ids is None else exp_ids.astype(mx.uint32)
    e_sel = int(exp_u32.shape[0])
    if e_sel == 0:
        return mx.zeros((0, 2 * rc, n_i), dtype=mx.float16)

    sb = resolve_inkling_unpack_sb() if sb_per_tg is None else int(sb_per_tg)
    if sb < 4 or sb > 128 or (sb % 4) != 0:
        raise ValueError(f"sb_per_tg must be a multiple of 4 in 4..128, got {sb}")

    mt_start = r0 // 16
    mt_panel = rc // 16
    n_sb = kt // (16 if (kt % 16 == 0) else 8)
    total_sb = mt_panel * n_sb
    n_tg_x = (total_sb + sb - 1) // sb
    has_g_pa = g_pa is not None
    has_u_pa = u_pa is not None
    params = mx.array([mt_start, mt_panel], dtype=mx.uint32)
    inps = [
        ga, go, gr, gc, gl, gal,
        ua, uo, ur, uc, ul, ual,
        exp_u32, params,
    ]
    if has_g_pa:
        inps.append(g_pa)
    if has_u_pa:
        inps.append(u_pa)
    return _get_var_moe_unpack_gate_up_panel_f16_kernel(m_i, n_i, has_g_pa, has_u_pa, sb)(
        inputs=inps,
        grid=(n_tg_x * 128, 2 * e_sel, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(e_sel, 2 * rc, n_i)],
        output_dtypes=[mx.float16],
    )[0]


def aosoa_unpack_moe_selected(
    arena: mx.array,
    offsets: mx.array,
    rates: mx.array,
    cids: mx.array,
    luts: mx.array,
    row_alpha: mx.array,
    exp_ids: mx.array,
    m: int,
    n: int,
    *,
    pass_alpha: Optional[mx.array] = None,
    sb_per_tg: Optional[int] = None,
) -> mx.array:
    """Unpack selected experts `[len(exp_ids), M, N]` FP16 directly from AoSoA-32 arena."""
    return var_moe_unpack_panel_f16(
        arena,
        offsets,
        rates,
        cids,
        luts,
        row_alpha,
        exp_ids,
        m,
        n,
        0,
        m,
        pass_alpha=pass_alpha,
        sb_per_tg=sb_per_tg,
    )


# ---------------------------------------------------------------------------
# 5. Fused Direct AoSoA-32 `simdgroup_half8x8` MoE Prefill Kernels (`T > 7`)
#    (Zero FP16 DRAM weight unpack, zero 169 MB transient buffers!)
# ---------------------------------------------------------------------------

_MOE_PREFILL_SGMM_HEADER = "#include <metal_simdgroup_matrix>\n" + _MOE_AOSOA_HEADER + r"""
template <uint RATE_ID, uint NB4>
static inline void sb16_prefill_sgmm(
    const device uint* sb_base, uint n_sb, uint lane, uint local_r, uint local_c0,
    const threadgroup half* lp, const device half* x_tok, const threadgroup uint* tg_tok, uint n_tok,
    threadgroup half* my_w, threadgroup half* tg_x, uint tid, uint nt,
    thread simdgroup_matrix<float, 8, 8>* acc0, thread simdgroup_matrix<float, 8, 8>* acc1)
{
    constexpr uint BL = AosoaRate<RATE_ID>::BL;
    constexpr uint MASK = AosoaRate<RATE_ID>::MASK;
    constexpr uint TILE_T = NB4 * 8u;
    const ushort prev1 = ushort((lane + 31u) & 31u);
    const ushort prev2 = ushort((lane + 30u) & 31u);
    const device uint* wp = sb_base + lane;
    for (uint sb = 0u; sb < n_sb; ++sb) {
        uint rem = 0u, nbits = 0u;
        for (uint t = 0u; t < 16u; ++t) {
            uint k_off = sb * 256u + t * 16u;
            for (uint i = tid; i < TILE_T * 2u; i += nt) {
                uint tr = i >> 1;
                uint tc = (i & 1u) << 3;
                threadgroup half4* d = reinterpret_cast<threadgroup half4*>(tg_x + tr * 16u + tc);
                if (tr < n_tok) {
                    const device half4* s = reinterpret_cast<const device half4*>(
                        x_tok + ulong(tg_tok[tr]) * 2304ul + ulong(k_off + tc)
                    );
                    d[0] = s[0]; d[1] = s[1];
                } else {
                    d[0] = half4(0.0h); d[1] = half4(0.0h);
                }
            }
            uint u = pop_bits32<BL, MASK>(rem, nbits, wp);
            uint idx[8]; decode_idx8<RATE_ID>(u, prev1, prev2, idx);
            threadgroup half* wr = my_w + local_r * 16u + local_c0;
            *reinterpret_cast<threadgroup half4*>(wr)      = half4(lp[idx[0]], lp[idx[1]], lp[idx[2]], lp[idx[3]]);
            *reinterpret_cast<threadgroup half4*>(wr + 4u) = half4(lp[idx[4]], lp[idx[5]], lp[idx[6]], lp[idx[7]]);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<half, 8, 8> w00, w01, w10, w11;
            simdgroup_load(w00, my_w, 16u);
            simdgroup_load(w01, my_w + 8u, 16u);
            simdgroup_load(w10, my_w + 128u, 16u);
            simdgroup_load(w11, my_w + 136u, 16u);
            for (uint b4 = 0u; b4 < NB4; ++b4) {
                if (b4 * 8u >= n_tok) break;
                simdgroup_matrix<half, 8, 8> xm0, xm1;
                simdgroup_load(xm0, tg_x + b4 * 128u, 16u, ulong2(0, 0), true);
                simdgroup_load(xm1, tg_x + b4 * 128u + 8u, 16u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0[b4], w00, xm0, acc0[b4]);
                simdgroup_multiply_accumulate(acc0[b4], w01, xm1, acc0[b4]);
                simdgroup_multiply_accumulate(acc1[b4], w10, xm0, acc1[b4]);
                simdgroup_multiply_accumulate(acc1[b4], w11, xm1, acc1[b4]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <uint RATE_ID, uint NB4>
static inline void sb8_prefill_sgmm(
    const device ushort* sb_base, uint n_sb, uint lane, uint local_r, uint local_c0,
    const threadgroup half* lp, const device half* x_exp, uint n_tok,
    threadgroup half* my_w, threadgroup half* tg_x, uint tid, uint nt,
    thread simdgroup_matrix<float, 8, 8>* acc0, thread simdgroup_matrix<float, 8, 8>* acc1)
{
    constexpr uint BL = AosoaRate<RATE_ID>::BL;
    constexpr uint MASK = AosoaRate<RATE_ID>::MASK;
    constexpr uint TILE_T = NB4 * 8u;
    const ushort prev1 = ushort((lane + 31u) & 31u);
    const ushort prev2 = ushort((lane + 30u) & 31u);
    const device ushort* wp = sb_base + lane;
    for (uint sb = 0u; sb < n_sb; ++sb) {
        uint rem = 0u, nbits = 0u;
        for (uint t = 0u; t < 8u; ++t) {
            uint k_off = sb * 128u + t * 16u;
            for (uint i = tid; i < TILE_T * 2u; i += nt) {
                uint tr = i >> 1;
                uint tc = (i & 1u) << 3;
                threadgroup half4* d = reinterpret_cast<threadgroup half4*>(tg_x + tr * 16u + tc);
                if (tr < n_tok) {
                    const device half4* s = reinterpret_cast<const device half4*>(
                        x_exp + ulong(tr) * 1152ul + ulong(k_off + tc)
                    );
                    d[0] = s[0]; d[1] = s[1];
                } else {
                    d[0] = half4(0.0h); d[1] = half4(0.0h);
                }
            }
            uint u = pop_bits16<BL, MASK>(rem, nbits, wp);
            uint idx[8]; decode_idx8<RATE_ID>(u, prev1, prev2, idx);
            threadgroup half* wr = my_w + local_r * 16u + local_c0;
            *reinterpret_cast<threadgroup half4*>(wr)      = half4(lp[idx[0]], lp[idx[1]], lp[idx[2]], lp[idx[3]]);
            *reinterpret_cast<threadgroup half4*>(wr + 4u) = half4(lp[idx[4]], lp[idx[5]], lp[idx[6]], lp[idx[7]]);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<half, 8, 8> w00, w01, w10, w11;
            simdgroup_load(w00, my_w, 16u);
            simdgroup_load(w01, my_w + 8u, 16u);
            simdgroup_load(w10, my_w + 128u, 16u);
            simdgroup_load(w11, my_w + 136u, 16u);
            for (uint b4 = 0u; b4 < NB4; ++b4) {
                if (b4 * 8u >= n_tok) break;
                simdgroup_matrix<half, 8, 8> xm0, xm1;
                simdgroup_load(xm0, tg_x + b4 * 128u, 16u, ulong2(0, 0), true);
                simdgroup_load(xm1, tg_x + b4 * 128u + 8u, 16u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0[b4], w00, xm0, acc0[b4]);
                simdgroup_multiply_accumulate(acc0[b4], w01, xm1, acc0[b4]);
                simdgroup_multiply_accumulate(acc1[b4], w10, xm0, acc1[b4]);
                simdgroup_multiply_accumulate(acc1[b4], w11, xm1, acc1[b4]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
"""


@functools.lru_cache(maxsize=None)
def _get_aosoa_moe_gu_prefill_sgmm_kernel(has_pass_alpha: bool, nb4: int = 4, num_sg: int = 4):
    nt = num_sg * 32
    tile_t = nb4 * 8
    inputs = [
        "x", "ga", "go", "gr", "gc", "gl", "gal",
        "ua", "uo", "ur", "uc", "ul", "ual",
        "exp_ids", "exp_offs", "sorted_tok",
    ]
    if has_pass_alpha:
        inputs.extend(["gpa", "upa"])
        pa_sel = "const device half* ppa = is_up ? upa : gpa;"
        pa_mul = " * float(ppa[ulong(e) * 1152ul + ulong(m_tile * 16u + lane)])"
    else:
        pa_sel = ""
        pa_mul = ""
    cases = "\n            ".join(
        f"case {r}u: sb16_prefill_sgmm<{r}u, {nb4}u>(sb, 9u, lane, local_r, local_c0, tg_lut, x, tg_tok, n_tok, my_w, tg_x, tid, {nt}u, acc0, acc1); break;"
        for r in range(9)
    )
    src = f"""
        const uint n_u = uint(exp_ids_shape[0]);
        const uint y = threadgroup_position_in_grid.y;
        const bool is_up = y >= n_u;
        const uint sel_idx = is_up ? (y - n_u) : y;
        const uint tb = threadgroup_position_in_grid.z;
        const uint r0 = exp_offs[sel_idx];
        const uint r1 = exp_offs[sel_idx + 1u];
        const uint t_start = r0 + tb * {tile_t}u;
        if (t_start >= r1) return;
        const uint n_tok = min({tile_t}u, r1 - t_start);
        const uint e = uint(exp_ids[sel_idx]);

        const device uchar* pa = is_up ? ua : ga; const device uint* po = is_up ? uo : go;
        const device uchar* pr = is_up ? ur : gr; const device uchar* pc = is_up ? uc : gc;
        const device half* pl = is_up ? ul : gl;  const device half* pal = is_up ? ual : gal;
        {pa_sel}
        device float* pout = is_up ? u_out : g_out;

        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        threadgroup half tg_lut[4096];
        threadgroup half tg_x[{tile_t} * 16];
        threadgroup half tg_w[{num_sg} * 256];
        threadgroup uint tg_tok[{tile_t}];

        const device uint4* s4 = reinterpret_cast<const device uint4*>(pl + ulong(pc[e]) * 4096ul);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += {nt}u) d4[i] = s4[i];
        if (tid < n_tok) tg_tok[tid] = sorted_tok[t_start + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        const uint rid = uint(pr[e]);
        const uint q = AOSOA_Q[rid];
        const device uint* sb = reinterpret_cast<const device uint*>(pa + ulong(po[e])) + ulong(m_tile) * 9ul * ulong(q) * 32ul;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        threadgroup half* my_w = tg_w + sg * 256u;

        simdgroup_matrix<float, 8, 8> acc0[{nb4}], acc1[{nb4}];
        for (uint b4 = 0u; b4 < {nb4}u; ++b4) {{
            acc0[b4] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc1[b4] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }}
        switch (rid) {{
            {cases}
        }}

        threadgroup float* mo = reinterpret_cast<threadgroup float*>(my_w);
        float alpha = (lane < 16u) ? (float(pal[ulong(e) * 1152ul + ulong(m_tile * 16u + lane)]){pa_mul}) : 0.0f;
        for (uint b4 = 0u; b4 < {nb4}u; ++b4) {{
            if (b4 * 8u >= n_tok) break;
            simdgroup_store(acc0[b4], mo, 8u);
            simdgroup_store(acc1[b4], mo + 64u, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint n_sub = min(8u, n_tok - b4 * 8u);
            if (lane < 16u) {{
                uint row = m_tile * 16u + lane;
                for (uint j = 0u; j < n_sub; ++j) {{
                    pout[ulong(t_start + b4 * 8u + j) * 1152ul + ulong(row)] = mo[lane * 8u + j] * alpha;
                }}
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_moe_gu_prefill_sgmm_pa{int(has_pass_alpha)}_nb{nb4}_sg{num_sg}",
        input_names=inputs,
        output_names=["g_out", "u_out"],
        header=_MOE_PREFILL_SGMM_HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


def aosoa_moe_gate_up_prefill_sgmm(
    x_h: mx.array,
    ga: mx.array, go: mx.array, gr: mx.array, gc: mx.array, gl: mx.array, gal: mx.array,
    ua: mx.array, uo: mx.array, ur: mx.array, uc: mx.array, ul: mx.array, ual: mx.array,
    exp_ids: mx.array, exp_offs: mx.array, sorted_tok: mx.array,
    max_tok_per_exp: int,
    *,
    g_pa: Optional[mx.array] = None,
    u_pa: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """Fused direct AoSoA-32 `simdgroup_half8x8` MoE gate+up prefill (0 FP16 DRAM unpack!)."""
    has_pa = (g_pa is not None) and (u_pa is not None)
    nb4 = 2 if max_tok_per_exp <= 16 else 4
    tile_t = nb4 * 8
    num_sg = 4
    nt = num_sg * 32
    n_tg_x = 72 // num_sg
    n_u = int(exp_ids.shape[0])
    n_routes = int(sorted_tok.shape[0])
    max_tb = max(1, (int(max_tok_per_exp) + tile_t - 1) // tile_t)
    inps = [
        x_h, ga, go, gr, gc, gl, gal, ua, uo, ur, uc, ul, ual,
        exp_ids.astype(mx.uint32), exp_offs.astype(mx.uint32), sorted_tok.astype(mx.uint32),
    ]
    if has_pa:
        inps.extend([g_pa, u_pa])
    k = _get_aosoa_moe_gu_prefill_sgmm_kernel(has_pa, nb4, num_sg)
    g_s, u_s = k(
        inputs=inps,
        grid=(n_tg_x * nt, 2 * n_u, max_tb),
        threadgroup=(nt, 1, 1),
        output_shapes=[(n_routes, 1152), (n_routes, 1152)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return g_s, u_s


@functools.lru_cache(maxsize=None)
def _get_aosoa_moe_down_prefill_sgmm_kernel(has_pass_alpha: bool, nb4: int = 4, num_sg: int = 4):
    nt = num_sg * 32
    tile_t = nb4 * 8
    inputs = ["x", "da", "doff", "dr", "dc", "dl", "dal", "exp_ids", "exp_offs", "sorted_rt"]
    if has_pass_alpha:
        inputs.append("dpa")
        pa_mul = " * float(dpa[ulong(e) * 2304ul + ulong(m_tile * 16u + lane)])"
    else:
        pa_mul = ""
    cases = "\n            ".join(
        f"case {r}u: sb8_prefill_sgmm<{r}u, {nb4}u>(sb, 9u, lane, local_r, local_c0, tg_lut, x_exp, n_tok, my_w, tg_x, tid, {nt}u, acc0, acc1); break;"
        for r in range(9)
    )
    src = f"""
        const uint sel_idx = threadgroup_position_in_grid.y;
        const uint tb = threadgroup_position_in_grid.z;
        const uint r0 = exp_offs[sel_idx];
        const uint r1 = exp_offs[sel_idx + 1u];
        const uint t_start = r0 + tb * {tile_t}u;
        if (t_start >= r1) return;
        const uint n_tok = min({tile_t}u, r1 - t_start);
        const uint e = uint(exp_ids[sel_idx]);

        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        threadgroup half tg_lut[4096];
        threadgroup half tg_x[{tile_t} * 16];
        threadgroup half tg_w[{num_sg} * 256];
        threadgroup uint tg_rt[{tile_t}];

        const device uint4* s4 = reinterpret_cast<const device uint4*>(dl + ulong(dc[e]) * 4096ul);
        threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(tg_lut);
        for (uint i = tid; i < 512u; i += {nt}u) d4[i] = s4[i];
        if (tid < n_tok) tg_rt[tid] = sorted_rt[t_start + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m_tile = threadgroup_position_in_grid.x * {num_sg}u + sg;
        const uint rid = uint(dr[e]);
        const uint q = AOSOA_Q[rid];
        const device ushort* sb = reinterpret_cast<const device ushort*>(da + ulong(doff[e])) + ulong(m_tile) * 9ul * ulong(q) * 32ul;
        const uint local_r = lane >> 1;
        const uint local_c0 = (lane & 1u) << 3;
        threadgroup half* my_w = tg_w + sg * 256u;
        const device half* x_exp = x + ulong(t_start) * 1152ul;

        simdgroup_matrix<float, 8, 8> acc0[{nb4}], acc1[{nb4}];
        for (uint b4 = 0u; b4 < {nb4}u; ++b4) {{
            acc0[b4] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc1[b4] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }}
        switch (rid) {{
            {cases}
        }}

        threadgroup float* mo = reinterpret_cast<threadgroup float*>(my_w);
        float alpha = (lane < 16u) ? (float(dal[ulong(e) * 2304ul + ulong(m_tile * 16u + lane)]){pa_mul}) : 0.0f;
        for (uint b4 = 0u; b4 < {nb4}u; ++b4) {{
            if (b4 * 8u >= n_tok) break;
            simdgroup_store(acc0[b4], mo, 8u);
            simdgroup_store(acc1[b4], mo + 64u, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint n_sub = min(8u, n_tok - b4 * 8u);
            if (lane < 16u) {{
                uint row = m_tile * 16u + lane;
                for (uint j = 0u; j < n_sub; ++j) {{
                    out[ulong(tg_rt[b4 * 8u + j]) * 2304ul + ulong(row)] = mo[lane * 8u + j] * alpha;
                }}
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_aosoa_moe_dn_prefill_sgmm_pa{int(has_pass_alpha)}_nb{nb4}_sg{num_sg}",
        input_names=inputs,
        output_names=["out"],
        header=_MOE_PREFILL_SGMM_HEADER,
        source=src,
        ensure_row_contiguous=True,
    )


def aosoa_moe_down_prefill_sgmm(
    mid_sorted_h: mx.array,
    da: mx.array, doff: mx.array, dr: mx.array, dc: mx.array, dl: mx.array, dal: mx.array,
    exp_ids: mx.array, exp_offs: mx.array, sorted_rt: mx.array,
    t_tokens: int,
    max_tok_per_exp: int,
    *,
    pass_alpha: Optional[mx.array] = None,
    top_k: int = 8,
) -> mx.array:
    """Fused direct AoSoA-32 `simdgroup_half8x8` MoE down prefill + scatter to `[T, top_k, 2304]`."""
    has_pa = pass_alpha is not None
    nb4 = 2 if max_tok_per_exp <= 16 else 4
    tile_t = nb4 * 8
    num_sg = 4
    nt = num_sg * 32
    n_tg_x = 144 // num_sg
    n_u = int(exp_ids.shape[0])
    max_tb = max(1, (int(max_tok_per_exp) + tile_t - 1) // tile_t)
    inps = [
        mid_sorted_h, da, doff, dr, dc, dl, dal,
        exp_ids.astype(mx.uint32), exp_offs.astype(mx.uint32), sorted_rt.astype(mx.uint32),
    ]
    if has_pa:
        inps.append(pass_alpha)
    k = _get_aosoa_moe_down_prefill_sgmm_kernel(has_pa, nb4, num_sg)
    return k(
        inputs=inps,
        grid=(n_tg_x * nt, n_u, max_tb),
        threadgroup=(nt, 1, 1),
        output_shapes=[(t_tokens, int(top_k), 2304)],
        output_dtypes=[mx.float32],
    )[0]


__all__ = [
    "aosoa_moe_down_b1",
    "aosoa_moe_down_dedup_smallb",
    "aosoa_moe_down_prefill_sgmm",
    "aosoa_moe_gate_up_b1",
    "aosoa_moe_gate_up_dedup_smallb",
    "aosoa_moe_gate_up_prefill_sgmm",
    "aosoa_u4_dense_gemv",
    "aosoa_u4_dense_qkvg",
    "aosoa_u4_dense_qkvg_rel_sink",
    "aosoa_u4_lm_head_argmax",
    "aosoa_u4_unpack_dense_f16",
    "aosoa_unpack_moe_selected",
    "repack_dense_300_u4",
    "repack_moe_arena_aosoa32",
    "resolve_inkling_opt_flag",
    "resolve_inkling_unpack_sb",
    "var_moe_unpack_gate_up_panel_f16",
    "var_moe_unpack_panel_f16",
]
