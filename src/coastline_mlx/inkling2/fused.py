"""Fused Apple Silicon Metal architectural kernels for Coastline Inkling-2-Mini.

Exact mathematical parity with the 48-visit looped Inkling-2-Mini specification:
  - Block Attention Residual: RMS-normalized K and V, `1 / sqrt(2304)` scaling, FP32 softmax
  - Rank-64 MessageGate: `(1 - tanh(F z)) * h + tanh(G z) * m`, `z = D [rms(h), rms(m)]`
  - Exact Softcapped SwiGLU: `(4 * tanh(g / 4)) * sigmoid(g) * (25 * tanh(u / 25))` (uncapped g in sigmoid!)
  - Static 4-tap short-conv: `(conv + x) / sqrt(5)`
  - Dynamic 4-tap short-conv (full layers L5, L11, L17, L23): `(sum_lag (static[lag] + dyn[lag]) * x[t-lag] + x) / 3.0`
  - Online-softmax GQA over 40 ring buffers `[1024, 8, 128]` FP16 and 8 dynamic global KV caches,
    with 1,024-band `rel_proj` bias, per-query zero-value `sink`, and sigmoid output gate
  - Exact FP32 Sigmoid Top-8 Router (`route_scale = 8.0`)
"""

from __future__ import annotations

import functools
import math
import os
from typing import Optional, Tuple

import mlx.core as mx

from coastline_mlx.inkling2.aosoa import resolve_inkling_opt_flag
from coastline_mlx.inkling2.basis import BASIS_METAL_HEADER, unitary_small_mx

_INV_SQRT_2304 = 1.0 / 48.0
_INV_SQRT_5 = 1.0 / math.sqrt(5.0)


# ---------------------------------------------------------------------------
# 1. Fused Block AttnRes + optional MessageGate + RMSNorm + Mix2304
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_fused_attnres_msggate_norm_mix2304_kernel(
    skip_attnres: bool,
    with_msg_gate: bool,
    with_mix: bool,
):
    """1-TG (288 threads = 9 SGs, 8 floats/lane = 256 elems/SG) fused sublayer input kernel.

    Outputs:
      out_raw: [B, 2304] bfloat16 (post-RMSNorm, for router / rel_proj / sink / dynamic conv)
      out_mix: [B, 2304] float32  (post-perm + signs + 9xB_256, when with_mix=True)
    """
    inputs = ["states"]
    if not skip_attnres:
        inputs.append("query")
    if with_msg_gate:
        inputs.extend(["msg", "mg_down", "mg_forget", "mg_gain"])
    inputs.append("norm_w")
    if with_mix:
        inputs.extend(["perm", "signs"])

    outputs = ["out_raw", "out_mix"] if with_mix else ["out_raw"]

    if skip_attnres:
        attnres_code = r"""
            float v[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint pos = blk_off + i * 32u + lane;
                v[i] = float(states[b_off + ulong(pos)]);
            }
        """
    else:
        attnres_code = f"""
            float q[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint pos = blk_off + i * 32u + lane;
                q[i] = query[pos];
            }}
            const uint n_blk = uint(states_shape[0]);
            const uint b_tot = uint(states_shape[1]);
            float logits[8];
            float inv_rms_k[8];
            float max_l = -1e30f;
            for (uint k = 0u; k < n_blk; ++k) {{
                ulong soff = (ulong(k) * ulong(b_tot) + ulong(b_idx)) * 2304ul;
                float sq = 0.0f;
                float dt = 0.0f;
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {{
                    uint pos = blk_off + i * 32u + lane;
                    float sv = float(states[soff + ulong(pos)]);
                    sq = metal::fma(sv, sv, sq);
                    dt = metal::fma(sv, q[i], dt);
                }}
                sq = metal::simd_sum(sq);
                dt = metal::simd_sum(dt);
                if (lane == 0u) {{ smem[sg] = sq; smem[9u + sg] = dt; }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot_sq = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7] + smem[8];
                float tot_dt = smem[9] + smem[10] + smem[11] + smem[12] + smem[13] + smem[14] + smem[15] + smem[16] + smem[17];
                float inv_r = metal::rsqrt(tot_sq / 2304.0f + 1e-6f);
                inv_rms_k[k] = inv_r;
                float lg = (tot_dt * inv_r) * {_INV_SQRT_2304:.9g}f;
                logits[k] = lg;
                max_l = max(max_l, lg);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            float sum_e = 0.0f;
            for (uint k = 0u; k < n_blk; ++k) {{
                logits[k] = metal::exp(logits[k] - max_l);
                sum_e += logits[k];
            }}
            float inv_e = 1.0f / sum_e;
            float v[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
            for (uint k = 0u; k < n_blk; ++k) {{
                float w = (logits[k] * inv_e) * inv_rms_k[k];
                ulong soff = (ulong(k) * ulong(b_tot) + ulong(b_idx)) * 2304ul;
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {{
                    uint pos = blk_off + i * 32u + lane;
                    v[i] = metal::fma(w, float(states[soff + ulong(pos)]), v[i]);
                }}
            }}
        """

    if with_msg_gate:
        extra_tg = "threadgroup float tg_msg[2304]; threadgroup float z_rank[64];"
        msg_code = r"""
            float m[8];
            float h_sq = 0.0f, m_sq = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint pos = blk_off + i * 32u + lane;
                float mv = float(msg[b_off + ulong(pos)]);
                m[i] = mv;
                h_sq = metal::fma(v[i], v[i], h_sq);
                m_sq = metal::fma(mv, mv, m_sq);
            }
            h_sq = metal::simd_sum(h_sq);
            m_sq = metal::simd_sum(m_sq);
            if (lane == 0u) { smem[sg] = h_sq; smem[9u + sg] = m_sq; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_h = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7] + smem[8];
            float tot_m = smem[9] + smem[10] + smem[11] + smem[12] + smem[13] + smem[14] + smem[15] + smem[16] + smem[17];
            float inv_h = metal::rsqrt(tot_h / 2304.0f + 1e-6f);
            float inv_m = metal::rsqrt(tot_m / 2304.0f + 1e-6f);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint pos = blk_off + i * 32u + lane;
                tg_buf[pos] = float(bfloat16_t(v[i] * inv_h));
                tg_msg[pos] = float(bfloat16_t(m[i] * inv_m));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u) {
                float acc = 0.0f;
                const device bfloat16_t* row_h = mg_down + ulong(tid) * 4608ul;
                const device bfloat16_t* row_m = row_h + 2304ul;
                for (uint c = 0u; c < 2304u; c += 4u) {
                    acc = metal::fma(float(row_h[c]),      tg_buf[c],      acc);
                    acc = metal::fma(float(row_h[c + 1u]), tg_buf[c + 1u], acc);
                    acc = metal::fma(float(row_h[c + 2u]), tg_buf[c + 2u], acc);
                    acc = metal::fma(float(row_h[c + 3u]), tg_buf[c + 3u], acc);
                    acc = metal::fma(float(row_m[c]),      tg_msg[c],      acc);
                    acc = metal::fma(float(row_m[c + 1u]), tg_msg[c + 1u], acc);
                    acc = metal::fma(float(row_m[c + 2u]), tg_msg[c + 2u], acc);
                    acc = metal::fma(float(row_m[c + 3u]), tg_msg[c + 3u], acc);
                }
                z_rank[tid] = float(bfloat16_t(acc));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint ch = blk_off + i * 32u + lane;
                const device bfloat16_t* rf = mg_forget + ulong(ch) * 64ul;
                const device bfloat16_t* rg = mg_gain   + ulong(ch) * 64ul;
                float fa = 0.0f, ga = 0.0f;
                for (uint r = 0u; r < 64u; r += 4u) {
                    fa = metal::fma(float(rf[r]),      z_rank[r],      fa);
                    fa = metal::fma(float(rf[r + 1u]), z_rank[r + 1u], fa);
                    fa = metal::fma(float(rf[r + 2u]), z_rank[r + 2u], fa);
                    fa = metal::fma(float(rf[r + 3u]), z_rank[r + 3u], fa);
                    ga = metal::fma(float(rg[r]),      z_rank[r],      ga);
                    ga = metal::fma(float(rg[r + 1u]), z_rank[r + 1u], ga);
                    ga = metal::fma(float(rg[r + 2u]), z_rank[r + 2u], ga);
                    ga = metal::fma(float(rg[r + 3u]), z_rank[r + 3u], ga);
                }
                v[i] = (1.0f - metal::tanh(fa)) * v[i] + metal::tanh(ga) * m[i];
            }
        """
    else:
        extra_tg = ""
        msg_code = ""

    if with_mix:
        mix_code = r"""
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float mv[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint pos = blk_off + i * 32u + lane;
                uint src_idx = uint(perm[pos]);
                mv[i] = tg_buf[src_idx] * signs[pos];
            }
            bfly_256_simd(mv, lane);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {
                uint pos = blk_off + i * 32u + lane;
                out_mix[b_off + ulong(pos)] = mv[i];
            }
        """
    else:
        mix_code = ""

    src = f"""
        threadgroup float smem[18];
        threadgroup float tg_buf[2304];
        {extra_tg}
        const uint tid = thread_position_in_threadgroup.x; // 0..287 (9 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint b_idx = threadgroup_position_in_grid.y;
        const uint blk_off = sg * 256u;
        const ulong b_off = ulong(b_idx) * 2304ul;

        // 1. Block AttnRes (RMS-normalized K & V, 1/sqrt(2304) scale)
        {attnres_code}

        // 2. Optional rank-64 MessageGate
        {msg_code}

        // 3. RMSNorm + BF16 snap (matches Inkling2RMSNorm -> .to(bf16))
        float nsq = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) nsq = metal::fma(v[i], v[i], nsq);
        nsq = metal::simd_sum(nsq);
        if (lane == 0u) smem[sg] = nsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_n = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7] + smem[8];
        float inv_n = metal::rsqrt(tot_n / 2304.0f + 1e-6f);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            bfloat16_t bv = bfloat16_t(v[i] * inv_n * float(norm_w[pos]));
            out_raw[b_off + ulong(pos)] = bv;
            tg_buf[pos] = float(bv);
        }}

        // 4. Optional stratified perm + signs + 9xB_256
        {mix_code}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_ar_sk{int(skip_attnres)}_mg{int(with_msg_gate)}_mx{int(with_mix)}",
        input_names=inputs,
        output_names=outputs,
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_attnres_msggate_norm_mix2304(
    states: mx.array,
    query: Optional[mx.array],
    norm_w: mx.array,
    *,
    perm: Optional[mx.array] = None,
    signs: Optional[mx.array] = None,
    msg: Optional[mx.array] = None,
    mg_down: Optional[mx.array] = None,
    mg_forget: Optional[mx.array] = None,
    mg_gain: Optional[mx.array] = None,
) -> Tuple[mx.array, Optional[mx.array]]:
    """Fused Block AttnRes + optional MessageGate + RMSNorm + optional orthogonal_mix_2304.

    - If `query is None`: `states` has shape `(B, 2304)` (skips AttnRes, e.g. Layer 0).
    - Otherwise: `states` has shape `(n_blk, B, 2304)`.
    Returns `(out_raw [B, 2304] bf16, out_mix [B, 2304] fp32 or None)`.
    """
    skip_ar = query is None
    with_mg = msg is not None
    with_mix = (perm is not None) and (signs is not None)
    b = int(states.shape[0] if skip_ar else states.shape[1])

    inp = [states.astype(mx.float32)]
    if not skip_ar:
        inp.append(query.astype(mx.float32))
    if with_mg:
        inp.extend([
            msg.astype(mx.float32),
            mg_down.astype(mx.bfloat16),
            mg_forget.astype(mx.bfloat16),
            mg_gain.astype(mx.bfloat16),
        ])
    inp.append(norm_w.astype(mx.bfloat16))
    if with_mix:
        inp.extend([perm.astype(mx.int16), signs.astype(mx.float32)])

    k = _get_fused_attnres_msggate_norm_mix2304_kernel(skip_ar, with_mg, with_mix)
    out_shapes = [(b, 2304), (b, 2304)] if with_mix else [(b, 2304)]
    out_dtypes = [mx.bfloat16, mx.float32] if with_mix else [mx.bfloat16]
    res = k(
        inputs=inp,
        grid=(288, b, 1),
        threadgroup=(288, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    return (res[0], res[1]) if with_mix else (res[0], None)


# ---------------------------------------------------------------------------
# 2. Fused Mid-MoE Kernel: inv(H_36 x H_32) + Exact Softcap SwiGLU + fwd(H_36 x H_32)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_fused_mid_1152_kernel(in_f16: bool = False, out_f16: bool = False):
    """1-TG (192 threads = 6 SGs, 9 KB TG SRAM) per active (b, slot):
    inv_mix1152(g_rot), inv_mix1152(u_rot) -> (4*tanh(g/4))*sigmoid(g)*(25*tanh(u/25)) -> fwd_mix1152.

    Supports FP16 inputs directly (converting to FP32 in-register, zero FP32 DRAM copy) and
    optional direct FP16 output (converting FP32 -> FP16 on store).
    """
    out_expr = "half(acc)" if out_f16 else "acc"
    src = f"""
        const uint b = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup; // 0..5
        const uint lane = thread_index_in_simdgroup;    // 0..31
        const ulong row_base = ulong(b) * 1152ul;

        threadgroup float tg_g[1152];
        threadgroup float tg_u[1152];

        MLX_MTL_PRAGMA_UNROLL
        for (uint r = sg; r < 36u; r += 6u) {{
            uint pos = r * 32u + lane;
            tg_g[pos] = float(g_rot[row_base + ulong(pos)]);
            tg_u[pos] = float(u_rot[row_base + ulong(pos)]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // inv_mix1152 -> exact softcapped SwiGLU (sigmoid on UNCAPPED g!) -> fwd B_32
        float act_bfly[6];
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {{
            uint r = sg + k * 6u;
            const device float* ut_row = U36_T + r * 36u;
            float ag = 0.0f, au = 0.0f;
            for (uint j = 0u; j < 36u; ++j) {{
                float u = ut_row[j];
                uint idx = j * 32u + lane;
                ag = metal::fma(u, tg_g[idx], ag);
                au = metal::fma(u, tg_u[idx], au);
            }}
            uint pos = r * 32u + lane;
            float s = signs[pos];
            float gv = bfly_32_simd(ag, lane) * s;
            float uv = bfly_32_simd(au, lane) * s;
            // EXACT Inkling-2-Mini SwiGLU (v1 Deviation #7): sigmoid takes UNCAPPED gv!
            float act = (4.0f * metal::tanh(gv * 0.25f))
                      * (1.0f / (1.0f + metal::exp(-gv)))
                      * (25.0f * metal::tanh(uv * 0.04f));
            act_bfly[k] = bfly_32_simd(act * s, lane);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {{
            uint r = sg + k * 6u;
            tg_g[r * 32u + lane] = act_bfly[k];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // fwd U_36
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {{
            uint r = sg + k * 6u;
            const device float* u_row = U36 + r * 36u;
            float acc = 0.0f;
            for (uint j = 0u; j < 36u; ++j) {{
                acc = metal::fma(u_row[j], tg_g[j * 32u + lane], acc);
            }}
            out[row_base + ulong(r * 32u + lane)] = {out_expr};
        }}
    """
    kname = (
        "coastline_fused_mid_1152_swiglu"
        if (not in_f16 and not out_f16)
        else f"coastline_fused_mid_1152_swiglu_i{int(in_f16)}_o{int(out_f16)}"
    )
    return mx.fast.metal_kernel(
        name=kname,
        input_names=["g_rot", "u_rot", "signs", "U36_T", "U36"],
        output_names=["out"],
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_inv1152_swiglu_fwd1152(
    g_rot: mx.array,
    u_rot: mx.array,
    signs: mx.array,
    *,
    out_dtype: Optional[mx.Dtype] = None,
) -> mx.array:
    """Fused inv_mix1152 + exact (4*tanh(g/4))*sigmoid(g)*(25*tanh(u/25)) + fwd_mix1152.

    Accepts FP16 inputs directly (zero FP32 intermediate cast) and supports `out_dtype=mx.float16`
    or `mx.float32` (default). All internal transforms & SwiGLU math execute in exact FP32.
    """
    orig = g_rot.shape
    out_dt = mx.float32 if out_dtype is None else out_dtype
    if out_dt not in (mx.float32, mx.float16):
        raise ValueError(f"fused_inv1152_swiglu_fwd1152 supports out_dtype float32 or float16, got {out_dt}")
    n = g_rot.size // 1152
    if n == 0:
        return mx.zeros(orig, dtype=out_dt)
    in_f16 = (g_rot.dtype == mx.float16) and (u_rot.dtype == mx.float16)
    out_f16 = out_dt == mx.float16
    g_in = g_rot.reshape(n, 1152) if in_f16 else g_rot.reshape(n, 1152).astype(mx.float32)
    u_in = u_rot.reshape(n, 1152) if in_f16 else u_rot.reshape(n, 1152).astype(mx.float32)
    k = _get_fused_mid_1152_kernel(in_f16=in_f16, out_f16=out_f16)
    u36 = unitary_small_mx(36, transpose=False)
    u36_t = unitary_small_mx(36, transpose=True)
    y = k(
        inputs=[g_in, u_in, signs, u36_t, u36],
        grid=(192, n, 1),
        threadgroup=(192, 1, 1),
        output_shapes=[(n, 1152)],
        output_dtypes=[out_dt],
    )[0]
    return y.reshape(orig)


# ---------------------------------------------------------------------------
# 3. Fused MoE Top-8 Combine + inv(H_36 x H_64) + 4-Tap ShortConv + Residual
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_fused_topk_inv2304_kernel(top_k: int = 8, in_f16: bool = False, has_inv_order: bool = False):
    """1-TG (192 threads = 6 SGs, 9 KB TG SRAM) per token: top-K weighted sum + inv(H_36 x H_64) -> bf16.

    Supports FP16 `dn_rot` directly (converted to FP32 in-register) and optional indirect
    `inv_order` gather (`dn_rot[inv_order[tok * K + s]]`), eliminating FP32 cast and reorder copies.
    """
    k_val = int(top_k)
    if not (1 <= k_val <= 16):
        raise ValueError(f"fused_topk_inv2304 requires 1 <= top_k <= 16, got {top_k}")
    inputs = ["dn_rot", "weights", "signs", "U36_T"]
    if has_inv_order:
        inputs.append("inv_order")
        ridx_init = f"""
        uint ridx[{k_val}];
        MLX_MTL_PRAGMA_UNROLL
        for (uint s = 0u; s < {k_val}u; ++s) ridx[s] = uint(inv_order[b * {k_val}u + s]);
        """
        off_expr = "ulong(ridx[s]) * 2304ul"
    else:
        ridx_init = ""
        off_expr = f"ulong(b * {k_val}u + s) * 2304ul"
    src = f"""
        const uint b = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup; // 0..5
        const uint lane = thread_index_in_simdgroup;    // 0..31

        float w[{k_val}];
        MLX_MTL_PRAGMA_UNROLL
        for (uint s = 0u; s < {k_val}u; ++s) w[s] = weights[b * {k_val}u + s];
        {ridx_init}

        threadgroup float tg[2304];
        MLX_MTL_PRAGMA_UNROLL
        for (uint r = sg; r < 36u; r += 6u) {{
            uint p0 = r * 64u + lane;
            uint p1 = p0 + 32u;
            float s0 = 0.0f, s1 = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < {k_val}u; ++s) {{
                ulong off = {off_expr};
                s0 = metal::fma(w[s], float(dn_rot[off + ulong(p0)]), s0);
                s1 = metal::fma(w[s], float(dn_rot[off + ulong(p1)]), s1);
            }}
            tg[p0] = s0;
            tg[p1] = s1;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong out_base = ulong(b) * 2304ul;
        MLX_MTL_PRAGMA_UNROLL
        for (uint r = sg; r < 36u; r += 6u) {{
            const device float* ut_row = U36_T + r * 36u;
            float v[2] = {{0.0f, 0.0f}};
            for (uint j = 0u; j < 36u; ++j) {{
                float u = ut_row[j];
                v[0] = metal::fma(u, tg[j * 64u + lane], v[0]);
                v[1] = metal::fma(u, tg[j * 64u + lane + 32u], v[1]);
            }}
            bfly_64_simd(v, lane);
            uint p0 = r * 64u + lane;
            out[out_base + ulong(p0)]       = bfloat16_t(v[0] * signs[p0]);
            out[out_base + ulong(p0 + 32u)] = bfloat16_t(v[1] * signs[p0 + 32u]);
        }}
    """
    base_name = "coastline_fused_top8_inv2304" if k_val == 8 else f"coastline_fused_top{k_val}_inv2304"
    kname = base_name if (not in_f16 and not has_inv_order) else f"{base_name}_f{int(in_f16)}_inv{int(has_inv_order)}"
    return mx.fast.metal_kernel(
        name=kname,
        input_names=inputs,
        output_names=["out"],
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def _get_fused_top8_inv2304_kernel():
    return _get_fused_topk_inv2304_kernel(8)


def fused_top8_inv2304(
    dn_rot: mx.array,
    weights: mx.array,
    signs: mx.array,
    *,
    inv_order: Optional[mx.array] = None,
) -> mx.array:
    """Top-K (default 8) weighted MoE combine + inv(H_36 x H_64) -> `(B, 2304) bfloat16`.

    Accepts FP16 or FP32 `dn_rot` and optional sorted-to-token `inv_order` (`[B * K]` uint32/int32)
    so prefill skips both the FP32 cast and the materialized `dn_rot[inv_order]` gather copy.
    """
    b = int(weights.shape[0])
    top_k = int(weights.shape[-1])
    if b == 0:
        return mx.zeros((0, 2304), dtype=mx.bfloat16)
    in_f16 = dn_rot.dtype == mx.float16
    has_inv = inv_order is not None
    dn_in = dn_rot.reshape(b * top_k, 2304) if in_f16 else dn_rot.reshape(b * top_k, 2304).astype(mx.float32)
    k = _get_fused_topk_inv2304_kernel(top_k, in_f16=in_f16, has_inv_order=has_inv)
    u36_t = unitary_small_mx(36, transpose=True)
    inps = [dn_in, weights.reshape(b, top_k).astype(mx.float32), signs, u36_t]
    if has_inv:
        inv_u32 = inv_order.reshape(b * top_k)
        if inv_u32.dtype != mx.uint32:
            inv_u32 = inv_u32.astype(mx.uint32)
        inps.append(inv_u32)
    return k(
        inputs=inps,
        grid=(192, b, 1),
        threadgroup=(192, 1, 1),
        output_shapes=[(b, 2304)],
        output_dtypes=[mx.bfloat16],
    )[0]


fused_topk_inv2304 = fused_top8_inv2304


# ---------------------------------------------------------------------------
# 4. Exact FP32 Sigmoid Top-8 Router (`route_scale = 8.0`)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_fused_sigmoid_topk8_router_kernel(transposed: bool = False):
    """1-TG (128 threads, 1 thread per expert) exact FP32 router + sigmoid + bias + parallel top-8.

    When `transposed=True`, `gate_w` has shape `[2304, 128]` bf16 so adjacent lanes perform
    coalesced warp reads while preserving the exact serial FMA order `c = 0..2303` per expert.
    Uses a deterministic 4-SG parallel max reduction preserving lowest-index tie breaking.
    """
    if transposed:
        dot_code = r"""
        float acc = 0.0f;
        for (uint c = 0u; c < 2304u; c += 4u) {
            acc = metal::fma(float(gate_w[ulong(c)      * 128ul + ulong(tid)]), tg_x[c],      acc);
            acc = metal::fma(float(gate_w[ulong(c + 1u) * 128ul + ulong(tid)]), tg_x[c + 1u], acc);
            acc = metal::fma(float(gate_w[ulong(c + 2u) * 128ul + ulong(tid)]), tg_x[c + 2u], acc);
            acc = metal::fma(float(gate_w[ulong(c + 3u) * 128ul + ulong(tid)]), tg_x[c + 3u], acc);
        }
        """
    else:
        dot_code = r"""
        const device bfloat16_t* w_row = gate_w + ulong(tid) * 2304ul;
        float acc = 0.0f;
        for (uint c = 0u; c < 2304u; c += 4u) {
            acc = metal::fma(float(w_row[c]),      tg_x[c],      acc);
            acc = metal::fma(float(w_row[c + 1u]), tg_x[c + 1u], acc);
            acc = metal::fma(float(w_row[c + 2u]), tg_x[c + 2u], acc);
            acc = metal::fma(float(w_row[c + 3u]), tg_x[c + 3u], acc);
        }
        """
    src = f"""
        threadgroup float tg_x[2304];
        threadgroup float sg_val[4];
        threadgroup uint sg_idx[4];
        threadgroup uint top_i[8];
        threadgroup float top_w[8];
        const uint tid = thread_position_in_threadgroup.x; // 0..127
        const uint sg = tid >> 5;                          // 0..3
        const uint lane = tid & 31u;                       // 0..31
        const uint b_idx = threadgroup_position_in_grid.y;
        const device bfloat16_t* x_row = x + ulong(b_idx) * 2304ul;
        for (uint c = tid; c < 2304u; c += 128u) {{
            tg_x[c] = float(x_row[c]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {dot_code}
        float s = 1.0f / (1.0f + metal::exp(-acc));
        float my_bi = s + gate_b[tid];

        for (uint k = 0u; k < 8u; ++k) {{
            float bv = my_bi;
            uint bj = tid;
            for (ushort off = 16u; off > 0u; off >>= 1) {{
                float ov = metal::simd_shuffle_xor(bv, off);
                uint oj = metal::simd_shuffle_xor(bj, off);
                if (ov > bv || (ov == bv && oj < bj)) {{
                    bv = ov;
                    bj = oj;
                }}
            }}
            if (lane == 0u) {{
                sg_val[sg] = bv;
                sg_idx[sg] = bj;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gv = sg_val[0];
            uint gj = sg_idx[0];
            for (uint si = 1u; si < 4u; ++si) {{
                float ov = sg_val[si];
                uint oj = sg_idx[si];
                if (ov > gv || (ov == gv && oj < gj)) {{
                    gv = ov;
                    gj = oj;
                }}
            }}
            if (tid == gj) {{
                my_bi = -INFINITY;
                top_i[k] = gj;
                top_w[k] = s;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        if (tid < 8u) {{
            float w_sum = ((((((top_w[0] + top_w[1]) + top_w[2]) + top_w[3])
                            + top_w[4]) + top_w[5]) + top_w[6]) + top_w[7];
            float inv = 8.0f / (w_sum + 1e-20f);
            out_idx[b_idx * 8u + tid] = top_i[tid];
            out_w[b_idx * 8u + tid] = top_w[tid] * inv;
        }}
    """
    kname = "coastline_inkling2_router_fp32_t" if transposed else "coastline_inkling2_router_fp32"
    return mx.fast.metal_kernel(
        name=kname,
        input_names=["x", "gate_w", "gate_b"],
        output_names=["out_idx", "out_w"],
        source=src,
        ensure_row_contiguous=True,
    )


def fused_sigmoid_topk8_router(
    x: mx.array,
    gate_w: mx.array,
    gate_b: mx.array,
    *,
    gate_w_t: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    b = int(x.shape[0])
    if b == 0:
        return mx.zeros((0, 8), dtype=mx.uint32), mx.zeros((0, 8), dtype=mx.float32)
    use_t = gate_w_t is not None
    w_in = gate_w_t if use_t else gate_w
    x_in = x if x.dtype == mx.bfloat16 else x.astype(mx.bfloat16)
    w_bf16 = w_in if w_in.dtype == mx.bfloat16 else w_in.astype(mx.bfloat16)
    b_f32 = gate_b if gate_b.dtype == mx.float32 else gate_b.astype(mx.float32)
    k = _get_fused_sigmoid_topk8_router_kernel(transposed=use_t)
    return k(
        inputs=[x_in, w_bf16, b_f32],
        grid=(128, b, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, 8), (b, 8)],
        output_dtypes=[mx.uint32, mx.float32],
    )


# ---------------------------------------------------------------------------
# 5. Fused 4-Tap Static & Dynamic Short-Convolutions (Exact Causal Decode & Prefill)
# ---------------------------------------------------------------------------

_SCONV_TIME_TILE = 64


@functools.lru_cache(maxsize=None)
def _get_static_sconv_step_kernel(
    with_residual: bool,
    out_bf16: bool,
    in_bf16: bool = False,
    res_bf16: bool = False,
):
    """Exact 2D `(channel, time_tile=64)` parallel 4-tap static short-conv `(conv + x) / sqrt(5)`.

    Each time tile reads its exact 3-row causal halo from `state` (for `t0 < 3`) or `x[t0-3..t0-1]`;
    ONLY the final time tile (`t1 == T`) writes `new_state`. Bit-exact FMA order vs serial scan.
    """
    out_t = "bfloat16_t" if out_bf16 else "float"
    inputs = ["x", "state", "conv_w", "residual"] if with_residual else ["x", "state", "conv_w"]
    res_add = "+ float(residual[ulong(t) * ulong(C) + ulong(c)])" if with_residual else ""
    src = f"""
        const uint c = thread_position_in_grid.x;
        const uint tb = threadgroup_position_in_grid.y;
        const uint C = uint(x_shape[1]);
        const uint T = uint(x_shape[0]);
        if (c >= C) return;
        const uint t0 = tb * {_SCONV_TIME_TILE}u;
        if (t0 >= T) return;
        const uint t1 = min(T, t0 + {_SCONV_TIME_TILE}u);

        float w0 = float(conv_w[ulong(c) * 4ul + 0ul]);
        float w1 = float(conv_w[ulong(c) * 4ul + 1ul]);
        float w2 = float(conv_w[ulong(c) * 4ul + 2ul]);
        float w3 = float(conv_w[ulong(c) * 4ul + 3ul]);

        const int i0 = int(t0) - 3;
        const int i1 = int(t0) - 2;
        const int i2 = int(t0) - 1;
        float s0 = (i0 < 0) ? state[ulong(i0 + 3) * ulong(C) + ulong(c)] : float(x[ulong(i0) * ulong(C) + ulong(c)]);
        float s1 = (i1 < 0) ? state[ulong(i1 + 3) * ulong(C) + ulong(c)] : float(x[ulong(i1) * ulong(C) + ulong(c)]);
        float s2 = (i2 < 0) ? state[ulong(i2 + 3) * ulong(C) + ulong(c)] : float(x[ulong(i2) * ulong(C) + ulong(c)]);

        for (uint t = t0; t < t1; ++t) {{
            float cur = float(x[ulong(t) * ulong(C) + ulong(c)]);
            float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
            float y = (conv + cur) * {_INV_SQRT_5:.9g}f;
            out[ulong(t) * ulong(C) + ulong(c)] = {out_t}(y {res_add});
            s0 = s1; s1 = s2; s2 = cur;
        }}
        if (t1 == T) {{
            new_state[0ul * ulong(C) + ulong(c)] = s0;
            new_state[1ul * ulong(C) + ulong(c)] = s1;
            new_state[2ul * ulong(C) + ulong(c)] = s2;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_static_sconv_2d_r{int(with_residual)}_o{int(out_bf16)}_i{int(in_bf16)}_rb{int(res_bf16)}",
        input_names=inputs,
        output_names=["out", "new_state"],
        source=src,
        ensure_row_contiguous=True,
    )


def static_short_conv(
    x: mx.array,
    state: mx.array,
    conv_w: mx.array,
    *,
    residual: Optional[mx.array] = None,
    out_bf16: bool = True,
) -> Tuple[mx.array, mx.array]:
    """Exact causal 4-tap static short-conv `(conv + x) / sqrt(5)` (+ optional residual add)."""
    t, c = int(x.shape[0]), int(x.shape[1])
    out_dt = mx.bfloat16 if out_bf16 else mx.float32
    st_f32 = state if state.dtype == mx.float32 else state.astype(mx.float32)
    if t == 0:
        return mx.zeros((0, c), dtype=out_dt), st_f32
    with_res = residual is not None
    in_bf16 = x.dtype == mx.bfloat16
    x_in = x if in_bf16 else x.astype(mx.float32)
    cw_in = conv_w.reshape(c, 4)
    if cw_in.dtype != mx.float32:
        cw_in = cw_in.astype(mx.float32)
    if with_res:
        res_bf16 = residual.dtype == mx.bfloat16
        r_in = residual if res_bf16 else residual.astype(mx.float32)
        inp = [x_in, st_f32, cw_in, r_in]
    else:
        res_bf16 = False
        inp = [x_in, st_f32, cw_in]
    k = _get_static_sconv_step_kernel(with_res, out_bf16, in_bf16=in_bf16, res_bf16=res_bf16)
    n_tg_c = (c + 127) // 128
    n_tiles_t = (t + _SCONV_TIME_TILE - 1) // _SCONV_TIME_TILE
    return k(
        inputs=inp,
        grid=(n_tg_c * 128, n_tiles_t, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t, c), (3, c)],
        output_dtypes=[out_dt, mx.float32],
    )


@functools.lru_cache(maxsize=None)
def _get_dynamic_sconv_step_kernel(in_bf16: bool = False):
    """Exact 2D `(channel, time_tile=64)` parallel 4-tap dynamic short-conv on full layers `(conv + x) / 3.0`.

    x:           [T, 1024] bf16/float32 (k or v before conv)
    state:       [3, 1024] float32 ([x[-3], x[-2], x[-1]])
    static_w:    [4, 1024] float32 (lag 0..3 -> static_w[0] multiplies current x[t]!)
    dyn_w:       [T, 8, 4] float32 (weight_proj(dynamic_input), lag 0..3 per KV head!)
    Outputs: (out [T, 1024] bfloat16, new_state [3, 1024] float32).
    """
    src = f"""
        const uint c = thread_position_in_grid.x; // 0..1023
        const uint tb = threadgroup_position_in_grid.y;
        if (c >= 1024u) return;
        const uint T = uint(x_shape[0]);
        const uint t0 = tb * {_SCONV_TIME_TILE}u;
        if (t0 >= T) return;
        const uint t1 = min(T, t0 + {_SCONV_TIME_TILE}u);
        const uint h = c >> 7; // KV head 0..7

        float sw0 = static_w[0ul * 1024ul + ulong(c)]; // lag 0 (cur)
        float sw1 = static_w[1ul * 1024ul + ulong(c)]; // lag 1 (t-1)
        float sw2 = static_w[2ul * 1024ul + ulong(c)]; // lag 2 (t-2)
        float sw3 = static_w[3ul * 1024ul + ulong(c)]; // lag 3 (t-3)

        const int i0 = int(t0) - 3;
        const int i1 = int(t0) - 2;
        const int i2 = int(t0) - 1;
        float s0 = (i0 < 0) ? state[ulong(i0 + 3) * 1024ul + ulong(c)] : float(x[ulong(i0) * 1024ul + ulong(c)]);
        float s1 = (i1 < 0) ? state[ulong(i1 + 3) * 1024ul + ulong(c)] : float(x[ulong(i1) * 1024ul + ulong(c)]);
        float s2 = (i2 < 0) ? state[ulong(i2 + 3) * 1024ul + ulong(c)] : float(x[ulong(i2) * 1024ul + ulong(c)]);

        for (uint t = t0; t < t1; ++t) {{
            float cur = float(x[ulong(t) * 1024ul + ulong(c)]);
            ulong doff = (ulong(t) * 8ul + ulong(h)) * 4ul;
            float w0 = sw0 + dyn_w[doff + 0ul];
            float w1 = sw1 + dyn_w[doff + 1ul];
            float w2 = sw2 + dyn_w[doff + 2ul];
            float w3 = sw3 + dyn_w[doff + 3ul];
            float conv = w0 * cur + w1 * s2 + w2 * s1 + w3 * s0;
            out[ulong(t) * 1024ul + ulong(c)] = bfloat16_t((conv + cur) * (1.0f / 3.0f));
            s0 = s1; s1 = s2; s2 = cur;
        }}
        if (t1 == T) {{
            new_state[0ul * 1024ul + ulong(c)] = s0;
            new_state[1ul * 1024ul + ulong(c)] = s1;
            new_state[2ul * 1024ul + ulong(c)] = s2;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_dynamic_sconv_1024_2d_i{int(in_bf16)}",
        input_names=["x", "state", "static_w", "dyn_w"],
        output_names=["out", "new_state"],
        source=src,
        ensure_row_contiguous=True,
    )


def dynamic_short_conv(
    x: mx.array,
    state: mx.array,
    static_w: mx.array,
    dyn_w: mx.array,
) -> Tuple[mx.array, mx.array]:
    """Exact 4-tap dynamic short-conv for full-attention k/v projections (`(conv + x) / 3.0`)."""
    t = int(x.shape[0])
    st_f32 = state.reshape(3, 1024)
    if st_f32.dtype != mx.float32:
        st_f32 = st_f32.astype(mx.float32)
    if t == 0:
        return mx.zeros((0, 1024), dtype=mx.bfloat16), st_f32
    in_bf16 = x.dtype == mx.bfloat16
    x_in = x.reshape(t, 1024) if in_bf16 else x.reshape(t, 1024).astype(mx.float32)
    sw_f32 = static_w.reshape(4, 1024)
    if sw_f32.dtype != mx.float32:
        sw_f32 = sw_f32.astype(mx.float32)
    dw_f32 = dyn_w.reshape(t, 8, 4)
    if dw_f32.dtype != mx.float32:
        dw_f32 = dw_f32.astype(mx.float32)
    k = _get_dynamic_sconv_step_kernel(in_bf16=in_bf16)
    n_tiles_t = (t + _SCONV_TIME_TILE - 1) // _SCONV_TIME_TILE
    return k(
        inputs=[x_in, st_f32, sw_f32, dw_f32],
        grid=(1024, n_tiles_t, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t, 1024), (3, 1024)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )


# ---------------------------------------------------------------------------
# 6. Fused Online-Softmax GQA Decode/Verify Kernel (Ring Local & Dynamic Global)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_gqa_online_softmax_kernel(is_ring: bool):
    """Exact online-softmax GQA for T in {1..6} decode/verify tokens over FP16 KV cache.

    1 SIMD-group (32 lanes, 4 floats/lane = 128 head_dim) per `(head=0..23, t=0..T-1)`.
    Inputs:
      q:          [T, 24, 128] float32 (scaled, l2-clipped, log-scaled if full)
      k_cache:    [CAP, 8, 128] float16
      v_cache:    [CAP, 8, 128] float16
      rel_logits: [T, 24, 1024] float32 (r @ rel_proj)
      sinks:      [T, 24] float32
      gate:       [T, 3072] float32 (pre-sigmoid output gate)
      meta:       [4] int32:
                    meta[0] = n_valid  (total valid keys in cache, <= 1024 for ring, == total_len for global)
                    meta[1] = oldest   (physical ring start index if is_ring, else 0)
                    meta[2] = q_start_abs (absolute position of query t=0; last key is at q_start_abs + T - 1)
                    meta[3] = k_start_abs (absolute position of oldest valid key in cache)
    Output:
      out:        [T, 3072] float32 (attention output * sigmoid(gate))
    """
    phys_idx = "(oldest + ki) & 1023" if is_ring else "ki"
    src = f"""
        const uint head = threadgroup_position_in_grid.x; // 0..23
        const uint t_idx = threadgroup_position_in_grid.y; // 0..T-1
        const uint lane = thread_index_in_simdgroup;       // 0..31
        const uint kv_head = head / 3u;                    // 0..7 (GQA 24Q / 8KV)

        const int n_valid = meta[0];
        const int oldest = meta[1];
        const int q_abs = meta[2] + int(t_idx);
        const int k_start_abs = meta[3];
        const int max_ki = min(n_valid, q_abs - k_start_abs + 1);

        const ulong q_off = (ulong(t_idx) * 24ul + ulong(head)) * 128ul;
        const float scale = 0.08838834764831845f; // 1 / sqrt(128)
        float q0 = q[q_off + lane]       * scale;
        float q1 = q[q_off + lane + 32u] * scale;
        float q2 = q[q_off + lane + 64u] * scale;
        float q3 = q[q_off + lane + 96u] * scale;

        const device float* rel_row = rel_logits + (ulong(t_idx) * 24ul + ulong(head)) * 1024ul;

        // Per-query zero-value sink initializes online softmax cleanly!
        float m_max = sinks[ulong(t_idx) * 24ul + ulong(head)];
        float l_sum = 1.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        for (int ki = 0; ki < max_ki; ++ki) {{
            int dist = q_abs - (k_start_abs + ki);
            if ({'dist >= 1024' if is_ring else 'false'}) continue;
            int phys = {phys_idx};
            ulong kv_off = (ulong(phys) * 8ul + ulong(kv_head)) * 128ul;
            float k0 = float(k_cache[kv_off + lane]);
            float k1 = float(k_cache[kv_off + lane + 32u]);
            float k2 = float(k_cache[kv_off + lane + 64u]);
            float k3 = float(k_cache[kv_off + lane + 96u]);

            float dot = metal::simd_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
            if (dist >= 0 && dist < 1024) {{
                dot += rel_row[dist];
            }}

            float new_m = max(m_max, dot);
            float alpha = metal::exp(m_max - new_m);
            float p = metal::exp(dot - new_m);
            l_sum = l_sum * alpha + p;
            o0 = metal::fma(p, float(v_cache[kv_off + lane]),       o0 * alpha);
            o1 = metal::fma(p, float(v_cache[kv_off + lane + 32u]), o1 * alpha);
            o2 = metal::fma(p, float(v_cache[kv_off + lane + 64u]), o2 * alpha);
            o3 = metal::fma(p, float(v_cache[kv_off + lane + 96u]), o3 * alpha);
            m_max = new_m;
        }}

        float inv_l = 1.0f / l_sum;
        ulong g_off = ulong(t_idx) * 3072ul + ulong(head) * 128ul;
        // Cast attention output to bf16 before sigmoid(gate) multiply (matches Inkling2GatedOutputProjection)
        float g0 = 1.0f / (1.0f + metal::exp(-gate[g_off + lane]));
        float g1 = 1.0f / (1.0f + metal::exp(-gate[g_off + lane + 32u]));
        float g2 = 1.0f / (1.0f + metal::exp(-gate[g_off + lane + 64u]));
        float g3 = 1.0f / (1.0f + metal::exp(-gate[g_off + lane + 96u]));

        out[g_off + lane]       = float(bfloat16_t(float(bfloat16_t(o0 * inv_l)) * g0));
        out[g_off + lane + 32u] = float(bfloat16_t(float(bfloat16_t(o1 * inv_l)) * g1));
        out[g_off + lane + 64u] = float(bfloat16_t(float(bfloat16_t(o2 * inv_l)) * g2));
        out[g_off + lane + 96u] = float(bfloat16_t(float(bfloat16_t(o3 * inv_l)) * g3));
    """
    return mx.fast.metal_kernel(
        name=f"coastline_gqa_online_ring{int(is_ring)}",
        input_names=["q", "k_cache", "v_cache", "rel_logits", "sinks", "gate", "meta"],
        output_names=["out"],
        source=src,
        ensure_row_contiguous=True,
    )


def gqa_online_decode(
    q: mx.array,
    k_cache: mx.array,
    v_cache: mx.array,
    rel_logits: mx.array,
    sinks: mx.array,
    gate: mx.array,
    *,
    is_ring: bool,
    n_valid: int,
    oldest: int,
    q_start_abs: int,
    k_start_abs: int,
) -> mx.array:
    """Fused online-softmax GQA decode/verify with 1024-band rel_proj bias, per-query sink, and sigmoid gate."""
    t = int(q.shape[0])
    meta = mx.array([n_valid, oldest, q_start_abs, k_start_abs], dtype=mx.int32)
    k = _get_gqa_online_softmax_kernel(is_ring)
    return k(
        inputs=[
            q.reshape(t, 24, 128).astype(mx.float32),
            k_cache,
            v_cache,
            rel_logits.reshape(t, 24, 1024).astype(mx.float32),
            sinks.reshape(t, 24).astype(mx.float32),
            gate.reshape(t, 3072).astype(mx.float32),
            meta,
        ],
        grid=(24 * 32, t, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(t, 3072)],
        output_dtypes=[mx.float32],
    )[0]


# ---------------------------------------------------------------------------
# 7. Fused Decode/Verify Epilogues (Zero Pipeline Bubbles + B=1..6 Bit-Identity)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_fused_qg_inv3072_clip_kernel(apply_log_scale: bool):
    """Fused 2-in-1 inv_mix3072(q) + l2_clip(q_scale) [+ log_scale] AND inv_mix3072(g).

    Grid: `(384, 2 * T, 1)`, threadgroup `(384, 1, 1)` (12 SGs, 1 SG = 256 elems = 2 heads of 128!).
      y in [0..T-1]     -> q_rot[t] -> q_out[t, 24, 128] bf16
      y in [T..2*T-1]   -> g_rot[t] -> g_out[t, 3072]    bf16
    """
    log_code = r"""
        float pos_f = float(q_start_abs[0] + int(t_idx)) + 1.0f;
        float tau = 1.0f + 0.1f * metal::log(max(pos_f * (1.0f / 8192.0f), 1.0f));
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            v[i] = float(bfloat16_t(v[i] * tau));
        }
    """ if apply_log_scale else ""
    inputs = (
        ["q_rot", "g_rot", "q_signs", "g_signs", "q_scale", "U12_T", "q_start_abs"]
        if apply_log_scale
        else ["q_rot", "g_rot", "q_signs", "g_signs", "q_scale", "U12_T"]
    )
    src = f"""
        const uint T = uint(q_rot_shape[0]);
        const uint y_idx = threadgroup_position_in_grid.y;
        const bool is_g = (y_idx >= T);
        const uint t_idx = is_g ? (y_idx - T) : y_idx;
        const uint sg = simdgroup_index_in_threadgroup; // 0..11
        const uint lane = thread_index_in_simdgroup;    // 0..31
        const ulong row_base = ulong(t_idx) * 3072ul;

        const device float* x_in = is_g ? g_rot : q_rot;
        const device float* sgns = is_g ? g_signs : q_signs;

        threadgroup float tg[3072];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = sg * 256u + i * 32u + lane;
            tg[pos] = x_in[row_base + ulong(pos)];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float* ut_row = U12_T + sg * 12u;
        float v[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
        for (uint j = 0u; j < 12u; ++j) {{
            float u = ut_row[j];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                v[i] = metal::fma(u, tg[j * 256u + i * 32u + lane], v[i]);
            }}
        }}
        bfly_256_simd(v, lane);

        if (is_g) {{
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint pos = sg * 256u + i * 32u + lane;
                g_out[row_base + ulong(pos)] = bfloat16_t(v[i] * sgns[pos]);
            }}
        }} else {{
            // Snap to bf16 first (exact match with orthogonal_mix_3072(..., bf16) -> _l2_clip)
            float sq0 = 0.0f, sq1 = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 4u; ++i) {{
                uint pos = sg * 256u + i * 32u + lane;
                float val = float(bfloat16_t(v[i] * sgns[pos])) * q_scale[pos];
                v[i] = val;
                sq0 = metal::fma(val, val, sq0);
            }}
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 4u; i < 8u; ++i) {{
                uint pos = sg * 256u + i * 32u + lane;
                float val = float(bfloat16_t(v[i] * sgns[pos])) * q_scale[pos];
                v[i] = val;
                sq1 = metal::fma(val, val, sq1);
            }}
            float fac0 = min(22.627416997969522f / (metal::sqrt(metal::simd_sum(sq0)) + 1e-6f), 1.0f);
            float fac1 = min(22.627416997969522f / (metal::sqrt(metal::simd_sum(sq1)) + 1e-6f), 1.0f);
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 4u; ++i) v[i] = float(bfloat16_t(v[i] * fac0));
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 4u; i < 8u; ++i) v[i] = float(bfloat16_t(v[i] * fac1));
            {log_code}
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint pos = sg * 256u + i * 32u + lane;
                q_out[row_base + ulong(pos)] = bfloat16_t(v[i]);
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_fused_qg_inv3072_ls{int(apply_log_scale)}",
        input_names=inputs,
        output_names=["q_out", "g_out"],
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_qg_inv3072_clip(
    q_rot: mx.array,
    g_rot: mx.array,
    q_signs: mx.array,
    g_signs: mx.array,
    q_scale: mx.array,
    *,
    is_sliding: bool,
    q_start_abs: int,
) -> Tuple[mx.array, mx.array]:
    """Fused inv_mix3072 + l2_clip + optional log_scale for Q, and inv_mix3072 for G."""
    t = int(q_rot.shape[0])
    apply_ls = not is_sliding
    u12_t = unitary_small_mx(12, transpose=True)
    k = _get_fused_qg_inv3072_clip_kernel(apply_ls)
    inp = [
        q_rot.reshape(t, 3072).astype(mx.float32),
        g_rot.reshape(t, 3072).astype(mx.float32),
        q_signs, g_signs, q_scale.reshape(3072), u12_t,
    ]
    if apply_ls:
        inp.append(mx.array([q_start_abs], dtype=mx.int32))
    q_o, g_o = k(
        inputs=inp,
        grid=(384, 2 * t, 1),
        threadgroup=(384, 1, 1),
        output_shapes=[(t, 3072), (t, 3072)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return q_o.reshape(t, 24, 128), g_o


@functools.lru_cache(maxsize=None)
def _get_fused_kv_inv1024_sconv_norm_kernel(is_dynamic: bool, save_hist: bool):
    """Zero-spill 8-SG (256 threads/TG, 4 floats/lane = 1 KV head/SG) inv_mix1024 + 4-tap sconv + clip/norm.

    Grid: `(256, 2, 1)`, threadgroup `(256, 1, 1)` (TG y=0 -> K, TG y=1 -> V).
    Uses ONLY 4 KB TG SRAM (`tg[1024]`) and ~24 registers/thread (zero register spill!).
    """
    inputs = [
        "k_rot", "v_rot", "k_signs", "v_signs",
        "k_state", "v_state", "k_conv_w", "v_conv_w",
    ]
    if is_dynamic:
        inputs.extend(["k_raw", "v_raw", "k_wproj", "v_wproj"])
    outputs = ["k_out", "v_out", "new_k_state", "new_v_state"]
    if save_hist:
        outputs.extend(["k_hist", "v_hist"])

    hist_init = r"""
        device float* p_hist = is_v ? v_hist : k_hist;
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            uint col = sg * 128u + j * 32u + lane;
            p_hist[0ul * 1024ul + ulong(col)] = s0[j];
            p_hist[1ul * 1024ul + ulong(col)] = s1[j];
            p_hist[2ul * 1024ul + ulong(col)] = s2[j];
        }
    """ if save_hist else ""

    hist_write = r"""
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            p_hist[ulong(3u + t) * 1024ul + ulong(sg * 128u + j * 32u + lane)] = cur[j];
        }
    """ if save_hist else ""

    if not is_dynamic:
        w_load = r"""
            float w0[4], w1[4], w2[4], w3[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {
                ulong cw_off = ulong(sg * 128u + j * 32u + lane) * 4ul;
                w0[j] = p_cw[cw_off + 0ul];
                w1[j] = p_cw[cw_off + 1ul];
                w2[j] = p_cw[cw_off + 2ul];
                w3[j] = p_cw[cw_off + 3ul];
            }
        """
        conv_step = f"""
            float cv[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {{
                float cval = w0[j] * s0[j] + w1[j] * s1[j] + w2[j] * s2[j] + w3[j] * cur[j];
                cv[j] = float(bfloat16_t((cval + cur[j]) * {_INV_SQRT_5:.9g}f));
                s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = cur[j];
            }}
        """
    else:
        w_load = r"""
            const device bfloat16_t* p_raw   = is_v ? v_raw   : k_raw;
            const device bfloat16_t* p_wproj = is_v ? v_wproj : k_wproj;
            float sw0[4], sw1[4], sw2[4], sw3[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {
                ulong col = ulong(sg * 128u + j * 32u + lane);
                sw0[j] = p_cw[0ul * 1024ul + col];
                sw1[j] = p_cw[1ul * 1024ul + col];
                sw2[j] = p_cw[2ul * 1024ul + col];
                sw3[j] = p_cw[3ul * 1024ul + col];
            }
        """
        conv_step = r"""
            // Each of the 8 SGs computes its own KV head's 4 dynamic weights in parallel (4-wide vectorized)!
            const device bfloat16_t* raw_t = p_raw + ulong(t) * 2304ul;
            float dw[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint lag = 0u; lag < 4u; ++lag) {
                const device bfloat16_t* wr = p_wproj + ulong(sg * 4u + lag) * 2304ul;
                float acc = 0.0f;
                for (uint c = lane * 4u; c < 2304u; c += 128u) {
                    acc = metal::fma(float(raw_t[c]),      float(wr[c]),      acc);
                    acc = metal::fma(float(raw_t[c + 1u]), float(wr[c + 1u]), acc);
                    acc = metal::fma(float(raw_t[c + 2u]), float(wr[c + 2u]), acc);
                    acc = metal::fma(float(raw_t[c + 3u]), float(wr[c + 3u]), acc);
                }
                dw[lag] = metal::simd_sum(acc);
            }
            float cv[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {
                float cval = (sw0[j] + dw[0]) * cur[j] + (sw1[j] + dw[1]) * s2[j]
                           + (sw2[j] + dw[2]) * s1[j]  + (sw3[j] + dw[3]) * s0[j];
                cv[j] = float(bfloat16_t((cval + cur[j]) * (1.0f / 3.0f)));
                s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = cur[j];
            }
        """

    src = f"""
        const bool is_v = (threadgroup_position_in_grid.y == 1u);
        const uint sg = simdgroup_index_in_threadgroup; // 0..7 (= KV head h!)
        const uint lane = thread_index_in_simdgroup;    // 0..31
        const uint T = uint(k_rot_shape[0]);

        const device float* p_rot   = is_v ? v_rot   : k_rot;
        const device float* p_sgns  = is_v ? v_signs : k_signs;
        const device float* p_st    = is_v ? v_state : k_state;
        const device float* p_cw    = is_v ? v_conv_w : k_conv_w;
        device bfloat16_t*  p_out   = is_v ? v_out   : k_out;
        device float*       p_nst   = is_v ? new_v_state : new_k_state;

        float s0[4], s1[4], s2[4];
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {{
            ulong col = ulong(sg * 128u + j * 32u + lane);
            s0[j] = p_st[0ul * 1024ul + col];
            s1[j] = p_st[1ul * 1024ul + col];
            s2[j] = p_st[2ul * 1024ul + col];
        }}
        {hist_init}
        {w_load}

        threadgroup float tg[1024];
        for (uint t = 0u; t < T; ++t) {{
            ulong row_base = ulong(t) * 1024ul;
            // Exact length-1024 butterfly via 4 SGs (bfly_256_simd) + radix-4 across 4 blocks of 256!
            if (sg < 4u) {{
                float v[8];
                uint blk_off = sg * 256u;
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {{
                    v[i] = p_rot[row_base + ulong(blk_off + i * 32u + lane)];
                }}
                bfly_256_simd(v, lane);
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {{
                    tg[blk_off + i * 32u + lane] = v[i];
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Radix-4 stage across the 4 blocks of 256 (scale 0.5 -> total 0.0625 * 0.5 = 1/32 = 0.03125!)
            // Each of the 8 SGs owns 4 elements of its KV head (sg*128 + j*32 + lane)
            // Block q = sg >> 1 (0..3), offset inside 256-block = ((sg & 1u) * 4u + j) * 32u + lane
            const uint q_blk = sg >> 1;
            const uint half_off = (sg & 1u) * 128u;
            float cur[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {{
                uint off256 = half_off + j * 32u + lane;
                float a0 = tg[0u   + off256];
                float a1 = tg[256u + off256];
                float a2 = tg[512u + off256];
                float a3 = tg[768u + off256];
                float b0 = a0 + a1, b1 = a0 - a1;
                float b2 = a2 + a3, b3 = a2 - a3;
                float y;
                if (q_blk == 0u)      y = (b0 + b2) * 0.5f;
                else if (q_blk == 1u) y = (b1 + b3) * 0.5f;
                else if (q_blk == 2u) y = (b0 - b2) * 0.5f;
                else                  y = (b1 - b3) * 0.5f;
                uint col = sg * 128u + j * 32u + lane;
                cur[j] = float(bfloat16_t(y * p_sgns[col]));
            }}
            {hist_write}
            {conv_step}
            float sq = cv[0] * cv[0] + cv[1] * cv[1] + cv[2] * cv[2] + cv[3] * cv[3];
            sq = metal::simd_sum(sq);
            float scale = is_v
                ? metal::rsqrt(sq * (1.0f / 128.0f) + 1e-6f)
                : min(22.627416997969522f / (metal::sqrt(sq) + 1e-6f), 1.0f);
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {{
                uint col = sg * 128u + j * 32u + lane;
                p_out[row_base + ulong(col)] = bfloat16_t(cv[j] * scale);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {{
            ulong col = ulong(sg * 128u + j * 32u + lane);
            p_nst[0ul * 1024ul + col] = s0[j];
            p_nst[1ul * 1024ul + col] = s1[j];
            p_nst[2ul * 1024ul + col] = s2[j];
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_fused_kv_inv1024_v2_dyn{int(is_dynamic)}_h{int(save_hist)}",
        input_names=inputs,
        output_names=outputs,
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_kv_inv1024_sconv_norm(
    k_rot: mx.array,
    v_rot: mx.array,
    k_signs: mx.array,
    v_signs: mx.array,
    k_state: mx.array,
    v_state: mx.array,
    k_conv_w: mx.array,
    v_conv_w: mx.array,
    *,
    is_dynamic: bool = False,
    k_raw: Optional[mx.array] = None,
    v_raw: Optional[mx.array] = None,
    k_wproj: Optional[mx.array] = None,
    v_wproj: Optional[mx.array] = None,
    save_hist: bool = False,
):
    """Fused inv_mix1024 + static/dynamic 4-tap short-conv + K L2-clip / V RMSNorm."""
    t = int(k_rot.shape[0])
    k = _get_fused_kv_inv1024_sconv_norm_kernel(is_dynamic, save_hist)
    inp = [
        k_rot.reshape(t, 1024).astype(mx.float32),
        v_rot.reshape(t, 1024).astype(mx.float32),
        k_signs, v_signs,
        k_state.reshape(3, 1024).astype(mx.float32),
        v_state.reshape(3, 1024).astype(mx.float32),
        k_conv_w.reshape(-1).astype(mx.float32),
        v_conv_w.reshape(-1).astype(mx.float32),
    ]
    if is_dynamic:
        assert k_raw is not None and v_raw is not None and k_wproj is not None and v_wproj is not None
        inp.extend([
            k_raw.reshape(t, 2304).astype(mx.bfloat16),
            v_raw.reshape(t, 2304).astype(mx.bfloat16),
            k_wproj.reshape(32, 2304).astype(mx.bfloat16),
            v_wproj.reshape(32, 2304).astype(mx.bfloat16),
        ])
    out_shapes = [(t, 1024), (t, 1024), (3, 1024), (3, 1024)]
    out_dtypes = [mx.bfloat16, mx.bfloat16, mx.float32, mx.float32]
    if save_hist:
        out_shapes.extend([(3 + t, 1024), (3 + t, 1024)])
        out_dtypes.extend([mx.float32, mx.float32])
    res = k(
        inputs=inp,
        grid=(256, 2, 1),
        threadgroup=(256, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    k_h = res[0].reshape(t, 8, 128)
    v_h = res[1].reshape(t, 8, 128)
    if save_hist:
        return k_h, v_h, res[2], res[3], res[4], res[5]
    return k_h, v_h, res[2], res[3], None, None


@functools.lru_cache(maxsize=None)
def _get_fused_rel_sink_prep_kernel(apply_log_scale: bool):
    """Vectorized 4-wide rel_linear + l2_clip + rel_proj + sink_proj (256 threads/TG, B=1..6 bit-exact!)."""
    log_code = r"""
        float pos_f = float(q_start_abs[0] + int(t_idx)) + 1.0f;
        float tau = 1.0f + 0.1f * metal::log(max(pos_f * (1.0f / 8192.0f), 1.0f));
        if (tid < 16u) {
            tg_r[tid] = float(bfloat16_t(tg_r[tid] * tau));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    """ if apply_log_scale else ""
    inputs = (
        ["q_raw", "rel_lin_w", "rel_scale", "rel_proj", "sink_w", "q_start_abs"]
        if apply_log_scale
        else ["q_raw", "rel_lin_w", "rel_scale", "rel_proj", "sink_w"]
    )
    src = f"""
        const uint head = threadgroup_position_in_grid.x; // 0..23
        const uint t_idx = threadgroup_position_in_grid.y; // 0..T-1
        const uint tid = thread_position_in_threadgroup.x; // 0..255 (8 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;

        threadgroup float tg_q[2304];
        threadgroup float tg_r[16];
        const device bfloat16_t* q_row = q_raw + ulong(t_idx) * 2304ul;
        for (uint c = tid; c < 2304u; c += 256u) {{
            tg_q[c] = float(q_row[c]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 8 SGs each compute 2 of the 16 rel_linear channels with 4-wide coalesced loads!
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 2u; ++k) {{
            uint d = sg * 2u + k;
            const device bfloat16_t* wr = rel_lin_w + ulong(head * 16u + d) * 2304ul;
            float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
            for (uint c = lane * 4u; c < 2304u; c += 128u) {{
                float4 qv = *reinterpret_cast<const threadgroup float4*>(tg_q + c);
                acc0 = metal::fma(qv.xy, float2(float(wr[c]), float(wr[c + 1u])), acc0);
                acc1 = metal::fma(qv.zw, float2(float(wr[c + 2u]), float(wr[c + 3u])), acc1);
            }}
            float2 s2 = acc0 + acc1;
            float dot = metal::simd_sum(s2.x + s2.y);
            if (lane == 0u) {{
                tg_r[d] = float(bfloat16_t(dot)) * rel_scale[head * 16u + d];
            }}
        }}
        if (sg == 0u) {{
            const device bfloat16_t* sw = sink_w + ulong(head) * 2304ul;
            float2 sa0 = float2(0.0f), sa1 = float2(0.0f);
            for (uint c = lane * 4u; c < 2304u; c += 128u) {{
                float4 qv = *reinterpret_cast<const threadgroup float4*>(tg_q + c);
                sa0 = metal::fma(qv.xy, float2(float(sw[c]), float(sw[c + 1u])), sa0);
                sa1 = metal::fma(qv.zw, float2(float(sw[c + 2u]), float(sw[c + 3u])), sa1);
            }}
            float2 s2 = sa0 + sa1;
            float sdot = metal::simd_sum(s2.x + s2.y);
            if (lane == 0u) {{
                sinks[ulong(t_idx) * 24ul + ulong(head)] = float(bfloat16_t(sdot));
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u) {{
            float sq = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint d = 0u; d < 16u; ++d) sq = metal::fma(tg_r[d], tg_r[d], sq);
            float fac = min(8.0f / (metal::sqrt(sq) + 1e-6f), 1.0f);
            tg_r[tid] = float(bfloat16_t(tg_r[tid] * fac));
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {log_code}

        // 256 threads write 4 elements each -> 1024 rel_logits
        ulong out_base = (ulong(t_idx) * 24ul + ulong(head)) * 1024ul;
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 4u; ++k) {{
            uint col = tid + k * 256u;
            float acc = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint d = 0u; d < 16u; ++d) {{
                acc = metal::fma(tg_r[d], rel_proj[ulong(d) * 1024ul + ulong(col)], acc);
            }}
            rel_logits[out_base + ulong(col)] = acc;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_fused_rel_sink_v2_ls{int(apply_log_scale)}",
        input_names=inputs,
        output_names=["rel_logits", "sinks"],
        source=src,
        ensure_row_contiguous=True,
    )


def fused_rel_sink_prep(
    q_raw: mx.array,
    rel_lin_w: mx.array,
    rel_scale: mx.array,
    rel_proj: mx.array,
    sink_w: mx.array,
    *,
    is_sliding: bool,
    q_start_abs: int,
) -> Tuple[mx.array, mx.array]:
    """Fused rel_linear + l2_clip + optional log_scale + rel_proj + sink_proj (1 launch, B=1..6 bit-exact)."""
    t = int(q_raw.shape[0])
    apply_ls = not is_sliding
    k = _get_fused_rel_sink_prep_kernel(apply_ls)
    inp = [
        q_raw.reshape(t, 2304).astype(mx.bfloat16),
        rel_lin_w, rel_scale.reshape(384), rel_proj, sink_w,
    ]
    if apply_ls:
        inp.append(mx.array([q_start_abs], dtype=mx.int32))
    return k(
        inputs=inp,
        grid=(24 * 256, t, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(t, 24, 1024), (t, 24)],
        output_dtypes=[mx.float32, mx.float32],
    )


@functools.lru_cache(maxsize=None)
def _get_fused_inv2304_sconv_res_kernel(with_res: bool, save_hist: bool):
    """Fused inv_mix2304_kron(o_rot) + post_attn 4-tap short-conv + optional block_residual -> fp32."""
    inputs = ["o_rot", "signs", "U36_T", "state", "conv_w"]
    if with_res:
        inputs.append("block_res")
    outputs = ["out", "new_state"]
    if save_hist:
        outputs.append("hist")

    hist_init = r"""
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {
            uint r = sg + k * 6u;
            uint p0 = r * 64u + lane;
            uint p1 = p0 + 32u;
            hist[0ul * 2304ul + ulong(p0)] = s0_0[k]; hist[0ul * 2304ul + ulong(p1)] = s0_1[k];
            hist[1ul * 2304ul + ulong(p0)] = s1_0[k]; hist[1ul * 2304ul + ulong(p1)] = s1_1[k];
            hist[2ul * 2304ul + ulong(p0)] = s2_0[k]; hist[2ul * 2304ul + ulong(p1)] = s2_1[k];
        }
    """ if save_hist else ""

    hist_write = r"""
        hist[ulong(3u + t) * 2304ul + ulong(p0)] = c0;
        hist[ulong(3u + t) * 2304ul + ulong(p1)] = c1;
    """ if save_hist else ""

    res_add0 = "float(block_res[row_base + ulong(p0)]) + " if with_res else ""
    res_add1 = "float(block_res[row_base + ulong(p1)]) + " if with_res else ""

    src = f"""
        const uint sg = simdgroup_index_in_threadgroup; // 0..5
        const uint lane = thread_index_in_simdgroup;    // 0..31
        const uint T = uint(o_rot_shape[0]);

        float s0_0[6], s1_0[6], s2_0[6], s0_1[6], s1_1[6], s2_1[6];
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {{
            uint r = sg + k * 6u;
            uint p0 = r * 64u + lane;
            uint p1 = p0 + 32u;
            s0_0[k] = state[0ul * 2304ul + ulong(p0)]; s0_1[k] = state[0ul * 2304ul + ulong(p1)];
            s1_0[k] = state[1ul * 2304ul + ulong(p0)]; s1_1[k] = state[1ul * 2304ul + ulong(p1)];
            s2_0[k] = state[2ul * 2304ul + ulong(p0)]; s2_1[k] = state[2ul * 2304ul + ulong(p1)];
        }}
        {hist_init}

        threadgroup float tg[2304];
        for (uint t = 0u; t < T; ++t) {{
            ulong row_base = ulong(t) * 2304ul;
            MLX_MTL_PRAGMA_UNROLL
            for (uint r = sg; r < 36u; r += 6u) {{
                uint p0 = r * 64u + lane;
                tg[p0]       = o_rot[row_base + ulong(p0)];
                tg[p0 + 32u] = o_rot[row_base + ulong(p0 + 32u)];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < 6u; ++k) {{
                uint r = sg + k * 6u;
                const device float* ut_row = U36_T + r * 36u;
                float v[2] = {{0.0f, 0.0f}};
                for (uint j = 0u; j < 36u; ++j) {{
                    float u = ut_row[j];
                    v[0] = metal::fma(u, tg[j * 64u + lane], v[0]);
                    v[1] = metal::fma(u, tg[j * 64u + lane + 32u], v[1]);
                }}
                bfly_64_simd(v, lane);
                uint p0 = r * 64u + lane;
                uint p1 = p0 + 32u;
                float c0 = float(bfloat16_t(v[0] * signs[p0]));
                float c1 = float(bfloat16_t(v[1] * signs[p1]));
                {hist_write}
                float4 cw0 = *reinterpret_cast<const device float4*>(conv_w + ulong(p0) * 4ul);
                float4 cw1 = *reinterpret_cast<const device float4*>(conv_w + ulong(p1) * 4ul);
                float cv0 = (cw0.x * s0_0[k] + cw0.y * s1_0[k] + cw0.z * s2_0[k] + cw0.w * c0 + c0) * {_INV_SQRT_5:.9g}f;
                float cv1 = (cw1.x * s0_1[k] + cw1.y * s1_1[k] + cw1.z * s2_1[k] + cw1.w * c1 + c1) * {_INV_SQRT_5:.9g}f;
                s0_0[k] = s1_0[k]; s1_0[k] = s2_0[k]; s2_0[k] = c0;
                s0_1[k] = s1_1[k]; s1_1[k] = s2_1[k]; s2_1[k] = c1;
                out[row_base + ulong(p0)] = {res_add0}float(bfloat16_t(cv0));
                out[row_base + ulong(p1)] = {res_add1}float(bfloat16_t(cv1));
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {{
            uint r = sg + k * 6u;
            uint p0 = r * 64u + lane;
            uint p1 = p0 + 32u;
            new_state[0ul * 2304ul + ulong(p0)] = s0_0[k]; new_state[0ul * 2304ul + ulong(p1)] = s0_1[k];
            new_state[1ul * 2304ul + ulong(p0)] = s1_0[k]; new_state[1ul * 2304ul + ulong(p1)] = s1_1[k];
            new_state[2ul * 2304ul + ulong(p0)] = s2_0[k]; new_state[2ul * 2304ul + ulong(p1)] = s2_1[k];
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_fused_inv2304_sc_r{int(with_res)}_h{int(save_hist)}",
        input_names=inputs,
        output_names=outputs,
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_inv2304_sconv_res(
    o_rot: mx.array,
    signs: mx.array,
    state: mx.array,
    conv_w: mx.array,
    *,
    block_residual: Optional[mx.array] = None,
    save_hist: bool = False,
):
    """Fused inv_mix2304_kron + post_attn 4-tap short-conv + optional block_residual -> fp32."""
    t = int(o_rot.shape[0])
    with_res = block_residual is not None
    u36_t = unitary_small_mx(36, transpose=True)
    k = _get_fused_inv2304_sconv_res_kernel(with_res, save_hist)
    inp = [
        o_rot.reshape(t, 2304).astype(mx.float32),
        signs, u36_t,
        state.reshape(3, 2304).astype(mx.float32),
        conv_w.reshape(2304, 4).astype(mx.float32),
    ]
    if with_res:
        inp.append(block_residual.reshape(t, 2304).astype(mx.bfloat16))
    out_shapes = [(t, 2304), (3, 2304)]
    out_dtypes = [mx.float32, mx.float32]
    if save_hist:
        out_shapes.append((3 + t, 2304))
        out_dtypes.append(mx.float32)
    res = k(
        inputs=inp,
        grid=(192, 1, 1),
        threadgroup=(192, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if save_hist:
        return res[0], res[1], res[2]
    return res[0], res[1], None


@functools.lru_cache(maxsize=None)
def _get_fused_top8_inv2304_sconv_res_kernel(save_hist: bool):
    """Fused MoE top-8 sum + inv_mix2304_kron + post_mlp 4-tap short-conv + residual -> bf16."""
    inputs = ["dn_rot", "weights", "signs", "U36_T", "state", "conv_w", "residual"]
    outputs = ["out", "new_state", "hist"] if save_hist else ["out", "new_state"]

    hist_init = r"""
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {
            uint r = sg + k * 6u;
            uint p0 = r * 64u + lane;
            uint p1 = p0 + 32u;
            hist[0ul * 2304ul + ulong(p0)] = s0_0[k]; hist[0ul * 2304ul + ulong(p1)] = s0_1[k];
            hist[1ul * 2304ul + ulong(p0)] = s1_0[k]; hist[1ul * 2304ul + ulong(p1)] = s1_1[k];
            hist[2ul * 2304ul + ulong(p0)] = s2_0[k]; hist[2ul * 2304ul + ulong(p1)] = s2_1[k];
        }
    """ if save_hist else ""

    hist_write = r"""
        hist[ulong(3u + t) * 2304ul + ulong(p0)] = c0;
        hist[ulong(3u + t) * 2304ul + ulong(p1)] = c1;
    """ if save_hist else ""

    src = f"""
        const uint sg = simdgroup_index_in_threadgroup; // 0..5
        const uint lane = thread_index_in_simdgroup;    // 0..31
        const uint T = uint(weights_shape[0]);

        float s0_0[6], s1_0[6], s2_0[6], s0_1[6], s1_1[6], s2_1[6];
        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {{
            uint r = sg + k * 6u;
            uint p0 = r * 64u + lane;
            uint p1 = p0 + 32u;
            s0_0[k] = state[0ul * 2304ul + ulong(p0)]; s0_1[k] = state[0ul * 2304ul + ulong(p1)];
            s1_0[k] = state[1ul * 2304ul + ulong(p0)]; s1_1[k] = state[1ul * 2304ul + ulong(p1)];
            s2_0[k] = state[2ul * 2304ul + ulong(p0)]; s2_1[k] = state[2ul * 2304ul + ulong(p1)];
        }}
        {hist_init}

        threadgroup float tg[2304];
        for (uint t = 0u; t < T; ++t) {{
            float rw[8];
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 8u; ++s) rw[s] = weights[t * 8u + s];

            MLX_MTL_PRAGMA_UNROLL
            for (uint r = sg; r < 36u; r += 6u) {{
                uint p0 = r * 64u + lane;
                uint p1 = p0 + 32u;
                float sm0 = 0.0f, sm1 = 0.0f;
                MLX_MTL_PRAGMA_UNROLL
                for (uint s = 0u; s < 8u; ++s) {{
                    ulong off = ulong(t * 8u + s) * 2304ul;
                    sm0 = metal::fma(rw[s], dn_rot[off + ulong(p0)], sm0);
                    sm1 = metal::fma(rw[s], dn_rot[off + ulong(p1)], sm1);
                }}
                tg[p0] = sm0;
                tg[p1] = sm1;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ulong row_base = ulong(t) * 2304ul;
            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < 6u; ++k) {{
                uint r = sg + k * 6u;
                const device float* ut_row = U36_T + r * 36u;
                float v[2] = {{0.0f, 0.0f}};
                for (uint j = 0u; j < 36u; ++j) {{
                    float u = ut_row[j];
                    v[0] = metal::fma(u, tg[j * 64u + lane], v[0]);
                    v[1] = metal::fma(u, tg[j * 64u + lane + 32u], v[1]);
                }}
                bfly_64_simd(v, lane);
                uint p0 = r * 64u + lane;
                uint p1 = p0 + 32u;
                float c0 = float(bfloat16_t(v[0] * signs[p0]));
                float c1 = float(bfloat16_t(v[1] * signs[p1]));
                {hist_write}
                float4 cw0 = *reinterpret_cast<const device float4*>(conv_w + ulong(p0) * 4ul);
                float4 cw1 = *reinterpret_cast<const device float4*>(conv_w + ulong(p1) * 4ul);
                float cv0 = (cw0.x * s0_0[k] + cw0.y * s1_0[k] + cw0.z * s2_0[k] + cw0.w * c0 + c0) * {_INV_SQRT_5:.9g}f;
                float cv1 = (cw1.x * s0_1[k] + cw1.y * s1_1[k] + cw1.z * s2_1[k] + cw1.w * c1 + c1) * {_INV_SQRT_5:.9g}f;
                s0_0[k] = s1_0[k]; s1_0[k] = s2_0[k]; s2_0[k] = c0;
                s0_1[k] = s1_1[k]; s1_1[k] = s2_1[k]; s2_1[k] = c1;
                out[row_base + ulong(p0)] = bfloat16_t(residual[row_base + ulong(p0)] + float(bfloat16_t(cv0)));
                out[row_base + ulong(p1)] = bfloat16_t(residual[row_base + ulong(p1)] + float(bfloat16_t(cv1)));
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        MLX_MTL_PRAGMA_UNROLL
        for (uint k = 0u; k < 6u; ++k) {{
            uint r = sg + k * 6u;
            uint p0 = r * 64u + lane;
            uint p1 = p0 + 32u;
            new_state[0ul * 2304ul + ulong(p0)] = s0_0[k]; new_state[0ul * 2304ul + ulong(p1)] = s0_1[k];
            new_state[1ul * 2304ul + ulong(p0)] = s1_0[k]; new_state[1ul * 2304ul + ulong(p1)] = s1_1[k];
            new_state[2ul * 2304ul + ulong(p0)] = s2_0[k]; new_state[2ul * 2304ul + ulong(p1)] = s2_1[k];
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_fused_top8_inv2304_sc_h{int(save_hist)}",
        input_names=inputs,
        output_names=outputs,
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_top8_inv2304_sconv_res(
    dn_rot: mx.array,
    weights: mx.array,
    signs: mx.array,
    state: mx.array,
    conv_w: mx.array,
    residual: mx.array,
    *,
    save_hist: bool = False,
):
    """Fused MoE top-8 weighted combine + inv_mix2304_kron + post_mlp 4-tap short-conv + residual -> bf16."""
    t = int(weights.shape[0])
    u36_t = unitary_small_mx(36, transpose=True)
    k = _get_fused_top8_inv2304_sconv_res_kernel(save_hist)
    inp = [
        dn_rot.reshape(t * 8, 2304).astype(mx.float32),
        weights.reshape(t, 8).astype(mx.float32),
        signs, u36_t,
        state.reshape(3, 2304).astype(mx.float32),
        conv_w.reshape(2304, 4).astype(mx.float32),
        residual.reshape(t, 2304).astype(mx.float32),
    ]
    out_shapes = [(t, 2304), (3, 2304)]
    out_dtypes = [mx.bfloat16, mx.float32]
    if save_hist:
        out_shapes.append((3 + t, 2304))
        out_dtypes.append(mx.float32)
    res = k(
        inputs=inp,
        grid=(192, 1, 1),
        threadgroup=(192, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if save_hist:
        return res[0], res[1], res[2]
    return res[0], res[1], None


# ---------------------------------------------------------------------------
# 8. Fused Full-Vocab Softcap + Argmax + Top-1 Probability (4-Bit DSpark)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_vocab_softcap_argmax_stage1_kernel():
    """64-TG online-softmax + argmax reduction over V=200,058 after `30 * tanh((base + dyn)/30)`."""
    src = r"""
        const uint tg = threadgroup_position_in_grid.x;    // 0..63
        const uint tid = thread_position_in_threadgroup.x; // 0..255 (8 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint V = uint(base_row_shape[0]);

        float m = -1e30f;
        uint idx = 0u;
        float s = 0.0f;

        const uint stride = 64u * 256u;
        for (uint i = tg * 256u + tid; i < V; i += stride) {
            float z = 30.0f * metal::tanh((base_row[i] + dyn_row[i]) * (1.0f / 30.0f));
            if (z > m) {
                s = s * metal::exp(m - z) + 1.0f;
                m = z;
                idx = i;
            } else {
                s += metal::exp(z - m);
            }
        }

        // SIMD-group reduction
        float sg_m = metal::simd_max(m);
        float sg_s = metal::simd_sum(s * metal::exp(m - sg_m));
        uint cand = (m == sg_m) ? idx : 0xFFFFFFFFu;
        uint sg_idx = metal::simd_min(cand);

        threadgroup float sm_m[8];
        threadgroup float sm_s[8];
        threadgroup uint  sm_i[8];
        if (lane == 0u) { sm_m[sg] = sg_m; sm_s[sg] = sg_s; sm_i[sg] = sg_idx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float tm = sm_m[0];
            uint ti = sm_i[0];
            for (uint k = 1u; k < 8u; ++k) {
                if (sm_m[k] > tm || (sm_m[k] == tm && sm_i[k] < ti)) {
                    tm = sm_m[k]; ti = sm_i[k];
                }
            }
            float ts = 0.0f;
            for (uint k = 0u; k < 8u; ++k) ts += sm_s[k] * metal::exp(sm_m[k] - tm);
            part_max[tg] = tm;
            part_sum[tg] = ts;
            part_idx[tg] = ti;
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_vocab_softcap_argmax_s1",
        input_names=["base_row", "dyn_row"],
        output_names=["part_max", "part_sum", "part_idx"],
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_vocab_softcap_argmax_stage2_kernel():
    src = r"""
        const uint tid = thread_position_in_threadgroup.x; // 0..63
        if (tid != 0u) return;
        float gm = part_max[0];
        uint gi = part_idx[0];
        for (uint k = 1u; k < 64u; ++k) {
            if (part_max[k] > gm || (part_max[k] == gm && part_idx[k] < gi)) {
                gm = part_max[k]; gi = part_idx[k];
            }
        }
        float gs = 0.0f;
        for (uint k = 0u; k < 64u; ++k) {
            gs += part_sum[k] * metal::exp(part_max[k] - gm);
        }
        out_idx[0] = gi;
        out_prob[0] = 1.0f / gs;
    """
    return mx.fast.metal_kernel(
        name="coastline_vocab_softcap_argmax_s2",
        input_names=["part_max", "part_sum", "part_idx"],
        output_names=["out_idx", "out_prob"],
        source=src,
        ensure_row_contiguous=True,
    )


def fused_vocab_softcap_argmax_prob(base_row: mx.array, dyn_row: mx.array) -> Tuple[mx.array, mx.array]:
    """Fused full-vocab `30*tanh((base+dyn)/30)` -> `(argmax_id [], top1_prob [])` in 2 tiny launches."""
    s1 = _get_vocab_softcap_argmax_stage1_kernel()
    s2 = _get_vocab_softcap_argmax_stage2_kernel()
    pm, ps, pi = s1(
        inputs=[base_row.reshape(-1).astype(mx.float32), dyn_row.reshape(-1).astype(mx.float32)],
        grid=(64 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(64,), (64,), (64,)],
        output_dtypes=[mx.float32, mx.float32, mx.uint32],
    )
    oi, op = s2(
        inputs=[pm, ps, pi],
        grid=(64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1,), (1,)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    return oi[0], op[0]


# ---------------------------------------------------------------------------
# 9. Exact Row-Uniform 48-Query Pass Message AttnRes (0.0 B=1..6 Parity!)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_fused_pass_messages_kernel():
    """1-TG (288 threads = 9 SGs) per `(q_idx=0..47, t=0..T-1)` -> 100% B=1..6 bit-exact!"""
    src = f"""
        const uint q_idx = threadgroup_position_in_grid.x; // 0..47
        const uint t_idx = threadgroup_position_in_grid.y; // 0..T-1
        const uint tid = thread_position_in_threadgroup.x; // 0..287 (9 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint blk_off = sg * 256u;
        const uint n_s = uint(states_shape[0]);
        const uint b_tot = uint(states_shape[1]);

        threadgroup float smem[18];
        float q[8];
        ulong q_base = ulong(q_idx) * 2304ul;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            q[i] = msg_q[q_base + ulong(pos)];
        }}

        float logits[8];
        float inv_r[8];
        float max_l = -1e30f;
        for (uint k = 0u; k < n_s; ++k) {{
            ulong soff = (ulong(k) * ulong(b_tot) + ulong(t_idx)) * 2304ul;
            float sq = 0.0f, dt = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint pos = blk_off + i * 32u + lane;
                float sv = states[soff + ulong(pos)];
                sq = metal::fma(sv, sv, sq);
                dt = metal::fma(sv, q[i], dt);
            }}
            sq = metal::simd_sum(sq);
            dt = metal::simd_sum(dt);
            if (lane == 0u) {{ smem[sg] = sq; smem[9u + sg] = dt; }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_sq = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7] + smem[8];
            float tot_dt = smem[9] + smem[10] + smem[11] + smem[12] + smem[13] + smem[14] + smem[15] + smem[16] + smem[17];
            float ir = metal::rsqrt(tot_sq / 2304.0f + 1e-6f);
            inv_r[k] = ir;
            float lg = (tot_dt * ir) * {_INV_SQRT_2304:.9g}f;
            logits[k] = lg;
            max_l = max(max_l, lg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        float sum_e = 0.0f;
        for (uint k = 0u; k < n_s; ++k) {{
            logits[k] = metal::exp(logits[k] - max_l);
            sum_e += logits[k];
        }}
        float inv_e = 1.0f / sum_e;
        float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
        for (uint k = 0u; k < n_s; ++k) {{
            float w = (logits[k] * inv_e) * inv_r[k];
            ulong soff = (ulong(k) * ulong(b_tot) + ulong(t_idx)) * 2304ul;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint pos = blk_off + i * 32u + lane;
                acc[i] = metal::fma(w, states[soff + ulong(pos)], acc[i]);
            }}
        }}
        ulong out_base = (ulong(t_idx) * 48ul + ulong(q_idx)) * 2304ul;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            out[out_base + ulong(pos)] = acc[i];
        }}
    """
    return mx.fast.metal_kernel(
        name="coastline_fused_pass_messages_48q",
        input_names=["states", "msg_q"],
        output_names=["out"],
        source=src,
        ensure_row_contiguous=True,
    )


def fused_pass_messages(states: mx.array, message_query: mx.array) -> mx.array:
    """Exact row-uniform 48-query pass-message AttnRes -> `[T, 12, 4, 2304]` fp32 (B=1..6 bit-exact!)."""
    t = int(states.shape[1])
    k = _get_fused_pass_messages_kernel()
    out = k(
        inputs=[states.astype(mx.float32), message_query.reshape(48, 2304).astype(mx.float32)],
        grid=(48 * 288, t, 1),
        threadgroup=(288, 1, 1),
        output_shapes=[(t, 48, 2304)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(t, 12, 4, 2304)


# ---------------------------------------------------------------------------
# 10. Stage 2: 40-Core Row-Parallel MessageGates, On-the-Fly RelPos GQA & 32-TG Router+Dedup
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_fused_attnres_prep_mg_kernel(n_gates: int, shared_query: bool):
    """Prepare `(h_out [B, G, 2304] fp32, hm_bf16 [B, G, 4608] bf16)` for row-parallel MessageGates."""
    q_off_expr = "0ul" if shared_query else "ulong(g_idx) * 2304ul"
    src = f"""
        threadgroup float smem[18];
        const uint g_idx = threadgroup_position_in_grid.x; // 0..G-1
        const uint b_idx = threadgroup_position_in_grid.y; // 0..B-1
        const uint tid = thread_position_in_threadgroup.x; // 0..287 (9 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint blk_off = sg * 256u;
        const uint n_blk = uint(states_shape[0]);
        const uint b_tot = uint(states_shape[1]);

        float q[8];
        const ulong q_base = {q_off_expr};
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            q[i] = query[q_base + ulong(pos)];
        }}

        float logits[8];
        float inv_rms_k[8];
        float max_l = -1e30f;
        for (uint k = 0u; k < n_blk; ++k) {{
            ulong soff = (ulong(k) * ulong(b_tot) + ulong(b_idx)) * 2304ul;
            float sq = 0.0f, dt = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint pos = blk_off + i * 32u + lane;
                float sv = states[soff + ulong(pos)];
                sq = metal::fma(sv, sv, sq);
                dt = metal::fma(sv, q[i], dt);
            }}
            sq = metal::simd_sum(sq);
            dt = metal::simd_sum(dt);
            if (lane == 0u) {{ smem[sg] = sq; smem[9u + sg] = dt; }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_sq = smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7]+smem[8];
            float tot_dt = smem[9]+smem[10]+smem[11]+smem[12]+smem[13]+smem[14]+smem[15]+smem[16]+smem[17];
            float ir = metal::rsqrt(tot_sq / 2304.0f + 1e-6f);
            inv_rms_k[k] = ir;
            float lg = (tot_dt * ir) * {_INV_SQRT_2304:.9g}f;
            logits[k] = lg;
            max_l = max(max_l, lg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        float sum_e = 0.0f;
        for (uint k = 0u; k < n_blk; ++k) {{
            logits[k] = metal::exp(logits[k] - max_l);
            sum_e += logits[k];
        }}
        float inv_e = 1.0f / sum_e;
        float h[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
        for (uint k = 0u; k < n_blk; ++k) {{
            float w = (logits[k] * inv_e) * inv_rms_k[k];
            ulong soff = (ulong(k) * ulong(b_tot) + ulong(b_idx)) * 2304ul;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint pos = blk_off + i * 32u + lane;
                h[i] = metal::fma(w, states[soff + ulong(pos)], h[i]);
            }}
        }}

        ulong m_off = (ulong(b_idx) * {n_gates}ul + ulong(g_idx)) * 2304ul;
        float m[8];
        float h_sq = 0.0f, m_sq = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            float mv = msg[m_off + ulong(pos)];
            m[i] = mv;
            h_sq = metal::fma(h[i], h[i], h_sq);
            m_sq = metal::fma(mv, mv, m_sq);
        }}
        h_sq = metal::simd_sum(h_sq);
        m_sq = metal::simd_sum(m_sq);
        if (lane == 0u) {{ smem[sg] = h_sq; smem[9u + sg] = m_sq; }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_h = smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7]+smem[8];
        float tot_m = smem[9]+smem[10]+smem[11]+smem[12]+smem[13]+smem[14]+smem[15]+smem[16]+smem[17];
        float inv_h = metal::rsqrt(tot_h / 2304.0f + 1e-6f);
        float inv_m = metal::rsqrt(tot_m / 2304.0f + 1e-6f);

        ulong hm_off = (ulong(b_idx) * {n_gates}ul + ulong(g_idx)) * 4608ul;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            h_out[m_off + ulong(pos)] = h[i];
            hm_bf16[hm_off + ulong(pos)] = bfloat16_t(h[i] * inv_h);
            hm_bf16[hm_off + 2304ul + ulong(pos)] = bfloat16_t(m[i] * inv_m);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_ar_prep_mg_g{n_gates}_sq{int(shared_query)}",
        input_names=["states", "query", "msg"],
        output_names=["h_out", "hm_bf16"],
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_fused_msggate_down_nway_kernel(b_const: int, n_gates: int):
    """Row-parallel MessageGate down_proj (`n_gates * 16` TGs x 4 SGs = 1 SG/row, 40-core saturation)."""
    inits = "\n".join(f"float a_{j} = 0.0f;" for j in range(b_const))
    ptrs = "\n".join(
        f"const device bfloat16_t* x{j} = hm_bf16 + (ulong({j}) * {n_gates}ul + ulong(g_idx)) * 4608ul;"
        for j in range(b_const)
    )
    fmas = "\n".join(
        f"""{{
            const device bfloat16_t* xp = x{j} + c;
            a_{j} = metal::fma(w0, float(xp[0]), a_{j});
            a_{j} = metal::fma(w1, float(xp[1]), a_{j});
            a_{j} = metal::fma(w2, float(xp[2]), a_{j});
            a_{j} = metal::fma(w3, float(xp[3]), a_{j});
        }}"""
        for j in range(b_const)
    )
    writes = "\n".join(
        f"""{{
            float dot = metal::simd_sum(a_{j});
            if (lane == 0u) z_out[(ulong({j}) * {n_gates}ul + ulong(g_idx)) * 64ul + ulong(r_idx)] = bfloat16_t(dot);
        }}"""
        for j in range(b_const)
    )
    src = f"""
        const uint tid = thread_position_in_threadgroup.x; // 0..127 (4 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint row = threadgroup_position_in_grid.x * 4u + sg; // 0 .. n_gates*64 - 1
        if (row >= {n_gates * 64}u) return;
        const uint g_idx = row >> 6;
        const uint r_idx = row & 63u;
        const device bfloat16_t* wr = down_w + ulong(row) * 4608ul;
        {inits}
        {ptrs}
        for (uint c = lane * 4u; c < 4608u; c += 128u) {{
            float w0 = float(wr[c]);
            float w1 = float(wr[c + 1u]);
            float w2 = float(wr[c + 2u]);
            float w3 = float(wr[c + 3u]);
            {fmas}
        }}
        {writes}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_mg_down_g{n_gates}_b{b_const}",
        input_names=["hm_bf16", "down_w"],
        output_names=["z_out"],
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_fused_msggate_up_nway_kernel(b_const: int, n_gates: int):
    """Row-parallel MessageGate forget/gain up_proj (`n_gates * 36` TGs x 4 SGs, 16 rows/SG, half-warp 256-B coalesced!)."""
    z_loads = "\n".join(
        f"float z{j}_0 = float(tg_z[{j} * 64 + z_off]), z{j}_1 = float(tg_z[{j} * 64 + z_off + 1u]), "
        f"z{j}_2 = float(tg_z[{j} * 64 + z_off + 2u]), z{j}_3 = float(tg_z[{j} * 64 + z_off + 3u]);"
        for j in range(b_const)
    )
    dot_body = []
    for j in range(b_const):
        dot_body.append(f"""{{
            float d = metal::fma(w0, z{j}_0, metal::fma(w1, z{j}_1, metal::fma(w2, z{j}_2, w3 * z{j}_3)));
            d += metal::simd_shuffle_xor(d, ushort(1));
            d += metal::simd_shuffle_xor(d, ushort(2));
            d += metal::simd_shuffle_xor(d, ushort(4));
            d += metal::simd_shuffle_xor(d, ushort(8));
            float ga = metal::simd_shuffle(d, ushort(16));
            if (lane == 0u) {{
                ulong off = (ulong({j}) * {n_gates}ul + ulong(g_idx)) * 2304ul + ulong(ch);
                y_out[off] = (1.0f - metal::tanh(d)) * h_in[off] + metal::tanh(ga) * msg_in[off];
            }}
        }}""")
    src = f"""
        const uint tgx = threadgroup_position_in_grid.x; // 0 .. n_gates*36 - 1
        const uint g_idx = tgx / 36u;
        const uint local_tg = tgx - g_idx * 36u;
        const uint tid = thread_position_in_threadgroup.x; // 0..127 (4 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;

        // Cache z[0..B-1, g_idx, 0..63] in TG SRAM (<= 1.8 KB)
        threadgroup bfloat16_t tg_z[{b_const} * 64];
        for (uint i = tid; i < {b_const * 64}u; i += 128u) {{
            uint b = i >> 6;
            uint r = i & 63u;
            tg_z[i] = z_in[(ulong(b) * {n_gates}ul + ulong(g_idx)) * 64ul + ulong(r)];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // lane 0..15 -> forget[0..63] (4 bf16/lane), lane 16..31 -> gain[0..63] (4 bf16/lane)
        const uint z_off = (lane & 15u) * 4u;
        const uint w_col = lane * 4u;
        {z_loads}

        const uint ch_base = (local_tg * 4u + sg) * 16u;
        const device bfloat16_t* wg_base = fg_w + (ulong(g_idx) * 2304ul + ulong(ch_base)) * 128ul + ulong(w_col);
        for (uint k = 0u; k < 16u; ++k) {{
            uint ch = ch_base + k;
            const device bfloat16_t* wp = wg_base + ulong(k) * 128ul;
            float w0 = float(wp[0]);
            float w1 = float(wp[1]);
            float w2 = float(wp[2]);
            float w3 = float(wp[3]);
            {"".join(dot_body)}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_mg_up_g{n_gates}_b{b_const}",
        input_names=["h_in", "msg_in", "z_in", "fg_w"],
        output_names=["y_out"],
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_fused_norm_mix2304_nway_kernel(n_gates: int, shared_norm_w: bool):
    """RMSNorm + BF16 snap + perm + signs + 9xB_256 for `n_gates` gated streams in 1 launch."""
    nw_off_expr = "0ul" if shared_norm_w else "ulong(g_idx) * 2304ul"
    src = f"""
        threadgroup float smem[9];
        threadgroup float tg_buf[2304];
        const uint g_idx = threadgroup_position_in_grid.x; // 0..G-1
        const uint b_idx = threadgroup_position_in_grid.y; // 0..B-1
        const uint tid = thread_position_in_threadgroup.x; // 0..287 (9 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint blk_off = sg * 256u;
        const ulong off = (ulong(b_idx) * {n_gates}ul + ulong(g_idx)) * 2304ul;
        const ulong nw_base = {nw_off_expr};

        float v[8];
        float nsq = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            float x = y_in[off + ulong(pos)];
            v[i] = x;
            nsq = metal::fma(x, x, nsq);
        }}
        nsq = metal::simd_sum(nsq);
        if (lane == 0u) smem[sg] = nsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7]+smem[8];
        float inv_n = metal::rsqrt(tot / 2304.0f + 1e-6f);

        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            bfloat16_t bv = bfloat16_t(v[i] * inv_n * float(norm_w[nw_base + ulong(pos)]));
            out_raw[off + ulong(pos)] = bv;
            tg_buf[pos] = float(bv);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mv[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            mv[i] = tg_buf[uint(perm[pos])] * signs[pos];
        }}
        bfly_256_simd(mv, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            out_mix[off + ulong(pos)] = mv[i];
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_norm_mix2304_g{n_gates}_snw{int(shared_norm_w)}",
        input_names=["y_in", "norm_w", "perm", "signs"],
        output_names=["out_raw", "out_mix"],
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_attnres_rowpar_msggate_norm_mix2304(
    states: mx.array,     # [n_blk, B, 2304]
    query: mx.array,      # [2304] if shared_query else [G, 2304]
    msgs: mx.array,       # [B, G, 2304] fp32
    down_w: mx.array,     # [G*64, 4608] bf16
    fg_w: mx.array,       # [G, 2304, 128] bf16
    norm_w: mx.array,     # [2304] if shared_norm_w else [G, 2304] bf16
    perm: mx.array,       # [2304] int16
    signs: mx.array,      # [2304] fp32
    *,
    n_gates: int,
    shared_query: bool,
    shared_norm_w: bool,
) -> Tuple[mx.array, mx.array]:
    """40-core row-parallel BlockAttnRes + MessageGate + RMSNorm + Mix2304 for `B = 1..7`, `G in {1, 3}`."""
    b = int(states.shape[1])
    k_prep = _get_fused_attnres_prep_mg_kernel(n_gates, shared_query)
    h_out, hm_bf16 = k_prep(
        inputs=[states.astype(mx.float32), query.astype(mx.float32), msgs.astype(mx.float32)],
        grid=(n_gates * 288, b, 1),
        threadgroup=(288, 1, 1),
        output_shapes=[(b, n_gates, 2304), (b, n_gates, 4608)],
        output_dtypes=[mx.float32, mx.bfloat16],
    )
    k_dn = _get_fused_msggate_down_nway_kernel(b, n_gates)
    z_bf16 = k_dn(
        inputs=[hm_bf16, down_w],
        grid=(n_gates * 16 * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, n_gates, 64)],
        output_dtypes=[mx.bfloat16],
    )[0]
    k_up = _get_fused_msggate_up_nway_kernel(b, n_gates)
    y_gated = k_up(
        inputs=[h_out, msgs.astype(mx.float32), z_bf16, fg_w],
        grid=(n_gates * 36 * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, n_gates, 2304)],
        output_dtypes=[mx.float32],
    )[0]
    k_nm = _get_fused_norm_mix2304_nway_kernel(n_gates, shared_norm_w)
    out_raw, out_mix = k_nm(
        inputs=[y_gated, norm_w, perm, signs],
        grid=(n_gates * 288, b, 1),
        threadgroup=(288, 1, 1),
        output_shapes=[(b, n_gates, 2304), (b, n_gates, 2304)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return out_raw, out_mix


# On-the-fly `dot16` relative position bias inside `gqa_online_decode` (0 `[B,24,1024]` DRAM writes!)
@functools.lru_cache(maxsize=None)
def _get_gqa_online_softmax_rel_kernel(is_ring: bool, apply_log_scale: bool):
    phys_idx = "(oldest + ki) & 1023" if is_ring else "ki"
    ls_code = r"""
        if (lane < 16u) {
            float pos_f = float(q_abs) + 1.0f;
            float tau = 1.0f + 0.1f * metal::log(max(pos_f * (1.0f / 8192.0f), 1.0f));
            r_val = float(bfloat16_t(r_val * tau));
        }
    """ if apply_log_scale else ""
    src = f"""
        const uint head = threadgroup_position_in_grid.x; // 0..23
        const uint t_idx = threadgroup_position_in_grid.y; // 0..T-1
        const uint lane = thread_index_in_simdgroup;       // 0..31
        const uint kv_head = head / 3u;                    // 0..7

        const int n_valid = meta[0];
        const int oldest = meta[1];
        const int q_abs = meta[2] + int(t_idx);
        const int k_start_abs = meta[3];
        const int max_ki = min(n_valid, q_abs - k_start_abs + 1);

        // Compute L2-clipped (+ optional log-scaled) r_h[16] in lanes 0..15 (10 cycles!)
        float r_val = 0.0f;
        if (lane < 16u) {{
            r_val = float(r_raw[(ulong(t_idx) * 24ul + ulong(head)) * 16ul + ulong(lane)])
                    * rel_scale[ulong(head) * 16ul + ulong(lane)];
        }}
        float r_sq = metal::simd_sum(r_val * r_val);
        float r_fac = min(8.0f / (metal::sqrt(r_sq) + 1e-6f), 1.0f);
        if (lane < 16u) {{
            r_val = float(bfloat16_t(r_val * r_fac));
        }}
        {ls_code}

        const ulong q_off = (ulong(t_idx) * 24ul + ulong(head)) * 128ul;
        const float scale = 0.08838834764831845f; // 1 / sqrt(128)
        float q0 = float(q[q_off + lane])       * scale;
        float q1 = float(q[q_off + lane + 32u]) * scale;
        float q2 = float(q[q_off + lane + 64u]) * scale;
        float q3 = float(q[q_off + lane + 96u]) * scale;

        float m_max = sinks[ulong(t_idx) * 24ul + ulong(head)];
        float l_sum = 1.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        for (int ki = 0; ki < max_ki; ++ki) {{
            int dist = q_abs - (k_start_abs + ki);
            if ({'dist >= 1024' if is_ring else 'false'}) continue;
            int phys = {phys_idx};
            ulong kv_off = (ulong(phys) * 8ul + ulong(kv_head)) * 128ul;
            float k0 = float(k_cache[kv_off + lane]);
            float k1 = float(k_cache[kv_off + lane + 32u]);
            float k2 = float(k_cache[kv_off + lane + 64u]);
            float k3 = float(k_cache[kv_off + lane + 96u]);

            float prod = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
            if (dist >= 0 && dist < 1024 && lane < 16u) {{
                prod = metal::fma(r_val, rel_proj_t[ulong(dist) * 16ul + ulong(lane)], prod);
            }}
            float dot = metal::simd_sum(prod);

            float new_m = max(m_max, dot);
            float alpha = metal::exp(m_max - new_m);
            float p = metal::exp(dot - new_m);
            l_sum = l_sum * alpha + p;
            o0 = metal::fma(p, float(v_cache[kv_off + lane]),       o0 * alpha);
            o1 = metal::fma(p, float(v_cache[kv_off + lane + 32u]), o1 * alpha);
            o2 = metal::fma(p, float(v_cache[kv_off + lane + 64u]), o2 * alpha);
            o3 = metal::fma(p, float(v_cache[kv_off + lane + 96u]), o3 * alpha);
            m_max = new_m;
        }}

        float inv_l = 1.0f / l_sum;
        ulong g_off = ulong(t_idx) * 3072ul + ulong(head) * 128ul;
        float g0 = 1.0f / (1.0f + metal::exp(-float(gate[g_off + lane])));
        float g1 = 1.0f / (1.0f + metal::exp(-float(gate[g_off + lane + 32u])));
        float g2 = 1.0f / (1.0f + metal::exp(-float(gate[g_off + lane + 64u])));
        float g3 = 1.0f / (1.0f + metal::exp(-float(gate[g_off + lane + 96u])));

        out[g_off + lane]       = float(bfloat16_t(float(bfloat16_t(o0 * inv_l)) * g0));
        out[g_off + lane + 32u] = float(bfloat16_t(float(bfloat16_t(o1 * inv_l)) * g1));
        out[g_off + lane + 64u] = float(bfloat16_t(float(bfloat16_t(o2 * inv_l)) * g2));
        out[g_off + lane + 96u] = float(bfloat16_t(float(bfloat16_t(o3 * inv_l)) * g3));
    """
    return mx.fast.metal_kernel(
        name=f"coastline_gqa_online_rel_bf16_ring{int(is_ring)}_ls{int(apply_log_scale)}",
        input_names=["q", "k_cache", "v_cache", "r_raw", "rel_scale", "rel_proj_t", "sinks", "gate", "meta"],
        output_names=["out"],
        source=src,
        ensure_row_contiguous=True,
    )


_GQA_SPLITK_BS = 256
_GQA_SPLITK_SG = 8


def _gqa_shared_kv_body(is_ring: bool, apply_log_scale: bool, single_block: bool) -> str:
    """Shared-KV (G=3 Q-heads per KV-head) + Split-K (BS=256, SG=8) GQA body with on-the-fly dot16 rel bias."""
    phys_idx = "(oldest + ki) & 1023" if is_ring else "ki"
    dist_check = "if (dist >= 1024) continue;" if is_ring else ""
    ls_code = r"""
        if (lane < 16u) {
            float pos_f = float(q_abs) + 1.0f;
            float tau = 1.0f + 0.1f * metal::log(max(pos_f * (1.0f / 8192.0f), 1.0f));
            r0 = float(bfloat16_t(r0 * tau));
            r1 = float(bfloat16_t(r1 * tau));
            r2 = float(bfloat16_t(r2 * tau));
        }
    """ if apply_log_scale else ""
    if single_block:
        blk_hdr = """
        const uint kv_head = threadgroup_position_in_grid.x; // 0..7
        const uint t_idx = threadgroup_position_in_grid.y;   // 0..T-1
        const int start = 0;
        """
        epilogue = f"""
        for (uint c = tid; c < 384u; c += {_GQA_SPLITK_SG * 32}u) {{
            const uint gh = c >> 7;
            const uint d = c & 127u;
            float M0 = -1e30f;
            for (uint s = 0u; s < {_GQA_SPLITK_SG}u; ++s) M0 = max(M0, tm[s][gh]);
            float L0 = 0.0f, A0 = 0.0f;
            for (uint s = 0u; s < {_GQA_SPLITK_SG}u; ++s) {{
                float w = metal::exp(tm[s][gh] - M0);
                L0 += tl[s][gh] * w;
                A0 += ta[s][gh][d] * w;
            }}
            const uint head = h0 + gh;
            const float sink = sinks[ulong(t_idx) * 24ul + ulong(head)];
            const float M = max(sink, M0);
            const float w0 = metal::exp(M0 - M);
            const float L = metal::exp(sink - M) + L0 * w0;
            const float A = A0 * w0;
            const ulong g_off = ulong(t_idx) * 3072ul + ulong(head) * 128ul + ulong(d);
            const float g = 1.0f / (1.0f + metal::exp(-float(gate[g_off])));
            out[g_off] = float(bfloat16_t(float(bfloat16_t(A / L)) * g));
        }}
        """
    else:
        blk_hdr = f"""
        const uint blk = threadgroup_position_in_grid.x;
        const uint kv_head = threadgroup_position_in_grid.y; // 0..7
        const uint t_idx = threadgroup_position_in_grid.z;   // 0..T-1
        const int start = int(blk) * {_GQA_SPLITK_BS};
        """
        epilogue = f"""
        const uint nblocks = threadgroups_per_grid.x;
        for (uint c = tid; c < 384u; c += {_GQA_SPLITK_SG * 32}u) {{
            const uint gh = c >> 7;
            const uint d = c & 127u;
            float M = -1e30f;
            for (uint s = 0u; s < {_GQA_SPLITK_SG}u; ++s) M = max(M, tm[s][gh]);
            float L = 0.0f, A = 0.0f;
            for (uint s = 0u; s < {_GQA_SPLITK_SG}u; ++s) {{
                float w = metal::exp(tm[s][gh] - M);
                L += tl[s][gh] * w;
                A += ta[s][gh][d] * w;
            }}
            const ulong row = (ulong(t_idx) * ulong(nblocks) + ulong(blk)) * 24ul + ulong(h0 + gh);
            part_acc[row * 128ul + ulong(d)] = A;
            if (d == 0u) {{
                part_max[row] = M;
                part_sum[row] = L;
            }}
        }}
        """
    return f"""
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = thread_position_in_threadgroup.x;

        const int n_valid = meta[0];
        const int oldest = meta[1];
        const int k_start_abs = meta[3];
        {blk_hdr}
        const int q_abs = meta[2] + int(t_idx);
        const int max_ki = min(n_valid, q_abs - k_start_abs + 1);
        const int end = {"max_ki" if single_block else f"min(start + {_GQA_SPLITK_BS}, max_ki)"};
        const uint h0 = kv_head * 3u;

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
        if (lane < 16u) {{
            ulong r_base = (ulong(t_idx) * 24ul + ulong(h0)) * 16ul + ulong(lane);
            ulong s_base = ulong(h0) * 16ul + ulong(lane);
            r0 = float(r_raw[r_base])        * rel_scale[s_base];
            r1 = float(r_raw[r_base + 16ul]) * rel_scale[s_base + 16ul];
            r2 = float(r_raw[r_base + 32ul]) * rel_scale[s_base + 32ul];
        }}
        float f0 = min(8.0f / (metal::sqrt(metal::simd_sum(r0 * r0)) + 1e-6f), 1.0f);
        float f1 = min(8.0f / (metal::sqrt(metal::simd_sum(r1 * r1)) + 1e-6f), 1.0f);
        float f2 = min(8.0f / (metal::sqrt(metal::simd_sum(r2 * r2)) + 1e-6f), 1.0f);
        if (lane < 16u) {{
            r0 = float(bfloat16_t(r0 * f0));
            r1 = float(bfloat16_t(r1 * f1));
            r2 = float(bfloat16_t(r2 * f2));
        }}
        {ls_code}

        const float scale = 0.08838834764831845f;
        const ulong q_base = (ulong(t_idx) * 24ul + ulong(h0)) * 128ul;
        float q0_0 = float(q[q_base + lane])        * scale, q0_1 = float(q[q_base + lane + 32u])  * scale,
              q0_2 = float(q[q_base + lane + 64u])  * scale, q0_3 = float(q[q_base + lane + 96u])  * scale;
        float q1_0 = float(q[q_base + 128ul + lane])       * scale, q1_1 = float(q[q_base + 128ul + lane + 32u]) * scale,
              q1_2 = float(q[q_base + 128ul + lane + 64u]) * scale, q1_3 = float(q[q_base + 128ul + lane + 96u]) * scale;
        float q2_0 = float(q[q_base + 256ul + lane])       * scale, q2_1 = float(q[q_base + 256ul + lane + 32u]) * scale,
              q2_2 = float(q[q_base + 256ul + lane + 64u]) * scale, q2_3 = float(q[q_base + 256ul + lane + 96u]) * scale;

        float m0 = -1e30f, l0 = 0.0f, o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
        float m1 = -1e30f, l1 = 0.0f, o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;
        float m2 = -1e30f, l2 = 0.0f, o2_0 = 0.0f, o2_1 = 0.0f, o2_2 = 0.0f, o2_3 = 0.0f;

        for (int ki = start + int(sg); ki < end; ki += {_GQA_SPLITK_SG}) {{
            int dist = q_abs - (k_start_abs + ki);
            {dist_check}
            int phys = {phys_idx};
            ulong kv_off = (ulong(phys) * 8ul + ulong(kv_head)) * 128ul;
            float k0 = float(k_cache[kv_off + lane]);
            float k1 = float(k_cache[kv_off + lane + 32u]);
            float k2 = float(k_cache[kv_off + lane + 64u]);
            float k3 = float(k_cache[kv_off + lane + 96u]);

            float p0 = q0_0 * k0 + q0_1 * k1 + q0_2 * k2 + q0_3 * k3;
            float p1 = q1_0 * k0 + q1_1 * k1 + q1_2 * k2 + q1_3 * k3;
            float p2 = q2_0 * k0 + q2_1 * k1 + q2_2 * k2 + q2_3 * k3;
            if (dist >= 0 && dist < 1024 && lane < 16u) {{
                float rp = rel_proj_t[ulong(dist) * 16ul + ulong(lane)];
                p0 = metal::fma(r0, rp, p0);
                p1 = metal::fma(r1, rp, p1);
                p2 = metal::fma(r2, rp, p2);
            }}
            float s0 = metal::simd_sum(p0);
            float s1 = metal::simd_sum(p1);
            float s2 = metal::simd_sum(p2);

            float v0 = float(v_cache[kv_off + lane]);
            float v1 = float(v_cache[kv_off + lane + 32u]);
            float v2 = float(v_cache[kv_off + lane + 64u]);
            float v3 = float(v_cache[kv_off + lane + 96u]);

            float nm0 = max(m0, s0), a0 = metal::exp(m0 - nm0), w0 = metal::exp(s0 - nm0);
            l0 = l0 * a0 + w0;
            o0_0 = metal::fma(w0, v0, o0_0 * a0); o0_1 = metal::fma(w0, v1, o0_1 * a0);
            o0_2 = metal::fma(w0, v2, o0_2 * a0); o0_3 = metal::fma(w0, v3, o0_3 * a0);
            m0 = nm0;

            float nm1 = max(m1, s1), a1 = metal::exp(m1 - nm1), w1 = metal::exp(s1 - nm1);
            l1 = l1 * a1 + w1;
            o1_0 = metal::fma(w1, v0, o1_0 * a1); o1_1 = metal::fma(w1, v1, o1_1 * a1);
            o1_2 = metal::fma(w1, v2, o1_2 * a1); o1_3 = metal::fma(w1, v3, o1_3 * a1);
            m1 = nm1;

            float nm2 = max(m2, s2), a2 = metal::exp(m2 - nm2), w2 = metal::exp(s2 - nm2);
            l2 = l2 * a2 + w2;
            o2_0 = metal::fma(w2, v0, o2_0 * a2); o2_1 = metal::fma(w2, v1, o2_1 * a2);
            o2_2 = metal::fma(w2, v2, o2_2 * a2); o2_3 = metal::fma(w2, v3, o2_3 * a2);
            m2 = nm2;
        }}

        threadgroup float tm[{_GQA_SPLITK_SG}][3];
        threadgroup float tl[{_GQA_SPLITK_SG}][3];
        threadgroup float ta[{_GQA_SPLITK_SG}][3][128];
        if (lane == 0u) {{
            tm[sg][0] = m0; tm[sg][1] = m1; tm[sg][2] = m2;
            tl[sg][0] = l0; tl[sg][1] = l1; tl[sg][2] = l2;
        }}
        ta[sg][0][lane] = o0_0; ta[sg][0][lane + 32u] = o0_1; ta[sg][0][lane + 64u] = o0_2; ta[sg][0][lane + 96u] = o0_3;
        ta[sg][1][lane] = o1_0; ta[sg][1][lane + 32u] = o1_1; ta[sg][1][lane + 64u] = o1_2; ta[sg][1][lane + 96u] = o1_3;
        ta[sg][2][lane] = o2_0; ta[sg][2][lane + 32u] = o2_1; ta[sg][2][lane + 64u] = o2_2; ta[sg][2][lane + 96u] = o2_3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {epilogue}
    """


@functools.lru_cache(maxsize=None)
def _get_gqa_shared_kv_single_kernel(is_ring: bool, apply_log_scale: bool):
    return mx.fast.metal_kernel(
        name=f"coastline_gqa_sharedkv_1l_r{int(is_ring)}_ls{int(apply_log_scale)}",
        input_names=["q", "k_cache", "v_cache", "r_raw", "rel_scale", "rel_proj_t", "sinks", "gate", "meta"],
        output_names=["out"],
        source=_gqa_shared_kv_body(is_ring, apply_log_scale, single_block=True),
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_gqa_shared_kv_splitk_partials_kernel(is_ring: bool, apply_log_scale: bool):
    return mx.fast.metal_kernel(
        name=f"coastline_gqa_sharedkv_sk_p_r{int(is_ring)}_ls{int(apply_log_scale)}",
        input_names=["q", "k_cache", "v_cache", "r_raw", "rel_scale", "rel_proj_t", "meta"],
        output_names=["part_max", "part_sum", "part_acc"],
        source=_gqa_shared_kv_body(is_ring, apply_log_scale, single_block=False),
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_gqa_shared_kv_splitk_combine_kernel():
    src = r"""
        const uint head = threadgroup_position_in_grid.x;  // 0..23
        const uint t_idx = threadgroup_position_in_grid.y; // 0..T-1
        const uint d = thread_position_in_threadgroup.x;   // 0..127
        const uint nblocks = uint(part_max_shape[1]);
        const float sink = sinks[ulong(t_idx) * 24ul + ulong(head)];
        float M = sink;
        for (uint b = 0u; b < nblocks; ++b) {
            ulong row = (ulong(t_idx) * ulong(nblocks) + ulong(b)) * 24ul + ulong(head);
            M = max(M, part_max[row]);
        }
        float L = metal::exp(sink - M);
        float A = 0.0f;
        for (uint b = 0u; b < nblocks; ++b) {
            ulong row = (ulong(t_idx) * ulong(nblocks) + ulong(b)) * 24ul + ulong(head);
            float w = metal::exp(part_max[row] - M);
            L += part_sum[row] * w;
            A += part_acc[row * 128ul + ulong(d)] * w;
        }
        const ulong g_off = ulong(t_idx) * 3072ul + ulong(head) * 128ul + ulong(d);
        const float g = 1.0f / (1.0f + metal::exp(-float(gate[g_off])));
        out[g_off] = float(bfloat16_t(float(bfloat16_t(A / L)) * g));
    """
    return mx.fast.metal_kernel(
        name="coastline_gqa_sharedkv_sk_comb",
        input_names=["part_max", "part_sum", "part_acc", "sinks", "gate"],
        output_names=["out"],
        source=src,
        ensure_row_contiguous=True,
    )


def gqa_online_decode_rel(
    q: mx.array,
    k_cache: mx.array,
    v_cache: mx.array,
    r_raw: mx.array,
    rel_scale: mx.array,
    rel_proj_t: mx.array,
    sinks: mx.array,
    gate: mx.array,
    *,
    is_ring: bool,
    n_valid: int,
    oldest: int,
    q_start_abs: int,
    k_start_abs: int,
    meta_mx: Optional[mx.array] = None,
) -> mx.array:
    """Online-softmax GQA with on-the-fly `dot16` relative bias (zero `[B,24,1024]` DRAM traffic!)."""
    t = int(q.shape[0])
    meta = meta_mx if meta_mx is not None else mx.array([int(n_valid), int(oldest), int(q_start_abs), int(k_start_abs)], dtype=mx.int32)
    if resolve_inkling_opt_flag("COASTLINE_INKLING_G13_GQA"):
        apply_ls = not is_ring
        nt = _GQA_SPLITK_SG * 32
        if int(n_valid) <= _GQA_SPLITK_BS:
            k1 = _get_gqa_shared_kv_single_kernel(is_ring, apply_ls)
            return k1(
                inputs=[q, k_cache, v_cache, r_raw, rel_scale, rel_proj_t, sinks, gate, meta],
                grid=(8 * nt, t, 1),
                threadgroup=(nt, 1, 1),
                output_shapes=[(t, 3072)],
                output_dtypes=[mx.float32],
            )[0]
        nblocks = (int(n_valid) + _GQA_SPLITK_BS - 1) // _GQA_SPLITK_BS
        kp = _get_gqa_shared_kv_splitk_partials_kernel(is_ring, apply_ls)
        pm, ps, pa = kp(
            inputs=[q, k_cache, v_cache, r_raw, rel_scale, rel_proj_t, meta],
            grid=(nblocks * nt, 8, t),
            threadgroup=(nt, 1, 1),
            output_shapes=[(t, nblocks, 24), (t, nblocks, 24), (t, nblocks, 24, 128)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        kc = _get_gqa_shared_kv_splitk_combine_kernel()
        return kc(
            inputs=[pm, ps, pa, sinks, gate],
            grid=(24 * 128, t, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(t, 3072)],
            output_dtypes=[mx.float32],
        )[0]
    k = _get_gqa_online_softmax_rel_kernel(is_ring, apply_log_scale=not is_ring)
    return k(
        inputs=[
            q,
            k_cache,
            v_cache,
            r_raw,
            rel_scale,
            rel_proj_t,
            sinks,
            gate,
            meta,
        ],
        grid=(24 * 32, t, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(t, 3072)],
        output_dtypes=[mx.float32],
    )[0]


def _gqa_ring_virtual_body(window: int, rel_extent: int, single_block: bool) -> str:
    """Multi-query (B=1..7) virtual-append Shared-KV Split-K local ring GQA without mutating the ring."""
    w = int(window)
    r_ext = int(rel_extent)
    is_pow2 = (w > 0) and ((w & (w - 1)) == 0)
    ring_wrap = f"(ring_oldest + delta) & {w - 1}" if is_pow2 else f"(ring_oldest + delta) % {w}"
    if single_block:
        blk_hdr = """
        const uint kv_head = threadgroup_position_in_grid.x; // 0..7
        const uint t_idx = threadgroup_position_in_grid.y;   // 0..B-1
        const int start = 0;
        """
        epilogue = f"""
        for (uint c = tid; c < 384u; c += {_GQA_SPLITK_SG * 32}u) {{
            const uint gh = c >> 7;
            const uint d = c & 127u;
            float M0 = -1e30f;
            for (uint s = 0u; s < {_GQA_SPLITK_SG}u; ++s) M0 = max(M0, tm[s][gh]);
            float L0 = 0.0f, A0 = 0.0f;
            for (uint s = 0u; s < {_GQA_SPLITK_SG}u; ++s) {{
                float w = metal::exp(tm[s][gh] - M0);
                L0 += tl[s][gh] * w;
                A0 += ta[s][gh][d] * w;
            }}
            const uint head = h0 + gh;
            const float sink = sinks[ulong(t_idx) * 24ul + ulong(head)];
            const float M = max(sink, M0);
            const float w0 = metal::exp(M0 - M);
            const float L = metal::exp(sink - M) + L0 * w0;
            const float A = A0 * w0;
            const ulong g_off = ulong(t_idx) * 3072ul + ulong(head) * 128ul + ulong(d);
            const float g = 1.0f / (1.0f + metal::exp(-float(gate[g_off])));
            out[g_off] = float(bfloat16_t(float(bfloat16_t(A / L)) * g));
        }}
        """
    else:
        blk_hdr = f"""
        const uint blk = threadgroup_position_in_grid.x;
        const uint kv_head = threadgroup_position_in_grid.y; // 0..7
        const uint t_idx = threadgroup_position_in_grid.z;   // 0..B-1
        const int start = int(blk) * {_GQA_SPLITK_BS};
        """
        epilogue = f"""
        const uint nblocks = threadgroups_per_grid.x;
        for (uint c = tid; c < 384u; c += {_GQA_SPLITK_SG * 32}u) {{
            const uint gh = c >> 7;
            const uint d = c & 127u;
            float M = -1e30f;
            for (uint s = 0u; s < {_GQA_SPLITK_SG}u; ++s) M = max(M, tm[s][gh]);
            float L = 0.0f, A = 0.0f;
            for (uint s = 0u; s < {_GQA_SPLITK_SG}u; ++s) {{
                float w = metal::exp(tm[s][gh] - M);
                L += tl[s][gh] * w;
                A += ta[s][gh][d] * w;
            }}
            const ulong row = (ulong(t_idx) * ulong(nblocks) + ulong(blk)) * 24ul + ulong(h0 + gh);
            part_acc[row * 128ul + ulong(d)] = A;
            if (d == 0u) {{
                part_max[row] = M;
                part_sum[row] = L;
            }}
        }}
        """
    return f"""
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = thread_position_in_threadgroup.x;

        const int old_offset = meta[0];
        const int old_ring_ptr = meta[1];
        const int ring_valid = min(old_offset, {w});
        const int ring_oldest = (old_offset >= {w}) ? old_ring_ptr : 0;
        const int ring_first_abs = old_offset - ring_valid;

        {blk_hdr}
        const int q_abs = old_offset + int(t_idx);
        const int first_abs = max(0, q_abs - {w - 1});
        const int n_keys = q_abs - first_abs + 1;
        const int end = {"n_keys" if single_block else f"min(start + {_GQA_SPLITK_BS}, n_keys)"};
        const uint h0 = kv_head * 3u;

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
        if (lane < 16u) {{
            ulong r_base = (ulong(t_idx) * 24ul + ulong(h0)) * 16ul + ulong(lane);
            ulong s_base = ulong(h0) * 16ul + ulong(lane);
            r0 = float(r_raw[r_base])        * rel_scale[s_base];
            r1 = float(r_raw[r_base + 16ul]) * rel_scale[s_base + 16ul];
            r2 = float(r_raw[r_base + 32ul]) * rel_scale[s_base + 32ul];
        }}
        float f0 = min(8.0f / (metal::sqrt(metal::simd_sum(r0 * r0)) + 1e-6f), 1.0f);
        float f1 = min(8.0f / (metal::sqrt(metal::simd_sum(r1 * r1)) + 1e-6f), 1.0f);
        float f2 = min(8.0f / (metal::sqrt(metal::simd_sum(r2 * r2)) + 1e-6f), 1.0f);
        if (lane < 16u) {{
            r0 = float(bfloat16_t(r0 * f0));
            r1 = float(bfloat16_t(r1 * f1));
            r2 = float(bfloat16_t(r2 * f2));
        }}

        const float scale = 0.08838834764831845f;
        const ulong q_base = (ulong(t_idx) * 24ul + ulong(h0)) * 128ul;
        float q0_0 = float(q[q_base + lane])        * scale, q0_1 = float(q[q_base + lane + 32u])  * scale,
              q0_2 = float(q[q_base + lane + 64u])  * scale, q0_3 = float(q[q_base + lane + 96u])  * scale;
        float q1_0 = float(q[q_base + 128ul + lane])       * scale, q1_1 = float(q[q_base + 128ul + lane + 32u]) * scale,
              q1_2 = float(q[q_base + 128ul + lane + 64u]) * scale, q1_3 = float(q[q_base + 128ul + lane + 96u]) * scale;
        float q2_0 = float(q[q_base + 256ul + lane])       * scale, q2_1 = float(q[q_base + 256ul + lane + 32u]) * scale,
              q2_2 = float(q[q_base + 256ul + lane + 64u]) * scale, q2_3 = float(q[q_base + 256ul + lane + 96u]) * scale;

        float m0 = -1e30f, l0 = 0.0f, o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
        float m1 = -1e30f, l1 = 0.0f, o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;
        float m2 = -1e30f, l2 = 0.0f, o2_0 = 0.0f, o2_1 = 0.0f, o2_2 = 0.0f, o2_3 = 0.0f;

        for (int ki = start + int(sg); ki < end; ki += {_GQA_SPLITK_SG}) {{
            const int key_abs = first_abs + ki;
            const int dist = q_abs - key_abs;
            const device half* kp;
            const device half* vp;
            if (key_abs < old_offset) {{
                int delta = key_abs - ring_first_abs;
                int phys = {ring_wrap};
                ulong kv_off = (ulong(phys) * 8ul + ulong(kv_head)) * 128ul;
                kp = k_ring + kv_off;
                vp = v_ring + kv_off;
            }} else {{
                int new_idx = key_abs - old_offset;
                ulong kv_off = (ulong(new_idx) * 8ul + ulong(kv_head)) * 128ul;
                kp = k_new + kv_off;
                vp = v_new + kv_off;
            }}
            float k0 = float(kp[lane]);
            float k1 = float(kp[lane + 32u]);
            float k2 = float(kp[lane + 64u]);
            float k3 = float(kp[lane + 96u]);

            float p0 = q0_0 * k0 + q0_1 * k1 + q0_2 * k2 + q0_3 * k3;
            float p1 = q1_0 * k0 + q1_1 * k1 + q1_2 * k2 + q1_3 * k3;
            float p2 = q2_0 * k0 + q2_1 * k1 + q2_2 * k2 + q2_3 * k3;
            if (dist >= 0 && dist < {r_ext} && lane < 16u) {{
                float rp = rel_proj_t[ulong(dist) * 16ul + ulong(lane)];
                p0 = metal::fma(r0, rp, p0);
                p1 = metal::fma(r1, rp, p1);
                p2 = metal::fma(r2, rp, p2);
            }}
            float s0 = metal::simd_sum(p0);
            float s1 = metal::simd_sum(p1);
            float s2 = metal::simd_sum(p2);

            float v0 = float(vp[lane]);
            float v1 = float(vp[lane + 32u]);
            float v2 = float(vp[lane + 64u]);
            float v3 = float(vp[lane + 96u]);

            float nm0 = max(m0, s0), a0 = metal::exp(m0 - nm0), w0 = metal::exp(s0 - nm0);
            l0 = l0 * a0 + w0;
            o0_0 = metal::fma(w0, v0, o0_0 * a0); o0_1 = metal::fma(w0, v1, o0_1 * a0);
            o0_2 = metal::fma(w0, v2, o0_2 * a0); o0_3 = metal::fma(w0, v3, o0_3 * a0);
            m0 = nm0;

            float nm1 = max(m1, s1), a1 = metal::exp(m1 - nm1), w1 = metal::exp(s1 - nm1);
            l1 = l1 * a1 + w1;
            o1_0 = metal::fma(w1, v0, o1_0 * a1); o1_1 = metal::fma(w1, v1, o1_1 * a1);
            o1_2 = metal::fma(w1, v2, o1_2 * a1); o1_3 = metal::fma(w1, v3, o1_3 * a1);
            m1 = nm1;

            float nm2 = max(m2, s2), a2 = metal::exp(m2 - nm2), w2 = metal::exp(s2 - nm2);
            l2 = l2 * a2 + w2;
            o2_0 = metal::fma(w2, v0, o2_0 * a2); o2_1 = metal::fma(w2, v1, o2_1 * a2);
            o2_2 = metal::fma(w2, v2, o2_2 * a2); o2_3 = metal::fma(w2, v3, o2_3 * a2);
            m2 = nm2;
        }}

        threadgroup float tm[{_GQA_SPLITK_SG}][3];
        threadgroup float tl[{_GQA_SPLITK_SG}][3];
        threadgroup float ta[{_GQA_SPLITK_SG}][3][128];
        if (lane == 0u) {{
            tm[sg][0] = m0; tm[sg][1] = m1; tm[sg][2] = m2;
            tl[sg][0] = l0; tl[sg][1] = l1; tl[sg][2] = l2;
        }}
        ta[sg][0][lane] = o0_0; ta[sg][0][lane + 32u] = o0_1; ta[sg][0][lane + 64u] = o0_2; ta[sg][0][lane + 96u] = o0_3;
        ta[sg][1][lane] = o1_0; ta[sg][1][lane + 32u] = o1_1; ta[sg][1][lane + 64u] = o1_2; ta[sg][1][lane + 96u] = o1_3;
        ta[sg][2][lane] = o2_0; ta[sg][2][lane + 32u] = o2_1; ta[sg][2][lane + 64u] = o2_2; ta[sg][2][lane + 96u] = o2_3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {epilogue}
    """


@functools.lru_cache(maxsize=None)
def _get_gqa_ring_virtual_single_kernel(window: int, rel_extent: int):
    return mx.fast.metal_kernel(
        name=f"coastline_gqa_ring_virt_1l_w{window}_r{rel_extent}",
        input_names=["q", "k_ring", "v_ring", "k_new", "v_new", "r_raw", "rel_scale", "rel_proj_t", "sinks", "gate", "meta"],
        output_names=["out"],
        source=_gqa_ring_virtual_body(window, rel_extent, single_block=True),
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_gqa_ring_virtual_splitk_partials_kernel(window: int, rel_extent: int):
    return mx.fast.metal_kernel(
        name=f"coastline_gqa_ring_virt_sk_p_w{window}_r{rel_extent}",
        input_names=["q", "k_ring", "v_ring", "k_new", "v_new", "r_raw", "rel_scale", "rel_proj_t", "meta"],
        output_names=["part_max", "part_sum", "part_acc"],
        source=_gqa_ring_virtual_body(window, rel_extent, single_block=False),
        ensure_row_contiguous=True,
    )


def gqa_online_verify_ring_virtual_rel(
    q: mx.array,
    k_ring: mx.array,
    v_ring: mx.array,
    k_new: mx.array,
    v_new: mx.array,
    r_raw: mx.array,
    rel_scale: mx.array,
    rel_proj_t: mx.array,
    sinks: mx.array,
    gate: mx.array,
    *,
    old_offset: int,
    old_ring_ptr: int,
    window: int = 1024,
    rel_extent: int = 1024,
    meta_mx: Optional[mx.array] = None,
) -> mx.array:
    """Multi-query (1 <= B <= 7) virtual-append local ring GQA over an UNMODIFIED ring + new KV rows.

    Processes all B verification queries in ONE parallel Split-K dispatch, reading `(k_ring, v_ring)`
    for `key_abs < old_offset` and `(k_new, v_new)` for `old_offset <= key_abs <= old_offset + j`,
    preserving exact chronological reduction order with zero ring mutation or backup copies.
    """
    t = int(q.shape[0])
    if t == 0:
        return mx.zeros((0, 3072), dtype=mx.float32)
    w = int(window)
    r_ext = int(rel_extent)
    if w <= 0:
        raise ValueError(f"gqa_online_verify_ring_virtual_rel requires window > 0, got {window}")
    k_r16 = k_ring if k_ring.dtype == mx.float16 else k_ring.astype(mx.float16)
    v_r16 = v_ring if v_ring.dtype == mx.float16 else v_ring.astype(mx.float16)
    k_n16 = k_new if k_new.dtype == mx.float16 else k_new.astype(mx.float16)
    v_n16 = v_new if v_new.dtype == mx.float16 else v_new.astype(mx.float16)
    q_bf16 = q if q.dtype == mx.bfloat16 else q.astype(mx.bfloat16)
    r_bf16 = r_raw if r_raw.dtype == mx.bfloat16 else r_raw.astype(mx.bfloat16)
    g_bf16 = gate if gate.dtype == mx.bfloat16 else gate.astype(mx.bfloat16)
    rs_f32 = rel_scale if rel_scale.dtype == mx.float32 else rel_scale.astype(mx.float32)
    rp_f32 = rel_proj_t if rel_proj_t.dtype == mx.float32 else rel_proj_t.astype(mx.float32)
    sk_f32 = sinks if sinks.dtype == mx.float32 else sinks.astype(mx.float32)
    meta = meta_mx if meta_mx is not None else mx.array([int(old_offset), int(old_ring_ptr)], dtype=mx.int32)
    max_n_keys = min(int(old_offset) + t, w)
    nt = _GQA_SPLITK_SG * 32
    if max_n_keys <= _GQA_SPLITK_BS:
        k1 = _get_gqa_ring_virtual_single_kernel(w, r_ext)
        return k1(
            inputs=[q_bf16, k_r16, v_r16, k_n16, v_n16, r_bf16, rs_f32, rp_f32, sk_f32, g_bf16, meta],
            grid=(8 * nt, t, 1),
            threadgroup=(nt, 1, 1),
            output_shapes=[(t, 3072)],
            output_dtypes=[mx.float32],
        )[0]
    nblocks = (max_n_keys + _GQA_SPLITK_BS - 1) // _GQA_SPLITK_BS
    kp = _get_gqa_ring_virtual_splitk_partials_kernel(w, r_ext)
    pm, ps, pa = kp(
        inputs=[q_bf16, k_r16, v_r16, k_n16, v_n16, r_bf16, rs_f32, rp_f32, meta],
        grid=(nblocks * nt, 8, t),
        threadgroup=(nt, 1, 1),
        output_shapes=[(t, nblocks, 24), (t, nblocks, 24), (t, nblocks, 24, 128)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    kc = _get_gqa_shared_kv_splitk_combine_kernel()
    return kc(
        inputs=[pm, ps, pa, sk_f32, g_bf16],
        grid=(24 * 128, t, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t, 3072)],
        output_dtypes=[mx.float32],
    )[0]


# 32-TG Multi-Row Router GEMV + 1-TG TopK8 & GPU Dedup CSR (`0.000000` B=1..7 exact!)
@functools.lru_cache(maxsize=None)
def _get_router_gemv_32tg_kernel(b_const: int):
    inits = "\n".join(f"float a_{j} = 0.0f;" for j in range(b_const))
    ptrs = "\n".join(f"const device bfloat16_t* x{j} = x + ulong({j}) * 2304ul;" for j in range(b_const))
    fmas = "\n".join(
        f"""{{
            const device bfloat16_t* xp = x{j} + c;
            a_{j} = metal::fma(w0, float(xp[0]), a_{j});
            a_{j} = metal::fma(w1, float(xp[1]), a_{j});
            a_{j} = metal::fma(w2, float(xp[2]), a_{j});
            a_{j} = metal::fma(w3, float(xp[3]), a_{j});
        }}"""
        for j in range(b_const)
    )
    writes = "\n".join(
        f"""{{
            float dot = metal::simd_sum(a_{j});
            if (lane == 0u) scores[ulong({j}) * 128ul + ulong(e)] = dot;
        }}"""
        for j in range(b_const)
    )
    src = f"""
        const uint tid = thread_position_in_threadgroup.x; // 0..127 (4 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint e = threadgroup_position_in_grid.x * 4u + sg; // 0..127
        const device bfloat16_t* wr = gate_w + ulong(e) * 2304ul;
        {inits}
        {ptrs}
        for (uint c = lane * 4u; c < 2304u; c += 128u) {{
            float w0 = float(wr[c]);
            float w1 = float(wr[c + 1u]);
            float w2 = float(wr[c + 2u]);
            float w3 = float(wr[c + 3u]);
            {fmas}
        }}
        {writes}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_router_gemv_32tg_b{b_const}",
        input_names=["x", "gate_w"],
        output_names=["scores"],
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_router_topk8_dedup_kernel(b_const: int, build_dedup: bool):
    if build_dedup:
        dedup_outputs = ["out_idx", "out_w", "uniq_exp", "route_offs", "sorted_rt"]
        dedup_code = f"""
        threadgroup uint tg_cnt[128];
        threadgroup uint tg_rts[128 * 8];
        const uint n_rt = {b_const * 8}u;
        uint cnt = 0u;
        uint my_rts[8];
        for (uint r = 0u; r < n_rt; ++r) {{
            if (tg_idx[r] == tid) {{
                if (cnt < 8u) my_rts[cnt] = r;
                cnt++;
            }}
        }}
        tg_cnt[tid] = cnt;
        for (uint j = 0u; j < min(cnt, 8u); ++j) tg_rts[tid * 8u + j] = my_rts[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {{
            uint u = 0u, pos = 0u;
            route_offs[0] = 0u;
            for (uint e = 0u; e < 128u; ++e) {{
                uint c = tg_cnt[e];
                if (c > 0u) {{
                    uniq_exp[u] = e;
                    for (uint j = 0u; j < c; ++j) sorted_rt[pos++] = tg_rts[e * 8u + j];
                    u++;
                    route_offs[u] = pos;
                }}
            }}
            for (uint k = u; k < n_rt; ++k) {{
                uniq_exp[k] = 0xFFFFFFFFu;
                route_offs[k + 1u] = pos;
            }}
        }}
        """
    else:
        dedup_outputs = ["out_idx", "out_w"]
        dedup_code = ""

    src = f"""
        const uint tid = thread_position_in_threadgroup.x; // 0..127 (1 thread per expert)
        threadgroup float tg_sc[{b_const} * 128];
        threadgroup float tg_bi[{b_const} * 128];
        threadgroup uint tg_idx[{b_const} * 8];
        float gb = gate_b[tid];
        for (uint b = 0u; b < {b_const}u; ++b) {{
            float s = 1.0f / (1.0f + metal::exp(-scores[b * 128u + tid]));
            tg_sc[b * 128u + tid] = s;
            tg_bi[b * 128u + tid] = s + gb;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Threads 0..B-1 each select exact top-8 for their token in parallel!
        if (tid < {b_const}u) {{
            uint b = tid;
            uint top_i[8];
            float top_w[8];
            float w_sum = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {{
                float best_v = -1e30f;
                uint best_j = 0u;
                for (uint j = 0u; j < 128u; ++j) {{
                    float v = tg_bi[b * 128u + j];
                    if (v > best_v) {{ best_v = v; best_j = j; }}
                }}
                tg_bi[b * 128u + best_j] = -1e30f;
                top_i[k] = best_j;
                top_w[k] = tg_sc[b * 128u + best_j];
                w_sum += top_w[k];
            }}
            float inv = 8.0f / (w_sum + 1e-20f);
            for (uint k = 0u; k < 8u; ++k) {{
                tg_idx[b * 8u + k] = top_i[k];
                out_idx[b * 8u + k] = top_i[k];
                out_w[b * 8u + k] = top_w[k] * inv;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {dedup_code}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_router_topk8_dedup_b{b_const}_d{int(build_dedup)}",
        input_names=["scores", "gate_b"],
        output_names=dedup_outputs,
        source=src,
        ensure_row_contiguous=True,
    )


def fused_router_32tg_topk8_dedup(
    x: mx.array,
    gate_w: mx.array,
    gate_b: mx.array,
    *,
    build_dedup: bool,
):
    """32-TG multi-row BF16 router + 1-TG exact top-8 (+ GPU dedup CSR when `build_dedup=True`)."""
    b = int(x.shape[0])
    k_g = _get_router_gemv_32tg_kernel(b)
    scores = k_g(
        inputs=[x, gate_w],
        grid=(32 * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, 128)],
        output_dtypes=[mx.float32],
    )[0]
    k_t = _get_router_topk8_dedup_kernel(b, build_dedup)
    if build_dedup:
        n_rt = b * 8
        idx, rw, ue, ro, srt = k_t(
            inputs=[scores, gate_b],
            grid=(128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(b, 8), (b, 8), (n_rt,), (n_rt + 1,), (n_rt,)],
            output_dtypes=[mx.uint32, mx.float32, mx.uint32, mx.uint32, mx.uint32],
        )
        return idx, rw, ue, ro, srt
    idx, rw = k_t(
        inputs=[scores, gate_b],
        grid=(128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, 8), (b, 8)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    return idx, rw


# ---------------------------------------------------------------------------
# 11. Stage 3: Pipeline Collapse (Zero-Stack AttnRes, Fused QG+KV->FP16, Fused o_epilogue->MLP)
# ---------------------------------------------------------------------------


def _emit_nblk_attnres_body(n_blk: int, query_expr: str, b_idx_expr: str, use_tg_last: bool = False) -> str:
    """Emit zero-stack BlockAttnRes over `n_blk` direct input pointers `s0..s_{n_blk-1}` (or `tg_res` as last)."""
    # Compute logits[k] and inv_rms_k[k] for k = 0..n_blk-1
    lines = [
        f"float q[8];",
        f"const ulong _qb = {query_expr};",
        "MLX_MTL_PRAGMA_UNROLL",
        "for (uint i = 0u; i < 8u; ++i) { uint pos = blk_off + i * 32u + lane; q[i] = query[_qb + ulong(pos)]; }",
        f"float logits[{n_blk}];",
        f"float inv_rms_k[{n_blk}];",
        "float max_l = -1e30f;",
        f"const ulong _boff = ulong({b_idx_expr}) * 2304ul;",
    ]
    for k in range(n_blk):
        if use_tg_last and k == n_blk - 1:
            read_expr = "tg_res[pos]"
        else:
            read_expr = f"float(s{k}[_boff + ulong(pos)])"
        lines.append(f"""{{
            float sq = 0.0f, dt = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint pos = blk_off + i * 32u + lane;
                float sv = {read_expr};
                sq = metal::fma(sv, sv, sq);
                dt = metal::fma(sv, q[i], dt);
            }}
            sq = metal::simd_sum(sq);
            dt = metal::simd_sum(dt);
            if (lane == 0u) {{ smem[sg] = sq; smem[9u + sg] = dt; }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_sq = smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7]+smem[8];
            float tot_dt = smem[9]+smem[10]+smem[11]+smem[12]+smem[13]+smem[14]+smem[15]+smem[16]+smem[17];
            float ir = metal::rsqrt(tot_sq / 2304.0f + 1e-6f);
            inv_rms_k[{k}] = ir;
            float lg = (tot_dt * ir) * {_INV_SQRT_2304:.9g}f;
            logits[{k}] = lg;
            max_l = max(max_l, lg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}""")
    lines.append(f"""
        float sum_e = 0.0f;
        for (uint k = 0u; k < {n_blk}u; ++k) {{ logits[k] = metal::exp(logits[k] - max_l); sum_e += logits[k]; }}
        float inv_e = 1.0f / sum_e;
        float v[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    """)
    for k in range(n_blk):
        if use_tg_last and k == n_blk - 1:
            read_expr = "tg_res[pos]"
        else:
            read_expr = f"float(s{k}[_boff + ulong(pos)])"
        lines.append(f"""{{
            float w = (logits[{k}] * inv_e) * inv_rms_k[{k}];
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint pos = blk_off + i * 32u + lane;
                v[i] = metal::fma(w, {read_expr}, v[i]);
            }}
        }}""")
    return "\n".join(lines)


@functools.lru_cache(maxsize=None)
def _get_zero_stack_attnres_norm_mix_kernel(n_blk: int, n_gates: int, shared_norm_w: bool, with_mix: bool):
    """Zero-stack, zero-cast BlockAttnRes + RMSNorm + optional Mix2304 (`n_blk` direct pointers, `n_gates in {1, 3}`)."""
    inputs = [f"s{k}" for k in range(n_blk)]
    inputs.extend(["query", "norm_w"])
    if with_mix:
        inputs.extend(["perm", "signs"])
    outputs = ["out_raw", "out_mix"] if with_mix else ["out_raw"]
    q_expr = "0ul" if n_gates == 1 else "ulong(g_idx) * 2304ul"
    nw_expr = "0ul" if shared_norm_w else "ulong(g_idx) * 2304ul"
    out_off_expr = "ulong(b_idx) * 2304ul" if n_gates == 1 else "(ulong(b_idx) * 3ul + ulong(g_idx)) * 2304ul"
    ar_body = _emit_nblk_attnres_body(n_blk, q_expr, "b_idx", use_tg_last=False)
    mix_code = r"""
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mv[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            uint pos = blk_off + i * 32u + lane;
            mv[i] = tg_buf[uint(perm[pos])] * signs[pos];
        }
        bfly_256_simd(mv, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            uint pos = blk_off + i * 32u + lane;
            out_mix[out_off + ulong(pos)] = mv[i];
        }
    """ if with_mix else ""
    src = f"""
        threadgroup float smem[18];
        threadgroup float tg_buf[2304];
        const uint g_idx = threadgroup_position_in_grid.x;
        const uint b_idx = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x; // 0..287 (9 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint blk_off = sg * 256u;
        const ulong out_off = {out_off_expr};
        const ulong nw_base = {nw_expr};

        {ar_body}

        float nsq = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) nsq = metal::fma(v[i], v[i], nsq);
        nsq = metal::simd_sum(nsq);
        if (lane == 0u) smem[sg] = nsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_n = smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7]+smem[8];
        float inv_n = metal::rsqrt(tot_n / 2304.0f + 1e-6f);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            bfloat16_t bv = bfloat16_t(v[i] * inv_n * float(norm_w[nw_base + ulong(pos)]));
            out_raw[out_off + ulong(pos)] = bv;
            tg_buf[pos] = float(bv);
        }}
        {mix_code}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_zstack_ar_nb{n_blk}_g{n_gates}_snw{int(shared_norm_w)}_mx{int(with_mix)}",
        input_names=inputs,
        output_names=outputs,
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_attnres_norm_mix2304_nblk(
    state_list,
    query: mx.array,
    norm_w: mx.array,
    *,
    perm: Optional[mx.array] = None,
    signs: Optional[mx.array] = None,
    n_gates: int = 1,
    shared_norm_w: bool = True,
):
    """Zero-stack, zero-cast BlockAttnRes + RMSNorm + optional Mix2304 (1 launch even for 3-gate full attn!)."""
    n_blk = len(state_list)
    b = int(state_list[0].shape[0])
    with_mix = (perm is not None) and (signs is not None)
    k = _get_zero_stack_attnres_norm_mix_kernel(n_blk, n_gates, shared_norm_w, with_mix)
    inps = [*state_list, query, norm_w]
    if with_mix:
        inps.extend([perm, signs])
    shape = (b, 2304) if n_gates == 1 else (b, n_gates, 2304)
    out_shapes = [shape, shape] if with_mix else [shape]
    out_dtypes = [mx.bfloat16, mx.float32] if with_mix else [mx.bfloat16]
    res = k(
        inputs=inps,
        grid=(n_gates * 288, b, 1),
        threadgroup=(288, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    return (res[0], res[1]) if with_mix else (res[0], None)


@functools.lru_cache(maxsize=None)
def _get_zero_stack_ar_prep_mg_kernel(n_blk: int, n_gates: int, shared_query: bool):
    """Zero-stack, zero-cast BlockAttnRes + MessageGate input prep (`h_out`, `hm_bf16`)."""
    inputs = [f"s{k}" for k in range(n_blk)]
    inputs.extend(["query", "msg"])
    q_expr = "0ul" if shared_query else "ulong(g_idx) * 2304ul"
    ar_body = _emit_nblk_attnres_body(n_blk, q_expr, "b_idx", use_tg_last=False)
    src = f"""
        threadgroup float smem[18];
        const uint g_idx = threadgroup_position_in_grid.x;
        const uint b_idx = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x; // 0..287 (9 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint blk_off = sg * 256u;

        {ar_body}

        ulong m_off = (ulong(b_idx) * {n_gates}ul + ulong(g_idx)) * 2304ul;
        float m[8];
        float h_sq = 0.0f, m_sq = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            float mv = msg[m_off + ulong(pos)];
            m[i] = mv;
            h_sq = metal::fma(v[i], v[i], h_sq);
            m_sq = metal::fma(mv, mv, m_sq);
        }}
        h_sq = metal::simd_sum(h_sq);
        m_sq = metal::simd_sum(m_sq);
        if (lane == 0u) {{ smem[sg] = h_sq; smem[9u + sg] = m_sq; }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_h = smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7]+smem[8];
        float tot_m = smem[9]+smem[10]+smem[11]+smem[12]+smem[13]+smem[14]+smem[15]+smem[16]+smem[17];
        float inv_h = metal::rsqrt(tot_h / 2304.0f + 1e-6f);
        float inv_m = metal::rsqrt(tot_m / 2304.0f + 1e-6f);

        ulong hm_off = (ulong(b_idx) * {n_gates}ul + ulong(g_idx)) * 4608ul;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            h_out[m_off + ulong(pos)] = v[i];
            hm_bf16[hm_off + ulong(pos)] = bfloat16_t(v[i] * inv_h);
            hm_bf16[hm_off + 2304ul + ulong(pos)] = bfloat16_t(m[i] * inv_m);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_zstack_ar_prep_mg_nb{n_blk}_g{n_gates}_sq{int(shared_query)}",
        input_names=inputs,
        output_names=["h_out", "hm_bf16"],
        source=src,
        ensure_row_contiguous=True,
    )


def fused_attnres_rowpar_msggate_norm_mix2304_nblk(
    state_list,
    query: mx.array,
    msgs: mx.array,
    down_w: mx.array,
    fg_w: mx.array,
    norm_w: mx.array,
    perm: mx.array,
    signs: mx.array,
    *,
    n_gates: int,
    shared_query: bool,
    shared_norm_w: bool,
) -> Tuple[mx.array, mx.array]:
    """Zero-stack 40-core row-parallel BlockAttnRes + MessageGate + RMSNorm + Mix2304 (`B = 1..7`)."""
    n_blk = len(state_list)
    b = int(state_list[0].shape[0])
    k_prep = _get_zero_stack_ar_prep_mg_kernel(n_blk, n_gates, shared_query)
    h_out, hm_bf16 = k_prep(
        inputs=[*state_list, query, msgs],
        grid=(n_gates * 288, b, 1),
        threadgroup=(288, 1, 1),
        output_shapes=[(b, n_gates, 2304), (b, n_gates, 4608)],
        output_dtypes=[mx.float32, mx.bfloat16],
    )
    k_dn = _get_fused_msggate_down_nway_kernel(b, n_gates)
    z_bf16 = k_dn(
        inputs=[hm_bf16, down_w],
        grid=(n_gates * 16 * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, n_gates, 64)],
        output_dtypes=[mx.bfloat16],
    )[0]
    k_up = _get_fused_msggate_up_nway_kernel(b, n_gates)
    y_gated = k_up(
        inputs=[h_out, msgs, z_bf16, fg_w],
        grid=(n_gates * 36 * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, n_gates, 2304)],
        output_dtypes=[mx.float32],
    )[0]
    k_nm = _get_fused_norm_mix2304_nway_kernel(n_gates, shared_norm_w)
    out_raw, out_mix = k_nm(
        inputs=[y_gated, norm_w, perm, signs],
        grid=(n_gates * 288, b, 1),
        threadgroup=(288, 1, 1),
        output_shapes=[(b, n_gates, 2304), (b, n_gates, 2304)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return out_raw, out_mix


def fused_attnres_matmul_msggate_norm_mix2304_nblk(
    state_list,
    query: mx.array,
    msgs: mx.array,
    down_w: mx.array,
    fg_w: mx.array,
    norm_w: mx.array,
    perm: mx.array,
    signs: mx.array,
    *,
    n_gates: int,
    shared_query: bool,
    shared_norm_w: bool,
) -> Tuple[mx.array, mx.array]:
    """Matrix-unit prefill (`T > 7`) BlockAttnRes + MessageGate + RMSNorm + Mix2304 (~30x faster than scalar loop!)."""
    n_blk = len(state_list)
    t = int(state_list[0].shape[0])
    k_prep = _get_zero_stack_ar_prep_mg_kernel(n_blk, n_gates, shared_query)
    h_out, hm_bf16 = k_prep(
        inputs=[*state_list, query, msgs],
        grid=(n_gates * 288, t, 1),
        threadgroup=(288, 1, 1),
        output_shapes=[(t, n_gates, 2304), (t, n_gates, 4608)],
        output_dtypes=[mx.float32, mx.bfloat16],
    )
    # Batched matrix-unit rank-64 down + forget/gain projections across all `n_gates`
    hm_g = hm_bf16.swapaxes(0, 1)  # [n_gates, T, 4608] bf16
    dn_3d = down_w.reshape(n_gates, 64, 4608)
    z_bf16 = mx.matmul(hm_g, dn_3d.swapaxes(-1, -2))  # [n_gates, T, 64] bf16
    fg_3d = fg_w.reshape(n_gates, 4608, 64)  # interleaved [forget_row, gain_row] per channel
    fg_out = mx.matmul(z_bf16, fg_3d.swapaxes(-1, -2)).astype(mx.float32).reshape(n_gates, t, 2304, 2)
    fa = fg_out[..., 0].swapaxes(0, 1)  # [T, n_gates, 2304] fp32
    ga = fg_out[..., 1].swapaxes(0, 1)  # [T, n_gates, 2304] fp32
    y_gated = (1.0 - mx.tanh(fa)) * h_out + mx.tanh(ga) * msgs
    k_nm = _get_fused_norm_mix2304_nway_kernel(n_gates, shared_norm_w)
    out_raw, out_mix = k_nm(
        inputs=[y_gated, norm_w, perm, signs],
        grid=(n_gates * 288, t, 1),
        threadgroup=(288, 1, 1),
        output_shapes=[(t, n_gates, 2304), (t, n_gates, 2304)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return out_raw, out_mix


# ---------------------------------------------------------------------------
# 11b. Flash Prefill GQA with In-Kernel Relative Position Bias + Query Sink
#      (Adapted from ml-explore/mlx-lm#2086 & Neywa-Labs/mlx-vlm#2805:
#       0 [H, T, S] additive bias mask allocation, 0 K/V sink concat!)
# ---------------------------------------------------------------------------

_FLASH_PREFILL_REL_SINK_SOURCE = r"""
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
    const int q_minus_k = sizes[2]; // q_start_abs - k_start_abs
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int head = int(threadgroup_position_in_grid.y);
    const int kv_head = head / 3;
    const int q0 = int(threadgroup_position_in_grid.x) * BQ;
    const float qscale = 0.08838834764831845f * LOG2E; // (1/sqrt(128)) * log2(e)

    // Apple Silicon simdgroup_matrix 8x8 lane mapping
    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + int(sg) * 8 + fm;
    const bool row_ok = row < L;
    const int diag = q_minus_k + row;

    threadgroup half Ks[D * LDK];
    threadgroup half Vs[BK * LDV];

    simdgroup_half8x8 q_frag[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        half2 qv = half2(0.0h);
        if (row_ok) {
            const device bfloat16_t* qp = q + (size_t(row) * HQ + head) * D + db * 8 + fn;
            qv = half2(float(qp[0]), float(qp[1]));
        }
        q_frag[db].thread_elements()[0] = qv.x;
        q_frag[db].thread_elements()[1] = qv.y;
    }

    simdgroup_float8x8 acc[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float row_max = row_ok ? sinks[row * HQ + head] * LOG2E : 0.0f;
    float row_sum = 1.0f;
    const int bias_row = row_ok ? row : 0;
    const device float* bias = rel + (size_t(bias_row) * HQ + head) * R;

    const int first_diag = q_minus_k + q0;
    const int last_diag = min(S - 1, q_minus_k + min(q0 + BQ, L) - 1);
    const int first_key = WINDOW > 0 ? max(0, first_diag - WINDOW + 1) : 0;

    for (int k0 = (first_key / BK) * BK; k0 <= last_diag; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = int(tid); c < BK * (D / 8); c += TG) {
            const int r = c / (D / 8);
            const int col = (c % (D / 8)) * 8;
            const int key = k0 + r;
            half kf[8] = {0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h};
            half vf[8] = {0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h};
            if (key < S) {
                const device T_KV* krow = k + (size_t(key) * HKV + kv_head) * D + col;
                const device T_KV* vrow = v + (size_t(key) * HKV + kv_head) * D + col;
                for (int j = 0; j < 8; ++j) {
                    kf[j] = half(float(krow[j]));
                    vf[j] = half(float(vrow[j]));
                }
            }
            for (int j = 0; j < 8; ++j) {
                Ks[(col + j) * LDK + r] = kf[j];
                Vs[r * LDV + col + j] = vf[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q0 + int(sg) * 8 >= L) {
            continue;
        }

        simdgroup_float8x8 scores[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            scores[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, Ks + db * 8 * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(scores[kb], q_frag[db], k_frag, scores[kb]);
            }
        }

        float tile_max = -INFINITY;
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const int key = k0 + kb * 8 + fn + e;
                const int d = diag - key;
                const bool visible = row_ok && key < S && d >= 0 && (WINDOW == 0 || d < WINDOW);
                float s = -INFINITY;
                if (visible) {
                    s = scores[kb].thread_elements()[e] * qscale;
                    if (d < R) {
                        s += bias[d] * LOG2E;
                    }
                }
                scores[kb].thread_elements()[e] = s;
                tile_max = max(tile_max, s);
            }
        }
        tile_max = max(tile_max, metal::simd_shuffle_xor(tile_max, ushort(1)));
        tile_max = max(tile_max, metal::simd_shuffle_xor(tile_max, ushort(8)));
        const float new_max = max(row_max, tile_max);
        const float factor = metal::fast::exp2(row_max - new_max);
        float tile_sum = 0.0f;
        simdgroup_half8x8 probs[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const float p = metal::fast::exp2(scores[kb].thread_elements()[e] - new_max);
                probs[kb].thread_elements()[e] = half(p);
                tile_sum += p;
            }
        }
        tile_sum += metal::simd_shuffle_xor(tile_sum, ushort(1));
        tile_sum += metal::simd_shuffle_xor(tile_sum, ushort(8));
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;

        for (int db = 0; db < D / 8; ++db) {
            acc[db].thread_elements()[0] *= factor;
            acc[db].thread_elements()[1] *= factor;
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, Vs + kb * 8 * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(acc[db], probs[kb], v_frag, acc[db]);
            }
        }
    }

    if (row_ok) {
        device bfloat16_t* op = out + (size_t(row) * HQ + head) * D;
        const float inv_s = 1.0f / row_sum;
        for (int db = 0; db < D / 8; ++db) {
            op[db * 8 + fn]     = bfloat16_t(acc[db].thread_elements()[0] * inv_s);
            op[db * 8 + fn + 1] = bfloat16_t(acc[db].thread_elements()[1] * inv_s);
        }
    }
"""


@functools.lru_cache(maxsize=None)
def _get_flash_prefill_gqa_rel_sink_kernel():
    return mx.fast.metal_kernel(
        name="coastline_flash_prefill_gqa_rel_sink",
        input_names=["q", "k", "v", "rel", "sinks", "sizes"],
        output_names=["out"],
        header="#include <metal_simdgroup_matrix>\n",
        source=_FLASH_PREFILL_REL_SINK_SOURCE,
        ensure_row_contiguous=True,
    )


def flash_prefill_gqa_rel_sink(
    q: mx.array,           # [T, 24, 128] bf16
    k_all: mx.array,       # [S, 8, 128] fp16 or bf16
    v_all: mx.array,       # [S, 8, 128] fp16 or bf16
    rel_logits: mx.array,  # [T, 24, R] fp32
    sinks: mx.array,       # [T, 24] fp32
    q_start_abs: int,
    k_start_abs: int,
    is_sliding: bool,
    window: int,
    rel_extent: int,
) -> mx.array:
    """Flash prefill GQA with in-kernel relative bias & query sink (0 [24, T, S] mask, 0 K/V sink copy!)."""
    t = int(q.shape[0])
    s = int(k_all.shape[0])
    kv_dtype = k_all.dtype if k_all.dtype in (mx.float16, mx.bfloat16) else mx.float16
    k_in = k_all if k_all.dtype == kv_dtype else k_all.astype(kv_dtype)
    v_in = v_all if v_all.dtype == kv_dtype else v_all.astype(kv_dtype)
    q_in = q if q.dtype == mx.bfloat16 else q.astype(mx.bfloat16)
    rel_in = rel_logits if rel_logits.dtype == mx.float32 else rel_logits.astype(mx.float32)
    sinks_in = sinks if sinks.dtype == mx.float32 else sinks.astype(mx.float32)
    sizes = mx.array([t, s, int(q_start_abs) - int(k_start_abs)], dtype=mx.int32)
    win = int(window) if is_sliding else 0
    k = _get_flash_prefill_gqa_rel_sink_kernel()
    out = k(
        inputs=[q_in, k_in, v_in, rel_in, sinks_in, sizes],
        template=[("T_KV", kv_dtype), ("R", int(rel_extent)), ("WINDOW", win)],
        grid=(((t + 31) // 32) * 128, 24, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t, 3072)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out


# ---------------------------------------------------------------------------
# 11c. Opt-In Block-Sparse Global Prefill GQA (`COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL`)
#      Per-query-tile (BQ=64): Sink[0..64) + Top-K Middle 64-tok Blocks + Exact 1024-band Local
#      (0 K/V DRAM gather copy, exact relative distances & per-query zero-value sinks!)
# ---------------------------------------------------------------------------


def resolve_inkling_sparse_global_prefill_budget() -> int:
    """Resolve `COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL` (`0` = exact, `1` -> 2048, or integer budget >= 128)."""
    raw = os.environ.get("COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL")
    if raw is None:
        return 0
    norm = raw.strip().lower()
    if norm in ("", "auto", "0", "false", "no", "off"):
        return 0
    if norm in ("1", "true", "yes", "on"):
        return 2048
    try:
        val = int(norm)
    except ValueError as exc:
        raise ValueError(
            f"Invalid COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL={raw!r}; "
            "expected 0/off, 1/on (default 2048), or integer budget >= 128."
        ) from exc
    if val == 0:
        return 0
    if val == 1:
        return 2048
    if val >= 128:
        return val
    raise ValueError(
        f"Invalid COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL={raw!r}; "
        "expected 0 (disabled), 1 (2048), or integer budget >= 128."
    )


_SPARSE_GLOBAL_FLASH_PREFILL_SOURCE = r"""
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
    const int q_minus_k = sizes[2]; // q_start_abs - k_start_abs
    const int max_mid = sizes[3];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int head = int(threadgroup_position_in_grid.y);
    const int kv_head = head / 3;
    const int q0 = int(threadgroup_position_in_grid.x) * BQ;
    const int qt = q0 >> 6; // 64-token coarse query tile index
    const float qscale = 0.08838834764831845f * LOG2E; // (1/sqrt(128)) * log2(e)

    const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + int(sg) * 8 + fm;
    const bool row_ok = row < L;
    const int diag = q_minus_k + row;

    threadgroup half Ks[D * LDK];
    threadgroup half Vs[BK * LDV];

    simdgroup_half8x8 q_frag[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        half2 qv = half2(0.0h);
        if (row_ok) {
            const device bfloat16_t* qp = q + (size_t(row) * HQ + head) * D + db * 8 + fn;
            qv = half2(float(qp[0]), float(qp[1]));
        }
        q_frag[db].thread_elements()[0] = qv.x;
        q_frag[db].thread_elements()[1] = qv.y;
    }

    simdgroup_float8x8 acc[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float row_max = row_ok ? sinks[row * HQ + head] * LOG2E : 0.0f;
    float row_sum = 1.0f;
    const int bias_row = row_ok ? row : 0;
    const device float* bias = rel + (size_t(bias_row) * HQ + head) * R;

    const int sink_end = tile_meta[qt * 4 + 0];
    const int n_mid = tile_meta[qt * 4 + 1];
    const int local_start = tile_meta[qt * 4 + 2];
    const int last_diag = min(S - 1, q_minus_k + min(q0 + BQ, L) - 1);

    const int n_sink_steps = (sink_end > 0 && last_diag >= 0) ? ((min(sink_end - 1, last_diag) / BK) + 1) : 0;
    const int n_mid_steps = n_mid * 4;
    const int local_k0_start = (local_start / BK) * BK;
    const int n_local_steps = (last_diag >= local_start) ? (((last_diag - local_k0_start) / BK) + 1) : 0;
    const int total_steps = n_sink_steps + n_mid_steps + n_local_steps;

    for (int step = 0; step < total_steps; ++step) {
        int k0;
        int k_min_valid;
        int k_max_valid;
        if (step < n_sink_steps) {
            k0 = step * BK;
            k_min_valid = 0;
            k_max_valid = sink_end;
        } else if (step < n_sink_steps + n_mid_steps) {
            const int ms = step - n_sink_steps;
            const int m_idx = ms >> 2;
            const int sub = ms & 3;
            const int blk = sel_blocks[(qt * HKV + kv_head) * max_mid + m_idx];
            if (blk < 0) {
                continue;
            }
            k0 = blk * 64 + sub * BK;
            k_min_valid = blk * 64;
            k_max_valid = min(S, blk * 64 + 64);
        } else {
            const int ls = step - n_sink_steps - n_mid_steps;
            k0 = local_k0_start + ls * BK;
            k_min_valid = local_start;
            k_max_valid = S;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = int(tid); c < BK * (D / 8); c += TG) {
            const int r = c / (D / 8);
            const int col = (c % (D / 8)) * 8;
            const int key = k0 + r;
            half kf[8] = {0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h};
            half vf[8] = {0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h};
            if (key >= k_min_valid && key < k_max_valid && key < S) {
                const device T_KV* krow = k + (size_t(key) * HKV + kv_head) * D + col;
                const device T_KV* vrow = v + (size_t(key) * HKV + kv_head) * D + col;
                for (int j = 0; j < 8; ++j) {
                    kf[j] = half(float(krow[j]));
                    vf[j] = half(float(vrow[j]));
                }
            }
            for (int j = 0; j < 8; ++j) {
                Ks[(col + j) * LDK + r] = kf[j];
                Vs[r * LDV + col + j] = vf[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q0 + int(sg) * 8 >= L) {
            continue;
        }

        simdgroup_float8x8 scores[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            scores[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, Ks + db * 8 * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(scores[kb], q_frag[db], k_frag, scores[kb]);
            }
        }

        float tile_max = -INFINITY;
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const int key = k0 + kb * 8 + fn + e;
                const int d = diag - key;
                const bool visible = row_ok && key >= k_min_valid && key < k_max_valid && key < S && d >= 0;
                float s = -INFINITY;
                if (visible) {
                    s = scores[kb].thread_elements()[e] * qscale;
                    if (d < R) {
                        s += bias[d] * LOG2E;
                    }
                }
                scores[kb].thread_elements()[e] = s;
                tile_max = max(tile_max, s);
            }
        }
        tile_max = max(tile_max, metal::simd_shuffle_xor(tile_max, ushort(1)));
        tile_max = max(tile_max, metal::simd_shuffle_xor(tile_max, ushort(8)));
        const float new_max = max(row_max, tile_max);
        const float factor = metal::fast::exp2(row_max - new_max);
        float tile_sum = 0.0f;
        simdgroup_half8x8 probs[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const float p = metal::fast::exp2(scores[kb].thread_elements()[e] - new_max);
                probs[kb].thread_elements()[e] = half(p);
                tile_sum += p;
            }
        }
        tile_sum += metal::simd_shuffle_xor(tile_sum, ushort(1));
        tile_sum += metal::simd_shuffle_xor(tile_sum, ushort(8));
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;

        for (int db = 0; db < D / 8; ++db) {
            acc[db].thread_elements()[0] *= factor;
            acc[db].thread_elements()[1] *= factor;
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, Vs + kb * 8 * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(acc[db], probs[kb], v_frag, acc[db]);
            }
        }
    }

    if (row_ok) {
        device bfloat16_t* op = out + (size_t(row) * HQ + head) * D;
        const float inv_s = 1.0f / row_sum;
        for (int db = 0; db < D / 8; ++db) {
            op[db * 8 + fn]     = bfloat16_t(acc[db].thread_elements()[0] * inv_s);
            op[db * 8 + fn + 1] = bfloat16_t(acc[db].thread_elements()[1] * inv_s);
        }
    }
"""


@functools.lru_cache(maxsize=None)
def _get_sparse_global_flash_prefill_kernel():
    return mx.fast.metal_kernel(
        name="coastline_sparse_global_flash_prefill_gqa_rel_sink",
        input_names=["q", "k", "v", "rel", "sinks", "sel_blocks", "tile_meta", "sizes"],
        output_names=["out"],
        header="#include <metal_simdgroup_matrix>\n",
        source=_SPARSE_GLOBAL_FLASH_PREFILL_SOURCE,
        ensure_row_contiguous=True,
    )


def sparse_global_prefill_gqa_rel_sink(
    q: mx.array,           # [T, 24, 128] bf16
    k_all: mx.array,       # [S, 8, 128] fp16 or bf16
    v_all: mx.array,       # [S, 8, 128] fp16 or bf16
    rel_logits: mx.array,  # [T, 24, R] fp32
    sinks: mx.array,       # [T, 24] fp32
    q_start_abs: int,
    k_start_abs: int,
    rel_extent: int = 1024,
    *,
    budget: int = 2048,
    sink_tokens: int = 64,
    block_size: int = 64,
) -> mx.array:
    """Opt-in block-sparse global prefill GQA preserving sinks, exact 1024-band rel_logits & causality.

    Falls back to exact `flash_prefill_gqa_rel_sink` whenever `budget <= 0` or `S <= max(budget, rel_extent + sink_tokens + 64)`.
    For larger `S`, partitions queries into 64-token tiles and selects top-K middle 64-token blocks
    using ONLY the strictly causal first query `q[tile_start]` (`tile_start <= q_pos` for every
    query in the tile), preserving `[0..sink_tokens)` + exact local 1024-band window without truncation.
    """
    t = int(q.shape[0])
    s = int(k_all.shape[0])
    if t == 0:
        return mx.zeros((0, 3072), dtype=mx.bfloat16)

    budget_i = int(budget)
    if budget_i <= 0:
        return flash_prefill_gqa_rel_sink(
            q, k_all, v_all, rel_logits, sinks,
            q_start_abs, k_start_abs, False, 0, rel_extent,
        )

    bq = 64
    bs = int(block_size)
    if bs != 64:
        raise ValueError(f"sparse_global_prefill_gqa_rel_sink requires block_size=64, got {block_size}")
    rel_ext = int(rel_extent)
    sink_tok = int(sink_tokens)
    # Enforce minimum effective budget >= rel_extent + sink_tokens + bq so the full 1024-token
    # relative-position band and 64 sink tokens are NEVER truncated for any query in a tile.
    eff_budget = max(budget_i, rel_ext + sink_tok + bq)
    if s <= eff_budget:
        return flash_prefill_gqa_rel_sink(
            q, k_all, v_all, rel_logits, sinks,
            q_start_abs, k_start_abs, False, 0, rel_ext,
        )

    n_qt = (t + bq - 1) // bq
    n_k_blks = s // bs
    q_abs_base = int(q_start_abs)
    k_abs_base = int(k_start_abs)

    tile_meta_rows = []
    for qt in range(n_qt):
        q0 = qt * bq
        q1 = min(t, q0 + bq)
        q_abs_0 = q_abs_base + q0
        q_abs_last = q_abs_base + q1 - 1
        n_causal = min(s, max(0, q_abs_last - k_abs_base + 1))
        # Nominal full tile span depends ONLY on `q_abs_0` (never on future sequence length `t`).
        tile_span_max = max(0, q_abs_0 + bq - k_abs_base)
        if tile_span_max <= eff_budget:
            tile_meta_rows.append([0, 0, 0, n_causal])
            continue
        sink_end_t = min(sink_tok, n_causal)
        sink_blk_cnt = sink_end_t // bs
        local_start_exact = max(sink_end_t, (q_abs_0 - (rel_ext - 1)) - k_abs_base)
        local_start_aligned = (local_start_exact // bs) * bs
        if local_start_aligned >= sink_end_t and (sink_end_t + (tile_span_max - local_start_aligned)) <= eff_budget:
            local_start_t = local_start_aligned
        else:
            local_start_t = local_start_exact
        mid_blk_end_t = min(n_k_blks, local_start_t // bs)
        n_mid_avail = max(0, mid_blk_end_t - sink_blk_cnt)
        rem = max(0, eff_budget - sink_end_t - (tile_span_max - local_start_t))
        n_mid_t = min(n_mid_avail, rem // bs)
        tile_meta_rows.append([sink_end_t, n_mid_t, local_start_t, n_causal])

    max_mid = max((row[1] for row in tile_meta_rows), default=0)
    if max_mid == 0 or n_k_blks == 0:
        max_mid_buf = 1
        sel_blocks = mx.full((n_qt, 8, max_mid_buf), -1, dtype=mx.int32)
    else:
        max_mid_buf = max_mid
        k_blk_mean = mx.mean(
            k_all[: n_k_blks * bs].reshape(n_k_blks, bs, 8, 128).astype(mx.float32),
            axis=1,
        )  # [n_k_blks, 8, 128]
        # STRICTLY CAUSAL representative query: use the FIRST query `q[qt * bq]` of each tile,
        # which satisfies `tile_start <= q_pos` for EVERY query in `[tile_start, tile_end)` so
        # no future query `> q_pos` can ever influence block selection!
        q_f32 = q.astype(mx.float32)
        q_tile_starts = mx.arange(n_qt, dtype=mx.int32) * bq
        q_tile_rep = q_f32[q_tile_starts].reshape(n_qt, 8, 3, 128)

        # Coarse per-KV-head tile-to-block scores: max over the 3 GQA query heads per KV head
        q_h_m = q_tile_rep.transpose(1, 0, 2, 3).reshape(8, n_qt * 3, 128)
        k_h_m = k_blk_mean.transpose(1, 2, 0)  # [8, 128, n_k_blks]
        blk_scores = mx.max(mx.matmul(q_h_m, k_h_m).reshape(8, n_qt, 3, n_k_blks), axis=2).transpose(1, 0, 2)

        blk_idx = mx.arange(n_k_blks, dtype=mx.int32)[None, :]
        lo_arr = mx.array([row[0] // bs for row in tile_meta_rows], dtype=mx.int32)[:, None]
        hi_arr = mx.array([min(n_k_blks, row[2] // bs) for row in tile_meta_rows], dtype=mx.int32)[:, None]
        mid_valid = (blk_idx >= lo_arr) & (blk_idx < hi_arr)
        neg_inf = mx.array(-float("inf"), dtype=mx.float32)
        masked_scores = mx.where(mid_valid[:, None, :], blk_scores, neg_inf)
        top_blks = mx.argsort(-masked_scores, axis=-1)[:, :, :max_mid].astype(mx.int32)
        slot_idx = mx.arange(max_mid, dtype=mx.int32)[None, None, :]
        n_mid_arr = mx.array([row[1] for row in tile_meta_rows], dtype=mx.int32)[:, None, None]
        sel_blocks = mx.where(slot_idx < n_mid_arr, top_blks, mx.array(-1, dtype=mx.int32))

    kv_dtype = k_all.dtype if k_all.dtype in (mx.float16, mx.bfloat16) else mx.float16
    k_in = k_all if k_all.dtype == kv_dtype else k_all.astype(kv_dtype)
    v_in = v_all if v_all.dtype == kv_dtype else v_all.astype(kv_dtype)
    q_in = q if q.dtype == mx.bfloat16 else q.astype(mx.bfloat16)
    rel_in = rel_logits if rel_logits.dtype == mx.float32 else rel_logits.astype(mx.float32)
    sinks_in = sinks if sinks.dtype == mx.float32 else sinks.astype(mx.float32)
    tile_meta = mx.array(tile_meta_rows, dtype=mx.int32)
    sizes = mx.array([t, s, q_abs_base - k_abs_base, max_mid_buf], dtype=mx.int32)

    kernel = _get_sparse_global_flash_prefill_kernel()
    return kernel(
        inputs=[q_in, k_in, v_in, rel_in, sinks_in, sel_blocks, tile_meta, sizes],
        template=[("T_KV", kv_dtype), ("R", rel_ext)],
        grid=(((t + 31) // 32) * 128, 24, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(t, 3072)],
        output_dtypes=[mx.bfloat16],
    )[0]


# Heterogeneous 1-Launch QG + KV Post-Proj with Direct FP16 KV Output (-48 launches + -96 fp16 casts!)
@functools.lru_cache(maxsize=None)
def _get_fused_qkvg_post_proj_kernel(is_dynamic: bool, save_hist: bool):
    """Single-launch heterogeneous Q/G inv3072+clip + K/V inv1024+sconv+norm -> FP16 KV!

    Grid: `(384, 2*T + 2, 1)`, threadgroup `(384, 1, 1)` (12 SGs).
      y in [0 .. T-1]     -> q_rot[t] -> q_out[t, 24, 128] bf16
      y in [T .. 2*T-1]   -> g_rot[t] -> g_out[t, 3072]    bf16
      y == 2*T            -> k_rot    -> k_out[T, 8, 128]  fp16 + new_k_state [+ k_hist] (sg < 8)
      y == 2*T + 1        -> v_rot    -> v_out[T, 8, 128]  fp16 + new_v_state [+ v_hist] (sg < 8)
    """
    apply_ls = is_dynamic  # full-attention layers are exact same layers that use dynamic conv + log_scale!
    inputs = [
        "q_rot", "g_rot", "k_rot", "v_rot",
        "q_signs", "g_signs", "k_signs", "v_signs",
        "q_scale", "U12_T",
        "k_state", "v_state", "k_conv_w", "v_conv_w",
    ]
    if is_dynamic:
        inputs.extend(["k_raw", "v_raw", "k_wproj", "v_wproj", "meta_g"])
    outputs = ["q_out", "g_out", "k_out", "v_out", "new_k_state", "new_v_state"]
    if save_hist:
        outputs.extend(["k_hist", "v_hist"])

    log_code = r"""
        float pos_f = float(meta_g[2] + int(t_idx)) + 1.0f;
        float tau = 1.0f + 0.1f * metal::log(max(pos_f * (1.0f / 8192.0f), 1.0f));
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            v[i] = float(bfloat16_t(v[i] * tau));
        }
    """ if apply_ls else ""

    hist_init = r"""
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            uint col = sg * 128u + j * 32u + lane;
            p_hist[0ul * 1024ul + ulong(col)] = s0[j];
            p_hist[1ul * 1024ul + ulong(col)] = s1[j];
            p_hist[2ul * 1024ul + ulong(col)] = s2[j];
        }
    """ if save_hist else ""

    hist_write = r"""
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            p_hist[ulong(3u + t) * 1024ul + ulong(sg * 128u + j * 32u + lane)] = cur[j];
        }
    """ if save_hist else ""

    if not is_dynamic:
        w_load = r"""
            float w0[4], w1[4], w2[4], w3[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {
                ulong cw_off = ulong(sg * 128u + j * 32u + lane) * 4ul;
                w0[j] = p_cw[cw_off + 0ul]; w1[j] = p_cw[cw_off + 1ul];
                w2[j] = p_cw[cw_off + 2ul]; w3[j] = p_cw[cw_off + 3ul];
            }
        """
        conv_step = f"""
            float cv[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {{
                float cval = w0[j] * s0[j] + w1[j] * s1[j] + w2[j] * s2[j] + w3[j] * cur[j];
                cv[j] = float(bfloat16_t((cval + cur[j]) * {_INV_SQRT_5:.9g}f));
                s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = cur[j];
            }}
        """
    else:
        w_load = r"""
            const device bfloat16_t* p_raw   = is_v ? v_raw   : k_raw;
            const device bfloat16_t* p_wproj = is_v ? v_wproj : k_wproj;
            float sw0[4], sw1[4], sw2[4], sw3[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {
                ulong col = ulong(sg * 128u + j * 32u + lane);
                sw0[j] = p_cw[0ul * 1024ul + col]; sw1[j] = p_cw[1ul * 1024ul + col];
                sw2[j] = p_cw[2ul * 1024ul + col]; sw3[j] = p_cw[3ul * 1024ul + col];
            }
        """
        conv_step = r"""
            const device bfloat16_t* raw_t = p_raw + ulong(t) * 2304ul;
            float dw[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint lag = 0u; lag < 4u; ++lag) {
                const device bfloat16_t* wr = p_wproj + ulong(sg * 4u + lag) * 2304ul;
                float acc = 0.0f;
                for (uint c = lane * 4u; c < 2304u; c += 128u) {
                    acc = metal::fma(float(raw_t[c]),      float(wr[c]),      acc);
                    acc = metal::fma(float(raw_t[c + 1u]), float(wr[c + 1u]), acc);
                    acc = metal::fma(float(raw_t[c + 2u]), float(wr[c + 2u]), acc);
                    acc = metal::fma(float(raw_t[c + 3u]), float(wr[c + 3u]), acc);
                }
                dw[lag] = metal::simd_sum(acc);
            }
            float cv[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {
                float cval = (sw0[j] + dw[0]) * cur[j] + (sw1[j] + dw[1]) * s2[j]
                           + (sw2[j] + dw[2]) * s1[j]  + (sw3[j] + dw[3]) * s0[j];
                cv[j] = float(bfloat16_t((cval + cur[j]) * (1.0f / 3.0f)));
                s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = cur[j];
            }
        """

    src = f"""
        const uint T = uint(q_rot_shape[0]);
        const uint y_idx = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup; // 0..11
        const uint lane = thread_index_in_simdgroup;    // 0..31
        threadgroup float tg[3072];

        if (y_idx < 2u * T) {{
            const bool is_g = (y_idx >= T);
            const uint t_idx = is_g ? (y_idx - T) : y_idx;
            const ulong row_base = ulong(t_idx) * 3072ul;
            const device float* x_in = is_g ? g_rot : q_rot;
            const device float* sgns = is_g ? g_signs : q_signs;

            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 8u; ++i) {{
                uint pos = sg * 256u + i * 32u + lane;
                tg[pos] = x_in[row_base + ulong(pos)];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const device float* ut_row = U12_T + sg * 12u;
            float v[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
            for (uint j = 0u; j < 12u; ++j) {{
                float u = ut_row[j];
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) v[i] = metal::fma(u, tg[j * 256u + i * 32u + lane], v[i]);
            }}
            bfly_256_simd(v, lane);

            if (is_g) {{
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {{
                    uint pos = sg * 256u + i * 32u + lane;
                    g_out[row_base + ulong(pos)] = bfloat16_t(v[i] * sgns[pos]);
                }}
            }} else {{
                float sq0 = 0.0f, sq1 = 0.0f;
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 4u; ++i) {{
                    uint pos = sg * 256u + i * 32u + lane;
                    float val = float(bfloat16_t(v[i] * sgns[pos])) * q_scale[pos];
                    v[i] = val; sq0 = metal::fma(val, val, sq0);
                }}
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 4u; i < 8u; ++i) {{
                    uint pos = sg * 256u + i * 32u + lane;
                    float val = float(bfloat16_t(v[i] * sgns[pos])) * q_scale[pos];
                    v[i] = val; sq1 = metal::fma(val, val, sq1);
                }}
                float fac0 = min(22.627416997969522f / (metal::sqrt(metal::simd_sum(sq0)) + 1e-6f), 1.0f);
                float fac1 = min(22.627416997969522f / (metal::sqrt(metal::simd_sum(sq1)) + 1e-6f), 1.0f);
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 4u; ++i) v[i] = float(bfloat16_t(v[i] * fac0));
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 4u; i < 8u; ++i) v[i] = float(bfloat16_t(v[i] * fac1));
                {log_code}
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {{
                    uint pos = sg * 256u + i * 32u + lane;
                    q_out[row_base + ulong(pos)] = bfloat16_t(v[i]);
                }}
            }}
            return;
        }}

        // KV branch (y == 2*T -> K, y == 2*T + 1 -> V): uses sg 0..7, ALL threads participate in barriers!
        const bool is_v = (y_idx == 2u * T + 1u);
        const device float* p_rot   = is_v ? v_rot   : k_rot;
        const device float* p_sgns  = is_v ? v_signs : k_signs;
        const device float* p_st    = is_v ? v_state : k_state;
        const device float* p_cw    = is_v ? v_conv_w : k_conv_w;
        device half*        p_out   = is_v ? v_out   : k_out;
        device float*       p_nst   = is_v ? new_v_state : new_k_state;

        float s0[4], s1[4], s2[4];
        if (sg < 8u) {{
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {{
                ulong col = ulong(sg * 128u + j * 32u + lane);
                s0[j] = p_st[0ul * 1024ul + col];
                s1[j] = p_st[1ul * 1024ul + col];
                s2[j] = p_st[2ul * 1024ul + col];
            }}
            {hist_init}
        }}
        {w_load if not is_dynamic else ""}
        {"if (sg < 8u) {" + w_load + "}" if is_dynamic else ""}
        // Note: reload w_load cleanly inside sg < 8u? Wait - w_load declares variables! Keep scope flat:
    """
    # Rewrite KV branch with clean scope (no variable shadowing across if (sg < 8u)!)
    kv_branch = f"""
        const bool is_v = (y_idx == 2u * T + 1u);
        const device float* p_rot   = is_v ? v_rot   : k_rot;
        const device float* p_sgns  = is_v ? v_signs : k_signs;
        const device float* p_st    = is_v ? v_state : k_state;
        const device float* p_cw    = is_v ? v_conv_w : k_conv_w;
        device half*        p_out   = is_v ? v_out   : k_out;
        device float*       p_nst   = is_v ? new_v_state : new_k_state;
        {"device float* p_hist = is_v ? v_hist : k_hist;" if save_hist else ""}
        const bool active_kv = (sg < 8u);
        const uint sg_safe = active_kv ? sg : 0u;

        float s0[4], s1[4], s2[4];
        if (active_kv) {{
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {{
                ulong col = ulong(sg * 128u + j * 32u + lane);
                s0[j] = p_st[0ul * 1024ul + col];
                s1[j] = p_st[1ul * 1024ul + col];
                s2[j] = p_st[2ul * 1024ul + col];
            }}
            {hist_init}
        }}
        {w_load.replace("sg *", "sg_safe *")}

        for (uint t = 0u; t < T; ++t) {{
            ulong row_base = ulong(t) * 1024ul;
            if (sg < 4u) {{
                float v[8];
                uint blk_off = sg * 256u;
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) v[i] = p_rot[row_base + ulong(blk_off + i * 32u + lane)];
                bfly_256_simd(v, lane);
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) tg[blk_off + i * 32u + lane] = v[i];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_kv) {{
                const uint q_blk = sg >> 1;
                const uint half_off = (sg & 1u) * 128u;
                float cur[4];
                MLX_MTL_PRAGMA_UNROLL
                for (uint j = 0u; j < 4u; ++j) {{
                    uint off256 = half_off + j * 32u + lane;
                    float a0 = tg[0u + off256], a1 = tg[256u + off256], a2 = tg[512u + off256], a3 = tg[768u + off256];
                    float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
                    float y = (q_blk == 0u) ? ((b0 + b2) * 0.5f) : ((q_blk == 1u) ? ((b1 + b3) * 0.5f) : ((q_blk == 2u) ? ((b0 - b2) * 0.5f) : ((b1 - b3) * 0.5f)));
                    uint col = sg * 128u + j * 32u + lane;
                    cur[j] = float(bfloat16_t(y * p_sgns[col]));
                }}
                {hist_write}
                {conv_step}
                float sq = cv[0]*cv[0] + cv[1]*cv[1] + cv[2]*cv[2] + cv[3]*cv[3];
                sq = metal::simd_sum(sq);
                float scale = is_v
                    ? metal::rsqrt(sq * (1.0f / 128.0f) + 1e-6f)
                    : min(22.627416997969522f / (metal::sqrt(sq) + 1e-6f), 1.0f);
                MLX_MTL_PRAGMA_UNROLL
                for (uint j = 0u; j < 4u; ++j) {{
                    uint col = sg * 128u + j * 32u + lane;
                    p_out[row_base + ulong(col)] = half(float(bfloat16_t(cv[j] * scale)));
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        if (active_kv) {{
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 4u; ++j) {{
                ulong col = ulong(sg * 128u + j * 32u + lane);
                p_nst[0ul * 1024ul + col] = s0[j];
                p_nst[1ul * 1024ul + col] = s1[j];
                p_nst[2ul * 1024ul + col] = s2[j];
            }}
        }}
    """
    src_clean = src[: src.index("// KV branch")] + kv_branch
    return mx.fast.metal_kernel(
        name=f"coastline_fused_qkvg_post_dyn{int(is_dynamic)}_h{int(save_hist)}",
        input_names=inputs,
        output_names=outputs,
        source=src_clean,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_qkvg_post_proj(
    q_rot: mx.array, g_rot: mx.array, k_rot: mx.array, v_rot: mx.array,
    q_signs: mx.array, g_signs: mx.array, k_signs: mx.array, v_signs: mx.array,
    q_scale: mx.array, u12_t: mx.array,
    k_state: mx.array, v_state: mx.array, k_conv_w: mx.array, v_conv_w: mx.array,
    *,
    is_dynamic: bool,
    k_raw: Optional[mx.array] = None, v_raw: Optional[mx.array] = None,
    k_wproj: Optional[mx.array] = None, v_wproj: Optional[mx.array] = None,
    meta_g: Optional[mx.array] = None,
    save_hist: bool = False,
):
    """Single-launch heterogeneous QG + KV post-proj outputting FP16 KV directly (`-48` launches, `-96` casts!)."""
    t = int(q_rot.shape[0])
    k = _get_fused_qkvg_post_proj_kernel(is_dynamic, save_hist)
    inps = [
        q_rot, g_rot, k_rot, v_rot,
        q_signs, g_signs, k_signs, v_signs,
        q_scale, u12_t,
        k_state, v_state, k_conv_w, v_conv_w,
    ]
    if is_dynamic:
        inps.extend([k_raw, v_raw, k_wproj, v_wproj, meta_g])
    out_shapes = [(t, 24, 128), (t, 3072), (t, 8, 128), (t, 8, 128), (3, 1024), (3, 1024)]
    out_dtypes = [mx.bfloat16, mx.bfloat16, mx.float16, mx.float16, mx.float32, mx.float32]
    if save_hist:
        out_shapes.extend([(3 + t, 1024), (3 + t, 1024)])
        out_dtypes.extend([mx.float32, mx.float32])
    res = k(
        inputs=inps,
        grid=(384, 2 * t + 2, 1),
        threadgroup=(384, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if save_hist:
        return res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7]
    return res[0], res[1], res[2], res[3], res[4], res[5], None, None


# Fused o_proj Epilogue -> MLP Prologue on 24 Non-MessageGate Visits (-24 launches + -24 stacks!)
@functools.lru_cache(maxsize=None)
def _get_fused_inv2304_to_mlp_kernel(n_blk_prev: int, with_res: bool, save_hist: bool):
    """1-launch inv_mix2304_kron(o_rot) + sconv + res + BlockAttnRes(mlp) + RMSNorm + Mix2304 (`288` threads)."""
    n_blk = n_blk_prev + 1  # previous blocks + newly computed residual in tg_res!
    inputs = ["o_rot", "o_signs", "U36_T", "state", "conv_w"]
    if with_res:
        inputs.append("block_res")
    for k in range(n_blk_prev):
        inputs.append(f"s{k}")
    inputs.extend(["query", "norm_w", "perm", "m_signs"])
    outputs = ["out_res", "new_state", "m_raw", "m_mix"]
    if save_hist:
        outputs.append("hist")

    hist_init = r"""
        if (sg < 6u) {
            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < 6u; ++k) {
                uint r = sg + k * 6u;
                uint p0 = r * 64u + lane; uint p1 = p0 + 32u;
                hist[0ul * 2304ul + ulong(p0)] = s0_0[k]; hist[0ul * 2304ul + ulong(p1)] = s0_1[k];
                hist[1ul * 2304ul + ulong(p0)] = s1_0[k]; hist[1ul * 2304ul + ulong(p1)] = s1_1[k];
                hist[2ul * 2304ul + ulong(p0)] = s2_0[k]; hist[2ul * 2304ul + ulong(p1)] = s2_1[k];
            }
        }
    """ if save_hist else ""

    hist_write = r"""
        hist[ulong(3u + t) * 2304ul + ulong(p0)] = c0;
        hist[ulong(3u + t) * 2304ul + ulong(p1)] = c1;
    """ if save_hist else ""

    res_add0 = "float(block_res[row_base + ulong(p0)]) + " if with_res else ""
    res_add1 = "float(block_res[row_base + ulong(p1)]) + " if with_res else ""
    ar_body = _emit_nblk_attnres_body(n_blk, "0ul", "t", use_tg_last=True)

    src = f"""
        const uint tid = thread_position_in_threadgroup.x; // 0..287 (9 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint blk_off = sg * 256u;
        const uint T = uint(o_rot_shape[0]);

        threadgroup float smem[18];
        threadgroup float tg[2304];
        threadgroup float tg_res[2304];

        float s0_0[6], s1_0[6], s2_0[6], s0_1[6], s1_1[6], s2_1[6];
        if (sg < 6u) {{
            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < 6u; ++k) {{
                uint r = sg + k * 6u;
                uint p0 = r * 64u + lane; uint p1 = p0 + 32u;
                s0_0[k] = state[0ul * 2304ul + ulong(p0)]; s0_1[k] = state[0ul * 2304ul + ulong(p1)];
                s1_0[k] = state[1ul * 2304ul + ulong(p0)]; s1_1[k] = state[1ul * 2304ul + ulong(p1)];
                s2_0[k] = state[2ul * 2304ul + ulong(p0)]; s2_1[k] = state[2ul * 2304ul + ulong(p1)];
            }}
        }}
        {hist_init}

        for (uint t = 0u; t < T; ++t) {{
            ulong row_base = ulong(t) * 2304ul;
            if (sg < 6u) {{
                MLX_MTL_PRAGMA_UNROLL
                for (uint r = sg; r < 36u; r += 6u) {{
                    uint p0 = r * 64u + lane;
                    tg[p0]       = o_rot[row_base + ulong(p0)];
                    tg[p0 + 32u] = o_rot[row_base + ulong(p0 + 32u)];
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg < 6u) {{
                MLX_MTL_PRAGMA_UNROLL
                for (uint k = 0u; k < 6u; ++k) {{
                    uint r = sg + k * 6u;
                    const device float* ut_row = U36_T + r * 36u;
                    float v2[2] = {{0.0f, 0.0f}};
                    for (uint j = 0u; j < 36u; ++j) {{
                        float u = ut_row[j];
                        v2[0] = metal::fma(u, tg[j * 64u + lane], v2[0]);
                        v2[1] = metal::fma(u, tg[j * 64u + lane + 32u], v2[1]);
                    }}
                    bfly_64_simd(v2, lane);
                    uint p0 = r * 64u + lane; uint p1 = p0 + 32u;
                    float c0 = float(bfloat16_t(v2[0] * o_signs[p0]));
                    float c1 = float(bfloat16_t(v2[1] * o_signs[p1]));
                    {hist_write}
                    float4 cw0 = *reinterpret_cast<const device float4*>(conv_w + ulong(p0) * 4ul);
                    float4 cw1 = *reinterpret_cast<const device float4*>(conv_w + ulong(p1) * 4ul);
                    float cv0 = (cw0.x * s0_0[k] + cw0.y * s1_0[k] + cw0.z * s2_0[k] + cw0.w * c0 + c0) * {_INV_SQRT_5:.9g}f;
                    float cv1 = (cw1.x * s0_1[k] + cw1.y * s1_1[k] + cw1.z * s2_1[k] + cw1.w * c1 + c1) * {_INV_SQRT_5:.9g}f;
                    s0_0[k] = s1_0[k]; s1_0[k] = s2_0[k]; s2_0[k] = c0;
                    s0_1[k] = s1_1[k]; s1_1[k] = s2_1[k]; s2_1[k] = c1;
                    float r0 = {res_add0}float(bfloat16_t(cv0));
                    float r1 = {res_add1}float(bfloat16_t(cv1));
                    out_res[row_base + ulong(p0)] = r0;
                    out_res[row_base + ulong(p1)] = r1;
                    tg_res[p0] = r0;
                    tg_res[p1] = r1;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Immediately run MLP BlockAttnRes + RMSNorm + Mix2304 across all 9 SGs on tg_res!
            {{
                {ar_body}
                float nsq = 0.0f;
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) nsq = metal::fma(v[i], v[i], nsq);
                nsq = metal::simd_sum(nsq);
                if (lane == 0u) smem[sg] = nsq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot_n = smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7]+smem[8];
                float inv_n = metal::rsqrt(tot_n / 2304.0f + 1e-6f);
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {{
                    uint pos = blk_off + i * 32u + lane;
                    bfloat16_t bv = bfloat16_t(v[i] * inv_n * float(norm_w[pos]));
                    m_raw[row_base + ulong(pos)] = bv;
                    tg[pos] = float(bv);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float mv[8];
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {{
                    uint pos = blk_off + i * 32u + lane;
                    mv[i] = tg[uint(perm[pos])] * m_signs[pos];
                }}
                bfly_256_simd(mv, lane);
                MLX_MTL_PRAGMA_UNROLL
                for (uint i = 0u; i < 8u; ++i) {{
                    uint pos = blk_off + i * 32u + lane;
                    m_mix[row_base + ulong(pos)] = mv[i];
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        if (sg < 6u) {{
            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < 6u; ++k) {{
                uint r = sg + k * 6u;
                uint p0 = r * 64u + lane; uint p1 = p0 + 32u;
                new_state[0ul * 2304ul + ulong(p0)] = s0_0[k]; new_state[0ul * 2304ul + ulong(p1)] = s0_1[k];
                new_state[1ul * 2304ul + ulong(p0)] = s1_0[k]; new_state[1ul * 2304ul + ulong(p1)] = s1_1[k];
                new_state[2ul * 2304ul + ulong(p0)] = s2_0[k]; new_state[2ul * 2304ul + ulong(p1)] = s2_1[k];
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_fused_o_to_mlp_nb{n_blk_prev}_r{int(with_res)}_h{int(save_hist)}",
        input_names=inputs,
        output_names=outputs,
        source=src,
        header=BASIS_METAL_HEADER,
        ensure_row_contiguous=True,
    )


def fused_inv2304_sconv_res_to_mlp(
    o_rot: mx.array,
    o_signs: mx.array,
    u36_t: mx.array,
    state: mx.array,
    conv_w: mx.array,
    local_blocks,
    mlp_query: mx.array,
    mlp_norm_w: mx.array,
    moe_perm: mx.array,
    moe_signs: mx.array,
    *,
    block_residual: Optional[mx.array] = None,
    save_hist: bool = False,
):
    """Fused o_proj epilogue -> MLP AttnRes+RMSNorm+Mix2304 (1 launch on 24 non-MG visits!)."""
    t = int(o_rot.shape[0])
    with_res = block_residual is not None
    n_prev = len(local_blocks)
    k = _get_fused_inv2304_to_mlp_kernel(n_prev, with_res, save_hist)
    inps = [o_rot, o_signs, u36_t, state, conv_w]
    if with_res:
        inps.append(block_residual)
    inps.extend(local_blocks)
    inps.extend([mlp_query, mlp_norm_w, moe_perm, moe_signs])
    out_shapes = [(t, 2304), (3, 2304), (t, 2304), (t, 2304)]
    out_dtypes = [mx.float32, mx.float32, mx.bfloat16, mx.float32]
    if save_hist:
        out_shapes.append((3 + t, 2304))
        out_dtypes.append(mx.float32)
    res = k(
        inputs=inps,
        grid=(288, 1, 1),
        threadgroup=(288, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if save_hist:
        return res[0], res[1], res[2], res[3], res[4]
    return res[0], res[1], res[2], res[3], None


# Zero-stack pass messages (eliminates mx.stack + astype(fp32) on Pass 2/3 boundary!)
@functools.lru_cache(maxsize=None)
def _get_fused_pass_messages_nblk_kernel(n_s: int):
    inputs = [f"s{k}" for k in range(n_s)]
    inputs.append("msg_q")
    ar_body = _emit_nblk_attnres_body(n_s, "ulong(q_idx) * 2304ul", "t_idx", use_tg_last=False)
    ar_body = ar_body.replace("query[", "msg_q[")
    src = f"""
        const uint q_idx = threadgroup_position_in_grid.x; // 0..47
        const uint t_idx = threadgroup_position_in_grid.y; // 0..T-1
        const uint tid = thread_position_in_threadgroup.x; // 0..287 (9 SGs)
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        const uint blk_off = sg * 256u;
        threadgroup float smem[18];

        {ar_body}

        ulong out_base = (ulong(t_idx) * 48ul + ulong(q_idx)) * 2304ul;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint pos = blk_off + i * 32u + lane;
            out[out_base + ulong(pos)] = v[i];
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_zstack_pass_msgs_ns{n_s}",
        input_names=inputs,
        output_names=["out"],
        source=src,
        ensure_row_contiguous=True,
    )


def fused_pass_messages_nblk(state_list, message_query: mx.array) -> mx.array:
    n_s = len(state_list)
    t = int(state_list[0].shape[0])
    k = _get_fused_pass_messages_nblk_kernel(n_s)
    out = k(
        inputs=[*state_list, message_query],
        grid=(48 * 288, t, 1),
        threadgroup=(288, 1, 1),
        output_shapes=[(t, 12, 4, 2304)],
        output_dtypes=[mx.float32],
    )[0]
    return out


# ---------------------------------------------------------------------------
# 12. Stage 4: 1-Launch Register-256 SLC-Hot 4-Bit MarkovHead (0 Logit Writes!)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _get_markov_q4_softcap_argmax_stage1_kernel(n_tg: int = 160, num_sg: int = 4):
    """Contiguous-chunk SLC-hot 4-bit g64 affine MarkovHead GEMV + base_row + fold_bias + softcap + online reduce."""
    rows_per_tg = (200058 + n_tg - 1) // n_tg
    src = f"""
        const uint tgx = threadgroup_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;

        // Hold latent[256] permanently in 8 registers per lane!
        const uint c0 = lane * 8u;
        float x0 = float(latent[c0 + 0u]);
        float x1 = float(latent[c0 + 1u]);
        float x2 = float(latent[c0 + 2u]);
        float x3 = float(latent[c0 + 3u]);
        float x4 = float(latent[c0 + 4u]);
        float x5 = float(latent[c0 + 5u]);
        float x6 = float(latent[c0 + 6u]);
        float x7 = float(latent[c0 + 7u]);
        float sum_x = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
        const uint grp = lane >> 3;

        const uint v_start = tgx * {rows_per_tg}u;
        const uint v_end = min(v_start + {rows_per_tg}u, 200058u);
        float sg_max = -INFINITY;
        float sg_sum = 0.0f;
        uint  sg_idx = 0xFFFFFFFFu;

        for (uint v = v_start + sg; v < v_end; v += {num_sg}u) {{
            uint w = fw_q[ulong(v) * 32ul + ulong(lane)];
            float sc = float(fw_s[ulong(v) * 4ul + ulong(grp)]);
            float bi = float(fw_b[ulong(v) * 4ul + ulong(grp)]);
            float d = float( w         & 0xFu) * x0;
            d = metal::fma(float((w >>  4u) & 0xFu), x1, d);
            d = metal::fma(float((w >>  8u) & 0xFu), x2, d);
            d = metal::fma(float((w >> 12u) & 0xFu), x3, d);
            d = metal::fma(float((w >> 16u) & 0xFu), x4, d);
            d = metal::fma(float((w >> 20u) & 0xFu), x5, d);
            d = metal::fma(float((w >> 24u) & 0xFu), x6, d);
            d = metal::fma(float((w >> 28u) & 0xFu), x7, d);
            float dyn = metal::simd_sum(metal::fma(d, sc, bi * sum_x));
            if (lane == 0u) {{
                float z = base_row[v] + fold_bias[v] + dyn;
                float c = 30.0f * metal::precise::tanh(z * (1.0f / 30.0f));
                if (c > sg_max) {{
                    sg_sum = sg_sum * metal::exp(sg_max - c) + 1.0f;
                    sg_max = c;
                    sg_idx = v;
                }} else {{
                    sg_sum += metal::exp(c - sg_max);
                }}
            }}
        }}

        threadgroup float sh_m[{num_sg}];
        threadgroup float sh_s[{num_sg}];
        threadgroup uint  sh_i[{num_sg}];
        if (lane == 0u) {{ sh_m[sg] = sg_max; sh_s[sg] = sg_sum; sh_i[sg] = sg_idx; }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {{
            float bm = sh_m[0]; uint bi_v = sh_i[0];
            for (uint s = 1u; s < {num_sg}u; ++s) {{
                if (sh_m[s] > bm || (sh_m[s] == bm && sh_i[s] < bi_v)) {{
                    bm = sh_m[s]; bi_v = sh_i[s];
                }}
            }}
            float bs = 0.0f;
            for (uint s = 0u; s < {num_sg}u; ++s) bs += sh_s[s] * metal::exp(sh_m[s] - bm);
            part_max[tgx] = bm;
            part_sum[tgx] = bs;
            part_idx[tgx] = bi_v;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_markov_q4_contig_tg{n_tg}_sg{num_sg}",
        input_names=["latent", "fw_q", "fw_s", "fw_b", "base_row", "fold_bias"],
        output_names=["part_max", "part_sum", "part_idx"],
        source=src,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=None)
def _get_markov_q4_softcap_argmax_stage2_kernel(n_tg: int = 160):
    src = f"""
        const uint tid = thread_position_in_threadgroup.x;
        if (tid != 0u) return;
        float gm = part_max[0];
        uint gi = part_idx[0];
        for (uint k = 1u; k < {n_tg}u; ++k) {{
            if (part_max[k] > gm || (part_max[k] == gm && part_idx[k] < gi)) {{
                gm = part_max[k]; gi = part_idx[k];
            }}
        }}
        float gs = 0.0f;
        for (uint k = 0u; k < {n_tg}u; ++k) gs += part_sum[k] * metal::exp(part_max[k] - gm);
        out_idx[0] = gi;
        out_prob[0] = 1.0f / gs;
    """
    return mx.fast.metal_kernel(
        name=f"coastline_markov_q4_sc_am_s2_tg{n_tg}",
        input_names=["part_max", "part_sum", "part_idx"],
        output_names=["out_idx", "out_prob"],
        source=src,
        ensure_row_contiguous=True,
    )


def fused_markov_q4_softcap_argmax_prob(
    latent: mx.array,
    fw_q: mx.array,
    fw_s: mx.array,
    fw_b: mx.array,
    base_row: mx.array,
    fold_bias: mx.array,
) -> Tuple[mx.array, mx.array]:
    """1-launch register-256 SLC-hot 4-bit MarkovHead GEMV + softcap + argmax + top1_prob (0 logit writes!)."""
    n_tg = 160
    num_sg = 4
    nt = num_sg * 32
    s1 = _get_markov_q4_softcap_argmax_stage1_kernel(n_tg, num_sg)
    s2 = _get_markov_q4_softcap_argmax_stage2_kernel(n_tg)
    pm, ps, pi = s1(
        inputs=[latent.reshape(256), fw_q, fw_s, fw_b, base_row, fold_bias],
        grid=(n_tg * nt, 1, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(n_tg,), (n_tg,), (n_tg,)],
        output_dtypes=[mx.float32, mx.float32, mx.uint32],
    )
    oi, op = s2(
        inputs=[pm, ps, pi],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1,), (1,)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    return oi[0], op[0]


__all__ = [
    "dynamic_short_conv",
    "flash_prefill_gqa_rel_sink",
    "fused_attnres_matmul_msggate_norm_mix2304_nblk",
    "fused_attnres_msggate_norm_mix2304",
    "fused_attnres_norm_mix2304_nblk",
    "fused_attnres_rowpar_msggate_norm_mix2304",
    "fused_attnres_rowpar_msggate_norm_mix2304_nblk",
    "fused_inv1152_swiglu_fwd1152",
    "fused_inv2304_sconv_res",
    "fused_inv2304_sconv_res_to_mlp",
    "fused_kv_inv1024_sconv_norm",
    "fused_markov_q4_softcap_argmax_prob",
    "fused_pass_messages",
    "fused_pass_messages_nblk",
    "fused_qg_inv3072_clip",
    "fused_qkvg_post_proj",
    "fused_rel_sink_prep",
    "fused_router_32tg_topk8_dedup",
    "fused_sigmoid_topk8_router",
    "fused_top8_inv2304",
    "fused_top8_inv2304_sconv_res",
    "fused_topk_inv2304",
    "fused_vocab_softcap_argmax_prob",
    "gqa_online_decode",
    "gqa_online_decode_rel",
    "gqa_online_verify_ring_virtual_rel",
    "resolve_inkling_sparse_global_prefill_budget",
    "sparse_global_prefill_gqa_rel_sink",
    "static_short_conv",
]
