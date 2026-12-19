"""Rung 3 Fused Metal Decode Kernels for Qwen4-35B-A3B (HyperConnections, GDN, QSA).

Collapses ~1,300+ small elementwise/Basis Metal dispatches per token across:
  1. 81x 4-stream HyperConnections:
       - `fused_hc_prologue_8192`: 4-group zero-centered RMSNorm + block_inject_weight (4x8192) + fwd_Basis_8192
       - `fused_hc_mid_rht256_silu_rht256`: 1-SG register-only inv_Basis_256 -> silu(x/4) -> fwd_Basis_256
       - `fused_hc_epilogue_rht8192_mix`: inv_Basis_8192 -> sigmoid(up) * normed -> 4-stream mean -> (2048,) BF16
       - `fused_hc_residual_inject_8192`: hyper_in + sub_out * inj_w -> (8192,) BF16
  2. 30x GDN Output:
       - `fused_gdn_norm_sigmoid_rht4096`: per-head-128 RMSNorm * weight * sigmoid(z) + fwd_Basis_4096
  3. 10x QSA Output:
       - `fused_qsa_gate_rht4096`: attn * sigmoid(gate) + fwd_Basis_4096
"""

from __future__ import annotations

import functools
import math
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import mlx.core as mx
from mlx_lm.models.gated_delta import gated_delta_kernel as _mlx_lm_gated_delta_kernel

from coastline_mlx.kernels.gdn_deferred import (
    MAX_DEFERRED_REPLAY,
    can_use_deferred_gdn_kernel,
    deferred_gdn_enabled,
    fused_gated_delta_deferred_step,
    replay_gated_delta_state,
)
from coastline_mlx.kernels.gdn_prefill_opt import (
    _reference_gdn_verify_tree,
    fused_gdn_commit_4row,
    fused_gdn_verify_4row,
    fused_gdn_verify_tree_s1,
    fused_gdn_verify_tree_s3,
    gdn_verify_4row_enabled,
)
from coastline_mlx.qwen4.basis import _FWHT_POW2_HEADER


# ==============================================================================
# 1. Fused HyperConnection Kernels (B = 1 Decode)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_fused_hc_prologue_8192_kernel(with_inject: bool):
    """Single-TG (16 SGs x 512 = 512 threads, 32 KB TG SRAM):
      1. 4-group (group_size=2048) zero-centered FP32 RMSNorm -> `normed_out` (8192,) BF16
      2. Optional: `inj_w[s] = 2 * sigmoid((normed_out @ block_inject_w[s]) / 4)` -> `inj_w` (4,) BF16
      3. `fwd_Basis_8192(normed_out)` -> `normed_rot` (8192,) FP32
    """
    scale_8192 = 1.0 / math.sqrt(8192.0)
    inject_decl = ""
    inject_body = ""
    if with_inject:
        inject_body = """
        // Compute dot product with block_inject_w[0..3] over this SG's 512 elements using smem[0][0..63]
        MLX_MTL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            float d_acc = 0.0f;
            const device bfloat16_t* wj = block_inject_w + ulong(j) * 8192ul + ulong(block_off);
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
            inj_w[tid] = bfloat16_t(val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
    else:
        inject_body = ""

    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..511
        uint sg = tid >> 5;                          // 0..15 (4 SGs per 2048-stream!)
        uint lane = tid & 31u;
        uint stream = sg >> 2;                       // 0..3
        uint sub_sg = sg & 3u;                       // 0..3 within stream
        uint block_off = sg * 512u;

        threadgroup float smem[16][512];             // Exact 32,768 B (reused for reductions before FWHT!)

        // Step 1: Load 16 elements/lane & compute partial sum of squares for stream RMSNorm
        float raw_v[16];
        float sq_sum = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            float xv = float(hyper_in[block_off + c]);
            raw_v[i] = xv;
            sq_sum = metal::fma(xv, xv, sq_sum);
        }}
        float s_sq = metal::simd_sum(sq_sum);
        if (lane == 0u) smem[0][stream * 4u + sub_sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float stream_sq = smem[0][stream * 4u + 0u] + smem[0][stream * 4u + 1u] + smem[0][stream * 4u + 2u] + smem[0][stream * 4u + 3u];
        float rrms = metal::rsqrt(stream_sq * (1.0f / 2048.0f) + eps[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Apply zero-centered RMSNorm (1 + w) and write BF16 normed_out + prepare Basis_8192 input
        float norm_v[16];
        float v[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            float nv = float(bfloat16_t(raw_v[i] * rrms * hc_norm_w1[col]));
            norm_v[i] = nv;
            normed_out[col] = bfloat16_t(nv);
            v[i] = nv * signs_8192[col];
        }}
        {inject_body}

        // Stage 1 of FWHT_8192 (inner FWHT_512 per SG)
        fwht_512_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            smem[sg][c] = v[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 2 of FWHT_8192 (outer FWHT_16 across 16 SGs, 1 col/thread for tid=0..511)
        float u[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint b = 0u; b < 16u; ++b) u[b] = smem[b][tid];
        fwht_16_in_reg(u);
        MLX_MTL_PRAGMA_UNROLL
        for (uint b = 0u; b < 16u; ++b) {{
            normed_rot[b * 512u + tid] = u[b] * {scale_8192:.9g}f;
        }}
    """
    in_names = ["hyper_in", "hc_norm_w1", "signs_8192", "eps"]
    out_names = ["normed_out", "normed_rot"]
    if with_inject:
        in_names.append("block_inject_w")
        out_names.append("inj_w")
    return mx.fast.metal_kernel(
        name=f"qwen4_fused_hc_prologue_8192_{'inj' if with_inject else 'noinj'}",
        input_names=in_names,
        output_names=out_names,
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


_EPS_CACHE: dict[float, mx.array] = {}


def _get_eps_arr(eps: float) -> mx.array:
    arr = _EPS_CACHE.get(eps)
    if arr is None:
        arr = mx.array([eps], dtype=mx.float32)
        _EPS_CACHE[eps] = arr
    return arr


def fused_hc_prologue_8192(
    hyper_in: mx.array,
    hc_norm_w1: mx.array,
    signs_8192: mx.array,
    eps: float,
    block_inject_w: mx.array | None = None,
):
    """Fused HC norm + optional inject weights + fwd_Basis_8192 for B=1."""
    eps_arr = _get_eps_arr(eps)
    x1 = hyper_in.reshape(8192)
    if block_inject_w is not None:
        k = _get_fused_hc_prologue_8192_kernel(True)
        normed_out, normed_rot, inj_w = k(
            inputs=[x1, hc_norm_w1, signs_8192, eps_arr, block_inject_w],
            grid=(512, 1, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(8192,), (8192,), (4,)],
            output_dtypes=[mx.bfloat16, mx.float32, mx.bfloat16],
        )
        return normed_out, normed_rot, inj_w
    k = _get_fused_hc_prologue_8192_kernel(False)
    normed_out, normed_rot = k(
        inputs=[x1, hc_norm_w1, signs_8192, eps_arr],
        grid=(512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(8192,), (8192,)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return normed_out, normed_rot, None


@functools.lru_cache(maxsize=None)
def _get_fused_hc_mid_rht256_silu_rht256_kernel():
    """1-SG register-only inv_Basis_256 -> silu(x / 4.0) -> fwd_Basis_256 (0 B TG SRAM, < 2 us!)."""
    source = r"""
        uint lane = thread_position_in_threadgroup.x; // 0..31 (8 floats/lane)
        float v[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            uint col = i * 32u + lane;
            v[i] = float(down_rot[col]);
        }
        fwht_256_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            uint col = i * 32u + lane;
            float x = (v[i] * 0.0625f * signs_left[col]) * 0.25f;
            float act = float(bfloat16_t(x / (1.0f + metal::exp(-x))));
            v[i] = act * signs_right[col];
        }
        fwht_256_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {
            uint col = i * 32u + lane;
            out[col] = v[i] * 0.0625f;
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_hc_mid_256",
        input_names=["down_rot", "signs_left", "signs_right"],
        output_names=["out"],
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


def fused_hc_mid_rht256_silu_rht256(
    down_rot: mx.array,
    signs_left: mx.array,
    signs_right: mx.array,
) -> mx.array:
    k = _get_fused_hc_mid_rht256_silu_rht256_kernel()
    return k(
        inputs=[down_rot.reshape(256).astype(mx.float32), signs_left, signs_right],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(256,)],
        output_dtypes=[mx.float32],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_fused_hc_epilogue_rht8192_mix_kernel():
    """Single-TG (16 SGs x 512, 32 KB TG SRAM): inv_Basis_8192(up_rot) -> sigmoid(up) * normed -> 4-stream mean (2048,)."""
    scale_8192 = 1.0 / math.sqrt(8192.0)
    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..511
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint block_off = sg * 512u;

        threadgroup float smem[16][512];

        float v[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            v[i] = float(up_rot[block_off + c]);
        }}
        fwht_512_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {{
            uint c = i * 32u + lane;
            smem[sg][c] = v[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 2: outer FWHT_16 -> 16 outputs for column `tid` across 4 streams x 4 sub-blocks (512 each)
        // Notice: col = b * 512 + tid. Stream s = b >> 2 (0..3), local_in_2048 = (b & 3) * 512 + tid!
        float u[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint b = 0u; b < 16u; ++b) u[b] = smem[b][tid];
        fwht_16_in_reg(u);

        // For each of the 4 sub-blocks `sub in 0..3` of 512 elements in [0..2047], average across streams s=0..3!
        MLX_MTL_PRAGMA_UNROLL
        for (uint sub = 0u; sub < 4u; ++sub) {{
            float acc = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint s = 0u; s < 4u; ++s) {{
                uint b = s * 4u + sub;
                uint col = b * 512u + tid;
                float up_val = u[b] * {scale_8192:.9g}f * signs_left_8192[col];
                float sig_w = float(bfloat16_t(1.0f / (1.0f + metal::exp(-up_val))));
                acc += float(bfloat16_t(sig_w * float(normed[col])));
            }}
            mixed_out[sub * 512u + tid] = bfloat16_t(acc * 0.25f);
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_hc_epilogue_8192_mix",
        input_names=["up_rot", "normed", "signs_left_8192"],
        output_names=["mixed_out"],
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


def fused_hc_epilogue_rht8192_mix(
    up_rot: mx.array,
    normed: mx.array,
    signs_left_8192: mx.array,
) -> mx.array:
    k = _get_fused_hc_epilogue_rht8192_mix_kernel()
    return k(
        inputs=[up_rot.reshape(8192).astype(mx.float32), normed.reshape(8192), signs_left_8192],
        grid=(512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(1, 1, 2048)],
        output_dtypes=[mx.bfloat16],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_fused_hc_residual_inject_8192_kernel():
    """1-kernel 4-stream residual update: hyper_out[s*2048 + i] = hyper_in[s*2048 + i] + sub_out[i] * inj_w[s]."""
    source = r"""
        uint idx = thread_position_in_grid.x; // 0..2047
        float sub = float(sub_out[idx]);
        float w0 = float(inj_w[0]);
        float w1 = float(inj_w[1]);
        float w2 = float(inj_w[2]);
        float w3 = float(inj_w[3]);
        hyper_out[0u * 2048u + idx] = bfloat16_t(float(hyper_in[0u * 2048u + idx]) + float(bfloat16_t(sub * w0)));
        hyper_out[1u * 2048u + idx] = bfloat16_t(float(hyper_in[1u * 2048u + idx]) + float(bfloat16_t(sub * w1)));
        hyper_out[2u * 2048u + idx] = bfloat16_t(float(hyper_in[2u * 2048u + idx]) + float(bfloat16_t(sub * w2)));
        hyper_out[3u * 2048u + idx] = bfloat16_t(float(hyper_in[3u * 2048u + idx]) + float(bfloat16_t(sub * w3)));
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_hc_residual_8192",
        input_names=["hyper_in", "sub_out", "inj_w"],
        output_names=["hyper_out"],
        source=source,
        ensure_row_contiguous=True,
    )


def fused_hc_residual_inject_8192(hyper_in: mx.array, sub_out: mx.array, inj_w: mx.array) -> mx.array:
    k = _get_fused_hc_residual_inject_8192_kernel()
    return k(
        inputs=[hyper_in.reshape(8192), sub_out.reshape(2048), inj_w.reshape(4)],
        grid=(2048, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 1, 8192)],
        output_dtypes=[mx.bfloat16],
    )[0]


# ==============================================================================
# 2. Fused GDN Sigmoid-Gated RMSNorm + Basis_4096 & QSA Gate + Basis_4096
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_fused_gdn_norm_sigmoid_rht4096_kernel():
    """Single-TG (16 SGs x 256, 16 KB TG SRAM): per-head-128 RMSNorm * w * sigmoid(z) + fwd_Basis_4096."""
    scale_4096 = 1.0 / math.sqrt(4096.0)
    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..511
        uint sg = tid >> 5;                          // 0..15 (each SG owns 256 elements = 2 heads of 128!)
        uint lane = tid & 31u;
        uint block_off = sg * 256u;

        threadgroup float smem[16][256];

        // 2 heads of 128 per SG: head A = elements [0..127] (i=0..3), head B = elements [128..255] (i=4..7)
        float v[8];
        float sq_a = 0.0f, sq_b = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 4u; ++i) {{
            uint c = i * 32u + lane;
            float xv = float(x[block_off + c]);
            v[i] = xv;
            sq_a = metal::fma(xv, xv, sq_a);
        }}
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 4u; i < 8u; ++i) {{
            uint c = i * 32u + lane;
            float xv = float(x[block_off + c]);
            v[i] = xv;
            sq_b = metal::fma(xv, xv, sq_b);
        }}
        float rrms_a = metal::rsqrt(metal::simd_sum(sq_a) * (1.0f / 128.0f) + eps[0]);
        float rrms_b = metal::rsqrt(metal::simd_sum(sq_b) * (1.0f / 128.0f) + eps[0]);

        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 4u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            float nv = float(bfloat16_t(v[i] * rrms_a)) * float(norm_w[c]);
            float g = 1.0f / (1.0f + metal::exp(-float(z[col])));
            v[i] = float(bfloat16_t(nv * g)) * signs_4096[col];
        }}
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 4u; i < 8u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            float nv = float(bfloat16_t(v[i] * rrms_b)) * float(norm_w[c - 128u]);
            float g = 1.0f / (1.0f + metal::exp(-float(z[col])));
            v[i] = float(bfloat16_t(nv * g)) * signs_4096[col];
        }}

        fwht_256_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint c = i * 32u + lane;
            smem[sg][c] = v[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 256u) {{
            float u[16];
            MLX_MTL_PRAGMA_UNROLL
            for (uint b = 0u; b < 16u; ++b) u[b] = smem[b][tid];
            fwht_16_in_reg(u);
            MLX_MTL_PRAGMA_UNROLL
            for (uint b = 0u; b < 16u; ++b) {{
                out_rot[b * 256u + tid] = u[b] * {scale_4096:.9g}f;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_gdn_norm_sig_rht4096",
        input_names=["x", "z", "norm_w", "signs_4096", "eps"],
        output_names=["out_rot"],
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


def fused_gdn_norm_sigmoid_rht4096(
    x: mx.array,
    z: mx.array,
    norm_w: mx.array,
    signs_4096: mx.array,
    eps: float = 1e-6,
) -> mx.array:
    k = _get_fused_gdn_norm_sigmoid_rht4096_kernel()
    return k(
        inputs=[x.reshape(4096), z.reshape(4096), norm_w, signs_4096, _get_eps_arr(eps)],
        grid=(512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(1, 1, 4096)],
        output_dtypes=[mx.float32],
    )[0]


@functools.lru_cache(maxsize=None)
def _get_fused_qsa_gate_rht4096_kernel():
    """Single-TG (16 SGs x 256, 16 KB TG SRAM): attn * sigmoid(gate) + fwd_Basis_4096."""
    scale_4096 = 1.0 / math.sqrt(4096.0)
    source = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint block_off = sg * 256u;

        threadgroup float smem[16][256];

        float v[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint c = i * 32u + lane;
            uint col = block_off + c;
            float g = 1.0f / (1.0f + metal::exp(-float(gate[col])));
            v[i] = float(bfloat16_t(float(attn[col]) * g)) * signs_4096[col];
        }}
        fwht_256_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            uint c = i * 32u + lane;
            smem[sg][c] = v[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 256u) {{
            float u[16];
            MLX_MTL_PRAGMA_UNROLL
            for (uint b = 0u; b < 16u; ++b) u[b] = smem[b][tid];
            fwht_16_in_reg(u);
            MLX_MTL_PRAGMA_UNROLL
            for (uint b = 0u; b < 16u; ++b) {{
                out_rot[b * 256u + tid] = u[b] * {scale_4096:.9g}f;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name="qwen4_fused_qsa_gate_rht4096",
        input_names=["attn", "gate", "signs_4096"],
        output_names=["out_rot"],
        source=source,
        header=_FWHT_POW2_HEADER,
        ensure_row_contiguous=True,
    )


def fused_qsa_gate_rht4096(attn: mx.array, gate: mx.array, signs_4096: mx.array) -> mx.array:
    k = _get_fused_qsa_gate_rht4096_kernel()
    return k(
        inputs=[attn.reshape(4096), gate.reshape(4096), signs_4096],
        grid=(512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(1, 1, 4096)],
        output_dtypes=[mx.float32],
    )[0]


# ==============================================================================
# 3. Deferred In-Register Fused GDN Rollback Helpers for Qwen4-35B-A3B
#    (Hv=32, Hk=16, Dk=128, Dv=128, scalar g [B, T, Hv], hk = hv // 2 == hv >> 1)
# ==============================================================================


def get_qwen4_gdn_ssm_and_pending(
    layer_cache: Any,
) -> Tuple[Optional[mx.array], Optional[Tuple[mx.array, mx.array, mx.array, mx.array]]]:
    """Read `(base_ssm, pending_replay)` from a Qwen4 GDN layer cache WITHOUT flushing."""
    if layer_cache is None:
        return None, None
    if hasattr(layer_cache, "get_ssm_and_pending"):
        return layer_cache.get_ssm_and_pending()
    return layer_cache[1], getattr(layer_cache, "_pending_replay", None)


def set_qwen4_gdn_ssm_state(
    layer_cache: Any,
    state: Optional[mx.array],
    *,
    clear_pending: bool = True,
) -> None:
    """Write SSM state slot directly on a Qwen4 GDN layer cache (`CoastlineGDNCache` or `ArraysCache`)."""
    if layer_cache is None:
        return
    if hasattr(layer_cache, "set_ssm_state"):
        layer_cache.set_ssm_state(state, clear_pending=clear_pending)
    else:
        layer_cache[1] = state
        if clear_pending:
            layer_cache._pending_replay = None


def flush_qwen4_gdn_layer(layer_cache: Any) -> bool:
    """Materialize any deferred replay on a single Qwen4 GDN layer cache."""
    if layer_cache is None:
        return False
    if hasattr(layer_cache, "flush_deferred"):
        return bool(layer_cache.flush_deferred())
    pending = getattr(layer_cache, "_pending_replay", None)
    if pending is None:
        return False
    k_rep, v_rep, g_rep, beta_rep = pending
    b_p, t_p, hk_p, dk_p = (int(x) for x in k_rep.shape)
    hv_p, dv_p = int(v_rep.shape[2]), int(v_rep.shape[3])
    if (
        b_p == 1
        and 1 <= t_p <= 16
        and dk_p == 128
        and dv_p == 128
        and hv_p % hk_p == 0
        and gdn_verify_4row_enabled()
    ):
        layer_cache[1] = fused_gdn_commit_4row(
            k_rep, v_rep, g_rep, beta_rep, state_in=layer_cache[1]
        )
    else:
        layer_cache[1] = replay_gated_delta_state(
            k_rep, v_rep, g_rep, beta_rep, state_in=layer_cache[1]
        )
    layer_cache._pending_replay = None
    return True


def flush_qwen4_cache_deferred(cache: Any) -> int:
    """Materialize any deferred GDN replay across all linear layers of a `CoastlineQwen4Cache`."""
    if cache is None:
        return 0
    layers = cache.layer_caches if hasattr(cache, "layer_caches") else cache
    flushed = 0
    for c in layers:
        if flush_qwen4_gdn_layer(c):
            flushed += 1
    return flushed


def _extract_tree_gdn_meta(
    tree_meta: Any,
) -> Tuple[bool, int, Optional[Any], Optional[Any]]:
    """Extract `(is_tree, max_fork_slots, load_slots, save_slots)` from dict or dataclass `tree_meta`."""
    if isinstance(tree_meta, dict):
        load_slots = tree_meta.get("load_slots", tree_meta.get("gdn_load_slots"))
        save_slots = tree_meta.get("save_slots", tree_meta.get("gdn_save_slots"))
        max_fork_slots = tree_meta.get("max_fork_slots")
        is_tree_raw = tree_meta.get("is_tree")
    else:
        load_slots = getattr(tree_meta, "load_slots", getattr(tree_meta, "gdn_load_slots", None))
        save_slots = getattr(tree_meta, "save_slots", getattr(tree_meta, "gdn_save_slots", None))
        max_fork_slots = getattr(tree_meta, "max_fork_slots", None)
        is_tree_raw = getattr(tree_meta, "is_tree", None)

    if load_slots is None or save_slots is None:
        return False, 0, None, None

    if max_fork_slots is None:
        if isinstance(save_slots, mx.array):
            # Conservative 3-slot route without forcing a host sync when caller omitted max_fork_slots.
            eff_slots = 3
        else:
            eff_slots = max((int(s) + 1 for s in save_slots if 0 <= int(s) < 254), default=0)
    else:
        eff_slots = int(max_fork_slots)

    if is_tree_raw is None:
        is_tree = eff_slots > 0
    else:
        is_tree = bool(is_tree_raw)
    return is_tree, eff_slots, load_slots, save_slots


def qwen4_gdn_step_or_deferred(
    q_in: mx.array,
    k_in: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    layer_cache: Any,
    *,
    t1_f4_fn: Optional[Callable[..., Tuple[mx.array, mx.array]]] = None,
    write_state: bool = True,
    tree_meta: Optional[Any] = None,
) -> Tuple[mx.array, Optional[mx.array], mx.array, Optional[Tuple[mx.array, mx.array, mx.array, mx.array]]]:
    """Run Qwen4 GDN recurrence, fusing any pending deferred replay in registers (or tree verify).

    Matches `fused_gated_delta_t1_f4` and `mlx_lm.models.gated_delta.gated_delta_kernel`
    (`Hv=32, Hk=16, Dk=128, Dv=128`, scalar `g [B, T, Hv]`, grouped `hk = hv // 2`).

    When `tree_meta is not None` and represents a branching tree, flushes any `pending`
    replay first via `fused_gdn_commit_4row` so tree verify always starts from exact base
    state, then dispatches `fused_gdn_verify_tree_s1` (`max_fork_slots <= 1`) or
    `fused_gdn_verify_tree_s3` (`2 <= max_fork_slots <= 3`).

    Returns:
        `(out, new_state, base_ssm, pending_prefix)` where `(base_ssm, pending_prefix)`
        can be stored directly in `snap_out["pre_ssm"]` / `snap_out["pending_prefix"]`.
        `new_state` may be `None` when `write_state=False` and a 4-row/tree verify kernel runs.
    """
    state, pending = get_qwen4_gdn_ssm_and_pending(layer_cache)
    B, L, Hk, Dk = (int(x) for x in q_in.shape)
    Hv, Dv = int(v.shape[2]), int(v.shape[3])
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)

    if tree_meta is not None:
        is_tree, max_fork_slots, load_slots, save_slots = _extract_tree_gdn_meta(tree_meta)
        if is_tree and load_slots is not None and save_slots is not None:
            if pending is not None:
                kp, vp, gp, bp = pending
                if (
                    int(kp.shape[0]) == 1
                    and 1 <= int(kp.shape[1]) <= 16
                    and int(kp.shape[-1]) == 128
                    and int(vp.shape[-1]) == 128
                    and int(vp.shape[2]) % int(kp.shape[2]) == 0
                    and gdn_verify_4row_enabled()
                ):
                    state = fused_gdn_commit_4row(kp, vp, gp, bp, state_in=state)
                else:
                    state = replay_gated_delta_state(kp, vp, gp, bp, state_in=state)
                set_qwen4_gdn_ssm_state(layer_cache, state, clear_pending=True)
                pending = None

            if (
                B == 1
                and 1 <= L <= 16
                and Dk == 128
                and Dv == 128
                and Hv % Hk == 0
                and gdn_verify_4row_enabled()
            ):
                if max_fork_slots <= 1:
                    out, new_state = fused_gdn_verify_tree_s1(
                        q_in,
                        k_in,
                        v,
                        g,
                        beta,
                        state,
                        load_slots,
                        save_slots,
                        write_state=bool(write_state),
                    )
                elif max_fork_slots <= 3:
                    out, new_state = fused_gdn_verify_tree_s3(
                        q_in,
                        k_in,
                        v,
                        g,
                        beta,
                        state,
                        load_slots,
                        save_slots,
                        write_state=bool(write_state),
                    )
                else:
                    out, new_state = _reference_gdn_verify_tree(
                        q_in,
                        k_in,
                        v,
                        g,
                        beta,
                        state,
                        load_slots,
                        save_slots,
                        write_state=bool(write_state),
                    )
            else:
                out, new_state = _reference_gdn_verify_tree(
                    q_in,
                    k_in,
                    v,
                    g,
                    beta,
                    state,
                    load_slots,
                    save_slots,
                    write_state=bool(write_state),
                )
            return out, new_state, state, None

    if pending is not None:
        out, new_state = fused_gated_delta_deferred_step(
            q_in, k_in, v, g, beta, state, *pending
        )
    elif t1_f4_fn is not None:
        out, new_state = t1_f4_fn(q_in, k_in, v, g, beta, state)
    elif (
        B == 1
        and 2 <= L <= 16
        and Dk == 128
        and Dv == 128
        and Hv % Hk == 0
        and gdn_verify_4row_enabled()
    ):
        out, new_state = fused_gdn_verify_4row(
            q_in, k_in, v, g, beta, state, write_state=bool(write_state)
        )
    else:
        out, new_state = _mlx_lm_gated_delta_kernel(q_in, k_in, v, g, beta, state, mask=None)

    return out, new_state, state, pending


def qwen4_gdn_rollback_layer(
    layer_cache: Any,
    snap: Dict[str, Any],
    keep: int,
    verify_len: int,
    commit_indices: Optional[Sequence[int]] = None,
) -> None:
    """Roll back one Qwen4 GDN layer's SSM state using deferred in-register replay.

    `keep` is the count of kept tokens from the verify block (`0 <= keep <= verify_len`).
    When `commit_indices` is provided (arbitrary strictly-ascending tree path indices in
    `[0, verify_len)`), gathers `k_r`, `v_r`, `g_r`, `b_r` along `commit_indices` instead of
    slicing `[:, :keep]`.
    On `0 < eff_keep < verify_len` (and `total_keep <= MAX_DEFERRED_REPLAY`), leaves the
    base SSM untouched at `snap["pre_ssm"]` (0 DRAM state write!) and stashes only
    the tiny pending replay inputs on `layer_cache._pending_replay`.
    When `snap.get("state_written") is False`, commits or defers even when `eff_keep == verify_len`.
    """
    verify_len = int(verify_len)
    idx_list: Optional[list[int]] = None
    if commit_indices is not None:
        idx_list = [int(i) for i in commit_indices]
        for pos_i, idx in enumerate(idx_list):
            if idx < 0 or idx >= verify_len:
                raise ValueError(
                    f"commit_indices[{pos_i}]={idx} out of range [0, {verify_len})"
                )
            if pos_i > 0 and idx <= idx_list[pos_i - 1]:
                raise ValueError(f"commit_indices must be strictly ascending, got {idx_list}")
        keep = len(idx_list)
        is_linear_full = idx_list == list(range(verify_len))
    else:
        keep = int(keep)
        is_linear_full = keep >= verify_len

    if is_linear_full and snap.get("state_written", True):
        if hasattr(layer_cache, "set_ssm_state"):
            layer_cache.set_ssm_state(layer_cache.raw_ssm_state, clear_pending=True)
        else:
            layer_cache._pending_replay = None
        return

    pre_ssm = snap["pre_ssm"]
    pending_prefix = snap.get("pending_prefix")

    if keep == 0:
        if pending_prefix is not None:
            if deferred_gdn_enabled() and can_use_deferred_gdn_kernel(int(pending_prefix[0].shape[-1])):
                set_qwen4_gdn_ssm_state(layer_cache, pre_ssm, clear_pending=False)
                layer_cache._pending_replay = pending_prefix
            else:
                kp, vp, gp, bp = pending_prefix
                if (
                    int(kp.shape[0]) == 1
                    and 1 <= int(kp.shape[1]) <= 16
                    and int(kp.shape[-1]) == 128
                    and int(vp.shape[-1]) == 128
                    and int(vp.shape[2]) % int(kp.shape[2]) == 0
                    and gdn_verify_4row_enabled()
                ):
                    rewound = fused_gdn_commit_4row(kp, vp, gp, bp, state_in=pre_ssm)
                else:
                    rewound = replay_gated_delta_state(kp, vp, gp, bp, state_in=pre_ssm)
                set_qwen4_gdn_ssm_state(layer_cache, rewound, clear_pending=True)
        else:
            set_qwen4_gdn_ssm_state(layer_cache, pre_ssm, clear_pending=True)
        return

    replay_args = snap.get("replay_args")
    if replay_args is not None:
        if len(replay_args) == 5:
            _q_r, k_r, v_r, g_r, b_r = replay_args
        else:
            k_r, v_r, g_r, b_r = replay_args

        if idx_list is not None and idx_list != list(range(keep)):
            idx_mx = mx.array(idx_list, dtype=mx.int32)
            k_sel = mx.take(k_r, idx_mx, axis=1)
            v_sel = mx.take(v_r, idx_mx, axis=1)
            g_sel = mx.take(g_r, idx_mx, axis=1)
            b_sel = mx.take(b_r, idx_mx, axis=1)
        else:
            k_sel = k_r[:, :keep]
            v_sel = v_r[:, :keep]
            g_sel = g_r[:, :keep]
            b_sel = b_r[:, :keep]

        if pending_prefix is not None:
            kp, vp, gp, bp = pending_prefix
            k_tot = mx.concatenate([kp, k_sel], axis=1)
            v_tot = mx.concatenate([vp, v_sel], axis=1)
            g_tot = mx.concatenate([gp, g_sel], axis=1)
            b_tot = mx.concatenate([bp, b_sel], axis=1)
        else:
            k_tot = k_sel
            v_tot = v_sel
            g_tot = g_sel
            b_tot = b_sel

        total_keep = int(k_tot.shape[1])
        head_k_dim = int(k_tot.shape[-1])
        if (
            deferred_gdn_enabled()
            and total_keep <= MAX_DEFERRED_REPLAY
            and can_use_deferred_gdn_kernel(head_k_dim)
        ):
            set_qwen4_gdn_ssm_state(layer_cache, pre_ssm, clear_pending=False)
            layer_cache._pending_replay = (
                mx.contiguous(k_tot),
                mx.contiguous(v_tot),
                mx.contiguous(g_tot),
                mx.contiguous(b_tot),
            )
        elif (
            int(k_tot.shape[0]) == 1
            and 1 <= total_keep <= 16
            and head_k_dim == 128
            and int(v_tot.shape[-1]) == 128
            and int(v_tot.shape[2]) % int(k_tot.shape[2]) == 0
            and gdn_verify_4row_enabled()
        ):
            rewound = fused_gdn_commit_4row(k_tot, v_tot, g_tot, b_tot, state_in=pre_ssm)
            set_qwen4_gdn_ssm_state(layer_cache, rewound, clear_pending=True)
        else:
            rewound = replay_gated_delta_state(k_tot, v_tot, g_tot, b_tot, state_in=pre_ssm)
            set_qwen4_gdn_ssm_state(layer_cache, rewound, clear_pending=True)
        return

    ssm_snaps = snap.get("ssm_snaps")
    if ssm_snaps is None:
        raise RuntimeError(
            f"Missing GDN ssm_snaps/replay_args at keep={keep}, verify_len={verify_len}."
        )
    snap_idx = idx_list[-1] if idx_list is not None else (keep - 1)
    set_qwen4_gdn_ssm_state(layer_cache, mx.contiguous(ssm_snaps[snap_idx]), clear_pending=True)


__all__ = [
    "MAX_DEFERRED_REPLAY",
    "deferred_gdn_enabled",
    "flush_qwen4_cache_deferred",
    "flush_qwen4_gdn_layer",
    "fused_gated_delta_deferred_step",
    "fused_gdn_norm_sigmoid_rht4096",
    "fused_hc_epilogue_rht8192_mix",
    "fused_hc_mid_rht256_silu_rht256",
    "fused_hc_prologue_8192",
    "fused_hc_residual_inject_8192",
    "fused_qsa_gate_rht4096",
    "get_qwen4_gdn_ssm_and_pending",
    "qwen4_gdn_rollback_layer",
    "qwen4_gdn_step_or_deferred",
    "replay_gated_delta_state",
    "set_qwen4_gdn_ssm_state",
]
