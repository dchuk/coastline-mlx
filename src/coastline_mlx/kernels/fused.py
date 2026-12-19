"""Fused Apple Silicon Metal decode kernels for Qwen3.8-27B Coastline MLX.

Eliminates ~900 tiny MLX kernel launches per decode token across the 48 GatedDeltaNet
layers and 16 Full Gated Attention layers by fusing multi-op sequences into single
register-/threadgroup-resident Metal kernels with FP32 internal accumulation:

  1. `fused_gdn_pre_delta_decode` (48 layers, `L == 1`) &
     `fused_gdn_pre_delta_multi` (48 layers, `L >= 1` verify):
       Causal depthwise conv1d (`K=4`) + conv-state shift (or full `conv_history`
       `[B, 3 + L, conv_dim]` for exact speculative rollback) + SiLU + Q/K/V split
       + FP32 L2-norm on Q (with `Dk**-0.5` readout scale) and K
       + FP32 decay `g` (`exp(-exp(A_log) * softplus(a + dt_bias))`) and `beta` (`sigmoid(b)`).
       Launches 80 SIMD-groups per token (`16 Q + 16 K + 48 V`), 0 B TG mem, 0 barriers.

  1b. `fused_gated_delta_with_snapshots` (48 layers, `L >= 2` speculative verify):
       Bit-exact FP32 Gated DeltaNet recurrence matching `mlx_lm.models.gated_delta`
       that additionally records intermediate recurrent states after steps `0 .. T - 2`
       into `state_snaps[max(T - 1, 1), B, Hv, Dv, Dk]` for exact rollback.

  2. `fused_rmsnorm_gated_basis_6144` (48 layers):
       `H_R(6144).apply_last(RMSNormGated(x, z, weight, eps).reshape(*lead, 6144))`
       using 8-lane sub-warp RMSNorm (NO `+ 1.0`!) + SiLU gate + SignVector signs
       + in-register `fwht_512_simd` + 24 KB TG-resident Factor-12 matvec.
       Single 384-thread (12 SIMD-groups) kernel, 1 barrier, 16 live floats/thread.

  3. `fused_attn_gate_basis_6144` (16 layers):
       `H_R(6144).apply_last((attn_out * sigmoid(gate)).reshape(*lead, 6144))`
       using striped coalesced I/O + `fwht_512_simd` + 24 KB TG-resident Factor-12 matvec.
       Single 384-thread (12 SIMD-groups) kernel, 1 barrier, 0 TG bank conflicts.

  4. `fused_qknorm_rope_decode` (`L == 1`) & `fused_qknorm_rope_multi` (`L >= 1`):
       Interleaved `q_proj` split `[B, L, 24, 512] -> (q, gate)` + zero-centered FP32
       `q_norm` & `k_norm` (`weight_plus_1`) + head transpose + partial NeoX RoPE
       (`rotary_dim=64`, `rope_theta=10_000_000.0`, dynamic `offset + t`).
       Launches 28 SIMD-groups per token (`24 Q + 4 K`), 0 B TG mem, 0 barriers, 0 RoPE shuffles.
"""

from __future__ import annotations

import functools
import math
from typing import Dict, Optional, Sequence, Tuple, Union

import mlx.core as mx

from coastline_mlx.kernels.transforms import _FWHT_HEADER

# ---------------------------------------------------------------------------
# Common Metal math helpers (exact overflow-safe FP32 activations)
# ---------------------------------------------------------------------------

_FUSED_MATH_HEADER = r"""
// Overflow- and underflow-safe FP32 logistic sigmoid: 1 / (1 + exp(-x)).
static inline float coastline_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        float e = (x > 88.0f) ? 0.0f : metal::exp(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = (x < -88.0f) ? 0.0f : metal::exp(x);
        return e / (1.0f + e);
    }
}

// Overflow-safe FP32 SiLU (Swish): x * sigmoid(x).
static inline float coastline_silu_f32(float x) {
    return x * coastline_sigmoid_f32(x);
}

// Exact overflow-safe FP32 softplus: log(1 + exp(x)) == logaddexp(x, 0).
static inline float coastline_softplus_f32(float x) {
    float ax = metal::fabs(x);
    float t = (ax > 88.0f) ? 0.0f : metal::exp(-ax);
    float lp = (t < 1e-3f)
        ? (t * metal::fma(t, metal::fma(t, 0.33333334f, -0.5f), 1.0f))
        : metal::log(1.0f + t);
    return (x > 0.0f) ? (x + lp) : lp;
}
"""

_FUSED_Basis_HEADER = _FWHT_HEADER + "\n" + _FUSED_MATH_HEADER


# ---------------------------------------------------------------------------
# Small cached 1-element FP32 scalar buffers (avoids template float args)
# ---------------------------------------------------------------------------

_F32_BUF_CACHE: Dict[float, mx.array] = {}


def _get_f32_buf(val: float) -> mx.array:
    key = float(val)
    buf = _F32_BUF_CACHE.get(key)
    if buf is None:
        buf = mx.array([key], dtype=mx.float32)
        _F32_BUF_CACHE[key] = buf
    return buf


def _ensure_fp32(arr: mx.array) -> mx.array:
    return arr if arr.dtype == mx.float32 else arr.astype(mx.float32)


# ==============================================================================
# 1. Fused GatedDeltaNet Pre-Delta Decode Kernel
#    conv1d(K=4) + conv_state shift + SiLU + Q/K L2-norm (+ Dk**-0.5) + g/beta
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_kernel_gdn_pre_delta_decode(
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
):
    """Build cached single-token GatedDeltaNet pre-delta Metal kernel.

    Grid: `(total_heads * 32, B, 1)`, threadgroup: `(32, 1, 1)` where
    `total_heads = 2 * num_k_heads + num_v_heads` (80 TGs for Qwen3.8-27B = 2.00 waves
    across 40 M4 Max GPU cores). Zero threadgroup memory, zero barriers.
    """
    key_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim
    conv_dim = 2 * key_dim + value_dim
    elems_k = head_k_dim // 32
    elems_v = head_v_dim // 32
    inv_sqrt_dk_str = f"{1.0 / math.sqrt(float(head_k_dim)):.17g}f"

    source = f"""
        const uint tg_x = threadgroup_position_in_grid.x;
        const uint b_idx = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;

        const ulong cs_base = ulong(b_idx) * {3 * conv_dim}ul;
        const ulong qkv_base = ulong(b_idx) * {conv_dim}ul;

        if (tg_x < {num_k_heads}u) {{
            // Q head: depthwise conv1d (K=4) + state shift + SiLU + L2-norm * (Dk**-0.5)
            const uint h = tg_x;
            const uint ch_base = h * {head_k_dim}u;
            float v[{elems_k}];
            float local_sq = 0.0f;

            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems_k}u; ++i) {{
                uint c = i * 32u + lane;
                uint ch = ch_base + c;

                T_IO r0 = conv_state[cs_base + ulong(ch)];
                T_IO r1 = conv_state[cs_base + {conv_dim}ul + ulong(ch)];
                T_IO r2 = conv_state[cs_base + {2 * conv_dim}ul + ulong(ch)];
                T_IO r3 = mixed_qkv[qkv_base + ulong(ch)];

                new_conv_state[cs_base + ulong(ch)] = r1;
                new_conv_state[cs_base + {conv_dim}ul + ulong(ch)] = r2;
                new_conv_state[cs_base + {2 * conv_dim}ul + ulong(ch)] = r3;

                const ulong w_off = ulong(ch) * 4ul;
                T_W w0 = conv_weight_2d[w_off];
                T_W w1 = conv_weight_2d[w_off + 1ul];
                T_W w2 = conv_weight_2d[w_off + 2ul];
                T_W w3 = conv_weight_2d[w_off + 3ul];

                float acc = float(r0) * float(w0);
                acc = metal::fma(float(r1), float(w1), acc);
                acc = metal::fma(float(r2), float(w2), acc);
                acc = metal::fma(float(r3), float(w3), acc);

                float sv = coastline_silu_f32(acc);
                v[i] = sv;
                local_sq = metal::fma(sv, sv, local_sq);
            }}

            float sum_sq = metal::simd_sum(local_sq);
            float inv = metal::rsqrt(sum_sq + 1e-6f) * {inv_sqrt_dk_str};
            const ulong q_head_base = ulong(b_idx) * {key_dim}ul + ulong(h) * {head_k_dim}ul;

            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems_k}u; ++i) {{
                uint c = i * 32u + lane;
                q_out[q_head_base + ulong(c)] = static_cast<T_IO>(v[i] * inv);
            }}
        }} else if (tg_x < {2 * num_k_heads}u) {{
            // K head: depthwise conv1d (K=4) + state shift + SiLU + L2-norm
            const uint h = tg_x - {num_k_heads}u;
            const uint ch_base = {key_dim}u + h * {head_k_dim}u;
            float v[{elems_k}];
            float local_sq = 0.0f;

            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems_k}u; ++i) {{
                uint c = i * 32u + lane;
                uint ch = ch_base + c;

                T_IO r0 = conv_state[cs_base + ulong(ch)];
                T_IO r1 = conv_state[cs_base + {conv_dim}ul + ulong(ch)];
                T_IO r2 = conv_state[cs_base + {2 * conv_dim}ul + ulong(ch)];
                T_IO r3 = mixed_qkv[qkv_base + ulong(ch)];

                new_conv_state[cs_base + ulong(ch)] = r1;
                new_conv_state[cs_base + {conv_dim}ul + ulong(ch)] = r2;
                new_conv_state[cs_base + {2 * conv_dim}ul + ulong(ch)] = r3;

                const ulong w_off = ulong(ch) * 4ul;
                T_W w0 = conv_weight_2d[w_off];
                T_W w1 = conv_weight_2d[w_off + 1ul];
                T_W w2 = conv_weight_2d[w_off + 2ul];
                T_W w3 = conv_weight_2d[w_off + 3ul];

                float acc = float(r0) * float(w0);
                acc = metal::fma(float(r1), float(w1), acc);
                acc = metal::fma(float(r2), float(w2), acc);
                acc = metal::fma(float(r3), float(w3), acc);

                float sv = coastline_silu_f32(acc);
                v[i] = sv;
                local_sq = metal::fma(sv, sv, local_sq);
            }}

            float sum_sq = metal::simd_sum(local_sq);
            float inv = metal::rsqrt(sum_sq + 1e-6f);
            const ulong k_head_base = ulong(b_idx) * {key_dim}ul + ulong(h) * {head_k_dim}ul;

            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems_k}u; ++i) {{
                uint c = i * 32u + lane;
                k_out[k_head_base + ulong(c)] = static_cast<T_IO>(v[i] * inv);
            }}
        }} else {{
            // V head + scalar gates g (decay) & beta (update rate) for head hv
            const uint hv = tg_x - {2 * num_k_heads}u;
            const uint ch_base = {2 * key_dim}u + hv * {head_v_dim}u;
            const ulong v_head_base = ulong(b_idx) * {value_dim}ul + ulong(hv) * {head_v_dim}ul;

            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems_v}u; ++i) {{
                uint c = i * 32u + lane;
                uint ch = ch_base + c;

                T_IO r0 = conv_state[cs_base + ulong(ch)];
                T_IO r1 = conv_state[cs_base + {conv_dim}ul + ulong(ch)];
                T_IO r2 = conv_state[cs_base + {2 * conv_dim}ul + ulong(ch)];
                T_IO r3 = mixed_qkv[qkv_base + ulong(ch)];

                new_conv_state[cs_base + ulong(ch)] = r1;
                new_conv_state[cs_base + {conv_dim}ul + ulong(ch)] = r2;
                new_conv_state[cs_base + {2 * conv_dim}ul + ulong(ch)] = r3;

                const ulong w_off = ulong(ch) * 4ul;
                T_W w0 = conv_weight_2d[w_off];
                T_W w1 = conv_weight_2d[w_off + 1ul];
                T_W w2 = conv_weight_2d[w_off + 2ul];
                T_W w3 = conv_weight_2d[w_off + 3ul];

                float acc = float(r0) * float(w0);
                acc = metal::fma(float(r1), float(w1), acc);
                acc = metal::fma(float(r2), float(w2), acc);
                acc = metal::fma(float(r3), float(w3), acc);

                v_out[v_head_base + ulong(c)] = static_cast<T_IO>(coastline_silu_f32(acc));
            }}

            if (lane == 0u) {{
                const ulong ab_off = ulong(b_idx) * {num_v_heads}ul + ulong(hv);
                T_A ra = a_in[ab_off];
                T_B rb = b_in[ab_off];
                float x_sp = float(ra) + dt_bias[hv];
                float sp = coastline_softplus_f32(x_sp);
                float neg_a_sp = -metal::exp(A_log[hv]) * sp;
                g_out[ab_off] = (neg_a_sp < -104.0f) ? 0.0f : metal::exp(neg_a_sp);
                beta_out[ab_off] = coastline_sigmoid_f32(float(rb));
            }}
        }}
    """

    return mx.fast.metal_kernel(
        name=f"coastline_gdn_pre_delta_hk{num_k_heads}x{head_k_dim}_hv{num_v_heads}x{head_v_dim}",
        input_names=[
            "mixed_qkv",
            "a_in",
            "b_in",
            "conv_state",
            "conv_weight_2d",
            "A_log",
            "dt_bias",
        ],
        output_names=["q_out", "k_out", "v_out", "g_out", "beta_out", "new_conv_state"],
        source=source,
        header=_FUSED_MATH_HEADER,
        ensure_row_contiguous=True,
    )


def fused_gdn_pre_delta_decode(
    mixed_qkv: mx.array,
    a: mx.array,
    b: mx.array,
    conv_state: mx.array,
    conv_weight_2d: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    *,
    key_dim: int = 2048,
    value_dim: int = 6144,
    num_k_heads: int = 16,
    head_k_dim: int = 128,
    num_v_heads: int = 48,
    head_v_dim: int = 128,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Fused single-step (`L == 1`) GatedDeltaNet pre-delta Metal kernel.

    Replaces conv_state concat/slice, depthwise conv1d (`K=4`), SiLU, Q/K/V split,
    FP32 L2-norm on Q (with `head_k_dim**-0.5` readout scale) and K, and FP32
    `g`/`beta` gate computation with a single zero-barrier, zero-TG-mem kernel.

    Args:
        mixed_qkv: `[B, 1, conv_dim]` (or `[B, conv_dim]`), `conv_dim = 2*key_dim + value_dim`.
        a: `[B, 1, num_v_heads]` (or `[B, num_v_heads]`).
        b: `[B, 1, num_v_heads]` (or `[B, num_v_heads]`).
        conv_state: `[B, 3, conv_dim]` causal conv1d state (`K - 1 = 3` history steps).
        conv_weight_2d: `[conv_dim, 4]` (or `[conv_dim, 4, 1]`) depthwise conv1d weight.
        A_log: `[num_v_heads]` FP32 log-decay parameter.
        dt_bias: `[num_v_heads]` FP32 softplus bias.

    Returns:
        `(q, k, v, g, beta, new_conv_state)` with shapes:
          - `q`: `[B, 1, num_k_heads, head_k_dim]` (`mixed_qkv.dtype`)
          - `k`: `[B, 1, num_k_heads, head_k_dim]` (`mixed_qkv.dtype`)
          - `v`: `[B, 1, num_v_heads, head_v_dim]` (`mixed_qkv.dtype`)
          - `g`: `[B, 1, num_v_heads]` (`float32`)
          - `beta`: `[B, 1, num_v_heads]` (`float32`)
          - `new_conv_state`: `[B, 3, conv_dim]` (`mixed_qkv.dtype`)
    """
    if key_dim != num_k_heads * head_k_dim:
        raise ValueError(
            f"key_dim ({key_dim}) != num_k_heads * head_k_dim ({num_k_heads} * {head_k_dim})"
        )
    if value_dim != num_v_heads * head_v_dim:
        raise ValueError(
            f"value_dim ({value_dim}) != num_v_heads * head_v_dim ({num_v_heads} * {head_v_dim})"
        )
    if head_k_dim <= 0 or head_k_dim % 32 != 0:
        raise ValueError(f"head_k_dim must be a positive multiple of 32, got {head_k_dim}")
    if head_v_dim <= 0 or head_v_dim % 32 != 0:
        raise ValueError(f"head_v_dim must be a positive multiple of 32, got {head_v_dim}")

    conv_dim = 2 * key_dim + value_dim

    if mixed_qkv.ndim == 3:
        B, L, C = mixed_qkv.shape
        if L != 1 or C != conv_dim:
            raise ValueError(
                f"Expected mixed_qkv shape (B, 1, {conv_dim}), got {mixed_qkv.shape}"
            )
    elif mixed_qkv.ndim == 2:
        B, C = mixed_qkv.shape
        if C != conv_dim:
            raise ValueError(
                f"Expected mixed_qkv shape (B, {conv_dim}), got {mixed_qkv.shape}"
            )
    else:
        raise ValueError(f"Expected 2D or 3D mixed_qkv, got shape {mixed_qkv.shape}")

    if conv_state.shape != (B, 3, conv_dim):
        raise ValueError(
            f"Expected conv_state shape ({B}, 3, {conv_dim}), got {conv_state.shape}"
        )

    if conv_weight_2d.ndim == 3 and conv_weight_2d.shape == (conv_dim, 4, 1):
        w_2d = conv_weight_2d.reshape(conv_dim, 4)
    elif conv_weight_2d.shape == (conv_dim, 4):
        w_2d = conv_weight_2d
    else:
        raise ValueError(
            f"Expected conv_weight_2d shape ({conv_dim}, 4), got {conv_weight_2d.shape}"
        )

    if a.shape not in ((B, 1, num_v_heads), (B, num_v_heads)):
        raise ValueError(f"Expected a shape ({B}, 1, {num_v_heads}), got {a.shape}")
    if b.shape not in ((B, 1, num_v_heads), (B, num_v_heads)):
        raise ValueError(f"Expected b shape ({B}, 1, {num_v_heads}), got {b.shape}")
    if A_log.shape != (num_v_heads,):
        raise ValueError(f"Expected A_log shape ({num_v_heads},), got {A_log.shape}")
    if dt_bias.shape != (num_v_heads,):
        raise ValueError(f"Expected dt_bias shape ({num_v_heads},), got {dt_bias.shape}")

    io_dtype = mixed_qkv.dtype
    if B == 0:
        return (
            mx.zeros((0, 1, num_k_heads, head_k_dim), dtype=io_dtype),
            mx.zeros((0, 1, num_k_heads, head_k_dim), dtype=io_dtype),
            mx.zeros((0, 1, num_v_heads, head_v_dim), dtype=io_dtype),
            mx.zeros((0, 1, num_v_heads), dtype=mx.float32),
            mx.zeros((0, 1, num_v_heads), dtype=mx.float32),
            mx.zeros((0, 3, conv_dim), dtype=io_dtype),
        )

    qkv_2d = mixed_qkv.reshape(B, conv_dim)
    a_2d = a.reshape(B, num_v_heads)
    b_2d = b.reshape(B, num_v_heads)
    cs_in = conv_state if conv_state.dtype == io_dtype else conv_state.astype(io_dtype)
    A_log_f32 = _ensure_fp32(A_log)
    dt_bias_f32 = _ensure_fp32(dt_bias)

    total_heads = 2 * num_k_heads + num_v_heads
    kernel = _get_kernel_gdn_pre_delta_decode(
        num_k_heads, head_k_dim, num_v_heads, head_v_dim
    )
    q_out, k_out, v_out, g_out, beta_out, new_conv_state = kernel(
        inputs=[qkv_2d, a_2d, b_2d, cs_in, w_2d, A_log_f32, dt_bias_f32],
        output_shapes=[
            (B, 1, num_k_heads, head_k_dim),
            (B, 1, num_k_heads, head_k_dim),
            (B, 1, num_v_heads, head_v_dim),
            (B, 1, num_v_heads),
            (B, 1, num_v_heads),
            (B, 3, conv_dim),
        ],
        output_dtypes=[
            io_dtype,
            io_dtype,
            io_dtype,
            mx.float32,
            mx.float32,
            io_dtype,
        ],
        grid=(total_heads * 32, B, 1),
        threadgroup=(32, 1, 1),
        template=[
            ("T_IO", io_dtype),
            ("T_A", a_2d.dtype),
            ("T_B", b_2d.dtype),
            ("T_W", w_2d.dtype),
        ],
    )
    return q_out, k_out, v_out, g_out, beta_out, new_conv_state


# ==============================================================================
# 1b. Fused Multi-Token GatedDeltaNet Pre-Delta Kernel (`L >= 1`, e.g. `L=2..9`)
#     conv1d(K=4) + conv_history `[B, 3+L, C]` + SiLU + Q/K L2-norm + g/beta
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_kernel_gdn_pre_delta_multi(
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
):
    """Build cached multi-token GatedDeltaNet pre-delta Metal kernel (`L >= 1`).

    Grid: `(total_heads * 32, B * L, 1)`, threadgroup: `(32, 1, 1)` where
    `total_heads = 2 * num_k_heads + num_v_heads`. Computes depthwise causal conv1d
    (`K = 4`), SiLU, Q/K/V split, FP32 L2-norm (`q` scaled by `Dk**-0.5`), FP32 `g`/`beta`,
    and materializes `conv_history` of shape `[B, 3 + L, conv_dim]` in a single launch so
    `conv_state` after token `t` (`0 .. L - 1`) is `conv_history[:, t + 1 : t + 4, :]`.
    """
    key_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim
    conv_dim = 2 * key_dim + value_dim
    elems_k = head_k_dim // 32
    elems_v = head_v_dim // 32
    inv_sqrt_dk_str = f"{1.0 / math.sqrt(float(head_k_dim)):.17g}f"

    source = f"""
        const uint tg_x = threadgroup_position_in_grid.x;
        const uint bt_idx = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;

        const uint L_len = uint(mixed_qkv_shape[1]);
        const uint b_idx = bt_idx / L_len;
        const uint t = bt_idx % L_len;

        const ulong cs_base = ulong(b_idx) * {3 * conv_dim}ul;
        const ulong qkv_b_base = ulong(b_idx) * ulong(L_len) * {conv_dim}ul;
        const ulong hist_b_base = ulong(b_idx) * ulong(L_len + 3u) * {conv_dim}ul;

        // Uniform per-token causal tap row pointers (zero warp divergence)
        const device T_IO* p0 = (t < 3u)
            ? (conv_state + cs_base + ulong(t) * {conv_dim}ul)
            : (mixed_qkv + qkv_b_base + ulong(t - 3u) * {conv_dim}ul);
        const device T_IO* p1 = (t < 2u)
            ? (conv_state + cs_base + ulong(t + 1u) * {conv_dim}ul)
            : (mixed_qkv + qkv_b_base + ulong(t - 2u) * {conv_dim}ul);
        const device T_IO* p2 = (t < 1u)
            ? (conv_state + cs_base + ulong(t + 2u) * {conv_dim}ul)
            : (mixed_qkv + qkv_b_base + ulong(t - 1u) * {conv_dim}ul);
        const device T_IO* p3 = mixed_qkv + qkv_b_base + ulong(t) * {conv_dim}ul;

        device T_IO* hist_dst = conv_history + hist_b_base;

        if (tg_x < {num_k_heads}u) {{
            // Q head: depthwise conv1d (K=4) + conv_history + SiLU + L2-norm * (Dk**-0.5)
            const uint h = tg_x;
            const uint ch_base = h * {head_k_dim}u;
            float v[{elems_k}];
            float local_sq = 0.0f;

            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems_k}u; ++i) {{
                uint c = i * 32u + lane;
                uint ch = ch_base + c;

                T_IO r0 = p0[ch];
                T_IO r1 = p1[ch];
                T_IO r2 = p2[ch];
                T_IO r3 = p3[ch];

                if (t == 0u) {{
                    hist_dst[ulong(ch)] = r0;
                    hist_dst[{conv_dim}ul + ulong(ch)] = r1;
                    hist_dst[{2 * conv_dim}ul + ulong(ch)] = r2;
                    hist_dst[{3 * conv_dim}ul + ulong(ch)] = r3;
                }} else {{
                    hist_dst[ulong(t + 3u) * {conv_dim}ul + ulong(ch)] = r3;
                }}

                const ulong w_off = ulong(ch) * 4ul;
                T_W w0 = conv_weight_2d[w_off];
                T_W w1 = conv_weight_2d[w_off + 1ul];
                T_W w2 = conv_weight_2d[w_off + 2ul];
                T_W w3 = conv_weight_2d[w_off + 3ul];

                float acc = float(r0) * float(w0);
                acc = metal::fma(float(r1), float(w1), acc);
                acc = metal::fma(float(r2), float(w2), acc);
                acc = metal::fma(float(r3), float(w3), acc);

                float sv = coastline_silu_f32(acc);
                v[i] = sv;
                local_sq = metal::fma(sv, sv, local_sq);
            }}

            float sum_sq = metal::simd_sum(local_sq);
            float inv = metal::rsqrt(sum_sq + 1e-6f) * {inv_sqrt_dk_str};
            const ulong q_head_base = ulong(bt_idx) * {key_dim}ul + ulong(h) * {head_k_dim}ul;

            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems_k}u; ++i) {{
                uint c = i * 32u + lane;
                q_out[q_head_base + ulong(c)] = static_cast<T_IO>(v[i] * inv);
            }}
        }} else if (tg_x < {2 * num_k_heads}u) {{
            // K head: depthwise conv1d (K=4) + conv_history + SiLU + L2-norm
            const uint h = tg_x - {num_k_heads}u;
            const uint ch_base = {key_dim}u + h * {head_k_dim}u;
            float v[{elems_k}];
            float local_sq = 0.0f;

            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems_k}u; ++i) {{
                uint c = i * 32u + lane;
                uint ch = ch_base + c;

                T_IO r0 = p0[ch];
                T_IO r1 = p1[ch];
                T_IO r2 = p2[ch];
                T_IO r3 = p3[ch];

                if (t == 0u) {{
                    hist_dst[ulong(ch)] = r0;
                    hist_dst[{conv_dim}ul + ulong(ch)] = r1;
                    hist_dst[{2 * conv_dim}ul + ulong(ch)] = r2;
                    hist_dst[{3 * conv_dim}ul + ulong(ch)] = r3;
                }} else {{
                    hist_dst[ulong(t + 3u) * {conv_dim}ul + ulong(ch)] = r3;
                }}

                const ulong w_off = ulong(ch) * 4ul;
                T_W w0 = conv_weight_2d[w_off];
                T_W w1 = conv_weight_2d[w_off + 1ul];
                T_W w2 = conv_weight_2d[w_off + 2ul];
                T_W w3 = conv_weight_2d[w_off + 3ul];

                float acc = float(r0) * float(w0);
                acc = metal::fma(float(r1), float(w1), acc);
                acc = metal::fma(float(r2), float(w2), acc);
                acc = metal::fma(float(r3), float(w3), acc);

                float sv = coastline_silu_f32(acc);
                v[i] = sv;
                local_sq = metal::fma(sv, sv, local_sq);
            }}

            float sum_sq = metal::simd_sum(local_sq);
            float inv = metal::rsqrt(sum_sq + 1e-6f);
            const ulong k_head_base = ulong(bt_idx) * {key_dim}ul + ulong(h) * {head_k_dim}ul;

            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems_k}u; ++i) {{
                uint c = i * 32u + lane;
                k_out[k_head_base + ulong(c)] = static_cast<T_IO>(v[i] * inv);
            }}
        }} else {{
            // V head + scalar gates g (decay) & beta (update rate) for head hv
            const uint hv = tg_x - {2 * num_k_heads}u;
            const uint ch_base = {2 * key_dim}u + hv * {head_v_dim}u;
            const ulong v_head_base = ulong(bt_idx) * {value_dim}ul + ulong(hv) * {head_v_dim}ul;

            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < {elems_v}u; ++i) {{
                uint c = i * 32u + lane;
                uint ch = ch_base + c;

                T_IO r0 = p0[ch];
                T_IO r1 = p1[ch];
                T_IO r2 = p2[ch];
                T_IO r3 = p3[ch];

                if (t == 0u) {{
                    hist_dst[ulong(ch)] = r0;
                    hist_dst[{conv_dim}ul + ulong(ch)] = r1;
                    hist_dst[{2 * conv_dim}ul + ulong(ch)] = r2;
                    hist_dst[{3 * conv_dim}ul + ulong(ch)] = r3;
                }} else {{
                    hist_dst[ulong(t + 3u) * {conv_dim}ul + ulong(ch)] = r3;
                }}

                const ulong w_off = ulong(ch) * 4ul;
                T_W w0 = conv_weight_2d[w_off];
                T_W w1 = conv_weight_2d[w_off + 1ul];
                T_W w2 = conv_weight_2d[w_off + 2ul];
                T_W w3 = conv_weight_2d[w_off + 3ul];

                float acc = float(r0) * float(w0);
                acc = metal::fma(float(r1), float(w1), acc);
                acc = metal::fma(float(r2), float(w2), acc);
                acc = metal::fma(float(r3), float(w3), acc);

                v_out[v_head_base + ulong(c)] = static_cast<T_IO>(coastline_silu_f32(acc));
            }}

            if (lane == 0u) {{
                const ulong ab_off = ulong(bt_idx) * {num_v_heads}ul + ulong(hv);
                T_A ra = a_in[ab_off];
                T_B rb = b_in[ab_off];
                float x_sp = float(ra) + dt_bias[hv];
                float sp = coastline_softplus_f32(x_sp);
                float neg_a_sp = -metal::exp(A_log[hv]) * sp;
                g_out[ab_off] = (neg_a_sp < -104.0f) ? 0.0f : metal::exp(neg_a_sp);
                beta_out[ab_off] = coastline_sigmoid_f32(float(rb));
            }}
        }}
    """

    return mx.fast.metal_kernel(
        name=f"coastline_gdn_pre_delta_multi_hk{num_k_heads}x{head_k_dim}_hv{num_v_heads}x{head_v_dim}",
        input_names=[
            "mixed_qkv",
            "a_in",
            "b_in",
            "conv_state",
            "conv_weight_2d",
            "A_log",
            "dt_bias",
        ],
        output_names=["q_out", "k_out", "v_out", "g_out", "beta_out", "conv_history"],
        source=source,
        header=_FUSED_MATH_HEADER,
        ensure_row_contiguous=True,
    )


def fused_gdn_pre_delta_multi(
    mixed_qkv: mx.array,
    a: mx.array,
    b: mx.array,
    conv_state: mx.array,
    conv_weight_2d: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    *,
    key_dim: int = 2048,
    value_dim: int = 6144,
    num_k_heads: int = 16,
    head_k_dim: int = 128,
    num_v_heads: int = 48,
    head_v_dim: int = 128,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Fused multi-token (`L >= 1`, e.g. `L = 2..9` verify) GatedDeltaNet pre-delta kernel.

    Replaces `conv_state` concat, depthwise causal `conv1d(K=4)`, SiLU, Q/K/V split,
    FP32 L2-norm on Q (with `head_k_dim**-0.5` readout scale) and K, and FP32 `g`/`beta`
    gate computation across `B * L` tokens in ONE zero-barrier Metal kernel launch.

    Args:
        mixed_qkv: `[B, L, conv_dim]`, `conv_dim = 2*key_dim + value_dim`.
        a: `[B, L, num_v_heads]`.
        b: `[B, L, num_v_heads]`.
        conv_state: `[B, 3, conv_dim]` causal conv1d state (`K - 1 = 3` history steps).
        conv_weight_2d: `[conv_dim, 4]` (or `[conv_dim, 4, 1]`) depthwise conv1d weight.
        A_log: `[num_v_heads]` FP32 log-decay parameter.
        dt_bias: `[num_v_heads]` FP32 softplus bias.

    Returns:
        `(q, k, v, g, beta, conv_history)` with shapes:
          - `q`: `[B, L, num_k_heads, head_k_dim]` (`mixed_qkv.dtype`)
          - `k`: `[B, L, num_k_heads, head_k_dim]` (`mixed_qkv.dtype`)
          - `v`: `[B, L, num_v_heads, head_v_dim]` (`mixed_qkv.dtype`)
          - `g`: `[B, L, num_v_heads]` (`float32`)
          - `beta`: `[B, L, num_v_heads]` (`float32`)
          - `conv_history`: `[B, 3 + L, conv_dim]` (`mixed_qkv.dtype`) so `conv_state`
            after step `t` (`0 .. L - 1`) is `conv_history[:, t + 1 : t + 4, :]`.
    """
    if key_dim != num_k_heads * head_k_dim:
        raise ValueError(
            f"key_dim ({key_dim}) != num_k_heads * head_k_dim ({num_k_heads} * {head_k_dim})"
        )
    if value_dim != num_v_heads * head_v_dim:
        raise ValueError(
            f"value_dim ({value_dim}) != num_v_heads * head_v_dim ({num_v_heads} * {head_v_dim})"
        )
    if head_k_dim <= 0 or head_k_dim % 32 != 0:
        raise ValueError(f"head_k_dim must be a positive multiple of 32, got {head_k_dim}")
    if head_v_dim <= 0 or head_v_dim % 32 != 0:
        raise ValueError(f"head_v_dim must be a positive multiple of 32, got {head_v_dim}")

    conv_dim = 2 * key_dim + value_dim

    if mixed_qkv.ndim != 3:
        raise ValueError(f"Expected 3D mixed_qkv (B, L, {conv_dim}), got shape {mixed_qkv.shape}")
    B, L, C = mixed_qkv.shape
    if C != conv_dim:
        raise ValueError(
            f"Expected mixed_qkv shape (B, L, {conv_dim}), got {mixed_qkv.shape}"
        )

    if conv_state.shape != (B, 3, conv_dim):
        raise ValueError(
            f"Expected conv_state shape ({B}, 3, {conv_dim}), got {conv_state.shape}"
        )

    if conv_weight_2d.ndim == 3 and conv_weight_2d.shape == (conv_dim, 4, 1):
        w_2d = conv_weight_2d.reshape(conv_dim, 4)
    elif conv_weight_2d.shape == (conv_dim, 4):
        w_2d = conv_weight_2d
    else:
        raise ValueError(
            f"Expected conv_weight_2d shape ({conv_dim}, 4), got {conv_weight_2d.shape}"
        )

    if a.shape != (B, L, num_v_heads):
        raise ValueError(f"Expected a shape ({B}, {L}, {num_v_heads}), got {a.shape}")
    if b.shape != (B, L, num_v_heads):
        raise ValueError(f"Expected b shape ({B}, {L}, {num_v_heads}), got {b.shape}")
    if A_log.shape != (num_v_heads,):
        raise ValueError(f"Expected A_log shape ({num_v_heads},), got {A_log.shape}")
    if dt_bias.shape != (num_v_heads,):
        raise ValueError(f"Expected dt_bias shape ({num_v_heads},), got {dt_bias.shape}")

    io_dtype = mixed_qkv.dtype
    cs_in = conv_state if conv_state.dtype == io_dtype else conv_state.astype(io_dtype)
    if B == 0 or L == 0:
        conv_hist = (
            mx.zeros((B, 3 + L, conv_dim), dtype=io_dtype) if B == 0 else mx.contiguous(cs_in)
        )
        return (
            mx.zeros((B, L, num_k_heads, head_k_dim), dtype=io_dtype),
            mx.zeros((B, L, num_k_heads, head_k_dim), dtype=io_dtype),
            mx.zeros((B, L, num_v_heads, head_v_dim), dtype=io_dtype),
            mx.zeros((B, L, num_v_heads), dtype=mx.float32),
            mx.zeros((B, L, num_v_heads), dtype=mx.float32),
            conv_hist,
        )

    A_log_f32 = _ensure_fp32(A_log)
    dt_bias_f32 = _ensure_fp32(dt_bias)

    total_heads = 2 * num_k_heads + num_v_heads
    kernel = _get_kernel_gdn_pre_delta_multi(
        num_k_heads, head_k_dim, num_v_heads, head_v_dim
    )
    q_out, k_out, v_out, g_out, beta_out, conv_history = kernel(
        inputs=[mixed_qkv, a, b, cs_in, w_2d, A_log_f32, dt_bias_f32],
        output_shapes=[
            (B, L, num_k_heads, head_k_dim),
            (B, L, num_k_heads, head_k_dim),
            (B, L, num_v_heads, head_v_dim),
            (B, L, num_v_heads),
            (B, L, num_v_heads),
            (B, L + 3, conv_dim),
        ],
        output_dtypes=[
            io_dtype,
            io_dtype,
            io_dtype,
            mx.float32,
            mx.float32,
            io_dtype,
        ],
        grid=(total_heads * 32, B * L, 1),
        threadgroup=(32, 1, 1),
        template=[
            ("T_IO", io_dtype),
            ("T_A", a.dtype),
            ("T_B", b.dtype),
            ("T_W", w_2d.dtype),
        ],
    )
    return q_out, k_out, v_out, g_out, beta_out, conv_history


# ==============================================================================
# 1c. Bit-Exact Gated DeltaNet Recurrence With Intermediate State Snapshots
# ==============================================================================


@functools.lru_cache(maxsize=1)
def _get_kernel_gated_delta_with_snapshots():
    """Build cached Gated DeltaNet snapshot kernel matching `mlx_lm.models.gated_delta`.

    Exact same thread mapping (`grid=(32, Dv, B * Hv)`, `threadgroup=(32, 4, 1)`) and
    exact FP32 recurrence math as `mlx_lm`'s `_make_gated_delta_kernel(has_mask=False,
    vectorized=False)`, additionally writing intermediate state after each step `t < T - 1`
    into `state_snaps[t]` (or `state_out` into `state_snaps[0]` when `T == 1`).
    """
    source = """
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;
        if (dv_idx >= uint(Dv)) {
          return;
        }

        const ulong B_dim = ulong(state_in_shape[0]);
        const ulong T_ul = ulong(T);

        // q, k: [B, T, Hk, Dk]
        auto q_ = q + ulong(b_idx) * T_ul * ulong(Hk) * ulong(Dk) + ulong(hk_idx) * ulong(Dk);
        auto k_ = k + ulong(b_idx) * T_ul * ulong(Hk) * ulong(Dk) + ulong(hk_idx) * ulong(Dk);

        // v, y: [B, T, Hv, Dv]
        auto v_ = v + ulong(b_idx) * T_ul * ulong(Hv) * ulong(Dv) + ulong(hv_idx) * ulong(Dv);
        y += ulong(b_idx) * T_ul * ulong(Hv) * ulong(Dv) + ulong(hv_idx) * ulong(Dv);

        // state_in, state_out: [B, Hv, Dv, Dk]
        const ulong state_off = (ulong(n) * ulong(Dv) + ulong(dv_idx)) * ulong(Dk);
        auto i_state = state_in + state_off;
        auto o_state = state_out + state_off;

        // state_snaps: [max(T - 1, 1), B, Hv, Dv, Dk]
        const ulong snap_stride = B_dim * ulong(Hv) * ulong(Dv) * ulong(Dk);
        auto snap_ptr = state_snaps + state_off;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }

        // g, beta: [B, T, Hv] (FP32)
        auto g_ = g + ulong(b_idx) * T_ul * ulong(Hv);
        auto beta_ = beta + ulong(b_idx) * T_ul * ulong(Hv);

        for (int t = 0; t < T; ++t) {
          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] * static_cast<float>(g_[hv_idx]);
            kv_mem += state[i] * static_cast<float>(k_[s_idx]);
          }
          kv_mem = metal::simd_sum(kv_mem);

          float delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta_[hv_idx]);

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] + static_cast<float>(k_[s_idx]) * delta;
            out += state[i] * static_cast<float>(q_[s_idx]);
          }
          out = metal::simd_sum(out);
          if (thread_index_in_simdgroup == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }

          if (t < T - 1) {
            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              snap_ptr[s_idx] = static_cast<StT>(state[i]);
            }
            snap_ptr += snap_stride;
          }

          // Increment data pointers to next time step
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }

        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }
        if (T == 1) {
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            snap_ptr[s_idx] = static_cast<StT>(state[i]);
          }
        }
    """

    return mx.fast.metal_kernel(
        name="coastline_gated_delta_with_snapshots",
        input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
        output_names=["y", "state_out", "state_snaps"],
        source=source,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=1)
def _get_kernel_gated_delta_with_snapshots_vec4():
    """128-bit float4-vectorized Gated DeltaNet snapshot kernel for FP32 state & Dk == 128."""
    source = """
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;
        if (dv_idx >= uint(Dv)) {
          return;
        }

        const ulong B_dim = ulong(state_in_shape[0]);
        const ulong T_ul = ulong(T);

        auto q_ = q + ulong(b_idx) * T_ul * ulong(Hk) * 128ul + ulong(hk_idx) * 128ul + ulong(dk_idx) * 4ul;
        auto k_ = k + ulong(b_idx) * T_ul * ulong(Hk) * 128ul + ulong(hk_idx) * 128ul + ulong(dk_idx) * 4ul;
        auto v_ = v + ulong(b_idx) * T_ul * ulong(Hv) * ulong(Dv) + ulong(hv_idx) * ulong(Dv);
        y += ulong(b_idx) * T_ul * ulong(Hv) * ulong(Dv) + ulong(hv_idx) * ulong(Dv);

        const ulong state_off = (ulong(n) * ulong(Dv) + ulong(dv_idx)) * 128ul;
        const ulong snap_stride = B_dim * ulong(Hv) * ulong(Dv) * 128ul;

        float4 st = reinterpret_cast<const device float4*>(state_in + state_off)[dk_idx];
        auto snap_base = state_snaps + state_off;

        auto g_ = g + ulong(b_idx) * T_ul * ulong(Hv);
        auto beta_ = beta + ulong(b_idx) * T_ul * ulong(Hv);

        for (int t = 0; t < T; ++t) {
          float g_val = g_[hv_idx];
          float4 kv = float4(float(k_[0]), float(k_[1]), float(k_[2]), float(k_[3]));
          st = st * g_val;
          float kv_mem = metal::simd_sum(metal::dot(st, kv));

          float delta = (float(v_[dv_idx]) - kv_mem) * beta_[hv_idx];
          st = metal::fma(kv, float4(delta), st);

          float4 qv = float4(float(q_[0]), float(q_[1]), float(q_[2]), float(q_[3]));
          float out = metal::simd_sum(metal::dot(st, qv));
          if (thread_index_in_simdgroup == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }

          if (t < T - 1) {
            reinterpret_cast<device float4*>(snap_base)[dk_idx] = st;
            snap_base += snap_stride;
          }

          q_ += ulong(Hk) * 128ul;
          k_ += ulong(Hk) * 128ul;
          v_ += ulong(Hv) * ulong(Dv);
          y += ulong(Hv) * ulong(Dv);
          g_ += ulong(Hv);
          beta_ += ulong(Hv);
        }

        reinterpret_cast<device float4*>(state_out + state_off)[dk_idx] = st;
        if (T == 1) {
          reinterpret_cast<device float4*>(snap_base)[dk_idx] = st;
        }
    """

    return mx.fast.metal_kernel(
        name="coastline_gated_delta_with_snapshots_vec4",
        input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
        output_names=["y", "state_out", "state_snaps"],
        source=source,
        ensure_row_contiguous=True,
    )


def fused_gated_delta_with_snapshots(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Run exact Gated DeltaNet recurrence and capture per-step intermediate states.

    Matches `mlx_lm.models.gated_delta.gated_delta_kernel` FP32 recurrence math
    to `< 1e-6`, enabling zero-drift exact cache rollback for speculative decoding.

    Args:
        q: `[B, T, Hk, Dk]` (already L2-normalized with `Dk**-0.5` folded in).
        k: `[B, T, Hk, Dk]` (already L2-normalized).
        v: `[B, T, Hv, Dv]`.
        g: `[B, T, Hv]` FP32 decay gate.
        beta: `[B, T, Hv]` FP32 update rate.
        state: `[B, Hv, Dv, Dk]` FP32 initial recurrent state (zeros if `None`).

    Returns:
        `(y, state_out, state_snaps)`:
          - `y`: `[B, T, Hv, Dv]` (`q.dtype`)
          - `state_out`: `[B, Hv, Dv, Dk]` (`state.dtype`, state after `t = T - 1`)
          - `state_snaps`: `[max(T - 1, 1), B, Hv, Dv, Dk]` (`state.dtype`):
            `state_snaps[t]` holds the exact state after step `t` for `t = 0 .. T - 2`
            (or `state_out` at index `0` when `T == 1`).
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D q, k, v tensors, got shapes {q.shape}, {k.shape}, {v.shape}"
        )
    B, T, Hk, Dk = q.shape
    if k.shape != (B, T, Hk, Dk):
        raise ValueError(f"k shape {k.shape} does not match q shape {q.shape}")
    Bv, Tv, Hv, Dv = v.shape
    if Bv != B or Tv != T:
        raise ValueError(f"v leading dims {(Bv, Tv)} do not match q {(B, T)}")
    if Hv % Hk != 0:
        raise ValueError(f"Hv ({Hv}) must be divisible by Hk ({Hk})")
    if Dk < 32 or Dk % 32 != 0:
        raise ValueError(f"Dk must be a positive multiple of 32, got {Dk}")
    if g.shape != (B, T, Hv):
        raise ValueError(f"Expected g shape ({B}, {T}, {Hv}), got {g.shape}")
    if beta.shape != (B, T, Hv):
        raise ValueError(f"Expected beta shape ({B}, {T}, {Hv}), got {beta.shape}")

    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    elif state.shape != (B, Hv, Dv, Dk):
        raise ValueError(
            f"Expected state shape ({B}, {Hv}, {Dv}, {Dk}), got {state.shape}"
        )

    input_type = q.dtype
    state_type = state.dtype
    n_snaps = max(T - 1, 1)

    if B == 0 or T == 0:
        return (
            mx.zeros((B, T, Hv, Dv), dtype=input_type),
            state,
            mx.zeros((n_snaps, B, Hv, Dv, Dk), dtype=state_type),
        )

    k_in = k if k.dtype == input_type else k.astype(input_type)
    v_in = v if v.dtype == input_type else v.astype(input_type)
    g_f32 = _ensure_fp32(g)
    beta_f32 = _ensure_fp32(beta)

    if state_type == mx.float32 and Dk == 128:
        kernel = _get_kernel_gated_delta_with_snapshots_vec4()
        y, state_out, state_snaps = kernel(
            inputs=[q, k_in, v_in, g_f32, beta_f32, state, int(T)],
            template=[
                ("InT", input_type),
                ("Dv", Dv),
                ("Hk", Hk),
                ("Hv", Hv),
            ],
            grid=(32, Dv, B * Hv),
            threadgroup=(32, 4, 1),
            output_shapes=[
                (B, T, Hv, Dv),
                (B, Hv, Dv, Dk),
                (n_snaps, B, Hv, Dv, Dk),
            ],
            output_dtypes=[input_type, state_type, state_type],
        )
        return y, state_out, state_snaps

    kernel = _get_kernel_gated_delta_with_snapshots()
    y, state_out, state_snaps = kernel(
        inputs=[q, k_in, v_in, g_f32, beta_f32, state, int(T)],
        template=[
            ("InT", input_type),
            ("StT", state_type),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
        ],
        grid=(32, Dv, B * Hv),
        threadgroup=(32, 4, 1),
        output_shapes=[
            (B, T, Hv, Dv),
            (B, Hv, Dv, Dk),
            (n_snaps, B, Hv, Dv, Dk),
        ],
        output_dtypes=[input_type, state_type, state_type],
    )
    return y, state_out, state_snaps


# ==============================================================================
# 2. Fused GatedDeltaNet RMSNormGated + Forward Basis (d = 6144 = 12 * 512)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_kernel_fused_rmsnorm_gated_basis_6144():
    """Single-kernel `H_R(6144).apply_last(RMSNormGated(x, z, weight, eps))`.

    384 threads/TG (12 SIMD-groups x 32 lanes), 24 KB TG mem, 1 barrier.
    Step 1 uses blocked layout (`col = lane * 16 + i`) so each 8-lane sub-warp
    owns exactly one 128-dim head (`48 * 128 = 12 * 512 = 6144`) with 0-barrier
    RMSNorm, then runs `fwht_512_simd` in place (only 16 live floats/thread).
    Step 3 switches to striped layout (`col = i * 32 + lane`) for 0-bank-conflict
    TG reads across the Factor-12 matvec and 100% unit-stride coalesced output writes.
    """
    source = """
        const uint b_idx = threadgroup_position_in_grid.y;
        const uint pi = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const ulong row_base = ulong(b_idx) * 6144ul + ulong(pi) * 512ul;
        const uint sign_base = pi * 512u;

        threadgroup float tg[6144];

        // Step 1: Load x in blocked layout (col = lane * 16 + i) for 8-lane sub-warp
        // per 128-dim head (4 heads per 512-element Factor row).
        const uint blk_col_base = lane * 16u;
        const uint w_base = (lane & 7u) * 16u;

        float v[16];
        float local_sq = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {
            T_X rx = x[row_base + ulong(blk_col_base + i)];
            float xf = float(rx);
            v[i] = xf;
            local_sq = metal::fma(xf, xf, local_sq);
        }

        // Exact 8-lane sub-warp sum-of-squares (bits 3..4 of lane stay invariant)
        local_sq += metal::simd_shuffle_xor(local_sq, ushort(1));
        local_sq += metal::simd_shuffle_xor(local_sq, ushort(2));
        local_sq += metal::simd_shuffle_xor(local_sq, ushort(4));

        // 1.0f / 128.0f == 0.0078125f (exact power-of-two IEEE float)
        const float inv_rms = metal::rsqrt(local_sq * 0.0078125f + eps_buf[0]);

        // Apply raw weight (NO + 1.0!), SiLU(z), and SignVector signs in place
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {
            uint col = blk_col_base + i;
            T_Z rz = z[row_base + ulong(col)];
            T_W rw = weight[w_base + i];
            float normed = (v[i] * inv_rms) * float(rw);
            float silu_z = coastline_silu_f32(float(rz));
            v[i] = (normed * silu_z) * signs[sign_base + col];
        }

        // Step 2: Exact unitary Sylvester FWHT-512 in blocked layout
        fwht_512_simd(v, lane);

        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {
            tg[sign_base + blk_col_base + i] = v[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 3: Factor-12 matvec in striped layout (0 TG bank conflicts + coalesced store)
        float acc[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {
            acc[i] = 0.0f;
        }
        const device float* u_row = U_p + pi * 12u;
        for (uint j = 0u; j < 12u; ++j) {
            float u = u_row[j];
            const threadgroup float* tg_row = tg + j * 512u + lane;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 16u; ++i) {
                acc[i] = metal::fma(u, tg_row[i * 32u], acc[i]);
            }
        }

        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {
            out[row_base + ulong(i * 32u + lane)] = static_cast<T_OUT>(acc[i]);
        }
    """

    return mx.fast.metal_kernel(
        name="coastline_fused_rmsnorm_gated_basis_6144",
        input_names=["x", "z", "weight", "eps_buf", "signs", "U_p"],
        output_names=["out"],
        source=source,
        header=_FUSED_Basis_HEADER,
        ensure_row_contiguous=True,
    )


def fused_rmsnorm_gated_basis_6144(
    x: mx.array,
    z: mx.array,
    weight: mx.array,
    eps: float,
    signs: mx.array,
    U_p: mx.array,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Fused raw Gated RMSNorm (`48 x 128`, NO `+ 1.0`) + Forward Basis `H_R(6144)`.

    Computes `H_R(6144).apply_last((rms_norm(x, weight, eps) * silu(z)).reshape(*lead, 6144))`
    in a single 384-thread, 24 KB TG-resident Metal kernel with FP32 internal precision.

    Args:
        x: `(*lead, 48, 128)` (or `(*lead, 6144)`) GatedDeltaNet output.
        z: `(*lead, 48, 128)` (or `(*lead, 6144)`) gate tensor.
        weight: `[128]` raw RMSNorm weight (NO `+ 1.0` added).
        eps: RMSNorm epsilon (e.g. `1e-6`).
        signs: `[6144]` SignVector signs from `H_R(6144)`.
        U_p: `[12, 12]` unitary Factor-12 matrix from `H_R(6144)`.
        out_dtype: Output dtype (defaults to `x.dtype`).

    Returns:
        Array of shape `(*lead, 6144)` and dtype `out_dtype`.
    """
    if x.ndim >= 2 and x.shape[-2:] == (48, 128):
        lead_shape = x.shape[:-2]
    elif x.ndim >= 1 and x.shape[-1] == 6144:
        lead_shape = x.shape[:-1]
    else:
        raise ValueError(
            f"Expected x trailing shape (48, 128) or (6144,), got {x.shape}"
        )

    if z.ndim >= 2 and z.shape[-2:] == (48, 128):
        z_lead = z.shape[:-2]
    elif z.ndim >= 1 and z.shape[-1] == 6144:
        z_lead = z.shape[:-1]
    else:
        raise ValueError(
            f"Expected z trailing shape (48, 128) or (6144,), got {z.shape}"
        )

    if z_lead != lead_shape:
        raise ValueError(
            f"Leading shape mismatch between x {x.shape} and z {z.shape}"
        )
    if weight.shape != (128,):
        raise ValueError(f"Expected weight shape (128,), got {weight.shape}")
    if signs.shape != (6144,):
        raise ValueError(f"Expected signs shape (6144,), got {signs.shape}")
    if U_p.shape != (12, 12):
        raise ValueError(f"Expected U_p shape (12, 12), got {U_p.shape}")

    target_dtype = x.dtype if out_dtype is None else out_dtype
    out_shape = (*lead_shape, 6144)
    n_rows = math.prod(lead_shape) if lead_shape else 1
    if n_rows == 0:
        return mx.zeros(out_shape, dtype=target_dtype)

    x_2d = x.reshape(n_rows, 6144)
    z_2d = z.reshape(n_rows, 6144)
    kernel = _get_kernel_fused_rmsnorm_gated_basis_6144()
    (y_2d,) = kernel(
        inputs=[
            x_2d,
            z_2d,
            weight,
            _get_f32_buf(eps),
            _ensure_fp32(signs),
            _ensure_fp32(U_p),
        ],
        output_shapes=[(n_rows, 6144)],
        output_dtypes=[target_dtype],
        grid=(384, n_rows, 1),
        threadgroup=(384, 1, 1),
        template=[
            ("T_X", x_2d.dtype),
            ("T_Z", z_2d.dtype),
            ("T_W", weight.dtype),
            ("T_OUT", target_dtype),
        ],
    )
    return y_2d.reshape(out_shape)


# ==============================================================================
# 3. Fused Full-Attention Sigmoid Gate + Forward Basis (d = 6144 = 12 * 512)
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_kernel_fused_attn_gate_basis_6144():
    """Single-kernel `H_R(6144).apply_last(attn_out * sigmoid(gate))`.

    384 threads/TG (12 SIMD-groups x 32 lanes), 24 KB TG mem, 1 barrier.
    Uses striped lane-to-column mapping (`col = i * 32 + lane`) throughout for
    100% unit-stride coalesced global I/O and zero TG memory bank conflicts.
    """
    source = """
        const uint b_idx = threadgroup_position_in_grid.y;
        const uint pi = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const ulong row_base = ulong(b_idx) * 6144ul + ulong(pi) * 512ul;
        const uint sign_base = pi * 512u;

        threadgroup float tg[6144];

        float v[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {
            uint col = i * 32u + lane;
            ulong off = row_base + ulong(col);
            T_A ra = attn_out[off];
            T_G rg = gate[off];
            float sig = coastline_sigmoid_f32(float(rg));
            v[i] = (float(ra) * sig) * signs[sign_base + col];
        }

        fwht_512_simd(v, lane);

        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {
            tg[sign_base + i * 32u + lane] = v[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc[16];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {
            acc[i] = 0.0f;
        }
        const device float* u_row = U_p + pi * 12u;
        for (uint j = 0u; j < 12u; ++j) {
            float u = u_row[j];
            const threadgroup float* tg_row = tg + j * 512u + lane;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 16u; ++i) {
                acc[i] = metal::fma(u, tg_row[i * 32u], acc[i]);
            }
        }

        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 16u; ++i) {
            out[row_base + ulong(i * 32u + lane)] = static_cast<T_OUT>(acc[i]);
        }
    """

    return mx.fast.metal_kernel(
        name="coastline_fused_attn_gate_basis_6144",
        input_names=["attn_out", "gate", "signs", "U_p"],
        output_names=["out"],
        source=source,
        header=_FUSED_Basis_HEADER,
        ensure_row_contiguous=True,
    )


def fused_attn_gate_basis_6144(
    attn_out: mx.array,
    gate: mx.array,
    signs: mx.array,
    U_p: mx.array,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Fused Full-Attention output sigmoid gate + Forward Basis `H_R(6144)`.

    Computes `H_R(6144).apply_last((attn_out * sigmoid(gate)).reshape(*lead, 6144))`
    in a single 384-thread, 24 KB TG-resident Metal kernel with FP32 internal precision.

    Args:
        attn_out: `(*lead, 6144)` or `(*lead, 24, 256)` attention output.
        gate: `(*lead, 6144)` or `(*lead, 24, 256)` sigmoid gate tensor.
        signs: `[6144]` SignVector signs from `H_R(6144)`.
        U_p: `[12, 12]` unitary Factor-12 matrix from `H_R(6144)`.
        out_dtype: Output dtype (defaults to `attn_out.dtype`).

    Returns:
        Array of shape `(*lead, 6144)` and dtype `out_dtype`.
    """
    if attn_out.ndim >= 2 and attn_out.shape[-2:] == (24, 256):
        lead_shape = attn_out.shape[:-2]
    elif attn_out.ndim >= 1 and attn_out.shape[-1] == 6144:
        lead_shape = attn_out.shape[:-1]
    else:
        raise ValueError(
            f"Expected attn_out trailing shape (6144,) or (24, 256), got {attn_out.shape}"
        )

    if gate.ndim >= 2 and gate.shape[-2:] == (24, 256):
        gate_lead = gate.shape[:-2]
    elif gate.ndim >= 1 and gate.shape[-1] == 6144:
        gate_lead = gate.shape[:-1]
    else:
        raise ValueError(
            f"Expected gate trailing shape (6144,) or (24, 256), got {gate.shape}"
        )

    if gate_lead != lead_shape:
        raise ValueError(
            f"Leading shape mismatch between attn_out {attn_out.shape} and gate {gate.shape}"
        )
    if signs.shape != (6144,):
        raise ValueError(f"Expected signs shape (6144,), got {signs.shape}")
    if U_p.shape != (12, 12):
        raise ValueError(f"Expected U_p shape (12, 12), got {U_p.shape}")

    target_dtype = attn_out.dtype if out_dtype is None else out_dtype
    out_shape = (*lead_shape, 6144)
    n_rows = math.prod(lead_shape) if lead_shape else 1
    if n_rows == 0:
        return mx.zeros(out_shape, dtype=target_dtype)

    attn_2d = attn_out.reshape(n_rows, 6144)
    gate_2d = gate.reshape(n_rows, 6144)
    kernel = _get_kernel_fused_attn_gate_basis_6144()
    (y_2d,) = kernel(
        inputs=[attn_2d, gate_2d, _ensure_fp32(signs), _ensure_fp32(U_p)],
        output_shapes=[(n_rows, 6144)],
        output_dtypes=[target_dtype],
        grid=(384, n_rows, 1),
        threadgroup=(384, 1, 1),
        template=[
            ("T_A", attn_2d.dtype),
            ("T_G", gate_2d.dtype),
            ("T_OUT", target_dtype),
        ],
    )
    return y_2d.reshape(out_shape)


# ==============================================================================
# 4. Fused Full-Attention Q/Gate Split + QK-Norm + Partial NeoX RoPE Decode
# ==============================================================================


@functools.lru_cache(maxsize=None)
def _get_kernel_qknorm_rope_decode(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
):
    """Build cached single-token Q/Gate split + QK-norm + partial NeoX RoPE kernel.

    Grid: `((num_q_heads + num_kv_heads) * 32, B, 1)`, threadgroup: `(32, 1, 1)`.
    Striped lane mapping (`d_k = lane + 32 * k`) puts NeoX half-rotation pairs
    `(d, d + rotary_dim/2)` in the SAME thread's registers whenever `rotary_dim % 64 == 0`
    (zero shuffles for Qwen3.8-27B's `rotary_dim = 64, head_dim = 256`!).
    `offset` is passed as a scalar `const constant int&` so step-to-step offset changes
    never trigger kernel recompilation.
    """
    elems = head_dim // 32
    inv_head_dim_str = f"{1.0 / float(head_dim):.17g}f"
    q_stride = num_q_heads * head_dim
    q_gate_stride = num_q_heads * 2 * head_dim
    k_stride = num_kv_heads * head_dim

    if rotary_dim == 0:
        rope_precompute = "(void)log2_theta_buf; (void)offset;"
        rope_apply = ""
    elif rotary_dim % 64 == 0:
        pairs_per_lane = rotary_dim // 64
        inv_half_rot_str = f"{1.0 / float(rotary_dim // 2):.17g}f"
        rope_precompute = f"""
        const float off_f = float(offset);
        const float log2_theta = log2_theta_buf[0];
        float rope_c[{pairs_per_lane}];
        float rope_s[{pairs_per_lane}];
        MLX_MTL_PRAGMA_UNROLL
        for (uint p = 0u; p < {pairs_per_lane}u; ++p) {{
            uint d_pair = p * 32u + lane;
            float dd = float(d_pair) * {inv_half_rot_str};
            float freq = off_f * metal::precise::exp2(-dd * log2_theta);
            rope_c[p] = metal::fast::cos(freq);
            rope_s[p] = metal::fast::sin(freq);
        }}
        """
        rope_apply = f"""
            MLX_MTL_PRAGMA_UNROLL
            for (uint p = 0u; p < {pairs_per_lane}u; ++p) {{
                float c = rope_c[p];
                float s = rope_s[p];
                float x0 = v[p];
                float x1 = v[p + {pairs_per_lane}u];
                v[p] = metal::fma(x0, c, -x1 * s);
                v[p + {pairs_per_lane}u] = metal::fma(x1, c, x0 * s);
            }}
        """
    elif rotary_dim in (2, 4, 8, 16, 32):
        half_rot = rotary_dim // 2
        inv_half_rot_str = f"{1.0 / float(half_rot):.17g}f"
        rope_precompute = f"""
        const float off_f = float(offset);
        const float log2_theta = log2_theta_buf[0];
        float rope_c = 1.0f;
        float rope_s = 0.0f;
        if (lane < {rotary_dim}u) {{
            uint d_pair = (lane < {half_rot}u) ? lane : (lane - {half_rot}u);
            float dd = float(d_pair) * {inv_half_rot_str};
            float freq = off_f * metal::precise::exp2(-dd * log2_theta);
            rope_c = metal::fast::cos(freq);
            rope_s = metal::fast::sin(freq);
        }}
        """
        rope_apply = f"""
            float x0 = v[0];
            float x_partner = metal::simd_shuffle_xor(x0, ushort({half_rot}));
            if (lane < {rotary_dim}u) {{
                if (lane < {half_rot}u) {{
                    v[0] = metal::fma(x0, rope_c, -x_partner * rope_s);
                }} else {{
                    v[0] = metal::fma(x0, rope_c, x_partner * rope_s);
                }}
            }}
        """
    else:
        raise ValueError(
            f"Unsupported rotary_dim={rotary_dim}; expected 0, a multiple of 64, "
            f"or a power of 2 in {{2, 4, 8, 16, 32}}"
        )

    source = f"""
        const uint tg_x = threadgroup_position_in_grid.x;
        const uint b_idx = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;

        // Precompute RoPE trig before row loads to overlap SFU latency with DRAM reads.
        {rope_precompute}

        if (tg_x < {num_q_heads}u) {{
            const uint h = tg_x;
            const ulong in_head_base = ulong(b_idx) * {q_gate_stride}ul + ulong(h) * {2 * head_dim}ul;
            const ulong out_head_base = ulong(b_idx) * {q_stride}ul + ulong(h) * {head_dim}ul;

            float v[{elems}];
            float local_sq = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < {elems}u; ++k) {{
                uint d = lane + k * 32u;
                T_Q rq = q_and_gate[in_head_base + ulong(d)];
                T_Q rg = q_and_gate[in_head_base + {head_dim}ul + ulong(d)];
                gate_out[out_head_base + ulong(d)] = rg;
                float qf = float(rq);
                v[k] = qf;
                local_sq = metal::fma(qf, qf, local_sq);
            }}

            float sum_sq = metal::simd_sum(local_sq);
            float inv_rms = metal::rsqrt(sum_sq * {inv_head_dim_str} + eps_buf[0]);

            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < {elems}u; ++k) {{
                uint d = lane + k * 32u;
                T_QW rw = q_norm_w1[d];
                v[k] = (v[k] * inv_rms) * float(rw);
            }}
            {rope_apply}
            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < {elems}u; ++k) {{
                uint d = lane + k * 32u;
                q_out[out_head_base + ulong(d)] = static_cast<T_Q>(v[k]);
            }}
        }} else {{
            const uint kh = tg_x - {num_q_heads}u;
            const ulong k_head_base = ulong(b_idx) * {k_stride}ul + ulong(kh) * {head_dim}ul;

            float v[{elems}];
            float local_sq = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < {elems}u; ++k) {{
                uint d = lane + k * 32u;
                T_K rk = k_in[k_head_base + ulong(d)];
                float kf = float(rk);
                v[k] = kf;
                local_sq = metal::fma(kf, kf, local_sq);
            }}

            float sum_sq = metal::simd_sum(local_sq);
            float inv_rms = metal::rsqrt(sum_sq * {inv_head_dim_str} + eps_buf[0]);

            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < {elems}u; ++k) {{
                uint d = lane + k * 32u;
                T_KW rw = k_norm_w1[d];
                v[k] = (v[k] * inv_rms) * float(rw);
            }}
            {rope_apply}
            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < {elems}u; ++k) {{
                uint d = lane + k * 32u;
                k_out[k_head_base + ulong(d)] = static_cast<T_K>(v[k]);
            }}
        }}
    """

    return mx.fast.metal_kernel(
        name=f"coastline_qknorm_rope_q{num_q_heads}_kv{num_kv_heads}_d{head_dim}_r{rotary_dim}",
        input_names=[
            "q_and_gate",
            "k_in",
            "q_norm_w1",
            "k_norm_w1",
            "eps_buf",
            "log2_theta_buf",
            "offset",
        ],
        output_names=["q_out", "k_out", "gate_out"],
        source=source,
        header="",
        ensure_row_contiguous=True,
    )


def fused_qknorm_rope_decode(
    q_and_gate: mx.array,
    k: mx.array,
    q_norm_w1: mx.array,
    k_norm_w1: mx.array,
    eps: float,
    offset: Union[int, mx.array],
    rope_theta: float = 10_000_000.0,
    num_q_heads: int = 24,
    num_kv_heads: int = 4,
    head_dim: int = 256,
    rotary_dim: int = 64,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Fused single-step (`L == 1`) Q/Gate split + QK-norm + transpose + partial NeoX RoPE.

    Replaces interleaved `q_proj` split `[B, 1, 24, 512] -> (q, gate)`, zero-centered
    FP32 `q_norm` and `k_norm` (`weight_plus_1`), head transposes to `[B, H, 1, D]`,
    and partial NeoX RoPE (`traditional=False`) in a single zero-barrier Metal kernel.

    Args:
        q_and_gate: `[B, 1, num_q_heads * 2 * head_dim]` (or `[B, 1, num_q_heads, 2 * head_dim]`
            or `[B, num_q_heads * 2 * head_dim]`) raw `q_proj` output.
        k: `[B, 1, num_kv_heads * head_dim]` (or `[B, 1, num_kv_heads, head_dim]`
            or `[B, num_kv_heads * head_dim]`) raw `k_proj` output.
        q_norm_w1: `[head_dim]` zero-centered `1.0 + weight` FP32 buffer (`q_norm.weight_plus_1`).
        k_norm_w1: `[head_dim]` zero-centered `1.0 + weight` FP32 buffer (`k_norm.weight_plus_1`).
        eps: RMSNorm epsilon (e.g. `1e-6`).
        offset: Current KV cache position offset (`int` or 0-d `int32` `mx.array`).
        rope_theta: RoPE frequency base (default `10_000_000.0`).
        num_q_heads: Number of query heads (default `24`).
        num_kv_heads: Number of KV heads (default `4`).
        head_dim: Per-head dimension, multiple of 32 (default `256`).
        rotary_dim: Partial RoPE dimension (default `64`).

    Returns:
        `(q_out, k_out, gate_out)` with shapes:
          - `q_out`: `[B, num_q_heads, 1, head_dim]` (`q_and_gate.dtype`)
          - `k_out`: `[B, num_kv_heads, 1, head_dim]` (`k.dtype`)
          - `gate_out`: `[B, 1, num_q_heads * head_dim]` (`q_and_gate.dtype`)
    """
    if head_dim <= 0 or head_dim % 32 != 0:
        raise ValueError(f"head_dim must be a positive multiple of 32, got {head_dim}")
    if rotary_dim < 0 or rotary_dim > head_dim or rotary_dim % 2 != 0:
        raise ValueError(
            f"rotary_dim must be even and in [0, head_dim={head_dim}], got {rotary_dim}"
        )

    q_gate_dim = num_q_heads * 2 * head_dim
    k_dim = num_kv_heads * head_dim

    if q_and_gate.ndim == 4:
        B, L, Hq, D2 = q_and_gate.shape
        if L != 1 or Hq != num_q_heads or D2 != 2 * head_dim:
            raise ValueError(
                f"Expected q_and_gate shape (B, 1, {num_q_heads}, {2 * head_dim}), "
                f"got {q_and_gate.shape}"
            )
    elif q_and_gate.ndim == 3:
        B, L, C = q_and_gate.shape
        if L != 1 or C != q_gate_dim:
            raise ValueError(
                f"Expected q_and_gate shape (B, 1, {q_gate_dim}), got {q_and_gate.shape}"
            )
    elif q_and_gate.ndim == 2:
        B, C = q_and_gate.shape
        if C != q_gate_dim:
            raise ValueError(
                f"Expected q_and_gate shape (B, {q_gate_dim}), got {q_and_gate.shape}"
            )
    else:
        raise ValueError(f"Unexpected q_and_gate ndim/shape: {q_and_gate.shape}")

    if k.ndim == 4:
        Bk, Lk, Hkv, Dk = k.shape
        if Bk != B or Lk != 1 or Hkv != num_kv_heads or Dk != head_dim:
            raise ValueError(
                f"Expected k shape ({B}, 1, {num_kv_heads}, {head_dim}), got {k.shape}"
            )
    elif k.ndim == 3:
        Bk, Lk, Ck = k.shape
        if Bk != B or Lk != 1 or Ck != k_dim:
            raise ValueError(f"Expected k shape ({B}, 1, {k_dim}), got {k.shape}")
    elif k.ndim == 2:
        Bk, Ck = k.shape
        if Bk != B or Ck != k_dim:
            raise ValueError(f"Expected k shape ({B}, {k_dim}), got {k.shape}")
    else:
        raise ValueError(f"Unexpected k ndim/shape: {k.shape}")

    if q_norm_w1.shape != (head_dim,):
        raise ValueError(f"Expected q_norm_w1 shape ({head_dim},), got {q_norm_w1.shape}")
    if k_norm_w1.shape != (head_dim,):
        raise ValueError(f"Expected k_norm_w1 shape ({head_dim},), got {k_norm_w1.shape}")

    if B == 0:
        return (
            mx.zeros((0, num_q_heads, 1, head_dim), dtype=q_and_gate.dtype),
            mx.zeros((0, num_kv_heads, 1, head_dim), dtype=k.dtype),
            mx.zeros((0, 1, num_q_heads * head_dim), dtype=q_and_gate.dtype),
        )

    if isinstance(offset, mx.array):
        if offset.size != 1:
            raise ValueError(f"offset must be a scalar, got shape {offset.shape}")
        offset_arg: Union[int, mx.array] = offset.reshape(()).astype(mx.int32)
    else:
        offset_arg = int(offset)

    q_2d = q_and_gate.reshape(B, q_gate_dim)
    k_2d = k.reshape(B, k_dim)
    total_heads = num_q_heads + num_kv_heads
    log2_theta = math.log2(float(rope_theta)) if rotary_dim > 0 else 0.0

    kernel = _get_kernel_qknorm_rope_decode(
        num_q_heads, num_kv_heads, head_dim, rotary_dim
    )
    q_out, k_out, gate_out = kernel(
        inputs=[
            q_2d,
            k_2d,
            q_norm_w1,
            k_norm_w1,
            _get_f32_buf(eps),
            _get_f32_buf(log2_theta),
            offset_arg,
        ],
        output_shapes=[
            (B, num_q_heads, 1, head_dim),
            (B, num_kv_heads, 1, head_dim),
            (B, 1, num_q_heads * head_dim),
        ],
        output_dtypes=[q_2d.dtype, k_2d.dtype, q_2d.dtype],
        grid=(total_heads * 32, B, 1),
        threadgroup=(32, 1, 1),
        template=[
            ("T_Q", q_2d.dtype),
            ("T_K", k_2d.dtype),
            ("T_QW", q_norm_w1.dtype),
            ("T_KW", k_norm_w1.dtype),
        ],
    )
    return q_out, k_out, gate_out


@functools.lru_cache(maxsize=None)
def _get_kernel_qknorm_rope_multi(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    has_depths: bool = False,
):
    """Build cached multi-token Q/Gate split + QK-norm + transpose + partial NeoX RoPE kernel.

    Grid: `((num_q_heads + num_kv_heads) * 32, L, B)`, threadgroup: `(32, 1, 1)`.
    Handles arbitrary prefill sequence lengths (up to `L >= 16384`) with 64-bit `ulong`
    indexing, precomputed `precise::exp2(-dd * log2_theta)` + `fast::cos/sin` overlapped
    with row loads, optional per-token tree `depths[t]` position offsets (`has_depths=True`),
    and zero threadgroup memory / zero barriers.
    """
    elems = head_dim // 32
    inv_head_dim_str = f"{1.0 / float(head_dim):.17g}f"
    q_stride = num_q_heads * head_dim
    q_gate_stride = num_q_heads * 2 * head_dim
    k_stride = num_kv_heads * head_dim
    off_expr = "float(offset + int(depths[t]))" if has_depths else "float(offset + int(t))"

    if rotary_dim == 0:
        rope_precompute = (
            "(void)log2_theta_buf; (void)offset; (void)depths;"
            if has_depths
            else "(void)log2_theta_buf; (void)offset;"
        )
        rope_apply = ""
    elif rotary_dim % 64 == 0:
        pairs_per_lane = rotary_dim // 64
        inv_half_rot_str = f"{1.0 / float(rotary_dim // 2):.17g}f"
        rope_precompute = f"""
        const float off_f = {off_expr};
        const float log2_theta = log2_theta_buf[0];
        float rope_c[{pairs_per_lane}];
        float rope_s[{pairs_per_lane}];
        MLX_MTL_PRAGMA_UNROLL
        for (uint p = 0u; p < {pairs_per_lane}u; ++p) {{
            uint d_pair = p * 32u + lane;
            float dd = float(d_pair) * {inv_half_rot_str};
            float freq = off_f * metal::precise::exp2(-dd * log2_theta);
            rope_c[p] = metal::fast::cos(freq);
            rope_s[p] = metal::fast::sin(freq);
        }}
        """
        rope_apply = f"""
            MLX_MTL_PRAGMA_UNROLL
            for (uint p = 0u; p < {pairs_per_lane}u; ++p) {{
                float c = rope_c[p];
                float s = rope_s[p];
                float x0 = v[p];
                float x1 = v[p + {pairs_per_lane}u];
                v[p] = metal::fma(x0, c, -x1 * s);
                v[p + {pairs_per_lane}u] = metal::fma(x1, c, x0 * s);
            }}
        """
    elif rotary_dim in (2, 4, 8, 16, 32):
        half_rot = rotary_dim // 2
        inv_half_rot_str = f"{1.0 / float(half_rot):.17g}f"
        rope_precompute = f"""
        const float off_f = {off_expr};
        const float log2_theta = log2_theta_buf[0];
        float rope_c = 1.0f;
        float rope_s = 0.0f;
        if (lane < {rotary_dim}u) {{
            uint d_pair = (lane < {half_rot}u) ? lane : (lane - {half_rot}u);
            float dd = float(d_pair) * {inv_half_rot_str};
            float freq = off_f * metal::precise::exp2(-dd * log2_theta);
            rope_c = metal::fast::cos(freq);
            rope_s = metal::fast::sin(freq);
        }}
        """
        rope_apply = f"""
            float x0 = v[0];
            float x_partner = metal::simd_shuffle_xor(x0, ushort({half_rot}));
            if (lane < {rotary_dim}u) {{
                if (lane < {half_rot}u) {{
                    v[0] = metal::fma(x0, rope_c, -x_partner * rope_s);
                }} else {{
                    v[0] = metal::fma(x0, rope_c, x_partner * rope_s);
                }}
            }}
        """
    else:
        raise ValueError(
            f"Unsupported rotary_dim={rotary_dim}; expected 0, a multiple of 64, "
            f"or a power of 2 in {{2, 4, 8, 16, 32}}"
        )

    source = f"""
        const uint tg_x = threadgroup_position_in_grid.x;
        const uint t = threadgroup_position_in_grid.y;
        const uint b_idx = threadgroup_position_in_grid.z;
        const uint lane = thread_index_in_simdgroup;

        const ulong L_len = ulong(q_and_gate_shape[1]);
        const ulong bt_idx = ulong(b_idx) * L_len + ulong(t);

        // Precompute RoPE trig before row loads to overlap SFU latency with DRAM reads.
        {rope_precompute}

        if (tg_x < {num_q_heads}u) {{
            const uint h = tg_x;
            const ulong in_head_base = bt_idx * {q_gate_stride}ul + ulong(h) * {2 * head_dim}ul;
            const ulong gate_head_base = bt_idx * {q_stride}ul + ulong(h) * {head_dim}ul;
            const ulong q_out_head_base = ((ulong(b_idx) * {num_q_heads}ul + ulong(h)) * L_len + ulong(t)) * {head_dim}ul;

            float v[{elems}];
            float local_sq = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < {elems}u; ++k) {{
                uint d = lane + k * 32u;
                T_Q rq = q_and_gate[in_head_base + ulong(d)];
                T_Q rg = q_and_gate[in_head_base + {head_dim}ul + ulong(d)];
                gate_out[gate_head_base + ulong(d)] = rg;
                float qf = float(rq);
                v[k] = qf;
                local_sq = metal::fma(qf, qf, local_sq);
            }}

            float sum_sq = metal::simd_sum(local_sq);
            float inv_rms = metal::rsqrt(sum_sq * {inv_head_dim_str} + eps_buf[0]);

            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < {elems}u; ++k) {{
                uint d = lane + k * 32u;
                T_QW rw = q_norm_w1[d];
                v[k] = (v[k] * inv_rms) * float(rw);
            }}
            {rope_apply}
            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < {elems}u; ++k) {{
                uint d = lane + k * 32u;
                q_out[q_out_head_base + ulong(d)] = static_cast<T_Q>(v[k]);
            }}
        }} else {{
            const uint kh = tg_x - {num_q_heads}u;
            const ulong k_in_head_base = bt_idx * {k_stride}ul + ulong(kh) * {head_dim}ul;
            const ulong k_out_head_base = ((ulong(b_idx) * {num_kv_heads}ul + ulong(kh)) * L_len + ulong(t)) * {head_dim}ul;

            float v[{elems}];
            float local_sq = 0.0f;
            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < {elems}u; ++k) {{
                uint d = lane + k * 32u;
                T_K rk = k_in[k_in_head_base + ulong(d)];
                float kf = float(rk);
                v[k] = kf;
                local_sq = metal::fma(kf, kf, local_sq);
            }}

            float sum_sq = metal::simd_sum(local_sq);
            float inv_rms = metal::rsqrt(sum_sq * {inv_head_dim_str} + eps_buf[0]);

            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < {elems}u; ++k) {{
                uint d = lane + k * 32u;
                T_KW rw = k_norm_w1[d];
                v[k] = (v[k] * inv_rms) * float(rw);
            }}
            {rope_apply}
            MLX_MTL_PRAGMA_UNROLL
            for (uint k = 0u; k < {elems}u; ++k) {{
                uint d = lane + k * 32u;
                k_out[k_out_head_base + ulong(d)] = static_cast<T_K>(v[k]);
            }}
        }}
    """

    in_names = [
        "q_and_gate",
        "k_in",
        "q_norm_w1",
        "k_norm_w1",
        "eps_buf",
        "log2_theta_buf",
        "offset",
    ]
    if has_depths:
        in_names.append("depths")

    return mx.fast.metal_kernel(
        name=(
            f"coastline_qknorm_rope_multi_q{num_q_heads}_kv{num_kv_heads}_d{head_dim}_r{rotary_dim}"
            + ("_depths" if has_depths else "")
        ),
        input_names=in_names,
        output_names=["q_out", "k_out", "gate_out"],
        source=source,
        header="",
        ensure_row_contiguous=True,
    )


def fused_qknorm_rope_multi(
    q_and_gate: mx.array,
    k: mx.array,
    q_norm_w1: mx.array,
    k_norm_w1: mx.array,
    eps: float,
    offset: Union[int, mx.array],
    rope_theta: float = 10_000_000.0,
    num_q_heads: int = 24,
    num_kv_heads: int = 4,
    head_dim: int = 256,
    rotary_dim: int = 64,
    depths: Optional[Union[mx.array, Sequence[int]]] = None,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Fused multi-step (`L >= 1`, including prefill up to `L >= 16384`) Q/Gate split + QK-norm + transpose + partial NeoX RoPE.

    Applies position `offset + t` (or `offset + depths[t]` when `depths` is provided)
    for each token `t = 0 .. L - 1` across `B * L` tokens in a single zero-barrier Metal
    kernel launch with 64-bit `ulong` offsets and precomputed `precise::exp2` + `fast::cos/sin`
    RoPE trig.

    Args:
        q_and_gate: `[B, L, num_q_heads * 2 * head_dim]` (or `[B, L, num_q_heads, 2 * head_dim]`
            or `[B, num_q_heads * 2 * head_dim]` for `L == 1`).
        k: `[B, L, num_kv_heads * head_dim]` (or `[B, L, num_kv_heads, head_dim]`
            or `[B, num_kv_heads * head_dim]` for `L == 1`).
        q_norm_w1: `[head_dim]` zero-centered `1.0 + weight` FP32 buffer.
        k_norm_w1: `[head_dim]` zero-centered `1.0 + weight` FP32 buffer.
        eps: RMSNorm epsilon (e.g. `1e-6`).
        offset: Starting KV cache position offset (`int` or 0-d `int32` `mx.array`).
        rope_theta: RoPE frequency base (default `10_000_000.0`).
        num_q_heads: Number of query heads (default `24`).
        num_kv_heads: Number of KV heads (default `4`).
        head_dim: Per-head dimension, multiple of 32 (default `256`).
        rotary_dim: Partial RoPE dimension (default `64`).
        depths: Optional `[L]` (or `[1, L]`) `int32` per-token tree depth offsets; when
            provided, RoPE uses `offset + depths[tok]` instead of `offset + tok` (zero
            overhead when `None`).

    Returns:
        `(q_out, k_out, gate_out)` with shapes:
          - `q_out`: `[B, num_q_heads, L, head_dim]` (`q_and_gate.dtype`)
          - `k_out`: `[B, num_kv_heads, L, head_dim]` (`k.dtype`)
          - `gate_out`: `[B, L, num_q_heads * head_dim]` (`q_and_gate.dtype`)
    """
    if head_dim <= 0 or head_dim % 32 != 0:
        raise ValueError(f"head_dim must be a positive multiple of 32, got {head_dim}")
    if rotary_dim < 0 or rotary_dim > head_dim or rotary_dim % 2 != 0:
        raise ValueError(
            f"rotary_dim must be even and in [0, head_dim={head_dim}], got {rotary_dim}"
        )

    q_gate_dim = num_q_heads * 2 * head_dim
    k_dim = num_kv_heads * head_dim

    if q_and_gate.ndim == 4:
        B, L, Hq, D2 = q_and_gate.shape
        if Hq != num_q_heads or D2 != 2 * head_dim:
            raise ValueError(
                f"Expected q_and_gate shape (B, L, {num_q_heads}, {2 * head_dim}), "
                f"got {q_and_gate.shape}"
            )
    elif q_and_gate.ndim == 3:
        B, L, C = q_and_gate.shape
        if C != q_gate_dim:
            raise ValueError(
                f"Expected q_and_gate shape (B, L, {q_gate_dim}), got {q_and_gate.shape}"
            )
    elif q_and_gate.ndim == 2:
        B, C = q_and_gate.shape
        L = 1
        if C != q_gate_dim:
            raise ValueError(
                f"Expected q_and_gate shape (B, {q_gate_dim}), got {q_and_gate.shape}"
            )
    else:
        raise ValueError(f"Unexpected q_and_gate ndim/shape: {q_and_gate.shape}")

    if k.ndim == 4:
        Bk, Lk, Hkv, Dk = k.shape
        if Bk != B or Lk != L or Hkv != num_kv_heads or Dk != head_dim:
            raise ValueError(
                f"Expected k shape ({B}, {L}, {num_kv_heads}, {head_dim}), got {k.shape}"
            )
    elif k.ndim == 3:
        Bk, Lk, Ck = k.shape
        if Bk != B or Lk != L or Ck != k_dim:
            raise ValueError(f"Expected k shape ({B}, {L}, {k_dim}), got {k.shape}")
    elif k.ndim == 2:
        Bk, Ck = k.shape
        if Bk != B or L != 1 or Ck != k_dim:
            raise ValueError(f"Expected k shape ({B}, {k_dim}), got {k.shape}")
    else:
        raise ValueError(f"Unexpected k ndim/shape: {k.shape}")

    if q_norm_w1.shape != (head_dim,):
        raise ValueError(f"Expected q_norm_w1 shape ({head_dim},), got {q_norm_w1.shape}")
    if k_norm_w1.shape != (head_dim,):
        raise ValueError(f"Expected k_norm_w1 shape ({head_dim},), got {k_norm_w1.shape}")

    depths_i32: Optional[mx.array] = None
    if depths is not None:
        if isinstance(depths, mx.array):
            d_arr = depths[0] if (depths.ndim == 2 and int(depths.shape[0]) == 1) else depths
            if d_arr.ndim != 1 or int(d_arr.shape[0]) != L:
                raise ValueError(f"Expected depths shape ({L},) or (1, {L}), got {depths.shape}")
            depths_i32 = mx.contiguous(d_arr if d_arr.dtype == mx.int32 else d_arr.astype(mx.int32))
        else:
            d_seq = [int(x) for x in depths]
            if len(d_seq) != L:
                raise ValueError(f"Expected depths length {L}, got {len(d_seq)}")
            depths_i32 = mx.array(d_seq, dtype=mx.int32)

    if B == 0 or L == 0:
        return (
            mx.zeros((B, num_q_heads, L, head_dim), dtype=q_and_gate.dtype),
            mx.zeros((B, num_kv_heads, L, head_dim), dtype=k.dtype),
            mx.zeros((B, L, num_q_heads * head_dim), dtype=q_and_gate.dtype),
        )

    if isinstance(offset, mx.array):
        if offset.size != 1:
            raise ValueError(f"offset must be a scalar, got shape {offset.shape}")
        offset_arg: Union[int, mx.array] = offset.reshape(()).astype(mx.int32)
    else:
        offset_arg = int(offset)

    q_3d = q_and_gate.reshape(B, L, q_gate_dim)
    k_3d = k.reshape(B, L, k_dim)
    total_heads = num_q_heads + num_kv_heads
    log2_theta = math.log2(float(rope_theta)) if rotary_dim > 0 else 0.0
    use_depths = depths_i32 is not None and rotary_dim > 0

    kernel = _get_kernel_qknorm_rope_multi(
        num_q_heads, num_kv_heads, head_dim, rotary_dim, has_depths=use_depths
    )
    k_inputs = [
        q_3d,
        k_3d,
        q_norm_w1,
        k_norm_w1,
        _get_f32_buf(eps),
        _get_f32_buf(log2_theta),
        offset_arg,
    ]
    if use_depths:
        assert depths_i32 is not None
        k_inputs.append(depths_i32)

    q_out, k_out, gate_out = kernel(
        inputs=k_inputs,
        output_shapes=[
            (B, num_q_heads, L, head_dim),
            (B, num_kv_heads, L, head_dim),
            (B, L, num_q_heads * head_dim),
        ],
        output_dtypes=[q_3d.dtype, k_3d.dtype, q_3d.dtype],
        grid=(total_heads * 32, L, B),
        threadgroup=(32, 1, 1),
        template=[
            ("T_Q", q_3d.dtype),
            ("T_K", k_3d.dtype),
            ("T_QW", q_norm_w1.dtype),
            ("T_KW", k_norm_w1.dtype),
        ],
    )
    return q_out, k_out, gate_out


__all__ = [
    "fused_gdn_pre_delta_decode",
    "fused_gdn_pre_delta_multi",
    "fused_gated_delta_with_snapshots",
    "fused_rmsnorm_gated_basis_6144",
    "fused_attn_gate_basis_6144",
    "fused_qknorm_rope_decode",
    "fused_qknorm_rope_multi",
]
