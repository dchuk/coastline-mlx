"""Transferable mlxfast-qwen4 Gated DeltaNet (GDN) Optimizations for Coastline MLX.

Implements the benchmark-gatable Metal kernels and resident cold-state cache
ported from `mlxfast-qwen4-35b-a3b-engine` for Qwen4-35B-A3B (`HK=16, HV=32, D=128`)
and compatible GDN shapes (`D=128, HV % HK == 0`):

  1. `get_shared_cold_zero_gdn_states` (Wave 1.7, `COASTLINE_GDN_SHARED_ZERO_STATES`, default `"1"`):
       Resident read-only zero `(conv_state, ssm_state)` pair shared across all 30 GDN
       layers on cold prompts (saves 60 zero-fill launches + ~64 MB alloc churn/prompt).

  2. `fused_gdn_prefill_prework_slide4` (Wave 3.1, `COASTLINE_GDN_PREFILL_PREWORK`, default `"1"`):
       Single-launch sliding-4-row vectorized prework (`darkbloom_qwen4_gdn_prefill_slide4_vec`
       + fused `g`/`beta` gates): causal 4-tap depthwise conv1d + SiLU + FP32 L2-norm on `q`
       (with `head_k_dim**-0.5` readout scaling) and `k` + `new_conv_state [B, 3, C]` +
       FP32 `g`/`beta` for arbitrary `B >= 1, L >= 1`.

  3. `fused_gdn_norm_sigmoid_rht4096_multi` (Wave 1.4, `COASTLINE_GDN_NORM_RHT_MULTI`, default `"1"`):
       Multi-row generalization (`B >= 1, L >= 1`, `out_dtype in {bf16, f16, f32}`) of
       raw per-head-128 sigmoid-gated RMSNorm + forward unitary Basis_4096 (`FWHT_4096`).

  4. `fused_gdn_replay_fold_packed` (Wave 2.2, `COASTLINE_GDN_STATE_ONLY_FOLD`, default `"1"`):
       State-only packed 8-lane/row XOR-butterfly rollback kernel with `float4` FP32 state
       I/O and `packed_ushort4` key loads — zero `q` loads, zero `q @ S`, zero `y` output.

  5. `fused_gdn_prompt_delta_xor` (Wave 3.5, `COASTLINE_GDN_PROMPT_DELTA_XOR`, default `"0"`):
       Zero-TG-SRAM, zero-barrier `PromptDelta`-style sequential recurrence (`lanes in {4, 8}`)
       with interleaved dual-butterfly latency hiding (`pending` y-dot overlapped with `mem`).

  6. `fused_gdn_packed_window_verify` (Wave 5.3, `COASTLINE_GDN_PACKED_WINDOW_VERIFY`, default `"0"`):
       Monolithic 1-launch verify window (`B=1, 2 <= S <= 8, HK=16, HV=32, D=128`) with
       `stateLate=true`, adjacent 4-row ownership, and `qwen4_lane_sum<4>` / `qwen4_all_sum4`
       shared butterfly reductions (6/9 shuffles vs 20), emitting the DFlash rollback tape.
"""

from __future__ import annotations

import functools
import math
import threading
from typing import Dict, Optional, Sequence, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.gated_delta import gated_delta_ops as _mlx_lm_gated_delta_ops

from coastline_mlx._device import resolve_g13_bool_flag
from coastline_mlx.kernels.fused import _FUSED_MATH_HEADER
from coastline_mlx.qwen4.basis import _FWHT_POW2_HEADER

_INV_SQRT_128: float = 1.0 / math.sqrt(128.0)
_SCALE_4096: float = 1.0 / math.sqrt(4096.0)  # exact 0.015625 (1/64)

_VALID_RHT_OUT_DTYPES = (mx.bfloat16, mx.float16, mx.float32)


def _always_true() -> bool:
    return True


def _is_metal_gpu() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def _ensure_fp32(x: mx.array) -> mx.array:
    return x if x.dtype == mx.float32 else x.astype(mx.float32)


_F32_SCALAR_CACHE: Dict[float, mx.array] = {}
_F32_SCALAR_LOCK = threading.Lock()


def _get_f32_scalar(val: float) -> mx.array:
    key = float(val)
    with _F32_SCALAR_LOCK:
        arr = _F32_SCALAR_CACHE.get(key)
        if arr is None:
            arr = mx.array([key], dtype=mx.float32)
            _F32_SCALAR_CACHE[key] = arr
        return arr


def _normalize_conv_w_2d(conv_w: mx.array, conv_dim: int) -> mx.array:
    """Normalize depthwise `conv_w` from `[C, 4]`, `[C, 4, 1]`, or `[C, 1, 4]` to `[C, 4]`."""
    if conv_w.ndim == 2:
        if conv_w.shape != (conv_dim, 4):
            raise ValueError(f"Expected conv_w shape ({conv_dim}, 4), got {conv_w.shape}")
        return conv_w
    if conv_w.ndim == 3:
        if conv_w.shape == (conv_dim, 4, 1):
            return conv_w[:, :, 0]
        if conv_w.shape == (conv_dim, 1, 4):
            return conv_w[:, 0, :]
        raise ValueError(
            f"Expected conv_w shape ({conv_dim}, 4, 1) or ({conv_dim}, 1, 4), got {conv_w.shape}"
        )
    raise ValueError(f"Expected 2D or 3D conv_w for conv_dim={conv_dim}, got shape {conv_w.shape}")


# ==============================================================================
# 0. Environment Feature Toggles
# ==============================================================================


def gdn_shared_zero_states_enabled() -> bool:
    """Wave 1.7: `COASTLINE_GDN_SHARED_ZERO_STATES` (default `"1"`)."""
    return resolve_g13_bool_flag(
        "COASTLINE_GDN_SHARED_ZERO_STATES",
        default_on_g13=True,
        detector=_always_true,
    )


def gdn_prefill_prework_enabled() -> bool:
    """Wave 3.1: `COASTLINE_GDN_PREFILL_PREWORK` (default `"1"`)."""
    return resolve_g13_bool_flag(
        "COASTLINE_GDN_PREFILL_PREWORK",
        default_on_g13=True,
        detector=_always_true,
    )


def gdn_norm_rht_multi_enabled() -> bool:
    """Wave 1.4: `COASTLINE_GDN_NORM_RHT_MULTI` (default `"1"`)."""
    return resolve_g13_bool_flag(
        "COASTLINE_GDN_NORM_RHT_MULTI",
        default_on_g13=True,
        detector=_always_true,
    )


def gdn_state_only_fold_enabled() -> bool:
    """Wave 2.2: `COASTLINE_GDN_STATE_ONLY_FOLD` (default `"1"`)."""
    return resolve_g13_bool_flag(
        "COASTLINE_GDN_STATE_ONLY_FOLD",
        default_on_g13=True,
        detector=_always_true,
    )


def gdn_prompt_delta_xor_enabled() -> bool:
    """Wave 3.5: `COASTLINE_GDN_PROMPT_DELTA_XOR` (default `"1"`, validated +2.2%..+3.3% prefill win on G13)."""
    return resolve_g13_bool_flag(
        "COASTLINE_GDN_PROMPT_DELTA_XOR",
        default_on_g13=True,
        detector=_always_true,
    )


def gdn_packed_window_verify_enabled() -> bool:
    """Wave 5.3: `COASTLINE_GDN_PACKED_WINDOW_VERIFY` (default `"0"`, benchmark-gated)."""
    return resolve_g13_bool_flag(
        "COASTLINE_GDN_PACKED_WINDOW_VERIFY",
        default_on_g13=False,
    )


def gdn_verify_4row_enabled() -> bool:
    """Wave 4 (K2): `COASTLINE_GDN_VERIFY_4ROW` (default `"1"`, 256-TG 4.4 KB-SRAM 4-row GDN verify)."""
    return resolve_g13_bool_flag(
        "COASTLINE_GDN_VERIFY_4ROW",
        default_on_g13=True,
        detector=_always_true,
    )


def gdn_verify_no_state_write_enabled() -> bool:
    """Wave 4 (K2): `COASTLINE_GDN_VERIFY_NO_STATE_WRITE` (default `"1"`, validated `+7.7%` kernel / `+1.2..2.9%` bit-exact verify win by skipping 60 MiB/step dead state writes)."""
    return resolve_g13_bool_flag(
        "COASTLINE_GDN_VERIFY_NO_STATE_WRITE",
        default_on_g13=True,
        detector=_always_true,
    )


# ==============================================================================
# Common Metal Headers (Vectorized I/O + Shared Lane-Sum Butterflies)
# ==============================================================================

_GDN_VEC_IO_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

template <typename T>
inline metal::vec<T, 4> gdn_load4_vec(const device T* ptr) {
    if ((reinterpret_cast<ulong>(ptr) & (alignof(metal::vec<T, 4>) - 1ul)) == 0ul) {
        return *reinterpret_cast<const device metal::vec<T, 4>*>(ptr);
    }
    return metal::vec<T, 4>(ptr[0], ptr[1], ptr[2], ptr[3]);
}

template <>
inline metal::vec<bfloat16_t, 4> gdn_load4_vec<bfloat16_t>(const device bfloat16_t* ptr) {
    const ushort4 u = ushort4(*reinterpret_cast<const device packed_ushort4*>(ptr));
    return as_type<metal::vec<bfloat16_t, 4>>(u);
}

template <>
inline metal::vec<half, 4> gdn_load4_vec<half>(const device half* ptr) {
    const ushort4 u = ushort4(*reinterpret_cast<const device packed_ushort4*>(ptr));
    return as_type<metal::vec<half, 4>>(u);
}

template <typename T>
inline float4 gdn_load4_f32(const device T* ptr) {
    const metal::vec<T, 4> v = gdn_load4_vec<T>(ptr);
    return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}

template <>
inline float4 gdn_load4_f32<float>(const device float* ptr) {
    if ((reinterpret_cast<ulong>(ptr) & 15ul) == 0ul) {
        return *reinterpret_cast<const device float4*>(ptr);
    }
    return float4(ptr[0], ptr[1], ptr[2], ptr[3]);
}

template <typename T>
inline void gdn_store4_vec(device T* dst, metal::vec<T, 4> v) {
    if ((reinterpret_cast<ulong>(dst) & (alignof(metal::vec<T, 4>) - 1ul)) == 0ul) {
        *reinterpret_cast<device metal::vec<T, 4>*>(dst) = v;
    } else {
        dst[0] = v[0];
        dst[1] = v[1];
        dst[2] = v[2];
        dst[3] = v[3];
    }
}
"""

_QWEN4_LANE_SUMS_HEADER = r"""
// Shared SIMD-group butterfly reductions (ported from mlxfast Qwen4ExpLaneSums):
// Lane l ends with simd_sum(v[l % N]) in 6 shuffles (N=4) vs 20; qwen4_all_sum4
// distributes all 4 sums to every lane in 9 shuffles vs 20.
template <int M, int STRIDE>
struct Qwen4LaneHalve {
    static inline float run(const thread float* v, uint lane) {
        const bool upper = (lane & uint(STRIDE)) != 0u;
        float next[M / 2];
        MLX_MTL_PRAGMA_UNROLL
        for (int i = 0; i < M / 2; ++i) {
            const float keep = upper ? v[2 * i + 1] : v[2 * i];
            const float send = upper ? v[2 * i] : v[2 * i + 1];
            next[i] = keep + metal::simd_shuffle_xor(send, ushort(STRIDE));
        }
        return Qwen4LaneHalve<M / 2, 2 * STRIDE>::run(next, lane);
    }
};

template <int STRIDE>
struct Qwen4LaneHalve<1, STRIDE> {
    static inline float run(const thread float* v, uint) {
        float x = v[0];
        MLX_MTL_PRAGMA_UNROLL
        for (int s = STRIDE; s < 32; s *= 2) {
            x = x + metal::simd_shuffle_xor(x, ushort(s));
        }
        return x;
    }
};

template <int N>
inline float qwen4_lane_sum(const thread float* v, uint lane) {
    static_assert(N == 1 || N == 2 || N == 4 || N == 8 || N == 16, "N must be a power of 2 <= 16");
    return Qwen4LaneHalve<N, 1>::run(v, lane);
}

inline void qwen4_all_sum4(thread float* v, uint lane) {
    const bool b0 = (lane & 1u) != 0u;
    const bool b1 = (lane & 2u) != 0u;
    const float x = qwen4_lane_sum<4>(v, lane);
    const float y1 = metal::simd_shuffle_xor(x, ushort(1));
    const float y2 = metal::simd_shuffle_xor(x, ushort(2));
    const float y3 = metal::simd_shuffle_xor(y1, ushort(2));
    const float p = b0 ? y1 : x;
    const float q = b0 ? x : y1;
    const float r = b0 ? y3 : y2;
    const float u = b0 ? y2 : y3;
    v[0] = b1 ? r : p;
    v[1] = b1 ? u : q;
    v[2] = b1 ? p : r;
    v[3] = b1 ? q : u;
}
"""

_GDN_OPT_HEADER = _GDN_VEC_IO_HEADER + "\n" + _FUSED_MATH_HEADER
_GDN_PACKED_WINDOW_HEADER = _GDN_OPT_HEADER + "\n" + _QWEN4_LANE_SUMS_HEADER
_GDN_NORM_RHT_HEADER = _FWHT_POW2_HEADER + "\n" + _FUSED_MATH_HEADER


# ==============================================================================
# 1. Wave 1.7: Shared Resident Cold Zero GDN States
# ==============================================================================

_ColdZeroKey = Tuple[int, int, int, int, int, int, mx.Dtype, mx.Dtype]
_SHARED_COLD_ZERO_CACHE: Dict[_ColdZeroKey, Tuple[mx.array, mx.array]] = {}
_SHARED_COLD_ZERO_LOCK = threading.Lock()
_SHARED_COLD_ZERO_MAX_ENTRIES: int = 32


def clear_shared_cold_zero_gdn_states_cache() -> None:
    """Clear the cached resident cold zero `(conv_state, ssm_state)` buffers."""
    with _SHARED_COLD_ZERO_LOCK:
        _SHARED_COLD_ZERO_CACHE.clear()


def get_shared_cold_zero_gdn_states(
    batch_size: int,
    conv_dim: int,
    conv_kernel_minus_1: int,
    num_v_heads: int,
    dv: int,
    dk: int,
    conv_dtype: mx.Dtype = mx.bfloat16,
    state_dtype: mx.Dtype = mx.float32,
) -> Tuple[mx.array, mx.array]:
    """Return a resident read-only `(zero_conv, zero_ssm)` pair for cold GDN prompts.

    When `COASTLINE_GDN_SHARED_ZERO_STATES` is enabled (default `"1"`), caches and
    pre-evaluates one zero `(conv_state, ssm_state)` pair per geometry so all 30 GDN
    layers share a single resident zero buffer instead of launching 60 zero-fills and
    churning ~64 MB of allocations per cold prompt.

    IMPORTANT: Callers MUST treat the returned arrays as strictly read-only and NEVER
    mutate them in place. Because this module retains a strong reference in the cache,
    MLX will not donate these buffers to downstream outputs.
    """
    B = int(batch_size)
    C = int(conv_dim)
    K_m1 = int(conv_kernel_minus_1)
    Hv = int(num_v_heads)
    Dv = int(dv)
    Dk = int(dk)

    if not gdn_shared_zero_states_enabled():
        return (
            mx.zeros((B, K_m1, C), dtype=conv_dtype),
            mx.zeros((B, Hv, Dv, Dk), dtype=state_dtype),
        )

    key: _ColdZeroKey = (B, C, K_m1, Hv, Dv, Dk, conv_dtype, state_dtype)
    with _SHARED_COLD_ZERO_LOCK:
        cached = _SHARED_COLD_ZERO_CACHE.get(key)
        if cached is not None:
            return cached

    zero_conv = mx.zeros((B, K_m1, C), dtype=conv_dtype)
    zero_ssm = mx.zeros((B, Hv, Dv, Dk), dtype=state_dtype)
    mx.eval(zero_conv, zero_ssm)

    with _SHARED_COLD_ZERO_LOCK:
        cached = _SHARED_COLD_ZERO_CACHE.get(key)
        if cached is not None:
            return cached
        if len(_SHARED_COLD_ZERO_CACHE) >= _SHARED_COLD_ZERO_MAX_ENTRIES:
            _SHARED_COLD_ZERO_CACHE.pop(next(iter(_SHARED_COLD_ZERO_CACHE)))
        pair = (zero_conv, zero_ssm)
        _SHARED_COLD_ZERO_CACHE[key] = pair
        return pair


# ==============================================================================
# 2. Wave 3.1: Single-Launch Sliding-4-Row GDN Prefill Prework + Gates
# ==============================================================================


@functools.lru_cache(maxsize=8)
def _get_gdn_prefill_prework_slide4_kernel(
    fp32_silu: bool = False,
    write_conv_state: bool = True,
):
    """1-launch sliding-4-row vectorized GDN prework (`D=128, K=4`) + `g`/`beta` (+ optional `new_conv_state`).

    Grid: `(32, ceil(L / 4), B * (2 * HK + HV))`, Threadgroup: `(32, 1, 1)`.
    Each 32-lane SIMD group handles up to 4 consecutive time rows for one 128-dim head
    (4 channels/lane), loading up to 7 input rows + 4 conv taps once into registers via
    `packed_ushort4` / `vec<T, 4>` loads, computing causal conv1d + SiLU + FP32 L2-norm
    (with `1/sqrt(128)` scale on `q`), optionally emitting `new_conv_state [B, 3, C]` on
    the final tile (handling `L < 3` seamlessly), and computing FP32 `g` and `beta` on V-head TGs.

    When `fp32_silu=True`, keeps conv1d output and SiLU in FP32 without intermediate `InT`
    rounding, matching `L=1` `fused_gdn_pre_delta_noab_t1` / `fused_gdn_pre_delta_multi`.
    """
    if write_conv_state:
        last_tile_decl = "const bool is_last_tile = (t0 + 4u >= L);"
        conv_state_emit = """
        // Final tile directly emits new_conv_state[b, 0..2, c0..c0+3] with constant indices.
        if (is_last_tile) {
            V cs0, cs1, cs2;
            if (u_cnt == 4u) {
                cs0 = raw_rows[4]; cs1 = raw_rows[5]; cs2 = raw_rows[6];
            } else if (u_cnt == 3u) {
                cs0 = raw_rows[3]; cs1 = raw_rows[4]; cs2 = raw_rows[5];
            } else if (u_cnt == 2u) {
                cs0 = raw_rows[2]; cs1 = raw_rows[3]; cs2 = raw_rows[4];
            } else {
                cs0 = raw_rows[1]; cs1 = raw_rows[2]; cs2 = raw_rows[3];
            }
            gdn_store4_vec<InT>(new_conv_state + cs_b_off + 0ul * ulong(C) + ulong(c0), cs0);
            gdn_store4_vec<InT>(new_conv_state + cs_b_off + 1ul * ulong(C) + ulong(c0), cs1);
            gdn_store4_vec<InT>(new_conv_state + cs_b_off + 2ul * ulong(C) + ulong(c0), cs2);
        }"""
        output_names = ["q_out", "k_out", "v_out", "g_out", "beta_out", "new_conv_state"]
    else:
        last_tile_decl = ""
        conv_state_emit = ""
        output_names = ["q_out", "k_out", "v_out", "g_out", "beta_out"]

    if fp32_silu:
        silu_stmt = "xv[i] = coastline_silu_f32(acc);"
    else:
        silu_stmt = (
            "const float conv_f = float(static_cast<InT>(acc));\n"
            "                xv[i] = float(static_cast<InT>(coastline_silu_f32(conv_f)));"
        )

    source = f"""
        constexpr uint D = 128u;
        constexpr uint NUM_HEADS = uint(2 * HK + HV);
        constexpr uint C = NUM_HEADS * D;
        constexpr float INV_SQRT_D = {_INV_SQRT_128:.9g}f;

        const uint lane = thread_index_in_simdgroup;
        const uint tile = threadgroup_position_in_grid.y;
        const uint z_idx = threadgroup_position_in_grid.z;
        const uint b_idx = z_idx / NUM_HEADS;
        const uint head = z_idx % NUM_HEADS;

        const uint L = uint(qkv_shape[1]);
        const uint t0 = tile * 4u;
        if (t0 >= L) {{
            return;
        }}
        const uint u_cnt = (t0 + 4u <= L) ? 4u : (L - t0);
        {last_tile_decl}

        const uint c0 = head * D + lane * 4u;
        const ulong qkv_b_off = ulong(b_idx) * ulong(L) * ulong(C);
        const ulong cs_b_off = ulong(b_idx) * 3ul * ulong(C);

        // Load 4-tap depthwise conv weights once per 4-row tile for this lane's 4 channels.
        float4 taps[4];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 4u; ++i) {{
            taps[i] = gdn_load4_f32<WT>(conv_w + ulong(c0 + i) * 4ul);
        }}

        using V = metal::vec<InT, 4>;
        V raw_rows[7];
        if (t0 >= 3u && u_cnt == 4u) {{
            // Fast branch for all interior / full end tiles: all 7 rows strictly inside qkv.
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 7u; ++j) {{
                raw_rows[j] = gdn_load4_vec<InT>(
                    qkv + qkv_b_off + ulong(t0 + j - 3u) * ulong(C) + ulong(c0)
                );
            }}
        }} else {{
            const uint n_rows = u_cnt + 3u;
            MLX_MTL_PRAGMA_UNROLL
            for (uint j = 0u; j < 7u; ++j) {{
                if (j < n_rows) {{
                    const uint r = t0 + j;
                    const device InT* src = (r < 3u)
                        ? (conv_state + cs_b_off + ulong(r) * ulong(C) + ulong(c0))
                        : (qkv + qkv_b_off + ulong(r - 3u) * ulong(C) + ulong(c0));
                    raw_rows[j] = gdn_load4_vec<InT>(src);
                }}
            }}
        }}
        {conv_state_emit}

        const bool is_v = (head >= uint(2 * HK));
        const bool is_q = (head < uint(HK));

        MLX_MTL_PRAGMA_UNROLL
        for (uint u = 0u; u < 4u; ++u) {{
            if (u >= u_cnt) {{
                break;
            }}
            float4 xv;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 4u; ++i) {{
                float acc = float(raw_rows[u][i]) * taps[i].x;
                acc = metal::fma(float(raw_rows[u + 1u][i]), taps[i].y, acc);
                acc = metal::fma(float(raw_rows[u + 2u][i]), taps[i].z, acc);
                acc = metal::fma(float(raw_rows[u + 3u][i]), taps[i].w, acc);
                {silu_stmt}
            }}

            const ulong bt = ulong(b_idx) * ulong(L) + ulong(t0 + u);
            if (is_v) {{
                const uint hv = head - uint(2 * HK);
                const V out_v = V(
                    static_cast<InT>(xv.x),
                    static_cast<InT>(xv.y),
                    static_cast<InT>(xv.z),
                    static_cast<InT>(xv.w)
                );
                gdn_store4_vec<InT>(
                    v_out + (bt * ulong(HV) + ulong(hv)) * ulong(D) + ulong(lane) * 4ul,
                    out_v
                );
            }} else {{
                float sq = metal::fma(
                    xv.x, xv.x,
                    metal::fma(xv.y, xv.y, metal::fma(xv.z, xv.z, xv.w * xv.w))
                );
                float inv = metal::rsqrt(metal::simd_sum(sq) + 1e-6f);
                if (is_q) {{
                    inv *= INV_SQRT_D;
                }}
                xv *= inv;
                const V out_v = V(
                    static_cast<InT>(xv.x),
                    static_cast<InT>(xv.y),
                    static_cast<InT>(xv.z),
                    static_cast<InT>(xv.w)
                );
                device InT* dst_base = is_q ? q_out : k_out;
                const uint hk = is_q ? head : (head - uint(HK));
                gdn_store4_vec<InT>(
                    dst_base + (bt * ulong(HK) + ulong(hk)) * ulong(D) + ulong(lane) * 4ul,
                    out_v
                );
            }}
        }}

        // Piggyback FP32 g/beta gates onto V-head TGs (0 extra TGs, balances Q/K vs V work).
        if (is_v && lane < u_cnt) {{
            const uint hv = head - uint(2 * HK);
            const ulong ab_off = (ulong(b_idx) * ulong(L) + ulong(t0 + lane)) * ulong(HV) + ulong(hv);
            const float x_sp = float(a_in[ab_off]) + dt_bias[hv];
            const float sp = coastline_softplus_f32(x_sp);
            const float neg_a_sp = -metal::exp(A_log[hv]) * sp;
            g_out[ab_off] = (neg_a_sp < -104.0f) ? 0.0f : metal::exp(neg_a_sp);
            beta_out[ab_off] = coastline_sigmoid_f32(float(b_in[ab_off]));
        }}
    """
    kname = (
        "coastline_gdn_prefill_prework_slide4"
        + ("_fp32silu" if fp32_silu else "")
        + ("" if write_conv_state else "_nocs")
    )
    return mx.fast.metal_kernel(
        name=kname,
        input_names=["qkv", "conv_state", "conv_w", "a_in", "b_in", "A_log", "dt_bias"],
        output_names=output_names,
        source=source,
        header=_GDN_OPT_HEADER,
        ensure_row_contiguous=True,
    )


def _reference_gdn_prefill_prework(
    qkv: mx.array,
    conv_state: mx.array,
    conv_w_2d: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    fp32_silu: bool = False,
    write_conv_state: bool = True,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, Optional[mx.array]]:
    """Exact pure-MLX fallback matching `Qwen4GatedDeltaNet.__call__` (and optional `fp32_silu`)."""
    B, L, C = qkv.shape
    key_dim = num_k_heads * head_k_dim
    conv_input = mx.concatenate([conv_state.astype(qkv.dtype), qkv], axis=1)
    new_conv_state = mx.contiguous(conv_input[:, -3:, :]) if write_conv_state else None
    if fp32_silu:
        conv_w_3d = conv_w_2d.astype(mx.float32)[:, :, None]
        conv_out = nn.silu(mx.conv1d(conv_input.astype(mx.float32), conv_w_3d, groups=C))
        q_flat, k_flat, v_flat = mx.split(conv_out, [key_dim, 2 * key_dim], axis=-1)
        q_f = q_flat.reshape(B, L, num_k_heads, head_k_dim)
        k_f = k_flat.reshape(B, L, num_k_heads, head_k_dim)
        v = v_flat.reshape(B, L, num_v_heads, head_v_dim).astype(qkv.dtype)
    else:
        conv_w_3d = conv_w_2d.astype(qkv.dtype)[:, :, None]
        conv_out = nn.silu(mx.conv1d(conv_input, conv_w_3d, groups=C))
        q_flat, k_flat, v_flat = mx.split(conv_out, [key_dim, 2 * key_dim], axis=-1)
        q_f = q_flat.reshape(B, L, num_k_heads, head_k_dim).astype(mx.float32)
        k_f = k_flat.reshape(B, L, num_k_heads, head_k_dim).astype(mx.float32)
        v = v_flat.reshape(B, L, num_v_heads, head_v_dim)

    q = (
        (q_f * mx.rsqrt(mx.sum(q_f * q_f, axis=-1, keepdims=True) + 1e-6))
        * (head_k_dim ** -0.5)
    ).astype(v.dtype)
    k = (k_f * mx.rsqrt(mx.sum(k_f * k_f, axis=-1, keepdims=True) + 1e-6)).astype(v.dtype)

    g = mx.exp(
        -mx.exp(_ensure_fp32(A_log)) * nn.softplus(a.astype(mx.float32) + _ensure_fp32(dt_bias))
    )
    beta = mx.sigmoid(b.astype(mx.float32))
    return q, k, v, g, beta, new_conv_state


def fused_gdn_prefill_prework_slide4(
    qkv: mx.array,
    conv_state: mx.array,
    conv_w: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    num_k_heads: int = 16,
    num_v_heads: int = 32,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    *,
    fp32_silu: bool = False,
    write_conv_state: bool = True,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, Optional[mx.array]]:
    """Single-launch sliding-4-row GDN prefill prework + FP32 gates + optional `new_conv_state`.

    Args:
        qkv: `[B, L, C]` (`bf16`/`f16`/`f32`), `C = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim`.
        conv_state: `[B, 3, C]` causal conv1d history (`K - 1 = 3`).
        conv_w: `[C, 4]`, `[C, 4, 1]`, or `[C, 1, 4]` depthwise conv1d weights.
        a: `[B, L, num_v_heads]` pre-gate decay input.
        b: `[B, L, num_v_heads]` pre-gate update input.
        A_log: `[num_v_heads]` log-decay parameter (FP32).
        dt_bias: `[num_v_heads]` softplus bias (FP32).
        num_k_heads: Number of key/query heads (default `16`).
        num_v_heads: Number of value heads (default `32`).
        head_k_dim: Key/query head dimension (default `128`).
        head_v_dim: Value head dimension (default `128`).
        fp32_silu: When `True`, compute conv1d + SiLU + Q/K L2-norm in FP32 without
            intermediate `InT` rounding, matching `L=1` `fused_gdn_pre_delta_noab_t1` /
            `fused_gdn_pre_delta_multi` (default `False`).
        write_conv_state: When `False`, skip allocating/writing `new_conv_state` to DRAM
            and return `None` as the 6th tuple element (default `True`).

    Returns:
        `(q, k, v, g, beta, new_conv_state)` with shapes:
          - `q`: `[B, L, num_k_heads, head_k_dim]` (`qkv.dtype`)
          - `k`: `[B, L, num_k_heads, head_k_dim]` (`qkv.dtype`)
          - `v`: `[B, L, num_v_heads, head_v_dim]` (`qkv.dtype`)
          - `g`: `[B, L, num_v_heads]` (`float32`)
          - `beta`: `[B, L, num_v_heads]` (`float32`)
          - `new_conv_state`: `[B, 3, C]` (`qkv.dtype`), or `None` when `write_conv_state=False`.
    """
    hk = int(num_k_heads)
    hv = int(num_v_heads)
    dk = int(head_k_dim)
    dv = int(head_v_dim)
    conv_dim = 2 * hk * dk + hv * dv

    if qkv.ndim != 3 or qkv.shape[2] != conv_dim:
        raise ValueError(f"Expected qkv shape (B, L, {conv_dim}), got {qkv.shape}")
    B, L, _ = (int(x) for x in qkv.shape)
    if conv_state.shape != (B, 3, conv_dim):
        raise ValueError(f"Expected conv_state shape ({B}, 3, {conv_dim}), got {conv_state.shape}")
    if a.shape != (B, L, hv) or b.shape != (B, L, hv):
        raise ValueError(
            f"Expected a, b shapes ({B}, {L}, {hv}), got {a.shape} and {b.shape}"
        )
    if A_log.shape != (hv,) or dt_bias.shape != (hv,):
        raise ValueError(
            f"Expected A_log, dt_bias shapes ({hv},), got {A_log.shape} and {dt_bias.shape}"
        )
    conv_w_2d = _normalize_conv_w_2d(conv_w, conv_dim)

    io_dtype = qkv.dtype
    if B == 0 or L == 0:
        return (
            mx.zeros((B, L, hk, dk), dtype=io_dtype),
            mx.zeros((B, L, hk, dk), dtype=io_dtype),
            mx.zeros((B, L, hv, dv), dtype=io_dtype),
            mx.zeros((B, L, hv), dtype=mx.float32),
            mx.zeros((B, L, hv), dtype=mx.float32),
            (conv_state if conv_state.dtype == io_dtype else conv_state.astype(io_dtype))
            if write_conv_state
            else None,
        )

    if dk != 128 or dv != 128 or not _is_metal_gpu():
        return _reference_gdn_prefill_prework(
            qkv,
            conv_state,
            conv_w_2d,
            a,
            b,
            A_log,
            dt_bias,
            hk,
            hv,
            dk,
            dv,
            fp32_silu=fp32_silu,
            write_conv_state=write_conv_state,
        )

    cs_in = conv_state if conv_state.dtype == io_dtype else conv_state.astype(io_dtype)
    b_in = b if b.dtype == a.dtype else b.astype(a.dtype)
    a_log_f = _ensure_fp32(A_log)
    dt_bias_f = _ensure_fp32(dt_bias)

    n_tiles = (L + 3) // 4
    num_heads = 2 * hk + hv
    kern = _get_gdn_prefill_prework_slide4_kernel(
        fp32_silu=bool(fp32_silu),
        write_conv_state=bool(write_conv_state),
    )
    out_shapes = [
        (B, L, hk, 128),
        (B, L, hk, 128),
        (B, L, hv, 128),
        (B, L, hv),
        (B, L, hv),
    ]
    out_dtypes = [io_dtype, io_dtype, io_dtype, mx.float32, mx.float32]
    if write_conv_state:
        out_shapes.append((B, 3, conv_dim))
        out_dtypes.append(io_dtype)
    res = kern(
        inputs=[qkv, cs_in, conv_w_2d, a, b_in, a_log_f, dt_bias_f],
        template=[
            ("InT", io_dtype),
            ("WT", conv_w_2d.dtype),
            ("HK", hk),
            ("HV", hv),
        ],
        grid=(32, n_tiles, B * num_heads),
        threadgroup=(32, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if write_conv_state:
        return res[0], res[1], res[2], res[3], res[4], res[5]
    return res[0], res[1], res[2], res[3], res[4], None


# ==============================================================================
# 3. Wave 1.4: Multi-Row Fused GDN Sigmoid-Gated RMSNorm + Basis_4096
# ==============================================================================


@functools.lru_cache(maxsize=4)
def _get_gdn_norm_sigmoid_rht4096_multi_kernel(match_t1_round: bool = False):
    """Multi-row 16-SG (512-thread, 16 KB TG SRAM) raw gated RMSNorm + fwd_Basis_4096.

    Grid: `(512, B * L, 1)`, Threadgroup: `(512, 1, 1)`.
    Each SG processes 256 elements = 2 heads of 128, applies raw `RMSNorm(x, eps) * weight * sigmoid(z)`
    (NO `+1.0`, matching `Qwen4RMSNormGated`), multiplies `signs_4096`, runs 2-stage
    `FWHT_4096` (`FWHT_256` in registers -> 16 KB TG transpose -> `FWHT_16` in registers),
    scales by `1 / 64`, and stores to `OutT in {bfloat16, float16, float32}`.

    When `match_t1_round=True`, matches `L=1` `qwen4/fused.py:fused_gdn_norm_sigmoid_rht4096`
    (no intermediate `InT` round on `normed * norm_w` before `* g`).
    """
    if match_t1_round:
        head_a_body = """
            const float nv = float(static_cast<InT>(v[i] * rrms_a)) * float(norm_w[c]);
            const float g = coastline_sigmoid_f32(float(z[row_off + ulong(col)]));
            v[i] = float(static_cast<InT>(nv * g)) * signs_4096[col];"""
        head_b_body = """
            const float nv = float(static_cast<InT>(v[i] * rrms_b)) * float(norm_w[c - 128u]);
            const float g = coastline_sigmoid_f32(float(z[row_off + ulong(col)]));
            v[i] = float(static_cast<InT>(nv * g)) * signs_4096[col];"""
    else:
        head_a_body = """
            const InT n0 = static_cast<InT>(v[i] * rrms_a);
            const InT n1 = static_cast<InT>(float(n0) * float(static_cast<InT>(norm_w[c])));
            const float g = coastline_sigmoid_f32(float(z[row_off + ulong(col)]));
            v[i] = float(static_cast<InT>(float(n1) * g)) * signs_4096[col];"""
        head_b_body = """
            const InT n0 = static_cast<InT>(v[i] * rrms_b);
            const InT n1 = static_cast<InT>(float(n0) * float(static_cast<InT>(norm_w[c - 128u])));
            const float g = coastline_sigmoid_f32(float(z[row_off + ulong(col)]));
            v[i] = float(static_cast<InT>(float(n1) * g)) * signs_4096[col];"""

    source = f"""
        const uint tid = thread_position_in_threadgroup.x; // 0..511
        const uint sg = tid >> 5;                          // 0..15 (2 heads of 128 per SG)
        const uint lane = tid & 31u;
        const uint row = threadgroup_position_in_grid.y;
        const ulong row_off = ulong(row) * 4096ul;
        const uint block_off = sg * 256u;

        threadgroup float smem[16][256];

        float v[8];
        float sq_a = 0.0f;
        float sq_b = 0.0f;
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 4u; ++i) {{
            const uint c = i * 32u + lane;
            const float xv = float(x[row_off + ulong(block_off + c)]);
            v[i] = xv;
            sq_a = metal::fma(xv, xv, sq_a);
        }}
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 4u; i < 8u; ++i) {{
            const uint c = i * 32u + lane;
            const float xv = float(x[row_off + ulong(block_off + c)]);
            v[i] = xv;
            sq_b = metal::fma(xv, xv, sq_b);
        }}

        const float rrms_a = metal::rsqrt(metal::simd_sum(sq_a) * (1.0f / 128.0f) + eps[0]);
        const float rrms_b = metal::rsqrt(metal::simd_sum(sq_b) * (1.0f / 128.0f) + eps[0]);

        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 4u; ++i) {{
            const uint c = i * 32u + lane;
            const uint col = block_off + c;
            {head_a_body}
        }}
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 4u; i < 8u; ++i) {{
            const uint c = i * 32u + lane;
            const uint col = block_off + c;
            {head_b_body}
        }}

        fwht_256_unscaled(v, lane);
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 8u; ++i) {{
            const uint c = i * 32u + lane;
            smem[sg][c] = v[i];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 256u) {{
            float u[16];
            MLX_MTL_PRAGMA_UNROLL
            for (uint b = 0u; b < 16u; ++b) {{
                u[b] = smem[b][tid];
            }}
            fwht_16_in_reg(u);
            MLX_MTL_PRAGMA_UNROLL
            for (uint b = 0u; b < 16u; ++b) {{
                out_rot[row_off + ulong(b * 256u + tid)] = static_cast<OutT>(u[b] * {_SCALE_4096:.9g}f);
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name="coastline_gdn_norm_sig_rht4096_multi_t1" if match_t1_round else "coastline_gdn_norm_sig_rht4096_multi",
        input_names=["x", "z", "norm_w", "signs_4096", "eps"],
        output_names=["out_rot"],
        source=source,
        header=_GDN_NORM_RHT_HEADER,
        ensure_row_contiguous=True,
    )


def _reference_fwht_last(x: mx.array) -> mx.array:
    """Pure-MLX normalized Sylvester FWHT along the last power-of-2 axis (CPU fallback)."""
    orig_shape = x.shape
    d = int(orig_shape[-1])
    y = x.astype(mx.float32).reshape(-1, d)
    h = 1
    while h < d:
        y = y.reshape(-1, d // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = mx.concatenate([a + b, a - b], axis=-1).reshape(-1, d)
        h *= 2
    return (y * (d ** -0.5)).reshape(orig_shape)


def fused_gdn_norm_sigmoid_rht4096_multi(
    x: mx.array,
    z: mx.array,
    weight: mx.array,
    signs_4096: mx.array,
    eps: float = 1e-6,
    out_dtype: Optional[mx.Dtype] = None,
    *,
    match_t1_round: bool = False,
) -> mx.array:
    """Multi-row fused GDN raw sigmoid-gated RMSNorm (`32 x 128`) + forward `Basis_4096`.

    Matches `basis_out_in.apply_last(Qwen4RMSNormGated(128, eps, "sigmoid")(x, z).reshape(*lead, 4096), out_dtype=out_dtype)`
    for arbitrary `B >= 1, L >= 1` and `out_dtype in {mx.bfloat16, mx.float16, mx.float32}`.

    Args:
        x: `[..., 32, 128]` or `[..., 4096]` GDN recurrence output (`bf16`/`f16`/`f32`).
        z: Gate tensor with the same total element count as `x`.
        weight: `[128]` raw RMSNorm weight (NOT zero-centered / NO `+1.0`).
        signs_4096: `[4096]` SignVector `+/-1.0` array from `basis_out_in.signs`.
        eps: RMSNorm epsilon (default `1e-6`).
        out_dtype: Output dtype (`mx.bfloat16`, `mx.float16`, `mx.float32`, or `None` -> `x.dtype`).
        match_t1_round: When `True`, skips intermediate `InT` rounding on `normed * weight`
            before `* sigmoid(z)`, matching `L=1` `qwen4/fused.py:fused_gdn_norm_sigmoid_rht4096`
            bit-for-bit (default `False` to preserve existing `Qwen4RMSNormGated` parity tests).

    Returns:
        Rotated tensor of shape `(*lead, 4096)` (e.g., `[B, L, 4096]`) and dtype `out_dtype`.
    """
    if x.ndim >= 2 and x.shape[-2] == 32 and x.shape[-1] == 128:
        out_shape = (*x.shape[:-2], 4096)
    elif x.ndim >= 1 and x.shape[-1] == 4096:
        out_shape = tuple(x.shape)
    else:
        raise ValueError(
            f"Expected x trailing shape (32, 128) or (4096,), got shape {x.shape}"
        )

    if z.size != x.size:
        raise ValueError(f"z element count ({z.size}) does not match x ({x.size})")
    if weight.shape != (128,):
        raise ValueError(f"Expected weight shape (128,), got {weight.shape}")
    if signs_4096.shape != (4096,):
        raise ValueError(f"Expected signs_4096 shape (4096,), got {signs_4096.shape}")

    dt = x.dtype if out_dtype is None else out_dtype
    if dt not in _VALID_RHT_OUT_DTYPES:
        raise ValueError(
            f"Unsupported out_dtype={dt}; expected one of {_VALID_RHT_OUT_DTYPES}"
        )

    rows = x.size // 4096
    if rows == 0:
        return mx.zeros(out_shape, dtype=dt)

    if not _is_metal_gpu():
        in_dt = x.dtype
        xh = x.reshape(rows, 32, 128)
        zh = z.reshape(rows, 32, 128)
        n0 = mx.fast.rms_norm(xh.astype(mx.float32), None, float(eps)).astype(in_dt)
        if match_t1_round:
            normed_f = n0.astype(mx.float32) * weight.astype(mx.float32)
            gated = (normed_f * mx.sigmoid(zh.astype(mx.float32))).astype(in_dt)
        else:
            normed = n0 * weight.astype(in_dt)
            gated = (normed.astype(mx.float32) * mx.sigmoid(zh.astype(mx.float32))).astype(in_dt)
        signed = gated.reshape(rows, 4096).astype(mx.float32) * _ensure_fp32(signs_4096)
        return _reference_fwht_last(signed).astype(dt).reshape(out_shape)

    z_in = z if z.dtype == x.dtype else z.astype(x.dtype)
    signs_f = _ensure_fp32(signs_4096)
    eps_arr = _get_f32_scalar(eps)

    kern = _get_gdn_norm_sigmoid_rht4096_multi_kernel(match_t1_round=bool(match_t1_round))
    return kern(
        inputs=[x.reshape(rows, 4096), z_in.reshape(rows, 4096), weight, signs_f, eps_arr],
        template=[("InT", x.dtype), ("OutT", dt)],
        grid=(512, rows, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[dt],
    )[0]


# ==============================================================================
# 4. Wave 2.2: State-Only Packed GDN Replay Fold Kernel
# ==============================================================================


@functools.lru_cache(maxsize=1)
def _get_gdn_replay_fold_packed_kernel():
    """State-only 8-lane/row packed XOR-butterfly GDN fold (`Dk == 128, Dv == 128`, FP32 state).

    Grid: `(32, 32, B * Hv)`, Threadgroup: `(32, 4, 1)` (4 SGs/TG, 4 `dv` rows/SG,
    8 lanes/row, 16 FP32 state floats = `float4 s[4]` per lane). Uses `packed_ushort4`
    key loads and `float4` state I/O with ZERO `q` reads, ZERO `q @ S`, ZERO `y` writes.
    Exact binary-tree + XOR `(1, 2, 4)` reduction matches `mlx_lm.models.gated_delta`.
    """
    source = r"""
        const uint n = thread_position_in_grid.z;
        const uint b_idx = n / uint(Hv);
        const uint hv = n % uint(Hv);
        const uint hk = hv / uint(Hv / Hk);

        const uint lane = thread_index_in_simdgroup; // 0..31
        const uint row_in_sg = lane >> 3;            // 0..3 (4 dv rows per SG)
        const uint lane_in_row = lane & 7u;          // 0..7 (8 lanes per dv row)
        const uint dv = thread_position_in_grid.y * 4u + row_in_sg; // 0..127
        const uint d0 = lane_in_row * 16u;           // 0, 16, ..., 112

        const int T = k_shape[1];
        const ulong T_ul = ulong(T);
        const ulong k_step = ulong(Hk) * 128ul;
        const ulong v_step = ulong(Hv) * 128ul;
        const ulong g_step = ulong(Hv);

        const ulong state_base = (ulong(n) * 128ul + ulong(dv)) * 128ul + ulong(d0);
        float4 s[4];
        MLX_MTL_PRAGMA_UNROLL
        for (int c = 0; c < 4; ++c) {
            s[c] = gdn_load4_f32<float>(state_in + state_base + ulong(c) * 4ul);
        }

        const device InT* k_ptr = k + ulong(b_idx) * T_ul * k_step + ulong(hk) * 128ul + ulong(d0);
        const device InT* v_ptr = v + ulong(b_idx) * T_ul * v_step + ulong(hv) * 128ul;
        const device float* g_ptr = g + ulong(b_idx) * T_ul * g_step;
        const device float* beta_ptr = beta + ulong(b_idx) * T_ul * g_step;

        for (int t = 0; t < T; ++t) {
            const float gt = g_ptr[hv];
            const float bt = beta_ptr[hv];
            const float vt = float(v_ptr[dv]);

            float4 key[4];
            float sums[4];
            MLX_MTL_PRAGMA_UNROLL
            for (int c = 0; c < 4; ++c) {
                const float4 kv = gdn_load4_f32<InT>(k_ptr + ulong(c) * 4ul);
                key[c] = kv;
                const float4 sv = s[c] * gt;
                s[c] = sv;
                float acc = 0.0f;
                acc += sv.x * kv.x;
                acc += sv.y * kv.y;
                acc += sv.z * kv.z;
                acc += sv.w * kv.w;
                sums[c] = acc;
            }

            float mem = (sums[0] + sums[1]) + (sums[2] + sums[3]);
            mem += metal::simd_shuffle_xor(mem, ushort(1));
            mem += metal::simd_shuffle_xor(mem, ushort(2));
            mem += metal::simd_shuffle_xor(mem, ushort(4));

            const float delta = (vt - mem) * bt;
            MLX_MTL_PRAGMA_UNROLL
            for (int c = 0; c < 4; ++c) {
                s[c] = s[c] + key[c] * delta;
            }

            k_ptr += k_step;
            v_ptr += v_step;
            g_ptr += g_step;
            beta_ptr += g_step;
        }

        device float4* st_dst = reinterpret_cast<device float4*>(state_out + state_base);
        MLX_MTL_PRAGMA_UNROLL
        for (int c = 0; c < 4; ++c) {
            st_dst[c] = s[c];
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_gdn_replay_fold_packed",
        input_names=["k", "v", "g", "beta", "state_in"],
        output_names=["state_out"],
        source=source,
        header=_GDN_OPT_HEADER,
        ensure_row_contiguous=True,
    )


def _reference_replay_fold_ops(
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state_in: mx.array,
) -> mx.array:
    """Pure-MLX state-only recurrence fallback (CPU)."""
    _, T, Hk, _ = k.shape
    Hv = int(v.shape[2])
    k_exp = mx.repeat(k, Hv // Hk, axis=-2) if (Hv // Hk) > 1 else k
    st = _ensure_fp32(state_in)
    for t in range(int(T)):
        kt = k_exp[:, t].astype(mx.float32)
        vt = v[:, t].astype(mx.float32)
        gt = g[:, t].astype(mx.float32)
        bt = beta[:, t].astype(mx.float32)
        st = st * gt[..., None, None]
        kv_mem = mx.sum(st * kt[..., None, :], axis=-1)
        delta = (vt - kv_mem) * bt[..., None]
        st = st + kt[..., None, :] * delta[..., None]
    return st


def fused_gdn_replay_fold_packed(
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state_in: Optional[mx.array] = None,
) -> mx.array:
    """State-only packed GDN rollback kernel (NO `q`, NO `q @ S`, NO `y` output).

    Advances `state_in [B, HV, 128, 128]` (FP32) across `T` steps using:
      `S = S * g_t`, `kv_mem = S @ k_t`, `delta = (v_t - kv_mem) * beta_t`,
      `S = S + outer(delta, k_t)`
    with GQA mapping `hk = hv // (HV // HK)`.

    Args:
        k: `[B, T, HK, 128]` (`bf16`/`f16`/`f32`).
        v: `[B, T, HV, 128]` (`bf16`/`f16`/`f32`).
        g: `[B, T, HV]` scalar decay gate.
        beta: `[B, T, HV]` update rate.
        state_in: `[B, HV, 128, 128]` FP32 recurrent state (zeros if `None`).

    Returns:
        `state_out`: `[B, HV, 128, 128]` FP32 recurrent state.
    """
    if k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D k and v, got shapes {k.shape} and {v.shape}")
    B, T, Hk, Dk = (int(x) for x in k.shape)
    Bv, Tv, Hv, Dv = (int(x) for x in v.shape)
    if Bv != B or Tv != T:
        raise ValueError(f"v leading dims {(Bv, Tv)} do not match k {(B, T)}")
    if Dk != 128 or Dv != 128:
        raise ValueError(f"fused_gdn_replay_fold_packed requires Dk=Dv=128, got ({Dk}, {Dv})")
    if Hv % Hk != 0:
        raise ValueError(f"Hv ({Hv}) must be divisible by Hk ({Hk})")
    if g.shape != (B, T, Hv) or beta.shape != (B, T, Hv):
        raise ValueError(
            f"Expected g, beta shapes ({B}, {T}, {Hv}), got {g.shape} and {beta.shape}"
        )

    if state_in is None:
        st_in = mx.zeros((B, Hv, 128, 128), dtype=mx.float32)
    else:
        if state_in.shape != (B, Hv, 128, 128):
            raise ValueError(
                f"Expected state_in shape ({B}, {Hv}, 128, 128), got {state_in.shape}"
            )
        st_in = _ensure_fp32(state_in)

    if B == 0 or T == 0:
        return st_in

    if not _is_metal_gpu():
        return _reference_replay_fold_ops(k, v, g, beta, st_in)

    v_in = v if v.dtype == k.dtype else v.astype(k.dtype)
    g_in = _ensure_fp32(g)
    b_in = _ensure_fp32(beta)

    kern = _get_gdn_replay_fold_packed_kernel()
    return kern(
        inputs=[k, v_in, g_in, b_in, st_in],
        template=[("InT", k.dtype), ("Hk", Hk), ("Hv", Hv)],
        grid=(32, 32, B * Hv),
        threadgroup=(32, 4, 1),
        output_shapes=[(B, Hv, 128, 128)],
        output_dtypes=[mx.float32],
    )[0]


# ==============================================================================
# 5. Wave 3.5: PromptDelta Dual-Butterfly XOR Sequential Recurrence
# ==============================================================================


@functools.lru_cache(maxsize=4)
def _get_gdn_prompt_delta_xor_kernel(lanes: int):
    """Zero-TG-SRAM, zero-barrier `PromptDelta`-style XOR recurrence (`lanes in {4, 8}`).

    - `lanes == 4`: `8` `float4` state regs/lane (`32` floats), `8` `dv` rows/SG, `grid_y = 16`,
      XOR masks `1, 2`.
    - `lanes == 8`: `4` `float4` state regs/lane (`16` floats), `4` `dv` rows/SG, `grid_y = 32`,
      XOR masks `1, 2, 4`.
    Interleaves `pending += simd_shuffle_xor(pending, mask)` (prior step's `y` dot) directly
    inside `mem += simd_shuffle_xor(mem, mask)` to hide reduction latency outside the state loop.
    """
    if lanes not in (4, 8):
        raise ValueError(f"lanes must be 4 or 8, got {lanes}")
    chains = 32 // lanes
    rows_per_sg = chains
    lane_shift = 2 if lanes == 4 else 3
    lane_mask = lanes - 1
    d_stride = 4 * chains

    if lanes == 4:
        reduce_mem_local = (
            "float mem = ((sums[0] + sums[1]) + (sums[2] + sums[3]))"
            " + ((sums[4] + sums[5]) + (sums[6] + sums[7]));"
        )
        reduce_out_local = (
            "pending = ((out[0] + out[1]) + (out[2] + out[3]))"
            " + ((out[4] + out[5]) + (out[6] + out[7]));"
        )
        dual_xor = """
            mem += metal::simd_shuffle_xor(mem, ushort(1));
            pending += metal::simd_shuffle_xor(pending, ushort(1));
            mem += metal::simd_shuffle_xor(mem, ushort(2));
            pending += metal::simd_shuffle_xor(pending, ushort(2));
        """
        epilogue_xor = """
            pending += metal::simd_shuffle_xor(pending, ushort(1));
            pending += metal::simd_shuffle_xor(pending, ushort(2));
        """
    else:
        reduce_mem_local = "float mem = (sums[0] + sums[1]) + (sums[2] + sums[3]);"
        reduce_out_local = "pending = (out[0] + out[1]) + (out[2] + out[3]);"
        dual_xor = """
            mem += metal::simd_shuffle_xor(mem, ushort(1));
            pending += metal::simd_shuffle_xor(pending, ushort(1));
            mem += metal::simd_shuffle_xor(mem, ushort(2));
            pending += metal::simd_shuffle_xor(pending, ushort(2));
            mem += metal::simd_shuffle_xor(mem, ushort(4));
            pending += metal::simd_shuffle_xor(pending, ushort(4));
        """
        epilogue_xor = """
            pending += metal::simd_shuffle_xor(pending, ushort(1));
            pending += metal::simd_shuffle_xor(pending, ushort(2));
            pending += metal::simd_shuffle_xor(pending, ushort(4));
        """

    source = f"""
        constexpr int CHAINS = {chains};
        const uint n = thread_position_in_grid.z;
        const uint b_idx = n / uint(Hv);
        const uint hv = n % uint(Hv);
        const uint hk = hv / uint(Hv / Hk);

        const uint lane = thread_index_in_simdgroup;
        const uint row_in_sg = lane >> {lane_shift};
        const uint lane_in_row = lane & {lane_mask}u;
        const uint dv = thread_position_in_grid.y * {rows_per_sg}u + row_in_sg;
        const uint d0 = lane_in_row * {d_stride}u;

        const int T = q_shape[1];
        const ulong T_ul = ulong(T);
        const ulong k_step = ulong(Hk) * 128ul;
        const ulong v_step = ulong(Hv) * 128ul;
        const ulong g_step = ulong(Hv);

        const ulong state_base = (ulong(n) * 128ul + ulong(dv)) * 128ul + ulong(d0);
        float4 s[CHAINS];
        MLX_MTL_PRAGMA_UNROLL
        for (int c = 0; c < CHAINS; ++c) {{
            s[c] = gdn_load4_f32<float>(state_in + state_base + ulong(c) * 4ul);
        }}

        const device InT* q_ptr = q + ulong(b_idx) * T_ul * k_step + ulong(hk) * 128ul + ulong(d0);
        const device InT* k_ptr = k + ulong(b_idx) * T_ul * k_step + ulong(hk) * 128ul + ulong(d0);
        const device InT* v_ptr = v + ulong(b_idx) * T_ul * v_step + ulong(hv) * 128ul;
        device InT* y_base = y + ulong(b_idx) * T_ul * v_step + ulong(hv) * 128ul;
        const device float* g_ptr = g + ulong(b_idx) * T_ul * g_step;
        const device float* beta_ptr = beta + ulong(b_idx) * T_ul * g_step;

        float pending = 0.0f;
        #pragma clang loop unroll_count(2)
        for (int t = 0; t < T; ++t) {{
            const float gt = g_ptr[hv];
            const float bt = beta_ptr[hv];
            const float vt = float(v_ptr[dv]);

            float4 key[CHAINS];
            float4 query[CHAINS];
            MLX_MTL_PRAGMA_UNROLL
            for (int c = 0; c < CHAINS; ++c) {{
                key[c] = gdn_load4_f32<InT>(k_ptr + ulong(c) * 4ul);
                query[c] = gdn_load4_f32<InT>(q_ptr + ulong(c) * 4ul);
            }}

            float sums[CHAINS];
            MLX_MTL_PRAGMA_UNROLL
            for (int c = 0; c < CHAINS; ++c) {{
                const float4 sv = s[c] * gt;
                s[c] = sv;
                const float4 kv = key[c];
                float acc = 0.0f;
                acc += sv.x * kv.x;
                acc += sv.y * kv.y;
                acc += sv.z * kv.z;
                acc += sv.w * kv.w;
                sums[c] = acc;
            }}
            {reduce_mem_local}
            {dual_xor}
            const float delta = (vt - mem) * bt;
            if (t > 0 && lane_in_row == 0u) {{
                y_base[ulong(t - 1) * v_step + ulong(dv)] = static_cast<InT>(pending);
            }}

            float out[CHAINS];
            MLX_MTL_PRAGMA_UNROLL
            for (int c = 0; c < CHAINS; ++c) {{
                const float4 sv = s[c] + key[c] * delta;
                s[c] = sv;
                const float4 qv = query[c];
                float acc = 0.0f;
                acc += sv.x * qv.x;
                acc += sv.y * qv.y;
                acc += sv.z * qv.z;
                acc += sv.w * qv.w;
                out[c] = acc;
            }}
            {reduce_out_local}

            q_ptr += k_step;
            k_ptr += k_step;
            v_ptr += v_step;
            g_ptr += g_step;
            beta_ptr += g_step;
        }}

        if (T > 0) {{
            {epilogue_xor}
            if (lane_in_row == 0u) {{
                y_base[ulong(T - 1) * v_step + ulong(dv)] = static_cast<InT>(pending);
            }}
        }}

        device float4* st_dst = reinterpret_cast<device float4*>(state_out + state_base);
        MLX_MTL_PRAGMA_UNROLL
        for (int c = 0; c < CHAINS; ++c) {{
            st_dst[c] = s[c];
        }}
    """
    return mx.fast.metal_kernel(
        name=f"coastline_gdn_prompt_delta_xor_l{lanes}",
        input_names=["q", "k", "v", "g", "beta", "state_in"],
        output_names=["y", "state_out"],
        source=source,
        header=_GDN_OPT_HEADER,
        ensure_row_contiguous=True,
    )


def fused_gdn_prompt_delta_xor(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state_in: Optional[mx.array] = None,
    lanes: int = 8,
) -> Tuple[mx.array, mx.array]:
    """`PromptDelta`-style dual-butterfly XOR sequential GDN recurrence (`lanes in {4, 8}`).

    Args:
        q: `[B, T, HK, 128]` (`bf16`/`f16`/`f32`).
        k: `[B, T, HK, 128]` (`bf16`/`f16`/`f32`).
        v: `[B, T, HV, 128]` (`bf16`/`f16`/`f32`).
        g: `[B, T, HV]` scalar decay gate.
        beta: `[B, T, HV]` update rate.
        state_in: `[B, HV, 128, 128]` FP32 recurrent state (zeros if `None`).
        lanes: Lanes per `dv` row (`4` or `8`, default `8`).

    Returns:
        `(y [B, T, HV, 128], state_out [B, HV, 128, 128])` matching `mlx_lm.models.gated_delta`.
    """
    lanes_i = int(lanes)
    if lanes_i not in (4, 8):
        raise ValueError(f"lanes must be 4 or 8, got {lanes}")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D q, k, v tensors, got shapes {q.shape}, {k.shape}, {v.shape}"
        )
    B, T, Hk, Dk = (int(x) for x in q.shape)
    if k.shape != (B, T, Hk, Dk):
        raise ValueError(f"k shape {k.shape} does not match q shape {q.shape}")
    Bv, Tv, Hv, Dv = (int(x) for x in v.shape)
    if Bv != B or Tv != T:
        raise ValueError(f"v leading dims {(Bv, Tv)} do not match q {(B, T)}")
    if Dk != 128 or Dv != 128:
        raise ValueError(f"fused_gdn_prompt_delta_xor requires Dk=Dv=128, got ({Dk}, {Dv})")
    if Hv % Hk != 0:
        raise ValueError(f"Hv ({Hv}) must be divisible by Hk ({Hk})")
    if g.shape != (B, T, Hv) or beta.shape != (B, T, Hv):
        raise ValueError(
            f"Expected g, beta shapes ({B}, {T}, {Hv}), got {g.shape} and {beta.shape}"
        )

    if state_in is None:
        st_in = mx.zeros((B, Hv, 128, 128), dtype=mx.float32)
    else:
        if state_in.shape != (B, Hv, 128, 128):
            raise ValueError(
                f"Expected state_in shape ({B}, {Hv}, 128, 128), got {state_in.shape}"
            )
        st_in = _ensure_fp32(state_in)

    io_dtype = q.dtype
    if B == 0 or T == 0:
        return mx.zeros((B, T, Hv, 128), dtype=io_dtype), st_in

    k_in = k if k.dtype == io_dtype else k.astype(io_dtype)
    v_in = v if v.dtype == io_dtype else v.astype(io_dtype)
    g_in = _ensure_fp32(g)
    b_in = _ensure_fp32(beta)

    if not _is_metal_gpu():
        return _mlx_lm_gated_delta_ops(q, k_in, v_in, g_in, b_in, state=st_in, mask=None)

    grid_y = 4 * lanes_i  # 16 for lanes=4 (8 rows/SG), 32 for lanes=8 (4 rows/SG)
    kern = _get_gdn_prompt_delta_xor_kernel(lanes_i)
    y_out, st_out = kern(
        inputs=[q, k_in, v_in, g_in, b_in, st_in],
        template=[("InT", io_dtype), ("Hk", Hk), ("Hv", Hv)],
        grid=(32, grid_y, B * Hv),
        threadgroup=(32, 4, 1),
        output_shapes=[(B, T, Hv, 128), (B, Hv, 128, 128)],
        output_dtypes=[io_dtype, mx.float32],
    )
    return y_out, st_out


# ==============================================================================
# 6. Wave 5.3: Monolithic 1-Launch Packed Verify Window (2 <= S <= 8)
# ==============================================================================


@functools.lru_cache(maxsize=1)
def _get_gdn_packed_window_verify_kernel():
    """Monolithic 1-launch packed verify window (`B=1, 2 <= S <= 8, HK=16, HV=32, D=128`).

    Grid: `(512, 1, 32)`, Threadgroup: `(512, 1, 1)` (16 SGs x 32 lanes per value head; fits M1 Pro G13):
      - Stage 0 (before state load): SGs `0 .. S-1` preload `z` and `norm_w`, computing `sigmoid(z)`.
      - Stage 1 (before state load): SGs stride `task = sg; task < 3*S; task += 16` to compute
        causal 4-tap conv1d + SiLU + FP32 Q/K L2-norm (`q *= 1/sqrt(128)`), writing TG `tq/tk/tv`
        plus device `k_out`, `v_out`, and final `new_conv_state [1, 3, 8192]`; SG `15` computes
        `g`/`beta` -> TG + device.
      - Stage 2 (`stateLate=true`): each SG loads 8 adjacent FP32 state rows `dv = sg*8 + 0..7` (RPS=8),
        synchronizes once, runs `S` recurrence steps (two 4-row halves per SG) with `qwen4_all_sum4`
        (9 shuffles) and `qwen4_lane_sum<4>` (6 shuffles), writes `ty` and final `new_ssm_state [1, 32, 128, 128]`.
      - Stage 3: SGs `0 .. S-1` run raw per-head-128 RMSNorm * `norm_w` * `sigmoid(z)` and
        store `y_normed [1, S, 4096]`.
    """
    source = f"""
        static_assert(S >= 2 && S <= 8, "packed verify window supports 2 <= S <= 8");
        constexpr uint HK = 16u;
        constexpr uint HV = 32u;
        constexpr uint D = 128u;
        constexpr uint C = 8192u;
        constexpr uint NSG = 16u;
        constexpr uint LANES = 32u;
        constexpr float INV_SQRT_D = {_INV_SQRT_128:.9g}f;

        using V = metal::vec<InT, 4>;
        const uint tid = thread_position_in_threadgroup.x; // 0..511 (16 SGs, fits M1 Pro G13!)
        const uint sg = tid >> 5;                          // 0..15
        const uint lane = tid & 31u;                       // 0..31
        const uint hv = threadgroup_position_in_grid.z;    // 0..31
        const uint hk = hv >> 1;                           // 0..15

        threadgroup V tq[S * LANES];
        threadgroup V tk[S * LANES];
        threadgroup V tv[S * LANES];
        threadgroup V ty[S * LANES];
        threadgroup float tg_g[S];
        threadgroup float tg_beta[S];

        // Stage 0 (stateLate=true): small norm/gate pre-reads issue before 64 KB state load.
        const uint norm_s = sg; // 0..S-1 (S <= 8 < NSG=16)
        V w_pre = V(
            static_cast<InT>(0.0f),
            static_cast<InT>(0.0f),
            static_cast<InT>(0.0f),
            static_cast<InT>(0.0f)
        );
        float4 gate = float4(0.0f);
        if (norm_s < uint(S)) {{
            const ulong z_off = (ulong(norm_s) * ulong(HV) + ulong(hv)) * ulong(D) + ulong(lane) * 4ul;
            const float4 zv = gdn_load4_f32<InT>(zg + z_off);
            const float4 wv = gdn_load4_f32<NWT>(norm_w + ulong(lane) * 4ul);
            w_pre = V(
                static_cast<InT>(wv.x),
                static_cast<InT>(wv.y),
                static_cast<InT>(wv.z),
                static_cast<InT>(wv.w)
            );
            gate = float4(
                coastline_sigmoid_f32(zv.x),
                coastline_sigmoid_f32(zv.y),
                coastline_sigmoid_f32(zv.z),
                coastline_sigmoid_f32(zv.w)
            );
        }}

        // Stage 1: conv1d(K=4) + SiLU + FP32 Q/K L2-norm + emit k, v, new_conv_state.
        for (uint task = sg; task < 3u * uint(S); task += NSG) {{
            const uint s = task / 3u;
            const uint which = task % 3u; // 0=Q, 1=K, 2=V
            const uint head_ch = (which == 0u) ? hk : ((which == 1u) ? (HK + hk) : (2u * HK + hv));
            const uint ch_base = head_ch * D + lane * 4u;
            const bool write_shared = (which == 2u) || ((hv & 1u) == 0u);

            V raw_rows[4];
            MLX_MTL_PRAGMA_UNROLL
            for (uint tap = 0u; tap < 4u; ++tap) {{
                const uint j = s + tap;
                const device InT* src = (j < 3u)
                    ? (conv_state + ulong(j) * ulong(C) + ulong(ch_base))
                    : (qkv + ulong(j - 3u) * ulong(C) + ulong(ch_base));
                raw_rows[tap] = gdn_load4_vec<InT>(src);
            }}

            if (s == uint(S - 1) && write_shared) {{
                MLX_MTL_PRAGMA_UNROLL
                for (uint j = 0u; j < 3u; ++j) {{
                    gdn_store4_vec<InT>(
                        new_conv_state + ulong(j) * ulong(C) + ulong(ch_base),
                        raw_rows[j + 1u]
                    );
                }}
            }}

            float4 xv;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 4u; ++i) {{
                const float4 wv = gdn_load4_f32<WT>(conv_w + ulong(ch_base + i) * 4ul);
                float acc = float(raw_rows[0][i]) * wv.x;
                acc = metal::fma(float(raw_rows[1][i]), wv.y, acc);
                acc = metal::fma(float(raw_rows[2][i]), wv.z, acc);
                acc = metal::fma(float(raw_rows[3][i]), wv.w, acc);
                const float conv_f = float(static_cast<InT>(acc));
                xv[i] = float(static_cast<InT>(coastline_silu_f32(conv_f)));
            }}

            if (which != 2u) {{
                float sq = metal::fma(
                    xv.x, xv.x,
                    metal::fma(xv.y, xv.y, metal::fma(xv.z, xv.z, xv.w * xv.w))
                );
                float inv = metal::rsqrt(metal::simd_sum(sq) + 1e-6f);
                if (which == 0u) {{
                    inv *= INV_SQRT_D;
                }}
                xv *= inv;
            }}

            const V x_out = V(
                static_cast<InT>(xv.x),
                static_cast<InT>(xv.y),
                static_cast<InT>(xv.z),
                static_cast<InT>(xv.w)
            );
            const uint tg_idx = s * LANES + lane;
            if (which == 0u) {{
                tq[tg_idx] = x_out;
            }} else if (which == 1u) {{
                tk[tg_idx] = x_out;
                if ((hv & 1u) == 0u) {{
                    gdn_store4_vec<InT>(
                        k_out + (ulong(s) * ulong(HK) + ulong(hk)) * ulong(D) + ulong(lane) * 4ul,
                        x_out
                    );
                }}
            }} else {{
                tv[tg_idx] = x_out;
                gdn_store4_vec<InT>(
                    v_out + (ulong(s) * ulong(HV) + ulong(hv)) * ulong(D) + ulong(lane) * 4ul,
                    x_out
                );
            }}
        }}

        // Gate producer in SG 15.
        if (sg == NSG - 1u && lane < uint(S)) {{
            const uint s = lane;
            const ulong ab_off = ulong(s) * ulong(HV) + ulong(hv);
            const float x_sp = float(a_in[ab_off]) + dt_bias[hv];
            const float sp = coastline_softplus_f32(x_sp);
            const float neg_a_sp = -metal::exp(A_log[hv]) * sp;
            const float gv = (neg_a_sp < -104.0f) ? 0.0f : metal::exp(neg_a_sp);
            const float bv = coastline_sigmoid_f32(float(b_in[ab_off]));
            tg_g[s] = gv;
            tg_beta[s] = bv;
            g_out[ab_off] = gv;
            beta_out[ab_off] = bv;
        }}

        // Stage 2 (stateLate=true): load 8 adjacent FP32 state rows (RPS=8) AFTER producer reads.
        float4 state[8];
        MLX_MTL_PRAGMA_UNROLL
        for (uint r = 0u; r < 8u; ++r) {{
            const uint dv_row = sg * 8u + r;
            const ulong st_off = (ulong(hv) * ulong(D) + ulong(dv_row)) * ulong(D) + ulong(lane) * 4ul;
            state[r] = gdn_load4_f32<float>(state_in + st_off);
        }}

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int s = 0; s < S; ++s) {{
            const float g_v = tg_g[s];
            const float beta_v = tg_beta[s];
            const V k_raw = tk[uint(s) * LANES + lane];
            const V q_raw = tq[uint(s) * LANES + lane];
            const float4 k_vec = float4(float(k_raw[0]), float(k_raw[1]), float(k_raw[2]), float(k_raw[3]));
            const float4 q_vec = float4(float(q_raw[0]), float(q_raw[1]), float(q_raw[2]), float(q_raw[3]));

            MLX_MTL_PRAGMA_UNROLL
            for (uint half_r = 0u; half_r < 2u; ++half_r) {{
                const uint v_slot = sg * 2u + half_r;
                const V v_raw = tv[uint(s) * LANES + v_slot];
                const float4 v_vec = float4(float(v_raw[0]), float(v_raw[1]), float(v_raw[2]), float(v_raw[3]));
                const uint r_base = half_r * 4u;

                float kv_mem[4];
                MLX_MTL_PRAGMA_UNROLL
                for (uint r = 0u; r < 4u; ++r) {{
                    const float4 sv = state[r_base + r] * g_v;
                    state[r_base + r] = sv;
                    float acc = 0.0f;
                    acc += sv.x * k_vec.x;
                    acc += sv.y * k_vec.y;
                    acc += sv.z * k_vec.z;
                    acc += sv.w * k_vec.w;
                    kv_mem[r] = acc;
                }}
                qwen4_all_sum4(kv_mem, lane);

                float out[4];
                MLX_MTL_PRAGMA_UNROLL
                for (uint r = 0u; r < 4u; ++r) {{
                    const float delta = (v_vec[r] - kv_mem[r]) * beta_v;
                    const float4 sv = state[r_base + r] + k_vec * delta;
                    state[r_base + r] = sv;
                    float acc = 0.0f;
                    acc += sv.x * q_vec.x;
                    acc += sv.y * q_vec.y;
                    acc += sv.z * q_vec.z;
                    acc += sv.w * q_vec.w;
                    out[r] = acc;
                }}

                const float mine = qwen4_lane_sum<4>(out, lane);
                if (lane < 4u) {{
                    reinterpret_cast<threadgroup InT*>(ty)[(uint(s) * LANES + v_slot) * 4u + lane] =
                        static_cast<InT>(mine);
                }}
            }}
        }}

        // Store final SSM state after all S steps via coalesced float4 writes.
        MLX_MTL_PRAGMA_UNROLL
        for (uint r = 0u; r < 8u; ++r) {{
            const uint dv_idx = sg * 8u + r;
            const ulong st_off = (ulong(hv) * ulong(D) + ulong(dv_idx)) * ulong(D) + ulong(lane) * 4ul;
            *reinterpret_cast<device float4*>(new_ssm_state + st_off) = state[r];
        }}

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 3: raw per-head-128 RMSNorm * norm_w * sigmoid(z) -> y_normed [1, S, 4096].
        if (norm_s < uint(S)) {{
            const V vals = ty[norm_s * LANES + lane];
            const float4 x4 = float4(float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]));
            float sq = metal::fma(
                x4.x, x4.x,
                metal::fma(x4.y, x4.y, metal::fma(x4.z, x4.z, x4.w * x4.w))
            );
            const float rrms = metal::rsqrt(metal::simd_sum(sq) * (1.0f / 128.0f) + eps[0]);
            V res;
            MLX_MTL_PRAGMA_UNROLL
            for (int i = 0; i < 4; ++i) {{
                const InT n0 = static_cast<InT>(x4[i] * rrms);
                const InT n1 = static_cast<InT>(float(n0) * float(w_pre[i]));
                res[i] = static_cast<InT>(float(n1) * gate[i]);
            }}
            gdn_store4_vec<InT>(
                y_normed + (ulong(norm_s) * ulong(HV) + ulong(hv)) * ulong(D) + ulong(lane) * 4ul,
                res
            );
        }}
    """
    return mx.fast.metal_kernel(
        name="coastline_gdn_packed_window_verify",
        input_names=[
            "qkv",
            "zg",
            "conv_state",
            "conv_w",
            "a_in",
            "b_in",
            "A_log",
            "dt_bias",
            "norm_w",
            "state_in",
            "eps",
        ],
        output_names=[
            "y_normed",
            "new_conv_state",
            "new_ssm_state",
            "k_out",
            "v_out",
            "g_out",
            "beta_out",
        ],
        source=source,
        header=_GDN_PACKED_WINDOW_HEADER,
        ensure_row_contiguous=True,
    )


def fused_gdn_packed_window_verify(
    qkv: mx.array,
    z: mx.array,
    conv_state: mx.array,
    conv_w: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    norm_w: mx.array,
    state_in: Optional[mx.array] = None,
    eps: float = 1e-6,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Monolithic 1-launch GDN verify window for `B=1, 2 <= S <= 8, HK=16, HV=32, D=128`.

    Combines conv1d(K=4) + SiLU + Q/K L2-norm + `g`/`beta` gates + `S`-step gated delta
    recurrence (`stateLate=true`, adjacent 4-row ownership, `qwen4_all_sum4` +
    `qwen4_lane_sum<4>`) + raw sigmoid-gated RMSNorm in ONE launch while emitting
    `(k, v, g, beta)` for DFlash rollback replay.

    Args:
        qkv: `[1, S, 8192]` (`2 <= S <= 8`, `bf16`/`f16`/`f32`).
        z: `[1, S, 32, 128]` or `[1, S, 4096]` gate input.
        conv_state: `[1, 3, 8192]` conv history.
        conv_w: `[8192, 4]`, `[8192, 4, 1]`, or `[8192, 1, 4]` depthwise conv weight.
        a: `[1, S, 32]` pre-gate decay input.
        b: `[1, S, 32]` pre-gate update input.
        A_log: `[32]` FP32 log-decay parameter.
        dt_bias: `[32]` FP32 softplus bias.
        norm_w: `[128]` raw RMSNorm weight (NO `+1.0`).
        state_in: `[1, 32, 128, 128]` FP32 SSM state (zeros if `None`).
        eps: RMSNorm epsilon (default `1e-6`).

    Returns:
        `(y_normed, new_conv_state, new_ssm_state, k, v, g, beta)` with shapes:
          - `y_normed`: `[1, S, 4096]` (`qkv.dtype`)
          - `new_conv_state`: `[1, 3, 8192]` (`qkv.dtype`)
          - `new_ssm_state`: `[1, 32, 128, 128]` (`float32`)
          - `k`: `[1, S, 16, 128]` (`qkv.dtype`)
          - `v`: `[1, S, 32, 128]` (`qkv.dtype`)
          - `g`: `[1, S, 32]` (`float32`)
          - `beta`: `[1, S, 32]` (`float32`)
    """
    if qkv.ndim != 3 or qkv.shape[0] != 1 or qkv.shape[2] != 8192:
        raise ValueError(f"Expected qkv shape (1, S, 8192), got {qkv.shape}")
    S = int(qkv.shape[1])
    if S < 2 or S > 8:
        raise ValueError(f"fused_gdn_packed_window_verify requires 2 <= S <= 8, got S={S}")

    if z.shape == (1, S, 32, 128):
        z_4d = z
    elif z.shape == (1, S, 4096):
        z_4d = z.reshape(1, S, 32, 128)
    else:
        raise ValueError(
            f"Expected z shape (1, {S}, 32, 128) or (1, {S}, 4096), got {z.shape}"
        )

    if conv_state.shape != (1, 3, 8192):
        raise ValueError(f"Expected conv_state shape (1, 3, 8192), got {conv_state.shape}")
    conv_w_2d = _normalize_conv_w_2d(conv_w, 8192)
    if a.shape != (1, S, 32) or b.shape != (1, S, 32):
        raise ValueError(f"Expected a, b shapes (1, {S}, 32), got {a.shape} and {b.shape}")
    if A_log.shape != (32,) or dt_bias.shape != (32,):
        raise ValueError(
            f"Expected A_log, dt_bias shapes (32,), got {A_log.shape} and {dt_bias.shape}"
        )
    if norm_w.shape != (128,):
        raise ValueError(f"Expected norm_w shape (128,), got {norm_w.shape}")

    if state_in is None:
        st_in = mx.zeros((1, 32, 128, 128), dtype=mx.float32)
    else:
        if state_in.shape != (1, 32, 128, 128):
            raise ValueError(
                f"Expected state_in shape (1, 32, 128, 128), got {state_in.shape}"
            )
        st_in = _ensure_fp32(state_in)

    io_dtype = qkv.dtype
    z_in = z_4d if z_4d.dtype == io_dtype else z_4d.astype(io_dtype)
    cs_in = conv_state if conv_state.dtype == io_dtype else conv_state.astype(io_dtype)
    b_in = b if b.dtype == a.dtype else b.astype(a.dtype)
    a_log_f = _ensure_fp32(A_log)
    dt_bias_f = _ensure_fp32(dt_bias)

    if not _is_metal_gpu():
        q_r, k_r, v_r, g_r, beta_r, new_cs = _reference_gdn_prefill_prework(
            qkv, cs_in, conv_w_2d, a, b_in, a_log_f, dt_bias_f, 16, 32, 128, 128
        )
        y_raw, new_ssm = _mlx_lm_gated_delta_ops(q_r, k_r, v_r, g_r, beta_r, state=st_in, mask=None)
        normed = mx.fast.rms_norm(y_raw.astype(mx.float32), None, float(eps)).astype(io_dtype)
        normed = normed * norm_w.astype(io_dtype)
        y_normed = (normed.astype(mx.float32) * mx.sigmoid(z_in.astype(mx.float32))).astype(io_dtype)
        return y_normed.reshape(1, S, 4096), new_cs, new_ssm, k_r, v_r, g_r, beta_r

    eps_arr = _get_f32_scalar(eps)
    kern = _get_gdn_packed_window_verify_kernel()
    y_normed, new_cs, new_ssm, k_out, v_out, g_out, beta_out = kern(
        inputs=[qkv, z_in, cs_in, conv_w_2d, a, b_in, a_log_f, dt_bias_f, norm_w, st_in, eps_arr],
        template=[
            ("InT", io_dtype),
            ("WT", conv_w_2d.dtype),
            ("NWT", norm_w.dtype),
            ("S", S),
        ],
        grid=(512, 1, 32),
        threadgroup=(512, 1, 1),
        output_shapes=[
            (1, S, 4096),
            (1, 3, 8192),
            (1, 32, 128, 128),
            (1, S, 16, 128),
            (1, S, 32, 128),
            (1, S, 32),
            (1, S, 32),
        ],
        output_dtypes=[
            io_dtype,
            io_dtype,
            mx.float32,
            io_dtype,
            io_dtype,
            mx.float32,
            mx.float32,
        ],
    )
    return y_normed, new_cs, new_ssm, k_out, v_out, g_out, beta_out


# ==============================================================================
# 7. Wave 4 (K2): 256-TG (8x32) 4-Row Interleaved 4.4 KB-SRAM GDN Verify & Commit
# ==============================================================================


_DUMMY_ZERO_F32_1: Optional[mx.array] = None
_DUMMY_ZERO_LOCK = threading.Lock()


def _get_dummy_zero_f32_1() -> mx.array:
    global _DUMMY_ZERO_F32_1
    with _DUMMY_ZERO_LOCK:
        if _DUMMY_ZERO_F32_1 is None:
            _DUMMY_ZERO_F32_1 = mx.zeros((1,), dtype=mx.float32)
        return _DUMMY_ZERO_F32_1


@functools.lru_cache(maxsize=4)
def _get_gdn_verify_4row_kernel(write_state: bool = True, has_state: bool = True):
    """256-TG (`8 x HV`) 4-row interleaved 4,416 B-SRAM GDN verify kernel (`B=1, 1 <= L <= 16, D=128`).

    Ported from `oxil_q4_gdn_verify_l8` (`qwen4_gdn.hpp`) with 8-token chunked staging so
    BOTH `L <= 8` AND `9 <= L <= 16` fit strictly inside 4,416 B TG SRAM (16-bit `InT`):
      - `tg_q[8 * 32]` (`vec<InT, 4>`): 2,048 B
      - `tg_k[8 * 32]` (`vec<InT, 4>`): 2,048 B
      - `tg_v[8 * 16]` (`InT`):           256 B
      - `tg_g[8]` + `tg_b[8]` (`float`):   64 B
      - Total: 4,416 B -> max occupancy on Apple G13 (M1 Pro).
    Grid: `(8 * 128, HV, 1)`, Threadgroup: `(128, 1, 1)` (4 SGs x 4 rows/SG = 16 rows/TG).
    When `write_state=False`, omits allocating/writing the 2 MiB/layer `state_out` buffer.
    When `has_state=False`, omits binding `state_in` (avoids MLX `constant` cast on dummy buffers).
    """
    if has_state:
        state_load = """
        const device float4* st_in4 = reinterpret_cast<const device float4*>(state_in) + s_head;
        float4 s0 = st_in4[r0];
        float4 s1 = st_in4[r1];
        float4 s2 = st_in4[r2];
        float4 s3 = st_in4[r3];
        """
        input_names = ["q", "k", "v", "g", "beta", "state_in"]
        st_tag = "s1"
    else:
        state_load = """
        float4 s0 = float4(0.0f);
        float4 s1 = float4(0.0f);
        float4 s2 = float4(0.0f);
        float4 s3 = float4(0.0f);
        """
        input_names = ["q", "k", "v", "g", "beta"]
        st_tag = "s0"

    if write_state:
        state_store = """
        device float4* st_out4 = reinterpret_cast<device float4*>(state_out) + s_head;
        st_out4[r0] = s0;
        st_out4[r1] = s1;
        st_out4[r2] = s2;
        st_out4[r3] = s3;
        """
        output_names = ["y", "state_out"]
        kname = f"coastline_gdn_verify_4row_ws_{st_tag}"
    else:
        state_store = ""
        output_names = ["y"]
        kname = f"coastline_gdn_verify_4row_nows_{st_tag}"

    source = f"""
        constexpr uint D = 128u;
        constexpr uint DK4 = 32u;
        using V = metal::vec<InT, 4>;

        const uint tile = threadgroup_position_in_grid.x;   // 0..7
        const uint hv = threadgroup_position_in_grid.y;     // 0..HV-1
        const uint tid = thread_position_in_threadgroup.x;  // 0..127
        const uint sg = tid >> 5;                           // 0..3
        const uint lane = tid & 31u;                        // 0..31
        const uint steps = uint(q_shape[1]);
        const uint dv_base = tile * 16u + sg * 4u;
        const uint dv_loc0 = sg * 4u;
        const uint hk = hv / uint(HV / HK);

        // Native 16-bit Q/K/V staging in 8-token chunks: exact 4,416 B for BF16/FP16.
        alignas(16) threadgroup V tg_q[8 * 32];
        alignas(16) threadgroup V tg_k[8 * 32];
        threadgroup InT tg_v[8 * 16];
        threadgroup float tg_g[8];
        threadgroup float tg_b[8];

        const ulong s_head = ulong(hv) * ulong(D) * ulong(DK4);
        const ulong r0 = ulong(dv_base + 0u) * ulong(DK4) + ulong(lane);
        const ulong r1 = ulong(dv_base + 1u) * ulong(DK4) + ulong(lane);
        const ulong r2 = ulong(dv_base + 2u) * ulong(DK4) + ulong(lane);
        const ulong r3 = ulong(dv_base + 3u) * ulong(DK4) + ulong(lane);
        {state_load}

        for (uint t_base = 0u; t_base < steps; t_base += 8u) {{
            if (t_base > 0u) {{
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            const uint chunk = (t_base + 8u <= steps) ? 8u : (steps - t_base);

            if (sg == 0u) {{
                for (uint t = 0u; t < chunk; ++t) {{
                    const ulong qk = (ulong(t_base + t) * ulong(HK) + ulong(hk)) * ulong(D) + ulong(lane) * 4ul;
                    tg_q[t * 32u + lane] = gdn_load4_vec<InT>(q + qk);
                }}
            }} else if (sg == 1u) {{
                for (uint t = 0u; t < chunk; ++t) {{
                    const ulong qk = (ulong(t_base + t) * ulong(HK) + ulong(hk)) * ulong(D) + ulong(lane) * 4ul;
                    tg_k[t * 32u + lane] = gdn_load4_vec<InT>(k + qk);
                }}
            }} else if (sg == 2u && lane < chunk) {{
                const ulong gb = ulong(t_base + lane) * ulong(HV) + ulong(hv);
                tg_g[lane] = g[gb];
                tg_b[lane] = beta[gb];
            }}
            for (uint idx = tid; idx < chunk * 16u; idx += 128u) {{
                const uint vt_idx = idx >> 4u;
                const uint dv_loc = idx & 15u;
                tg_v[idx] = v[(ulong(t_base + vt_idx) * ulong(HV) + ulong(hv)) * ulong(D) + ulong(tile * 16u + dv_loc)];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint t = 0u; t < chunk; ++t) {{
                const V kv_raw = tg_k[t * 32u + lane];
                const V qv_raw = tg_q[t * 32u + lane];
                const float4 kt = float4(float(kv_raw[0]), float(kv_raw[1]), float(kv_raw[2]), float(kv_raw[3]));
                const float4 qt = float4(float(qv_raw[0]), float(qv_raw[1]), float(qv_raw[2]), float(qv_raw[3]));
                const float gt = tg_g[t];
                const float bt = tg_b[t];

                s0 *= gt; s1 *= gt; s2 *= gt; s3 *= gt;
                const float kv0 = metal::simd_sum(metal::dot(s0, kt));
                const float kv1 = metal::simd_sum(metal::dot(s1, kt));
                const float kv2 = metal::simd_sum(metal::dot(s2, kt));
                const float kv3 = metal::simd_sum(metal::dot(s3, kt));

                s0 = metal::fma(kt, float4((float(tg_v[t * 16u + dv_loc0 + 0u]) - kv0) * bt), s0);
                s1 = metal::fma(kt, float4((float(tg_v[t * 16u + dv_loc0 + 1u]) - kv1) * bt), s1);
                s2 = metal::fma(kt, float4((float(tg_v[t * 16u + dv_loc0 + 2u]) - kv2) * bt), s2);
                s3 = metal::fma(kt, float4((float(tg_v[t * 16u + dv_loc0 + 3u]) - kv3) * bt), s3);

                const float o0 = metal::simd_sum(metal::dot(s0, qt));
                const float o1 = metal::simd_sum(metal::dot(s1, qt));
                const float o2 = metal::simd_sum(metal::dot(s2, qt));
                const float o3 = metal::simd_sum(metal::dot(s3, qt));

                if (lane == 0u) {{
                    device InT* op = y + (ulong(t_base + t) * ulong(HV) + ulong(hv)) * ulong(D) + ulong(dv_base);
                    op[0] = static_cast<InT>(o0);
                    op[1] = static_cast<InT>(o1);
                    op[2] = static_cast<InT>(o2);
                    op[3] = static_cast<InT>(o3);
                }}
            }}
        }}
        {state_store}
    """
    return mx.fast.metal_kernel(
        name=kname,
        input_names=input_names,
        output_names=output_names,
        source=source,
        header=_GDN_VEC_IO_HEADER,
        ensure_row_contiguous=True,
    )


def fused_gdn_verify_4row(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state_in: Optional[mx.array] = None,
    *,
    write_state: bool = True,
) -> Tuple[mx.array, Optional[mx.array]]:
    """256-TG (`8 x HV`) 4-row interleaved 4.4 KB-SRAM GDN verify kernel (`B=1, 1 <= L <= 16, D=128`).

    Stages `q/k/v` in 16-bit TG SRAM in 8-token chunks (4,416 B total) and holds 4 state
    rows (`4 x float4 = 16` FP32 regs/lane) register-resident across all `L` steps.

    Args:
        q: `[1, L, HK, 128]` (`bf16`/`f16`/`f32`).
        k: `[1, L, HK, 128]` (`bf16`/`f16`/`f32`).
        v: `[1, L, HV, 128]` (`bf16`/`f16`/`f32`).
        g: `[1, L, HV]` scalar decay gate.
        beta: `[1, L, HV]` update rate.
        state_in: `[1, HV, 128, 128]` FP32 recurrent state (zeros if `None`).
        write_state: When `False` (speculative verify), skips writing the 2 MiB/layer
            `state_out` buffer to DRAM and returns `(y, None)` (default `True`).

    Returns:
        `(y [1, L, HV, 128], state_out [1, HV, 128, 128] or None)`.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D q, k, v tensors, got shapes {q.shape}, {k.shape}, {v.shape}"
        )
    B, L, Hk, Dk = (int(x) for x in q.shape)
    if B != 1:
        raise ValueError(f"fused_gdn_verify_4row requires B=1, got B={B}")
    if k.shape != (B, L, Hk, Dk):
        raise ValueError(f"k shape {k.shape} does not match q shape {q.shape}")
    Bv, Lv, Hv, Dv = (int(x) for x in v.shape)
    if Bv != B or Lv != L:
        raise ValueError(f"v leading dims {(Bv, Lv)} do not match q {(B, L)}")
    if Dk != 128 or Dv != 128:
        raise ValueError(f"fused_gdn_verify_4row requires Dk=Dv=128, got ({Dk}, {Dv})")
    if Hv % Hk != 0:
        raise ValueError(f"Hv ({Hv}) must be divisible by Hk ({Hk})")
    if g.shape != (B, L, Hv) or beta.shape != (B, L, Hv):
        raise ValueError(
            f"Expected g, beta shapes ({B}, {L}, {Hv}), got {g.shape} and {beta.shape}"
        )

    io_dtype = q.dtype
    has_state = state_in is not None
    if has_state:
        assert state_in is not None
        if state_in.shape != (B, Hv, 128, 128):
            raise ValueError(
                f"Expected state_in shape ({B}, {Hv}, 128, 128), got {state_in.shape}"
            )
        st_in = _ensure_fp32(state_in)
    else:
        st_in = _get_dummy_zero_f32_1()

    if L == 0:
        st_empty = (
            (st_in if has_state else mx.zeros((B, Hv, 128, 128), dtype=mx.float32))
            if write_state
            else None
        )
        return mx.zeros((B, 0, Hv, 128), dtype=io_dtype), st_empty

    k_in = k if k.dtype == io_dtype else k.astype(io_dtype)
    v_in = v if v.dtype == io_dtype else v.astype(io_dtype)
    g_in = _ensure_fp32(g)
    b_in = _ensure_fp32(beta)

    if not _is_metal_gpu():
        st_ref = st_in if has_state else mx.zeros((B, Hv, 128, 128), dtype=mx.float32)
        y_ref, st_out = _mlx_lm_gated_delta_ops(q, k_in, v_in, g_in, b_in, state=st_ref, mask=None)
        return y_ref, (st_out if write_state else None)

    kern = _get_gdn_verify_4row_kernel(write_state=bool(write_state), has_state=has_state)
    out_shapes = [(1, L, Hv, 128), (1, Hv, 128, 128)] if write_state else [(1, L, Hv, 128)]
    out_dtypes = [io_dtype, mx.float32] if write_state else [io_dtype]
    k_inputs = [q, k_in, v_in, g_in, b_in, st_in] if has_state else [q, k_in, v_in, g_in, b_in]
    res = kern(
        inputs=k_inputs,
        template=[
            ("InT", io_dtype),
            ("HK", Hk),
            ("HV", Hv),
        ],
        grid=(8 * 128, Hv, 1),
        threadgroup=(128, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if write_state:
        return res[0], res[1]
    return res[0], None


@functools.lru_cache(maxsize=2)
def _get_gdn_commit_4row_kernel(has_state: bool = True):
    """256-TG (`8 x HV`) state-only 4-row interleaved GDN commit/rollback kernel (`B=1, 1 <= keep <= 16, D=128`).

    Ported from `oxil_q4_gdn_commit_state` (`qwen4_gdn.hpp`) with 8-token chunked staging
    (2,368 B TG SRAM for 16-bit `InT`, ZERO `q` loads, ZERO `q @ S`, ZERO `y` writes).
    Grid: `(8 * 128, HV, 1)`, Threadgroup: `(128, 1, 1)`.
    """
    if has_state:
        state_load = """
        const device float4* st_in4 = reinterpret_cast<const device float4*>(state_in) + s_head;
        float4 s0 = st_in4[r0];
        float4 s1 = st_in4[r1];
        float4 s2 = st_in4[r2];
        float4 s3 = st_in4[r3];
        """
        input_names = ["k", "v", "g", "beta", "state_in"]
        kname = "coastline_gdn_commit_4row_s1"
    else:
        state_load = """
        float4 s0 = float4(0.0f);
        float4 s1 = float4(0.0f);
        float4 s2 = float4(0.0f);
        float4 s3 = float4(0.0f);
        """
        input_names = ["k", "v", "g", "beta"]
        kname = "coastline_gdn_commit_4row_s0"

    source = f"""
        constexpr uint D = 128u;
        constexpr uint DK4 = 32u;
        using V = metal::vec<InT, 4>;

        const uint tile = threadgroup_position_in_grid.x;   // 0..7
        const uint hv = threadgroup_position_in_grid.y;     // 0..HV-1
        const uint tid = thread_position_in_threadgroup.x;  // 0..127
        const uint sg = tid >> 5;                           // 0..3
        const uint lane = tid & 31u;                        // 0..31
        const uint steps = uint(k_shape[1]);
        const uint dv_base = tile * 16u + sg * 4u;
        const uint dv_loc0 = sg * 4u;
        const uint hk = hv / uint(HV / HK);

        // Native 16-bit K/V staging in 8-token chunks: exact 2,368 B for BF16/FP16.
        alignas(16) threadgroup V tg_k[8 * 32];
        threadgroup InT tg_v[8 * 16];
        threadgroup float tg_g[8];
        threadgroup float tg_b[8];

        const ulong s_head = ulong(hv) * ulong(D) * ulong(DK4);
        const ulong r0 = ulong(dv_base + 0u) * ulong(DK4) + ulong(lane);
        const ulong r1 = ulong(dv_base + 1u) * ulong(DK4) + ulong(lane);
        const ulong r2 = ulong(dv_base + 2u) * ulong(DK4) + ulong(lane);
        const ulong r3 = ulong(dv_base + 3u) * ulong(DK4) + ulong(lane);
        {state_load}

        for (uint t_base = 0u; t_base < steps; t_base += 8u) {{
            if (t_base > 0u) {{
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            const uint chunk = (t_base + 8u <= steps) ? 8u : (steps - t_base);

            if (sg == 0u) {{
                for (uint t = 0u; t < chunk; ++t) {{
                    const ulong qk = (ulong(t_base + t) * ulong(HK) + ulong(hk)) * ulong(D) + ulong(lane) * 4ul;
                    tg_k[t * 32u + lane] = gdn_load4_vec<InT>(k + qk);
                }}
            }} else if (sg == 1u && lane < chunk) {{
                const ulong gb = ulong(t_base + lane) * ulong(HV) + ulong(hv);
                tg_g[lane] = g[gb];
                tg_b[lane] = beta[gb];
            }}
            for (uint idx = tid; idx < chunk * 16u; idx += 128u) {{
                const uint vt_idx = idx >> 4u;
                const uint dv_loc = idx & 15u;
                tg_v[idx] = v[(ulong(t_base + vt_idx) * ulong(HV) + ulong(hv)) * ulong(D) + ulong(tile * 16u + dv_loc)];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint t = 0u; t < chunk; ++t) {{
                const V kv_raw = tg_k[t * 32u + lane];
                const float4 kt = float4(float(kv_raw[0]), float(kv_raw[1]), float(kv_raw[2]), float(kv_raw[3]));
                const float gt = tg_g[t];
                const float bt = tg_b[t];

                s0 *= gt; s1 *= gt; s2 *= gt; s3 *= gt;
                const float kv0 = metal::simd_sum(metal::dot(s0, kt));
                const float kv1 = metal::simd_sum(metal::dot(s1, kt));
                const float kv2 = metal::simd_sum(metal::dot(s2, kt));
                const float kv3 = metal::simd_sum(metal::dot(s3, kt));

                s0 = metal::fma(kt, float4((float(tg_v[t * 16u + dv_loc0 + 0u]) - kv0) * bt), s0);
                s1 = metal::fma(kt, float4((float(tg_v[t * 16u + dv_loc0 + 1u]) - kv1) * bt), s1);
                s2 = metal::fma(kt, float4((float(tg_v[t * 16u + dv_loc0 + 2u]) - kv2) * bt), s2);
                s3 = metal::fma(kt, float4((float(tg_v[t * 16u + dv_loc0 + 3u]) - kv3) * bt), s3);
            }}
        }}

        device float4* st_out4 = reinterpret_cast<device float4*>(state_out) + s_head;
        st_out4[r0] = s0;
        st_out4[r1] = s1;
        st_out4[r2] = s2;
        st_out4[r3] = s3;
    """
    return mx.fast.metal_kernel(
        name=kname,
        input_names=input_names,
        output_names=["state_out"],
        source=source,
        header=_GDN_VEC_IO_HEADER,
        ensure_row_contiguous=True,
    )


def fused_gdn_commit_4row(
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state_in: Optional[mx.array] = None,
    *,
    keep: Optional[int] = None,
) -> mx.array:
    """256-TG (`8 x HV`) state-only 4-row interleaved GDN commit/rollback kernel (`B=1, 1 <= keep <= 16`).

    Pairs with `fused_gdn_verify_4row(..., write_state=False)`: commits the accepted `keep`
    prefix steps into `state_in` with zero `q` reads and zero `y` writes.

    Args:
        k: `[1, T, HK, 128]` (`bf16`/`f16`/`f32`).
        v: `[1, T, HV, 128]` (`bf16`/`f16`/`f32`).
        g: `[1, T, HV]` scalar decay gate.
        beta: `[1, T, HV]` update rate.
        state_in: `[1, HV, 128, 128]` FP32 recurrent state (zeros if `None`).
        keep: Optional prefix length to commit (`0 <= keep <= T`; defaults to `T`).

    Returns:
        `state_out`: `[1, HV, 128, 128]` FP32 recurrent state.
    """
    if k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D k and v, got shapes {k.shape} and {v.shape}")
    B, T, Hk, Dk = (int(x) for x in k.shape)
    if B != 1:
        raise ValueError(f"fused_gdn_commit_4row requires B=1, got B={B}")
    Bv, Tv, Hv, Dv = (int(x) for x in v.shape)
    if Bv != B or Tv != T:
        raise ValueError(f"v leading dims {(Bv, Tv)} do not match k {(B, T)}")
    if Dk != 128 or Dv != 128:
        raise ValueError(f"fused_gdn_commit_4row requires Dk=Dv=128, got ({Dk}, {Dv})")
    if Hv % Hk != 0:
        raise ValueError(f"Hv ({Hv}) must be divisible by Hk ({Hk})")
    if g.shape != (B, T, Hv) or beta.shape != (B, T, Hv):
        raise ValueError(
            f"Expected g, beta shapes ({B}, {T}, {Hv}), got {g.shape} and {beta.shape}"
        )

    eff_keep = T if keep is None else int(keep)
    if eff_keep < 0 or eff_keep > T:
        raise ValueError(f"Expected 0 <= keep <= {T}, got keep={eff_keep}")

    has_state = state_in is not None
    if has_state:
        assert state_in is not None
        if state_in.shape != (B, Hv, 128, 128):
            raise ValueError(
                f"Expected state_in shape ({B}, {Hv}, 128, 128), got {state_in.shape}"
            )
        st_in = _ensure_fp32(state_in)
    else:
        st_in = _get_dummy_zero_f32_1()

    if eff_keep == 0:
        return st_in if has_state else mx.zeros((B, Hv, 128, 128), dtype=mx.float32)

    if eff_keep < T:
        k = k[:, :eff_keep]
        v = v[:, :eff_keep]
        g = g[:, :eff_keep]
        beta = beta[:, :eff_keep]

    io_dtype = k.dtype
    v_in = v if v.dtype == io_dtype else v.astype(io_dtype)
    g_in = _ensure_fp32(g)
    b_in = _ensure_fp32(beta)

    if not _is_metal_gpu():
        st_ref = st_in if has_state else mx.zeros((B, Hv, 128, 128), dtype=mx.float32)
        return _reference_replay_fold_ops(k, v_in, g_in, b_in, st_ref)

    kern = _get_gdn_commit_4row_kernel(has_state=has_state)
    k_inputs = [k, v_in, g_in, b_in, st_in] if has_state else [k, v_in, g_in, b_in]
    return kern(
        inputs=k_inputs,
        template=[
            ("InT", io_dtype),
            ("HK", Hk),
            ("HV", Hv),
        ],
        grid=(8 * 128, Hv, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, Hv, 128, 128)],
        output_dtypes=[mx.float32],
    )[0]


def _normalize_i32_1d(
    vals: Union[mx.array, Sequence[int]],
    expected_len: int,
    name: str,
) -> mx.array:
    """Normalize a 1D `[L]` (or `[1, L]`) int32 array or Python sequence to contiguous `mx.int32`."""
    if isinstance(vals, mx.array):
        arr = vals[0] if (vals.ndim == 2 and int(vals.shape[0]) == 1) else vals
        if arr.ndim != 1 or int(arr.shape[0]) != expected_len:
            raise ValueError(f"Expected {name} shape ({expected_len},), got {vals.shape}")
        return mx.contiguous(arr if arr.dtype == mx.int32 else arr.astype(mx.int32))
    seq = [int(x) for x in vals]
    if len(seq) != expected_len:
        raise ValueError(f"Expected {name} length {expected_len}, got {len(seq)}")
    return mx.array(seq, dtype=mx.int32)


# ==============================================================================
# 8. Wave 5 (P2.2): G13-Safe Metal 3 Tree GDN Prework & Fork-Slot Verify Kernels
# ==============================================================================


@functools.lru_cache(maxsize=4)
def _get_gdn_prefill_prework_slide4_tree_kernel(fp32_silu: bool = True):
    """Zero-SRAM 1-launch sliding-4-row tree GDN prework (`D=128, K=4`) + FP32 `g`/`beta`.

    Walks `parents[t]` up to 3 hops (`p1, p2, p3`) whenever `u == 0` or `parents[t] != t - 1`,
    falling back seamlessly to `conv_state[:, 3 + p, :]` when ancestors cross before the root.
    Slides `(s0, s1, s2)` in registers on contiguous tree edges (`parents[t] == t - 1`).
    Grid: `(32, ceil(L / 4), B * (2 * HK + HV))`, Threadgroup: `(32, 1, 1)`, 0 B TG SRAM.
    """
    if fp32_silu:
        silu_stmt = "xv[i] = coastline_silu_f32(acc);"
    else:
        silu_stmt = (
            "const float conv_f = float(static_cast<InT>(acc));\n"
            "                xv[i] = float(static_cast<InT>(coastline_silu_f32(conv_f)));"
        )

    source = f"""
        constexpr uint D = 128u;
        constexpr uint NUM_HEADS = uint(2 * HK + HV);
        constexpr uint C = NUM_HEADS * D;
        constexpr float INV_SQRT_D = {_INV_SQRT_128:.9g}f;

        const uint lane = thread_index_in_simdgroup;
        const uint tile = threadgroup_position_in_grid.y;
        const uint z_idx = threadgroup_position_in_grid.z;
        const uint b_idx = z_idx / NUM_HEADS;
        const uint head = z_idx % NUM_HEADS;

        const uint L = uint(qkv_shape[1]);
        const uint t0 = tile * 4u;
        if (t0 >= L) {{
            return;
        }}
        const uint u_cnt = (t0 + 4u <= L) ? 4u : (L - t0);

        const uint c0 = head * D + lane * 4u;
        const ulong qkv_b_off = ulong(b_idx) * ulong(L) * ulong(C);
        const ulong cs_b_off = ulong(b_idx) * 3ul * ulong(C);

        float4 taps[4];
        MLX_MTL_PRAGMA_UNROLL
        for (uint i = 0u; i < 4u; ++i) {{
            taps[i] = gdn_load4_f32<WT>(conv_w + ulong(c0 + i) * 4ul);
        }}

        using V = metal::vec<InT, 4>;
        V s0, s1, s2;
        const bool is_v = (head >= uint(2 * HK));
        const bool is_q = (head < uint(HK));

        for (uint u = 0u; u < u_cnt; ++u) {{
            const uint t = t0 + u;
            const int p1 = int(parents[t]);
            if (u == 0u || p1 != int(t) - 1) {{
                const int p2 = (p1 >= 0) ? int(parents[p1]) : -1;
                const int p3 = (p2 >= 0) ? int(parents[p2]) : -1;
                const device InT* src2 = (p1 >= 0)
                    ? (qkv + qkv_b_off + ulong(p1) * ulong(C) + ulong(c0))
                    : (conv_state + cs_b_off + 2ul * ulong(C) + ulong(c0));
                const device InT* src1 = (p2 >= 0)
                    ? (qkv + qkv_b_off + ulong(p2) * ulong(C) + ulong(c0))
                    : (conv_state + cs_b_off + ulong(p1 >= 0 ? 2u : 1u) * ulong(C) + ulong(c0));
                const device InT* src0 = (p3 >= 0)
                    ? (qkv + qkv_b_off + ulong(p3) * ulong(C) + ulong(c0))
                    : (conv_state + cs_b_off + ulong(p2 >= 0 ? 2u : (p1 >= 0 ? 1u : 0u)) * ulong(C) + ulong(c0));
                s0 = gdn_load4_vec<InT>(src0);
                s1 = gdn_load4_vec<InT>(src1);
                s2 = gdn_load4_vec<InT>(src2);
            }}
            const V x3 = gdn_load4_vec<InT>(qkv + qkv_b_off + ulong(t) * ulong(C) + ulong(c0));

            float4 xv;
            MLX_MTL_PRAGMA_UNROLL
            for (uint i = 0u; i < 4u; ++i) {{
                float acc = float(s0[i]) * taps[i].x;
                acc = metal::fma(float(s1[i]), taps[i].y, acc);
                acc = metal::fma(float(s2[i]), taps[i].z, acc);
                acc = metal::fma(float(x3[i]), taps[i].w, acc);
                {silu_stmt}
            }}
            s0 = s1;
            s1 = s2;
            s2 = x3;

            const ulong bt = ulong(b_idx) * ulong(L) + ulong(t);
            if (is_v) {{
                const uint hv = head - uint(2 * HK);
                const V out_v = V(
                    static_cast<InT>(xv.x),
                    static_cast<InT>(xv.y),
                    static_cast<InT>(xv.z),
                    static_cast<InT>(xv.w)
                );
                gdn_store4_vec<InT>(
                    v_out + (bt * ulong(HV) + ulong(hv)) * ulong(D) + ulong(lane) * 4ul,
                    out_v
                );
            }} else {{
                float sq = metal::fma(
                    xv.x, xv.x,
                    metal::fma(xv.y, xv.y, metal::fma(xv.z, xv.z, xv.w * xv.w))
                );
                float inv = metal::rsqrt(metal::simd_sum(sq) + 1e-6f);
                if (is_q) {{
                    inv *= INV_SQRT_D;
                }}
                xv *= inv;
                const V out_v = V(
                    static_cast<InT>(xv.x),
                    static_cast<InT>(xv.y),
                    static_cast<InT>(xv.z),
                    static_cast<InT>(xv.w)
                );
                device InT* dst_base = is_q ? q_out : k_out;
                const uint hk = is_q ? head : (head - uint(HK));
                gdn_store4_vec<InT>(
                    dst_base + (bt * ulong(HK) + ulong(hk)) * ulong(D) + ulong(lane) * 4ul,
                    out_v
                );
            }}
        }}

        if (is_v && lane < u_cnt) {{
            const uint hv = head - uint(2 * HK);
            const ulong ab_off = (ulong(b_idx) * ulong(L) + ulong(t0 + lane)) * ulong(HV) + ulong(hv);
            const float x_sp = float(a_in[ab_off]) + dt_bias[hv];
            const float sp = coastline_softplus_f32(x_sp);
            const float neg_a_sp = -metal::exp(A_log[hv]) * sp;
            g_out[ab_off] = (neg_a_sp < -104.0f) ? 0.0f : metal::exp(neg_a_sp);
            beta_out[ab_off] = coastline_sigmoid_f32(float(b_in[ab_off]));
        }}
    """
    kname = "coastline_gdn_prefill_prework_slide4_tree" + ("_fp32silu" if fp32_silu else "")
    return mx.fast.metal_kernel(
        name=kname,
        input_names=["qkv", "conv_state", "conv_w", "a_in", "b_in", "A_log", "dt_bias", "parents"],
        output_names=["q_out", "k_out", "v_out", "g_out", "beta_out"],
        source=source,
        header=_GDN_OPT_HEADER,
        ensure_row_contiguous=True,
    )


def _reference_gdn_prefill_prework_tree(
    mixed_qkv: mx.array,
    conv_state: mx.array,
    conv_w_2d: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    parents_i32: mx.array,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    fp32_silu: bool = True,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Exact pure-MLX tree conv1d + SiLU + Q/K L2-norm + FP32 gates fallback."""
    B, L, _ = (int(x) for x in mixed_qkv.shape)
    io_dtype = mixed_qkv.dtype
    cs_in = conv_state if conv_state.dtype == io_dtype else conv_state.astype(io_dtype)
    p_list = [int(x) for x in parents_i32.tolist()]
    w_f = conv_w_2d.astype(mx.float32)  # [C, 4]
    w0, w1, w2, w3 = w_f[:, 0], w_f[:, 1], w_f[:, 2], w_f[:, 3]

    rows = []
    for t in range(L):
        p1 = p_list[t]
        p2 = p_list[p1] if p1 >= 0 else -1
        p3 = p_list[p2] if p2 >= 0 else -1
        x3 = mixed_qkv[:, t, :].astype(mx.float32)
        x2 = mixed_qkv[:, p1, :].astype(mx.float32) if p1 >= 0 else cs_in[:, 2, :].astype(mx.float32)
        x1 = (
            mixed_qkv[:, p2, :].astype(mx.float32)
            if p2 >= 0
            else cs_in[:, 2 if p1 >= 0 else 1, :].astype(mx.float32)
        )
        x0 = (
            mixed_qkv[:, p3, :].astype(mx.float32)
            if p3 >= 0
            else cs_in[:, 2 if p2 >= 0 else (1 if p1 >= 0 else 0), :].astype(mx.float32)
        )
        acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
        if fp32_silu:
            y_t = nn.silu(acc)
        else:
            y_t = nn.silu(acc.astype(io_dtype).astype(mx.float32)).astype(io_dtype).astype(mx.float32)
        rows.append(y_t)

    conv_out = mx.stack(rows, axis=1)  # [B, L, C] float32
    key_dim = num_k_heads * head_k_dim
    q_flat, k_flat, v_flat = mx.split(conv_out, [key_dim, 2 * key_dim], axis=-1)
    q_f = q_flat.reshape(B, L, num_k_heads, head_k_dim)
    k_f = k_flat.reshape(B, L, num_k_heads, head_k_dim)
    q = ((q_f * mx.rsqrt(mx.sum(q_f * q_f, axis=-1, keepdims=True) + 1e-6)) * (head_k_dim ** -0.5)).astype(io_dtype)
    k = (k_f * mx.rsqrt(mx.sum(k_f * k_f, axis=-1, keepdims=True) + 1e-6)).astype(io_dtype)
    v = v_flat.reshape(B, L, num_v_heads, head_v_dim).astype(io_dtype)

    g = mx.exp(-mx.exp(_ensure_fp32(A_log)) * nn.softplus(a.astype(mx.float32) + _ensure_fp32(dt_bias)))
    beta = mx.sigmoid(b.astype(mx.float32))
    return q, k, v, g, beta


def fused_gdn_prefill_prework_slide4_tree(
    mixed_qkv: mx.array,
    conv_state: mx.array,
    conv_w: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    parents: Union[mx.array, Sequence[int]],
    *,
    num_k_heads: int = 16,
    num_v_heads: int = 32,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    fp32_silu: bool = True,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Zero-SRAM 1-launch tree GDN prework (`1 <= L <= 16`) walking `parents[t]` up to 3 hops.

    Fetches true ancestor pre-conv taps from `mixed_qkv` or `conv_state` (falling back
    seamlessly to `conv_state[:, 3 + p, :]` before root), runs causal 4-tap depthwise
    conv1d + SiLU + FP32 Q/K L2-norm (`q *= 1/sqrt(head_k_dim)`) + FP32 `g`/`beta`.

    Returns:
        `(q_in, k_in, v, g, beta)` (5-tuple; `conv_state` is NOT mutated during tree verify).
    """
    hk = int(num_k_heads)
    hv = int(num_v_heads)
    dk = int(head_k_dim)
    dv = int(head_v_dim)
    conv_dim = 2 * hk * dk + hv * dv

    if mixed_qkv.ndim != 3 or int(mixed_qkv.shape[2]) != conv_dim:
        raise ValueError(f"Expected mixed_qkv shape (B, L, {conv_dim}), got {mixed_qkv.shape}")
    B, L, _ = (int(x) for x in mixed_qkv.shape)
    if conv_state.shape != (B, 3, conv_dim):
        raise ValueError(f"Expected conv_state shape ({B}, 3, {conv_dim}), got {conv_state.shape}")
    if a.shape != (B, L, hv) or b.shape != (B, L, hv):
        raise ValueError(f"Expected a, b shapes ({B}, {L}, {hv}), got {a.shape} and {b.shape}")
    if A_log.shape != (hv,) or dt_bias.shape != (hv,):
        raise ValueError(f"Expected A_log, dt_bias shapes ({hv},), got {A_log.shape} and {dt_bias.shape}")
    conv_w_2d = _normalize_conv_w_2d(conv_w, conv_dim)
    parents_i32 = _normalize_i32_1d(parents, L, "parents")

    io_dtype = mixed_qkv.dtype
    if B == 0 or L == 0:
        return (
            mx.zeros((B, L, hk, dk), dtype=io_dtype),
            mx.zeros((B, L, hk, dk), dtype=io_dtype),
            mx.zeros((B, L, hv, dv), dtype=io_dtype),
            mx.zeros((B, L, hv), dtype=mx.float32),
            mx.zeros((B, L, hv), dtype=mx.float32),
        )

    if dk != 128 or dv != 128 or not _is_metal_gpu():
        return _reference_gdn_prefill_prework_tree(
            mixed_qkv,
            conv_state,
            conv_w_2d,
            a,
            b,
            A_log,
            dt_bias,
            parents_i32,
            hk,
            hv,
            dk,
            dv,
            fp32_silu=fp32_silu,
        )

    cs_in = conv_state if conv_state.dtype == io_dtype else conv_state.astype(io_dtype)
    b_in = b if b.dtype == a.dtype else b.astype(a.dtype)
    a_log_f = _ensure_fp32(A_log)
    dt_bias_f = _ensure_fp32(dt_bias)

    n_tiles = (L + 3) // 4
    num_heads = 2 * hk + hv
    kern = _get_gdn_prefill_prework_slide4_tree_kernel(fp32_silu=bool(fp32_silu))
    q_out, k_out, v_out, g_out, beta_out = kern(
        inputs=[mixed_qkv, cs_in, conv_w_2d, a, b_in, a_log_f, dt_bias_f, parents_i32],
        template=[
            ("InT", io_dtype),
            ("WT", conv_w_2d.dtype),
            ("HK", hk),
            ("HV", hv),
        ],
        grid=(32, n_tiles, B * num_heads),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (B, L, hk, 128),
            (B, L, hk, 128),
            (B, L, hv, 128),
            (B, L, hv),
            (B, L, hv),
        ],
        output_dtypes=[io_dtype, io_dtype, io_dtype, mx.float32, mx.float32],
    )
    return q_out, k_out, v_out, g_out, beta_out


def _reference_gdn_verify_tree(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state_in: Optional[mx.array],
    load_slots: Union[mx.array, Sequence[int]],
    save_slots: Union[mx.array, Sequence[int]],
    *,
    write_state: bool = False,
) -> Tuple[mx.array, Optional[mx.array]]:
    """Exact pure-MLX slot-based tree GDN verify fallback (arbitrary `B`, `D`, `max_fork_slots`)."""
    B, L, Hk, Dk = (int(x) for x in q.shape)
    Hv, Dv = int(v.shape[2]), int(v.shape[3])
    io_dtype = q.dtype
    init_st = (
        mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
        if state_in is None
        else _ensure_fp32(state_in)
    )
    if L == 0:
        return mx.zeros((B, 0, Hv, Dv), dtype=io_dtype), (init_st if write_state else None)

    ls_list = [int(x) for x in (load_slots.tolist() if isinstance(load_slots, mx.array) else load_slots)]
    ss_list = [int(x) for x in (save_slots.tolist() if isinstance(save_slots, mx.array) else save_slots)]
    rep = Hv // Hk
    q_exp = mx.repeat(q, rep, axis=-2) if rep > 1 else q
    k_exp = mx.repeat(k, rep, axis=-2) if rep > 1 else k

    st = init_st
    saved: Dict[int, mx.array] = {}
    ys = []
    for t in range(L):
        ls = ls_list[t]
        if ls >= 0 and ls != 254 and ls != 255:
            st = saved[ls]
        elif ls == -2 or ls == 254:
            st = init_st
        qt = q_exp[:, t].astype(mx.float32)
        kt = k_exp[:, t].astype(mx.float32)
        vt = v[:, t].astype(mx.float32)
        gt = g[:, t].astype(mx.float32)
        bt = beta[:, t].astype(mx.float32)

        st = st * gt[..., None, None]
        kv_mem = mx.sum(st * kt[..., None, :], axis=-1)
        delta = (vt - kv_mem) * bt[..., None]
        st = st + kt[..., None, :] * delta[..., None]
        yt = mx.sum(st * qt[..., None, :], axis=-1).astype(io_dtype)
        ys.append(yt)

        ss = ss_list[t]
        if ss >= 0 and ss != 255:
            saved[ss] = st

    y_out = mx.stack(ys, axis=1)
    return y_out, (st if write_state else None)


@functools.lru_cache(maxsize=4)
def _get_gdn_verify_tree_s1_kernel(write_state: bool = False, has_state: bool = True):
    """256-TG (`8 x HV`) 4-row 1-fork-slot register-resident GDN tree verify (`4,416 B` SRAM).

    Keeps the single fork slot in registers (`float4 sv0..sv3`, zero extra TG SRAM vs linear
    `fused_gdn_verify_4row`), staging `q/k/v/g/beta` in 8-token chunks so BOTH `L <= 8` and
    `9 <= L <= 16` fit strictly in 4,416 B TG SRAM.
    Grid: `(8 * 128, HV, 1)`, Threadgroup: `(128, 1, 1)`.
    """
    if has_state:
        state_ptr_decl = "const device float4* st_in4 = reinterpret_cast<const device float4*>(state_in) + s_head;"
        state_load = """
        float4 s0 = st_in4[r0];
        float4 s1 = st_in4[r1];
        float4 s2 = st_in4[r2];
        float4 s3 = st_in4[r3];
        """
        state_reload = "s0 = st_in4[r0]; s1 = st_in4[r1]; s2 = st_in4[r2]; s3 = st_in4[r3];"
        input_names = ["q", "k", "v", "g", "beta", "state_in", "load_slots", "save_slots"]
        st_tag = "s1"
    else:
        state_ptr_decl = ""
        state_load = """
        float4 s0 = float4(0.0f);
        float4 s1 = float4(0.0f);
        float4 s2 = float4(0.0f);
        float4 s3 = float4(0.0f);
        """
        state_reload = "s0 = float4(0.0f); s1 = float4(0.0f); s2 = float4(0.0f); s3 = float4(0.0f);"
        input_names = ["q", "k", "v", "g", "beta", "load_slots", "save_slots"]
        st_tag = "s0"

    if write_state:
        state_store = """
        device float4* st_out4 = reinterpret_cast<device float4*>(state_out) + s_head;
        st_out4[r0] = s0;
        st_out4[r1] = s1;
        st_out4[r2] = s2;
        st_out4[r3] = s3;
        """
        output_names = ["y", "state_out"]
        kname = f"coastline_gdn_verify_tree_s1_ws_{st_tag}"
    else:
        state_store = ""
        output_names = ["y"]
        kname = f"coastline_gdn_verify_tree_s1_nows_{st_tag}"

    source = f"""
        constexpr uint D = 128u;
        constexpr uint DK4 = 32u;
        using V = metal::vec<InT, 4>;

        const uint tile = threadgroup_position_in_grid.x;   // 0..7
        const uint hv = threadgroup_position_in_grid.y;     // 0..HV-1
        const uint tid = thread_position_in_threadgroup.x;  // 0..127
        const uint sg = tid >> 5;                           // 0..3
        const uint lane = tid & 31u;                        // 0..31
        const uint steps = uint(q_shape[1]);
        const uint dv_base = tile * 16u + sg * 4u;
        const uint dv_loc0 = sg * 4u;
        const uint hk = hv / uint(HV / HK);

        // Exact 4,416 B TG SRAM for 16-bit InT (8-token chunked staging, identical to linear verify_4row).
        alignas(16) threadgroup V tg_q[8 * 32];
        alignas(16) threadgroup V tg_k[8 * 32];
        threadgroup InT tg_v[8 * 16];
        threadgroup float tg_g[8];
        threadgroup float tg_b[8];

        const ulong s_head = ulong(hv) * ulong(D) * ulong(DK4);
        const ulong r0 = ulong(dv_base + 0u) * ulong(DK4) + ulong(lane);
        const ulong r1 = ulong(dv_base + 1u) * ulong(DK4) + ulong(lane);
        const ulong r2 = ulong(dv_base + 2u) * ulong(DK4) + ulong(lane);
        const ulong r3 = ulong(dv_base + 3u) * ulong(DK4) + ulong(lane);
        {state_ptr_decl}
        {state_load}
        float4 sv0 = float4(0.0f);
        float4 sv1 = float4(0.0f);
        float4 sv2 = float4(0.0f);
        float4 sv3 = float4(0.0f);

        for (uint t_base = 0u; t_base < steps; t_base += 8u) {{
            if (t_base > 0u) {{
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            const uint chunk = (t_base + 8u <= steps) ? 8u : (steps - t_base);

            if (sg == 0u) {{
                for (uint t = 0u; t < chunk; ++t) {{
                    const ulong qk = (ulong(t_base + t) * ulong(HK) + ulong(hk)) * ulong(D) + ulong(lane) * 4ul;
                    tg_q[t * 32u + lane] = gdn_load4_vec<InT>(q + qk);
                }}
            }} else if (sg == 1u) {{
                for (uint t = 0u; t < chunk; ++t) {{
                    const ulong qk = (ulong(t_base + t) * ulong(HK) + ulong(hk)) * ulong(D) + ulong(lane) * 4ul;
                    tg_k[t * 32u + lane] = gdn_load4_vec<InT>(k + qk);
                }}
            }} else if (sg == 2u && lane < chunk) {{
                const ulong gb = ulong(t_base + lane) * ulong(HV) + ulong(hv);
                tg_g[lane] = g[gb];
                tg_b[lane] = beta[gb];
            }}
            for (uint idx = tid; idx < chunk * 16u; idx += 128u) {{
                const uint vt_idx = idx >> 4u;
                const uint dv_loc = idx & 15u;
                tg_v[idx] = v[(ulong(t_base + vt_idx) * ulong(HV) + ulong(hv)) * ulong(D) + ulong(tile * 16u + dv_loc)];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint t = 0u; t < chunk; ++t) {{
                const uint gt_idx = t_base + t;
                const int ls = int(load_slots[gt_idx]);
                if (ls == 0) {{
                    s0 = sv0; s1 = sv1; s2 = sv2; s3 = sv3;
                }} else if (ls == -2 || ls == 254) {{
                    {state_reload}
                }}

                const V kv_raw = tg_k[t * 32u + lane];
                const V qv_raw = tg_q[t * 32u + lane];
                const float4 kt = float4(float(kv_raw[0]), float(kv_raw[1]), float(kv_raw[2]), float(kv_raw[3]));
                const float4 qt = float4(float(qv_raw[0]), float(qv_raw[1]), float(qv_raw[2]), float(qv_raw[3]));
                const float gt = tg_g[t];
                const float bt = tg_b[t];

                s0 *= gt; s1 *= gt; s2 *= gt; s3 *= gt;
                const float kv0 = metal::simd_sum(metal::dot(s0, kt));
                const float kv1 = metal::simd_sum(metal::dot(s1, kt));
                const float kv2 = metal::simd_sum(metal::dot(s2, kt));
                const float kv3 = metal::simd_sum(metal::dot(s3, kt));

                s0 = metal::fma(kt, float4((float(tg_v[t * 16u + dv_loc0 + 0u]) - kv0) * bt), s0);
                s1 = metal::fma(kt, float4((float(tg_v[t * 16u + dv_loc0 + 1u]) - kv1) * bt), s1);
                s2 = metal::fma(kt, float4((float(tg_v[t * 16u + dv_loc0 + 2u]) - kv2) * bt), s2);
                s3 = metal::fma(kt, float4((float(tg_v[t * 16u + dv_loc0 + 3u]) - kv3) * bt), s3);

                const float o0 = metal::simd_sum(metal::dot(s0, qt));
                const float o1 = metal::simd_sum(metal::dot(s1, qt));
                const float o2 = metal::simd_sum(metal::dot(s2, qt));
                const float o3 = metal::simd_sum(metal::dot(s3, qt));

                if (lane == 0u) {{
                    device InT* op = y + (ulong(gt_idx) * ulong(HV) + ulong(hv)) * ulong(D) + ulong(dv_base);
                    op[0] = static_cast<InT>(o0);
                    op[1] = static_cast<InT>(o1);
                    op[2] = static_cast<InT>(o2);
                    op[3] = static_cast<InT>(o3);
                }}

                const int ss = int(save_slots[gt_idx]);
                if (ss == 0) {{
                    sv0 = s0; sv1 = s1; sv2 = s2; sv3 = s3;
                }}
            }}
        }}
        {state_store}
    """
    return mx.fast.metal_kernel(
        name=kname,
        input_names=input_names,
        output_names=output_names,
        source=source,
        header=_GDN_VEC_IO_HEADER,
        ensure_row_contiguous=True,
    )


def fused_gdn_verify_tree_s1(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state_in: Optional[mx.array],
    load_slots: Union[mx.array, Sequence[int]],
    save_slots: Union[mx.array, Sequence[int]],
    *,
    write_state: bool = False,
) -> Tuple[mx.array, Optional[mx.array]]:
    """256-TG (`8 x HV`) 4-row 1-fork-slot register-resident GDN tree verify (`4,416 B` SRAM).

    Keeps the single saved fork state in registers (`float4 sv0..sv3`, zero extra TG SRAM vs
    linear `fused_gdn_verify_4row`). Supports `B=1, 1 <= L <= 16, D=128, max_fork_slots <= 1`.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D q, k, v tensors, got shapes {q.shape}, {k.shape}, {v.shape}"
        )
    B, L, Hk, Dk = (int(x) for x in q.shape)
    if B != 1:
        raise ValueError(f"fused_gdn_verify_tree_s1 requires B=1, got B={B}")
    if k.shape != (B, L, Hk, Dk):
        raise ValueError(f"k shape {k.shape} does not match q shape {q.shape}")
    Bv, Lv, Hv, Dv = (int(x) for x in v.shape)
    if Bv != B or Lv != L:
        raise ValueError(f"v leading dims {(Bv, Lv)} do not match q {(B, L)}")
    if Dk != 128 or Dv != 128:
        raise ValueError(f"fused_gdn_verify_tree_s1 requires Dk=Dv=128, got ({Dk}, {Dv})")
    if Hv % Hk != 0:
        raise ValueError(f"Hv ({Hv}) must be divisible by Hk ({Hk})")
    if g.shape != (B, L, Hv) or beta.shape != (B, L, Hv):
        raise ValueError(
            f"Expected g, beta shapes ({B}, {L}, {Hv}), got {g.shape} and {beta.shape}"
        )

    ls_i32 = _normalize_i32_1d(load_slots, L, "load_slots")
    ss_i32 = _normalize_i32_1d(save_slots, L, "save_slots")

    io_dtype = q.dtype
    has_state = state_in is not None
    if has_state:
        assert state_in is not None
        if state_in.shape != (B, Hv, 128, 128):
            raise ValueError(
                f"Expected state_in shape ({B}, {Hv}, 128, 128), got {state_in.shape}"
            )
        st_in = _ensure_fp32(state_in)
    else:
        st_in = None

    if L == 0:
        st_empty = (
            (st_in if st_in is not None else mx.zeros((B, Hv, 128, 128), dtype=mx.float32))
            if write_state
            else None
        )
        return mx.zeros((B, 0, Hv, 128), dtype=io_dtype), st_empty

    k_in = k if k.dtype == io_dtype else k.astype(io_dtype)
    v_in = v if v.dtype == io_dtype else v.astype(io_dtype)
    g_in = _ensure_fp32(g)
    b_in = _ensure_fp32(beta)

    if not _is_metal_gpu():
        return _reference_gdn_verify_tree(
            q, k_in, v_in, g_in, b_in, st_in, ls_i32, ss_i32, write_state=bool(write_state)
        )

    kern = _get_gdn_verify_tree_s1_kernel(write_state=bool(write_state), has_state=has_state)
    out_shapes = [(1, L, Hv, 128), (1, Hv, 128, 128)] if write_state else [(1, L, Hv, 128)]
    out_dtypes = [io_dtype, mx.float32] if write_state else [io_dtype]
    k_inputs = (
        [q, k_in, v_in, g_in, b_in, st_in, ls_i32, ss_i32]
        if has_state
        else [q, k_in, v_in, g_in, b_in, ls_i32, ss_i32]
    )
    res = kern(
        inputs=k_inputs,
        template=[
            ("InT", io_dtype),
            ("HK", Hk),
            ("HV", Hv),
        ],
        grid=(8 * 128, Hv, 1),
        threadgroup=(128, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if write_state:
        return res[0], res[1]
    return res[0], None


@functools.lru_cache(maxsize=16)
def _get_gdn_verify_tree_s3_kernel(
    write_state: bool = False,
    has_state: bool = True,
    max_l: int = 8,
    stage_kv: bool = True,
):
    """256-TG (`8 x HV`) 3-fork-slot GDN tree verify (`<= 16 KB` TG SRAM, exact `oxil_q4_gdn_verify_s3`).

    Processes 4 rows per SG in an OUTER `for (r = 0..3)` loop (1 active `float4 s` per SG at
    a time) so 3 fork slots fit in `threadgroup float4 tg_saved[3 * 4 * 32]` = `6,144 B` SRAM!
    Total TG SRAM:
      - `BF16/FP16, max_l=8,  stage_kv=True`:  `10,560 B` (`<= 16 KB`)
      - `BF16/FP16, max_l=16, stage_kv=True`:  `14,976 B` (`<= 16 KB`)
      - `FP32,      max_l=8,  stage_kv=True`:  `14,912 B` (`<= 16 KB`)
      - `FP32,      max_l=16, stage_kv=False`: ` 6,272 B` (`<= 16 KB`)
    Grid: `(8 * 128, HV, 1)`, Threadgroup: `(128, 1, 1)`.
    """
    if has_state:
        state_ptr_decl = "const device float4* st_in4 = reinterpret_cast<const device float4*>(state_in) + s_head;"
        state_init_expr = "st_in4[row_off]"
        input_names = ["q", "k", "v", "g", "beta", "state_in", "load_slots", "save_slots"]
        st_tag = "s1"
    else:
        state_ptr_decl = ""
        state_init_expr = "float4(0.0f)"
        input_names = ["q", "k", "v", "g", "beta", "load_slots", "save_slots"]
        st_tag = "s0"

    if write_state:
        state_out_decl = "device float4* st_out4 = reinterpret_cast<device float4*>(state_out) + s_head;"
        state_store = "st_out4[row_off] = s;"
        output_names = ["y", "state_out"]
        ws_tag = "ws"
    else:
        state_out_decl = ""
        state_store = ""
        output_names = ["y"]
        ws_tag = "nows"

    if stage_kv:
        dv_loc_decl = "const uint dv_loc = sg * ROWS_SG + r;"
        kv_tg_decl = f"""
        alignas(16) threadgroup V tg_q[{max_l} * 32];
        alignas(16) threadgroup V tg_k[{max_l} * 32];
        threadgroup InT tg_v[{max_l} * 16];
        """
        kv_stage_body = """
        if (sg == 0u) {
            for (uint t = 0u; t < steps; ++t) {
                const ulong qk = (ulong(t) * ulong(HK) + ulong(hk)) * ulong(D) + ulong(lane) * 4ul;
                tg_q[t * 32u + lane] = gdn_load4_vec<InT>(q + qk);
            }
        } else if (sg == 1u) {
            for (uint t = 0u; t < steps; ++t) {
                const ulong qk = (ulong(t) * ulong(HK) + ulong(hk)) * ulong(D) + ulong(lane) * 4ul;
                tg_k[t * 32u + lane] = gdn_load4_vec<InT>(k + qk);
            }
        } else if (sg == 2u && lane < steps) {
            const ulong gb = ulong(lane) * ulong(HV) + ulong(hv);
            tg_g[lane] = g[gb];
            tg_b[lane] = beta[gb];
        }
        for (uint idx = tid; idx < steps * 16u; idx += 128u) {
            const uint vt_idx = idx >> 4u;
            const uint dv_loc_s = idx & 15u;
            tg_v[idx] = v[(ulong(vt_idx) * ulong(HV) + ulong(hv)) * ulong(D) + ulong(tile * 16u + dv_loc_s)];
        }
        """
        load_kt_qt_vt = """
                const V kv_raw = tg_k[t * 32u + lane];
                const V qv_raw = tg_q[t * 32u + lane];
                const float4 kt = float4(float(kv_raw[0]), float(kv_raw[1]), float(kv_raw[2]), float(kv_raw[3]));
                const float4 qt = float4(float(qv_raw[0]), float(qv_raw[1]), float(qv_raw[2]), float(qv_raw[3]));
                const float vt = float(tg_v[t * 16u + dv_loc]);
        """
        stage_tag = f"st{max_l}"
    else:
        dv_loc_decl = ""
        kv_tg_decl = ""
        kv_stage_body = """
        if (sg == 0u && lane < steps) {
            const ulong gb = ulong(lane) * ulong(HV) + ulong(hv);
            tg_g[lane] = g[gb];
            tg_b[lane] = beta[gb];
        }
        """
        load_kt_qt_vt = """
                const ulong qk = (ulong(t) * ulong(HK) + ulong(hk)) * ulong(D) + ulong(lane) * 4ul;
                const float4 kt = gdn_load4_f32<InT>(k + qk);
                const float4 qt = gdn_load4_f32<InT>(q + qk);
                const float vt = float(v[(ulong(t) * ulong(HV) + ulong(hv)) * ulong(D) + ulong(dv)]);
        """
        stage_tag = f"dir{max_l}"

    kname = f"coastline_gdn_verify_tree_s3_{ws_tag}_{st_tag}_{stage_tag}"

    source = f"""
        constexpr uint D = 128u;
        constexpr uint DK4 = 32u;
        constexpr uint ROWS_SG = 4u;
        using V = metal::vec<InT, 4>;

        const uint tile = threadgroup_position_in_grid.x;   // 0..7
        const uint hv = threadgroup_position_in_grid.y;     // 0..HV-1
        const uint tid = thread_position_in_threadgroup.x;  // 0..127
        const uint sg = tid >> 5;                           // 0..3
        const uint lane = tid & 31u;                        // 0..31
        const uint steps = uint(q_shape[1]);
        const uint dv_base = tile * 16u + sg * ROWS_SG;
        const uint hk = hv / uint(HV / HK);

        {kv_tg_decl}
        threadgroup float tg_g[{max_l}];
        threadgroup float tg_b[{max_l}];
        alignas(16) threadgroup float4 tg_saved[3 * 4 * 32]; // Exact 6,144 B (3 slots x 4 SGs x 32 lanes)

        {kv_stage_body}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong s_head = ulong(hv) * ulong(D) * ulong(DK4);
        {state_ptr_decl}
        {state_out_decl}

        for (uint r = 0u; r < ROWS_SG; ++r) {{
            const uint dv = dv_base + r;
            {dv_loc_decl}
            const ulong row_off = ulong(dv) * ulong(DK4) + ulong(lane);
            float4 s = {state_init_expr};

            for (uint t = 0u; t < steps; ++t) {{
                const int ls = int(load_slots[t]);
                if (ls >= 0 && ls < 3) {{
                    s = tg_saved[(uint(ls) * 4u + sg) * 32u + lane];
                }} else if (ls == -2 || ls == 254) {{
                    s = {state_init_expr};
                }}
                {load_kt_qt_vt}
                const float gt = tg_g[t];
                const float bt = tg_b[t];

                s *= gt;
                const float kv = metal::simd_sum(metal::dot(s, kt));
                s = metal::fma(kt, float4((vt - kv) * bt), s);
                const float o = metal::simd_sum(metal::dot(s, qt));
                if (lane == 0u) {{
                    y[(ulong(t) * ulong(HV) + ulong(hv)) * ulong(D) + ulong(dv)] = static_cast<InT>(o);
                }}

                const int ss = int(save_slots[t]);
                if (ss >= 0 && ss < 3) {{
                    tg_saved[(uint(ss) * 4u + sg) * 32u + lane] = s;
                }}
            }}
            {state_store}
        }}
    """
    return mx.fast.metal_kernel(
        name=kname,
        input_names=input_names,
        output_names=output_names,
        source=source,
        header=_GDN_VEC_IO_HEADER,
        ensure_row_contiguous=True,
    )


def fused_gdn_verify_tree_s3(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state_in: Optional[mx.array],
    load_slots: Union[mx.array, Sequence[int]],
    save_slots: Union[mx.array, Sequence[int]],
    *,
    write_state: bool = False,
) -> Tuple[mx.array, Optional[mx.array]]:
    """256-TG (`8 x HV`) 3-fork-slot GDN tree verify (`<= 16 KB` SRAM) for arbitrary light-first DFS trees.

    Stores up to 3 saved fork states in `threadgroup float4 tg_saved[3 * 4 * 32]` (`6,144 B` SRAM;
    `10,560 B` total for `L <= 8` BF16/FP16, `14,976 B` total for `9 <= L <= 16` BF16/FP16 — strictly
    `<= 16 KB` on Apple M1 Pro G13). Supports `B=1, 1 <= L <= 16, D=128, max_fork_slots <= 3`.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D q, k, v tensors, got shapes {q.shape}, {k.shape}, {v.shape}"
        )
    B, L, Hk, Dk = (int(x) for x in q.shape)
    if B != 1:
        raise ValueError(f"fused_gdn_verify_tree_s3 requires B=1, got B={B}")
    if L > 16:
        raise ValueError(f"fused_gdn_verify_tree_s3 requires L <= 16, got L={L}")
    if k.shape != (B, L, Hk, Dk):
        raise ValueError(f"k shape {k.shape} does not match q shape {q.shape}")
    Bv, Lv, Hv, Dv = (int(x) for x in v.shape)
    if Bv != B or Lv != L:
        raise ValueError(f"v leading dims {(Bv, Lv)} do not match q {(B, L)}")
    if Dk != 128 or Dv != 128:
        raise ValueError(f"fused_gdn_verify_tree_s3 requires Dk=Dv=128, got ({Dk}, {Dv})")
    if Hv % Hk != 0:
        raise ValueError(f"Hv ({Hv}) must be divisible by Hk ({Hk})")
    if g.shape != (B, L, Hv) or beta.shape != (B, L, Hv):
        raise ValueError(
            f"Expected g, beta shapes ({B}, {L}, {Hv}), got {g.shape} and {beta.shape}"
        )

    ls_i32 = _normalize_i32_1d(load_slots, L, "load_slots")
    ss_i32 = _normalize_i32_1d(save_slots, L, "save_slots")

    io_dtype = q.dtype
    has_state = state_in is not None
    if has_state:
        assert state_in is not None
        if state_in.shape != (B, Hv, 128, 128):
            raise ValueError(
                f"Expected state_in shape ({B}, {Hv}, 128, 128), got {state_in.shape}"
            )
        st_in = _ensure_fp32(state_in)
    else:
        st_in = None

    if L == 0:
        st_empty = (
            (st_in if st_in is not None else mx.zeros((B, Hv, 128, 128), dtype=mx.float32))
            if write_state
            else None
        )
        return mx.zeros((B, 0, Hv, 128), dtype=io_dtype), st_empty

    k_in = k if k.dtype == io_dtype else k.astype(io_dtype)
    v_in = v if v.dtype == io_dtype else v.astype(io_dtype)
    g_in = _ensure_fp32(g)
    b_in = _ensure_fp32(beta)

    if not _is_metal_gpu():
        return _reference_gdn_verify_tree(
            q, k_in, v_in, g_in, b_in, st_in, ls_i32, ss_i32, write_state=bool(write_state)
        )

    max_l = 8 if L <= 8 else 16
    stage_kv = (io_dtype != mx.float32) or (max_l <= 8)
    kern = _get_gdn_verify_tree_s3_kernel(
        write_state=bool(write_state),
        has_state=has_state,
        max_l=max_l,
        stage_kv=stage_kv,
    )
    out_shapes = [(1, L, Hv, 128), (1, Hv, 128, 128)] if write_state else [(1, L, Hv, 128)]
    out_dtypes = [io_dtype, mx.float32] if write_state else [io_dtype]
    k_inputs = (
        [q, k_in, v_in, g_in, b_in, st_in, ls_i32, ss_i32]
        if has_state
        else [q, k_in, v_in, g_in, b_in, ls_i32, ss_i32]
    )
    res = kern(
        inputs=k_inputs,
        template=[
            ("InT", io_dtype),
            ("HK", Hk),
            ("HV", Hv),
        ],
        grid=(8 * 128, Hv, 1),
        threadgroup=(128, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if write_state:
        return res[0], res[1]
    return res[0], None


__all__ = [
    "clear_shared_cold_zero_gdn_states_cache",
    "fused_gdn_commit_4row",
    "fused_gdn_norm_sigmoid_rht4096_multi",
    "fused_gdn_packed_window_verify",
    "fused_gdn_prefill_prework_slide4",
    "fused_gdn_prefill_prework_slide4_tree",
    "fused_gdn_prompt_delta_xor",
    "fused_gdn_replay_fold_packed",
    "fused_gdn_verify_4row",
    "fused_gdn_verify_tree_s1",
    "fused_gdn_verify_tree_s3",
    "gdn_norm_rht_multi_enabled",
    "gdn_packed_window_verify_enabled",
    "gdn_prefill_prework_enabled",
    "gdn_prompt_delta_xor_enabled",
    "gdn_shared_zero_states_enabled",
    "gdn_state_only_fold_enabled",
    "gdn_verify_4row_enabled",
    "gdn_verify_no_state_write_enabled",
    "get_shared_cold_zero_gdn_states",
]
