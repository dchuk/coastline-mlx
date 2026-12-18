"""Deferred In-Register Fused Gated DeltaNet (GDN) Rollback Metal Kernels.

Inspired by Phollama's `FC_gated_delta_net_rep`: on partial speculative acceptance
(`0 < keep < verify_len`), instead of eagerly launching a replay kernel and writing
a full FP32 recurrent state (144 MB across 48 layers on Loyal/Qwen3.8, 60 MB across
30 layers on Qwen4) to DRAM on rollback, the cache keeps `pre_ssm` untouched and
stashes only the tiny `(k_rep, v_rep, g_rep, beta_rep)` tensors (~10 KB/layer).

On the next decode or verify step, `fused_gated_delta_deferred_step` executes BOTH:
  1. Phase 1 (In-Register Replay, `t = 0 .. T_rep - 1`): loads `state_in` ONCE into
     registers and advances the Gated Delta Rule state without loading `q`, computing
     outputs, or touching DRAM.
  2. Phase 2 (Active Step, `t = 0 .. T_new - 1`): immediately continues in the EXACT
     same register state on `(q_new, k_new, v_new, g_new, beta_new)`, writing `y` and
     storing `state_out` to DRAM ONCE at the end.

Supports:
  - Loyal-6GB & Coastline-Qwen3.8-27B (`Hk=16, Hv=48, Dk=128, Dv=128`, scalar `g`)
  - Qwen4-35B-A3B (`Hk=16, Hv=32, Dk=128, Dv=128`, scalar `g`)
  - Generic shapes (`Dk >= 32, Dk % 32 == 0`, scalar or vector `g`, FP32/FP16/BF16 state)
  - Pure-MLX ops fallback for CPU or `Dk % 32 != 0` synthetic test shapes.
"""

from __future__ import annotations

import functools
import os
from typing import Optional, Tuple

import mlx.core as mx
from mlx_lm.models.gated_delta import (
    gated_delta_kernel as mlx_lm_gated_delta_kernel,
    gated_delta_ops as mlx_lm_gated_delta_ops,
)

from coastline_mlx.kernels.gdn_prefill_opt import (
    fused_gdn_replay_fold_packed,
    gdn_state_only_fold_enabled,
)

# Safety cap on chained consecutive partial-accept pending replay steps.
MAX_DEFERRED_REPLAY: int = 8


def deferred_gdn_enabled() -> bool:
    """Return True when deferred in-register GDN rollback is enabled.

    Controlled dynamically by `COASTLINE_DEFERRED_GDN` (default `"0"` after M1 Pro
    A/B benchmarks showed quadratic re-replay slows consecutive partial accepts vs
    eager `gated_delta_kernel`; set `"1"` to opt in).
    """
    raw = os.environ.get("COASTLINE_DEFERRED_GDN", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def can_use_deferred_gdn_kernel(head_k_dim: int) -> bool:
    """Return True when the Metal deferred GDN kernel is supported on the active device."""
    return (
        int(head_k_dim) >= 32
        and int(head_k_dim) % 32 == 0
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    )


def _ensure_fp32(x: mx.array) -> mx.array:
    return x if x.dtype == mx.float32 else x.astype(mx.float32)


def _choose_tg_y(dv: int) -> int:
    if dv % 8 == 0:
        return 8
    if dv % 4 == 0:
        return 4
    return 1


@functools.lru_cache(maxsize=1)
def _get_kernel_gdn_deferred_vec4():
    """128-bit `float4`-vectorized deferred replay + active GDN Metal kernel.

    Specialized for FP32 state, scalar gate `g [B, T, Hv]`, and `Dk == 128`
    (32 lanes x `float4` = 128 floats per row, 100% coalesced 512 B state loads/stores).
    Matches `mlx_lm.models.gated_delta.gated_delta_kernel` and Qwen4's
    `fused_gated_delta_t1_f4` head mapping (`hk_idx = hv_idx / (Hv / Hk)`).
    """
    source = r"""
        const uint n = thread_position_in_grid.z;
        const uint b_idx = n / uint(Hv);
        const uint hv_idx = n % uint(Hv);
        const uint hk_idx = hv_idx / uint(Hv / Hk);

        const uint dk_idx = thread_position_in_threadgroup.x; // 0..31 (4 floats/lane = 128)
        const uint dv_idx = thread_position_in_grid.y;        // 0..Dv-1
        if (dv_idx >= uint(Dv)) {
            return;
        }

        const int T_rep = k_rep_shape[1];
        const int T_new = q_new_shape[1];
        const ulong T_rep_ul = ulong(T_rep);
        const ulong T_new_ul = ulong(T_new);

        const ulong k_step = ulong(Hk) * 128ul;
        const ulong v_step = ulong(Hv) * ulong(Dv);
        const ulong g_step = ulong(Hv);

        // Load state_in[b, hv, dv, :] ONCE into a 128-bit float4 register
        const ulong state_off = (ulong(n) * ulong(Dv) + ulong(dv_idx)) * 128ul;
        float4 st = reinterpret_cast<const device float4*>(state_in + state_off)[dk_idx];

        // Phase 1: In-register replay (NO q load, NO output write, NO DRAM state write)
        auto k_r = k_rep + ulong(b_idx) * T_rep_ul * k_step + ulong(hk_idx) * 128ul + ulong(dk_idx) * 4ul;
        auto v_r = v_rep + ulong(b_idx) * T_rep_ul * v_step + ulong(hv_idx) * ulong(Dv);
        auto g_r = g_rep + ulong(b_idx) * T_rep_ul * g_step;
        auto b_r = beta_rep + ulong(b_idx) * T_rep_ul * g_step;

        for (int t = 0; t < T_rep; ++t) {
            float gv = g_r[hv_idx];
            float4 kv = float4(
                static_cast<float>(k_r[0]),
                static_cast<float>(k_r[1]),
                static_cast<float>(k_r[2]),
                static_cast<float>(k_r[3])
            );
            st = st * gv;
            float kv_local = 0.0f;
            kv_local = metal::fma(st.x, kv.x, kv_local);
            kv_local = metal::fma(st.y, kv.y, kv_local);
            kv_local = metal::fma(st.z, kv.z, kv_local);
            kv_local = metal::fma(st.w, kv.w, kv_local);
            float kv_mem = metal::simd_sum(kv_local);

            float delta = (static_cast<float>(v_r[dv_idx]) - kv_mem) * b_r[hv_idx];
            st = metal::fma(kv, float4(delta), st);

            k_r += k_step;
            v_r += v_step;
            g_r += g_step;
            b_r += g_step;
        }

        // Phase 2: Active step continuing in the exact same register state `st`
        auto q_n = q_new + ulong(b_idx) * T_new_ul * k_step + ulong(hk_idx) * 128ul + ulong(dk_idx) * 4ul;
        auto k_n = k_new + ulong(b_idx) * T_new_ul * k_step + ulong(hk_idx) * 128ul + ulong(dk_idx) * 4ul;
        auto v_n = v_new + ulong(b_idx) * T_new_ul * v_step + ulong(hv_idx) * ulong(Dv);
        auto y_n = y + ulong(b_idx) * T_new_ul * v_step + ulong(hv_idx) * ulong(Dv);
        auto g_n = g_new + ulong(b_idx) * T_new_ul * g_step;
        auto b_n = beta_new + ulong(b_idx) * T_new_ul * g_step;

        for (int t = 0; t < T_new; ++t) {
            float gv = g_n[hv_idx];
            float4 kv = float4(
                static_cast<float>(k_n[0]),
                static_cast<float>(k_n[1]),
                static_cast<float>(k_n[2]),
                static_cast<float>(k_n[3])
            );
            st = st * gv;
            float kv_local = 0.0f;
            kv_local = metal::fma(st.x, kv.x, kv_local);
            kv_local = metal::fma(st.y, kv.y, kv_local);
            kv_local = metal::fma(st.z, kv.z, kv_local);
            kv_local = metal::fma(st.w, kv.w, kv_local);
            float kv_mem = metal::simd_sum(kv_local);

            float delta = (static_cast<float>(v_n[dv_idx]) - kv_mem) * b_n[hv_idx];
            st = metal::fma(kv, float4(delta), st);

            float4 qv = float4(
                static_cast<float>(q_n[0]),
                static_cast<float>(q_n[1]),
                static_cast<float>(q_n[2]),
                static_cast<float>(q_n[3])
            );
            float out_local = 0.0f;
            out_local = metal::fma(st.x, qv.x, out_local);
            out_local = metal::fma(st.y, qv.y, out_local);
            out_local = metal::fma(st.z, qv.z, out_local);
            out_local = metal::fma(st.w, qv.w, out_local);
            float out_v = metal::simd_sum(out_local);
            if (thread_index_in_simdgroup == 0u) {
                y_n[dv_idx] = static_cast<InT>(out_v);
            }

            q_n += k_step;
            k_n += k_step;
            v_n += v_step;
            y_n += v_step;
            g_n += g_step;
            b_n += g_step;
        }

        // Write final recurrent state ONCE to DRAM
        reinterpret_cast<device float4*>(state_out + state_off)[dk_idx] = st;
    """
    return mx.fast.metal_kernel(
        name="coastline_gated_delta_deferred_vec4",
        input_names=[
            "q_new",
            "k_new",
            "v_new",
            "g_new",
            "beta_new",
            "state_in",
            "k_rep",
            "v_rep",
            "g_rep",
            "beta_rep",
        ],
        output_names=["y", "state_out"],
        source=source,
        ensure_row_contiguous=True,
    )


@functools.lru_cache(maxsize=2)
def _get_kernel_gdn_deferred_generic(vectorized_g: bool):
    """Generic deferred replay + active GDN Metal kernel for any `Dk % 32 == 0` & `StT`."""
    if vectorized_g:
        g_step_expr = "ulong(Hv) * ulong(Dk)"
        g_rep_setup = "auto g_r = g_rep + (ulong(b_idx) * T_rep_ul * ulong(Hv) + ulong(hv_idx)) * ulong(Dk);"
        g_new_setup = "auto g_n = g_new + (ulong(b_idx) * T_new_ul * ulong(Hv) + ulong(hv_idx)) * ulong(Dk);"
        g_rep_access = "g_r[s_idx]"
        g_new_access = "g_n[s_idx]"
        suffix = "_vec"
    else:
        g_step_expr = "ulong(Hv)"
        g_rep_setup = "auto g_r = g_rep + ulong(b_idx) * T_rep_ul * g_step;"
        g_new_setup = "auto g_n = g_new + ulong(b_idx) * T_new_ul * g_step;"
        g_rep_access = "g_r[hv_idx]"
        g_new_access = "g_n[hv_idx]"
        suffix = ""

    template_src = r"""
        const uint n = thread_position_in_grid.z;
        const uint b_idx = n / uint(Hv);
        const uint hv_idx = n % uint(Hv);
        const uint hk_idx = hv_idx / uint(Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        const uint dk_idx = thread_position_in_threadgroup.x;
        const uint dv_idx = thread_position_in_grid.y;
        if (dv_idx >= uint(Dv)) {
            return;
        }

        const int T_rep = k_rep_shape[1];
        const int T_new = q_new_shape[1];
        const ulong T_rep_ul = ulong(T_rep);
        const ulong T_new_ul = ulong(T_new);

        const ulong k_step = ulong(Hk) * ulong(Dk);
        const ulong v_step = ulong(Hv) * ulong(Dv);
        const ulong b_step = ulong(Hv);
        const ulong g_step = __G_STEP_EXPR__;

        const ulong state_off = (ulong(n) * ulong(Dv) + ulong(dv_idx)) * ulong(Dk);
        auto i_state = state_in + state_off;
        auto o_state = state_out + state_off;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
            int s_idx = n_per_t * int(dk_idx) + i;
            state[i] = static_cast<float>(i_state[s_idx]);
        }

        // Phase 1: In-register replay (NO q load, NO output write, NO DRAM state write)
        auto k_r = k_rep + ulong(b_idx) * T_rep_ul * k_step + ulong(hk_idx) * ulong(Dk);
        auto v_r = v_rep + ulong(b_idx) * T_rep_ul * v_step + ulong(hv_idx) * ulong(Dv);
        __G_REP_SETUP__
        auto b_r = beta_rep + ulong(b_idx) * T_rep_ul * b_step;

        for (int t = 0; t < T_rep; ++t) {
            float kv_mem = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
                int s_idx = n_per_t * int(dk_idx) + i;
                state[i] = state[i] * __G_REP_ACCESS__;
                kv_mem += state[i] * static_cast<float>(k_r[s_idx]);
            }
            kv_mem = metal::simd_sum(kv_mem);

            float delta = (static_cast<float>(v_r[dv_idx]) - kv_mem) * b_r[hv_idx];
            for (int i = 0; i < n_per_t; ++i) {
                int s_idx = n_per_t * int(dk_idx) + i;
                state[i] = metal::fma(static_cast<float>(k_r[s_idx]), delta, state[i]);
            }

            k_r += k_step;
            v_r += v_step;
            g_r += g_step;
            b_r += b_step;
        }

        // Phase 2: Active step continuing in the exact same register state
        auto q_n = q_new + ulong(b_idx) * T_new_ul * k_step + ulong(hk_idx) * ulong(Dk);
        auto k_n = k_new + ulong(b_idx) * T_new_ul * k_step + ulong(hk_idx) * ulong(Dk);
        auto v_n = v_new + ulong(b_idx) * T_new_ul * v_step + ulong(hv_idx) * ulong(Dv);
        auto y_n = y + ulong(b_idx) * T_new_ul * v_step + ulong(hv_idx) * ulong(Dv);
        __G_NEW_SETUP__
        auto b_n = beta_new + ulong(b_idx) * T_new_ul * b_step;

        for (int t = 0; t < T_new; ++t) {
            float kv_mem = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
                int s_idx = n_per_t * int(dk_idx) + i;
                state[i] = state[i] * __G_NEW_ACCESS__;
                kv_mem += state[i] * static_cast<float>(k_n[s_idx]);
            }
            kv_mem = metal::simd_sum(kv_mem);

            float delta = (static_cast<float>(v_n[dv_idx]) - kv_mem) * b_n[hv_idx];

            float out = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
                int s_idx = n_per_t * int(dk_idx) + i;
                state[i] = metal::fma(static_cast<float>(k_n[s_idx]), delta, state[i]);
                out += state[i] * static_cast<float>(q_n[s_idx]);
            }
            out = metal::simd_sum(out);
            if (thread_index_in_simdgroup == 0u) {
                y_n[dv_idx] = static_cast<InT>(out);
            }

            q_n += k_step;
            k_n += k_step;
            v_n += v_step;
            y_n += v_step;
            g_n += g_step;
            b_n += b_step;
        }

        for (int i = 0; i < n_per_t; ++i) {
            int s_idx = n_per_t * int(dk_idx) + i;
            o_state[s_idx] = static_cast<StT>(state[i]);
        }
    """
    source = (
        template_src.replace("__G_STEP_EXPR__", g_step_expr)
        .replace("__G_REP_SETUP__", g_rep_setup)
        .replace("__G_NEW_SETUP__", g_new_setup)
        .replace("__G_REP_ACCESS__", g_rep_access)
        .replace("__G_NEW_ACCESS__", g_new_access)
    )
    return mx.fast.metal_kernel(
        name=f"coastline_gated_delta_deferred_generic{suffix}",
        input_names=[
            "q_new",
            "k_new",
            "v_new",
            "g_new",
            "beta_new",
            "state_in",
            "k_rep",
            "v_rep",
            "g_rep",
            "beta_rep",
        ],
        output_names=["y", "state_out"],
        source=source,
        ensure_row_contiguous=True,
    )


def _gated_delta_replay_ops(
    k_rep: mx.array,
    v_rep: mx.array,
    g_rep: mx.array,
    beta_rep: mx.array,
    state_in: mx.array,
) -> mx.array:
    """Pure-MLX fallback advancing GDN state across replay steps without computing `q @ S`."""
    _, T_rep, Hk, _ = k_rep.shape
    Hv = v_rep.shape[-2]
    k_exp = mx.repeat(k_rep, Hv // Hk, axis=-2) if (Hv // Hk) > 1 else k_rep
    cur_state = state_in.astype(mx.float32)

    for t in range(T_rep):
        kt = k_exp[:, t].astype(mx.float32)
        vt = v_rep[:, t].astype(mx.float32)
        gt = g_rep[:, t].astype(mx.float32)
        bt = beta_rep[:, t].astype(mx.float32)
        decay = gt[..., None, None] if gt.ndim == 2 else gt[..., None, :]
        cur_state = cur_state * decay
        kv_mem = mx.sum(cur_state * kt[..., None, :], axis=-1)
        delta = (vt - kv_mem) * bt[..., None]
        cur_state = cur_state + kt[..., None, :] * delta[..., None]

    return cur_state.astype(state_in.dtype)


def replay_gated_delta_state(
    k_rep: mx.array,
    v_rep: mx.array,
    g_rep: mx.array,
    beta_rep: mx.array,
    state_in: Optional[mx.array] = None,
) -> mx.array:
    """Materialize the exact recurrent GDN state after replaying `(k_rep, v_rep, g_rep, beta_rep)`.

    Used only when flushing deferred replay (e.g. `flush_deferred()`, overflow past
    `MAX_DEFERRED_REPLAY`, long prefill, snapshot/serialization, or `COASTLINE_DEFERRED_GDN=0`).
    """
    B, T_rep, Hk, Dk = k_rep.shape
    Hv, Dv = v_rep.shape[2:]
    if state_in is None:
        state_in = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    if B == 0 or T_rep == 0:
        return state_in

    if can_use_deferred_gdn_kernel(Dk):
        if (
            gdn_state_only_fold_enabled()
            and Dk == 128
            and Dv == 128
            and g_rep.ndim == 3
            and state_in.dtype == mx.float32
            and Hv % Hk == 0
        ):
            return fused_gdn_replay_fold_packed(
                k_rep,
                v_rep,
                g_rep,
                beta_rep,
                state_in,
            )
        # Fallback when state-only fold is disabled or for non-128 dims / vector g / non-FP32 state.
        v_r = v_rep if v_rep.dtype == k_rep.dtype else v_rep.astype(k_rep.dtype)
        g_r = _ensure_fp32(g_rep)
        b_r = _ensure_fp32(beta_rep)
        _, state_out = mlx_lm_gated_delta_kernel(
            k_rep,
            k_rep,
            v_r,
            g_r,
            b_r,
            state_in,
            mask=None,
        )
        return state_out

    return _gated_delta_replay_ops(k_rep, v_rep, g_rep, beta_rep, state_in)


def fused_gated_delta_deferred_step(
    q_new: mx.array,
    k_new: mx.array,
    v_new: mx.array,
    g_new: mx.array,
    beta_new: mx.array,
    state_in: Optional[mx.array],
    k_rep: mx.array,
    v_rep: mx.array,
    g_rep: mx.array,
    beta_rep: mx.array,
) -> Tuple[mx.array, mx.array]:
    """Single-kernel in-register GDN replay (`T_rep`) fused with active step (`T_new`).

    Loads `state_in` ONCE into GPU registers, replays `(k_rep, v_rep, g_rep, beta_rep)`
    purely in registers (no `q` load, no output write, no intermediate DRAM state write),
    immediately continues on `(q_new, k_new, v_new, g_new, beta_new)`, and writes
    `state_out` ONCE at the end.

    Args:
        q_new: `[B, T_new, Hk, Dk]` (already L2-normalized with `Dk**-0.5` folded in).
        k_new: `[B, T_new, Hk, Dk]` (already L2-normalized).
        v_new: `[B, T_new, Hv, Dv]`.
        g_new: `[B, T_new, Hv]` (scalar) or `[B, T_new, Hv, Dk]` (vector) decay gate.
        beta_new: `[B, T_new, Hv]` update rate.
        state_in: `[B, Hv, Dv, Dk]` recurrent state (zeros FP32 if `None`).
        k_rep: `[B, T_rep, Hk, Dk]` pending replay keys.
        v_rep: `[B, T_rep, Hv, Dv]` pending replay values.
        g_rep: `[B, T_rep, Hv]` or `[B, T_rep, Hv, Dk]` pending replay decay gates.
        beta_rep: `[B, T_rep, Hv]` pending replay update rates.

    Returns:
        `(y, state_out)`:
          - `y`: `[B, T_new, Hv, Dv]` (`q_new.dtype`)
          - `state_out`: `[B, Hv, Dv, Dk]` (`state_in.dtype`)
    """
    if q_new.ndim != 4 or k_new.ndim != 4 or v_new.ndim != 4:
        raise ValueError(
            f"Expected 4D q_new, k_new, v_new tensors, got shapes "
            f"{q_new.shape}, {k_new.shape}, {v_new.shape}"
        )
    if k_rep.ndim != 4 or v_rep.ndim != 4:
        raise ValueError(
            f"Expected 4D k_rep, v_rep tensors, got shapes {k_rep.shape}, {v_rep.shape}"
        )

    B, T_new, Hk, Dk = q_new.shape
    if k_new.shape != (B, T_new, Hk, Dk):
        raise ValueError(f"k_new shape {k_new.shape} does not match q_new {q_new.shape}")
    Bv, Tv, Hv, Dv = v_new.shape
    if Bv != B or Tv != T_new:
        raise ValueError(f"v_new leading dims {(Bv, Tv)} do not match q_new {(B, T_new)}")
    if Hv % Hk != 0:
        raise ValueError(f"Hv ({Hv}) must be divisible by Hk ({Hk})")

    Br, T_rep, Hkr, Dkr = k_rep.shape
    if Br != B or Hkr != Hk or Dkr != Dk:
        raise ValueError(
            f"k_rep shape {k_rep.shape} incompatible with q_new {(B, T_new, Hk, Dk)}"
        )
    if v_rep.shape != (B, T_rep, Hv, Dv):
        raise ValueError(
            f"Expected v_rep shape ({B}, {T_rep}, {Hv}, {Dv}), got {v_rep.shape}"
        )

    if g_new.ndim == 3 and g_rep.ndim == 3:
        vectorized_g = False
        if g_new.shape != (B, T_new, Hv):
            raise ValueError(f"Expected g_new shape ({B}, {T_new}, {Hv}), got {g_new.shape}")
        if g_rep.shape != (B, T_rep, Hv):
            raise ValueError(f"Expected g_rep shape ({B}, {T_rep}, {Hv}), got {g_rep.shape}")
    elif g_new.ndim == 4 and g_rep.ndim == 4:
        vectorized_g = True
        if g_new.shape != (B, T_new, Hv, Dk):
            raise ValueError(
                f"Expected g_new shape ({B}, {T_new}, {Hv}, {Dk}), got {g_new.shape}"
            )
        if g_rep.shape != (B, T_rep, Hv, Dk):
            raise ValueError(
                f"Expected g_rep shape ({B}, {T_rep}, {Hv}, {Dk}), got {g_rep.shape}"
            )
    else:
        raise ValueError(
            f"g_new ({g_new.shape}) and g_rep ({g_rep.shape}) must both be 3D or both 4D"
        )

    if beta_new.shape != (B, T_new, Hv):
        raise ValueError(f"Expected beta_new shape ({B}, {T_new}, {Hv}), got {beta_new.shape}")
    if beta_rep.shape != (B, T_rep, Hv):
        raise ValueError(f"Expected beta_rep shape ({B}, {T_rep}, {Hv}), got {beta_rep.shape}")

    if state_in is None:
        state_in = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    elif state_in.shape != (B, Hv, Dv, Dk):
        raise ValueError(
            f"Expected state_in shape ({B}, {Hv}, {Dv}, {Dk}), got {state_in.shape}"
        )

    input_type = q_new.dtype
    state_type = state_in.dtype

    if B == 0:
        return mx.zeros((0, T_new, Hv, Dv), dtype=input_type), state_in
    if T_new == 0:
        if T_rep == 0:
            return mx.zeros((B, 0, Hv, Dv), dtype=input_type), state_in
        state_out = replay_gated_delta_state(k_rep, v_rep, g_rep, beta_rep, state_in=state_in)
        return mx.zeros((B, 0, Hv, Dv), dtype=input_type), state_out
    if T_rep == 0:
        k_n = k_new if k_new.dtype == input_type else k_new.astype(input_type)
        v_n = v_new if v_new.dtype == input_type else v_new.astype(input_type)
        g_n = _ensure_fp32(g_new)
        b_n = _ensure_fp32(beta_new)
        if can_use_deferred_gdn_kernel(Dk):
            return mlx_lm_gated_delta_kernel(q_new, k_n, v_n, g_n, b_n, state_in, mask=None)
        return mlx_lm_gated_delta_ops(q_new, k_n, v_n, g_n, b_n, state=state_in, mask=None)

    if not can_use_deferred_gdn_kernel(Dk):
        mid_state = _gated_delta_replay_ops(k_rep, v_rep, g_rep, beta_rep, state_in)
        return mlx_lm_gated_delta_ops(q_new, k_new, v_new, g_new, beta_new, state=mid_state, mask=None)

    k_n = k_new if k_new.dtype == input_type else k_new.astype(input_type)
    v_n = v_new if v_new.dtype == input_type else v_new.astype(input_type)
    k_r = k_rep if k_rep.dtype == input_type else k_rep.astype(input_type)
    v_r = v_rep if v_rep.dtype == input_type else v_rep.astype(input_type)
    g_n = _ensure_fp32(g_new)
    b_n = _ensure_fp32(beta_new)
    g_r = _ensure_fp32(g_rep)
    b_r = _ensure_fp32(beta_rep)

    tg_y = _choose_tg_y(Dv)
    grid = (32, Dv, B * Hv)
    threadgroup = (32, tg_y, 1)

    if (not vectorized_g) and state_type == mx.float32 and Dk == 128:
        kernel = _get_kernel_gdn_deferred_vec4()
        y, state_out = kernel(
            inputs=[q_new, k_n, v_n, g_n, b_n, state_in, k_r, v_r, g_r, b_r],
            template=[
                ("InT", input_type),
                ("Dv", Dv),
                ("Hk", Hk),
                ("Hv", Hv),
            ],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(B, T_new, Hv, Dv), (B, Hv, Dv, Dk)],
            output_dtypes=[input_type, state_type],
        )
        return y, state_out

    kernel = _get_kernel_gdn_deferred_generic(vectorized_g=vectorized_g)
    y, state_out = kernel(
        inputs=[q_new, k_n, v_n, g_n, b_n, state_in, k_r, v_r, g_r, b_r],
        template=[
            ("InT", input_type),
            ("StT", state_type),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
        ],
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(B, T_new, Hv, Dv), (B, Hv, Dv, Dk)],
        output_dtypes=[input_type, state_type],
    )
    return y, state_out


__all__ = [
    "MAX_DEFERRED_REPLAY",
    "can_use_deferred_gdn_kernel",
    "deferred_gdn_enabled",
    "fused_gated_delta_deferred_step",
    "replay_gated_delta_state",
]
