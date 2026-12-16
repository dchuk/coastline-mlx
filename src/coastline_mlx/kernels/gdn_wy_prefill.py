"""Chunkwise Parallel WY Gated DeltaNet (GDN) Prefill Metal Kernel (`C = 8`).

100% Apple Silicon M1 Pro (G13) native using hardware `simdgroup_float8x8` MMA
and 4-MMA Neumann repeated squaring (NO M5 NAX instructions required).

Algorithm (adapted from `mlxfast-qwen4` / MLX `gated_delta_fused_chunk`):
  - Processes `C = 8` tokens per chunk while keeping the recurrent state
    `S_tile[Dk / 8]` (`16` `simdgroup_float8x8` tiles for `Dk = 128`) resident
    in registers across the ENTIRE sequence `T` (single DRAM read/write of
    `state` per layer, turning `O(T)` vector-matrix steps into hardware 8x8 MMA!).
  - Uses diagonal-similarity decay cancellation:
      M = D * (I + P) * D^{-1},  P = tril_strict(diag(beta) * K @ K^T)
      M^{-1} = D * (I + P)^{-1} * D^{-1}
    Because `P` is strictly lower-triangular 8x8 (`P^8 == 0`), exact inverse is:
      Tinv = (I - P) * (I + P^2) * (I + P^4)   (4 hardware 8x8 MMAs!)
  - Handles arbitrary sequence lengths `T` (including non-multiple-of-8 tails)
    in a single kernel launch.
  - Supports both Loyal-6GB (`Hk=16, Hv=48, Dk=128, Dv=128`) and
    Qwen4-35B-A3B (`Hk=16, Hv=32, Dk=128, Dv=128`) grouped head mappings
    (`hk = hv // (Hv // Hk)`).

Controlled dynamically by `COASTLINE_GDN_WY_PREFILL` (default `"1"`).
"""

from __future__ import annotations

import functools
import os
from typing import Any, Optional, Tuple

import mlx.core as mx
from mlx_lm.models.gated_delta import (
    gated_delta_kernel as mlx_lm_gated_delta_kernel,
    gated_delta_ops as mlx_lm_gated_delta_ops,
)

_CHUNK_C: int = 8

_GDN_WY_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

#define GDN_AT(TILE, IDX) (TILE).thread_elements()[IDX]

#define GDN_SUB(T0, T1, T2)                        \
  {                                                \
    GDN_AT(T0, 0) = GDN_AT(T1, 0) - GDN_AT(T2, 0); \
    GDN_AT(T0, 1) = GDN_AT(T1, 1) - GDN_AT(T2, 1); \
  }

#define GDN_FMA(T0, S, T1, T2)                                       \
  {                                                                  \
    GDN_AT(T0, 0) = metal::fma((S), GDN_AT(T1, 0), GDN_AT(T2, 0));   \
    GDN_AT(T0, 1) = metal::fma((S), GDN_AT(T1, 1), GDN_AT(T2, 1));   \
  }

#define GDN_SCALE(T0, S) \
  {                      \
    GDN_AT(T0, 0) *= (S); \
    GDN_AT(T0, 1) *= (S); \
  }

#define GDN_SCALE2(T0, S0, S1) \
  {                            \
    GDN_AT(T0, 0) *= (S0);     \
    GDN_AT(T0, 1) *= (S1);     \
  }

#define GDN_SCALE_TRI(T0, S0, S1)                        \
  {                                                      \
    GDN_AT(T0, 0) *= (fn > fm ? 0.0f : (S0));            \
    GDN_AT(T0, 1) *= ((fn + 1) > fm ? 0.0f : (S1));      \
  }

#define GDN_SCALE_TRIEQ(T0, S0, S1)                      \
  {                                                      \
    GDN_AT(T0, 0) *= (fn >= fm ? 0.0f : (S0));           \
    GDN_AT(T0, 1) *= ((fn + 1) >= fm ? 0.0f : (S1));     \
  }

#define GDN_LOAD_M(M, SRC, LD, CHECK_BOUNDS)                                                       \
  if (CHECK_BOUNDS) {                                                                              \
    GDN_AT(M, 0) = (fm < valid_rows)                                                               \
        ? static_cast<float>((SRC)[ulong(fm) * ulong(LD) + ulong(fn)])                             \
        : 0.0f;                                                                                    \
    GDN_AT(M, 1) = (fm < valid_rows)                                                               \
        ? static_cast<float>((SRC)[ulong(fm) * ulong(LD) + ulong(fn + 1)])                         \
        : 0.0f;                                                                                    \
  } else {                                                                                         \
    GDN_AT(M, 0) = static_cast<float>((SRC)[ulong(fm) * ulong(LD) + ulong(fn)]);                   \
    GDN_AT(M, 1) = static_cast<float>((SRC)[ulong(fm) * ulong(LD) + ulong(fn + 1)]);               \
  }

#define GDN_LOAD_MT(M, SRC, LD, CHECK_BOUNDS)                                                      \
  if (CHECK_BOUNDS) {                                                                              \
    GDN_AT(M, 0) = (fn < valid_rows)                                                               \
        ? static_cast<float>((SRC)[ulong(fn) * ulong(LD) + ulong(fm)])                             \
        : 0.0f;                                                                                    \
    GDN_AT(M, 1) = ((fn + 1) < valid_rows)                                                         \
        ? static_cast<float>((SRC)[ulong(fn + 1) * ulong(LD) + ulong(fm)])                         \
        : 0.0f;                                                                                    \
  } else {                                                                                         \
    GDN_AT(M, 0) = static_cast<float>((SRC)[ulong(fn) * ulong(LD) + ulong(fm)]);                   \
    GDN_AT(M, 1) = static_cast<float>((SRC)[ulong(fn + 1) * ulong(LD) + ulong(fm)]);               \
  }

#define GDN_PROCESS_CHUNK_8(CHECK_BOUNDS, VALID_ROWS)                                              \
  {                                                                                                \
    const short valid_rows = (VALID_ROWS);                                                         \
                                                                                                   \
    float g_val = (lane < uint(valid_rows))                                                        \
        ? metal::log(                                                                              \
              metal::max(                                                                          \
                  static_cast<float>(g_[ulong(lane) * ulong(Hv) + ulong(hv_idx)]),                 \
                  1e-7f))                                                                          \
        : 0.0f;                                                                                    \
                                                                                                   \
    float gamma_val = simd_prefix_inclusive_sum(g_val);                                            \
    if (lane < 8u) {                                                                               \
      gamma[lane] = gamma_val;                                                                     \
    }                                                                                              \
    simdgroup_barrier(mem_flags::mem_threadgroup);                                                 \
                                                                                                   \
    float gamma_fm = metal::exp(gamma[fm]);                                                        \
    float gamma_fmdfn = (fn <= fm) ? metal::exp(gamma[fm] - gamma[fn]) : 0.0f;                     \
    float gamma_fmdfn1 = ((fn + 1) <= fm) ? metal::exp(gamma[fm] - gamma[fn + 1]) : 0.0f;          \
    float gamma_Cdfn = metal::exp(gamma[7] - gamma[fn]);                                           \
    float gamma_Cdfn1 = metal::exp(gamma[7] - gamma[fn + 1]);                                      \
    float gamma_C = metal::exp(gamma[7]);                                                          \
                                                                                                   \
    float beta_fm = (fm < valid_rows)                                                              \
        ? static_cast<float>(beta_[ulong(fm) * ulong(Hv) + ulong(hv_idx)])                         \
        : 0.0f;                                                                                    \
                                                                                                   \
    simdgroup_float8x8 KKt_tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);                 \
    for (int kk = 0; kk < Dk; kk += 8) {                                                           \
      simdgroup_float8x8 K_t, KT_t;                                                                \
      GDN_LOAD_M(K_t, k_ + kk, Hk * Dk, CHECK_BOUNDS)                                              \
      GDN_LOAD_MT(KT_t, k_ + kk, Hk * Dk, CHECK_BOUNDS)                                            \
      simdgroup_multiply_accumulate(KKt_tile, K_t, KT_t, KKt_tile);                                \
    }                                                                                              \
                                                                                                   \
    simdgroup_float8x8 P = KKt_tile;                                                               \
    GDN_SCALE_TRIEQ(P, beta_fm, beta_fm)                                                           \
                                                                                                   \
    /* Exact 4-MMA Neumann repeated squaring: (I + P)^{-1} = (I - P)(I + P^2)(I + P^4) */          \
    simdgroup_float8x8 Tinv, P2, P4;                                                               \
    GDN_SUB(Tinv, I_tile, P)                                                                       \
    simdgroup_multiply(P2, P, P);                                                                  \
    simdgroup_multiply_accumulate(Tinv, Tinv, P2, Tinv);                                           \
    simdgroup_multiply(P4, P2, P2);                                                                \
    simdgroup_multiply_accumulate(Tinv, Tinv, P4, Tinv);                                           \
                                                                                                   \
    /* WS = D * (Tinv * diag(beta) * K) * S_prev (D^{-1} * D cancels!) */                          \
    simdgroup_float8x8 WS_tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);                  \
    for (int kk = 0; kk < Dk; kk += 8) {                                                           \
      simdgroup_float8x8 K_t, W_t;                                                                 \
      GDN_LOAD_M(K_t, k_ + kk, Hk * Dk, CHECK_BOUNDS)                                              \
      GDN_SCALE(K_t, beta_fm)                                                                      \
      simdgroup_multiply(W_t, Tinv, K_t);                                                          \
      GDN_SCALE(W_t, gamma_fm)                                                                     \
      simdgroup_multiply_accumulate(WS_tile, W_t, S_tile[kk / 8], WS_tile);                        \
    }                                                                                              \
                                                                                                   \
    /* delta = (D * Tinv * D^{-1}) * (diag(beta) * V) - WS */                                      \
    GDN_SCALE_TRI(Tinv, gamma_fmdfn, gamma_fmdfn1)                                                 \
    simdgroup_float8x8 V_t, U_tile, delta_tile;                                                    \
    GDN_LOAD_M(V_t, v_ + dv_idx, Hv * Dv, CHECK_BOUNDS)                                            \
    GDN_SCALE(V_t, beta_fm)                                                                        \
    simdgroup_multiply(U_tile, Tinv, V_t);                                                         \
    GDN_SUB(delta_tile, U_tile, WS_tile)                                                           \
                                                                                                   \
    /* Y = (diag(gamma) * Q) * S_prev + tril((Q * K^T) * (gamma_i / gamma_j)) * delta */           \
    simdgroup_float8x8 tmp_tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);                 \
    simdgroup_float8x8 QKt_tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);                 \
    for (int kk = 0; kk < Dk; kk += 8) {                                                           \
      simdgroup_float8x8 Q_t, KT_t;                                                                \
      GDN_LOAD_M(Q_t, q_ + kk, Hk * Dk, CHECK_BOUNDS)                                              \
      GDN_LOAD_MT(KT_t, k_ + kk, Hk * Dk, CHECK_BOUNDS)                                            \
      simdgroup_multiply_accumulate(QKt_tile, Q_t, KT_t, QKt_tile);                                \
      GDN_SCALE(Q_t, gamma_fm)                                                                     \
      simdgroup_multiply_accumulate(tmp_tile, Q_t, S_tile[kk / 8], tmp_tile);                      \
    }                                                                                              \
    GDN_SCALE_TRI(QKt_tile, gamma_fmdfn, gamma_fmdfn1)                                             \
    simdgroup_float8x8 out_tile;                                                                   \
    simdgroup_multiply_accumulate(out_tile, QKt_tile, delta_tile, tmp_tile);                       \
                                                                                                   \
    if (fm < valid_rows) {                                                                         \
      y_[ulong(fm) * ulong(Hv) * ulong(Dv) + ulong(dv_idx) + ulong(fn)] =                          \
          static_cast<InT>(GDN_AT(out_tile, 0));                                                   \
      y_[ulong(fm) * ulong(Hv) * ulong(Dv) + ulong(dv_idx) + ulong(fn + 1)] =                      \
          static_cast<InT>(GDN_AT(out_tile, 1));                                                   \
    }                                                                                              \
                                                                                                   \
    /* State update: S_next = gamma_C * S_prev + (K^T * diag(gamma_C / gamma_j)) * delta */        \
    for (int kk = 0; kk < Dk; kk += 8) {                                                           \
      simdgroup_float8x8 KT_t, KD_t;                                                               \
      GDN_LOAD_MT(KT_t, k_ + kk, Hk * Dk, CHECK_BOUNDS)                                            \
      GDN_SCALE2(KT_t, gamma_Cdfn, gamma_Cdfn1)                                                    \
      simdgroup_multiply(KD_t, KT_t, delta_tile);                                                  \
      GDN_FMA(S_tile[kk / 8], gamma_C, S_tile[kk / 8], KD_t)                                       \
    }                                                                                              \
  }
"""


def gdn_wy_prefill_enabled() -> bool:
    """Return True when `COASTLINE_GDN_WY_PREFILL=1` (opt-in; default `'0'` after M1 Pro A/B showed stock `gated_delta_kernel` is 4-9% faster on G13)."""
    raw = os.environ.get("COASTLINE_GDN_WY_PREFILL", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def can_use_gdn_wy_prefill(
    seq_len: int,
    head_k_dim: int,
    head_v_dim: int,
    mask: Optional[Any] = None,
) -> bool:
    """Return True when the C=8 WY GDN prefill kernel should be dispatched."""
    return (
        gdn_wy_prefill_enabled()
        and mask is None
        and int(seq_len) >= 16
        and int(head_k_dim) == 128
        and int(head_v_dim) == 128
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    )


@functools.lru_cache(maxsize=1)
def _get_gdn_wy_prefill_kernel():
    """Chunkwise `C=8` `simdgroup_float8x8` WY GDN prefill kernel."""
    source = r"""
        const uint n = thread_position_in_grid.z;
        const uint b_idx = n / uint(Hv);
        const uint hv_idx = n % uint(Hv);
        const uint hk_idx = hv_idx / uint(Hv / Hk);

        const uint dv_idx = thread_position_in_grid.y * 8u;
        if (dv_idx >= uint(Dv)) {
            return;
        }
        const uint sg_id = thread_position_in_threadgroup.y; // 0..3
        const uint lane = thread_index_in_simdgroup;         // 0..31

        const short qid = short(lane >> 2);
        const short fm = short((qid & 4) + ((lane >> 1) & 3));
        const short fn = short(((qid & 2) << 1) + ((lane & 1) << 1));

        const int T = q_shape[1];
        const ulong T_ul = ulong(T);

        // Input & output pointers
        auto q_ = q + (ulong(b_idx) * T_ul * ulong(Hk) + ulong(hk_idx)) * ulong(Dk);
        auto k_ = k + (ulong(b_idx) * T_ul * ulong(Hk) + ulong(hk_idx)) * ulong(Dk);
        auto v_ = v + (ulong(b_idx) * T_ul * ulong(Hv) + ulong(hv_idx)) * ulong(Dv);
        auto y_ = y + (ulong(b_idx) * T_ul * ulong(Hv) + ulong(hv_idx)) * ulong(Dv);
        auto g_ = g + ulong(b_idx) * T_ul * ulong(Hv);
        auto beta_ = beta + ulong(b_idx) * T_ul * ulong(Hv);

        // State pointers: [B, Hv, Dv, Dk] FP32
        const device float* i_state = state_in + (ulong(n) * ulong(Dv) + ulong(dv_idx)) * ulong(Dk);
        device float* o_state = state_out + (ulong(n) * ulong(Dv) + ulong(dv_idx)) * ulong(Dk);

        threadgroup float gamma_all[32]; // 4 simdgroups x 8 chunk steps
        threadgroup float* gamma = gamma_all + sg_id * 8u;

        simdgroup_float8x8 I_tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        GDN_AT(I_tile, 0) = (fm == fn) ? 1.0f : 0.0f;
        GDN_AT(I_tile, 1) = (fm == (fn + 1)) ? 1.0f : 0.0f;

        // Load initial state transposed into registers: S_tile[kk/8] is [Dk_blk(8), Dv_blk(8)]
        simdgroup_float8x8 S_tile[Dk / 8];
        for (int kk = 0; kk < Dk; kk += 8) {
            simdgroup_load(S_tile[kk / 8], i_state + kk, ulong(Dk), ulong2(0, 0), true);
        }

        int t = 0;
        for (; t + 8 <= T; t += 8) {
            GDN_PROCESS_CHUNK_8(false, 8)
            q_ += 8ul * ulong(Hk) * ulong(Dk);
            k_ += 8ul * ulong(Hk) * ulong(Dk);
            v_ += 8ul * ulong(Hv) * ulong(Dv);
            y_ += 8ul * ulong(Hv) * ulong(Dv);
            g_ += 8ul * ulong(Hv);
            beta_ += 8ul * ulong(Hv);
        }
        if (t < T) {
            GDN_PROCESS_CHUNK_8(true, short(T - t))
        }

        // Store updated state transposed back to [B, Hv, Dv, Dk]
        for (int kk = 0; kk < Dk; kk += 8) {
            simdgroup_store(S_tile[kk / 8], o_state + kk, ulong(Dk), ulong2(0, 0), true);
        }
    """
    return mx.fast.metal_kernel(
        name="coastline_gdn_wy_prefill_c8",
        input_names=["q", "k", "v", "g", "beta", "state_in"],
        output_names=["y", "state_out"],
        source=source,
        header=_GDN_WY_HEADER,
        ensure_row_contiguous=True,
    )


def gated_delta_wy_prefill(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: Optional[mx.array] = None,
    mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """Run chunkwise `C=8` WY Gated DeltaNet prefill on Metal GPU.

    Shapes (matching `mlx_lm.models.gated_delta.gated_delta_kernel`):
      - `q, k`: `[B, T, Hk, Dk]` (`bf16`/`f16`/`f32`)
      - `v`: `[B, T, Hv, Dv]` (`bf16`/`f16`/`f32`)
      - `g`: `[B, T, Hv]` linear decay in `(0, 1]` (`f32`/`bf16`/`f16`)
      - `beta`: `[B, T, Hv]` update rate (`f32`/`bf16`/`f16`)
      - `state`: optional `[B, Hv, Dv, Dk]` (defaults to FP32 zeros)

    Returns `(y [B, T, Hv, Dv], state_out [B, Hv, Dv, Dk])`.
    """
    B, T, Hk, Dk = (int(x) for x in q.shape)
    Hv, Dv = int(v.shape[2]), int(v.shape[3])

    if state is None:
        state_in = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
        orig_state_dtype = mx.float32
    else:
        orig_state_dtype = state.dtype
        state_in = state if state.dtype == mx.float32 else state.astype(mx.float32)

    if T == 0:
        return mx.zeros((B, 0, Hv, Dv), dtype=q.dtype), state_in.astype(orig_state_dtype)

    if (
        not gdn_wy_prefill_enabled()
        or mask is not None
        or g.ndim != 3
        or Dk < 8
        or Dv < 8
        or (Dk % 8) != 0
        or (Dv % 8) != 0
        or (Hv % Hk) != 0
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        if mx.default_device() != mx.gpu or not mx.metal.is_available() or Dk < 32 or (Dk % 32) != 0:
            y_fb, st_fb = mlx_lm_gated_delta_ops(q, k, v, g, beta, state=state_in, mask=mask)
        else:
            y_fb, st_fb = mlx_lm_gated_delta_kernel(q, k, v, g, beta, state=state_in, mask=mask)
        if st_fb.dtype != orig_state_dtype:
            st_fb = st_fb.astype(orig_state_dtype)
        return y_fb, st_fb

    if k.dtype != q.dtype:
        k = k.astype(q.dtype)
    if v.dtype != q.dtype:
        v = v.astype(q.dtype)

    n_dv_tiles = Dv // 8
    tg_y = min(4, n_dv_tiles)
    while tg_y > 1 and (n_dv_tiles % tg_y) != 0:
        tg_y -= 1

    kernel = _get_gdn_wy_prefill_kernel()
    y, state_out = kernel(
        inputs=[q, k, v, g, beta, state_in],
        template=[
            ("InT", q.dtype),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
        ],
        grid=(32, n_dv_tiles, B * Hv),
        threadgroup=(32, tg_y, 1),
        output_shapes=[(B, T, Hv, Dv), (B, Hv, Dv, Dk)],
        output_dtypes=[q.dtype, mx.float32],
    )
    if orig_state_dtype != mx.float32:
        state_out = state_out.astype(orig_state_dtype)
    return y, state_out


__all__ = [
    "can_use_gdn_wy_prefill",
    "gated_delta_wy_prefill",
    "gdn_wy_prefill_enabled",
]
