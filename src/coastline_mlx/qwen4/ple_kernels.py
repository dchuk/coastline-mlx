"""Wave 3.4 All-`T` 1-Launch Metal Kernels for Qwen4-35B-A3B PLE / Engram.

Ports the transferable `mlxfast-qwen4-35b-a3b-engine` PLE Metal kernels into
`coastline-mlx`, matching `Qwen4PLELayer` (`qwen4/model.py`) exact arithmetic
and DFlash2 rollback snapshot semantics across ALL sequence lengths (`T >= 1`:
decode `T=1`, DFlash2 verify `T=2..8`, and prefill `T=512..4096`):

  1. `fused_ple_mix_all_t`:
     1-launch fused `norm_key` + `norm_query` + FP32 dot `/ sqrt(D)` +
     signed-sqrt sigmoid gate `sigmoid(sign(g) * sqrt(max(|g|, 1e-6)))` +
     `gated = gate * values` + `norm_conv(gated)` -> `(gated, normed)`.
     Grid: `(512, 1, B * T * 4)`, TG: `(512, 1, 1)` for `D=2048, HC=4`.

  2. `fused_ple_conv_all_t`:
     1-launch dilated depthwise causal conv1d (`k=4, d=3, state_len=9`) +
     FP32 SiLU + `gated + silu(conv)` + optional `hidden_in + ple` residual +
     `new_conv_state [B, 9, C]` (and optional `conv_history [B, 9 + T, C]` for
     DFlash2 verify rollback) with ZERO `mx.concatenate([conv_state, normed])`.
     Grid: `(C, T, B)`, TG: `(256, 1, 1)` for `C=8192`.

  3. `fused_ngram_ids_gpu_all_t`:
     1-launch GPU n-gram ID hashing for all `T` (`1..16384`) with O(1) backward
     EOS scan (`<= ngram_size - 1` steps) and GPU-resident `new_ctx [B, ngram_size - 1]`
     (plus optional `history [B, ngram_size - 1 + T]`), 100% bit-exact with CPU
     `compute_engram_indices` and ZERO GPU->CPU synchronization.
     Grid: `(total_heads, T, B)`, TG: `(total_heads, 1, 1)`.

Environment switches (both default `"1"`):
  - `COASTLINE_QWEN4_PLE_ALL_T`: enables/disables `fused_ple_mix_all_t` & `fused_ple_conv_all_t`.
  - `COASTLINE_QWEN4_GPU_NGRAM_ALL_T`: enables/disables `fused_ngram_ids_gpu_all_t`.
"""

from __future__ import annotations

import functools
import math
import os
from typing import Dict, Optional, Sequence, Tuple, Union

import mlx.core as mx
import numpy as np

PLE_ALL_T_ENV: str = "COASTLINE_QWEN4_PLE_ALL_T"
PLE_MIX_METAL_ENV: str = "COASTLINE_QWEN4_PLE_MIX_METAL"
GPU_NGRAM_ALL_T_ENV: str = "COASTLINE_QWEN4_GPU_NGRAM_ALL_T"

_PLE_CONV_KERNEL_SIZE: int = 4
_PLE_CONV_DILATION: int = 3
_PLE_CONV_STATE_LEN: int = (_PLE_CONV_KERNEL_SIZE - 1) * _PLE_CONV_DILATION  # 9
_MAX_GRID_DIM: int = 65_535
_MAX_NGRAM_T: int = 16_384
_MAX_NGRAM_SIZE: int = 8
_MAX_NGRAM_HEADS: int = 1024
_MAX_EOS_TOKENS: int = 64

_EPS_CACHE: Dict[float, mx.array] = {}
_EOS_CACHE: Dict[Tuple[int, ...], mx.array] = {}

_SUPPORTED_FLOAT_DTYPES = (mx.bfloat16, mx.float16, mx.float32)
_SUPPORTED_ID_IN_DTYPES = (mx.int64, mx.int32, mx.uint32)
_SUPPORTED_ID_OUT_DTYPES = (mx.int64, mx.uint32, mx.int32)


def ple_all_t_enabled() -> bool:
    """Return True unless disabled via `COASTLINE_QWEN4_PLE_ALL_T=0`."""
    raw = os.environ.get(PLE_ALL_T_ENV, "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def ple_mix_metal_enabled() -> bool:
    """Opt-in flag `COASTLINE_QWEN4_PLE_MIX_METAL` (default `"0"`).

    `fused_ple_mix_all_t` interacts poorly with `mx.async_eval` prefill pipelining on
    Apple G13 (-3.0..-3.5% across Layers 2..39), whereas MLX mix + Metal `fused_ple_conv_all_t`
    gives the fastest end-to-end prefill and verify latency.
    """
    raw = os.environ.get(PLE_MIX_METAL_ENV, "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def gpu_ngram_all_t_enabled() -> bool:
    """Return True unless disabled via `COASTLINE_QWEN4_GPU_NGRAM_ALL_T=0`."""
    raw = os.environ.get(GPU_NGRAM_ALL_T_ENV, "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _metal_gpu_active() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def _get_eps_arr(eps: float) -> mx.array:
    key = float(eps)
    arr = _EPS_CACHE.get(key)
    if arr is None:
        arr = mx.array([key], dtype=mx.float32)
        if len(_EPS_CACHE) < 64:
            _EPS_CACHE[key] = arr
    return arr


def _choose_mix_tg(hidden_size: int) -> Optional[int]:
    """Choose threadgroup width `TG` (multiple of 32, <= 512) with `D % (TG * 4) == 0`.

    For Qwen4 (`hidden_size = 2048`), returns `512` (`NS = 16`, `BLOCKS = 1`,
    4 elements/thread).
    """
    d = int(hidden_size)
    if d <= 0 or (d % 128) != 0:
        return None
    if d >= 2048 and (d % 2048) == 0:
        return 512
    q = d // 4  # guaranteed multiple of 32
    for tg in (512, 256, 128, 64, 32):
        if q % tg == 0:
            return tg
    tg = min(512, q)
    while tg >= 32:
        if (q % tg) == 0 and (tg % 32) == 0:
            return tg
        tg -= 32
    return None


def _normalize_ple_norm_weight(
    w: mx.array,
    hc_count: int,
    hidden_size: int,
    name: str,
) -> mx.array:
    width = hc_count * hidden_size
    if w.shape == (width,):
        return w
    if w.shape == (hc_count, hidden_size):
        return w.reshape(width)
    if w.shape == (hidden_size,):
        return mx.tile(w, (hc_count,))
    raise ValueError(
        f"{name} must have shape ({width},), ({hc_count}, {hidden_size}), or ({hidden_size},), "
        f"got {w.shape}"
    )


def _normalize_ple_conv_weight(conv_w: mx.array, channels: int) -> mx.array:
    if conv_w.shape == (channels, _PLE_CONV_KERNEL_SIZE):
        return conv_w
    if conv_w.shape == (channels, _PLE_CONV_KERNEL_SIZE, 1):
        return conv_w.reshape(channels, _PLE_CONV_KERNEL_SIZE)
    if conv_w.shape == (channels, 1, _PLE_CONV_KERNEL_SIZE):
        return conv_w.reshape(channels, _PLE_CONV_KERNEL_SIZE)
    raise ValueError(
        f"conv_w must have shape ({channels}, {_PLE_CONV_KERNEL_SIZE}), "
        f"({channels}, {_PLE_CONV_KERNEL_SIZE}, 1), or ({channels}, 1, {_PLE_CONV_KERNEL_SIZE}), "
        f"got {conv_w.shape}"
    )


# ==============================================================================
# 1. Fused All-T PLE Mix Kernel (`norm_key` + `norm_query` + gate + `norm_conv`)
# ==============================================================================


@functools.lru_cache(maxsize=1)
def _get_ple_mix_all_t_kernel():
    """Single-TG-per-(b, t, stream) fused PLE mix Metal kernel.

    Matches `Qwen4PLELayer.__call__` exact precision:
      1. FP32 sum-of-squares RMSNorm for `keys` and `queries` per `D`-wide stream,
         rounded to `T` (BF16/FP16/FP32) after scaling by `wk` / `wq` (or `1 + w`
         when `ZERO_CENTERED != 0`),
      2. FP32 dot product over `D` divided by `sqrt(D)`,
      3. FP32 `gate = sigmoid(sign(g) * sqrt(max(|g|, 1e-6)))`,
      4. `out_gated = T(gate * float(values[b, t, d]))`,
      5. FP32 sum-of-squares RMSNorm on `out_gated` scaled by `wc` -> `out_normed`.
    """
    source = r"""
        constexpr int N_READS = 4;
        constexpr int NS = TG / 32;
        constexpr int BLOCKS = D / (TG * N_READS);
        constexpr int PER_THREAD = BLOCKS * N_READS;

        threadgroup float part_k[NS];
        threadgroup float part_q[NS];
        threadgroup float part_dot[NS];

        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.z;
        const uint bt = row / uint(HC);
        const uint hc = row % uint(HC);
        const int t = int(sg) * 32 + int(lane);

        auto rk_row = rk + size_t(row) * size_t(D);
        auto h_row = h + size_t(row) * size_t(D);
        auto val_row = val + size_t(bt) * size_t(D);
        const size_t w_off = size_t(hc) * size_t(D);

        float k_vals[PER_THREAD];
        float q_vals[PER_THREAD];
        float tot_k = 0.0f;
        float tot_q = 0.0f;
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          for (int blk = 0; blk < BLOCKS; ++blk) {
            for (int i = 0; i < N_READS; ++i) {
              const int idx = blk * TG * N_READS + t * N_READS + i;
              const float kv = static_cast<float>(rk_row[idx]);
              const float qv = static_cast<float>(h_row[idx]);
              k_vals[blk * N_READS + i] = kv;
              q_vals[blk * N_READS + i] = qv;
              tot_k = (kv * kv) + tot_k;
              tot_q = (qv * qv) + tot_q;
            }
          }
        }
        const float pk = metal::simd_sum(tot_k);
        const float pq = metal::simd_sum(tot_q);
        if (lane == 0u) {
          part_k[sg] = pk;
          part_q[sg] = pq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float sum_k = metal::simd_sum(int(lane) < NS ? part_k[lane] : 0.0f);
        const float sum_q = metal::simd_sum(int(lane) < NS ? part_q[lane] : 0.0f);
        const float eps_v = eps[0];
        const float inv_d = 1.0f / float(D);
        float inv_k;
        float inv_q;
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          inv_k = metal::precise::rsqrt(sum_k * inv_d + eps_v);
          inv_q = metal::precise::rsqrt(sum_q * inv_d + eps_v);
        }

        // Exact Qwen4PLELayer dot product: cast normed key & query to T, then dot in FP32.
        float dot_tot = 0.0f;
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          for (int blk = 0; blk < BLOCKS; ++blk) {
            for (int i = 0; i < N_READS; ++i) {
              const int idx = blk * TG * N_READS + t * N_READS + i;
              const float wk_raw = static_cast<float>(wk[w_off + size_t(idx)]);
              const float wq_raw = static_cast<float>(wq[w_off + size_t(idx)]);
              const float sk = (ZERO_CENTERED != 0) ? (1.0f + wk_raw) : wk_raw;
              const float sq = (ZERO_CENTERED != 0) ? (1.0f + wq_raw) : wq_raw;
              const float kn = static_cast<float>(static_cast<T>((k_vals[blk * N_READS + i] * inv_k) * sk));
              const float qn = static_cast<float>(static_cast<T>((q_vals[blk * N_READS + i] * inv_q) * sq));
              dot_tot = (kn * qn) + dot_tot;
            }
          }
        }
        const float pdot = metal::simd_sum(dot_tot);
        if (lane == 0u) {
          part_dot[sg] = pdot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float dot = metal::simd_sum(int(lane) < NS ? part_dot[lane] : 0.0f);
        float s_gate;
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          const float g = dot / metal::precise::sqrt(float(D));
          const float ag = metal::abs(g);
          const float mg = metal::isnan(ag) ? ag : ((ag > 1e-6f) ? ag : 1e-6f);
          const float sqg = metal::precise::sqrt(mg);
          const float sg_sign = metal::isnan(g) ? g : ((g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f));
          const float g_nl = sqg * sg_sign;
          const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g_nl)));
          s_gate = (g_nl < 0.0f) ? y : (1.0f - y);
        }

        device T* dst_gated = out_gated + size_t(row) * size_t(D);
        device T* dst_normed = out_normed + size_t(row) * size_t(D);
        float g_vals[PER_THREAD];
        float tot_c = 0.0f;
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          for (int blk = 0; blk < BLOCKS; ++blk) {
            for (int i = 0; i < N_READS; ++i) {
              const int idx = blk * TG * N_READS + t * N_READS + i;
              const T gv = static_cast<T>(s_gate * static_cast<float>(val_row[idx]));
              dst_gated[idx] = gv;
              const float gf = static_cast<float>(gv);
              g_vals[blk * N_READS + i] = gf;
              tot_c = (gf * gf) + tot_c;
            }
          }
        }
        const float pc = metal::simd_sum(tot_c);
        if (lane == 0u) {
          part_k[sg] = pc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float sum_c = metal::simd_sum(int(lane) < NS ? part_k[lane] : 0.0f);
        float inv_c;
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          inv_c = metal::precise::rsqrt(sum_c * inv_d + eps_v);
        }
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          for (int blk = 0; blk < BLOCKS; ++blk) {
            for (int i = 0; i < N_READS; ++i) {
              const int idx = blk * TG * N_READS + t * N_READS + i;
              const float wc_raw = static_cast<float>(wc[w_off + size_t(idx)]);
              const float sc = (ZERO_CENTERED != 0) ? (1.0f + wc_raw) : wc_raw;
              dst_normed[idx] = static_cast<T>((g_vals[blk * N_READS + i] * inv_c) * sc);
            }
          }
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_ple_mix_all_t",
        input_names=["rk", "h", "val", "wk", "wq", "wc", "eps"],
        output_names=["out_gated", "out_normed"],
        source=source,
        ensure_row_contiguous=True,
    )


def _ple_mix_reference(
    keys: mx.array,
    queries: mx.array,
    values: mx.array,
    wk: mx.array,
    wq: mx.array,
    wc: mx.array,
    eps: float,
    zero_centered: bool,
) -> Tuple[mx.array, mx.array]:
    B, T, W = keys.shape
    D = int(values.shape[-1])
    hc_count = W // D
    io_dtype = queries.dtype
    wk_f = (1.0 + wk.astype(mx.float32)) if zero_centered else wk.astype(mx.float32)
    wq_f = (1.0 + wq.astype(mx.float32)) if zero_centered else wq.astype(mx.float32)
    wc_f = (1.0 + wc.astype(mx.float32)) if zero_centered else wc.astype(mx.float32)

    k_g = keys.astype(mx.float32).reshape(B, T, hc_count, D)
    q_g = queries.astype(mx.float32).reshape(B, T, hc_count, D)
    key_normed = (
        (mx.fast.rms_norm(k_g, None, eps).reshape(B, T, W) * wk_f)
        .astype(io_dtype)
        .reshape(B, T, hc_count, D)
    )
    query_normed = (
        (mx.fast.rms_norm(q_g, None, eps).reshape(B, T, W) * wq_f)
        .astype(io_dtype)
        .reshape(B, T, hc_count, D)
    )

    gate = (
        mx.sum(
            key_normed.astype(mx.float32) * query_normed.astype(mx.float32),
            axis=-1,
            keepdims=True,
        )
        / math.sqrt(float(D))
    )
    gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
    gated = (
        (mx.sigmoid(gate) * values.astype(mx.float32)[:, :, None, :])
        .astype(io_dtype)
        .reshape(B, T, W)
    )
    g_g = gated.astype(mx.float32).reshape(B, T, hc_count, D)
    normed = (mx.fast.rms_norm(g_g, None, eps).reshape(B, T, W) * wc_f).astype(io_dtype)
    return gated, normed


def can_use_ple_mix_all_t(
    keys: mx.array,
    queries: mx.array,
    values: mx.array,
    key_norm_w: mx.array,
    query_norm_w: mx.array,
    conv_norm_w: mx.array,
) -> bool:
    """Return True if the 1-launch Metal `fused_ple_mix_all_t` kernel can execute."""
    if not ple_all_t_enabled() or not _metal_gpu_active():
        return False
    if keys.ndim != 3 or queries.ndim != 3 or values.ndim != 3:
        return False
    if keys.shape != queries.shape:
        return False
    B, T, W = int(keys.shape[0]), int(keys.shape[1]), int(keys.shape[2])
    Bv, Tv, D = int(values.shape[0]), int(values.shape[1]), int(values.shape[2])
    if B <= 0 or T <= 0 or D <= 0 or Bv != B or Tv != T or (W % D) != 0:
        return False
    if queries.dtype not in _SUPPORTED_FLOAT_DTYPES:
        return False
    if _choose_mix_tg(D) is None:
        return False
    hc_count = W // D
    if B * hc_count > _MAX_GRID_DIM:
        return False
    valid_w_shapes = {(W,), (hc_count, D), (D,)}
    if (
        key_norm_w.shape not in valid_w_shapes
        or query_norm_w.shape not in valid_w_shapes
        or conv_norm_w.shape not in valid_w_shapes
    ):
        return False
    return True


def fused_ple_mix_all_t(
    keys: mx.array,
    queries: mx.array,
    values: mx.array,
    key_norm_w: mx.array,
    query_norm_w: mx.array,
    conv_norm_w: mx.array,
    eps: float = 1e-6,
    *,
    zero_centered: bool = False,
) -> Tuple[mx.array, mx.array]:
    """1-launch all-`T` fused PLE norm + signed-sqrt sigmoid gate + conv-norm.

    Args:
        keys: `[B, T, HC * D]` (e.g., `[B, T, 8192]` from `key_proj(embeddings)`).
        queries: `[B, T, HC * D]` (e.g., `[B, T, 8192]` `hidden_states`).
        values: `[B, T, D]` (e.g., `[B, T, 2048]` from `value_proj(embeddings)`),
            broadcast across all `HC` streams.
        key_norm_w: `[HC * D]`, `[HC, D]`, or `[D]` norm scale (`norm_key.weight_plus_1`
            when `zero_centered=False`, or raw zero-centered weight when `zero_centered=True`).
        query_norm_w: norm scale for `queries` (`norm_query.weight_plus_1`).
        conv_norm_w: norm scale for `gated` (`norm_conv.weight_plus_1`).
        eps: RMSNorm epsilon (default `1e-6`).
        zero_centered: If `False` (default, matching `Qwen4ZeroCenteredRMSNorm.weight_plus_1`),
            weights already include `+1.0`. If `True`, kernel applies `1.0 + w`.

    Returns:
        `(gated, normed)`: both `[B, T, HC * D]` in `queries.dtype`.
    """
    if keys.ndim != 3 or queries.ndim != 3 or values.ndim != 3:
        raise ValueError(
            f"Expected 3D keys, queries, values; got {keys.shape}, {queries.shape}, {values.shape}"
        )
    if keys.shape != queries.shape:
        raise ValueError(f"keys shape {keys.shape} does not match queries shape {queries.shape}")
    B, T, W = int(keys.shape[0]), int(keys.shape[1]), int(keys.shape[2])
    Bv, Tv, D = int(values.shape[0]), int(values.shape[1]), int(values.shape[2])
    if Bv != B or Tv != T or D <= 0 or (W % D) != 0:
        raise ValueError(
            f"Incompatible values shape {values.shape} for keys/queries shape {keys.shape}"
        )
    hc_count = W // D
    io_dtype = queries.dtype
    rk = keys if keys.dtype == io_dtype else keys.astype(io_dtype)
    q = queries
    val = values if values.dtype == io_dtype else values.astype(io_dtype)
    wk = _normalize_ple_norm_weight(key_norm_w, hc_count, D, "key_norm_w")
    wq = _normalize_ple_norm_weight(query_norm_w, hc_count, D, "query_norm_w")
    wc = _normalize_ple_norm_weight(conv_norm_w, hc_count, D, "conv_norm_w")

    if B == 0 or T == 0:
        return mx.zeros((B, T, W), dtype=io_dtype), mx.zeros((B, T, W), dtype=io_dtype)

    tg = _choose_mix_tg(D)
    if (
        not ple_all_t_enabled()
        or not _metal_gpu_active()
        or io_dtype not in _SUPPORTED_FLOAT_DTYPES
        or tg is None
        or B * hc_count > _MAX_GRID_DIM
    ):
        return _ple_mix_reference(rk, q, val, wk, wq, wc, float(eps), bool(zero_centered))

    if wk.dtype not in _SUPPORTED_FLOAT_DTYPES:
        wk = wk.astype(mx.float32)
    if wq.dtype not in _SUPPORTED_FLOAT_DTYPES:
        wq = wq.astype(mx.float32)
    if wc.dtype not in _SUPPORTED_FLOAT_DTYPES:
        wc = wc.astype(mx.float32)

    eps_arr = _get_eps_arr(float(eps))
    kernel = _get_ple_mix_all_t_kernel()
    zc_flag = 1 if zero_centered else 0

    def _run_slice(rk_s: mx.array, q_s: mx.array, val_s: mx.array) -> Tuple[mx.array, mx.array]:
        t_s = int(rk_s.shape[1])
        total_rows = B * t_s * hc_count
        gated_s, normed_s = kernel(
            inputs=[rk_s, q_s, val_s, wk, wq, wc, eps_arr],
            template=[
                ("T", io_dtype),
                ("D", D),
                ("HC", hc_count),
                ("TG", tg),
                ("ZERO_CENTERED", zc_flag),
            ],
            grid=(tg, 1, total_rows),
            threadgroup=(tg, 1, 1),
            output_shapes=[(B, t_s, W), (B, t_s, W)],
            output_dtypes=[io_dtype, io_dtype],
        )
        return gated_s, normed_s

    if B * T * hc_count <= _MAX_GRID_DIM:
        return _run_slice(rk, q, val)

    # Chunk along T if B * T * HC exceeds 65,535 grid.z rows.
    max_t = max(1, _MAX_GRID_DIM // (B * hc_count))
    gated_chunks = []
    normed_chunks = []
    for t0 in range(0, T, max_t):
        t1 = min(T, t0 + max_t)
        g_c, n_c = _run_slice(rk[:, t0:t1, :], q[:, t0:t1, :], val[:, t0:t1, :])
        gated_chunks.append(g_c)
        normed_chunks.append(n_c)
    return mx.concatenate(gated_chunks, axis=1), mx.concatenate(normed_chunks, axis=1)


# ==============================================================================
# 2. Fused All-T PLE Dilated Depthwise Conv1d + SiLU + Residual + State Kernel
# ==============================================================================


@functools.lru_cache(maxsize=4)
def _get_ple_conv_all_t_kernel(add_res: bool, return_history: bool):
    """1-launch dilated causal depthwise conv1d (`k=4, d=3, state_len=9`) + SiLU + tail."""
    out_stmt = (
        "out[idx] = static_cast<T>(static_cast<float>(hidden[idx]) + static_cast<float>(ple));"
        if add_res
        else "out[idx] = ple;"
    )
    if return_history:
        hist_stmt = """
        device T* hist_b = conv_history + size_t(b) * size_t(STATE_LEN + T_LEN) * c_sz;
        hist_b[size_t(STATE_LEN + t) * c_sz + size_t(c)] = x3_t;
        if (t == 0u) {
            for (uint s = 0u; s < STATE_LEN; ++s) {
                hist_b[size_t(s) * c_sz + size_t(c)] = st_b[size_t(s) * c_sz + size_t(c)];
            }
        }
        """
    else:
        hist_stmt = ""

    source = f"""
        constexpr uint STATE_LEN = 9u;
        const uint c = thread_position_in_grid.x;
        const uint t = thread_position_in_grid.y;
        const uint b = thread_position_in_grid.z;
        const uint B_LEN = uint(normed_shape[0]);
        const uint T_LEN = uint(normed_shape[1]);
        const uint CH = uint(normed_shape[2]);
        if (c >= CH || t >= T_LEN || b >= B_LEN) {{
            return;
        }}
        const size_t c_sz = size_t(CH);
        auto st_b = state + size_t(b) * size_t(STATE_LEN) * c_sz;
        auto nm_b = normed + size_t(b) * size_t(T_LEN) * c_sz;
        auto w_c = weight + size_t(c) * 4u;

        // Exact causal dilated taps at (t - 9, t - 6, t - 3, t) over [conv_state, normed].
        const float x0 = static_cast<float>(
            (t < 9u) ? st_b[size_t(t) * c_sz + size_t(c)]
                     : nm_b[size_t(t - 9u) * c_sz + size_t(c)]
        );
        const float x1 = static_cast<float>(
            (t < 6u) ? st_b[size_t(t + 3u) * c_sz + size_t(c)]
                     : nm_b[size_t(t - 6u) * c_sz + size_t(c)]
        );
        const float x2 = static_cast<float>(
            (t < 3u) ? st_b[size_t(t + 6u) * c_sz + size_t(c)]
                     : nm_b[size_t(t - 3u) * c_sz + size_t(c)]
        );
        const T x3_t = nm_b[size_t(t) * c_sz + size_t(c)];
        const float x3 = static_cast<float>(x3_t);

        float acc = metal::fma(x0, static_cast<float>(w_c[0]), 0.0f);
        acc = metal::fma(x1, static_cast<float>(w_c[1]), acc);
        acc = metal::fma(x2, static_cast<float>(w_c[2]), acc);
        acc = metal::fma(x3, static_cast<float>(w_c[3]), acc);

        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(acc)));
        const float sig = (acc < 0.0f) ? y : (1.0f - y);
        const T sv = static_cast<T>(acc * sig);

        const size_t idx = (size_t(b) * size_t(T_LEN) + size_t(t)) * c_sz + size_t(c);
        const T ple = static_cast<T>(static_cast<float>(gated[idx]) + static_cast<float>(sv));
        {out_stmt}

        if (t + 1u == T_LEN) {{
            device T* nc_b = new_conv + size_t(b) * size_t(STATE_LEN) * c_sz;
            for (uint s = 0u; s < STATE_LEN; ++s) {{
                const uint pos = T_LEN + s;
                nc_b[size_t(s) * c_sz + size_t(c)] =
                    (pos < STATE_LEN)
                    ? st_b[size_t(pos) * c_sz + size_t(c)]
                    : nm_b[size_t(pos - STATE_LEN) * c_sz + size_t(c)];
            }}
        }}
        {hist_stmt}
    """

    in_names = ["state", "normed", "weight", "gated"]
    if add_res:
        in_names.append("hidden")
    out_names = ["out", "new_conv"]
    if return_history:
        out_names.append("conv_history")
    suffix = f"{'res' if add_res else 'nores'}_{'hist' if return_history else 'fwd'}"
    return mx.fast.metal_kernel(
        name=f"qwen4_ple_conv_all_t_{suffix}",
        input_names=in_names,
        output_names=out_names,
        source=source,
        ensure_row_contiguous=True,
    )


def _ple_conv_reference(
    gated: mx.array,
    normed: mx.array,
    conv_state: mx.array,
    conv_w: mx.array,
    hidden_in: Optional[mx.array],
    return_conv_history: bool,
) -> Union[Tuple[mx.array, mx.array], Tuple[mx.array, mx.array, mx.array]]:
    T = int(normed.shape[1])
    io_dtype = normed.dtype
    full = mx.concatenate([conv_state, normed], axis=1)  # (B, 9 + T, C)
    new_state = mx.contiguous(full[:, -_PLE_CONV_STATE_LEN:, :])
    full_f = full.astype(mx.float32)
    w_f = conv_w.astype(mx.float32)
    acc = (
        full_f[:, 0:T, :] * w_f[:, 0]
        + full_f[:, 3 : 3 + T, :] * w_f[:, 1]
        + full_f[:, 6 : 6 + T, :] * w_f[:, 2]
        + full_f[:, 9 : 9 + T, :] * w_f[:, 3]
    )
    silu_conv = (acc * mx.sigmoid(acc)).astype(io_dtype)
    ple = (gated.astype(mx.float32) + silu_conv.astype(mx.float32)).astype(io_dtype)
    if hidden_in is not None:
        out = (hidden_in.astype(mx.float32) + ple.astype(mx.float32)).astype(io_dtype)
    else:
        out = ple
    if return_conv_history:
        return out, new_state, full
    return out, new_state


def can_use_ple_conv_all_t(
    gated: mx.array,
    normed: mx.array,
    conv_state: Optional[mx.array],
    conv_w: mx.array,
    hidden_in: Optional[mx.array] = None,
) -> bool:
    """Return True if the 1-launch Metal `fused_ple_conv_all_t` kernel can execute."""
    if not ple_all_t_enabled() or not _metal_gpu_active():
        return False
    if gated.ndim != 3 or normed.ndim != 3 or gated.shape != normed.shape:
        return False
    B, T, C = int(normed.shape[0]), int(normed.shape[1]), int(normed.shape[2])
    if B <= 0 or T <= 0 or C <= 0 or B > _MAX_GRID_DIM or T > _MAX_GRID_DIM:
        return False
    if normed.dtype not in _SUPPORTED_FLOAT_DTYPES:
        return False
    if conv_state is not None and conv_state.shape != (B, _PLE_CONV_STATE_LEN, C):
        return False
    if hidden_in is not None and hidden_in.shape != (B, T, C):
        return False
    valid_w = {
        (C, _PLE_CONV_KERNEL_SIZE),
        (C, _PLE_CONV_KERNEL_SIZE, 1),
        (C, 1, _PLE_CONV_KERNEL_SIZE),
    }
    return conv_w.shape in valid_w


def fused_ple_conv_all_t(
    gated: mx.array,
    normed: mx.array,
    conv_state: Optional[mx.array],
    conv_w: mx.array,
    hidden_in: Optional[mx.array] = None,
    return_conv_history: bool = False,
) -> Union[Tuple[mx.array, mx.array], Tuple[mx.array, mx.array, mx.array]]:
    """1-launch dilated depthwise causal conv1d (`k=4, d=3, state_len=9`) + SiLU + tail.

    Replaces `mx.concatenate([conv_state, normed])` + dilated conv1d + SiLU +
    `gated + conv_out` + optional `hidden_in + ple_out` + `new_conv_state` slicing
    with a single coalesced Metal launch (`grid=(C, T, B)`, `threadgroup=(256, 1, 1)`
    for `C=8192`).

    Args:
        gated: `[B, T, C]` gated value tensor (from `fused_ple_mix_all_t`).
        normed: `[B, T, C]` conv-normed tensor (from `fused_ple_mix_all_t`).
        conv_state: `[B, 9, C]` prior dilated conv state, or `None` (zeros).
        conv_w: `[C, 4]` (canonical `Qwen4PLELayer.conv_weight_2d`), `[C, 4, 1]`,
            or `[C, 1, 4]` depthwise conv weights.
        hidden_in: Optional `[B, T, C]` residual tensor; when provided, returns
            `hidden_in + (gated + silu(conv_out))` in the same launch.
        return_conv_history: When `True` (e.g., DFlash2 verify `capture_snapshots=True`),
            also emits `conv_history [B, 9 + T, C]` in the SAME single launch so
            `CoastlineQwen4Cache.rollback(keep, verify_len)` can slice
            `conv_history[:, keep : keep + 9, :]` directly.

    Returns:
        `(out, new_conv_state)` when `return_conv_history=False`, or
        `(out, new_conv_state, conv_history)` when `return_conv_history=True`.
    """
    if gated.ndim != 3 or normed.ndim != 3:
        raise ValueError(f"Expected 3D gated and normed; got {gated.shape}, {normed.shape}")
    if gated.shape != normed.shape:
        raise ValueError(f"gated shape {gated.shape} does not match normed shape {normed.shape}")
    B, T, C = int(normed.shape[0]), int(normed.shape[1]), int(normed.shape[2])
    io_dtype = normed.dtype
    g_in = gated if gated.dtype == io_dtype else gated.astype(io_dtype)
    nm_in = normed
    if conv_state is None:
        st_in = mx.zeros((B, _PLE_CONV_STATE_LEN, C), dtype=io_dtype)
    else:
        if conv_state.shape != (B, _PLE_CONV_STATE_LEN, C):
            raise ValueError(
                f"Expected conv_state shape {(B, _PLE_CONV_STATE_LEN, C)}, got {conv_state.shape}"
            )
        st_in = conv_state if conv_state.dtype == io_dtype else conv_state.astype(io_dtype)

    w_2d = _normalize_ple_conv_weight(conv_w, C)
    if w_2d.dtype != io_dtype:
        w_2d = w_2d.astype(io_dtype)

    h_in: Optional[mx.array] = None
    if hidden_in is not None:
        if hidden_in.shape != (B, T, C):
            raise ValueError(f"Expected hidden_in shape {(B, T, C)}, got {hidden_in.shape}")
        h_in = hidden_in if hidden_in.dtype == io_dtype else hidden_in.astype(io_dtype)

    if B == 0 or T == 0:
        empty_out = mx.zeros((B, T, C), dtype=io_dtype)
        if return_conv_history:
            return empty_out, st_in, st_in
        return empty_out, st_in

    if (
        not ple_all_t_enabled()
        or not _metal_gpu_active()
        or io_dtype not in _SUPPORTED_FLOAT_DTYPES
        or B > _MAX_GRID_DIM
        or T > _MAX_GRID_DIM
    ):
        return _ple_conv_reference(g_in, nm_in, st_in, w_2d, h_in, bool(return_conv_history))

    add_res = h_in is not None
    ret_hist = bool(return_conv_history)
    kernel = _get_ple_conv_all_t_kernel(add_res, ret_hist)

    if C >= 256:
        tg_x = 256
    else:
        tg_x = max(32, ((C + 31) // 32) * 32)
    grid_x = ((C + tg_x - 1) // tg_x) * tg_x

    inputs = [st_in, nm_in, w_2d, g_in]
    if add_res:
        assert h_in is not None
        inputs.append(h_in)

    out_shapes = [(B, T, C), (B, _PLE_CONV_STATE_LEN, C)]
    out_dtypes = [io_dtype, io_dtype]
    if ret_hist:
        out_shapes.append((B, _PLE_CONV_STATE_LEN + T, C))
        out_dtypes.append(io_dtype)

    outputs = kernel(
        inputs=inputs,
        template=[("T", io_dtype)],
        grid=(grid_x, T, B),
        threadgroup=(tg_x, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if ret_hist:
        return outputs[0], outputs[1], outputs[2]
    return outputs[0], outputs[1]


def reconstruct_ple_conv_state(
    prev_conv_state: Optional[mx.array],
    normed: mx.array,
    keep: int,
    state_len: int = _PLE_CONV_STATE_LEN,
) -> mx.array:
    """Reconstruct `[B, state_len, C]` conv state on partial DFlash2 rollback.

    Allows callers that skip `return_conv_history=True` during verify to keep only
    `(prev_conv_state, normed)` and reconstruct the exact rolled-back conv state
    for any `0 <= keep <= normed.shape[1]`.
    """
    keep_i = int(keep)
    s_len = int(state_len)
    B, T, C = int(normed.shape[0]), int(normed.shape[1]), int(normed.shape[2])
    if keep_i < 0 or keep_i > T:
        raise ValueError(f"Invalid keep={keep_i} for normed length T={T}")
    if prev_conv_state is None:
        prev_conv_state = mx.zeros((B, s_len, C), dtype=normed.dtype)
    if keep_i == 0:
        return mx.contiguous(prev_conv_state)
    if keep_i >= s_len:
        return mx.contiguous(normed[:, keep_i - s_len : keep_i, :])
    return mx.contiguous(
        mx.concatenate(
            [prev_conv_state[:, keep_i:s_len, :], normed[:, :keep_i, :]],
            axis=1,
        )
    )


def _normalize_ple_parents(
    parents: Union[mx.array, np.ndarray, Sequence[int]],
    expected_len: int,
) -> mx.array:
    if isinstance(parents, mx.array):
        arr = parents[0] if (parents.ndim == 2 and int(parents.shape[0]) == 1) else parents
        if arr.ndim != 1 or int(arr.shape[0]) != expected_len:
            raise ValueError(f"Expected parents shape ({expected_len},), got {parents.shape}")
        return mx.contiguous(arr if arr.dtype == mx.int32 else arr.astype(mx.int32))
    arr_np = np.asarray(parents, dtype=np.int32).reshape(-1)
    if int(arr_np.shape[0]) != expected_len:
        raise ValueError(f"Expected parents length {expected_len}, got {arr_np.shape[0]}")
    return mx.array(arr_np, dtype=mx.int32)


@functools.lru_cache(maxsize=2)
def _get_ple_conv_tree_kernel(add_res: bool):
    """Zero-SRAM 1-launch dilated causal tree PLE conv1d (`k=4, d=3, state_len=9`) + SiLU + tail."""
    out_stmt = (
        "out[idx] = static_cast<T>(static_cast<float>(hidden[idx]) + static_cast<float>(ple));"
        if add_res
        else "out[idx] = ple;"
    )
    source = f"""
        constexpr uint STATE_LEN = 9u;
        const uint c = thread_position_in_grid.x;
        const uint t = thread_position_in_grid.y;
        const uint b = thread_position_in_grid.z;
        const uint B_LEN = uint(normed_shape[0]);
        const uint T_LEN = uint(normed_shape[1]);
        const uint CH = uint(normed_shape[2]);
        if (c >= CH || t >= T_LEN || b >= B_LEN) {{
            return;
        }}
        const size_t c_sz = size_t(CH);
        auto st_b = state + size_t(b) * size_t(STATE_LEN) * c_sz;
        auto nm_b = normed + size_t(b) * size_t(T_LEN) * c_sz;
        auto w_c = weight + size_t(c) * 4u;

        // Walk `parents` backward up to 9 hops to resolve exact dilated tree taps (9, 6, 3, 0).
        int cur = int(t);
        int depth_in_tree = 0;
        int a3 = -1;
        int a6 = -1;
        int a9 = -1;
        for (int hop = 1; hop <= 9; ++hop) {{
            if (cur >= 0) {{
                cur = int(parents[cur]);
                if (cur >= 0) {{
                    depth_in_tree = hop;
                    if (hop == 3) {{
                        a3 = cur;
                    }} else if (hop == 6) {{
                        a6 = cur;
                    }} else if (hop == 9) {{
                        a9 = cur;
                    }}
                }}
            }}
        }}

        const float x0 = static_cast<float>(
            (a9 >= 0) ? nm_b[size_t(a9) * c_sz + size_t(c)]
                      : st_b[size_t(depth_in_tree) * c_sz + size_t(c)]
        );
        const float x1 = static_cast<float>(
            (a6 >= 0) ? nm_b[size_t(a6) * c_sz + size_t(c)]
                      : st_b[size_t(depth_in_tree + 3) * c_sz + size_t(c)]
        );
        const float x2 = static_cast<float>(
            (a3 >= 0) ? nm_b[size_t(a3) * c_sz + size_t(c)]
                      : st_b[size_t(depth_in_tree + 6) * c_sz + size_t(c)]
        );
        const float x3 = static_cast<float>(nm_b[size_t(t) * c_sz + size_t(c)]);

        float acc = metal::fma(x0, static_cast<float>(w_c[0]), 0.0f);
        acc = metal::fma(x1, static_cast<float>(w_c[1]), acc);
        acc = metal::fma(x2, static_cast<float>(w_c[2]), acc);
        acc = metal::fma(x3, static_cast<float>(w_c[3]), acc);

        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(acc)));
        const float sig = (acc < 0.0f) ? y : (1.0f - y);
        const T sv = static_cast<T>(acc * sig);

        const size_t idx = (size_t(b) * size_t(T_LEN) + size_t(t)) * c_sz + size_t(c);
        const T ple = static_cast<T>(static_cast<float>(gated[idx]) + static_cast<float>(sv));
        {out_stmt}
    """
    in_names = ["state", "normed", "weight", "gated", "parents"]
    if add_res:
        in_names.append("hidden")
    return mx.fast.metal_kernel(
        name=f"qwen4_ple_conv_tree_{'res' if add_res else 'nores'}",
        input_names=in_names,
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def _ple_conv_tree_reference(
    gated: mx.array,
    normed: mx.array,
    conv_state: mx.array,
    conv_w: mx.array,
    parents_i32: mx.array,
    hidden_in: Optional[mx.array],
) -> mx.array:
    """Exact pure-MLX dilated tree PLE conv1d (`k=4, d=3, state_len=9`) fallback."""
    T = int(normed.shape[1])
    io_dtype = normed.dtype
    p_list = [int(x) for x in parents_i32.tolist()]
    st_f = conv_state.astype(mx.float32)
    nm_f = normed.astype(mx.float32)
    w_f = conv_w.astype(mx.float32)

    accs = []
    for t in range(T):
        cur = t
        depth_in_tree = 0
        a3 = a6 = a9 = -1
        for hop in range(1, 10):
            if cur >= 0:
                cur = p_list[cur]
                if cur >= 0:
                    depth_in_tree = hop
                    if hop == 3:
                        a3 = cur
                    elif hop == 6:
                        a6 = cur
                    elif hop == 9:
                        a9 = cur
        x0 = nm_f[:, a9, :] if a9 >= 0 else st_f[:, depth_in_tree, :]
        x1 = nm_f[:, a6, :] if a6 >= 0 else st_f[:, depth_in_tree + 3, :]
        x2 = nm_f[:, a3, :] if a3 >= 0 else st_f[:, depth_in_tree + 6, :]
        x3 = nm_f[:, t, :]
        accs.append(x0 * w_f[:, 0] + x1 * w_f[:, 1] + x2 * w_f[:, 2] + x3 * w_f[:, 3])

    acc = mx.stack(accs, axis=1)
    silu_conv = (acc * mx.sigmoid(acc)).astype(io_dtype)
    ple = (gated.astype(mx.float32) + silu_conv.astype(mx.float32)).astype(io_dtype)
    if hidden_in is not None:
        return (hidden_in.astype(mx.float32) + ple.astype(mx.float32)).astype(io_dtype)
    return ple


def fused_ple_conv_tree(
    gated: mx.array,
    normed: mx.array,
    conv_state: Optional[mx.array],
    conv_w: mx.array,
    parents: Union[mx.array, np.ndarray, Sequence[int]],
    *,
    hidden_in: Optional[mx.array] = None,
) -> mx.array:
    """1-launch dilated depthwise causal tree PLE conv1d (`k=4, d=3, state_len=9`) + SiLU + optional residual.

    Walks `parents` backward 3/6/9 hops along the speculative tree for each token `t`,
    falling back seamlessly to `conv_state` whenever `depth < hop`. Does NOT overwrite
    `conv_state` so tree verification is zero-clobber; pair with `reconstruct_ple_conv_state_tree`
    to commit the winning path's 9-step `conv_state`.
    """
    if gated.ndim != 3 or normed.ndim != 3:
        raise ValueError(f"Expected 3D gated and normed; got {gated.shape}, {normed.shape}")
    if gated.shape != normed.shape:
        raise ValueError(f"gated shape {gated.shape} does not match normed shape {normed.shape}")
    B, T, C = int(normed.shape[0]), int(normed.shape[1]), int(normed.shape[2])
    io_dtype = normed.dtype
    g_in = gated if gated.dtype == io_dtype else gated.astype(io_dtype)
    nm_in = normed
    if conv_state is None:
        st_in = mx.zeros((B, _PLE_CONV_STATE_LEN, C), dtype=io_dtype)
    else:
        if conv_state.shape != (B, _PLE_CONV_STATE_LEN, C):
            raise ValueError(
                f"Expected conv_state shape {(B, _PLE_CONV_STATE_LEN, C)}, got {conv_state.shape}"
            )
        st_in = conv_state if conv_state.dtype == io_dtype else conv_state.astype(io_dtype)

    w_2d = _normalize_ple_conv_weight(conv_w, C)
    if w_2d.dtype != io_dtype:
        w_2d = w_2d.astype(io_dtype)

    parents_i32 = _normalize_ple_parents(parents, T)

    h_in: Optional[mx.array] = None
    if hidden_in is not None:
        if hidden_in.shape != (B, T, C):
            raise ValueError(f"Expected hidden_in shape {(B, T, C)}, got {hidden_in.shape}")
        h_in = hidden_in if hidden_in.dtype == io_dtype else hidden_in.astype(io_dtype)

    if B == 0 or T == 0:
        return mx.zeros((B, T, C), dtype=io_dtype)

    if (
        not ple_all_t_enabled()
        or not _metal_gpu_active()
        or io_dtype not in _SUPPORTED_FLOAT_DTYPES
        or B > _MAX_GRID_DIM
        or T > _MAX_GRID_DIM
    ):
        return _ple_conv_tree_reference(g_in, nm_in, st_in, w_2d, parents_i32, h_in)

    add_res = h_in is not None
    kernel = _get_ple_conv_tree_kernel(add_res)
    if C >= 256:
        tg_x = 256
    else:
        tg_x = max(32, ((C + 31) // 32) * 32)
    grid_x = ((C + tg_x - 1) // tg_x) * tg_x

    inputs = [st_in, nm_in, w_2d, g_in, parents_i32]
    if add_res:
        assert h_in is not None
        inputs.append(h_in)

    return kernel(
        inputs=inputs,
        template=[("T", io_dtype)],
        grid=(grid_x, T, B),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(B, T, C)],
        output_dtypes=[io_dtype],
    )[0]


def reconstruct_ple_conv_state_tree(
    prev_state: Optional[mx.array],
    gated_normed: mx.array,
    commit_indices: Sequence[int],
    state_len: int = _PLE_CONV_STATE_LEN,
) -> mx.array:
    """Extract exact `[B, state_len, C]` post-commit PLE `conv_state` for winning tree path `commit_indices`."""
    s_len = int(state_len)
    if gated_normed.ndim != 3:
        raise ValueError(f"Expected 3D gated_normed [B, T, C], got {gated_normed.shape}")
    B, T, C = int(gated_normed.shape[0]), int(gated_normed.shape[1]), int(gated_normed.shape[2])
    indices = [int(i) for i in commit_indices]
    keep = len(indices)
    for pos_i, idx in enumerate(indices):
        if idx < 0 or idx >= T:
            raise ValueError(f"commit_indices[{pos_i}]={idx} out of range [0, {T})")
        if pos_i > 0 and idx <= indices[pos_i - 1]:
            raise ValueError(f"commit_indices must be strictly ascending, got {indices}")

    if prev_state is None:
        prev_st = mx.zeros((B, s_len, C), dtype=gated_normed.dtype)
    else:
        if prev_state.shape != (B, s_len, C):
            raise ValueError(f"Expected prev_state shape {(B, s_len, C)}, got {prev_state.shape}")
        prev_st = prev_state if prev_state.dtype == gated_normed.dtype else prev_state.astype(gated_normed.dtype)

    if keep == 0:
        return mx.contiguous(prev_st)
    if keep >= s_len:
        tail_idx = mx.array(indices[keep - s_len :], dtype=mx.int32)
        return mx.contiguous(mx.take(gated_normed, tail_idx, axis=1))
    idx_mx = mx.array(indices, dtype=mx.int32)
    kept = mx.take(gated_normed, idx_mx, axis=1)
    return mx.contiguous(mx.concatenate([prev_st[:, keep:s_len, :], kept], axis=1))


# ==============================================================================
# 3. Fused All-T GPU N-Gram ID Hash Kernel (Zero GPU->CPU Sync, O(1) EOS Scan)
# ==============================================================================


def _as_int64_1d(
    x: Union[mx.array, np.ndarray, Sequence[int]],
    expected_len: int,
    name: str,
) -> mx.array:
    if isinstance(x, mx.array):
        arr = x.reshape(-1)
        if int(arr.shape[0]) != expected_len:
            raise ValueError(f"Expected {name} length {expected_len}, got {arr.shape}")
        return arr if arr.dtype == mx.int64 else arr.astype(mx.int64)
    np_arr = np.asarray(x, dtype=np.int64).reshape(-1)
    if int(np_arr.shape[0]) != expected_len:
        raise ValueError(f"Expected {name} length {expected_len}, got {np_arr.shape}")
    return mx.array(np_arr, dtype=mx.int64)


def _as_eos_int64_1d(
    eos_tokens: Union[int, np.integer, mx.array, np.ndarray, Sequence[int]],
) -> mx.array:
    if isinstance(eos_tokens, (int, np.integer)):
        key = (int(eos_tokens),)
        cached = _EOS_CACHE.get(key)
        if cached is None:
            cached = mx.array([key[0]], dtype=mx.int64)
            if len(_EOS_CACHE) < 64:
                _EOS_CACHE[key] = cached
        return cached
    if isinstance(eos_tokens, mx.array):
        arr = eos_tokens.reshape(-1)
        if int(arr.shape[0]) < 1:
            raise ValueError("eos_tokens must contain at least one EOS token ID")
        return arr if arr.dtype == mx.int64 else arr.astype(mx.int64)
    vals = tuple(int(v) for v in np.asarray(eos_tokens, dtype=np.int64).reshape(-1).tolist())
    if len(vals) < 1:
        raise ValueError("eos_tokens must contain at least one EOS token ID")
    cached = _EOS_CACHE.get(vals)
    if cached is None:
        cached = mx.array(list(vals), dtype=mx.int64)
        if len(_EOS_CACHE) < 64:
            _EOS_CACHE[vals] = cached
    return cached


@functools.lru_cache(maxsize=4)
def _get_ngram_ids_all_t_kernel(has_ctx: bool, return_history: bool):
    """1-launch all-`T` GPU n-gram ID hashing + `new_ctx` update (ZERO concat / ZERO sync)."""
    if has_ctx:
        ctx_row_decl = "auto ctx_row = prev_ctx + size_t(b) * size_t(CTX);"
        hist_q_expr = "(q < CTX) ? int64_t(ctx_row[q]) : int64_t(ids_row[q - CTX])"
        hist_src_expr = "(source < CTX) ? int64_t(ctx_row[source]) : int64_t(ids_row[source - CTX])"
        hist_pos_expr = "(pos < CTX) ? int64_t(ctx_row[pos]) : int64_t(ids_row[pos - CTX])"
        hist_h_expr = "int64_t(ctx_row[h])"
    else:
        ctx_row_decl = ""
        hist_q_expr = "(q < CTX) ? eos_fill : int64_t(ids_row[q - CTX])"
        hist_src_expr = "(source < CTX) ? eos_fill : int64_t(ids_row[source - CTX])"
        hist_pos_expr = "(pos < CTX) ? eos_fill : int64_t(ids_row[pos - CTX])"
        hist_h_expr = "eos_fill"

    if return_history:
        hist_out_stmt = f"""
        device int64_t* hist_row = out_history + size_t(b) * size_t(CTX + T_LEN);
        if (h == 0) {{
            hist_row[CTX + t] = int64_t(ids_row[t]);
        }}
        if (t == 0 && h < CTX) {{
            hist_row[h] = {hist_h_expr};
        }}
        """
    else:
        hist_out_stmt = ""

    source = f"""
        constexpr int CTX = NG - 1;
        constexpr int H = CTX * HPN;
        const int h = int(thread_position_in_grid.x);
        const int t = int(thread_position_in_grid.y);
        const int b = int(thread_position_in_grid.z);
        const int B_LEN = input_ids_shape[0];
        const int T_LEN = input_ids_shape[1];
        if (h >= H || t >= T_LEN || b >= B_LEN) {{
            return;
        }}
        auto ids_row = input_ids + size_t(b) * size_t(T_LEN);
        {ctx_row_decl}
        const int64_t eos_fill = eos_buf[0];

        const int p = CTX + t;
        const int n = 2 + h / HPN;

        // O(1) backward EOS check: only EOS strictly before p within the last (n - 1)
        // positions can invalidate shifts k in 1 .. (n - 1).
        const int q_min = metal::max(0, p - (n - 1));
        int64_t previous_eos = int64_t(q_min) - 1;
        for (int q = p - 1; q >= q_min; --q) {{
            const int64_t tok_q = {hist_q_expr};
            bool is_eos = false;
            for (int e = 0; e < N_EOS; ++e) {{
                if (tok_q == eos_buf[e]) {{
                    is_eos = true;
                    break;
                }}
            }}
            if (is_eos) {{
                previous_eos = int64_t(q);
                break;
            }}
        }}
        const int64_t position_in_segment = int64_t(p) - (previous_eos + 1);

        // Two's-complement wrapping uint64 multiply + XOR (bit-exact with NumPy/PyTorch int64).
        uint64_t mixed_u64 = uint64_t(0);
        for (int k = 0; k < n; ++k) {{
            int64_t token;
            if (k == 0) {{
                token = int64_t(ids_row[t]);
            }} else {{
                const int source = p - k;
                const bool valid = (position_in_segment >= int64_t(k)) && (source >= 0);
                token = valid ? ({hist_src_expr}) : eos_fill;
            }}
            const uint64_t term = uint64_t(token) * uint64_t(mult[k]);
            mixed_u64 = (k == 0) ? term : (mixed_u64 ^ term);
        }}
        const int64_t mixed = int64_t(mixed_u64);

        // Non-negative floor remainder matching NumPy `np.mod` / Python `%`.
        const int64_t size = primes[h];
        int64_t r = mixed % size;
        if (r != 0 && ((r < 0) != (size < 0))) {{
            r += size;
        }}
        out_ids[(size_t(b) * size_t(T_LEN) + size_t(t)) * size_t(H) + size_t(h)] =
            static_cast<OUT_T>(r + offsets[h]);

        if (t == T_LEN - 1 && h < CTX) {{
            const int pos = T_LEN + h;
            new_ctx[size_t(b) * size_t(CTX) + size_t(h)] = {hist_pos_expr};
        }}
        {hist_out_stmt}
    """

    in_names = ["input_ids"]
    if has_ctx:
        in_names.append("prev_ctx")
    in_names.extend(["mult", "primes", "offsets", "eos_buf"])
    out_names = ["out_ids", "new_ctx"]
    if return_history:
        out_names.append("out_history")
    suffix = f"{'ctx' if has_ctx else 'noctx'}_{'hist' if return_history else 'fwd'}"
    return mx.fast.metal_kernel(
        name=f"qwen4_ple_ngram_ids_all_t_{suffix}",
        input_names=in_names,
        output_names=out_names,
        source=source,
        ensure_row_contiguous=True,
    )


def _ngram_ids_reference_mlx(
    ids_2d: mx.array,
    prev_ctx: Optional[mx.array],
    mult: mx.array,
    primes: mx.array,
    offsets: mx.array,
    eos_mx: mx.array,
    ngram_size: int,
    heads_per_ngram: int,
    out_dtype: mx.Dtype,
    return_history: bool,
) -> Union[Tuple[mx.array, mx.array], Tuple[mx.array, mx.array, mx.array]]:
    """Zero-sync pure-MLX fallback bit-exact with CPU `compute_engram_indices`."""
    B, T = int(ids_2d.shape[0]), int(ids_2d.shape[1])
    ctx_len = ngram_size - 1
    ids_i64 = ids_2d if ids_2d.dtype == mx.int64 else ids_2d.astype(mx.int64)
    eos_fill = eos_mx[0]
    if prev_ctx is None:
        ctx_i64 = mx.broadcast_to(eos_fill.reshape(1, 1), (B, ctx_len))
    else:
        ctx_i64 = prev_ctx if prev_ctx.dtype == mx.int64 else prev_ctx.astype(mx.int64)

    history = mx.concatenate([ctx_i64, ids_i64], axis=1)  # (B, ctx_len + T)
    new_ctx = mx.contiguous(history[:, -ctx_len:])

    # `is_eos[b, pos]` is True iff history[b, pos] is in eos_mx.
    is_eos = mx.any(history[..., None] == eos_mx.reshape(1, 1, -1), axis=-1)

    shifted = [history[:, ctx_len : ctx_len + T]]
    blocked = mx.zeros((B, T), dtype=mx.bool_)
    for k in range(1, ngram_size):
        blocked = blocked | is_eos[:, ctx_len - k : ctx_len - k + T]
        src_tok = history[:, ctx_len - k : ctx_len - k + T]
        shifted.append(mx.where(blocked, eos_fill, src_tok))

    blocks = []
    for ng in range(2, ngram_size + 1):
        s0 = (ng - 2) * heads_per_ngram
        s1 = s0 + heads_per_ngram
        mixed = shifted[0] * mult[0]
        for k in range(1, ng):
            mixed = mx.bitwise_xor(mixed, shifted[k] * mult[k])
        vs = primes[s0:s1].reshape(1, 1, -1)
        off = offsets[s0:s1].reshape(1, 1, -1)
        rem = mx.remainder(mixed[..., None], vs)
        rem = mx.where(rem < 0, rem + vs, rem) + off
        blocks.append(rem)

    out_ids = mx.concatenate(blocks, axis=-1)
    if out_ids.dtype != out_dtype:
        out_ids = out_ids.astype(out_dtype)
    if return_history:
        return out_ids, new_ctx, history
    return out_ids, new_ctx


def can_use_ngram_ids_gpu_all_t(
    input_ids: mx.array,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
) -> bool:
    """Return True if the 1-launch Metal `fused_ngram_ids_gpu_all_t` kernel can execute."""
    if not gpu_ngram_all_t_enabled() or not _metal_gpu_active():
        return False
    ng = int(ngram_size)
    hpn = int(heads_per_ngram)
    if ng < 2 or ng > _MAX_NGRAM_SIZE or hpn < 1:
        return False
    total_heads = (ng - 1) * hpn
    if total_heads > _MAX_NGRAM_HEADS:
        return False
    if not isinstance(input_ids, mx.array) or input_ids.ndim not in (1, 2):
        return False
    if input_ids.ndim == 1:
        B, T = 1, int(input_ids.shape[0])
    else:
        B, T = int(input_ids.shape[0]), int(input_ids.shape[1])
    return 1 <= B <= _MAX_GRID_DIM and 1 <= T <= _MAX_NGRAM_T


def fused_ngram_ids_gpu_all_t(
    input_ids: Union[mx.array, np.ndarray, Sequence[int]],
    prev_ctx: Optional[Union[mx.array, np.ndarray, Sequence[int]]],
    multipliers: Union[mx.array, np.ndarray, Sequence[int]],
    primes: Union[mx.array, np.ndarray, Sequence[int]],
    head_offsets: Union[mx.array, np.ndarray, Sequence[int]],
    eos_tokens: Union[int, np.integer, mx.array, np.ndarray, Sequence[int]],
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    *,
    out_dtype: mx.Dtype = mx.int64,
    return_history: bool = False,
) -> Union[Tuple[mx.array, mx.array], Tuple[mx.array, mx.array, mx.array]]:
    """1-launch GPU n-gram ID hashing for all `T` (`1..16384`) with ZERO GPU->CPU sync.

    100% bit-exact with `Qwen4PLELayer.compute_ngram_ids` / `compute_engram_indices`
    and `compute_ngram_ids_gpu_t1`.

    Args:
        input_ids: `[B, T]` or `[T]` token IDs (`int64`, `int32`, or `uint32`).
        prev_ctx: `[B, ngram_size - 1]` or `[ngram_size - 1]` prior context tokens,
            or `None` (equivalent to all `eos_tokens[0]`).
        multipliers: `[ngram_size]` int64 odd hash multipliers (`layer_multipliers_mx`).
        primes: `[total_heads]` positive int64 moduli (`vocab_sizes_mx`), where
            `total_heads = (ngram_size - 1) * heads_per_ngram`.
        head_offsets: `[total_heads]` int64 table row offsets (`offsets_mx`).
        eos_tokens: Single EOS token ID `int` (e.g., `248044`), or non-empty
            sequence/array of EOS/reset token IDs (segments reset on any match;
            `eos_tokens[0]` is used as the fill token).
        ngram_size: Maximum n-gram order (`3` for Qwen4-35B-A3B).
        heads_per_ngram: Hash heads per n-gram order (`8` -> `16` total heads).
        out_dtype: Output dtype for `ngram_ids` (`mx.int64` default, or `mx.uint32`
            for direct zero-cast `q4_0_engram_gather_mlx` consumption).
        return_history: When `True`, also emits `history [B, ngram_size - 1 + T]`
            int64 in the same launch (compatible with `snap_out["ngram_history"]`).

    Returns:
        `(ngram_ids, new_ctx)` where `ngram_ids` is `[B, T, total_heads]` (`out_dtype`)
        and `new_ctx` is `[B, ngram_size - 1]` (`int64`); or
        `(ngram_ids, new_ctx, history)` when `return_history=True`.
    """
    ng = int(ngram_size)
    hpn = int(heads_per_ngram)
    if ng < 2:
        raise ValueError(f"ngram_size must be >= 2, got {ng}")
    if hpn < 1:
        raise ValueError(f"heads_per_ngram must be >= 1, got {hpn}")
    if out_dtype not in _SUPPORTED_ID_OUT_DTYPES:
        raise ValueError(f"Unsupported out_dtype={out_dtype!r}")

    ctx_len = ng - 1
    total_heads = ctx_len * hpn

    if isinstance(input_ids, mx.array):
        ids_mx = input_ids
    else:
        ids_mx = mx.array(np.asarray(input_ids, dtype=np.int64), dtype=mx.int64)
    if ids_mx.ndim == 1:
        ids_2d = ids_mx.reshape(1, -1)
    elif ids_mx.ndim == 2:
        ids_2d = ids_mx
    else:
        raise ValueError(f"Expected 1D or 2D input_ids, got shape {ids_mx.shape}")
    if ids_2d.dtype not in _SUPPORTED_ID_IN_DTYPES:
        ids_2d = ids_2d.astype(mx.int64)

    B, T = int(ids_2d.shape[0]), int(ids_2d.shape[1])

    ctx_mx: Optional[mx.array] = None
    if prev_ctx is not None:
        if isinstance(prev_ctx, mx.array):
            c_arr = prev_ctx
        else:
            c_arr = mx.array(np.asarray(prev_ctx, dtype=np.int64), dtype=mx.int64)
        if c_arr.ndim == 1:
            c_arr = c_arr.reshape(1, -1)
        if c_arr.shape == (1, ctx_len) and B > 1:
            c_arr = mx.contiguous(mx.broadcast_to(c_arr, (B, ctx_len)))
        elif c_arr.shape != (B, ctx_len):
            raise ValueError(
                f"Expected prev_ctx shape {(B, ctx_len)} or {(ctx_len,)}, got {c_arr.shape}"
            )
        ctx_mx = c_arr if c_arr.dtype == mx.int64 else c_arr.astype(mx.int64)

    mult_mx = _as_int64_1d(multipliers, ng, "multipliers")
    primes_mx = _as_int64_1d(primes, total_heads, "primes")
    offsets_mx = _as_int64_1d(head_offsets, total_heads, "head_offsets")
    eos_mx = _as_eos_int64_1d(eos_tokens)
    n_eos = int(eos_mx.shape[0])

    if B == 0 or T == 0:
        empty_ids = mx.zeros((B, T, total_heads), dtype=out_dtype)
        if ctx_mx is not None:
            empty_ctx = ctx_mx
        else:
            empty_ctx = mx.broadcast_to(eos_mx[0:1].reshape(1, 1), (B, ctx_len))
        if return_history:
            return empty_ids, empty_ctx, empty_ctx
        return empty_ids, empty_ctx

    if (
        not gpu_ngram_all_t_enabled()
        or not _metal_gpu_active()
        or ng > _MAX_NGRAM_SIZE
        or total_heads > _MAX_NGRAM_HEADS
        or n_eos > _MAX_EOS_TOKENS
        or B > _MAX_GRID_DIM
        or T > _MAX_NGRAM_T
    ):
        return _ngram_ids_reference_mlx(
            ids_2d,
            ctx_mx,
            mult_mx,
            primes_mx,
            offsets_mx,
            eos_mx,
            ng,
            hpn,
            out_dtype,
            bool(return_history),
        )

    has_ctx = ctx_mx is not None
    ret_hist = bool(return_history)
    kernel = _get_ngram_ids_all_t_kernel(has_ctx, ret_hist)

    inputs = [ids_2d]
    if has_ctx:
        assert ctx_mx is not None
        inputs.append(ctx_mx)
    inputs.extend([mult_mx, primes_mx, offsets_mx, eos_mx])

    out_shapes = [(B, T, total_heads), (B, ctx_len)]
    out_dtypes = [out_dtype, mx.int64]
    if ret_hist:
        out_shapes.append((B, ctx_len + T))
        out_dtypes.append(mx.int64)

    outputs = kernel(
        inputs=inputs,
        template=[
            ("NG", ng),
            ("HPN", hpn),
            ("N_EOS", n_eos),
            ("OUT_T", out_dtype),
        ],
        grid=(total_heads, T, B),
        threadgroup=(total_heads, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if ret_hist:
        return outputs[0], outputs[1], outputs[2]
    return outputs[0], outputs[1]


def reconstruct_ngram_ctx(
    prev_ctx: Optional[mx.array],
    input_ids: mx.array,
    keep: int,
    eos_id: int,
    ngram_size: int = 3,
) -> mx.array:
    """Reconstruct `[B, ngram_size - 1]` int64 n-gram context on partial rollback."""
    keep_i = int(keep)
    ctx_len = int(ngram_size) - 1
    ids_2d = input_ids.reshape(1, -1) if input_ids.ndim == 1 else input_ids
    B, T = int(ids_2d.shape[0]), int(ids_2d.shape[1])
    if keep_i < 0 or keep_i > T:
        raise ValueError(f"Invalid keep={keep_i} for input_ids length T={T}")
    ids_i64 = ids_2d if ids_2d.dtype == mx.int64 else ids_2d.astype(mx.int64)
    if prev_ctx is None:
        eos_arr = _as_eos_int64_1d(int(eos_id))
        ctx_i64 = mx.broadcast_to(eos_arr[0:1].reshape(1, 1), (B, ctx_len))
    else:
        c = prev_ctx.reshape(1, -1) if prev_ctx.ndim == 1 else prev_ctx
        ctx_i64 = c if c.dtype == mx.int64 else c.astype(mx.int64)
    if keep_i == 0:
        return mx.contiguous(ctx_i64)
    if keep_i >= ctx_len:
        return mx.contiguous(ids_i64[:, keep_i - ctx_len : keep_i])
    return mx.contiguous(mx.concatenate([ctx_i64[:, keep_i:ctx_len], ids_i64[:, :keep_i]], axis=1))


__all__ = [
    "GPU_NGRAM_ALL_T_ENV",
    "PLE_ALL_T_ENV",
    "PLE_MIX_METAL_ENV",
    "can_use_ngram_ids_gpu_all_t",
    "can_use_ple_conv_all_t",
    "can_use_ple_mix_all_t",
    "fused_ngram_ids_gpu_all_t",
    "fused_ple_conv_all_t",
    "fused_ple_conv_tree",
    "fused_ple_mix_all_t",
    "gpu_ngram_all_t_enabled",
    "ple_all_t_enabled",
    "ple_mix_metal_enabled",
    "reconstruct_ngram_ctx",
    "reconstruct_ple_conv_state",
    "reconstruct_ple_conv_state_tree",
]
