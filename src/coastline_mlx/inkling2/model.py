"""Native Apple Silicon MLX runtime for Coastline Inkling-2-Mini (`inkling2_loop`, 0.75-3.00 bpw).

Zero-bloat architecture:
  - Keeps all 9,216 MoE expert matrices packed in 72 contiguous zero-padding byte arenas (`moe.{l}.{p}.bits`),
    preserving the exact 5.494 GB on-disk weight footprint in unified Metal RAM (`<= 6.2 GB` active RAM
    including 4-bit DSpark speculator and 48-visit KV/conv caches).
  - Exact 48-visit looped graph (6 Prelude + 3 x 12 Core with Pass-2/3 rank-64 MessageGates and
    per-pass row scaling + 6 Coda) with 40 pre-allocated `[1024, 8, 128]` FP16 local ring buffers,
    8 dynamic global KV caches (`L5, 3xL11, 3xL17, L23`), static & dynamic 4-tap short-convs,
    exact SwiGLU `(4*tanh(g/4))*sigmoid(g)*(25*tanh(u/25))`, and exact O(1) speculative rollback.
"""

from __future__ import annotations

import functools
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors import safe_open

from coastline_mlx.inkling2.aosoa import (
    aosoa_moe_down_b1,
    aosoa_moe_down_dedup_smallb,
    aosoa_moe_down_prefill_sgmm,
    aosoa_moe_gate_up_b1,
    aosoa_moe_gate_up_dedup_smallb,
    aosoa_moe_gate_up_prefill_sgmm,
    aosoa_u4_dense_gemv,
    aosoa_u4_dense_qkvg,
    aosoa_u4_dense_qkvg_rel_sink,
    aosoa_u4_lm_head_argmax,
    aosoa_u4_unpack_dense_f16,
    aosoa_unpack_moe_selected,
    repack_dense_300_u4,
    repack_moe_arena_aosoa32,
    resolve_inkling_opt_flag,
    var_moe_unpack_gate_up_panel_f16,
    var_moe_unpack_panel_f16,
)
from coastline_mlx.inkling2.basis import (
    EMBED_BASIS_SEED,
    HEAD_BASIS_SEED,
    layer_basis_seeds,
    orthogonal_mix_1024,
    orthogonal_mix_2304,
    orthogonal_mix_2304_kron,
    orthogonal_mix_3072,
    sign_vector_mx,
    unitary_small_mx,
)
from coastline_mlx.inkling2.fused import (
    dynamic_short_conv,
    flash_prefill_gqa_rel_sink,
    fused_attnres_matmul_msggate_norm_mix2304_nblk,
    fused_attnres_msggate_norm_mix2304,
    fused_attnres_norm_mix2304_nblk,
    fused_attnres_rowpar_msggate_norm_mix2304_nblk,
    fused_inv1152_swiglu_fwd1152,
    fused_inv2304_sconv_res,
    fused_inv2304_sconv_res_to_mlp,
    fused_kv_inv1024_sconv_norm,
    fused_pass_messages_nblk,
    fused_qg_inv3072_clip,
    fused_qkvg_post_proj,
    fused_router_32tg_topk8_dedup,
    fused_sigmoid_topk8_router,
    fused_top8_inv2304,
    fused_top8_inv2304_sconv_res,
    fused_topk_inv2304,
    gqa_online_decode_rel,
    gqa_online_verify_ring_virtual_rel,
    resolve_inkling_sparse_global_prefill_budget,
    sparse_global_prefill_gqa_rel_sink,
    static_short_conv,
)
from coastline_mlx.inkling2.prefill_mma import (
    build_moe_csr_offsets_gpu,
    var_moe_prefill_mma,
)
from coastline_mlx.inkling2.gemv import (
    build_expert_arena_index,
    gpu_build_dedup_csr,
    var_embed_lookup,
    var_tg8k_dense_gemv,
    var_tg8k_dense_qkvg,
    var_tg8k_moe_2d,
    var_tg8k_moe_dedup_smallb,
    var_tg8k_moe_gate_up_2d,
    var_tg8k_moe_gate_up_dedup_smallb,
    var_tg8k_moe_persistent_80tg,
    var_unpack_moe_selected,
)

DSPARK_TAP_VISITS: Tuple[int, ...] = (5, 23, 41, 48)


def _phys_mem_gib() -> float:
    try:
        return float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024.0**3)
    except Exception:
        return 16.0


def resolve_inkling_kv_quant(kv_quant: str = "auto") -> str:
    """Resolve Inkling-2-Mini global KV format: `'fp16'` or `'tq4'` (`auto` -> `'tq4'` on <=36 GiB Macs, matching Qwen4)."""
    mode = str(kv_quant or "auto").strip().lower()
    if mode == "auto":
        env_raw = os.environ.get("COASTLINE_INKLING_KV_QUANT", "").strip().lower()
        if env_raw in ("tq4", "fp16", "bf16"):
            mode = env_raw
        else:
            return "tq4" if _phys_mem_gib() <= 36.0 else "fp16"
    if mode == "tq4":
        return "tq4"
    if mode in ("fp16", "bf16"):
        return "fp16"
    raise ValueError(
        f"Unsupported Inkling kv_quant={kv_quant!r}; expected 'auto', 'fp16', 'bf16', or 'tq4'"
    )


def _active_mem_gb() -> float:
    return float(mx.get_active_memory()) / 1e9 if hasattr(mx, "get_active_memory") else 0.0


def _resolve_inkling_max_ram_gb(max_ram_gb: Optional[float] = None) -> float:
    """Resolve Inkling-2-Mini active RAM ceiling (GB) from explicit arg, env, or physical RAM."""
    if max_ram_gb is not None:
        return max(4.0, float(max_ram_gb))
    raw = os.environ.get("COASTLINE_INKLING_MAX_RAM_GB")
    if raw is not None and raw.strip():
        return max(4.0, float(raw.strip()))
    phys = _phys_mem_gib()
    if phys >= 20.0:
        return min(phys * 0.45, 14.0)
    return 10.0


def _resolve_bool_env(env_name: str, *, default: bool = True) -> bool:
    """Strict boolean env toggle (`auto`/unset -> default, `1`/`0`, `true`/`false`, `yes`/`no`, `on`/`off`)."""
    raw = os.environ.get(env_name)
    if raw is None:
        return bool(default)
    norm = raw.strip().lower()
    if norm in ("", "auto"):
        return bool(default)
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"Invalid {env_name}={raw!r}; expected auto, 1/0, true/false, yes/no, or on/off."
    )


def resolve_inkling_loop_cache_mode() -> str:
    """Resolve `COASTLINE_INKLING_LOOP_CACHE` (`'off'` default to protect the 7.2 GB RAM cap; opt-in `'core'`/`'all'`)."""
    raw = os.environ.get("COASTLINE_INKLING_LOOP_CACHE")
    if raw is None:
        return "off"
    norm = raw.strip().lower()
    if norm in ("", "auto", "0", "false", "no", "off"):
        return "off"
    if norm in ("1", "true", "yes", "on", "core"):
        return "core"
    if norm == "all":
        return "all"
    raise ValueError(
        f"Invalid COASTLINE_INKLING_LOOP_CACHE={raw!r}; expected auto, 0/off, 1/core, or all."
    )


def resolve_inkling_moe_panels() -> Tuple[int, int, bool]:
    """Resolve `COASTLINE_INKLING_MOE_PANELS` -> `(gu_panel_rows, down_panel_rows, combined_gu)`.

    Defaults to `(192, 768, True)`: combined Gate+Up `[128, 384, 2304]` FP16 (226.5 MB) and
    Down `[128, 768, 1152]` FP16 (226.5 MB — exact same buffer byte size for Metal buffer reuse!).
    Set to `'0'`/`'off'` to disable paneling for A/B benchmarking, `'384'` for 384+384 combined
    Gate+Up (453 MB) + 768 Down, or `'sep192'`/`'sep384'` for separate Gate/Up panels.
    """
    raw = os.environ.get("COASTLINE_INKLING_MOE_PANELS")
    if raw is None:
        return (192, 768, True)
    norm = raw.strip().lower()
    if norm in ("", "auto", "1", "true", "yes", "on"):
        return (192, 768, True)
    if norm in ("0", "false", "no", "off"):
        return (0, 0, False)
    combined = True
    num_str = norm
    if norm.startswith("sep"):
        combined = False
        num_str = norm[3:]
    elif norm.startswith("comb"):
        combined = True
        num_str = norm[4:]
    try:
        rows = int(num_str)
    except ValueError as exc:
        raise ValueError(
            f"Invalid COASTLINE_INKLING_MOE_PANELS={raw!r}; "
            "expected auto, 0/off, 1/on, 192, 384, sep192, sep384, or multiple of 64 in 64..1152."
        ) from exc
    if rows < 64 or rows > 1152 or (rows % 64) != 0:
        raise ValueError(
            f"Invalid COASTLINE_INKLING_MOE_PANELS={raw!r}; panel rows must be a multiple of 64 in 64..1152."
        )
    if combined:
        down_rows = min(2304, rows * 4) if rows <= 192 else min(2304, rows * 2)
    else:
        down_rows = min(2304, rows * 2)
    return (rows, down_rows, combined)


def resolve_prefill_moe_topk() -> int:
    """Resolve `COASTLINE_PREFILL_MOE_TOPK` (`0` = exact top-8; `1..7` = prefill-only top-K)."""
    raw = os.environ.get("COASTLINE_PREFILL_MOE_TOPK")
    if raw is None:
        return 0
    norm = raw.strip().lower()
    if norm in ("", "auto", "0", "false", "no", "off"):
        return 0
    try:
        k = int(norm)
    except ValueError as exc:
        raise ValueError(
            f"Invalid COASTLINE_PREFILL_MOE_TOPK={raw!r}; expected 0 (exact top-8) or integer in 1..8."
        ) from exc
    if k == 0 or k == 8:
        return 0
    if 1 <= k <= 7:
        return k
    raise ValueError(
        f"Invalid COASTLINE_PREFILL_MOE_TOPK={raw!r}; expected 0 (exact top-8) or integer in 1..8."
    )


@functools.lru_cache(maxsize=None)
def _get_inkling_moe_count_sort_kernel(n_experts: int, top_k: int = 8):
    """1-TG (256 threads) deterministic stable counting sort for MoE routing assignments.

    Replaces 4 GPU launches (including two O(N log N) `mx.argsort` sorts) with 1 single launch
    returning `(sorted_e [N] u32, tok_idx [N] u32, inv_order [N] u32)`.
    """
    e = int(n_experts)
    k_val = int(top_k)
    tok_div_expr = "idx >> 3" if k_val == 8 else f"idx / {k_val}u"
    src = f"""
        constexpr uint E = {e}u;
        constexpr uint TPG = 256u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint n = uint(flat_e_shape[0]);

        threadgroup atomic_uint total[E + 1u];
        threadgroup atomic_uint cur[E + 1u];
        threadgroup uint keys[TPG];

        for (uint b = tid; b <= E; b += TPG) {{
            atomic_store_explicit(&total[b], 0u, memory_order_relaxed);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 1: histogram counts over all N routing slots
        for (uint i = tid; i < n; i += TPG) {{
            const uint key = metal::min(uint(flat_e[i]), E);
            atomic_fetch_add_explicit(&total[key], 1u, memory_order_relaxed);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: exclusive prefix sum over 0..E
        for (uint b = tid; b <= E; b += TPG) {{
            uint s = 0u;
            for (uint k = 0u; k < b; ++k) {{
                s += atomic_load_explicit(&total[k], memory_order_relaxed);
            }}
            atomic_store_explicit(&cur[b], s, memory_order_relaxed);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 3: deterministic stable chunk-of-256 scatter
        for (uint chunk = 0u; chunk < n; chunk += TPG) {{
            const uint idx = chunk + tid;
            const bool valid = idx < n;
            const uint raw_e = valid ? uint(flat_e[idx]) : 0u;
            const uint my_key = valid ? metal::min(raw_e, E) : (E + 1u);
            keys[tid] = my_key;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid) {{
                uint pos = atomic_load_explicit(&cur[my_key], memory_order_relaxed);
                for (uint t = 0u; t < tid; ++t) {{
                    pos += (keys[t] == my_key) ? 1u : 0u;
                }}
                sorted_e[pos] = raw_e;
                tok_idx[pos] = {tok_div_expr};
                inv_order[idx] = pos;
            }}
            if (chunk + TPG < n) {{
                threadgroup_barrier(mem_flags::mem_threadgroup);
                atomic_fetch_add_explicit(&cur[my_key], 1u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
    """
    kname = f"coastline_inkling_moe_count_sort_e{e}" if k_val == 8 else f"coastline_inkling_moe_count_sort_e{e}_k{k_val}"
    return mx.fast.metal_kernel(
        name=kname,
        input_names=["flat_e"],
        output_names=["sorted_e", "tok_idx", "inv_order"],
        source=src,
        ensure_row_contiguous=True,
    )


def inkling_moe_count_sort(
    flat_e: mx.array,
    n_experts: int = 128,
    top_k: int = 8,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Single-launch GPU stable counting sort for Inkling top-K (default 8) MoE routing.

    Args:
        flat_e: `[N]` (or `[T, top_k]`) expert indices (`N = T * top_k <= 16384`, values in `0..n_experts-1`).
        n_experts: Number of routed experts (`1 <= n_experts <= 256`, default `128`).
        top_k: Number of experts per token (`1 <= top_k <= 64`, default `8`).

    Returns:
        `(sorted_e [N] u32, tok_idx [N] u32, inv_order [N] u32)` matching stable `mx.argsort(flat_e)`:
        `sorted_e = flat_e[order]`, `tok_idx = order // top_k`, `inv_order = mx.argsort(order)`.
    """
    e = int(n_experts)
    k_val = int(top_k)
    if e < 1 or e > 256:
        raise ValueError(f"inkling_moe_count_sort requires 1 <= n_experts <= 256, got {n_experts}")
    if k_val < 1 or k_val > 64:
        raise ValueError(f"inkling_moe_count_sort requires 1 <= top_k <= 64, got {top_k}")
    flat_u32 = flat_e.reshape(-1)
    if flat_u32.dtype != mx.uint32:
        flat_u32 = flat_u32.astype(mx.uint32)
    n = int(flat_u32.shape[0])
    if n == 0:
        empty = mx.zeros((0,), dtype=mx.uint32)
        return empty, empty, empty
    if n > 16384:
        raise ValueError(f"inkling_moe_count_sort requires N <= 16384, got {n}")
    k = _get_inkling_moe_count_sort_kernel(e, k_val)
    sorted_e, tok_idx, inv_order = k(
        inputs=[flat_u32],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n,), (n,), (n,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
    )
    return sorted_e, tok_idx, inv_order


@dataclass
class CoastlineInkling2Config:
    hidden_size: int = 2304
    num_hidden_layers: int = 24
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    d_rel: int = 16
    rel_extent: int = 1024
    sliding_window_size: int = 1024
    sconv_kernel_size: int = 4
    n_layers_per_attn_res_block: int = 6
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    intermediate_size: int = 1152
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    route_scale: float = 8.0
    rms_norm_eps: float = 1e-6
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    log_scaling_alpha: float = 0.1
    log_scaling_n_floor: int = 8192
    final_logit_softcapping: float = 30.0
    vocab_size: int = 200064
    unpadded_vocab_size: int = 200058
    eos_token_id: int = 200006
    core_start: int = 6
    core_end: int = 18
    num_passes: int = 3
    gate_rank: int = 64
    local_layer_ids: Tuple[int, ...] = (
        0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22
    )
    embed_bpw: float = 2.25

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], embed_bpw: float = 2.25) -> "CoastlineInkling2Config":
        tc = raw.get("text_config", raw)
        lc = tc.get("loop_config", {})
        local_ids = tuple(int(x) for x in tc.get("local_layer_ids", cls.local_layer_ids))
        return cls(
            hidden_size=int(tc.get("hidden_size", 2304)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 24)),
            num_attention_heads=int(tc.get("num_attention_heads", 24)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 8)),
            head_dim=int(tc.get("head_dim", 128)),
            d_rel=int(tc.get("d_rel", 16)),
            rel_extent=int(tc.get("rel_extent", 1024)),
            sliding_window_size=int(tc.get("sliding_window_size", 1024)),
            sconv_kernel_size=int(tc.get("sconv_kernel_size", 4)),
            n_layers_per_attn_res_block=int(tc.get("n_layers_per_attn_res_block", 6)),
            n_routed_experts=int(tc.get("n_routed_experts", 128)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            intermediate_size=int(tc.get("intermediate_size", 1152)),
            mlp_gate_softcap=float(tc.get("mlp_gate_softcap", 4.0)),
            mlp_up_softcap=float(tc.get("mlp_up_softcap", 25.0)),
            route_scale=float(tc.get("route_scale", 8.0)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            qk_l2_clip_threshold=float(tc.get("qk_l2_clip_threshold", 22.627416997969522)),
            rel_l2_clip_threshold=float(tc.get("rel_l2_clip_threshold", 8.0)),
            log_scaling_alpha=float(tc.get("log_scaling_alpha", 0.1)),
            log_scaling_n_floor=int(tc.get("log_scaling_n_floor", 8192)),
            final_logit_softcapping=float(tc.get("final_logit_softcapping", 30.0)),
            vocab_size=200064,
            unpadded_vocab_size=int(tc.get("unpadded_vocab_size", 200058)),
            eos_token_id=int(raw.get("eos_token_id", tc.get("eos_token_id", 200006))),
            core_start=int(lc.get("core_start", tc.get("loop_layer_index_start", 6))),
            core_end=int(lc.get("core_end", tc.get("loop_layer_index_end", 18))),
            num_passes=int(lc.get("num_passes", tc.get("loop_num_passes", 3))),
            gate_rank=int(lc.get("gate_rank", tc.get("loop_gate_rank", 64))),
            local_layer_ids=local_ids,
            embed_bpw=float(embed_bpw),
        )

    @property
    def num_visits(self) -> int:
        return self.num_hidden_layers + (self.num_passes - 1) * (self.core_end - self.core_start)

    def is_sliding(self, layer_idx: int) -> bool:
        return layer_idx in self.local_layer_ids

    def visit_schedule(self) -> List[Tuple[int, int, int]]:
        """Returns list of `(visit_idx, layer_idx, pass_id)` for all 48 visits."""
        sched: List[Tuple[int, int, int]] = []
        for l in range(self.core_start):
            sched.append((len(sched), l, 0))
        for p in range(self.num_passes):
            for l in range(self.core_start, self.core_end):
                sched.append((len(sched), l, p))
        for l in range(self.core_end, self.num_hidden_layers):
            sched.append((len(sched), l, 0))
        return sched


# ---------------------------------------------------------------------------
# 48-Visit KV & Short-Conv Cache with Exact O(1) Speculative Rollback
# ---------------------------------------------------------------------------


def _functional_slice_set(buf: mx.array, start: int, end: int, val: mx.array) -> mx.array:
    """Return a NEW `mx.array` descriptor with `buf[start:end] = val` without mutating `buf`.

    Prevents MLX indexed-assignment descriptor aliasing against saved cache snapshots.
    """
    out = mx.array(buf)
    out[start:end] = val
    return out


class VisitKVCache:
    """Per-visit KV cache: fixed `[1024, 8, 128]` FP16 ring (local) or dynamic `[cap, 8, 128]` FP16 (global)."""

    STEP = 512

    def __init__(self, is_ring: bool, window: int = 1024, n_kv: int = 8, head_dim: int = 128):
        self.is_ring = bool(is_ring)
        self.window = int(window)
        self.n_kv = int(n_kv)
        self.head_dim = int(head_dim)
        self.offset: int = 0  # total tokens written so far
        self.ring_ptr: int = 0
        self._verify_active: bool = False
        self._pending_k: Optional[mx.array] = None
        self._pending_v: Optional[mx.array] = None
        if self.is_ring:
            self.k = mx.zeros((self.window, self.n_kv, self.head_dim), dtype=mx.float16)
            self.v = mx.zeros((self.window, self.n_kv, self.head_dim), dtype=mx.float16)
        else:
            self.k = mx.zeros((self.STEP, self.n_kv, self.head_dim), dtype=mx.float16)
            self.v = mx.zeros((self.STEP, self.n_kv, self.head_dim), dtype=mx.float16)

    def stash_verify(self, k_new: mx.array, v_new: mx.array) -> None:
        """Stash provisional `[B, 8, 128]` K/V during virtual-append verify without mutating `self.k`/`self.v`."""
        self._pending_k = k_new if k_new.dtype == mx.float16 else k_new.astype(mx.float16)
        self._pending_v = v_new if v_new.dtype == mx.float16 else v_new.astype(mx.float16)

    def commit_verify_pending(self, n_keep: int) -> None:
        """Commit only the accepted `[:n_keep]` stashed K/V rows to the ring and clear pending verify state."""
        pk, pv = self._pending_k, self._pending_v
        self._pending_k = None
        self._pending_v = None
        self._verify_active = False
        if pk is not None and pv is not None and n_keep > 0:
            self.append(pk[:n_keep], pv[:n_keep])

    def append(self, k_new: mx.array, v_new: mx.array) -> Tuple[int, int, int, int]:
        """Append `[T, 8, 128]` K/V functionally (alias-safe) and return `(n_valid, oldest, q_start_abs, k_start_abs)`."""
        self._verify_active = False
        self._pending_k = None
        self._pending_v = None
        t = int(k_new.shape[0])
        q_start_abs = self.offset
        if t == 0:
            if self.is_ring:
                n_valid = min(self.offset, self.window)
                oldest = self.ring_ptr if self.offset >= self.window else 0
                return n_valid, oldest, q_start_abs, self.offset - n_valid
            return self.offset, 0, q_start_abs, 0
        k16 = k_new if k_new.dtype == mx.float16 else k_new.astype(mx.float16)
        v16 = v_new if v_new.dtype == mx.float16 else v_new.astype(mx.float16)

        if self.is_ring:
            w = self.window
            if t >= w:
                self.k = mx.array(k16[t - w :])
                self.v = mx.array(v16[t - w :])
                self.ring_ptr = 0
                self.offset += t
            else:
                p = self.ring_ptr
                end = p + t
                if end <= w:
                    self.k = _functional_slice_set(self.k, p, end, k16)
                    self.v = _functional_slice_set(self.v, p, end, v16)
                else:
                    first = w - p
                    k_upd = _functional_slice_set(self.k, p, w, k16[:first])
                    self.k = _functional_slice_set(k_upd, 0, t - first, k16[first:])
                    v_upd = _functional_slice_set(self.v, p, w, v16[:first])
                    self.v = _functional_slice_set(v_upd, 0, t - first, v16[first:])
                self.ring_ptr = end & (w - 1)
                self.offset += t
            n_valid = min(self.offset, w)
            oldest = self.ring_ptr if self.offset >= w else 0
            k_start_abs = self.offset - n_valid
            return n_valid, oldest, q_start_abs, k_start_abs

        # Dynamic global cache
        need = self.offset + t
        cap = int(self.k.shape[0])
        if need > cap:
            new_cap = ((need + self.STEP - 1) // self.STEP) * self.STEP
            if self.offset == 0:
                k_base = mx.zeros((new_cap, self.n_kv, self.head_dim), dtype=mx.float16)
                v_base = mx.zeros((new_cap, self.n_kv, self.head_dim), dtype=mx.float16)
            else:
                pad = new_cap - cap
                k_base = mx.concatenate([self.k, mx.zeros((pad, self.n_kv, self.head_dim), dtype=mx.float16)], axis=0)
                v_base = mx.concatenate([self.v, mx.zeros((pad, self.n_kv, self.head_dim), dtype=mx.float16)], axis=0)
        else:
            k_base = self.k
            v_base = self.v
        self.k = _functional_slice_set(k_base, self.offset, need, k16)
        self.v = _functional_slice_set(v_base, self.offset, need, v16)
        self.offset = need
        return self.offset, 0, q_start_abs, 0

    def fetch_chronological(self) -> Tuple[mx.array, mx.array]:
        """Return chronological `[n_valid, 8, 128]` K, V views (used by prefill)."""
        if not self.is_ring:
            return self.k[: self.offset], self.v[: self.offset]
        w = self.window
        if self.offset <= w:
            return self.k[: self.offset], self.v[: self.offset]
        p = self.ring_ptr
        if p == 0:
            return self.k, self.v
        return (
            mx.concatenate([self.k[p:], self.k[:p]], axis=0),
            mx.concatenate([self.v[p:], self.v[:p]], axis=0),
        )


class CoastlineInkling2Cache:
    """Complete 48-visit state container (40 local ring KV + 8 global KV [FP16 or TQ4] + 48x4 short-conv states)."""

    def __init__(self, cfg: CoastlineInkling2Config, *, kv_quant: str = "fp16"):
        self.cfg = cfg
        self.kv_quant = resolve_inkling_kv_quant(kv_quant)
        self.schedule = cfg.visit_schedule()
        self.kv: List[Any] = []
        self.k_conv: List[mx.array] = []
        self.v_conv: List[mx.array] = []
        self.attn_conv: List[mx.array] = []
        self.mlp_conv: List[mx.array] = []
        tq4_cls = None
        if self.kv_quant == "tq4":
            from coastline_mlx.inkling2.kv_tq4 import TQ4VisitKVCache

            tq4_cls = TQ4VisitKVCache
        for _, lid, _ in self.schedule:
            is_ring = cfg.is_sliding(lid)
            if (not is_ring) and tq4_cls is not None:
                self.kv.append(
                    tq4_cls(
                        is_ring=False,
                        window=0,
                        n_kv=cfg.num_key_value_heads,
                        head_dim=cfg.head_dim,
                    )
                )
            else:
                self.kv.append(
                    VisitKVCache(
                        is_ring=is_ring,
                        window=cfg.sliding_window_size,
                        n_kv=cfg.num_key_value_heads,
                        head_dim=cfg.head_dim,
                    )
                )
            self.k_conv.append(mx.zeros((3, cfg.num_key_value_heads * cfg.head_dim), dtype=mx.float32))
            self.v_conv.append(mx.zeros((3, cfg.num_key_value_heads * cfg.head_dim), dtype=mx.float32))
            self.attn_conv.append(mx.zeros((3, cfg.hidden_size), dtype=mx.float32))
            self.mlp_conv.append(mx.zeros((3, cfg.hidden_size), dtype=mx.float32))
        self._rollback_snap: Optional[Dict[str, Any]] = None

    @property
    def offset(self) -> int:
        return self.kv[0].offset

    @property
    def state(self) -> List[mx.array]:
        arrs: List[mx.array] = []
        for kv in self.kv:
            if hasattr(kv, "state"):
                arrs.extend(kv.state)
            else:
                arrs.append(kv.k)
                arrs.append(kv.v)
        arrs.extend(self.k_conv)
        arrs.extend(self.v_conv)
        arrs.extend(self.attn_conv)
        arrs.extend(self.mlp_conv)
        return arrs

    def begin_verify_snapshot(self, batch_size: int) -> None:
        """Prepare O(1) rollback state before a B-token (1 <= B <= 7) speculative verify pass."""
        if not (1 <= int(batch_size) <= 7):
            raise ValueError(
                f"Speculative verify batch_size must be in 1..7 (got {batch_size}); "
                "T > 7 enters the prefill path without convolution rollback history."
            )
        use_virtual_ring = resolve_inkling_opt_flag("COASTLINE_INKLING_VIRTUAL_RING_ATTN", default_on_g13=True)
        ring_backups: Dict[int, Tuple[int, mx.array, mx.array]] = {}
        if use_virtual_ring:
            # Virtual-append verify: local rings stay completely unmodified during forward;
            # only accepted `k_new[:n_keep], v_new[:n_keep]` are appended in `commit_verify`.
            for kv in self.kv:
                if kv.is_ring:
                    kv._verify_active = True
                    kv._pending_k = None
                    kv._pending_v = None
        else:
            for vi, kv in enumerate(self.kv):
                if kv.is_ring and (kv.offset + batch_size > kv.window):
                    # Save only the B overwritten slots (tiny: <= 7 slots!)
                    w = kv.window
                    p = kv.ring_ptr
                    end = p + batch_size
                    if end <= w:
                        bk = mx.array(kv.k[p:end])
                        bv = mx.array(kv.v[p:end])
                    else:
                        first = w - p
                        bk = mx.concatenate([kv.k[p:w], kv.k[: batch_size - first]], axis=0)
                        bv = mx.concatenate([kv.v[p:w], kv.v[: batch_size - first]], axis=0)
                    ring_backups[vi] = (p, bk, bv)
        self._rollback_snap = {
            "batch_size": int(batch_size),
            "virtual_ring": bool(use_virtual_ring),
            "prev_offsets": [kv.offset for kv in self.kv],
            "prev_ptrs": [kv.ring_ptr for kv in self.kv],
            "ring_backups": ring_backups,
            # Per-visit conv histories `[3 + B, C]` populated during forward when snapshot is active
            "k_hist": [None] * len(self.kv),
            "v_hist": [None] * len(self.kv),
            "attn_hist": [None] * len(self.kv),
            "mlp_hist": [None] * len(self.kv),
        }

    def commit_verify(self, n_keep: int) -> None:
        """Commit the first `n_keep` (0 <= n_keep <= B) verified tokens and roll back the rest in O(1)."""
        snap = self._rollback_snap
        self._rollback_snap = None
        if snap is None:
            return
        b = snap["batch_size"]
        keep = int(n_keep)
        if not (0 <= keep <= b):
            raise ValueError(f"commit_verify requires 0 <= n_keep <= {b}, got {n_keep}")
        virtual_ring = bool(snap.get("virtual_ring", False))
        if (not virtual_ring) and keep == b:
            return
        w = self.cfg.sliding_window_size
        ring_backups = snap["ring_backups"]
        for vi, kv in enumerate(self.kv):
            prev_off = snap["prev_offsets"][vi]
            prev_ptr = snap["prev_ptrs"][vi]
            if virtual_ring and kv.is_ring:
                kv.offset = prev_off
                kv.ring_ptr = prev_ptr
                kv.commit_verify_pending(keep)
            elif keep != b:
                kv.offset = prev_off + keep
                if kv.is_ring:
                    kv.ring_ptr = (prev_ptr + keep) & (w - 1)
                    if vi in ring_backups:
                        p0, bk, bv = ring_backups[vi]
                        # Restore slots [keep .. b-1] functionally without aliasing saved snapshots
                        k_cur, v_cur = kv.k, kv.v
                        for r in range(keep, b):
                            slot = (p0 + r) & (w - 1)
                            k_cur = _functional_slice_set(k_cur, slot, slot + 1, bk[r : r + 1])
                            v_cur = _functional_slice_set(v_cur, slot, slot + 1, bv[r : r + 1])
                        kv.k = k_cur
                        kv.v = v_cur
            if keep != b:
                # Exact short-conv rollback: slice [keep : keep + 3] from `[3 + B, C]` history!
                kh = snap["k_hist"][vi]
                vh = snap["v_hist"][vi]
                ah = snap["attn_hist"][vi]
                mh = snap["mlp_hist"][vi]
                if kh is not None:
                    self.k_conv[vi] = kh[keep : keep + 3]
                if vh is not None:
                    self.v_conv[vi] = vh[keep : keep + 3]
                if ah is not None:
                    self.attn_conv[vi] = ah[keep : keep + 3]
                if mh is not None:
                    self.mlp_conv[vi] = mh[keep : keep + 3]


# ---------------------------------------------------------------------------
# Packed Variable-Rate Modules
# ---------------------------------------------------------------------------


class CoastlineVariableLinear:
    """Packed 3.00 bpw dense projection repacked into zero-padding uint4 AoSoA-32."""

    def __init__(
        self,
        bits: mx.array,
        lut: mx.array,
        row_alpha: mx.array,
        out_dim: int,
        in_dim: int,
        out_signs: Optional[mx.array] = None,
        *,
        prepacked_aosoa: bool = False,
    ):
        self.out_dim = int(out_dim)
        self.in_dim = int(in_dim)
        self.bits = bits if prepacked_aosoa else repack_dense_300_u4(bits, self.out_dim, self.in_dim)
        self.lut = lut
        self.row_alpha = row_alpha
        self.out_signs = out_signs

    def unpack_f16(self) -> mx.array:
        """Unpack `[out_dim, in_dim]` FP16 dense weight matrix from `uint4` AoSoA-32."""
        return aosoa_u4_unpack_dense_f16(self.bits, self.lut, self.row_alpha, self.out_dim, self.in_dim)

    def __call__(
        self,
        x_rot: mx.array,
        *,
        softcap_vocab: int = 0,
        cached_w: Optional[mx.array] = None,
    ) -> mx.array:
        if cached_w is not None:
            orig_shape = x_rot.shape
            x2 = x_rot.reshape(-1, self.in_dim)
            out = mx.matmul(x2.astype(mx.float16), cached_w.T).astype(mx.float32)
            if softcap_vocab > 0:
                if softcap_vocab < self.out_dim:
                    idx = mx.arange(self.out_dim, dtype=mx.int32)[None, :]
                    out = mx.where(idx < softcap_vocab, out, mx.array(-float("inf"), dtype=mx.float32))
                out = 30.0 * mx.tanh(out * (1.0 / 30.0))
            return out.reshape(*orig_shape[:-1], self.out_dim)
        return aosoa_u4_dense_gemv(
            x_rot, self.bits, self.lut, self.row_alpha,
            self.out_dim, self.in_dim, softcap_vocab=softcap_vocab,
        )

    def arrays(self) -> List[mx.array]:
        out = [self.bits, self.lut, self.row_alpha]
        if self.out_signs is not None:
            out.append(self.out_signs)
        return out


class CoastlineVariableMoEProj:
    """Contiguous zero-padding 128-expert variable-rate AoSoA-32 arena (0.75-3.00 bpw, 16-way codebook)."""

    def __init__(
        self,
        arena: mx.array,
        offsets: mx.array,
        rates: mx.array,
        cids: mx.array,
        luts: mx.array,
        row_alpha: mx.array,
        pass_row_alpha: Optional[mx.array],
        out_dim: int,
        in_dim: int,
        *,
        prepacked_aosoa: bool = False,
    ):
        self.out_dim = int(out_dim)
        self.in_dim = int(in_dim)
        self.offsets = offsets
        self.rates = rates
        self.arena = arena if prepacked_aosoa else repack_moe_arena_aosoa32(arena, offsets, rates, self.out_dim, self.in_dim)
        self.cids = cids
        self.luts = luts
        self.row_alpha = row_alpha
        self.pass_row_alpha = pass_row_alpha  # [2, E, M] fp16 for Core L6-17, else None

    def _pa(self, pass_id: int) -> Optional[mx.array]:
        if self.pass_row_alpha is not None and pass_id > 0:
            return self.pass_row_alpha[pass_id - 1]
        return None

    def forward_down_b1(self, x_rot: mx.array, indices: mx.array, pass_id: int) -> mx.array:
        return aosoa_moe_down_b1(
            x_rot, self.arena, self.offsets, self.rates, self.cids, self.luts,
            self.row_alpha, indices, pass_alpha=self._pa(pass_id),
        )

    def forward_down_smallb(
        self,
        x_rot: mx.array,
        uniq_exp: mx.array,
        route_offs: mx.array,
        sorted_rt: mx.array,
        b: int,
        pass_id: int,
    ) -> mx.array:
        return aosoa_moe_down_dedup_smallb(
            x_rot, self.arena, self.offsets, self.rates, self.cids, self.luts,
            self.row_alpha, uniq_exp, route_offs, sorted_rt, b,
            pass_alpha=self._pa(pass_id),
        )

    def unpack_selected(self, exp_ids: mx.array, pass_id: int) -> mx.array:
        return aosoa_unpack_moe_selected(
            self.arena, self.offsets, self.rates, self.cids, self.luts,
            self.row_alpha, exp_ids, self.out_dim, self.in_dim, pass_alpha=self._pa(pass_id),
        )

    def unpack_panel(self, exp_ids: mx.array, pass_id: int, row_start: int, row_count: int) -> mx.array:
        return var_moe_unpack_panel_f16(
            self.arena, self.offsets, self.rates, self.cids, self.luts,
            self.row_alpha, exp_ids, self.out_dim, self.in_dim,
            row_start, row_count, pass_alpha=self._pa(pass_id),
        )

    def arrays(self) -> List[mx.array]:
        arrs = [self.arena, self.offsets, self.rates, self.cids, self.luts, self.row_alpha]
        if self.pass_row_alpha is not None:
            arrs.append(self.pass_row_alpha)
        return arrs


# ---------------------------------------------------------------------------
# Helpers for Exact L2 Clip / Log Scale / Prefill Banded Attention
# ---------------------------------------------------------------------------


def _l2_clip(x: mx.array, threshold: float, scale: Optional[mx.array] = None) -> mx.array:
    xf = x.astype(mx.float32)
    if scale is not None:
        xf = xf * scale.astype(mx.float32)
    norm = mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True))
    fac = mx.minimum(threshold / (norm + 1e-6), 1.0)
    return (xf * fac).astype(x.dtype)


def _log_scale(x: mx.array, positions: mx.array, alpha: float, n_floor: int) -> mx.array:
    tau = 1.0 + alpha * mx.log(mx.maximum((positions.astype(mx.float32) + 1.0) / float(n_floor), 1.0))
    return (x.astype(mx.float32) * tau[:, None, None]).astype(x.dtype)


def _prefill_sdpa_with_rel_and_sink(
    q: mx.array,           # [T, 24, 128] bf16
    k_all: mx.array,       # [S, 8, 128] fp16/bf16
    v_all: mx.array,       # [S, 8, 128] fp16/bf16
    rel_logits: mx.array,  # [T, 24, 1024] fp32
    sinks: mx.array,       # [T, 24] fp32
    q_start_abs: int,
    k_start_abs: int,
    is_sliding: bool,
    window: int,
    rel_extent: int,
) -> mx.array:
    """Exact prefill GQA with 1024-band relative position bias and per-query zero-value sink."""
    t = int(q.shape[0])
    s = int(k_all.shape[0])
    dtype = q.dtype

    # Append 1 zero K/V sink slot -> [1, 8, S+1, 128]
    zero_kv = mx.zeros((1, 8, 128), dtype=dtype)
    k_cat = mx.concatenate([k_all.astype(dtype), zero_kv], axis=0).transpose(1, 0, 2)[None, :, :, :]
    v_cat = mx.concatenate([v_all.astype(dtype), zero_kv], axis=0).transpose(1, 0, 2)[None, :, :, :]

    # Process in query chunks of 128 to bound mask RAM (<= 24 * 128 * S * 4 B)
    chunk_sz = 128
    outs: List[mx.array] = []
    k_pos = mx.arange(k_start_abs, k_start_abs + s, dtype=mx.int32)[None, :]  # [1, S]
    for q0 in range(0, t, chunk_sz):
        q1 = min(t, q0 + chunk_sz)
        qc = q1 - q0
        q_pos = mx.arange(q_start_abs + q0, q_start_abs + q1, dtype=mx.int32)[:, None]  # [qc, 1]
        dist = q_pos - k_pos  # [qc, S]

        # Banded relative position bias
        dist_clamped = mx.clip(dist, 0, rel_extent - 1)  # [qc, S]
        # rel_logits[q0:q1]: [qc, 24, 1024] -> transpose [24, qc, 1024]
        rl = rel_logits[q0:q1].transpose(1, 0, 2)  # [24, qc, 1024]
        idx = mx.broadcast_to(dist_clamped[None, :, :], (24, qc, s))
        bias = mx.take_along_axis(rl, idx, axis=-1)
        in_band = (dist >= 0) & (dist < rel_extent)
        bias = mx.where(in_band[None, :, :], bias, 0.0)

        # Causal + sliding mask
        if is_sliding:
            valid = (dist >= 0) & (dist < window)
        else:
            valid = dist >= 0
        mask = mx.where(valid[None, :, :], bias, mx.array(-1e9, dtype=mx.float32))
        sink_col = sinks[q0:q1].transpose(1, 0)[:, :, None]  # [24, qc, 1]
        mask_full = mx.concatenate([mask, sink_col], axis=-1)[None, :, :, :].astype(dtype)

        q_c = q[q0:q1].transpose(1, 0, 2)[None, :, :, :]  # [1, 24, qc, 128]
        o_c = mx.fast.scaled_dot_product_attention(q_c, k_cat, v_cat, scale=128.0 ** -0.5, mask=mask_full)
        outs.append(o_c[0].transpose(1, 0, 2).reshape(qc, 3072))
    return mx.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]


# ---------------------------------------------------------------------------
# 24-Layer / 48-Visit Inkling-2-Mini Layer & Model
# ---------------------------------------------------------------------------


class CoastlineInkling2Layer:
    def __init__(self, layer_idx: int, cfg: CoastlineInkling2Config, tensors: Dict[str, mx.array], raw_rates: Dict[str, np.ndarray]):
        self.layer_idx = int(layer_idx)
        self.cfg = cfg
        self.is_sliding = cfg.is_sliding(layer_idx)
        self.is_core = cfg.core_start <= layer_idx < cfg.core_end
        self.is_block_boundary = (layer_idx % cfg.n_layers_per_attn_res_block) == 0

        sd = layer_basis_seeds(layer_idx)
        H, I, Q_DIM, KV_DIM = cfg.hidden_size, cfg.intermediate_size, 3072, 1024

        # Basis signs & permutations
        self.attn_perm = tensors[f"attn.{layer_idx}.perm"].astype(mx.int16)
        self.moe_perm = tensors[f"moe.{layer_idx}.perm"].astype(mx.int16)
        self.attn_in_signs = sign_vector_mx(H, sd["attn_in"])
        self.moe_in_signs = sign_vector_mx(H, sd["moe_in"])
        self.moe_mid_signs = sign_vector_mx(I, sd["moe_mid"])
        self.moe_out_signs = sign_vector_mx(H, sd["moe_out"])
        self.q_out_signs = sign_vector_mx(Q_DIM, sd["q_out"])
        self.g_out_signs = sign_vector_mx(Q_DIM, sd["g_out"])
        self.k_out_signs = sign_vector_mx(KV_DIM, sd["k_out"])
        self.v_out_signs = sign_vector_mx(KV_DIM, sd["v_out"])
        self.o_in_signs = sign_vector_mx(Q_DIM, sd["o_in"])
        self.o_out_signs = sign_vector_mx(H, sd["o_out"])

        # Dense 3.00 bpw GQA projections (pop raw bits to avoid transient RAM doubling)
        self.q_proj = CoastlineVariableLinear(
            tensors.pop(f"attn.{layer_idx}.q.bits"), tensors[f"attn.{layer_idx}.q.lut"],
            tensors[f"attn.{layer_idx}.q.row_alpha"], Q_DIM, H, self.q_out_signs,
        )
        self.g_proj = CoastlineVariableLinear(
            tensors.pop(f"attn.{layer_idx}.g.bits"), tensors[f"attn.{layer_idx}.g.lut"],
            tensors[f"attn.{layer_idx}.g.row_alpha"], Q_DIM, H, self.g_out_signs,
        )
        self.k_proj = CoastlineVariableLinear(
            tensors.pop(f"attn.{layer_idx}.k.bits"), tensors[f"attn.{layer_idx}.k.lut"],
            tensors[f"attn.{layer_idx}.k.row_alpha"], KV_DIM, H, self.k_out_signs,
        )
        self.v_proj = CoastlineVariableLinear(
            tensors.pop(f"attn.{layer_idx}.v.bits"), tensors[f"attn.{layer_idx}.v.lut"],
            tensors[f"attn.{layer_idx}.v.row_alpha"], KV_DIM, H, self.v_out_signs,
        )
        self.o_proj = CoastlineVariableLinear(
            tensors.pop(f"attn.{layer_idx}.o.bits"), tensors[f"attn.{layer_idx}.o.lut"],
            tensors[f"attn.{layer_idx}.o.row_alpha"], H, Q_DIM, self.o_out_signs,
        )

        # MoE variable-rate arenas (0 B padding!)
        for nm, (mo, ni) in (("gate", (I, H)), ("up", (I, H)), ("down", (H, I))):
            offs_np, rids_np, tot_b = build_expert_arena_index(raw_rates[nm], mo, ni)
            arena = tensors.pop(f"moe.{layer_idx}.{nm}.bits")
            assert int(arena.size) == tot_b, f"L{layer_idx}.{nm}: arena {arena.size} != {tot_b}"
            pa_key = f"moe.{layer_idx}.{nm}.pass_row_alpha"
            pa = tensors.get(pa_key, None)
            setattr(
                self,
                f"moe_{nm}",
                CoastlineVariableMoEProj(
                    arena=arena,
                    offsets=mx.array(offs_np, dtype=mx.uint32),
                    rates=mx.array(rids_np, dtype=mx.uint8),
                    cids=tensors[f"moe.{layer_idx}.{nm}.cid"].astype(mx.uint8),
                    luts=tensors[f"moe.{layer_idx}.{nm}.lut"],
                    row_alpha=tensors[f"moe.{layer_idx}.{nm}.row_alpha"],
                    pass_row_alpha=pa,
                    out_dim=mo,
                    in_dim=ni,
                ),
            )

        # Protected structural tensors
        p = f"p.model.layers.{layer_idx}."
        aq = tensors.get(p + "attention_input.query", None)
        self.attention_input_query = aq.astype(mx.float32) if aq is not None else None
        self.mlp_input_query = tensors[p + "mlp_input.query"].astype(mx.float32)
        if self.is_sliding:
            self.input_layernorm_w = tensors[p + "input_layernorm.weight"].astype(mx.bfloat16)
            self.q_norm_w = self.k_norm_w = self.v_norm_w = self.input_layernorm_w
            self.qkv_norm_w = self.input_layernorm_w
        else:
            self.input_layernorm_w = None
            self.q_norm_w = tensors[p + "q_input_layernorm.weight"].astype(mx.bfloat16)
            self.k_norm_w = tensors[p + "k_input_layernorm.weight"].astype(mx.bfloat16)
            self.v_norm_w = tensors[p + "v_input_layernorm.weight"].astype(mx.bfloat16)
            self.qkv_norm_w = mx.stack([self.q_norm_w, self.k_norm_w, self.v_norm_w], axis=0)
        self.post_attention_layernorm_w = tensors[p + "post_attention_layernorm.weight"].astype(mx.bfloat16)

        # Attention metadata & short-convs (zero-bloat stacked rel_sink_w [408, 2304] + transposed rel_proj_t [1024, 16])
        self.q_scale = tensors[p + "self_attn.q_proj.norm.scale"].astype(mx.float32)
        self.q_scale_flat = self.q_scale.reshape(3072)
        rel_lin_w = tensors.pop(p + "self_attn.relative_position_bias.linear.weight").astype(mx.bfloat16)
        sink_w = tensors.pop(p + "self_attn.sink_proj.weight").astype(mx.bfloat16)
        self.rel_sink_w = mx.concatenate([rel_lin_w, sink_w], axis=0)  # [408, 2304] bf16
        self.rel_scale = tensors[p + "self_attn.relative_position_bias.norm.scale"].astype(mx.float32).reshape(24, 16)
        self.rel_proj_t = mx.contiguous(tensors.pop(p + "self_attn.relative_position_bias.proj").astype(mx.float32).T)  # [1024, 16] fp32

        if self.is_sliding:
            self.k_sconv_w = tensors[p + "self_attn.k_proj.sconv.conv1d.weight"].reshape(KV_DIM, 4).astype(mx.float32)
            self.v_sconv_w = tensors[p + "self_attn.v_proj.sconv.conv1d.weight"].reshape(KV_DIM, 4).astype(mx.float32)
            self.k_sconv_w_flat = self.k_sconv_w.reshape(-1)
            self.v_sconv_w_flat = self.v_sconv_w.reshape(-1)
            self.k_sconv_wproj = self.v_sconv_wproj = None
        else:
            self.k_sconv_w = tensors[p + "self_attn.k_proj.sconv.static_weight"].astype(mx.float32)
            self.k_sconv_w_flat = self.k_sconv_w.reshape(-1)
            self.k_sconv_wproj = tensors[p + "self_attn.k_proj.sconv.weight_proj.weight"].astype(mx.bfloat16).reshape(32, 2304)
            self.v_sconv_w = tensors[p + "self_attn.v_proj.sconv.static_weight"].astype(mx.float32)
            self.v_sconv_w_flat = self.v_sconv_w.reshape(-1)
            self.v_sconv_wproj = tensors[p + "self_attn.v_proj.sconv.weight_proj.weight"].astype(mx.bfloat16).reshape(32, 2304)

        self.post_attn_conv_w = tensors[p + "post_attention_convolution.conv1d.weight"].reshape(H, 4).astype(mx.float32)
        self.post_mlp_conv_w = tensors[p + "post_mlp_convolution.conv1d.weight"].reshape(H, 4).astype(mx.float32)

        # Router
        self.router_w = tensors[p + "mlp.gate.weight"].astype(mx.bfloat16)
        self.router_b = tensors[p + "mlp.gate.e_score_correction_bias"].astype(mx.float32)
        self._router_w_t: Optional[mx.array] = None
        self._router_w_src: Optional[mx.array] = None
        self._all_experts = mx.arange(cfg.n_routed_experts, dtype=mx.uint32)
        self._low_mem_prefill = _phys_mem_gib() < 20.0
        self._prefill_dense_cache: Optional[Dict[str, mx.array]] = None

        # Core rank-64 MessageGates (L6-17): stacked for 40-core row-parallel execution (0 B bloat!)
        if self.is_core:
            downs, fgs = [], []
            for gn in ("q", "k", "v"):
                downs.append(tensors.pop(p + f"{gn}_message_gate.down_proj.weight").astype(mx.bfloat16))
                fw = tensors.pop(p + f"{gn}_message_gate.forget_gate_proj.weight").astype(mx.bfloat16)
                gw = tensors.pop(p + f"{gn}_message_gate.message_gate_proj.weight").astype(mx.bfloat16)
                fgs.append(mx.concatenate([fw, gw], axis=-1))  # [2304, 128]
            self.attn_mg_down_3 = mx.concatenate(downs, axis=0)  # [192, 4608] bf16
            self.attn_mg_fg_3 = mx.stack(fgs, axis=0)            # [3, 2304, 128] bf16
            self.mlp_mg_down = tensors.pop(p + "mlp_message_gate.down_proj.weight").astype(mx.bfloat16)
            m_fw = tensors.pop(p + "mlp_message_gate.forget_gate_proj.weight").astype(mx.bfloat16)
            m_gw = tensors.pop(p + "mlp_message_gate.message_gate_proj.weight").astype(mx.bfloat16)
            self.mlp_mg_fg = mx.concatenate([m_fw, m_gw], axis=-1)[None, :, :]  # [1, 2304, 128] bf16

    def arrays(self) -> List[mx.array]:
        arrs: List[mx.array] = [
            self.attn_perm, self.moe_perm,
            self.attn_in_signs, self.moe_in_signs, self.moe_mid_signs, self.moe_out_signs,
            self.q_out_signs, self.g_out_signs, self.k_out_signs, self.v_out_signs,
            self.o_in_signs, self.o_out_signs,
            self.mlp_input_query, self.post_attention_layernorm_w,
            self.q_scale, self.rel_sink_w, self.rel_scale, self.rel_proj_t,
            self.k_sconv_w, self.v_sconv_w, self.post_attn_conv_w, self.post_mlp_conv_w,
            self.router_w, self.router_b, self._all_experts,
        ]
        if self.attention_input_query is not None:
            arrs.append(self.attention_input_query)
        if self.is_sliding:
            arrs.append(self.input_layernorm_w)
        else:
            arrs.extend([self.q_norm_w, self.k_norm_w, self.v_norm_w, self.qkv_norm_w, self.k_sconv_wproj, self.v_sconv_wproj])
        for proj in (self.q_proj, self.g_proj, self.k_proj, self.v_proj, self.o_proj):
            arrs.extend(proj.arrays())
        for mproj in (self.moe_gate, self.moe_up, self.moe_down):
            arrs.extend(mproj.arrays())
        if self.is_core:
            arrs.extend([self.attn_mg_down_3, self.attn_mg_fg_3, self.mlp_mg_down, self.mlp_mg_fg])
        return arrs

    def _get_router_w_t(self) -> Optional[mx.array]:
        """Lazily cache transposed `[2304, 128]` BF16 router weight when `COASTLINE_INKLING_ROUTER_T=1` (opt-in; regresses -8% on G13)."""
        if not _resolve_bool_env("COASTLINE_INKLING_ROUTER_T", default=False):
            return None
        rw_t = getattr(self, "_router_w_t", None)
        if rw_t is None or getattr(self, "_router_w_src", None) is not self.router_w:
            rw_t = mx.contiguous(self.router_w.T)
            self._router_w_t = rw_t
            self._router_w_src = self.router_w
        return rw_t

    def _run_moe_prefill_impl(
        self,
        m_raw: mx.array,     # [T, 2304] bf16
        m_mix: mx.array,     # [T, 2304] fp32
        pass_id: int,
        *,
        low_mem: Optional[bool] = None,
        force_exact_topk: bool = False,
        return_fused_bf16: bool = False,
    ) -> Tuple[mx.array, mx.array]:
        """Shared `T > 7` MoE prefill engine supporting panelized FP16 unpack & FP16-input fused epilogues."""
        t = int(m_raw.shape[0])
        use_low_mem = self._low_mem_prefill if low_mem is None else bool(low_mem)

        idx, rw = fused_sigmoid_topk8_router(
            m_raw, self.router_w, self.router_b, gate_w_t=self._get_router_w_t(),
        )

        # Opt-in prefill-only MoE top-K reduction (preserves exact top-8 total routing weight mass).
        prefill_topk = 0 if force_exact_topk else resolve_prefill_moe_topk()
        k_route = prefill_topk if (1 <= prefill_topk < 8) else 8
        if k_route < 8:
            sum_8 = mx.sum(rw, axis=-1, keepdims=True)
            idx = idx[:, :k_route]
            rw_k = rw[:, :k_route]
            sum_k = mx.sum(rw_k, axis=-1, keepdims=True)
            rw = rw_k * (sum_8 / mx.maximum(sum_k, mx.array(1e-20, dtype=mx.float32)))

        # Opt-in fused grouped variable-rate AoSoA-32 MoE MMA (zero [128, M, N] FP16 unpack, zero CPU sync!)
        if resolve_inkling_opt_flag("COASTLINE_INKLING_FUSED_MOE_MMA", default_on_g13=False):
            flat_e = idx.reshape(-1)
            n_slots = int(flat_e.shape[0])
            if (
                _resolve_bool_env("COASTLINE_INKLING_COUNT_SORT", default=False)
                and n_slots <= 16384
                and self.cfg.n_routed_experts <= 256
            ):
                sorted_e, tok_idx, inv_order = inkling_moe_count_sort(
                    flat_e, n_experts=self.cfg.n_routed_experts, top_k=k_route
                )
            else:
                order = mx.argsort(flat_e)
                sorted_e = flat_e[order].astype(mx.uint32)
                inv_order = mx.argsort(order).astype(mx.uint32)
                tok_idx = order // k_route
            expert_offsets = build_moe_csr_offsets_gpu(sorted_e, n_experts=self.cfg.n_routed_experts)
            all_e = self._all_experts
            xs_h = m_mix.astype(mx.float16)[tok_idx]
            gc = var_moe_prefill_mma(
                xs_h, expert_offsets, all_e,
                self.moe_gate.arena, self.moe_gate.offsets, self.moe_gate.rates,
                self.moe_gate.cids, self.moe_gate.luts, self.moe_gate.row_alpha,
                m=self.moe_gate.out_dim, n=self.moe_gate.in_dim,
                pass_alpha=self.moe_gate._pa(pass_id),
            )
            uc = var_moe_prefill_mma(
                xs_h, expert_offsets, all_e,
                self.moe_up.arena, self.moe_up.offsets, self.moe_up.rates,
                self.moe_up.cids, self.moe_up.luts, self.moe_up.row_alpha,
                m=self.moe_up.out_dim, n=self.moe_up.in_dim,
                pass_alpha=self.moe_up._pa(pass_id),
            )
            del xs_h
            mid = fused_inv1152_swiglu_fwd1152(gc, uc, self.moe_mid_signs, out_dtype=mx.float16)
            del gc, uc
            dc = var_moe_prefill_mma(
                mid, expert_offsets, all_e,
                self.moe_down.arena, self.moe_down.offsets, self.moe_down.rates,
                self.moe_down.cids, self.moe_down.luts, self.moe_down.row_alpha,
                m=self.moe_down.out_dim, n=self.moe_down.in_dim,
                pass_alpha=self.moe_down._pa(pass_id),
            )
            del mid
            if return_fused_bf16:
                moe_out = fused_topk_inv2304(dc, rw, self.moe_out_signs, inv_order=inv_order)
                del dc
                return moe_out, rw
            return dc[inv_order].reshape(t, k_route, self.cfg.hidden_size), rw

        g13_prefill = resolve_inkling_opt_flag("COASTLINE_INKLING_G13_PREFILL")
        # Long Prefill (T >= 384): 100% GPU-side zero-sync 128-expert MoE!
        # With `COASTLINE_INKLING_MOE_PANELS` (default 192 combined Gate+Up / 768 Down = 226.5 MB),
        # each panel is evaluated before unpacking the next so MLX reuses ONE 226.5 MB Metal buffer
        # across all Gate+Up and Down panels instead of holding 2,038 MB of expanded experts!
        if g13_prefill and t >= 384:
            flat_e = idx.reshape(-1)
            n_slots = int(flat_e.shape[0])
            if (
                _resolve_bool_env("COASTLINE_INKLING_COUNT_SORT", default=False)
                and n_slots <= 16384
                and self.cfg.n_routed_experts <= 256
            ):
                sorted_e, tok_idx, inv_order = inkling_moe_count_sort(
                    flat_e, n_experts=self.cfg.n_routed_experts, top_k=k_route
                )
            else:
                order = mx.argsort(flat_e)
                sorted_e = flat_e[order].astype(mx.uint32)
                inv_order = mx.argsort(order).astype(mx.uint32)
                tok_idx = order // k_route
            xs = m_mix.astype(mx.float16)[tok_idx][:, None, :]
            all_e = self._all_experts
            gu_panel_rows, down_panel_rows, combined_gu = resolve_inkling_moe_panels()

            if gu_panel_rows > 0:
                g_dim = self.moe_gate.out_dim
                g_in_dim = self.moe_gate.in_dim
                d_dim = self.moe_down.out_dim
                g_pa = self.moe_gate._pa(pass_id)
                u_pa = self.moe_up._pa(pass_id)
                gc_parts: List[mx.array] = []
                uc_parts: List[mx.array] = []
                if combined_gu:
                    for p_idx, r0 in enumerate(range(0, g_dim, gu_panel_rows)):
                        rc = min(gu_panel_rows, g_dim - r0)
                        w_gu = var_moe_unpack_gate_up_panel_f16(
                            self.moe_gate.arena, self.moe_gate.offsets, self.moe_gate.rates,
                            self.moe_gate.cids, self.moe_gate.luts, self.moe_gate.row_alpha,
                            self.moe_up.arena, self.moe_up.offsets, self.moe_up.rates,
                            self.moe_up.cids, self.moe_up.luts, self.moe_up.row_alpha,
                            all_e, g_dim, g_in_dim, r0, rc,
                            g_pa=g_pa, u_pa=u_pa,
                        )
                        gu_p = mx.gather_mm(
                            xs, w_gu.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True
                        )[:, 0, :]
                        del w_gu
                        if p_idx == 0:
                            mx.eval(gu_p, xs, sorted_e, inv_order, rw)
                        else:
                            mx.eval(gu_p)
                        gc_parts.append(gu_p[:, :rc])
                        uc_parts.append(gu_p[:, rc:])
                        del gu_p
                else:
                    for p_idx, r0 in enumerate(range(0, g_dim, gu_panel_rows)):
                        rc = min(gu_panel_rows, g_dim - r0)
                        wg_p = self.moe_gate.unpack_panel(all_e, pass_id, r0, rc)
                        gc_p = mx.gather_mm(
                            xs, wg_p.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True
                        )[:, 0, :]
                        del wg_p
                        if p_idx == 0:
                            mx.eval(gc_p, xs, sorted_e, inv_order, rw)
                        else:
                            mx.eval(gc_p)
                        gc_parts.append(gc_p)
                        wu_p = self.moe_up.unpack_panel(all_e, pass_id, r0, rc)
                        uc_p = mx.gather_mm(
                            xs, wu_p.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True
                        )[:, 0, :]
                        del wu_p
                        mx.eval(uc_p)
                        uc_parts.append(uc_p)
                del xs
                gc_f16 = mx.concatenate(gc_parts, axis=-1) if len(gc_parts) > 1 else gc_parts[0]
                uc_f16 = mx.concatenate(uc_parts, axis=-1) if len(uc_parts) > 1 else uc_parts[0]
                del gc_parts, uc_parts
                mid = fused_inv1152_swiglu_fwd1152(
                    gc_f16, uc_f16, self.moe_mid_signs, out_dtype=mx.float16
                )[:, None, :]
                del gc_f16, uc_f16
                mx.eval(mid)

                dc_parts: List[mx.array] = []
                for r0 in range(0, d_dim, down_panel_rows):
                    rc = min(down_panel_rows, d_dim - r0)
                    wd_p = self.moe_down.unpack_panel(all_e, pass_id, r0, rc)
                    dc_p = mx.gather_mm(
                        mid, wd_p.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True
                    )[:, 0, :]
                    del wd_p
                    mx.eval(dc_p)
                    dc_parts.append(dc_p)
                del mid
                dc_f16 = mx.concatenate(dc_parts, axis=-1) if len(dc_parts) > 1 else dc_parts[0]
                del dc_parts
            else:
                wg = self.moe_gate.unpack_selected(all_e, pass_id)
                gc_f16 = mx.gather_mm(
                    xs, wg.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True
                )[:, 0, :]
                del wg
                if use_low_mem:
                    mx.eval(gc_f16)
                wu = self.moe_up.unpack_selected(all_e, pass_id)
                uc_f16 = mx.gather_mm(
                    xs, wu.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True
                )[:, 0, :]
                del wu, xs
                mid = fused_inv1152_swiglu_fwd1152(
                    gc_f16, uc_f16, self.moe_mid_signs, out_dtype=mx.float16
                )[:, None, :]
                del gc_f16, uc_f16
                if use_low_mem:
                    mx.eval(mid)
                wd = self.moe_down.unpack_selected(all_e, pass_id)
                dc_f16 = mx.gather_mm(
                    mid, wd.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True
                )[:, 0, :]
                del wd, mid

            if return_fused_bf16:
                moe_out = fused_topk_inv2304(dc_f16, rw, self.moe_out_signs, inv_order=inv_order)
                del dc_f16
                return moe_out, rw
            return dc_f16[inv_order].astype(mx.float32).reshape(t, k_route, self.cfg.hidden_size), rw

        # Short/Medium Prefill (8 <= T < 384): direct AoSoA-32 simdgroup_half8x8 MoE (T <= 44)
        # or chunked unpack + gather_mm (45 <= T < 384).
        flat_e = np.array(idx.reshape(-1), dtype=np.int32)
        order = np.argsort(flat_e, kind="stable")
        sorted_e = flat_e[order]
        uniq_e_np, inv_u = np.unique(sorted_e, return_inverse=True)
        n_u = int(uniq_e_np.shape[0])

        counts_u = np.bincount(inv_u, minlength=n_u)
        offs_u = np.zeros(n_u + 1, dtype=np.int64)
        np.cumsum(counts_u, out=offs_u[1:])

        if g13_prefill and t <= 44:
            order_u32 = order.astype(np.uint32)
            sorted_tok_mx = mx.array(order_u32 // np.uint32(k_route), dtype=mx.uint32)
            sorted_rt_mx = mx.array(order_u32, dtype=mx.uint32)
            exp_ids_mx = mx.array(uniq_e_np.astype(np.uint32), dtype=mx.uint32)
            exp_offs_mx = mx.array(offs_u.astype(np.uint32), dtype=mx.uint32)
            max_tok = int(counts_u.max())
            x_h = m_mix.astype(mx.float16)
            g_s, u_s = aosoa_moe_gate_up_prefill_sgmm(
                x_h,
                self.moe_gate.arena, self.moe_gate.offsets, self.moe_gate.rates,
                self.moe_gate.cids, self.moe_gate.luts, self.moe_gate.row_alpha,
                self.moe_up.arena, self.moe_up.offsets, self.moe_up.rates,
                self.moe_up.cids, self.moe_up.luts, self.moe_up.row_alpha,
                exp_ids_mx, exp_offs_mx, sorted_tok_mx, max_tok,
                g_pa=self.moe_gate._pa(pass_id), u_pa=self.moe_up._pa(pass_id),
            )
            mid_s = fused_inv1152_swiglu_fwd1152(g_s, u_s, self.moe_mid_signs, out_dtype=mx.float16)
            del g_s, u_s
            dn_rot = aosoa_moe_down_prefill_sgmm(
                mid_s,
                self.moe_down.arena, self.moe_down.offsets, self.moe_down.rates,
                self.moe_down.cids, self.moe_down.luts, self.moe_down.row_alpha,
                exp_ids_mx, exp_offs_mx, sorted_rt_mx, t, max_tok,
                pass_alpha=self.moe_down._pa(pass_id),
                top_k=k_route,
            )
            if return_fused_bf16:
                return fused_topk_inv2304(dn_rot, rw, self.moe_out_signs), rw
            return dn_rot, rw

        order_mx = mx.array(order.astype(np.uint32))
        inv_order_mx = mx.array(np.argsort(order).astype(np.uint32))
        tok_mx = order_mx // k_route
        xs = m_mix.astype(mx.float16)[tok_mx][:, None, :]  # [T*K, 1, 2304]

        # Chunk active experts: <=12 (~64 MB) on G13 / low-mem avoids >170 MB Metal heap stalls on T=512
        # and keeps unpacked tiles closer to SLC; stock uses 32.
        chunk_u = 12 if (g13_prefill or use_low_mem) else 32
        dn_parts: List[mx.array] = []

        for u0 in range(0, n_u, chunk_u):
            u1 = min(n_u, u0 + chunk_u)
            r0, r1 = int(offs_u[u0]), int(offs_u[u1])
            e_chunk = mx.array(uniq_e_np[u0:u1].astype(np.uint32))
            local_rhs = mx.array((inv_u[r0:r1] - u0).astype(np.uint32))
            x_c = xs[r0:r1]

            wg = self.moe_gate.unpack_selected(e_chunk, pass_id)
            gc_f16 = mx.gather_mm(x_c, wg.swapaxes(-1, -2), rhs_indices=local_rhs, sorted_indices=True)[:, 0, :]
            del wg
            wu = self.moe_up.unpack_selected(e_chunk, pass_id)
            uc_f16 = mx.gather_mm(x_c, wu.swapaxes(-1, -2), rhs_indices=local_rhs, sorted_indices=True)[:, 0, :]
            del wu
            mid_c = fused_inv1152_swiglu_fwd1152(
                gc_f16, uc_f16, self.moe_mid_signs, out_dtype=mx.float16
            )[:, None, :]
            del gc_f16, uc_f16
            wd = self.moe_down.unpack_selected(e_chunk, pass_id)
            dc_f16 = mx.gather_mm(mid_c, wd.swapaxes(-1, -2), rhs_indices=local_rhs, sorted_indices=True)[:, 0, :]
            del wd, mid_c
            if use_low_mem:
                mx.eval(dc_f16)
            dn_parts.append(dc_f16)

        dn_sorted_f16 = mx.concatenate(dn_parts, axis=0) if len(dn_parts) > 1 else dn_parts[0]
        del dn_parts
        if return_fused_bf16:
            moe_out = fused_topk_inv2304(dn_sorted_f16, rw, self.moe_out_signs, inv_order=inv_order_mx)
            del dn_sorted_f16
            return moe_out, rw
        dn_rot = dn_sorted_f16[inv_order_mx].astype(mx.float32).reshape(t, k_route, self.cfg.hidden_size)
        return dn_rot, rw

    def _run_moe_prefill_to_bf16(
        self,
        m_raw: mx.array,     # [T, 2304] bf16
        m_mix: mx.array,     # [T, 2304] fp32
        pass_id: int,
        *,
        low_mem: Optional[bool] = None,
        force_exact_topk: bool = False,
    ) -> mx.array:
        """Run `T > 7` MoE directly to `[T, 2304] bf16` using FP16 sorted `dc` + in-kernel `inv_order` gather."""
        moe_out, _ = self._run_moe_prefill_impl(
            m_raw,
            m_mix,
            pass_id,
            low_mem=low_mem,
            force_exact_topk=force_exact_topk,
            return_fused_bf16=True,
        )
        return moe_out

    def _run_moe_down_rot(
        self,
        m_raw: mx.array,     # [T, 2304] bf16
        m_mix: mx.array,     # [T, 2304] fp32
        pass_id: int,
        *,
        persistent_80tg: bool = False,
        low_mem: Optional[bool] = None,
        force_exact_topk: bool = False,
    ) -> Tuple[mx.array, mx.array]:
        """Run MoE up to `(dn_rot [T, K, 2304], rw [T, K])` (`K = 8` exact, or `1..7` when prefill top-K opt-in)."""
        t = int(m_raw.shape[0])

        if t == 1:
            idx, rw = fused_router_32tg_topk8_dedup(m_raw, self.router_w, self.router_b, build_dedup=False)
            g_rot, u_rot = aosoa_moe_gate_up_b1(
                m_mix,
                self.moe_gate.arena, self.moe_gate.offsets, self.moe_gate.rates,
                self.moe_gate.cids, self.moe_gate.luts, self.moe_gate.row_alpha,
                self.moe_up.arena, self.moe_up.offsets, self.moe_up.rates,
                self.moe_up.cids, self.moe_up.luts, self.moe_up.row_alpha,
                idx,
                g_pa=self.moe_gate._pa(pass_id), u_pa=self.moe_up._pa(pass_id),
            )
            mid_rot = fused_inv1152_swiglu_fwd1152(g_rot, u_rot, self.moe_mid_signs)
            dn_rot = self.moe_down.forward_down_b1(mid_rot, idx, pass_id)
            return dn_rot, rw

        if t <= 7:
            idx, rw, uniq_e, r_offs, s_rt = fused_router_32tg_topk8_dedup(
                m_raw, self.router_w, self.router_b, build_dedup=True,
            )
            g_rot, u_rot = aosoa_moe_gate_up_dedup_smallb(
                m_mix,
                self.moe_gate.arena, self.moe_gate.offsets, self.moe_gate.rates,
                self.moe_gate.cids, self.moe_gate.luts, self.moe_gate.row_alpha,
                self.moe_up.arena, self.moe_up.offsets, self.moe_up.rates,
                self.moe_up.cids, self.moe_up.luts, self.moe_up.row_alpha,
                uniq_e, r_offs, s_rt, t,
                g_pa=self.moe_gate._pa(pass_id), u_pa=self.moe_up._pa(pass_id),
            )
            mid_rot = fused_inv1152_swiglu_fwd1152(g_rot, u_rot, self.moe_mid_signs)
            dn_rot = self.moe_down.forward_down_smallb(mid_rot, uniq_e, r_offs, s_rt, t, pass_id)
            return dn_rot, rw

        return self._run_moe_prefill_impl(
            m_raw,
            m_mix,
            pass_id,
            low_mem=low_mem,
            force_exact_topk=force_exact_topk,
            return_fused_bf16=False,
        )

    def __call__(
        self,
        hidden: mx.array,          # [T, 2304] bf16
        blocks: List[mx.array],    # list of [T, 2304] bf16
        cache: CoastlineInkling2Cache,
        visit_idx: int,
        pass_id: int,
        *,
        messages: Optional[mx.array] = None,  # [T, 4, 2304] fp32
        persistent_80tg: bool = False,
        meta_local: Optional[mx.array] = None,
        meta_global: Optional[mx.array] = None,
        meta_ring_virtual: Optional[mx.array] = None,
        u12_t: Optional[mx.array] = None,
        u36_t: Optional[mx.array] = None,
        low_mem: Optional[bool] = None,
        mlp_tail_only: int = 0,
    ) -> mx.array:
        cfg = self.cfg
        t = int(hidden.shape[0])
        block_residual = hidden

        # 1) Attention input (Zero-Stack Block AttnRes + optional Row-Parallel MessageGate + RMSNorm + Mix2304)
        if self.attention_input_query is None:
            # Layer 0: no AttnRes, sliding, no messages
            q_raw, q_mix = fused_attnres_msggate_norm_mix2304(
                hidden, None, self.input_layernorm_w,
                perm=self.attn_perm, signs=self.attn_in_signs,
            )
            k_raw = v_raw = q_raw
            k_mix = v_mix = q_mix
        elif t <= 7 or resolve_inkling_opt_flag("COASTLINE_INKLING_G13_PREFILL"):
            attn_states = [*blocks, hidden]
            if messages is not None:
                if t <= 7:
                    qkv_raw, qkv_mix = fused_attnres_rowpar_msggate_norm_mix2304_nblk(
                        attn_states, self.attention_input_query, messages[:, :3, :],
                        self.attn_mg_down_3, self.attn_mg_fg_3, self.qkv_norm_w,
                        self.attn_perm, self.attn_in_signs,
                        n_gates=3, shared_query=self.is_sliding, shared_norm_w=self.is_sliding,
                    )
                else:
                    qkv_raw, qkv_mix = fused_attnres_matmul_msggate_norm_mix2304_nblk(
                        attn_states, self.attention_input_query, messages[:, :3, :],
                        self.attn_mg_down_3, self.attn_mg_fg_3, self.qkv_norm_w,
                        self.attn_perm, self.attn_in_signs,
                        n_gates=3, shared_query=self.is_sliding, shared_norm_w=self.is_sliding,
                    )
                q_raw, k_raw, v_raw = qkv_raw[:, 0, :], qkv_raw[:, 1, :], qkv_raw[:, 2, :]
                q_mix, k_mix, v_mix = qkv_mix[:, 0, :], qkv_mix[:, 1, :], qkv_mix[:, 2, :]
            elif self.is_sliding:
                q_raw, q_mix = fused_attnres_norm_mix2304_nblk(
                    attn_states, self.attention_input_query, self.input_layernorm_w,
                    perm=self.attn_perm, signs=self.attn_in_signs,
                    n_gates=1, shared_norm_w=True,
                )
                k_raw = v_raw = q_raw
                k_mix = v_mix = q_mix
            else:
                # Full-attention non-MG (L5, L11 p0, L17 p0, L23): 1 launch for all 3 (q, k, v)!
                qkv_raw, qkv_mix = fused_attnres_norm_mix2304_nblk(
                    attn_states, self.attention_input_query, self.qkv_norm_w,
                    perm=self.attn_perm, signs=self.attn_in_signs,
                    n_gates=3, shared_norm_w=False,
                )
                q_raw, k_raw, v_raw = qkv_raw[:, 0, :], qkv_raw[:, 1, :], qkv_raw[:, 2, :]
                q_mix, k_mix, v_mix = qkv_mix[:, 0, :], qkv_mix[:, 1, :], qkv_mix[:, 2, :]
        else:
            states_attn = mx.stack([*blocks, hidden], axis=0)  # [n_blk, T, 2304]
            if self.is_sliding:
                if messages is None:
                    q_raw, q_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query, self.input_layernorm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                    )
                    k_raw = v_raw = q_raw
                    k_mix = v_mix = q_mix
                else:
                    q_raw, q_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query, self.input_layernorm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                        msg=messages[:, 0, :], mg_down=self.attn_mg_down_3[0:64],
                        mg_forget=self.attn_mg_fg_3[0, :, :64], mg_gain=self.attn_mg_fg_3[0, :, 64:],
                    )
                    k_raw, k_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query, self.input_layernorm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                        msg=messages[:, 1, :], mg_down=self.attn_mg_down_3[64:128],
                        mg_forget=self.attn_mg_fg_3[1, :, :64], mg_gain=self.attn_mg_fg_3[1, :, 64:],
                    )
                    v_raw, v_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query, self.input_layernorm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                        msg=messages[:, 2, :], mg_down=self.attn_mg_down_3[128:192],
                        mg_forget=self.attn_mg_fg_3[2, :, :64], mg_gain=self.attn_mg_fg_3[2, :, 64:],
                    )
            else:
                if messages is None:
                    q_raw, q_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query[0], self.q_norm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                    )
                    k_raw, k_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query[1], self.k_norm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                    )
                    v_raw, v_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query[2], self.v_norm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                    )
                else:
                    q_raw, q_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query[0], self.q_norm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                        msg=messages[:, 0, :], mg_down=self.attn_mg_down_3[0:64],
                        mg_forget=self.attn_mg_fg_3[0, :, :64], mg_gain=self.attn_mg_fg_3[0, :, 64:],
                    )
                    k_raw, k_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query[1], self.k_norm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                        msg=messages[:, 1, :], mg_down=self.attn_mg_down_3[64:128],
                        mg_forget=self.attn_mg_fg_3[1, :, :64], mg_gain=self.attn_mg_fg_3[1, :, 64:],
                    )
                    v_raw, v_mix = fused_attnres_msggate_norm_mix2304(
                        states_attn, self.attention_input_query[2], self.v_norm_w,
                        perm=self.attn_perm, signs=self.attn_in_signs,
                        msg=messages[:, 2, :], mg_down=self.attn_mg_down_3[128:192],
                        mg_forget=self.attn_mg_fg_3[2, :, :64], mg_gain=self.attn_mg_fg_3[2, :, 64:],
                    )

        # 2) Q, Gate, K, V 3.00 bpw projections + heterogeneous post-proj + GQA + o_proj + MLP prologue
        snap = cache._rollback_snap
        save_hist = snap is not None
        kv_cache = cache.kv[visit_idx]
        q_start_abs = kv_cache.offset
        mlp_done = False

        if t <= 7:
            q_rot, g_rot, k_rot, v_rot, r_raw, sinks = aosoa_u4_dense_qkvg_rel_sink(
                q_mix, k_mix, v_mix, q_raw, self.rel_sink_w,
                self.q_proj.bits, self.q_proj.lut, self.q_proj.row_alpha,
                self.g_proj.bits, self.g_proj.lut, self.g_proj.row_alpha,
                self.k_proj.bits, self.k_proj.lut, self.k_proj.row_alpha,
                self.v_proj.bits, self.v_proj.lut, self.v_proj.row_alpha,
            )
            _u12t = u12_t if u12_t is not None else unitary_small_mx(12, transpose=True)
            _meta_use = meta_local if kv_cache.is_ring else meta_global
            q_h, g_lin, k_h, v_h, cache.k_conv[visit_idx], cache.v_conv[visit_idx], kh, vh = fused_qkvg_post_proj(
                q_rot, g_rot, k_rot, v_rot,
                self.q_out_signs, self.g_out_signs, self.k_out_signs, self.v_out_signs,
                self.q_scale_flat, _u12t,
                cache.k_conv[visit_idx], cache.v_conv[visit_idx],
                self.k_sconv_w_flat, self.v_sconv_w_flat,
                is_dynamic=not self.is_sliding,
                k_raw=k_raw, v_raw=v_raw,
                k_wproj=self.k_sconv_wproj, v_wproj=self.v_sconv_wproj,
                meta_g=_meta_use,
                save_hist=save_hist,
            )
            if save_hist:
                snap["k_hist"][visit_idx] = kh
                snap["v_hist"][visit_idx] = vh
            snap_virtual_ring = (snap is not None) and bool(snap.get("virtual_ring", False))
            use_virtual_ring = kv_cache.is_ring and (
                snap_virtual_ring
                or (
                    t > 1
                    and (kv_cache.offset + t > kv_cache.window)
                    and resolve_inkling_opt_flag("COASTLINE_INKLING_VIRTUAL_RING_ATTN", default_on_g13=True)
                )
            )
            if use_virtual_ring:
                # Virtual-append multi-query local ring attention: 1 parallel Split-K dispatch
                # over the UNMODIFIED original ring + new KV rows (eliminates 480 serial dispatches,
                # speculative ring backups, and rejected-slot restore loops!).
                attn_gated = gqa_online_verify_ring_virtual_rel(
                    q_h, kv_cache.k, kv_cache.v, k_h, v_h, r_raw,
                    self.rel_scale, self.rel_proj_t, sinks, g_lin,
                    old_offset=kv_cache.offset,
                    old_ring_ptr=kv_cache.ring_ptr,
                    window=kv_cache.window,
                    rel_extent=cfg.rel_extent,
                    meta_mx=meta_ring_virtual,
                )
                if snap_virtual_ring:
                    kv_cache.stash_verify(k_h, v_h)
                else:
                    kv_cache.append(k_h, v_h)
            elif kv_cache.is_ring and t > 1 and (kv_cache.offset + t > kv_cache.window):
                # Legacy sequential loop (`COASTLINE_INKLING_VIRTUAL_RING_ATTN=0` for A/B benchmarking).
                attn_rows: List[mx.array] = []
                for j in range(t):
                    nv_j, old_j, qa_j, ka_j = kv_cache.append(k_h[j : j + 1], v_h[j : j + 1])
                    attn_rows.append(
                        gqa_online_decode_rel(
                            q_h[j : j + 1], kv_cache.k, kv_cache.v, r_raw[j : j + 1],
                            self.rel_scale, self.rel_proj_t, sinks[j : j + 1], g_lin[j : j + 1],
                            is_ring=True, n_valid=nv_j, oldest=old_j,
                            q_start_abs=qa_j, k_start_abs=ka_j, meta_mx=None,
                        )
                    )
                attn_gated = mx.concatenate(attn_rows, axis=0)
            else:
                n_valid, oldest, q_abs, k_abs = kv_cache.append(k_h, v_h)
                if hasattr(kv_cache, "decode_attention"):
                    attn_gated = kv_cache.decode_attention(
                        q_h, r_raw, self.rel_scale, self.rel_proj_t, sinks, g_lin,
                        q_start_abs=q_abs, meta_mx=_meta_use,
                    )
                else:
                    attn_gated = gqa_online_decode_rel(
                        q_h, kv_cache.k, kv_cache.v, r_raw, self.rel_scale, self.rel_proj_t, sinks, g_lin,
                        is_ring=kv_cache.is_ring, n_valid=n_valid, oldest=oldest,
                        q_start_abs=q_abs, k_start_abs=k_abs, meta_mx=_meta_use,
                    )
            o_in = orthogonal_mix_3072(attn_gated, self.o_in_signs, inverse=False, out_dtype=mx.float32)
            o_rot = self.o_proj(o_in)
            local_blocks = [*blocks, block_residual] if self.is_block_boundary else blocks
            if messages is None:
                # Fused o_proj epilogue -> MLP AttnRes+RMSNorm+Mix2304 in 1 launch (24 non-MG visits)!
                _u36t = u36_t if u36_t is not None else unitary_small_mx(36, transpose=True)
                residual, cache.attn_conv[visit_idx], m_raw, m_mix, ah = fused_inv2304_sconv_res_to_mlp(
                    o_rot, self.o_out_signs, _u36t, cache.attn_conv[visit_idx], self.post_attn_conv_w,
                    local_blocks, self.mlp_input_query, self.post_attention_layernorm_w,
                    self.moe_perm, self.moe_in_signs,
                    block_residual=None if self.is_block_boundary else block_residual,
                    save_hist=save_hist,
                )
                if save_hist:
                    snap["attn_hist"][visit_idx] = ah
                mlp_done = True
            else:
                residual, cache.attn_conv[visit_idx], ah = fused_inv2304_sconv_res(
                    o_rot, self.o_out_signs, cache.attn_conv[visit_idx], self.post_attn_conv_w,
                    block_residual=None if self.is_block_boundary else block_residual,
                    save_hist=save_hist,
                )
                if save_hist:
                    snap["attn_hist"][visit_idx] = ah
        else:
            dense_cache = getattr(self, "_prefill_dense_cache", None)

            def _call_dense(name: str, proj: CoastlineVariableLinear, x_in: mx.array) -> mx.array:
                if dense_cache is not None:
                    w_c = dense_cache.get(name)
                    if w_c is None:
                        w_c = proj.unpack_f16()
                        dense_cache[name] = w_c
                    return proj(x_in, cached_w=w_c)
                return proj(x_in)

            q_lin = orthogonal_mix_3072(_call_dense("q", self.q_proj, q_mix), self.q_out_signs, inverse=True, out_dtype=mx.bfloat16)
            g_lin = orthogonal_mix_3072(_call_dense("g", self.g_proj, q_mix), self.g_out_signs, inverse=True, out_dtype=mx.bfloat16)
            k_lin = orthogonal_mix_1024(_call_dense("k", self.k_proj, k_mix), self.k_out_signs, inverse=True, out_dtype=mx.bfloat16)
            v_lin = orthogonal_mix_1024(_call_dense("v", self.v_proj, v_mix), self.v_out_signs, inverse=True, out_dtype=mx.bfloat16)

            if self.is_sliding:
                k_c, cache.k_conv[visit_idx] = static_short_conv(k_lin, cache.k_conv[visit_idx], self.k_sconv_w, out_bf16=True)
                v_c, cache.v_conv[visit_idx] = static_short_conv(v_lin, cache.v_conv[visit_idx], self.v_sconv_w, out_bf16=True)
            else:
                k_dyn = (k_raw @ self.k_sconv_wproj.T).astype(mx.float32)
                v_dyn = (v_raw @ self.v_sconv_wproj.T).astype(mx.float32)
                k_c, cache.k_conv[visit_idx] = dynamic_short_conv(k_lin, cache.k_conv[visit_idx], self.k_sconv_w, k_dyn)
                v_c, cache.v_conv[visit_idx] = dynamic_short_conv(v_lin, cache.v_conv[visit_idx], self.v_sconv_w, v_dyn)

            q_h = _l2_clip(q_lin.reshape(t, 24, 128), cfg.qk_l2_clip_threshold, self.q_scale)
            k_h = _l2_clip(k_c.reshape(t, 8, 128), cfg.qk_l2_clip_threshold)
            v_h = mx.fast.rms_norm(v_c.reshape(t, 8, 128).astype(mx.float32), None, cfg.rms_norm_eps).astype(mx.bfloat16)

            if resolve_inkling_opt_flag("COASTLINE_INKLING_G13_PREFILL"):
                rs_all = q_raw @ self.rel_sink_w.T
                r_lin = rs_all[:, :384].reshape(t, 24, cfg.d_rel)
                sinks = rs_all[:, 384:].astype(mx.float32)
            else:
                r_lin = (q_raw @ self.rel_sink_w[:384].T).reshape(t, 24, cfg.d_rel)
                sinks = (q_raw @ self.rel_sink_w[384:].T).astype(mx.float32)
            r_h = _l2_clip(r_lin, cfg.rel_l2_clip_threshold, self.rel_scale)
            if not self.is_sliding:
                pos = mx.arange(q_start_abs, q_start_abs + t, dtype=mx.int32)
                q_h = _log_scale(q_h, pos, cfg.log_scaling_alpha, cfg.log_scaling_n_floor)
                r_h = _log_scale(r_h, pos, cfg.log_scaling_alpha, cfg.log_scaling_n_floor)
            rel_logits = (r_h.astype(mx.float32) @ self.rel_proj_t.T)

            if not kv_cache.is_ring:
                # Global visit: append first so FP16 uses zero-copy slices `kv_cache.k[:offset]`
                # and TQ4 runs tiled Hadamard FlashAttention directly on packed 4-bit buffers.
                kv_cache.append(k_h, v_h)
                sparse_budget = resolve_inkling_sparse_global_prefill_budget()
                if sparse_budget > 0 and kv_cache.offset > sparse_budget:
                    k_all, v_all = kv_cache.fetch_chronological()
                    attn_raw = sparse_global_prefill_gqa_rel_sink(
                        q_h, k_all, v_all, rel_logits, sinks,
                        q_start_abs, 0, cfg.rel_extent, budget=sparse_budget,
                    )
                elif hasattr(kv_cache, "prefill_attention"):
                    attn_raw = kv_cache.prefill_attention(
                        q_h, rel_logits, sinks, q_start_abs=q_start_abs, rel_extent=cfg.rel_extent,
                    )
                else:
                    k_all, v_all = kv_cache.fetch_chronological()
                    k_abs = 0
                    if resolve_inkling_opt_flag("COASTLINE_INKLING_G13_PREFILL"):
                        attn_raw = flash_prefill_gqa_rel_sink(
                            q_h, k_all, v_all, rel_logits, sinks,
                            q_start_abs, k_abs, self.is_sliding, cfg.sliding_window_size, cfg.rel_extent,
                        )
                    else:
                        attn_raw = _prefill_sdpa_with_rel_and_sink(
                            q_h, k_all, v_all, rel_logits, sinks,
                            q_start_abs, k_abs, self.is_sliding, cfg.sliding_window_size, cfg.rel_extent,
                        )
            else:
                # Local sliding-window ring: read pre-eviction keys BEFORE append so early tokens
                # in the chunk can still attend to ring slots later tokens will overwrite.
                if kv_cache.offset > 0:
                    k_prev, v_prev = kv_cache.fetch_chronological()
                    k_all = mx.concatenate([k_prev, k_h.astype(mx.float16)], axis=0)
                    v_all = mx.concatenate([v_prev, v_h.astype(mx.float16)], axis=0)
                    k_abs = q_start_abs - int(k_prev.shape[0])
                else:
                    k_all, v_all, k_abs = k_h.astype(mx.float16), v_h.astype(mx.float16), q_start_abs
                if resolve_inkling_opt_flag("COASTLINE_INKLING_G13_PREFILL"):
                    attn_raw = flash_prefill_gqa_rel_sink(
                        q_h, k_all, v_all, rel_logits, sinks,
                        q_start_abs, k_abs, self.is_sliding, cfg.sliding_window_size, cfg.rel_extent,
                    )
                else:
                    attn_raw = _prefill_sdpa_with_rel_and_sink(
                        q_h, k_all, v_all, rel_logits, sinks,
                        q_start_abs, k_abs, self.is_sliding, cfg.sliding_window_size, cfg.rel_extent,
                    )
                kv_cache.append(k_h, v_h)
            gate_s = mx.sigmoid(g_lin.astype(mx.float32))
            attn_gated = (attn_raw.astype(mx.float32) * gate_s).astype(mx.bfloat16)

            o_in = orthogonal_mix_3072(attn_gated, self.o_in_signs, inverse=False, out_dtype=mx.float32)
            o_out = orthogonal_mix_2304_kron(_call_dense("o", self.o_proj, o_in), self.o_out_signs, inverse=True, out_dtype=mx.bfloat16)

            if self.is_block_boundary:
                residual, cache.attn_conv[visit_idx] = static_short_conv(
                    o_out, cache.attn_conv[visit_idx], self.post_attn_conv_w, out_bf16=False,
                )
                residual = residual.astype(mx.bfloat16).astype(mx.float32)
                local_blocks = [*blocks, block_residual]
            else:
                conv_a, cache.attn_conv[visit_idx] = static_short_conv(
                    o_out, cache.attn_conv[visit_idx], self.post_attn_conv_w, out_bf16=True,
                )
                residual = block_residual.astype(mx.float32) + conv_a.astype(mx.float32)
                local_blocks = blocks

        # 3) MLP AttnRes + optional MessageGate + RMSNorm + Mix2304
        tail_n = int(mlp_tail_only)
        if tail_n > 0 and tail_n < t and not mlp_done:
            mlp_blocks = [b[-tail_n:] for b in local_blocks]
            mlp_res = residual[-tail_n:]
            mlp_msgs = messages[-tail_n:] if messages is not None else None
            t_mlp = tail_n
        else:
            mlp_blocks = local_blocks
            mlp_res = residual
            mlp_msgs = messages
            t_mlp = t

        if not mlp_done:
            if t_mlp <= 7 and mlp_msgs is not None:
                m_raw3, m_mix3 = fused_attnres_rowpar_msggate_norm_mix2304_nblk(
                    [*mlp_blocks, mlp_res], self.mlp_input_query, mlp_msgs[:, 3:4, :],
                    self.mlp_mg_down, self.mlp_mg_fg, self.post_attention_layernorm_w,
                    self.moe_perm, self.moe_in_signs,
                    n_gates=1, shared_query=True, shared_norm_w=True,
                )
                m_raw, m_mix = m_raw3[:, 0, :], m_mix3[:, 0, :]
            elif t_mlp <= 7 or resolve_inkling_opt_flag("COASTLINE_INKLING_G13_PREFILL"):
                if mlp_msgs is None:
                    m_raw, m_mix = fused_attnres_norm_mix2304_nblk(
                        [*mlp_blocks, mlp_res], self.mlp_input_query, self.post_attention_layernorm_w,
                        perm=self.moe_perm, signs=self.moe_in_signs,
                        n_gates=1, shared_norm_w=True,
                    )
                else:
                    m_raw3, m_mix3 = fused_attnres_matmul_msggate_norm_mix2304_nblk(
                        [*mlp_blocks, mlp_res], self.mlp_input_query, mlp_msgs[:, 3:4, :],
                        self.mlp_mg_down, self.mlp_mg_fg, self.post_attention_layernorm_w,
                        self.moe_perm, self.moe_in_signs,
                        n_gates=1, shared_query=True, shared_norm_w=True,
                    )
                    m_raw, m_mix = m_raw3[:, 0, :], m_mix3[:, 0, :]
            else:
                states_mlp = mx.stack([*mlp_blocks, mlp_res], axis=0)
                if mlp_msgs is None:
                    m_raw, m_mix = fused_attnres_msggate_norm_mix2304(
                        states_mlp, self.mlp_input_query, self.post_attention_layernorm_w,
                        perm=self.moe_perm, signs=self.moe_in_signs,
                    )
                else:
                    m_raw, m_mix = fused_attnres_msggate_norm_mix2304(
                        states_mlp, self.mlp_input_query, self.post_attention_layernorm_w,
                        perm=self.moe_perm, signs=self.moe_in_signs,
                        msg=mlp_msgs[:, 3, :], mg_down=self.mlp_mg_down,
                        mg_forget=self.mlp_mg_fg[0, :, :64], mg_gain=self.mlp_mg_fg[0, :, 64:],
                    )

        # 4) MoE + post-MLP 4-tap short-conv + residual
        if t_mlp <= 7:
            dn_rot, rw = self._run_moe_down_rot(
                m_raw,
                m_mix,
                pass_id,
                persistent_80tg=persistent_80tg,
                low_mem=low_mem,
                force_exact_topk=(tail_n > 0),
            )
            out_x, cache.mlp_conv[visit_idx], mh = fused_top8_inv2304_sconv_res(
                dn_rot, rw, self.moe_out_signs, cache.mlp_conv[visit_idx],
                self.post_mlp_conv_w, mlp_res, save_hist=save_hist,
            )
            if save_hist:
                snap["mlp_hist"][visit_idx] = mh
            return out_x

        if (
            "_run_moe_down_rot" not in self.__dict__
            and type(self)._run_moe_down_rot is CoastlineInkling2Layer._run_moe_down_rot
        ):
            moe_out = self._run_moe_prefill_to_bf16(
                m_raw,
                m_mix,
                pass_id,
                low_mem=low_mem,
                force_exact_topk=(tail_n > 0),
            )
        else:
            dn_rot, rw = self._run_moe_down_rot(
                m_raw,
                m_mix,
                pass_id,
                persistent_80tg=persistent_80tg,
                low_mem=low_mem,
                force_exact_topk=(tail_n > 0),
            )
            moe_out = fused_top8_inv2304(dn_rot, rw, self.moe_out_signs)
        conv_m, cache.mlp_conv[visit_idx] = static_short_conv(
            moe_out, cache.mlp_conv[visit_idx], self.post_mlp_conv_w, out_bf16=True,
        )
        return (mlp_res + conv_m.astype(mx.float32)).astype(mx.bfloat16)


class CoastlineInkling2Model:
    """Full 24-layer / 48-visit Coastline Inkling-2-Mini MLX model (`<= 6.2 GB` active RAM)."""

    def __init__(
        self,
        cfg: CoastlineInkling2Config,
        tensors: Dict[str, mx.array],
        raw_rates: Dict[int, Dict[str, np.ndarray]],
        *,
        persistent_80tg: bool = False,
        kv_quant: str = "auto",
        max_ram_gb: Optional[float] = None,
    ):
        self.config = cfg
        self.persistent_80tg = bool(persistent_80tg)
        self.kv_quant = resolve_inkling_kv_quant(kv_quant)
        self.max_ram_gb = max_ram_gb
        self.schedule = cfg.visit_schedule()

        # Embedding (2.25 bpw 16-block or 1.75 bpw 8-block)
        self.embed_bits = tensors["embed.bits"]
        self.embed_luts = tensors["embed.luts"]
        self.embed_row_alpha = tensors["embed.row_alpha"]
        self.embed_row_cid = tensors["embed.row_cid"].astype(mx.uint8)
        self.embed_signs = sign_vector_mx(cfg.hidden_size, EMBED_BASIS_SEED)
        self.embed_norm_w = tensors["p.model.embed_tokens.embed_norm.weight"].astype(mx.bfloat16)

        # Final AttnRes + norm + message_input query
        self.final_input_query = tensors["p.model.final_input.query"].astype(mx.float32)
        self.final_norm_w = tensors["p.model.norm.weight"].astype(mx.bfloat16)
        self.message_query = tensors["p.model.message_input.query"].astype(mx.float32)  # [12, 4, 2304]

        # Trimmed 3.00 bpw lm_head [200,064 x 2,304]
        self.head_perm = tensors["head.perm"].astype(mx.int16)
        self.head_signs = sign_vector_mx(cfg.hidden_size, HEAD_BASIS_SEED)
        self.lm_head = CoastlineVariableLinear(
            tensors.pop("head.bits"), tensors["head.lut"], tensors["head.row_alpha"],
            cfg.vocab_size, cfg.hidden_size, None,
        )
        mx.eval(self.lm_head.bits)

        # Pre-cached small orthogonal factors (zero per-visit lookup overhead!)
        self._u12_t = unitary_small_mx(12, transpose=True)
        self._u36_t = unitary_small_mx(36, transpose=True)
        self.message_query_flat = self.message_query.reshape(48, cfg.hidden_size)

        # 24 physical layers (evaluate repack in small batches so transient peak load RAM stays low!)
        self.layers: List[CoastlineInkling2Layer] = []
        for l in range(cfg.num_hidden_layers):
            lyr = CoastlineInkling2Layer(l, cfg, tensors, raw_rates[l])
            self.layers.append(lyr)
            if (l + 1) % 4 == 0:
                mx.eval([a for x in self.layers[-4:] for a in x.arrays()])

    @property
    def state(self) -> List[mx.array]:
        arrs: List[mx.array] = [
            self.embed_bits, self.embed_luts, self.embed_row_alpha, self.embed_row_cid,
            self.embed_signs, self.embed_norm_w, self.final_input_query, self.final_norm_w,
            self.message_query, self.head_perm, self.head_signs, *self.lm_head.arrays(),
        ]
        for lyr in self.layers:
            arrs.extend(lyr.arrays())
        return arrs

    def make_cache(self, *, kv_quant: Optional[str] = None) -> CoastlineInkling2Cache:
        eff_kv = kv_quant if kv_quant is not None else getattr(self, "kv_quant", "fp16")
        return CoastlineInkling2Cache(self.config, kv_quant=eff_kv)

    def embed(self, input_ids: mx.array) -> mx.array:
        return var_embed_lookup(
            input_ids, self.embed_bits, self.embed_luts, self.embed_row_alpha,
            self.embed_row_cid, self.embed_signs, self.embed_norm_w,
            embed_bpw=self.config.embed_bpw,
        )

    def compute_logits(self, hidden: mx.array, *, apply_softcap: bool = True) -> mx.array:
        """Compute `[..., 200058]` logits from normalized hidden states `[..., 2304]`."""
        h_mix = orthogonal_mix_2304(hidden, self.head_signs, self.head_perm, inverse=False, out_dtype=mx.float32)
        sc_v = self.config.unpadded_vocab_size if apply_softcap else 0
        logits = self.lm_head(h_mix, softcap_vocab=sc_v)
        return logits[..., : self.config.unpadded_vocab_size]

    def compute_greedy_argmax(self, hidden: mx.array) -> Tuple[mx.array, mx.array]:
        """On-chip fused softcap+argmax for `B = 1..7` (0 full-vocab DRAM logit writes!)."""
        h_mix = orthogonal_mix_2304(hidden, self.head_signs, self.head_perm, inverse=False, out_dtype=mx.float32)
        return aosoa_u4_lm_head_argmax(
            h_mix, self.lm_head.bits, self.lm_head.lut, self.lm_head.row_alpha,
            unpadded_vocab=self.config.unpadded_vocab_size,
        )

    def _compute_pass_messages_factored(
        self, prev_blocks: List[mx.array], prev_h: mx.array
    ) -> Tuple[mx.array, mx.array]:
        """Compact 2-state message AttentionResidual factors `(normed [T, n_s, H], weights [T, 12, 4, n_s])`.

        Saves ~396 MB at T=1024 vs materializing all 12 core layers' `[T, 12, 4, 2304]` FP32 messages
        at once, while preserving exact FP32 per-layer materialization `weights[:, j] @ normed`.
        """
        t = int(prev_h.shape[0])
        stacked = mx.stack([*prev_blocks, prev_h], axis=-2).astype(mx.float32)  # [T, n_s, 2304]
        normed = mx.fast.rms_norm(stacked, None, self.config.rms_norm_eps)
        q_all = self.message_query_flat  # [48, 2304]
        scores = (q_all[None, :, :] @ normed.swapaxes(-1, -2)) * (self.config.hidden_size ** -0.5)
        w = mx.softmax(scores, axis=-1).reshape(t, 12, 4, -1)
        return normed, w

    def _compute_pass_messages(self, prev_blocks: List[mx.array], prev_h: mx.array) -> mx.array:
        """Vectorized 48-query message AttentionResidual across all 12 core layers -> `[T, 12, 4, 2304]`."""
        t = int(prev_h.shape[0])
        if t <= 7:
            return fused_pass_messages_nblk([*prev_blocks, prev_h], self.message_query_flat)
        normed, w = self._compute_pass_messages_factored(prev_blocks, prev_h)
        out = w.reshape(t, 48, -1) @ normed  # [T, 48, 2304]
        return out.reshape(t, 12, 4, self.config.hidden_size)

    def forward_hidden(
        self,
        input_ids: mx.array,
        cache: Optional[CoastlineInkling2Cache] = None,
        *,
        capture_taps: bool = False,
        last_only: bool = False,
        prefill_progress_cb: Optional[Callable[[int, int, float], None]] = None,
        tap_cb: Optional[Callable[[mx.array], None]] = None,
        max_ram_gb: Optional[float] = None,
    ) -> Tuple[mx.array, Optional[mx.array]]:
        """Run all 48 visits, returning `(final_normed [T, 2304] bf16, taps [4, T, 2304] bf16 or None)`.

        When `capture_taps=True` and `tap_cb` is provided on a chunked prefill pass, `tap_cb(tc)` is
        invoked right after each chunk's `mx.eval` and only `last_tap` (`[4, 1, 2304]`) is returned,
        bounding tap memory to O(chunk) (~19 MB) instead of O(T).
        """
        if cache is None:
            cache = self.make_cache()
        ids = input_ids.reshape(-1)
        t_cur = int(ids.shape[0])

        if t_cur <= 7:
            return self._forward_hidden_chunk(
                ids,
                cache,
                capture_taps=capture_taps,
                last_only=last_only,
                pressure_low_mem=False,
                g13_prefill=False,
            )

        g13_prefill = resolve_inkling_opt_flag("COASTLINE_INKLING_G13_PREFILL")
        # On >=20 GiB Macs use 1024-token chunks (amortizes 128-expert unpack 2x -> ~124 tok/s);
        # on <=18 GiB Macs, under active RAM pressure (> max_ram_gb - 2.5 GB), or at long
        # context (>= 16K), step down to 512-token chunks + mid-MoE eval + inter-chunk cache clear.
        base_low_mem = _phys_mem_gib() < 20.0
        eff_max_ram_gb = _resolve_inkling_max_ram_gb(
            max_ram_gb if max_ram_gb is not None else getattr(self, "max_ram_gb", None)
        )

        def _is_pressure_low_mem() -> bool:
            if base_low_mem or cache.offset >= 16384:
                return True
            return _active_mem_gb() > (eff_max_ram_gb - 2.5)

        pressure_low_mem = _is_pressure_low_mem()
        chunk_target = 512 if pressure_low_mem else 1024
        is_multi_chunk = t_cur > chunk_target + 64

        # Opt-in prefill-scoped dense FP16 weight cache for looped core layers (or all 24 on multi-chunk).
        # Always cleared in `finally` below so permanent RAM overhead is strictly 0 B.
        loop_cache_mode = resolve_inkling_loop_cache_mode()
        cached_layers: List[CoastlineInkling2Layer] = []
        model_layers = getattr(self, "layers", None)
        if loop_cache_mode != "off" and (not pressure_low_mem) and model_layers is not None:
            cfg = self.config
            ram_budget_gb = eff_max_ram_gb - 2.5
            active_now = _active_mem_gb()
            core_lids = [lid for lid in range(cfg.core_start, cfg.core_end) if lid < len(model_layers)]
            est_core_gb = len(core_lids) * 0.052
            if loop_cache_mode == "all" and is_multi_chunk:
                est_all_gb = len(model_layers) * 0.052
                if active_now + est_all_gb <= ram_budget_gb:
                    target_lids = list(range(len(model_layers)))
                elif active_now + est_core_gb <= ram_budget_gb:
                    target_lids = core_lids
                else:
                    target_lids = []
            else:
                target_lids = core_lids if (active_now + est_core_gb <= ram_budget_gb) else []
            for lid in target_lids:
                lyr = model_layers[lid]
                if isinstance(lyr, CoastlineInkling2Layer):
                    lyr._prefill_dense_cache = {}
                    cached_layers.append(lyr)

        def _clear_loop_cache() -> None:
            for lyr in cached_layers:
                c = getattr(lyr, "_prefill_dense_cache", None)
                if isinstance(c, dict):
                    c.clear()
                lyr._prefill_dense_cache = None
            cached_layers.clear()

        try:
            if is_multi_chunk:
                h_chunks: List[mx.array] = []
                h_last: Optional[mx.array] = None
                tap_chunks: List[mx.array] = []
                last_tap: Optional[mx.array] = None
                pos0 = 0
                t_loop0 = time.perf_counter()
                while pos0 < t_cur:
                    cur_low_mem = _is_pressure_low_mem()
                    if cur_low_mem and cached_layers:
                        _clear_loop_cache()
                    cur_target = 512 if cur_low_mem else 1024
                    rem = t_cur - pos0
                    if rem <= cur_target + 64:
                        step = rem
                    elif rem < 2 * cur_target:
                        step = (rem + 1) // 2
                    else:
                        step = cur_target
                    pos1 = pos0 + step
                    is_last_chunk = pos1 >= t_cur
                    hc, tc = self._forward_hidden_chunk(
                        ids[pos0:pos1],
                        cache,
                        capture_taps=capture_taps,
                        last_only=last_only,
                        pressure_low_mem=cur_low_mem,
                        g13_prefill=g13_prefill,
                    )
                    if capture_taps and tc is not None:
                        mx.eval(hc, tc, *cache.state)
                        if tap_cb is not None:
                            tap_cb(tc)
                            last_tap = mx.contiguous(tc[:, -1:, :])
                            mx.eval(last_tap)
                            del tc
                        else:
                            tap_chunks.append(tc)
                    else:
                        mx.eval(hc, *cache.state)
                    if last_only:
                        if is_last_chunk:
                            h_last = hc[-1:]
                    else:
                        h_chunks.append(hc)
                    pos0 = pos1
                    if prefill_progress_cb is not None:
                        prefill_progress_cb(pos0, t_cur, time.perf_counter() - t_loop0)
                    if not is_last_chunk:
                        if cur_low_mem:
                            if hasattr(mx, "clear_cache"):
                                mx.clear_cache()
                        elif hasattr(mx, "get_cache_memory") and float(mx.get_cache_memory()) > 1.8e9:
                            if hasattr(mx, "clear_cache"):
                                mx.clear_cache()
                h_all = h_last if (last_only and h_last is not None) else mx.concatenate(h_chunks, axis=0)
                if capture_taps:
                    if tap_cb is not None:
                        return h_all, last_tap
                    return h_all, mx.concatenate(tap_chunks, axis=1)
                return h_all, None

            return self._forward_hidden_chunk(
                ids,
                cache,
                capture_taps=capture_taps,
                last_only=last_only,
                pressure_low_mem=pressure_low_mem,
                g13_prefill=g13_prefill,
            )
        finally:
            _clear_loop_cache()

    def _forward_hidden_chunk(
        self,
        ids: mx.array,
        cache: CoastlineInkling2Cache,
        *,
        capture_taps: bool,
        last_only: bool,
        pressure_low_mem: bool,
        g13_prefill: bool,
    ) -> Tuple[mx.array, Optional[mx.array]]:
        """Execute a single unchunked 48-visit pass over 1-D `ids`."""
        t_cur = int(ids.shape[0])
        x = self.embed(ids)  # [T, 2304] bf16
        cfg = self.config
        start, end = cfg.core_start, cfg.core_end

        # Pre-compute shared KV metadata arrays ONCE for all 48 visits (40 local + 8 global)!
        meta_local = meta_global = meta_ring_virtual = None
        if t_cur <= 7:
            kv0 = cache.kv[0]
            q_abs0 = kv0.offset
            ptr0 = kv0.ring_ptr
            w = cfg.sliding_window_size
            new_off = q_abs0 + t_cur
            n_val_l = min(new_off, w)
            new_ptr = (ptr0 + t_cur) & (w - 1)
            oldest_l = new_ptr if new_off >= w else 0
            k_abs_l = new_off - n_val_l
            meta_local = mx.array([n_val_l, oldest_l, q_abs0, k_abs_l], dtype=mx.int32)
            meta_global = mx.array([new_off, 0, q_abs0, 0], dtype=mx.int32)
            if all(kv.offset == q_abs0 and kv.ring_ptr == ptr0 for kv in cache.kv if kv.is_ring):
                meta_ring_virtual = mx.array([q_abs0, ptr0], dtype=mx.int32)

        blocks: List[mx.array] = []
        taps_dict: Dict[int, mx.array] = {}
        visit = 0
        u12_t = self._u12_t
        u36_t = self._u36_t

        use_mid_async = (t_cur <= 7) and resolve_inkling_opt_flag("COASTLINE_INKLING_G13_ASYNC")
        eval_per_visit = (t_cur >= 384) and (g13_prefill or pressure_low_mem)
        tail_narrow = (
            last_only
            and (not capture_taps)
            and (t_cur >= 32)
            and (cache._rollback_snap is None)
            and _resolve_bool_env("COASTLINE_TAIL_NARROW", default=True)
        )
        last_visit_idx = cfg.num_visits - 1

        def _run_visit(lid: int, pass_id: int, cur_x: mx.array, cur_blocks: List[mx.array], msgs: Optional[mx.array] = None):
            nonlocal visit
            if capture_taps and visit in DSPARK_TAP_VISITS:
                taps_dict[visit] = cur_x
            v_idx = visit
            visit += 1
            lyr = self.layers[lid]
            mlp_tail = 4 if (tail_narrow and v_idx == last_visit_idx) else 0
            if isinstance(lyr, CoastlineInkling2Layer):
                out_x = lyr(
                    cur_x, cur_blocks, cache, v_idx, pass_id,
                    messages=msgs, persistent_80tg=self.persistent_80tg,
                    meta_local=meta_local, meta_global=meta_global,
                    meta_ring_virtual=meta_ring_virtual,
                    u12_t=u12_t, u36_t=u36_t,
                    low_mem=pressure_low_mem if t_cur > 7 else None,
                    mlp_tail_only=mlp_tail,
                )
            else:
                out_x = lyr(
                    cur_x, cur_blocks, cache, v_idx, pass_id,
                    messages=msgs, persistent_80tg=self.persistent_80tg,
                    meta_local=meta_local, meta_global=meta_global,
                    u12_t=u12_t, u36_t=u36_t,
                    low_mem=pressure_low_mem if t_cur > 7 else None,
                    mlp_tail_only=mlp_tail,
                )
            if lyr.is_block_boundary:
                cur_blocks.append(cur_x)
            if eval_per_visit:
                # Recycle unpacked 128-expert FP16 buffers after each visit to cap peak Metal RAM.
                mx.eval(out_x)
            elif use_mid_async and (v_idx == 5 or v_idx == 23):
                mx.async_eval(out_x)
            return out_x

        # Prelude: L0..5 (visits 0..5)
        for lid in range(start):
            x = _run_visit(lid, 0, x, blocks)

        pre_x = x
        pre_blocks = list(blocks)
        n_pre = len(pre_blocks)

        # Core Pass 1: L6..17 (visits 6..17)
        for lid in range(start, end):
            x = _run_visit(lid, 0, x, blocks)

        # Core Pass 2 & Pass 3: L6..17 (visits 18..29, 30..41)
        stream_msgs = (t_cur > 7) and _resolve_bool_env("COASTLINE_INKLING_STREAM_MSGS", default=True)
        for pass_id in range(1, cfg.num_passes):
            prev_bs = blocks[n_pre + 1 :]
            prev_h = x
            x = pre_x
            blocks = list(pre_blocks)
            if stream_msgs:
                # Stream 2-state pass messages per core layer (~57 MB peak vs 453 MB materialized!).
                msg_normed, msg_weights = self._compute_pass_messages_factored(prev_bs, prev_h)
                del prev_bs, prev_h
                if eval_per_visit:
                    mx.eval(msg_normed, msg_weights)
                for j, lid in enumerate(range(start, end)):
                    layer_msgs = msg_weights[:, j, :, :] @ msg_normed  # [T, 4, 2304] fp32
                    x = _run_visit(lid, pass_id, x, blocks, msgs=layer_msgs)
                    del layer_msgs
                del msg_normed, msg_weights
            else:
                all_msgs = self._compute_pass_messages(prev_bs, prev_h)  # [T, 12, 4, 2304]
                del prev_bs, prev_h
                for j, lid in enumerate(range(start, end)):
                    x = _run_visit(lid, pass_id, x, blocks, msgs=all_msgs[:, j, :, :])
                del all_msgs

        # Coda: L18..23 (visits 42..47)
        for lid in range(end, cfg.num_hidden_layers):
            x = _run_visit(lid, 0, x, blocks)

        # Final Block AttnRes + Norm (visit 48, zero-stack!)
        if tail_narrow:
            fin_states = [b[-1:] for b in blocks] + [x[-1:]]
            h_fin, _ = fused_attnres_norm_mix2304_nblk(
                fin_states, self.final_input_query, self.final_norm_w,
                n_gates=1, shared_norm_w=True,
            )
            return h_fin, None
        if t_cur <= 7:
            h_fin, _ = fused_attnres_norm_mix2304_nblk(
                [*blocks, x], self.final_input_query, self.final_norm_w,
                n_gates=1, shared_norm_w=True,
            )
        else:
            states_fin = mx.stack([*blocks, x], axis=0)
            h_fin, _ = fused_attnres_msggate_norm_mix2304(
                states_fin, self.final_input_query, self.final_norm_w,
            )
        h_out = h_fin[-1:] if last_only else h_fin
        if capture_taps:
            taps_dict[48] = h_fin
            taps = mx.stack([taps_dict[v] for v in DSPARK_TAP_VISITS], axis=0)  # [4, T, 2304]
            return h_out, taps
        return h_out, None

    def __call__(
        self,
        input_ids: mx.array,
        cache: Optional[CoastlineInkling2Cache] = None,
        *,
        last_only: bool = True,
        capture_taps: bool = False,
        apply_softcap: bool = True,
        prefill_progress_cb: Optional[Callable[[int, int, float], None]] = None,
        tap_cb: Optional[Callable[[mx.array], None]] = None,
    ):
        """Standard forward: returns `[1, T_out, 200058]` logits (or `(logits, taps)` if `capture_taps`)."""
        h_fin, taps = self.forward_hidden(
            input_ids,
            cache=cache,
            capture_taps=capture_taps,
            last_only=last_only,
            prefill_progress_cb=prefill_progress_cb,
            tap_cb=tap_cb,
        )
        h_eval = h_fin[-1:] if last_only else h_fin
        logits = self.compute_logits(h_eval, apply_softcap=apply_softcap)[None, :, :]
        if capture_taps:
            return logits, taps
        return logits


def resolve_inkling2_weight_path(model_dir: Path, safetensors_path: Optional[str | Path] = None) -> Path:
    if safetensors_path is not None:
        return Path(safetensors_path).expanduser()
    cands = [
        p for p in sorted(model_dir.glob("*.safetensors"))
        if "speculator" not in p.name.lower() and "dspark" not in p.name.lower() and "mtp" not in p.name.lower()
    ]
    if not cands:
        raise FileNotFoundError(f"No Inkling-2-Mini decoder .safetensors found in {model_dir}")
    # Pick largest safetensors (the 5.49 GB decoder)
    return max(cands, key=lambda p: p.stat().st_size)


def load_coastline_inkling2(
    model_dir: str | Path,
    *,
    safetensors_path: Optional[str | Path] = None,
    persistent_80tg: bool = False,
    kv_quant: str = "auto",
    max_ram_gb: Optional[float] = None,
    verbose: bool = True,
) -> Tuple[CoastlineInkling2Model, Dict[str, Any]]:
    """Load Coastline Inkling-2-Mini zero-padding variable-rate weights into Metal RAM."""
    t0 = time.perf_counter()
    mdir = Path(model_dir).expanduser().resolve()
    wpath = resolve_inkling2_weight_path(mdir, safetensors_path)

    cfg_raw = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    with safe_open(str(wpath), framework="numpy") as sf:
        meta_raw = sf.metadata() or {}
        cl_meta = json.loads(meta_raw.get("coastline", "{}")) if "coastline" in meta_raw else {}
        embed_bpw = float(cl_meta.get("embed_bpw", 1.75))
        # Also detect 2.25 bpw from embed.bits size if metadata stripped
        if "embed_bpw" not in cl_meta and "embed.bits" in sf.keys():
            eb_bytes = int(sf.get_slice("embed.bits").get_shape()[0])
            if eb_bytes == 200064 * 9 * 72:
                embed_bpw = 2.25
        raw_rates: Dict[int, Dict[str, np.ndarray]] = {}
        for l in range(int(cfg_raw.get("text_config", cfg_raw).get("num_hidden_layers", 24))):
            raw_rates[l] = {
                nm: np.array(sf.get_tensor(f"moe.{l}.{nm}.rate"), dtype=np.uint8)
                for nm in ("gate", "up", "down")
            }

    cfg = CoastlineInkling2Config.from_dict(cfg_raw, embed_bpw=embed_bpw)
    eff_kv_quant = resolve_inkling_kv_quant(kv_quant)
    tensors = mx.load(str(wpath), format="safetensors")
    model = CoastlineInkling2Model(
        cfg,
        tensors,
        raw_rates,
        persistent_80tg=persistent_80tg,
        kv_quant=eff_kv_quant,
        max_ram_gb=max_ram_gb,
    )
    mx.eval(model.state)
    mx.synchronize()

    load_sec = time.perf_counter() - t0
    active_gb = float(mx.get_active_memory()) / 1e9 if hasattr(mx, "get_active_memory") else 0.0
    if verbose:
        print(
            f"[Coastline Inkling-2-Mini] Loaded {wpath.name} ({wpath.stat().st_size / 1e9:.3f} GB, "
            f"embed={embed_bpw:.2f} bpw, kv={model.kv_quant}) in {load_sec:.2f}s | Active Metal RAM: {active_gb:.2f} GB"
        )
    manifest = {
        "format": cl_meta.get("format", "coastline_v2_var"),
        "embed_bpw": embed_bpw,
        "kv_quant": model.kv_quant,
        "weights_path": str(wpath),
        "weights_bytes": wpath.stat().st_size,
        "load_sec": round(load_sec, 3),
        "active_memory_gb": round(active_gb, 3),
    }
    return model, manifest


__all__ = [
    "CoastlineInkling2Cache",
    "CoastlineInkling2Config",
    "CoastlineInkling2Layer",
    "CoastlineInkling2Model",
    "CoastlineVariableLinear",
    "CoastlineVariableMoEProj",
    "DSPARK_TAP_VISITS",
    "VisitKVCache",
    "inkling_moe_count_sort",
    "load_coastline_inkling2",
    "resolve_inkling2_weight_path",
    "resolve_inkling_kv_quant",
    "resolve_inkling_loop_cache_mode",
    "resolve_inkling_moe_panels",
    "resolve_prefill_moe_topk",
]
