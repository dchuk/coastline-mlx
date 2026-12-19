"""Zero-COW HotSessionPool prefix cache & boot Metal shader warmup for Coastline Qwen4.

Provides:
  - `eval_qwen4_cache`: single batched `mx.eval` across all 4 Qwen4 cache components
    (GDN `ArraysCache`, attention `KVCache`/`TQ4KVCache`, QSA `idx_caches`, Layer-2 `ple_cache`).
  - `Qwen4CacheSnapshot`, `snapshot_qwen4_cache`, `rewind_qwen4_cache`: O(1) zero-COW
    snapshot/rewind that NEVER retains extra references to KV or `pooled_keys` buffers,
    preventing MLX Copy-on-Write duplication during subsequent decode.
  - `HotSessionPool`: thread-safe LRU multi-slot session pool supporting exact `hot_live`
    prefix extension, `checkpoint_rewind` on prompt divergence/edit, cancel rewind recovery,
    and fail-closed offset validation.
  - `warmup_qwen4_engine`: zero-pollution boot Metal shader pre-warming on a local throwaway
    cache (T=512 prefill, T=1 decode, and optional DFlash2 B=8 tapped verify + draft + rollback).
"""

from __future__ import annotations

import inspect
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np


# ==============================================================================
# 1. Batched Materialization (Zero Lazy Graph Leaks)
# ==============================================================================


def _collect_mx_arrays(obj: Any, out: List[mx.array]) -> None:
    """Recursively collect all `mx.array` leaves from nested lists, tuples, and dicts."""
    if isinstance(obj, mx.array):
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_mx_arrays(item, out)
    elif isinstance(obj, dict):
        for val in obj.values():
            _collect_mx_arrays(val, out)


def _clear_mlx_cache() -> None:
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()


def _clone_mx_array(arr: mx.array) -> mx.array:
    """Return an independent MLX array descriptor so subsequent in-place slice updates
    (`arr[p:end] = ...` -> MLX `overwrite_descriptor`) never alias or corrupt the copy.
    """
    if hasattr(mx, "copy"):
        return mx.copy(arr)
    return mx.array(arr)


def _is_inkling2_cache(cache: Any) -> bool:
    return hasattr(cache, "kv") and hasattr(cache, "k_conv") and hasattr(cache, "mlp_conv")


def _get_cache_offset(cache: Any) -> int:
    if hasattr(cache, "offset"):
        return int(cache.offset)
    layer_caches = cache.layer_caches if hasattr(cache, "layer_caches") else cache
    for c in layer_caches:
        if hasattr(c, "offset") and hasattr(c, "trim"):
            return int(c.offset)
    return 0


def _is_gdn_cache(layer_cache: Any) -> bool:
    return hasattr(layer_cache, "cache") and not hasattr(layer_cache, "offset")


def _is_attn_cache(layer_cache: Any) -> bool:
    return hasattr(layer_cache, "offset") and hasattr(layer_cache, "trim")


def eval_qwen4_cache(cache: Any) -> None:
    """Evaluate all lazy MLX arrays across any Coastline cache (Qwen4, Loyal, or Inkling2)."""
    if cache is None:
        return

    if _is_inkling2_cache(cache):
        arrays: List[mx.array] = []
        _collect_mx_arrays(cache.state, arrays)
        if arrays:
            mx.eval(*arrays)
        return

    arrays = []
    layer_caches = cache.layer_caches if hasattr(cache, "layer_caches") else cache
    for c in layer_caches:
        if hasattr(c, "state"):
            _collect_mx_arrays(c.state, arrays)
        elif hasattr(c, "cache"):
            _collect_mx_arrays(c.cache, arrays)

    idx_caches = getattr(cache, "idx_caches", None)
    if isinstance(idx_caches, dict):
        for d in idx_caches.values():
            if not isinstance(d, dict):
                continue
            for key in ("pooled_keys", "partial_keys", "quest_bounds"):
                arr = d.get(key)
                if isinstance(arr, mx.array):
                    arrays.append(arr)
            pending = d.get("pending_chunks")
            if pending:
                for chunk in pending:
                    if isinstance(chunk, mx.array):
                        arrays.append(chunk)

    ple_cache = getattr(cache, "ple_cache", None)
    if isinstance(ple_cache, dict):
        for key in ("conv_state", "ngram_ctx_mx"):
            arr = ple_cache.get(key)
            if isinstance(arr, mx.array):
                arrays.append(arr)

    if arrays:
        mx.eval(*arrays)


# ==============================================================================
# 2. Zero-COW O(1) Snapshot & Rewind
# ==============================================================================


@dataclass
class Qwen4CacheSnapshot:
    """Zero-COW snapshot of a Qwen4 hybrid cache for O(1) rewind.

    Stores:
      - `offset`: global token offset (`int(cache.offset)`).
      - `gdn_states`: per-GDN-layer shallow copy of `[conv_state, ssm_state]`.
      - `attn_offsets`: per-attention-layer integer offset ONLY (NEVER holds KV buffer refs).
      - `idx_states`: per-QSA-layer `(n_pooled, partial_keys, pending_chunks)` (NEVER holds `pooled_keys` refs).
      - `ple_state`: Layer-2 PLE state (`ngram_ctx` copy, `ngram_ctx_mx`, `ngram_ctx_gpu_dirty`, `conv_state`).
    """

    offset: int
    gdn_states: Dict[int, List[Optional[mx.array]]]
    attn_offsets: Dict[int, int]
    idx_states: Dict[int, Tuple[int, Optional[mx.array], List[mx.array]]]
    ple_state: Dict[str, Any]
    inkling_state: Optional[Dict[str, Any]] = None

    @property
    def approx_bytes(self) -> int:
        """Approximate device/host bytes retained by recurrent GDN, QSA tail, PLE, or Inkling states."""
        total = 0
        for state_list in self.gdn_states.values():
            for arr in state_list:
                if isinstance(arr, mx.array):
                    total += int(arr.nbytes)
        for _n_pooled, partial, pending in self.idx_states.values():
            if isinstance(partial, mx.array):
                total += int(partial.nbytes)
            for chunk in pending:
                if isinstance(chunk, mx.array):
                    total += int(chunk.nbytes)
        for val in self.ple_state.values():
            if isinstance(val, (mx.array, np.ndarray)):
                total += int(val.nbytes)
        if self.inkling_state is not None:
            for key in ("k_conv", "v_conv", "attn_conv", "mlp_conv"):
                for arr in self.inkling_state.get(key, ()):
                    if isinstance(arr, mx.array):
                        total += int(arr.nbytes)
            for _off, _ptr, rk, rv in self.inkling_state.get("kv_meta", ()):
                if isinstance(rk, mx.array):
                    total += int(rk.nbytes)
                if isinstance(rv, mx.array):
                    total += int(rv.nbytes)
        return total


def snapshot_qwen4_cache(cache: Any) -> Qwen4CacheSnapshot:
    """Capture an O(1) zero-COW snapshot of `cache` (Qwen4, Loyal, or Inkling2)."""
    from coastline_mlx.model import flush_hybrid_cache

    flush_hybrid_cache(cache)
    eval_qwen4_cache(cache)

    offset = _get_cache_offset(cache)
    if _is_inkling2_cache(cache):
        # Global visits store ONLY integer offset (true zero-COW); local circular rings store
        # independent MLX array copies so subsequent in-place ring slice updates
        # (`kv.k[p:end] = ...` -> MLX overwrite_descriptor) never mutate saved snapshots.
        kv_meta: List[Tuple[int, int, Optional[mx.array], Optional[mx.array]]] = []
        ring_clones: List[mx.array] = []
        for kv in cache.kv:
            if kv.is_ring:
                sk = _clone_mx_array(kv.k)
                sv = _clone_mx_array(kv.v)
                kv_meta.append((int(kv.offset), int(kv.ring_ptr), sk, sv))
                ring_clones.append(sk)
                ring_clones.append(sv)
            else:
                kv_meta.append((int(kv.offset), int(kv.ring_ptr), None, None))
        if ring_clones:
            mx.eval(*ring_clones)
        inkling_state = {
            "kv_meta": kv_meta,
            "k_conv": list(cache.k_conv),
            "v_conv": list(cache.v_conv),
            "attn_conv": list(cache.attn_conv),
            "mlp_conv": list(cache.mlp_conv),
        }
        return Qwen4CacheSnapshot(
            offset=offset,
            gdn_states={},
            attn_offsets={},
            idx_states={},
            ple_state={},
            inkling_state=inkling_state,
        )

    layer_caches = cache.layer_caches if hasattr(cache, "layer_caches") else cache

    gdn_states: Dict[int, List[Optional[mx.array]]] = {}
    attn_offsets: Dict[int, int] = {}
    for i, c in enumerate(layer_caches):
        if _is_gdn_cache(c):
            gdn_states[i] = list(c.cache)
        elif _is_attn_cache(c):
            # ZERO-COW: store ONLY the integer offset; never reference .keys/.values/.k_codes!
            attn_offsets[i] = int(c.offset)

    idx_states: Dict[int, Tuple[int, Optional[mx.array], List[mx.array]]] = {}
    idx_caches = getattr(cache, "idx_caches", None)
    if isinstance(idx_caches, dict):
        for layer_idx, d in idx_caches.items():
            if not isinstance(d, dict):
                continue
            # ZERO-COW: never reference d["pooled_keys"]!
            n_pooled = int(d.get("n_pooled", 0))
            partial_keys = d.get("partial_keys")
            pending_raw = d.get("pending_chunks")
            pending_copy = list(pending_raw) if pending_raw else []
            idx_states[int(layer_idx)] = (n_pooled, partial_keys, pending_copy)

    ple_state: Dict[str, Any] = {}
    ple_cache = getattr(cache, "ple_cache", None)
    if isinstance(ple_cache, dict):
        ngram_ctx = ple_cache.get("ngram_ctx")
        if ngram_ctx is not None:
            ple_state["ngram_ctx"] = (
                ngram_ctx.copy() if hasattr(ngram_ctx, "copy") else np.array(ngram_ctx, copy=True)
            )
        ngram_ctx_mx = ple_cache.get("ngram_ctx_mx")
        if ngram_ctx_mx is not None:
            ple_state["ngram_ctx_mx"] = ngram_ctx_mx
        if "ngram_ctx_gpu_dirty" in ple_cache:
            ple_state["ngram_ctx_gpu_dirty"] = bool(ple_cache["ngram_ctx_gpu_dirty"])
        conv_state = ple_cache.get("conv_state")
        if conv_state is not None:
            ple_state["conv_state"] = conv_state

    return Qwen4CacheSnapshot(
        offset=offset,
        gdn_states=gdn_states,
        attn_offsets=attn_offsets,
        idx_states=idx_states,
        ple_state=ple_state,
    )


def rewind_qwen4_cache(cache: Any, snap: Qwen4CacheSnapshot) -> None:
    """Rewind a live Coastline cache (Qwen4, Loyal, or Inkling2) in-place back to `snap` in O(1)."""
    cur_offset = _get_cache_offset(cache)
    if snap.offset < 0 or snap.offset > cur_offset:
        raise ValueError(
            f"Cannot rewind cache from offset {cur_offset} to snapshot offset {snap.offset}"
        )

    if _is_inkling2_cache(cache):
        if snap.inkling_state is None:
            raise ValueError("Snapshot does not contain Inkling2 state")
        kv_meta = snap.inkling_state["kv_meta"]
        if len(kv_meta) != len(cache.kv):
            raise ValueError(f"Inkling2 visit count mismatch: {len(kv_meta)} vs {len(cache.kv)}")
        # Pre-validate all visits before mutating cache so failures are atomic and fail-closed.
        for i, (s_off, s_ptr, s_k, s_v) in enumerate(kv_meta):
            kv = cache.kv[i]
            if s_off < 0 or s_off > int(kv.offset):
                raise ValueError(f"Cannot rewind Inkling2 visit {i} from {kv.offset} to {s_off}")
            if kv.is_ring:
                w = int(kv.window)
                if w <= 0 or not (0 <= int(s_ptr) < w):
                    raise ValueError(
                        f"Invalid Inkling2 ring_ptr={s_ptr} for visit {i} (window={w})"
                    )
                if s_k is None or s_v is None:
                    raise ValueError(f"Missing Inkling2 local-ring snapshot tensors for visit {i}")
            elif int(s_ptr) != 0:
                raise ValueError(f"Non-zero ring_ptr={s_ptr} for non-ring Inkling2 visit {i}")

        restored_rings: List[mx.array] = []
        for i, (s_off, s_ptr, s_k, s_v) in enumerate(kv_meta):
            kv = cache.kv[i]
            kv.offset = int(s_off)
            kv.ring_ptr = int(s_ptr)
            if kv.is_ring and s_k is not None and s_v is not None:
                # Clone on restore too so the snapshot stays immutable across multiple rewinds.
                rk = _clone_mx_array(s_k)
                rv = _clone_mx_array(s_v)
                kv.k = rk
                kv.v = rv
                restored_rings.append(rk)
                restored_rings.append(rv)
        if restored_rings:
            mx.eval(*restored_rings)
        cache.k_conv = list(snap.inkling_state["k_conv"])
        cache.v_conv = list(snap.inkling_state["v_conv"])
        cache.attn_conv = list(snap.inkling_state["attn_conv"])
        cache.mlp_conv = list(snap.inkling_state["mlp_conv"])
        if hasattr(cache, "_rollback_snap"):
            cache._rollback_snap = None
        new_off = _get_cache_offset(cache)
        if new_off != snap.offset:
            raise RuntimeError(f"Inkling2 cache rewind offset mismatch: expected {snap.offset}, got {new_off}")
        return

    layer_caches = cache.layer_caches if hasattr(cache, "layer_caches") else cache
    n_layers = len(layer_caches)

    # Validate all layer/indexer preconditions before mutating so failures leave cache untouched.
    for layer_idx, snap_off in snap.attn_offsets.items():
        if layer_idx < 0 or layer_idx >= n_layers:
            raise ValueError(
                f"Snapshot attention layer index {layer_idx} out of range (n_layers={n_layers})"
            )
        c = layer_caches[layer_idx]
        if not _is_attn_cache(c):
            raise ValueError(f"Layer {layer_idx} is not a trimmable attention cache")
        cur_layer_off = int(c.offset)
        if snap_off < 0 or snap_off > cur_layer_off:
            raise ValueError(
                f"Cannot rewind attention layer {layer_idx} from offset {cur_layer_off} to {snap_off}"
            )

    for layer_idx in snap.gdn_states:
        if layer_idx < 0 or layer_idx >= n_layers:
            raise ValueError(
                f"Snapshot GDN layer index {layer_idx} out of range (n_layers={n_layers})"
            )
        if not _is_gdn_cache(layer_caches[layer_idx]):
            raise ValueError(f"Layer {layer_idx} is not a GDN ArraysCache")

    idx_caches = getattr(cache, "idx_caches", None)
    if isinstance(idx_caches, dict):
        for layer_idx, (snap_n_pooled, _saved_partial, _saved_pending) in snap.idx_states.items():
            if snap_n_pooled < 0:
                raise ValueError(
                    f"Invalid snapshot n_pooled={snap_n_pooled} for layer {layer_idx}"
                )
            if snap_n_pooled > 0:
                d = idx_caches.get(layer_idx)
                if not isinstance(d, dict):
                    raise ValueError(
                        f"Missing idx_cache for layer {layer_idx} with snap_n_pooled={snap_n_pooled}"
                    )
                cur_n_pooled = int(d.get("n_pooled", 0))
                pk = d.get("pooled_keys")
                if pk is None or cur_n_pooled < snap_n_pooled or int(pk.shape[1]) < snap_n_pooled:
                    raise ValueError(
                        f"Cannot rewind idx_cache[{layer_idx}] to n_pooled={snap_n_pooled} "
                        f"(current n_pooled={cur_n_pooled})"
                    )

    # 1. Restore GDN ArraysCaches (fresh shallow list copy so snapshot remains reusable).
    for layer_idx, saved_gdn in snap.gdn_states.items():
        layer_caches[layer_idx].cache = list(saved_gdn)
        if hasattr(layer_caches[layer_idx], "_pending_replay"):
            layer_caches[layer_idx]._pending_replay = None

    # 2. Trim attention caches in O(1) (works for both KVCache and TQ4KVCache).
    for layer_idx, snap_off in snap.attn_offsets.items():
        c = layer_caches[layer_idx]
        delta = int(c.offset) - snap_off
        if delta > 0:
            c.trim(delta)

    # 3. Restore QSA indexer caches without duplicating pooled_keys.
    if isinstance(idx_caches, dict):
        for layer_idx, (snap_n_pooled, saved_partial, saved_pending) in snap.idx_states.items():
            d = idx_caches.get(layer_idx)
            if d is None:
                d = {}
                idx_caches[layer_idx] = d
            d["n_pooled"] = int(snap_n_pooled)
            if snap_n_pooled == 0:
                d.pop("pooled_keys", None)
            d["partial_keys"] = saved_partial
            d["pending_chunks"] = list(saved_pending)

    # 4. Restore Layer-2 PLE cache (copying ngram_ctx and popping keys absent in snapshot).
    ple_cache = getattr(cache, "ple_cache", None)
    if isinstance(ple_cache, dict):
        saved_ngram_ctx = snap.ple_state.get("ngram_ctx")
        if saved_ngram_ctx is not None:
            ple_cache["ngram_ctx"] = (
                saved_ngram_ctx.copy()
                if hasattr(saved_ngram_ctx, "copy")
                else np.array(saved_ngram_ctx, copy=True)
            )
        else:
            ple_cache.pop("ngram_ctx", None)

        saved_ngram_ctx_mx = snap.ple_state.get("ngram_ctx_mx")
        if saved_ngram_ctx_mx is not None:
            ple_cache["ngram_ctx_mx"] = saved_ngram_ctx_mx
        else:
            ple_cache.pop("ngram_ctx_mx", None)

        if "ngram_ctx_gpu_dirty" in snap.ple_state:
            ple_cache["ngram_ctx_gpu_dirty"] = bool(snap.ple_state["ngram_ctx_gpu_dirty"])
        else:
            ple_cache.pop("ngram_ctx_gpu_dirty", None)

        saved_conv_state = snap.ple_state.get("conv_state")
        if saved_conv_state is not None:
            ple_cache["conv_state"] = saved_conv_state
        else:
            ple_cache.pop("conv_state", None)

    # 5. Post-condition invariant verification.
    new_offset = _get_cache_offset(cache)
    if new_offset != snap.offset:
        raise RuntimeError(
            f"Qwen4 cache rewind offset mismatch: expected {snap.offset}, got {new_offset}"
        )


# ==============================================================================
# 3. Multi-Slot LRU HotSessionPool (RAM-Tier Budgets, Parked Side, Fork Guard)
# ==============================================================================

_MIB: int = 1024 * 1024
_GIB: int = 1024 * 1024 * 1024

EPHEMERAL_SIDE_MAX_TOKENS: int = 2_048
PROTECTED_HOT_MIN_TOKENS: int = 2_048
MAX_INPLACE_REWIND_FOR_FORK: int = 4_096
GDN_STATE_EST_BYTES: int = 72 * _MIB
EST_BYTES_PER_TOKEN_TQ4: int = 6_400
EST_BYTES_PER_TOKEN_BF16: int = 25_600


def _host_ram_gib() -> float:
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            return float(page_size * phys_pages) / float(_GIB)
    except Exception:
        pass
    return 0.0


def default_hot_pool_limits(ram_gib: Optional[float] = None) -> Dict[str, int]:
    """Compute RAM-tier `HotSessionPool` limits matching `oxil` `memory.rs` / `hot_pool.rs`.

    Tiers:
      - `max_slots`: `1` (`<=28G`), `2` (`<=40G`), `3` (`<=56G`), `4` (`>56G`)
      - `max_checkpoints`: `3` (`<=40G`), `4` (`>40G`)
      - `max_pool_bytes`: `1.5 GiB` (`<=28G`), `2 GiB` (`<=34G`), `3 GiB` (`<=40G`),
        `4 GiB` (`<=56G`), `clamp(RAM/10, 6 GiB, 32 GiB)` (`>56G`)
    """
    gib = _host_ram_gib() if ram_gib is None else float(ram_gib)
    if gib <= 0.0:
        return {
            "max_slots": 4,
            "max_checkpoints": 4,
            "max_pool_bytes": 6 * _GIB,
        }
    if gib <= 28.0:
        max_slots = 1
    elif gib <= 40.0:
        max_slots = 2
    elif gib <= 56.0:
        max_slots = 3
    else:
        max_slots = 4

    max_checkpoints = 3 if gib <= 40.0 else 4

    if gib <= 28.0:
        max_pool_bytes = 1_536 * _MIB
    elif gib <= 34.0:
        max_pool_bytes = 2 * _GIB
    elif gib <= 40.0:
        max_pool_bytes = 3 * _GIB
    elif gib <= 56.0:
        max_pool_bytes = 4 * _GIB
    else:
        tenth = int((gib * _GIB) // 10)
        max_pool_bytes = max(6 * _GIB, min(32 * _GIB, tenth))

    return {
        "max_slots": max_slots,
        "max_checkpoints": max_checkpoints,
        "max_pool_bytes": max_pool_bytes,
    }


def estimate_slot_bytes(
    n_tokens: int,
    kv_quant: str = "tq4",
    n_checkpoints: int = 0,
) -> int:
    """Estimate resident device bytes for a live session slot plus unshared rewind checkpoints."""
    n_tok = max(0, int(n_tokens))
    n_cp = max(0, int(n_checkpoints))
    q = str(kv_quant or "tq4").strip().lower()
    per_tok = EST_BYTES_PER_TOKEN_TQ4 if q in ("tq4", "4bit", "q4") else EST_BYTES_PER_TOKEN_BF16
    return n_tok * per_tok + GDN_STATE_EST_BYTES + n_cp * GDN_STATE_EST_BYTES


def _cache_tensor_bytes(cache: Any) -> int:
    """Best-effort sum of materialized MLX array bytes in `cache` without triggering eval."""
    if cache is None:
        return 0
    arrs: List[mx.array] = []
    if _is_inkling2_cache(cache):
        for kv in getattr(cache, "kv", ()):
            for attr in ("k", "v", "k_codes", "k_scales", "v_codes", "v_scales", "k_qjl", "k_qjl_scales"):
                a = getattr(kv, attr, None)
                if isinstance(a, mx.array):
                    arrs.append(a)
        for cname in ("k_conv", "v_conv", "attn_conv", "mlp_conv"):
            for a in getattr(cache, cname, ()):
                if isinstance(a, mx.array):
                    arrs.append(a)
    else:
        layers = cache.layer_caches if hasattr(cache, "layer_caches") else (
            cache if isinstance(cache, (list, tuple)) else ()
        )
        for c in layers:
            for attr in ("keys", "values", "k_codes", "k_scales", "v_codes", "v_scales"):
                a = getattr(c, attr, None)
                if isinstance(a, mx.array):
                    arrs.append(a)
            gdn_list = getattr(c, "cache", None)
            if isinstance(gdn_list, (list, tuple)):
                for a in gdn_list:
                    if isinstance(a, mx.array):
                        arrs.append(a)
        idx_caches = getattr(cache, "idx_caches", None)
        if isinstance(idx_caches, dict):
            for d in idx_caches.values():
                if not isinstance(d, dict):
                    continue
                for k in ("pooled_keys", "partial_keys", "quest_bounds"):
                    a = d.get(k)
                    if isinstance(a, mx.array):
                        arrs.append(a)
                for ch in d.get("pending_chunks") or ():
                    if isinstance(ch, mx.array):
                        arrs.append(ch)
        ple_cache = getattr(cache, "ple_cache", None)
        if isinstance(ple_cache, dict):
            for k in ("conv_state", "ngram_ctx_mx"):
                a = ple_cache.get(k)
                if isinstance(a, mx.array):
                    arrs.append(a)
    total = 0
    seen: set[int] = set()
    for a in arrs:
        aid = id(a)
        if aid not in seen:
            seen.add(aid)
            try:
                total += int(a.nbytes)
            except Exception:
                pass
    return total


class HotSessionCheckpoint(NamedTuple):
    """Saved prefix boundary checkpoint inside a `HotSessionSlot`."""

    offset: int
    cache_snap: Qwen4CacheSnapshot
    ring_snap: Optional[Any] = None


@dataclass
class HotSessionSlot:
    """Single resident live session slot holding Qwen4 cache, optional DFlash2 ring, and checkpoints."""

    slot_id: int
    cache: Any
    ring: Optional[Any] = None
    tokens: List[int] = field(default_factory=list)
    checkpoints: List[HotSessionCheckpoint] = field(default_factory=list)
    last_used: float = field(default_factory=time.monotonic)
    last_used_seq: int = 0
    in_use: bool = False
    _ephemeral: bool = False

    @property
    def dflash_ring(self) -> Optional[Any]:
        return self.ring

    @dflash_ring.setter
    def dflash_ring(self, value: Optional[Any]) -> None:
        self.ring = value

    def approx_bytes(self, kv_quant: str = "tq4") -> int:
        """Approximate resident device bytes for this slot (live cache + unshared checkpoints)."""
        if self.cache is None and not self.tokens:
            return 0
        live_len = len(self.tokens)
        unshared_cps = [cp for cp in self.checkpoints if cp.offset < live_len]
        actual = _cache_tensor_bytes(self.cache)
        for cp in unshared_cps:
            try:
                actual += int(cp.cache_snap.approx_bytes)
            except Exception:
                pass
        est = estimate_slot_bytes(live_len, kv_quant=kv_quant, n_checkpoints=len(unshared_cps))
        return max(actual, est)


@dataclass
class AcquiredSession:
    """Lease returned by `HotSessionPool.acquire` and finalized via `HotSessionPool.commit`."""

    slot: HotSessionSlot
    cache: Any
    ring: Optional[Any]
    prefix_len: int
    match_mode: str  # "hot_live" | "checkpoint_rewind" | "disk_warm" | "parked_side" | "cold"
    pre_turn_snap: Optional[Qwen4CacheSnapshot] = None
    pre_turn_ring_snap: Optional[Any] = None
    parked_side: bool = False
    forked_new_slot: bool = False
    _committed: bool = False

    @property
    def dflash_ring(self) -> Optional[Any]:
        return self.ring


def prune_extra_checkpoints(extra_checkpoints: List[Any], max_keep: int = 4) -> int:
    """Bound an in-flight `extra_checkpoints` list during long prefill, releasing dropped refs immediately.

    Preserves checkpoint `0` (root/turn-0) and the most recent `max_keep - 1` checkpoints in-place.
    Returns the number of pruned checkpoint entries.
    """
    limit = max(0, int(max_keep))
    n = len(extra_checkpoints)
    if limit == 0:
        if n > 0:
            extra_checkpoints.clear()
        return n
    if n <= limit:
        return 0
    drop_end = n - (limit - 1)
    dropped = drop_end - 1
    del extra_checkpoints[1:drop_end]
    return dropped


def _release_slot_refs(slot: HotSessionSlot) -> None:
    slot.cache = None
    slot.ring = None
    slot.tokens.clear()
    slot.checkpoints.clear()
    slot.in_use = False


def _snapshot_ring(ring: Optional[Any]) -> Optional[Any]:
    if ring is not None and hasattr(ring, "snapshot"):
        return ring.snapshot()
    return None


def _restore_ring(ring: Optional[Any], ring_snap: Optional[Any]) -> None:
    if ring is None or ring_snap is None:
        return
    if hasattr(ring, "rewind"):
        ring.rewind(ring_snap)
    elif hasattr(ring, "restore"):
        ring.restore(ring_snap)


def _materialize_ring(ring: Optional[Any]) -> None:
    if ring is not None and hasattr(ring, "materialize"):
        ring.materialize()


class HotSessionPool:
    """Thread-safe LRU pool of live Coastline sessions with zero-COW checkpoints, RAM-tier budgets, SSD Warm Start, and cancel recovery."""

    estimate_slot_bytes = staticmethod(estimate_slot_bytes)

    def __init__(
        self,
        max_slots: int = 2,
        max_checkpoints: int = 6,
        *,
        disk_cache: Optional[Any] = None,
        max_pool_bytes: Optional[int] = None,
        kv_quant: str = "tq4",
    ) -> None:
        if int(max_slots) < 1:
            raise ValueError(f"max_slots must be >= 1, got {max_slots}")
        if int(max_checkpoints) < 0:
            raise ValueError(f"max_checkpoints must be >= 0, got {max_checkpoints}")
        self.max_slots = int(max_slots)
        self.max_checkpoints = int(max_checkpoints)
        self.max_pool_bytes: Optional[int] = (
            int(max_pool_bytes) if (max_pool_bytes is not None and int(max_pool_bytes) > 0) else None
        )
        self.kv_quant = str(kv_quant or "tq4")
        self._disk_cache = disk_cache

        self._lock = threading.RLock()
        self._slots: List[HotSessionSlot] = []
        self._next_slot_id = 1
        self._use_seq = 0

        self._hits = 0
        self._rewinds = 0
        self._disk_hits = 0
        self._misses = 0
        self._cancels_rewound = 0
        self._parked_side_count = 0
        self._fork_new_slot_count = 0

    @classmethod
    def for_host_memory(
        cls,
        *,
        ram_gib: Optional[float] = None,
        max_slots: Optional[int] = None,
        max_checkpoints: Optional[int] = None,
        max_pool_bytes: Optional[int] = None,
        disk_cache: Optional[Any] = None,
        kv_quant: str = "tq4",
    ) -> "HotSessionPool":
        """Construct a `HotSessionPool` with RAM-tier defaults from `default_hot_pool_limits()`."""
        limits = default_hot_pool_limits(ram_gib=ram_gib)
        eff_slots = limits["max_slots"] if max_slots is None else max(1, int(max_slots))
        eff_cps = limits["max_checkpoints"] if max_checkpoints is None else max(0, int(max_checkpoints))
        eff_bytes = limits["max_pool_bytes"] if max_pool_bytes is None else int(max_pool_bytes)
        return cls(
            max_slots=eff_slots,
            max_checkpoints=eff_cps,
            disk_cache=disk_cache,
            max_pool_bytes=eff_bytes,
            kv_quant=kv_quant,
        )

    def _total_bytes_locked(self) -> int:
        return sum(s.approx_bytes(self.kv_quant) for s in self._slots)

    def total_bytes(self) -> int:
        """Return total approximate device bytes retained across all resident pool slots."""
        with self._lock:
            return self._total_bytes_locked()

    def _evict_for_new_slot_locked(
        self,
        incoming_tokens: int,
        *,
        kv_quant: Optional[str] = None,
        exclude_slot: Optional[HotSessionSlot] = None,
    ) -> int:
        incoming_est = estimate_slot_bytes(incoming_tokens, kv_quant=kv_quant or self.kv_quant, n_checkpoints=0)
        evicted = 0
        while True:
            over_slots = len(self._slots) >= self.max_slots
            over_bytes = (
                self.max_pool_bytes is not None
                and (self._total_bytes_locked() + incoming_est) > self.max_pool_bytes
            )
            if not (over_slots or over_bytes):
                break
            idle = [s for s in self._slots if (not s.in_use and s is not exclude_slot)]
            if not idle:
                break
            victim = min(idle, key=lambda s: (s.last_used, s.last_used_seq))
            self._slots.remove(victim)
            _release_slot_refs(victim)
            evicted += 1
        if evicted > 0:
            _clear_mlx_cache()
        return evicted

    def evict_for_new_slot(
        self,
        incoming_tokens: int,
        *,
        kv_quant: Optional[str] = None,
    ) -> int:
        """Evict oldest LRU slots BEFORE prefill allocates when slot count or `max_pool_bytes` would overflow."""
        with self._lock:
            return self._evict_for_new_slot_locked(incoming_tokens, kv_quant=kv_quant)

    def _evict_lru_for_parked_side_locked(self, incoming_est_bytes: int) -> int:
        if self.max_pool_bytes is None or not self._slots:
            return 0
        inc = max(0, int(incoming_est_bytes))
        if (self._total_bytes_locked() + inc) <= self.max_pool_bytes:
            return 0

        mru = max(self._slots, key=lambda s: (s.last_used, s.last_used_seq))
        trimmed_any = False
        evicted_slots = 0

        # 1. Trim unshared rewind checkpoints on older idle LRU slots first.
        lru_slots = sorted(
            (s for s in self._slots if (not s.in_use and s is not mru)),
            key=lambda s: (s.last_used, s.last_used_seq),
        )
        for slot in lru_slots:
            if (self._total_bytes_locked() + inc) <= self.max_pool_bytes:
                break
            live_len = len(slot.tokens)
            before = len(slot.checkpoints)
            slot.checkpoints = [cp for cp in slot.checkpoints if cp.offset == live_len]
            if len(slot.checkpoints) < before:
                trimmed_any = True

        # 2. Evict oldest idle LRU slots while ALWAYS keeping at least 1 MRU slot (`len(self._slots) > 1`).
        while len(self._slots) > 1 and (self._total_bytes_locked() + inc) > self.max_pool_bytes:
            idle_lru = [s for s in self._slots if (not s.in_use and s is not mru)]
            if not idle_lru:
                break
            victim = min(idle_lru, key=lambda s: (s.last_used, s.last_used_seq))
            self._slots.remove(victim)
            _release_slot_refs(victim)
            evicted_slots += 1

        # 3. If still over budget with only MRU remaining, trim its unshared checkpoints while keeping MRU live.
        if (self._total_bytes_locked() + inc) > self.max_pool_bytes and not mru.in_use:
            live_len = len(mru.tokens)
            before = len(mru.checkpoints)
            mru.checkpoints = [cp for cp in mru.checkpoints if cp.offset == live_len]
            if len(mru.checkpoints) < before:
                trimmed_any = True

        if trimmed_any or evicted_slots > 0:
            _clear_mlx_cache()
        return evicted_slots

    def evict_lru_for_parked_side(self, incoming_est_bytes: int) -> int:
        """Trim unshared checkpoints and evict older LRU slots for a `parked_side` call while ALWAYS keeping the MRU slot."""
        with self._lock:
            return self._evict_lru_for_parked_side_locked(incoming_est_bytes)

    def should_park_side_request(
        self,
        incoming_len: int,
        *,
        hot_len: Optional[int] = None,
    ) -> bool:
        """Return True when a short ephemeral side call should park instead of evicting a warm session.

        Exact `oxil` guard: `hot_len >= 2048`, `incoming_len <= 2048`, and `2 * incoming_len <= hot_len`.
        """
        inc = max(0, int(incoming_len))
        if hot_len is None:
            with self._lock:
                hl = max((len(s.tokens) for s in self._slots), default=0)
        else:
            hl = max(0, int(hot_len))
        return (
            hl >= PROTECTED_HOT_MIN_TOKENS
            and inc <= EPHEMERAL_SIDE_MAX_TOKENS
            and (2 * inc) <= hl
        )

    def should_fork_new_slot(
        self,
        slot_len: int,
        rewind_prefix_len: int,
        *,
        slot: Optional[HotSessionSlot] = None,
        has_other_slot: Optional[bool] = None,
    ) -> bool:
        """Return True when in-place rewind would discard > 4096 tokens and another slot is free/evictable."""
        discarded = max(0, int(slot_len) - int(rewind_prefix_len))
        if discarded <= MAX_INPLACE_REWIND_FOR_FORK:
            return False
        if has_other_slot is not None:
            return bool(has_other_slot)
        with self._lock:
            if self.max_slots <= 1:
                return False
            if len(self._slots) < self.max_slots:
                return True
            if slot is not None:
                return any(
                    (not s.in_use)
                    and (s is not slot)
                    and ((s.last_used, s.last_used_seq) < (slot.last_used, slot.last_used_seq))
                    for s in self._slots
                )
            return len(self._slots) > 1

    def trim_checkpoints_all(self) -> int:
        """Drop all unshared rewind checkpoints across every slot while keeping live trailing sessions intact."""
        dropped = 0
        with self._lock:
            for slot in self._slots:
                live_len = len(slot.tokens)
                before = len(slot.checkpoints)
                slot.checkpoints = [cp for cp in slot.checkpoints if cp.offset == live_len]
                dropped += before - len(slot.checkpoints)
            if dropped > 0:
                _clear_mlx_cache()
        return dropped

    def evict_lru_keeping_mru(self) -> int:
        """Evict all older idle LRU slots while preserving the single MRU active conversation."""
        dropped = 0
        with self._lock:
            if len(self._slots) <= 1:
                return 0
            mru = max(self._slots, key=lambda s: (s.last_used, s.last_used_seq))
            victims = [s for s in self._slots if (not s.in_use and s is not mru)]
            victims.sort(key=lambda s: (s.last_used, s.last_used_seq))
            for victim in victims:
                self._slots.remove(victim)
                _release_slot_refs(victim)
                dropped += 1
            if dropped > 0:
                _clear_mlx_cache()
        return dropped

    def evict_all(self) -> int:
        """Evict every idle resident hot session slot (Hard-pressure last resort)."""
        dropped = 0
        with self._lock:
            victims = [s for s in self._slots if not s.in_use]
            for victim in victims:
                self._slots.remove(victim)
                _release_slot_refs(victim)
                dropped += 1
            if dropped > 0:
                _clear_mlx_cache()
        return dropped

    def persist_prefix(self, tokens: Sequence[int], cache: Any) -> bool:
        """Persist an evaluated prefix state asynchronously to SSD Warm Start cache (if enabled)."""
        if self._disk_cache is None or cache is None:
            return False
        tok_list = [int(t) for t in tokens]
        if not tok_list or _get_cache_offset(cache) != len(tok_list):
            return False
        eval_qwen4_cache(cache)
        return bool(self._disk_cache.save_async(tok_list, cache))

    def flush_disk(self, timeout: float = 10.0) -> None:
        if self._disk_cache is not None and hasattr(self._disk_cache, "flush"):
            self._disk_cache.flush(timeout=timeout)

    def close_disk(self, timeout: float = 5.0) -> None:
        if self._disk_cache is None:
            return
        if hasattr(self._disk_cache, "close"):
            self._disk_cache.close(timeout=timeout)
        elif hasattr(self._disk_cache, "flush"):
            self._disk_cache.flush(timeout=timeout)

    def prune_extra_checkpoints(
        self,
        checkpoints: Sequence[Tuple[Qwen4CacheSnapshot, Optional[Any]]],
    ) -> List[Tuple[Qwen4CacheSnapshot, Optional[Any]]]:
        """Prune an in-flight `(cache_snap, ring_snap)` list in-place to `self.max_checkpoints`."""
        if self.max_checkpoints <= 0 or not checkpoints:
            return []
        by_off: Dict[int, Tuple[Qwen4CacheSnapshot, Optional[Any]]] = {}
        for cp_snap, cp_ring in checkpoints:
            if cp_snap is None:
                continue
            off = int(cp_snap.offset)
            if off > 0:
                by_off[off] = (cp_snap, cp_ring)
        ordered = [by_off[off] for off in sorted(by_off)]
        if len(ordered) <= self.max_checkpoints:
            return ordered
        if self.max_checkpoints == 1:
            return [ordered[-1]]
        return [ordered[0]] + ordered[-(self.max_checkpoints - 1) :]

    def _touch_slot_locked(self, slot: HotSessionSlot) -> None:
        self._use_seq += 1
        slot.last_used = time.monotonic()
        slot.last_used_seq = self._use_seq

    def _evict_lru_locked(self) -> bool:
        idle = [s for s in self._slots if not s.in_use]
        if not idle:
            return False
        victim = min(idle, key=lambda s: (s.last_used, s.last_used_seq))
        self._slots.remove(victim)
        _release_slot_refs(victim)
        _clear_mlx_cache()
        return True

    def _drop_slot_locked(self, slot: HotSessionSlot) -> None:
        if slot in self._slots:
            self._slots.remove(slot)
        _release_slot_refs(slot)
        _clear_mlx_cache()

    def _record_checkpoint_locked(
        self,
        slot: HotSessionSlot,
        snap: Qwen4CacheSnapshot,
        ring_snap: Optional[Any],
    ) -> None:
        if self.max_checkpoints <= 0:
            return
        cp_off = int(snap.offset)
        if cp_off <= 0 or cp_off >= len(slot.tokens):
            return

        # Deduplicate by offset, keeping the latest snapshot at cp_off.
        cps = [cp for cp in slot.checkpoints if cp.offset != cp_off]
        cps.append(HotSessionCheckpoint(cp_off, snap, ring_snap))
        cps.sort(key=lambda cp: cp.offset)

        if len(cps) > self.max_checkpoints:
            if self.max_checkpoints == 1:
                cps = [cps[-1]]
            else:
                # Keep earliest (system/root) checkpoint + most recent (max_checkpoints - 1) checkpoints.
                cps = [cps[0]] + cps[-(self.max_checkpoints - 1) :]
        slot.checkpoints = cps

    def acquire(
        self,
        prompt_ids: Sequence[int],
        *,
        make_cache_fn: Callable[[], Any],
        make_ring_fn: Optional[Callable[[], Any]] = None,
    ) -> AcquiredSession:
        """Acquire the best reusable session for `prompt_ids` (strictly `< len(prompt_ids)`).

        Priority:
          1. Exact full-slot extension (`match_mode = "hot_live"`): `0 < len(slot.tokens) < len(prompt_ids)`
             with matching prefix and `slot.cache.offset == len(slot.tokens)`.
          2. Checkpoint rewind hit (`match_mode = "checkpoint_rewind"`): longest matching saved
             checkpoint `0 < cp_len < len(prompt_ids)` across all idle slots.
          3. Cold allocation (`match_mode = "cold"`): evicts LRU slot if at capacity and creates fresh cache.
        """
        prompt_list = [int(t) for t in prompt_ids]
        prompt_len = len(prompt_list)

        with self._lock:
            # Find the longest valid reusable prefix strictly < prompt_len.
            # Tuple key: (prefix_len, is_hot_live_tiebreak, last_used, last_used_seq)
            best_key: Optional[Tuple[int, int, float, int]] = None
            best_mode: Optional[str] = None
            best_slot: Optional[HotSessionSlot] = None
            best_cp: Optional[HotSessionCheckpoint] = None

            if prompt_len > 1:
                for slot in self._slots:
                    if slot.in_use or slot.cache is None:
                        continue
                    slot_len = len(slot.tokens)
                    cache_off = _get_cache_offset(slot.cache)

                    # 1. Exact full-slot extension
                    if (
                        0 < slot_len < prompt_len
                        and cache_off == slot_len
                        and prompt_list[:slot_len] == slot.tokens
                    ):
                        cand_key = (slot_len, 1, slot.last_used, slot.last_used_seq)
                        if best_key is None or cand_key > best_key:
                            best_key = cand_key
                            best_mode = "hot_live"
                            best_slot = slot
                            best_cp = None

                    # 2. Checkpoint rewind candidates
                    for cp in slot.checkpoints:
                        cp_len = cp.offset
                        if (
                            0 < cp_len < prompt_len
                            and cp_len <= slot_len
                            and cp.cache_snap.offset == cp_len
                            and cp_len <= cache_off
                            and prompt_list[:cp_len] == slot.tokens[:cp_len]
                        ):
                            cand_key = (cp_len, 0, slot.last_used, slot.last_used_seq)
                            if best_key is None or cand_key > best_key:
                                best_key = cand_key
                                best_mode = "checkpoint_rewind"
                                best_slot = slot
                                best_cp = cp

            # 2b. Check SSD Warm Start cache if RAM missed OR disk holds a strictly longer prefix
            # by at least 64 tokens (so SSD restore latency << recomputing those tokens).
            best_ram_len = int(best_key[0]) if best_key is not None else 0
            disk_cand: Optional[Tuple[int, str]] = None
            if self._disk_cache is not None and prompt_len > 1:
                min_disk_len = 1 if best_ram_len == 0 else (best_ram_len + 64)
                disk_cand = self._disk_cache.find_longest_prefix(
                    prompt_list, min_prefix_len=min_disk_len
                )

            if disk_cand is not None:
                _disk_len, disk_key = disk_cand
                restored = self._disk_cache.restore(disk_key, make_cache_fn)
                if restored is not None:
                    d_cache, d_tokens = restored
                    d_len = len(d_tokens)
                    if 0 < d_len < prompt_len and _get_cache_offset(d_cache) == d_len:
                        self._evict_for_new_slot_locked(prompt_len)
                        ephemeral = len(self._slots) >= self.max_slots
                        ring = make_ring_fn() if make_ring_fn is not None else None
                        if ring is not None and hasattr(ring, "advance_skipped_prefix"):
                            ring.advance_skipped_prefix(d_len)
                        pre_turn_snap = snapshot_qwen4_cache(d_cache)
                        pre_turn_ring_snap = _snapshot_ring(ring)
                        slot_id = self._next_slot_id
                        self._next_slot_id += 1
                        slot = HotSessionSlot(
                            slot_id=slot_id,
                            cache=d_cache,
                            ring=ring,
                            tokens=list(d_tokens),
                            checkpoints=[],
                            in_use=True,
                            _ephemeral=ephemeral,
                        )
                        self._touch_slot_locked(slot)
                        if not ephemeral:
                            self._slots.append(slot)
                        self._disk_hits += 1
                        self._hits += 1
                        return AcquiredSession(
                            slot=slot,
                            cache=d_cache,
                            ring=ring,
                            prefix_len=d_len,
                            match_mode="disk_warm",
                            pre_turn_snap=pre_turn_snap,
                            pre_turn_ring_snap=pre_turn_ring_snap,
                        )

            # Execute matched hot_live reuse
            if best_mode == "hot_live" and best_slot is not None:
                slot = best_slot
                prefix_len = len(slot.tokens)
                if make_ring_fn is not None and slot.ring is None:
                    slot.ring = make_ring_fn()
                    if hasattr(slot.ring, "advance_skipped_prefix"):
                        slot.ring.advance_skipped_prefix(prefix_len)
                pre_turn_snap = snapshot_qwen4_cache(slot.cache)
                pre_turn_ring_snap = _snapshot_ring(slot.ring)
                slot.in_use = True
                self._touch_slot_locked(slot)
                self._hits += 1
                return AcquiredSession(
                    slot=slot,
                    cache=slot.cache,
                    ring=slot.ring,
                    prefix_len=prefix_len,
                    match_mode="hot_live",
                    pre_turn_snap=pre_turn_snap,
                    pre_turn_ring_snap=pre_turn_ring_snap,
                )

            # Execute matched checkpoint_rewind reuse (with fork_new_slot guard when SSD holds shared prefix)
            if best_mode == "checkpoint_rewind" and best_slot is not None and best_cp is not None:
                slot = best_slot
                cp_len, cp_snap, cp_ring_snap = best_cp
                if self.should_fork_new_slot(len(slot.tokens), cp_len, slot=slot) and self._disk_cache is not None:
                    fork_cand = self._disk_cache.find_longest_prefix(
                        prompt_list,
                        min_prefix_len=max(1, cp_len - 256),
                    )
                    if fork_cand is not None:
                        _f_len, f_key = fork_cand
                        restored_fork = self._disk_cache.restore(f_key, make_cache_fn)
                        if restored_fork is not None:
                            f_cache, f_tokens = restored_fork
                            f_tok_len = len(f_tokens)
                            if 0 < f_tok_len < prompt_len and _get_cache_offset(f_cache) == f_tok_len:
                                self._evict_for_new_slot_locked(prompt_len, exclude_slot=slot)
                                ephemeral_fork = len(self._slots) >= self.max_slots
                                f_ring = make_ring_fn() if make_ring_fn is not None else None
                                if f_ring is not None and hasattr(f_ring, "advance_skipped_prefix"):
                                    f_ring.advance_skipped_prefix(f_tok_len)
                                f_pre_snap = snapshot_qwen4_cache(f_cache)
                                f_pre_ring = _snapshot_ring(f_ring)
                                slot_id = self._next_slot_id
                                self._next_slot_id += 1
                                f_slot = HotSessionSlot(
                                    slot_id=slot_id,
                                    cache=f_cache,
                                    ring=f_ring,
                                    tokens=list(f_tokens),
                                    checkpoints=[],
                                    in_use=True,
                                    _ephemeral=ephemeral_fork,
                                )
                                self._touch_slot_locked(f_slot)
                                if not ephemeral_fork:
                                    self._slots.append(f_slot)
                                self._disk_hits += 1
                                self._hits += 1
                                self._fork_new_slot_count += 1
                                return AcquiredSession(
                                    slot=f_slot,
                                    cache=f_cache,
                                    ring=f_ring,
                                    prefix_len=f_tok_len,
                                    match_mode="disk_warm",
                                    pre_turn_snap=f_pre_snap,
                                    pre_turn_ring_snap=f_pre_ring,
                                    forked_new_slot=True,
                                )
                try:
                    rewind_qwen4_cache(slot.cache, cp_snap)
                except (ValueError, RuntimeError):
                    # Fail-closed: drop corrupt slot and fall through to cold allocation.
                    self._drop_slot_locked(slot)
                else:
                    if make_ring_fn is not None and (slot.ring is None or cp_ring_snap is None):
                        slot.ring = make_ring_fn()
                        if hasattr(slot.ring, "advance_skipped_prefix"):
                            slot.ring.advance_skipped_prefix(cp_len)
                        cp_ring_snap = _snapshot_ring(slot.ring)
                    else:
                        _restore_ring(slot.ring, cp_ring_snap)
                    slot.tokens = slot.tokens[:cp_len]
                    slot.checkpoints = [cp for cp in slot.checkpoints if cp.offset <= cp_len]
                    slot.in_use = True
                    self._touch_slot_locked(slot)
                    self._rewinds += 1
                    return AcquiredSession(
                        slot=slot,
                        cache=slot.cache,
                        ring=slot.ring,
                        prefix_len=cp_len,
                        match_mode="checkpoint_rewind",
                        pre_turn_snap=cp_snap,
                        pre_turn_ring_snap=cp_ring_snap,
                    )

            # 3. Cold miss: check parked_side guard so short side calls never evict a warm long session.
            parked = self.should_park_side_request(prompt_len)
            if parked:
                incoming_est = estimate_slot_bytes(
                    prompt_len, kv_quant=self.kv_quant, n_checkpoints=0
                )
                self._evict_lru_for_parked_side_locked(incoming_est)
                ephemeral = True
            else:
                self._evict_for_new_slot_locked(prompt_len)
                ephemeral = len(self._slots) >= self.max_slots

            cache = make_cache_fn()
            ring = make_ring_fn() if make_ring_fn is not None else None
            slot_id = self._next_slot_id
            self._next_slot_id += 1
            slot = HotSessionSlot(
                slot_id=slot_id,
                cache=cache,
                ring=ring,
                tokens=[],
                checkpoints=[],
                in_use=True,
                _ephemeral=ephemeral,
            )
            self._touch_slot_locked(slot)
            if not ephemeral:
                self._slots.append(slot)
            self._misses += 1
            if parked:
                self._parked_side_count += 1
            return AcquiredSession(
                slot=slot,
                cache=cache,
                ring=ring,
                prefix_len=0,
                match_mode="parked_side" if parked else "cold",
                pre_turn_snap=None,
                pre_turn_ring_snap=None,
                parked_side=parked,
            )

    def commit(
        self,
        acquired: AcquiredSession,
        ingested_tokens: Sequence[int] = (),
        *,
        cancelled: bool = False,
        save_checkpoint: bool = True,
        post_prefill_snap: Optional[Qwen4CacheSnapshot] = None,
        post_prefill_ring_snap: Optional[Any] = None,
        extra_checkpoints: Optional[Sequence[Tuple[Qwen4CacheSnapshot, Optional[Any]]]] = None,
    ) -> None:
        """Finalize an acquired session after generation completes or is cancelled."""
        with self._lock:
            if acquired._committed:
                return
            acquired._committed = True

            slot = acquired.slot
            pre_snap = acquired.pre_turn_snap
            pre_ring_snap = acquired.pre_turn_ring_snap
            # Always clear snapshot refs on the lease so unkept snapshots are freed promptly.
            acquired.pre_turn_snap = None
            acquired.pre_turn_ring_snap = None

            if slot._ephemeral:
                _release_slot_refs(slot)
                _clear_mlx_cache()
                return

            if cancelled:
                if pre_snap is not None and slot.cache is not None:
                    try:
                        rewind_qwen4_cache(slot.cache, pre_snap)
                        _restore_ring(slot.ring, pre_ring_snap)
                    except (ValueError, RuntimeError):
                        self._drop_slot_locked(slot)
                        return
                    slot.tokens = slot.tokens[: pre_snap.offset]
                    slot.checkpoints = [
                        cp for cp in slot.checkpoints if cp.offset <= pre_snap.offset
                    ]
                    slot.in_use = False
                    self._touch_slot_locked(slot)
                    self._cancels_rewound += 1
                else:
                    self._drop_slot_locked(slot)
                return

            # Clean completion: fail-closed offset validation!
            ingested_list = [int(t) for t in ingested_tokens]
            cache_off = _get_cache_offset(acquired.cache) if acquired.cache is not None else -1
            if len(ingested_list) == 0 or len(ingested_list) != cache_off:
                self._drop_slot_locked(slot)
                return

            eval_qwen4_cache(acquired.cache)
            _materialize_ring(acquired.ring)

            slot.tokens = ingested_list
            if save_checkpoint:
                if extra_checkpoints:
                    for cp_snap, cp_ring in extra_checkpoints:
                        if cp_snap is not None:
                            self._record_checkpoint_locked(slot, cp_snap, cp_ring)
                if pre_snap is not None:
                    self._record_checkpoint_locked(slot, pre_snap, pre_ring_snap)
                if post_prefill_snap is not None:
                    self._record_checkpoint_locked(
                        slot, post_prefill_snap, post_prefill_ring_snap
                    )
            if self._disk_cache is not None and acquired.cache is not None:
                self._disk_cache.save_async(slot.tokens, acquired.cache)
                disk_snaps: Dict[int, Qwen4CacheSnapshot] = {}
                if extra_checkpoints:
                    for cp_snap, _cp_ring in extra_checkpoints:
                        if cp_snap is not None:
                            off = int(cp_snap.offset)
                            if 0 < off < len(slot.tokens):
                                disk_snaps[off] = cp_snap
                if post_prefill_snap is not None:
                    pf_off = int(post_prefill_snap.offset)
                    if 0 < pf_off < len(slot.tokens):
                        disk_snaps[pf_off] = post_prefill_snap
                if disk_snaps:
                    # Persist earliest root checkpoint first (guaranteeing write-queue priority
                    # even when `max_checkpoints` prunes intermediate checkpoints from RAM), then
                    # remaining checkpoints from longest to shortest for maximal prefix coverage.
                    sorted_offs = sorted(disk_snaps)
                    ordered_offs = [sorted_offs[0]] + list(reversed(sorted_offs[1:]))
                    for off in ordered_offs:
                        self._disk_cache.save_async(
                            slot.tokens[:off],
                            acquired.cache,
                            snapshot=disk_snaps[off],
                        )
            slot.in_use = False
            self._touch_slot_locked(slot)
            # Enforce max_pool_bytes post-commit while keeping the just-committed MRU slot alive.
            if self.max_pool_bytes is not None and len(self._slots) > 1:
                evicted_post = 0
                while len(self._slots) > 1 and self._total_bytes_locked() > self.max_pool_bytes:
                    idle_others = [s for s in self._slots if (not s.in_use and s is not slot)]
                    if not idle_others:
                        break
                    victim = min(idle_others, key=lambda s: (s.last_used, s.last_used_seq))
                    self._slots.remove(victim)
                    _release_slot_refs(victim)
                    evicted_post += 1
                if evicted_post > 0:
                    _clear_mlx_cache()

    def clear(self, *, reset_stats: bool = False) -> None:
        """Evict all resident sessions and release MLX cached buffers."""
        with self._lock:
            for slot in self._slots:
                _release_slot_refs(slot)
            self._slots.clear()
            if reset_stats:
                self._hits = 0
                self._rewinds = 0
                self._disk_hits = 0
                self._misses = 0
                self._cancels_rewound = 0
                self._parked_side_count = 0
                self._fork_new_slot_count = 0
            _clear_mlx_cache()

    def stats(self) -> Dict[str, Any]:
        """Return live pool telemetry and hit/rewind/disk/miss/cancel counters."""
        with self._lock:
            out: Dict[str, Any] = {
                "hits": self._hits,
                "rewinds": self._rewinds,
                "misses": self._misses,
                "cancels_rewound": self._cancels_rewound,
                "active_slots": len(self._slots),
                "max_slots": self.max_slots,
                "cached_tokens_total": sum(len(s.tokens) for s in self._slots),
            }
            if self.max_pool_bytes is not None:
                out["max_pool_bytes"] = self.max_pool_bytes
                out["approx_bytes"] = self._total_bytes_locked()
            if self._parked_side_count > 0:
                out["parked_side"] = self._parked_side_count
            if self._fork_new_slot_count > 0:
                out["forked_new_slots"] = self._fork_new_slot_count
            if self._disk_cache is not None:
                out["disk_hits"] = self._disk_hits
                out["disk"] = self._disk_cache.stats()
            return out


# ==============================================================================
# 4. Zero-Pollution Boot Metal Shader Warmup
# ==============================================================================


def _extract_eos_ids(model: Any) -> set[int]:
    eos_ids: set[int] = set()
    cfg = getattr(model, "config", None)
    if cfg is None:
        return eos_ids
    raw_eos = getattr(cfg, "eos_token_id", None)
    if isinstance(raw_eos, int):
        eos_ids.add(raw_eos)
    elif isinstance(raw_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in raw_eos)
    return eos_ids


def _make_synthetic_tokens(length: int, v_lim: int, eos_ids: set[int], offset_seed: int = 17) -> List[int]:
    out: List[int] = []
    n = max(int(length), 1)
    for i in range(n):
        tok = (i * 131 + offset_seed) % v_lim
        if tok in eos_ids:
            for step in range(1, v_lim):
                cand = (tok + step) % v_lim
                if cand not in eos_ids:
                    tok = cand
                    break
        out.append(tok)
    return out


def _invoke_dflash_append(drafter: Any, taps: Any, ring: Any) -> None:
    sig = inspect.signature(drafter.append_context_hidden)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if params and "ring" in params[0].name.lower():
        drafter.append_context_hidden(ring, taps)
    else:
        drafter.append_context_hidden(taps, ring)


def _invoke_dflash_propose(drafter: Any, model: Any, anchor_id: int, ring: Any) -> Any:
    sig = inspect.signature(drafter.propose_block)
    pos_args: List[Any] = []
    kw_args: Dict[str, Any] = {}
    core_names = {"target", "model", "target_model", "embed", "embed_tokens", "lm_head", "head"}

    for p in sig.parameters.values():
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        name = p.name.lower()
        has_default = p.default is not inspect.Parameter.empty

        matched = True
        val: Any = None
        if name in ("target", "model", "target_model"):
            val = model
        elif name in ("embed", "embed_tokens"):
            val = getattr(model, "embed_tokens", None)
        elif name in ("lm_head", "head"):
            val = getattr(model, "lm_head", None)
        elif "anchor" in name or name in ("token", "tok", "token_id", "tok_id"):
            val = anchor_id
        elif "ring" in name or "cache" in name:
            val = ring
        elif name in ("temp", "temperature"):
            val = 0.0
        else:
            matched = False

        if not has_default:
            if not matched:
                return drafter.propose_block(model, anchor_id, ring)
            if p.kind == inspect.Parameter.KEYWORD_ONLY:
                kw_args[p.name] = val
            else:
                pos_args.append(val)
        elif matched and (name in core_names or "anchor" in name or "ring" in name):
            if p.kind != inspect.Parameter.POSITIONAL_ONLY:
                kw_args[p.name] = val

    if not pos_args and not kw_args:
        return drafter.propose_block(model, anchor_id, ring)
    return drafter.propose_block(*pos_args, **kw_args)


def _eval_arbitrary_outputs(obj: Any) -> None:
    arrays: List[mx.array] = []
    _collect_mx_arrays(obj, arrays)
    if not arrays and hasattr(obj, "__dict__"):
        _collect_mx_arrays(vars(obj), arrays)
    if arrays:
        mx.eval(*arrays)


_WARMUP_FALSY_ENV = frozenset({"0", "false", "no", "off"})


def _warmup_sparse_qsa_enabled() -> bool:
    raw = os.environ.get("COASTLINE_WARMUP_SPARSE_QSA", "1").strip().lower()
    return raw not in _WARMUP_FALSY_ENV


def warmup_qwen4_sparse_qsa(model: Any) -> float:
    """Eagerly compile all `> 2K` sparse QSA & TQ4 Metal PSOs on tiny (~1.5 MB) synthetic tensors.

    Compiles:
      - `qwen4_qsa_pool_aligned`
      - `qwen4_qsa_index_query_norm_rope` (`L_q in (1, 8, 16)`)
      - `qwen4_qsa_indexer_select` (`L_q in (1, 8, 16)`, `kL=32`, `top_k=4`)
      - `qwen4_qsa_dense_gqa8_attention` (`top_blocks != None`, `L_q in (1, 8)`)
      - When `kv_quant == "tq4"`: `tq4_qsa_attention` (`L_q in (1, 8)`) and
        `tq4_qsa_attention_mma` (`L_q=16`, `top_blocks != None`)

    Gated by `COASTLINE_WARMUP_SPARSE_QSA` (default enabled). Guarded with `try/except` so
    mock or tiny synthetic models never break. Returns elapsed duration in milliseconds.
    """
    if not _warmup_sparse_qsa_enabled():
        return 0.0

    t0 = time.perf_counter()
    cfg = getattr(model, "config", None)
    h_q = int(getattr(cfg, "num_attention_heads", 16)) if cfg is not None else 16
    h_kv = int(getattr(cfg, "num_key_value_heads", 2)) if cfg is not None else 2
    head_dim = int(getattr(cfg, "head_dim", 256)) if cfg is not None else 256
    idx_n_heads = int(getattr(cfg, "indexer_n_heads", 4)) if cfg is not None else 4
    idx_head_dim = int(getattr(cfg, "indexer_head_dim", 128)) if cfg is not None else 128
    compress_ratio = int(getattr(cfg, "indexer_compress_ratio", 4)) if cfg is not None else 4
    rotary_dim = int(getattr(cfg, "rotary_dim", 64)) if cfg is not None else 64
    rope_theta = float(getattr(cfg, "rope_theta", 10_000_000.0)) if cfg is not None else 10_000_000.0
    eps = float(getattr(cfg, "rms_norm_eps", 1e-6)) if cfg is not None else 1e-6

    if (
        head_dim != 256
        or h_kv <= 0
        or h_q != h_kv * 8
        or idx_n_heads != 4
        or idx_head_dim != 128
        or compress_ratio != 4
    ):
        return 0.0

    kv_quant_str = str(getattr(model, "kv_quant", "") or "").strip().lower()
    is_tq4 = kv_quant_str in ("tq4", "4bit", "q4")

    outputs: List[mx.array] = []
    try:
        from coastline_mlx.qwen4.qsa_kernels import (
            qwen4_qsa_dense_gqa8_attention,
            qwen4_qsa_index_query_norm_rope,
            qwen4_qsa_indexer_select,
            qwen4_qsa_pool_aligned,
        )

        tq4_attn_fn: Optional[Callable[..., mx.array]] = None
        tq4_mma_fn: Optional[Callable[..., mx.array]] = None
        if is_tq4:
            from coastline_mlx.qwen4.tq4 import (
                tq4_qsa_attention,
                tq4_qsa_attention_mma,
            )

            tq4_attn_fn = tq4_qsa_attention
            tq4_mma_fn = tq4_qsa_attention_mma

        dt = mx.bfloat16
        k_len = 32  # 8 blocks > top_k=4 so real Metal score & bitonic top-k PSOs compile
        top_k = 4
        scale = float(head_dim) ** -0.5

        norm_w = mx.ones((idx_head_dim,), dtype=mx.float32)
        raw_keys = mx.zeros((1, k_len, idx_head_dim), dtype=dt)
        pooled_k = qwen4_qsa_pool_aligned(
            raw_keys,
            norm_w,
            block_offset=0,
            compress_ratio=compress_ratio,
            rotary_dim=rotary_dim,
            rope_theta=rope_theta,
            eps=eps,
        )
        outputs.append(pooled_k)

        k_dense = mx.zeros((1, h_kv, k_len, head_dim), dtype=dt)
        v_dense = mx.zeros((1, h_kv, k_len, head_dim), dtype=dt)
        k_codes = v_codes = k_scales = v_scales = None
        if is_tq4:
            k_codes = mx.zeros((1, h_kv, k_len, head_dim // 2), dtype=mx.uint8)
            v_codes = mx.zeros((1, h_kv, k_len, head_dim // 2), dtype=mx.uint8)
            k_scales = mx.ones((1, h_kv, k_len, head_dim // 64), dtype=mx.float16)
            v_scales = mx.ones((1, h_kv, k_len, head_dim // 64), dtype=mx.float16)

        for l_q in (1, 8, 16):
            past_len = k_len - l_q
            idx_q_raw = mx.zeros((1, l_q, idx_n_heads, idx_head_dim), dtype=dt)
            idx_q = qwen4_qsa_index_query_norm_rope(
                idx_q_raw,
                norm_w,
                past_len,
                rotary_dim=rotary_dim,
                rope_theta=rope_theta,
                eps=eps,
            )
            top_blk = qwen4_qsa_indexer_select(
                idx_q,
                pooled_k,
                past_len,
                top_k=top_k,
                compress_ratio=compress_ratio,
            )
            outputs.append(top_blk)

            q_t = mx.zeros((1, h_q, l_q, head_dim), dtype=dt)
            gate_t = mx.zeros((1, l_q, h_q * head_dim), dtype=dt) if l_q >= 2 else None

            if l_q in (1, 8):
                outputs.append(
                    qwen4_qsa_dense_gqa8_attention(
                        q_t,
                        k_dense,
                        v_dense,
                        past_len=past_len,
                        scale=scale,
                        top_blocks=top_blk,
                        compress_ratio=compress_ratio,
                        gate=gate_t,
                    )
                )
                if is_tq4 and tq4_attn_fn is not None:
                    assert (
                        k_codes is not None
                        and k_scales is not None
                        and v_codes is not None
                        and v_scales is not None
                    )
                    outputs.append(
                        tq4_attn_fn(
                            q_t,
                            k_codes,
                            k_scales,
                            v_codes,
                            v_scales,
                            scale=scale,
                            past_len=past_len,
                            top_blocks=top_blk,
                            compress_ratio=compress_ratio,
                            gate=gate_t,
                        )
                    )
                if l_q == 8:
                    # Also pre-compile sparse+tree Metal PSOs when adaptive spec trees are enabled.
                    try:
                        from coastline_mlx.qwen4.spec_tree import spec_tree_enabled

                        if spec_tree_enabled():
                            tm8 = mx.array([1, 3, 7, 15, 19, 51, 65, 193], dtype=mx.uint32)
                            outputs.append(
                                qwen4_qsa_dense_gqa8_attention(
                                    q_t,
                                    k_dense,
                                    v_dense,
                                    past_len=past_len,
                                    scale=scale,
                                    top_blocks=top_blk,
                                    compress_ratio=compress_ratio,
                                    gate=gate_t,
                                    tree_mask=tm8,
                                )
                            )
                            if is_tq4 and tq4_attn_fn is not None:
                                outputs.append(
                                    tq4_attn_fn(
                                        q_t,
                                        k_codes,
                                        k_scales,
                                        v_codes,
                                        v_scales,
                                        scale=scale,
                                        past_len=past_len,
                                        top_blocks=top_blk,
                                        compress_ratio=compress_ratio,
                                        gate=gate_t,
                                        tree_mask=tm8,
                                    )
                                )
                    except Exception:
                        pass
            elif l_q == 16 and is_tq4 and tq4_mma_fn is not None:
                assert (
                    k_codes is not None
                    and k_scales is not None
                    and v_codes is not None
                    and v_scales is not None
                )
                outputs.append(
                    tq4_mma_fn(
                        q_t,
                        k_codes,
                        k_scales,
                        v_codes,
                        v_scales,
                        scale=scale,
                        past_len=past_len,
                        top_blocks=top_blk,
                        compress_ratio=compress_ratio,
                        gate=gate_t,
                    )
                )

        if outputs:
            mx.eval(*outputs)
    except Exception:
        return 0.0
    finally:
        outputs.clear()
        _clear_mlx_cache()

    return float((time.perf_counter() - t0) * 1000.0)


def warmup_qwen4_engine(
    model: Any,
    *,
    drafter: Optional[Any] = None,
    prefill_len: int = 512,
    decode_steps: int = 2,
) -> Dict[str, float]:
    """Pre-compile Qwen4 Metal shaders at boot using a purely local throwaway cache.

    Warms:
      1. `T=prefill_len` (default 512) prefill across all 3 MoE hybrid buckets + LM head.
      2. `decode_steps` (default 2) `B=1` decode steps (`hc_fuse`, `gdn_v2`, `moe_9slot_split_v2`,
         `fused_ple_gate_conv_t1`, LM head).
      3. Optional DFlash2 `B=8` tapped verify + `append_context_hidden` + `propose_block` +
         `tmp_cache.rollback(1, 8)`.

    Deletes all temporaries and calls `mx.synchronize()`, `mx.clear_cache()`, and
    `mx.reset_peak_memory()` before returning timing telemetry in milliseconds.
    """
    t_total_start = time.perf_counter()
    prefill_ms = 0.0
    decode_ms = 0.0
    dflash_ms = 0.0

    cfg = getattr(model, "config", None)
    vocab_size = int(getattr(cfg, "vocab_size", 32000))
    eos_ids = _extract_eos_ids(model)
    v_lim = max(2, min(vocab_size, 65536))

    tmp_cache: Any = None
    warm_pp: Optional[mx.array] = None
    logits: Optional[mx.array] = None
    y: Optional[mx.array] = None
    ring: Any = None
    verify_toks: Optional[mx.array] = None
    ver_res: Any = None
    h_ver: Any = None
    taps: Any = None
    ver_logits: Any = None
    proposed: Any = None

    try:
        tmp_cache = model.make_cache()

        # 1. Prefill warmup (default T=512 -> compiles all 3 MoE hybrid buckets + prefill path).
        t_pre = time.perf_counter()
        warm_ids = _make_synthetic_tokens(prefill_len, v_lim, eos_ids, offset_seed=17)
        warm_pp = mx.array(warm_ids, dtype=mx.int32)
        logits = model(warm_pp[None, :], cache=tmp_cache, last_only=True)
        y = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32).reshape(1)
        eval_qwen4_cache(tmp_cache)
        mx.eval(y)
        prefill_ms = (time.perf_counter() - t_pre) * 1000.0

        # 2. Decode warmup (default 2 steps -> compiles hc_fuse, gdn_v2, moe_9slot_split_v2, PLE T=1, LM head).
        t_dec = time.perf_counter()
        for _ in range(max(int(decode_steps), 0)):
            logits = model(y[None, :], cache=tmp_cache, last_only=True)
            y = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32).reshape(1)
            eval_qwen4_cache(tmp_cache)
            mx.eval(y)
        decode_ms = (time.perf_counter() - t_dec) * 1000.0

        # 3. Optional DFlash2 B=8 tapped verify + context append + propose_block + rollback(1, 8).
        if (
            drafter is not None
            and hasattr(drafter, "propose_block")
            and hasattr(drafter, "make_ring")
        ):
            t_df = time.perf_counter()
            block_size = int(getattr(getattr(drafter, "config", None), "block_size", 8))
            verify_ids = _make_synthetic_tokens(block_size, v_lim, eos_ids, offset_seed=29)
            verify_toks = mx.array(verify_ids, dtype=mx.int32)[None, :]

            target_layer_ids = drafter.config.target_layer_ids
            tap_mode = getattr(drafter, "tap_mode", "post_next_hc_mix")
            ver_res = model.forward_hidden(
                verify_toks,
                cache=tmp_cache,
                tap_layers=target_layer_ids,
                tap_mode=tap_mode,
                capture_snapshots=True,
            )
            if isinstance(ver_res, tuple) and len(ver_res) >= 2:
                h_ver, taps = ver_res[0], ver_res[1]
            else:
                h_ver, taps = ver_res, None

            if getattr(model, "lm_head", None) is not None and h_ver is not None:
                ver_logits = model.lm_head(h_ver)
                _eval_arbitrary_outputs((ver_logits, taps))
            else:
                _eval_arbitrary_outputs((h_ver, taps))

            ring = drafter.make_ring()
            if taps is not None:
                _invoke_dflash_append(drafter, taps, ring)

            anchor_id = int(y.item()) if y is not None else verify_ids[0]
            proposed = _invoke_dflash_propose(drafter, model, anchor_id, ring)
            _eval_arbitrary_outputs(proposed)
            _materialize_ring(ring)

            if hasattr(tmp_cache, "rollback"):
                tmp_cache.rollback(1, block_size)
                eval_qwen4_cache(tmp_cache)

            # Warm a shorter truncated verify width (B=4) so confidence-truncated verify
            # steps never incur a first-use Metal pipeline stall mid-generation.
            if block_size > 4:
                trunc_w = 4
                trunc_ids = _make_synthetic_tokens(trunc_w, v_lim, eos_ids, offset_seed=43)
                trunc_toks = mx.array(trunc_ids, dtype=mx.int32)[None, :]
                trunc_res = model.forward_hidden(
                    trunc_toks,
                    cache=tmp_cache,
                    tap_layers=target_layer_ids,
                    tap_mode=tap_mode,
                    capture_snapshots=True,
                )
                trunc_h = trunc_res[0] if isinstance(trunc_res, tuple) else trunc_res
                if getattr(model, "lm_head", None) is not None and trunc_h is not None:
                    _eval_arbitrary_outputs(model.lm_head(trunc_h))
                else:
                    _eval_arbitrary_outputs(trunc_res)
                if hasattr(tmp_cache, "rollback"):
                    tmp_cache.rollback(1, trunc_w)
                    eval_qwen4_cache(tmp_cache)

            # Warm adaptive speculative tree Metal PSOs (`s1` & `s3` GDN tree, PLE conv tree,
            # depth-aware RoPE, and tree-masked QSA/TQ4) when enabled on a tree-capable model.
            if getattr(model, "_supports_spec_tree", False) and block_size >= 4:
                try:
                    from coastline_mlx.qwen4.spec_tree import (
                        SpecTreePlan,
                        build_tree_schedule,
                        spec_tree_enabled,
                    )

                    if spec_tree_enabled():
                        warm_tree_specs = [
                            ([-1, 0, 1, 0], 4),  # max_fork_slots=1 -> compiles GDN tree_s1
                        ]
                        if block_size >= 8:
                            warm_tree_specs.append(
                                ([-1, 0, 1, 2, 1, 4, 0, 6], 8)  # max_fork_slots=2 -> compiles GDN tree_s3
                            )
                        for parents_w, w_len in warm_tree_specs:
                            t_ids = _make_synthetic_tokens(w_len, v_lim, eos_ids, offset_seed=61 + w_len)
                            d_w, m_w, ls_w, ss_w, ms_w = build_tree_schedule(parents_w)
                            t_plan = SpecTreePlan(
                                tokens=t_ids,
                                parents=parents_w,
                                depths=d_w,
                                ancestor_masks=m_w,
                                load_slots=ls_w,
                                save_slots=ss_w,
                                max_fork_slots=ms_w,
                                is_tree=True,
                            )
                            t_res = model.forward_hidden(
                                mx.array([t_ids], dtype=mx.int32),
                                cache=tmp_cache,
                                tap_layers=target_layer_ids,
                                tap_mode=tap_mode,
                                capture_snapshots=True,
                                tree_plan=t_plan,
                            )
                            _eval_arbitrary_outputs(t_res)
                            if hasattr(tmp_cache, "rollback"):
                                tmp_cache.rollback(1, w_len)
                                eval_qwen4_cache(tmp_cache)
                except Exception:
                    pass

            dflash_ms = (time.perf_counter() - t_df) * 1000.0

        # 4. Eagerly pre-compile `> 2K` sparse QSA & TQ4 Metal PSOs (gated by COASTLINE_WARMUP_SPARSE_QSA).
        if _warmup_sparse_qsa_enabled():
            warmup_qwen4_sparse_qsa(model)
    finally:
        # Release all local tensor/cache references before clearing MLX memory pools.
        del (
            warm_pp,
            logits,
            y,
            tmp_cache,
            ring,
            verify_toks,
            ver_res,
            h_ver,
            taps,
            ver_logits,
            proposed,
        )
        if hasattr(mx, "synchronize"):
            mx.synchronize()
        _clear_mlx_cache()
        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()

    total_ms = (time.perf_counter() - t_total_start) * 1000.0
    return {
        "prefill_ms": float(prefill_ms),
        "decode_ms": float(decode_ms),
        "dflash_ms": float(dflash_ms),
        "total_ms": float(total_ms),
    }


__all__ = [
    "EPHEMERAL_SIDE_MAX_TOKENS",
    "PROTECTED_HOT_MIN_TOKENS",
    "MAX_INPLACE_REWIND_FOR_FORK",
    "GDN_STATE_EST_BYTES",
    "default_hot_pool_limits",
    "estimate_slot_bytes",
    "eval_qwen4_cache",
    "Qwen4CacheSnapshot",
    "snapshot_qwen4_cache",
    "rewind_qwen4_cache",
    "prune_extra_checkpoints",
    "HotSessionCheckpoint",
    "HotSessionSlot",
    "AcquiredSession",
    "HotSessionPool",
    "warmup_qwen4_sparse_qsa",
    "warmup_qwen4_engine",
]
