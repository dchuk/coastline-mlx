"""Warm Start SSD Disk Cache for Universal Coastline MLX Session Persistence.

Persists exact KV, GDN recurrent, QSA indexer, PLE, and Inkling short-conv session
states to disk in native MLX `.safetensors` format using a non-blocking background
writer thread and LRU disk-space eviction.

Supports all three Coastline model cache types:
  - `CoastlineInkling2Cache` (40 local ring KV + 8 global KV + 48x4 short-conv states)
  - `CoastlineQwen4Cache` (30 GDN + 10 KVCache/TQ4KVCache + QSA `idx_caches` + Layer-2 `ple_cache`)
  - Hybrid list caches (`LoyalQwen38Model`, `CoastlineQwen38Model`: GDN `ArraysCache` + `KVCache`/`TQ4KVCache`)

Safety guarantees:
  - Strict model fingerprint isolation (`<cache_dir>/<fingerprint_16hex>/`): a state
    saved by one model, weight mode, or KV quant can never be loaded by another.
  - Atomic writes (`tmp -> os.replace`) so interrupted processes never leave corrupt files.
  - Fail-closed restore: any schema mismatch, missing tensor, or offset mismatch silently
    falls back to cold prefill.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import mlx.core as mx
import numpy as np


def compute_model_fingerprint(
    model: Any,
    *,
    model_id: str = "",
) -> str:
    """Compute a deterministic 16-hex fingerprint uniquely identifying model + quant + KV format."""
    cfg = getattr(model, "config", None)
    parts: Dict[str, Any] = {
        "cls": type(model).__name__,
        "model_id": str(model_id),
        "kv_quant": str(getattr(model, "kv_quant", "bf16")),
        "weight_mode": str(getattr(model, "weight_mode", "")),
        "exact_fp16": bool(getattr(model, "exact_fp16", False)),
    }
    if cfg is not None:
        for attr in (
            "hidden_size",
            "num_hidden_layers",
            "vocab_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "linear_num_value_heads",
            "linear_value_head_dim",
            "num_visits",
        ):
            val = getattr(cfg, attr, None)
            if val is not None:
                parts[attr] = val
    raw = json.dumps(parts, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _tokens_hash(tokens: Sequence[int]) -> str:
    h = hashlib.blake2b(digest_size=12)
    # Encode as compact 32-bit little-endian stream
    arr = np.asarray(tokens, dtype=np.int32)
    h.update(arr.tobytes())
    return h.hexdigest()


def _is_inkling2_cache(cache: Any) -> bool:
    return hasattr(cache, "kv") and hasattr(cache, "k_conv") and hasattr(cache, "mlp_conv")


def _is_tq4_cache(c: Any) -> bool:
    return hasattr(c, "k_codes") and hasattr(c, "k_scales") and hasattr(c, "v_codes")


def _is_kv_cache(c: Any) -> bool:
    return hasattr(c, "offset") and hasattr(c, "trim") and hasattr(c, "keys") and hasattr(c, "values")


def _is_gdn_cache(c: Any) -> bool:
    return hasattr(c, "cache") and not hasattr(c, "offset")


def _get_offset(cache: Any) -> int:
    if hasattr(cache, "offset"):
        return int(cache.offset)
    layers = cache.layer_caches if hasattr(cache, "layer_caches") else cache
    for c in layers:
        if hasattr(c, "offset") and hasattr(c, "trim"):
            return int(c.offset)
    return 0


def serialize_cache_to_tensors(
    cache: Any,
) -> Tuple[str, Dict[str, Any], Dict[str, mx.array]]:
    """Extract compact, exact `(cache_kind, meta_dict, tensor_dict)` from any supported cache.

    Trims pre-allocated KV buffers to their live `offset` so disk footprint is minimal.
    Caller must have materialized all arrays in `cache` beforehand.
    """
    from coastline_mlx.model import flush_hybrid_cache

    flush_hybrid_cache(cache)
    tensors: Dict[str, mx.array] = {}
    meta: Dict[str, Any] = {"offset": _get_offset(cache)}

    if _is_inkling2_cache(cache):
        visits_meta: List[Dict[str, Any]] = []
        for i, kv in enumerate(cache.kv):
            off = int(kv.offset)
            w = int(kv.window)
            is_ring = bool(kv.is_ring)
            ptr = int(kv.ring_ptr)
            is_tq4 = hasattr(kv, "to_disk_arrays")
            vm: Dict[str, Any] = {
                "is_ring": is_ring,
                "window": w,
                "offset": off,
                "ring_ptr": ptr,
                "kv_fmt": "tq4" if is_tq4 else "fp16",
            }
            if is_tq4:
                vm["use_qjl"] = bool(getattr(kv, "use_qjl", False))
            visits_meta.append(vm)
            if is_tq4:
                if off > 0:
                    for k_name, arr in kv.to_disk_arrays(offset=off).items():
                        tensors[f"kv.{i}.{k_name}"] = mx.contiguous(arr)
            elif is_ring:
                keep = w if off >= w else off
                if keep > 0:
                    tensors[f"kv.{i}.k"] = mx.contiguous(kv.k[:keep])
                    tensors[f"kv.{i}.v"] = mx.contiguous(kv.v[:keep])
            else:
                if off > 0:
                    tensors[f"kv.{i}.k"] = mx.contiguous(kv.k[:off])
                    tensors[f"kv.{i}.v"] = mx.contiguous(kv.v[:off])
            tensors[f"k_conv.{i}"] = mx.contiguous(cache.k_conv[i])
            tensors[f"v_conv.{i}"] = mx.contiguous(cache.v_conv[i])
            tensors[f"attn_conv.{i}"] = mx.contiguous(cache.attn_conv[i])
            tensors[f"mlp_conv.{i}"] = mx.contiguous(cache.mlp_conv[i])
        meta["visits"] = visits_meta
        return "inkling2", meta, tensors

    is_qwen4 = hasattr(cache, "layer_caches")
    layer_caches = cache.layer_caches if is_qwen4 else list(cache)
    layers_meta: List[Dict[str, Any]] = []

    for i, c in enumerate(layer_caches):
        if _is_gdn_cache(c):
            entry: Dict[str, Any] = {"kind": "gdn", "n": len(c.cache)}
            present: List[int] = []
            for j, arr in enumerate(c.cache):
                if isinstance(arr, mx.array):
                    tensors[f"layer.{i}.gdn.{j}"] = mx.contiguous(arr)
                    present.append(j)
            entry["present"] = present
            layers_meta.append(entry)
        elif _is_tq4_cache(c):
            off = int(c.offset)
            layers_meta.append({"kind": "tq4", "offset": off, "step": int(getattr(c, "step", 256))})
            if off > 0 and c.k_codes is not None:
                tensors[f"layer.{i}.k_codes"] = mx.contiguous(c.k_codes[:, :, :off, :])
                tensors[f"layer.{i}.k_scales"] = mx.contiguous(c.k_scales[:, :, :off, :])
                tensors[f"layer.{i}.v_codes"] = mx.contiguous(c.v_codes[:, :, :off, :])
                tensors[f"layer.{i}.v_scales"] = mx.contiguous(c.v_scales[:, :, :off, :])
        elif _is_kv_cache(c):
            off = int(c.offset)
            layers_meta.append({"kind": "kv", "offset": off})
            if off > 0 and c.keys is not None and c.values is not None:
                tensors[f"layer.{i}.k"] = mx.contiguous(c.keys[:, :, :off, :])
                tensors[f"layer.{i}.v"] = mx.contiguous(c.values[:, :, :off, :])
        else:
            raise ValueError(f"Unsupported layer cache type at index {i}: {type(c).__name__}")

    meta["layers"] = layers_meta

    if is_qwen4:
        idx_meta: Dict[str, Any] = {}
        idx_caches = getattr(cache, "idx_caches", None)
        if isinstance(idx_caches, dict):
            for lidx, d in idx_caches.items():
                if not isinstance(d, dict):
                    continue
                n_pooled = int(d.get("n_pooled", 0))
                im: Dict[str, Any] = {"n_pooled": n_pooled}
                pk = d.get("pooled_keys")
                if n_pooled > 0 and isinstance(pk, mx.array):
                    tensors[f"idx.{lidx}.pooled_keys"] = mx.contiguous(pk[:, :n_pooled, :])
                    im["has_pooled"] = True
                part = d.get("partial_keys")
                if isinstance(part, mx.array):
                    tensors[f"idx.{lidx}.partial_keys"] = mx.contiguous(part)
                    im["has_partial"] = True
                pend = d.get("pending_chunks") or []
                im["n_pending"] = len(pend)
                for pi, ch in enumerate(pend):
                    if isinstance(ch, mx.array):
                        tensors[f"idx.{lidx}.pend.{pi}"] = mx.contiguous(ch)
                idx_meta[str(lidx)] = im
        meta["idx"] = idx_meta

        ple_meta: Dict[str, Any] = {}
        ple_cache = getattr(cache, "ple_cache", None)
        if isinstance(ple_cache, dict):
            ng = ple_cache.get("ngram_ctx")
            if ng is not None:
                ple_meta["ngram_ctx"] = np.asarray(ng, dtype=np.int64).tolist()
            conv_s = ple_cache.get("conv_state")
            if isinstance(conv_s, mx.array):
                tensors["ple.conv_state"] = mx.contiguous(conv_s)
                ple_meta["has_conv"] = True
        meta["ple"] = ple_meta
        return "qwen4", meta, tensors

    return "hybrid_list", meta, tensors


def serialize_snapshot_to_tensors(
    cache: Any,
    snap: Any,
) -> Tuple[str, Dict[str, Any], Dict[str, mx.array]]:
    """Serialize an earlier `Qwen4CacheSnapshot` using KV slices from `cache` (zero TTFT cost!).

    Called AFTER generation finishes so SSD persistence of system-prompt checkpoints never
    delays Time-To-First-Token on Turn 1.
    """
    off = int(snap.offset)
    from coastline_mlx.model import flush_hybrid_cache

    flush_hybrid_cache(cache)
    tensors: Dict[str, mx.array] = {}
    meta: Dict[str, Any] = {"offset": off}

    if _is_inkling2_cache(cache):
        if snap.inkling_state is None:
            raise ValueError("Missing inkling_state on snapshot")
        kv_meta = snap.inkling_state["kv_meta"]
        visits_meta: List[Dict[str, Any]] = []
        for i, (s_off, s_ptr, s_k, s_v) in enumerate(kv_meta):
            kv = cache.kv[i]
            w = int(kv.window)
            is_ring = bool(kv.is_ring)
            is_tq4 = hasattr(kv, "to_disk_arrays")
            vm = {
                "is_ring": is_ring,
                "window": w,
                "offset": int(s_off),
                "ring_ptr": int(s_ptr),
                "kv_fmt": "tq4" if is_tq4 else "fp16",
            }
            if is_tq4:
                vm["use_qjl"] = bool(getattr(kv, "use_qjl", False))
            visits_meta.append(vm)
            if is_tq4:
                if s_off > 0:
                    for k_name, arr in kv.to_disk_arrays(offset=int(s_off)).items():
                        tensors[f"kv.{i}.{k_name}"] = mx.contiguous(arr)
            elif is_ring:
                k_src = s_k if s_k is not None else kv.k
                v_src = s_v if s_v is not None else kv.v
                keep = w if s_off >= w else int(s_off)
                if keep > 0:
                    tensors[f"kv.{i}.k"] = mx.contiguous(k_src[:keep])
                    tensors[f"kv.{i}.v"] = mx.contiguous(v_src[:keep])
            else:
                if s_off > 0:
                    tensors[f"kv.{i}.k"] = mx.contiguous(kv.k[: int(s_off)])
                    tensors[f"kv.{i}.v"] = mx.contiguous(kv.v[: int(s_off)])
            tensors[f"k_conv.{i}"] = mx.contiguous(snap.inkling_state["k_conv"][i])
            tensors[f"v_conv.{i}"] = mx.contiguous(snap.inkling_state["v_conv"][i])
            tensors[f"attn_conv.{i}"] = mx.contiguous(snap.inkling_state["attn_conv"][i])
            tensors[f"mlp_conv.{i}"] = mx.contiguous(snap.inkling_state["mlp_conv"][i])
        meta["visits"] = visits_meta
        return "inkling2", meta, tensors

    is_qwen4 = hasattr(cache, "layer_caches")
    layer_caches = cache.layer_caches if is_qwen4 else list(cache)
    layers_meta: List[Dict[str, Any]] = []
    for i, c in enumerate(layer_caches):
        if _is_gdn_cache(c):
            saved = snap.gdn_states.get(i, [])
            present: List[int] = []
            for j, arr in enumerate(saved):
                if isinstance(arr, mx.array):
                    tensors[f"layer.{i}.gdn.{j}"] = mx.contiguous(arr)
                    present.append(j)
            layers_meta.append({"kind": "gdn", "n": len(saved), "present": present})
        elif _is_tq4_cache(c):
            s_off = int(snap.attn_offsets.get(i, off))
            layers_meta.append({"kind": "tq4", "offset": s_off, "step": int(getattr(c, "step", 256))})
            if s_off > 0 and c.k_codes is not None:
                tensors[f"layer.{i}.k_codes"] = mx.contiguous(c.k_codes[:, :, :s_off, :])
                tensors[f"layer.{i}.k_scales"] = mx.contiguous(c.k_scales[:, :, :s_off, :])
                tensors[f"layer.{i}.v_codes"] = mx.contiguous(c.v_codes[:, :, :s_off, :])
                tensors[f"layer.{i}.v_scales"] = mx.contiguous(c.v_scales[:, :, :s_off, :])
        elif _is_kv_cache(c):
            s_off = int(snap.attn_offsets.get(i, off))
            layers_meta.append({"kind": "kv", "offset": s_off})
            if s_off > 0 and c.keys is not None and c.values is not None:
                tensors[f"layer.{i}.k"] = mx.contiguous(c.keys[:, :, :s_off, :])
                tensors[f"layer.{i}.v"] = mx.contiguous(c.values[:, :, :s_off, :])
        else:
            raise ValueError(f"Unsupported layer cache type at index {i}: {type(c).__name__}")
    meta["layers"] = layers_meta

    if is_qwen4:
        idx_meta: Dict[str, Any] = {}
        idx_caches = getattr(cache, "idx_caches", None) or {}
        for lidx, (n_pooled, part, pend) in snap.idx_states.items():
            im: Dict[str, Any] = {"n_pooled": int(n_pooled)}
            d = idx_caches.get(lidx)
            pk = d.get("pooled_keys") if isinstance(d, dict) else None
            if n_pooled > 0 and isinstance(pk, mx.array):
                tensors[f"idx.{lidx}.pooled_keys"] = mx.contiguous(pk[:, : int(n_pooled), :])
                im["has_pooled"] = True
            if isinstance(part, mx.array):
                tensors[f"idx.{lidx}.partial_keys"] = mx.contiguous(part)
                im["has_partial"] = True
            im["n_pending"] = len(pend)
            for pi, ch in enumerate(pend):
                if isinstance(ch, mx.array):
                    tensors[f"idx.{lidx}.pend.{pi}"] = mx.contiguous(ch)
            idx_meta[str(lidx)] = im
        meta["idx"] = idx_meta

        ple_meta: Dict[str, Any] = {}
        ng = snap.ple_state.get("ngram_ctx")
        if ng is not None:
            ple_meta["ngram_ctx"] = np.asarray(ng, dtype=np.int64).tolist()
        conv_s = snap.ple_state.get("conv_state")
        if isinstance(conv_s, mx.array):
            tensors["ple.conv_state"] = mx.contiguous(conv_s)
            ple_meta["has_conv"] = True
        meta["ple"] = ple_meta
        return "qwen4", meta, tensors

    return "hybrid_list", meta, tensors


def deserialize_tensors_into_cache(
    cache: Any,
    cache_kind: str,
    meta: Dict[str, Any],
    tensors: Dict[str, mx.array],
) -> None:
    """Hydrate a freshly allocated `cache` from serialized `(cache_kind, meta, tensors)`."""
    expected_off = int(meta["offset"])

    if cache_kind == "inkling2":
        if not _is_inkling2_cache(cache):
            raise ValueError("Target cache is not a CoastlineInkling2Cache")
        visits_meta = meta["visits"]
        if len(visits_meta) != len(cache.kv):
            raise ValueError(f"Visit count mismatch: {len(visits_meta)} vs {len(cache.kv)}")
        for i, vm in enumerate(visits_meta):
            kv = cache.kv[i]
            off = int(vm["offset"])
            w = int(vm["window"])
            is_ring = bool(vm["is_ring"])
            ptr = int(vm["ring_ptr"])
            kv_fmt = str(vm.get("kv_fmt", "fp16"))
            is_tq4 = hasattr(kv, "from_disk_arrays")
            if (kv_fmt == "tq4") != is_tq4:
                raise ValueError(f"Visit {i} KV format mismatch: disk={kv_fmt}, cache={'tq4' if is_tq4 else 'fp16'}")
            if bool(kv.is_ring) != is_ring or (is_ring and int(kv.window) != w):
                raise ValueError(f"Visit {i} ring/window mismatch")
            kv.offset = off
            kv.ring_ptr = ptr
            if is_tq4:
                if off > 0:
                    prefix = f"kv.{i}."
                    sub = {k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)}
                    kv.from_disk_arrays(sub, off)
                else:
                    kv.offset = 0
            elif is_ring:
                keep = w if off >= w else off
                if keep > 0:
                    k_t = tensors[f"kv.{i}.k"]
                    v_t = tensors[f"kv.{i}.v"]
                    if keep == w:
                        kv.k = k_t
                        kv.v = v_t
                    else:
                        kv.k = mx.zeros((w, kv.n_kv, kv.head_dim), dtype=k_t.dtype)
                        kv.v = mx.zeros((w, kv.n_kv, kv.head_dim), dtype=v_t.dtype)
                        kv.k[:keep] = k_t
                        kv.v[:keep] = v_t
            else:
                if off > 0:
                    k_t = tensors[f"kv.{i}.k"]
                    v_t = tensors[f"kv.{i}.v"]
                    cap = max(kv.STEP, ((off + kv.STEP - 1) // kv.STEP) * kv.STEP)
                    kv.k = mx.zeros((cap, kv.n_kv, kv.head_dim), dtype=k_t.dtype)
                    kv.v = mx.zeros((cap, kv.n_kv, kv.head_dim), dtype=v_t.dtype)
                    kv.k[:off] = k_t
                    kv.v[:off] = v_t
            cache.k_conv[i] = tensors[f"k_conv.{i}"]
            cache.v_conv[i] = tensors[f"v_conv.{i}"]
            cache.attn_conv[i] = tensors[f"attn_conv.{i}"]
            cache.mlp_conv[i] = tensors[f"mlp_conv.{i}"]
        if _get_offset(cache) != expected_off:
            raise ValueError(f"Inkling restored offset mismatch: {_get_offset(cache)} != {expected_off}")
        return

    is_qwen4 = cache_kind == "qwen4"
    layer_caches = cache.layer_caches if hasattr(cache, "layer_caches") else cache
    layers_meta = meta["layers"]
    if len(layers_meta) != len(layer_caches):
        raise ValueError(f"Layer count mismatch: {len(layers_meta)} vs {len(layer_caches)}")

    for i, lm in enumerate(layers_meta):
        c = layer_caches[i]
        kind = lm["kind"]
        if kind == "gdn":
            if not _is_gdn_cache(c):
                raise ValueError(f"Layer {i} expected GDN cache")
            n = int(lm["n"])
            present = set(int(x) for x in lm["present"])
            c.cache = [
                tensors[f"layer.{i}.gdn.{j}"] if j in present else None
                for j in range(n)
            ]
        elif kind == "tq4":
            if not _is_tq4_cache(c):
                raise ValueError(f"Layer {i} expected TQ4KVCache")
            off = int(lm["offset"])
            if off > 0:
                k_c = tensors[f"layer.{i}.k_codes"]
                k_s = tensors[f"layer.{i}.k_scales"]
                v_c = tensors[f"layer.{i}.v_codes"]
                v_s = tensors[f"layer.{i}.v_scales"]
                step = int(getattr(c, "step", 256))
                cap = ((off + step - 1) // step) * step
                if cap > off:
                    pad = cap - off
                    B, n_kv, _, d_c = k_c.shape
                    d_s = int(k_s.shape[-1])
                    k_c = mx.concatenate([k_c, mx.zeros((B, n_kv, pad, d_c), dtype=k_c.dtype)], axis=2)
                    v_c = mx.concatenate([v_c, mx.zeros((B, n_kv, pad, d_c), dtype=v_c.dtype)], axis=2)
                    k_s = mx.concatenate([k_s, mx.zeros((B, n_kv, pad, d_s), dtype=k_s.dtype)], axis=2)
                    v_s = mx.concatenate([v_s, mx.zeros((B, n_kv, pad, d_s), dtype=v_s.dtype)], axis=2)
                c.k_codes = k_c
                c.k_scales = k_s
                c.v_codes = v_c
                c.v_scales = v_s
                c.offset = off
            else:
                c.offset = 0
        elif kind == "kv":
            if not _is_kv_cache(c):
                raise ValueError(f"Layer {i} expected KVCache")
            off = int(lm["offset"])
            if off > 0:
                k_t = tensors[f"layer.{i}.k"]
                v_t = tensors[f"layer.{i}.v"]
                step = int(getattr(c, "step", 256))
                cap = ((off + step - 1) // step) * step
                if cap > off:
                    pad = cap - off
                    B, n_kv, _, d_k = k_t.shape
                    d_v = int(v_t.shape[-1])
                    k_t = mx.concatenate([k_t, mx.zeros((B, n_kv, pad, d_k), dtype=k_t.dtype)], axis=2)
                    v_t = mx.concatenate([v_t, mx.zeros((B, n_kv, pad, d_v), dtype=v_t.dtype)], axis=2)
                c.keys = k_t
                c.values = v_t
                c.offset = off
            else:
                c.offset = 0
        else:
            raise ValueError(f"Unknown layer kind: {kind}")

    if is_qwen4:
        idx_caches = getattr(cache, "idx_caches", None)
        if isinstance(idx_caches, dict):
            idx_caches.clear()
            for lidx_s, im in meta.get("idx", {}).items():
                lidx = int(lidx_s)
                d: Dict[str, Any] = {"n_pooled": int(im["n_pooled"]), "pending_chunks": []}
                if im.get("has_pooled"):
                    d["pooled_keys"] = tensors[f"idx.{lidx_s}.pooled_keys"]
                if im.get("has_partial"):
                    d["partial_keys"] = tensors[f"idx.{lidx_s}.partial_keys"]
                for pi in range(int(im.get("n_pending", 0))):
                    d["pending_chunks"].append(tensors[f"idx.{lidx_s}.pend.{pi}"])
                idx_caches[lidx] = d

        ple_cache = getattr(cache, "ple_cache", None)
        if isinstance(ple_cache, dict):
            ple_meta = meta.get("ple", {})
            if "ngram_ctx" in ple_meta:
                ng = np.asarray(ple_meta["ngram_ctx"], dtype=np.int64)
                ple_cache["ngram_ctx"] = ng
                ple_cache["ngram_ctx_mx"] = mx.array(ng, dtype=mx.int64)
                ple_cache["ngram_ctx_gpu_dirty"] = False
            if ple_meta.get("has_conv"):
                ple_cache["conv_state"] = tensors["ple.conv_state"]

    if _get_offset(cache) != expected_off:
        raise ValueError(f"Restored cache offset mismatch: {_get_offset(cache)} != {expected_off}")


@dataclass
class _DiskEntry:
    key: str
    tokens: List[int]
    cache_kind: str
    meta: Dict[str, Any]
    safetensors_path: Path
    json_path: Path
    nbytes: int
    last_used: float


class WarmDiskCache:
    """Background LRU SSD cache for exact Warm Start session persistence across restarts."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        fingerprint: str,
        max_disk_bytes: int = 4 * 1024**3,
        min_tokens: int = 64,
        max_queue_size: int = 16,
    ) -> None:
        self.root = Path(cache_dir).expanduser().resolve() / str(fingerprint)
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint = str(fingerprint)
        self.max_disk_bytes = max(64 * 1024**2, int(max_disk_bytes))
        self.min_tokens = max(1, int(min_tokens))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._entries: Dict[str, _DiskEntry] = {}
        self._pending: Dict[str, Tuple[List[int], float]] = {}
        self._disk_hits: int = 0
        self._disk_writes: int = 0
        self._disk_evictions: int = 0

        self._write_q: queue.Queue[Optional[Tuple[str, List[int], str, Dict[str, Any], Dict[str, mx.array]]]] = (
            queue.Queue(maxsize=max(4, int(max_queue_size)))
        )
        self._writer = threading.Thread(
            target=self._writer_loop, name="coastline-warm-disk", daemon=True
        )
        self._load_index()
        self._writer.start()

    def _load_index(self) -> None:
        for jp in self.root.glob("*.json"):
            try:
                data = json.loads(jp.read_text(encoding="utf-8"))
                if data.get("fingerprint") != self.fingerprint:
                    continue
                key = jp.stem
                sp = self.root / f"{key}.safetensors"
                if not sp.exists():
                    continue
                tokens = [int(t) for t in data["tokens"]]
                if not tokens:
                    continue
                nbytes = int(sp.stat().st_size) + int(jp.stat().st_size)
                self._entries[key] = _DiskEntry(
                    key=key,
                    tokens=tokens,
                    cache_kind=str(data["cache_kind"]),
                    meta=dict(data["meta"]),
                    safetensors_path=sp,
                    json_path=jp,
                    nbytes=nbytes,
                    last_used=float(data.get("last_used", jp.stat().st_mtime)),
                )
            except Exception:
                continue

    def _evict_lru_locked(self) -> None:
        total = sum(e.nbytes for e in self._entries.values())
        if total <= self.max_disk_bytes:
            return
        ordered = sorted(self._entries.values(), key=lambda e: e.last_used)
        for entry in ordered:
            if total <= self.max_disk_bytes:
                break
            try:
                entry.safetensors_path.unlink(missing_ok=True)
                entry.json_path.unlink(missing_ok=True)
            except OSError:
                pass
            total -= entry.nbytes
            self._entries.pop(entry.key, None)
            self._disk_evictions += 1

    def _writer_loop(self) -> None:
        while True:
            item = self._write_q.get()
            if item is None:
                self._write_q.task_done()
                break
            key, tokens, cache_kind, meta, tensors = item
            try:
                sp = self.root / f"{key}.safetensors"
                jp = self.root / f"{key}.json"
                tmp_sp = self.root / f".{key}.{os.getpid()}.tmp.safetensors"
                tmp_jp = self.root / f".{key}.{os.getpid()}.tmp.json"
                mx.save_safetensors(str(tmp_sp), tensors)
                now = time.time()
                payload = {
                    "fingerprint": self.fingerprint,
                    "cache_kind": cache_kind,
                    "tokens": tokens,
                    "meta": meta,
                    "last_used": now,
                }
                tmp_jp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
                os.replace(tmp_sp, sp)
                os.replace(tmp_jp, jp)
                nbytes = int(sp.stat().st_size) + int(jp.stat().st_size)
                with self._cond:
                    self._entries[key] = _DiskEntry(
                        key=key,
                        tokens=tokens,
                        cache_kind=cache_kind,
                        meta=meta,
                        safetensors_path=sp,
                        json_path=jp,
                        nbytes=nbytes,
                        last_used=now,
                    )
                    self._pending.pop(key, None)
                    self._disk_writes += 1
                    self._evict_lru_locked()
                    self._cond.notify_all()
            except Exception:
                # Best-effort disk persistence; never crash inference.
                with self._cond:
                    self._pending.pop(key, None)
                    self._cond.notify_all()
            finally:
                self._write_q.task_done()

    def save_async(self, tokens: Sequence[int], cache: Any, *, snapshot: Optional[Any] = None) -> bool:
        """Queue an evaluated cache (or earlier snapshot) for background atomic disk persistence."""
        tok_list = [int(t) for t in tokens]
        if len(tok_list) < self.min_tokens:
            return False
        key = _tokens_hash(tok_list)
        with self._lock:
            if key in self._entries:
                self._entries[key].last_used = time.time()
                return False
            if key in self._pending:
                return False
        try:
            if snapshot is not None:
                cache_kind, meta, tensors = serialize_snapshot_to_tensors(cache, snapshot)
            else:
                cache_kind, meta, tensors = serialize_cache_to_tensors(cache)
            if tensors:
                mx.eval(*tensors.values())
        except Exception:
            return False
        with self._lock:
            if key in self._entries:
                self._entries[key].last_used = time.time()
                return False
            if key in self._pending:
                return False
            try:
                self._write_q.put_nowait((key, tok_list, cache_kind, meta, tensors))
            except queue.Full:
                return False
            self._pending[key] = (tok_list, time.time())
            return True

    def find_longest_prefix(
        self,
        prompt_ids: Sequence[int],
        *,
        min_prefix_len: int = 1,
    ) -> Optional[Tuple[int, str]]:
        """Find `(prefix_len, entry_key)` of the longest exact strict prefix on disk or pending write."""
        p_list = [int(t) for t in prompt_ids]
        p_len = len(p_list)
        if p_len <= 1:
            return None
        best_len = max(0, int(min_prefix_len) - 1)
        best_key: Optional[str] = None
        best_ts = -1.0
        with self._lock:
            for key, entry in self._entries.items():
                e_toks = entry.tokens
                e_len = len(e_toks)
                if e_len <= best_len or e_len >= p_len:
                    continue
                if (
                    p_list[0] != e_toks[0]
                    or p_list[e_len - 1] != e_toks[e_len - 1]
                    or p_list[e_len // 2] != e_toks[e_len // 2]
                ):
                    continue
                if p_list[:e_len] == e_toks:
                    if e_len > best_len or (e_len == best_len and entry.last_used > best_ts):
                        best_len = e_len
                        best_key = key
                        best_ts = entry.last_used
            for key, (p_toks, p_ts) in self._pending.items():
                e_len = len(p_toks)
                if e_len <= best_len or e_len >= p_len:
                    continue
                if (
                    p_list[0] != p_toks[0]
                    or p_list[e_len - 1] != p_toks[e_len - 1]
                    or p_list[e_len // 2] != p_toks[e_len // 2]
                ):
                    continue
                if p_list[:e_len] == p_toks:
                    if e_len > best_len or (e_len == best_len and p_ts > best_ts):
                        best_len = e_len
                        best_key = key
                        best_ts = p_ts
        if best_key is None:
            return None
        return best_len, best_key

    def restore(
        self,
        entry_key: str,
        make_cache_fn: Callable[[], Any],
    ) -> Optional[Tuple[Any, List[int]]]:
        """Load `entry_key` from SSD into a fresh cache allocated by `make_cache_fn`."""
        with self._cond:
            entry = self._entries.get(entry_key)
            if entry is None and entry_key in self._pending:
                deadline = time.monotonic() + 5.0
                while entry_key not in self._entries and entry_key in self._pending:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    self._cond.wait(timeout=rem)
                entry = self._entries.get(entry_key)
            if entry is None:
                return None
            sp = entry.safetensors_path
            cache_kind = entry.cache_kind
            meta = entry.meta
            tokens = list(entry.tokens)
            entry.last_used = time.time()
        try:
            loaded = mx.load(str(sp))
            if not isinstance(loaded, dict):
                return None
            cache = make_cache_fn()
            deserialize_tensors_into_cache(cache, cache_kind, meta, loaded)
            with self._lock:
                self._disk_hits += 1
            return cache, tokens
        except Exception:
            return None

    def flush(self, timeout: float = 10.0) -> None:
        """Wait for all queued background writes to finish (for tests / graceful shutdown)."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while self._write_q.unfinished_tasks > 0 and time.monotonic() < deadline:
            time.sleep(0.01)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": True,
                "entries": len(self._entries),
                "disk_mb": round(sum(e.nbytes for e in self._entries.values()) / 1e6, 2),
                "disk_hits": self._disk_hits,
                "disk_writes": self._disk_writes,
                "disk_evictions": self._disk_evictions,
            }


def find_turn_boundary_checkpoints(
    prompt_ids: Sequence[int],
    turn_end_ids: Union[Set[int], Sequence[int]],
    *,
    min_offset: int = 32,
    min_tail: int = 4,
) -> List[int]:
    """O(N) zero-probe scan for turn-boundary checkpoint offsets (`<|im_end|>` / `<|end_message|>`).

    Selects the penultimate turn boundary (immediately after the turn preceding the final
    user turn) so regenerating or editing the last user turn hits instant Warm Start without
    an extra `apply_chat_template` sentinel probe.
    """
    end_set = {int(t) for t in turn_end_ids if t is not None and int(t) >= 0}
    total = len(prompt_ids)
    min_off = max(1, int(min_offset))
    tail = max(1, int(min_tail))
    if not end_set or total < min_off + tail:
        return []
    max_cp = total - tail
    boundaries: List[int] = []
    for idx, tid in enumerate(prompt_ids):
        if int(tid) in end_set:
            boundaries.append(idx + 1)
    if not boundaries:
        return []
    if len(boundaries) == 1:
        b0 = boundaries[0]
        return [b0] if min_off <= b0 <= max_cp else []
    selected: List[int] = []
    penultimate = boundaries[-2]
    if min_off <= penultimate <= max_cp:
        selected.append(penultimate)
    return selected


class _TaskVMInfoRev1(ctypes.Structure):
    """Darwin `task_vm_info` up through rev1 (`phys_footprint`)."""

    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("region_count", ctypes.c_int32),
        ("page_size", ctypes.c_int32),
        ("resident_size", ctypes.c_uint64),
        ("resident_size_peak", ctypes.c_uint64),
        ("device", ctypes.c_uint64),
        ("device_peak", ctypes.c_uint64),
        ("internal", ctypes.c_uint64),
        ("internal_peak", ctypes.c_uint64),
        ("external", ctypes.c_uint64),
        ("external_peak", ctypes.c_uint64),
        ("reusable", ctypes.c_uint64),
        ("reusable_peak", ctypes.c_uint64),
        ("purgeable_volatile_pmap", ctypes.c_uint64),
        ("purgeable_volatile_resident", ctypes.c_uint64),
        ("purgeable_volatile_virtual", ctypes.c_uint64),
        ("compressed", ctypes.c_uint64),
        ("compressed_peak", ctypes.c_uint64),
        ("compressed_lifetime", ctypes.c_uint64),
        ("phys_footprint", ctypes.c_uint64),
    ]


class _VMStatistics64Rev1(ctypes.Structure):
    """Darwin `vm_statistics64` up through rev1 (compressor & page counts)."""

    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


_TASK_VM_INFO = 22
_HOST_VM_INFO64 = 4


def get_macos_memory_stats() -> Dict[str, Any]:
    """Read live macOS process (`phys_footprint`) and host VM stats via Mach ctypes.

    Safely returns `{"supported": False, ...}` on non-macOS systems or if Mach calls fail.
    """
    if sys.platform != "darwin":
        return {"supported": False, "platform": sys.platform}
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        libc.mach_task_self.restype = ctypes.c_uint32
        libc.mach_host_self.restype = ctypes.c_uint32
        libc.mach_port_deallocate.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        libc.mach_port_deallocate.restype = ctypes.c_int
        libc.task_info.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        libc.task_info.restype = ctypes.c_int
        libc.host_statistics64.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        libc.host_statistics64.restype = ctypes.c_int

        task_port = libc.mach_task_self()
        t_info = _TaskVMInfoRev1()
        t_cnt = ctypes.c_uint32(ctypes.sizeof(t_info) // ctypes.sizeof(ctypes.c_uint32))
        kr_task = libc.task_info(task_port, _TASK_VM_INFO, ctypes.byref(t_info), ctypes.byref(t_cnt))

        host_port = libc.mach_host_self()
        v_info = _VMStatistics64Rev1()
        v_cnt = ctypes.c_uint32(ctypes.sizeof(v_info) // ctypes.sizeof(ctypes.c_uint32))
        try:
            kr_host = libc.host_statistics64(
                host_port, _HOST_VM_INFO64, ctypes.byref(v_info), ctypes.byref(v_cnt)
            )
        finally:
            libc.mach_port_deallocate(task_port, host_port)

        if kr_task != 0 and kr_host != 0:
            return {"supported": False, "platform": sys.platform}

        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        total_bytes = int(page_size) * int(os.sysconf("SC_PHYS_PAGES"))
        gib = 1024.0**3

        out: Dict[str, Any] = {
            "supported": True,
            "platform": sys.platform,
            "page_size": page_size,
            "total_ram_gb": round(float(total_bytes) / gib, 3),
        }
        if kr_task == 0:
            out["phys_footprint"] = int(t_info.phys_footprint)
            out["phys_footprint_bytes"] = int(t_info.phys_footprint)
            out["phys_footprint_gb"] = round(float(t_info.phys_footprint) / gib, 3)
            out["resident_size_gb"] = round(float(t_info.resident_size) / gib, 3)
            out["process_compressed_gb"] = round(float(t_info.compressed) / gib, 3)
        if kr_host == 0:
            out["free_gb"] = round(float(v_info.free_count) * page_size / gib, 3)
            out["active_gb"] = round(float(v_info.active_count) * page_size / gib, 3)
            out["inactive_gb"] = round(float(v_info.inactive_count) * page_size / gib, 3)
            out["wired_gb"] = round(float(v_info.wire_count) * page_size / gib, 3)
            out["compressed_gb"] = round(float(v_info.compressor_page_count) * page_size / gib, 3)
            out["purgeable_gb"] = round(float(v_info.purgeable_count) * page_size / gib, 3)
        return out
    except Exception:
        return {"supported": False, "platform": sys.platform}


__all__ = [
    "compute_model_fingerprint",
    "serialize_cache_to_tensors",
    "serialize_snapshot_to_tensors",
    "deserialize_tensors_into_cache",
    "find_turn_boundary_checkpoints",
    "get_macos_memory_stats",
    "WarmDiskCache",
]
