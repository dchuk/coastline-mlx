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
import struct
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import mlx.core as mx
import numpy as np

from coastline_mlx._device import is_apple_g13_gpu, resolve_g13_bool_flag

# Schema v2 invalidates pre-fix v1 caches (notably Inkling local-ring aliasing snapshots).
WARM_CACHE_SCHEMA_VERSION: int = 2

_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_FALSY_ENV = frozenset({"0", "false", "no", "off"})


def _clone_mx_array(arr: mx.array) -> mx.array:
    """Return an independent MLX array descriptor to prevent cross-object in-place aliasing."""
    if hasattr(mx, "copy"):
        return mx.copy(arr)
    return mx.array(arr)


def _resolve_bool_env_safe(env_name: str, *, default: bool) -> bool:
    raw = os.environ.get(env_name)
    if raw is None:
        return bool(default)
    norm = raw.strip().lower()
    if norm in ("", "auto"):
        return bool(default)
    if norm in _TRUTHY_ENV:
        return True
    if norm in _FALSY_ENV:
        return False
    return bool(default)


def _resolve_g13_flag_safe(env_name: str, *, default_on_g13: bool) -> bool:
    try:
        return bool(resolve_g13_bool_flag(env_name, default_on_g13=default_on_g13))
    except ValueError:
        return bool(default_on_g13 and is_apple_g13_gpu())


def _resolve_prefill_moe_topk_fp(default_top_k: int = 8) -> Union[int, str]:
    raw = os.environ.get("COASTLINE_PREFILL_MOE_TOPK")
    if raw is None:
        return 0
    norm = raw.strip().lower()
    if norm in ("", "0", "off", "false", "no", "auto", "none"):
        return 0
    try:
        val = int(norm)
    except ValueError:
        return norm
    if val == 0 or val == int(default_top_k):
        return 0
    return val


def _resolve_qsa_prefill_budget_fp(default_budget: int = 2048) -> Union[int, str]:
    raw = os.environ.get("COASTLINE_QSA_PREFILL_BUDGET")
    if raw is None:
        return int(default_budget)
    norm = raw.strip().lower()
    if norm in ("", "0", "auto", "none"):
        return int(default_budget)
    try:
        val = int(norm)
    except ValueError:
        return norm
    return int(default_budget) if val == 0 else val


def _resolve_inkling_sparse_global_prefill_fp() -> Union[int, str]:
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
    except ValueError:
        return norm
    if val == 0:
        return 0
    if val == 1:
        return 2048
    return val


def _resolve_qwen4_fused_moe_mma_fp() -> bool:
    raw = os.environ.get("COASTLINE_QWEN4_FUSED_MOE_MMA")
    if raw is None or raw.strip().lower() in ("", "auto"):
        gpu_moe_raw = os.environ.get("COASTLINE_QWEN4_GPU_MOE_PREFILL")
        if gpu_moe_raw is not None and gpu_moe_raw.strip().lower() in _FALSY_ENV:
            return False
    return _resolve_g13_flag_safe("COASTLINE_QWEN4_FUSED_MOE_MMA", default_on_g13=True)


def _build_model_fingerprint_parts(
    model: Any,
    *,
    model_id: str = "",
    checkpoint_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble the canonical semantic dictionary hashed by `compute_model_fingerprint`."""
    cfg = getattr(model, "config", None)
    cls_name = type(model).__name__
    model_id_str = str(model_id)
    cls_low = cls_name.lower()
    mid_low = model_id_str.lower()

    is_inkling = (
        "inkling" in cls_low
        or "inkling" in mid_low
        or (cfg is not None and hasattr(cfg, "num_visits"))
    )
    is_qwen4 = (
        "qwen4" in cls_low
        or "qwen4" in mid_low
        or (
            cfg is not None
            and (
                hasattr(cfg, "qsa_topk")
                or hasattr(cfg, "ple_dim")
                or hasattr(cfg, "engram_vocab_size")
            )
        )
    )

    default_top_k = int(getattr(cfg, "num_experts_per_tok", 8)) if cfg is not None else 8
    parts: Dict[str, Any] = {
        "schema": WARM_CACHE_SCHEMA_VERSION,
        "cls": cls_name,
        "model_id": model_id_str,
        "kv_quant": str(getattr(model, "kv_quant", "bf16")),
        "weight_mode": str(getattr(model, "weight_mode", "")),
        "exact_fp16": bool(getattr(model, "exact_fp16", False)),
        "prefill_moe_topk": _resolve_prefill_moe_topk_fp(default_top_k),
        "tail_narrow": _resolve_bool_env_safe("COASTLINE_TAIL_NARROW", default=is_inkling),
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

    # Incorporate checkpoint path / revision identity when available on `model` or explicit kwarg.
    if checkpoint_id:
        parts["checkpoint_id"] = str(checkpoint_id)
    for attr in (
        "checkpoint_revision",
        "revision",
        "checkpoint_path",
        "weights_path",
        "model_dir",
        "_checkpoint_id",
        "manifest_digest",
        "checkpoint_weights_bytes",
    ):
        val = getattr(model, attr, None)
        if val is not None:
            parts[attr] = str(val) if isinstance(val, Path) else val

    engram_table = getattr(model, "engram_table", None)
    eng_path: Optional[Any] = None
    if engram_table is not None:
        eng_path = getattr(engram_table, "path", None)
        if eng_path is not None:
            parts["engram_path"] = str(eng_path)
        eng_rev = getattr(engram_table, "revision", None)
        if eng_rev is not None:
            parts["engram_revision"] = str(eng_rev)

    # Content-verified weight header/payload digest (<2 ms startup; catches silent in-place re-quantization).
    weight_root: Optional[Any] = None
    for attr in ("model_dir", "checkpoint_path", "weights_path"):
        cand = getattr(model, attr, None)
        if cand is not None:
            try:
                if Path(cand).expanduser().exists():
                    weight_root = cand
                    break
            except Exception:
                continue
    w_digest = compute_weight_digest(weight_root, engram_path=eng_path)
    if w_digest is not None:
        parts["weight_digest"] = w_digest

    # Model-family execution semantics that alter computed hidden/KV states.
    if is_qwen4:
        parts["qwen4_fp16_prefill"] = _resolve_g13_flag_safe(
            "COASTLINE_QWEN4_FP16_PREFILL", default_on_g13=True
        )
        qsa_sparse = _resolve_g13_flag_safe("COASTLINE_QSA_SPARSE_PREFILL", default_on_g13=False)
        parts["qsa_sparse_prefill"] = qsa_sparse
        default_qsa_budget = int(getattr(cfg, "qsa_topk", 2048)) if cfg is not None else 2048
        parts["qsa_prefill_budget"] = (
            _resolve_qsa_prefill_budget_fp(default_qsa_budget) if qsa_sparse else 0
        )
        q4_moe_mma = _resolve_qwen4_fused_moe_mma_fp()
        q4_moe_mma_default = bool(is_apple_g13_gpu())
        if q4_moe_mma != q4_moe_mma_default:
            parts["qwen4_fused_moe_mma"] = q4_moe_mma

    if is_inkling:
        parts["inkling_sparse_global_prefill"] = _resolve_inkling_sparse_global_prefill_fp()
        ink_prefill_mma = _resolve_g13_flag_safe(
            "COASTLINE_INKLING_FUSED_PREFILL_MMA", default_on_g13=False
        )
        if ink_prefill_mma:
            parts["inkling_fused_prefill_mma"] = True
        ink_moe_mma = _resolve_g13_flag_safe(
            "COASTLINE_INKLING_FUSED_MOE_MMA", default_on_g13=False
        )
        if ink_moe_mma:
            parts["inkling_fused_moe_mma"] = True

    return parts


_MAX_SAFETENSORS_HEADER_BYTES: int = 1_048_576
_WEIGHT_PAYLOAD_SAMPLE_BYTES: int = 4096


def _hash_weight_shard(hasher: Any, path: Path, label: str) -> bool:
    """Hash shard filename, size, safetensors JSON header (or GGUF prefix), and first 4 KiB of payload."""
    try:
        st = path.stat()
    except OSError:
        return False
    if not path.is_file():
        return False
    hasher.update(label.encode("utf-8", errors="replace"))
    hasher.update(b"\0")
    hasher.update(struct.pack("<Q", int(st.st_size)))
    try:
        with path.open("rb") as fh:
            suffix = path.suffix.lower()
            if suffix == ".safetensors":
                len_buf = fh.read(8)
                if len(len_buf) == 8:
                    hasher.update(len_buf)
                    hlen = int(struct.unpack("<Q", len_buf)[0])
                    hlen = min(hlen, _MAX_SAFETENSORS_HEADER_BYTES)
                    rem = hlen + _WEIGHT_PAYLOAD_SAMPLE_BYTES
                    while rem > 0:
                        chunk = fh.read(min(rem, 65536))
                        if not chunk:
                            break
                        hasher.update(chunk)
                        rem -= len(chunk)
                elif len_buf:
                    hasher.update(len_buf)
            else:
                # GGUF or raw weight file: hash header + first payload sample (8 KiB total).
                sample = fh.read(8192)
                if sample:
                    hasher.update(sample)
    except OSError:
        return False
    return True


def compute_weight_digest(
    model_dir: Optional[Union[str, Path]],
    *,
    engram_path: Optional[Union[str, Path]] = None,
) -> Optional[str]:
    """Compute a fast (<2 ms) content-verified 16-hex digest over checkpoint config and weight shards.

    Hashes `config.json`, `model.safetensors.index.json` (if present), and for every weight shard
    (`*.safetensors` / `*.gguf` in `model_dir` plus optional `engram_path`): file size + safetensors
    JSON header length/bytes + first 4 KiB of raw weight payload.

    Returns `None` gracefully when paths do not exist on disk (e.g. unit-test mock models).
    """
    hasher = hashlib.blake2b(digest_size=16)
    hashed_any = False

    if model_dir is not None:
        try:
            root = Path(model_dir).expanduser()
        except Exception:
            root = None
        if root is not None and root.exists():
            if root.is_file():
                if _hash_weight_shard(hasher, root, root.name):
                    hashed_any = True
            elif root.is_dir():
                cfg_path = root / "config.json"
                if cfg_path.is_file():
                    try:
                        hasher.update(b"config.json\0")
                        hasher.update(cfg_path.read_bytes())
                        hashed_any = True
                    except OSError:
                        pass

                shard_rel_names: Set[str] = set()
                idx_path = root / "model.safetensors.index.json"
                if idx_path.is_file():
                    try:
                        idx_bytes = idx_path.read_bytes()
                        hasher.update(b"index.json\0")
                        hasher.update(idx_bytes)
                        hashed_any = True
                        idx_obj = json.loads(idx_bytes.decode("utf-8", errors="replace"))
                        if isinstance(idx_obj, Mapping):
                            wmap = idx_obj.get("weight_map")
                            if isinstance(wmap, Mapping):
                                for v in wmap.values():
                                    if isinstance(v, str) and v:
                                        shard_rel_names.add(v)
                    except Exception:
                        pass

                try:
                    for entry in root.iterdir():
                        if entry.is_file() and entry.suffix.lower() in (".safetensors", ".gguf"):
                            shard_rel_names.add(entry.name)
                except OSError:
                    pass

                for rel in sorted(shard_rel_names):
                    sp = root / rel
                    if sp.is_file():
                        if _hash_weight_shard(hasher, sp, rel):
                            hashed_any = True

    if engram_path is not None:
        try:
            ep = Path(engram_path).expanduser()
        except Exception:
            ep = None
        if ep is not None and ep.exists():
            hasher.update(b"engram\0")
            if ep.is_file():
                if _hash_weight_shard(hasher, ep, ep.name):
                    hashed_any = True
            elif ep.is_dir():
                try:
                    eng_files = sorted(
                        p
                        for p in ep.iterdir()
                        if p.is_file() and p.suffix.lower() in (".safetensors", ".gguf", ".bin", ".json")
                    )
                except OSError:
                    eng_files = []
                for ef in eng_files:
                    if ef.suffix.lower() == ".json":
                        try:
                            hasher.update(ef.name.encode("utf-8", errors="replace"))
                            hasher.update(b"\0")
                            hasher.update(ef.read_bytes())
                            hashed_any = True
                        except OSError:
                            pass
                    elif _hash_weight_shard(hasher, ef, ef.name):
                        hashed_any = True

    if not hashed_any:
        return None
    return hasher.hexdigest()[:16]


def compute_model_fingerprint(
    model: Any,
    *,
    model_id: str = "",
    checkpoint_id: Optional[str] = None,
) -> str:
    """Compute a deterministic 16-hex semantic fingerprint identifying model, checkpoint, KV, and execution flags."""
    parts = _build_model_fingerprint_parts(
        model,
        model_id=model_id,
        checkpoint_id=checkpoint_id,
    )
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


def _extract_ple_ngram_ctx(
    ple_dict: Mapping[str, Any],
    *,
    tokens: Optional[Sequence[int]] = None,
    expected_offset: Optional[int] = None,
) -> Optional[List[List[int]]]:
    """Extract authoritative Qwen4 Layer-2 PLE trailing n-gram context for serialization.

    When committed `tokens` are available (and batch size == 1), reconstructs the trailing
    n-gram history directly from `tokens` so GPU-only `ngram_ctx_mx` updates on `metal_nocopy`
    can never be serialized stale. Otherwise falls back to `ngram_ctx_mx` when `ngram_ctx_gpu_dirty`
    is set, then CPU `ngram_ctx`.
    """
    ng = ple_dict.get("ngram_ctx")
    ng_mx = ple_dict.get("ngram_ctx_mx")
    gpu_dirty = bool(ple_dict.get("ngram_ctx_gpu_dirty", False))
    if ng is None and ng_mx is None:
        return None

    context_len = 2
    batch_size = 1
    if isinstance(ng_mx, mx.array) and len(ng_mx.shape) >= 1:
        context_len = max(1, int(ng_mx.shape[-1]))
        batch_size = int(ng_mx.shape[0]) if len(ng_mx.shape) >= 2 else 1
    elif ng is not None:
        arr = np.asarray(ng, dtype=np.int64)
        if arr.ndim >= 1:
            context_len = max(1, int(arr.shape[-1]))
        if arr.ndim >= 2:
            batch_size = int(arr.shape[0])

    if tokens is not None and batch_size == 1:
        tok_seq = (
            tokens[: int(expected_offset)]
            if (expected_offset is not None and len(tokens) >= int(expected_offset))
            else tokens
        )
        if len(tok_seq) >= context_len:
            return [[int(t) for t in tok_seq[-context_len:]]]

    if gpu_dirty and isinstance(ng_mx, mx.array):
        mx.eval(ng_mx)
        return np.asarray(ng_mx, dtype=np.int64).reshape(batch_size, context_len).tolist()
    if ng is not None:
        arr = np.asarray(ng, dtype=np.int64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr.tolist()
    if isinstance(ng_mx, mx.array):
        mx.eval(ng_mx)
        return np.asarray(ng_mx, dtype=np.int64).reshape(batch_size, context_len).tolist()
    return None


def serialize_cache_to_tensors(
    cache: Any,
    *,
    tokens: Optional[Sequence[int]] = None,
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
            ng_list = _extract_ple_ngram_ctx(
                ple_cache,
                tokens=tokens,
                expected_offset=meta["offset"],
            )
            if ng_list is not None:
                ple_meta["ngram_ctx"] = ng_list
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
    *,
    tokens: Optional[Sequence[int]] = None,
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
                keep = w if s_off >= w else int(s_off)
                if keep > 0:
                    if s_k is None or s_v is None:
                        raise ValueError(f"Missing local-ring snapshot tensors for Inkling visit {i}")
                    tensors[f"kv.{i}.k"] = mx.contiguous(s_k[:keep])
                    tensors[f"kv.{i}.v"] = mx.contiguous(s_v[:keep])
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
        ng_list = _extract_ple_ngram_ctx(
            snap.ple_state,
            tokens=tokens,
            expected_offset=off,
        )
        if ng_list is not None:
            ple_meta["ngram_ctx"] = ng_list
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
        if expected_off < 0:
            raise ValueError(f"Invalid Inkling restored offset: {expected_off}")
        visits_meta = meta.get("visits")
        if not isinstance(visits_meta, list) or len(visits_meta) != len(cache.kv):
            raise ValueError(
                f"Visit count mismatch: {len(visits_meta) if isinstance(visits_meta, list) else 'invalid'} "
                f"vs {len(cache.kv)}"
            )
        n_visits = len(cache.kv)
        if (
            len(cache.k_conv) != n_visits
            or len(cache.v_conv) != n_visits
            or len(cache.attn_conv) != n_visits
            or len(cache.mlp_conv) != n_visits
        ):
            raise ValueError("Target Inkling2 cache conv list lengths do not match visit count")

        valid_conv_dtypes = (mx.float32, mx.bfloat16, mx.float16)
        validated: List[Tuple[int, int, int, bool, bool, Optional[mx.array], Optional[mx.array], Dict[str, mx.array], mx.array, mx.array, mx.array, mx.array]] = []

        # Phase 1: Fail-closed validation across ALL visits before mutating cache.
        for i, vm in enumerate(visits_meta):
            if not isinstance(vm, dict):
                raise ValueError(f"Visit {i} metadata is not a dict")
            kv = cache.kv[i]
            off = int(vm["offset"])
            w = int(vm["window"])
            is_ring = bool(vm["is_ring"])
            ptr = int(vm["ring_ptr"])
            kv_fmt = str(vm.get("kv_fmt", "fp16"))
            is_tq4 = hasattr(kv, "from_disk_arrays")

            if off < 0:
                raise ValueError(f"Visit {i} has negative offset={off}")
            if off != expected_off:
                raise ValueError(
                    f"Inconsistent Inkling visit {i} offset: {off} != expected {expected_off}"
                )
            if (kv_fmt == "tq4") != is_tq4:
                raise ValueError(
                    f"Visit {i} KV format mismatch: disk={kv_fmt}, cache={'tq4' if is_tq4 else 'fp16'}"
                )
            if bool(kv.is_ring) != is_ring:
                raise ValueError(f"Visit {i} ring/window mismatch: is_ring={is_ring} vs {kv.is_ring}")
            if is_ring:
                if int(kv.window) != w or w <= 0:
                    raise ValueError(
                        f"Visit {i} ring/window mismatch: window={w} vs {kv.window}"
                    )
                if not (0 <= ptr < w):
                    raise ValueError(
                        f"Visit {i} ring_ptr out of bounds: {ptr} not in [0, {w})"
                    )
            else:
                if ptr != 0:
                    raise ValueError(f"Visit {i} non-ring visit has non-zero ring_ptr={ptr}")

            k_t: Optional[mx.array] = None
            v_t: Optional[mx.array] = None
            tq4_sub: Dict[str, mx.array] = {}
            if is_tq4:
                if "use_qjl" in vm and bool(vm["use_qjl"]) != bool(getattr(kv, "use_qjl", False)):
                    raise ValueError(
                        f"Visit {i} TQ4 use_qjl mismatch: disk={vm['use_qjl']} vs cache={getattr(kv, 'use_qjl', False)}"
                    )
                if off > 0:
                    prefix = f"kv.{i}."
                    tq4_sub = {k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)}
                    for req_k in ("k_codes", "k_scales", "v_codes", "v_scales"):
                        if req_k not in tq4_sub:
                            raise ValueError(f"Visit {i} missing required TQ4 tensor 'kv.{i}.{req_k}'")
            else:
                keep = (w if off >= w else off) if is_ring else off
                if keep > 0:
                    k_key = f"kv.{i}.k"
                    v_key = f"kv.{i}.v"
                    if k_key not in tensors or v_key not in tensors:
                        raise ValueError(f"Visit {i} missing FP16 KV tensors '{k_key}'/'{v_key}'")
                    k_t = tensors[k_key]
                    v_t = tensors[v_key]
                    exp_shape = (keep, int(kv.n_kv), int(kv.head_dim))
                    if tuple(int(s) for s in k_t.shape) != exp_shape or k_t.dtype != mx.float16:
                        raise ValueError(
                            f"Visit {i} invalid k tensor shape/dtype: got {k_t.shape}/{k_t.dtype}, "
                            f"expected {exp_shape}/float16"
                        )
                    if tuple(int(s) for s in v_t.shape) != exp_shape or v_t.dtype != mx.float16:
                        raise ValueError(
                            f"Visit {i} invalid v tensor shape/dtype: got {v_t.shape}/{v_t.dtype}, "
                            f"expected {exp_shape}/float16"
                        )

            conv_arrs: List[mx.array] = []
            for cname, expected_conv in (
                ("k_conv", cache.k_conv[i]),
                ("v_conv", cache.v_conv[i]),
                ("attn_conv", cache.attn_conv[i]),
                ("mlp_conv", cache.mlp_conv[i]),
            ):
                ckey = f"{cname}.{i}"
                if ckey not in tensors:
                    raise ValueError(f"Visit {i} missing convolution tensor '{ckey}'")
                carr = tensors[ckey]
                exp_cshape = tuple(int(s) for s in expected_conv.shape)
                if tuple(int(s) for s in carr.shape) != exp_cshape:
                    raise ValueError(
                        f"Visit {i} invalid '{ckey}' shape: got {carr.shape}, expected {exp_cshape}"
                    )
                if carr.dtype not in valid_conv_dtypes:
                    raise ValueError(
                        f"Visit {i} invalid '{ckey}' dtype: got {carr.dtype}, expected floating point"
                    )
                conv_arrs.append(carr)

            validated.append(
                (i, off, ptr, is_ring, is_tq4, k_t, v_t, tq4_sub, conv_arrs[0], conv_arrs[1], conv_arrs[2], conv_arrs[3])
            )

        # Phase 2: Hydrate cache cleanly (cloning full-window ring buffers to avoid aliasing `tensors`).
        for i, off, ptr, is_ring, is_tq4, k_t, v_t, tq4_sub, kc, vc, ac, mc in validated:
            kv = cache.kv[i]
            if is_tq4:
                if off > 0:
                    kv.from_disk_arrays(tq4_sub, off)
                else:
                    kv.from_disk_arrays({}, 0)
            elif is_ring:
                w = int(kv.window)
                keep = w if off >= w else off
                if keep == w and k_t is not None and v_t is not None:
                    kv.k = _clone_mx_array(mx.contiguous(k_t))
                    kv.v = _clone_mx_array(mx.contiguous(v_t))
                else:
                    kv.k = mx.zeros((w, kv.n_kv, kv.head_dim), dtype=mx.float16)
                    kv.v = mx.zeros((w, kv.n_kv, kv.head_dim), dtype=mx.float16)
                    if keep > 0 and k_t is not None and v_t is not None:
                        kv.k[:keep] = k_t
                        kv.v[:keep] = v_t
                kv.offset = off
                kv.ring_ptr = ptr
            else:
                cap = max(kv.STEP, ((max(off, 1) + kv.STEP - 1) // kv.STEP) * kv.STEP)
                kv.k = mx.zeros((cap, kv.n_kv, kv.head_dim), dtype=mx.float16)
                kv.v = mx.zeros((cap, kv.n_kv, kv.head_dim), dtype=mx.float16)
                if off > 0 and k_t is not None and v_t is not None:
                    kv.k[:off] = k_t
                    kv.v[:off] = v_t
                kv.offset = off
                kv.ring_ptr = 0
            cache.k_conv[i] = kc
            cache.v_conv[i] = vc
            cache.attn_conv[i] = ac
            cache.mlp_conv[i] = mc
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
                if ng.ndim == 1:
                    ng = ng.reshape(1, -1)
                if ng.ndim != 2 or ng.shape[0] < 1 or ng.shape[1] < 1:
                    raise ValueError(f"Invalid PLE ngram_ctx shape: {ng.shape}")
                ple_cache["ngram_ctx"] = ng.copy()
                ple_cache["ngram_ctx_mx"] = mx.array(ng, dtype=mx.int64)
                ple_cache["ngram_ctx_gpu_dirty"] = False
            if ple_meta.get("has_conv"):
                ple_cache["conv_state"] = tensors["ple.conv_state"]

    if _get_offset(cache) != expected_off:
        raise ValueError(f"Restored cache offset mismatch: {_get_offset(cache)} != {expected_off}")


def _estimate_serialized_bytes(cache: Any, *, snapshot: Optional[Any] = None) -> int:
    """Estimate serialized payload bytes without slicing, copying, or evaluating any tensors."""
    total = 0
    try:
        if _is_inkling2_cache(cache):
            if snapshot is not None and getattr(snapshot, "inkling_state", None) is not None:
                ist = snapshot.inkling_state
                for i, (s_off, _s_ptr, s_k, s_v) in enumerate(ist.get("kv_meta", ())):
                    kv = cache.kv[i]
                    off = max(0, int(s_off))
                    if hasattr(kv, "to_disk_arrays"):
                        if off > 0:
                            c_dim = int(kv.head_dim) // 2
                            s_dim = max(1, int(kv.head_dim) // 64)
                            row_b = int(kv.n_kv) * (2 * c_dim + 2 * s_dim * 2)
                            if getattr(kv, "use_qjl", False):
                                row_b += int(kv.n_kv) * ((int(kv.head_dim) // 32) * 4 + s_dim * 2)
                            total += off * row_b
                    elif bool(kv.is_ring):
                        w = int(kv.window)
                        keep = w if off >= w else off
                        if keep > 0:
                            k_src = s_k if s_k is not None else kv.k
                            v_src = s_v if s_v is not None else kv.v
                            total += keep * int(kv.n_kv) * int(kv.head_dim) * (
                                int(k_src.dtype.size) + int(v_src.dtype.size)
                            )
                    elif off > 0:
                        total += off * int(kv.n_kv) * int(kv.head_dim) * (
                            int(kv.k.dtype.size) + int(kv.v.dtype.size)
                        )
                for key in ("k_conv", "v_conv", "attn_conv", "mlp_conv"):
                    for arr in ist.get(key, ()):
                        if isinstance(arr, mx.array):
                            total += int(arr.nbytes)
                return total

            for i, kv in enumerate(cache.kv):
                off = max(0, int(kv.offset))
                if hasattr(kv, "to_disk_arrays"):
                    if off > 0:
                        c_dim = int(kv.head_dim) // 2
                        s_dim = max(1, int(kv.head_dim) // 64)
                        row_b = int(kv.n_kv) * (2 * c_dim + 2 * s_dim * 2)
                        if getattr(kv, "use_qjl", False):
                            row_b += int(kv.n_kv) * ((int(kv.head_dim) // 32) * 4 + s_dim * 2)
                        total += off * row_b
                elif bool(kv.is_ring):
                    w = int(kv.window)
                    keep = w if off >= w else off
                    if keep > 0:
                        total += keep * int(kv.n_kv) * int(kv.head_dim) * (
                            int(kv.k.dtype.size) + int(kv.v.dtype.size)
                        )
                elif off > 0:
                    total += off * int(kv.n_kv) * int(kv.head_dim) * (
                        int(kv.k.dtype.size) + int(kv.v.dtype.size)
                    )
                for arr in (cache.k_conv[i], cache.v_conv[i], cache.attn_conv[i], cache.mlp_conv[i]):
                    if isinstance(arr, mx.array):
                        total += int(arr.nbytes)
            return total

        is_qwen4 = hasattr(cache, "layer_caches")
        layer_caches = cache.layer_caches if is_qwen4 else list(cache)
        snap_off = int(snapshot.offset) if snapshot is not None else _get_offset(cache)
        for i, c in enumerate(layer_caches):
            if _is_gdn_cache(c):
                arrs = snapshot.gdn_states.get(i, []) if snapshot is not None else c.cache
                for arr in arrs:
                    if isinstance(arr, mx.array):
                        total += int(arr.nbytes)
            elif _is_tq4_cache(c):
                off = (
                    int(snapshot.attn_offsets.get(i, snap_off))
                    if snapshot is not None
                    else int(c.offset)
                )
                if off > 0 and c.k_codes is not None:
                    cap = max(1, int(c.k_codes.shape[2]))
                    frac = min(off, cap) / cap
                    total += int(
                        (
                            int(c.k_codes.nbytes)
                            + int(c.k_scales.nbytes)
                            + int(c.v_codes.nbytes)
                            + int(c.v_scales.nbytes)
                        )
                        * frac
                    )
            elif _is_kv_cache(c):
                off = (
                    int(snapshot.attn_offsets.get(i, snap_off))
                    if snapshot is not None
                    else int(c.offset)
                )
                if off > 0 and c.keys is not None and c.values is not None:
                    cap = max(1, int(c.keys.shape[2]))
                    frac = min(off, cap) / cap
                    total += int((int(c.keys.nbytes) + int(c.values.nbytes)) * frac)

        if is_qwen4:
            idx_caches = getattr(cache, "idx_caches", None) or {}
            if snapshot is not None:
                for lidx, (n_pooled, part, pend) in snapshot.idx_states.items():
                    d = idx_caches.get(lidx)
                    pk = d.get("pooled_keys") if isinstance(d, dict) else None
                    if int(n_pooled) > 0 and isinstance(pk, mx.array):
                        cap = max(1, int(pk.shape[1]))
                        total += int(int(pk.nbytes) * (min(int(n_pooled), cap) / cap))
                    if isinstance(part, mx.array):
                        total += int(part.nbytes)
                    for ch in pend:
                        if isinstance(ch, mx.array):
                            total += int(ch.nbytes)
                conv_s = snapshot.ple_state.get("conv_state")
                if isinstance(conv_s, mx.array):
                    total += int(conv_s.nbytes)
            else:
                if isinstance(idx_caches, dict):
                    for d in idx_caches.values():
                        if not isinstance(d, dict):
                            continue
                        n_pooled = int(d.get("n_pooled", 0))
                        pk = d.get("pooled_keys")
                        if n_pooled > 0 and isinstance(pk, mx.array):
                            cap = max(1, int(pk.shape[1]))
                            total += int(int(pk.nbytes) * (min(n_pooled, cap) / cap))
                        part = d.get("partial_keys")
                        if isinstance(part, mx.array):
                            total += int(part.nbytes)
                        for ch in d.get("pending_chunks") or ():
                            if isinstance(ch, mx.array):
                                total += int(ch.nbytes)
                ple_cache = getattr(cache, "ple_cache", None)
                if isinstance(ple_cache, dict):
                    conv_s = ple_cache.get("conv_state")
                    if isinstance(conv_s, mx.array):
                        total += int(conv_s.nbytes)
    except Exception:
        return max(0, total)
    return max(0, total)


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

    @staticmethod
    def default_max_pending_bytes(host_ram_gib: Optional[float] = None) -> int:
        """Compute RAM-tier default cap for queued SSD write tensors.

        Tiers:
          - `<= 18 GiB`: `128 MiB`
          - `<= 28 GiB`: `256 MiB`
          - `>  28 GiB` (or unknown): `1 GiB`
        """
        mib = 1024 * 1024
        gib = 1024 * mib
        if host_ram_gib is None:
            try:
                page_size = int(os.sysconf("SC_PAGE_SIZE"))
                phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
                ram_gib = (
                    float(page_size * phys_pages) / float(gib)
                    if (page_size > 0 and phys_pages > 0)
                    else 0.0
                )
            except Exception:
                ram_gib = 0.0
        else:
            ram_gib = float(host_ram_gib)
        if ram_gib <= 0.0:
            return gib
        if ram_gib <= 18.0:
            return 128 * mib
        if ram_gib <= 28.0:
            return 256 * mib
        return gib

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        fingerprint: str,
        max_disk_bytes: int = 4 * 1024**3,
        min_tokens: int = 64,
        max_queue_size: int = 16,
        max_pending_bytes: Optional[int] = None,
    ) -> None:
        self.root = Path(cache_dir).expanduser().resolve() / str(fingerprint)
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint = str(fingerprint)
        self.max_disk_bytes = max(64 * 1024**2, int(max_disk_bytes))
        self.min_tokens = max(1, int(min_tokens))
        self.max_queue_size = max(1, int(max_queue_size))
        eff_pending = (
            self.default_max_pending_bytes()
            if max_pending_bytes is None
            else int(max_pending_bytes)
        )
        self.max_pending_bytes = max(1, eff_pending)

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._entries: Dict[str, _DiskEntry] = {}
        self._pending: Dict[str, Tuple[List[int], float]] = {}
        self._in_progress_keys: Set[str] = set()
        self._pending_bytes: int = 0
        self._queued_count: int = 0
        self._dropped_writes: int = 0
        self._closed: bool = False
        self._disk_hits: int = 0
        self._disk_writes: int = 0
        self._disk_evictions: int = 0

        # +1 slot reserved for the `None` shutdown sentinel so `close()` never blocks on a full queue.
        self._write_q: queue.Queue[
            Optional[Tuple[str, List[int], str, Dict[str, Any], Dict[str, mx.array], int]]
        ] = queue.Queue(maxsize=self.max_queue_size + 1)
        self._writer = threading.Thread(
            target=self._writer_loop, name="coastline-warm-disk", daemon=True
        )
        self._load_index()
        self._writer.start()

    def _load_index(self) -> None:
        for jp in self.root.glob("*.json"):
            try:
                data = json.loads(jp.read_text(encoding="utf-8"))
                if int(data.get("schema", 1)) != WARM_CACHE_SCHEMA_VERSION:
                    continue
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
                item = None
                self._write_q.task_done()
                break
            key: Optional[str] = None
            tokens: Any = None
            cache_kind: Any = None
            meta: Any = None
            tensors: Any = None
            payload: Any = None
            reserved_bytes = 0
            try:
                key, tokens, cache_kind, meta, tensors, reserved_bytes = item
                sp = self.root / f"{key}.safetensors"
                jp = self.root / f"{key}.json"
                tmp_sp = self.root / f".{key}.{os.getpid()}.tmp.safetensors"
                tmp_jp = self.root / f".{key}.{os.getpid()}.tmp.json"
                mx.save_safetensors(str(tmp_sp), tensors)
                now = time.time()
                payload = {
                    "schema": WARM_CACHE_SCHEMA_VERSION,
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
                if key is not None:
                    try:
                        (self.root / f".{key}.{os.getpid()}.tmp.safetensors").unlink(missing_ok=True)
                        (self.root / f".{key}.{os.getpid()}.tmp.json").unlink(missing_ok=True)
                    except OSError:
                        pass
                with self._cond:
                    if key is not None:
                        self._pending.pop(key, None)
                    self._cond.notify_all()
            finally:
                with self._cond:
                    self._pending_bytes = max(0, self._pending_bytes - reserved_bytes)
                    self._queued_count = max(0, self._queued_count - 1)
                    self._cond.notify_all()
                # Release all tensor/payload references BEFORE blocking on next `_write_q.get()`.
                item = None
                tokens = None
                meta = None
                tensors = None
                payload = None
                self._write_q.task_done()

    def save_async(self, tokens: Sequence[int], cache: Any, *, snapshot: Optional[Any] = None) -> bool:
        """Queue an evaluated cache (or earlier snapshot) for background atomic disk persistence."""
        tok_list = [int(t) for t in tokens]
        if len(tok_list) < self.min_tokens:
            return False
        key = _tokens_hash(tok_list)
        est_bytes = _estimate_serialized_bytes(cache, snapshot=snapshot)

        # Reserve queue slot & byte budget BEFORE serializing/evaluating tensors so oversize or
        # full queues never materialize gigabytes of tensors only to discard them.
        with self._lock:
            if self._closed:
                return False
            if key in self._entries:
                self._entries[key].last_used = time.time()
                return False
            if key in self._pending or key in self._in_progress_keys:
                return False
            if self._queued_count >= self.max_queue_size:
                self._dropped_writes += 1
                return False
            if self._pending_bytes + est_bytes > self.max_pending_bytes:
                self._dropped_writes += 1
                return False
            self._queued_count += 1
            self._pending_bytes += est_bytes
            self._in_progress_keys.add(key)

        reserved_bytes = est_bytes
        enqueued = False
        try:
            if snapshot is not None:
                cache_kind, meta, tensors = serialize_snapshot_to_tensors(
                    cache, snapshot, tokens=tok_list
                )
            else:
                cache_kind, meta, tensors = serialize_cache_to_tensors(
                    cache, tokens=tok_list
                )
            if tensors:
                mx.eval(*tensors.values())
            actual_bytes = sum(int(t.nbytes) for t in tensors.values())
            with self._lock:
                self._in_progress_keys.discard(key)
                if self._closed:
                    return False
                if key in self._entries:
                    self._entries[key].last_used = time.time()
                    return False
                if key in self._pending:
                    return False
                delta = actual_bytes - reserved_bytes
                if delta > 0 and (self._pending_bytes + delta > self.max_pending_bytes):
                    self._dropped_writes += 1
                    return False
                self._pending_bytes = max(0, self._pending_bytes + delta)
                reserved_bytes = actual_bytes
                try:
                    self._write_q.put_nowait(
                        (key, tok_list, cache_kind, meta, tensors, reserved_bytes)
                    )
                except queue.Full:
                    self._dropped_writes += 1
                    return False
                self._pending[key] = (tok_list, time.time())
                enqueued = True
                return True
        except Exception:
            return False
        finally:
            if not enqueued:
                with self._cond:
                    self._in_progress_keys.discard(key)
                    self._queued_count = max(0, self._queued_count - 1)
                    self._pending_bytes = max(0, self._pending_bytes - reserved_bytes)
                    self._cond.notify_all()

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

    def drain_pending_writes(self, timeout_s: float = 0.5) -> int:
        """Wait up to `timeout_s` for queued background SSD writes to complete (stage-0 memory reclaim)."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            initial_queued = self._queued_count
            if initial_queued <= 0:
                return 0
            while self._queued_count > 0:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._cond.wait(timeout=rem)
            return max(0, initial_queued - self._queued_count)

    def flush(self, timeout: float = 10.0) -> None:
        """Wait for all queued background writes to finish (for tests / graceful shutdown)."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while self._write_q.unfinished_tasks > 0 and time.monotonic() < deadline:
            time.sleep(0.01)

    def close(self, timeout: float = 5.0) -> None:
        """Idempotently flush pending writes, stop the background writer thread, and join it."""
        with self._cond:
            already_closed = self._closed
            self._closed = True
            self._cond.notify_all()
        if not already_closed:
            deadline = time.monotonic() + max(0.0, float(timeout))
            while True:
                rem = deadline - time.monotonic()
                try:
                    self._write_q.put(None, timeout=max(0.01, min(0.1, rem)))
                    break
                except queue.Full:
                    if time.monotonic() >= deadline:
                        break
        if self._writer.is_alive() and threading.current_thread() is not self._writer:
            self._writer.join(timeout=max(0.0, float(timeout)))

    def shutdown(self, timeout: float = 5.0) -> None:
        """Alias for `close(timeout=timeout)`."""
        self.close(timeout=timeout)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": not self._closed,
                "schema": WARM_CACHE_SCHEMA_VERSION,
                "entries": len(self._entries),
                "disk_mb": round(sum(e.nbytes for e in self._entries.values()) / 1e6, 2),
                "disk_hits": self._disk_hits,
                "disk_writes": self._disk_writes,
                "disk_evictions": self._disk_evictions,
                "pending_bytes": self._pending_bytes,
                "dropped_writes": self._dropped_writes,
                "closed": self._closed,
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


def get_process_phys_footprint_bytes() -> int:
    """Fast Darwin Mach `task_vm_info.phys_footprint` reader in bytes (`0` on non-macOS or error)."""
    if sys.platform != "darwin":
        return 0
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        libc.mach_task_self.restype = ctypes.c_uint32
        libc.task_info.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        libc.task_info.restype = ctypes.c_int
        task_port = libc.mach_task_self()
        t_info = _TaskVMInfoRev1()
        t_cnt = ctypes.c_uint32(ctypes.sizeof(t_info) // ctypes.sizeof(ctypes.c_uint32))
        kr = libc.task_info(task_port, _TASK_VM_INFO, ctypes.byref(t_info), ctypes.byref(t_cnt))
        if kr == 0:
            return int(t_info.phys_footprint)
    except Exception:
        pass
    return 0


# ==============================================================================
# Per-Turn BPE Token LRU Cache (`oxil` `token_cache.rs` port)
# ==============================================================================


_TURN_START_DELIMITERS: Tuple[str, ...] = (
    "<|im_start|>",
    "<|message_system|>",
    "<|message_user|>",
    "<|message_model|>",
)


def _is_verified_special_token(tokenizer: Any, tok_str: str) -> bool:
    """Return True only when `tok_str` is a verified special token in `tokenizer` (never BPE-merged)."""
    if not hasattr(tokenizer, "convert_tokens_to_ids"):
        return False
    try:
        tid = tokenizer.convert_tokens_to_ids(tok_str)
    except Exception:
        return False
    if not isinstance(tid, int) or tid < 0:
        return False
    unk = getattr(tokenizer, "unk_token_id", None)
    if unk is not None and tid == unk:
        return False
    all_special_ids = getattr(tokenizer, "all_special_ids", None)
    if all_special_ids is not None:
        return tid in all_special_ids
    all_special_tokens = getattr(tokenizer, "all_special_tokens", None)
    if all_special_tokens is not None:
        return tok_str in all_special_tokens
    added = getattr(tokenizer, "added_tokens_decoder", None)
    if isinstance(added, Mapping) and tid in added:
        return bool(getattr(added[tid], "special", True))
    return False


def _split_prompt_into_special_turns(prompt_text: str, tokenizer: Any) -> List[str]:
    """Split a rendered chat prompt immediately before verified special turn-start tokens.

    Because Hugging Face BPE tokenizers split around special tokens prior to BPE merges,
    encoding each segment independently and concatenating is 100% bit-identical to encoding
    the entire prompt at once, while enabling O(1) LRU cache reuse across unchanged turns.
    """
    if not prompt_text:
        return []
    active_delims = [
        d for d in _TURN_START_DELIMITERS if d in prompt_text and _is_verified_special_token(tokenizer, d)
    ]
    if not active_delims:
        return [prompt_text]

    # Collect all start indices of verified special turn delimiters.
    positions: List[int] = []
    for delim in active_delims:
        start = 0
        while True:
            idx = prompt_text.find(delim, start)
            if idx == -1:
                break
            if idx > 0:
                positions.append(idx)
            start = idx + len(delim)

    if not positions:
        return [prompt_text]

    positions = sorted(set(positions))
    segments: List[str] = []
    prev = 0
    for pos in positions:
        if pos > prev:
            segments.append(prompt_text[prev:pos])
            prev = pos
    if prev < len(prompt_text):
        segments.append(prompt_text[prev:])
    return segments


class TurnTokenCache:
    """Bounded Blake2b-keyed LRU cache mapping rendered turn strings / message tuples -> `list[int]`.

    Eliminates redundant BPE re-tokenization across multi-turn sessions (`50K-800K` context:
    `47-100 ms -> <1 ms`) while staying 100% bit-exact.
    """

    def __init__(
        self,
        *,
        max_entries: int = 512,
        max_total_tokens: int = 2_000_000,
    ) -> None:
        self.max_entries: int = max(1, int(max_entries))
        self.max_total_tokens: int = max(1, int(max_total_tokens))
        self._lock = threading.Lock()
        self._entries: "OrderedDict[bytes, List[int]]" = OrderedDict()
        self._total_tokens: int = 0
        self._hits: int = 0
        self._misses: int = 0

    @staticmethod
    def make_key(key_material: Union[str, Sequence[Any]], *, namespace: str = "") -> bytes:
        """Compute a collision-resistant 32-byte Blake2b digest for a turn string or tuple."""
        h = hashlib.blake2b(digest_size=32)
        ns_b = namespace.encode("utf-8", errors="replace")
        h.update(struct.pack("<Q", len(ns_b)))
        h.update(ns_b)
        if isinstance(key_material, str):
            raw = key_material.encode("utf-8", errors="surrogatepass")
            h.update(b"\x01")
            h.update(struct.pack("<Q", len(raw)))
            h.update(raw)
        else:
            h.update(b"\x02")
            h.update(struct.pack("<Q", len(key_material)))
            for item in key_material:
                if isinstance(item, bytes):
                    raw = item
                elif isinstance(item, str):
                    raw = item.encode("utf-8", errors="surrogatepass")
                else:
                    raw = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
                h.update(struct.pack("<Q", len(raw)))
                h.update(raw)
        return h.digest()

    def get(
        self,
        key_material: Union[str, Sequence[Any]],
        *,
        namespace: str = "",
    ) -> Optional[List[int]]:
        """Look up cached token IDs by rendered turn string or message tuple (returns copy or None)."""
        key = self.make_key(key_material, namespace=namespace)
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None:
                self._entries.move_to_end(key)
                self._hits += 1
                return list(hit)
            self._misses += 1
            return None

    def put(
        self,
        key_material: Union[str, Sequence[Any]],
        tokens: Sequence[int],
        *,
        namespace: str = "",
    ) -> None:
        """Insert token IDs for `key_material` and enforce `max_entries` + `max_total_tokens` LRU bounds."""
        tok_list = [int(t) for t in tokens]
        tok_len = len(tok_list)
        if tok_len > self.max_total_tokens:
            return
        key = self.make_key(key_material, namespace=namespace)
        with self._lock:
            prev = self._entries.pop(key, None)
            if prev is not None:
                self._total_tokens = max(0, self._total_tokens - len(prev))
            self._entries[key] = tok_list
            self._total_tokens += tok_len
            while len(self._entries) > self.max_entries or self._total_tokens > self.max_total_tokens:
                _, evicted = self._entries.popitem(last=False)
                self._total_tokens = max(0, self._total_tokens - len(evicted))

    def get_or_encode(
        self,
        key_material: Union[str, Sequence[Any]],
        encode_fn: Callable[[Any], Sequence[int]],
        *,
        namespace: str = "",
    ) -> List[int]:
        """Return cached tokens for `key_material`, or compute via `encode_fn`, cache, and return."""
        hit = self.get(key_material, namespace=namespace)
        if hit is not None:
            return hit
        toks = [int(t) for t in encode_fn(key_material)]
        self.put(key_material, toks, namespace=namespace)
        return toks

    def encode_turns(
        self,
        turns: Sequence[Union[str, Sequence[Any]]],
        encode_fn: Callable[[Any], Sequence[int]],
        *,
        namespace: str = "",
    ) -> List[int]:
        """Encode a sequence of turn segments reusing cached token IDs for every unchanged turn."""
        out: List[int] = []
        for turn in turns:
            out.extend(self.get_or_encode(turn, encode_fn, namespace=namespace))
        return out

    def encode_prompt(
        self,
        prompt_text: str,
        tokenizer: Any,
        *,
        namespace: str = "",
    ) -> List[int]:
        """Encode a full rendered prompt with automatic per-turn caching across verified special delimiters."""
        if not prompt_text:
            return []
        ns = namespace or f"tok:{id(tokenizer)}"

        def _enc(seg: str) -> List[int]:
            return [int(t) for t in tokenizer.encode(seg, add_special_tokens=False)]

        segments = _split_prompt_into_special_turns(prompt_text, tokenizer)
        if len(segments) > 1:
            return self.encode_turns(segments, _enc, namespace=ns)
        return self.get_or_encode(prompt_text, _enc, namespace=ns)

    def clear(self) -> int:
        """Evict all cached entries and return the number of entries cleared."""
        with self._lock:
            n = len(self._entries)
            self._entries.clear()
            self._total_tokens = 0
            return n

    def stats(self) -> Dict[str, Any]:
        """Return live LRU telemetry (`entries`, `total_tokens`, `hits`, `misses`, `hit_rate`)."""
        with self._lock:
            total_lookups = self._hits + self._misses
            return {
                "entries": len(self._entries),
                "total_tokens": self._total_tokens,
                "max_entries": self.max_entries,
                "max_total_tokens": self.max_total_tokens,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total_lookups, 4) if total_lookups > 0 else 0.0,
            }


__all__ = [
    "WARM_CACHE_SCHEMA_VERSION",
    "compute_weight_digest",
    "compute_model_fingerprint",
    "serialize_cache_to_tensors",
    "serialize_snapshot_to_tensors",
    "deserialize_tensors_into_cache",
    "find_turn_boundary_checkpoints",
    "get_macos_memory_stats",
    "get_process_phys_footprint_bytes",
    "WarmDiskCache",
    "TurnTokenCache",
]
