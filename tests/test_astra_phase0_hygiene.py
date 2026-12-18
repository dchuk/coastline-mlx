"""Unit tests for Astra Phase 0 shared cache, session, server, and CLI hygiene fixes."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from mlx_lm.models.cache import ArraysCache, KVCache

from coastline_mlx.cli import _maybe_apply_inkling_cb_boost
from coastline_mlx.inkling2.model import (
    CoastlineInkling2Cache,
    CoastlineInkling2Config,
    CoastlineInkling2Model,
)
from coastline_mlx.inkling2.speculator import CoastlineInkling2Drafter
from coastline_mlx.mtp import StreamStep
from coastline_mlx.qwen4.dflash import CoastlineQwen4DFlashDrafter
from coastline_mlx.qwen4.session import (
    HotSessionPool,
    eval_qwen4_cache,
    rewind_qwen4_cache,
    snapshot_qwen4_cache,
)
from coastline_mlx.server import CoastlineEngine, ModelRegistry, create_app
from coastline_mlx.warm_cache import (
    WARM_CACHE_SCHEMA_VERSION,
    WarmDiskCache,
    _build_model_fingerprint_parts,
    compute_model_fingerprint,
    deserialize_tensors_into_cache,
    serialize_cache_to_tensors,
    serialize_snapshot_to_tensors,
)


def _make_small_inkling_cfg(*, window: int = 8) -> CoastlineInkling2Config:
    """Small 4-visit Inkling2 config (2 local ring visits, 2 global visits) for fast unit tests."""
    return CoastlineInkling2Config(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window_size=window,
        sconv_kernel_size=4,
        core_start=0,
        core_end=2,
        num_passes=2,
        local_layer_ids=(0,),
    )


def _append_token_values(cache: CoastlineInkling2Cache, values: Sequence[float]) -> None:
    """Append deterministic per-token KV values (k = +v, v = -v) across all visits."""
    n = len(values)
    vals_arr = np.asarray(values, dtype=np.float16).reshape(n, 1, 1)
    k_base = mx.array(np.broadcast_to(vals_arr, (n, cache.cfg.num_key_value_heads, cache.cfg.head_dim)).copy())
    v_base = mx.array(np.broadcast_to(-vals_arr, (n, cache.cfg.num_key_value_heads, cache.cfg.head_dim)).copy())
    for i, kv in enumerate(cache.kv):
        kv.append(k_base + mx.array(float(i) * 0.125, dtype=mx.float16), v_base - mx.array(float(i) * 0.125, dtype=mx.float16))
        last_v = float(values[-1])
        cache.k_conv[i] = mx.full((3, kv.n_kv * kv.head_dim), last_v, dtype=mx.float32)
        cache.v_conv[i] = mx.full((3, kv.n_kv * kv.head_dim), -last_v, dtype=mx.float32)
        cache.attn_conv[i] = mx.full((3, cache.cfg.hidden_size), last_v + 1.0, dtype=mx.float32)
        cache.mlp_conv[i] = mx.full((3, cache.cfg.hidden_size), last_v + 2.0, dtype=mx.float32)
    eval_qwen4_cache(cache)


def _snapshot_chronological_kv(cache: CoastlineInkling2Cache) -> List[tuple[np.ndarray, np.ndarray]]:
    out: List[tuple[np.ndarray, np.ndarray]] = []
    for kv in cache.kv:
        k, v = kv.fetch_chronological()
        mx.eval(k, v)
        out.append((np.asarray(k, dtype=np.float16).copy(), np.asarray(v, dtype=np.float16).copy()))
    return out


# ==============================================================================
# 1. Inkling Local-Ring Checkpoint Immutability Across Wrap, Rewinds & SSD
# ==============================================================================


def test_inkling_local_ring_snapshot_immutability_wrap_rewind_and_ssd(tmp_path) -> None:
    """Full-ring wrap + >=2 overwritten slots + rewind + divergent suffix + 2nd rewind + SSD roundtrip."""
    cfg = _make_small_inkling_cfg(window=8)
    cache = CoastlineInkling2Cache(cfg)

    # 1. Fill full 8-token ring (offset=8, ring_ptr=0) in two partial appends.
    base_vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    _append_token_values(cache, base_vals[:4])
    _append_token_values(cache, base_vals[4:])
    assert cache.offset == 8
    assert cache.kv[0].is_ring is True and cache.kv[0].ring_ptr == 0
    ref_kv8 = _snapshot_chronological_kv(cache)

    # 2. Capture snapshot at full ring (offset=8, ring_ptr=0).
    snap8 = snapshot_qwen4_cache(cache)
    assert snap8.offset == 8
    assert snap8.inkling_state is not None
    assert snap8.inkling_state["kv_meta"][0][2] is not cache.kv[0].k
    assert snap8.inkling_state["kv_meta"][0][3] is not cache.kv[0].v

    # 3. Overwrite 3 wrapped slots (physical slots 0, 1, 2) with abandoned continuation [100, 101, 102].
    _append_token_values(cache, [100.0, 101.0, 102.0])
    assert cache.offset == 11
    assert cache.kv[0].ring_ptr == 3
    # Live ring slot 1 now contains 101.0; snapshot slot 1 MUST still contain original 2.0!
    assert float(cache.kv[0].k[1, 0, 0].item()) == 101.0
    assert float(snap8.inkling_state["kv_meta"][0][2][1, 0, 0].item()) == 2.0

    # 4. Delayed SSD serialization of snap8 AFTER overwrites must match original offset=8 bit-for-bit!
    disk = WarmDiskCache(tmp_path / "warm", fingerprint="ring_immut_fp", min_tokens=4)
    try:
        toks_8 = [10, 11, 12, 13, 14, 15, 16, 17]
        assert disk.save_async(toks_8, cache, snapshot=snap8) is True
        disk.flush(timeout=5.0)
        found = disk.find_longest_prefix(toks_8 + [99], min_prefix_len=4)
        assert found is not None and found[0] == 8
        restored_pair = disk.restore(found[1], lambda: CoastlineInkling2Cache(cfg))
        assert restored_pair is not None
        rcache, rtoks = restored_pair
        assert rtoks == toks_8 and rcache.offset == 8
        restored_kv8 = _snapshot_chronological_kv(rcache)
        for i in range(len(cache.kv)):
            assert np.array_equal(restored_kv8[i][0], ref_kv8[i][0])
            assert np.array_equal(restored_kv8[i][1], ref_kv8[i][1])
    finally:
        disk.close(timeout=5.0)

    # 5. Rewind #1 back to offset=8 -> exact match, and restored live ring does not alias snap8.
    rewind_qwen4_cache(cache, snap8)
    assert cache.offset == 8
    assert cache.kv[0].ring_ptr == 0
    assert cache.kv[0].k is not snap8.inkling_state["kv_meta"][0][2]
    assert cache.kv[0].v is not snap8.inkling_state["kv_meta"][0][3]
    rw1_kv8 = _snapshot_chronological_kv(cache)
    for i in range(len(cache.kv)):
        assert np.array_equal(rw1_kv8[i][0], ref_kv8[i][0])
        assert np.array_equal(rw1_kv8[i][1], ref_kv8[i][1])

    # 6. Append 1 divergent token (200.0) -> overwrites physical slot 0 ONLY; slot 1 MUST be 2.0 (NOT 101.0!).
    _append_token_values(cache, [200.0])
    assert cache.offset == 9
    assert cache.kv[0].ring_ptr == 1
    cold_div1 = CoastlineInkling2Cache(cfg)
    _append_token_values(cold_div1, base_vals + [200.0])
    got_div1 = _snapshot_chronological_kv(cache)
    ref_div1 = _snapshot_chronological_kv(cold_div1)
    for i in range(len(cache.kv)):
        assert np.array_equal(got_div1[i][0], ref_div1[i][0])
        assert np.array_equal(got_div1[i][1], ref_div1[i][1])

    # 7. Append 3 more divergent tokens (overwriting slots 1, 2, 3), then Rewind #2 to the SAME snap8!
    _append_token_values(cache, [201.0, 202.0, 203.0])
    assert cache.offset == 12
    rewind_qwen4_cache(cache, snap8)
    assert cache.offset == 8
    assert cache.kv[0].ring_ptr == 0
    rw2_kv8 = _snapshot_chronological_kv(cache)
    for i in range(len(cache.kv)):
        assert np.array_equal(rw2_kv8[i][0], ref_kv8[i][0])
        assert np.array_equal(rw2_kv8[i][1], ref_kv8[i][1])

    # 8. Divergent suffix after Rewind #2 matches cold execution bit-for-bit.
    _append_token_values(cache, [300.0, 301.0])
    cold_div2 = CoastlineInkling2Cache(cfg)
    _append_token_values(cold_div2, base_vals + [300.0, 301.0])
    got_div2 = _snapshot_chronological_kv(cache)
    ref_div2 = _snapshot_chronological_kv(cold_div2)
    for i in range(len(cache.kv)):
        assert np.array_equal(got_div2[i][0], ref_div2[i][0])
        assert np.array_equal(got_div2[i][1], ref_div2[i][1])


# ==============================================================================
# 2. Semantic Fingerprint, Schema v2 Bump & PLE N-gram Reconstruction
# ==============================================================================


def test_semantic_fingerprint_flags_schema_v2_and_checkpoint_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Fingerprint includes schema v2, execution semantics, and checkpoint identity; v1 files are ignored."""
    for env_k in (
        "COASTLINE_PREFILL_MOE_TOPK",
        "COASTLINE_QWEN4_FP16_PREFILL",
        "COASTLINE_QSA_SPARSE_PREFILL",
        "COASTLINE_QSA_PREFILL_BUDGET",
        "COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL",
        "COASTLINE_TAIL_NARROW",
        "COASTLINE_INKLING_FUSED_PREFILL_MMA",
        "COASTLINE_INKLING_FUSED_MOE_MMA",
        "COASTLINE_QWEN4_FUSED_MOE_MMA",
        "COASTLINE_QWEN4_GPU_MOE_PREFILL",
    ):
        monkeypatch.delenv(env_k, raising=False)

    assert WARM_CACHE_SCHEMA_VERSION == 2

    q4_model = SimpleNamespace(
        kv_quant="tq4",
        weight_mode="soa",
        exact_fp16=False,
        checkpoint_path="/models/qwen4/snapshots/rev_aaa",
        engram_table=SimpleNamespace(path="/models/qwen4/snapshots/rev_aaa/engram.safetensors"),
        config=SimpleNamespace(
            hidden_size=2048,
            num_hidden_layers=40,
            vocab_size=248320,
            qsa_topk=2048,
            num_experts_per_tok=8,
        ),
    )
    ink_model = SimpleNamespace(
        kv_quant="fp16",
        weight_mode="aosoa",
        exact_fp16=False,
        checkpoint_path="/models/inkling2/snapshots/rev_111",
        config=SimpleNamespace(
            hidden_size=2304,
            num_hidden_layers=24,
            num_visits=48,
            vocab_size=200064,
            num_experts_per_tok=8,
        ),
    )

    # Schema v2 is embedded in the hashed payload
    parts_q4 = _build_model_fingerprint_parts(q4_model, model_id="qwen4")
    assert parts_q4["schema"] == 2
    assert parts_q4["prefill_moe_topk"] == 0

    # COASTLINE_PREFILL_MOE_TOPK: 4 != 0, while 0 == unset == 8
    fp_q4_base = compute_model_fingerprint(q4_model, model_id="qwen4")
    monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "0")
    assert compute_model_fingerprint(q4_model, model_id="qwen4") == fp_q4_base
    monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "8")
    assert compute_model_fingerprint(q4_model, model_id="qwen4") == fp_q4_base
    monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "4")
    fp_q4_topk4 = compute_model_fingerprint(q4_model, model_id="qwen4")
    assert fp_q4_topk4 != fp_q4_base
    monkeypatch.delenv("COASTLINE_PREFILL_MOE_TOPK", raising=False)

    # Qwen4 FP16 prefill, QSA sparse prefill + budget, fused MoE MMA, tail narrow
    monkeypatch.setenv("COASTLINE_QWEN4_FP16_PREFILL", "0")
    fp_q4_fp16_off = compute_model_fingerprint(q4_model, model_id="qwen4")
    monkeypatch.setenv("COASTLINE_QWEN4_FP16_PREFILL", "1")
    fp_q4_fp16_on = compute_model_fingerprint(q4_model, model_id="qwen4")
    assert fp_q4_fp16_off != fp_q4_fp16_on
    monkeypatch.delenv("COASTLINE_QWEN4_FP16_PREFILL", raising=False)

    monkeypatch.setenv("COASTLINE_QSA_SPARSE_PREFILL", "1")
    monkeypatch.setenv("COASTLINE_QSA_PREFILL_BUDGET", "1024")
    fp_q4_sparse_1k = compute_model_fingerprint(q4_model, model_id="qwen4")
    monkeypatch.setenv("COASTLINE_QSA_PREFILL_BUDGET", "2048")
    fp_q4_sparse_2k = compute_model_fingerprint(q4_model, model_id="qwen4")
    assert fp_q4_sparse_1k != fp_q4_base
    assert fp_q4_sparse_1k != fp_q4_sparse_2k
    monkeypatch.delenv("COASTLINE_QSA_SPARSE_PREFILL", raising=False)
    monkeypatch.delenv("COASTLINE_QSA_PREFILL_BUDGET", raising=False)

    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_MOE_MMA", "0")
    fp_q4_mma0 = compute_model_fingerprint(q4_model, model_id="qwen4")
    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_MOE_MMA", "1")
    fp_q4_mma1 = compute_model_fingerprint(q4_model, model_id="qwen4")
    assert fp_q4_mma0 != fp_q4_mma1
    monkeypatch.delenv("COASTLINE_QWEN4_FUSED_MOE_MMA", raising=False)

    # Inkling sparse global prefill, tail narrow, fused MMA flags
    fp_ink_base = compute_model_fingerprint(ink_model, model_id="inkling")
    monkeypatch.setenv("COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL", "2048")
    assert compute_model_fingerprint(ink_model, model_id="inkling") != fp_ink_base
    monkeypatch.delenv("COASTLINE_INKLING_SPARSE_GLOBAL_PREFILL", raising=False)

    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "0")
    assert compute_model_fingerprint(ink_model, model_id="inkling") != fp_ink_base
    monkeypatch.delenv("COASTLINE_TAIL_NARROW", raising=False)

    monkeypatch.setenv("COASTLINE_INKLING_FUSED_PREFILL_MMA", "1")
    assert compute_model_fingerprint(ink_model, model_id="inkling") != fp_ink_base
    monkeypatch.delenv("COASTLINE_INKLING_FUSED_PREFILL_MMA", raising=False)

    monkeypatch.setenv("COASTLINE_INKLING_FUSED_MOE_MMA", "1")
    assert compute_model_fingerprint(ink_model, model_id="inkling") != fp_ink_base
    monkeypatch.delenv("COASTLINE_INKLING_FUSED_MOE_MMA", raising=False)

    # Checkpoint path / revision identity changes fingerprint
    q4_rev2 = SimpleNamespace(**vars(q4_model))
    q4_rev2.checkpoint_path = "/models/qwen4/snapshots/rev_bbb"
    assert compute_model_fingerprint(q4_rev2, model_id="qwen4") != fp_q4_base
    assert (
        compute_model_fingerprint(q4_model, model_id="qwen4", checkpoint_id="rev-x")
        != compute_model_fingerprint(q4_model, model_id="qwen4", checkpoint_id="rev-y")
    )

    # Legacy schema v1 disk entry is cleanly ignored by WarmDiskCache._load_index()
    fp_dir = tmp_path / "warm" / "legacy_fp_test"
    fp_dir.mkdir(parents=True, exist_ok=True)
    legacy_sp = fp_dir / "legacykey.safetensors"
    legacy_jp = fp_dir / "legacykey.json"
    mx.save_safetensors(str(legacy_sp), {"dummy": mx.zeros((1,), dtype=mx.float16)})
    legacy_jp.write_text(
        json.dumps(
            {
                "fingerprint": "legacy_fp_test",
                "cache_kind": "inkling2",
                "tokens": [1, 2, 3, 4, 5],
                "meta": {"offset": 5, "visits": []},
                "last_used": time.time(),
            }
        ),
        encoding="utf-8",
    )
    disk = WarmDiskCache(tmp_path / "warm", fingerprint="legacy_fp_test", min_tokens=4)
    try:
        assert disk.stats()["entries"] == 0
        assert disk.find_longest_prefix([1, 2, 3, 4, 5, 6], min_prefix_len=1) is None
    finally:
        disk.close(timeout=5.0)


def test_qwen4_ple_ngram_ctx_reconstructed_from_committed_tokens() -> None:
    """Serialization never writes stale CPU `ngram_ctx` when GPU `ngram_ctx_mx` is dirty."""
    gdn = ArraysCache(size=2)
    gdn[0] = mx.zeros((1, 2, 4), dtype=mx.float32)
    gdn[1] = mx.zeros((1, 2, 4, 4), dtype=mx.float32)
    kv = KVCache()
    kv.update_and_fetch(
        mx.ones((1, 2, 6, 8), dtype=mx.float16),
        mx.ones((1, 2, 6, 8), dtype=mx.float16),
    )

    class _MiniQwen4Cache:
        def __init__(self) -> None:
            self.layer_caches = [gdn, kv]
            self.idx_caches: Dict[int, Dict[str, Any]] = {}
            self.ple_cache: Dict[str, Any] = {
                # Intentionally stale CPU array (as occurs on `metal_nocopy` GPU T=1 decode)
                "ngram_ctx": np.array([[1, 2]], dtype=np.int64),
                "ngram_ctx_mx": mx.array([[55, 66]], dtype=mx.int64),
                "ngram_ctx_gpu_dirty": True,
                "conv_state": mx.ones((1, 4, 8), dtype=mx.float32),
            }

        @property
        def offset(self) -> int:
            return int(self.layer_caches[1].offset)

    cache = _MiniQwen4Cache()
    tokens = [10, 20, 30, 40, 77, 88]

    # 1. With committed `tokens`: reconstructs trailing [77, 88] directly from tokens.
    kind1, meta1, tens1 = serialize_cache_to_tensors(cache, tokens=tokens)
    assert kind1 == "qwen4"
    assert meta1["ple"]["ngram_ctx"] == [[77, 88]]

    # 2. Without `tokens`: falls back to `ngram_ctx_mx` ([55, 66]), NOT stale CPU [1, 2].
    _k2, meta2, _t2 = serialize_cache_to_tensors(cache)
    assert meta2["ple"]["ngram_ctx"] == [[55, 66]]

    # 3. Snapshot serialization with committed `tokens` also reconstructs [77, 88].
    snap = snapshot_qwen4_cache(cache)
    _k3, meta3, _t3 = serialize_snapshot_to_tensors(cache, snap, tokens=tokens)
    assert meta3["ple"]["ngram_ctx"] == [[77, 88]]

    # 4. Restore hydrates both CPU & GPU copies and marks `ngram_ctx_gpu_dirty = False`.
    fresh = _MiniQwen4Cache()
    fresh.layer_caches = [ArraysCache(size=2), KVCache()]
    fresh.ple_cache = {}
    deserialize_tensors_into_cache(fresh, kind1, meta1, tens1)
    assert np.array_equal(fresh.ple_cache["ngram_ctx"], np.array([[77, 88]], dtype=np.int64))
    assert np.array_equal(
        np.asarray(fresh.ple_cache["ngram_ctx_mx"], dtype=np.int64),
        np.array([[77, 88]], dtype=np.int64),
    )
    assert fresh.ple_cache["ngram_ctx_gpu_dirty"] is False


# ==============================================================================
# 3. WarmDiskCache Idle Tensor Release, Close/Shutdown & Byte-Bounded Queue
# ==============================================================================


def test_warm_disk_cache_close_idle_release_and_byte_budget(tmp_path) -> None:
    """`close()` joins writer thread, idle loop drops `item`/`tensors`, and `max_pending_bytes` guards pre-serialize."""
    cfg = _make_small_inkling_cfg(window=8)
    cache = CoastlineInkling2Cache(cfg)
    _append_token_values(cache, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    # 1. Idle writer loop drops `item` / `tensors` references, and `close()` is idempotent & joins thread.
    disk = WarmDiskCache(tmp_path / "warm_close", fingerprint="close_hygiene_fp", min_tokens=4)
    assert disk._writer.is_alive() is True
    assert disk.save_async([10, 11, 12, 13, 14, 15], cache) is True
    disk.flush(timeout=5.0)

    # Inspect live writer frame while blocked on `_write_q.get()` to confirm zero retained tensors!
    deadline = time.monotonic() + 2.0
    writer_locals: Optional[Dict[str, Any]] = None
    while time.monotonic() < deadline:
        f = sys._current_frames().get(disk._writer.ident or -1)
        while f is not None and f.f_code.co_name != "_writer_loop":
            f = f.f_back
        if f is not None and f.f_locals.get("item") is None and f.f_locals.get("tensors") is None:
            writer_locals = dict(f.f_locals)
            break
        time.sleep(0.01)
    assert writer_locals is not None
    assert writer_locals.get("item") is None
    assert writer_locals.get("tensors") is None
    assert writer_locals.get("payload") is None
    assert disk.stats()["pending_bytes"] == 0

    disk.close(timeout=5.0)
    assert disk._writer.is_alive() is False
    assert disk.stats()["closed"] is True
    assert disk.stats()["disk_writes"] == 1
    # Idempotent close + post-close save_async cleanly rejected
    disk.close(timeout=5.0)
    disk.shutdown(timeout=5.0)
    assert disk.save_async([20, 21, 22, 23, 24, 25], cache) is False

    # 2. Byte-bounded pending queue rejects oversize writes BEFORE serializing/copying tensors!
    tiny_disk = WarmDiskCache(
        tmp_path / "warm_tiny",
        fingerprint="tiny_budget_fp",
        min_tokens=4,
        max_pending_bytes=64,
    )
    try:
        with mock.patch(
            "coastline_mlx.warm_cache.serialize_cache_to_tensors",
            wraps=serialize_cache_to_tensors,
        ) as spy_ser:
            ok = tiny_disk.save_async([30, 31, 32, 33, 34, 35], cache)
        assert ok is False
        assert spy_ser.call_count == 0
        st = tiny_disk.stats()
        assert st["dropped_writes"] == 1
        assert st["pending_bytes"] == 0
    finally:
        tiny_disk.close(timeout=5.0)

    # 3. ModelRegistry eviction / CoastlineEngine.shutdown() stops & joins WarmDiskCache writer thread!
    evict_disk = WarmDiskCache(tmp_path / "warm_evict", fingerprint="evict_fp", min_tokens=4)
    eng_a = CoastlineEngine.__new__(CoastlineEngine)
    eng_a.model_id = "org/model-a"
    eng_a.created_ts = 1700000000
    eng_a.model = None
    eng_a.drafter = None
    eng_a._active_cancel_event = None
    eng_a._session_index = None
    eng_a._disk_cache = evict_disk
    eng_a._session_pool = HotSessionPool(max_slots=1, max_checkpoints=2, disk_cache=evict_disk)
    eng_a._executor = None

    eng_b = CoastlineEngine.__new__(CoastlineEngine)
    eng_b.model_id = "org/model-b"
    eng_b.created_ts = 1700000001
    eng_b.model = None
    eng_b.drafter = None
    eng_b._active_cancel_event = None
    eng_b._session_index = None
    eng_b._disk_cache = None
    eng_b._session_pool = None
    eng_b._executor = None

    assert evict_disk._writer.is_alive() is True
    reg = ModelRegistry(max_loaded_models=1)
    reg.register("org/model-a", lambda: eng_a, preloaded_engine=eng_a)
    reg.register("org/model-b", lambda: eng_b)
    _ = reg.get_engine("org/model-b")  # Evicts & closes eng_a
    assert evict_disk._writer.is_alive() is False
    assert evict_disk.stats()["closed"] is True
    reg.close_all()


# ==============================================================================
# 4. Inkling Deserialization Fail-Closed Validation
# ==============================================================================


def test_inkling_deserialization_fails_closed_on_corrupted_state() -> None:
    """Corrupted ring_ptr, KV shapes/dtypes, conv shapes/dtypes, or mismatched visit offsets raise ValueError."""
    cfg = _make_small_inkling_cfg(window=8)
    cache = CoastlineInkling2Cache(cfg)
    _append_token_values(cache, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    kind, meta, tensors = serialize_cache_to_tensors(cache)
    assert kind == "inkling2"

    def _clone_meta() -> Dict[str, Any]:
        return json.loads(json.dumps(meta))

    # 1. Negative ring_ptr on local ring visit
    m_neg_ptr = _clone_meta()
    m_neg_ptr["visits"][0]["ring_ptr"] = -1
    target = CoastlineInkling2Cache(cfg)
    with pytest.raises(ValueError, match="ring_ptr"):
        deserialize_tensors_into_cache(target, kind, m_neg_ptr, tensors)
    assert target.offset == 0

    # 2. Out-of-bounds ring_ptr == window on local ring visit
    m_oob_ptr = _clone_meta()
    m_oob_ptr["visits"][0]["ring_ptr"] = 8
    with pytest.raises(ValueError, match="ring_ptr"):
        deserialize_tensors_into_cache(CoastlineInkling2Cache(cfg), kind, m_oob_ptr, tensors)

    # 3. Non-zero ring_ptr on global non-ring visit
    m_global_ptr = _clone_meta()
    m_global_ptr["visits"][1]["ring_ptr"] = 2
    with pytest.raises(ValueError, match="ring_ptr"):
        deserialize_tensors_into_cache(CoastlineInkling2Cache(cfg), kind, m_global_ptr, tensors)

    # 4. Mismatched per-visit offset across visits
    m_off_mismatch = _clone_meta()
    m_off_mismatch["visits"][2]["offset"] = 5
    with pytest.raises(ValueError, match="offset"):
        deserialize_tensors_into_cache(CoastlineInkling2Cache(cfg), kind, m_off_mismatch, tensors)

    # 5. Wrong KV tensor shape
    t_bad_shape = dict(tensors)
    t_bad_shape["kv.0.k"] = tensors["kv.0.k"][:5]
    with pytest.raises(ValueError, match="shape"):
        deserialize_tensors_into_cache(CoastlineInkling2Cache(cfg), kind, meta, t_bad_shape)

    # 6. Wrong KV tensor dtype (float32 instead of float16)
    t_bad_dtype = dict(tensors)
    t_bad_dtype["kv.0.v"] = tensors["kv.0.v"].astype(mx.float32)
    with pytest.raises(ValueError, match="dtype"):
        deserialize_tensors_into_cache(CoastlineInkling2Cache(cfg), kind, meta, t_bad_dtype)

    # 7. Wrong convolution shape
    t_bad_conv = dict(tensors)
    t_bad_conv["k_conv.0"] = mx.zeros((2, 16), dtype=mx.float32)
    with pytest.raises(ValueError, match="k_conv.0"):
        deserialize_tensors_into_cache(CoastlineInkling2Cache(cfg), kind, meta, t_bad_conv)

    # 8. Wrong convolution dtype
    t_bad_conv_dt = dict(tensors)
    t_bad_conv_dt["attn_conv.1"] = mx.zeros((3, 32), dtype=mx.int32)
    with pytest.raises(ValueError, match="attn_conv.1"):
        deserialize_tensors_into_cache(CoastlineInkling2Cache(cfg), kind, meta, t_bad_conv_dt)

    # 9. Missing required tensor
    t_missing = dict(tensors)
    del t_missing["mlp_conv.0"]
    with pytest.raises(ValueError, match="mlp_conv.0"):
        deserialize_tensors_into_cache(CoastlineInkling2Cache(cfg), kind, meta, t_missing)


# ==============================================================================
# 5. Inkling Mid-Prefill Checkpoint Streaming (`persist_prefix_fn` & `_prefill_sync`)
# ==============================================================================


def test_inkling_mid_prefill_checkpoint_streaming_and_ram_cap(tmp_path) -> None:
    """Server wires `persist_prefix_fn` for Inkling and streams/prunes interior checkpoints mid-prefill."""
    cfg = _make_small_inkling_cfg(window=8)

    class _FakeInklingModel(CoastlineInkling2Model):
        def __init__(self) -> None:
            self.config = cfg
            self.kv_quant = "fp16"

        @property
        def state(self) -> List[mx.array]:
            return []

        def make_cache(self) -> CoastlineInkling2Cache:
            return CoastlineInkling2Cache(self.config)

        def forward_hidden(self, input_ids: mx.array, cache: Any = None, *, capture_taps: bool = False, last_only: bool = False):
            t_len = int(input_ids.shape[-1])
            if cache is not None:
                _append_token_values(cache, [float(i + 1) for i in range(t_len)])
            h = mx.zeros((1 if last_only else t_len, 4), dtype=mx.bfloat16)
            taps = mx.zeros((4, t_len, 4), dtype=mx.bfloat16) if capture_taps else None
            return h, taps

    class _MinTok:
        eos_token_id = 2
        bos_token_id = 1
        chat_template = None

        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            return [10, 11, 12]

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
            return "ok"

    model = _FakeInklingModel()
    eng = CoastlineEngine(
        model,
        _MinTok(),
        eos_token_ids={2},
        model_id="test-inkling-stream",
        session_cache=True,
        session_max_slots=1,
        session_max_checkpoints=2,
        max_cache_gb=0.0,
        disk_cache_dir=str(tmp_path / "warm_ink"),
    )
    try:
        assert eng._disk_cache is not None
        assert eng._session_pool is not None
        eng._disk_cache.min_tokens = 4

        # 1. `_make_step_iter` wires `persist_prefix_fn=eng._session_pool.persist_prefix` on Inkling!
        captured_kw: Dict[str, Any] = {}

        def _fake_ink_stream(*_a: Any, **kw: Any):
            captured_kw.update(kw)
            return iter([])

        with mock.patch("coastline_mlx.server.stream_generate_inkling2", side_effect=_fake_ink_stream):
            eng._make_step_iter(
                [10, 11, 12, 13, 14, 15],
                max_tokens=4,
                temperature=0.0,
                top_p=0.95,
                top_k=20,
                presence_penalty=0.0,
                acquired=None,
                state_out={},
                checkpoint_offsets=[4],
                progress_cb=None,
            )
        assert captured_kw.get("persist_prefix_fn") == eng._session_pool.persist_prefix

        # Also check speculative Inkling path wires `persist_prefix_fn`!
        captured_spec_kw: Dict[str, Any] = {}

        def _fake_ink_spec(*_a: Any, **kw: Any):
            captured_spec_kw.update(kw)
            return iter([])

        eng.drafter = CoastlineInkling2Drafter.__new__(CoastlineInkling2Drafter)
        with mock.patch("coastline_mlx.server.speculative_stream_generate_inkling2", side_effect=_fake_ink_spec):
            eng._make_step_iter(
                [10, 11, 12, 13, 14, 15],
                max_tokens=4,
                temperature=0.0,
                top_p=0.95,
                top_k=20,
                presence_penalty=0.0,
                acquired=None,
                state_out={},
                checkpoint_offsets=[4],
                progress_cb=None,
            )
        assert captured_spec_kw.get("persist_prefix_fn") == eng._session_pool.persist_prefix
        eng.drafter = None

        # 2. `_prefill_sync` streams ALL 5 interior checkpoints to SSD while capping RAM at 2!
        prompt = [100 + i for i in range(60)]
        res = eng._prefill_sync(prompt, complete=True, checkpoint_offsets=[10, 20, 30, 40, 50])
        assert res["status"] == "ok"
        assert res["prefilled_tokens"] == 59
        eng._disk_cache.flush(timeout=5.0)

        # RAM slot keeps ONLY 2 checkpoints (root 10 + latest 50), never all 5!
        slot = eng._session_pool._slots[0]
        assert [cp.offset for cp in slot.checkpoints] == [10, 50]

        # Intermediate checkpoints (20, 30, 40) WERE streamed to SSD mid-prefill!
        for off in (10, 20, 30, 40, 50):
            hit = eng._disk_cache.find_longest_prefix(prompt[:off] + [9999], min_prefix_len=4)
            assert hit is not None and hit[0] == off, f"Expected SSD checkpoint at offset {off}, got {hit}"
    finally:
        eng.close()


# ==============================================================================
# 6. Qwen4 DFlash2 `presence_penalty != 0.0` Routes to Standalone Generation
# ==============================================================================


def test_qwen4_dflash_presence_penalty_routes_to_standalone() -> None:
    """When `presence_penalty != 0.0` on Qwen4+DFlash2, server routes to `stream_generate_tokens`."""

    class _Tok:
        eos_token_id = 2
        bos_token_id = 1
        chat_template = None

        def convert_tokens_to_ids(self, _s: str) -> int:
            return -1

        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            return [10, 11, 12, 13]

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
            return "".join("ok" if int(i) == 10 else "" for i in ids if not (skip_special_tokens and int(i) == 2))

    eng = CoastlineEngine.__new__(CoastlineEngine)
    eng.model = SimpleNamespace(kv_quant="tq4")
    eng.drafter = CoastlineQwen4DFlashDrafter.__new__(CoastlineQwen4DFlashDrafter)
    eng.speculative_mode = "auto"
    eng.is_inkling2 = False
    eng.is_qwen4 = True
    eng.is_loyal = False
    eng.is_qwen38 = False
    eng.is_dflash = True
    eng.is_dspark = False
    eng.enable_rad1 = False
    eng.tokenizer = _Tok()
    eng.eos_token_ids = {2}
    eng.model_id = "test-qwen4-dflash"
    eng.created_ts = 1700000000
    eng.default_max_tokens = 32
    eng.default_thinking_budget = None
    eng.max_cache_gb = None
    eng._active_cancel_event = None
    eng._session_index = None
    eng._disk_cache = None
    eng._session_pool = None
    eng._gpu_lock = asyncio.Lock()
    eng._executor = ThreadPoolExecutor(max_workers=1)

    dflash_calls: List[Dict[str, Any]] = []
    standalone_calls: List[Dict[str, Any]] = []
    mtp_calls: List[Dict[str, Any]] = []

    def _fake_dflash(*_a: Any, **kw: Any):
        dflash_calls.append(dict(kw))
        yield StreamStep(10, 4, 1, 100.0, 50.0, 1.0)
        yield StreamStep(2, 4, 2, 100.0, 50.0, 1.0)

    def _fake_standalone(*_a: Any, **kw: Any):
        standalone_calls.append(dict(kw))
        yield StreamStep(10, 4, 1, 100.0, 50.0, 1.0)
        yield StreamStep(2, 4, 2, 100.0, 50.0, 1.0)

    def _fake_mtp(*_a: Any, **kw: Any):
        mtp_calls.append(dict(kw))
        yield StreamStep(2, 4, 1, 100.0, 50.0, 1.0)

    try:
        client = TestClient(create_app(eng))
        with (
            mock.patch("coastline_mlx.server.speculative_stream_generate_qwen4_dflash", side_effect=_fake_dflash),
            mock.patch("coastline_mlx.server.stream_generate_tokens", side_effect=_fake_standalone),
            mock.patch("coastline_mlx.server.speculative_stream_generate", side_effect=_fake_mtp),
        ):
            # 1. presence_penalty == 0.0 -> stays on DFlash2 speculative path
            r0 = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "presence_penalty": 0.0},
            )
            assert r0.status_code == 200
            assert len(dflash_calls) == 1
            assert len(standalone_calls) == 0
            assert len(mtp_calls) == 0

            # 2. Wave 4 (P0.3): presence_penalty != 0.0 stays on DFlash2 with lossless penalty forwarding!
            r1 = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "presence_penalty": 1.5},
            )
            assert r1.status_code == 200
            assert len(dflash_calls) == 2
            assert dflash_calls[1]["presence_penalty"] == pytest.approx(1.5)
            assert len(standalone_calls) == 0
            assert len(mtp_calls) == 0

            # 3. Negative presence_penalty != 0.0 also stays on DFlash2 with penalty forwarded
            r2 = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "presence_penalty": -0.5},
            )
            assert r2.status_code == 200
            assert len(dflash_calls) == 3
            assert dflash_calls[2]["presence_penalty"] == pytest.approx(-0.5)
            assert len(standalone_calls) == 0
            assert len(mtp_calls) == 0
    finally:
        eng.close()


# ==============================================================================
# 7. CLI Inkling CB-Boost Heuristic (Ignores Non-Model Flag Values)
# ==============================================================================


def test_cli_inkling_cb_boost_ignores_non_model_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_maybe_apply_inkling_cb_boost` inspects ONLY positional model args and `--models` values."""
    non_inkling_invocations = [
        ["chat", "qwen4", "--prompt", "explain inkling"],
        ["chat", "--prompt", "explain inkling", "qwen4"],
        ["generate", "--prompt=explain inkling", "--system", "inkling helper", "qwen4"],
        ["chat", "--prompt", "tell me about inkling"],
        [
            "serve",
            "qwen4",
            "--served-model-name",
            "inkling-alias",
            "--api-key",
            "inkling-secret",
            "--host",
            "inkling.local",
            "--cache-dir",
            "/tmp/inkling-cache",
        ],
        ["serve", "--models", "qwen4,loyal", "--served-model-name", "inkling"],
        ["bench", "qwen4", "--json-out", "/tmp/inkling_bench.json"],
    ]
    for argv in non_inkling_invocations:
        monkeypatch.delenv("MLX_MAX_OPS_PER_BUFFER", raising=False)
        monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
        assert _maybe_apply_inkling_cb_boost(argv) is False, f"Should NOT trigger on {argv}"
        assert "MLX_MAX_OPS_PER_BUFFER" not in os.environ
        assert "MLX_MAX_MB_PER_BUFFER" not in os.environ

    inkling_invocations = [
        ["serve", "inkling"],
        ["serve", "inductiveML/Coastline-Inkling-2-Mini-1.69bit"],
        ["serve", "--models", "qwen4,inkling"],
        ["serve", "--models=qwen4,inkling"],
        ["bench", "--no-warmup", "inkling"],
        ["serve", "--", "inkling"],
    ]
    for argv in inkling_invocations:
        monkeypatch.delenv("MLX_MAX_OPS_PER_BUFFER", raising=False)
        monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
        assert _maybe_apply_inkling_cb_boost(argv) is True, f"Should trigger on {argv}"
        assert os.environ["MLX_MAX_OPS_PER_BUFFER"] == "400"
        assert os.environ["MLX_MAX_MB_PER_BUFFER"] == "1048576"
