"""Unit tests for zero-COW Qwen4 HotSessionPool, cache snapshot/rewind, and warmup."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache

from coastline_mlx.qwen4.session import (
    AcquiredSession,
    HotSessionPool,
    Qwen4CacheSnapshot,
    eval_qwen4_cache,
    rewind_qwen4_cache,
    snapshot_qwen4_cache,
    warmup_qwen4_engine,
)


# ==============================================================================
# Lightweight Mock Qwen4 Caches, DFlash2 Ring, Model & Drafter
# ==============================================================================


class MockTQ4KVCache:
    """Minimal TurboQuant 4-bit KV cache mock matching `.offset`, `.trim`, `.state`."""

    def __init__(self, n_kv_heads: int = 2, head_dim: int = 16, cap: int = 64) -> None:
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.cap = cap
        self.offset = 0
        self.k_codes: Optional[mx.array] = None
        self.k_scales: Optional[mx.array] = None
        self.v_codes: Optional[mx.array] = None
        self.v_scales: Optional[mx.array] = None
        self.trim_calls: List[int] = []

    def append_tokens(self, n_tokens: int, fill_val: int) -> None:
        prev = self.offset
        new_off = prev + n_tokens
        if self.k_codes is None or new_off > int(self.k_codes.shape[2]):
            new_cap = max(self.cap, ((new_off + 63) // 64) * 64)
            kc = mx.zeros((1, self.n_kv_heads, new_cap, self.head_dim // 2), dtype=mx.uint8)
            ks = mx.zeros((1, self.n_kv_heads, new_cap, 1), dtype=mx.float16)
            vc = mx.zeros((1, self.n_kv_heads, new_cap, self.head_dim // 2), dtype=mx.uint8)
            vs = mx.zeros((1, self.n_kv_heads, new_cap, 1), dtype=mx.float16)
            if self.k_codes is not None and prev > 0:
                kc[:, :, :prev, :] = self.k_codes[:, :, :prev, :]
                ks[:, :, :prev, :] = self.k_scales[:, :, :prev, :]
                vc[:, :, :prev, :] = self.v_codes[:, :, :prev, :]
                vs[:, :, :prev, :] = self.v_scales[:, :, :prev, :]
            self.k_codes, self.k_scales, self.v_codes, self.v_scales = kc, ks, vc, vs

        code_byte = int(fill_val) & 0xFF
        scale_val = float((fill_val % 17) + 1) * 0.25
        self.k_codes[:, :, prev:new_off, :] = mx.full(
            (1, self.n_kv_heads, n_tokens, self.head_dim // 2), code_byte, dtype=mx.uint8
        )
        self.k_scales[:, :, prev:new_off, :] = mx.full(
            (1, self.n_kv_heads, n_tokens, 1), scale_val, dtype=mx.float16
        )
        self.v_codes[:, :, prev:new_off, :] = mx.full(
            (1, self.n_kv_heads, n_tokens, self.head_dim // 2), (code_byte + 1) & 0xFF, dtype=mx.uint8
        )
        self.v_scales[:, :, prev:new_off, :] = mx.full(
            (1, self.n_kv_heads, n_tokens, 1), scale_val + 0.125, dtype=mx.float16
        )
        self.offset = new_off

    @property
    def state(self) -> Tuple[Any, ...]:
        return (self.k_codes, self.k_scales, self.v_codes, self.v_scales, self.offset)

    def trim(self, n: int) -> int:
        trimmed = min(self.offset, int(n))
        self.offset -= trimmed
        self.trim_calls.append(trimmed)
        return trimmed


class MockQwen4Cache:
    """4-layer hybrid cache mock: 3 GDN ArraysCaches + 1 Attention (KVCache or MockTQ4KVCache) + idx + PLE."""

    idx_compress: int = 4
    idx_dim: int = 8

    def __init__(
        self,
        attn_kind: str = "kv",
        rollback_log: Optional[List[Tuple[int, int]]] = None,
    ) -> None:
        self.attn_kind = attn_kind
        attn_cache: Any = KVCache() if attn_kind == "kv" else MockTQ4KVCache()
        self.layer_caches: List[Any] = [
            ArraysCache(size=2),
            ArraysCache(size=2),
            ArraysCache(size=2),
            attn_cache,
        ]
        self.idx_caches: Dict[int, Dict[str, Any]] = {3: {}}
        self.ple_cache: Dict[str, Any] = {}
        self._rollback_log = rollback_log

    def __iter__(self):
        return iter(self.layer_caches)

    def __len__(self) -> int:
        return len(self.layer_caches)

    def __getitem__(self, idx: int) -> Any:
        return self.layer_caches[idx]

    @property
    def offset(self) -> int:
        return int(self.layer_caches[3].offset)

    def rollback(self, n_accepted: int, n_verified: int) -> None:
        if self._rollback_log is not None:
            self._rollback_log.append((int(n_accepted), int(n_verified)))
        drop = int(n_verified) - int(n_accepted)
        if drop > 0:
            self.layer_caches[3].trim(drop)

    def advance(
        self,
        tokens: Sequence[int],
        *,
        flush_idx: bool = True,
        gpu_t1_ple: bool = False,
        update_ple: bool = True,
    ) -> None:
        toks = [int(t) for t in tokens]
        n = len(toks)
        if n == 0:
            return

        new_off = self.offset + n
        seed_val = float(new_off * 10 + (toks[-1] % 97))

        # 1. Update GDN ArraysCache layers 0..2 with fresh arrays (no in-place buffer mutation).
        for layer_idx in range(3):
            c = self.layer_caches[layer_idx]
            c[0] = mx.full((1, 3, 8), seed_val + layer_idx * 0.1, dtype=mx.float32)
            c[1] = mx.full((1, 2, 4, 4), seed_val + layer_idx * 0.2 + 1.0, dtype=mx.float32)

        # 2. Update attention layer 3 (KVCache or MockTQ4KVCache).
        attn = self.layer_caches[3]
        if self.attn_kind == "kv":
            k = mx.full((1, 2, n, 16), seed_val * 0.01, dtype=mx.float16)
            v = mx.full((1, 2, n, 16), seed_val * 0.01 + 0.5, dtype=mx.float16)
            attn.update_and_fetch(k, v)
        else:
            attn.append_tokens(n, int(toks[-1]) + new_off)

        # 3. Update QSA idx_caches[3] following exact compress_ratio=4 semantics.
        d = self.idx_caches[3]
        pending = d.get("pending_chunks")
        if pending is None:
            pending = []
            d["pending_chunks"] = pending
        raw_k = mx.array(
            np.full((1, n, self.idx_dim), seed_val * 0.1, dtype=np.float32),
            dtype=mx.float32,
        )
        pending.append(raw_k)
        if flush_idx:
            prev_partial = d.get("partial_keys")
            parts = ([prev_partial] if prev_partial is not None else []) + pending
            partial = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
            pending.clear()
            n_avail = int(partial.shape[1])
            n_new = n_avail // self.idx_compress
            rem = n_avail - n_new * self.idx_compress
            n_pooled = int(d.get("n_pooled", 0))
            pooled_keys = d.get("pooled_keys")
            if n_new > 0:
                blk = partial[:, : n_new * self.idx_compress, :].reshape(
                    1, n_new, self.idx_compress, self.idx_dim
                )
                new_pooled = mx.mean(blk, axis=2)
                if pooled_keys is None or (n_pooled + n_new) > int(pooled_keys.shape[1]):
                    cap = max(16, ((n_pooled + n_new + 15) // 16) * 16)
                    new_buf = mx.zeros((1, cap, self.idx_dim), dtype=mx.float32)
                    if pooled_keys is not None and n_pooled > 0:
                        new_buf[:, :n_pooled, :] = pooled_keys[:, :n_pooled, :]
                    pooled_keys = new_buf
                pooled_keys[:, n_pooled : n_pooled + n_new, :] = new_pooled
                n_pooled += n_new
                d["pooled_keys"] = pooled_keys
                d["n_pooled"] = n_pooled
            d["partial_keys"] = partial[:, n_new * self.idx_compress :, :] if rem > 0 else None

        # 4. Update Layer-2 ple_cache.
        if update_ple:
            self.ple_cache["conv_state"] = mx.full((1, 4, 8), seed_val * 0.25, dtype=mx.float32)
            last_two = (
                [toks[-2], toks[-1]]
                if n >= 2
                else [int(self.ple_cache["ngram_ctx"][0, 1]) if "ngram_ctx" in self.ple_cache else 0, toks[-1]]
            )
            if gpu_t1_ple:
                self.ple_cache["ngram_ctx_mx"] = mx.array([last_two], dtype=mx.int64)
                self.ple_cache["ngram_ctx_gpu_dirty"] = True
            else:
                ctx_np = np.array([last_two], dtype=np.int64)
                self.ple_cache["ngram_ctx"] = ctx_np
                self.ple_cache["ngram_ctx_mx"] = mx.array(ctx_np, dtype=mx.int64)
                self.ple_cache["ngram_ctx_gpu_dirty"] = False


class MockDFlashRing:
    """Minimal DFlash2 sliding-window KV ring mock matching DFlashKvRing snapshot/rewind/materialize."""

    def __init__(self) -> None:
        self.seq_pos = 0
        self.ctx_len = 0
        self.tokens: List[int] = []
        self.snapshot_calls = 0
        self.rewind_calls = 0
        self.materialize_calls = 0

    def append(self, tokens: Sequence[int]) -> None:
        toks = [int(t) for t in tokens]
        self.tokens.extend(toks)
        self.seq_pos += len(toks)
        self.ctx_len = len(self.tokens)

    def snapshot(self) -> Tuple[int, int, List[int]]:
        self.snapshot_calls += 1
        return (self.seq_pos, self.ctx_len, list(self.tokens))

    def rewind(self, snap: Tuple[int, int, List[int]]) -> None:
        self.rewind_calls += 1
        self.seq_pos, self.ctx_len, saved_toks = snap
        self.tokens = list(saved_toks)

    def materialize(self) -> None:
        self.materialize_calls += 1


def _collect_reachable_ids(obj: Any, seen: Optional[set[int]] = None) -> set[int]:
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return seen
    seen.add(oid)
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_reachable_ids(item, seen)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _collect_reachable_ids(k, seen)
            _collect_reachable_ids(v, seen)
    elif hasattr(obj, "__dict__"):
        _collect_reachable_ids(vars(obj), seen)
    return seen


def _idx_rep_len(d: Dict[str, Any], compress: int = 4) -> int:
    n_pooled = int(d.get("n_pooled", 0))
    partial = d.get("partial_keys")
    pending = d.get("pending_chunks") or ()
    return (
        n_pooled * compress
        + (int(partial.shape[1]) if partial is not None else 0)
        + sum(int(p.shape[1]) for p in pending)
    )


# ==============================================================================
# 1. eval_qwen4_cache Tests
# ==============================================================================


@pytest.mark.parametrize("attn_kind", ["kv", "tq4"])
def test_eval_qwen4_cache_materializes_all_four_components(attn_kind: str) -> None:
    cache = MockQwen4Cache(attn_kind=attn_kind)

    # Empty cache should be a safe no-op without calling mx.eval.
    with mock.patch("coastline_mlx.qwen4.session.mx.eval", wraps=mx.eval) as spy_eval:
        eval_qwen4_cache(cache)
        assert spy_eval.call_count == 0

    # Populate all 4 components including pooled_keys, partial_keys, pending_chunks,
    # conv_state, and ngram_ctx_mx.
    cache.advance([1, 2, 3, 4, 5], flush_idx=True)
    cache.advance([6], flush_idx=False, gpu_t1_ple=True)

    with mock.patch("coastline_mlx.qwen4.session.mx.eval", wraps=mx.eval) as spy_eval:
        eval_qwen4_cache(cache)
        assert spy_eval.call_count == 1
        eval_ids = {id(arg) for arg in spy_eval.call_args.args}

    # GDN ArraysCaches
    for i in range(3):
        assert id(cache.layer_caches[i][0]) in eval_ids
        assert id(cache.layer_caches[i][1]) in eval_ids

    # Attention cache (KVCache or MockTQ4KVCache)
    attn = cache.layer_caches[3]
    if attn_kind == "kv":
        assert id(attn.keys) in eval_ids
        assert id(attn.values) in eval_ids
    else:
        assert id(attn.k_codes) in eval_ids
        assert id(attn.k_scales) in eval_ids
        assert id(attn.v_codes) in eval_ids
        assert id(attn.v_scales) in eval_ids

    # QSA idx_caches: pooled_keys, partial_keys, and pending_chunks
    d = cache.idx_caches[3]
    assert id(d["pooled_keys"]) in eval_ids
    assert id(d["partial_keys"]) in eval_ids
    assert len(d["pending_chunks"]) == 1
    assert id(d["pending_chunks"][0]) in eval_ids

    # PLE cache: BOTH conv_state AND ngram_ctx_mx
    assert id(cache.ple_cache["conv_state"]) in eval_ids
    assert id(cache.ple_cache["ngram_ctx_mx"]) in eval_ids


# ==============================================================================
# 2. Zero-COW Snapshot & Rewind Tests
# ==============================================================================


@pytest.mark.parametrize("attn_kind", ["kv", "tq4"])
def test_snapshot_and_rewind_exact_restore_and_zero_cow(attn_kind: str) -> None:
    cache = MockQwen4Cache(attn_kind=attn_kind)
    # 9 tokens flushed -> n_pooled=2 (8 tokens), partial_keys=1 token;
    # then 1 un-flushed token -> pending_chunks=[1 token], total offset=10.
    cache.advance(list(range(1, 10)), flush_idx=True)
    cache.advance([10], flush_idx=False, gpu_t1_ple=False)
    eval_qwen4_cache(cache)

    assert cache.offset == 10
    assert _idx_rep_len(cache.idx_caches[3]) == 10
    assert cache.idx_caches[3]["n_pooled"] == 2
    assert int(cache.idx_caches[3]["partial_keys"].shape[1]) == 1
    assert len(cache.idx_caches[3]["pending_chunks"]) == 1

    # Record ground-truth values before snapshot.
    expected_gdn = [
        (np.asarray(cache.layer_caches[i][0]).copy(), np.asarray(cache.layer_caches[i][1]).copy())
        for i in range(3)
    ]
    expected_pooled_prefix = np.asarray(cache.idx_caches[3]["pooled_keys"][:, :2, :]).copy()
    expected_partial = np.asarray(cache.idx_caches[3]["partial_keys"]).copy()
    expected_pending0 = np.asarray(cache.idx_caches[3]["pending_chunks"][0]).copy()
    expected_ngram_ctx = cache.ple_cache["ngram_ctx"].copy()
    expected_ngram_ctx_mx = np.asarray(cache.ple_cache["ngram_ctx_mx"]).copy()
    expected_conv_state = np.asarray(cache.ple_cache["conv_state"]).copy()

    attn = cache.layer_caches[3]
    idx_d = cache.idx_caches[3]

    # Measure Python refcounts of large in-place buffers BEFORE taking snapshot.
    if attn_kind == "kv":
        rc_before = {
            "keys": sys.getrefcount(attn.keys),
            "values": sys.getrefcount(attn.values),
            "pooled_keys": sys.getrefcount(idx_d["pooled_keys"]),
        }
        forbidden_buf_ids = {id(attn.keys), id(attn.values), id(idx_d["pooled_keys"])}
    else:
        rc_before = {
            "k_codes": sys.getrefcount(attn.k_codes),
            "k_scales": sys.getrefcount(attn.k_scales),
            "v_codes": sys.getrefcount(attn.v_codes),
            "v_scales": sys.getrefcount(attn.v_scales),
            "pooled_keys": sys.getrefcount(idx_d["pooled_keys"]),
        }
        forbidden_buf_ids = {
            id(attn.k_codes),
            id(attn.k_scales),
            id(attn.v_codes),
            id(attn.v_scales),
            id(idx_d["pooled_keys"]),
        }

    snap = snapshot_qwen4_cache(cache)
    assert isinstance(snap, Qwen4CacheSnapshot)
    assert snap.offset == 10
    assert snap.attn_offsets == {3: 10}
    assert snap.approx_bytes > 0

    # ZERO-COW CHECK 1: Refcounts of KV buffers and pooled_keys MUST NOT increase!
    if attn_kind == "kv":
        assert sys.getrefcount(attn.keys) == rc_before["keys"]
        assert sys.getrefcount(attn.values) == rc_before["values"]
        assert sys.getrefcount(idx_d["pooled_keys"]) == rc_before["pooled_keys"]
    else:
        assert sys.getrefcount(attn.k_codes) == rc_before["k_codes"]
        assert sys.getrefcount(attn.k_scales) == rc_before["k_scales"]
        assert sys.getrefcount(attn.v_codes) == rc_before["v_codes"]
        assert sys.getrefcount(attn.v_scales) == rc_before["v_scales"]
        assert sys.getrefcount(idx_d["pooled_keys"]) == rc_before["pooled_keys"]

    # ZERO-COW CHECK 2: Snapshot object graph holds ZERO references to KV or pooled_keys buffers!
    snap_reachable = _collect_reachable_ids(snap)
    assert snap_reachable.isdisjoint(forbidden_buf_ids)

    # Advance forward to offset=16 (flushes pending_chunks in-place, advances GDN, KV, PLE).
    cache.advance([11, 12, 13, 14, 15, 16], flush_idx=True, gpu_t1_ple=True)
    # Also mutate ngram_ctx in-place to prove snapshot copied it.
    cache.ple_cache["ngram_ctx"][:] = 999999
    assert cache.offset == 16
    assert cache.idx_caches[3]["n_pooled"] == 4
    assert cache.ple_cache["ngram_ctx_gpu_dirty"] is True

    # Rewind back to offset=10.
    rewind_qwen4_cache(cache, snap)

    assert cache.offset == 10
    assert attn.offset == 10
    assert _idx_rep_len(cache.idx_caches[3]) == 10
    assert cache.idx_caches[3]["n_pooled"] == 2
    assert np.array_equal(np.asarray(cache.idx_caches[3]["pooled_keys"][:, :2, :]), expected_pooled_prefix)
    assert np.array_equal(np.asarray(cache.idx_caches[3]["partial_keys"]), expected_partial)
    assert len(cache.idx_caches[3]["pending_chunks"]) == 1
    assert np.array_equal(np.asarray(cache.idx_caches[3]["pending_chunks"][0]), expected_pending0)
    assert cache.idx_caches[3]["pending_chunks"] is not snap.idx_states[3][2]

    for i in range(3):
        assert np.array_equal(np.asarray(cache.layer_caches[i][0]), expected_gdn[i][0])
        assert np.array_equal(np.asarray(cache.layer_caches[i][1]), expected_gdn[i][1])

    assert np.array_equal(cache.ple_cache["ngram_ctx"], expected_ngram_ctx)
    assert cache.ple_cache["ngram_ctx"] is not snap.ple_state["ngram_ctx"]
    assert np.array_equal(np.asarray(cache.ple_cache["ngram_ctx_mx"]), expected_ngram_ctx_mx)
    assert cache.ple_cache["ngram_ctx_gpu_dirty"] is False
    assert np.array_equal(np.asarray(cache.ple_cache["conv_state"]), expected_conv_state)

    # Idempotent repeated rewind: advance again and rewind a second time to the same snapshot.
    cache.advance([21, 22, 23, 24], flush_idx=True, gpu_t1_ple=True)
    assert cache.offset == 14
    rewind_qwen4_cache(cache, snap)
    assert cache.offset == 10
    assert _idx_rep_len(cache.idx_caches[3]) == 10
    assert np.array_equal(cache.ple_cache["ngram_ctx"], expected_ngram_ctx)


def test_rewind_pops_pooled_keys_when_n_pooled_zero_and_pops_absent_ple_keys() -> None:
    cache = MockQwen4Cache(attn_kind="kv")
    # 3 tokens -> n_pooled == 0, no pooled_keys, empty ple_cache.
    cache.advance([1, 2, 3], flush_idx=True, update_ple=False)
    assert "pooled_keys" not in cache.idx_caches[3]
    assert cache.ple_cache == {}

    snap = snapshot_qwen4_cache(cache)

    # Advance past compress_ratio so pooled_keys and all ple_cache keys are created.
    cache.advance([4, 5, 6, 7, 8], flush_idx=True, update_ple=True)
    assert cache.offset == 8
    assert "pooled_keys" in cache.idx_caches[3]
    assert cache.idx_caches[3]["n_pooled"] == 2
    assert set(cache.ple_cache.keys()) == {"conv_state", "ngram_ctx", "ngram_ctx_mx", "ngram_ctx_gpu_dirty"}

    rewind_qwen4_cache(cache, snap)
    assert cache.offset == 3
    assert cache.idx_caches[3]["n_pooled"] == 0
    assert "pooled_keys" not in cache.idx_caches[3]
    assert _idx_rep_len(cache.idx_caches[3]) == 3
    assert cache.ple_cache == {}


def test_rewind_rejects_snapshot_ahead_of_cache() -> None:
    cache = MockQwen4Cache(attn_kind="tq4")
    cache.advance([1, 2, 3, 4, 5, 6], flush_idx=True)
    snap_6 = snapshot_qwen4_cache(cache)

    # Trim cache behind snapshot offset.
    cache.layer_caches[3].trim(4)
    assert cache.offset == 2

    with pytest.raises(ValueError, match="Cannot rewind"):
        rewind_qwen4_cache(cache, snap_6)
    assert cache.offset == 2


# ==============================================================================
# 3. HotSessionPool Tests
# ==============================================================================


@pytest.mark.parametrize("attn_kind", ["kv", "tq4"])
def test_hot_session_pool_cold_miss_then_turn2_hot_live(attn_kind: str) -> None:
    pool = HotSessionPool(max_slots=2, max_checkpoints=3)
    make_cache = lambda: MockQwen4Cache(attn_kind=attn_kind)
    make_ring = lambda: MockDFlashRing()

    # Turn 1: cold miss
    prompt1 = [10, 20, 30, 40]
    acq1 = pool.acquire(prompt1, make_cache_fn=make_cache, make_ring_fn=make_ring)
    assert isinstance(acq1, AcquiredSession)
    assert acq1.match_mode == "cold"
    assert acq1.prefix_len == 0
    assert acq1.pre_turn_snap is None
    assert acq1.ring is not None

    ingested1 = prompt1 + [50, 60]
    acq1.cache.advance(ingested1)
    acq1.ring.append(ingested1)
    pool.commit(acq1, ingested1)

    assert acq1.ring.materialize_calls == 1
    st1 = pool.stats()
    assert st1 == {
        "hits": 0,
        "rewinds": 0,
        "misses": 1,
        "cancels_rewound": 0,
        "active_slots": 1,
        "max_slots": 2,
        "cached_tokens_total": 6,
    }

    # Turn 2: exact extension -> hot_live hit!
    prompt2 = ingested1 + [70, 80]
    acq2 = pool.acquire(prompt2, make_cache_fn=make_cache, make_ring_fn=make_ring)
    assert acq2.match_mode == "hot_live"
    assert acq2.prefix_len == 6
    assert acq2.cache is acq1.cache
    assert acq2.ring is acq1.ring
    assert acq2.pre_turn_snap is not None
    assert acq2.pre_turn_snap.offset == 6
    assert acq2.ring.snapshot_calls == 1

    delta2 = prompt2[acq2.prefix_len :] + [90]
    acq2.cache.advance(delta2)
    acq2.ring.append(delta2)
    pool.commit(acq2, prompt2 + [90])

    assert acq2.pre_turn_snap is None  # freed on commit
    assert acq2.ring.materialize_calls == 2
    st2 = pool.stats()
    assert st2["hits"] == 1
    assert st2["misses"] == 1
    assert st2["active_slots"] == 1
    assert st2["cached_tokens_total"] == 9


def test_hot_session_pool_exact_equal_length_prompt_never_returns_full_len() -> None:
    pool = HotSessionPool(max_slots=2, max_checkpoints=3)
    make_cache = lambda: MockQwen4Cache("kv")

    # Case A: Single cold turn committed (no earlier checkpoints).
    toks1 = [1, 2, 3, 4, 5]
    acq1 = pool.acquire(toks1, make_cache_fn=make_cache)
    acq1.cache.advance(toks1)
    pool.commit(acq1, toks1)

    # Exact equal-length prompt MUST NOT return prefix_len == 5; with no checkpoint -> cold!
    acq_eq1 = pool.acquire(toks1, make_cache_fn=make_cache)
    assert acq_eq1.prefix_len < len(toks1)
    assert acq_eq1.match_mode == "cold"
    assert acq_eq1.prefix_len == 0
    # Cancel this cold probe cleanly so slot 1 remains intact.
    pool.commit(acq_eq1, [], cancelled=True)

    # Case B: Advance slot 1 via Turn 2 (creates checkpoint at offset 5 -> total len 9).
    toks2 = toks1 + [6, 7, 8, 9]
    acq2 = pool.acquire(toks2, make_cache_fn=make_cache)
    assert acq2.match_mode == "hot_live"
    assert acq2.prefix_len == 5
    acq2.cache.advance(toks2[5:])
    pool.commit(acq2, toks2)

    # Exact equal-length prompt == toks2 MUST rewind to checkpoint at 5 (< 9), NEVER return 9!
    acq_eq2 = pool.acquire(toks2, make_cache_fn=make_cache)
    assert acq_eq2.prefix_len < len(toks2)
    assert acq_eq2.match_mode == "checkpoint_rewind"
    assert acq_eq2.prefix_len == 5
    assert acq_eq2.cache.offset == 5


def test_hot_session_pool_cancel_rewinds_and_preserves_hot_live() -> None:
    pool = HotSessionPool(max_slots=2, max_checkpoints=3)
    make_cache = lambda: MockQwen4Cache("tq4")
    make_ring = lambda: MockDFlashRing()

    # Turn 1 cold commit
    t1 = [1, 2, 3, 4, 5]
    acq1 = pool.acquire(t1, make_cache_fn=make_cache, make_ring_fn=make_ring)
    acq1.cache.advance(t1)
    acq1.ring.append(t1)
    pool.commit(acq1, t1)

    # Turn 2 hot_live, advances mid-turn, then cancelled!
    t2_prompt = t1 + [6, 7]
    acq2 = pool.acquire(t2_prompt, make_cache_fn=make_cache, make_ring_fn=make_ring)
    assert acq2.match_mode == "hot_live"
    assert acq2.prefix_len == 5
    acq2.cache.advance([6, 7, 8, 9])
    acq2.ring.append([6, 7, 8, 9])
    assert acq2.cache.offset == 9
    assert acq2.ring.seq_pos == 9

    pool.commit(acq2, t1 + [6, 7, 8, 9], cancelled=True)

    assert acq2.pre_turn_snap is None
    assert acq1.cache.offset == 5
    assert acq1.ring.seq_pos == 5
    assert acq1.ring.tokens == t1
    assert acq1.ring.rewind_calls == 1
    assert pool.stats()["cancels_rewound"] == 1
    assert pool.stats()["cached_tokens_total"] == 5

    # Subsequent request still gets hot_live hit at offset 5!
    acq3 = pool.acquire(t2_prompt, make_cache_fn=make_cache, make_ring_fn=make_ring)
    assert acq3.match_mode == "hot_live"
    assert acq3.prefix_len == 5
    assert acq3.cache is acq1.cache
    acq3.cache.advance([6, 7, 10])
    acq3.ring.append([6, 7, 10])
    pool.commit(acq3, t1 + [6, 7, 10])
    assert pool.stats()["cached_tokens_total"] == 8

    # Cancelling a cold fresh prefill drops the slot cleanly without leaking it.
    acq_cold = pool.acquire([999, 998, 997], make_cache_fn=make_cache, make_ring_fn=make_ring)
    assert acq_cold.match_mode == "cold"
    acq_cold.cache.advance([999, 998])
    pool.commit(acq_cold, [999, 998], cancelled=True)
    assert pool.stats()["active_slots"] == 1
    assert pool.stats()["cancels_rewound"] == 1  # unchanged (dropped, not rewound)


def test_hot_session_pool_multi_slot_concurrent_switching() -> None:
    pool = HotSessionPool(max_slots=2, max_checkpoints=3)
    make_cache = lambda: MockQwen4Cache("kv")

    # Session A turn 1
    a1 = [100, 101, 102, 103]
    acq_a1 = pool.acquire(a1, make_cache_fn=make_cache)
    assert acq_a1.match_mode == "cold"
    acq_a1.cache.advance(a1 + [104])
    pool.commit(acq_a1, a1 + [104])

    # Session B turn 1
    b1 = [200, 201, 202, 203]
    acq_b1 = pool.acquire(b1, make_cache_fn=make_cache)
    assert acq_b1.match_mode == "cold"
    acq_b1.cache.advance(b1 + [204])
    pool.commit(acq_b1, b1 + [204])
    assert pool.stats()["active_slots"] == 2

    # Switch back to Session A -> hot_live!
    a2 = a1 + [104, 105, 106]
    acq_a2 = pool.acquire(a2, make_cache_fn=make_cache)
    assert acq_a2.match_mode == "hot_live"
    assert acq_a2.prefix_len == 5
    assert acq_a2.cache is acq_a1.cache
    acq_a2.cache.advance([105, 106, 107])
    pool.commit(acq_a2, a2 + [107])

    # Switch back to Session B -> hot_live!
    b2 = b1 + [204, 205]
    acq_b2 = pool.acquire(b2, make_cache_fn=make_cache)
    assert acq_b2.match_mode == "hot_live"
    assert acq_b2.prefix_len == 5
    assert acq_b2.cache is acq_b1.cache
    acq_b2.cache.advance([205, 206])
    pool.commit(acq_b2, b2 + [206])

    st = pool.stats()
    assert st["active_slots"] == 2
    assert st["hits"] == 2
    assert st["misses"] == 2
    assert st["cached_tokens_total"] == 15


def test_hot_session_pool_prompt_divergence_checkpoint_rewind_and_cap() -> None:
    pool = HotSessionPool(max_slots=2, max_checkpoints=3)
    make_cache = lambda: MockQwen4Cache("kv")
    make_ring = lambda: MockDFlashRing()

    # Build 5 turns -> checkpoints recorded at 5, 9, 13, 17;
    # max_checkpoints=3 retains earliest (5) + 2 most recent (13, 17).
    tokens = [1, 2, 3, 4, 5]
    acq = pool.acquire(tokens, make_cache_fn=make_cache, make_ring_fn=make_ring)
    acq.cache.advance(tokens)
    acq.ring.append(tokens)
    pool.commit(acq, tokens)

    for turn_add in ([6, 7, 8, 9], [10, 11, 12, 13], [14, 15, 16, 17], [18, 19, 20, 21]):
        tokens = tokens + turn_add
        acq = pool.acquire(tokens, make_cache_fn=make_cache, make_ring_fn=make_ring)
        assert acq.match_mode == "hot_live"
        acq.cache.advance(turn_add)
        acq.ring.append(turn_add)
        pool.commit(acq, tokens)

    kept_offsets = [cp.offset for cp in acq.slot.checkpoints]
    assert kept_offsets == [5, 13, 17]

    # Prompt diverges after token 13 -> picks longest matching checkpoint (13), drops > 13.
    edited_prompt = list(range(1, 14)) + [901, 902]
    acq_rw1 = pool.acquire(edited_prompt, make_cache_fn=make_cache, make_ring_fn=make_ring)
    assert acq_rw1.match_mode == "checkpoint_rewind"
    assert acq_rw1.prefix_len == 13
    assert acq_rw1.cache.offset == 13
    assert acq_rw1.ring.seq_pos == 13
    assert [cp.offset for cp in acq_rw1.slot.checkpoints] == [5, 13]

    acq_rw1.cache.advance([901, 902, 903])
    acq_rw1.ring.append([901, 902, 903])
    pool.commit(acq_rw1, edited_prompt + [903])

    # Prompt diverges all the way back to earliest/system checkpoint (5) -> rewind to 5!
    edited_early = [1, 2, 3, 4, 5, 801, 802]
    acq_rw2 = pool.acquire(edited_early, make_cache_fn=make_cache, make_ring_fn=make_ring)
    assert acq_rw2.match_mode == "checkpoint_rewind"
    assert acq_rw2.prefix_len == 5
    assert acq_rw2.cache.offset == 5
    assert acq_rw2.ring.seq_pos == 5

    # Cancelling a checkpoint_rewind turn rewinds cleanly back to checkpoint 5!
    acq_rw2.cache.advance([801, 802, 803])
    acq_rw2.ring.append([801, 802, 803])
    pool.commit(acq_rw2, edited_early + [803], cancelled=True)
    assert acq_rw2.cache.offset == 5
    assert acq_rw2.ring.seq_pos == 5
    assert acq_rw2.ring.rewind_calls == 3
    assert pool.stats()["rewinds"] == 2
    assert pool.stats()["cancels_rewound"] == 1


def test_hot_session_pool_lru_eviction() -> None:
    pool = HotSessionPool(max_slots=2, max_checkpoints=2)
    make_cache = lambda: MockQwen4Cache("kv")

    # Session A (cold)
    a1 = [10, 11, 12]
    acq_a = pool.acquire(a1, make_cache_fn=make_cache)
    acq_a.cache.advance(a1)
    pool.commit(acq_a, a1)

    # Session B (cold)
    b1 = [20, 21, 22]
    acq_b = pool.acquire(b1, make_cache_fn=make_cache)
    acq_b.cache.advance(b1)
    pool.commit(acq_b, b1)

    # Touch Session A via hot_live so Session B becomes LRU!
    a2 = a1 + [13]
    acq_a2 = pool.acquire(a2, make_cache_fn=make_cache)
    assert acq_a2.match_mode == "hot_live"
    acq_a2.cache.advance([13])
    pool.commit(acq_a2, a2)

    # Session C arrives -> evicts LRU (Session B), preserves Session A!
    c1 = [30, 31, 32]
    acq_c = pool.acquire(c1, make_cache_fn=make_cache)
    assert acq_c.match_mode == "cold"
    acq_c.cache.advance(c1)
    pool.commit(acq_c, c1)
    assert pool.stats()["active_slots"] == 2

    # Session A is STILL hot_live!
    a3 = a2 + [14]
    acq_a3 = pool.acquire(a3, make_cache_fn=make_cache)
    assert acq_a3.match_mode == "hot_live"
    assert acq_a3.prefix_len == 4
    acq_a3.cache.advance([14])
    pool.commit(acq_a3, a3)

    # Session B was evicted -> cold miss!
    b2 = b1 + [23]
    acq_b2 = pool.acquire(b2, make_cache_fn=make_cache)
    assert acq_b2.match_mode == "cold"
    assert acq_b2.prefix_len == 0
    acq_b2.cache.advance(b2)
    pool.commit(acq_b2, b2)


def test_hot_session_pool_fail_closed_on_offset_mismatch() -> None:
    pool = HotSessionPool(max_slots=2, max_checkpoints=3)
    make_cache = lambda: MockQwen4Cache("kv")

    # Cold turn commits with mismatched cache.offset (6 != len 4) -> slot dropped!
    acq1 = pool.acquire([1, 2, 3, 4], make_cache_fn=make_cache)
    acq1.cache.advance([1, 2, 3, 4, 5, 6])
    assert acq1.cache.offset == 6
    pool.commit(acq1, [1, 2, 3, 4])

    assert pool.stats()["active_slots"] == 0
    assert pool.stats()["cached_tokens_total"] == 0

    # Subsequent request starts cold rather than reusing a corrupt cache.
    acq2 = pool.acquire([1, 2, 3, 4, 5], make_cache_fn=make_cache)
    assert acq2.match_mode == "cold"
    assert acq2.prefix_len == 0
    acq2.cache.advance([1, 2, 3, 4, 5])
    pool.commit(acq2, [1, 2, 3, 4, 5])
    assert pool.stats()["active_slots"] == 1

    # Also test fail-closed mismatch on a hot_live turn -> drops slot cleanly.
    acq3 = pool.acquire([1, 2, 3, 4, 5, 6], make_cache_fn=make_cache)
    assert acq3.match_mode == "hot_live"
    acq3.cache.advance([6, 7, 8])  # offset == 8
    pool.commit(acq3, [1, 2, 3, 4, 5, 6])  # len 6 != 8 -> fail-closed drop!
    assert pool.stats()["active_slots"] == 0


def test_hot_session_pool_clear_and_stats() -> None:
    pool = HotSessionPool(max_slots=2, max_checkpoints=2)
    make_cache = lambda: MockQwen4Cache("kv")

    for base in (10, 20):
        toks = [base, base + 1, base + 2]
        acq = pool.acquire(toks, make_cache_fn=make_cache)
        acq.cache.advance(toks)
        pool.commit(acq, toks)

    assert pool.stats()["active_slots"] == 2
    assert pool.stats()["cached_tokens_total"] == 6

    pool.clear()
    assert pool.stats()["active_slots"] == 0
    assert pool.stats()["cached_tokens_total"] == 0

    acq_after = pool.acquire([10, 11, 12, 13], make_cache_fn=make_cache)
    assert acq_after.match_mode == "cold"


# ==============================================================================
# 4. Boot Warmup Tests
# ==============================================================================


class _MockWarmupModel:
    def __init__(self, vocab_size: int = 256, hidden_size: int = 16, eos_token_id: int = 17) -> None:
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            eos_token_id=eos_token_id,
        )
        self.embed_tokens = None
        self.call_shapes: List[Tuple[int, int]] = []
        self.seen_tokens: List[List[int]] = []
        self.tapped_calls: List[Dict[str, Any]] = []
        self.rollback_log: List[Tuple[int, int]] = []

    def lm_head(self, h: mx.array) -> mx.array:
        B, T, _ = h.shape
        out = np.zeros((B, T, self.config.vocab_size), dtype=np.float32)
        out[:, :, 5] = 10.0  # deterministic argmax token 5
        return mx.array(out, dtype=mx.float32)

    def make_cache(self) -> MockQwen4Cache:
        return MockQwen4Cache("kv", rollback_log=self.rollback_log)

    def forward_hidden(
        self,
        input_ids: mx.array,
        cache: Optional[MockQwen4Cache] = None,
        *,
        tap_layers: Optional[Sequence[int]] = None,
        tap_mode: Optional[str] = None,
        capture_snapshots: bool = False,
    ) -> Any:
        B, T = int(input_ids.shape[0]), int(input_ids.shape[1])
        toks = [int(x) for x in np.asarray(input_ids[0]).tolist()]
        if cache is not None:
            cache.advance(toks)
        h = mx.zeros((B, T, self.config.hidden_size), dtype=mx.float32)
        if tap_layers is not None:
            self.tapped_calls.append(
                {
                    "shape": (B, T),
                    "tap_layers": list(tap_layers),
                    "tap_mode": tap_mode,
                    "capture_snapshots": bool(capture_snapshots),
                }
            )
            taps = mx.zeros((B, T, len(tap_layers) * self.config.hidden_size), dtype=mx.float32)
            return h, taps
        return h

    def __call__(
        self,
        input_ids: mx.array,
        cache: Optional[MockQwen4Cache] = None,
        last_only: bool = False,
    ) -> mx.array:
        B, T = int(input_ids.shape[0]), int(input_ids.shape[1])
        self.call_shapes.append((B, T))
        toks = [int(x) for x in np.asarray(input_ids[0]).tolist()]
        self.seen_tokens.append(toks)
        h = self.forward_hidden(input_ids, cache=cache)
        if last_only and T > 1:
            h = h[:, -1:, :]
        return self.lm_head(h)


class _MockWarmupDrafter:
    def __init__(self) -> None:
        self.config = SimpleNamespace(block_size=8, target_layer_ids=[19, 23, 27, 31, 35])
        self.tap_mode = "post_next_hc_mix"
        self.append_calls = 0
        self.propose_calls = 0
        self.last_anchor: Optional[int] = None

    def make_ring(self) -> MockDFlashRing:
        return MockDFlashRing()

    def append_context_hidden(self, target_hidden: mx.array, ring: MockDFlashRing) -> None:
        self.append_calls += 1
        ring.append([0] * int(target_hidden.shape[1]))

    def propose_block(
        self,
        target: Any,
        anchor_id: int,
        ring: MockDFlashRing,
        *,
        temp: float = 0.0,
    ) -> mx.array:
        assert target is not None
        assert ring.ctx_len == 8
        assert temp == 0.0
        self.propose_calls += 1
        self.last_anchor = int(anchor_id)
        return mx.zeros((1, 7), dtype=mx.int32)


def test_warmup_qwen4_engine_standalone_and_dflash() -> None:
    # 1. Standalone warmup (no drafter)
    model = _MockWarmupModel(vocab_size=256, hidden_size=16, eos_token_id=17)
    timings = warmup_qwen4_engine(model, prefill_len=16, decode_steps=2)

    assert set(timings.keys()) == {"prefill_ms", "decode_ms", "dflash_ms", "total_ms"}
    assert timings["prefill_ms"] >= 0.0
    assert timings["decode_ms"] >= 0.0
    assert timings["dflash_ms"] == 0.0
    assert timings["total_ms"] >= 0.0
    assert model.call_shapes == [(1, 16), (1, 1), (1, 1)]
    # Synthetic prompt must never include eos_token_id=17!
    assert 17 not in model.seen_tokens[0]

    # 2. Warmup with DFlash2 drafter (exercises tapped B=8 verify + append + propose + rollback(1, 8)
    #    plus B=4 confidence-truncated verify + rollback(1, 4))
    model2 = _MockWarmupModel(vocab_size=256, hidden_size=16, eos_token_id=17)
    drafter = _MockWarmupDrafter()
    timings2 = warmup_qwen4_engine(model2, drafter=drafter, prefill_len=16, decode_steps=2)

    assert timings2["dflash_ms"] >= 0.0
    assert len(model2.tapped_calls) == 2
    assert model2.tapped_calls[0] == {
        "shape": (1, 8),
        "tap_layers": [19, 23, 27, 31, 35],
        "tap_mode": "post_next_hc_mix",
        "capture_snapshots": True,
    }
    assert model2.tapped_calls[1] == {
        "shape": (1, 4),
        "tap_layers": [19, 23, 27, 31, 35],
        "tap_mode": "post_next_hc_mix",
        "capture_snapshots": True,
    }
    assert drafter.append_calls == 1
    assert drafter.propose_calls == 1
    assert drafter.last_anchor == 5
    assert model2.rollback_log == [(1, 8), (1, 4)]


def test_hot_session_pool_post_prefill_checkpoint_handles_template_strip() -> None:
    """Multi-turn Qwen4 chat strips leading newlines/think tokens from prior assistant turns;
    a post-prefill checkpoint at len(prompt_ids) turns Turn 2 into an instant checkpoint_rewind hit."""
    pool = HotSessionPool(max_slots=2, max_checkpoints=3)

    # Turn 1 (cold): prompt = [1..10], prefill snapshot saved at 10, then generates [99, 100, 101]
    p1 = list(range(1, 11))
    acq1 = pool.acquire(p1, make_cache_fn=lambda: MockQwen4Cache("tq4"), make_ring_fn=MockDFlashRing)
    assert acq1.match_mode == "cold" and acq1.prefix_len == 0
    acq1.cache.advance(p1, flush_idx=True)
    acq1.ring.append(p1)
    post_pf_snap1 = snapshot_qwen4_cache(acq1.cache)
    post_pf_ring1 = acq1.ring.snapshot()
    gen1 = [99, 100, 101]  # e.g. leading "\n\n" + answer tokens
    acq1.cache.advance(gen1, flush_idx=True)
    acq1.ring.append(gen1)
    pool.commit(
        acq1,
        p1 + gen1,
        post_prefill_snap=post_pf_snap1,
        post_prefill_ring_snap=post_pf_ring1,
    )

    # Turn 2: chat template stripped token 99 ("\n\n"), so p2 diverges right at offset 10!
    p2 = p1 + [100, 101, 200, 201, 202]
    acq2 = pool.acquire(p2, make_cache_fn=lambda: MockQwen4Cache("tq4"), make_ring_fn=MockDFlashRing)
    assert acq2.match_mode == "checkpoint_rewind"
    assert acq2.prefix_len == 10
    assert acq2.cache.offset == 10
    assert acq2.ring.seq_pos == 10
    suffix2 = p2[10:]
    acq2.cache.advance(suffix2, flush_idx=True)
    acq2.ring.append(suffix2)
    post_pf_snap2 = snapshot_qwen4_cache(acq2.cache)
    post_pf_ring2 = acq2.ring.snapshot()
    gen2 = [99, 300, 301]
    acq2.cache.advance(gen2, flush_idx=True)
    acq2.ring.append(gen2)
    pool.commit(
        acq2,
        p2 + gen2,
        post_prefill_snap=post_pf_snap2,
        post_prefill_ring_snap=post_pf_ring2,
    )

    # Turn 3: strips leading 99 from Turn 2 -> rewinds cleanly to len(p2) == 15!
    p3 = p2 + [300, 301, 400]
    acq3 = pool.acquire(p3, make_cache_fn=lambda: MockQwen4Cache("tq4"), make_ring_fn=MockDFlashRing)
    assert acq3.match_mode == "checkpoint_rewind"
    assert acq3.prefix_len == len(p2)
    assert acq3.cache.offset == len(p2)
    assert acq3.ring.seq_pos == len(p2)
    st = pool.stats()
    assert st["misses"] == 1 and st["rewinds"] == 2

