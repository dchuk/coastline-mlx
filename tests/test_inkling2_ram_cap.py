"""Unit tests for the Inkling-2-Mini RAM-cap & long-context memory-bounding pack."""

from __future__ import annotations

import sys
from typing import Any, List, Optional, Tuple
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest

from coastline_mlx.cli import build_parser
from coastline_mlx.inkling2.fused import flash_prefill_gqa_rel_sink
from coastline_mlx.inkling2.model import (
    CoastlineInkling2Cache,
    CoastlineInkling2Config,
    CoastlineInkling2Model,
    VisitKVCache,
    _prefill_sdpa_with_rel_and_sink,
    _resolve_inkling_max_ram_gb,
)
from coastline_mlx.inkling2.speculator import (
    CoastlineInkling2Drafter,
    Inkling2DraftCacheHandle,
    _DraftKVCache,
    _resolve_dspark_global_window,
    speculative_stream_generate_inkling2,
)
from coastline_mlx.qwen4.session import HotSessionPool, snapshot_qwen4_cache
from coastline_mlx.server import (
    CoastlineEngine,
    _apply_mlx_cache_limit,
    _resolve_max_cache_gb,
)
from coastline_mlx.warm_cache import WarmDiskCache


# ==============================================================================
# 1. Bounded DSpark Layer-1 KV Cache & Zero-COW Draft Snapshots
# ==============================================================================


def test_dspark_layer1_bounded_window_caps_buffer_after_6000_tokens(monkeypatch):
    """DSpark Layer 1 defaults to window=4096 and caps k/v buffer length at 2*window past 6,000 tokens."""
    monkeypatch.delenv("COASTLINE_DSPARK_GLOBAL_WINDOW", raising=False)
    assert _resolve_dspark_global_window() == 4096

    drafter = CoastlineInkling2Drafter.__new__(CoastlineInkling2Drafter)
    layers = drafter.make_cache()
    assert len(layers) == 3
    assert [c.window for c in layers] == [1024, 4096, 1024]

    # Env override: custom bounded window and explicit unbounded escape hatch
    monkeypatch.setenv("COASTLINE_DSPARK_GLOBAL_WINDOW", "2048")
    assert [c.window for c in drafter.make_cache()] == [1024, 2048, 1024]
    monkeypatch.setenv("COASTLINE_DSPARK_GLOBAL_WINDOW", "0")
    assert [c.window for c in drafter.make_cache()] == [1024, None, 1024]
    monkeypatch.delenv("COASTLINE_DSPARK_GLOBAL_WINDOW", raising=False)

    # Feed 6,000 tokens in 500-token chunks into a Layer-1 window=4096 cache (small head_dim for fast test)
    dc = _DraftKVCache(window=4096, n_kv=2, head_dim=8)
    for chunk_idx in range(12):  # 12 * 500 = 6,000 tokens
        t_val = float(chunk_idx + 1)
        kn = mx.full((1, 2, 500, 8), t_val, dtype=mx.bfloat16)
        vn = mx.full((1, 2, 500, 8), -t_val, dtype=mx.bfloat16)
        k_out, v_out = dc.update_and_fetch(kn, vn)
    mx.eval(dc.k, dc.v, k_out, v_out)

    assert dc.offset == 6000
    assert dc.k is not None and dc.v is not None
    assert int(dc.k.shape[2]) == 2 * 4096
    assert int(dc.v.shape[2]) == 2 * 4096
    assert int(k_out.shape[2]) == 4096
    assert int(v_out.shape[2]) == 4096
    # Verify chronological tail matches the latest chunks (chunk 12 filled last 500 tokens with 12.0)
    assert float(k_out[0, 0, -1, 0].item()) == 12.0
    assert float(v_out[0, 0, -1, 0].item()) == -12.0
    # Feed another 4,000 tokens (10,000 total -> triggers compaction) and verify cap holds strictly
    for chunk_idx in range(12, 20):
        kn = mx.full((1, 2, 500, 8), float(chunk_idx + 1), dtype=mx.bfloat16)
        vn = mx.full((1, 2, 500, 8), -float(chunk_idx + 1), dtype=mx.bfloat16)
        k_out, v_out = dc.update_and_fetch(kn, vn)
    mx.eval(dc.k, dc.v, k_out, v_out)
    assert dc.offset == 10000
    assert int(dc.k.shape[2]) == 2 * 4096
    assert int(k_out.shape[2]) == 4096
    assert float(k_out[0, 0, -1, 0].item()) == 20.0


def test_draft_cache_handle_zero_cow_snapshot_and_rewind():
    """Inkling2DraftCacheHandle.snapshot holds zero K/V buffer refs and rewinds safely pre/post compaction."""
    layers = [
        _DraftKVCache(window=16, n_kv=2, head_dim=4),   # local ring (cap=32)
        _DraftKVCache(window=64, n_kv=2, head_dim=4),   # layer-1 bounded (cap=128)
        _DraftKVCache(window=16, n_kv=2, head_dim=4),   # local ring (cap=32)
    ]
    handle = Inkling2DraftCacheHandle(layers)

    # Append 10 tokens (no compaction on any layer)
    k10 = mx.arange(10, dtype=mx.float32).reshape(1, 1, 10, 1)
    k10 = mx.broadcast_to(k10, (1, 2, 10, 4)).astype(mx.bfloat16)
    v10 = -k10
    for c in layers:
        c.update_and_fetch(k10, v10)
    handle.last_tap = mx.ones((4, 1, 8), dtype=mx.bfloat16) * 3.0
    handle.materialize()

    # Zero-COW check: snapshot() MUST NOT increase refcounts of live K/V buffers!
    rc_before = [(sys.getrefcount(c.k), sys.getrefcount(c.v)) for c in layers]
    snap10 = handle.snapshot()
    rc_after = [(sys.getrefcount(c.k), sys.getrefcount(c.v)) for c in layers]
    assert rc_after == rc_before

    # Advance 10 more tokens (offset=20, still <= cap=32 on all layers -> no compaction)
    k_more = mx.full((1, 2, 10, 4), 99.0, dtype=mx.bfloat16)
    for c in layers:
        c.update_and_fetch(k_more, k_more)
    handle.last_tap = mx.ones((4, 1, 8), dtype=mx.bfloat16) * 9.0
    assert handle.seq_pos == 20

    # Pre-compaction rewind restores exact bit-identical K/V prefix on all 3 layers!
    handle.rewind(snap10)
    assert handle.seq_pos == 10
    assert float(handle.last_tap[0, 0, 0].item()) == 3.0
    for c in layers:
        fk, fv = c.fetch()
        assert fk is not None and fv is not None
        mx.eval(fk, fv)
        assert int(fk.shape[2]) == 10
        assert mx.array_equal(fk, k10).item()
        assert mx.array_equal(fv, v10).item()

    # Now advance 30 more tokens (offset=40 -> compacts window=16 layers 0 & 2, NOT window=64 layer 1!)
    for _ in range(3):
        kn = mx.full((1, 2, 10, 4), 77.0, dtype=mx.bfloat16)
        for c in layers:
            c.update_and_fetch(kn, kn)
    assert handle.seq_pos == 40

    # Post-compaction rewind: layers 0 & 2 safely reset with exact RoPE offset=10 (no stale data),
    # while uncompacted layer 1 STILL restores its exact 10 cached K/V tokens in O(1)!
    handle.rewind(snap10)
    assert handle.seq_pos == 10
    for idx in (0, 2):
        assert layers[idx].offset == 10
        assert layers[idx].fetch() == (None, None)
    fk1, fv1 = layers[1].fetch()
    assert fk1 is not None and fv1 is not None
    mx.eval(fk1, fv1)
    assert layers[1].offset == 10
    assert mx.array_equal(fk1, k10).item()
    assert mx.array_equal(fv1, v10).item()


# ==============================================================================
# 2. Append-In-Place Global KV Parity & Local Ring Wrap-Around Safety
# ==============================================================================


def test_global_kv_append_first_parity_and_ring_wrap_around():
    """Append-first global VisitKVCache matches pre-append concat bit-for-bit & stays FP16; ring preserves pre-eviction keys."""
    rng = np.random.default_rng(2026)
    window = 1024
    rel_extent = 1024
    chunk_sizes = (256, 384, 640)  # 1,280 tokens -> crosses VisitKVCache.STEP=512 twice
    t_total = sum(chunk_sizes)

    q = mx.array(rng.standard_normal((t_total, 24, 128)).astype(np.float16) * 0.2).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((t_total, 8, 128)).astype(np.float16) * 0.2).astype(mx.bfloat16)
    v = mx.array(rng.standard_normal((t_total, 8, 128)).astype(np.float16) * 0.2).astype(mx.bfloat16)
    rel = mx.array(rng.standard_normal((t_total, 24, rel_extent)).astype(np.float32) * 0.1)
    sinks = mx.array(rng.standard_normal((t_total, 24)).astype(np.float32) * 0.1)

    # Full-history FP16 reference (global attention, is_sliding=False)
    ref_sdpa = _prefill_sdpa_with_rel_and_sink(
        q, k.astype(mx.float16), v.astype(mx.float16), rel, sinks, 0, 0, False, window, rel_extent
    )
    ref_flash = flash_prefill_gqa_rel_sink(
        q, k.astype(mx.float16), v.astype(mx.float16), rel, sinks, 0, 0, False, window, rel_extent
    )

    kv_new = VisitKVCache(is_ring=False, window=window)
    kv_old = VisitKVCache(is_ring=False, window=window)
    outs_new_sdpa, outs_old_sdpa = [], []
    outs_new_flash, outs_old_flash = [], []

    pos0 = 0
    for csz in chunk_sizes:
        pos1 = pos0 + csz
        qc, kc, vc = q[pos0:pos1], k[pos0:pos1], v[pos0:pos1]
        rc, sc = rel[pos0:pos1], sinks[pos0:pos1]

        # New global path: append first, then zero-copy fetch_chronological()
        q_start_abs = kv_new.offset
        kv_new.append(kc, vc)
        k_all_new, v_all_new = kv_new.fetch_chronological()
        assert k_all_new.dtype == mx.float16 and v_all_new.dtype == mx.float16
        outs_new_sdpa.append(
            _prefill_sdpa_with_rel_and_sink(qc, k_all_new, v_all_new, rc, sc, q_start_abs, 0, False, window, rel_extent)
        )
        outs_new_flash.append(
            flash_prefill_gqa_rel_sink(qc, k_all_new, v_all_new, rc, sc, q_start_abs, 0, False, window, rel_extent)
        )

        # Old pre-append concat path
        q_start_old = kv_old.offset
        if kv_old.offset > 0:
            kp, vp = kv_old.fetch_chronological()
            k_all_old = mx.concatenate([kp, kc.astype(mx.float16)], axis=0)
            v_all_old = mx.concatenate([vp, vc.astype(mx.float16)], axis=0)
            k_abs_old = q_start_old - int(kp.shape[0])
        else:
            k_all_old, v_all_old, k_abs_old = kc.astype(mx.float16), vc.astype(mx.float16), q_start_old
        outs_old_sdpa.append(
            _prefill_sdpa_with_rel_and_sink(qc, k_all_old, v_all_old, rc, sc, q_start_old, k_abs_old, False, window, rel_extent)
        )
        outs_old_flash.append(
            flash_prefill_gqa_rel_sink(qc, k_all_old, v_all_old, rc, sc, q_start_old, k_abs_old, False, window, rel_extent)
        )
        kv_old.append(kc, vc)
        pos0 = pos1

    got_new_sdpa = mx.concatenate(outs_new_sdpa, axis=0)
    got_old_sdpa = mx.concatenate(outs_old_sdpa, axis=0)
    got_new_flash = mx.concatenate(outs_new_flash, axis=0)
    got_old_flash = mx.concatenate(outs_old_flash, axis=0)
    mx.eval(ref_sdpa, ref_flash, got_new_sdpa, got_old_sdpa, got_new_flash, got_old_flash)

    assert kv_new.offset == t_total and kv_old.offset == t_total
    assert int(kv_new.k.shape[0]) == ((t_total + VisitKVCache.STEP - 1) // VisitKVCache.STEP) * VisitKVCache.STEP
    assert float(mx.max(mx.abs(got_new_sdpa - got_old_sdpa)).item()) == 0.0
    assert float(mx.max(mx.abs(got_new_sdpa.astype(mx.float32) - ref_sdpa.astype(mx.float32))).item()) < 1e-2
    assert float(mx.max(mx.abs(got_new_flash - got_old_flash)).item()) == 0.0
    assert float(mx.max(mx.abs(got_new_flash - ref_flash)).item()) == 0.0

    # Confirm local sliding-window ring (is_ring=True) still preserves pre-overwrite keys across wrap-around!
    t_ring = 1280
    qr, kr, vr, rr, sr = q[:t_ring], k[:t_ring], v[:t_ring], rel[:t_ring], sinks[:t_ring]
    ref_ring = _prefill_sdpa_with_rel_and_sink(
        qr, kr.astype(mx.float16), vr.astype(mx.float16), rr, sr, 0, 0, True, window, rel_extent
    )
    kv_ring = VisitKVCache(is_ring=True, window=window)
    ring_outs = []
    for p0 in (0, 640):
        p1 = p0 + 640
        q_abs = kv_ring.offset
        if kv_ring.offset > 0:
            kp, vp = kv_ring.fetch_chronological()
            k_all_r = mx.concatenate([kp, kr[p0:p1].astype(mx.float16)], axis=0)
            v_all_r = mx.concatenate([vp, vr[p0:p1].astype(mx.float16)], axis=0)
            assert k_all_r.dtype == mx.float16 and v_all_r.dtype == mx.float16
            k_abs_r = q_abs - int(kp.shape[0])
        else:
            k_all_r, v_all_r, k_abs_r = kr[p0:p1].astype(mx.float16), vr[p0:p1].astype(mx.float16), q_abs
        ring_outs.append(
            _prefill_sdpa_with_rel_and_sink(qr[p0:p1], k_all_r, v_all_r, rr[p0:p1], sr[p0:p1], q_abs, k_abs_r, True, window, rel_extent)
        )
        kv_ring.append(kr[p0:p1], vr[p0:p1])
    got_ring = mx.concatenate(ring_outs, axis=0)
    mx.eval(ref_ring, got_ring)
    assert kv_ring.offset == t_ring
    assert float(mx.max(mx.abs(ref_ring - got_ring)).item()) == 0.0


# ==============================================================================
# 3. Streaming DSpark `tap_cb` & Adaptive Memory-Pressure Stepdown
# ==============================================================================


class _MockLeafInkling2Model(CoastlineInkling2Model):
    """Uses real `CoastlineInkling2Model.forward_hidden` chunking/tap_cb/pressure logic with fast mock leaves."""

    def __init__(self, *, max_ram_gb: Optional[float] = None) -> None:
        self.config = CoastlineInkling2Config(
            hidden_size=2304,
            num_hidden_layers=2,
            sliding_window_size=64,
            core_start=0,
            core_end=2,
            num_passes=1,
            local_layer_ids=(0,),
            unpadded_vocab_size=64,
            vocab_size=64,
            eos_token_id=2,
        )
        self.max_ram_gb = max_ram_gb
        self.leaf_calls: List[Tuple[int, bool, bool]] = []

    @property
    def state(self) -> List[mx.array]:
        return []

    def compute_logits(self, hidden: mx.array, *, apply_softcap: bool = True) -> mx.array:
        n = int(hidden.shape[0])
        logits = mx.zeros((n, 64), dtype=mx.float32)
        logits[:, 7] = 10.0
        return logits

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
        t = int(ids.shape[0])
        self.leaf_calls.append((t, bool(pressure_low_mem), bool(last_only)))
        for kv in cache.kv:
            kv.offset += t
        hi = (ids // 128).astype(mx.float32)
        lo = (ids % 128).astype(mx.float32)
        row_pat = mx.stack([hi, lo], axis=-1)
        h_full = mx.concatenate([row_pat, mx.zeros((t, 2302), dtype=mx.float32)], axis=-1).astype(mx.bfloat16)
        h_out = h_full[-1:] if last_only else h_full
        if capture_taps:
            taps = mx.stack([h_full + float(v) * 0.25 for v in range(4)], axis=0)
            return h_out, taps
        return h_out, None


def test_forward_hidden_tap_cb_streams_in_order_and_returns_only_last_tap(monkeypatch):
    """`tap_cb` receives every chunk tap in exact order while forward_hidden returns only `[4, 1, 2304]`."""
    monkeypatch.setattr("coastline_mlx.inkling2.model._phys_mem_gib", lambda: 32.0)
    monkeypatch.setattr("coastline_mlx.inkling2.model._active_mem_gb", lambda: 6.0)
    monkeypatch.delenv("COASTLINE_INKLING_MAX_RAM_GB", raising=False)

    ids = mx.arange(2400, dtype=mx.int32)
    m_stream = _MockLeafInkling2Model()
    delivered: List[mx.array] = []

    h_stream, last_tap = m_stream.forward_hidden(
        ids,
        capture_taps=True,
        last_only=True,
        tap_cb=lambda tc: delivered.append(mx.array(tc)),
    )
    assert h_stream.shape == (1, 2304)
    assert last_tap is not None
    assert last_tap.shape == (4, 1, 2304)
    assert [int(tc.shape[1]) for tc in delivered] == [1024, 688, 688]
    assert sum(int(tc.shape[1]) for tc in delivered) == 2400
    assert all(low is False for _, low, _ in m_stream.leaf_calls)

    # Compare streamed taps vs buffered taps bit-for-bit
    m_buf = _MockLeafInkling2Model()
    h_buf, full_taps = m_buf.forward_hidden(ids, capture_taps=True, last_only=True)
    assert full_taps is not None and full_taps.shape == (4, 2400, 2304)
    cat_delivered = mx.concatenate(delivered, axis=1)
    mx.eval(h_stream, h_buf, last_tap, full_taps, cat_delivered)
    assert mx.array_equal(h_stream, h_buf).item()
    assert mx.array_equal(cat_delivered, full_taps).item()
    assert mx.array_equal(last_tap, full_taps[:, -1:, :]).item()


def test_adaptive_memory_pressure_stepdown_and_cache_cap(monkeypatch):
    """High active RAM or >=16K context steps down to 512-tok low-mem chunks & clears cache between chunks."""
    monkeypatch.setattr("coastline_mlx.inkling2.model._phys_mem_gib", lambda: 32.0)
    monkeypatch.delenv("COASTLINE_INKLING_MAX_RAM_GB", raising=False)
    assert _resolve_inkling_max_ram_gb() == 14.0
    monkeypatch.setattr("coastline_mlx.inkling2.model._phys_mem_gib", lambda: 16.0)
    assert _resolve_inkling_max_ram_gb() == 10.0
    monkeypatch.setattr("coastline_mlx.inkling2.model._phys_mem_gib", lambda: 32.0)

    # Case 1: Active RAM exceeds max_ram_gb - 2.5 -> triggers 512-tok low-mem stepdown + mx.clear_cache
    monkeypatch.setattr("coastline_mlx.inkling2.model._active_mem_gb", lambda: 12.0)
    m_press = _MockLeafInkling2Model(max_ram_gb=14.0)
    with mock.patch("coastline_mlx.inkling2.model.mx.clear_cache") as spy_clear:
        m_press.forward_hidden(mx.arange(1200, dtype=mx.int32), last_only=True)
    assert [sz for sz, _, _ in m_press.leaf_calls] == [512, 344, 344]
    assert all(low is True for _, low, _ in m_press.leaf_calls)
    assert spy_clear.call_count == 2  # cleared between chunks (3 chunks -> 2 gaps)

    # Case 2: Long context (cache.offset >= 16384) triggers 512-tok low-mem stepdown even with low active RAM
    monkeypatch.setattr("coastline_mlx.inkling2.model._active_mem_gb", lambda: 6.0)
    m_long = _MockLeafInkling2Model(max_ram_gb=14.0)
    long_cache = m_long.make_cache()
    for kv in long_cache.kv:
        kv.offset = 16384
    with mock.patch("coastline_mlx.inkling2.model.mx.clear_cache") as spy_clear:
        m_long.forward_hidden(mx.arange(1200, dtype=mx.int32), cache=long_cache, last_only=True)
    assert [sz for sz, _, _ in m_long.leaf_calls] == [512, 344, 344]
    assert all(low is True for _, low, _ in m_long.leaf_calls)
    assert spy_clear.call_count == 2

    # Case 3: Normal 1024-tok mode clears cache between chunks iff mx.get_cache_memory() > 1.8 GB
    m_norm = _MockLeafInkling2Model(max_ram_gb=14.0)
    with (
        mock.patch("coastline_mlx.inkling2.model.mx.get_cache_memory", return_value=int(2.1e9)),
        mock.patch("coastline_mlx.inkling2.model.mx.clear_cache") as spy_clear_hi,
    ):
        m_norm.forward_hidden(mx.arange(2048, dtype=mx.int32), last_only=True)
    assert [sz for sz, _, _ in m_norm.leaf_calls] == [1024, 1024]
    assert spy_clear_hi.call_count == 1

    m_norm2 = _MockLeafInkling2Model(max_ram_gb=14.0)
    with (
        mock.patch("coastline_mlx.inkling2.model.mx.get_cache_memory", return_value=int(0.5e9)),
        mock.patch("coastline_mlx.inkling2.model.mx.clear_cache") as spy_clear_lo,
    ):
        m_norm2.forward_hidden(mx.arange(2048, dtype=mx.int32), last_only=True)
    assert spy_clear_lo.call_count == 0


def test_speculative_stream_generate_streams_taps_without_double_flush(monkeypatch):
    """`speculative_stream_generate_inkling2` streams chunk taps via `tap_cb` and never double-flushes."""
    monkeypatch.setattr("coastline_mlx.inkling2.model._phys_mem_gib", lambda: 32.0)
    monkeypatch.setattr("coastline_mlx.inkling2.model._active_mem_gb", lambda: 6.0)

    class _MockDrafter(CoastlineInkling2Drafter):
        def __init__(self) -> None:
            self.ingested_lens: List[int] = []

        def bind(self, target: CoastlineInkling2Model) -> "_MockDrafter":
            return self

        def make_cache(self) -> List[_DraftKVCache]:
            return [
                _DraftKVCache(1024, n_kv=2, head_dim=8),
                _DraftKVCache(4096, n_kv=2, head_dim=8),
                _DraftKVCache(1024, n_kv=2, head_dim=8),
            ]

        def ingest_context_taps(self, context_taps: mx.array, cache: List[_DraftKVCache]) -> mx.array:
            t = int(context_taps.shape[1])
            self.ingested_lens.append(t)
            k_dummy = mx.zeros((1, 2, t, 8), dtype=mx.bfloat16)
            for c in cache:
                c.update_and_fetch(k_dummy, k_dummy)
            return mx.contiguous(context_taps[:, -1:, :])

    # Single long segment (1,500 tokens -> chunks into [750, 750], streamed via tap_cb, NOT double-flushed)
    model1 = _MockLeafInkling2Model()
    drafter1 = _MockDrafter()
    dhandle1 = Inkling2DraftCacheHandle(drafter1.make_cache())
    state_out1: dict[str, Any] = {}
    steps1 = list(
        speculative_stream_generate_inkling2(
            model1,
            drafter1,
            list(range(1500)),
            max_tokens=1,
            temp=0.0,
            draft_handle=dhandle1,
            cache_state_out=state_out1,
        )
    )
    assert len(steps1) == 1 and steps1[0].token == 7
    assert drafter1.ingested_lens == [750, 750]
    assert dhandle1.seq_pos == 1500
    assert dhandle1.last_tap is not None and dhandle1.last_tap.shape == (4, 1, 2304)

    # Multi-segment with checkpoint: long first segment (1,200 -> [600, 600]) + short tail (300 -> unchunked)
    model2 = _MockLeafInkling2Model()
    drafter2 = _MockDrafter()
    dhandle2 = Inkling2DraftCacheHandle(drafter2.make_cache())
    state_out2: dict[str, Any] = {}
    steps2 = list(
        speculative_stream_generate_inkling2(
            model2,
            drafter2,
            list(range(1500)),
            max_tokens=1,
            temp=0.0,
            draft_handle=dhandle2,
            cache_state_out=state_out2,
            checkpoint_offsets=[1200],
        )
    )
    assert len(steps2) == 1 and steps2[0].token == 7
    assert drafter2.ingested_lens == [600, 600, 300]
    assert dhandle2.seq_pos == 1500
    assert len(state_out2["extra_checkpoints"]) == 1


# ==============================================================================
# 4. Inkling-Aware HotSessionPool RAM Cap, SSD Persistence & Server/CLI Flags
# ==============================================================================


def test_hot_session_pool_inkling_max_checkpoints_2_caps_ram_and_persists_root_to_ssd(tmp_path):
    """HotSessionPool with max_checkpoints=2 keeps root + latest in RAM, caps approx_bytes, & saves root to SSD."""
    cfg = CoastlineInkling2Config(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window_size=16,
        core_start=0,
        core_end=2,
        num_passes=1,
        local_layer_ids=(0,),
    )
    disk = WarmDiskCache(tmp_path / "warm", fingerprint="inkling_ram_cap_test", min_tokens=4)
    pool = HotSessionPool(max_slots=2, max_checkpoints=2, disk_cache=disk)

    def _advance_inkling(cache: CoastlineInkling2Cache, n: int) -> None:
        for kv in cache.kv:
            k = mx.ones((n, kv.n_kv, kv.head_dim), dtype=mx.float16)
            v = mx.ones((n, kv.n_kv, kv.head_dim), dtype=mx.float16)
            kv.append(k, v)
        mx.eval(*cache.state)

    full_tokens = list(range(100, 140))  # 40 tokens
    acq = pool.acquire(full_tokens, make_cache_fn=lambda: CoastlineInkling2Cache(cfg))

    # Build 4 periodic/system checkpoints (6, 12, 20, 28) + post-prefill (36) -> total 40 tokens
    _advance_inkling(acq.cache, 6)
    cp6 = snapshot_qwen4_cache(acq.cache)
    _advance_inkling(acq.cache, 6)
    cp12 = snapshot_qwen4_cache(acq.cache)
    _advance_inkling(acq.cache, 8)
    cp20 = snapshot_qwen4_cache(acq.cache)
    _advance_inkling(acq.cache, 8)
    cp28 = snapshot_qwen4_cache(acq.cache)
    _advance_inkling(acq.cache, 8)
    post_pf = snapshot_qwen4_cache(acq.cache)
    _advance_inkling(acq.cache, 4)

    # Pass extra_checkpoints intentionally unsorted to verify earliest root (6) gets SSD priority!
    pool.commit(
        acq,
        full_tokens,
        post_prefill_snap=post_pf,
        extra_checkpoints=[(cp28, None), (cp20, None), (cp12, None), (cp6, None)],
    )
    disk.flush(timeout=5.0)

    # RAM retains ONLY 2 checkpoints: earliest root (6) + latest post-prefill (36)!
    kept_offsets = [cp.offset for cp in acq.slot.checkpoints]
    assert kept_offsets == [6, 36]

    single_bytes = cp6.approx_bytes
    total_cp_bytes = sum(cp.cache_snap.approx_bytes for cp in acq.slot.checkpoints)
    assert single_bytes > 0
    assert total_cp_bytes <= 2 * single_bytes

    # Earliest system/root checkpoint (offset=6) MUST be persisted to SSD!
    found_root = disk.find_longest_prefix(full_tokens[:6] + [999], min_prefix_len=4)
    assert found_root is not None and found_root[0] == 6


def test_engine_inkling_defaults_and_mlx_cache_limit(monkeypatch):
    """CoastlineEngine defaults Inkling to max_checkpoints=2 & 2.0 GB MLX cache limit."""
    monkeypatch.delenv("COASTLINE_MAX_CACHE_GB", raising=False)
    assert _resolve_max_cache_gb(None, is_inkling2=True) == 2.0
    assert _resolve_max_cache_gb(None, is_inkling2=False) is None
    assert _resolve_max_cache_gb(1.5, is_inkling2=True) == 1.5
    assert _resolve_max_cache_gb(0.0, is_inkling2=True) is None

    monkeypatch.setenv("COASTLINE_MAX_CACHE_GB", "1.25")
    assert _resolve_max_cache_gb(None, is_inkling2=True) == 1.25
    assert _resolve_max_cache_gb(None, is_inkling2=False) == 1.25
    monkeypatch.setenv("COASTLINE_MAX_CACHE_GB", "off")
    assert _resolve_max_cache_gb(None, is_inkling2=True) is None
    monkeypatch.delenv("COASTLINE_MAX_CACHE_GB", raising=False)

    class _MinimalTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            return [1, 2]

        def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
            return ""

    fake_inkling = _MockLeafInkling2Model()
    with mock.patch("coastline_mlx.server.mx.set_cache_limit") as spy_limit:
        eng = CoastlineEngine(
            fake_inkling,
            _MinimalTok(),
            eos_token_ids={2},
            model_id="test-inkling2",
            session_cache=True,
            session_max_slots=1,
        )
    assert eng._session_pool is not None
    assert eng._session_pool.max_slots == 1
    assert eng._session_pool.max_checkpoints == 2
    assert eng.max_cache_gb == 2.0
    spy_limit.assert_called_once_with(int(2.0 * (1024**3)))

    # Helper direct check
    with mock.patch("coastline_mlx.server.mx.set_cache_limit") as spy_direct:
        ret = _apply_mlx_cache_limit(1.5)
    assert ret == int(1.5 * (1024**3))
    spy_direct.assert_called_once_with(int(1.5 * (1024**3)))


def test_cli_parses_session_slots_and_max_cache_gb():
    """`cli.build_parser()` cleanly parses `--session-slots` and `--max-cache-gb`."""
    parser = build_parser()

    args_default = parser.parse_args(["serve"])
    assert args_default.session_slots == 2
    assert args_default.max_cache_gb is None

    args_custom = parser.parse_args(["serve", "--session-slots", "1", "--max-cache-gb", "1.5"])
    assert args_custom.session_slots == 1
    assert args_custom.max_cache_gb == pytest.approx(1.5)

    args_chat = parser.parse_args(["chat", "--max-cache-gb", "2.0"])
    assert args_chat.max_cache_gb == pytest.approx(2.0)

    args_bench = parser.parse_args(["bench", "--max-cache-gb", "1.25"])
    assert args_bench.max_cache_gb == pytest.approx(1.25)
