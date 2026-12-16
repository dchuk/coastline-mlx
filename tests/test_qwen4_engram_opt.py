"""Unit tests for Qwen4-35B-A3B PLE / Engram I/O, RSS-cap, prefetch, and Layer-0 async batch overlap."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest
from safetensors.numpy import save_file

from coastline_mlx.qwen4 import model as q4_model
from coastline_mlx.qwen4.dflash import _clear_engram_prefetch, _prefetch_engram_tokens
from coastline_mlx.qwen4.model import (
    CoastlineQwen4Cache,
    CoastlineQwen4Config,
    CoastlineQwen4Model,
    Qwen4PLELayer,
    Qwen4Q4_0EngramTable,
    _resolve_engram_async_batch,
    _resolve_engram_cache_mb,
    _resolve_engram_madv_cap_mb,
    _resolve_engram_opt,
    _resolve_engram_ram_scales,
    compute_engram_indices,
)


# ==============================================================================
# Helpers
# ==============================================================================


def _make_synthetic_engram_file(
    path: Path, n_rows: int = 4096, seed: int = 2026
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q_packed = rng.integers(0, 256, size=(n_rows, 4, 16), dtype=np.uint8)
    scales = (0.02 + np.abs(rng.standard_normal((n_rows, 4)))).astype(np.float16)
    save_file({"q_packed": q_packed, "scales": scales}, str(path))
    return q_packed, scales


def _make_ple_spec(n_rows: int = 4096, eos_id: int = 255) -> Dict[str, Any]:
    assert n_rows % 16 == 0
    per_head = n_rows // 16
    return {
        "layer_multipliers_np": np.array([3, 5, 7], dtype=np.int64),
        "vocab_sizes_np": np.full(16, per_head, dtype=np.int64),
        "offsets_np": np.arange(16, dtype=np.int64) * per_head,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "eos_id": eos_id,
    }


def _ref_dequant_rows(q_packed: np.ndarray, scales: np.ndarray, indices: np.ndarray) -> np.ndarray:
    orig_shape = indices.shape
    flat = indices.reshape(-1)
    p = q_packed[flat]
    s = scales[flat]
    lo = (p & 0x0F).astype(np.int16) - 8
    hi = (p >> 4).astype(np.int16) - 8
    q_int = np.stack((lo, hi), axis=-1).reshape(-1, 4, 32)
    y_f32 = q_int.astype(np.float32) * s.astype(np.float32)[..., None]
    return y_f32.reshape(*orig_shape[:-1], orig_shape[-1] * 128)


class _SimpleLinear:
    def __init__(self, weight_bf16: mx.array) -> None:
        self.w = weight_bf16

    def __call__(self, x: mx.array) -> mx.array:
        return mx.matmul(x.astype(mx.float32), self.w.astype(mx.float32).T).astype(x.dtype)


class _CompactTestLayer:
    """Lightweight deterministic decoder layer supporting real PLE, taps, and GDN rollback snapshots."""

    def __init__(
        self,
        layer_idx: int,
        hc_hidden_size: int,
        hidden_size: int,
        *,
        ple: Optional[Qwen4PLELayer] = None,
        seed: int = 100,
    ) -> None:
        self.layer_idx = layer_idx
        self.is_linear = True
        self.ple = ple
        self.last_ple_embeddings: Optional[mx.array] = None
        rng = np.random.default_rng(seed + layer_idx * 17)
        self.mix_w = mx.array((0.05 * rng.standard_normal((hc_hidden_size, hc_hidden_size))).astype(np.float32)).astype(mx.bfloat16)
        self.hidden_size = hidden_size
        self.hc_count = hc_hidden_size // hidden_size
        self.state_dim = 16
        self.conv_k = 4

    def supports_hc_fuse_decode(self, _use_fused: bool) -> bool:
        return False

    def __call__(
        self,
        hidden_states: mx.array,
        mask: Optional[Any] = None,
        layer_cache: Optional[Any] = None,
        idx_cache: Optional[Dict[str, Any]] = None,
        ple_embeddings: Optional[mx.array] = None,
        ple_cache: Optional[Dict[str, Any]] = None,
        use_fused: bool = True,
        pre_prologue: Optional[Any] = None,
        next_hc: Optional[Any] = None,
        *,
        capture_snapshots: bool = False,
        gdn_snap_out: Optional[Dict[str, Any]] = None,
        idx_snap_out: Optional[Dict[str, Any]] = None,
        ple_snap_out: Optional[Dict[str, Any]] = None,
        tap_out: Optional[List[mx.array]] = None,
    ) -> mx.array:
        del mask, idx_cache, use_fused, pre_prologue, next_hc, idx_snap_out
        B, T, C = hidden_states.shape
        if self.ple is not None:
            assert ple_embeddings is not None
            self.last_ple_embeddings = ple_embeddings
            hidden_states = hidden_states + self.ple(
                hidden_states,
                ple_embeddings,
                ple_cache=ple_cache,
                snap_out=ple_snap_out,
            )

        if tap_out is not None:
            tap_out.append(mx.mean(hidden_states.reshape(B, T, self.hc_count, self.hidden_size), axis=2))

        # Deterministic recurrent state update + exact snapshot contract for CoastlineQwen4Cache.rollback.
        feat = hidden_states[:, :, : self.state_dim].astype(mx.float32)
        if layer_cache is not None:
            n_keep = self.conv_k - 1
            prev_conv = (
                layer_cache[0]
                if layer_cache[0] is not None
                else mx.zeros((B, n_keep, self.state_dim), dtype=mx.float32)
            )
            prev_ssm = (
                layer_cache[1]
                if layer_cache[1] is not None
                else mx.zeros((B, 1, self.state_dim), dtype=mx.float32)
            )
            conv_hist = mx.concatenate([prev_conv, feat], axis=1)
            layer_cache[0] = mx.contiguous(conv_hist[:, -n_keep:, :])

            ssm_snaps: List[mx.array] = []
            cur_ssm = prev_ssm
            rec_outs: List[mx.array] = []
            for t in range(T):
                cur_ssm = 0.85 * cur_ssm + 0.15 * feat[:, t : t + 1, :]
                ssm_snaps.append(cur_ssm)
                rec_outs.append(cur_ssm)
            layer_cache[1] = cur_ssm
            if capture_snapshots and gdn_snap_out is not None:
                gdn_snap_out["conv_history"] = conv_hist
                gdn_snap_out["pre_ssm"] = prev_ssm
                gdn_snap_out["ssm_snaps"] = ssm_snaps
            rec_cat = mx.concatenate(rec_outs, axis=1)
            pad_zeros = mx.zeros((B, T, C - self.state_dim), dtype=mx.float32)
            delta = mx.concatenate([rec_cat, pad_zeros], axis=-1).astype(hidden_states.dtype)
        else:
            delta = mx.zeros_like(hidden_states)

        proj = mx.matmul(hidden_states.astype(mx.float32), self.mix_w.astype(mx.float32).T).astype(hidden_states.dtype)
        return hidden_states + (0.1 * proj.astype(mx.float32) + 0.05 * delta.astype(mx.float32)).astype(hidden_states.dtype)


def _build_compact_engram_model(
    engram_table: Qwen4Q4_0EngramTable,
    n_rows: int = 4096,
    seed: int = 2026,
) -> CoastlineQwen4Model:
    cfg = CoastlineQwen4Config(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=3,
        full_attention_interval=4,
        hc_count=4,
        hc_lowrank=32,
        num_experts=8,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        ple_layer_ids=(2,),
        ple_embed_dim=2048,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        linear_conv_kernel_dim=4,
        eos_token_id=255,
    )
    model = CoastlineQwen4Model(cfg, engram_table=engram_table)
    rng = np.random.default_rng(seed)

    embed_w = mx.array((0.25 * rng.standard_normal((cfg.vocab_size, cfg.hidden_size))).astype(np.float32)).astype(mx.bfloat16)
    model.embed_tokens = lambda ids: embed_w[ids]  # type: ignore[assignment]
    model.hyper_connection_mixer = (  # type: ignore[assignment]
        lambda h: mx.mean(h.reshape(h.shape[0], h.shape[1], cfg.hc_count, cfg.hidden_size), axis=2)
    )

    spec = _make_ple_spec(n_rows=n_rows, eos_id=cfg.eos_id_int)
    ple = Qwen4PLELayer(cfg, engram_table=engram_table)
    ple.use_fused_ple = False
    ple.key_proj = _SimpleLinear(  # type: ignore[assignment]
        mx.array((0.05 * rng.standard_normal((cfg.hc_hidden_size, cfg.ple_embed_dim))).astype(np.float32)).astype(mx.bfloat16)
    )
    ple.value_proj = _SimpleLinear(  # type: ignore[assignment]
        mx.array((0.05 * rng.standard_normal((cfg.hidden_size, cfg.ple_embed_dim))).astype(np.float32)).astype(mx.bfloat16)
    )
    ple.conv_weight_2d = mx.array((0.2 * rng.standard_normal((cfg.hc_hidden_size, cfg.ple_conv_kernel_size))).astype(np.float32)).astype(mx.bfloat16)
    ple.layer_multipliers_np = spec["layer_multipliers_np"]
    ple.vocab_sizes_np = spec["vocab_sizes_np"]
    ple.offsets_np = spec["offsets_np"]
    ple.layer_multipliers_mx = mx.array(ple.layer_multipliers_np, dtype=mx.int64)
    ple.vocab_sizes_mx = mx.array(ple.vocab_sizes_np, dtype=mx.int64)
    ple.offsets_mx = mx.array(ple.offsets_np, dtype=mx.int64)
    engram_table.bind_ple_layer(ple)

    model.layers = [  # type: ignore[assignment]
        _CompactTestLayer(0, cfg.hc_hidden_size, cfg.hidden_size, ple=None, seed=seed),
        _CompactTestLayer(1, cfg.hc_hidden_size, cfg.hidden_size, ple=ple, seed=seed),
        _CompactTestLayer(2, cfg.hc_hidden_size, cfg.hidden_size, ple=None, seed=seed),
    ]
    return model


# ==============================================================================
# 1. Environment Toggle Tiering & Validation
# ==============================================================================


def test_engram_env_tiering_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    for env in (
        "COASTLINE_ENGRAM_MADV_CAP_MB",
        "COASTLINE_ENGRAM_OPT",
        "COASTLINE_ENGRAM_RAM_SCALES",
        "COASTLINE_ENGRAM_CACHE_MB",
        "COASTLINE_ENGRAM_ASYNC_BATCH",
    ):
        monkeypatch.delenv(env, raising=False)

    # MADV cap defaults: 256 MiB on <= 36 GiB, 0 on > 36 GiB
    with mock.patch.object(q4_model, "get_host_memory_gib", return_value=16.0):
        assert _resolve_engram_madv_cap_mb() == 256.0
        assert _resolve_engram_ram_scales() is False
        assert _resolve_engram_cache_mb() == 16.0
    with mock.patch.object(q4_model, "get_host_memory_gib", return_value=24.0):
        assert _resolve_engram_madv_cap_mb() == 256.0
        assert _resolve_engram_ram_scales() is True
        assert _resolve_engram_cache_mb() == 64.0
    with mock.patch.object(q4_model, "get_host_memory_gib", return_value=36.0):
        assert _resolve_engram_madv_cap_mb() == 256.0
        assert _resolve_engram_ram_scales() is True
        assert _resolve_engram_cache_mb() == 64.0
    with mock.patch.object(q4_model, "get_host_memory_gib", return_value=48.0):
        assert _resolve_engram_madv_cap_mb() == 0.0
        assert _resolve_engram_ram_scales() is True
        assert _resolve_engram_cache_mb() == 64.0

    # Explicit overrides
    assert _resolve_engram_opt() is True
    assert _resolve_engram_async_batch() is True

    monkeypatch.setenv("COASTLINE_ENGRAM_OPT", "0")
    assert _resolve_engram_opt() is False
    monkeypatch.setenv("COASTLINE_ENGRAM_ASYNC_BATCH", "0")
    assert _resolve_engram_async_batch() is False
    monkeypatch.setenv("COASTLINE_ENGRAM_MADV_CAP_MB", "0")
    assert _resolve_engram_madv_cap_mb() == 0.0
    monkeypatch.setenv("COASTLINE_ENGRAM_MADV_CAP_MB", "128")
    assert _resolve_engram_madv_cap_mb() == 128.0
    monkeypatch.setenv("COASTLINE_ENGRAM_RAM_SCALES", "1")
    with mock.patch.object(q4_model, "get_host_memory_gib", return_value=16.0):
        assert _resolve_engram_ram_scales() is True
    monkeypatch.setenv("COASTLINE_ENGRAM_CACHE_MB", "32")
    assert _resolve_engram_cache_mb() == 32.0

    # Invalid values fail loudly
    monkeypatch.setenv("COASTLINE_ENGRAM_OPT", "bogus")
    with pytest.raises(ValueError, match="COASTLINE_ENGRAM_OPT"):
        _resolve_engram_opt()
    monkeypatch.setenv("COASTLINE_ENGRAM_ASYNC_BATCH", "bogus")
    with pytest.raises(ValueError, match="COASTLINE_ENGRAM_ASYNC_BATCH"):
        _resolve_engram_async_batch()
    monkeypatch.setenv("COASTLINE_ENGRAM_MADV_CAP_MB", "-5")
    with pytest.raises(ValueError, match="COASTLINE_ENGRAM_MADV_CAP_MB"):
        _resolve_engram_madv_cap_mb()
    monkeypatch.setenv("COASTLINE_ENGRAM_CACHE_MB", "0")
    with pytest.raises(ValueError, match="COASTLINE_ENGRAM_CACHE_MB"):
        _resolve_engram_cache_mb()


# ==============================================================================
# 2. 4-Way Set-Associative ssd_stream + 4 KiB Aligned pread + RAM Scales
# ==============================================================================


@pytest.mark.parametrize("ram_scales", ["1", "0"])
@pytest.mark.parametrize("use_pool", ["1", "0"])
def test_ssd_stream_4way_aligned_ram_scales_bit_exact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ram_scales: str,
    use_pool: str,
) -> None:
    n_rows = 4096
    st_path = tmp_path / f"engram_{ram_scales}_{use_pool}.safetensors"
    _make_synthetic_engram_file(st_path, n_rows=n_rows, seed=31415)

    monkeypatch.setenv("COASTLINE_QWEN4_SSD_POOL", use_pool)

    # Reference cpu_mmap and legacy ssd_stream (COASTLINE_ENGRAM_OPT=0)
    monkeypatch.setenv("COASTLINE_ENGRAM_MADV_CAP_MB", "0")
    tbl_mmap = Qwen4Q4_0EngramTable(st_path, mode="cpu_mmap")

    monkeypatch.setenv("COASTLINE_ENGRAM_OPT", "0")
    tbl_legacy = Qwen4Q4_0EngramTable(st_path, mode="ssd_stream")

    # Optimized ssd_stream with tiny 16-set x 4-way (64-slot) cache to stress collisions/evictions
    monkeypatch.setenv("COASTLINE_ENGRAM_OPT", "1")
    monkeypatch.setenv("COASTLINE_ENGRAM_RAM_SCALES", ram_scales)
    monkeypatch.setenv("COASTLINE_ENGRAM_CACHE_MB", "0.004")  # 16 sets x 4 ways = 64 slots
    tbl_opt = Qwen4Q4_0EngramTable(st_path, mode="ssd_stream")

    try:
        assert tbl_opt._cache4_n_sets == 16
        assert (tbl_opt._scales_ram is not None) is (ram_scales == "1")

        # Spy on os.pread to verify 4 KiB sector alignment & exact IOPS halving with RAM scales
        pread_log: List[Tuple[int, int]] = []
        real_pread = os.pread

        def _spy_pread(fd: int, size: int, offset: int) -> bytes:
            if fd == tbl_opt._ssd_fd:
                pread_log.append((size, offset))
            return real_pread(fd, size, offset)

        monkeypatch.setattr(os, "pread", _spy_pread)

        # 1. Cold T=1 batch (16 unique rows): verify 4 KiB alignment + 1 vs 2 preads/row
        idx1 = np.arange(0, 16, dtype=np.int64).reshape(1, 1, 16)
        y_mmap = tbl_mmap.gather(idx1)
        y_leg = tbl_legacy.gather(idx1)
        y_opt1 = tbl_opt.gather(idx1)
        mx.eval(y_mmap, y_leg, y_opt1)

        expected_preads = 16 if ram_scales == "1" else 32
        assert len(pread_log) == expected_preads
        assert all((sz % 4096 == 0) and (off % 4096 == 0) for sz, off in pread_log)
        assert np.array_equal(np.asarray(y_opt1.astype(mx.float32)), np.asarray(y_leg.astype(mx.float32)))
        assert np.array_equal(np.asarray(y_opt1.astype(mx.float32)), np.asarray(y_mmap.astype(mx.float32)))

        # 2. Warm repeat -> 0 preads (100% 4-way cache hit)
        pread_log.clear()
        y_opt2 = tbl_opt.gather(idx1)
        mx.eval(y_opt2)
        assert len(pread_log) == 0
        assert np.array_equal(np.asarray(y_opt2.astype(mx.float32)), np.asarray(y_mmap.astype(mx.float32)))

        # 3. Explicitly force 8 distinct rows into the SAME set -> verify 4-way residency & eviction safety
        all_rows = np.arange(n_rows, dtype=np.int64)
        sets_all = tbl_opt._cache4_set_indices(all_rows)
        same_set_rows = all_rows[sets_all == 0][:8]
        assert same_set_rows.shape[0] == 8

        # Fill all 4 ways of set 0
        idx_4way = np.tile(same_set_rows[:4], 4).reshape(1, 1, 16)
        y_4a = tbl_opt.gather(idx_4way)
        mx.eval(y_4a)
        pread_log.clear()
        # Immediate repeat of all 4 colliding rows MUST be 100% cache hit (0 preads!)
        y_4b = tbl_opt.gather(idx_4way)
        mx.eval(y_4b)
        assert len(pread_log) == 0
        assert np.array_equal(np.asarray(y_4a.astype(mx.float32)), np.asarray(y_4b.astype(mx.float32)))

        # Single batch mixing earlier hits + 4 new rows colliding in set 0 (triggers eviction mid-call)
        idx_evict = np.concatenate([same_set_rows, same_set_rows[::-1]]).reshape(1, 1, 16)
        y_ev_opt = tbl_opt.gather(idx_evict)
        y_ev_leg = tbl_legacy.gather(idx_evict)
        y_ev_mm = tbl_mmap.gather(idx_evict)
        mx.eval(y_ev_opt, y_ev_leg, y_ev_mm)
        assert all((sz % 4096 == 0) and (off % 4096 == 0) for sz, off in pread_log)
        assert np.array_equal(np.asarray(y_ev_opt.astype(mx.float32)), np.asarray(y_ev_leg.astype(mx.float32)))
        assert np.array_equal(np.asarray(y_ev_opt.astype(mx.float32)), np.asarray(y_ev_mm.astype(mx.float32)))

        # 4. Large batch (>32 unique misses across all 4096 rows, with duplicates)
        rng = np.random.default_rng(777)
        idx_big = rng.integers(0, n_rows, size=(1, 16, 16), dtype=np.int64)
        pread_log.clear()
        y_big_opt = tbl_opt.gather(idx_big)
        y_big_leg = tbl_legacy.gather(idx_big)
        y_big_mm = tbl_mmap.gather(idx_big)
        mx.eval(y_big_opt, y_big_leg, y_big_mm)
        assert all((sz % 4096 == 0) and (off % 4096 == 0) for sz, off in pread_log)
        assert np.array_equal(np.asarray(y_big_opt.astype(mx.float32)), np.asarray(y_big_leg.astype(mx.float32)))
        assert np.array_equal(np.asarray(y_big_opt.astype(mx.float32)), np.asarray(y_big_mm.astype(mx.float32)))
    finally:
        tbl_opt.close()
        tbl_legacy.close()
        tbl_mmap.close()


# ==============================================================================
# 3. cpu_mmap POSIX_MADV_RANDOM + Bounded MADV_DONTNEED Ring Lifecycle
# ==============================================================================


def test_cpu_mmap_madv_random_and_dontneed_ring_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 4096 rows -> 262 KiB q_packed (16 x 16 KiB pages) + 32 KiB scales (2 x 16 KiB pages) = 18 pages
    n_rows = 4096
    st_path = tmp_path / "engram_madv.safetensors"
    q_packed, scales = _make_synthetic_engram_file(st_path, n_rows=n_rows, seed=909)

    # Cap ring at 0.0625 MiB = 64 KiB = 4 pages on 16 KiB Apple Silicon
    monkeypatch.setenv("COASTLINE_ENGRAM_MADV_CAP_MB", "0.0625")
    tbl = Qwen4Q4_0EngramTable(st_path, mode="cpu_mmap")
    try:
        if sys.platform == "darwin":
            expected_max_pages = max(1, int((0.0625 * 1024 * 1024) // tbl._page_size))
            assert tbl._madv_random_applied is True
            assert tbl._madv_max_pages == expected_max_pages
            assert tbl._madv_worker is not None

        # Sweep across all 4096 rows in 4 KiB-spaced strides so every page is touched well past cap
        sweep_rows = np.arange(0, n_rows, 64, dtype=np.int64).reshape(1, 4, 16)
        y_sweep = tbl.gather(sweep_rows)
        mx.eval(y_sweep)
        ref_sweep = mx.array(_ref_dequant_rows(q_packed, scales, sweep_rows)).astype(mx.bfloat16)
        mx.eval(ref_sweep)
        assert np.array_equal(np.asarray(y_sweep.astype(mx.float32)), np.asarray(ref_sweep.astype(mx.float32)))

        tbl._madv_wait_idle()
        if sys.platform == "darwin":
            assert tbl.madv_evicted_pages >= 10
            assert len(tbl._madv_resident) <= tbl._madv_max_pages

        # Re-read previously evicted pages -> transparent re-fault must remain bit-exact
        first_rows = np.arange(0, 16, dtype=np.int64).reshape(1, 1, 16)
        y_again = tbl.gather(first_rows)
        ref_again = mx.array(_ref_dequant_rows(q_packed, scales, first_rows)).astype(mx.bfloat16)
        mx.eval(y_again, ref_again)
        assert np.array_equal(np.asarray(y_again.astype(mx.float32)), np.asarray(ref_again.astype(mx.float32)))

        evicted_before_close = tbl.madv_evicted_pages
        tbl.close()
        # Idempotent close + clean post-close state
        tbl.close()
        assert tbl.q_packed_mm is None
        assert tbl.scales_mm is None
        assert tbl.madv_evicted_pages >= evicted_before_close
        with pytest.raises(RuntimeError, match="closed"):
            tbl.gather(first_rows)
    finally:
        tbl.close()

    # COASTLINE_ENGRAM_MADV_CAP_MB=0 disables MADV_RANDOM and MADV_DONTNEED ring completely
    monkeypatch.setenv("COASTLINE_ENGRAM_MADV_CAP_MB", "0")
    tbl_off = Qwen4Q4_0EngramTable(st_path, mode="cpu_mmap")
    try:
        assert tbl_off._madv_random_applied is False
        assert tbl_off._madv_worker is None
        assert tbl_off._madv_max_pages == 0
        idx = np.arange(0, 16, dtype=np.int64).reshape(1, 1, 16)
        y_off = tbl_off.gather(idx)
        ref_off = mx.array(_ref_dequant_rows(q_packed, scales, idx)).astype(mx.bfloat16)
        mx.eval(y_off, ref_off)
        assert np.array_equal(np.asarray(y_off.astype(mx.float32)), np.asarray(ref_off.astype(mx.float32)))
        assert tbl_off.madv_evicted_pages == 0
    finally:
        tbl_off.close()


# ==============================================================================
# 4. Single-Flight Non-Blocking Draft-Token Prefetch (`prefetch_tokens_async`)
# ==============================================================================


@pytest.mark.parametrize("ram_scales", ["1", "0"])
def test_prefetch_tokens_async_ssd_and_mmap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ram_scales: str
) -> None:
    n_rows = 4096
    st_path = tmp_path / f"engram_pf_{ram_scales}.safetensors"
    _make_synthetic_engram_file(st_path, n_rows=n_rows, seed=555)
    spec = _make_ple_spec(n_rows=n_rows)

    monkeypatch.setenv("COASTLINE_ENGRAM_OPT", "1")
    monkeypatch.setenv("COASTLINE_ENGRAM_RAM_SCALES", ram_scales)
    monkeypatch.setenv("COASTLINE_ENGRAM_CACHE_MB", "1")
    monkeypatch.setenv("COASTLINE_QWEN4_SSD_POOL", "1")
    monkeypatch.setenv("COASTLINE_ENGRAM_MADV_CAP_MB", "0.0625")

    tbl_ssd = Qwen4Q4_0EngramTable(st_path, mode="ssd_stream")
    tbl_mmap = Qwen4Q4_0EngramTable(st_path, mode="cpu_mmap")
    tbl_ssd.bind_ngram_spec(**spec)
    tbl_mmap.bind_ngram_spec(**spec)

    try:
        ngram_ctx = np.array([[10, 20]], dtype=np.int64)
        ctx_snapshot = ngram_ctx.copy()
        draft_toks = [30, 40, 50, 60, 70, 80, 90, 100]

        # 1. Prefetch populates 4-way ssd_stream cache WITHOUT mutating ngram_ctx
        tbl_ssd.prefetch_tokens_async(draft_toks, ngram_ctx=ngram_ctx)
        assert np.array_equal(ngram_ctx, ctx_snapshot)
        tbl_ssd.wait_prefetch_idle(timeout=5.0)

        expected_idx, _ = compute_engram_indices(draft_toks, ngram_ctx, **spec)
        fg_preads = 0
        real_pread = os.pread

        def _counting_pread(fd: int, size: int, offset: int) -> bytes:
            nonlocal fg_preads
            if fd == tbl_ssd._ssd_fd:
                fg_preads += 1
            return real_pread(fd, size, offset)

        monkeypatch.setattr(os, "pread", _counting_pread)
        y_ssd = tbl_ssd.gather(expected_idx)
        y_mmap = tbl_mmap.gather(expected_idx)
        mx.eval(y_ssd, y_mmap)
        assert fg_preads == 0, f"Expected 0 foreground preads after prefetch, got {fg_preads}"
        assert np.array_equal(np.asarray(y_ssd.astype(mx.float32)), np.asarray(y_mmap.astype(mx.float32)))
        monkeypatch.setattr(os, "pread", real_pread)

        # 2. Overlapping single-flight prefetch + immediate foreground gather (no wait)
        fresh_toks = [101, 102, 103, 104, 105, 106, 107, 108]
        fresh_idx, _ = compute_engram_indices(fresh_toks, ngram_ctx, **spec)
        tbl_ssd.prefetch_tokens_async(fresh_toks, ngram_ctx=ngram_ctx)
        tbl_ssd.prefetch_tokens_async(fresh_toks, ngram_ctx=ngram_ctx)  # dedup against _in_flight
        y_live = tbl_ssd.gather(fresh_idx)
        y_ref = tbl_mmap.gather(fresh_idx)
        mx.eval(y_live, y_ref)
        assert np.array_equal(np.asarray(y_live.astype(mx.float32)), np.asarray(y_ref.astype(mx.float32)))

        # 3. cpu_mmap background page-touch prefetch + clear_pending_prefetch
        tbl_mmap.prefetch_tokens_async(fresh_toks, ngram_ctx=ngram_ctx)
        tbl_mmap.wait_prefetch_idle(timeout=5.0)
        tbl_mmap.clear_pending_prefetch()
        y_mm2 = tbl_mmap.gather(fresh_idx)
        mx.eval(y_mm2)
        assert np.array_equal(np.asarray(y_mm2.astype(mx.float32)), np.asarray(y_ref.astype(mx.float32)))
    finally:
        tbl_ssd.close()
        tbl_mmap.close()

    # COASTLINE_ENGRAM_OPT=0 makes prefetch a clean no-op
    monkeypatch.setenv("COASTLINE_ENGRAM_OPT", "0")
    tbl_leg = Qwen4Q4_0EngramTable(st_path, mode="ssd_stream")
    try:
        tbl_leg.bind_ngram_spec(**spec)
        tbl_leg.prefetch_tokens_async([1, 2, 3], ngram_ctx=np.array([[4, 5]], dtype=np.int64))
        assert len(tbl_leg._in_flight) == 0
    finally:
        tbl_leg.close()


# ==============================================================================
# 5. Async Layer-0 PLE Overlap for B=1..8 + Snapshots + Rollback + Error Recovery
# ==============================================================================


@pytest.mark.parametrize("engram_mode", ["ssd_stream", "cpu_mmap"])
@pytest.mark.parametrize("verify_t", [1, 2, 4, 8])
def test_async_layer0_ple_batch_overlap_parity_and_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    engram_mode: str,
    verify_t: int,
) -> None:
    n_rows = 4096
    st_path = tmp_path / f"engram_async_{engram_mode}_{verify_t}.safetensors"
    _make_synthetic_engram_file(st_path, n_rows=n_rows, seed=4242)

    monkeypatch.setenv("COASTLINE_ENGRAM_OPT", "1")
    monkeypatch.setenv("COASTLINE_ENGRAM_RAM_SCALES", "1")
    monkeypatch.setenv("COASTLINE_ENGRAM_CACHE_MB", "1")
    monkeypatch.setenv("COASTLINE_ENGRAM_MADV_CAP_MB", "0.0625")
    monkeypatch.delenv("COASTLINE_QWEN4_ASYNC_PIPE", raising=False)

    tbl_sync = Qwen4Q4_0EngramTable(st_path, mode=engram_mode)
    tbl_async = Qwen4Q4_0EngramTable(st_path, mode=engram_mode)
    model_sync = _build_compact_engram_model(tbl_sync, n_rows=n_rows, seed=777)
    model_async = _build_compact_engram_model(tbl_async, n_rows=n_rows, seed=777)

    try:
        cache_sync = model_sync.make_cache()
        cache_async = model_async.make_cache()

        # 1. Identical 5-token prompt prefill (T=5) under baseline mode to seed recurrent/PLE caches
        prompt = mx.array([[3, 17, 42, 88, 121]], dtype=mx.int32)
        monkeypatch.setenv("COASTLINE_ENGRAM_ASYNC_BATCH", "0")
        h_p0, t_p0 = model_sync.forward_hidden(prompt, cache=cache_sync, tap_layers=[0, 1, 2], capture_snapshots=False)
        h_p1, t_p1 = model_async.forward_hidden(prompt, cache=cache_async, tap_layers=[0, 1, 2], capture_snapshots=False)
        mx.eval(h_p0, t_p0, h_p1, t_p1)
        assert np.array_equal(np.asarray(h_p0.astype(mx.float32)), np.asarray(h_p1.astype(mx.float32)))

        # Spy on `_engram_exec.submit` for both sync and async models
        assert model_sync._engram_exec is not None and model_async._engram_exec is not None
        sync_submits = 0
        async_submits = 0
        real_sync_submit = model_sync._engram_exec.submit
        real_async_submit = model_async._engram_exec.submit

        def _spy_sync_submit(*args: Any, **kwargs: Any):
            nonlocal sync_submits
            sync_submits += 1
            return real_sync_submit(*args, **kwargs)

        def _spy_async_submit(*args: Any, **kwargs: Any):
            nonlocal async_submits
            async_submits += 1
            return real_async_submit(*args, **kwargs)

        monkeypatch.setattr(model_sync._engram_exec, "submit", _spy_sync_submit)
        monkeypatch.setattr(model_async._engram_exec, "submit", _spy_async_submit)

        # 2. Verify step of width T in {1, 2, 4, 8} with capture_snapshots=True
        ver_toks = [((i * 29 + 11) % 250) for i in range(verify_t)]
        ver_mx = mx.array([ver_toks], dtype=mx.int32)
        ver_np = np.asarray([ver_toks], dtype=np.int64)

        monkeypatch.setenv("COASTLINE_ENGRAM_ASYNC_BATCH", "0")
        h_sync, taps_sync = model_sync.forward_hidden(
            ver_mx,
            cache=cache_sync,
            input_ids_np=ver_np,
            tap_layers=[0, 1, 2],
            tap_mode="post_next_hc_mix",
            capture_snapshots=True,
        )

        monkeypatch.setenv("COASTLINE_ENGRAM_ASYNC_BATCH", "1")
        h_async, taps_async = model_async.forward_hidden(
            ver_mx,
            cache=cache_async,
            input_ids_np=ver_np,
            tap_layers=[0, 1, 2],
            tap_mode="post_next_hc_mix",
            capture_snapshots=True,
        )

        ple_emb_sync = model_sync.layers[1].last_ple_embeddings
        ple_emb_async = model_async.layers[1].last_ple_embeddings
        assert ple_emb_sync is not None and ple_emb_async is not None
        mx.eval(
            h_sync,
            taps_sync,
            h_async,
            taps_async,
            ple_emb_sync,
            ple_emb_async,
            cache_sync.ple_cache["conv_state"],
            cache_async.ple_cache["conv_state"],
        )

        # Confirm async executor ran ONLY when COASTLINE_ENGRAM_ASYNC_BATCH=1
        assert sync_submits == 0
        assert async_submits == 1

        # Bit-exact parity across hidden states, taps, ple_embeddings, and ple_cache
        assert np.array_equal(np.asarray(h_async.astype(mx.float32)), np.asarray(h_sync.astype(mx.float32)))
        assert np.array_equal(np.asarray(taps_async.astype(mx.float32)), np.asarray(taps_sync.astype(mx.float32)))
        assert np.array_equal(np.asarray(ple_emb_async.astype(mx.float32)), np.asarray(ple_emb_sync.astype(mx.float32)))
        assert np.array_equal(cache_async.ple_cache["ngram_ctx"], cache_sync.ple_cache["ngram_ctx"])
        assert np.array_equal(
            np.asarray(cache_async.ple_cache["conv_state"].astype(mx.float32)),
            np.asarray(cache_sync.ple_cache["conv_state"].astype(mx.float32)),
        )
        assert set(cache_async.ple_cache.keys()) == {
            "conv_state",
            "ngram_ctx",
            "ngram_ctx_mx",
            "ngram_ctx_gpu_dirty",
        }

        # 3. Speculative partial rollback (`keep = 0` for T=1, `keep = T // 2` for T >= 2)
        keep = 0 if verify_t == 1 else (verify_t // 2)
        cache_sync.rollback(keep, verify_t)
        cache_async.rollback(keep, verify_t)
        mx.eval(cache_sync.ple_cache["conv_state"], cache_async.ple_cache["conv_state"])
        assert np.array_equal(cache_async.ple_cache["ngram_ctx"], cache_sync.ple_cache["ngram_ctx"])
        assert np.array_equal(
            np.asarray(cache_async.ple_cache["conv_state"].astype(mx.float32)),
            np.asarray(cache_sync.ple_cache["conv_state"].astype(mx.float32)),
        )

        # 4. Follow-up step after rollback (with input_ids_np=None!) must remain bit-exact
        follow_mx = mx.array([[61, 73]], dtype=mx.int32)
        monkeypatch.setenv("COASTLINE_ENGRAM_ASYNC_BATCH", "0")
        h_f_sync = model_sync.forward_hidden(follow_mx, cache=cache_sync, capture_snapshots=True)
        monkeypatch.setenv("COASTLINE_ENGRAM_ASYNC_BATCH", "1")
        h_f_async = model_async.forward_hidden(follow_mx, cache=cache_async, capture_snapshots=True)
        mx.eval(h_f_sync, h_f_async, cache_sync.ple_cache["conv_state"], cache_async.ple_cache["conv_state"])
        assert async_submits == 2
        assert np.array_equal(np.asarray(h_f_async.astype(mx.float32)), np.asarray(h_f_sync.astype(mx.float32)))
        assert np.array_equal(cache_async.ple_cache["ngram_ctx"], cache_sync.ple_cache["ngram_ctx"])
        assert np.array_equal(
            np.asarray(cache_async.ple_cache["conv_state"].astype(mx.float32)),
            np.asarray(cache_sync.ple_cache["conv_state"].astype(mx.float32)),
        )
    finally:
        model_sync.close()
        model_async.close()


def test_async_layer0_ple_error_rollback_atomicity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If background Engram gather raises mid-step, Layer-0 cache & ple_cache restore atomically."""
    n_rows = 4096
    st_path = tmp_path / "engram_err.safetensors"
    _make_synthetic_engram_file(st_path, n_rows=n_rows, seed=999)

    monkeypatch.setenv("COASTLINE_ENGRAM_OPT", "1")
    monkeypatch.setenv("COASTLINE_ENGRAM_CACHE_MB", "1")
    monkeypatch.setenv("COASTLINE_ENGRAM_ASYNC_BATCH", "1")

    tbl = Qwen4Q4_0EngramTable(st_path, mode="ssd_stream")
    model = _build_compact_engram_model(tbl, n_rows=n_rows, seed=321)
    try:
        cache = model.make_cache()
        h0 = model.forward_hidden(mx.array([[5, 10, 15]], dtype=mx.int32), cache=cache)
        mx.eval(h0, cache.layer_caches[0][0], cache.layer_caches[0][1])

        saved_ctx = cache.ple_cache["ngram_ctx"].copy()
        saved_l0_c0 = np.asarray(cache.layer_caches[0][0]).copy()
        saved_l0_c1 = np.asarray(cache.layer_caches[0][1]).copy()

        def _boom(_indices: np.ndarray) -> np.ndarray:
            raise OSError("injected Engram I/O failure")

        monkeypatch.setattr(tbl, "gather_np", _boom)
        with pytest.raises(OSError, match="injected Engram I/O failure"):
            model.forward_hidden(
                mx.array([[20, 25, 30, 35]], dtype=mx.int32),
                cache=cache,
                capture_snapshots=True,
            )

        assert np.array_equal(cache.ple_cache["ngram_ctx"], saved_ctx)
        assert np.array_equal(np.asarray(cache.layer_caches[0][0]), saved_l0_c0)
        assert np.array_equal(np.asarray(cache.layer_caches[0][1]), saved_l0_c1)
        assert cache._verify_gdn_snaps == {}
        assert cache._verify_ple_snap == {}
    finally:
        model.close()


# ==============================================================================
# 6. DFlash2 Prefetch Helper Safety & Integration
# ==============================================================================


def test_dflash_prefetch_helper_integration_and_mock_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Mock target without engram_table is a clean no-op
    class _MockTarget:
        pass

    _prefetch_engram_tokens(_MockTarget(), object(), [1, 2, 3, 4])
    _clear_engram_prefetch(_MockTarget())

    # 2. Real ssd_stream Engram table attached to compact model prefetches & caches cleanly
    n_rows = 4096
    st_path = tmp_path / "engram_dflash_pf.safetensors"
    _make_synthetic_engram_file(st_path, n_rows=n_rows, seed=2027)

    monkeypatch.setenv("COASTLINE_ENGRAM_OPT", "1")
    monkeypatch.setenv("COASTLINE_ENGRAM_RAM_SCALES", "1")
    monkeypatch.setenv("COASTLINE_ENGRAM_CACHE_MB", "1")

    tbl = Qwen4Q4_0EngramTable(st_path, mode="ssd_stream")
    model = _build_compact_engram_model(tbl, n_rows=n_rows, seed=2027)
    try:
        cache = model.make_cache()
        cache.ple_cache["ngram_ctx"] = np.array([[7, 13]], dtype=np.int64)
        cache.ple_cache["ngram_ctx_gpu_dirty"] = False
        ctx_before = cache.ple_cache["ngram_ctx"].copy()

        draft_block = [19, 23, 29, 31, 37, 41, 43, 47]
        _prefetch_engram_tokens(model, cache, draft_block)
        assert np.array_equal(cache.ple_cache["ngram_ctx"], ctx_before)
        tbl.wait_prefetch_idle(timeout=5.0)

        fg_preads = 0
        real_pread = os.pread

        def _count_pread(fd: int, size: int, offset: int) -> bytes:
            nonlocal fg_preads
            if fd == tbl._ssd_fd:
                fg_preads += 1
            return real_pread(fd, size, offset)

        monkeypatch.setattr(os, "pread", _count_pread)
        h_out = model.forward_hidden(
            mx.array([draft_block], dtype=mx.int32),
            cache=cache,
            input_ids_np=np.asarray([draft_block], dtype=np.int64),
            capture_snapshots=True,
        )
        mx.eval(h_out)
        assert fg_preads == 0, f"Expected 0 foreground preads after DFlash prefetch, got {fg_preads}"
        _clear_engram_prefetch(model)
    finally:
        model.close()
