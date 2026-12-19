"""Unit tests for Wave 5 Track C (`oxil v0.1.9`) memory containment, mid-prefill
pressure guard, HotSessionPool parked-side LRU eviction, checkpoint pruning,
WarmDiskCache RAM-tier pending caps, sparse QSA Metal PSO warmup, and `mtp.py`
mid-prefill cancel/pressure/checkpoint hooks.
"""

from __future__ import annotations

import ctypes
import gc
import os
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache

from coastline_mlx import mtp as mtp_mod
from coastline_mlx import reclaim as reclaim_mod
from coastline_mlx.mtp import (
    speculative_stream_generate,
    stream_generate_tokens,
)
from coastline_mlx.qwen4 import session as session_mod
from coastline_mlx.qwen4.session import (
    HotSessionPool,
    prune_extra_checkpoints,
    warmup_qwen4_engine,
    warmup_qwen4_sparse_qsa,
)
from coastline_mlx.reclaim import (
    GIB,
    MIB,
    MemoryBudget,
    MemoryPressureError,
    MemoryPressureLevel,
    MemoryPressureManager,
    MidPrefillMemoryPressureError,
    check_mid_prefill_pressure,
    configure_mlx_cb_env,
    configure_mlx_memory_limits,
    default_memory_ceiling_bytes,
    get_metal_working_set_bytes,
    read_darwin_vm_pressure_level,
    resolve_mlx_cache_limit_bytes,
    resolve_prefill_step_tokens,
)
from coastline_mlx.warm_cache import TurnTokenCache, WarmDiskCache


# ==============================================================================
# Lightweight Deterministic Mocks
# ==============================================================================


class _MiniHybridCache:
    """Minimal 2-layer hybrid cache (`ArraysCache` + `KVCache`) for pool & prefill tests."""

    def __init__(self) -> None:
        self.layer_caches: List[Any] = [ArraysCache(size=2), KVCache()]
        self.idx_caches: Dict[int, Dict[str, Any]] = {}
        self.ple_cache: Dict[str, Any] = {}

    def __iter__(self):
        return iter(self.layer_caches)

    def __len__(self) -> int:
        return len(self.layer_caches)

    def __getitem__(self, idx: int) -> Any:
        return self.layer_caches[idx]

    @property
    def offset(self) -> int:
        return int(self.layer_caches[1].offset)

    def advance(self, n_tokens: int, fill_val: float = 1.0) -> None:
        n = int(n_tokens)
        if n <= 0:
            return
        self.layer_caches[0][0] = mx.full((1, 2, 4), fill_val, dtype=mx.float32)
        self.layer_caches[0][1] = mx.full((1, 2, 4, 4), fill_val + 0.5, dtype=mx.float32)
        k = mx.full((1, 2, n, 8), fill_val, dtype=mx.float16)
        v = mx.full((1, 2, n, 8), -fill_val, dtype=mx.float16)
        self.layer_caches[1].update_and_fetch(k, v)


class _StubPrefillModel:
    """Lightweight deterministic model recording prefill/decode chunk lengths & advancing cache."""

    config = SimpleNamespace(vocab_size=64)

    def __init__(self, *, tail_absorb: bool = True) -> None:
        self._supports_tail_absorb_last_only = tail_absorb
        self.forward_chunks: List[int] = []
        self.call_chunks: List[int] = []

    def make_cache(self) -> _MiniHybridCache:
        return _MiniHybridCache()

    def embed_tokens(self, ids: mx.array) -> mx.array:
        return mx.zeros((1, int(ids.shape[1]), 16), dtype=mx.float32)

    def forward_hidden(
        self,
        ids: mx.array,
        cache: Optional[_MiniHybridCache] = None,
        variant: str = "auto",
    ) -> mx.array:
        del variant
        seq_len = int(ids.shape[1])
        self.forward_chunks.append(seq_len)
        if cache is not None:
            cache.advance(seq_len)
        return mx.zeros((1, seq_len, 16), dtype=mx.float32)

    def lm_head(self, hidden: mx.array, variant: str = "auto") -> mx.array:
        del variant
        return mx.zeros((1, int(hidden.shape[1]), 64), dtype=mx.float32)

    def __call__(
        self,
        ids: mx.array,
        cache: Optional[_MiniHybridCache] = None,
        last_only: bool = False,
        return_hidden: bool = False,
        capture_snapshots: bool = False,
        variant: str = "auto",
    ) -> Any:
        del last_only, capture_snapshots, variant
        seq_len = int(ids.shape[1])
        self.call_chunks.append(seq_len)
        if cache is not None:
            cache.advance(seq_len)
        logits = mx.zeros((1, 1, 64), dtype=mx.float32)
        if return_hidden:
            return logits, mx.zeros((1, 1, 16), dtype=mx.float32)
        return logits


class _EmptyLayerCache:
    """No-op layer cache whose `.state` is an empty list for stub drafter tests."""

    state: List[mx.array] = []


class _StubMTPDrafter:
    """Minimal drafter stub compatible with `speculative_stream_generate` prefill path."""

    def make_cache(self) -> List[_EmptyLayerCache]:
        return [_EmptyLayerCache()]

    def prefill(
        self,
        target_model: Any,
        chunk: mx.array,
        h_chunk: mx.array,
        mtp_cache: Any,
    ) -> None:
        del target_model, chunk, h_chunk, mtp_cache

    def step_hidden(
        self,
        emb: mx.array,
        h: mx.array,
        mtp_cache: Any,
    ) -> mx.array:
        del emb, mtp_cache
        return h


# ==============================================================================
# 1. Darwin Kernel VM Pressure, Ratio Escalation, & Yellow-Hysteresis Guard
# ==============================================================================


def test_read_darwin_vm_pressure_level_platforms_and_sysctl() -> None:
    """`read_darwin_vm_pressure_level` reads `kern.memorystatus_vm_pressure_level` and fails safe to `1`."""
    # Non-Darwin platform always falls back to 1.
    with mock.patch.object(reclaim_mod.sys, "platform", "linux"):
        assert read_darwin_vm_pressure_level() == 1

    # CDLL load error falls back to 1.
    with (
        mock.patch.object(reclaim_mod.sys, "platform", "darwin"),
        mock.patch.object(reclaim_mod.ctypes, "CDLL", side_effect=OSError("missing libc")),
    ):
        assert read_darwin_vm_pressure_level() == 1

    # Mocked Darwin sysctlbyname returning 1 (normal), 2 (warn), 4 (critical), and -1 (error).
    def _make_fake_libc(rc_val: int, level_val: int) -> Any:
        def _fake_sysctlbyname(
            name: bytes,
            oldp: Any,
            oldlenp: Any,
            newp: Any,
            newlen: int,
        ) -> int:
            assert name == b"kern.memorystatus_vm_pressure_level"
            assert newp is None and newlen == 0
            if rc_val == 0:
                oldp._obj.value = level_val
                oldlenp._obj.value = ctypes.sizeof(ctypes.c_int)
            return rc_val

        return SimpleNamespace(sysctlbyname=_fake_sysctlbyname)

    with mock.patch.object(reclaim_mod.sys, "platform", "darwin"):
        with mock.patch.object(reclaim_mod.ctypes, "CDLL", return_value=_make_fake_libc(0, 1)):
            assert read_darwin_vm_pressure_level() == 1
        with mock.patch.object(reclaim_mod.ctypes, "CDLL", return_value=_make_fake_libc(0, 2)):
            assert read_darwin_vm_pressure_level() == 2
        with mock.patch.object(reclaim_mod.ctypes, "CDLL", return_value=_make_fake_libc(0, 4)):
            assert read_darwin_vm_pressure_level() == 4
        with mock.patch.object(reclaim_mod.ctypes, "CDLL", return_value=_make_fake_libc(-1, 4)):
            assert read_darwin_vm_pressure_level() == 1


def test_vm_pressure_escalation_thresholds_and_footprint_only_hysteresis_guard() -> None:
    """Verify VM pressure ratio gating (`2` @ >=0.70 -> SOFT, `4` @ >=0.75 -> HARD) and Yellow hysteresis guard."""
    budget = MemoryBudget(ceiling_bytes=10 * GIB)  # soft = 8.5 GiB, hard = 9.5 GiB
    footprint = [6_900 * MIB]  # ~6.74 GiB (< 0.70)
    vm_lvl = [1]

    mgr = MemoryPressureManager(
        budget,
        footprint_fn=lambda: footprint[0],
        clear_cache_fn=lambda: None,
        vm_pressure_fn=lambda: vm_lvl[0],
    )

    # Below 70%: even Yellow (2) and Critical (4) stay OK (no false 503s on roomy Macs).
    vm_lvl[0] = 2
    assert mgr.evaluate() == MemoryPressureLevel.OK
    vm_lvl[0] = 4
    assert mgr.evaluate() == MemoryPressureLevel.OK

    # 72% (7.2 GiB): Normal -> OK, Yellow (2) -> SOFT, Critical (4) -> SOFT (< 0.75).
    footprint[0] = int(7.2 * GIB)
    vm_lvl[0] = 1
    assert mgr.evaluate() == MemoryPressureLevel.OK
    vm_lvl[0] = 2
    assert mgr.evaluate() == MemoryPressureLevel.SOFT
    assert mgr.evaluate_footprint_only() == MemoryPressureLevel.OK
    vm_lvl[0] = 4
    assert mgr.evaluate() == MemoryPressureLevel.SOFT
    assert mgr.evaluate_footprint_only() == MemoryPressureLevel.OK

    # 76% (7.6 GiB): Normal -> OK, Yellow (2) -> SOFT, Critical (4) -> HARD (>= 0.75).
    footprint[0] = int(7.6 * GIB)
    vm_lvl[0] = 1
    assert mgr.evaluate() == MemoryPressureLevel.OK
    vm_lvl[0] = 2
    assert mgr.evaluate() == MemoryPressureLevel.SOFT
    vm_lvl[0] = 4
    assert mgr.evaluate() == MemoryPressureLevel.HARD
    assert mgr.evaluate_footprint_only() == MemoryPressureLevel.OK

    # Hard byte threshold (96%) stays HARD even under Yellow (2).
    footprint[0] = int(9.6 * GIB)
    vm_lvl[0] = 2
    assert mgr.evaluate() == MemoryPressureLevel.HARD
    assert mgr.evaluate_footprint_only() == MemoryPressureLevel.HARD

    # Yellow-hysteresis guard during `reclaim()`:
    # Populate 2 hot slots where slot 0 has an unshared checkpoint.
    pool = HotSessionPool(max_slots=3, max_checkpoints=4)
    acq1 = pool.acquire([1, 2, 3, 4], make_cache_fn=_MiniHybridCache)
    acq1.cache.advance(4)
    pool.commit(acq1, [1, 2, 3, 4])
    acq1b = pool.acquire([1, 2, 3, 4, 5, 6], make_cache_fn=_MiniHybridCache)
    acq1b.cache.advance(2)
    pool.commit(acq1b, [1, 2, 3, 4, 5, 6])  # creates unshared checkpoint at 4
    acq2 = pool.acquire([50, 51, 52, 53], make_cache_fn=_MiniHybridCache)
    acq2.cache.advance(4)
    pool.commit(acq2, [50, 51, 52, 53])
    assert pool.stats()["active_slots"] == 2
    assert len(pool._slots[0].checkpoints) == 1

    # Case A: Own footprint is 7.5 GiB (< 8.5 GiB soft), OS is stuck in Yellow (2).
    # Non-destructive stages 0 & 1 run, then `evaluate_footprint_only()` stops BEFORE Stage 2!
    tok_cache = TurnTokenCache()
    tok_cache.put("turn", [1, 2, 3])
    footprint[0] = int(7.5 * GIB)
    vm_lvl[0] = 2
    st_yellow = mgr.reclaim(hot_pool=pool, token_cache=tok_cache, hard=False)
    assert st_yellow.stage_reached == 1
    assert st_yellow.aux_entries_cleared == 1
    assert st_yellow.checkpoints_trimmed == 0
    assert st_yellow.lru_slots_evicted == 0
    assert pool.stats()["active_slots"] == 2
    assert len(pool._slots[0].checkpoints) == 1

    # Case B: Own footprint starts at 9.0 GiB (SOFT), OS is Yellow (2); Stage 2 trims checkpoint
    # and drops footprint to 7.5 GiB (< soft). Even though OS is STILL Yellow (2), reclaim stops
    # at Stage 2 and NEVER evicts LRU sessions in Stage 3!
    footprint[0] = int(9.0 * GIB)
    orig_trim = pool.trim_checkpoints_all

    def _trim_and_drop() -> int:
        n = orig_trim()
        if n > 0:
            footprint[0] = int(7.5 * GIB)
        return n

    pool.trim_checkpoints_all = _trim_and_drop  # type: ignore[method-assign]
    st_stage2 = mgr.reclaim(hot_pool=pool, hard=False)
    assert st_stage2.stage_reached == 2
    assert st_stage2.checkpoints_trimmed == 1
    assert st_stage2.lru_slots_evicted == 0
    assert pool.stats()["active_slots"] == 2


# ==============================================================================
# 2. Tighter `<= 28 GiB` Ceiling, 85% Working-Set Soft Cap, & Compact MLX Limits
# ==============================================================================


def test_compact_ceiling_and_effective_soft_ceiling_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """`<= 28 GiB` uses `RAM - 7 GiB` (floor `8 GiB`); `effective_soft_ceiling_bytes` caps at 85% working set."""
    monkeypatch.delenv("COASTLINE_MEMORY_CEILING_GB", raising=False)

    assert default_memory_ceiling_bytes(24 * GIB) == 17 * GIB
    assert default_memory_ceiling_bytes(16 * GIB) == 9 * GIB
    assert default_memory_ceiling_bytes(28 * GIB) == 21 * GIB
    assert default_memory_ceiling_bytes(12 * GIB) == 8 * GIB  # clamped at floor
    assert default_memory_ceiling_bytes(4 * GIB) == 8 * GIB   # synthetic tiny RAM floor
    assert default_memory_ceiling_bytes(32 * GIB) == 26 * GIB
    assert default_memory_ceiling_bytes(64 * GIB) == 64 * GIB - (64 * GIB * 15) // 100

    # `MemoryBudget.for_host_memory` supports both `ram_gib` and `physical_bytes` + working_set_bytes.
    b24 = MemoryBudget.for_host_memory(ram_gib=24, working_set_bytes=16 * GIB, base_gpu_bytes=0)
    assert b24.ceiling_bytes == 17 * GIB
    assert b24.soft_bytes == int(17 * GIB * 0.85)
    assert b24.effective_soft_ceiling_bytes == int(0.85 * 16 * GIB)
    assert b24.effective_soft_ceiling_bytes < b24.soft_bytes
    # Footprint between 85% ws (13.6 GiB) and 85% ceiling (14.45 GiB) triggers SOFT.
    assert b24.evaluate(14 * GIB, 0) == MemoryPressureLevel.SOFT
    assert b24.evaluate(13 * GIB, 0) == MemoryPressureLevel.OK

    # 64 GB Mac with 48 GiB working set: 85% ws = 40.8 GiB < 85% of 54 GiB (45.9 GiB).
    b64 = MemoryBudget.for_host_memory(
        physical_bytes=64 * GIB,
        working_set_bytes=48 * GIB,
        base_gpu_bytes=12 * GIB,
    )
    assert b64.effective_soft_ceiling_bytes == int(0.85 * 48 * GIB)

    # 48 GB Mac running a 34 GiB model: `base_gpu_bytes + 2 GiB` (36 GiB) prevents thrashing below weights.
    b48 = MemoryBudget.for_host_memory(
        ram_gib=48,
        working_set_bytes=36 * GIB,
        base_gpu_bytes=34 * GIB,
    )
    assert b48.effective_soft_ceiling_bytes == b48.soft_bytes

    # `< 16 GiB` working set or `0` leaves `effective_soft_ceiling_bytes == soft_bytes`.
    b16 = MemoryBudget.for_host_memory(ram_gib=16, working_set_bytes=11 * GIB)
    assert b16.ceiling_bytes == 9 * GIB
    assert b16.effective_soft_ceiling_bytes == b16.soft_bytes

    # `get_metal_working_set_bytes` safely reads `mx.device_info()`.
    fake_mx = SimpleNamespace(device_info=lambda: {"max_recommended_working_set_size": 17 * GIB})
    with mock.patch.object(reclaim_mod, "_get_mx", return_value=fake_mx):
        assert get_metal_working_set_bytes() == 17 * GIB
    with mock.patch.object(reclaim_mod, "_get_mx", side_effect=RuntimeError("no metal")):
        assert get_metal_working_set_bytes() == 0


def test_compact_mac_mlx_cache_limit_and_cb_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compact Macs (`<= 20 GiB` ws) get `128 MiB` cache (Inkling2 keeps `2 GiB`) and `MLX_MAX_MB_PER_BUFFER=512`."""
    monkeypatch.delenv("COASTLINE_MAX_CACHE_GB", raising=False)
    monkeypatch.delenv("COASTLINE_MLX_CB_TUNE", raising=False)
    monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
    monkeypatch.delenv("MLX_METAL_FAST_SYNCH", raising=False)

    assert resolve_mlx_cache_limit_bytes(model_family="qwen4", working_set_bytes=16 * GIB) == 128 * MIB
    assert resolve_mlx_cache_limit_bytes(model_family="loyal", working_set_bytes=20 * GIB) == 128 * MIB
    assert resolve_mlx_cache_limit_bytes(model_family="inkling2", working_set_bytes=16 * GIB) == 2 * GIB
    assert resolve_mlx_cache_limit_bytes(model_family="qwen4", working_set_bytes=24 * GIB) == 256 * MIB
    assert resolve_mlx_cache_limit_bytes(model_family="qwen4", working_set_bytes=36 * GIB) == 512 * MIB
    assert resolve_mlx_cache_limit_bytes(model_family="qwen4", working_set_bytes=64 * GIB) == 1024 * MIB

    # `configure_mlx_cb_env` sets 512 on compact Macs and 4096 on roomy Macs.
    res_compact = configure_mlx_cb_env(working_set_bytes=17 * GIB)
    assert res_compact["MLX_MAX_MB_PER_BUFFER"] == "512"
    assert res_compact["MLX_METAL_FAST_SYNCH"] == "1"

    monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
    monkeypatch.delenv("MLX_METAL_FAST_SYNCH", raising=False)
    res_roomy = configure_mlx_cb_env(working_set_bytes=32 * GIB)
    assert res_roomy["MLX_MAX_MB_PER_BUFFER"] == "4096"
    assert res_roomy["MLX_METAL_FAST_SYNCH"] == "1"

    # Pre-MLX-init path falls back to `physical_memory_bytes()` without importing MLX.
    monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
    with mock.patch.object(reclaim_mod, "physical_memory_bytes", return_value=24 * GIB):
        assert configure_mlx_cb_env()["MLX_MAX_MB_PER_BUFFER"] == "512"
    monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
    with mock.patch.object(reclaim_mod, "physical_memory_bytes", return_value=32 * GIB):
        assert configure_mlx_cb_env()["MLX_MAX_MB_PER_BUFFER"] == "4096"

    # `configure_mlx_memory_limits` applies `128 MiB` and sets `MLX_MAX_MB_PER_BUFFER=512` on compact Macs.
    monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
    with mock.patch("mlx.core.set_cache_limit") as spy_limit:
        applied = configure_mlx_memory_limits(model_family="qwen4", working_set_bytes=16 * GIB)
        assert applied == 128 * MIB
        spy_limit.assert_called_once_with(128 * MIB)
        assert os.environ["MLX_MAX_MB_PER_BUFFER"] == "512"


# ==============================================================================
# 3. Working-Set-Aware Prefill Step Sizing (`resolve_prefill_step_tokens`)
# ==============================================================================


def test_resolve_prefill_step_tokens_tiers_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """`resolve_prefill_step_tokens` scales across working-set tiers and honors env overrides."""
    monkeypatch.delenv("COASTLINE_PREFILL_STEP_TOKENS", raising=False)
    monkeypatch.delenv("COASTLINE_LOW_MEM_PREFILL", raising=False)

    # `< 20 GiB` working set (16-24 GB Macs) -> 256 tokens.
    assert resolve_prefill_step_tokens(is_trellis=True, working_set_bytes=16 * GIB) == 256
    assert resolve_prefill_step_tokens(is_trellis=False, working_set_bytes=19 * GIB) == 256

    # `20 GiB <= ws < 32 GiB` (32-36 GB Macs) -> 1024 default, 512 with COASTLINE_LOW_MEM_PREFILL=1.
    assert resolve_prefill_step_tokens(is_trellis=True, working_set_bytes=21 * GIB) == 1024
    assert resolve_prefill_step_tokens(is_trellis=False, working_set_bytes=24 * GIB) == 1024
    monkeypatch.setenv("COASTLINE_LOW_MEM_PREFILL", "1")
    assert resolve_prefill_step_tokens(is_trellis=True, working_set_bytes=21 * GIB) == 512
    assert resolve_prefill_step_tokens(is_trellis=False, working_set_bytes=24 * GIB) == 512
    monkeypatch.delenv("COASTLINE_LOW_MEM_PREFILL", raising=False)

    # `ws >= 32 GiB` (48 GB+ Macs) -> 1024 for trellis, 2048 for non-trellis.
    assert resolve_prefill_step_tokens(is_trellis=True, working_set_bytes=32 * GIB) == 1024
    assert resolve_prefill_step_tokens(is_trellis=False, working_set_bytes=32 * GIB) == 2048
    assert resolve_prefill_step_tokens(is_trellis=True, working_set_bytes=48 * GIB) == 1024
    assert resolve_prefill_step_tokens(is_trellis=False, working_set_bytes=48 * GIB) == 2048

    # Fallback to `host_ram_gib * 0.67 * GIB` when working_set_bytes is unavailable.
    assert resolve_prefill_step_tokens(is_trellis=True, working_set_bytes=None, host_ram_gib=24.0) == 256
    assert resolve_prefill_step_tokens(is_trellis=True, working_set_bytes=0, host_ram_gib=32.0) == 1024
    assert resolve_prefill_step_tokens(is_trellis=False, working_set_bytes=None, host_ram_gib=64.0) == 2048

    # `COASTLINE_PREFILL_STEP_TOKENS` override clamped cleanly to `[128, 2048]`.
    monkeypatch.setenv("COASTLINE_PREFILL_STEP_TOKENS", "384")
    assert resolve_prefill_step_tokens(working_set_bytes=16 * GIB) == 384
    monkeypatch.setenv("COASTLINE_PREFILL_STEP_TOKENS", "32")
    assert resolve_prefill_step_tokens(working_set_bytes=48 * GIB) == 128
    monkeypatch.setenv("COASTLINE_PREFILL_STEP_TOKENS", "9999")
    assert resolve_prefill_step_tokens(working_set_bytes=16 * GIB) == 2048


# ==============================================================================
# 4. Mid-Prefill Pressure Guard (`check_mid_prefill_pressure`)
# ==============================================================================


def test_check_mid_prefill_pressure_ok_soft_hard_and_error() -> None:
    """`check_mid_prefill_pressure` handles OK no-op, SOFT trim+reclaim, HARD recovery, and persistent HARD abort."""
    budget = MemoryBudget(ceiling_bytes=10 * GIB, retry_after_secs=3)
    footprint = [6 * GIB]
    mgr = MemoryPressureManager(
        budget,
        footprint_fn=lambda: footprint[0],
        clear_cache_fn=lambda: None,
        vm_pressure_fn=lambda: 1,
    )

    # 1. OK -> returns None and leaves extra_checkpoints untouched.
    cps_ok = ["cp0", "cp1", "cp2"]
    assert check_mid_prefill_pressure(mgr, extra_checkpoints=cps_ok) is None
    assert cps_ok == ["cp0", "cp1", "cp2"]

    # 2. SOFT -> trims extra_checkpoints keeping only index 0, calls reclaim(hard=False).
    footprint[0] = int(8.8 * GIB)
    cps_soft = ["cp0", "cp1", "cp2", "cp3"]
    tok_cache = TurnTokenCache()
    tok_cache.put("a", [1, 2])
    st_soft = check_mid_prefill_pressure(mgr, token_cache=tok_cache, extra_checkpoints=cps_soft)
    assert st_soft is not None
    assert cps_soft == ["cp0"]
    assert st_soft.aux_entries_cleared == 1

    # 3. HARD that recovers during hard reclaim -> clears all extra_checkpoints and returns stats.
    footprint[0] = int(9.8 * GIB)
    cps_rec = ["cp0", "cp1"]

    class _DroppingPool:
        def trim_checkpoints_all(self) -> int:
            return 0

        def evict_lru_keeping_mru(self) -> int:
            return 0

        def evict_all(self) -> int:
            footprint[0] = 6 * GIB
            return 1

    st_hard_ok = check_mid_prefill_pressure(
        mgr, hot_pool=_DroppingPool(), extra_checkpoints=cps_rec
    )
    assert st_hard_ok is not None
    assert cps_rec == []
    assert st_hard_ok.all_slots_evicted == 1

    # 4. Persistent HARD after hard reclaim -> raises `MidPrefillMemoryPressureError`.
    footprint[0] = 9_800 * MIB
    cps_abort = ["cp0", "cp1", "cp2"]
    with pytest.raises(MidPrefillMemoryPressureError) as exc_info:
        check_mid_prefill_pressure(mgr, extra_checkpoints=cps_abort)
    assert cps_abort == []
    err = exc_info.value
    assert isinstance(err, MemoryPressureError)
    assert isinstance(err, RuntimeError)
    assert err.level == MemoryPressureLevel.HARD
    assert err.footprint_bytes == 9_800 * MIB
    assert err.retry_after_secs == 3


# ==============================================================================
# 5. HotSessionPool `evict_lru_for_parked_side` & `prune_extra_checkpoints`
# ==============================================================================


def test_hot_session_pool_evict_lru_for_parked_side_protects_mru() -> None:
    """`evict_lru_for_parked_side` trims LRU checkpoints first, evicts older LRU slots, and ALWAYS protects MRU."""
    # Budget 280 MiB:
    # Slot 1 (LRU): 400 tokens + 1 unshared checkpoint -> ~72 + 2.5 + 72 = ~146.5 MiB
    # Slot 2 (MRU): 4096 tokens -> ~72 + 26.2 = ~98.2 MiB
    # Total ~244.7 MiB <= 280 MiB.
    pool = HotSessionPool(max_slots=3, max_checkpoints=4, max_pool_bytes=280 * MIB, kv_quant="tq4")

    p1a = list(range(1, 201))
    acq1a = pool.acquire(p1a, make_cache_fn=_MiniHybridCache)
    acq1a.cache.advance(len(p1a))
    pool.commit(acq1a, p1a)

    p1b = list(range(1, 401))
    acq1b = pool.acquire(p1b, make_cache_fn=_MiniHybridCache)
    acq1b.cache.advance(200)
    pool.commit(acq1b, p1b)  # unshared checkpoint at 200 on Slot 1

    p2 = list(range(10_000, 14_096))  # 4096 tokens (MRU)
    acq2 = pool.acquire(p2, make_cache_fn=_MiniHybridCache)
    acq2.cache.advance(len(p2))
    pool.commit(acq2, p2)

    assert pool.stats()["active_slots"] == 2
    assert len(pool._slots[0].checkpoints) == 1

    # 1. Moderate side incoming estimate (60 MiB): trimming LRU checkpoint suffices -> 0 slots evicted!
    ev0 = pool.evict_lru_for_parked_side(60 * MIB)
    assert ev0 == 0
    assert pool.stats()["active_slots"] == 2
    assert len(pool._slots[0].checkpoints) == 0

    # 2. Larger side estimate (150 MiB): evicts older LRU Slot 1 while keeping MRU Slot 2 alive.
    ev1 = pool.evict_lru_for_parked_side(150 * MIB)
    assert ev1 == 1
    assert pool.stats()["active_slots"] == 1
    assert pool._slots[0].tokens == p2

    # 3. Huge side estimate (500 MiB) with only MRU left -> NEVER evicts the last MRU slot!
    ev2 = pool.evict_lru_for_parked_side(500 * MIB)
    assert ev2 == 0
    assert pool.stats()["active_slots"] == 1
    assert pool._slots[0].tokens == p2

    # 4. End-to-end inside `acquire()` on `parked_side` branch:
    pool2 = HotSessionPool(max_slots=2, max_checkpoints=2, max_pool_bytes=200 * MIB, kv_quant="tq4")
    old_prompt = list(range(1, 2001))
    acq_old = pool2.acquire(old_prompt, make_cache_fn=_MiniHybridCache)
    acq_old.cache.advance(len(old_prompt))
    pool2.commit(acq_old, old_prompt)

    mru_prompt = list(range(50_000, 54_096))  # 4096 tokens
    acq_mru = pool2.acquire(mru_prompt, make_cache_fn=_MiniHybridCache)
    acq_mru.cache.advance(len(mru_prompt))
    pool2.commit(acq_mru, mru_prompt)
    assert pool2.stats()["active_slots"] == 2

    # Disjoint 100-token side call parks AND sheds old LRU slot so pool + side stays under 200 MiB,
    # while keeping the 4096-token MRU slot 100% `hot_live`!
    side_prompt = list(range(90_000, 90_100))
    acq_side = pool2.acquire(side_prompt, make_cache_fn=_MiniHybridCache)
    assert acq_side.parked_side is True
    assert acq_side.match_mode == "parked_side"
    assert pool2.stats()["active_slots"] == 1
    pool2.commit(acq_side, side_prompt)

    acq_next = pool2.acquire(mru_prompt + [777], make_cache_fn=_MiniHybridCache)
    assert acq_next.match_mode == "hot_live"
    assert acq_next.prefix_len == len(mru_prompt)
    pool2.commit(acq_next, mru_prompt + [777], cancelled=True)


def test_prune_extra_checkpoints_preserves_root_and_recent_and_releases_refs() -> None:
    """`prune_extra_checkpoints` bounds list in-place, keeps index 0 + tail, and releases refs immediately."""
    cps: List[Any] = [0, 1, 2, 3, 4, 5]
    dropped = prune_extra_checkpoints(cps, max_keep=4)
    assert dropped == 2
    assert cps == [0, 3, 4, 5]

    # Already within limit -> no-op.
    assert prune_extra_checkpoints(cps, max_keep=4) == 0
    assert cps == [0, 3, 4, 5]

    # `max_keep == 1` keeps root checkpoint 0 only.
    cps1: List[Any] = [10, 20, 30]
    assert prune_extra_checkpoints(cps1, max_keep=1) == 2
    assert cps1 == [10]

    # `max_keep == 0` clears all.
    cps0: List[Any] = [10, 20]
    assert prune_extra_checkpoints(cps0, max_keep=0) == 2
    assert cps0 == []

    # Verify deleted checkpoint objects are immediately dereferenced for GC.
    class _SnapObj:
        pass

    objs = [_SnapObj() for _ in range(5)]
    weak_mid = weakref.ref(objs[1])
    weak_mid2 = weakref.ref(objs[2])
    weak_root = weakref.ref(objs[0])
    weak_last = weakref.ref(objs[4])
    ref_list: List[Any] = list(objs)
    objs.clear()
    assert prune_extra_checkpoints(ref_list, max_keep=3) == 2
    gc.collect()
    assert weak_mid() is None
    assert weak_mid2() is None
    assert weak_root() is not None
    assert weak_last() is not None


# ==============================================================================
# 6. `WarmDiskCache.default_max_pending_bytes` RAM Tiers
# ==============================================================================


def test_warm_disk_cache_default_max_pending_bytes(tmp_path: Path) -> None:
    """`WarmDiskCache.default_max_pending_bytes` scales `128 MiB / 256 MiB / 1 GiB` and honors explicit overrides."""
    assert WarmDiskCache.default_max_pending_bytes(16.0) == 128 * MIB
    assert WarmDiskCache.default_max_pending_bytes(18.0) == 128 * MIB
    assert WarmDiskCache.default_max_pending_bytes(24.0) == 256 * MIB
    assert WarmDiskCache.default_max_pending_bytes(28.0) == 256 * MIB
    assert WarmDiskCache.default_max_pending_bytes(32.0) == 1 * GIB
    assert WarmDiskCache.default_max_pending_bytes(64.0) == 1 * GIB
    assert WarmDiskCache.default_max_pending_bytes(0.0) == 1 * GIB

    with mock.patch.object(WarmDiskCache, "default_max_pending_bytes", return_value=256 * MIB):
        dc_auto = WarmDiskCache(tmp_path / "auto", fingerprint="fp_auto")
        dc_override = WarmDiskCache(
            tmp_path / "explicit",
            fingerprint="fp_explicit",
            max_pending_bytes=64 * MIB,
        )
        try:
            assert dc_auto.max_pending_bytes == 256 * MIB
            assert dc_override.max_pending_bytes == 64 * MIB
        finally:
            dc_auto.close(timeout=5.0)
            dc_override.close(timeout=5.0)


# ==============================================================================
# 7. Sparse QSA & TQ4 Metal PSO Warmup (`warmup_qwen4_sparse_qsa`)
# ==============================================================================


def test_warmup_qwen4_sparse_qsa_env_gate_dispatch_and_error_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `warmup_qwen4_sparse_qsa` env gate, bf16 vs tq4 kernel dispatch, tiny-model skip, and error safety."""
    q4_cfg = SimpleNamespace(
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        rotary_dim=64,
        rope_theta=10_000_000.0,
        rms_norm_eps=1e-6,
    )

    # 1. Disabled via env -> returns 0.0 and `warmup_qwen4_engine` skips it.
    monkeypatch.setenv("COASTLINE_WARMUP_SPARSE_QSA", "0")
    assert warmup_qwen4_sparse_qsa(SimpleNamespace(config=q4_cfg, kv_quant="tq4")) == 0.0
    monkeypatch.delenv("COASTLINE_WARMUP_SPARSE_QSA", raising=False)

    # 2. Non-Qwen4 tiny mock config (`head_dim=16`) -> skips cleanly with 0.0.
    tiny_model = SimpleNamespace(config=SimpleNamespace(head_dim=16), kv_quant="tq4")
    assert warmup_qwen4_sparse_qsa(tiny_model) == 0.0

    # 3. Verify exact kernel dispatch for `bf16` vs `tq4` with mocked kernels (validates shapes & top_blocks != None).
    calls: Dict[str, List[Tuple[int, ...]]] = {
        "pool": [],
        "qnorm": [],
        "select": [],
        "dense_gqa8": [],
        "tq4_attn": [],
        "tq4_mma": [],
    }

    def _fake_pool(raw_keys: mx.array, k_norm_w: mx.array, **kwargs: Any) -> mx.array:
        calls["pool"].append(tuple(int(s) for s in raw_keys.shape))
        return mx.zeros((1, int(raw_keys.shape[1]) // 4, int(raw_keys.shape[2])), dtype=raw_keys.dtype)

    def _fake_qnorm(idx_q_raw: mx.array, q_norm_w: mx.array, offset: int, **kwargs: Any) -> mx.array:
        calls["qnorm"].append(tuple(int(s) for s in idx_q_raw.shape))
        return mx.zeros(idx_q_raw.shape, dtype=idx_q_raw.dtype)

    def _fake_select(idx_q: mx.array, pooled_k: mx.array, offset: int, **kwargs: Any) -> mx.array:
        top_k = int(kwargs.get("top_k", 4))
        assert int(pooled_k.shape[1]) > top_k
        calls["select"].append((int(idx_q.shape[1]), int(pooled_k.shape[1]), top_k))
        return mx.zeros((1, int(idx_q.shape[1]), top_k), dtype=mx.int32)

    def _fake_dense(q: mx.array, k: mx.array, v: mx.array, **kwargs: Any) -> mx.array:
        assert kwargs.get("top_blocks") is not None
        calls["dense_gqa8"].append((int(q.shape[2]), int(k.shape[2]), kwargs.get("tree_mask") is not None))
        return mx.zeros((1, int(q.shape[2]), 16 * 256), dtype=q.dtype)

    def _fake_tq4(q: mx.array, kc: mx.array, ks: mx.array, vc: mx.array, vs: mx.array, **kwargs: Any) -> mx.array:
        assert kwargs.get("top_blocks") is not None
        calls["tq4_attn"].append((int(q.shape[2]), int(kc.shape[2]), kwargs.get("tree_mask") is not None))
        return mx.zeros((1, int(q.shape[2]), 16 * 256), dtype=q.dtype)

    def _fake_tq4_mma(q: mx.array, kc: mx.array, ks: mx.array, vc: mx.array, vs: mx.array, **kwargs: Any) -> mx.array:
        assert kwargs.get("top_blocks") is not None
        calls["tq4_mma"].append((int(q.shape[2]), int(kc.shape[2])))
        return mx.zeros((1, int(q.shape[2]), 16 * 256), dtype=q.dtype)

    with (
        mock.patch("coastline_mlx.qwen4.qsa_kernels.qwen4_qsa_pool_aligned", side_effect=_fake_pool),
        mock.patch("coastline_mlx.qwen4.qsa_kernels.qwen4_qsa_index_query_norm_rope", side_effect=_fake_qnorm),
        mock.patch("coastline_mlx.qwen4.qsa_kernels.qwen4_qsa_indexer_select", side_effect=_fake_select),
        mock.patch("coastline_mlx.qwen4.qsa_kernels.qwen4_qsa_dense_gqa8_attention", side_effect=_fake_dense),
        mock.patch("coastline_mlx.qwen4.tq4.tq4_qsa_attention", side_effect=_fake_tq4),
        mock.patch("coastline_mlx.qwen4.tq4.tq4_qsa_attention_mma", side_effect=_fake_tq4_mma),
        mock.patch.object(session_mod.mx, "eval") as spy_eval,
        mock.patch.object(session_mod, "_clear_mlx_cache") as spy_clear,
    ):
        ms_bf16 = warmup_qwen4_sparse_qsa(SimpleNamespace(config=q4_cfg, kv_quant="bf16"))
        assert ms_bf16 >= 0.0
        assert calls["pool"] == [(1, 32, 128)]
        assert [s[1] for s in calls["qnorm"]] == [1, 8, 16]
        assert calls["select"] == [(1, 8, 4), (8, 8, 4), (16, 8, 4)]
        assert calls["dense_gqa8"] == [(1, 32, False), (8, 32, False), (8, 32, True)]
        assert calls["tq4_attn"] == []
        assert calls["tq4_mma"] == []
        assert spy_eval.call_count == 1
        assert spy_clear.call_count == 1

        for lst in calls.values():
            lst.clear()

        ms_tq4 = warmup_qwen4_sparse_qsa(SimpleNamespace(config=q4_cfg, kv_quant="tq4"))
        assert ms_tq4 >= 0.0
        assert calls["tq4_attn"] == [(1, 32, False), (8, 32, False), (8, 32, True)]
        assert calls["tq4_mma"] == [(16, 32)]
        assert spy_eval.call_count == 2
        assert spy_clear.call_count == 2

    # 4. Kernel error is caught cleanly and returns 0.0 (never breaks boot warmup).
    with mock.patch(
        "coastline_mlx.qwen4.qsa_kernels.qwen4_qsa_pool_aligned",
        side_effect=RuntimeError("synthetic metal failure"),
    ):
        assert warmup_qwen4_sparse_qsa(SimpleNamespace(config=q4_cfg, kv_quant="tq4")) == 0.0

    # 5. `warmup_qwen4_engine` invokes `warmup_qwen4_sparse_qsa` when enabled and skips when disabled.
    stub_model = _StubPrefillModel()
    with mock.patch.object(session_mod, "warmup_qwen4_sparse_qsa", return_value=1.5) as spy_w:
        timings = warmup_qwen4_engine(stub_model, prefill_len=8, decode_steps=1)
        assert set(timings.keys()) == {"prefill_ms", "decode_ms", "dflash_ms", "total_ms"}
        spy_w.assert_called_once_with(stub_model)

    monkeypatch.setenv("COASTLINE_WARMUP_SPARSE_QSA", "0")
    with mock.patch.object(session_mod, "warmup_qwen4_sparse_qsa", return_value=1.5) as spy_w_off:
        warmup_qwen4_engine(stub_model, prefill_len=8, decode_steps=1)
        spy_w_off.assert_not_called()


# ==============================================================================
# 8. `mtp.py` Pre-Chunk Cancel, `mid_prefill_check_cb`, Pruning, & Step Sizing
# ==============================================================================


@pytest.mark.parametrize("tail_absorb", [True, False])
def test_stream_generate_tokens_pre_chunk_cancel_mid_prefill_cb_and_pruning(
    tail_absorb: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`stream_generate_tokens` checks `cancel_event` pre/post-chunk, calls `mid_prefill_check_cb`,
    prunes `extra_checkpoints`, and uses `resolve_prefill_step_tokens` when `prefill_step_size=None`."""
    monkeypatch.delenv("COASTLINE_PREFILL_STEP_TOKENS", raising=False)
    monkeypatch.delenv("COASTLINE_LOW_MEM_PREFILL", raising=False)

    # 1. Pre-cancelled event BEFORE chunk 0 -> 0 forward_hidden calls, 0 yielded steps.
    ev_pre = threading.Event()
    ev_pre.set()
    m_pre = _StubPrefillModel(tail_absorb=tail_absorb)
    st_pre: Dict[str, Any] = {}
    out_pre = list(
        stream_generate_tokens(
            m_pre,
            list(range(64)),
            max_tokens=2,
            prefill_step_size=16,
            cancel_event=ev_pre,
            cache_state_out=st_pre,
        )
    )
    assert out_pre == []
    assert m_pre.forward_chunks == []
    assert m_pre.call_chunks == []
    assert st_pre.get("cancelled") is True

    # 2. Cancel triggered during chunk 1 -> stops before chunk 2, 0 tokens yielded.
    ev_mid = threading.Event()
    m_mid = _StubPrefillModel(tail_absorb=tail_absorb)
    st_mid: Dict[str, Any] = {}
    check_calls = 0

    def _on_prog(done: int, total: int, elapsed: float) -> None:
        del done, total, elapsed
        ev_mid.set()

    def _check_cb_never() -> None:
        nonlocal check_calls
        check_calls += 1

    out_mid = list(
        stream_generate_tokens(
            m_mid,
            list(range(64)),
            max_tokens=2,
            prefill_step_size=16,
            cancel_event=ev_mid,
            prefill_progress_cb=_on_prog,
            mid_prefill_check_cb=_check_cb_never,
            cache_state_out=st_mid,
        )
    )
    assert out_mid == []
    assert len(m_mid.forward_chunks) == 1
    assert check_calls == 0
    assert st_mid.get("cancelled") is True

    # 3. `mid_prefill_check_cb` invoked after every non-final chunk; abort error propagates cleanly.
    m_cb = _StubPrefillModel(tail_absorb=tail_absorb)
    cb_hits: List[int] = []
    out_cb = list(
        stream_generate_tokens(
            m_cb,
            list(range(64)),
            max_tokens=1,
            prefill_step_size=16,
            mid_prefill_check_cb=lambda: cb_hits.append(len(m_cb.forward_chunks)),
        )
    )
    assert len(out_cb) == 1
    expected_non_final = 3 if tail_absorb else 4
    assert len(cb_hits) == expected_non_final

    m_abort = _StubPrefillModel(tail_absorb=tail_absorb)
    abort_hits = 0

    def _abort_on_second() -> None:
        nonlocal abort_hits
        abort_hits += 1
        if abort_hits == 2:
            raise MidPrefillMemoryPressureError(footprint_bytes=16 * GIB, retry_after_secs=2)

    with pytest.raises(MidPrefillMemoryPressureError):
        list(
            stream_generate_tokens(
                m_abort,
                list(range(64)),
                max_tokens=1,
                prefill_step_size=16,
                mid_prefill_check_cb=_abort_on_second,
            )
        )
    assert len(m_abort.forward_chunks) == 2

    # 4. `max_extra_checkpoints` prunes in-flight `extra_checkpoints` keeping root + tail.
    m_cp = _StubPrefillModel(tail_absorb=tail_absorb)
    st_cp: Dict[str, Any] = {}
    out_cp = list(
        stream_generate_tokens(
            m_cp,
            list(range(100)),
            max_tokens=1,
            prefill_step_size=100,
            checkpoint_offsets=[10, 20, 30, 40, 50],
            max_extra_checkpoints=3,
            cache_state_out=st_cp,
        )
    )
    assert len(out_cp) == 1
    kept = st_cp["extra_checkpoints"]
    assert len(kept) == 3
    assert [snap.offset for snap, _ in kept] == [10, 40, 50]

    # 5. Uses `resolve_prefill_step_tokens()` when `prefill_step_size=None` (e.g. 256 on 16 GiB ws).
    m_ws = _StubPrefillModel(tail_absorb=tail_absorb)
    with mock.patch.object(reclaim_mod, "get_metal_working_set_bytes", return_value=16 * GIB):
        steps_ws = list(stream_generate_tokens(m_ws, list(range(600)), max_tokens=1))
    assert len(steps_ws) == 1
    assert m_ws.forward_chunks[:2] == [256, 256]


def test_speculative_stream_generate_pre_chunk_cancel_mid_prefill_cb_and_pruning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`speculative_stream_generate` checks `cancel_event` pre/post-chunk, calls `mid_prefill_check_cb`,
    prunes `extra_checkpoints`, and uses `resolve_prefill_step_tokens` when `prefill_step_size=None`."""
    monkeypatch.delenv("COASTLINE_PREFILL_STEP_TOKENS", raising=False)
    monkeypatch.delenv("COASTLINE_LOW_MEM_PREFILL", raising=False)

    # 1. Pre-cancelled event BEFORE chunk 0 -> 0 forward_hidden calls.
    ev_pre = threading.Event()
    ev_pre.set()
    m_pre = _StubPrefillModel()
    st_pre: Dict[str, Any] = {}
    out_pre = list(
        speculative_stream_generate(
            m_pre,  # type: ignore[arg-type]
            _StubMTPDrafter(),  # type: ignore[arg-type]
            list(range(64)),
            max_tokens=1,
            prefill_step_size=16,
            shortlist_size=0,
            cancel_event=ev_pre,
            cache_state_out=st_pre,
        )
    )
    assert out_pre == []
    assert m_pre.forward_chunks == []
    assert st_pre.get("cancelled") is True

    # 2. Mid-prefill cancel after chunk 1 -> stops before chunk 2, 0 tokens yielded.
    ev_mid = threading.Event()
    m_mid = _StubPrefillModel()
    st_mid: Dict[str, Any] = {}
    mid_cb_hits = 0

    def _spec_prog(done: int, total: int, elapsed: float) -> None:
        del done, total, elapsed
        ev_mid.set()

    def _spec_cb_never() -> None:
        nonlocal mid_cb_hits
        mid_cb_hits += 1

    out_mid = list(
        speculative_stream_generate(
            m_mid,  # type: ignore[arg-type]
            _StubMTPDrafter(),  # type: ignore[arg-type]
            list(range(64)),
            max_tokens=1,
            prefill_step_size=16,
            shortlist_size=0,
            cancel_event=ev_mid,
            prefill_progress_cb=_spec_prog,
            mid_prefill_check_cb=_spec_cb_never,
            cache_state_out=st_mid,
        )
    )
    assert out_mid == []
    assert len(m_mid.forward_chunks) == 1
    assert mid_cb_hits == 0
    assert st_mid.get("cancelled") is True

    # 3. Mid-prefill `mid_prefill_check_cb` called after each non-final chunk (3 times for 4 chunks),
    #    and aborting via `MidPrefillMemoryPressureError` stops prefill immediately.
    m_cb = _StubPrefillModel()
    cb_counts: List[int] = []
    out_cb = list(
        speculative_stream_generate(
            m_cb,  # type: ignore[arg-type]
            _StubMTPDrafter(),  # type: ignore[arg-type]
            list(range(64)),
            max_tokens=1,
            prefill_step_size=16,
            shortlist_size=0,
            mid_prefill_check_cb=lambda: cb_counts.append(len(m_cb.forward_chunks)),
        )
    )
    assert len(out_cb) == 1
    assert cb_counts == [1, 2, 3]

    m_abort = _StubPrefillModel()
    spec_abort_hits = 0

    def _spec_abort_on_second() -> None:
        nonlocal spec_abort_hits
        spec_abort_hits += 1
        if spec_abort_hits == 2:
            raise MidPrefillMemoryPressureError(footprint_bytes=16 * GIB, retry_after_secs=2)

    with pytest.raises(MidPrefillMemoryPressureError):
        list(
            speculative_stream_generate(
                m_abort,  # type: ignore[arg-type]
                _StubMTPDrafter(),  # type: ignore[arg-type]
                list(range(64)),
                max_tokens=1,
                prefill_step_size=16,
                shortlist_size=0,
                mid_prefill_check_cb=_spec_abort_on_second,
            )
        )
    assert len(m_abort.forward_chunks) == 2

    # 4. `max_extra_checkpoints=3` keeps checkpoint 0 + last 2 checkpoints across 5 offsets.
    m_cp = _StubPrefillModel()
    st_cp: Dict[str, Any] = {}
    out_cp = list(
        speculative_stream_generate(
            m_cp,  # type: ignore[arg-type]
            _StubMTPDrafter(),  # type: ignore[arg-type]
            list(range(100)),
            max_tokens=1,
            prefill_step_size=100,
            shortlist_size=0,
            checkpoint_offsets=[10, 20, 30, 40, 50],
            max_extra_checkpoints=3,
            cache_state_out=st_cp,
        )
    )
    assert len(out_cp) == 1
    kept = st_cp["extra_checkpoints"]
    assert len(kept) == 3
    assert [snap.offset for snap, _ in kept] == [10, 40, 50]

    # 5. Uses `resolve_prefill_step_tokens()` when `prefill_step_size=None` (256 on 16 GiB ws).
    m_ws = _StubPrefillModel()
    with mock.patch.object(reclaim_mod, "get_metal_working_set_bytes", return_value=16 * GIB):
        steps_ws = list(
            speculative_stream_generate(
                m_ws,  # type: ignore[arg-type]
                _StubMTPDrafter(),  # type: ignore[arg-type]
                list(range(600)),
                max_tokens=1,
                shortlist_size=0,
            )
        )
    assert len(steps_ws) == 1
    assert m_ws.forward_chunks == [256, 256, 88]
