"""Comprehensive unit & HTTP tests for Wave 4 (`oxil v0.1.8`) memory containment,
active tiered reclaim, HotSessionPool protections, weight digest, TurnTokenCache,
schema-aware tool parsing, API hardening, and DFlash2 presence_penalty forwarding.
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence, Tuple
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from mlx_lm.models.cache import ArraysCache, KVCache

from coastline_mlx import cli as coastline_cli
from coastline_mlx.mtp import StreamStep
from coastline_mlx.qwen4.dflash import CoastlineQwen4DFlashDrafter
from coastline_mlx.qwen4.session import (
    HotSessionPool,
    default_hot_pool_limits,
    estimate_slot_bytes,
    snapshot_qwen4_cache,
)
from coastline_mlx.reclaim import (
    GIB,
    MIB,
    MemoryBudget,
    MemoryPressureLevel,
    MemoryPressureManager,
    configure_mlx_cb_env,
    configure_mlx_memory_limits,
    current_footprint_bytes,
    default_memory_ceiling_bytes,
)
from coastline_mlx.server import (
    AnthropicMessagesRequest,
    ChatCompletionRequest,
    ChatMessage,
    CoastlineEngine,
    CompletionRequest,
    ModelRegistry,
    _anthropic_to_chat_messages,
    _parse_anthropic_thinking,
    create_app,
)
from coastline_mlx.tool_parsing import (
    _coerce_xml_param_value,
    apply_preserve_thinking,
    extract_tool_param_types,
    parse_qwen4_tool_call,
    reorder_consecutive_tool_results,
)
from coastline_mlx.warm_cache import (
    TurnTokenCache,
    WarmDiskCache,
    compute_model_fingerprint,
    compute_weight_digest,
)


# ==============================================================================
# Lightweight Deterministic Mocks (Zero Heavy Weights)
# ==============================================================================


class _MiniHybridCache:
    """Minimal 2-layer hybrid cache (GDN ArraysCache + KVCache) for HotSessionPool tests."""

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


class _RecordingTokenizer:
    """Tokenizer that records `apply_chat_template` calls and supports deterministic BPE-like turns."""

    def __init__(self, *, special_im_start: bool = False) -> None:
        self.chat_template = "mock-jinja"
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.model_max_length = 262_144
        self._special_im_start = special_im_start
        self.all_special_ids = {151644, 151645} if special_im_start else set()
        self.template_calls: List[Tuple[List[Dict[str, Any]], Dict[str, Any]]] = []
        self.encode_calls: List[str] = []
        self.reject_kwargs: set[str] = set()

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        if self._special_im_start:
            if tok_str == "<|im_start|>":
                return 151644
            if tok_str == "<|im_end|>":
                return 151645
        if tok_str == "<think>":
            return 100
        if tok_str == "</think>":
            return 101
        return -1

    def apply_chat_template(self, messages: List[Dict[str, Any]], **kwargs: Any) -> str:
        for bad in self.reject_kwargs:
            if bad in kwargs:
                raise TypeError(f"unexpected keyword argument '{bad}'")
        self.template_calls.append(([dict(m) for m in messages], dict(kwargs)))
        parts: List[str] = []
        for m in messages:
            role = m.get("role", "user")
            rc = m.get("reasoning_content")
            body = m.get("content", "")
            if rc:
                parts.append(f"<|im_start|>{role}\n<think>{rc}</think>{body}<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")
        if kwargs.get("add_generation_prompt", True):
            if kwargs.get("enable_thinking") is False or kwargs.get("reasoning_effort") == "off":
                parts.append("<|im_start|>assistant\n<think></think>")
            else:
                parts.append("<|im_start|>assistant\n<think>")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        self.encode_calls.append(text)
        # Split exact special tokens so turn-split encoding is 100% bit-identical to full encoding.
        out: List[int] = []
        idx = 0
        n = len(text)
        while idx < n:
            if self._special_im_start and text.startswith("<|im_start|>", idx):
                out.append(151644)
                idx += len("<|im_start|>")
            elif self._special_im_start and text.startswith("<|im_end|>", idx):
                out.append(151645)
                idx += len("<|im_end|>")
            else:
                out.append(300 + (ord(text[idx]) % 128))
                idx += 1
        return out

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        pieces = {
            10: "thinking step",
            11: "final answer",
            100: "<think>",
            101: "</think>",
        }
        out: List[str] = []
        for tid in ids:
            i = int(tid)
            if skip_special_tokens and i in (2, 100, 101, 151644, 151645):
                continue
            out.append(pieces.get(i, ""))
        return "".join(out)


class _HardeningTestEngine(CoastlineEngine):
    """Lightweight scripted `CoastlineEngine` for HTTP API, memory pressure, and schema tests."""

    def __init__(
        self,
        *,
        model_id: str = "inductiveML/Coastline-Qwen4-35B",
        max_position_embeddings: int = 262_144,
        scripted_tokens: Sequence[int] = (10, 101, 11, 2),
        memory_manager: Optional[MemoryPressureManager] = None,
        session_pool: Optional[HotSessionPool] = None,
        tokenizer: Optional[_RecordingTokenizer] = None,
        on_step_iter: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.model = SimpleNamespace(
            kv_quant="tq4",
            config=SimpleNamespace(max_position_embeddings=max_position_embeddings),
            make_cache=lambda: _MiniHybridCache(),
        )
        self.drafter = None
        self.speculative_mode = "off"
        self.is_inkling2 = False
        self.is_qwen4 = True
        self.is_loyal = False
        self.is_qwen38 = False
        self.is_dflash = False
        self.is_dspark = False
        self.enable_rad1 = False
        self.tokenizer = tokenizer or _RecordingTokenizer()
        self.eos_token_ids = {2}
        self.model_id = model_id
        self.created_ts = 1700000000
        self.default_max_tokens = 128
        self.default_thinking_budget = None
        self.max_cache_gb = 0.5
        self._active_cancel_event = None
        self._session_index = None
        self._disk_cache = None
        self._session_pool = session_pool
        self._memory_manager = memory_manager or MemoryPressureManager(
            MemoryBudget(ceiling_bytes=64 * GIB),
            footprint_fn=lambda: 1 * GIB,
            clear_cache_fn=lambda: None,
        )
        self._token_cache = TurnTokenCache()
        self._scripted_tokens = list(scripted_tokens)
        self._on_step_iter = on_step_iter
        self.captured_sampling: List[Dict[str, Any]] = []
        self._gpu_lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1)

    def _make_step_iter(
        self,
        prompt_ids: List[int],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        presence_penalty: float,
        acquired: Any,
        state_out: Optional[Dict[str, Any]],
        checkpoint_offsets: Optional[Sequence[int]],
        progress_cb: Optional[Callable[[int, int, float], None]],
    ) -> Any:
        rec = {
            "prompt_len": len(prompt_ids),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": presence_penalty,
        }
        self.captured_sampling.append(rec)
        if self._on_step_iter is not None:
            self._on_step_iter(rec)

        def _gen() -> Generator[StreamStep, None, None]:
            for idx, tok in enumerate(self._scripted_tokens[:max_tokens]):
                yield StreamStep(
                    token=int(tok),
                    prompt_tokens=len(prompt_ids),
                    generation_tokens=idx + 1,
                    prompt_tps=500.0,
                    generation_tps=60.0,
                    peak_memory_gb=1.0,
                )

        return _gen()


# ==============================================================================
# 1. MemoryBudget, MLX Limits, CB Env, & Active 5-Stage Reclaim Ladder
# ==============================================================================


def test_memory_budget_jetsam_ceiling_formula_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """`default_memory_ceiling_bytes` matches `oxil` `RAM - clamp(0.15*RAM, 6G, 16G)` with 8G floor."""
    monkeypatch.delenv("COASTLINE_MEMORY_CEILING_GB", raising=False)
    assert default_memory_ceiling_bytes(12 * GIB) == 8 * GIB  # floor 8 GiB
    assert default_memory_ceiling_bytes(24 * GIB) // GIB == 17  # v0.1.9 <=28 GiB: RAM - 7 GiB
    assert default_memory_ceiling_bytes(32 * GIB) // GIB == 26
    assert default_memory_ceiling_bytes(36 * GIB) // GIB == 30
    assert default_memory_ceiling_bytes(48 * GIB) // GIB == 40
    assert default_memory_ceiling_bytes(64 * GIB) // GIB == 54
    assert default_memory_ceiling_bytes(128 * GIB) // GIB == 112
    assert default_memory_ceiling_bytes(192 * GIB) // GIB == 176
    assert default_memory_ceiling_bytes(512 * GIB) // GIB == 496

    # Env override takes precedence
    monkeypatch.setenv("COASTLINE_MEMORY_CEILING_GB", "20")
    b_override = MemoryBudget.for_host(physical_bytes=64 * GIB)
    assert b_override.ceiling_bytes == 20 * GIB
    assert b_override.soft_threshold == pytest.approx(0.85)
    assert b_override.hard_threshold == pytest.approx(0.95)
    assert b_override.evaluate(16 * GIB, 0) == MemoryPressureLevel.OK
    assert b_override.evaluate(17 * GIB, 0) == MemoryPressureLevel.SOFT
    assert b_override.evaluate(0, 19 * GIB) == MemoryPressureLevel.HARD
    assert b_override.evaluate(16 * GIB, 0, headroom_bytes=2 * GIB) == MemoryPressureLevel.SOFT

    monkeypatch.setenv("COASTLINE_MEMORY_CEILING_GB", "0")
    b_unlim = MemoryBudget.for_host(physical_bytes=64 * GIB)
    assert b_unlim.ceiling_bytes == 0
    assert b_unlim.evaluate(500 * GIB, 500 * GIB) == MemoryPressureLevel.OK

    # `current_footprint_bytes()` uses max(gpu_active, phys_footprint)
    with (
        mock.patch("coastline_mlx.reclaim.current_gpu_active_bytes", return_value=5 * GIB),
        mock.patch("coastline_mlx.reclaim.get_process_phys_footprint_bytes", return_value=7 * GIB),
    ):
        assert current_footprint_bytes() == 7 * GIB


def test_configure_mlx_memory_limits_and_cb_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """`configure_mlx_memory_limits` scales by Metal working set; `configure_mlx_cb_env` never raises OPS cap."""
    monkeypatch.delenv("COASTLINE_MAX_CACHE_GB", raising=False)

    with mock.patch("mlx.core.set_cache_limit") as spy:
        assert configure_mlx_memory_limits(model_family="qwen4", working_set_bytes=16 * GIB) == 128 * MIB
        spy.assert_called_with(128 * MIB)

        assert configure_mlx_memory_limits(model_family="qwen4", working_set_bytes=24 * GIB) == 256 * MIB
        spy.assert_called_with(256 * MIB)

        assert configure_mlx_memory_limits(model_family="loyal", working_set_bytes=36 * GIB) == 512 * MIB
        spy.assert_called_with(512 * MIB)

        assert configure_mlx_memory_limits(model_family="qwen4", working_set_bytes=64 * GIB) == 1024 * MIB
        spy.assert_called_with(1024 * MIB)

        # Inkling2 preserves its existing 2.0 GiB default
        assert configure_mlx_memory_limits(model_family="inkling2", working_set_bytes=36 * GIB) == 2 * GIB
        spy.assert_called_with(2 * GIB)

        # Explicit override wins over scaling
        assert configure_mlx_memory_limits(explicit_cache_gb=1.5, model_family="qwen4", working_set_bytes=64 * GIB) == int(1.5 * GIB)

    # Env override wins when explicit arg is None
    monkeypatch.setenv("COASTLINE_MAX_CACHE_GB", "0.75")
    with mock.patch("mlx.core.set_cache_limit") as spy_env:
        assert configure_mlx_memory_limits(model_family="qwen4", working_set_bytes=64 * GIB) == int(0.75 * GIB)
        spy_env.assert_called_once_with(int(0.75 * GIB))
    monkeypatch.delenv("COASTLINE_MAX_CACHE_GB", raising=False)

    # `configure_mlx_cb_env`: sets MB=4096 and FAST_SYNCH=1 without touching MAX_OPS_PER_BUFFER
    monkeypatch.delenv("COASTLINE_MLX_CB_TUNE", raising=False)
    monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
    monkeypatch.delenv("MLX_METAL_FAST_SYNCH", raising=False)
    monkeypatch.delenv("MLX_MAX_OPS_PER_BUFFER", raising=False)
    res = configure_mlx_cb_env()
    assert res["MLX_MAX_MB_PER_BUFFER"] == "4096"
    assert res["MLX_METAL_FAST_SYNCH"] == "1"
    assert os.environ["MLX_MAX_MB_PER_BUFFER"] == "4096"
    assert os.environ["MLX_METAL_FAST_SYNCH"] == "1"
    assert "MLX_MAX_OPS_PER_BUFFER" not in os.environ

    # Opt-out via COASTLINE_MLX_CB_TUNE=0
    monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
    monkeypatch.delenv("MLX_METAL_FAST_SYNCH", raising=False)
    monkeypatch.setenv("COASTLINE_MLX_CB_TUNE", "0")
    assert configure_mlx_cb_env() == {}
    assert "MLX_MAX_MB_PER_BUFFER" not in os.environ
    assert "MLX_METAL_FAST_SYNCH" not in os.environ


def test_memory_pressure_manager_5_stage_reclaim_ladder() -> None:
    """Reclaim runs stages 0 -> 1 -> 2 -> 3 -> 4 (hard only) in ascending disruption order and stops early."""
    budget = MemoryBudget(ceiling_bytes=10 * GIB)  # soft = 8.5 GiB, hard = 9.5 GiB
    pool = HotSessionPool(max_slots=3, max_checkpoints=4)

    # Populate 2 slots, with checkpoints on slot 1
    acq1 = pool.acquire([1, 2, 3, 4], make_cache_fn=_MiniHybridCache)
    acq1.cache.advance(4)
    pool.commit(acq1, [1, 2, 3, 4])
    acq1b = pool.acquire([1, 2, 3, 4, 5, 6], make_cache_fn=_MiniHybridCache)
    acq1b.cache.advance(2)
    pool.commit(acq1b, [1, 2, 3, 4, 5, 6])  # creates checkpoint at offset 4

    acq2 = pool.acquire([50, 51, 52, 53], make_cache_fn=_MiniHybridCache)
    acq2.cache.advance(4)
    pool.commit(acq2, [50, 51, 52, 53])
    assert pool.stats()["active_slots"] == 2
    assert len(pool._slots[0].checkpoints) == 1

    tok_cache = TurnTokenCache()
    tok_cache.put("hello", [1, 2, 3])
    events: List[str] = []

    class _MockDisk:
        def drain_pending_writes(self, timeout_s: float = 0.5) -> int:
            events.append("drain_disk")
            return 1

    # Dynamic footprint drops as each stage succeeds
    footprint = [9_000 * MIB]  # 8.79 GiB -> SOFT

    def _clear() -> None:
        events.append("clear_cache")

    # Case A: Stage 2 (checkpoint trim) frees enough to drop below soft -> stops before LRU eviction!
    orig_trim = pool.trim_checkpoints_all

    def _trim_and_drop() -> int:
        n = orig_trim()
        events.append(f"trim_cp:{n}")
        if n > 0:
            footprint[0] = 7_000 * MIB  # < 8.5 GiB (OK)
        return n

    pool.trim_checkpoints_all = _trim_and_drop  # type: ignore[method-assign]
    mgr = MemoryPressureManager(budget, footprint_fn=lambda: footprint[0], clear_cache_fn=_clear)
    st = mgr.reclaim(hot_pool=pool, disk_cache=_MockDisk(), token_cache=tok_cache, hard=False)
    assert st.stage_reached == 2
    assert st.drained_disk_writes == 1
    assert st.aux_entries_cleared == 1
    assert st.checkpoints_trimmed == 1
    assert st.lru_slots_evicted == 0
    assert st.all_slots_evicted == 0
    assert pool.stats()["active_slots"] == 2  # BOTH live sessions preserved!
    assert "drain_disk" in events and "trim_cp:1" in events

    # Case B: Soft reclaim (`hard=False`) at 9.57 GiB (> 9.5 GiB HARD) stops at Stage 3 (evicts LRU, keeps MRU!)
    footprint[0] = 9_800 * MIB  # HARD (> 9.5 GiB = 9,728 MiB)
    st_soft = mgr.reclaim(hot_pool=pool, hard=False)
    assert st_soft.lru_slots_evicted == 1
    assert st_soft.all_slots_evicted == 0
    assert pool.stats()["active_slots"] == 1  # MRU slot protected when hard=False!

    # Case C: Hard reclaim (`hard=True`) at 9.57 GiB executes Stage 4 (`evict_all`)!
    st_hard = mgr.reclaim(hot_pool=pool, hard=True)
    assert st_hard.stage_reached == 4
    assert st_hard.all_slots_evicted == 1
    assert pool.stats()["active_slots"] == 0


def test_server_memory_pressure_soft_hard_503_and_health_telemetry() -> None:
    """Soft admits + runs post-turn housekeeping before SSE completion; Hard returns 503 + Retry-After: 2."""
    budget = MemoryBudget(ceiling_bytes=10 * GIB, retry_after_secs=2)
    footprint = [8_800 * MIB]  # Soft (88%)
    housekeeping_order: List[str] = []

    pool = HotSessionPool(max_slots=2, max_checkpoints=4)
    acq1 = pool.acquire([1, 2, 3, 4], make_cache_fn=_MiniHybridCache)
    acq1.cache.advance(4)
    pool.commit(acq1, [1, 2, 3, 4])
    acq2 = pool.acquire([9, 8, 7, 6], make_cache_fn=_MiniHybridCache)
    acq2.cache.advance(4)
    pool.commit(acq2, [9, 8, 7, 6])

    mgr = MemoryPressureManager(
        budget,
        footprint_fn=lambda: footprint[0],
        clear_cache_fn=lambda: housekeeping_order.append("clear_cache"),
    )
    eng = _HardeningTestEngine(memory_manager=mgr, session_pool=pool)
    client = TestClient(create_app(eng))

    try:
        # 1. /health exposes Soft memory pressure telemetry
        h_soft = client.get("/health").json()
        assert h_soft["status"] == "ok"
        assert h_soft["memory_pressure"] == "soft"
        assert h_soft["memory_ceiling_bytes"] == 10 * GIB
        assert h_soft["memory"]["pressure"] == "soft"

        # 2. Soft request is ADMITTED (HTTP 200) and triggers post-turn housekeeping before SSE [DONE]
        saw_done = False
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
        ) as resp:
            assert resp.status_code == 200
            for line in resp.iter_lines():
                if line == "data: [DONE]":
                    # Post-turn housekeeping MUST have run BEFORE [DONE] was yielded!
                    assert mgr.reclaim_runs >= 1
                    assert mgr.reclaim_pending is False
                    saw_done = True
        assert saw_done

        # 3. Hard pressure (>= 95%) that stays Hard after idle sync reclaim -> 503 + Retry-After: 2
        footprint[0] = 9_800 * MIB
        h_hard = client.get("/health").json()
        assert h_hard["status"] == "degraded"
        assert h_hard["memory_pressure"] == "hard"

        r_503 = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "stream": False},
        )
        assert r_503.status_code == 503
        assert r_503.headers.get("retry-after") == "2"
        err_body = r_503.json()
        assert err_body["type"] == "error"
        assert err_body["error"]["type"] == "overloaded_error"
        assert err_body["error"]["code"] == "overloaded"
    finally:
        eng.close()


# ==============================================================================
# 2. HotSessionPool RAM Tiers, Budgeting, Parked Side, Fork Guard & Eviction
# ==============================================================================


def test_hot_session_pool_ram_tiers_budget_parked_side_and_fork_guard(tmp_path: Path) -> None:
    """Verify RAM-tier limits, `evict_for_new_slot`, `parked_side`, `fork_new_slot`, and reclaim methods."""
    assert default_hot_pool_limits(24) == {"max_slots": 1, "max_checkpoints": 3, "max_pool_bytes": 1536 * MIB}
    assert default_hot_pool_limits(32) == {"max_slots": 2, "max_checkpoints": 3, "max_pool_bytes": 2 * GIB}
    assert default_hot_pool_limits(36) == {"max_slots": 2, "max_checkpoints": 3, "max_pool_bytes": 3 * GIB}
    assert default_hot_pool_limits(48) == {"max_slots": 3, "max_checkpoints": 4, "max_pool_bytes": 4 * GIB}
    assert default_hot_pool_limits(64)["max_slots"] == 4
    assert default_hot_pool_limits(64)["max_checkpoints"] == 4
    assert default_hot_pool_limits(64)["max_pool_bytes"] // GIB == 6
    assert default_hot_pool_limits(192)["max_pool_bytes"] // GIB == 19
    assert default_hot_pool_limits(512)["max_pool_bytes"] == 32 * GIB

    # `for_host_memory` wires RAM-tier limits
    pool_24 = HotSessionPool.for_host_memory(ram_gib=24)
    assert pool_24.max_slots == 1
    assert pool_24.max_checkpoints == 3
    assert pool_24.max_pool_bytes == 1536 * MIB

    # `estimate_slot_bytes`: BF16 > TQ4, checkpoints add GDN state overhead
    tq4_est = estimate_slot_bytes(8192, "tq4", 0)
    bf16_est = estimate_slot_bytes(8192, "bf16", 0)
    tq4_cp_est = estimate_slot_bytes(8192, "tq4", 2)
    assert bf16_est > tq4_est > 0
    assert tq4_cp_est > tq4_est

    # `evict_for_new_slot`: byte-budget eviction BEFORE prefill allocates
    # Budget 200 MiB -> holds 1 slot (~72 MiB GDN), 2nd incoming slot (~72+64=136 MiB) forces LRU eviction
    pool_budget = HotSessionPool(max_slots=4, max_checkpoints=2, max_pool_bytes=200 * MIB, kv_quant="tq4")
    acq_a = pool_budget.acquire([10, 11, 12, 13], make_cache_fn=_MiniHybridCache)
    acq_a.cache.advance(4)
    pool_budget.commit(acq_a, [10, 11, 12, 13])
    assert pool_budget.stats()["active_slots"] == 1
    evicted = pool_budget.evict_for_new_slot(incoming_tokens=24_000)
    assert evicted == 1
    assert pool_budget.stats()["active_slots"] == 0

    # `parked_side` guard: short 100-token title call does NOT evict a warm 4096-token session!
    pool_side = HotSessionPool(max_slots=1, max_checkpoints=3)
    long_prompt = list(range(100, 4196))  # 4096 tokens
    acq_long = pool_side.acquire(long_prompt, make_cache_fn=_MiniHybridCache)
    acq_long.cache.advance(len(long_prompt))
    pool_side.commit(acq_long, long_prompt)
    assert pool_side.should_park_side_request(100) is True
    assert pool_side.should_park_side_request(2048) is True  # 2*2048 == 4096 <= 4096
    assert pool_side.should_park_side_request(2049) is False  # > 2048

    title_prompt = list(range(9000, 9100))  # 100 tokens, completely disjoint
    acq_side = pool_side.acquire(title_prompt, make_cache_fn=_MiniHybridCache)
    assert acq_side.parked_side is True
    assert acq_side.match_mode == "parked_side"
    assert acq_side.slot._ephemeral is True
    acq_side.cache.advance(len(title_prompt))
    pool_side.commit(acq_side, title_prompt)

    # Warm 4096-token session is STILL 100% `hot_live`!
    acq_cont = pool_side.acquire(long_prompt + [7777, 7778], make_cache_fn=_MiniHybridCache)
    assert acq_cont.match_mode == "hot_live"
    assert acq_cont.prefix_len == 4096
    pool_side.commit(acq_cont, long_prompt + [7777, 7778], cancelled=True)

    # `fork_new_slot` guard: rewinding > 4096 tokens with SSD prefix forks into new slot, preserving parent!
    disk = WarmDiskCache(tmp_path / "warm", fingerprint="fork_guard_fp", min_tokens=64)
    try:
        pool_fork = HotSessionPool(max_slots=2, max_checkpoints=4, disk_cache=disk)
        assert pool_fork.should_fork_new_slot(10_000, 2_000) is True
        assert pool_fork.should_fork_new_slot(6_000, 2_000) is False  # 4000 <= 4096

        base_prefix = list(range(1, 2001))  # 2000 tokens
        parent_tail = list(range(2001, 7001))  # +5000 tokens -> total 7000
        acq_p1 = pool_fork.acquire(base_prefix, make_cache_fn=_MiniHybridCache)
        acq_p1.cache.advance(len(base_prefix))
        pool_fork.commit(acq_p1, base_prefix)
        disk.flush(timeout=5.0)

        acq_p2 = pool_fork.acquire(base_prefix + parent_tail, make_cache_fn=_MiniHybridCache)
        assert acq_p2.match_mode == "hot_live"
        acq_p2.cache.advance(len(parent_tail))
        pool_fork.commit(acq_p2, base_prefix + parent_tail)
        disk.flush(timeout=5.0)

        # Sub-agent diverges right after token 2000 (would discard 5000 > 4096 tokens of parent!)
        sub_prompt = base_prefix + list(range(90_000, 90_100))
        acq_sub = pool_fork.acquire(sub_prompt, make_cache_fn=_MiniHybridCache)
        assert acq_sub.forked_new_slot is True
        assert acq_sub.match_mode == "disk_warm"
        assert acq_sub.prefix_len == 2000
        acq_sub.cache.advance(100)
        pool_fork.commit(acq_sub, sub_prompt)

        # Parent slot STILL has all 7000 tokens `hot_live`!
        assert pool_fork.stats()["active_slots"] == 2
        acq_parent_next = pool_fork.acquire(base_prefix + parent_tail + [8888], make_cache_fn=_MiniHybridCache)
        assert acq_parent_next.match_mode == "hot_live"
        assert acq_parent_next.prefix_len == 7000
        pool_fork.commit(acq_parent_next, base_prefix + parent_tail + [8888], cancelled=True)
    finally:
        disk.close(timeout=5.0)


# ==============================================================================
# 3. Content-Verified Weight Digest, `drain_pending_writes`, & `TurnTokenCache`
# ==============================================================================


def _write_fake_safetensors(path: Path, header_dict: Dict[str, Any], payload: bytes) -> None:
    hdr_bytes = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + payload)


def test_weight_digest_detects_in_place_edits_and_falls_back_gracefully(tmp_path: Path) -> None:
    """`compute_model_fingerprint` catches silent in-place weight/header/config/engram mutations."""
    # Graceful fallback for non-existent mock paths
    assert compute_weight_digest(tmp_path / "does_not_exist") is None
    mock_model = SimpleNamespace(
        kv_quant="tq4",
        checkpoint_path=str(tmp_path / "does_not_exist"),
    )
    fp_missing = compute_model_fingerprint(mock_model, model_id="m")
    assert len(fp_missing) == 16

    # Real temp checkpoint dir with config, index, safetensors shard, and engram file
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"model_type":"qwen4","bits":2}', encoding="utf-8")
    (ckpt / "model.safetensors.index.json").write_text(
        '{"weight_map":{"a":"shard-0.safetensors","b":"shard-1.safetensors"}}',
        encoding="utf-8",
    )
    _write_fake_safetensors(ckpt / "shard-0.safetensors", {"a": {"dtype": "U32"}}, b"\x01" * 4096)
    _write_fake_safetensors(ckpt / "shard-1.safetensors", {"b": {"dtype": "U32"}}, b"\x02" * 4096)
    engram_file = tmp_path / "engram.safetensors"
    _write_fake_safetensors(engram_file, {"eng": {"dtype": "U8"}}, b"\xAA" * 4096)

    real_model = SimpleNamespace(
        kv_quant="tq4",
        model_dir=str(ckpt),
        engram_table=SimpleNamespace(path=str(engram_file)),
    )
    fp1 = compute_model_fingerprint(real_model, model_id="qwen4")
    assert fp1 == compute_model_fingerprint(real_model, model_id="qwen4")

    # 1. Same-size in-place weight payload mutation -> fingerprint MUST change!
    _write_fake_safetensors(ckpt / "shard-1.safetensors", {"b": {"dtype": "U32"}}, b"\x03" * 4096)
    fp2 = compute_model_fingerprint(real_model, model_id="qwen4")
    assert fp2 != fp1

    # 2. Safetensors JSON header mutation -> fingerprint MUST change!
    _write_fake_safetensors(ckpt / "shard-1.safetensors", {"b": {"dtype": "F16"}}, b"\x03" * 4096)
    fp3 = compute_model_fingerprint(real_model, model_id="qwen4")
    assert fp3 != fp2

    # 3. `config.json` mutation -> fingerprint MUST change!
    (ckpt / "config.json").write_text('{"model_type":"qwen4","bits":3}', encoding="utf-8")
    fp4 = compute_model_fingerprint(real_model, model_id="qwen4")
    assert fp4 != fp3

    # 4. Engram shard mutation -> fingerprint MUST change!
    _write_fake_safetensors(engram_file, {"eng": {"dtype": "U8"}}, b"\xBB" * 4096)
    fp5 = compute_model_fingerprint(real_model, model_id="qwen4")
    assert fp5 != fp4


def test_warm_disk_cache_drain_pending_writes(tmp_path: Path) -> None:
    """`WarmDiskCache.drain_pending_writes` waits cleanly for background writes to finish."""
    disk = WarmDiskCache(tmp_path / "warm", fingerprint="drain_fp", min_tokens=4)
    try:
        cache = _MiniHybridCache()
        cache.advance(8)
        assert disk.save_async([1, 2, 3, 4, 5, 6, 7, 8], cache) is True
        disk.drain_pending_writes(timeout_s=5.0)
        assert disk.stats()["entries"] == 1
        assert disk.stats()["pending_bytes"] == 0
    finally:
        disk.close(timeout=5.0)


def test_turn_token_cache_lru_bounds_and_bit_exact_prompt_encoding() -> None:
    """`TurnTokenCache` reuses unchanged turns with 100% bit-exact output and enforces LRU bounds."""
    tc = TurnTokenCache(max_entries=3, max_total_tokens=10)
    tc.put("t1", [1, 2, 3, 4])
    tc.put("t2", [5, 6, 7, 8])
    assert tc.get("t1") == [1, 2, 3, 4]  # touch t1 -> t2 is now LRU
    # Adding 4 tokens pushes total to 12 > 10 -> evicts LRU ("t2")!
    tc.put("t3", [9, 10, 11, 12])
    assert tc.get("t2") is None
    assert tc.get("t1") == [1, 2, 3, 4]
    assert tc.get("t3") == [9, 10, 11, 12]

    # Tuple keys work cleanly too
    tc_tup = TurnTokenCache()
    assert tc_tup.get_or_encode(("user", "hello"), lambda _k: [42, 43]) == [42, 43]
    assert tc_tup.get(("user", "hello")) == [42, 43]

    # Automatic special-token turn splitting: Turn 2 re-encodes ONLY the new turn!
    tok = _RecordingTokenizer(special_im_start=True)
    tc_chat = TurnTokenCache()
    p1 = "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"
    ids1 = tc_chat.encode_prompt(p1, tok, namespace="q4")
    assert ids1 == tok.encode(p1, add_special_tokens=False)
    tok.encode_calls.clear()

    p2 = (
        "<|im_start|>system\nYou are helpful.<|im_end|>\n"
        "<|im_start|>user\nHi<|im_end|>\n"
        "<|im_start|>assistant\nHello!<|im_end|>\n"
        "<|im_start|>user\nNext?<|im_end|>\n"
        "<|im_start|>assistant\n<think>"
    )
    ids2 = tc_chat.encode_prompt(p2, tok, namespace="q4")
    # Only the 2 new turns (assistant Hello! + user Next?) were tokenized; system, user Hi, and assistant <think> hit cache!
    assert len(tok.encode_calls) == 2
    assert ids2 == tok.encode(p2, add_special_tokens=False)
    assert tc_chat.stats()["hits"] >= 3


# ==============================================================================
# 4. Schema-Aware Python `True`/`False` Coercion & Tool-Result Reordering
# ==============================================================================


def test_python_boolean_coercion_and_schema_protection() -> None:
    """`_coerce_xml_param_value` coerces Python `True`/`False` unless schema is `string` or JSON-quoted."""
    assert _coerce_xml_param_value("True", None) is True
    assert _coerce_xml_param_value("False", None) is False
    assert _coerce_xml_param_value(" True \n", "boolean") is True
    assert _coerce_xml_param_value("True", "string") == "True"
    assert _coerce_xml_param_value("False", "string") == "False"
    assert _coerce_xml_param_value('"True"', None) == "True"
    assert _coerce_xml_param_value('"False"', "boolean") == "False"

    tools = [
        {
            "type": "function",
            "function": {
                "name": "edit_flag",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "old_string": {"type": "string"},
                        "enabled": {"type": "boolean"},
                        "disabled": {"type": "boolean"},
                        "quoted": {"type": "boolean"},
                    },
                },
            },
        }
    ]
    ptypes = extract_tool_param_types(tools)
    body = (
        "\n<function=edit_flag>\n"
        "<parameter=old_string>\nTrue\n</parameter>\n"
        "<parameter=enabled>\nTrue\n</parameter>\n"
        "<parameter=disabled>\nFalse\n</parameter>\n"
        '<parameter=quoted>\n"True"\n</parameter>\n'
        "</function>\n"
    )
    tc = parse_qwen4_tool_call(body, "call_pybool", param_types_by_tool=ptypes)
    assert tc is not None
    assert tc.arguments["old_string"] == "True"
    assert tc.arguments["enabled"] is True
    assert tc.arguments["disabled"] is False
    assert tc.arguments["quoted"] == "True"


def test_reorder_consecutive_tool_results_matches_assistant_order_and_preserves_unmatched() -> None:
    """Consecutive `tool` turns align to preceding assistant `tool_calls` ID order; unmatched keep relative order."""
    msgs = [
        {"role": "user", "content": "Run 3 tools"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "a", "arguments": {}}},
                {"id": "call_2", "type": "function", "function": {"name": "b", "arguments": {}}},
                {"id": "call_3", "type": "function", "function": {"name": "c", "arguments": {}}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_3", "content": "res3"},
        {"role": "tool", "tool_call_id": "orphan_x", "content": "x"},
        {"role": "tool", "tool_call_id": "call_1", "content": "res1"},
        {"role": "tool", "tool_call_id": "orphan_y", "content": "y"},
        {"role": "tool", "tool_call_id": "call_2", "content": "res2"},
        {"role": "user", "content": "Thanks"},
    ]
    reordered = reorder_consecutive_tool_results(msgs)
    tool_run = reordered[2:7]
    assert [m["tool_call_id"] for m in tool_run] == ["call_1", "call_2", "call_3", "orphan_x", "orphan_y"]
    assert [m["content"] for m in tool_run] == ["res1", "res2", "res3", "x", "y"]


# ==============================================================================
# 5. API & Schema Hardening: `/v1/models`, `preserve_thinking`, Nulls, Anthropic, DFlash2
# ==============================================================================


def test_models_list_and_retrieve_endpoints_with_context_window_fields() -> None:
    """`GET /v1/models` exposes context lengths; `GET /v1/models/{id}` handles exact, trailing `/`, `org/id`, and 404."""
    eng = _HardeningTestEngine(model_id="inductiveML/Coastline-Qwen4-35B", max_position_embeddings=1_048_576)
    client = TestClient(create_app(eng))
    try:
        r_list = client.get("/v1/models")
        assert r_list.status_code == 200
        item = r_list.json()["data"][0]
        assert item["id"] == "inductiveML/Coastline-Qwen4-35B"
        assert item["context_length"] == 1_048_576
        assert item["max_model_len"] == 1_048_576
        assert item["context_window"] == 1_048_576

        # Exact ID, trailing slash, basename, and single `org/basename` all return 200
        for path in (
            "/v1/models/inductiveML/Coastline-Qwen4-35B",
            "/v1/models/inductiveML/Coastline-Qwen4-35B/",
            "/v1/models/Coastline-Qwen4-35B",
            "/v1/models/otherOrg/Coastline-Qwen4-35B",
        ):
            r = client.get(path)
            assert r.status_code == 200, f"Expected 200 for {path}, got {r.status_code}"
            assert r.json()["id"] == "inductiveML/Coastline-Qwen4-35B"
            assert r.json()["max_model_len"] == 1_048_576

        # Deep paths and unknown models return 404 structured OpenAI JSON error
        for bad_path in ("/v1/models/a/b/c/Coastline-Qwen4-35B", "/v1/models/unknown-model"):
            r_404 = client.get(bad_path)
            assert r_404.status_code == 404
            err = r_404.json()
            assert err["type"] == "error"
            assert err["error"]["type"] == "not_found_error"
            assert err["error"]["code"] == "model_not_found"
    finally:
        eng.close()


def test_preserve_thinking_direct_stripping_precedence_and_jinja_kwarg_safety() -> None:
    """`preserve_thinking=False` strips reasoning strictly before last user turn without breaking Jinja kwargs."""
    tok = _RecordingTokenizer()
    # Simulate a Jinja template that raises TypeError if `preserve_thinking` is passed as a kwarg!
    tok.reject_kwargs.add("preserve_thinking")
    eng = _HardeningTestEngine(tokenizer=tok)
    client = TestClient(create_app(eng))

    messages = [
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "reasoning_content": "old thought", "content": "Ans 1"},
        {"role": "user", "content": "Turn 2"},
        {"role": "assistant", "reasoning_content": "latest thought", "content": "Ans 2"},
    ]

    try:
        # 1. Default (`preserve_thinking` omitted -> True): keeps both reasoning blocks
        r_def = client.post(
            "/v1/chat/completions",
            json={"messages": messages, "reasoning_effort": "high", "stream": False},
        )
        assert r_def.status_code == 200
        sent_msgs, sent_kw = tok.template_calls[-1]
        assert "preserve_thinking" not in sent_kw
        assert sent_kw.get("reasoning_effort") == "high"
        assert sent_msgs[1].get("reasoning_content") == "old thought"
        assert sent_msgs[3].get("reasoning_content") == "latest thought"

        # 2. `preserve_thinking: False` strips ONLY turns strictly before last user turn AND keeps reasoning_effort!
        r_strip = client.post(
            "/v1/chat/completions",
            json={
                "messages": messages,
                "reasoning_effort": "high",
                "preserve_thinking": False,
                "stream": False,
            },
        )
        assert r_strip.status_code == 200
        sent_msgs2, sent_kw2 = tok.template_calls[-1]
        assert "preserve_thinking" not in sent_kw2
        assert sent_kw2.get("reasoning_effort") == "high"
        assert "reasoning_content" not in sent_msgs2[1]
        assert sent_msgs2[3].get("reasoning_content") == "latest thought"

        # 3. Strict precedence: top-level > chat_template_kwargs > extra_body > extra_body.chat_template_kwargs > True
        req_p1 = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="hi")],
            preserve_thinking=True,
            chat_template_kwargs={"preserve_thinking": False},
            extra_body={"preserve_thinking": False},
        )
        assert req_p1.resolve_preserve_thinking() is True

        req_p2 = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="hi")],
            chat_template_kwargs={"preserve_thinking": False},
            extra_body={"preserve_thinking": True},
        )
        assert req_p2.resolve_preserve_thinking() is False

        req_p3 = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="hi")],
            extra_body={"preserve_thinking": False, "chat_template_kwargs": {"preserve_thinking": True}},
        )
        assert req_p3.resolve_preserve_thinking() is False

        req_p4 = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="hi")],
            extra_body={"chat_template_kwargs": {"preserve_thinking": False}},
        )
        assert req_p4.resolve_preserve_thinking() is False

        # 4. Forwarded on Anthropic `/v1/messages` too!
        r_anth = client.post(
            "/v1/messages",
            json={
                "messages": [
                    {"role": "user", "content": "Turn 1"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "old anthropic thought"},
                            {"type": "text", "text": "Ans 1"},
                        ],
                    },
                    {"role": "user", "content": "Turn 2"},
                ],
                "max_tokens": 32,
                "preserve_thinking": False,
                "stream": False,
            },
        )
        assert r_anth.status_code == 200
        anth_msgs, _ = tok.template_calls[-1]
        assert "reasoning_content" not in anth_msgs[1]
    finally:
        eng.close()


def test_openai_nulls_sentinels_extra_body_reasoning_thinking_and_error_envelopes() -> None:
    """OpenAI schema normalizes nulls, `-1` sentinels, `extra_body`, `reasoning`, `thinking`, and returns JSON 400."""
    tok = _RecordingTokenizer()
    eng = _HardeningTestEngine(tokenizer=tok)
    client = TestClient(create_app(eng))

    try:
        # 1. Nulls & negative sentinels (`top_k: -1 -> 0`, `seed: -1 -> None`, `null` sampling fields)
        r = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": None,
                "stream": None,
                "presence_penalty": None,
                "top_k": -1,
                "seed": -1,
                "reasoning": {"effort": "low"},
            },
        )
        assert r.status_code == 200
        assert eng.captured_sampling[-1]["temperature"] == 0.0
        assert eng.captured_sampling[-1]["top_k"] == 0
        assert eng.captured_sampling[-1]["presence_penalty"] == 0.0
        assert tok.template_calls[-1][1].get("reasoning_effort") == "low"

        # 2. Unflattened `extra_body` + Anthropic-style `thinking` on `/v1/chat/completions`
        r_eb = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "extra_body": {
                    "presence_penalty": 1.25,
                    "thinking": {"type": "enabled", "budget_tokens": 0},
                },
            },
        )
        assert r_eb.status_code == 200
        assert eng.captured_sampling[-1]["presence_penalty"] == pytest.approx(1.25)
        assert tok.template_calls[-1][1].get("enable_thinking") is False
        assert tok.template_calls[-1][1].get("reasoning_effort") == "off"

        # 3. CompletionRequest null/sentinel tolerance
        creq = CompletionRequest(prompt="hi", temperature=None, stream=None, presence_penalty=None, top_k=-1, seed=-1)
        assert creq.temperature == 0.0
        assert creq.stream is False
        assert creq.presence_penalty == 0.0
        assert creq.top_k == 0
        assert creq.seed is None

        # 4. Invalid role, empty messages, and malformed JSON -> HTTP 400 structured OpenAI/Anthropic JSON error!
        r_role = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "bogus", "content": "hi"}]},
        )
        assert r_role.status_code == 400
        assert r_role.json()["type"] == "error"
        assert r_role.json()["error"]["type"] == "invalid_request_error"

        r_empty = client.post("/v1/chat/completions", json={"messages": []})
        assert r_empty.status_code == 400
        assert r_empty.json()["error"]["type"] == "invalid_request_error"

        r_bad_json = client.post(
            "/v1/chat/completions",
            content="{not valid json",
            headers={"Content-Type": "application/json"},
        )
        assert r_bad_json.status_code == 400
        assert r_bad_json.json()["type"] == "error"
        assert r_bad_json.json()["error"]["type"] == "invalid_request_error"
    finally:
        eng.close()


def test_anthropic_messages_edge_cases_budget_zero_effort_tool_reference_signature() -> None:
    """Anthropic `/v1/messages` handles `budget_tokens=0`, `output_config.effort`, `tool_reference`, and `signature`."""
    # 1. Direct helper checks
    assert _parse_anthropic_thinking({"type": "enabled", "budget_tokens": 0}) == (False, "off", None)
    assert _parse_anthropic_thinking({"type": "enabled", "budget_tokens": 512}, {"effort": "low"}) == (True, "low", 512)
    assert _parse_anthropic_thinking(None, {"effort": "max"}) == (True, "max", None)

    converted = _anthropic_to_chat_messages(
        None,
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [
                            {"type": "tool_reference", "tool_name": "ReadFile"},
                            {"type": "text", "text": "Ready"},
                        ],
                    }
                ],
            }
        ],
    )
    assert converted[0].role == "tool"
    assert converted[0].content == "Loaded tool: ReadFile\nReady"

    # 2. End-to-end HTTP checks
    tok = _RecordingTokenizer()
    eng = _HardeningTestEngine(tokenizer=tok, scripted_tokens=[100, 10, 101, 11, 2])
    client = TestClient(create_app(eng))
    try:
        # `budget_tokens: 0` disables thinking (`enable_thinking=False`, `reasoning_effort="off"`)
        r_off = client.post(
            "/v1/messages",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 32,
                "thinking": {"type": "enabled", "budget_tokens": 0},
                "stream": False,
            },
        )
        assert r_off.status_code == 200
        assert tok.template_calls[-1][1].get("enable_thinking") is False
        assert tok.template_calls[-1][1].get("reasoning_effort") == "off"

        # `output_config: {"effort": "low"}` + non-streaming thinking block includes `"signature": ""`
        r_sig = client.post(
            "/v1/messages",
            json={
                "messages": [{"role": "user", "content": "solve"}],
                "max_tokens": 32,
                "output_config": {"effort": "low"},
                "stream": False,
            },
        )
        assert r_sig.status_code == 200
        assert tok.template_calls[-1][1].get("reasoning_effort") == "low"
        blocks = r_sig.json()["content"]
        assert blocks[0] == {"type": "thinking", "thinking": "thinking step", "signature": ""}
        assert blocks[1] == {"type": "text", "text": "final answer"}

        # Invalid Anthropic role -> HTTP 400 structured error envelope
        r_bad_role = client.post(
            "/v1/messages",
            json={"messages": [{"role": "bogus", "content": "hi"}], "max_tokens": 16},
        )
        assert r_bad_role.status_code == 400
        assert r_bad_role.json()["type"] == "error"
        assert r_bad_role.json()["error"]["type"] == "invalid_request_error"
    finally:
        eng.close()


def test_p03_dflash2_forwards_presence_penalty_in_server_and_cli() -> None:
    """P0.3: Both `server.py` and `cli.py` pass `presence_penalty != 0.0` directly to DFlash2 without bypassing."""
    tok = _RecordingTokenizer()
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
    eng.tokenizer = tok
    eng.eos_token_ids = {2}
    eng.model_id = "test-qwen4-dflash"
    eng.created_ts = 1700000000
    eng.default_max_tokens = 32
    eng.default_thinking_budget = None
    eng.max_cache_gb = 0.5
    eng._active_cancel_event = None
    eng._session_index = None
    eng._disk_cache = None
    eng._session_pool = None
    eng._memory_manager = MemoryPressureManager(
        MemoryBudget(ceiling_bytes=64 * GIB),
        footprint_fn=lambda: 1 * GIB,
        clear_cache_fn=lambda: None,
    )
    eng._token_cache = TurnTokenCache()
    eng._gpu_lock = asyncio.Lock()
    eng._executor = ThreadPoolExecutor(max_workers=1)

    server_dflash_calls: List[Dict[str, Any]] = []
    server_standalone_calls: List[Dict[str, Any]] = []

    def _fake_dflash(*_a: Any, **kw: Any):
        server_dflash_calls.append(dict(kw))
        yield StreamStep(11, 4, 1, 100.0, 60.0, 1.0)
        yield StreamStep(2, 4, 2, 100.0, 60.0, 1.0)

    def _fake_standalone(*_a: Any, **kw: Any):
        server_standalone_calls.append(dict(kw))
        yield StreamStep(2, 4, 1, 100.0, 60.0, 1.0)

    try:
        client = TestClient(create_app(eng))
        with (
            mock.patch("coastline_mlx.server.speculative_stream_generate_qwen4_dflash", side_effect=_fake_dflash),
            mock.patch("coastline_mlx.server.stream_generate_tokens", side_effect=_fake_standalone),
        ):
            r = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "presence_penalty": 1.5},
            )
            assert r.status_code == 200
            assert len(server_dflash_calls) == 1
            assert server_dflash_calls[0]["presence_penalty"] == pytest.approx(1.5)
            assert len(server_standalone_calls) == 0
    finally:
        eng.close()

    # CLI `_stream_single_turn` also forwards `presence_penalty` directly to DFlash2
    cli_dflash_calls: List[Dict[str, Any]] = []

    def _fake_cli_dflash(*_a: Any, **kw: Any):
        cli_dflash_calls.append(dict(kw))
        yield StreamStep(11, 4, 1, 100.0, 60.0, 1.0)
        yield StreamStep(2, 4, 2, 100.0, 60.0, 1.0)

    fake_args = SimpleNamespace(
        max_tokens=8,
        temp=0.7,
        top_p=0.95,
        top_k=20,
        presence_penalty=1.5,
        speculative="auto",
        mtp_steps=None,
    )
    with mock.patch("coastline_mlx.cli.speculative_stream_generate_qwen4_dflash", side_effect=_fake_cli_dflash):
        coastline_cli._stream_single_turn(
            SimpleNamespace(kv_quant="tq4"),
            CoastlineQwen4DFlashDrafter.__new__(CoastlineQwen4DFlashDrafter),
            tok,
            {2},
            [1, 2, 3, 4],
            fake_args,
        )
    assert len(cli_dflash_calls) == 1
    assert cli_dflash_calls[0]["presence_penalty"] == pytest.approx(1.5)
