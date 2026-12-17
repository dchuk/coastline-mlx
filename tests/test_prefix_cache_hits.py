"""Unit & FastAPI HTTP/SSE tests for prefix-cache hit reporting, interior checkpoints,
Inkling RAM-cap + SSD persistence, `/v1/prefill`, and `/v1/telemetry` counters.
"""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence, Tuple

import mlx.core as mx
from fastapi.testclient import TestClient
from mlx_lm.models.cache import ArraysCache, KVCache

from coastline_mlx.inkling2.model import CoastlineInkling2Cache, CoastlineInkling2Config
from coastline_mlx.mtp import StreamStep
from coastline_mlx.qwen4.session import (
    HotSessionPool,
    eval_qwen4_cache,
    snapshot_qwen4_cache,
)
from coastline_mlx.server import ChatMessage, CoastlineEngine, create_app
from coastline_mlx.warm_cache import WarmDiskCache


# ==============================================================================
# Lightweight Deterministic Mocks (Fast, Self-Contained, Full Pool & SSD Paths)
# ==============================================================================


class _CharTokenizer:
    """Deterministic 1-char-per-token tokenizer for exact length & prefix testing."""

    bos_token_id = 1
    eos_token_id = 2
    chat_template = None

    def __init__(self) -> None:
        self._pieces = {10: "OK"}

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return -1

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if not text:
            return [20]
        return [100 + (ord(c) % 400) for c in text]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out: List[str] = []
        for i in ids:
            tid = int(i)
            if tid == 2 and skip_special_tokens:
                continue
            out.append(self._pieces.get(tid, f"<{tid}>"))
        return "".join(out)


class _TinyHybridModel:
    """Tiny 2-layer hybrid model (`ArraysCache + KVCache`) compatible with WarmDiskCache & HotSessionPool."""

    kv_quant = "bf16"
    weight_mode = "test"
    exact_fp16 = False

    def __init__(self) -> None:
        self.config = SimpleNamespace(
            hidden_size=4,
            num_hidden_layers=2,
            vocab_size=512,
        )

    @property
    def state(self) -> List[mx.array]:
        return []

    def make_cache(self) -> List[Any]:
        return [ArraysCache(size=2), KVCache()]

    def advance_cache(self, cache: List[Any], n_tokens: int) -> None:
        if n_tokens <= 0:
            return
        gdn, kv = cache[0], cache[1]
        new_off = int(kv.offset) + int(n_tokens)
        gdn[0] = mx.full((1, 2, 4), float(new_off), dtype=mx.float16)
        gdn[1] = mx.full((1, 1, 2, 2), float(new_off), dtype=mx.float32)
        k = mx.full((1, 1, int(n_tokens), 4), float(new_off) * 0.01, dtype=mx.float16)
        v = mx.full((1, 1, int(n_tokens), 4), float(new_off) * 0.01 + 0.5, dtype=mx.float16)
        kv.update_and_fetch(k, v)

    def forward_hidden(self, input_ids: mx.array, cache: Optional[List[Any]] = None) -> mx.array:
        t_len = int(input_ids.shape[-1])
        if cache is not None:
            self.advance_cache(cache, t_len)
        return mx.zeros((1, t_len, 4), dtype=mx.float16)


class _PrefixTestEngine(CoastlineEngine):
    """CoastlineEngine harness exercising real `_generate_sync`, `_prefill_sync`,
    `compute_checkpoint_offsets`, `HotSessionPool`, and `WarmDiskCache`.
    """

    def __init__(
        self,
        *,
        disk_cache: Optional[WarmDiskCache] = None,
        max_slots: int = 2,
        max_checkpoints: int = 6,
        model_id: str = "test-prefix-model",
    ) -> None:
        self.model = _TinyHybridModel()
        self.drafter = None
        self.speculative_mode = "off"
        self.is_inkling2 = False
        self.is_qwen4 = False
        self.is_loyal = False
        self.is_qwen38 = True
        self.is_dflash = False
        self.is_dspark = False
        self.enable_rad1 = False
        self.tokenizer = _CharTokenizer()
        self.eos_token_ids = {2}
        self.model_id = model_id
        self.created_ts = 1700000000
        self.default_max_tokens = 32
        self.default_thinking_budget = None
        self.max_cache_gb = None
        self._active_cancel_event = None
        self._session_index = None
        self._disk_cache = disk_cache
        self._session_pool = HotSessionPool(
            max_slots=max_slots,
            max_checkpoints=max_checkpoints,
            disk_cache=disk_cache,
        )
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
        def _gen() -> Generator[StreamStep, None, None]:
            eff_prefix = int(acquired.prefix_len) if acquired is not None else 0
            cache = acquired.cache if acquired is not None else self.model.make_cache()
            total = len(prompt_ids)
            cp_sorted = sorted(
                {
                    int(off)
                    for off in (checkpoint_offsets or ())
                    if eff_prefix < int(off) < total
                }
            )
            extra_cps: List[Tuple[Any, Optional[Any]]] = []
            pos = eff_prefix
            for cp_off in cp_sorted:
                self.model.advance_cache(cache, cp_off - pos)
                eval_qwen4_cache(cache)
                extra_cps.append((snapshot_qwen4_cache(cache), None))
                pos = cp_off
            if pos < total:
                self.model.advance_cache(cache, total - pos)
                eval_qwen4_cache(cache)
            post_pf_snap = snapshot_qwen4_cache(cache)
            ingested_gen: List[int] = []
            if state_out is not None:
                state_out["ingested_gen_tokens"] = ingested_gen
                state_out["post_prefill_snap"] = post_pf_snap
                state_out["post_prefill_ring_snap"] = None
                state_out["extra_checkpoints"] = extra_cps
            try:
                yield StreamStep(
                    token=10,
                    prompt_tokens=total,
                    generation_tokens=1,
                    prompt_tps=500.0,
                    generation_tps=50.0,
                    peak_memory_gb=0.5,
                )
                if max_tokens <= 1:
                    return
                self.model.advance_cache(cache, 1)
                eval_qwen4_cache(cache)
                ingested_gen.append(10)
                if state_out is not None:
                    state_out["ingested_gen_tokens"] = list(ingested_gen)
                yield StreamStep(
                    token=2,
                    prompt_tokens=total,
                    generation_tokens=2,
                    prompt_tps=500.0,
                    generation_tps=50.0,
                    peak_memory_gb=0.5,
                )
            finally:
                if state_out is not None:
                    state_out["ingested_gen_tokens"] = list(ingested_gen)
                    state_out["post_prefill_snap"] = post_pf_snap
                    state_out["extra_checkpoints"] = list(extra_cps)

        return _gen()


def _parse_openai_sse_usage(resp: Any) -> Dict[str, Any]:
    usage_obj: Dict[str, Any] = {}
    saw_done = False
    for line in resp.iter_lines():
        if not line or not line.startswith("data: "):
            continue
        raw = line[6:]
        if raw == "[DONE]":
            saw_done = True
            break
        ev = json.loads(raw)
        if ev.get("usage"):
            usage_obj = ev["usage"]
    assert saw_done is True
    return usage_obj


# ==============================================================================
# 1. OpenAI Streaming & Non-Streaming `prompt_tokens_details.cached_tokens`
# ==============================================================================


def test_openai_chat_and_completions_usage_cached_tokens_cold_ram_ssd(tmp_path, capsys) -> None:
    """OpenAI non-streaming & streaming responses report exact cached_tokens on cold, RAM, and SSD hits."""
    disk = WarmDiskCache(tmp_path / "warm", fingerprint="openai_usage_fp", min_tokens=64)
    engine = _PrefixTestEngine(disk_cache=disk, max_slots=2, max_checkpoints=6)
    client = TestClient(create_app(engine))

    try:
        sys_prompt = "You are a precise systems engineering assistant. " * 4  # ~196 chars
        turn1_msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "First question about caching."},
        ]

        # 1. Cold miss (non-streaming /v1/chat/completions)
        r1 = client.post(
            "/v1/chat/completions",
            json={"messages": turn1_msgs, "max_tokens": 8, "stream": False},
        )
        assert r1.status_code == 200
        b1 = r1.json()
        p1 = b1["usage"]["prompt_tokens"]
        assert p1 >= 64
        assert b1["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}
        out1 = capsys.readouterr().out
        assert f"[Coastline Server] Prefix cache: MISS 0/{p1} tok (cold prefill)" in out1

        # 2. RAM hit (streaming /v1/chat/completions with include_usage=True)
        turn2_msgs = turn1_msgs + [
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "Second turn question."},
        ]
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "messages": turn2_msgs,
                "max_tokens": 8,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as resp2:
            assert resp2.status_code == 200
            u2 = _parse_openai_sse_usage(resp2)
        p2 = u2["prompt_tokens"]
        assert p2 > p1
        assert u2["prompt_tokens_details"] == {"cached_tokens": p1}
        out2 = capsys.readouterr().out
        assert f"[Coastline Server] Prefix cache: HIT {p1}/{p2} tok (" in out2
        assert "source=ram)" in out2

        # 3. SSD hit (flush SSD, evict RAM via /v1/cache/clear, send Turn 3 non-streaming & streaming)
        disk.flush(timeout=5.0)
        assert client.post("/v1/cache/clear").status_code == 200

        turn3_msgs = turn2_msgs + [
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "Third turn after restart."},
        ]
        r3 = client.post(
            "/v1/chat/completions",
            json={"messages": turn3_msgs, "max_tokens": 8, "stream": False},
        )
        assert r3.status_code == 200
        b3 = r3.json()
        p3 = b3["usage"]["prompt_tokens"]
        assert p3 > p2
        assert b3["usage"]["prompt_tokens_details"] == {"cached_tokens": p2}
        out3 = capsys.readouterr().out
        assert f"[Coastline Server] Prefix cache: HIT {p2}/{p3} tok (" in out3
        assert "source=ssd)" in out3

        # Streaming SSD hit check
        disk.flush(timeout=5.0)
        assert client.post("/v1/cache/clear").status_code == 200
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "messages": turn3_msgs,
                "max_tokens": 8,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as resp3s:
            assert resp3s.status_code == 200
            u3s = _parse_openai_sse_usage(resp3s)
        assert u3s["prompt_tokens_details"] == {"cached_tokens": p2}

        # 4. Raw /v1/completions also reports prompt_tokens_details.cached_tokens
        base_prompt = "Shared raw completion prefix context. " * 4
        rc1 = client.post(
            "/v1/completions",
            json={"prompt": base_prompt, "max_tokens": 6, "stream": False},
        )
        assert rc1.status_code == 200
        assert rc1.json()["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}

        with client.stream(
            "POST",
            "/v1/completions",
            json={
                "prompt": base_prompt + "extra continuation.",
                "max_tokens": 6,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as rcs:
            assert rcs.status_code == 200
            ucs = _parse_openai_sse_usage(rcs)
        assert ucs["prompt_tokens_details"]["cached_tokens"] == len(base_prompt)
    finally:
        engine.close()


# ==============================================================================
# 2. Anthropic `/v1/messages` `cache_read_input_tokens` Reporting
# ==============================================================================


def test_anthropic_messages_cache_read_input_tokens_non_streaming_and_streaming(tmp_path) -> None:
    """Anthropic `/v1/messages` reports cache_read_input_tokens and uncached input_tokens cleanly."""
    disk = WarmDiskCache(tmp_path / "warm", fingerprint="anthropic_cache_fp", min_tokens=64)
    engine = _PrefixTestEngine(disk_cache=disk, max_slots=2, max_checkpoints=6)
    client = TestClient(create_app(engine))

    try:
        sys_txt = "You are a reliable Anthropic-compatible coding agent. " * 4

        # 1. Cold miss (non-streaming)
        m1 = [{"role": "user", "content": "Inspect the build script."}]
        r1 = client.post(
            "/v1/messages",
            json={"system": sys_txt, "messages": m1, "max_tokens": 16, "stream": False},
        )
        assert r1.status_code == 200
        u1 = r1.json()["usage"]
        p1 = u1["input_tokens"]
        assert p1 >= 64
        assert u1["cache_read_input_tokens"] == 0

        # 2. RAM hit (non-streaming)
        m2 = m1 + [
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "Now summarize the findings."},
        ]
        r2 = client.post(
            "/v1/messages",
            json={"system": sys_txt, "messages": m2, "max_tokens": 16, "stream": False},
        )
        assert r2.status_code == 200
        u2 = r2.json()["usage"]
        assert u2["cache_read_input_tokens"] == p1
        assert u2["input_tokens"] > 0
        p2 = u2["input_tokens"] + u2["cache_read_input_tokens"]
        assert p2 > p1

        # 3. SSD hit (streaming SSE message_start event)
        disk.flush(timeout=5.0)
        assert client.post("/v1/cache/clear").status_code == 200
        m3 = m2 + [
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "List next steps."},
        ]
        msg_start_usage: Optional[Dict[str, Any]] = None
        with client.stream(
            "POST",
            "/v1/messages",
            json={"system": sys_txt, "messages": m3, "max_tokens": 16, "stream": True},
        ) as resp3:
            assert resp3.status_code == 200
            cur_evt = ""
            for line in resp3.iter_lines():
                if not line:
                    continue
                if line.startswith("event: "):
                    cur_evt = line[7:].strip()
                elif line.startswith("data: ") and cur_evt == "message_start":
                    msg_start_usage = json.loads(line[6:])["message"]["usage"]
        assert msg_start_usage is not None
        assert msg_start_usage["cache_read_input_tokens"] == p2
        assert msg_start_usage["input_tokens"] > 0
        assert msg_start_usage["input_tokens"] + msg_start_usage["cache_read_input_tokens"] > p2
    finally:
        engine.close()


# ==============================================================================
# 3. Coarse Interior Checkpoint Rescue & Dynamic System Footer Splitting
# ==============================================================================


def test_interior_checkpoint_rescue_on_5000_token_prompt_tail_change(tmp_path) -> None:
    """A 5,000-token prompt whose tail changes at token 4,300 hits the 4,096 checkpoint on RAM & SSD."""
    disk = WarmDiskCache(tmp_path / "warm", fingerprint="interior_5k_fp", min_tokens=64)
    engine = _PrefixTestEngine(disk_cache=disk, max_slots=2, max_checkpoints=6)
    client = TestClient(create_app(engine))

    try:
        # Verify compute_checkpoint_offsets places 2048/4096/6144 coarse interior checkpoints
        assert engine.compute_checkpoint_offsets(list(range(5000))) == [2048, 4096]
        assert engine.compute_checkpoint_offsets(list(range(7057))) == [2048, 4096, 6144]

        # Build exact 5,000-token prompt ("user: " = 6 chars, "\nassistant:" = 11 chars -> body = 4983 chars)
        # First 4,300 tokens (6 + 4294) are identical; tokens 4,300..4,988 diverge completely!
        static_prefix = ("static_system_rules_and_tools_doc_" * 140)[:4294]
        tail_len = 4983 - len(static_prefix)
        body_a = static_prefix + ("A" * tail_len)
        body_b = static_prefix + ("B" * tail_len)
        body_c = static_prefix + ("C" * tail_len)

        # Turn 1: cold prefill of Prompt A (5,000 tokens)
        ra = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": body_a}], "max_tokens": 4, "stream": False},
        )
        assert ra.status_code == 200
        assert ra.json()["usage"]["prompt_tokens"] == 5000
        assert ra.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 0

        # Prompt B diverges at token 4,300 -> rescues 4,096 tokens via RAM checkpoint_rewind!
        rb = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": body_b}], "max_tokens": 4, "stream": False},
        )
        assert rb.status_code == 200
        assert rb.json()["usage"]["prompt_tokens"] == 5000
        assert rb.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 4096

        # Evict RAM -> Prompt C diverges at token 4,300 -> rescues 4,096 tokens via SSD Warm Start!
        disk.flush(timeout=5.0)
        assert client.post("/v1/cache/clear").status_code == 200
        rc = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": body_c}], "max_tokens": 4, "stream": False},
        )
        assert rc.status_code == 200
        assert rc.json()["usage"]["prompt_tokens"] == 5000
        assert rc.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 4096

        # Dynamic footer marker inside a long system prompt gets a targeted pre-marker checkpoint
        sys_static = ("Static tools, skills, and project guidelines. " * 70)  # ~3,220 chars
        sys_dyn_1 = "\nCurrent date: 2026-12-16 10:00:00\n<other_agents>agent-1</other_agents>"
        sys_dyn_2 = "\nCurrent date: 2026-12-16 10:05:00\n<other_agents>agent-2,agent-3</other_agents>"
        dyn_msgs_1 = [
            ChatMessage(role="system", content=sys_static + sys_dyn_1),
            ChatMessage(role="user", content="Hello"),
        ]
        dyn_ids_1 = engine.encode_prompt(engine.format_chat_prompt(dyn_msgs_1))
        dyn_cps = engine.compute_checkpoint_offsets(dyn_ids_1, messages=dyn_msgs_1)
        expected_marker_off = len("system: " + sys_static)
        assert 2048 in dyn_cps
        assert expected_marker_off in dyn_cps

        # End-to-end dynamic-footer rescue: changing timestamp + other_agents hits pre-marker checkpoint!
        r_dyn1 = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": sys_static + sys_dyn_1},
                    {"role": "user", "content": "Hello"},
                ],
                "max_tokens": 4,
                "stream": False,
            },
        )
        assert r_dyn1.status_code == 200
        r_dyn2 = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "system", "content": sys_static + sys_dyn_2},
                    {"role": "user", "content": "Different prompt"},
                ],
                "max_tokens": 4,
                "stream": False,
            },
        )
        assert r_dyn2.status_code == 200
        assert r_dyn2.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == expected_marker_off
    finally:
        engine.close()


# ==============================================================================
# 4. Inkling `max_checkpoints=2` RAM Cap + Evicted Interior SSD Persistence
# ==============================================================================


def test_inkling_max_checkpoints_2_ram_cap_honored_while_interior_checkpoints_persist_to_ssd(
    tmp_path,
) -> None:
    """Inkling RAM stays strictly capped at 2 checkpoints while evicted interior checkpoints (4096, 6144)
    persist to WarmDiskCache so tail-diverging prompts still hit 6144/4096 from SSD."""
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
    disk = WarmDiskCache(tmp_path / "warm", fingerprint="inkling_interior_ssd_fp", min_tokens=64)
    pool = HotSessionPool(max_slots=2, max_checkpoints=2, disk_cache=disk)

    def _advance_inkling(cache: CoastlineInkling2Cache, n: int) -> None:
        for kv in cache.kv:
            k = mx.ones((n, kv.n_kv, kv.head_dim), dtype=mx.float16)
            v = mx.ones((n, kv.n_kv, kv.head_dim), dtype=mx.float16)
            kv.append(k, v)
        mx.eval(*cache.state)

    # Simulate a 7,057-token Pi Kit prompt + 3 generated tokens (total 7,060)
    prompt_a = [10 + (i % 200) for i in range(7057)]
    full_a = prompt_a + [201, 202, 203]

    acq1 = pool.acquire(prompt_a, make_cache_fn=lambda: CoastlineInkling2Cache(cfg))
    assert acq1.match_mode == "cold"

    _advance_inkling(acq1.cache, 2048)
    cp2048 = snapshot_qwen4_cache(acq1.cache)
    _advance_inkling(acq1.cache, 2048)
    cp4096 = snapshot_qwen4_cache(acq1.cache)
    _advance_inkling(acq1.cache, 2048)
    cp6144 = snapshot_qwen4_cache(acq1.cache)
    _advance_inkling(acq1.cache, 806)
    cp6950 = snapshot_qwen4_cache(acq1.cache)
    _advance_inkling(acq1.cache, 107)
    post_pf = snapshot_qwen4_cache(acq1.cache)
    assert post_pf.offset == 7057
    _advance_inkling(acq1.cache, 3)

    pool.commit(
        acq1,
        full_a,
        post_prefill_snap=post_pf,
        extra_checkpoints=[(cp2048, None), (cp4096, None), (cp6144, None), (cp6950, None)],
    )

    # 1. RAM cap MUST stay strictly capped at 2 checkpoints: earliest root (2048) + latest (7057)
    kept_offsets = [cp.offset for cp in acq1.slot.checkpoints]
    assert kept_offsets == [2048, 7057]
    single_bytes = cp2048.approx_bytes
    assert single_bytes > 0
    assert sum(cp.cache_snap.approx_bytes for cp in acq1.slot.checkpoints) <= 2 * single_bytes

    # 2. New session diverging at token 6,600 (BEFORE disk.flush() — verifies zero async write race!)
    # RAM only has 2048, while SSD has evicted interior checkpoint 6144 -> SSD wins!
    prompt_div_6600 = prompt_a[:6600] + [250] * (7057 - 6600)
    acq2 = pool.acquire(prompt_div_6600, make_cache_fn=lambda: CoastlineInkling2Cache(cfg))
    assert acq2.match_mode == "disk_warm"
    assert acq2.prefix_len == 6144
    assert acq2.cache.offset == 6144
    pool.commit(acq2, prompt_div_6600[:6144], cancelled=True)

    # 3. After flush, new session diverging at token 4,300 hits evicted interior checkpoint 4096 on SSD!
    disk.flush(timeout=5.0)
    prompt_div_4300 = prompt_a[:4300] + [251] * (7057 - 4300)
    acq3 = pool.acquire(prompt_div_4300, make_cache_fn=lambda: CoastlineInkling2Cache(cfg))
    assert acq3.match_mode == "disk_warm"
    assert acq3.prefix_len == 4096
    assert acq3.cache.offset == 4096
    pool.commit(acq3, prompt_div_4300[:4096], cancelled=True)

    # RAM checkpoint cap remains strictly <= 2 across all resident slots
    for slot in pool._slots:
        assert len(slot.checkpoints) <= 2


# ==============================================================================
# 5. `/v1/telemetry` Cumulative Counters & `/v1/prefill` Response Fields
# ==============================================================================


def test_telemetry_and_prefill_endpoint_counters_and_fields(tmp_path, capsys) -> None:
    """/v1/prefill reports cached_tokens, prefilled_tokens, source, elapsed_ms and updates /v1/telemetry."""
    disk = WarmDiskCache(tmp_path / "warm", fingerprint="telemetry_prefill_fp", min_tokens=64)
    engine = _PrefixTestEngine(disk_cache=disk, max_slots=2, max_checkpoints=6)
    client = TestClient(create_app(engine))

    try:
        # Initial telemetry starts at zero
        tel0 = client.get("/v1/telemetry").json()
        assert tel0["prefix_cache_hits"] == 0
        assert tel0["prefix_cache_misses"] == 0
        assert tel0["prefix_tokens_saved"] == 0
        assert tel0["prefix_ram_hits"] == 0
        assert tel0["prefix_ssd_hits"] == 0
        assert tel0["prefix_cache"] == {
            "prefix_cache_hits": 0,
            "prefix_cache_misses": 0,
            "prefix_tokens_saved": 0,
            "prefix_ram_hits": 0,
            "prefix_ssd_hits": 0,
            "hit_rate": 0.0,
        }

        msgs = [
            {"role": "system", "content": "Shared system context for telemetry verification. " * 4},
            {"role": "user", "content": "Confirm prefill cache status."},
        ]

        # 1. Cold /v1/prefill -> source="cold", elapsed_ms >= 0, misses=1
        r_pf1 = client.post("/v1/prefill", json={"messages": msgs, "complete": True})
        assert r_pf1.status_code == 200
        pf1 = r_pf1.json()
        p_len = pf1["prompt_tokens"]
        assert p_len >= 64
        assert pf1["status"] == "ok"
        assert pf1["cached_tokens"] == 0
        assert pf1["prefilled_tokens"] == p_len - 1
        assert pf1["source"] == "cold"
        assert isinstance(pf1["elapsed_ms"], float) and pf1["elapsed_ms"] >= 0.0

        out_pf1 = capsys.readouterr().out
        assert f"[Coastline Server] Prefix cache: MISS 0/{p_len} tok (cold prefill)" in out_pf1

        tel1 = client.get("/v1/telemetry").json()
        assert tel1["prefix_cache_misses"] == 1
        assert tel1["prefix_cache_hits"] == 0
        assert tel1["prefix_tokens_saved"] == 0

        # 2. Follow-up /v1/chat/completions -> RAM hit of (p_len - 1) tokens!
        r_chat = client.post(
            "/v1/chat/completions",
            json={"messages": msgs, "max_tokens": 6, "stream": False},
        )
        assert r_chat.status_code == 200
        assert r_chat.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == p_len - 1

        out_chat = capsys.readouterr().out
        assert f"[Coastline Server] Prefix cache: HIT {p_len - 1}/{p_len} tok (" in out_chat
        assert "source=ram)" in out_chat

        tel2 = client.get("/v1/telemetry").json()
        assert tel2["prefix_cache_hits"] == 1
        assert tel2["prefix_cache_misses"] == 1
        assert tel2["prefix_ram_hits"] == 1
        assert tel2["prefix_ssd_hits"] == 0
        assert tel2["prefix_tokens_saved"] == p_len - 1
        assert tel2["prefix_cache"]["hit_rate"] == 0.5

        # 3. Flush SSD, clear RAM, repeat /v1/prefill -> SSD hit of (p_len - 1) tokens!
        disk.flush(timeout=5.0)
        assert client.post("/v1/cache/clear").status_code == 200

        r_pf2 = client.post("/v1/prefill", json={"messages": msgs, "complete": True})
        assert r_pf2.status_code == 200
        pf2 = r_pf2.json()
        assert pf2["cached_tokens"] == p_len - 1
        assert pf2["prefilled_tokens"] == 0
        assert pf2["source"] == "ssd"
        assert isinstance(pf2["elapsed_ms"], float) and pf2["elapsed_ms"] >= 0.0

        out_pf2 = capsys.readouterr().out
        assert f"[Coastline Server] Prefix cache: HIT {p_len - 1}/{p_len} tok (" in out_pf2
        assert "source=ssd)" in out_pf2

        tel3 = client.get("/v1/telemetry").json()
        assert tel3["prefix_cache_hits"] == 2
        assert tel3["prefix_cache_misses"] == 1
        assert tel3["prefix_ram_hits"] == 1
        assert tel3["prefix_ssd_hits"] == 1
        assert tel3["prefix_tokens_saved"] == 2 * (p_len - 1)
        assert tel3["prefix_cache"]["prefix_cache_hits"] == 2
        assert tel3["prefix_cache"]["prefix_ssd_hits"] == 1
        assert tel3["prefix_cache"]["prefix_tokens_saved"] == 2 * (p_len - 1)
    finally:
        engine.close()
