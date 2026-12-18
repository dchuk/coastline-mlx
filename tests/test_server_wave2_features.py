"""Unit & FastAPI HTTP/SSE tests for Wave 2 server resilience, security, thinking wrap-up,
Anthropic Messages compatibility, ModelRegistry hot-swap, turn-boundary checkpoints, & CLI flags.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence, Tuple

import pytest
from fastapi.testclient import TestClient

from coastline_mlx.cli import (
    _maybe_apply_inkling_cb_boost,
    build_parser,
    expand_model_shortcut,
    parse_models_spec,
)
from coastline_mlx.hub import (
    DEFAULT_INKLING2_MODEL_ID,
    DEFAULT_LOYAL_MODEL_ID,
    DEFAULT_QWEN4_MODEL_ID,
)
from coastline_mlx.mtp import StreamStep
from coastline_mlx.server import (
    ChatMessage,
    CoastlineEngine,
    ModelRegistry,
    _iter_sse_with_keepalive,
    create_app,
    find_turn_boundary_checkpoints,
)
from coastline_mlx.warm_cache import get_macos_memory_stats


# ==============================================================================
# Lightweight Deterministic Mocks (Zero Heavy Weights / Zero Flakiness)
# ==============================================================================


class _MockTokenizer:
    """Deterministic tokenizer with optional special tokens & clean round-trip encoding."""

    def __init__(
        self,
        pieces: Dict[int, str],
        specials: Optional[Dict[str, int]] = None,
        *,
        chat_template: Optional[str] = None,
    ) -> None:
        self._pieces = dict(pieces)
        self._specials = dict(specials or {})
        self._special_ids = set(self._specials.values())
        self.chat_template = chat_template
        self.bos_token_id = 1
        self.eos_token_id = 2

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return self._specials.get(tok_str, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if text == "\n" and 90 in self._pieces and self._pieces[90] == "\n":
            return [90]
        if text == "\n\n" and 91 in self._pieces and self._pieces[91] == "\n\n":
            return [91]
        if not text:
            return [10]
        return [300 + (ord(c) % 100) for c in text]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out: List[str] = []
        for i in ids:
            tid = int(i)
            if skip_special_tokens and tid in self._special_ids:
                continue
            out.append(self._pieces.get(tid, ""))
        return "".join(out)


class _Wave2ScriptedEngine(CoastlineEngine):
    """Thread-safe scripted CoastlineEngine exercising real `_generate_sync`, parsers, wrap-up, and cancel."""

    def __init__(
        self,
        tokenizer: Any,
        token_fn: Callable[[List[int], int, Optional[Callable[[int, int, float], None]]], Generator[int, None, None]],
        *,
        model_id: str = "test-wave2-model",
        is_inkling2: bool = False,
        default_thinking_budget: Optional[int] = None,
        session_pool: Any = None,
    ) -> None:
        self.model = SimpleNamespace(kv_quant="bf16", make_cache=lambda: SimpleNamespace(offset=0))
        self.drafter = None
        self.speculative_mode = "off"
        self.is_inkling2 = is_inkling2
        self.is_qwen4 = not is_inkling2
        self.is_loyal = False
        self.is_qwen38 = False
        self.is_dflash = False
        self.is_dspark = False
        self.enable_rad1 = False
        self.tokenizer = tokenizer
        self.eos_token_ids = {2}
        self.model_id = model_id
        self.created_ts = 1700000000
        self.default_max_tokens = 128
        self.default_thinking_budget = default_thinking_budget
        self.max_cache_gb = None
        self._active_cancel_event = None
        self._session_index = None
        self._disk_cache = None
        self._session_pool = session_pool
        self._token_fn = token_fn
        self.calls: List[Tuple[List[int], int]] = []
        self.closed = False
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
        self.calls.append((list(prompt_ids), int(max_tokens)))

        def _gen() -> Generator[StreamStep, None, None]:
            emitted: List[int] = []
            for idx, tok in enumerate(self._token_fn(list(prompt_ids), int(max_tokens), progress_cb)):
                if idx >= int(max_tokens):
                    break
                emitted.append(int(tok))
                if state_out is not None:
                    state_out["ingested_gen_tokens"] = list(emitted)
                yield StreamStep(
                    token=int(tok),
                    prompt_tokens=len(prompt_ids),
                    generation_tokens=idx + 1,
                    prompt_tps=250.0,
                    generation_tps=42.0,
                    peak_memory_gb=1.0,
                )

        return _gen()

    def close(self) -> None:
        self.closed = True
        super().close()


def _make_simple_engine(text: str = "Hello world!", model_id: str = "test-model") -> _Wave2ScriptedEngine:
    tok = _MockTokenizer(
        pieces={10: text},
        specials={"<think>": 100, "</think>": 101, "<tool_call>": 102, "</tool_call>": 103},
    )

    def _tok_fn(_pids: List[int], _max_t: int, _cb: Any):
        yield 10
        yield 2

    return _Wave2ScriptedEngine(tok, _tok_fn, model_id=model_id)


# ==============================================================================
# 1. Localhost Security Hardening (Host DNS-Rebinding, CORS, Constant-Time API Key)
# ==============================================================================


def test_host_dns_rebinding_protection() -> None:
    engine = _make_simple_engine()
    client = TestClient(create_app(engine))

    # Disallowed Host headers -> 403 Forbidden
    for bad_host in ("evil.com", "evil.com:8080", "localhost.evil.com", "127.0.0.1.attacker.io"):
        r = client.get("/v1/models", headers={"Host": bad_host})
        assert r.status_code == 403, f"Expected 403 for Host={bad_host}, got {r.status_code}"

    # Allowed localhost & TestClient hosts -> 200 OK
    for ok_host in ("localhost", "localhost:8080", "127.0.0.1:8080", "[::1]:8080", "testserver"):
        r = client.get("/v1/models", headers={"Host": ok_host})
        assert r.status_code == 200, f"Expected 200 for Host={ok_host}, got {r.status_code}"

    # Custom allowed_hosts option permits configured LAN hostname
    client_lan = TestClient(create_app(engine, allowed_hosts=["macstudio.local"]))
    assert client_lan.get("/v1/models", headers={"Host": "macstudio.local:8080"}).status_code == 200
    assert client_lan.get("/v1/models", headers={"Host": "evil.com"}).status_code == 403


def test_cors_tightening_allows_localhost_and_rejects_external_origins() -> None:
    engine = _make_simple_engine()
    client = TestClient(create_app(engine, cors_origins=["http://my-local-ui.test:4000"]))

    for ok_origin in (
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://[::1]:8080",
        "tauri://localhost",
        "app://localhost",
        "http://my-local-ui.test:4000",
    ):
        r = client.get("/v1/models", headers={"Origin": ok_origin})
        assert r.status_code == 200
        assert r.headers.get("access-control-allow-origin") == ok_origin
        assert r.headers.get("access-control-allow-credentials") != "true"

    # Untrusted external origin MUST NOT receive Access-Control-Allow-Origin
    r_bad = client.get("/v1/models", headers={"Origin": "https://evil.example.com"})
    assert r_bad.status_code == 200
    assert "access-control-allow-origin" not in r_bad.headers


def test_api_key_auth_bearer_x_api_key_and_health_bypass() -> None:
    engine = _make_simple_engine()
    client = TestClient(create_app(engine, api_key="super-secret-key"))

    # /health stays unauthenticated for readiness probes
    assert client.get("/health").status_code == 200

    # Missing or wrong key -> 401
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer wrong-key"}).status_code == 401
    assert client.get("/v1/models", headers={"x-api-key": "wrong-key"}).status_code == 401

    # Valid Authorization: Bearer <key> -> 200
    assert client.get("/v1/models", headers={"Authorization": "Bearer super-secret-key"}).status_code == 200

    # Valid x-api-key: <key> -> 200 (Anthropic SDKs)
    assert client.get("/v1/models", headers={"x-api-key": "super-secret-key"}).status_code == 200

    # CORS preflight OPTIONS skips auth
    r_opt = client.options(
        "/v1/chat/completions",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert r_opt.status_code == 200


# ==============================================================================
# 2. Control Endpoints (/v1/cancel, /v1/cache/clear) & /v1/telemetry (macOS VM)
# ==============================================================================


def test_cancel_cache_clear_and_telemetry_endpoints() -> None:
    class _FakePool:
        def __init__(self) -> None:
            self._lock = threading.RLock()
            self._slots = [
                SimpleNamespace(in_use=False, cache="c1", ring=None, tokens=[1, 2, 3], checkpoints=[]),
                SimpleNamespace(in_use=False, cache="c2", ring=None, tokens=[4, 5], checkpoints=[]),
            ]
            self.cleared = False

        def clear(self) -> None:
            self.cleared = True
            self._slots.clear()

        def stats(self) -> Dict[str, Any]:
            return {"active_slots": len(self._slots), "max_slots": 2, "hits": 3, "misses": 1}

    pool = _FakePool()
    engine = _make_simple_engine()
    engine._session_pool = pool
    client = TestClient(create_app(engine))

    # /v1/cancel while idle
    r_idle = client.post("/v1/cancel")
    assert r_idle.status_code == 200
    assert r_idle.json() == {"status": "idle", "cancelled": False}

    # /v1/cancel with an active cancel_event sets it immediately
    ev = threading.Event()
    engine._active_cancel_event = ev
    r_act = client.post("/v1/cancel")
    assert r_act.status_code == 200
    assert r_act.json() == {"status": "cancelling", "cancelled": True}
    assert ev.is_set()
    engine._active_cancel_event = None

    # /v1/telemetry reports Metal RAM, HotSessionPool, and macOS Mach VM stats
    r_tel = client.get("/v1/telemetry")
    assert r_tel.status_code == 200
    tel = r_tel.json()
    assert tel["status"] == "ok"
    assert "active_memory_gb" in tel["metal"]
    assert "peak_memory_gb" in tel["metal"]
    assert "cache_memory_gb" in tel["metal"]
    assert tel["session_cache"]["active_slots"] == 2
    macos = tel["macos"]
    if sys.platform == "darwin":
        assert macos["supported"] is True
        assert macos["phys_footprint"] > 0
        assert macos["phys_footprint_gb"] > 0.0
        assert macos["compressed_gb"] >= 0.0
        assert macos["free_gb"] >= 0.0
        assert macos["active_gb"] >= 0.0
        assert macos["wired_gb"] >= 0.0
    else:
        assert macos["supported"] is False

    # Direct helper check matches telemetry
    direct_mac = get_macos_memory_stats()
    assert direct_mac["supported"] is (sys.platform == "darwin")

    # /v1/cache/clear evicts idle slots
    r_clr = client.post("/v1/cache/clear")
    assert r_clr.status_code == 200
    clr = r_clr.json()
    assert clr["status"] == "ok"
    assert clr["cleared_slots"] == 2
    assert clr["remaining_slots"] == 0
    assert pool.cleared is True


# ==============================================================================
# 3. Pre-TTFT SSE `: keep-alive\n\n` & Mid-Prefill Cooperative Abort
# ==============================================================================


def test_sse_keepalive_during_slow_prefill() -> None:
    tok = _MockTokenizer(pieces={10: "Warm ", 11: "reply!"})

    def _slow_prefill_tokens(_pids: List[int], _max_t: int, progress_cb: Any):
        # Simulate a slow multi-chunk cold prefill taking ~0.22s
        for step in range(1, 5):
            time.sleep(0.055)
            if progress_cb is not None:
                progress_cb(step * 256, 1024, step * 0.055)
        yield 10
        yield 11
        yield 2

    engine = _Wave2ScriptedEngine(tok, _slow_prefill_tokens)
    client = TestClient(create_app(engine, sse_keepalive_interval=0.04))

    raw_lines: List[str] = []
    content_parts: List[str] = []
    saw_done = False
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "slow prompt"}], "stream": True},
    ) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if not line:
                continue
            raw_lines.append(line)
            if line.startswith("data: "):
                payload = line[6:]
                if payload == "[DONE]":
                    saw_done = True
                    break
                obj = json.loads(payload)
                if obj["choices"]:
                    delta = obj["choices"][0].get("delta", {})
                    if delta.get("content"):
                        content_parts.append(delta["content"])

    assert saw_done is True
    assert "".join(content_parts) == "Warm reply!"
    keepalives = [ln for ln in raw_lines if ln == ": keep-alive"]
    assert len(keepalives) >= 1
    first_data_idx = next(i for i, ln in enumerate(raw_lines) if ln.startswith("data: "))
    first_ka_idx = raw_lines.index(": keep-alive")
    assert first_ka_idx < first_data_idx


def test_mid_prefill_cooperative_cancel_aborts_chunks_and_commits_cancelled() -> None:
    tok = _MockTokenizer(pieces={10: "never reached"})
    chunks_executed: List[int] = []
    cancel_ev = threading.Event()
    commit_records: List[Dict[str, Any]] = []

    class _SpyPool:
        def acquire(self, _pids: Sequence[int], **_kw: Any):
            return SimpleNamespace(cache=SimpleNamespace(offset=0), ring=None, prefix_len=0, match_mode="cold")

        def commit(self, _acq: Any, ingested: Sequence[int], *, cancelled: bool = False, **_kw: Any) -> None:
            commit_records.append({"ingested": list(ingested), "cancelled": bool(cancelled)})

    def _chunked_prefill_tokens(_pids: List[int], _max_t: int, progress_cb: Any):
        for chunk_idx in range(1, 11):
            chunks_executed.append(chunk_idx)
            if chunk_idx == 2:
                cancel_ev.set()
            if progress_cb is not None:
                progress_cb(chunk_idx * 512, 5120, chunk_idx * 0.1)
        yield 10
        yield 2

    engine = _Wave2ScriptedEngine(tok, _chunked_prefill_tokens, session_pool=_SpyPool())
    deltas = list(
        engine._generate_sync(
            [1, 2, 3, 4],
            max_tokens=16,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            stop_strings=[],
            seed=None,
            cancel_event=cancel_ev,
            structured_chat=True,
        )
    )
    # Aborted cooperatively at chunk 2 -> chunks 3..10 NEVER executed, 0 deltas emitted, cancelled=True committed!
    assert chunks_executed == [1, 2]
    assert deltas == []
    assert len(commit_records) == 1
    assert commit_records[0]["cancelled"] is True


def test_sse_helper_sets_cancel_event_on_client_disconnect() -> None:
    async def _run() -> Tuple[bool, List[Any]]:
        cancel_ev = threading.Event()
        checks = 0

        class _FakeReq:
            async def is_disconnected(self) -> bool:
                nonlocal checks
                checks += 1
                return checks >= 2

        async def _hanging_gen():
            try:
                await asyncio.sleep(5.0)
                yield None  # pragma: no cover
            except asyncio.CancelledError:
                raise

        seen: List[Any] = []
        async for item in _iter_sse_with_keepalive(
            _hanging_gen(), _FakeReq(), cancel_ev, keepalive_interval=0.02  # type: ignore[arg-type]
        ):
            seen.append(item)
        return cancel_ev.is_set(), seen

    cancelled, seen = asyncio.run(_run())
    assert cancelled is True
    assert seen == [None]  # Emitted 1 keep-alive tick, then aborted cleanly on disconnect!


# ==============================================================================
# 4. Thinking Budget + `answer_room` Forced Wrap-Up (Qwen & Inkling-2-Mini)
# ==============================================================================


def test_thinking_budget_forced_wrapup_qwen_and_answer_room() -> None:
    specials = {"<think>": 100, "</think>": 101}
    pieces = {
        10: "hmm ",
        20: "Final ",
        21: "answer.",
        90: "\n",
        91: "\n\n",
    }
    tok = _MockTokenizer(pieces, specials)

    def _endless_thinker(pids: List[int], max_t: int, _cb: Any):
        if 101 in pids:
            # Phase 2 (after server injected \n</think>\n\n): deliver final answer!
            yield 20
            yield 21
            yield 2
            return
        # Phase 1: open <think> and ramble forever
        yield 100
        for _ in range(max_t):
            yield 10

    engine = _Wave2ScriptedEngine(tok, _endless_thinker)
    client = TestClient(create_app(engine))

    # 1. Explicit thinking_budget_tokens=4 forces wrap-up and delivers non-empty content!
    r = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "max_tokens": 24,
            "thinking_budget_tokens": 4,
            "stream": False,
        },
    )
    assert r.status_code == 200
    assert r.headers.get("x-coastline-thinking-forced-close") == "true"
    body = r.json()
    assert body["thinking_budget_forced_close"] is True
    assert body["usage"]["thinking_budget_forced_close"] is True
    msg = body["choices"][0]["message"]
    assert msg["reasoning_content"].strip() == "hmm hmm hmm hmm"
    assert msg["content"] == "Final answer."
    assert body["choices"][0]["finish_reason"] == "stop"
    # Verify server invoked Phase 1 + Phase 2 with exact `\n</think>\n\n` injected ([90, 101, 91])!
    assert len(engine.calls) == 2
    assert engine.calls[1][0][-3:] == [90, 101, 91]

    # 2. answer_room_tokens alone (no explicit thinking_budget_tokens) also forces wrap-up in time!
    engine.calls.clear()
    r_room = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Be brief"}],
            "max_tokens": 14,
            "answer_room_tokens": 5,
            "stream": False,
        },
    )
    assert r_room.status_code == 200
    b_room = r_room.json()
    assert b_room["thinking_budget_forced_close"] is True
    assert b_room["choices"][0]["message"]["content"] == "Final answer."

    # 3. No budget & no answer_room -> wrap-up stays completely OFF (preserves exact raw behavior)
    engine.calls.clear()
    r_off = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Raw test"}],
            "max_tokens": 6,
            "stream": False,
        },
    )
    assert r_off.status_code == 200
    assert "thinking_budget_forced_close" not in r_off.json()
    assert len(engine.calls) == 1
    assert r_off.json()["choices"][0]["finish_reason"] == "length"


def test_thinking_budget_forced_wrapup_inkling2() -> None:
    specials = {
        "<|message_model|>": 200001,
        "<|content_text|>": 200004,
        "<|content_thinking|>": 200008,
        "<|end_message|>": 200010,
    }
    pieces = {10: "plan ", 20: "42"}
    tok = _MockTokenizer(pieces, specials)

    def _inkling_thinker(pids: List[int], max_t: int, _cb: Any):
        if 200004 in pids:
            yield 20
            yield 200010
            yield 2
            return
        yield 200001
        yield 200008
        for _ in range(max_t):
            yield 10

    engine = _Wave2ScriptedEngine(tok, _inkling_thinker, is_inkling2=True)
    client = TestClient(create_app(engine))
    r = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Answer?"}],
            "max_tokens": 20,
            "thinking_budget_tokens": 3,
            "stream": False,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["thinking_budget_forced_close"] is True
    assert body["choices"][0]["message"]["reasoning_content"] == "plan plan plan "
    assert body["choices"][0]["message"]["content"] == "42"
    assert engine.calls[1][0][-3:] == [200010, 200001, 200004]


# ==============================================================================
# 5. Anthropic `/v1/messages` (JSON, SSE, Tools, Thinking) & `/v1/messages/count_tokens`
# ==============================================================================


def test_anthropic_messages_non_streaming_streaming_tools_and_count_tokens() -> None:
    specials = {"<think>": 100, "</think>": 101, "<tool_call>": 102, "</tool_call>": 103}
    pieces = {
        10: "Checking file.",
        11: "\n\n",
        12: "\n<function=read_file>\n<parameter=path>\napp.py\n</parameter>\n</function>\n",
        13: "Here is the summary.",
    }
    tok = _MockTokenizer(pieces, specials)

    # First: tool-use response (thinking + tool_use)
    def _tool_turn(_pids: List[int], _max_t: int, _cb: Any):
        for tid in (100, 10, 101, 11, 102, 12, 103, 2):
            yield tid

    eng_tool = _Wave2ScriptedEngine(tok, _tool_turn, model_id="coastline-qwen4")
    client_tool = TestClient(create_app(eng_tool))

    anthropic_tools = [
        {
            "name": "read_file",
            "description": "Read a file",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        }
    ]

    # 1. /v1/messages/count_tokens
    r_cnt = client_tool.post(
        "/v1/messages/count_tokens",
        json={
            "model": "coastline-qwen4",
            "system": "You are a helpful coding assistant.",
            "messages": [{"role": "user", "content": "Read app.py"}],
            "tools": anthropic_tools,
        },
    )
    assert r_cnt.status_code == 200
    cnt_data = r_cnt.json()
    assert isinstance(cnt_data["input_tokens"], int) and cnt_data["input_tokens"] > 0

    # 2. Non-streaming /v1/messages with thinking + tool_use
    r_msg = client_tool.post(
        "/v1/messages",
        json={
            "model": "coastline-qwen4",
            "system": [{"type": "text", "text": "Be concise."}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Read app.py"}]}],
            "tools": anthropic_tools,
            "max_tokens": 64,
            "thinking": {"type": "enabled", "budget_tokens": 128},
            "stream": False,
        },
    )
    assert r_msg.status_code == 200
    mdata = r_msg.json()
    assert mdata["type"] == "message"
    assert mdata["role"] == "assistant"
    assert mdata["stop_reason"] == "tool_use"
    assert mdata["usage"]["input_tokens"] > 0
    assert mdata["usage"]["output_tokens"] > 0
    assert mdata["content"][0] == {"type": "thinking", "thinking": "Checking file.", "signature": ""}
    assert mdata["content"][1]["type"] == "tool_use"
    assert mdata["content"][1]["name"] == "read_file"
    assert mdata["content"][1]["input"] == {"path": "app.py"}

    # 3. Streaming /v1/messages SSE event protocol (thinking_delta + input_json_delta)
    events: List[Tuple[str, Dict[str, Any]]] = []
    with client_tool.stream(
        "POST",
        "/v1/messages",
        json={
            "model": "coastline-qwen4",
            "messages": [
                {"role": "user", "content": "Read app.py"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "toolu_01", "name": "read_file", "input": {"path": "a.py"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_01", "content": "print(1)"}
                    ],
                },
            ],
            "tools": anthropic_tools,
            "max_tokens": 64,
            "stream": True,
        },
    ) as resp:
        assert resp.status_code == 200
        cur_evt = ""
        for line in resp.iter_lines():
            if not line:
                continue
            if line.startswith("event: "):
                cur_evt = line[7:].strip()
            elif line.startswith("data: "):
                events.append((cur_evt, json.loads(line[6:])))

    event_names = [e[0] for e in events]
    assert event_names[0] == "message_start"
    assert event_names[-2:] == ["message_delta", "message_stop"]
    assert "content_block_start" in event_names
    assert "content_block_delta" in event_names
    assert "content_block_stop" in event_names

    delta_types = [d["delta"]["type"] for name, d in events if name == "content_block_delta"]
    assert "thinking_delta" in delta_types
    assert "input_json_delta" in delta_types
    msg_delta = next(d for name, d in events if name == "message_delta")
    assert msg_delta["delta"]["stop_reason"] == "tool_use"

    # 4. Streaming /v1/messages plain text_delta + stop_sequences
    def _text_turn(_pids: List[int], _max_t: int, _cb: Any):
        for tid in (13, 2):
            yield tid

    eng_txt = _Wave2ScriptedEngine(tok, _text_turn, model_id="coastline-qwen4")
    client_txt = TestClient(create_app(eng_txt))
    txt_events: List[Tuple[str, Dict[str, Any]]] = []
    with client_txt.stream(
        "POST",
        "/v1/messages",
        json={
            "messages": [{"role": "user", "content": "Summarize"}],
            "max_tokens": 32,
            "stop_sequences": ["summary"],
            "stream": True,
        },
    ) as resp:
        assert resp.status_code == 200
        cur_evt = ""
        for line in resp.iter_lines():
            if not line:
                continue
            if line.startswith("event: "):
                cur_evt = line[7:].strip()
            elif line.startswith("data: "):
                txt_events.append((cur_evt, json.loads(line[6:])))

    txt_deltas = [
        d["delta"]["text"]
        for name, d in txt_events
        if name == "content_block_delta" and d["delta"]["type"] == "text_delta"
    ]
    assert "".join(txt_deltas) == "Here is the "
    md = next(d for name, d in txt_events if name == "message_delta")
    assert md["delta"]["stop_reason"] == "stop_sequence"
    assert md["delta"]["stop_sequence"] == "summary"


# ==============================================================================
# 6. Multi-Model LRU `ModelRegistry` (`max_loaded_models=1`) Hot-Swap
# ==============================================================================


def test_model_registry_lists_all_and_hot_swaps_with_eviction() -> None:
    created: Dict[str, List[_Wave2ScriptedEngine]] = {"model-a": [], "model-b": []}

    def _load_a() -> _Wave2ScriptedEngine:
        eng = _make_simple_engine(text="reply-from-A", model_id="org/model-a")
        created["model-a"].append(eng)
        return eng

    def _load_b() -> _Wave2ScriptedEngine:
        eng = _make_simple_engine(text="reply-from-B", model_id="org/model-b")
        created["model-b"].append(eng)
        return eng

    registry = ModelRegistry(max_loaded_models=1)
    registry.register("org/model-a", _load_a, aliases=["alpha"])
    registry.register("org/model-b", _load_b, aliases=["beta"])

    client = TestClient(create_app(registry))

    # /v1/models lists ALL registered models before any are loaded
    r_models = client.get("/v1/models")
    assert r_models.status_code == 200
    ids = [m["id"] for m in r_models.json()["data"]]
    assert ids == ["org/model-a", "org/model-b"]

    # Request model A via alias -> loads A
    r_a = client.post(
        "/v1/chat/completions",
        json={"model": "alpha", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r_a.status_code == 200
    assert r_a.json()["choices"][0]["message"]["content"] == "reply-from-A"
    assert registry.loaded_models() == ["org/model-a"]
    assert len(created["model-a"]) == 1 and created["model-a"][0].closed is False

    # Request model B -> evicts & closes A, loads B!
    r_b = client.post(
        "/v1/chat/completions",
        json={"model": "beta", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r_b.status_code == 200
    assert r_b.json()["choices"][0]["message"]["content"] == "reply-from-B"
    assert registry.loaded_models() == ["org/model-b"]
    assert created["model-a"][0].closed is True
    assert len(created["model-b"]) == 1 and created["model-b"][0].closed is False

    # Unknown model in multi-model registry returns 404
    r_404 = client.post(
        "/v1/chat/completions",
        json={"model": "does-not-exist", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_404.status_code == 404

    registry.close_all()
    assert created["model-b"][0].closed is True


# ==============================================================================
# 7. Zero-Probe Turn-Boundary Checkpoints, Inkling CB Boost & CLI Flags
# ==============================================================================


def test_zero_probe_turn_boundary_checkpoints_qwen_and_inkling() -> None:
    IM_END = 151645
    # 3-turn Qwen prompt: [system(40), IM_END, user1(20), IM_END, asst1(25), IM_END, user2(18), IM_END, gen(4)]
    qwen_prompt = (
        [10] * 40
        + [IM_END]
        + [20] * 20
        + [IM_END]
        + [30] * 25
        + [IM_END]
        + [40] * 18
        + [IM_END]
        + [50] * 4
    )
    expected_penultimate = 40 + 1 + 20 + 1 + 25 + 1  # right after asst1's IM_END
    cps = find_turn_boundary_checkpoints(qwen_prompt, {IM_END})
    assert cps == [expected_penultimate]

    # Verify CoastlineEngine.compute_checkpoint_offsets automatically includes it without sentinel probe!
    tok = _MockTokenizer(pieces={}, specials={"<|im_end|>": IM_END})
    eng = _Wave2ScriptedEngine(tok, lambda _p, _m, _c: iter([2]))
    offsets = eng.compute_checkpoint_offsets(qwen_prompt)
    assert expected_penultimate in offsets

    # Inkling-2-Mini `<|end_message|>` boundary
    END_MSG = 200010
    inkling_prompt = [7] * 50 + [END_MSG] + [8] * 15 + [END_MSG] + [9] * 6
    assert find_turn_boundary_checkpoints(inkling_prompt, {END_MSG}) == [51]


def test_inkling_pre_import_cb_boost_and_cli_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Inkling triggers boost; Qwen4 / Loyal do NOT
    monkeypatch.delenv("MLX_MAX_OPS_PER_BUFFER", raising=False)
    monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
    assert _maybe_apply_inkling_cb_boost(["serve", "qwen4"]) is False
    assert "MLX_MAX_OPS_PER_BUFFER" not in __import__("os").environ
    assert _maybe_apply_inkling_cb_boost(["serve", "loyal"]) is False
    assert "MLX_MAX_OPS_PER_BUFFER" not in __import__("os").environ

    assert _maybe_apply_inkling_cb_boost(["serve", "inductiveML/Coastline-Inkling-2-Mini-1.69bit"]) is True
    assert __import__("os").environ["MLX_MAX_OPS_PER_BUFFER"] == "400"
    assert __import__("os").environ["MLX_MAX_MB_PER_BUFFER"] == "1048576"

    # Explicit user env override is preserved
    monkeypatch.setenv("MLX_MAX_OPS_PER_BUFFER", "128")
    monkeypatch.setenv("MLX_MAX_MB_PER_BUFFER", "262144")
    assert _maybe_apply_inkling_cb_boost(["bench", "inkling"]) is True
    assert __import__("os").environ["MLX_MAX_OPS_PER_BUFFER"] == "128"
    assert __import__("os").environ["MLX_MAX_MB_PER_BUFFER"] == "262144"

    # 2. CLI parser supports --api-key, --cors-origin (repeatable), --thinking-budget, --models
    parser = build_parser()
    args = parser.parse_args(
        [
            "serve",
            "--api-key",
            "tok_123",
            "--cors-origin",
            "http://localhost:3000",
            "--cors-origin",
            "tauri://localhost",
            "--thinking-budget",
            "1024",
            "--models",
            "inkling,qwen4,loyal",
        ]
    )
    assert args.api_key == "tok_123"
    assert args.cors_origin == ["http://localhost:3000", "tauri://localhost"]
    assert args.thinking_budget == 1024
    assert args.models == "inkling,qwen4,loyal"

    # 3. Shortcut expansion
    assert expand_model_shortcut("inkling")[0] == DEFAULT_INKLING2_MODEL_ID
    assert expand_model_shortcut("qwen4")[0] == DEFAULT_QWEN4_MODEL_ID
    assert expand_model_shortcut("loyal")[0] == DEFAULT_LOYAL_MODEL_ID
    parsed_models = parse_models_spec("inkling,qwen4,loyal,inkling")
    assert [m for m, _ in parsed_models] == [
        DEFAULT_INKLING2_MODEL_ID,
        DEFAULT_QWEN4_MODEL_ID,
        DEFAULT_LOYAL_MODEL_ID,
    ]
