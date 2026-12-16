"""Unit & FastAPI HTTP/SSE tests for OpenAI tool calling and reasoning_content streaming."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

import pytest
from fastapi.testclient import TestClient

from coastline_mlx.mtp import StreamStep
from coastline_mlx.server import CoastlineEngine, create_app
from coastline_mlx.tool_parsing import (
    Inkling2StreamParser,
    QwenStreamParser,
    extract_tool_param_types,
    normalize_qwen4_reasoning_controls,
    normalize_template_messages,
    normalize_tool_schemas,
    parse_inkling2_tool_call,
    parse_qwen4_tool_call,
)


# ==============================================================================
# 1. Tool Schema, Message Normalization & Reasoning Controls
# ==============================================================================


def test_normalize_tools_and_schema_aware_qwen4_xml_parsing() -> None:
    tools = normalize_tool_schemas(
        [
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Write file contents",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                            "line": {"type": "integer"},
                            "dry_run": {"type": "boolean"},
                            "tags": {"type": "array"},
                        },
                    },
                },
            },
            # Anthropic-style schema normalization
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        ]
    )
    assert tools is not None and len(tools) == 2
    assert tools[1]["type"] == "function"
    assert tools[1]["function"]["parameters"]["required"] == ["path"]

    ptypes = extract_tool_param_types(tools)
    assert ptypes["write_file"]["content"] == "string"
    assert ptypes["write_file"]["line"] == "integer"

    # Crucial coding-agent invariant: `content` is declared `type: "string"`, so JSON-like
    # file text ("42" or '{"a":1}') MUST stay a string, while `line`/`dry_run`/`tags` coerce cleanly!
    xml_body = (
        "\n<function=write_file>\n"
        "<parameter=path>\nsrc/config.json\n</parameter>\n"
        '<parameter=content>\n{"a": 1}\n</parameter>\n'
        "<parameter=line>\n42\n</parameter>\n"
        "<parameter=dry_run>\nfalse\n</parameter>\n"
        '<parameter=tags>\n["x", "y"]\n</parameter>\n'
        "</function>\n"
    )
    tc = parse_qwen4_tool_call(xml_body, "call_0", param_types_by_tool=ptypes)
    assert tc is not None
    assert tc.name == "write_file"
    assert tc.arguments == {
        "path": "src/config.json",
        "content": '{"a": 1}',
        "line": 42,
        "dry_run": False,
        "tags": ["x", "y"],
    }
    assert isinstance(tc.arguments["content"], str)
    assert json.loads(tc.arguments_json) == tc.arguments

    # Zero-arg function + Hermes JSON fallback
    tc_empty = parse_qwen4_tool_call("\n<function=list_cwd>\n</function>\n", "call_1")
    assert tc_empty is not None and tc_empty.name == "list_cwd" and tc_empty.arguments == {}

    tc_json = parse_qwen4_tool_call('{"name": "bash", "arguments": {"cmd": "ls -la"}}', "call_2")
    assert tc_json is not None and tc_json.name == "bash" and tc_json.arguments == {"cmd": "ls -la"}


def test_parse_inkling2_tool_call_formats() -> None:
    tc1 = parse_inkling2_tool_call('{"name":"read_file","args":{"path":"README.md","offset":10}}', "call_0")
    assert tc1 is not None
    assert tc1.name == "read_file"
    assert tc1.arguments == {"path": "README.md", "offset": 10}

    # Fallback to header name when omitted in JSON body
    tc2 = parse_inkling2_tool_call('{"path":"app.py"}', "call_1", fallback_name="read_file")
    assert tc2 is not None and tc2.name == "read_file" and tc2.arguments == {"path": "app.py"}


def test_normalize_messages_and_qwen4_reasoning_aliases() -> None:
    raw_msgs = [
        {"role": "developer", "content": [{"type": "text", "text": "Be terse."}]},
        {"role": "user", "content": "Read foo.py"},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "Let me read foo.py.",
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "foo.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_abc", "name": "read_file", "content": "print(1)"},
    ]
    q4_msgs = normalize_template_messages(raw_msgs, map_developer_to_system=False)
    assert q4_msgs[0]["role"] == "developer"
    assert q4_msgs[0]["content"] == "Be terse."
    # OpenAI JSON-string arguments MUST be parsed into dict for Jinja templates!
    assert q4_msgs[2]["tool_calls"][0]["function"]["arguments"] == {"path": "foo.py"}
    assert q4_msgs[2]["reasoning_content"] == "Let me read foo.py."
    assert q4_msgs[3]["tool_call_id"] == "call_abc"

    ink_msgs = normalize_template_messages(raw_msgs, map_developer_to_system=True)
    assert ink_msgs[0]["role"] == "system"

    assert normalize_qwen4_reasoning_controls("none", None) == (False, "off")
    assert normalize_qwen4_reasoning_controls("minimal", None) == (None, "low")
    assert normalize_qwen4_reasoning_controls("medium", None) == (None, "high")
    assert normalize_qwen4_reasoning_controls("max", None) == (None, "xhigh")
    assert normalize_qwen4_reasoning_controls("high", False) == (False, "off")
    assert normalize_qwen4_reasoning_controls("off", True) == (True, "high")


def test_real_cached_chat_templates_render_tools_and_history() -> None:
    """Verify normalized tool schemas + assistant JSON-string tool_calls render cleanly on real Jinja templates."""
    from transformers import AutoTokenizer

    tools = normalize_tool_schemas(
        [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file from disk",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ]
    )
    raw_msgs = [
        {"role": "developer", "content": "You are a coding agent."},
        {"role": "user", "content": "Check README.md"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "I should read README.md.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "README.md"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": "# Hello"},
    ]

    q4_root = Path("/Users/darrindemchuk/.cache/huggingface/hub/models--inductiveML--Coastline-Qwen4-35B-A3B-2.41bit/snapshots")
    if q4_root.is_dir():
        snaps = sorted(q4_root.iterdir())
        if snaps:
            tok = AutoTokenizer.from_pretrained(str(snaps[0]))
            q4_msgs = normalize_template_messages(raw_msgs, map_developer_to_system=False)
            rendered = tok.apply_chat_template(
                q4_msgs,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="high",
            )
            assert "<tools>" in rendered
            assert "<tool_call>" in rendered
            assert "<function=read_file>" in rendered
            assert "<parameter=path>\nREADME.md\n</parameter>" in rendered
            assert rendered.endswith("<think>")

    ink_root = Path("/Users/darrindemchuk/.cache/huggingface/hub/models--inductiveML--Coastline-Inkling-2-Mini-1.69bit/snapshots")
    if ink_root.is_dir():
        snaps = sorted(ink_root.iterdir())
        if snaps:
            tok = AutoTokenizer.from_pretrained(str(snaps[0]))
            ink_msgs = normalize_template_messages(raw_msgs, map_developer_to_system=True)
            rendered = tok.apply_chat_template(
                ink_msgs,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="low",
            )
            assert "<|message_system|>tool_declare<|content_xml|>" in rendered
            assert "<|content_invoke_tool_json|>" in rendered
            assert '"name":"read_file"' in rendered


# ==============================================================================
# 2. Control-Token Streaming Parsers (Qwen4 & Inkling-2-Mini)
# ==============================================================================


class _MockControlTokenizer:
    """Deterministic tokenizer mapping explicit control tokens & text pieces."""

    def __init__(self, pieces: Dict[int, str], specials: Dict[str, int]) -> None:
        self._pieces = pieces
        self._specials = specials
        self._special_ids = set(specials.values())
        self.chat_template = None
        self.bos_token_id = 1
        self.eos_token_id = 2

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return self._specials.get(tok_str, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [10]

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        out = []
        for i in ids:
            if skip_special_tokens and i in self._special_ids:
                continue
            out.append(self._pieces.get(int(i), ""))
        return "".join(out)


def test_qwen_stream_parser_thinking_and_parallel_tool_calls() -> None:
    specials = {
        "<think>": 100,
        "</think>": 101,
        "<tool_call>": 102,
        "</tool_call>": 103,
    }
    pieces = {
        10: "I need ",
        11: "two files.",
        12: "\n\n",
        13: "\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n",
        14: "\n<function=read>\n<parameter=path>\nb.py\n</parameter>\n</function>\n",
    }
    tok = _MockControlTokenizer(pieces, specials)
    parser = QwenStreamParser(tok, starts_in_thinking=True, parse_tools=True, call_id_prefix="call_t")

    stream = [10, 11, 101, 12, 102, 13, 103, 12, 102, 14, 103]
    reasoning, content, tcs = [], [], []
    for tid in stream:
        r = parser.push_token(tid)
        if r.reasoning:
            reasoning.append(r.reasoning)
        if r.content:
            content.append(r.content)
        tcs.extend(r.tool_calls)
    fin = parser.finish()
    reasoning.append(fin.reasoning)
    content.append(fin.content)
    tcs.extend(fin.tool_calls)

    assert "".join(reasoning) == "I need two files."
    # Pure tool-call turn must suppress "\n\n" gap so OpenAI content is empty/None!
    assert "".join(content) == ""
    assert len(tcs) == 2
    assert (tcs[0].id, tcs[0].name, tcs[0].arguments) == ("call_t_0", "read", {"path": "a.py"})
    assert (tcs[1].id, tcs[1].name, tcs[1].arguments) == ("call_t_1", "read", {"path": "b.py"})


def test_qwen_stream_parser_text_fallback_across_chunk_boundaries() -> None:
    # No special token IDs in tokenizer -> must still parse literal tags split across tokens!
    pieces = {
        10: "<thi",
        11: "nk>Plan",
        12: "ning</th",
        13: "ink>\n\nHello!",
        14: "<tool_",
        15: "call>\n<function=ping>\n</function>\n</tool_call>",
    }
    tok = _MockControlTokenizer(pieces, specials={})
    parser = QwenStreamParser(tok, starts_in_thinking=False, parse_tools=True, call_id_prefix="call_txt")

    reasoning, content, tcs = [], [], []
    for tid in [10, 11, 12, 13, 14, 15]:
        r = parser.push_token(tid)
        reasoning.append(r.reasoning)
        content.append(r.content)
        tcs.extend(r.tool_calls)
    fin = parser.finish()
    reasoning.append(fin.reasoning)
    content.append(fin.content)
    tcs.extend(fin.tool_calls)

    assert "".join(reasoning) == "Planning"
    assert "".join(content) == "Hello!"
    assert len(tcs) == 1 and tcs[0].name == "ping" and tcs[0].arguments == {}


def test_inkling2_stream_parser_thinking_text_and_tool_calls() -> None:
    specials = {
        "<|message_model|>": 200001,
        "<|content_text|>": 200004,
        "<|content_model_end_sampling|>": 200006,
        "<|content_thinking|>": 200008,
        "<|end_message|>": 200010,
        "<|content_invoke_tool_json|>": 200049,
    }
    pieces = {
        10: "Checking repo.",
        11: "bash",
        12: '{"name":"bash",',
        13: '"args":{"cmd":"git status"}}',
        14: "Done!",
    }
    tok = _MockControlTokenizer(pieces, specials)
    parser = Inkling2StreamParser(tok, parse_tools=True, call_id_prefix="call_ink")

    # Sequence: thinking -> tool_call (with header name `bash` that MUST NOT leak to content!)
    seq = [200001, 200008, 10, 200010, 200001, 11, 200049, 12, 13, 200010]
    reasoning, content, tcs = [], [], []
    for tid in seq:
        r = parser.push_token(tid)
        reasoning.append(r.reasoning)
        content.append(r.content)
        tcs.extend(r.tool_calls)
    fin = parser.finish()
    reasoning.append(fin.reasoning)
    content.append(fin.content)
    tcs.extend(fin.tool_calls)

    assert "".join(reasoning) == "Checking repo."
    assert "".join(content) == ""
    assert len(tcs) == 1
    assert tcs[0].id == "call_ink_0"
    assert tcs[0].name == "bash"
    assert tcs[0].arguments == {"cmd": "git status"}


# ==============================================================================
# 3. End-to-End FastAPI JSON & SSE Tool-Calling Tests
# ==============================================================================


class _ScriptedEngine(CoastlineEngine):
    """CoastlineEngine subclass that yields a scripted token sequence without GPU weights."""

    def __init__(self, tokenizer: Any, scripted_tokens: List[int], *, is_inkling2: bool = False) -> None:
        self.model = object()
        self.drafter = None
        self.speculative_mode = "off"
        self.is_inkling2 = is_inkling2
        self.is_qwen4 = not is_inkling2
        self.is_dflash = False
        self.tokenizer = tokenizer
        self.eos_token_ids = {2}
        self.model_id = "test-model"
        self.created_ts = 1700000000
        self.default_max_tokens = 128
        self._session_pool = None
        self._scripted = scripted_tokens

        import asyncio
        from concurrent.futures import ThreadPoolExecutor

        self._gpu_lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1)

    def _generate_sync(self, prompt_ids: List[int], **kwargs: Any) -> Generator[Any, None, None]:
        # Re-use real CoastlineEngine._generate_sync parsing by patching stream_generate_* locally!
        from coastline_mlx import server as srv

        scripted = list(self._scripted)

        def _fake_stream(*_a: Any, **_kw: Any):
            for idx, tok in enumerate(scripted):
                yield StreamStep(
                    token=tok,
                    prompt_tokens=len(prompt_ids),
                    generation_tokens=idx + 1,
                    prompt_tps=100.0,
                    generation_tps=50.0,
                    peak_memory_gb=1.0,
                )

        orig_q = srv.stream_generate_tokens
        orig_i = srv.stream_generate_inkling2
        srv.stream_generate_tokens = _fake_stream  # type: ignore[assignment]
        srv.stream_generate_inkling2 = _fake_stream  # type: ignore[assignment]
        try:
            yield from super()._generate_sync(prompt_ids, **kwargs)
        finally:
            srv.stream_generate_tokens = orig_q
            srv.stream_generate_inkling2 = orig_i


@pytest.mark.parametrize("is_inkling2", [False, True])
def test_fastapi_chat_completions_tool_calls_json_and_sse(is_inkling2: bool) -> None:
    if is_inkling2:
        specials = {
            "<|message_model|>": 200001,
            "<|content_text|>": 200004,
            "<|content_thinking|>": 200008,
            "<|end_message|>": 200010,
            "<|content_invoke_tool_json|>": 200049,
        }
        pieces = {
            10: "Inspecting file.",
            11: "read_file",
            12: '{"name":"read_file","args":{"path":"main.py"}}',
        }
        scripted = [200001, 200008, 10, 200010, 200001, 11, 200049, 12, 200010, 2]
    else:
        specials = {"<think>": 100, "</think>": 101, "<tool_call>": 102, "</tool_call>": 103}
        pieces = {
            10: "Inspecting file.",
            11: "\n\n",
            12: "\n<function=read_file>\n<parameter=path>\nmain.py\n</parameter>\n</function>\n",
        }
        scripted = [100, 10, 101, 11, 102, 12, 103, 2]

    tok = _MockControlTokenizer(pieces, specials)
    engine = _ScriptedEngine(tok, scripted, is_inkling2=is_inkling2)
    client = TestClient(create_app(engine))

    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
    ]

    # 1. Non-streaming JSON
    r_json = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Read main.py"}],
            "tools": tools,
            "stream": False,
        },
    )
    assert r_json.status_code == 200
    body = r_json.json()
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    assert choice["message"]["reasoning_content"] == "Inspecting file."
    assert len(choice["message"]["tool_calls"]) == 1
    tc = choice["message"]["tool_calls"][0]
    assert tc["type"] == "function"
    assert tc["function"]["name"] == "read_file"
    assert json.loads(tc["function"]["arguments"]) == {"path": "main.py"}
    assert "prompt_tokens_details" in body["usage"]

    # 2. Streaming SSE
    r_text = []
    c_text = []
    tc_deltas = []
    finish_reason = None
    saw_done = False
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Read main.py"}],
            "tools": tools,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if not line or not line.startswith("data: "):
                continue
            raw = line[6:]
            if raw == "[DONE]":
                saw_done = True
                break
            ev = json.loads(raw)
            if ev["choices"]:
                ch = ev["choices"][0]
                d = ch.get("delta") or {}
                if d.get("reasoning_content"):
                    r_text.append(d["reasoning_content"])
                if d.get("content"):
                    c_text.append(d["content"])
                if d.get("tool_calls"):
                    tc_deltas.extend(d["tool_calls"])
                if ch.get("finish_reason") is not None:
                    finish_reason = ch["finish_reason"]

    assert saw_done
    assert finish_reason == "tool_calls"
    assert "".join(r_text) == "Inspecting file."
    assert "".join(c_text) == ""
    assert len(tc_deltas) == 1
    assert tc_deltas[0]["index"] == 0
    assert tc_deltas[0]["function"]["name"] == "read_file"
    assert json.loads(tc_deltas[0]["function"]["arguments"]) == {"path": "main.py"}


def test_materialize_all_arrays_cross_thread_safe() -> None:
    """Lazy non-parameter helper arrays on a model must be materialized before Metal worker dispatch."""
    from concurrent.futures import ThreadPoolExecutor

    import mlx.core as mx

    from coastline_mlx.server import _materialize_all_arrays

    class _Holder:
        def __init__(self) -> None:
            # Build a lazy graph on the current (main) thread that is NOT inside nn.Module.state
            self.helper = mx.arange(16, dtype=mx.float32) * 2.0 + 1.0
            self.nested = [{"arr": mx.ones((4, 4), dtype=mx.float32) + 3.0}]

    holder = _Holder()
    _materialize_all_arrays(holder)
    mx.synchronize()

    def _use_on_worker() -> float:
        y = holder.helper + mx.sum(holder.nested[0]["arr"])
        mx.eval(y)
        return float(mx.sum(y).item())

    with ThreadPoolExecutor(max_workers=1) as ex:
        val = ex.submit(_use_on_worker).result()
    assert val > 0.0
