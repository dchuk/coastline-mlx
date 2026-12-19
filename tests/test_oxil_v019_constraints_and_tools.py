"""Comprehensive tests for Wave 5 Track D (`oxil v0.1.9`):
- Zero-dependency `JsonSchemaAutomaton` & upfront `validate_json_schema`
- Native Qwen4 `Qwen4ToolAutomaton`
- OpenAI & Anthropic constraint resolution (`resolve_openai_constraint`, `resolve_anthropic_constraint`)
- Think-aware `TwoPhaseConstrainedDecoder` (Phase A `<think>` + Phase B Tier 1/Tier 2 constrained sampling)
- P0.4 tool-parsing & `QwenStreamParser` hardening (literal `</function>`, omitted `</function>` & `</parameter>`,
  `is_valid_param_key`, tab/whitespace trimming, code-fenced JSON fallback, shadow-capture inside `<think>`,
  voluntary-EOS-only recovery)
- P0.4/P2.1/P0.5 server integration: premature empty-EOS suppression & recovery, Anthropic `usage` &
  `budget_tokens` -> effort mapping, HTTP 400 upfront validation & `<tools>` stripping, end-to-end constrained
  JSON & forced tool decoding on `/v1/chat/completions` & `/v1/messages`, and P0.5 HTTP 503 mid-prefill guard
  + tight-RAM interior checkpoint suppression.
"""

from __future__ import annotations

import asyncio
import json
import random
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Callable, Dict, Generator, List, Mapping, Optional, Sequence, Set, Tuple
from unittest import mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from coastline_mlx.constraints import (
    MAX_JSON_DEPTH,
    MAX_NFA_BRANCHES,
    ConstraintValidationError,
    JsonSchemaAutomaton,
    Qwen4ToolAutomaton,
    ResolvedConstraint,
    ThinkStep,
    ToolConstraintSpec,
    TwoPhaseConstrainedDecoder,
    resolve_anthropic_constraint,
    resolve_openai_constraint,
    validate_json_schema,
)
from coastline_mlx.mtp import StreamStep
from coastline_mlx.reclaim import (
    GIB,
    MemoryBudget,
    MemoryPressureLevel,
    MemoryPressureManager,
)
from coastline_mlx.server import (
    CoastlineEngine,
    MidPrefillMemoryPressureError,
    _parse_anthropic_thinking,
    create_app,
)
from coastline_mlx.tool_parsing import (
    QwenStreamParser,
    _strip_optional_code_fence,
    is_valid_param_key,
    parse_qwen4_tool_call,
)
from coastline_mlx.warm_cache import TurnTokenCache


# ==============================================================================
# Shared Helpers & Deterministic Lightweight Mocks (Zero Heavy Weights)
# ==============================================================================


def _accepts_full(aut: JsonSchemaAutomaton, text: str) -> bool:
    """Return True iff a fresh clone of `aut` accepts all UTF-8 bytes of `text` and reaches accepting state."""
    c = aut.clone()
    return c.advance_bytes(text.encode("utf-8")) and c.is_accepting()


def _assert_allowed_first_bytes_exact(aut: Any) -> None:
    """Verify O(1) `allowed_first_bytes()` matches brute-force single-byte stepping across all 256 byte values."""
    expected = frozenset(b for b in range(256) if aut.clone().step_byte(b))
    actual = aut.allowed_first_bytes()
    assert actual == expected, f"first-byte mask mismatch: diff={actual ^ expected}"


def _sample_openai_tools() -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch current weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string"},
                    },
                    "required": ["city"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Zero-argument health check",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        },
    ]


def _sample_anthropic_tools() -> List[Dict[str, Any]]:
    return [
        {
            "name": "get_weather",
            "description": "Fetch current weather",
            "input_schema": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string"},
                },
                "required": ["city"],
                "additionalProperties": False,
            },
        },
        {
            "name": "ping",
            "description": "Zero-argument health check",
            "input_schema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    ]


class _MockConstrainedTokenizer:
    """Lightweight deterministic tokenizer with explicit `_pieces`, control tokens, and chat template."""

    def __init__(
        self,
        pieces: Dict[int, str],
        specials: Optional[Dict[str, int]] = None,
        *,
        eos_token_id: int = 2,
        starts_in_thinking_default: bool = True,
    ) -> None:
        self._pieces: Dict[int, str] = dict(pieces)
        self._specials: Dict[str, int] = dict(
            specials
            if specials is not None
            else {
                "<bos>": 1,
                "<|im_end|>": eos_token_id,
                "<think>": 100,
                "</think>": 101,
                "<tool_call>": 102,
                "</tool_call>": 103,
            }
        )
        self._special_ids: Set[int] = set(self._specials.values())
        self.all_special_ids: Set[int] = set(self._special_ids)
        self.bos_token_id = self._specials.get("<bos>", 1)
        self.eos_token_id = eos_token_id
        self.chat_template = "mock-qwen4-jinja"
        self.model_max_length = 262_144
        self._starts_in_thinking_default = starts_in_thinking_default
        self.template_calls: List[Tuple[List[Dict[str, Any]], Dict[str, Any]]] = []
        self._text_to_id: Dict[str, int] = {v: k for k, v in self._pieces.items()}
        max_id = max(
            list(self._pieces.keys()) + list(self._special_ids) + [eos_token_id, 1],
        )
        self.vocab_size = max_id + 1

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        if tok_str in self._specials:
            return self._specials[tok_str]
        return self._text_to_id.get(tok_str, -1)

    def apply_chat_template(self, messages: List[Dict[str, Any]], **kwargs: Any) -> str:
        self.template_calls.append(([dict(m) for m in messages], dict(kwargs)))
        parts: List[str] = []
        tools = kwargs.get("tools")
        if tools:
            parts.append(f"<tools>{json.dumps(tools)}</tools>\n")
        for m in messages:
            parts.append(f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>\n")
        if kwargs.get("add_generation_prompt", True):
            en_think = kwargs.get("enable_thinking")
            eff = kwargs.get("reasoning_effort")
            use_think = (
                self._starts_in_thinking_default
                if en_think is None and eff is None
                else (en_think is not False and eff != "off")
            )
            if use_think:
                parts.append("<|im_start|>assistant\n<think>")
            else:
                parts.append("<|im_start|>assistant\n<think></think>")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if text in self._specials:
            return [self._specials[text]]
        if text in self._text_to_id:
            return [self._text_to_id[text]]
        return [3 + (ord(ch) % 16) for ch in text[:32]] or [1]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out: List[str] = []
        for raw_i in ids:
            i = int(raw_i)
            if skip_special_tokens and i in self._special_ids:
                continue
            if i in self._pieces:
                out.append(self._pieces[i])
            elif not skip_special_tokens:
                for k, v in self._specials.items():
                    if v == i:
                        out.append(k)
                        break
        return "".join(out)


def _build_rich_mock_tokenizer(*, starts_in_thinking_default: bool = True) -> Tuple[_MockConstrainedTokenizer, Dict[str, int]]:
    """Build a mock tokenizer with adversarial prose tokens, JSON tokens, and Qwen4 tool XML tokens."""
    pieces: Dict[int, str] = {}
    by_text: Dict[str, int] = {}

    def _add(tid: int, s: str) -> None:
        pieces[tid] = s
        by_text[s] = tid

    # Adversarial prose tokens (high logit in tests to prove constraint masking overrides them;
    # leading raw `\n`/`\t` ensures they are illegal BOTH outside and inside RFC-8259 JSON strings!)
    _add(10, "\nSure! Here is the answer: ")
    _add(11, "I think ")
    _add(12, "Paris is nice.")
    _add(13, "\tnot valid json")
    _add(14, "\ngarbage")
    # Useful multi-char & single-char JSON/XML tokens
    tokens = [
        "{",
        "}",
        "[",
        "]",
        ":",
        ",",
        '"',
        " ",
        "\n",
        "true",
        "false",
        "null",
        "city",
        "temp_c",
        "unit",
        "Paris",
        "London",
        "celsius",
        "21",
        "42",
        "ok",
        "<function=",
        "get_weather",
        "ping",
        ">",
        "<parameter=",
        "</parameter>",
        "</function>",
        "unknown_param",
        "unknown_tool",
        "</think>bad_suffix",
        "</think>{",
        "</think>\n",
    ]
    next_id = 20
    for s in tokens:
        while next_id in (100, 101, 102, 103):
            next_id += 1
        _add(next_id, s)
        next_id += 1

    tok = _MockConstrainedTokenizer(
        pieces,
        starts_in_thinking_default=starts_in_thinking_default,
    )
    by_text["<eos>"] = 2
    by_text["<think>"] = 100
    by_text["</think>"] = 101
    by_text["<tool_call>"] = 102
    by_text["</tool_call>"] = 103
    return tok, by_text


class _ScriptedLogitModel:
    """Callable mock model returning deterministic `[1, 1, V]` numpy logits for each forward step."""

    def __init__(
        self,
        vocab_size: int,
        logit_fn: Callable[[int, List[int]], np.ndarray],
    ) -> None:
        self.vocab_size = int(vocab_size)
        self._logit_fn = logit_fn
        self.step_count = 0
        self.seen_inputs: List[List[int]] = []
        self.kv_quant = "tq4"
        self.config = SimpleNamespace(max_position_embeddings=262_144)

    def make_cache(self) -> Any:
        return SimpleNamespace(offset=0)

    def forward_hidden(self, tok_2d: Any, cache: Any = None, last_only: bool = True) -> None:
        ids = [int(x) for x in np.asarray(tok_2d).reshape(-1).tolist()]
        if cache is not None and hasattr(cache, "offset"):
            cache.offset += len(ids)

    def __call__(self, tok_2d: Any, cache: Any = None, last_only: bool = True) -> np.ndarray:
        ids = [int(x) for x in np.asarray(tok_2d).reshape(-1).tolist()]
        self.seen_inputs.append(ids)
        if cache is not None and hasattr(cache, "offset"):
            cache.offset += len(ids)
        row = self._logit_fn(self.step_count, ids)
        self.step_count += 1
        return np.asarray(row, dtype=np.float32).reshape(1, 1, self.vocab_size)


class _TestEngine(CoastlineEngine):
    """Lightweight `CoastlineEngine` subclass for unit & HTTP integration tests without Metal weights."""

    def __init__(
        self,
        *,
        tokenizer: Any,
        model: Any = None,
        scripted_runs: Optional[List[List[int]]] = None,
        memory_manager: Optional[MemoryPressureManager] = None,
        on_prefill_progress: Optional[Callable[[Callable[[int, int, float], None]], None]] = None,
        cached_prefix_len: int = 0,
    ) -> None:
        self.model = model if model is not None else SimpleNamespace(
            kv_quant="tq4",
            config=SimpleNamespace(max_position_embeddings=262_144),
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
        self.tokenizer = tokenizer
        self.eos_token_ids = {2}
        self.model_id = "test-qwen4-v019"
        self.created_ts = 1700000000
        self.default_max_tokens = 128
        self.default_thinking_budget = None
        self.max_cache_gb = 0.5
        self._active_cancel_event = None
        self._session_index = None
        self._disk_cache = None
        self._session_pool = None
        self._memory_manager = memory_manager or MemoryPressureManager(
            MemoryBudget(ceiling_bytes=64 * GIB),
            footprint_fn=lambda: 1 * GIB,
            clear_cache_fn=lambda: None,
        )
        self._token_cache = TurnTokenCache()
        self._scripted_runs: List[List[int]] = list(scripted_runs or [[2]])
        self._run_idx = 0
        self._on_prefill_progress = on_prefill_progress
        self._cached_prefix_len = int(cached_prefix_len)
        self.make_step_iter_calls: List[Dict[str, Any]] = []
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
        min_p: float = 0.0,
        max_extra_checkpoints: Optional[int] = None,
    ) -> Generator[StreamStep, None, None]:
        self.make_step_iter_calls.append(
            {
                "prompt_ids": list(prompt_ids),
                "max_tokens": max_tokens,
                "min_p": min_p,
                "max_extra_checkpoints": max_extra_checkpoints,
            }
        )
        if self._on_prefill_progress is not None and progress_cb is not None:
            self._on_prefill_progress(progress_cb)
        idx = min(self._run_idx, len(self._scripted_runs) - 1)
        self._run_idx += 1
        seq = list(self._scripted_runs[idx])
        for step_i, tok in enumerate(seq[:max_tokens]):
            yield StreamStep(
                token=int(tok),
                prompt_tokens=len(prompt_ids),
                generation_tokens=step_i + 1,
                prompt_tps=250.0,
                generation_tps=80.0,
                peak_memory_gb=1.0,
            )


# ==============================================================================
# 1. `JsonSchemaAutomaton` & `validate_json_schema` Tests
# ==============================================================================


def test_json_schema_automaton_rfc8259_primitives_and_strings() -> None:
    # null
    aut_null = JsonSchemaAutomaton.from_schema({"type": "null"})
    assert _accepts_full(aut_null, "null")
    assert _accepts_full(aut_null, "  null \n")
    assert not _accepts_full(aut_null, "nul")
    assert not _accepts_full(aut_null, "false")
    _assert_allowed_first_bytes_exact(aut_null)

    # boolean
    aut_bool = JsonSchemaAutomaton.from_schema({"type": "boolean"})
    assert _accepts_full(aut_bool, "true")
    assert _accepts_full(aut_bool, "false")
    assert not _accepts_full(aut_bool, "True")
    assert not _accepts_full(aut_bool, "1")
    _assert_allowed_first_bytes_exact(aut_bool)

    # integer: rejects leading zeros, decimals, exponents
    aut_int = JsonSchemaAutomaton.from_schema({"type": "integer"})
    for good in ("0", "-0", "42", "-123456"):
        assert _accepts_full(aut_int, good), f"expected integer to accept {good!r}"
    for bad in ("01", "-01", "1.0", "1e2", "-", "", "+5", "1.5"):
        assert not _accepts_full(aut_int, bad), f"expected integer to reject {bad!r}"
    _assert_allowed_first_bytes_exact(aut_int)

    # number: accepts decimals and exponents, rejects malformed numbers
    aut_num = JsonSchemaAutomaton.from_schema({"type": "number"})
    for good in ("0", "-0.5", "3.14159", "1e10", "1.25E-3", "-2e+0"):
        assert _accepts_full(aut_num, good), f"expected number to accept {good!r}"
    for bad in ("01", ".5", "1.", "1e", "1e+", "NaN", "Infinity", "-"):
        assert not _accepts_full(aut_num, bad), f"expected number to reject {bad!r}"

    # string: escapes, surrogate pairs, multi-byte UTF-8, rejecting lone surrogates/control/bad UTF-8
    aut_str = JsonSchemaAutomaton.from_schema({"type": "string"})
    for good in (
        '""',
        '"hello world"',
        r'"\"\\\/\b\f\n\r\t"',
        r'"\u0041\u00e9"',
        r'"\uD83D\uDE00"',  # valid UTF-16 surrogate pair
        '"café € 😀"',  # 2-, 3-, and 4-byte UTF-8
    ):
        assert _accepts_full(aut_str, good), f"expected string to accept {good!r}"
    for bad in (
        '"unterminated',
        '"raw\nnewline"',
        '"raw\x00nul"',
        r'"\x41"',
        r'"\uD800"',  # lone high surrogate
        r'"\uDC00"',  # lone low surrogate
        r'"\uD800\u0041"',  # high surrogate followed by non-low
        r'"\u123"',  # truncated hex
    ):
        assert not _accepts_full(aut_str, bad), f"expected string to reject {bad!r}"

    # Invalid raw UTF-8 byte sequences (overlong encoding & stray continuation byte)
    c_overlong = aut_str.clone()
    assert c_overlong.step_byte(ord('"'))
    assert not c_overlong.advance_bytes(b"\xC0\xAF")
    c_cont = aut_str.clone()
    assert c_cont.step_byte(ord('"'))
    assert not c_cont.step_byte(0x80)


def test_json_schema_automaton_nested_objects_required_additional_properties_and_duplicates() -> None:
    schema = {
        "type": "object",
        "properties": {
            "user": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": "integer"},
                },
                "required": ["name"],
                "additionalProperties": False,
            },
            "meta": {
                "type": "object",
                "additionalProperties": {"type": "integer"},
            },
        },
        "required": ["user"],
        "additionalProperties": False,
    }
    aut = JsonSchemaAutomaton.from_schema(schema)
    assert _accepts_full(aut, '{"user":{"name":"Ada"}}')
    assert _accepts_full(aut, '{"user":{"name":"Ada","age":36},"meta":{"score":10,"rank":1}}')
    # Missing required key
    assert not _accepts_full(aut, "{}")
    assert not _accepts_full(aut, '{"user":{"age":36}}')
    # Unknown property under additionalProperties: false
    assert not _accepts_full(aut, '{"user":{"name":"Ada","extra":1}}')
    assert not _accepts_full(aut, '{"user":{"name":"Ada"},"unknown":true}')
    # Duplicate key rejected
    assert not _accepts_full(aut, '{"user":{"name":"Ada","name":"Grace"}}')
    # additionalProperties subschema violation
    assert not _accepts_full(aut, '{"user":{"name":"Ada"},"meta":{"score":"not_int"}}')

    # Check allowed_first_bytes mid-object (must forbid '}' until required 'user' emitted!)
    c = aut.clone()
    assert c.advance_bytes(b"{")
    _assert_allowed_first_bytes_exact(c)
    assert ord("}") not in c.allowed_first_bytes()
    assert ord('"') in c.allowed_first_bytes()


def test_json_schema_automaton_arrays_items_min_max_and_false_items() -> None:
    schema = {
        "type": "array",
        "items": {"type": "integer"},
        "minItems": 1,
        "maxItems": 3,
    }
    aut = JsonSchemaAutomaton.from_schema(schema)
    assert not _accepts_full(aut, "[]")
    assert _accepts_full(aut, "[1]")
    assert _accepts_full(aut, "[1, 2, 3]")
    assert not _accepts_full(aut, "[1, 2, 3, 4]")
    assert not _accepts_full(aut, '["bad"]')

    # After 3rd item, ',' must not be in allowed_first_bytes, only ']' and whitespace (and digits)
    c = aut.clone()
    assert c.advance_bytes(b"[1,2,3")
    _assert_allowed_first_bytes_exact(c)
    assert ord(",") not in c.allowed_first_bytes()
    assert ord("]") in c.allowed_first_bytes()

    # items: false with minItems: 0 allows ONLY empty array []
    aut_empty_only = JsonSchemaAutomaton.from_schema({"type": "array", "items": False})
    assert _accepts_full(aut_empty_only, "[]")
    assert not _accepts_full(aut_empty_only, "[1]")


def test_json_schema_automaton_const_enum_anyof_oneof_and_type_union() -> None:
    # const (canonical object & string)
    aut_const = JsonSchemaAutomaton.from_schema({"const": {"ok": True, "v": 1}})
    assert _accepts_full(aut_const, '{"ok":true,"v":1}')
    assert not _accepts_full(aut_const, '{"ok":false,"v":1}')

    # enum with prefix-overlapping numbers [1, 10, 100] and >40 entries (single-branch matcher!)
    large_enum = [1, 10, 100] + [f"opt_{i}" for i in range(45)]
    assert len(large_enum) > MAX_NFA_BRANCHES
    aut_enum = JsonSchemaAutomaton.from_schema({"enum": large_enum})
    assert _accepts_full(aut_enum, "1")
    assert _accepts_full(aut_enum, "10")
    assert _accepts_full(aut_enum, "100")
    assert _accepts_full(aut_enum, '"opt_44"')
    assert not _accepts_full(aut_enum, "1000")
    assert not _accepts_full(aut_enum, '"opt_99"')
    _assert_allowed_first_bytes_exact(aut_enum)

    # anyOf / oneOf with sibling merging + union `type: ["string", "null"]`
    discriminated = {
        "type": "object",
        "required": ["kind"],
        "anyOf": [
            {
                "properties": {
                    "kind": {"const": "text"},
                    "body": {"type": ["string", "null"]},
                },
                "required": ["body"],
                "additionalProperties": False,
            },
            {
                "properties": {
                    "kind": {"const": "num"},
                    "value": {"type": "integer"},
                },
                "required": ["value"],
                "additionalProperties": False,
            },
        ],
    }
    aut_union = JsonSchemaAutomaton.from_schema(discriminated)
    assert _accepts_full(aut_union, '{"kind":"text","body":"hi"}')
    assert _accepts_full(aut_union, '{"kind":"text","body":null}')
    assert _accepts_full(aut_union, '{"kind":"num","value":7}')
    assert not _accepts_full(aut_union, '{"kind":"text","value":7}')
    assert not _accepts_full(aut_union, '{"kind":"num","body":"hi"}')

    # oneOf basic check
    aut_oneof = JsonSchemaAutomaton.from_schema({"oneOf": [{"type": "integer"}, {"type": "boolean"}]})
    assert _accepts_full(aut_oneof, "9")
    assert _accepts_full(aut_oneof, "false")
    assert not _accepts_full(aut_oneof, '"str"')


def test_json_schema_automaton_recursive_refs_rfc6901_and_depth_cap_lookahead() -> None:
    # Recursive linked list with $defs + root `#` and depth cap lookahead forcing base case `null`
    schema = {
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "val": {"type": "integer"},
                    "next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]},
                },
                "required": ["val", "next"],
                "additionalProperties": False,
            }
        },
        "$ref": "#/$defs/Node",
    }
    aut = JsonSchemaAutomaton.from_schema(schema, max_depth=3)
    assert _accepts_full(aut, '{"val":1,"next":null}')
    assert _accepts_full(aut, '{"val":1,"next":{"val":2,"next":{"val":3,"next":null}}}')
    # At depth 3, opening a 4th nested object MUST be rejected so we cannot dead-end!
    assert not _accepts_full(
        aut,
        '{"val":1,"next":{"val":2,"next":{"val":3,"next":{"val":4,"next":null}}}}',
    )
    c = aut.clone()
    assert c.advance_bytes(b'{"val":1,"next":{"val":2,"next":{"val":3,"next":')
    _assert_allowed_first_bytes_exact(c)
    assert ord("{") not in c.allowed_first_bytes()
    assert ord("n") in c.allowed_first_bytes()

    # Legacy #/definitions + RFC 6901 percent-encoding (%20) & tilde escaping (~1 -> '/')
    escaped_ref_schema = {
        "definitions": {
            "my item/1": {"type": "boolean"},
        },
        "$ref": "#/definitions/my%20item~11",
    }
    aut_ref = JsonSchemaAutomaton.from_schema(escaped_ref_schema)
    assert _accepts_full(aut_ref, "true")
    assert not _accepts_full(aut_ref, "123")

    # Boolean schema `true` accepts any JSON value
    aut_true = JsonSchemaAutomaton.from_schema(True)
    for sample in ("null", "true", "42", '"hi"', "[1,2]", '{"a":1}'):
        assert _accepts_full(aut_true, sample)


def test_validate_json_schema_rejects_unsatisfiable_and_invalid_schemas() -> None:
    invalid_cases = [
        # false root schema
        False,
        # minItems > maxItems
        {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 2},
        # additionalProperties: false with undeclared required key
        {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a", "missing_key"],
            "additionalProperties": False,
        },
        # unresolved $ref
        {"$ref": "#/$defs/DoesNotExist"},
        # pure unbreakable recursive cycle (no base case)
        {
            "$defs": {
                "Loop": {
                    "type": "object",
                    "properties": {"child": {"$ref": "#/$defs/Loop"}},
                    "required": ["child"],
                }
            },
            "$ref": "#/$defs/Loop",
        },
        # items: false with minItems > 0
        {"type": "array", "items": False, "minItems": 1},
        # empty enum
        {"enum": []},
        # unsupported external $ref
        {"$ref": "https://example.com/schema.json"},
    ]
    for bad in invalid_cases:
        with pytest.raises(ConstraintValidationError):
            validate_json_schema(bad)

    # Nesting depth > MAX_JSON_DEPTH (32): 34 required nested objects
    deep: Dict[str, Any] = {"type": "string"}
    for _ in range(MAX_JSON_DEPTH + 2):
        deep = {"type": "object", "properties": {"a": deep}, "required": ["a"]}
    with pytest.raises(ConstraintValidationError):
        validate_json_schema(deep)


# ==============================================================================
# 2. `Qwen4ToolAutomaton` Tests
# ==============================================================================


def test_qwen4_tool_automaton_single_required_closed_and_forbids_fn_close_in_value() -> None:
    spec = ToolConstraintSpec(
        name="get_weather",
        required_params=["city"],
        allowed_params={"city", "unit"},
    )
    # Control-token mode (`<tool_call>`=102, `</tool_call>`=103)
    aut = Qwen4ToolAutomaton([spec], allow_multiple=False, tool_open_id=102, tool_close_id=103)
    assert not aut.is_accepting()
    _assert_allowed_first_bytes_exact(aut)

    # Cannot emit EOS or prose before <tool_call>
    assert not aut.can_accept_token(2, b"", is_eos=True)
    assert not aut.can_accept_token(10, b"Hello")
    assert aut.advance_token(102, b"")  # <tool_call>
    assert aut.advance_bytes(b"\n<function=get_weather>\n")

    # Required parameter `city` not yet emitted -> cannot close `</function>`!
    assert not aut.can_accept_bytes(b"</function>")
    # Unknown parameter rejected under closed `allowed_params`
    assert not aut.can_accept_bytes(b"<parameter=secret>")

    # Emit required `city` parameter
    assert aut.advance_bytes(b"<parameter=city>\n")
    # Parameter value MUST forbid `</function>` and control chars (\x00, \x7f)
    assert not aut.can_accept_bytes(b"Paris</function>")
    assert not aut.can_accept_bytes(b"Paris\x00")
    assert not aut.can_accept_bytes(b"Paris\x7f")
    # Special token rejected inside param value
    assert not aut.can_accept_token(999, b"x", is_special=True)

    assert aut.advance_bytes(b"Paris\n</parameter>\n")
    # Duplicate `city` rejected
    assert not aut.can_accept_bytes(b"<parameter=city>")
    # Optional `unit` allowed
    assert aut.can_accept_bytes(b"<parameter=unit>\ncelsius\n</parameter>\n</function>")
    # Closing `</function>` now allowed since required `city` was emitted
    assert aut.advance_bytes(b"</function>\n")
    assert not aut.is_accepting()  # must still emit </tool_call>
    assert aut.advance_token(103, b"")  # </tool_call>
    assert aut.is_accepting()
    assert aut.can_accept_token(2, b"", is_eos=True)
    # `allow_multiple=False` forbids a second `<tool_call>`
    assert not aut.can_accept_token(102, b"")

    # Roundtrip XML body with `parse_qwen4_tool_call`
    parsed = parse_qwen4_tool_call(
        "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n",
        "call_0",
    )
    assert parsed is not None
    assert parsed.name == "get_weather"
    assert parsed.arguments == {"city": "Paris"}


def test_qwen4_tool_automaton_zero_arg_and_allow_multiple_literal_mode() -> None:
    zero_arg = ToolConstraintSpec(name="ping", required_params=[], allowed_params=set())
    aut_zero = Qwen4ToolAutomaton([zero_arg], allow_multiple=False)
    assert aut_zero.advance_bytes(b"<tool_call>\n<function=ping>\n")
    # 0-arg closed tool MUST forbid `<parameter=`
    assert not aut_zero.can_accept_bytes(b"<parameter=")
    assert aut_zero.advance_bytes(b"</function>\n</tool_call>")
    assert aut_zero.is_accepting()

    # `allow_multiple=True` permits back-to-back calls
    aut_multi = Qwen4ToolAutomaton([zero_arg], allow_multiple=True)
    assert aut_multi.advance_bytes(
        b"<tool_call>\n<function=ping>\n</function>\n</tool_call>\n"
        b"<tool_call>\n<function=ping>\n</function>\n</tool_call>"
    )
    assert aut_multi.is_accepting()


# ==============================================================================
# 3. `resolve_openai_constraint` & `resolve_anthropic_constraint` Tests
# ==============================================================================


def test_resolve_openai_constraint_all_forms_conflicts_and_strip_tools() -> None:
    tools = _sample_openai_tools()

    # Default / text / auto
    c_none = resolve_openai_constraint(None, None, tools)
    assert c_none.kind == "none" and not c_none.is_active and not c_none.strip_tools

    c_text = resolve_openai_constraint({"type": "text"}, "auto", tools)
    assert c_text.kind == "none" and not c_text.strip_tools

    # tool_choice="none" & {"type": "none"} strip tools
    assert resolve_openai_constraint(None, "none", tools).strip_tools is True
    assert resolve_openai_constraint(None, {"type": "none"}, tools).strip_tools is True

    # JSON response_format sets strip_tools=True even when tools are passed
    c_json_obj = resolve_openai_constraint({"type": "json_object"}, None, tools)
    assert c_json_obj.kind == "json_object" and c_json_obj.is_active and c_json_obj.strip_tools

    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    c_js = resolve_openai_constraint(
        {"type": "json_schema", "json_schema": {"name": "res", "strict": True, "schema": schema}},
        "auto",
        tools,
    )
    assert c_js.kind == "json_schema" and c_js.schema == schema and c_js.strip_tools is True

    # Top-level `schema` fallback
    c_js_top = resolve_openai_constraint({"type": "json_schema", "schema": schema}, None, None)
    assert c_js_top.kind == "json_schema" and c_js_top.schema == schema

    # Forced tool_choice forms (required, function, tool, omitted type)
    c_req = resolve_openai_constraint(None, "required", tools, parallel_tool_calls=True)
    assert c_req.kind == "tool" and len(c_req.tools) == 2 and c_req.allow_multiple is True and not c_req.strip_tools
    assert c_req.tools[0].required_params == ["city"]
    assert c_req.tools[0].allowed_params == {"city", "unit"}
    assert c_req.tools[1].allowed_params == set()  # 0-arg closed tool preserves empty set!

    c_fn = resolve_openai_constraint(
        None,
        {"type": "function", "function": {"name": "get_weather"}},
        tools,
        parallel_tool_calls=False,
    )
    assert c_fn.kind == "tool" and [t.name for t in c_fn.tools] == ["get_weather"] and c_fn.allow_multiple is False

    # Tolerate omitted `type` when `"function"` or `"name"` present
    c_omitted_fn = resolve_openai_constraint(None, {"function": {"name": "ping"}}, tools)
    assert c_omitted_fn.kind == "tool" and [t.name for t in c_omitted_fn.tools] == ["ping"]
    c_omitted_name = resolve_openai_constraint(None, {"name": "ping"}, tools)
    assert c_omitted_name.kind == "tool" and [t.name for t in c_omitted_name.tools] == ["ping"]

    # Conflicts & invalid inputs -> ConstraintValidationError
    with pytest.raises(ConstraintValidationError):
        resolve_openai_constraint({"type": "json_object"}, "required", tools)
    with pytest.raises(ConstraintValidationError):
        resolve_openai_constraint(
            {"type": "json_schema", "schema": schema},
            {"type": "function", "function": {"name": "ping"}},
            tools,
        )
    with pytest.raises(ConstraintValidationError):
        resolve_openai_constraint(None, "unknown_mode", tools)
    with pytest.raises(ConstraintValidationError):
        resolve_openai_constraint(None, "", tools)
    with pytest.raises(ConstraintValidationError):
        resolve_openai_constraint(None, {"type": "function", "function": {"name": "nope"}}, tools)
    with pytest.raises(ConstraintValidationError):
        resolve_openai_constraint(None, "required", [])
    # Duplicate declared tool names rejected
    with pytest.raises(ConstraintValidationError):
        resolve_openai_constraint(None, "required", [tools[0], tools[0]])
    # Non-object tool parameters schema rejected
    bad_tool = [
        {"type": "function", "function": {"name": "bad", "parameters": {"type": "string"}}}
    ]
    with pytest.raises(ConstraintValidationError):
        resolve_openai_constraint(None, "required", bad_tool)


def test_resolve_anthropic_constraint_all_forms_and_conflicts() -> None:
    tools = _sample_anthropic_tools()
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]}

    assert resolve_anthropic_constraint(None, None, tools).kind == "none"
    assert resolve_anthropic_constraint({"format": {"type": "text"}}, {"type": "auto"}, tools).kind == "none"
    assert resolve_anthropic_constraint(None, {"type": "none"}, tools).strip_tools is True

    c_json = resolve_anthropic_constraint(
        {"format": {"type": "json_schema", "schema": schema}},
        None,
        tools,
    )
    assert c_json.kind == "json_schema" and c_json.schema == schema and c_json.strip_tools is True

    c_any = resolve_anthropic_constraint(
        None,
        {"type": "any", "disable_parallel_tool_use": True},
        tools,
    )
    assert c_any.kind == "tool" and len(c_any.tools) == 2 and c_any.allow_multiple is False

    c_any_par = resolve_anthropic_constraint(
        None,
        {"type": "any", "disable_parallel_tool_use": False},
        tools,
    )
    assert c_any_par.kind == "tool" and len(c_any_par.tools) == 2 and c_any_par.allow_multiple is True

    c_tool = resolve_anthropic_constraint(
        None,
        {"type": "tool", "name": "get_weather", "disable_parallel_tool_use": False},
        tools,
    )
    assert c_tool.kind == "tool" and [t.name for t in c_tool.tools] == ["get_weather"] and c_tool.allow_multiple is False

    # Conflict: forced tool_choice + JSON output_config.format
    with pytest.raises(ConstraintValidationError):
        resolve_anthropic_constraint(
            {"format": {"type": "json_object"}},
            {"type": "any"},
            tools,
        )
    # Undeclared tool
    with pytest.raises(ConstraintValidationError):
        resolve_anthropic_constraint(None, {"type": "tool", "name": "missing"}, tools)


# ==============================================================================
# 4. `TwoPhaseConstrainedDecoder` Tests (Phase A + Phase B + Adversarial Logits)
# ==============================================================================


def test_two_phase_decoder_phase_a_preview_and_phase_b_adversarial_json() -> None:
    tok, ids = _build_rich_mock_tokenizer()
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}, "temp_c": {"type": "integer"}},
        "required": ["city", "temp_c"],
        "additionalProperties": False,
    }
    constraint = resolve_openai_constraint(
        {"type": "json_schema", "schema": schema}, None, None
    )
    dec = TwoPhaseConstrainedDecoder(tok, constraint, eos_token_ids={2}, starts_in_thinking=True)
    assert dec.in_think is True
    assert not dec.is_accepting()

    # Phase A: allows arbitrary prose / broken JSON, blocks premature EOS, <tool_call>, invalid </think>+suffix
    assert dec.preview_think_token(ids["I think "]) == ThinkStep.ALLOW
    assert dec.preview_think_token(ids["\tnot valid json"]) == ThinkStep.ALLOW
    assert dec.preview_think_token(ids["<eos>"]) == ThinkStep.REJECT_AND_FORCE_CLOSE
    assert dec.preview_think_token(ids["<tool_call>"]) == ThinkStep.REJECT_AND_FORCE_CLOSE
    assert dec.preview_think_token(ids["</think>bad_suffix"]) == ThinkStep.REJECT_AND_FORCE_CLOSE
    assert dec.preview_think_token(ids["</think>"]) == ThinkStep.TRANSITION_CLEAN
    assert dec.preview_think_token(ids["</think>{"]) == ThinkStep.TRANSITION_CLEAN

    # Advance through Phase A into Phase B
    assert dec.advance_token(ids["I think "])
    assert dec.in_think is True
    assert dec.advance_token(ids["</think>"])
    assert dec.in_think is False

    # Phase B: adversarial logits where invalid prose & premature EOS have huge +100 logits!
    target_seq = [
        ids["{"],
        ids['"'],
        ids["city"],
        ids['"'],
        ids[":"],
        ids['"'],
        ids["Paris"],
        ids['"'],
        ids[","],
        ids['"'],
        ids["temp_c"],
        ids['"'],
        ids[":"],
        ids["21"],
        ids["}"],
        ids["<eos>"],
    ]
    out_ids: List[int] = []
    for want in target_seq:
        logits = np.full(tok.vocab_size, -50.0, dtype=np.float32)
        logits[ids["\nSure! Here is the answer: "]] = 100.0
        logits[ids["\tnot valid json"]] = 99.0
        logits[ids["<eos>"]] = 90.0  # premature EOS must be blocked until JSON completes!
        logits[want] = 5.0
        chosen = dec.constrain_and_sample(
            logits, temp=0.0, top_p=0.95, top_k=20, min_p=0.0, rng=random.Random(7)
        )
        assert chosen == want
        assert dec.advance_token(chosen)
        if chosen == ids["<eos>"]:
            break
        out_ids.append(chosen)

    decoded = tok.decode(out_ids, skip_special_tokens=True)
    assert json.loads(decoded) == {"city": "Paris", "temp_c": 21}


def test_two_phase_decoder_sampled_min_p_and_presence_penalty() -> None:
    tok, ids = _build_rich_mock_tokenizer()
    constraint = resolve_openai_constraint(
        {"type": "json_schema", "schema": {"type": "boolean"}}, None, None
    )
    dec = TwoPhaseConstrainedDecoder(tok, constraint, eos_token_ids={2}, starts_in_thinking=False)
    logits = np.full(tok.vocab_size, -50.0, dtype=np.float32)
    logits[ids["\ngarbage"]] = 50.0
    logits[ids["true"]] = 10.0
    logits[ids["false"]] = 2.0  # far below min_p=0.5 of top valid prob

    # With min_p=0.5, `false` (exp(-8) ~ 3e-4 relative) is pruned and `true` must always be chosen
    for seed in range(5):
        tid = dec.constrain_and_sample(
            logits, temp=1.0, top_p=1.0, top_k=20, min_p=0.5, rng=random.Random(seed)
        )
        assert tid == ids["true"]

    # With strong presence_penalty on `true`, greedy switches to `false`
    logits_close = np.full(tok.vocab_size, -50.0, dtype=np.float32)
    logits_close[ids["true"]] = 5.0
    logits_close[ids["false"]] = 4.5
    tid_pen = dec.constrain_and_sample(
        logits_close,
        temp=0.0,
        presence_penalty=2.0,
        seen_tokens={ids["true"]},
    )
    assert tid_pen == ids["false"]


# ==============================================================================
# 5. P0.4 Tool-Parsing & `QwenStreamParser` Hardening Tests
# ==============================================================================


def test_p04_literal_fn_close_in_param_and_omitted_closing_tags_recovery() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                },
            },
        }
    ]

    # 1. Literal `</function>` inside parameter value MUST NOT truncate!
    inner_lit = (
        "\n<function=write_file>\n"
        "<parameter=path>\ntest.xml\n</parameter>\n"
        "<parameter=content>\n<doc></function>after</doc>\n</parameter>\n"
        "</function>\n"
    )
    tc_lit = parse_qwen4_tool_call(inner_lit, "call_lit", declared_tools=tools)
    assert tc_lit is not None
    assert tc_lit.name == "write_file"
    assert tc_lit.arguments == {"path": "test.xml", "content": "<doc></function>after</doc>"}

    # 2. Omitted closing `</function>` recovered when declared (or when `<parameter=` present & tools=None)
    inner_no_fn_close = (
        "\t<function=write_file>\n"
        "<parameter= path >\napp.py\n</parameter>\n"
        "<parameter= limit >\n25\n</parameter>\t"
    )
    tc_no_close = parse_qwen4_tool_call(inner_no_fn_close, "call_nc", declared_tools=tools)
    assert tc_no_close is not None
    assert tc_no_close.arguments == {"path": "app.py", "limit": 25}

    # Omitted `</function>` with undeclared tool rejected when `declared_tools` is provided
    tc_undecl = parse_qwen4_tool_call(
        "<function=evil_tool>\n<parameter=x>\n1\n</parameter>",
        "call_u",
        declared_tools=tools,
    )
    assert tc_undecl is None

    # Omitted `</function>` with empty body accepted when declared_tools=None
    tc_empty_no_close = parse_qwen4_tool_call("<function=ping>\n", "call_emp")
    assert tc_empty_no_close is not None and tc_empty_no_close.name == "ping" and tc_empty_no_close.arguments == {}

    # 3. Omitted `</parameter>` recovered up to next line-anchored `\n<parameter=KNOWN_KEY>` or end-of-body!
    inner_no_p_close = (
        "<function=write_file>\n"
        "<parameter=path>\nsrc/a.py\n"
        "<parameter=content>\nline1\n<parameter=not_a_known_key>\nline2\n"
        "</function>"
    )
    tc_no_p = parse_qwen4_tool_call(inner_no_p_close, "call_np", declared_tools=tools)
    assert tc_no_p is not None
    assert tc_no_p.arguments["path"] == "src/a.py"
    assert tc_no_p.arguments["content"] == "line1\n<parameter=not_a_known_key>\nline2"


def test_p04_param_key_validation_code_fence_and_json_fallback() -> None:
    assert is_valid_param_key("path") is True
    assert is_valid_param_key("max_items-2") is True
    for bad in ("", "has space", "a\tb", 'a"b', "a'b", "a<b", "a{b", "a}b"):
        assert is_valid_param_key(bad) is False

    fenced = '```json\n{"name": "get_weather", "parameters": {"city": "Tokyo"}}\n```'
    assert _strip_optional_code_fence(fenced) == '{"name": "get_weather", "parameters": {"city": "Tokyo"}}'

    tools = _sample_openai_tools()
    # Accepts `parameters`, `input`, and stringified JSON `arguments`
    tc_params = parse_qwen4_tool_call(fenced, "c1", declared_tools=tools)
    assert tc_params is not None and tc_params.name == "get_weather" and tc_params.arguments == {"city": "Tokyo"}

    tc_input = parse_qwen4_tool_call(
        '{"name": "get_weather", "input": "{\\"city\\": \\"Osaka\\"}"}',
        "c2",
        declared_tools=tools,
    )
    assert tc_input is not None and tc_input.arguments == {"city": "Osaka"}

    # Rejects undeclared tool name when `declared_tools` is provided and non-empty
    tc_bad = parse_qwen4_tool_call(
        '{"name": "undeclared_fn", "arguments": {"x": 1}}',
        "c3",
        declared_tools=tools,
    )
    assert tc_bad is None


def test_p04_qwen_stream_parser_think_shadow_capture_and_voluntary_eos_recovery() -> None:
    tools = _sample_openai_tools()
    specials = {"<think>": 100, "</think>": 101, "<tool_call>": 102, "</tool_call>": 103}
    pieces = {
        10: "Let me plan: ",
        11: "\n<function=get_weather>\n<parameter=city>\nBerlin\n</parameter>\n</function>\n",
        12: "Actually I will just reply directly.",
        13: "\n<function=undeclared_fn>\n<parameter=a>\n1\n</parameter>\n</function>\n",
        14: "\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>",
    }
    tok = _MockConstrainedTokenizer(pieces, specials)

    # Case 1: `<tool_call>` inside `<think>` NEVER transitions to live tool_call and is DISCARDED on `</think>`!
    p1 = QwenStreamParser(tok, starts_in_thinking=True, parse_tools=True, declared_tools=tools)
    r_all, c_all, tc_all = [], [], []
    for tid in [10, 102, 11, 103]:
        step = p1.push_token(tid)
        assert p1.mode == "thinking"  # NEVER left thinking!
        r_all.append(step.reasoning)
        c_all.append(step.content)
        tc_all.extend(step.tool_calls)
    assert len(tc_all) == 0  # not emitted live while thinking!
    # Now `</think>` arrives followed by normal content -> shadow body must be discarded!
    for tid in [101, 12]:
        step = p1.push_token(tid)
        r_all.append(step.reasoning)
        c_all.append(step.content)
        tc_all.extend(step.tool_calls)
    fin1 = p1.finish(voluntary_eos=True)
    tc_all.extend(fin1.tool_calls)
    assert "<tool_call>" in "".join(r_all)
    assert "".join(c_all) + fin1.content == "Actually I will just reply directly."
    assert len(tc_all) == 0

    # Case 2: Model forgot `</think>` and ended voluntarily with declared `<tool_call>` in thinking -> RECOVER!
    p2 = QwenStreamParser(tok, starts_in_thinking=True, parse_tools=True, declared_tools=tools)
    for tid in [10, 102, 11, 103]:
        p2.push_token(tid)
    fin2 = p2.finish(voluntary_eos=True)
    assert len(fin2.tool_calls) == 1
    assert fin2.tool_calls[0].name == "get_weather"
    assert fin2.tool_calls[0].arguments == {"city": "Berlin"}

    # Case 3: Same forgot-`</think>` shadow tool, but truncated (`voluntary_eos=False`, i.e. `max_tokens`) -> NEVER recover!
    p3 = QwenStreamParser(tok, starts_in_thinking=True, parse_tools=True, declared_tools=tools)
    for tid in [10, 102, 11, 103]:
        p3.push_token(tid)
    fin3 = p3.finish(voluntary_eos=False)
    assert len(fin3.tool_calls) == 0

    # Case 4: Shadow tool inside thinking with UNDECLARED tool name -> NEVER recover even on voluntary EOS!
    p4 = QwenStreamParser(tok, starts_in_thinking=True, parse_tools=True, declared_tools=tools)
    for tid in [10, 102, 13, 103]:
        p4.push_token(tid)
    fin4 = p4.finish(voluntary_eos=True)
    assert len(fin4.tool_calls) == 0

    # Case 5: Unclosed live `<tool_call>` after `</think>`:
    #   - voluntary_eos=True (default `finish()`) -> recovers!
    #   - voluntary_eos=False (`max_tokens`) -> emits raw text, does NOT execute!
    p5_vol = QwenStreamParser(tok, starts_in_thinking=True, parse_tools=True, declared_tools=tools)
    for tid in [101, 102, 14]:
        p5_vol.push_token(tid)
    fin5_vol = p5_vol.finish()  # default voluntary_eos=True backwards compatibility
    assert len(fin5_vol.tool_calls) == 1
    assert fin5_vol.tool_calls[0].arguments == {"city": "Rome"}

    p5_len = QwenStreamParser(tok, starts_in_thinking=True, parse_tools=True, declared_tools=tools)
    for tid in [101, 102, 14]:
        p5_len.push_token(tid)
    fin5_len = p5_len.finish(voluntary_eos=False)
    assert len(fin5_len.tool_calls) == 0
    assert "<tool_call>" in fin5_len.content


# ==============================================================================
# 6. Server Integration Tests: Empty-EOS Recovery, Anthropic Usage/Budget,
#    HTTP 400 Constraints, End-to-End Constrained Decode, P0.5 HTTP 503 & Checkpoints
# ==============================================================================


def test_server_empty_eos_suppression_and_once_per_turn_recovery() -> None:
    tok, ids = _build_rich_mock_tokenizer(starts_in_thinking_default=True)
    # Add full tool body token for recovery continuation
    body_id = tok.vocab_size
    tok._pieces[body_id] = "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n"
    tok.vocab_size += 1

    # Mock callable model returns EOS (+50) > <tool_call> (+10) to verify EOS is masked to -inf during recovery!
    def _recovery_logits(_step: int, _in_ids: List[int]) -> np.ndarray:
        row = np.full(tok.vocab_size, -50.0, dtype=np.float32)
        row[ids["<eos>"]] = 50.0
        row[ids["<tool_call>"]] = 10.0
        return row

    # Case A: Token 1 is EOS while in `<think>` -> injects `</think>`, resamples `<tool_call>` (masking EOS),
    # then continues with `[body_id, </tool_call>, EOS]`!
    model_a = _ScriptedLogitModel(tok.vocab_size, _recovery_logits)
    eng_a = _TestEngine(
        tokenizer=tok,
        model=model_a,
        scripted_runs=[[ids["<eos>"]], [body_id, ids["</tool_call>"], ids["<eos>"]]],
    )
    client_a = TestClient(create_app(eng_a))
    try:
        r = client_a.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Weather in Paris?"}],
                "tools": _sample_openai_tools(),
                "stream": False,
            },
        )
        assert r.status_code == 200
        choice = r.json()["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert len(choice["message"]["tool_calls"]) == 1
        assert choice["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}
        # Confirm `</think>` (101) was injected into the prompt before recovery prefill!
        assert model_a.seen_inputs[-1][-1] == ids["</think>"]
    finally:
        eng_a.close()

    # Case B: Token 1 is EOS when NOT in thinking -> injects `"\n"`, recovers once;
    # if 2nd run ALSO immediately yields EOS while resampled token is whitespace, stops cleanly (once-only guard)!
    def _ws_recovery_logits(_step: int, _in_ids: List[int]) -> np.ndarray:
        row = np.full(tok.vocab_size, -50.0, dtype=np.float32)
        row[ids["<eos>"]] = 50.0
        row[ids[" "]] = 10.0
        return row

    model_b = _ScriptedLogitModel(tok.vocab_size, _ws_recovery_logits)
    eng_b = _TestEngine(
        tokenizer=tok,
        model=model_b,
        scripted_runs=[[ids["<eos>"]], [ids["<eos>"]], [ids["<eos>"]]],
    )
    client_b = TestClient(create_app(eng_b))
    try:
        r_b = client_b.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "tools": _sample_openai_tools(),
                "enable_thinking": False,
                "stream": False,
            },
        )
        assert r_b.status_code == 200
        assert r_b.json()["choices"][0]["finish_reason"] == "stop"
        # Recovery ran strictly ONCE (`model_b.step_count == 1`, `len(make_step_iter_calls) == 2`)
        assert model_b.step_count == 1
        assert len(eng_b.make_step_iter_calls) == 2
        assert model_b.seen_inputs[-1][-1] == ids["\n"]
    finally:
        eng_b.close()


def test_server_anthropic_usage_fields_and_budget_tokens_effort_mapping() -> None:
    # 1. `_parse_anthropic_thinking` budget_tokens -> effort mapping
    assert _parse_anthropic_thinking({"type": "enabled", "budget_tokens": 0}) == (False, "off", None)
    assert _parse_anthropic_thinking({"type": "enabled", "budget_tokens": 1}) == (True, "low", 1)
    assert _parse_anthropic_thinking({"type": "enabled", "budget_tokens": 2048}) == (True, "low", 2048)
    assert _parse_anthropic_thinking({"type": "enabled", "budget_tokens": 2049}) == (True, "high", 2049)
    assert _parse_anthropic_thinking({"type": "enabled", "budget_tokens": 16384}) == (True, "high", 16384)
    assert _parse_anthropic_thinking({"type": "enabled", "budget_tokens": 16385}) == (True, "xhigh", 16385)
    assert _parse_anthropic_thinking({"type": "adaptive"}) == (True, "high", None)
    assert _parse_anthropic_thinking({"type": "enabled", "budget_tokens": 100}, {"effort": "max"}) == (
        True,
        "max",
        100,
    )

    # 2. Anthropic non-streaming & SSE `usage` (`cache_creation_input_tokens: 0` + full `message_delta.usage`)
    tok, ids = _build_rich_mock_tokenizer(starts_in_thinking_default=False)
    eng = _TestEngine(
        tokenizer=tok,
        scripted_runs=[
            [ids["I think "], ids["</think>"], ids["ok"], ids["<eos>"]],
            [ids["ok"], ids["<eos>"]],
        ],
    )
    client = TestClient(create_app(eng))
    try:
        r_json = client.post(
            "/v1/messages",
            json={
                "messages": [{"role": "user", "content": "Say ok"}],
                "max_tokens": 16,
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "stream": False,
            },
        )
        assert r_json.status_code == 200
        # Verify budget_tokens=1024 mapped to `low` reasoning_effort on prompt template!
        assert tok.template_calls[-1][1].get("reasoning_effort") == "low"
        usage = r_json.json()["usage"]
        assert usage["cache_creation_input_tokens"] == 0
        assert usage["cache_read_input_tokens"] == 0
        assert usage["input_tokens"] > 0
        assert usage["output_tokens"] == 3

        # Streaming SSE: check BOTH `message_start` AND `message_delta` usage objects!
        events: List[Tuple[str, Dict[str, Any]]] = []
        with client.stream(
            "POST",
            "/v1/messages",
            json={
                "messages": [{"role": "user", "content": "Say ok"}],
                "max_tokens": 16,
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            cur_event = ""
            for line in resp.iter_lines():
                if line.startswith("event: "):
                    cur_event = line[7:].strip()
                elif line.startswith("data: "):
                    events.append((cur_event, json.loads(line[6:])))

        msg_starts = [d for ev, d in events if ev == "message_start"]
        msg_deltas = [d for ev, d in events if ev == "message_delta"]
        assert len(msg_starts) == 1 and len(msg_deltas) == 1
        start_usage = msg_starts[0]["message"]["usage"]
        assert start_usage["cache_creation_input_tokens"] == 0
        assert "cache_read_input_tokens" in start_usage
        delta_usage = msg_deltas[0]["usage"]
        assert delta_usage["cache_creation_input_tokens"] == 0
        assert "input_tokens" in delta_usage
        assert "cache_read_input_tokens" in delta_usage
        assert delta_usage["output_tokens"] == 1
    finally:
        eng.close()


def test_server_http_400_constraint_validation_and_strip_tools() -> None:
    tok, ids = _build_rich_mock_tokenizer(starts_in_thinking_default=False)
    eng = _TestEngine(tokenizer=tok, scripted_runs=[[ids["ok"], ids["<eos>"]] for _ in range(6)])
    client = TestClient(create_app(eng))
    try:
        # Invalid/conflicting constraints return HTTP 400 BEFORE reaching engine!
        r_bad_oai = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "tools": _sample_openai_tools(),
                "tool_choice": "required",
                "response_format": {"type": "json_object"},
            },
        )
        assert r_bad_oai.status_code == 400
        assert r_bad_oai.json()["error"]["type"] == "invalid_request_error"
        assert len(eng.make_step_iter_calls) == 0

        r_bad_anth = client.post(
            "/v1/messages",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 16,
                "tools": _sample_anthropic_tools(),
                "tool_choice": {"type": "tool", "name": "nonexistent"},
            },
        )
        assert r_bad_anth.status_code == 400
        assert r_bad_anth.json()["error"]["type"] == "invalid_request_error"
        assert len(eng.make_step_iter_calls) == 0

        # `tool_choice: {"type": "none"}` strips `<tools>` from prompt!
        r_none = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "tools": _sample_openai_tools(),
                "tool_choice": {"type": "none"},
                "stream": False,
            },
        )
        assert r_none.status_code == 200
        assert "tools" not in tok.template_calls[-1][1]

        # JSON `response_format` also strips `<tools>` from prompt!
        r_json = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "tools": _sample_openai_tools(),
                "response_format": {"type": "json_object"},
                "stream": False,
            },
        )
        assert r_json.status_code == 200
        assert "tools" not in tok.template_calls[-1][1]

        # Anthropic `output_config.format: json_object` strips `<tools>` too!
        r_anth_json = client.post(
            "/v1/messages",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 16,
                "tools": _sample_anthropic_tools(),
                "output_config": {"format": {"type": "json_object"}},
                "stream": False,
            },
        )
        assert r_anth_json.status_code == 200
        assert "tools" not in tok.template_calls[-1][1]
    finally:
        eng.close()


def test_server_end_to_end_constrained_json_schema_and_forced_tool_openai_and_anthropic() -> None:
    tok, ids = _build_rich_mock_tokenizer(starts_in_thinking_default=True)

    # 1. End-to-end JSON Schema (Phase A `<think>` + Phase B constrained JSON) via `/v1/chat/completions` & `/v1/messages`
    json_script = [
        ids["I think "],
        ids["</think>"],
        ids["{"],
        ids['"'],
        ids["city"],
        ids['"'],
        ids[":"],
        ids['"'],
        ids["Paris"],
        ids['"'],
        ids["}"],
        ids["<eos>"],
    ]

    def _make_json_adversarial_logits(seq: List[int]) -> Callable[[int, List[int]], np.ndarray]:
        def _fn(step: int, _in_ids: List[int]) -> np.ndarray:
            row = np.full(tok.vocab_size, -50.0, dtype=np.float32)
            # In Phase B (after </think>), bias adversarial prose & premature EOS higher than valid tokens!
            if step >= 2:
                row[ids["\nSure! Here is the answer: "]] = 100.0
                row[ids["<eos>"]] = 90.0
            want = seq[min(step, len(seq) - 1)]
            row[want] = 10.0
            return row

        return _fn

    schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    }

    eng_oai = _TestEngine(
        tokenizer=tok,
        model=_ScriptedLogitModel(tok.vocab_size, _make_json_adversarial_logits(json_script)),
    )
    client_oai = TestClient(create_app(eng_oai))
    try:
        r = client_oai.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Return Paris as JSON"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "city_out", "strict": True, "schema": schema},
                },
                "max_tokens": 32,
                "stream": False,
            },
        )
        assert r.status_code == 200
        msg = r.json()["choices"][0]["message"]
        assert msg["reasoning_content"] == "I think "
        assert json.loads(msg["content"]) == {"city": "Paris"}
    finally:
        eng_oai.close()

    # 2. End-to-end Forced Tool Call via Anthropic `/v1/messages` (Phase A `<think>` + Phase B `Qwen4ToolAutomaton`)
    tool_script = [
        ids["I think "],
        ids["</think>"],
        ids["<tool_call>"],
        ids["\n"],
        ids["<function="],
        ids["get_weather"],
        ids[">"],
        ids["\n"],
        ids["<parameter="],
        ids["city"],
        ids[">"],
        ids["\n"],
        ids["Paris"],
        ids["\n"],
        ids["</parameter>"],
        ids["\n"],
        ids["</function>"],
        ids["\n"],
        ids["</tool_call>"],
        ids["<eos>"],
    ]

    def _make_tool_adversarial_logits(seq: List[int]) -> Callable[[int, List[int]], np.ndarray]:
        def _fn(step: int, _in_ids: List[int]) -> np.ndarray:
            row = np.full(tok.vocab_size, -50.0, dtype=np.float32)
            if step >= 2:
                # Premature EOS is always forbidden before </tool_call>
                row[ids["<eos>"]] = 90.0
                if step in (11, 12, 13, 14):
                    # Inside param_value (immediately after `<parameter=city>`): `</function>` MUST be forbidden!
                    row[ids["</function>"]] = 95.0
                else:
                    # Structural XML positions: arbitrary prose, wrong tool/param, premature `</function>` forbidden!
                    row[ids["\nSure! Here is the answer: "]] = 100.0
                    row[ids["unknown_tool"]] = 98.0
                    row[ids["unknown_param"]] = 97.0
                    if step == 8:
                        row[ids["</function>"]] = 96.0  # required `city` not emitted yet!
                    if step == 19:
                        row[ids["<tool_call>"]] = 96.0  # allow_multiple=False forbids 2nd call!
            want = seq[min(step, len(seq) - 1)]
            row[want] = 10.0
            return row

        return _fn

    eng_anth = _TestEngine(
        tokenizer=tok,
        model=_ScriptedLogitModel(tok.vocab_size, _make_tool_adversarial_logits(tool_script)),
    )
    client_anth = TestClient(create_app(eng_anth))
    try:
        r_t = client_anth.post(
            "/v1/messages",
            json={
                "messages": [{"role": "user", "content": "Check Paris weather"}],
                "max_tokens": 64,
                "tools": _sample_anthropic_tools(),
                "tool_choice": {"type": "tool", "name": "get_weather"},
                "stream": False,
            },
        )
        assert r_t.status_code == 200
        body = r_t.json()
        assert body["stop_reason"] == "tool_use"
        tool_blocks = [b for b in body["content"] if b["type"] == "tool_use"]
        assert len(tool_blocks) == 1
        assert tool_blocks[0]["name"] == "get_weather"
        assert tool_blocks[0]["input"] == {"city": "Paris"}
    finally:
        eng_anth.close()


def test_server_p05_mid_prefill_pressure_http_503_and_checkpoint_suppression() -> None:
    tok, ids = _build_rich_mock_tokenizer(starts_in_thinking_default=False)

    # Start below hard threshold for admission, then spike above hard threshold mid-prefill!
    footprint_state = {"bytes": 1 * GIB}
    mgr = MemoryPressureManager(
        MemoryBudget(ceiling_bytes=10 * GIB, retry_after_secs=2),
        footprint_fn=lambda: footprint_state["bytes"],
        clear_cache_fn=lambda: None,
    )

    def _spike_during_prefill(progress_cb: Callable[[int, int, float], None]) -> None:
        footprint_state["bytes"] = 12 * GIB  # > hard threshold even after reclaim -> MidPrefillMemoryPressureError!
        progress_cb(512, 2048, 0.25)

    eng = _TestEngine(
        tokenizer=tok,
        memory_manager=mgr,
        scripted_runs=[[ids["ok"], ids["<eos>"]]],
        on_prefill_progress=_spike_during_prefill,
    )
    client = TestClient(create_app(eng))
    try:
        r = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Long prompt"}], "stream": False},
        )
        assert r.status_code == 503
        assert r.headers.get("retry-after") == "2"
        err = r.json()
        assert err["type"] == "error"
        assert err["error"]["type"] == "overloaded_error"

        # Checkpoint suppression: ws < 20 GiB suppresses non-root periodic checkpoints, ws >= 20 GiB preserves them
        long_prompt = list(range(5000))
        assert eng.compute_checkpoint_offsets(long_prompt, working_set_bytes=16 * GIB) == []
        assert eng.compute_checkpoint_offsets(long_prompt, working_set_bytes=24 * GIB) == [2048, 4096]
    finally:
        eng.close()
