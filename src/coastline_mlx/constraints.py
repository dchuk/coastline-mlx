"""Zero-dependency, pure-Python think-aware structured output & forced tool-call grammar engine.

Ported from `oxil` v0.1.9 (`constraints.rs`, `grammar.rs`, `grammar_lex.rs`, `grammar_types.rs`,
`grammar_schema.rs`, `grammar_schema_mask.rs`, `grammar_tool.rs`):

  - Request constraint resolution & upfront validation:
      * `resolve_openai_constraint(response_format, tool_choice, tools, parallel_tool_calls=None)`
      * `resolve_anthropic_constraint(output_config, tool_choice, tools)`
      * `validate_json_schema(schema, max_depth=32)`
      * `ConstraintValidationError(ValueError)` (mapped to HTTP 400 in `server.py`)
  - Incremental byte-level pushdown automaton with bounded parallel NFA (`MAX_NFA_BRANCHES = 32`):
      * `JsonSchemaAutomaton`: RFC-8259 JSON + JSON Schema (`type`, `properties`, `required`,
        `additionalProperties`, `items`, `minItems`, `maxItems`, `const`, `enum`, `anyOf`,
        `oneOf`, `$ref`, boolean schemas, RFC-3629 UTF-8 & UTF-16 surrogate validation,
        fixed-point `min_nesting_depth` lookahead, O(1) `allowed_first_bytes()`).
  - Native Qwen4 XML tool-call automaton:
      * `Qwen4ToolAutomaton`: enforces `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`,
        required parameters before `</function>`, closed parameter set when `additionalProperties: false`,
        forbids `</function>` inside parameter values, supports `allow_multiple`.
  - Think-aware two-phase constrained decoder:
      * `TwoPhaseConstrainedDecoder`: Phase A (`in_think=True`, full speculative speed with
        `preview_think_token` blocking premature EOS / `<tool_call>` / invalid post-`</think>` suffix)
        -> Phase B (`in_think=False`, exact two-tier GPU `logits_tail_pruned` top-K probe +
        O(1) first-byte-indexed full-vocab fallback).
"""

from __future__ import annotations

import functools
import json
import math
import random
import re
import weakref
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)
from urllib.parse import unquote

import numpy as np

# ==============================================================================
# Constants & Public Data Types
# ==============================================================================

MAX_JSON_DEPTH: int = 32
MAX_NFA_BRANCHES: int = 32
MAX_ANYOF_DEPTH: int = 16
MAX_DONE_TRAILING_WS: int = 4
MAX_REF_HOPS: int = 32
MAX_LEADING_WS: int = 4
MAX_OPEN_PARAM_NAME_LEN: int = 128

_TIER1_TAIL_CUTOFF: float = 14.0
_TIER1_GREEDY_TOPK: int = 64
_TIER1_SAMPLED_TOPK: int = 256
_THINK_CLOSE_TAG: str = "</think>"

_WS_BYTES: FrozenSet[int] = frozenset((0x20, 0x09, 0x0D, 0x0A))  # ' ', '\t', '\r', '\n'
_DIGIT_BYTES: FrozenSet[int] = frozenset(range(ord("0"), ord("9") + 1))
_HEX_BYTES: FrozenSet[int] = frozenset(
    list(range(ord("0"), ord("9") + 1))
    + list(range(ord("a"), ord("f") + 1))
    + list(range(ord("A"), ord("F") + 1))
)
_BACKSLASH_ESC_BYTES: FrozenSet[int] = frozenset(b'"\\/bfnrtu')
_STR_PRINTABLE_BYTES: FrozenSet[int] = frozenset(
    list(range(0x20, 0x80)) + list(range(0xC2, 0xF5))
)
_UTF8_CONT_BYTES: FrozenSet[int] = frozenset(range(0x80, 0xC0))
_UTF8_E0_BYTES: FrozenSet[int] = frozenset(range(0xA0, 0xC0))
_UTF8_ED_BYTES: FrozenSet[int] = frozenset(range(0x80, 0xA0))
_UTF8_F0_BYTES: FrozenSet[int] = frozenset(range(0x90, 0xC0))
_UTF8_F4_BYTES: FrozenSet[int] = frozenset(range(0x80, 0x90))
_PARAM_VALUE_READY_BYTES: FrozenSet[int] = frozenset(
    [0x09, 0x0A, 0x0D] + list(range(0x20, 0x7F)) + list(range(0xC2, 0xF5))
)
_OPEN_PARAM_NAME_BYTES: FrozenSet[int] = frozenset(
    list(range(ord("0"), ord("9") + 1))
    + list(range(ord("A"), ord("Z") + 1))
    + list(range(ord("a"), ord("z") + 1))
    + list(b"_-.$")
)
_FORBIDDEN_TAG_BYTES: FrozenSet[int] = frozenset(
    list(range(0x00, 0x20)) + [0x7F, ord("<"), ord(">")]
)


class ConstraintValidationError(ValueError):
    """Raised on invalid/conflicting structured-output or tool-choice constraints (HTTP 400)."""

    def __init__(self, message: str, *, param: Optional[str] = None) -> None:
        super().__init__(message)
        self.param = param


@dataclass
class ToolConstraintSpec:
    """Per-tool constraint specification extracted from OpenAI or Anthropic tool schemas."""

    name: str
    required_params: List[str] = field(default_factory=list)
    allowed_params: Optional[Set[str]] = None

    def __post_init__(self) -> None:
        self.name = str(self.name)
        seen: Set[str] = set()
        dedup_req: List[str] = []
        for p in self.required_params:
            ps = str(p)
            if ps not in seen:
                seen.add(ps)
                dedup_req.append(ps)
        self.required_params = dedup_req
        if self.allowed_params is not None:
            self.allowed_params = {str(p) for p in self.allowed_params}


@dataclass
class ResolvedConstraint:
    """Unified structured-output / forced tool-call constraint resolved from an API request."""

    kind: Literal["none", "json_object", "json_schema", "tool"] = "none"
    schema: Optional[Any] = None
    tools: List[ToolConstraintSpec] = field(default_factory=list)
    allow_multiple: bool = False
    strip_tools: bool = False

    @property
    def is_active(self) -> bool:
        return self.kind != "none"


class ThinkStep(str, Enum):
    """Preview verdict for a candidate token emitted during Phase A (`<think>`)."""

    ALLOW = "allow"
    TRANSITION_CLEAN = "transition_clean"
    REJECT_AND_FORCE_CLOSE = "reject_and_force_close"


# ==============================================================================
# 1. RFC-3629 UTF-8 & RFC-8259 Lexical Helpers
# ==============================================================================


class _Utf8State(IntEnum):
    READY = 0
    CONT1 = 1
    CONT2 = 2
    CONT3 = 3
    E0 = 4
    ED = 5
    F0 = 6
    F4 = 7


def _step_utf8_byte(state: int, b: int) -> Optional[int]:
    if state == _Utf8State.READY:
        if b <= 0x7F:
            return _Utf8State.READY
        if 0xC2 <= b <= 0xDF:
            return _Utf8State.CONT1
        if b == 0xE0:
            return _Utf8State.E0
        if (0xE1 <= b <= 0xEC) or (0xEE <= b <= 0xEF):
            return _Utf8State.CONT2
        if b == 0xED:
            return _Utf8State.ED
        if b == 0xF0:
            return _Utf8State.F0
        if 0xF1 <= b <= 0xF3:
            return _Utf8State.CONT3
        if b == 0xF4:
            return _Utf8State.F4
        return None
    if state == _Utf8State.CONT1:
        return _Utf8State.READY if 0x80 <= b <= 0xBF else None
    if state == _Utf8State.CONT2:
        return _Utf8State.CONT1 if 0x80 <= b <= 0xBF else None
    if state == _Utf8State.CONT3:
        return _Utf8State.CONT2 if 0x80 <= b <= 0xBF else None
    if state == _Utf8State.E0:
        return _Utf8State.CONT1 if 0xA0 <= b <= 0xBF else None
    if state == _Utf8State.ED:
        return _Utf8State.CONT1 if 0x80 <= b <= 0x9F else None
    if state == _Utf8State.F0:
        return _Utf8State.CONT2 if 0x90 <= b <= 0xBF else None
    if state == _Utf8State.F4:
        return _Utf8State.CONT2 if 0x80 <= b <= 0x8F else None
    return None


def _utf8_cont_bytes(state: int) -> FrozenSet[int]:
    if state in (_Utf8State.CONT1, _Utf8State.CONT2, _Utf8State.CONT3):
        return _UTF8_CONT_BYTES
    if state == _Utf8State.E0:
        return _UTF8_E0_BYTES
    if state == _Utf8State.ED:
        return _UTF8_ED_BYTES
    if state == _Utf8State.F0:
        return _UTF8_F0_BYTES
    if state == _Utf8State.F4:
        return _UTF8_F4_BYTES
    return frozenset()


# String escape states encoded as immutable tuples:
#   ("none",)
#   ("bs",)
#   ("uhex", rem, acc, expecting_low)
#   ("low_bs",)
#   ("low_u",)
_ESC_NONE: Tuple[Any, ...] = ("none",)
_ESC_BS: Tuple[Any, ...] = ("bs",)
_ESC_LOW_BS: Tuple[Any, ...] = ("low_bs",)
_ESC_LOW_U: Tuple[Any, ...] = ("low_u",)


def _hex_nibble(b: int) -> Optional[int]:
    if 0x30 <= b <= 0x39:  # '0'..'9'
        return b - 0x30
    if 0x61 <= b <= 0x66:  # 'a'..'f'
        return b - 0x61 + 10
    if 0x41 <= b <= 0x46:  # 'A'..'F'
        return b - 0x41 + 10
    return None


def _step_json_string_byte(
    esc: Tuple[Any, ...],
    utf8: int,
    b: int,
) -> Optional[Tuple[Tuple[Any, ...], int, bool]]:
    if utf8 != _Utf8State.READY:
        nxt = _step_utf8_byte(utf8, b)
        if nxt is None:
            return None
        return (_ESC_NONE, nxt, False)

    kind = esc[0]
    if kind == "none":
        if b == 0x22:  # '"'
            return (_ESC_NONE, _Utf8State.READY, True)
        if b == 0x5C:  # '\\'
            return (_ESC_BS, _Utf8State.READY, False)
        if b <= 0x1F:
            return None
        if b <= 0x7F:
            return (_ESC_NONE, _Utf8State.READY, False)
        nxt = _step_utf8_byte(_Utf8State.READY, b)
        if nxt is None:
            return None
        return (_ESC_NONE, nxt, False)

    if kind == "bs":
        if b in (0x22, 0x5C, 0x2F, 0x62, 0x66, 0x6E, 0x72, 0x74):  # " \ / b f n r t
            return (_ESC_NONE, _Utf8State.READY, False)
        if b == 0x75:  # 'u'
            return (("uhex", 4, 0, False), _Utf8State.READY, False)
        return None

    if kind == "low_bs":
        return (_ESC_LOW_U, _Utf8State.READY, False) if b == 0x5C else None

    if kind == "low_u":
        return (("uhex", 4, 0, True), _Utf8State.READY, False) if b == 0x75 else None

    if kind == "uhex":
        nib = _hex_nibble(b)
        if nib is None:
            return None
        rem: int = esc[1]
        acc: int = esc[2]
        expecting_low: bool = esc[3]
        next_acc = (acc << 4) | nib
        if expecting_low:
            if rem == 4 and nib != 0xD:
                return None
            if rem == 3 and not (0xC <= nib <= 0xF):
                return None
        elif rem == 3 and acc == 0xD and (0xC <= nib <= 0xF):
            # Reject lone trailing surrogate \uDC00..\uDFFF immediately at nibble 2.
            return None
        if rem <= 1:
            if expecting_low:
                if 0xDC00 <= next_acc <= 0xDFFF:
                    return (_ESC_NONE, _Utf8State.READY, False)
                return None
            if 0xD800 <= next_acc <= 0xDBFF:
                return (_ESC_LOW_BS, _Utf8State.READY, False)
            if 0xDC00 <= next_acc <= 0xDFFF:
                return None
            return (_ESC_NONE, _Utf8State.READY, False)
        return (("uhex", rem - 1, next_acc, expecting_low), _Utf8State.READY, False)

    return None


def _allowed_str_bytes(esc: Tuple[Any, ...], utf8: int, out: Set[int]) -> None:
    if utf8 != _Utf8State.READY:
        out.update(_utf8_cont_bytes(utf8))
        return
    kind = esc[0]
    if kind == "none":
        out.update(_STR_PRINTABLE_BYTES)
    elif kind == "bs":
        out.update(_BACKSLASH_ESC_BYTES)
    elif kind == "low_bs":
        out.add(0x5C)
    elif kind == "low_u":
        out.add(0x75)
    elif kind == "uhex":
        rem: int = esc[1]
        acc: int = esc[2]
        expecting_low: bool = esc[3]
        if expecting_low and rem == 4:
            out.add(ord("d"))
            out.add(ord("D"))
        elif expecting_low and rem == 3:
            out.update(b"cdefCDEF")
        elif not expecting_low and rem == 3 and acc == 0xD:
            out.update(b"0123456789abAB")
        else:
            out.update(_HEX_BYTES)


class _NumPhase(IntEnum):
    AFTER_MINUS = 0
    ZERO = 1
    INT = 2
    DOT = 3
    FRAC = 4
    EXP_SIGN = 5
    EXP_DIGIT = 6
    EXP = 7


def _start_num_byte(b: int) -> Optional[int]:
    if b == 0x2D:  # '-'
        return _NumPhase.AFTER_MINUS
    if b == 0x30:  # '0'
        return _NumPhase.ZERO
    if 0x31 <= b <= 0x39:  # '1'..'9'
        return _NumPhase.INT
    return None


def _step_num_byte(integer_only: bool, phase: int, b: int) -> Optional[int]:
    if phase == _NumPhase.AFTER_MINUS:
        if b == 0x30:
            return _NumPhase.ZERO
        if 0x31 <= b <= 0x39:
            return _NumPhase.INT
        return None
    if phase == _NumPhase.ZERO:
        if not integer_only:
            if b == 0x2E:  # '.'
                return _NumPhase.DOT
            if b in (0x65, 0x45):  # 'e', 'E'
                return _NumPhase.EXP_SIGN
        return None
    if phase == _NumPhase.INT:
        if 0x30 <= b <= 0x39:
            return _NumPhase.INT
        if not integer_only:
            if b == 0x2E:
                return _NumPhase.DOT
            if b in (0x65, 0x45):
                return _NumPhase.EXP_SIGN
        return None
    if phase == _NumPhase.DOT:
        return _NumPhase.FRAC if 0x30 <= b <= 0x39 else None
    if phase == _NumPhase.FRAC:
        if 0x30 <= b <= 0x39:
            return _NumPhase.FRAC
        if b in (0x65, 0x45):
            return _NumPhase.EXP_SIGN
        return None
    if phase == _NumPhase.EXP_SIGN:
        if b in (0x2B, 0x2D):  # '+', '-'
            return _NumPhase.EXP_DIGIT
        if 0x30 <= b <= 0x39:
            return _NumPhase.EXP
        return None
    if phase in (_NumPhase.EXP_DIGIT, _NumPhase.EXP):
        return _NumPhase.EXP if 0x30 <= b <= 0x39 else None
    return None


def _num_can_end(phase: int) -> bool:
    return phase in (_NumPhase.ZERO, _NumPhase.INT, _NumPhase.FRAC, _NumPhase.EXP)


def _json_escaped_key_inner(key: str) -> bytes:
    encoded = json.dumps(key, ensure_ascii=False).encode("utf-8")
    return encoded[1:-1] if len(encoded) >= 2 else b""


def _decode_json_key(raw: bytes) -> Optional[str]:
    try:
        val = json.loads((b'"' + raw + b'"').decode("utf-8"))
        return val if isinstance(val, str) else None
    except Exception:
        return None


def _compact_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except Exception as exc:
        raise ConstraintValidationError(f"failed to serialize JSON schema literal: {exc}") from exc


# ==============================================================================
# 2. JSON Schema IR Compiler (`_SchemaArena`) & Validation
# ==============================================================================

_ANY_SENTINEL: int = -1
_UNSAT_SENTINEL: int = -2


@dataclass(frozen=True)
class _ObjectProp:
    name: str
    escaped_bytes: bytes
    schema_id: int


def _resolve_json_pointer(root: Any, ptr: str) -> Any:
    if ptr == "#":
        return root
    if not ptr.startswith("#/"):
        return None
    cur = root
    for raw_seg in ptr[2:].split("/"):
        decoded = unquote(raw_seg)
        seg = decoded.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, Mapping):
            if seg not in cur:
                return None
            cur = cur[seg]
        elif isinstance(cur, list):
            try:
                idx = int(seg)
            except ValueError:
                return None
            if idx < 0 or idx >= len(cur):
                return None
            cur = cur[idx]
        else:
            return None
    return cur


def _merge_sibling_schema(parent: Mapping[str, Any], branch: Any) -> Any:
    if not isinstance(branch, Mapping):
        return branch
    merged: Dict[str, Any] = {
        k: v for k, v in parent.items() if k not in ("anyOf", "oneOf")
    }
    for k, v in branch.items():
        if k == "required" and isinstance(merged.get("required"), list) and isinstance(v, list):
            combined = list(merged["required"])
            for item in v:
                if item not in combined:
                    combined.append(item)
            merged["required"] = combined
        elif (
            k == "properties"
            and isinstance(merged.get("properties"), Mapping)
            and isinstance(v, Mapping)
        ):
            combined_props = dict(merged["properties"])
            combined_props.update(v)
            merged["properties"] = combined_props
        else:
            merged[k] = v
    return merged


def _as_nonneg_int(val: Any, field_name: str) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ConstraintValidationError(
            f"JSON schema `{field_name}` must be a non-negative integer"
        )
    return int(val)


class _SchemaArena:
    """Compiled JSON Schema IR with cycle-safe `$ref`, boolean schemas, and fixed-point `min_depth`."""

    __slots__ = ("nodes", "min_depths", "root", "max_depth")

    def __init__(self, max_depth: int = MAX_JSON_DEPTH) -> None:
        self.nodes: List[Tuple[Any, ...]] = []
        self.min_depths: List[Optional[int]] = []
        self.root: int = 0
        self.max_depth: int = max(1, int(max_depth))

    @classmethod
    def json_object(cls, max_depth: int = MAX_JSON_DEPTH) -> "_SchemaArena":
        arena = cls(max_depth=max_depth)
        # ("object", properties_tuple, required_names_frozenset, additional_kind, additional_sid)
        arena.nodes = [("object", (), frozenset(), "allow", _ANY_SENTINEL)]
        arena.min_depths = [1]
        arena.root = 0
        return arena

    @classmethod
    def from_schema(cls, root_doc: Any, max_depth: int = MAX_JSON_DEPTH) -> "_SchemaArena":
        arena = cls(max_depth=max_depth)
        ref_cache: Dict[str, int] = {}
        root_slot = arena._push(("unsat",))
        ref_cache["#"] = root_slot
        compiled = arena._compile(root_doc, root_doc, ref_cache, ast_depth=0, container_depth=0)
        if compiled != root_slot:
            arena.nodes[root_slot] = ("ref", compiled)
        arena.root = root_slot
        arena._compute_min_depths()
        root_min = arena.min_depth(arena.root)
        if root_min is None:
            raise ConstraintValidationError("JSON schema is unsatisfiable")
        if root_min > arena.max_depth:
            raise ConstraintValidationError(
                f"JSON schema minimum nesting depth ({root_min}) exceeds limit ({arena.max_depth})"
            )
        return arena

    def _push(self, node: Tuple[Any, ...]) -> int:
        if len(self.nodes) >= 65530:
            raise ConstraintValidationError("JSON schema exceeds maximum node count")
        idx = len(self.nodes)
        self.nodes.append(node)
        return idx

    def resolve_id(self, sid: int) -> int:
        if sid < 0:
            return sid
        cur = sid
        for _ in range(MAX_REF_HOPS):
            if cur < 0 or cur >= len(self.nodes):
                return _ANY_SENTINEL
            node = self.nodes[cur]
            if node[0] == "ref":
                cur = node[1]
            else:
                return cur
        return _UNSAT_SENTINEL

    def get(self, sid: int) -> Tuple[Any, ...]:
        if sid == _ANY_SENTINEL:
            return ("any",)
        if sid == _UNSAT_SENTINEL:
            return ("unsat",)
        resolved = self.resolve_id(sid)
        if resolved == _ANY_SENTINEL:
            return ("any",)
        if resolved < 0 or resolved >= len(self.nodes):
            return ("unsat",)
        return self.nodes[resolved]

    def min_depth(self, sid: int) -> Optional[int]:
        if sid == _ANY_SENTINEL:
            return 0
        if sid < 0 or sid >= len(self.min_depths):
            return None
        return self.min_depths[sid]

    def _compute_min_depths(self) -> None:
        n = len(self.nodes)
        depths: List[Optional[int]] = [None] * n
        max_iters = min(n, self.max_depth + 4) + 1
        for _ in range(max_iters):
            changed = False
            for i, node in enumerate(self.nodes):
                kind = node[0]
                nxt: Optional[int]
                if kind in ("any", "null", "boolean", "integer", "number", "string", "literal"):
                    nxt = 0
                elif kind == "enum":
                    nxt = 0 if node[1] else None
                elif kind == "unsat":
                    nxt = None
                elif kind == "ref":
                    nxt = depths[node[1]]
                elif kind == "anyof":
                    cand = [depths[a] for a in node[1] if depths[a] is not None]
                    nxt = min(cand) if cand else None
                elif kind == "array":
                    items_sid, min_items, max_items = node[1], node[2], node[3]
                    if min_items == 0:
                        nxt = 1
                    elif max_items is not None and min_items > max_items:
                        nxt = None
                    else:
                        elem_d = depths[items_sid] if items_sid is not None else 0
                        nxt = (elem_d + 1) if elem_d is not None else None
                elif kind == "object":
                    props, req_names, add_kind, add_sid = node[1], node[2], node[3], node[4]
                    prop_map = {p.name: p.schema_id for p in props}
                    max_child = 0
                    ok = True
                    for rname in req_names:
                        if rname in prop_map:
                            d = depths[prop_map[rname]]
                            if d is None:
                                ok = False
                                break
                            if d > max_child:
                                max_child = d
                        else:
                            if add_kind == "disallow":
                                ok = False
                                break
                            if add_kind == "schema":
                                d = depths[add_sid]
                                if d is None:
                                    ok = False
                                    break
                                if d > max_child:
                                    max_child = d
                    nxt = (max_child + 1) if ok else None
                else:
                    nxt = None

                if nxt != depths[i]:
                    depths[i] = nxt
                    changed = True
            if not changed:
                break
        self.min_depths = depths

    def _compile(
        self,
        doc: Any,
        root_doc: Any,
        ref_cache: Dict[str, int],
        *,
        ast_depth: int,
        container_depth: int,
    ) -> int:
        if ast_depth > self.max_depth + 8:
            raise ConstraintValidationError(
                f"JSON schema exceeds maximum nesting depth ({self.max_depth})"
            )
        if isinstance(doc, bool):
            return self._push(("any",) if doc else ("unsat",))
        if not isinstance(doc, Mapping):
            raise ConstraintValidationError("JSON schema node must be an object or boolean")

        ref_val = doc.get("$ref")
        if isinstance(ref_val, str):
            if ref_val in ref_cache:
                return ref_cache[ref_val]
            target = _resolve_json_pointer(root_doc, ref_val)
            if target is None:
                raise ConstraintValidationError(f"unresolved JSON schema $ref: {ref_val}")
            placeholder = self._push(("unsat",))
            ref_cache[ref_val] = placeholder
            compiled = self._compile(
                target,
                root_doc,
                ref_cache,
                ast_depth=ast_depth + 1,
                container_depth=container_depth,
            )
            if compiled != placeholder:
                self.nodes[placeholder] = ("ref", compiled)
            return placeholder

        if "const" in doc:
            return self._push(("literal", _compact_json_bytes(doc["const"])))

        if "enum" in doc:
            evals = doc.get("enum")
            if not isinstance(evals, list) or not evals:
                raise ConstraintValidationError("JSON schema `enum` must be a non-empty array")
            items: List[bytes] = []
            seen_items: Set[bytes] = set()
            for v in evals:
                b = _compact_json_bytes(v)
                if b not in seen_items:
                    seen_items.add(b)
                    items.append(b)
            if len(items) == 1:
                return self._push(("literal", items[0]))
            return self._push(("enum", tuple(items)))

        branches = doc.get("anyOf") if "anyOf" in doc else doc.get("oneOf")
        if branches is not None:
            if not isinstance(branches, list) or not branches:
                raise ConstraintValidationError(
                    "JSON schema `anyOf`/`oneOf` must be a non-empty array"
                )
            sibling_keys = {
                "type",
                "properties",
                "required",
                "additionalProperties",
                "items",
                "minItems",
                "maxItems",
            }
            has_siblings = any(k in sibling_keys for k in doc.keys())
            alts: List[int] = []
            for b in branches:
                effective = _merge_sibling_schema(doc, b) if has_siblings else b
                alts.append(
                    self._compile(
                        effective,
                        root_doc,
                        ref_cache,
                        ast_depth=ast_depth + 1,
                        container_depth=container_depth,
                    )
                )
            if len(alts) == 1:
                return alts[0]
            return self._push(("anyof", tuple(alts)))

        if "type" in doc:
            tval = doc["type"]
            if isinstance(tval, str):
                return self._compile_typed(
                    tval,
                    doc,
                    root_doc,
                    ref_cache,
                    ast_depth=ast_depth,
                    container_depth=container_depth,
                )
            if isinstance(tval, list) and tval:
                alts = []
                for t in tval:
                    if not isinstance(t, str):
                        raise ConstraintValidationError(
                            "JSON schema `type` array must contain strings"
                        )
                    alts.append(
                        self._compile_typed(
                            t,
                            doc,
                            root_doc,
                            ref_cache,
                            ast_depth=ast_depth,
                            container_depth=container_depth,
                        )
                    )
                if len(alts) == 1:
                    return alts[0]
                return self._push(("anyof", tuple(alts)))
            raise ConstraintValidationError(
                "JSON schema `type` must be a string or non-empty string array"
            )

        if any(k in doc for k in ("properties", "required", "additionalProperties")):
            return self._compile_typed(
                "object",
                doc,
                root_doc,
                ref_cache,
                ast_depth=ast_depth,
                container_depth=container_depth,
            )
        if any(k in doc for k in ("items", "minItems", "maxItems")):
            return self._compile_typed(
                "array",
                doc,
                root_doc,
                ref_cache,
                ast_depth=ast_depth,
                container_depth=container_depth,
            )
        return self._push(("any",))

    def _compile_typed(
        self,
        ty: str,
        obj: Mapping[str, Any],
        root_doc: Any,
        ref_cache: Dict[str, int],
        *,
        ast_depth: int,
        container_depth: int,
    ) -> int:
        if ty == "null":
            return self._push(("null",))
        if ty == "boolean":
            return self._push(("boolean",))
        if ty == "integer":
            return self._push(("integer",))
        if ty == "number":
            return self._push(("number",))
        if ty == "string":
            return self._push(("string",))

        if ty == "object":
            next_cdepth = container_depth + 1
            if next_cdepth > self.max_depth:
                raise ConstraintValidationError(
                    f"JSON schema exceeds maximum nesting depth ({self.max_depth})"
                )
            props: List[_ObjectProp] = []
            raw_props = obj.get("properties")
            if raw_props is not None:
                if not isinstance(raw_props, Mapping):
                    raise ConstraintValidationError("JSON schema `properties` must be an object")
                for k, v in raw_props.items():
                    ks = str(k)
                    sid = self._compile(
                        v,
                        root_doc,
                        ref_cache,
                        ast_depth=ast_depth + 1,
                        container_depth=next_cdepth,
                    )
                    props.append(
                        _ObjectProp(
                            name=ks,
                            escaped_bytes=_json_escaped_key_inner(ks),
                            schema_id=sid,
                        )
                    )
            prop_names = {p.name for p in props}
            req_names: Set[str] = set()
            req_extra: List[str] = []
            raw_req = obj.get("required")
            if raw_req is not None:
                if not isinstance(raw_req, list):
                    raise ConstraintValidationError("JSON schema `required` must be an array")
                for r in raw_req:
                    if isinstance(r, str):
                        if r not in req_names:
                            req_names.add(r)
                            if r not in prop_names:
                                req_extra.append(r)

            add_raw = obj.get("additionalProperties")
            if add_raw is False:
                add_kind, add_sid = "disallow", _UNSAT_SENTINEL
            elif add_raw is True or add_raw is None:
                add_kind, add_sid = "allow", _ANY_SENTINEL
            else:
                add_kind = "schema"
                add_sid = self._compile(
                    add_raw,
                    root_doc,
                    ref_cache,
                    ast_depth=ast_depth + 1,
                    container_depth=next_cdepth,
                )

            if add_kind == "disallow" and req_extra:
                raise ConstraintValidationError(
                    f"JSON schema requires undeclared property `{req_extra[0]}` with additionalProperties=false"
                )
            return self._push(("object", tuple(props), frozenset(req_names), add_kind, add_sid))

        if ty == "array":
            next_cdepth = container_depth + 1
            if next_cdepth > self.max_depth:
                raise ConstraintValidationError(
                    f"JSON schema exceeds maximum nesting depth ({self.max_depth})"
                )
            items_sid: Optional[int] = None
            if "items" in obj and obj["items"] is not None:
                items_sid = self._compile(
                    obj["items"],
                    root_doc,
                    ref_cache,
                    ast_depth=ast_depth + 1,
                    container_depth=next_cdepth,
                )
            min_items = _as_nonneg_int(obj.get("minItems"), "minItems") or 0
            max_items = _as_nonneg_int(obj.get("maxItems"), "maxItems")
            if items_sid is not None and self.get(items_sid)[0] == "unsat":
                max_items = 0
            if max_items is not None and min_items > max_items:
                raise ConstraintValidationError(
                    f"JSON schema minItems ({min_items}) > maxItems ({max_items}) is unsatisfiable"
                )
            return self._push(("array", items_sid, min_items, max_items))

        raise ConstraintValidationError(f"unsupported JSON schema type: {ty}")


def validate_json_schema(schema: Any, max_depth: int = MAX_JSON_DEPTH) -> None:
    """Validate a JSON Schema upfront, raising `ConstraintValidationError` if unsatisfiable/invalid."""
    _SchemaArena.from_schema(schema, max_depth=max_depth)


# ==============================================================================
# 3. Byte-Level JSON Schema Pushdown Automaton (`JsonSchemaAutomaton`)
# ==============================================================================

# Container frames (immutable tuples):
#   ("obj", schema_id, seen_keys_frozenset, expecting_colon, pending_val_sid_or_None, has_any)
#   ("arr", schema_id, count)
#
# Active atoms (immutable tuples):
#   ("val", schema_id)
#   ("obj_open", schema_id)
#   ("obj_key", schema_id, raw_bytes, esc, utf8)
#   ("obj_colon",)
#   ("obj_after",)
#   ("arr_open", schema_id)
#   ("arr_after",)
#   ("str", esc, utf8)
#   ("num", integer_only, phase)
#   ("lit", target_bytes, pos)
#   ("slit", schema_id, pos)
#   ("senum", schema_id, raw_bytes)
#   ("done", ws_count)
#
# BranchState = (atom, stack_tuple)


class JsonSchemaAutomaton:
    """Byte-level pushdown automaton + bounded parallel NFA enforcing RFC-8259 JSON & JSON Schema."""

    __slots__ = ("_arena", "_branches", "_cached_first_bytes")

    def __init__(
        self,
        schema: Optional[Any] = None,
        *,
        max_depth: int = MAX_JSON_DEPTH,
        _arena: Optional[_SchemaArena] = None,
        _branches: Optional[List[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]]] = None,
    ) -> None:
        if _arena is not None:
            self._arena = _arena
        elif schema is None:
            self._arena = _SchemaArena.json_object(max_depth=max_depth)
        else:
            self._arena = _SchemaArena.from_schema(schema, max_depth=max_depth)

        if _branches is not None:
            self._branches = list(_branches)
        else:
            self._branches = [(("val", self._arena.root), ())]
        self._cached_first_bytes: Optional[FrozenSet[int]] = None

    @classmethod
    def json_object(cls, *, max_depth: int = MAX_JSON_DEPTH) -> "JsonSchemaAutomaton":
        """Build an automaton accepting any valid RFC-8259 JSON object."""
        return cls(_arena=_SchemaArena.json_object(max_depth=max_depth))

    @classmethod
    def from_schema(cls, schema: Any, *, max_depth: int = MAX_JSON_DEPTH) -> "JsonSchemaAutomaton":
        """Compile a JSON Schema document into an incremental byte automaton."""
        return cls(_arena=_SchemaArena.from_schema(schema, max_depth=max_depth))

    def clone(self) -> "JsonSchemaAutomaton":
        return JsonSchemaAutomaton(_arena=self._arena, _branches=self._branches)

    def is_accepting(self) -> bool:
        """Return True when at least one active branch has completed the top-level JSON value."""
        for atom, stack in self._branches:
            kind = atom[0]
            if kind == "done":
                return True
            if not stack:
                if kind == "num" and _num_can_end(atom[2]):
                    return True
                if kind == "senum" and self._enum_can_end(atom):
                    return True
        return False

    def is_complete(self) -> bool:
        """Alias for `is_accepting()`."""
        return self.is_accepting()

    def allowed_first_bytes(self) -> FrozenSet[int]:
        """Return cached O(1) frozenset of byte values `0..255` accepted as the immediate next byte."""
        cached = self._cached_first_bytes
        if cached is not None:
            return cached
        allowed: Set[int] = set()
        for br in self._branches:
            self._fill_branch_mask(br, allowed)
        res = frozenset(allowed)
        self._cached_first_bytes = res
        return res

    def step_byte(self, b: int) -> bool:
        """Advance automaton by a single byte (`0..255`). Returns False without mutating if rejected."""
        bv = int(b)
        if bv < 0 or bv > 255:
            return False
        nxt = self._step_branches(self._branches, bv)
        if not nxt:
            return False
        self._branches = nxt
        self._cached_first_bytes = None
        return True

    def can_accept_bytes(self, bs: Union[bytes, bytearray, memoryview]) -> bool:
        """Return True if feeding `bs` leaves at least one live valid state (does not mutate)."""
        if not bs:
            return True
        return self._try_advance_bytes(bs) is not None

    def accepts_bytes(self, bs: Union[bytes, bytearray, memoryview]) -> bool:
        """Alias for `can_accept_bytes()`."""
        return self.can_accept_bytes(bs)

    def advance_bytes(self, bs: Union[bytes, bytearray, memoryview]) -> bool:
        """Advance automaton by `bs`. Returns False without mutating if rejected."""
        if not bs:
            return True
        nxt = self._try_advance_bytes(bs)
        if nxt is None:
            return False
        self._branches = nxt
        self._cached_first_bytes = None
        return True

    def _try_advance_bytes(
        self, bs: Union[bytes, bytearray, memoryview]
    ) -> Optional[List[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]]]:
        cur = self._branches
        for b in bs:
            nxt = self._step_branches(cur, b)
            if not nxt:
                return None
            cur = nxt
        return cur

    def _step_branches(
        self,
        branches: List[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]],
        b: int,
    ) -> List[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]]:
        out: List[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]] = []
        seen: Set[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]] = set()
        for br in branches:
            self._step_branch(br, b, out, seen)
        return out

    @staticmethod
    def _push_branch(
        out: List[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]],
        seen: Set[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]],
        br: Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]],
    ) -> None:
        if len(out) < MAX_NFA_BRANCHES and br not in seen:
            seen.add(br)
            out.append(br)

    def _can_fit(self, sid: int, stack_len: int) -> bool:
        md = self._arena.min_depth(sid)
        return md is not None and (stack_len + md) <= self._arena.max_depth

    def _enum_can_end(self, atom: Tuple[Any, ...]) -> bool:
        node = self._arena.get(atom[1])
        if node[0] != "enum":
            return False
        raw: bytes = atom[2]
        return raw in node[1]

    @classmethod
    def _finish_value(
        cls,
        stack: Tuple[Tuple[Any, ...], ...],
        out: List[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]],
        seen: Set[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]],
    ) -> None:
        if not stack:
            cls._push_branch(out, seen, (("done", 0), ()))
            return
        top = stack[-1]
        if top[0] == "obj":
            new_top = ("obj", top[1], top[2], top[3], top[4], True)
            cls._push_branch(out, seen, (("obj_after",), stack[:-1] + (new_top,)))
        elif top[0] == "arr":
            new_top = ("arr", top[1], top[2] + 1)
            cls._push_branch(out, seen, (("arr_after",), stack[:-1] + (new_top,)))

    def _object_can_close(self, sid: int, seen_keys: FrozenSet[str]) -> bool:
        node = self._arena.get(sid)
        if node[0] != "object":
            return True
        req_names: FrozenSet[str] = node[2]
        return req_names.issubset(seen_keys)

    def _object_can_add_key(self, sid: int, seen_keys: FrozenSet[str], stack_len: int) -> bool:
        node = self._arena.get(sid)
        if node[0] != "object":
            return True
        props, _, add_kind, add_sid = node[1], node[2], node[3], node[4]
        for p in props:
            if p.name not in seen_keys and self._can_fit(p.schema_id, stack_len):
                return True
        if add_kind == "allow":
            return True
        if add_kind == "disallow":
            return False
        return self._can_fit(add_sid, stack_len)

    def _key_prefix_allowed(
        self, sid: int, seen_keys: FrozenSet[str], raw: bytes, stack_len: int
    ) -> bool:
        node = self._arena.get(sid)
        if node[0] != "object":
            return True
        props, _, add_kind, add_sid = node[1], node[2], node[3], node[4]
        if add_kind == "allow":
            return True
        if add_kind == "schema" and self._can_fit(add_sid, stack_len):
            return True
        for p in props:
            if (
                p.name not in seen_keys
                and self._can_fit(p.schema_id, stack_len)
                and p.escaped_bytes.startswith(raw)
            ):
                return True
        return False

    def _resolve_key_value_schema(
        self, sid: int, seen_keys: FrozenSet[str], key: str, stack_len: int
    ) -> Optional[int]:
        if key in seen_keys:
            return None
        node = self._arena.get(sid)
        if node[0] != "object":
            return _ANY_SENTINEL
        props, _, add_kind, add_sid = node[1], node[2], node[3], node[4]
        for p in props:
            if p.name == key:
                return p.schema_id if self._can_fit(p.schema_id, stack_len) else None
        if add_kind == "allow":
            return _ANY_SENTINEL
        if add_kind == "disallow":
            return None
        return add_sid if self._can_fit(add_sid, stack_len) else None

    def _array_meta(self, sid: int) -> Tuple[Optional[int], int, Optional[int]]:
        node = self._arena.get(sid)
        if node[0] == "array":
            return node[1], node[2], node[3]
        return None, 0, None

    def _step_branch(
        self,
        br: Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]],
        b: int,
        out: List[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]],
        seen: Set[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]],
    ) -> None:
        atom, stack = br
        kind = atom[0]
        depth = len(stack)

        if kind == "done":
            if b in _WS_BYTES and atom[1] < MAX_DONE_TRAILING_WS:
                self._push_branch(out, seen, (("done", atom[1] + 1), stack))
            return

        if kind == "val":
            if b in _WS_BYTES:
                self._push_branch(out, seen, br)
                return
            self._step_value_start(atom[1], stack, b, 0, out, seen)
            return

        if kind == "obj_open":
            if b in _WS_BYTES:
                self._push_branch(out, seen, br)
                return
            if not stack or stack[-1][0] != "obj":
                return
            sid = atom[1]
            seen_keys = stack[-1][2]
            has_any = stack[-1][5]
            if b == 0x7D and not has_any and self._object_can_close(sid, seen_keys):  # '}'
                self._finish_value(stack[:-1], out, seen)
            elif b == 0x22 and self._object_can_add_key(sid, seen_keys, depth):  # '"'
                self._push_branch(
                    out,
                    seen,
                    (("obj_key", sid, b"", _ESC_NONE, _Utf8State.READY), stack),
                )
            return

        if kind == "obj_key":
            self._step_obj_key(atom[1], atom[2], atom[3], atom[4], stack, b, out, seen)
            return

        if kind == "obj_colon":
            if b in _WS_BYTES:
                self._push_branch(out, seen, br)
                return
            if b == 0x3A and stack and stack[-1][0] == "obj":  # ':'
                top = stack[-1]
                val_sid = top[4]
                if val_sid is not None:
                    new_top = ("obj", top[1], top[2], False, None, top[5])
                    self._push_branch(out, seen, (("val", val_sid), stack[:-1] + (new_top,)))
            return

        if kind == "obj_after":
            if b in _WS_BYTES:
                self._push_branch(out, seen, br)
                return
            if not stack or stack[-1][0] != "obj":
                return
            sid = stack[-1][1]
            seen_keys = stack[-1][2]
            if b == 0x2C and self._object_can_add_key(sid, seen_keys, depth):  # ','
                self._push_branch(out, seen, (("obj_open", sid), stack))
            elif b == 0x7D and self._object_can_close(sid, seen_keys):  # '}'
                self._finish_value(stack[:-1], out, seen)
            return

        if kind == "arr_open":
            if b in _WS_BYTES:
                self._push_branch(out, seen, br)
                return
            sid = atom[1]
            items_sid, min_items, max_items = self._array_meta(sid)
            count = stack[-1][2] if (stack and stack[-1][0] == "arr") else 0
            if b == 0x5D and count == 0 and min_items == 0:  # ']'
                self._finish_value(stack[:-1], out, seen)
            elif max_items is None or count < max_items:
                elem_sid = items_sid if items_sid is not None else _ANY_SENTINEL
                if self._can_fit(elem_sid, depth):
                    self._step_value_start(elem_sid, stack, b, 0, out, seen)
            return

        if kind == "arr_after":
            if b in _WS_BYTES:
                self._push_branch(out, seen, br)
                return
            if not stack or stack[-1][0] != "arr":
                return
            sid = stack[-1][1]
            count = stack[-1][2]
            items_sid, min_items, max_items = self._array_meta(sid)
            elem_sid = items_sid if items_sid is not None else _ANY_SENTINEL
            if (
                b == 0x2C  # ','
                and (max_items is None or count < max_items)
                and self._can_fit(elem_sid, depth)
            ):
                self._push_branch(out, seen, (("val", elem_sid), stack))
            elif b == 0x5D and count >= min_items:  # ']'
                self._finish_value(stack[:-1], out, seen)
            return

        if kind == "str":
            res = _step_json_string_byte(atom[1], atom[2], b)
            if res is not None:
                n_esc, n_u8, closed = res
                if closed:
                    self._finish_value(stack, out, seen)
                else:
                    self._push_branch(out, seen, (("str", n_esc, n_u8), stack))
            return

        if kind == "num":
            int_only, phase = atom[1], atom[2]
            nxt_p = _step_num_byte(int_only, phase, b)
            if nxt_p is not None:
                self._push_branch(out, seen, (("num", int_only, nxt_p), stack))
            elif _num_can_end(phase):
                ended: List[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]] = []
                ended_seen: Set[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]] = set()
                self._finish_value(stack, ended, ended_seen)
                for eb in ended:
                    self._step_branch(eb, b, out, seen)
            return

        if kind == "lit":
            target: bytes = atom[1]
            pos: int = atom[2]
            if pos < len(target) and target[pos] == b:
                if pos + 1 == len(target):
                    self._finish_value(stack, out, seen)
                else:
                    self._push_branch(out, seen, (("lit", target, pos + 1), stack))
            return

        if kind == "slit":
            node = self._arena.get(atom[1])
            pos = atom[2]
            if node[0] == "literal":
                target = node[1]
                if pos < len(target) and target[pos] == b:
                    if pos + 1 == len(target):
                        self._finish_value(stack, out, seen)
                    else:
                        self._push_branch(out, seen, (("slit", atom[1], pos + 1), stack))
            return

        if kind == "senum":
            node = self._arena.get(atom[1])
            if node[0] != "enum":
                return
            items: Tuple[bytes, ...] = node[1]
            raw: bytes = atom[2]
            exact_now = raw in items
            next_raw = raw + bytes((b,))
            has_longer = False
            exact_next = False
            nlen = len(next_raw)
            for item in items:
                if item.startswith(next_raw):
                    if len(item) == nlen:
                        exact_next = True
                    else:
                        has_longer = True
            if has_longer:
                self._push_branch(out, seen, (("senum", atom[1], next_raw), stack))
            elif exact_next:
                self._finish_value(stack, out, seen)
            if exact_now:
                ended = []
                ended_seen = set()
                self._finish_value(stack, ended, ended_seen)
                for eb in ended:
                    self._step_branch(eb, b, out, seen)
            return

    def _step_obj_key(
        self,
        sid: int,
        raw: bytes,
        esc: Tuple[Any, ...],
        utf8: int,
        stack: Tuple[Tuple[Any, ...], ...],
        b: int,
        out: List[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]],
        seen: Set[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]],
    ) -> None:
        if not stack or stack[-1][0] != "obj":
            return
        seen_keys = stack[-1][2]
        res = _step_json_string_byte(esc, utf8, b)
        if res is None:
            return
        n_esc, n_u8, closed = res
        if closed:
            key_str = _decode_json_key(raw)
            if key_str is None:
                return
            val_sid = self._resolve_key_value_schema(sid, seen_keys, key_str, len(stack))
            if val_sid is None:
                return
            top = stack[-1]
            new_top = ("obj", top[1], seen_keys | {key_str}, True, val_sid, top[5])
            self._push_branch(out, seen, (("obj_colon",), stack[:-1] + (new_top,)))
            return
        next_raw = raw + bytes((b,))
        if not self._key_prefix_allowed(sid, seen_keys, next_raw, len(stack)):
            return
        self._push_branch(out, seen, (("obj_key", sid, next_raw, n_esc, n_u8), stack))

    def _step_value_start(
        self,
        sid: int,
        stack: Tuple[Tuple[Any, ...], ...],
        b: int,
        anyof_depth: int,
        out: List[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]],
        seen: Set[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]],
    ) -> None:
        if anyof_depth > MAX_ANYOF_DEPTH:
            return
        resolved = self._arena.resolve_id(sid)
        node = self._arena.get(resolved)
        kind = node[0]

        if kind in ("unsat", "ref"):
            return
        if kind == "anyof":
            for alt in node[1]:
                self._step_value_start(alt, stack, b, anyof_depth + 1, out, seen)
            return
        if kind == "any":
            self._start_any_value(resolved, stack, b, out, seen)
            return
        if kind == "null":
            if b == 0x6E:  # 'n'
                self._push_branch(out, seen, (("lit", b"null", 1), stack))
            return
        if kind == "boolean":
            if b == 0x74:  # 't'
                self._push_branch(out, seen, (("lit", b"true", 1), stack))
            elif b == 0x66:  # 'f'
                self._push_branch(out, seen, (("lit", b"false", 1), stack))
            return
        if kind in ("integer", "number"):
            phase = _start_num_byte(b)
            if phase is not None:
                self._push_branch(out, seen, (("num", kind == "integer", phase), stack))
            return
        if kind == "string":
            if b == 0x22:  # '"'
                self._push_branch(out, seen, (("str", _ESC_NONE, _Utf8State.READY), stack))
            return
        if kind == "literal":
            target: bytes = node[1]
            if target and target[0] == b:
                if len(target) == 1:
                    self._finish_value(stack, out, seen)
                else:
                    self._push_branch(out, seen, (("slit", resolved, 1), stack))
            return
        if kind == "enum":
            items: Tuple[bytes, ...] = node[1]
            has_longer = False
            exact = False
            for item in items:
                if item and item[0] == b:
                    if len(item) == 1:
                        exact = True
                    else:
                        has_longer = True
            if has_longer:
                self._push_branch(out, seen, (("senum", resolved, bytes((b,))), stack))
            elif exact:
                self._finish_value(stack, out, seen)
            return
        if kind == "object":
            if b == 0x7B and self._can_fit(resolved, len(stack)):  # '{'
                frame = ("obj", resolved, frozenset(), False, None, False)
                self._push_branch(out, seen, (("obj_open", resolved), stack + (frame,)))
            return
        if kind == "array":
            if b == 0x5B and self._can_fit(resolved, len(stack)):  # '['
                frame = ("arr", resolved, 0)
                self._push_branch(out, seen, (("arr_open", resolved), stack + (frame,)))
            return

    def _start_any_value(
        self,
        sid: int,
        stack: Tuple[Tuple[Any, ...], ...],
        b: int,
        out: List[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]],
        seen: Set[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]],
    ) -> None:
        if b == 0x7B:  # '{'
            if len(stack) < self._arena.max_depth:
                frame = ("obj", sid, frozenset(), False, None, False)
                self._push_branch(out, seen, (("obj_open", sid), stack + (frame,)))
        elif b == 0x5B:  # '['
            if len(stack) < self._arena.max_depth:
                frame = ("arr", sid, 0)
                self._push_branch(out, seen, (("arr_open", sid), stack + (frame,)))
        elif b == 0x22:  # '"'
            self._push_branch(out, seen, (("str", _ESC_NONE, _Utf8State.READY), stack))
        elif b == 0x74:  # 't'
            self._push_branch(out, seen, (("lit", b"true", 1), stack))
        elif b == 0x66:  # 'f'
            self._push_branch(out, seen, (("lit", b"false", 1), stack))
        elif b == 0x6E:  # 'n'
            self._push_branch(out, seen, (("lit", b"null", 1), stack))
        else:
            phase = _start_num_byte(b)
            if phase is not None:
                self._push_branch(out, seen, (("num", False, phase), stack))

    def _fill_branch_mask(
        self,
        br: Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]],
        out: Set[int],
    ) -> None:
        atom, stack = br
        kind = atom[0]
        depth = len(stack)

        if kind == "done":
            if atom[1] < MAX_DONE_TRAILING_WS:
                out.update(_WS_BYTES)
        elif kind == "val":
            out.update(_WS_BYTES)
            self._mark_value_start(atom[1], depth, 0, out)
        elif kind == "obj_open":
            out.update(_WS_BYTES)
            if stack and stack[-1][0] == "obj":
                seen_keys = stack[-1][2]
                has_any = stack[-1][5]
                if not has_any and self._object_can_close(atom[1], seen_keys):
                    out.add(0x7D)
                if self._object_can_add_key(atom[1], seen_keys, depth):
                    out.add(0x22)
        elif kind == "obj_key":
            sid, raw, esc, utf8 = atom[1], atom[2], atom[3], atom[4]
            node = self._arena.get(sid)
            if node[0] == "object" and stack and stack[-1][0] == "obj":
                props, _, add_kind, add_sid = node[1], node[2], node[3], node[4]
                seen_keys = stack[-1][2]
                extra_ok = (add_kind == "allow") or (
                    add_kind == "schema" and self._can_fit(add_sid, depth)
                )
                if extra_ok:
                    _allowed_str_bytes(esc, utf8, out)
                else:
                    rlen = len(raw)
                    for p in props:
                        if p.name in seen_keys or not self._can_fit(p.schema_id, depth):
                            continue
                        if p.escaped_bytes.startswith(raw):
                            if len(p.escaped_bytes) == rlen:
                                out.add(0x22)
                            else:
                                out.add(p.escaped_bytes[rlen])
            else:
                _allowed_str_bytes(esc, utf8, out)
        elif kind == "str":
            _allowed_str_bytes(atom[1], atom[2], out)
        elif kind == "obj_colon":
            out.update(_WS_BYTES)
            out.add(0x3A)
        elif kind == "obj_after":
            out.update(_WS_BYTES)
            if stack and stack[-1][0] == "obj":
                sid = stack[-1][1]
                seen_keys = stack[-1][2]
                if self._object_can_add_key(sid, seen_keys, depth):
                    out.add(0x2C)
                if self._object_can_close(sid, seen_keys):
                    out.add(0x7D)
        elif kind == "arr_open":
            out.update(_WS_BYTES)
            items_sid, min_items, max_items = self._array_meta(atom[1])
            if min_items == 0:
                out.add(0x5D)
            if max_items is None or max_items > 0:
                elem_sid = items_sid if items_sid is not None else _ANY_SENTINEL
                if self._can_fit(elem_sid, depth):
                    self._mark_value_start(elem_sid, depth, 0, out)
        elif kind == "arr_after":
            out.update(_WS_BYTES)
            if stack and stack[-1][0] == "arr":
                sid = stack[-1][1]
                count = stack[-1][2]
                items_sid, min_items, max_items = self._array_meta(sid)
                elem_sid = items_sid if items_sid is not None else _ANY_SENTINEL
                if (max_items is None or count < max_items) and self._can_fit(elem_sid, depth):
                    out.add(0x2C)
                if count >= min_items:
                    out.add(0x5D)
        elif kind == "num":
            int_only, phase = atom[1], atom[2]
            for b in b"0123456789.eE+-":
                if _step_num_byte(int_only, phase, b) is not None:
                    out.add(b)
            if _num_can_end(phase):
                ended: List[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]] = []
                ended_seen: Set[Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]] = set()
                self._finish_value(stack, ended, ended_seen)
                for eb in ended:
                    self._fill_branch_mask(eb, out)
        elif kind == "lit":
            target: bytes = atom[1]
            pos: int = atom[2]
            if pos < len(target):
                out.add(target[pos])
        elif kind == "slit":
            node = self._arena.get(atom[1])
            pos = atom[2]
            if node[0] == "literal" and pos < len(node[1]):
                out.add(node[1][pos])
        elif kind == "senum":
            node = self._arena.get(atom[1])
            if node[0] == "enum":
                raw = atom[2]
                rlen = len(raw)
                exact_now = False
                for item in node[1]:
                    if item.startswith(raw):
                        if len(item) == rlen:
                            exact_now = True
                        else:
                            out.add(item[rlen])
                if exact_now:
                    ended = []
                    ended_seen = set()
                    self._finish_value(stack, ended, ended_seen)
                    for eb in ended:
                        self._fill_branch_mask(eb, out)

    def _mark_value_start(
        self, sid: int, stack_depth: int, anyof_depth: int, out: Set[int]
    ) -> None:
        if anyof_depth > MAX_ANYOF_DEPTH:
            return
        resolved = self._arena.resolve_id(sid)
        node = self._arena.get(resolved)
        kind = node[0]

        if kind in ("unsat", "ref"):
            return
        if kind == "anyof":
            for alt in node[1]:
                self._mark_value_start(alt, stack_depth, anyof_depth + 1, out)
        elif kind == "any":
            if stack_depth < self._arena.max_depth:
                out.add(0x7B)
                out.add(0x5B)
            out.update(b'"tfn-')
            out.update(_DIGIT_BYTES)
        elif kind == "null":
            out.add(0x6E)
        elif kind == "boolean":
            out.add(0x74)
            out.add(0x66)
        elif kind in ("integer", "number"):
            out.add(0x2D)
            out.update(_DIGIT_BYTES)
        elif kind == "string":
            out.add(0x22)
        elif kind == "literal":
            if node[1]:
                out.add(node[1][0])
        elif kind == "enum":
            for item in node[1]:
                if item:
                    out.add(item[0])
        elif kind == "object":
            if self._can_fit(resolved, stack_depth):
                out.add(0x7B)
        elif kind == "array":
            if self._can_fit(resolved, stack_depth):
                out.add(0x5B)


# ==============================================================================
# 4. Native Qwen4 Tool-Call Automaton (`Qwen4ToolAutomaton`)
# ==============================================================================

_FN_OPEN_PREFIX: bytes = b"<function="
_PARAM_OPEN_PREFIX: bytes = b"<parameter="
_PARAM_CLOSE_TAG: bytes = b"</parameter>"
_FN_CLOSE_TAG: bytes = b"</function>"
_LITERAL_TOOL_OPEN: bytes = b"<tool_call>"
_LITERAL_TOOL_CLOSE: bytes = b"</tool_call>"


def _contains_forbidden_tag_char(s: str) -> bool:
    return any(b in _FORBIDDEN_TAG_BYTES for b in s.encode("utf-8"))


def _advance_tag_match(tag: bytes, matched: int, b: int) -> int:
    if matched < len(tag) and tag[matched] == b:
        return matched + 1
    return 1 if b == tag[0] else 0


class Qwen4ToolAutomaton:
    """Byte + control-token automaton enforcing native Qwen4 `<tool_call>` XML invocations."""

    __slots__ = (
        "allowed_tools",
        "allow_multiple",
        "tool_open_id",
        "tool_close_id",
        "_tool_name_bytes",
        "_allowed_param_bytes",
        "_required_param_bytes",
        "_state",
        "_cached_first_bytes",
    )

    def __init__(
        self,
        tools: Sequence[ToolConstraintSpec],
        allow_multiple: bool = False,
        *,
        tool_open_id: Optional[int] = None,
        tool_close_id: Optional[int] = None,
        _state: Optional[Tuple[Any, ...]] = None,
    ) -> None:
        if not tools:
            raise ConstraintValidationError("tool constraint requires at least one declared tool")
        specs = list(tools)
        seen_names: Set[str] = set()
        for spec in specs:
            if (
                not spec.name
                or spec.name.strip() != spec.name
                or _contains_forbidden_tag_char(spec.name)
            ):
                raise ConstraintValidationError(
                    f"tool constraint has invalid tool name `{spec.name}`"
                )
            if spec.name in seen_names:
                raise ConstraintValidationError(
                    f"tool constraint contains duplicate tool name `{spec.name}`"
                )
            seen_names.add(spec.name)
            for req in spec.required_params:
                if not req or _contains_forbidden_tag_char(req):
                    raise ConstraintValidationError(
                        f"tool `{spec.name}` has invalid required parameter name `{req}`"
                    )
            if spec.allowed_params is not None:
                for p in spec.allowed_params:
                    if not p or _contains_forbidden_tag_char(p):
                        raise ConstraintValidationError(
                            f"tool `{spec.name}` has invalid parameter name `{p}`"
                        )
                for req in spec.required_params:
                    if req not in spec.allowed_params:
                        raise ConstraintValidationError(
                            f"tool `{spec.name}` requires undeclared parameter `{req}`"
                        )

        self.allowed_tools: Tuple[ToolConstraintSpec, ...] = tuple(specs)
        self.allow_multiple: bool = bool(allow_multiple)
        self.tool_open_id: Optional[int] = int(tool_open_id) if tool_open_id is not None else None
        self.tool_close_id: Optional[int] = int(tool_close_id) if tool_close_id is not None else None
        self._tool_name_bytes: Tuple[bytes, ...] = tuple(t.name.encode("utf-8") for t in specs)
        self._allowed_param_bytes: Tuple[Optional[Tuple[Tuple[str, bytes], ...]], ...] = tuple(
            tuple((p, p.encode("utf-8")) for p in sorted(t.allowed_params))
            if t.allowed_params is not None
            else None
            for t in specs
        )
        self._required_param_bytes: Tuple[Tuple[Tuple[str, bytes], ...], ...] = tuple(
            tuple((r, r.encode("utf-8")) for r in t.required_params) for t in specs
        )
        self._state: Tuple[Any, ...] = _state if _state is not None else ("before_open", 0, 0)
        self._cached_first_bytes: Optional[FrozenSet[int]] = None

    def clone(self) -> "Qwen4ToolAutomaton":
        return Qwen4ToolAutomaton(
            self.allowed_tools,
            self.allow_multiple,
            tool_open_id=self.tool_open_id,
            tool_close_id=self.tool_close_id,
            _state=self._state,
        )

    def is_accepting(self) -> bool:
        """Return True when at least one complete `<tool_call>...</tool_call>` has closed."""
        return self._state[0] == "after_close" and self._state[2] == 0

    def is_complete(self) -> bool:
        return self.is_accepting()

    def _tool_can_close(self, tool_idx: int, seen_params: FrozenSet[str]) -> bool:
        return all(req in seen_params for req in self.allowed_tools[tool_idx].required_params)

    def _tool_can_add_param(self, tool_idx: int, seen_params: FrozenSet[str]) -> bool:
        allowed = self.allowed_tools[tool_idx].allowed_params
        if allowed is None:
            return True
        return any(p not in seen_params for p in allowed)

    def allowed_first_bytes(self) -> FrozenSet[int]:
        """Return cached O(1) frozenset of byte values accepted as the immediate next byte."""
        cached = self._cached_first_bytes
        if cached is not None:
            return cached
        out: Set[int] = set()
        st = self._state
        kind = st[0]

        if kind == "before_open":
            ws, lit_pos = st[1], st[2]
            if lit_pos == 0:
                if ws < MAX_LEADING_WS:
                    out.add(0x0A)
                    out.add(0x20)
                if self.tool_open_id is None:
                    out.add(_LITERAL_TOOL_OPEN[0])
            elif lit_pos < len(_LITERAL_TOOL_OPEN):
                out.add(_LITERAL_TOOL_OPEN[lit_pos])
        elif kind == "expect_fn_prefix":
            allow_nl, pos = st[1], st[2]
            if pos == 0 and allow_nl:
                out.add(0x0A)
            if pos < len(_FN_OPEN_PREFIX):
                out.add(_FN_OPEN_PREFIX[pos])
        elif kind == "fn_name":
            buf: bytes = st[1]
            blen = len(buf)
            for tb in self._tool_name_bytes:
                if tb.startswith(buf):
                    out.add(0x3E if len(tb) == blen else tb[blen])  # '>' or next byte
        elif kind in ("expect_fn_nl", "expect_param_nl"):
            out.add(0x0A)
        elif kind == "between_params":
            if st[3]:  # allow_nl
                out.add(0x0A)
            out.add(0x3C)  # '<'
        elif kind == "tag_dispatch":
            tool_idx, seen_params = st[1], st[2]
            if self._tool_can_add_param(tool_idx, seen_params):
                out.add(ord("p"))
            if self._tool_can_close(tool_idx, seen_params):
                out.add(ord("/"))
        elif kind == "expect_param_prefix":
            pos = st[3]
            if pos < len(_PARAM_OPEN_PREFIX):
                out.add(_PARAM_OPEN_PREFIX[pos])
        elif kind == "param_name":
            tool_idx, seen_params, buf = st[1], st[2], st[3]
            blen = len(buf)
            allowed_pairs = self._allowed_param_bytes[tool_idx]
            if allowed_pairs is not None:
                for pname, pb in allowed_pairs:
                    if pname in seen_params:
                        continue
                    if pb.startswith(buf):
                        out.add(0x3E if len(pb) == blen else pb[blen])
            else:
                if blen > 0:
                    out.add(0x3E)
                if blen < MAX_OPEN_PARAM_NAME_LEN:
                    out.update(_OPEN_PARAM_NAME_BYTES)
                for rname, rb in self._required_param_bytes[tool_idx]:
                    if rname in seen_params:
                        continue
                    if rb.startswith(buf):
                        out.add(0x3E if len(rb) == blen else rb[blen])
        elif kind == "param_value":
            utf8: int = st[3]
            if utf8 == _Utf8State.READY:
                out.update(_PARAM_VALUE_READY_BYTES)
            else:
                out.update(_utf8_cont_bytes(utf8))
        elif kind == "expect_fn_close":
            pos = st[1]
            if pos < len(_FN_CLOSE_TAG):
                out.add(_FN_CLOSE_TAG[pos])
        elif kind == "before_close":
            allow_nl, lit_pos = st[1], st[2]
            if lit_pos == 0:
                if allow_nl:
                    out.add(0x0A)
                if self.tool_close_id is None:
                    out.add(_LITERAL_TOOL_CLOSE[0])
            elif lit_pos < len(_LITERAL_TOOL_CLOSE):
                out.add(_LITERAL_TOOL_CLOSE[lit_pos])
        elif kind == "after_close":
            if self.allow_multiple:
                ws, lit_pos = st[1], st[2]
                if lit_pos == 0:
                    if ws < MAX_LEADING_WS:
                        out.add(0x0A)
                        out.add(0x20)
                    if self.tool_open_id is None:
                        out.add(_LITERAL_TOOL_OPEN[0])
                elif lit_pos < len(_LITERAL_TOOL_OPEN):
                    out.add(_LITERAL_TOOL_OPEN[lit_pos])

        res = frozenset(out)
        self._cached_first_bytes = res
        return res

    def _step_byte_state(self, st: Tuple[Any, ...], b: int) -> Optional[Tuple[Any, ...]]:
        kind = st[0]

        if kind == "before_open":
            ws, lit_pos = st[1], st[2]
            if lit_pos == 0 and b in (0x0A, 0x20) and ws < MAX_LEADING_WS:
                return ("before_open", ws + 1, 0)
            if self.tool_open_id is None and lit_pos < len(_LITERAL_TOOL_OPEN) and _LITERAL_TOOL_OPEN[lit_pos] == b:
                if lit_pos + 1 == len(_LITERAL_TOOL_OPEN):
                    return ("expect_fn_prefix", True, 0)
                return ("before_open", ws, lit_pos + 1)
            return None

        if kind == "expect_fn_prefix":
            allow_nl, pos = st[1], st[2]
            if pos == 0 and allow_nl and b == 0x0A:
                return ("expect_fn_prefix", False, 0)
            if pos < len(_FN_OPEN_PREFIX) and _FN_OPEN_PREFIX[pos] == b:
                if pos + 1 == len(_FN_OPEN_PREFIX):
                    return ("fn_name", b"")
                return ("expect_fn_prefix", False, pos + 1)
            return None

        if kind == "fn_name":
            buf: bytes = st[1]
            if b == 0x3E:  # '>'
                for idx, tb in enumerate(self._tool_name_bytes):
                    if tb == buf:
                        return ("expect_fn_nl", idx)
                return None
            next_buf = buf + bytes((b,))
            if any(tb.startswith(next_buf) for tb in self._tool_name_bytes):
                return ("fn_name", next_buf)
            return None

        if kind == "expect_fn_nl":
            return ("between_params", st[1], frozenset(), False) if b == 0x0A else None

        if kind == "between_params":
            tool_idx, seen_params, allow_nl = st[1], st[2], st[3]
            if allow_nl and b == 0x0A:
                return ("between_params", tool_idx, seen_params, False)
            if b == 0x3C:  # '<'
                return ("tag_dispatch", tool_idx, seen_params)
            return None

        if kind == "tag_dispatch":
            tool_idx, seen_params = st[1], st[2]
            if b == ord("p") and self._tool_can_add_param(tool_idx, seen_params):
                return ("expect_param_prefix", tool_idx, seen_params, 2)
            if b == ord("/") and self._tool_can_close(tool_idx, seen_params):
                return ("expect_fn_close", 2)
            return None

        if kind == "expect_param_prefix":
            tool_idx, seen_params, pos = st[1], st[2], st[3]
            if pos < len(_PARAM_OPEN_PREFIX) and _PARAM_OPEN_PREFIX[pos] == b:
                if pos + 1 == len(_PARAM_OPEN_PREFIX):
                    return ("param_name", tool_idx, seen_params, b"")
                return ("expect_param_prefix", tool_idx, seen_params, pos + 1)
            return None

        if kind == "param_name":
            tool_idx, seen_params, buf = st[1], st[2], st[3]
            if b == 0x3E:  # '>'
                try:
                    key = buf.decode("utf-8")
                except UnicodeDecodeError:
                    return None
                if not key or key in seen_params:
                    return None
                allowed = self.allowed_tools[tool_idx].allowed_params
                if allowed is not None and key not in allowed:
                    return None
                return ("expect_param_nl", tool_idx, seen_params | {key})
            next_buf = buf + bytes((b,))
            allowed_pairs = self._allowed_param_bytes[tool_idx]
            if allowed_pairs is not None:
                if any(
                    pname not in seen_params and pb.startswith(next_buf)
                    for pname, pb in allowed_pairs
                ):
                    return ("param_name", tool_idx, seen_params, next_buf)
                return None
            matches_req = any(
                rname not in seen_params and rb.startswith(next_buf)
                for rname, rb in self._required_param_bytes[tool_idx]
            )
            open_ok = len(next_buf) <= MAX_OPEN_PARAM_NAME_LEN and all(
                c in _OPEN_PARAM_NAME_BYTES for c in next_buf
            )
            if open_ok or matches_req:
                return ("param_name", tool_idx, seen_params, next_buf)
            return None

        if kind == "expect_param_nl":
            if b == 0x0A:
                return ("param_value", st[1], st[2], _Utf8State.READY, 0, 0)
            return None

        if kind == "param_value":
            tool_idx, seen_params, utf8, close_match, fn_close_guard = (
                st[1],
                st[2],
                st[3],
                st[4],
                st[5],
            )
            if utf8 == _Utf8State.READY and ((b < 0x20 and b not in _WS_BYTES) or b == 0x7F):
                return None
            next_u8 = _step_utf8_byte(utf8, b)
            if next_u8 is None:
                return None
            next_close = _advance_tag_match(_PARAM_CLOSE_TAG, close_match, b)
            if next_close == len(_PARAM_CLOSE_TAG):
                return ("between_params", tool_idx, seen_params, True)
            next_fn_close = _advance_tag_match(_FN_CLOSE_TAG, fn_close_guard, b)
            if next_fn_close == len(_FN_CLOSE_TAG):
                return None
            return ("param_value", tool_idx, seen_params, next_u8, next_close, next_fn_close)

        if kind == "expect_fn_close":
            pos = st[1]
            if pos < len(_FN_CLOSE_TAG) and _FN_CLOSE_TAG[pos] == b:
                if pos + 1 == len(_FN_CLOSE_TAG):
                    return ("before_close", True, 0)
                return ("expect_fn_close", pos + 1)
            return None

        if kind == "before_close":
            allow_nl, lit_pos = st[1], st[2]
            if lit_pos == 0 and allow_nl and b == 0x0A:
                return ("before_close", False, 0)
            if self.tool_close_id is None and lit_pos < len(_LITERAL_TOOL_CLOSE) and _LITERAL_TOOL_CLOSE[lit_pos] == b:
                if lit_pos + 1 == len(_LITERAL_TOOL_CLOSE):
                    return ("after_close", 0, 0)
                return ("before_close", False, lit_pos + 1)
            return None

        if kind == "after_close":
            if not self.allow_multiple:
                return None
            ws, lit_pos = st[1], st[2]
            if lit_pos == 0 and b in (0x0A, 0x20) and ws < MAX_LEADING_WS:
                return ("after_close", ws + 1, 0)
            if self.tool_open_id is None and lit_pos < len(_LITERAL_TOOL_OPEN) and _LITERAL_TOOL_OPEN[lit_pos] == b:
                if lit_pos + 1 == len(_LITERAL_TOOL_OPEN):
                    return ("expect_fn_prefix", True, 0)
                return ("after_close", ws, lit_pos + 1)
            return None

        return None

    def _step_token_state(
        self,
        tok_id: int,
        token_bytes: Optional[bytes],
        *,
        is_eos: bool,
        is_special: bool,
    ) -> Optional[Tuple[Any, ...]]:
        if is_eos:
            return self._state if self.is_accepting() else None
        if self.tool_open_id is not None and tok_id == self.tool_open_id:
            if self._state[0] == "before_open" and self._state[2] == 0:
                return ("expect_fn_prefix", True, 0)
            if self._state[0] == "after_close" and self._state[2] == 0 and self.allow_multiple:
                return ("expect_fn_prefix", True, 0)
            return None
        if self.tool_close_id is not None and tok_id == self.tool_close_id:
            if self._state[0] == "before_close" and self._state[2] == 0:
                return ("after_close", 0, 0)
            return None
        if is_special:
            return None
        if not token_bytes:
            return None
        cur: Optional[Tuple[Any, ...]] = self._state
        for b in token_bytes:
            assert cur is not None
            cur = self._step_byte_state(cur, b)
            if cur is None:
                return None
        return cur

    def step_byte(self, b: int) -> bool:
        bv = int(b)
        if bv < 0 or bv > 255:
            return False
        nxt = self._step_byte_state(self._state, bv)
        if nxt is None:
            return False
        self._state = nxt
        self._cached_first_bytes = None
        return True

    def can_accept_bytes(self, bs: Union[bytes, bytearray, memoryview]) -> bool:
        cur: Optional[Tuple[Any, ...]] = self._state
        for b in bs:
            assert cur is not None
            cur = self._step_byte_state(cur, b)
            if cur is None:
                return False
        return True

    def advance_bytes(self, bs: Union[bytes, bytearray, memoryview]) -> bool:
        cur: Optional[Tuple[Any, ...]] = self._state
        for b in bs:
            assert cur is not None
            cur = self._step_byte_state(cur, b)
            if cur is None:
                return False
        assert cur is not None
        self._state = cur
        self._cached_first_bytes = None
        return True

    def can_accept_token(
        self,
        tok_id: int,
        token_bytes: Optional[bytes] = None,
        *,
        is_eos: bool = False,
        is_special: bool = False,
    ) -> bool:
        return (
            self._step_token_state(int(tok_id), token_bytes, is_eos=is_eos, is_special=is_special)
            is not None
        )

    def advance_token(
        self,
        tok_id: int,
        token_bytes: Optional[bytes] = None,
        *,
        is_eos: bool = False,
        is_special: bool = False,
    ) -> bool:
        nxt = self._step_token_state(int(tok_id), token_bytes, is_eos=is_eos, is_special=is_special)
        if nxt is None:
            return False
        self._state = nxt
        self._cached_first_bytes = None
        return True


# ==============================================================================
# 5. OpenAI & Anthropic Request Constraint Resolution
# ==============================================================================


def _as_mapping(obj: Any) -> Optional[Mapping[str, Any]]:
    if isinstance(obj, Mapping):
        return obj
    if hasattr(obj, "model_dump"):
        try:
            dumped = obj.model_dump()
            if isinstance(dumped, Mapping):
                return dumped
        except Exception:
            pass
    return None


def _extract_tool_spec(raw: Any) -> ToolConstraintSpec:
    obj = _as_mapping(raw)
    if obj is None:
        raise ConstraintValidationError("tool declaration must be an object", param="tools")
    func = obj.get("function") if isinstance(obj.get("function"), Mapping) else obj
    raw_name = func.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ConstraintValidationError("tool declaration requires a non-empty `name`", param="tools")
    name = raw_name.strip()

    if "parameters" in func and func["parameters"] is not None:
        schema_val = func["parameters"]
    elif "input_schema" in func and func["input_schema"] is not None:
        schema_val = func["input_schema"]
    else:
        schema_val = None

    if schema_val is not None and not isinstance(schema_val, Mapping):
        raise ConstraintValidationError(
            f"tool `{name}` schema (`parameters`/`input_schema`) must be a JSON object",
            param="tools",
        )

    required_params: List[str] = []
    allowed_params: Optional[Set[str]] = None
    if isinstance(schema_val, Mapping):
        schema_type = schema_val.get("type")
        if schema_type is not None and schema_type != "object":
            raise ConstraintValidationError(
                f"tool `{name}` schema `type` must be `object`, got `{schema_type}`",
                param="tools",
            )
        raw_req = schema_val.get("required")
        if isinstance(raw_req, list):
            for r in raw_req:
                if isinstance(r, str) and r not in required_params:
                    required_params.append(r)
        if schema_val.get("additionalProperties") is False:
            props = schema_val.get("properties")
            if isinstance(props, Mapping):
                allowed_params = {str(k) for k in props.keys()}
            else:
                allowed_params = set()

    return ToolConstraintSpec(
        name=name,
        required_params=required_params,
        allowed_params=allowed_params,
    )


def _extract_all_tool_specs(tools: Optional[Sequence[Any]]) -> List[ToolConstraintSpec]:
    if not tools:
        raise ConstraintValidationError(
            "`tool_choice` requires at least one tool in `tools`",
            param="tool_choice",
        )
    specs: List[ToolConstraintSpec] = []
    seen: Set[str] = set()
    for tool in tools:
        spec = _extract_tool_spec(tool)
        if spec.name in seen:
            raise ConstraintValidationError(
                f"duplicate tool declaration `{spec.name}` in `tools`",
                param="tools",
            )
        seen.add(spec.name)
        specs.append(spec)
    return specs


def _find_tool_spec(tools: Optional[Sequence[Any]], target: str) -> ToolConstraintSpec:
    specs = _extract_all_tool_specs(tools)
    for spec in specs:
        if spec.name == target:
            return spec
    raise ConstraintValidationError(
        f"`tool_choice` references undeclared tool `{target}`",
        param="tool_choice",
    )


def _parse_openai_response_format(response_format: Any) -> Tuple[Optional[str], Optional[Any]]:
    if response_format is None:
        return None, None
    rf = _as_mapping(response_format)
    if rf is None:
        raise ConstraintValidationError(
            "`response_format` must be a JSON object",
            param="response_format",
        )
    raw_type = rf.get("type")
    if not isinstance(raw_type, str) or not raw_type.strip():
        raise ConstraintValidationError(
            "unsupported or missing `response_format.type`",
            param="response_format",
        )
    kind = raw_type.strip().lower()
    if kind == "text":
        return None, None
    if kind == "json_object":
        return "json_object", None
    if kind == "json_schema":
        schema: Any = None
        js = rf.get("json_schema")
        if js is not None:
            js_map = _as_mapping(js)
            if js_map is None:
                raise ConstraintValidationError(
                    "`response_format.json_schema` must be a JSON object",
                    param="response_format",
                )
            if "schema" in js_map and js_map["schema"] is not None:
                schema = js_map["schema"]
        if schema is None and "schema" in rf and rf["schema"] is not None:
            schema = rf["schema"]
        if schema is None:
            raise ConstraintValidationError(
                '`response_format` with `type: "json_schema"` requires `json_schema.schema`',
                param="response_format",
            )
        return "json_schema", schema
    raise ConstraintValidationError(
        f"unsupported or missing `response_format.type`: `{raw_type}`",
        param="response_format",
    )


def _parse_openai_tool_choice(
    tool_choice: Any,
    tools: Optional[Sequence[Any]],
    parallel_tool_calls: Optional[bool],
) -> Tuple[bool, Optional[Tuple[List[ToolConstraintSpec], bool]]]:
    if tool_choice is None:
        return False, None
    allow_parallel = True if parallel_tool_calls is None else bool(parallel_tool_calls)

    if isinstance(tool_choice, str):
        mode = tool_choice.strip().lower()
        if mode == "none":
            return True, None
        if mode == "auto":
            return False, None
        if mode == "required":
            specs = _extract_all_tool_specs(tools)
            return False, (specs, allow_parallel)
        raise ConstraintValidationError(
            f"unsupported `tool_choice`: `{tool_choice}`",
            param="tool_choice",
        )

    tc_obj = _as_mapping(tool_choice)
    if tc_obj is not None:
        if "type" in tc_obj and tc_obj["type"] is not None:
            raw_type = tc_obj["type"]
            if not isinstance(raw_type, str):
                raise ConstraintValidationError(
                    "`tool_choice.type` must be a string",
                    param="tool_choice",
                )
            kind = raw_type.strip().lower()
        elif "function" in tc_obj or "name" in tc_obj:
            kind = "function"
        else:
            raise ConstraintValidationError(
                "`tool_choice` object requires a `type` field",
                param="tool_choice",
            )

        if kind == "none":
            return True, None
        if kind == "auto":
            return False, None
        if kind in ("required", "any"):
            specs = _extract_all_tool_specs(tools)
            return False, (specs, allow_parallel)
        if kind in ("function", "tool"):
            name_val: Any = None
            fn_obj = tc_obj.get("function")
            if isinstance(fn_obj, Mapping):
                name_val = fn_obj.get("name")
            if name_val is None:
                name_val = tc_obj.get("name")
            if not isinstance(name_val, str) or not name_val.strip():
                raise ConstraintValidationError(
                    "`tool_choice` function object requires non-empty `function.name`",
                    param="tool_choice",
                )
            spec = _find_tool_spec(tools, name_val.strip())
            return False, ([spec], False)
        raise ConstraintValidationError(
            f"unsupported `tool_choice.type`: `{kind}`",
            param="tool_choice",
        )

    raise ConstraintValidationError(
        "`tool_choice` must be a string or object",
        param="tool_choice",
    )


def _finalize_constraint(
    json_kind: Optional[str],
    json_schema: Optional[Any],
    tools_disabled: bool,
    tool_pair: Optional[Tuple[List[ToolConstraintSpec], bool]],
) -> ResolvedConstraint:
    if json_kind is not None and tool_pair is not None:
        raise ConstraintValidationError(
            "cannot combine forced `tool_choice` with JSON `response_format` / `output_config.format`"
        )
    strip_tools = bool(tools_disabled or json_kind is not None)
    if json_kind == "json_object":
        return ResolvedConstraint(kind="json_object", strip_tools=True)
    if json_kind == "json_schema":
        validate_json_schema(json_schema)
        return ResolvedConstraint(kind="json_schema", schema=json_schema, strip_tools=True)
    if tool_pair is not None:
        specs, allow_multiple = tool_pair
        # Validate tool constraint specs upfront (catches required param not in allowed_params, invalid chars).
        Qwen4ToolAutomaton(specs, allow_multiple=allow_multiple)
        return ResolvedConstraint(
            kind="tool",
            tools=specs,
            allow_multiple=allow_multiple,
            strip_tools=False,
        )
    return ResolvedConstraint(kind="none", strip_tools=strip_tools)


def resolve_openai_constraint(
    response_format: Any = None,
    tool_choice: Any = None,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
    parallel_tool_calls: Optional[bool] = None,
) -> ResolvedConstraint:
    """Resolve OpenAI `response_format` + `tool_choice` + `tools` into a validated `ResolvedConstraint`."""
    json_kind, json_schema = _parse_openai_response_format(response_format)
    tools_disabled, tool_pair = _parse_openai_tool_choice(tool_choice, tools, parallel_tool_calls)
    return _finalize_constraint(json_kind, json_schema, tools_disabled, tool_pair)


def resolve_anthropic_constraint(
    output_config: Any = None,
    tool_choice: Any = None,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
) -> ResolvedConstraint:
    """Resolve Anthropic `output_config.format` + `tool_choice` + `tools` into a validated `ResolvedConstraint`."""
    json_kind: Optional[str] = None
    json_schema: Optional[Any] = None

    if output_config is not None:
        oc = _as_mapping(output_config)
        if oc is None:
            raise ConstraintValidationError(
                "Anthropic `output_config` must be a JSON object",
                param="output_config",
            )
        fmt_raw = oc.get("format")
        if fmt_raw is not None:
            fmt = _as_mapping(fmt_raw)
            if fmt is None:
                raise ConstraintValidationError(
                    "Anthropic `output_config.format` must be a JSON object",
                    param="output_config.format",
                )
            raw_type = fmt.get("type")
            if not isinstance(raw_type, str) or not raw_type.strip():
                raise ConstraintValidationError(
                    "unsupported or missing `output_config.format.type`",
                    param="output_config.format",
                )
            kind = raw_type.strip().lower()
            if kind == "text":
                pass
            elif kind == "json_object":
                json_kind = "json_object"
            elif kind == "json_schema":
                schema = fmt.get("schema") if "schema" in fmt else None
                if schema is None and isinstance(fmt.get("json_schema"), Mapping):
                    schema = fmt["json_schema"].get("schema")
                if schema is None:
                    raise ConstraintValidationError(
                        '`output_config.format` with `type: "json_schema"` requires `schema`',
                        param="output_config.format",
                    )
                json_kind = "json_schema"
                json_schema = schema
            else:
                raise ConstraintValidationError(
                    f"unsupported or missing `output_config.format.type`: `{raw_type}`",
                    param="output_config.format",
                )

    tools_disabled = False
    tool_pair: Optional[Tuple[List[ToolConstraintSpec], bool]] = None
    if tool_choice is not None:
        tc_obj = _as_mapping(tool_choice)
        if tc_obj is None:
            raise ConstraintValidationError(
                "Anthropic `tool_choice` must be an object",
                param="tool_choice",
            )
        raw_type = tc_obj.get("type")
        if not isinstance(raw_type, str) or not raw_type.strip():
            raise ConstraintValidationError(
                "Anthropic `tool_choice` requires a string `type` field",
                param="tool_choice",
            )
        kind = raw_type.strip().lower()
        disable_parallel = bool(tc_obj.get("disable_parallel_tool_use") is True)
        if kind == "none":
            tools_disabled = True
        elif kind == "auto":
            pass
        elif kind == "any":
            specs = _extract_all_tool_specs(tools)
            tool_pair = (specs, not disable_parallel)
        elif kind == "tool":
            name_val = tc_obj.get("name")
            if not isinstance(name_val, str) or not name_val.strip():
                raise ConstraintValidationError(
                    'Anthropic `tool_choice` with `type: "tool"` requires non-empty `name`',
                    param="tool_choice",
                )
            spec = _find_tool_spec(tools, name_val.strip())
            tool_pair = ([spec], False)
        else:
            raise ConstraintValidationError(
                f"unsupported Anthropic `tool_choice.type`: `{raw_type}`",
                param="tool_choice",
            )

    return _finalize_constraint(json_kind, json_schema, tools_disabled, tool_pair)


# ==============================================================================
# 6. Pre-Cached Tokenizer Piece Table & Two-Phase Constrained Decoder
# ==============================================================================

_HEX_BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


@functools.lru_cache(maxsize=1)
def _gpt2_unicode_to_byte() -> Dict[str, int]:
    """Inverse of standard GPT-2 / Qwen BPE `bytes_to_unicode()` mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _lookup_tok_id(tokenizer: Any, token_str: str) -> Optional[int]:
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        try:
            tid = tokenizer.convert_tokens_to_ids(token_str)
            if isinstance(tid, int) and tid >= 0:
                unk = getattr(tokenizer, "unk_token_id", None)
                if unk is None or tid != unk:
                    return int(tid)
        except Exception:
            pass
    return None


@dataclass(frozen=True)
class _TokenizerPieceTable:
    vocab_size: int
    piece_bytes: Tuple[bytes, ...]
    eos_ids: FrozenSet[int]
    special_ids: FrozenSet[int]
    think_close_id: Optional[int]
    tool_open_id: Optional[int]
    tool_close_id: Optional[int]
    tokens_by_first_byte: Tuple[Tuple[int, ...], ...]


_PIECE_TABLE_CACHE: "weakref.WeakKeyDictionary[Any, Dict[FrozenSet[int], _TokenizerPieceTable]]" = (
    weakref.WeakKeyDictionary()
)


def _get_tokenizer_piece_table(
    tokenizer: Any,
    eos_token_ids: Optional[Iterable[int]] = None,
) -> _TokenizerPieceTable:
    eos_key: FrozenSet[int] = (
        frozenset(int(x) for x in eos_token_ids) if eos_token_ids is not None else frozenset()
    )
    try:
        per_tok = _PIECE_TABLE_CACHE.get(tokenizer)
        if per_tok is not None and eos_key in per_tok:
            return per_tok[eos_key]
    except TypeError:
        per_tok = None

    table = _build_tokenizer_piece_table(tokenizer, eos_token_ids)
    try:
        bucket = _PIECE_TABLE_CACHE.setdefault(tokenizer, {})
        if len(bucket) < 8:
            bucket[eos_key] = table
    except TypeError:
        pass
    return table


def _build_tokenizer_piece_table(
    tokenizer: Any,
    eos_token_ids: Optional[Iterable[int]] = None,
) -> _TokenizerPieceTable:
    think_open_id = _lookup_tok_id(tokenizer, "<think>")
    think_close_id = _lookup_tok_id(tokenizer, "</think>")
    tool_open_id = _lookup_tok_id(tokenizer, "<tool_call>")
    tool_close_id = _lookup_tok_id(tokenizer, "</tool_call>")

    eos_set: Set[int] = set()
    if eos_token_ids is not None:
        eos_set.update(int(x) for x in eos_token_ids if int(x) >= 0)
    else:
        raw_eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(raw_eos, int) and raw_eos >= 0:
            eos_set.add(int(raw_eos))
        elif isinstance(raw_eos, (list, tuple, set)):
            eos_set.update(int(x) for x in raw_eos if isinstance(x, int) and x >= 0)
        for s in ("<|im_end|>", "<|endoftext|>"):
            tid = _lookup_tok_id(tokenizer, s)
            if tid is not None:
                eos_set.add(tid)

    special_set: Set[int] = set(eos_set)
    for ctrl in (think_open_id, think_close_id, tool_open_id, tool_close_id):
        if ctrl is not None:
            special_set.add(ctrl)
    for attr in ("all_special_ids", "_special_ids"):
        raw_sp = getattr(tokenizer, attr, None)
        if isinstance(raw_sp, (set, frozenset, list, tuple)):
            for x in raw_sp:
                if isinstance(x, int) and x >= 0:
                    special_set.add(int(x))
    added_dec = getattr(tokenizer, "added_tokens_decoder", None)
    if isinstance(added_dec, Mapping):
        for tid_k, tok_obj in added_dec.items():
            try:
                tid_i = int(tid_k)
            except (TypeError, ValueError):
                continue
            is_sp = getattr(tok_obj, "special", None)
            if is_sp is True or (isinstance(tok_obj, Mapping) and tok_obj.get("special") is True):
                special_set.add(tid_i)

    # Determine vocab_size cleanly across HF and mock tokenizers.
    vocab_candidates: List[int] = []
    vs_attr = getattr(tokenizer, "vocab_size", None)
    if isinstance(vs_attr, int) and vs_attr > 0:
        vocab_candidates.append(int(vs_attr))
    try:
        tlen = len(tokenizer)
        if isinstance(tlen, int) and tlen > 0:
            vocab_candidates.append(int(tlen))
    except Exception:
        pass
    vocab_map: Optional[Mapping[str, int]] = None
    if hasattr(tokenizer, "get_vocab"):
        try:
            vm = tokenizer.get_vocab()
            if isinstance(vm, Mapping) and vm:
                vocab_map = vm
                vocab_candidates.append(max(int(v) for v in vm.values()) + 1)
        except Exception:
            pass
    mock_pieces = getattr(tokenizer, "_pieces", None)
    if isinstance(mock_pieces, Mapping) and mock_pieces:
        vocab_candidates.append(max(int(k) for k in mock_pieces.keys()) + 1)
    if special_set:
        vocab_candidates.append(max(special_set) + 1)
    vocab_size = max(vocab_candidates) if vocab_candidates else 0

    # Qwen4 reserves IDs 248077..248319; exclude them from unconstrained generation.
    if vocab_size == 248320:
        special_set.update(range(248077, 248320))

    pieces: List[bytes] = [b""] * vocab_size

    # Fast path 1: Mock tokenizer with explicit `_pieces: Dict[int, str]`
    if isinstance(mock_pieces, Mapping) and vocab_map is None and not hasattr(tokenizer, "backend_tokenizer"):
        for tid_k, piece_val in mock_pieces.items():
            tid_i = int(tid_k)
            if 0 <= tid_i < vocab_size:
                if isinstance(piece_val, bytes):
                    pieces[tid_i] = piece_val
                else:
                    pieces[tid_i] = str(piece_val).encode("utf-8")
    # Fast path 2: Custom `token_bytes(tid)` method
    elif hasattr(tokenizer, "token_bytes"):
        for tid_i in range(vocab_size):
            if tid_i in special_set:
                continue
            tb = tokenizer.token_bytes(tid_i)
            pieces[tid_i] = bytes(tb) if tb else b""
    # Fast path 3: Verified GPT-2 / Qwen ByteLevel BPE (`get_vocab()` in <50 ms for 248K vocab)
    elif vocab_map is not None and _is_verified_gpt2_byte_level(tokenizer, vocab_map, special_set):
        u2b = _gpt2_unicode_to_byte()
        for tok_str, tid_raw in vocab_map.items():
            tid_i = int(tid_raw)
            if tid_i < 0 or tid_i >= vocab_size or tid_i in special_set:
                continue
            try:
                pieces[tid_i] = bytes(u2b[ch] for ch in tok_str)
            except KeyError:
                pieces[tid_i] = tok_str.encode("utf-8")
    # General fallback: per-token decode (with <0xNN> byte-fallback support)
    else:
        inv_vocab: Dict[int, str] = {}
        if vocab_map is not None:
            for k, v in vocab_map.items():
                inv_vocab[int(v)] = str(k)
        for tid_i in range(vocab_size):
            if tid_i in special_set:
                continue
            raw_tok_str = inv_vocab.get(tid_i)
            if raw_tok_str is not None:
                m = _HEX_BYTE_TOKEN_RE.match(raw_tok_str)
                if m is not None:
                    pieces[tid_i] = bytes((int(m.group(1), 16),))
                    continue
            try:
                txt = tokenizer.decode([tid_i], skip_special_tokens=False)
            except TypeError:
                txt = tokenizer.decode([tid_i])
            except Exception:
                txt = ""
            pieces[tid_i] = txt.encode("utf-8") if txt else b""

    # Build O(1) first-byte inverted index excluding special/EOS tokens.
    buckets: List[List[int]] = [[] for _ in range(256)]
    for tid_i, pb in enumerate(pieces):
        if tid_i in special_set or not pb:
            continue
        buckets[pb[0]].append(tid_i)

    return _TokenizerPieceTable(
        vocab_size=vocab_size,
        piece_bytes=tuple(pieces),
        eos_ids=frozenset(eos_set),
        special_ids=frozenset(special_set),
        think_close_id=think_close_id,
        tool_open_id=tool_open_id,
        tool_close_id=tool_close_id,
        tokens_by_first_byte=tuple(tuple(b) for b in buckets),
    )


def _is_verified_gpt2_byte_level(
    tokenizer: Any,
    vocab_map: Mapping[str, int],
    special_set: Set[int],
) -> bool:
    """Verify tokenizer uses standard GPT-2 byte-level unicode mapping before using fast decode."""
    u2b = _gpt2_unicode_to_byte()
    # Check 3 representative markers if present in vocab: space ('Ġ'), newline ('Ċ'), and ASCII '{'
    probes = ["Ġ", "Ċ", "{", "Ġthe", "ĊĊ"]
    checked = 0
    for p in probes:
        tid = vocab_map.get(p)
        if tid is None or int(tid) in special_set:
            continue
        try:
            expected = bytes(u2b[ch] for ch in p).decode("utf-8")
            actual = tokenizer.decode([int(tid)], skip_special_tokens=False)
        except Exception:
            return False
        if actual != expected:
            return False
        checked += 1
    return checked >= 2


def _draw_uniform(rng: Optional[Any]) -> float:
    if rng is None:
        return random.random()
    if hasattr(rng, "random"):
        return float(rng.random())
    if callable(rng):
        return float(rng())
    raise TypeError(f"Unsupported rng object: {type(rng)!r}")


class TwoPhaseConstrainedDecoder:
    """Think-aware constrained decoder orchestrating Phase A (`<think>`) -> Phase B (strict grammar)."""

    def __init__(
        self,
        tokenizer: Any,
        constraint: ResolvedConstraint,
        *,
        eos_token_ids: Optional[Iterable[int]] = None,
        starts_in_thinking: bool = False,
        max_depth: int = MAX_JSON_DEPTH,
    ) -> None:
        if not constraint.is_active:
            raise ConstraintValidationError("TwoPhaseConstrainedDecoder requires an active constraint")
        self.tokenizer = tokenizer
        self.constraint = constraint
        self._table = _get_tokenizer_piece_table(tokenizer, eos_token_ids=eos_token_ids)
        self.eos_ids: FrozenSet[int] = self._table.eos_ids
        self.think_close_id: Optional[int] = self._table.think_close_id
        self.tool_open_id: Optional[int] = self._table.tool_open_id
        self.tool_close_id: Optional[int] = self._table.tool_close_id

        self.automaton: Union[JsonSchemaAutomaton, Qwen4ToolAutomaton]
        if constraint.kind == "json_object":
            self.automaton = JsonSchemaAutomaton.json_object(max_depth=max_depth)
        elif constraint.kind == "json_schema":
            self.automaton = JsonSchemaAutomaton.from_schema(constraint.schema, max_depth=max_depth)
        elif constraint.kind == "tool":
            self.automaton = Qwen4ToolAutomaton(
                constraint.tools,
                allow_multiple=constraint.allow_multiple,
                tool_open_id=self.tool_open_id,
                tool_close_id=self.tool_close_id,
            )
        else:
            raise ConstraintValidationError(f"unsupported constraint kind: {constraint.kind}")

        self.in_think: bool = bool(starts_in_thinking)
        self._think_tail: str = ""

    def is_accepting(self) -> bool:
        """Return True when in Phase B and the active grammar has accepted a complete value."""
        return (not self.in_think) and self.automaton.is_accepting()

    def is_complete(self) -> bool:
        return self.is_accepting()

    def allowed_first_bytes(self) -> FrozenSet[int]:
        if self.in_think:
            return frozenset(range(256))
        return self.automaton.allowed_first_bytes()

    def force_close_think(self) -> Optional[int]:
        """Exit Phase A into Phase B and return the tokenizer's `</think>` token ID if defined."""
        self.in_think = False
        self._think_tail = ""
        return self.think_close_id

    def preview_think_token(self, tok_id: int) -> ThinkStep:
        """Preview a Phase A (`<think>`) token without mutating decoder state."""
        if not self.in_think:
            return ThinkStep.REJECT_AND_FORCE_CLOSE
        tid = int(tok_id)
        if tid < 0 or tid >= self._table.vocab_size:
            return ThinkStep.REJECT_AND_FORCE_CLOSE
        if self.think_close_id is not None and tid == self.think_close_id:
            return ThinkStep.TRANSITION_CLEAN
        if (
            tid in self.eos_ids
            or tid in self._table.special_ids
            or tid == self.tool_open_id
            or tid == self.tool_close_id
        ):
            return ThinkStep.REJECT_AND_FORCE_CLOSE
        bs = self._table.piece_bytes[tid]
        piece = bs.decode("utf-8", errors="replace")
        combined = self._think_tail + piece
        pos = combined.find(_THINK_CLOSE_TAG)
        if pos != -1:
            after = combined[pos + len(_THINK_CLOSE_TAG) :].encode("utf-8")
            if not after:
                return ThinkStep.TRANSITION_CLEAN
            if self.automaton.can_accept_bytes(after):
                return ThinkStep.TRANSITION_CLEAN
            return ThinkStep.REJECT_AND_FORCE_CLOSE
        return ThinkStep.ALLOW

    def can_accept_token(self, tok_id: int) -> bool:
        """Return True if `tok_id` is permitted in the current phase and grammar state."""
        tid = int(tok_id)
        if tid < 0 or tid >= self._table.vocab_size:
            return False
        if self.in_think:
            return self.preview_think_token(tid) != ThinkStep.REJECT_AND_FORCE_CLOSE
        if isinstance(self.automaton, JsonSchemaAutomaton):
            if tid in self.eos_ids:
                return self.automaton.is_accepting()
            if tid in self._table.special_ids:
                return False
            bs = self._table.piece_bytes[tid]
            return bool(bs) and self.automaton.can_accept_bytes(bs)
        return self.automaton.can_accept_token(
            tid,
            self._table.piece_bytes[tid],
            is_eos=(tid in self.eos_ids),
            is_special=(tid in self._table.special_ids),
        )

    def advance_token(self, tok_id: int) -> bool:
        """Advance decoder state by `tok_id`, transitioning Phase A -> Phase B upon `</think>`."""
        tid = int(tok_id)
        if tid < 0 or tid >= self._table.vocab_size:
            return False
        if self.in_think:
            if self.think_close_id is not None and tid == self.think_close_id:
                self.in_think = False
                self._think_tail = ""
                return True
            if (
                tid in self.eos_ids
                or tid in self._table.special_ids
                or tid == self.tool_open_id
                or tid == self.tool_close_id
            ):
                return False
            piece = self._table.piece_bytes[tid].decode("utf-8", errors="replace")
            combined = self._think_tail + piece
            pos = combined.find(_THINK_CLOSE_TAG)
            if pos != -1:
                after = combined[pos + len(_THINK_CLOSE_TAG) :].encode("utf-8")
                if after:
                    if not self.automaton.advance_bytes(after):
                        return False
                self.in_think = False
                self._think_tail = ""
                return True
            self._think_tail = combined[-16:] if len(combined) > 32 else combined
            return True

        if isinstance(self.automaton, JsonSchemaAutomaton):
            if tid in self.eos_ids:
                return self.automaton.is_accepting()
            if tid in self._table.special_ids:
                return False
            bs = self._table.piece_bytes[tid]
            return bool(bs) and self.automaton.advance_bytes(bs)
        return self.automaton.advance_token(
            tid,
            self._table.piece_bytes[tid],
            is_eos=(tid in self.eos_ids),
            is_special=(tid in self._table.special_ids),
        )

    @staticmethod
    def _sample_from_valid(
        valid: List[Tuple[int, float]],
        *,
        greedy: bool,
        eff_temp: float,
        top_p: float,
        top_k: int,
        min_p: float,
        penalty: float,
        seen: Optional[Set[int]],
        rng: Optional[Any],
    ) -> int:
        if penalty != 0.0 and seen:
            adj = [(tid, (v - penalty) if tid in seen else v) for tid, v in valid]
        else:
            adj = list(valid)

        if greedy:
            best_tid = adj[0][0]
            best_val = adj[0][1]
            for tid, v in adj[1:]:
                if v > best_val or (v == best_val and tid < best_tid):
                    best_tid = tid
                    best_val = v
            return best_tid

        adj.sort(key=lambda item: (-item[1], item[0]))
        if top_k > 0 and len(adj) > top_k:
            adj = adj[:top_k]

        max_v = adj[0][1]
        inv_t = 1.0 / eff_temp
        exps: List[Tuple[int, float]] = []
        total = 0.0
        for tid, v in adj:
            w = math.exp(max((v - max_v) * inv_t, -80.0))
            exps.append((tid, w))
            total += w
        if total <= 0.0 or not math.isfinite(total):
            return adj[0][0]

        probs = [(tid, w / total) for tid, w in exps]

        if 0.0 < min_p < 1.0:
            thresh = min_p * probs[0][1]
            kept = [(tid, p) for tid, p in probs if p >= thresh]
            if kept:
                probs = kept
                norm = sum(p for _, p in probs)
                if norm > 0.0:
                    probs = [(tid, p / norm) for tid, p in probs]

        if 0.0 < top_p < 1.0:
            cum = 0.0
            keep_n = len(probs)
            for idx, (_, p) in enumerate(probs):
                cum += p
                if cum >= top_p:
                    keep_n = idx + 1
                    break
            probs = probs[: max(1, keep_n)]
            norm = sum(p for _, p in probs)
            if norm > 0.0:
                probs = [(tid, p / norm) for tid, p in probs]

        u = _draw_uniform(rng)
        acc = 0.0
        for tid, p in probs:
            acc += p
            if u < acc:
                return tid
        return probs[-1][0]

    def _try_tier1_from_cands(
        self,
        cands: List[Tuple[int, float]],
        *,
        scan_v: int,
        cutoff: float,
        probe_k: int,
        tail_margin: float,
        greedy: bool,
        eff_temp: float,
        top_p: float,
        top_k: int,
        min_p: float,
        penalty: float,
        seen: Optional[Set[int]],
        rng: Optional[Any],
    ) -> Optional[int]:
        if not cands or penalty < 0.0:
            return None
        rmax = -math.inf
        min_raw = math.inf
        best_valid_adj = -math.inf
        valid: List[Tuple[int, float]] = []
        for tid, v in cands:
            if not math.isfinite(v):
                continue
            if v > rmax:
                rmax = v
            if v < min_raw:
                min_raw = v
            if self.can_accept_token(tid):
                adj_v = (v - penalty) if (penalty != 0.0 and seen and tid in seen) else v
                if adj_v > best_valid_adj:
                    best_valid_adj = adj_v
                valid.append((tid, v))

        if not valid or not math.isfinite(min_raw) or not math.isfinite(rmax):
            return None

        if len(cands) >= scan_v:
            omitted_bound = -math.inf
        elif len(cands) < probe_k:
            omitted_bound = rmax - cutoff
        else:
            omitted_bound = min_raw

        if greedy:
            if best_valid_adj > omitted_bound:
                return self._sample_from_valid(
                    valid,
                    greedy=True,
                    eff_temp=eff_temp,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    penalty=penalty,
                    seen=seen,
                    rng=rng,
                )
            return None

        if top_k > 0:
            if len(valid) >= top_k:
                adjs = sorted(
                    (
                        (v - penalty) if (penalty != 0.0 and seen and tid in seen) else v
                        for tid, v in valid
                    ),
                    reverse=True,
                )
                if adjs[top_k - 1] > omitted_bound:
                    return self._sample_from_valid(
                        valid,
                        greedy=False,
                        eff_temp=eff_temp,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        penalty=penalty,
                        seen=seen,
                        rng=rng,
                    )
            elif omitted_bound == -math.inf:
                return self._sample_from_valid(
                    valid,
                    greedy=False,
                    eff_temp=eff_temp,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    penalty=penalty,
                    seen=seen,
                    rng=rng,
                )
            return None

        if (best_valid_adj - omitted_bound) >= tail_margin:
            return self._sample_from_valid(
                valid,
                greedy=False,
                eff_temp=eff_temp,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                penalty=penalty,
                seen=seen,
                rng=rng,
            )
        return None

    def constrain_and_sample(
        self,
        logits_1d: Any,
        *,
        temp: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        seen_tokens: Optional[Set[int]] = None,
        rng: Optional[Any] = None,
    ) -> int:
        """Sample the next grammar-valid token using exact two-tier GPU top-K + first-byte-pruned fallback."""
        greedy = float(temp) <= 0.0
        eff_temp = max(float(temp), 1e-5)
        eff_top_k = max(0, int(top_k))
        eff_top_p = float(top_p)
        eff_min_p = max(0.0, float(min_p or 0.0))
        pen = float(presence_penalty or 0.0)
        seen = seen_tokens if (pen != 0.0 and seen_tokens) else None
        seen_len = len(seen) if seen is not None else 0

        is_np_or_seq = isinstance(logits_1d, (np.ndarray, list, tuple))
        raw_vocab = int(logits_1d.shape[-1]) if hasattr(logits_1d, "shape") else len(logits_1d)
        scan_v = min(raw_vocab, self._table.vocab_size)
        if scan_v <= 0:
            raise ConstraintValidationError("cannot sample from empty logits/vocabulary")

        probe_k = min(
            scan_v,
            _TIER1_GREEDY_TOPK if greedy else max(_TIER1_SAMPLED_TOPK, eff_top_k * 2),
        )
        tail_margin = (
            (_TIER1_TAIL_CUTOFF + math.log(max(scan_v, 1))) * eff_temp
            if eff_top_k == 0
            else _TIER1_TAIL_CUTOFF * eff_temp
        )
        cutoff = (_TIER1_TAIL_CUTOFF + max(pen, 0.0)) if greedy else (tail_margin + max(pen, 0.0))

        # Tier 1: GPU `logits_tail_pruned` / fast top-K probe (< 0.1 ms common case)
        if pen >= 0.0 and not is_np_or_seq:
            try:
                import mlx.core as mx
                from coastline_mlx.kernels.parallel_argmax import logits_tail_pruned

                arr_1d = logits_1d.reshape(-1)
                max_cands = max(4096, probe_k + seen_len + 64)
                # Align kernel's `14.0 * prune_temp + pen` cutoff exactly with our `cutoff`.
                prune_temp = 1.0 if greedy else (tail_margin / _TIER1_TAIL_CUTOFF)
                c_ids, c_vals, c_cnts, ovf = logits_tail_pruned(
                    arr_1d,
                    top_k=probe_k,
                    temp=prune_temp,
                    presence_penalty=pen,
                    seen_len=seen_len,
                    valid_vocab=scan_v,
                    max_cands=max_cands,
                )
                mx.eval(c_ids, c_vals, c_cnts, ovf)
                cnt = int(c_cnts[0].item())
                if (not bool(ovf.item())) and 0 < cnt <= max_cands:
                    ids_list = c_ids[0, :cnt].tolist()
                    vals_list = c_vals[0, :cnt].tolist()
                    cands = [(int(tid), float(v)) for tid, v in zip(ids_list, vals_list)]
                    chosen = self._try_tier1_from_cands(
                        cands,
                        scan_v=scan_v,
                        cutoff=cutoff,
                        probe_k=probe_k,
                        tail_margin=tail_margin,
                        greedy=greedy,
                        eff_temp=eff_temp,
                        top_p=eff_top_p,
                        top_k=eff_top_k,
                        min_p=eff_min_p,
                        penalty=pen,
                        seen=seen,
                        rng=rng,
                    )
                    if chosen is not None:
                        return chosen
            except Exception:
                pass

        # Materialize 1D float32 numpy row for Tier 1 CPU probe (when numpy/seq) and Tier 2 fallback.
        if is_np_or_seq:
            row = np.asarray(logits_1d, dtype=np.float32).reshape(-1)[:scan_v]
        else:
            import mlx.core as mx

            arr_1d = logits_1d.reshape(-1)[:scan_v].astype(mx.float32)
            mx.eval(arr_1d)
            row = np.asarray(arr_1d, dtype=np.float32)

        # Tier 1 CPU top-K probe for numpy/sequence inputs
        if is_np_or_seq and pen >= 0.0 and scan_v > probe_k and not np.any(np.isnan(row)):
            k_part = min(scan_v - 1, probe_k + seen_len)
            part_idx = np.argpartition(row, -k_part)[-k_part:]
            cands = [(int(i), float(row[int(i)])) for i in part_idx]
            chosen = self._try_tier1_from_cands(
                cands,
                scan_v=scan_v,
                cutoff=cutoff,
                probe_k=k_part,
                tail_margin=tail_margin,
                greedy=greedy,
                eff_temp=eff_temp,
                top_p=eff_top_p,
                top_k=eff_top_k,
                min_p=eff_min_p,
                penalty=pen,
                seen=seen,
                rng=rng,
            )
            if chosen is not None:
                return chosen

        # Tier 2: Full-vocab fallback pruned by O(1) `allowed_first_bytes()` index (>95% skipped!)
        valid = self._collect_valid_candidates_full(row, scan_v)
        if valid:
            return self._sample_from_valid(
                valid,
                greedy=greedy,
                eff_temp=eff_temp,
                top_p=eff_top_p,
                top_k=eff_top_k,
                min_p=eff_min_p,
                penalty=pen,
                seen=seen,
                rng=rng,
            )

        # Safety net (unreachable for validated satisfiable schemas): prefer EOS over crashing.
        for eos_id in sorted(self.eos_ids):
            if 0 <= eos_id < scan_v:
                return eos_id
        return int(np.argmax(row))

    def _collect_valid_candidates_full(
        self, row: np.ndarray, scan_v: int
    ) -> List[Tuple[int, float]]:
        valid: List[Tuple[int, float]] = []
        if self.in_think:
            for tid in range(scan_v):
                v = float(row[tid])
                if math.isfinite(v) and self.can_accept_token(tid):
                    valid.append((tid, v))
            return valid

        first_bytes = self.automaton.allowed_first_bytes()
        allow_eos = self.automaton.is_accepting()

        if allow_eos:
            for eos_id in self.eos_ids:
                if 0 <= eos_id < scan_v:
                    v = float(row[eos_id])
                    if math.isfinite(v):
                        valid.append((eos_id, v))

        if isinstance(self.automaton, Qwen4ToolAutomaton):
            for ctrl_id in (self.tool_open_id, self.tool_close_id):
                if ctrl_id is not None and 0 <= ctrl_id < scan_v:
                    v = float(row[ctrl_id])
                    if math.isfinite(v) and self.can_accept_token(ctrl_id):
                        valid.append((ctrl_id, v))

        buckets = self._table.tokens_by_first_byte
        for fb in first_bytes:
            for tid in buckets[fb]:
                if tid >= scan_v:
                    continue
                v = float(row[tid])
                if math.isfinite(v) and self.can_accept_token(tid):
                    valid.append((tid, v))
        return valid


__all__ = [
    "MAX_JSON_DEPTH",
    "MAX_NFA_BRANCHES",
    "ConstraintValidationError",
    "ToolConstraintSpec",
    "ResolvedConstraint",
    "ThinkStep",
    "resolve_openai_constraint",
    "resolve_anthropic_constraint",
    "validate_json_schema",
    "JsonSchemaAutomaton",
    "Qwen4ToolAutomaton",
    "TwoPhaseConstrainedDecoder",
]
