"""OpenAI tool-calling & reasoning-stream parsers for Coastline MLX (Qwen4, Inkling-2-Mini, Qwen3.8)."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple


@dataclass
class ParsedToolCall:
    """One structured OpenAI function tool call parsed from model output."""

    id: str
    name: str
    arguments: Dict[str, Any]
    arguments_json: str

    def to_openai_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments_json,
            },
        }

    def to_openai_delta_dict(self, index: int) -> Dict[str, Any]:
        return {
            "index": int(index),
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments_json,
            },
        }


@dataclass
class StreamParseResult:
    """Incremental structured output emitted by a stream parser step."""

    content: str = ""
    reasoning: str = ""
    tool_calls: List[ParsedToolCall] = field(default_factory=list)


# ==============================================================================
# 1. Request Normalization (Tools, Messages, Reasoning Controls)
# ==============================================================================


def normalize_tool_schemas(tools: Optional[Sequence[Mapping[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    """Normalize OpenAI / bare / Anthropic tool definitions into canonical OpenAI function schemas."""
    if not tools:
        return None
    out: List[Dict[str, Any]] = []
    for raw in tools:
        if not isinstance(raw, Mapping):
            continue
        if raw.get("type") == "function" and isinstance(raw.get("function"), Mapping):
            out.append(dict(raw))
        elif isinstance(raw.get("function"), Mapping):
            out.append({"type": "function", "function": dict(raw["function"])})
        elif "name" in raw and "input_schema" in raw:
            fn: Dict[str, Any] = {"name": raw["name"]}
            if "description" in raw and raw["description"] is not None:
                fn["description"] = raw["description"]
            fn["parameters"] = raw["input_schema"]
            out.append({"type": "function", "function": fn})
        elif "name" in raw:
            out.append({"type": "function", "function": dict(raw)})
    return out or None


def extract_tool_param_types(
    tools: Optional[Sequence[Mapping[str, Any]]],
) -> Dict[str, Dict[str, str]]:
    """Extract `{tool_name: {param_name: json_schema_type}}` for schema-aware XML arg parsing."""
    result: Dict[str, Dict[str, str]] = {}
    if not tools:
        return result
    for raw in tools:
        if not isinstance(raw, Mapping):
            continue
        fn = raw.get("function") if isinstance(raw.get("function"), Mapping) else raw
        if not isinstance(fn, Mapping):
            continue
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        params = fn.get("parameters") or fn.get("input_schema")
        if not isinstance(params, Mapping):
            continue
        props = params.get("properties")
        if not isinstance(props, Mapping):
            continue
        ptypes: Dict[str, str] = {}
        for pname, pspec in props.items():
            if not isinstance(pname, str) or not isinstance(pspec, Mapping):
                continue
            t = pspec.get("type")
            if isinstance(t, str):
                ptypes[pname] = t.lower()
            elif isinstance(t, list):
                non_null = [str(x).lower() for x in t if str(x).lower() != "null"]
                if len(non_null) == 1:
                    ptypes[pname] = non_null[0]
        if ptypes:
            result[name] = ptypes
    return result


def parse_arguments_to_dict(raw_args: Any) -> Dict[str, Any]:
    """Convert OpenAI JSON-string or dict tool-call arguments into a dict for Jinja templates.

    Both Qwen4 and Inkling-2-Mini chat templates require `tool_calls[].function.arguments` to be a
    parsed mapping (they raise a Jinja exception on raw JSON strings).
    """
    if raw_args is None:
        return {}
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            if isinstance(parsed, Mapping):
                return dict(parsed)
            if isinstance(parsed, list):
                merged: Dict[str, Any] = {}
                for item in parsed:
                    if isinstance(item, Mapping):
                        merged.update(item)
                return merged
            return {"value": parsed}
        except Exception:
            return {"raw": raw_args}
    return {"value": raw_args}


def extract_message_text(content: Any) -> str:
    """Extract plain text from OpenAI string or multipart content arrays."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and item.get("type") in (None, "text", "input_text", "output_text"):
                txt = item.get("text")
                if txt is not None:
                    parts.append(str(txt))
        return "".join(parts)
    return str(content)


def normalize_template_messages(
    messages: Sequence[Any],
    *,
    map_developer_to_system: bool = False,
) -> List[Dict[str, Any]]:
    """Normalize OpenAI chat messages for Hugging Face Jinja chat templates (Qwen4 & Inkling-2-Mini)."""
    out: List[Dict[str, Any]] = []
    for m in messages:
        if isinstance(m, Mapping):
            role = str(m.get("role", "user"))
            raw_content = m.get("content")
            name = m.get("name")
            tool_call_id = m.get("tool_call_id")
            raw_tcs = m.get("tool_calls")
            raw_fc = m.get("function_call")
            reasoning = m.get("reasoning_content")
            if reasoning is None:
                reasoning = m.get("reasoning")
        else:
            role = str(getattr(m, "role", "user"))
            raw_content = getattr(m, "content", "")
            name = getattr(m, "name", None)
            tool_call_id = getattr(m, "tool_call_id", None)
            raw_tcs = getattr(m, "tool_calls", None)
            raw_fc = getattr(m, "function_call", None)
            reasoning = getattr(m, "reasoning_content", None)
            if reasoning is None:
                reasoning = getattr(m, "reasoning", None)

        if role == "function":
            role = "tool"
        elif role == "developer" and map_developer_to_system:
            role = "system"

        msg_dict: Dict[str, Any] = {
            "role": role,
            "content": extract_message_text(raw_content),
        }
        if name:
            msg_dict["name"] = str(name)
        if tool_call_id:
            msg_dict["tool_call_id"] = str(tool_call_id)
        if reasoning:
            msg_dict["reasoning_content"] = str(reasoning)

        norm_tcs: List[Dict[str, Any]] = []
        if raw_tcs:
            for idx, tc in enumerate(raw_tcs):
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                fn_name = str(fn.get("name", ""))
                fn_args = parse_arguments_to_dict(fn.get("arguments"))
                tc_dict: Dict[str, Any] = {
                    "id": str(tc.get("id") or f"call_{idx}"),
                    "type": str(tc.get("type") or "function"),
                    "function": {
                        "name": fn_name,
                        "arguments": fn_args,
                    },
                }
                norm_tcs.append(tc_dict)
        elif isinstance(raw_fc, Mapping):
            norm_tcs.append(
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {
                        "name": str(raw_fc.get("name", "")),
                        "arguments": parse_arguments_to_dict(raw_fc.get("arguments")),
                    },
                }
            )
        if norm_tcs:
            msg_dict["tool_calls"] = norm_tcs

        out.append(msg_dict)
    return out


def _msg_field(msg: Any, key: str, default: Any = None) -> Any:
    if isinstance(msg, Mapping):
        return msg.get(key, default)
    return getattr(msg, key, default)


def reorder_consecutive_tool_results(messages: Sequence[Any]) -> List[Any]:
    """Reorder consecutive `role == 'tool'` messages by `tool_call_id` to match the preceding assistant's `tool_calls`.

    Unmatched tool results (missing or unknown `tool_call_id`) retain their original relative order
    after matched tool results. Non-tool messages pass through untouched.
    """
    msgs = list(messages)
    n = len(msgs)
    out: List[Any] = []
    id_pos: Dict[str, int] = {}
    i = 0

    while i < n:
        msg = msgs[i]
        role = str(_msg_field(msg, "role", "")).strip().lower()
        if role == "assistant":
            id_pos = {}
            raw_tcs = _msg_field(msg, "tool_calls") or ()
            for pos, tc in enumerate(raw_tcs):
                tc_id = (
                    tc.get("id")
                    if isinstance(tc, Mapping)
                    else getattr(tc, "id", None)
                )
                if tc_id:
                    id_pos.setdefault(str(tc_id), pos)
            out.append(msg)
            i += 1
            continue

        if role != "tool":
            id_pos = {}
            out.append(msg)
            i += 1
            continue

        start = i
        while i < n and str(_msg_field(msgs[i], "role", "")).strip().lower() == "tool":
            i += 1
        run = msgs[start:i]
        if len(run) <= 1 or not id_pos:
            out.extend(run)
            continue

        indexed = []
        for off, tm in enumerate(run):
            cid = _msg_field(tm, "tool_call_id")
            cid_s = str(cid) if cid is not None and str(cid) != "" else ""
            if cid_s in id_pos:
                indexed.append((0, id_pos[cid_s], off, tm))
            else:
                indexed.append((1, 0, off, tm))
        indexed.sort(key=lambda item: (item[0], item[1], item[2]))
        out.extend(item[3] for item in indexed)

    return out


def apply_preserve_thinking(
    messages: Sequence[Dict[str, Any]],
    preserve_thinking: bool = True,
) -> List[Dict[str, Any]]:
    """Strip `reasoning_content` on normalized assistant turns strictly before the last `user` turn when `preserve_thinking=False`."""
    if preserve_thinking:
        return [dict(m) for m in messages]
    last_user: Optional[int] = None
    for idx, m in enumerate(messages):
        if str(m.get("role", "")).strip().lower() == "user":
            last_user = idx
    if last_user is None:
        return [dict(m) for m in messages]
    out: List[Dict[str, Any]] = []
    for idx, m in enumerate(messages):
        copy = dict(m)
        if idx < last_user and str(copy.get("role", "")).strip().lower() == "assistant":
            copy.pop("reasoning_content", None)
            copy.pop("reasoning", None)
        out.append(copy)
    return out


def normalize_qwen4_reasoning_controls(
    effort: Optional[str],
    enable_thinking: Optional[bool],
) -> Tuple[Optional[bool], Optional[str]]:
    """Normalize `(enable_thinking, reasoning_effort)` to Qwen4's valid Jinja domain.

    Qwen4's `chat_template.jinja` strictly accepts `reasoning_effort` in
    `('xhigh', 'high', 'low', 'off')` and raises on conflicting `(enable_thinking, reasoning_effort)`.
    """
    mapped_effort: Optional[str] = None
    if effort is not None:
        key = str(effort).strip().lower()
        effort_aliases = {
            "off": "off",
            "none": "off",
            "disabled": "off",
            "0": "off",
            "false": "off",
            "minimal": "low",
            "low": "low",
            "medium": "high",
            "high": "high",
            "xhigh": "xhigh",
            "max": "xhigh",
        }
        mapped_effort = effort_aliases.get(key, "high")

    if enable_thinking is False:
        return False, "off"
    if enable_thinking is True:
        eff = mapped_effort if (mapped_effort is not None and mapped_effort != "off") else "high"
        return True, eff
    if mapped_effort == "off":
        return False, "off"
    return None, mapped_effort


# ==============================================================================
# 2. Tool-Call Body Parsers (Qwen4 XML + Hermes JSON, Inkling-2-Mini JSON)
# ==============================================================================


def _coerce_xml_param_value(raw_val: str, schema_type: Optional[str]) -> Any:
    """Parse one `<parameter=k>raw_val</parameter>` body with schema-aware type safety.

    If the tool schema declares `type: "string"`, preserve `raw_val` verbatim so file contents
    like `"42"`, `"true"`, `"True"`, or `"{}"` are never coerced into non-strings.
    Otherwise try JSON first (preserving quoted `"\"True\""` as the string `"True"`), and if
    JSON decoding fails, coerce Python capitalized `"True"` / `"False"` literals to booleans.
    """
    if schema_type == "string":
        return raw_val
    try:
        parsed = json.loads(raw_val)
    except Exception:
        if schema_type != "integer":
            stripped = raw_val.strip()
            if stripped == "True":
                return True
            if stripped == "False":
                return False
        return raw_val
    if schema_type == "integer" and isinstance(parsed, bool):
        return raw_val
    return parsed


def is_valid_param_key(key: str) -> bool:
    """Return True if `key` is a valid Qwen4 XML parameter name (non-empty, no whitespace or tag/JSON delimiters)."""
    if not key:
        return False
    for ch in key:
        if ch.isspace() or ch in ('"', "'", "<", "{", "}"):
            return False
    return True


def _strip_optional_code_fence(text: str) -> str:
    """Strip an outer markdown fenced code block (e.g. ````json ... ````) if present."""
    if not text.startswith("```"):
        return text
    rest = text[3:]
    nl = rest.find("\n")
    if nl == -1:
        return text
    body = rest[nl + 1 :]
    if body.endswith("```"):
        return body[:-3].strip()
    return text


def _extract_declared_tool_names(declared_tools: Optional[Sequence[Any]]) -> Set[str]:
    names: Set[str] = set()
    if not declared_tools:
        return names
    for item in declared_tools:
        if isinstance(item, str):
            s = item.strip()
            if s:
                names.add(s)
        elif isinstance(item, Mapping):
            fn = item.get("function") if isinstance(item.get("function"), Mapping) else item
            raw_n = fn.get("name")
            if isinstance(raw_n, str) and raw_n.strip():
                names.add(raw_n.strip())
    return names


def _find_line_anchored_param(
    val: str,
    known_keys: Optional[Mapping[str, Any]] = None,
) -> Optional[int]:
    """Find next line-anchored `\\n<parameter=KEY>` tag starting a subsequent parameter when `</parameter>` was omitted."""
    scan = 0
    marker = "\n<parameter="
    open_tag = "<parameter="
    while True:
        rel = val.find(marker, scan)
        if rel == -1:
            return None
        tag_pos = rel + 1
        after = val[tag_pos + len(open_tag) :]
        gt = after.find(">")
        if gt != -1:
            cand_key = after[:gt].strip()
            if is_valid_param_key(cand_key) and (known_keys is None or cand_key in known_keys):
                return tag_pos
        scan = tag_pos + 1


def _parse_qwen4_xml_parameters(
    body: str,
    param_types: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    args: Dict[str, Any] = {}
    cursor = body
    pt = param_types or {}
    known_keys = pt if pt else None
    open_tag = "<parameter="
    close_tag = "</parameter>"
    while True:
        p_start = cursor.find(open_tag)
        if p_start == -1:
            break
        after_tag = cursor[p_start + len(open_tag) :]
        gt = after_tag.find(">")
        if gt == -1:
            break
        key = after_tag[:gt].strip()
        if not is_valid_param_key(key):
            cursor = after_tag[gt + 1 :]
            continue
        val_start = after_tag[gt + 1 :]
        if val_start.startswith("\r\n"):
            val_start = val_start[2:]
        elif val_start.startswith("\n"):
            val_start = val_start[1:]

        close_idx = val_start.find(close_tag)
        if close_idx != -1:
            raw_val = val_start[:close_idx]
            next_cursor = val_start[close_idx + len(close_tag) :]
        else:
            next_p = _find_line_anchored_param(val_start, known_keys)
            if next_p is not None:
                raw_val = val_start[:next_p]
                next_cursor = val_start[next_p:]
            else:
                raw_val = val_start
                next_cursor = ""
        if raw_val.endswith("\r\n"):
            raw_val = raw_val[:-2]
        elif raw_val.endswith("\n"):
            raw_val = raw_val[:-1]

        args[key] = _coerce_xml_param_value(raw_val, pt.get(key))
        cursor = next_cursor
    return args


def _parse_json_tool_call_fallback(
    trimmed: str,
    call_id: str,
    declared_names: Set[str],
) -> Optional[ParsedToolCall]:
    try:
        obj = json.loads(trimmed)
    except Exception:
        return None
    if not isinstance(obj, Mapping):
        return None
    raw_name = obj.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    name = raw_name.strip()
    if declared_names and name not in declared_names:
        return None

    raw_args: Any = None
    has_args_key = False
    for key in ("arguments", "parameters", "input", "args"):
        if key in obj:
            raw_args = obj[key]
            has_args_key = True
            break

    if not has_args_key or raw_args is None:
        args: Dict[str, Any] = {}
    elif isinstance(raw_args, Mapping):
        args = dict(raw_args)
    elif isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            args = {}
        else:
            try:
                parsed_args = json.loads(s)
            except Exception:
                return None
            if not isinstance(parsed_args, Mapping):
                return None
            args = dict(parsed_args)
    else:
        return None

    args_json = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
    return ParsedToolCall(id=call_id, name=name, arguments=args, arguments_json=args_json)


def parse_qwen4_tool_call(
    inner: str,
    call_id: str,
    *,
    param_types_by_tool: Optional[Mapping[str, Mapping[str, str]]] = None,
    declared_tools: Optional[Sequence[Any]] = None,
) -> Optional[ParsedToolCall]:
    """Parse `<function=name>...</function>` (Qwen4) or JSON `{"name":...,"arguments":...}` (Qwen3.8)."""
    trimmed = _strip_optional_code_fence(inner.strip())
    if not trimmed:
        return None

    declared_names = _extract_declared_tool_names(declared_tools)

    # 1. JSON fallback (Qwen3.8 / Hermes / fenced JSON `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`)
    if trimmed.startswith("{"):
        return _parse_json_tool_call_fallback(trimmed, call_id, declared_names)

    # 2. Official Qwen4 XML-ish protocol: <function=name>\n<parameter=k>\nv\n</parameter>\n</function>
    if trimmed.startswith("<function="):
        after_open = trimmed[len("<function=") :]
        name_end = after_open.find(">")
        if name_end == -1:
            return None
        name = after_open[:name_end].strip()
        if not name:
            return None
        body_raw = after_open[name_end + 1 :].lstrip("\r\n")
        # Only strip a true outer closing `</function>` tag (never match literal `"</function>"`
        # inside a parameter value editing XML/code files).
        body_rstripped = body_raw.rstrip()
        if body_rstripped.endswith("</function>"):
            params_body = body_rstripped.removesuffix("</function>")
        elif declared_names:
            if name in declared_names:
                params_body = body_raw
            else:
                return None
        elif "<parameter=" in body_raw or not body_raw.strip():
            params_body = body_raw
        else:
            return None

        eff_pt_map = param_types_by_tool
        if eff_pt_map is None and declared_tools:
            dict_tools = [t for t in declared_tools if isinstance(t, Mapping)]
            if dict_tools:
                eff_pt_map = extract_tool_param_types(dict_tools)
        pt = (eff_pt_map or {}).get(name)
        args = _parse_qwen4_xml_parameters(params_body, param_types=pt)
        args_json = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        return ParsedToolCall(id=call_id, name=name, arguments=args, arguments_json=args_json)

    return None


def parse_inkling2_tool_call(
    raw_body: str,
    call_id: str,
    *,
    fallback_name: str = "",
) -> Optional[ParsedToolCall]:
    """Parse Inkling-2-Mini's `<|content_invoke_tool_json|>{"name":...,"args":{...}}` payload."""
    s = raw_body.strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
    except Exception:
        return None
    if not isinstance(obj, Mapping):
        return None
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        name = fallback_name.strip()
    else:
        name = name.strip()
    if not name:
        return None

    if "args" in obj:
        args = parse_arguments_to_dict(obj.get("args"))
    elif "arguments" in obj:
        args = parse_arguments_to_dict(obj.get("arguments"))
    else:
        # Handle bare-arguments JSON when name came from header
        args = {str(k): v for k, v in obj.items() if k != "name"}
    args_json = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
    return ParsedToolCall(id=call_id, name=name, arguments=args, arguments_json=args_json)


# ==============================================================================
# 3. Incremental Streaming Parsers (Control-Token-Exact + UTF-8 Safe)
# ==============================================================================


def _lookup_token_id(tokenizer: Any, token_str: str) -> Optional[int]:
    """Return single exact token ID for `token_str` if present in tokenizer vocab, else None."""
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        try:
            tid = tokenizer.convert_tokens_to_ids(token_str)
            if isinstance(tid, int) and tid >= 0:
                unk = getattr(tokenizer, "unk_token_id", None)
                if unk is None or tid != unk:
                    return tid
        except Exception:
            pass
    return None


def _safe_decode_incremental(
    tokenizer: Any,
    seg_ids: List[int],
    emitted_len: int,
    *,
    skip_special_tokens: bool = True,
    hold_back: int = 0,
    final: bool = False,
) -> Tuple[str, int]:
    """Decode `seg_ids` cumulatively and return `(new_safe_text, new_emitted_len)` without UTF-8 splits."""
    if not seg_ids:
        return "", emitted_len
    try:
        decoded = tokenizer.decode(seg_ids, skip_special_tokens=skip_special_tokens)
    except TypeError:
        decoded = tokenizer.decode(seg_ids)

    if final:
        delta = decoded[emitted_len:]
        return delta, len(decoded)

    safe_end = len(decoded) - max(0, int(hold_back))
    if safe_end <= emitted_len:
        return "", emitted_len
    candidate = decoded[emitted_len:safe_end]
    # Avoid emitting incomplete multi-byte UTF-8 replacement chars mid-stream
    if candidate.endswith("\ufffd"):
        candidate = candidate.rstrip("\ufffd")
    if not candidate:
        return "", emitted_len
    return candidate, emitted_len + len(candidate)


def _longest_tag_prefix_len(text: str, tags: Sequence[str]) -> int:
    """Return longest suffix length of `text` that is a strict prefix of any tag in `tags`."""
    best = 0
    for tag in tags:
        max_k = min(len(text), len(tag) - 1)
        for k in range(max_k, best, -1):
            if text.endswith(tag[:k]):
                best = k
                break
    return best


class QwenStreamParser:
    """Streaming parser separating `<think>...</think>` -> `reasoning_content` and `<tool_call>...</tool_call>` -> `tool_calls`.

    Supports both control-token-exact Qwen4 tokenizers (where `<think>`, `</think>`, `<tool_call>`,
    `</tool_call>` are single special tokens) and text-level fallback tags for custom/Qwen3.8 tokenizers.
    """

    _TEXT_TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>")

    def __init__(
        self,
        tokenizer: Any,
        *,
        starts_in_thinking: bool = False,
        parse_tools: bool = True,
        param_types_by_tool: Optional[Mapping[str, Mapping[str, str]]] = None,
        declared_tools: Optional[Sequence[Any]] = None,
        call_id_prefix: Optional[str] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.parse_tools = bool(parse_tools)
        self._declared_tools_raw: Optional[List[Any]] = (
            list(declared_tools) if declared_tools is not None else None
        )
        self.declared_tool_names: Set[str] = _extract_declared_tool_names(declared_tools)
        if param_types_by_tool is not None:
            self.param_types_by_tool: Mapping[str, Mapping[str, str]] = param_types_by_tool
        elif declared_tools:
            dict_tools = [t for t in declared_tools if isinstance(t, Mapping)]
            self.param_types_by_tool = extract_tool_param_types(dict_tools) if dict_tools else {}
        else:
            self.param_types_by_tool = {}
        self.call_id_prefix = call_id_prefix or f"call_{uuid.uuid4().hex[:12]}"

        self.think_open_id = _lookup_token_id(tokenizer, "<think>")
        self.think_close_id = _lookup_token_id(tokenizer, "</think>")
        self.tool_open_id = _lookup_token_id(tokenizer, "<tool_call>")
        self.tool_close_id = _lookup_token_id(tokenizer, "</tool_call>")

        self.mode: str = "thinking" if starts_in_thinking else "content"
        self.seg_ids: List[int] = []
        self.seg_emitted: int = 0
        self._text_pending: str = ""
        self._tool_text_buf: str = ""
        # Shadow-capture `<tool_call>...</tool_call>` blocks mentioned while `mode == "thinking"`
        # (discarded immediately on `</think>`, recovered ONLY on voluntary EOS if no visible output).
        self._shadow_in_tool: bool = False
        self._shadow_tool_buf: str = ""
        self._shadow_tool_bodies: List[str] = []
        self._has_non_ws_content: bool = False
        # Buffer whitespace right after </think> (strip before content or tool call), or at start
        # when tools are enabled (drop if pure tool-call turn, else preserve before real text).
        self._strip_leading_ws: bool = bool(starts_in_thinking)
        self._hold_leading_ws: bool = bool(parse_tools) and not bool(starts_in_thinking)
        self._leading_ws_buf: str = ""
        self.emitted_tool_calls: int = 0

    def _clear_shadow_tools(self) -> None:
        self._shadow_in_tool = False
        self._shadow_tool_buf = ""
        self._shadow_tool_bodies.clear()

    def _has_recoverable_shadow_tool(self) -> bool:
        if not self.parse_tools:
            return False
        if self._declared_tools_raw is not None and not self.declared_tool_names:
            return False
        candidates: List[str] = list(self._shadow_tool_bodies)
        if self._shadow_in_tool and self._shadow_tool_buf:
            candidates.append(self._shadow_tool_buf)
        for raw in candidates:
            parsed = parse_qwen4_tool_call(
                raw,
                call_id="",
                param_types_by_tool=self.param_types_by_tool,
                declared_tools=self._declared_tools_raw,
            )
            if parsed is not None and (
                not self.declared_tool_names or parsed.name in self.declared_tool_names
            ):
                return True
        return False

    def has_visible_output_or_tool(self, *, pending_stop_text: str = "") -> bool:
        """Return True if non-whitespace visible content, a live/emitted tool call, or recoverable shadow tool exists."""
        return bool(
            self.emitted_tool_calls > 0
            or (self.mode == "tool_call" and bool(self._tool_text_buf.strip()))
            or self._has_non_ws_content
            or any(not c.isspace() for c in pending_stop_text)
            or self._has_recoverable_shadow_tool()
        )

    def _next_call_id(self) -> str:
        cid = f"{self.call_id_prefix}_{self.emitted_tool_calls}"
        self.emitted_tool_calls += 1
        return cid

    def _emit_to_mode(self, text: str, res: StreamParseResult) -> None:
        if not text:
            return
        if self.mode == "thinking":
            res.reasoning += text
            if self._shadow_in_tool:
                self._shadow_tool_buf += text
        elif self.mode == "tool_call":
            self._tool_text_buf += text
        else:
            if self._strip_leading_ws:
                stripped = text.lstrip(" \t\r\n")
                if not stripped:
                    self._leading_ws_buf += text
                    return
                self._strip_leading_ws = False
                self._hold_leading_ws = False
                self._leading_ws_buf = ""
                res.content += stripped
                if any(not c.isspace() for c in stripped):
                    self._has_non_ws_content = True
            elif self._hold_leading_ws:
                if not text.strip(" \t\r\n"):
                    self._leading_ws_buf += text
                    return
                self._hold_leading_ws = False
                prefix = self._leading_ws_buf
                self._leading_ws_buf = ""
                added = prefix + text
                res.content += added
                if any(not c.isspace() for c in added):
                    self._has_non_ws_content = True
            else:
                res.content += text
                if not self._has_non_ws_content and any(not c.isspace() for c in text):
                    self._has_non_ws_content = True

    def _try_parse_and_emit_tool(
        self,
        raw_body: str,
        res: StreamParseResult,
        *,
        require_declared: bool = False,
    ) -> bool:
        parsed = parse_qwen4_tool_call(
            raw_body,
            call_id=f"{self.call_id_prefix}_{self.emitted_tool_calls}",
            param_types_by_tool=self.param_types_by_tool,
            declared_tools=self._declared_tools_raw,
        )
        if parsed is None:
            return False
        if require_declared and self._declared_tools_raw is not None:
            if parsed.name not in self.declared_tool_names:
                return False
        self.emitted_tool_calls += 1
        res.tool_calls.append(parsed)
        return True

    def _complete_tool_call(self, raw_body: str, res: StreamParseResult) -> None:
        self._leading_ws_buf = ""
        self._strip_leading_ws = True
        self._hold_leading_ws = False
        if not self._try_parse_and_emit_tool(raw_body, res, require_declared=False):
            # Malformed tool call: preserve text as content so nothing is silently dropped
            self._strip_leading_ws = False
            fallback_txt = f"<tool_call>{raw_body}</tool_call>"
            res.content += fallback_txt
            self._has_non_ws_content = True

    def _process_text(self, chunk: str, res: StreamParseResult, *, final: bool = False) -> None:
        buf = self._text_pending + chunk
        self._text_pending = ""
        if not buf:
            return

        active_tags: List[str] = ["<think>", "</think>"]
        if self.parse_tools:
            active_tags.extend(["<tool_call>", "</tool_call>"])

        while buf:
            # Find earliest matching tag in `buf`
            hit_pos = -1
            hit_tag = ""
            for tag in active_tags:
                pos = buf.find(tag)
                if pos != -1 and (hit_pos == -1 or pos < hit_pos):
                    hit_pos = pos
                    hit_tag = tag

            if hit_pos != -1:
                before = buf[:hit_pos]
                if before:
                    self._emit_to_mode(before, res)
                buf = buf[hit_pos + len(hit_tag) :]
                if hit_tag == "<think>" and self.mode != "tool_call":
                    self.mode = "thinking"
                elif hit_tag == "</think>" and self.mode == "thinking":
                    self._clear_shadow_tools()
                    self.mode = "content"
                    self._strip_leading_ws = True
                    self._hold_leading_ws = False
                    self._leading_ws_buf = ""
                elif hit_tag == "<tool_call>" and self.parse_tools and self.mode == "content":
                    self.mode = "tool_call"
                    self._tool_text_buf = ""
                    self._leading_ws_buf = ""
                    self._hold_leading_ws = False
                elif hit_tag == "<tool_call>" and self.mode == "thinking":
                    # NEVER transition directly from thinking -> live tool_call: keep in reasoning
                    # and shadow-capture for voluntary-EOS recovery if `</think>` is omitted.
                    res.reasoning += hit_tag
                    if self.parse_tools:
                        self._shadow_in_tool = True
                        self._shadow_tool_buf = ""
                elif hit_tag == "</tool_call>" and self.mode == "tool_call":
                    raw = self._tool_text_buf
                    self._tool_text_buf = ""
                    self.mode = "content"
                    self._complete_tool_call(raw, res)
                elif hit_tag == "</tool_call>" and self.mode == "thinking" and self._shadow_in_tool:
                    self._shadow_in_tool = False
                    raw = self._shadow_tool_buf
                    self._shadow_tool_buf = ""
                    if raw:
                        self._shadow_tool_bodies.append(raw)
                    res.reasoning += hit_tag
                else:
                    # Tag out-of-context (e.g., stray </think> in content): emit verbatim
                    self._emit_to_mode(hit_tag, res)
                continue

            if not final:
                hold = _longest_tag_prefix_len(buf, active_tags)
                if hold > 0:
                    self._text_pending = buf[-hold:]
                    buf = buf[:-hold]
            if buf:
                self._emit_to_mode(buf, res)
            break

    def _flush_segment(self, res: StreamParseResult) -> None:
        if self.seg_ids:
            delta, self.seg_emitted = _safe_decode_incremental(
                self.tokenizer, self.seg_ids, self.seg_emitted, skip_special_tokens=True, final=True
            )
            self.seg_ids.clear()
            self.seg_emitted = 0
            if delta:
                self._process_text(delta, res, final=True)
        elif self._text_pending:
            self._process_text("", res, final=True)

    def push_token(self, tok_id: int) -> StreamParseResult:
        res = StreamParseResult()
        tid = int(tok_id)

        # Control-token-exact transitions (Qwen4 marks these as special=True!)
        if self.think_open_id is not None and tid == self.think_open_id and self.mode != "tool_call":
            self._flush_segment(res)
            self.mode = "thinking"
            return res

        if self.think_close_id is not None and tid == self.think_close_id and self.mode == "thinking":
            self._flush_segment(res)
            self._clear_shadow_tools()
            self.mode = "content"
            self._strip_leading_ws = True
            self._hold_leading_ws = False
            self._leading_ws_buf = ""
            return res

        if self.tool_open_id is not None and tid == self.tool_open_id:
            if self.parse_tools and self.mode == "content":
                self._flush_segment(res)
                self.mode = "tool_call"
                self._tool_text_buf = ""
                self._leading_ws_buf = ""
                self._hold_leading_ws = False
                return res
            if self.mode == "thinking":
                # NEVER transition directly from thinking -> live tool_call: keep inside reasoning
                # and shadow-capture when tools are enabled.
                self._flush_segment(res)
                res.reasoning += "<tool_call>"
                if self.parse_tools:
                    self._shadow_in_tool = True
                    self._shadow_tool_buf = ""
                return res

        if self.tool_close_id is not None and tid == self.tool_close_id:
            if self.mode == "tool_call":
                self._flush_segment(res)
                raw = self._tool_text_buf
                self._tool_text_buf = ""
                self.mode = "content"
                self._complete_tool_call(raw, res)
                return res
            if self.mode == "thinking":
                self._flush_segment(res)
                if self._shadow_in_tool:
                    self._shadow_in_tool = False
                    raw = self._shadow_tool_buf
                    self._shadow_tool_buf = ""
                    if raw:
                        self._shadow_tool_bodies.append(raw)
                res.reasoning += "</tool_call>"
                return res

        # Regular token: decode incrementally in current segment
        self.seg_ids.append(tid)
        delta, self.seg_emitted = _safe_decode_incremental(
            self.tokenizer, self.seg_ids, self.seg_emitted, skip_special_tokens=True, final=False
        )
        if delta:
            self._process_text(delta, res, final=False)
        return res

    def finish(self, voluntary_eos: bool = True) -> StreamParseResult:
        res = StreamParseResult()
        self._flush_segment(res)
        can_recover = bool(
            voluntary_eos
            and self.parse_tools
            and self.emitted_tool_calls == 0
            and not self._has_non_ws_content
            and not res.content.strip()
        )
        if self.mode == "tool_call" and self._tool_text_buf:
            raw = self._tool_text_buf
            self._tool_text_buf = ""
            self.mode = "content"
            recovered = can_recover and self._try_parse_and_emit_tool(
                raw, res, require_declared=False
            )
            if not recovered:
                # Truncated (`max_tokens`) or malformed tool call: emit as content, never execute!
                res.content += f"<tool_call>{raw}"
                self._has_non_ws_content = True
        elif self.mode == "tool_call":
            self.mode = "content"

        if (
            voluntary_eos
            and self.parse_tools
            and self.emitted_tool_calls == 0
            and not self._has_non_ws_content
            and not res.content.strip()
        ):
            if self._shadow_in_tool:
                self._shadow_in_tool = False
                raw = self._shadow_tool_buf
                self._shadow_tool_buf = ""
                if raw:
                    self._shadow_tool_bodies.append(raw)
            if self._shadow_tool_bodies and (
                self._declared_tools_raw is None or bool(self.declared_tool_names)
            ):
                bodies = list(self._shadow_tool_bodies)
                self._shadow_tool_bodies.clear()
                for raw in bodies:
                    self._try_parse_and_emit_tool(raw, res, require_declared=True)

        if self._leading_ws_buf and self.emitted_tool_calls == 0 and not res.content:
            # If the model produced only whitespace after </think> and no tool calls, keep empty
            self._leading_ws_buf = ""
        return res


class Inkling2StreamParser:
    """Streaming parser for Inkling-2-Mini control tokens (`thinking`, `text`, and `invoke_tool_json`).

    Inkling-2-Mini emits structured messages delimited by special tokens:
      - `<|message_model|><|content_thinking|>...<|end_message|>` -> `reasoning_content`
      - `<|message_model|><|content_text|>...<|end_message|>` -> `content`
      - `<|message_model|>{fn_name}<|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>` -> `tool_calls`
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        parse_tools: bool = True,
        call_id_prefix: Optional[str] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.parse_tools = bool(parse_tools)
        self.call_id_prefix = call_id_prefix or f"call_{uuid.uuid4().hex[:12]}"

        self.msg_model_id = _lookup_token_id(tokenizer, "<|message_model|>")
        self.content_text_id = _lookup_token_id(tokenizer, "<|content_text|>")
        self.content_thinking_id = _lookup_token_id(tokenizer, "<|content_thinking|>")
        self.invoke_tool_json_id = _lookup_token_id(tokenizer, "<|content_invoke_tool_json|>")
        self.invoke_tool_text_id = _lookup_token_id(tokenizer, "<|content_invoke_tool_text|>")
        self.end_message_id = _lookup_token_id(tokenizer, "<|end_message|>")
        self.end_sampling_id = _lookup_token_id(tokenizer, "<|content_model_end_sampling|>")

        # Modes: "header" (between <|message_model|> and <|content_*|>), "thinking", "content", "tool_json"
        self.mode: str = "header"
        self.seg_ids: List[int] = []
        self.seg_emitted: int = 0
        self.header_ids: List[int] = []
        self.header_name: str = ""
        self.emitted_tool_calls: int = 0
        self._saw_any_content_tag: bool = False

    def _decode_all(self, ids: List[int]) -> str:
        if not ids:
            return ""
        try:
            return self.tokenizer.decode(ids, skip_special_tokens=True)
        except TypeError:
            return self.tokenizer.decode(ids)

    def _flush_active_segment(self, res: StreamParseResult) -> None:
        if self.mode == "thinking":
            delta, self.seg_emitted = _safe_decode_incremental(
                self.tokenizer, self.seg_ids, self.seg_emitted, skip_special_tokens=True, final=True
            )
            if delta:
                res.reasoning += delta
        elif self.mode == "content":
            delta, self.seg_emitted = _safe_decode_incremental(
                self.tokenizer, self.seg_ids, self.seg_emitted, skip_special_tokens=True, final=True
            )
            if delta:
                res.content += delta
        elif self.mode == "tool_json":
            raw = self._decode_all(self.seg_ids)
            parsed = parse_inkling2_tool_call(
                raw,
                call_id=f"{self.call_id_prefix}_{self.emitted_tool_calls}",
                fallback_name=self.header_name,
            )
            if parsed is not None:
                self.emitted_tool_calls += 1
                res.tool_calls.append(parsed)
            elif raw:
                res.content += raw
        self.seg_ids.clear()
        self.seg_emitted = 0

    def push_token(self, tok_id: int) -> StreamParseResult:
        res = StreamParseResult()
        tid = int(tok_id)

        if self.end_sampling_id is not None and tid == self.end_sampling_id:
            self._flush_active_segment(res)
            self.mode = "header"
            self.header_ids.clear()
            self.header_name = ""
            return res

        if self.msg_model_id is not None and tid == self.msg_model_id:
            self._flush_active_segment(res)
            self.mode = "header"
            self.header_ids.clear()
            self.header_name = ""
            return res

        if self.end_message_id is not None and tid == self.end_message_id:
            self._flush_active_segment(res)
            self.mode = "header"
            self.header_ids.clear()
            self.header_name = ""
            return res

        if self.content_thinking_id is not None and tid == self.content_thinking_id:
            self._flush_active_segment(res)
            self._saw_any_content_tag = True
            self.mode = "thinking"
            self.header_ids.clear()
            self.header_name = ""
            return res

        if self.content_text_id is not None and tid == self.content_text_id:
            self._flush_active_segment(res)
            self._saw_any_content_tag = True
            self.mode = "content"
            self.header_ids.clear()
            self.header_name = ""
            return res

        if (
            self.parse_tools
            and self.invoke_tool_json_id is not None
            and tid == self.invoke_tool_json_id
        ):
            self._flush_active_segment(res)
            self._saw_any_content_tag = True
            self.header_name = self._decode_all(self.header_ids).strip()
            self.header_ids.clear()
            self.mode = "tool_json"
            return res

        if self.invoke_tool_text_id is not None and tid == self.invoke_tool_text_id:
            self._flush_active_segment(res)
            self._saw_any_content_tag = True
            self.header_ids.clear()
            self.mode = "content"
            return res

        # Regular token inside current mode
        if self.mode == "header":
            self.header_ids.append(tid)
            return res

        self.seg_ids.append(tid)
        if self.mode in ("thinking", "content"):
            delta, self.seg_emitted = _safe_decode_incremental(
                self.tokenizer, self.seg_ids, self.seg_emitted, skip_special_tokens=True, final=False
            )
            if delta:
                if self.mode == "thinking":
                    res.reasoning += delta
                else:
                    res.content += delta
        return res

    def finish(self) -> StreamParseResult:
        res = StreamParseResult()
        self._flush_active_segment(res)
        # Fallback if a mock/non-standard tokenizer never emitted any <|content_*|> tags
        if not self._saw_any_content_tag and self.header_ids:
            res.content += self._decode_all(self.header_ids)
            self.header_ids.clear()
        return res


__all__ = [
    "ParsedToolCall",
    "StreamParseResult",
    "normalize_tool_schemas",
    "extract_tool_param_types",
    "parse_arguments_to_dict",
    "extract_message_text",
    "normalize_template_messages",
    "reorder_consecutive_tool_results",
    "apply_preserve_thinking",
    "normalize_qwen4_reasoning_controls",
    "is_valid_param_key",
    "_strip_optional_code_fence",
    "parse_qwen4_tool_call",
    "parse_inkling2_tool_call",
    "QwenStreamParser",
    "Inkling2StreamParser",
]
