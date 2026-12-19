"""OpenAI-compatible HTTP/SSE inference server for Coastline MLX."""

from __future__ import annotations

import asyncio
import gc
import hmac
import inspect
import json
import math
import os
import random
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, AsyncGenerator, Callable, Dict, Generator, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from coastline_mlx.reclaim import (
    GIB,
    MemoryBudget,
    MemoryPressureError,
    MemoryPressureLevel,
    MemoryPressureManager,
    configure_mlx_cb_env,
    configure_mlx_memory_limits,
    current_footprint_bytes,
    get_metal_working_set_bytes,
)

try:
    from coastline_mlx.reclaim import (  # type: ignore[attr-defined]
        MidPrefillMemoryPressureError,
        check_mid_prefill_pressure,
    )
except ImportError:

    class MidPrefillMemoryPressureError(MemoryPressureError):  # type: ignore[no-redef]
        """Raised when mid-prefill memory pressure remains Hard after active reclaim."""

    def check_mid_prefill_pressure(  # type: ignore[misc]
        manager: MemoryPressureManager,
        *,
        hot_pool: Any = None,
        disk_cache: Any = None,
        token_cache: Any = None,
        extra_checkpoints: Optional[List[Any]] = None,
    ) -> MemoryPressureLevel:
        level = manager.evaluate()
        if level == MemoryPressureLevel.OK:
            return level
        if isinstance(extra_checkpoints, list) and len(extra_checkpoints) > 1:
            del extra_checkpoints[:-1]
        manager.reclaim(
            hot_pool=hot_pool,
            disk_cache=disk_cache,
            token_cache=token_cache,
            hard=(level == MemoryPressureLevel.HARD),
        )
        after = manager.evaluate()
        if after == MemoryPressureLevel.HARD:
            _, _, obs = manager.measure()
            raise MidPrefillMemoryPressureError(
                f"Prefill aborted under hard memory pressure ({obs / float(GIB):.2f} GiB / "
                f"{manager.budget.ceiling_gb:.2f} GiB ceiling); retry shortly.",
                observed_bytes=obs,
                ceiling_bytes=manager.budget.ceiling_bytes,
                retry_after_secs=manager.retry_after_secs,
            )
        return after


# Tune MLX Metal command-buffer env vars strictly before MLX initializes Metal.
configure_mlx_cb_env()

import mlx.core as mx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from coastline_mlx.constraints import (
    ConstraintValidationError,
    ResolvedConstraint,
    ThinkStep,
    TwoPhaseConstrainedDecoder,
    resolve_anthropic_constraint,
    resolve_openai_constraint,
)
from coastline_mlx.inkling2 import (
    CoastlineInkling2Drafter,
    CoastlineInkling2Model,
    Inkling2DraftCacheHandle,
    Inkling2SpecStats,
    speculative_stream_generate_inkling2,
    stream_generate_inkling2,
)
from coastline_mlx.loyal import LoyalQwen38Model
from coastline_mlx.model import CoastlineQwen38Model
from coastline_mlx.mtp import (
    CoastlineMTPDrafter,
    MTPStateHandle,
    SpeculativeStats,
    StreamStep,
    speculative_stream_generate,
    stream_generate_tokens,
)
from coastline_mlx.qwen4 import (
    CoastlineQwen4DFlashDrafter,
    CoastlineQwen4Model,
    DFlashSpecStats,
    HotSessionPool,
    speculative_stream_generate_qwen4_dflash,
    warmup_qwen4_engine,
)
from coastline_mlx.rad1 import CrossRequestSessionIndex

try:
    from coastline_mlx.qwen4.session import (  # type: ignore[attr-defined]
        prune_extra_checkpoints as _prune_extra_checkpoints,
    )
except ImportError:

    def _prune_extra_checkpoints(  # type: ignore[misc]
        extra_checkpoints: List[Any],
        max_keep: Optional[int] = None,
    ) -> int:
        if max_keep is None:
            return 0
        k = max(0, int(max_keep))
        n = len(extra_checkpoints)
        if k == 0:
            extra_checkpoints.clear()
            return n
        if n <= k:
            return 0
        drop_end = n - (k - 1)
        dropped = drop_end - 1
        if dropped > 0:
            del extra_checkpoints[1:drop_end]
        return dropped
from coastline_mlx.runtime_qos import (
    CPUPreramp,
    get_shared_cpu_preramp,
    shutdown_shared_cpu_preramp,
)
from coastline_mlx.tool_parsing import (
    Inkling2StreamParser,
    ParsedToolCall,
    QwenStreamParser,
    apply_preserve_thinking,
    extract_message_text,
    extract_tool_param_types,
    normalize_qwen4_reasoning_controls,
    normalize_template_messages,
    normalize_tool_schemas,
    reorder_consecutive_tool_results,
)
from coastline_mlx.warm_cache import (
    TurnTokenCache,
    WarmDiskCache,
    compute_model_fingerprint,
    find_turn_boundary_checkpoints,
    get_macos_memory_stats,
)


def _normalize_reasoning_effort(
    effort: Optional[str], enable_thinking: Optional[bool]
) -> Optional[str]:
    if effort is not None:
        key = str(effort).strip().lower()
        if key in ("off", "none", "0", "false"):
            return "none"
        return key
    if enable_thinking is False:
        return "none"
    if enable_thinking is True:
        return "high"
    return None


def _decode_inkling2_display(tokenizer: Any, token_ids: List[int]) -> str:
    """Decode Inkling-2-Mini token stream into clean display text with `<think>...</think>` tags."""
    raw = tokenizer.decode(token_ids, skip_special_tokens=False)
    # Trim any incomplete special tag at the tail during streaming
    last_open = raw.rfind("<|")
    if last_open != -1 and raw.find("|>", last_open) == -1:
        raw = raw[:last_open]
    has_think = "<|content_thinking|>" in raw
    out = raw.replace("<|message_model|><|content_thinking|>", "<think>\n")
    out = out.replace("<|content_thinking|>", "<think>\n")
    if has_think:
        out = out.replace("<|end_message|><|message_model|><|content_text|>", "\n</think>\n\n")
        out = out.replace("<|end_message|><|content_text|>", "\n</think>\n\n")
    out = out.replace("<|message_model|><|content_text|>", "")
    for tag in (
        "<|message_model|>",
        "<|content_text|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    ):
        out = out.replace(tag, "")
    return out


def _get_active_memory_gb() -> float:
    return float(mx.get_active_memory()) / 1e9 if hasattr(mx, "get_active_memory") else 0.0


def _get_peak_memory_gb() -> float:
    return float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0


def _get_cache_memory_gb() -> float:
    return float(mx.get_cache_memory()) / 1e9 if hasattr(mx, "get_cache_memory") else 0.0


def _lookup_special_token_id(tokenizer: Any, token_str: str) -> Optional[int]:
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


def _extract_hostname(host_header: str) -> str:
    """Extract normalized lowercase hostname (without port) from an HTTP Host header."""
    h = host_header.strip().lower()
    if not h:
        return ""
    if h.startswith("["):
        end = h.find("]")
        return h[: end + 1] if end != -1 else h
    if h.count(":") >= 2:
        return h
    if ":" in h:
        return h.split(":", 1)[0]
    return h


DEFAULT_ALLOWED_HOSTS: Tuple[str, ...] = (
    "localhost",
    "127.0.0.1",
    "[::1]",
    "::1",
    "testserver",
)

DEFAULT_CORS_ORIGINS: Tuple[str, ...] = (
    "http://localhost",
    "http://127.0.0.1",
    "tauri://localhost",
    "app://localhost",
)

DEFAULT_CORS_ORIGIN_REGEX: str = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"


class _PrefillCancelled(Exception):
    """Internal sentinel raised from prefill_progress_cb to abort prefill cooperatively."""


def _is_tool_choice_none(tool_choice: Any) -> bool:
    """Return True if `tool_choice` disables tools (`"none"` or `{"type": "none"}`)."""
    if isinstance(tool_choice, str):
        return tool_choice.strip().lower() == "none"
    if isinstance(tool_choice, Mapping):
        t = tool_choice.get("type")
        return isinstance(t, str) and t.strip().lower() == "none"
    return False


def _callable_supports_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if kwarg in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _model_forward_last_logits(model: Any, tok_2d: mx.array, cache: Any) -> mx.array:
    """Run one forward call on any Coastline or mock model and return the final-position `[V]` logits."""
    try:
        out = model(tok_2d, cache=cache, last_only=True)
    except TypeError:
        try:
            out = model(tok_2d, cache=cache)
        except TypeError:
            out = model(tok_2d)
    if isinstance(out, tuple):
        out = out[0]
    if hasattr(out, "ndim"):
        if out.ndim == 3:
            return out[0, -1, :]
        if out.ndim == 2:
            return out[-1, :]
    return out


def _sample_logits_1d_excluding_ids(
    logits_1d: Any,
    exclude_ids: Set[int],
    *,
    temp: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
    seen_tokens: Optional[Set[int]] = None,
    rng: Optional[Any] = None,
) -> int:
    """Sample one token from a `[V]` logits vector with `exclude_ids` masked to `-inf`."""
    if isinstance(logits_1d, (np.ndarray, list, tuple)):
        row = np.asarray(logits_1d, dtype=np.float32).reshape(-1).copy()
    else:
        arr = logits_1d.reshape(-1).astype(mx.float32)
        mx.eval(arr)
        row = np.asarray(arr, dtype=np.float32).copy()

    vocab = int(row.shape[0])
    if vocab <= 0:
        return 0
    if vocab == 248320:
        row[248077:] = -np.inf
    for eid in exclude_ids:
        if 0 <= int(eid) < vocab:
            row[int(eid)] = -np.inf

    pen = float(presence_penalty or 0.0)
    if pen != 0.0 and seen_tokens:
        for tid in seen_tokens:
            if 0 <= int(tid) < vocab and math.isfinite(float(row[int(tid)])):
                row[int(tid)] -= pen

    finite_idx = np.flatnonzero(np.isfinite(row))
    if finite_idx.size == 0:
        return 0

    if float(temp) <= 0.0:
        best_pos = int(np.argmax(row[finite_idx]))
        return int(finite_idx[best_pos])

    vals = row[finite_idx]
    tk = max(0, int(top_k))
    if 0 < tk < vals.size:
        top_part = np.argpartition(vals, -tk)[-tk:]
        finite_idx = finite_idx[top_part]
        vals = vals[top_part]

    order = np.argsort(-vals, kind="stable")
    finite_idx = finite_idx[order]
    vals = vals[order]

    eff_t = max(float(temp), 1e-5)
    shifted = (vals - float(vals[0])) / eff_t
    weights = np.exp(np.maximum(shifted, -80.0))
    total = float(np.sum(weights))
    if total <= 0.0 or not math.isfinite(total):
        return int(finite_idx[0])
    probs = weights / total

    eff_min_p = max(0.0, float(min_p or 0.0))
    if 0.0 < eff_min_p < 1.0:
        keep_mask = probs >= (eff_min_p * float(probs[0]))
        if np.any(keep_mask):
            finite_idx = finite_idx[keep_mask]
            probs = probs[keep_mask]
            probs = probs / float(np.sum(probs))

    tp = float(top_p)
    if 0.0 < tp < 1.0:
        cum = np.cumsum(probs)
        hits = np.flatnonzero(cum >= tp)
        keep_n = int(hits[0]) + 1 if hits.size > 0 else int(probs.size)
        keep_n = max(1, keep_n)
        finite_idx = finite_idx[:keep_n]
        probs = probs[:keep_n]
        probs = probs / float(np.sum(probs))

    u = float(rng.random()) if (rng is not None and hasattr(rng, "random")) else random.random()
    acc = 0.0
    for idx_val, p in zip(finite_idx.tolist(), probs.tolist()):
        acc += float(p)
        if u < acc:
            return int(idx_val)
    return int(finite_idx[-1])


def _resolve_max_cache_gb(
    max_cache_gb: Optional[float],
    *,
    is_inkling2: bool = False,
) -> Optional[float]:
    """Resolve MLX Metal buffer cache limit (GB) from explicit arg, env, or Inkling default (2.0 GB)."""
    if max_cache_gb is not None:
        val = float(max_cache_gb)
        return val if val > 0.0 else None
    raw = os.environ.get("COASTLINE_MAX_CACHE_GB")
    if raw is not None and raw.strip():
        norm = raw.strip().lower()
        if norm in ("none", "off", "0", "unlimited"):
            return None
        val = float(norm)
        return val if val > 0.0 else None
    if is_inkling2:
        return 2.0
    return None


def _apply_mlx_cache_limit(max_cache_gb: Optional[float]) -> Optional[int]:
    """Apply `mx.set_cache_limit` when supported and requested; returns bytes or None."""
    if max_cache_gb is None or float(max_cache_gb) <= 0.0:
        return None
    if not hasattr(mx, "set_cache_limit"):
        return None
    limit_bytes = int(float(max_cache_gb) * (1024**3))
    mx.set_cache_limit(limit_bytes)
    return limit_bytes


def _materialize_all_arrays(root: Any) -> None:
    """Recursively evaluate every `mx.array` attached to `root` on the current thread.

    Prevents MLX `There is no Stream(gpu, 1) in current thread` errors when models hold
    non-`nn.Module` helper arrays (e.g. Inkling-2-Mini precomputed flat tables, Qwen4
    Engram/basis tables) and `CoastlineEngine` dispatches inference to its Metal worker thread.
    """
    arrs: List[mx.array] = []
    seen: Set[int] = set()
    stack: List[Any] = [root]
    while stack:
        obj = stack.pop()
        if obj is None or isinstance(obj, (str, bytes, int, float, bool)):
            continue
        oid = id(obj)
        if oid in seen:
            continue
        seen.add(oid)
        if isinstance(obj, mx.array):
            arrs.append(obj)
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple)):
            stack.extend(obj)
        else:
            d = getattr(obj, "__dict__", None)
            if isinstance(d, dict):
                stack.extend(d.values())
    if arrs:
        mx.eval(*arrs)


# ==============================================================================
# OpenAI & Anthropic Request Schemas + Normalization Helpers
# ==============================================================================

_VALID_OPENAI_ROLES = frozenset({"system", "developer", "user", "assistant", "tool", "function"})
_VALID_ANTHROPIC_ROLES = frozenset({"user", "assistant", "system", "developer"})
_VALID_EFFORT_LABELS = frozenset({"off", "none", "disabled", "0", "false", "minimal", "low", "medium", "high", "xhigh", "max"})


def _normalize_effort_label(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    s = raw.strip().lower()
    return s if s in _VALID_EFFORT_LABELS else None


def _extract_openai_thinking_controls(
    thinking: Any,
) -> Optional[Tuple[Optional[bool], Optional[str], Optional[int]]]:
    """Parse Anthropic-style `thinking` forwarded on OpenAI endpoints (bool or `{type, budget_tokens}`)."""
    if thinking is None:
        return None
    if isinstance(thinking, bool):
        return (thinking, None, None)
    if isinstance(thinking, Mapping):
        raw_bt = thinking.get("budget_tokens")
        if isinstance(raw_bt, int) and not isinstance(raw_bt, bool) and raw_bt == 0:
            return (False, "off", None)
        t_type = str(thinking.get("type") or "").strip().lower()
        if t_type in ("enabled", "adaptive"):
            budget = (
                int(raw_bt)
                if isinstance(raw_bt, int) and not isinstance(raw_bt, bool) and raw_bt > 0
                else None
            )
            return (True, None, budget)
        if t_type in ("disabled", "off", "none"):
            return (False, "off", None)
    return None


def _extract_openai_reasoning_controls(
    reasoning: Any,
) -> Optional[Tuple[Optional[bool], Optional[str], Optional[int]]]:
    """Parse OpenRouter / Responses-style `reasoning` (`bool`, effort string, or `{effort, enabled, max_tokens}`)."""
    if reasoning is None:
        return None
    if isinstance(reasoning, bool):
        return (reasoning, None, None)
    if isinstance(reasoning, str):
        eff = _normalize_effort_label(reasoning)
        if eff is not None:
            return (False if eff in ("off", "none", "disabled", "0", "false") else None, eff, None)
        return None
    if isinstance(reasoning, Mapping):
        eff = _normalize_effort_label(reasoning.get("effort"))
        enabled_raw = reasoning.get("enabled")
        toggle: Optional[bool] = enabled_raw if isinstance(enabled_raw, bool) else None
        max_toks_raw = reasoning.get("max_tokens")
        budget: Optional[int] = None
        if isinstance(max_toks_raw, int) and not isinstance(max_toks_raw, bool):
            if max_toks_raw == 0:
                if toggle is None:
                    toggle = False
            elif max_toks_raw > 0:
                budget = int(max_toks_raw)
                if toggle is None:
                    toggle = True
        if toggle is not None or eff is not None:
            return (toggle, eff, budget)
    return None


def _tier_reasoning_controls(
    toggle: Any,
    raw_effort: Any,
    budget: Optional[int] = None,
) -> Optional[Tuple[Optional[bool], Optional[str], Optional[int]]]:
    eff_toggle = toggle if isinstance(toggle, bool) else None
    eff_effort = _normalize_effort_label(raw_effort)
    if eff_toggle is not None or eff_effort is not None:
        return (eff_toggle, eff_effort, budget)
    return None


def _extract_ctk_reasoning_controls(
    ctk: Optional[Mapping[str, Any]],
) -> Optional[Tuple[Optional[bool], Optional[str], Optional[int]]]:
    if not isinstance(ctk, Mapping):
        return None
    th_ctrl = _extract_openai_thinking_controls(ctk.get("thinking"))
    toggle = ctk.get("enable_thinking")
    budget = th_ctrl[2] if th_ctrl is not None else None
    if not isinstance(toggle, bool) and th_ctrl is not None:
        toggle = th_ctrl[0]
    effort = ctk.get("reasoning_effort")
    if effort is None and th_ctrl is not None:
        effort = th_ctrl[1]
    return _tier_reasoning_controls(toggle, effort, budget)


def _resolve_chat_reasoning_controls(
    enable_thinking: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
    chat_template_kwargs: Optional[Mapping[str, Any]] = None,
    reasoning: Any = None,
    thinking: Any = None,
    extra_body: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[bool], Optional[str], Optional[int]]:
    """Resolve `(enable_thinking, reasoning_effort, budget)` with strict oxil tier precedence:

    top-level > `chat_template_kwargs` > `reasoning` > `thinking` > `extra_body`.
    """
    hit = (
        _tier_reasoning_controls(enable_thinking, reasoning_effort)
        or _extract_ctk_reasoning_controls(chat_template_kwargs)
        or _extract_openai_reasoning_controls(reasoning)
        or _extract_openai_thinking_controls(thinking)
    )
    if hit is not None:
        return hit
    if isinstance(extra_body, Mapping):
        eb_hit = (
            _tier_reasoning_controls(extra_body.get("enable_thinking"), extra_body.get("reasoning_effort"))
            or _extract_ctk_reasoning_controls(extra_body.get("chat_template_kwargs"))
            or _extract_openai_reasoning_controls(extra_body.get("reasoning"))
            or _extract_openai_thinking_controls(extra_body.get("thinking"))
        )
        if eb_hit is not None:
            return eb_hit
    return (None, None, None)


def _resolve_preserve_thinking(
    preserve_thinking: Optional[bool] = None,
    chat_template_kwargs: Optional[Mapping[str, Any]] = None,
    extra_body: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Resolve `preserve_thinking` using strict precedence:

    top-level > `chat_template_kwargs` > `extra_body` > `extra_body.chat_template_kwargs` > `True`.
    """
    if isinstance(preserve_thinking, bool):
        return preserve_thinking
    if isinstance(chat_template_kwargs, Mapping):
        ctk_val = chat_template_kwargs.get("preserve_thinking")
        if isinstance(ctk_val, bool):
            return ctk_val
    if isinstance(extra_body, Mapping):
        eb_val = extra_body.get("preserve_thinking")
        if isinstance(eb_val, bool):
            return eb_val
        eb_ctk = extra_body.get("chat_template_kwargs")
        if isinstance(eb_ctk, Mapping):
            eb_ctk_val = eb_ctk.get("preserve_thinking")
            if isinstance(eb_ctk_val, bool):
                return eb_ctk_val
    return True


def _validate_openai_messages(messages: Sequence[ChatMessage]) -> None:
    if not messages:
        raise HTTPException(status_code=400, detail="`messages` must contain at least one message")
    for m in messages:
        role = str(m.role or "").strip().lower()
        if role not in _VALID_OPENAI_ROLES:
            raise HTTPException(status_code=400, detail=f"Unsupported chat role: '{m.role}'")


class ChatMessage(BaseModel):
    role: str
    content: Union[str, List[Dict[str, Any]], None] = ""
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    function_call: Optional[Dict[str, Any]] = None
    reasoning_content: Optional[str] = None
    reasoning: Optional[str] = None


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    parallel_tool_calls: Optional[bool] = None
    response_format: Optional[Any] = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=20, ge=0)
    min_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    stop: Optional[Union[str, List[str]]] = None
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    seed: Optional[int] = None
    enable_thinking: Optional[bool] = None
    reasoning_effort: Optional[str] = None
    preserve_thinking: Optional[bool] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    reasoning: Optional[Union[bool, str, Dict[str, Any]]] = None
    thinking: Optional[Union[bool, Dict[str, Any]]] = None
    extra_body: Optional[Dict[str, Any]] = None
    thinking_budget_tokens: Optional[int] = Field(default=None, ge=0)
    answer_room_tokens: Optional[int] = Field(default=None, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _normalize_nulls_and_sentinels(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        d = dict(data)
        extra = d.get("extra_body") if isinstance(d.get("extra_body"), Mapping) else {}
        if d.get("temperature") is None:
            d["temperature"] = 0.0
        if d.get("top_p") is None:
            d["top_p"] = 0.95
        if d.get("stream") is None:
            d["stream"] = False
        if d.get("presence_penalty") is None:
            eb_pp = extra.get("presence_penalty")
            d["presence_penalty"] = 0.0 if eb_pp is None else eb_pp
        if d.get("min_p") is None and extra.get("min_p") is not None:
            d["min_p"] = extra.get("min_p")
        raw_top_k = d.get("top_k")
        if raw_top_k is None:
            eb_tk = extra.get("top_k")
            raw_top_k = 20 if eb_tk is None else eb_tk
        if isinstance(raw_top_k, int) and not isinstance(raw_top_k, bool) and raw_top_k < 0:
            d["top_k"] = 0
        else:
            d["top_k"] = raw_top_k
        raw_seed = d.get("seed")
        if raw_seed is None and "seed" in extra:
            raw_seed = extra.get("seed")
        if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) and raw_seed < 0:
            d["seed"] = None
        else:
            d["seed"] = raw_seed
        if d.get("thinking_budget_tokens") is None and extra.get("thinking_budget_tokens") is not None:
            d["thinking_budget_tokens"] = extra.get("thinking_budget_tokens")
        if d.get("answer_room_tokens") is None and extra.get("answer_room_tokens") is not None:
            d["answer_room_tokens"] = extra.get("answer_room_tokens")
        return d

    def resolve_reasoning_controls(self) -> Tuple[Optional[bool], Optional[str], Optional[int]]:
        return _resolve_chat_reasoning_controls(
            enable_thinking=self.enable_thinking,
            reasoning_effort=self.reasoning_effort,
            chat_template_kwargs=self.chat_template_kwargs,
            reasoning=self.reasoning,
            thinking=self.thinking,
            extra_body=self.extra_body,
        )

    def resolve_preserve_thinking(self) -> bool:
        return _resolve_preserve_thinking(
            preserve_thinking=self.preserve_thinking,
            chat_template_kwargs=self.chat_template_kwargs,
            extra_body=self.extra_body,
        )


class CompletionRequest(BaseModel):
    model: Optional[str] = None
    prompt: Union[str, List[str]]
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=20, ge=0)
    min_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1)
    stop: Optional[Union[str, List[str]]] = None
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    seed: Optional[int] = None
    enable_thinking: Optional[bool] = None
    reasoning_effort: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_nulls_and_sentinels(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        d = dict(data)
        if d.get("temperature") is None:
            d["temperature"] = 0.0
        if d.get("top_p") is None:
            d["top_p"] = 0.95
        if d.get("stream") is None:
            d["stream"] = False
        if d.get("presence_penalty") is None:
            d["presence_penalty"] = 0.0
        if d.get("max_tokens") is None:
            d["max_tokens"] = 512
        raw_top_k = d.get("top_k")
        if raw_top_k is None:
            d["top_k"] = 20
        elif isinstance(raw_top_k, int) and not isinstance(raw_top_k, bool) and raw_top_k < 0:
            d["top_k"] = 0
        raw_seed = d.get("seed")
        if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) and raw_seed < 0:
            d["seed"] = None
        return d


class PrefillRequest(BaseModel):
    """Zero-Wait prefill-only request that warms HotSessionPool & SSD Warm Start without decoding."""

    model: Optional[str] = None
    messages: Optional[List[ChatMessage]] = None
    prompt: Optional[Union[str, List[str]]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    enable_thinking: Optional[bool] = None
    reasoning_effort: Optional[str] = None
    preserve_thinking: Optional[bool] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    reasoning: Optional[Union[bool, str, Dict[str, Any]]] = None
    thinking: Optional[Union[bool, Dict[str, Any]]] = None
    extra_body: Optional[Dict[str, Any]] = None
    complete: bool = True


class AnthropicMessagesRequest(BaseModel):
    """Anthropic `/v1/messages` compatible request schema."""

    model: Optional[str] = None
    messages: List[Dict[str, Any]]
    system: Optional[Union[str, List[Dict[str, Any]]]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    max_tokens: int = Field(default=1024, ge=1)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    top_k: Optional[int] = Field(default=None, ge=0)
    stop_sequences: Optional[List[str]] = None
    stream: bool = False
    thinking: Optional[Dict[str, Any]] = None
    output_config: Optional[Dict[str, Any]] = None
    preserve_thinking: Optional[bool] = None
    extra_body: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_nulls_and_sentinels(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        d = dict(data)
        if d.get("max_tokens") is None:
            d["max_tokens"] = 1024
        if d.get("stream") is None:
            d["stream"] = False
        raw_top_k = d.get("top_k")
        if isinstance(raw_top_k, int) and not isinstance(raw_top_k, bool) and raw_top_k < 0:
            d["top_k"] = 0
        return d


class AnthropicCountTokensRequest(BaseModel):
    """Anthropic `/v1/messages/count_tokens` compatible request schema."""

    model: Optional[str] = None
    messages: List[Dict[str, Any]]
    system: Optional[Union[str, List[Dict[str, Any]]]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Dict[str, Any]] = None
    thinking: Optional[Dict[str, Any]] = None
    output_config: Optional[Dict[str, Any]] = None
    preserve_thinking: Optional[bool] = None
    extra_body: Optional[Dict[str, Any]] = None


# ==============================================================================
# Single-GPU Lock-Guarded Generation Engine
# ==============================================================================


@dataclass
class GenerationDelta:
    text: str
    finish_reason: Optional[str]
    prompt_tokens: int
    completion_tokens: int
    generation_tps: float
    reasoning: str = ""
    tool_calls: List[ParsedToolCall] = field(default_factory=list)
    cached_tokens: int = 0
    thinking_budget_forced_close: bool = False
    matched_stop_sequence: Optional[str] = None


@dataclass
class ChatCompletionResult:
    content: str
    reasoning: str
    tool_calls: List[ParsedToolCall]
    finish_reason: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    generation_tps: float
    thinking_budget_forced_close: bool = False
    matched_stop_sequence: Optional[str] = None


class _StopStringFilter:
    """Streaming stop-sequence filter with exact prefix holdback."""

    def __init__(self, stop_strings: Sequence[str]) -> None:
        self.stops = [s for s in stop_strings if s]
        self.hold_back = (max(len(s) for s in self.stops) - 1) if self.stops else 0
        self._buf = ""
        self.matched_stop: Optional[str] = None

    def push(self, text: str) -> Tuple[str, bool]:
        if not self.stops:
            return text, False
        self._buf += text
        hit_pos: Optional[int] = None
        hit_str: Optional[str] = None
        for s in self.stops:
            idx = self._buf.find(s)
            if idx != -1 and (hit_pos is None or idx < hit_pos):
                hit_pos = idx
                hit_str = s
        if hit_pos is not None:
            self.matched_stop = hit_str
            safe = self._buf[:hit_pos]
            self._buf = ""
            return safe, True
        if len(self._buf) <= self.hold_back:
            return "", False
        cut = len(self._buf) - self.hold_back
        safe = self._buf[:cut]
        self._buf = self._buf[cut:]
        return safe, False

    def finish(self) -> str:
        rem = self._buf
        self._buf = ""
        return rem


def _normalize_stop_list(stop: Optional[Union[str, List[str]]]) -> List[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    return [s for s in stop if isinstance(s, str) and len(s) > 0]


def _extract_message_text(content: Union[str, List[Dict[str, Any]], None]) -> str:
    return extract_message_text(content)


def _prefix_cache_source(match_mode: str, cached_tokens: int) -> str:
    """Map HotSessionPool `match_mode` + hit length to canonical source (`ram`, `ssd`, or `cold`)."""
    if int(cached_tokens) <= 0:
        return "cold"
    if match_mode == "disk_warm":
        return "ssd"
    if match_mode in ("hot_live", "checkpoint_rewind"):
        return "ram"
    return "cold"


def _format_prefix_cache_log(
    *,
    cached_tokens: int,
    prompt_len: int,
    source: str,
) -> str:
    """Format a concise single-line server prefix-cache HIT/MISS telemetry log."""
    cached = max(0, int(cached_tokens))
    total = max(0, int(prompt_len))
    if cached > 0 and source in ("ram", "ssd"):
        pct = 100.0 * cached / max(total, 1)
        return f"[Coastline Server] Prefix cache: HIT {cached}/{total} tok ({pct:.1f}%, source={source})"
    return f"[Coastline Server] Prefix cache: MISS 0/{total} tok (cold prefill)"


_DYNAMIC_SYSTEM_TAIL_MARKERS: Tuple[str, ...] = (
    "\n<other_agents",
    "\n<active_agents",
    "\n<environment_details",
    "\n<system-reminder",
    "\n<workspace_state",
    "\ncurrent date",
    "\ncurrent time",
    "\ntoday's date",
    "\ncurrent working directory",
    "\ndate:",
)


def _find_dynamic_system_split_pos(text: str) -> Optional[int]:
    """Find earliest dynamic-footer marker in the tail half of a long system prompt, if present."""
    if not text or len(text) < 1024:
        return None
    lower = text.lower()
    min_pos = len(lower) // 2
    best: Optional[int] = None
    for marker in _DYNAMIC_SYSTEM_TAIL_MARKERS:
        idx = lower.find(marker, min_pos)
        if idx != -1 and (best is None or idx < best):
            best = idx
    return best


class CoastlineEngine:
    """Thread-safe single-GPU inference engine powering the OpenAI HTTP/SSE server."""

    # Safe class-level defaults for lightweight test subclasses that bypass `__init__`.
    is_inkling2: bool = False
    is_qwen4: bool = False
    is_loyal: bool = False
    is_qwen38: bool = False
    is_dflash: bool = False
    is_dspark: bool = False
    enable_rad1: bool = True
    max_cache_gb: Optional[float] = None
    default_thinking_budget: Optional[int] = None
    _active_cancel_event: Optional[threading.Event] = None
    _session_index: Optional[CrossRequestSessionIndex] = None
    _disk_cache: Optional[WarmDiskCache] = None
    _session_pool: Optional[HotSessionPool] = None
    _memory_manager: Optional[MemoryPressureManager] = None
    _token_cache: Optional[TurnTokenCache] = None
    prefix_cache_hits: int = 0
    prefix_cache_misses: int = 0
    prefix_tokens_saved: int = 0
    prefix_ram_hits: int = 0
    prefix_ssd_hits: int = 0

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        eos_token_ids: Set[int],
        *,
        model_id: str,
        drafter: Optional[Union[CoastlineMTPDrafter, CoastlineInkling2Drafter, CoastlineQwen4DFlashDrafter]] = None,
        speculative_mode: str = "auto",
        mtp_steps: Optional[int] = None,
        mtp_shortlist: int = 32768,
        mtp_dynamic: str = "fixed",
        mtp_conf_thresh: float = 0.45,
        mtp_k_min: int = 3,
        mtp_k_max: int = 5,
        default_max_tokens: int = 512,
        default_thinking_budget: Optional[int] = None,
        session_cache: bool = True,
        session_max_slots: Optional[int] = None,
        session_max_checkpoints: Optional[int] = None,
        disk_cache_dir: Optional[str] = None,
        max_disk_gb: float = 4.0,
        max_cache_gb: Optional[float] = None,
        enable_rad1: bool = True,
        memory_manager: Optional[MemoryPressureManager] = None,
        _executor: Optional[ThreadPoolExecutor] = None,
    ) -> None:
        self.model = model
        self.drafter = drafter
        self.speculative_mode = str(speculative_mode).lower()
        self.is_inkling2 = isinstance(model, CoastlineInkling2Model)
        self.is_qwen4 = isinstance(model, CoastlineQwen4Model)
        self.is_loyal = isinstance(model, LoyalQwen38Model)
        self.is_qwen38 = isinstance(model, CoastlineQwen38Model)
        self.is_dflash = isinstance(drafter, CoastlineQwen4DFlashDrafter)
        self.is_dspark = isinstance(drafter, CoastlineInkling2Drafter)
        self.enable_rad1 = bool(enable_rad1)
        self.tokenizer = tokenizer
        self.eos_token_ids = set(eos_token_ids)
        self.model_id = str(model_id)
        self.created_ts = int(time.time())

        # Empirically optimal default K=3 fixed on Loyal 6GB (+52% Tool / +34% Code / +27% Math, 0 regressions),
        # K=5 fixed on Coastline-Qwen3.8-27B-1.77bit.
        default_k = 3 if self.is_loyal else 5
        self.mtp_steps = int(default_k if mtp_steps is None else mtp_steps)
        self.mtp_shortlist = int(mtp_shortlist)
        self.mtp_dynamic = str(mtp_dynamic)
        self.mtp_conf_thresh = float(mtp_conf_thresh)
        self.mtp_k_min = int(mtp_k_min)
        self.mtp_k_max = int(mtp_k_max)
        self.default_max_tokens = int(default_max_tokens)
        self.default_thinking_budget = (
            int(default_thinking_budget) if default_thinking_budget is not None else None
        )
        self._active_cancel_event = None

        self._gpu_lock = asyncio.Lock()
        if _executor is None:
            # Materialize all model/drafter weights AND non-parameter helper arrays on the owning
            # thread before worker dispatch so no lazy graph crosses MLX thread-local streams.
            if hasattr(self.model, "state"):
                mx.eval(self.model.state)
            _materialize_all_arrays(self.model)
            if self.drafter is not None:
                if hasattr(self.drafter, "state"):
                    mx.eval(self.drafter.state)
                _materialize_all_arrays(self.drafter)
            mx.synchronize()
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="coastline-metal")
        else:
            self._executor = _executor

        model_family = (
            "inkling2"
            if self.is_inkling2
            else ("qwen4" if self.is_qwen4 else ("loyal" if self.is_loyal else ("qwen38" if self.is_qwen38 else None)))
        )
        limit_bytes = configure_mlx_memory_limits(max_cache_gb, model_family=model_family)
        self.max_cache_gb = (float(limit_bytes) / float(1024**3)) if limit_bytes is not None else None

        self._session_index: Optional[CrossRequestSessionIndex] = (
            CrossRequestSessionIndex() if self.enable_rad1 else None
        )
        supports_session = self.is_inkling2 or self.is_qwen4 or self.is_loyal or self.is_qwen38
        self._disk_cache: Optional[WarmDiskCache] = None
        if session_cache and supports_session and disk_cache_dir:
            fp = compute_model_fingerprint(self.model, model_id=self.model_id)
            disk_kwargs: Dict[str, Any] = {
                "fingerprint": fp,
                "max_disk_bytes": int(max(0.1, float(max_disk_gb)) * (1024**3)),
            }
            default_pending_fn = getattr(WarmDiskCache, "default_max_pending_bytes", None)
            if callable(default_pending_fn):
                disk_kwargs["max_pending_bytes"] = int(default_pending_fn())
            self._disk_cache = WarmDiskCache(disk_cache_dir, **disk_kwargs)
        # Inkling-2-Mini local-ring checkpoints hold ~168 MB via COW; default to 2 in RAM
        # while Qwen4/Loyal/Qwen3.8 scale slots, checkpoints, and RAM byte budget by host RAM tier.
        eff_max_checkpoints: Optional[int] = (
            (2 if self.is_inkling2 else None)
            if session_max_checkpoints is None
            else max(0, int(session_max_checkpoints))
        )
        self._session_pool: Optional[HotSessionPool] = (
            HotSessionPool.for_host_memory(
                max_slots=session_max_slots,
                max_checkpoints=eff_max_checkpoints,
                disk_cache=self._disk_cache,
                kv_quant=str(getattr(self.model, "kv_quant", "tq4") or "tq4"),
            )
            if (session_cache and supports_session)
            else None
        )
        self._memory_manager: MemoryPressureManager = (
            memory_manager if memory_manager is not None else MemoryPressureManager()
        )
        self._token_cache: TurnTokenCache = TurnTokenCache()
        self._telemetry_lock = threading.Lock()
        self.prefix_cache_hits = 0
        self.prefix_cache_misses = 0
        self.prefix_tokens_saved = 0
        self.prefix_ram_hits = 0
        self.prefix_ssd_hits = 0

    def _get_memory_manager(self) -> MemoryPressureManager:
        mgr = self.__dict__.get("_memory_manager")
        if mgr is None:
            mgr = MemoryPressureManager()
            self._memory_manager = mgr
        return mgr

    @property
    def memory_manager(self) -> MemoryPressureManager:
        return self._get_memory_manager()

    @memory_manager.setter
    def memory_manager(self, value: MemoryPressureManager) -> None:
        self._memory_manager = value

    def _get_token_cache(self) -> TurnTokenCache:
        tc = self.__dict__.get("_token_cache")
        if tc is None:
            tc = TurnTokenCache()
            self._token_cache = tc
        return tc

    async def check_memory_admission(self) -> MemoryPressureLevel:
        """Enforce Soft (85% -> admit + flag reclaim) and Hard (95% -> idle reclaim or HTTP 503) admission."""
        mgr = self._get_memory_manager()
        level = mgr.evaluate()
        if level == MemoryPressureLevel.OK:
            return level
        if level == MemoryPressureLevel.SOFT:
            mgr.reclaim_pending = True
            with mgr._lock:
                mgr.soft_admissions += 1
            return level

        # Hard pressure (>= 95%): reject immediately if busy; if idle, run sync hard reclaim first.
        if self._gpu_lock.locked():
            mgr.reclaim_pending = True
            with mgr._lock:
                mgr.hard_rejections += 1
            _, _, obs = mgr.measure()
            raise MemoryPressureError(
                f"Server under hard memory pressure ({obs / (1024**3):.2f} GiB / "
                f"{mgr.budget.ceiling_gb:.2f} GiB ceiling); retry shortly.",
                observed_bytes=obs,
                ceiling_bytes=mgr.budget.ceiling_bytes,
                retry_after_secs=mgr.retry_after_secs,
            )

        loop = asyncio.get_running_loop()
        async with self._gpu_lock:
            await loop.run_in_executor(
                self._executor,
                lambda: mgr.reclaim(
                    hot_pool=self._session_pool,
                    disk_cache=self._disk_cache,
                    token_cache=self.__dict__.get("_token_cache"),
                    hard=True,
                ),
            )
        after_level = mgr.evaluate()
        if after_level == MemoryPressureLevel.OK:
            return after_level
        if after_level == MemoryPressureLevel.SOFT:
            mgr.reclaim_pending = True
            with mgr._lock:
                mgr.soft_admissions += 1
            return after_level

        with mgr._lock:
            mgr.hard_rejections += 1
        _, _, obs_after = mgr.measure()
        raise MemoryPressureError(
            f"Server memory pressure remains above hard ceiling after reclaim "
            f"({obs_after / (1024**3):.2f} GiB / {mgr.budget.ceiling_gb:.2f} GiB); retry shortly.",
            observed_bytes=obs_after,
            ceiling_bytes=mgr.budget.ceiling_bytes,
            retry_after_secs=mgr.retry_after_secs,
        )

    def _get_telemetry_lock(self) -> threading.Lock:
        lock = self.__dict__.get("_telemetry_lock")
        if lock is None:
            lock = threading.Lock()
            self._telemetry_lock = lock
        return lock

    def _record_prefix_cache_outcome(
        self,
        *,
        cached_tokens: int,
        prompt_len: int,
        match_mode: str,
    ) -> str:
        """Update cumulative prefix-cache telemetry counters and return canonical source (`ram`/`ssd`/`cold`)."""
        cached = max(0, int(cached_tokens))
        source = _prefix_cache_source(match_mode, cached)
        with self._get_telemetry_lock():
            if cached > 0 and source in ("ram", "ssd"):
                self.prefix_cache_hits = int(self.__dict__.get("prefix_cache_hits", 0)) + 1
                self.prefix_tokens_saved = int(self.__dict__.get("prefix_tokens_saved", 0)) + cached
                if source == "ssd":
                    self.prefix_ssd_hits = int(self.__dict__.get("prefix_ssd_hits", 0)) + 1
                else:
                    self.prefix_ram_hits = int(self.__dict__.get("prefix_ram_hits", 0)) + 1
            else:
                self.prefix_cache_misses = int(self.__dict__.get("prefix_cache_misses", 0)) + 1
        return source

    def prefix_cache_stats(self) -> Dict[str, Any]:
        """Return cumulative prefix-cache hit/miss/saved-token counters."""
        with self._get_telemetry_lock():
            hits = int(self.__dict__.get("prefix_cache_hits", 0))
            misses = int(self.__dict__.get("prefix_cache_misses", 0))
            saved = int(self.__dict__.get("prefix_tokens_saved", 0))
            ram_hits = int(self.__dict__.get("prefix_ram_hits", 0))
            ssd_hits = int(self.__dict__.get("prefix_ssd_hits", 0))
        total = hits + misses
        return {
            "prefix_cache_hits": hits,
            "prefix_cache_misses": misses,
            "prefix_tokens_saved": saved,
            "prefix_ram_hits": ram_hits,
            "prefix_ssd_hits": ssd_hits,
            "hit_rate": round(hits / total, 4) if total > 0 else 0.0,
        }

    def _make_session_ring_fn(self):
        if isinstance(self.drafter, CoastlineQwen4DFlashDrafter):
            return lambda: self.drafter.make_ring()
        if isinstance(self.drafter, CoastlineInkling2Drafter):
            return lambda: Inkling2DraftCacheHandle(self.drafter.make_cache())
        if isinstance(self.drafter, CoastlineMTPDrafter):
            return lambda: MTPStateHandle(self.drafter)
        return None

    def _warmup_on_worker(self, *, prefill_len: int = 512, decode_steps: int = 2) -> Dict[str, float]:
        """Warm up MLX GPU stream and compiled Metal kernels on the dedicated worker thread."""
        t0 = time.perf_counter()
        if self.is_loyal:
            # Compile all 4 prefill/verify buckets (L=8 MMA_64x8, L=16 MMA_64x16, L=32 MMA_64x32,
            # L=80 dequant+matmul) so Turn 1, Turn 2 suffixes, and K=7 RAD-1 verify have 0 JIT stalls.
            for w_len in (8, 16, 32, 80):
                wc = self.model.make_cache()
                h_w = self.model.forward_hidden(mx.arange(1, 1 + w_len, dtype=mx.int32)[None, :], cache=wc)
                mx.eval(h_w)
                del wc, h_w
            w_ids = mx.arange(1, 17, dtype=mx.int32)
            for _ in stream_generate_tokens(self.model, w_ids, max_tokens=2, temp=0.0):
                pass
            t1 = time.perf_counter()
            if self.drafter is not None:
                for _ in speculative_stream_generate(
                    self.model,
                    self.drafter,
                    w_ids,
                    max_tokens=self.mtp_steps + 2,
                    num_draft_tokens=self.mtp_steps,
                    temp=0.0,
                    shortlist_size=self.mtp_shortlist,
                    dynamic_mode=self.mtp_dynamic,
                    enable_rad1=False,
                ):
                    pass
            mx.synchronize()
            mx.clear_cache()
            if hasattr(mx, "reset_peak_memory"):
                mx.reset_peak_memory()
            t2 = time.perf_counter()
            return {
                "prefill_ms": (t1 - t0) * 1000.0,
                "decode_ms": (t2 - t1) * 1000.0,
                "dflash_ms": 0.0,
                "total_ms": (t2 - t0) * 1000.0,
            }

        if self.is_qwen4:
            return warmup_qwen4_engine(
                self.model,
                drafter=self.drafter if self.is_dflash else None,
                prefill_len=prefill_len,
                decode_steps=decode_steps,
            )

        if self.is_inkling2:
            # Exercise both T > 7 prefill (gather_mm) and B = 1..K decode + DSpark paths
            w_ids = [10 + (i % 128) for i in range(16)]
            for _ in stream_generate_inkling2(
                self.model,
                w_ids,
                max_tokens=max(2, int(decode_steps)),
                temp=0.0,
                eos_token_ids=self.eos_token_ids,
            ):
                pass
            t1 = time.perf_counter()
            if isinstance(self.drafter, CoastlineInkling2Drafter):
                k_d = min(max(int(self.mtp_steps), 1), 6)
                for _ in speculative_stream_generate_inkling2(
                    self.model,
                    self.drafter,
                    w_ids,
                    max_tokens=6,
                    k_draft=k_d,
                    temp=0.0,
                    eos_token_ids=self.eos_token_ids,
                    adaptive_gate=False,
                    enable_rad1=False,
                ):
                    pass
            mx.synchronize()
            mx.clear_cache()
            if hasattr(mx, "reset_peak_memory"):
                mx.reset_peak_memory()
            t2 = time.perf_counter()
            return {
                "prefill_ms": (t1 - t0) * 1000.0,
                "decode_ms": (t2 - t1) * 1000.0,
                "dflash_ms": 0.0,
                "total_ms": (t2 - t0) * 1000.0,
            }

        prompt_ids = [1, 2]
        if self.drafter is not None:
            for _ in speculative_stream_generate(
                self.model,
                self.drafter,
                prompt_ids,
                max_tokens=2,
                num_draft_tokens=self.mtp_steps,
                temp=0.0,
                eos_token_ids=self.eos_token_ids,
                shortlist_size=self.mtp_shortlist,
                dynamic_mode=self.mtp_dynamic,
                conf_threshold=self.mtp_conf_thresh,
                k_min=self.mtp_k_min,
                k_max=self.mtp_k_max,
                enable_rad1=False,
            ):
                pass
        else:
            for _ in stream_generate_tokens(
                self.model, prompt_ids, max_tokens=2, temp=0.0, eos_token_ids=self.eos_token_ids
            ):
                pass
        mx.clear_cache()
        mx.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0
        return {"prefill_ms": 0.0, "decode_ms": total_ms, "dflash_ms": 0.0, "total_ms": total_ms}

    def warmup(self, *, prefill_len: int = 512, decode_steps: int = 2) -> Dict[str, float]:
        """Pre-warm Metal shaders on the owning worker thread before accepting requests."""
        return self._executor.submit(
            lambda: self._warmup_on_worker(prefill_len=prefill_len, decode_steps=decode_steps)
        ).result()

    @classmethod
    def create_from_loader(
        cls,
        loader_fn: Callable[[], Tuple[Any, Any, Any, Set[int]]],
        *,
        warmup: bool = True,
        **kwargs: Any,
    ) -> "CoastlineEngine":
        """Load, evaluate, and warm up the model on the dedicated GPU worker thread."""
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="coastline-metal")

        def _init_on_worker() -> "CoastlineEngine":
            model, drafter, tokenizer, eos_ids = loader_fn()
            if hasattr(model, "state"):
                mx.eval(model.state)
            _materialize_all_arrays(model)
            if drafter is not None:
                if hasattr(drafter, "state"):
                    mx.eval(drafter.state)
                _materialize_all_arrays(drafter)
            mx.synchronize()
            eng = cls(
                model,
                tokenizer,
                eos_ids,
                drafter=drafter,
                _executor=executor,
                **kwargs,
            )
            if warmup:
                eng._warmup_on_worker()
            return eng

        try:
            return executor.submit(_init_on_worker).result()
        except Exception:
            executor.shutdown(wait=False)
            raise

    def format_chat_prompt(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        tool_choice: Optional[Union[str, Mapping[str, Any]]] = None,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        preserve_thinking: Optional[bool] = None,
        chat_template_kwargs: Optional[Mapping[str, Any]] = None,
        reasoning: Any = None,
        thinking: Any = None,
        extra_body: Optional[Mapping[str, Any]] = None,
    ) -> str:
        eff_enable_thinking, eff_reasoning_effort, _ = _resolve_chat_reasoning_controls(
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            chat_template_kwargs=chat_template_kwargs,
            reasoning=reasoning,
            thinking=thinking,
            extra_body=extra_body,
        )
        eff_preserve_thinking = _resolve_preserve_thinking(
            preserve_thinking=preserve_thinking,
            chat_template_kwargs=chat_template_kwargs,
            extra_body=extra_body,
        )

        norm = normalize_template_messages(
            messages,
            map_developer_to_system=self.is_inkling2,
        )
        norm = reorder_consecutive_tool_results(norm)
        norm = apply_preserve_thinking(norm, eff_preserve_thinking)

        eff_tools: Optional[List[Dict[str, Any]]] = None
        if not _is_tool_choice_none(tool_choice):
            eff_tools = normalize_tool_schemas(tools)

        if hasattr(self.tokenizer, "apply_chat_template") and getattr(
            self.tokenizer, "chat_template", None
        ):
            kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if eff_tools:
                kwargs["tools"] = eff_tools
            if self.is_inkling2:
                eff = _normalize_reasoning_effort(eff_reasoning_effort, eff_enable_thinking)
                if eff is not None:
                    kwargs["reasoning_effort"] = eff
            elif self.is_qwen4:
                eff_think, eff_effort = normalize_qwen4_reasoning_controls(
                    eff_reasoning_effort, eff_enable_thinking
                )
                if eff_think is not None:
                    kwargs["enable_thinking"] = eff_think
                if eff_effort is not None:
                    kwargs["reasoning_effort"] = eff_effort
            elif eff_enable_thinking is not None:
                kwargs["enable_thinking"] = bool(eff_enable_thinking)

            # Never pass `preserve_thinking` as a Jinja kwarg (already applied directly on `norm`);
            # on TypeError, fall back incrementally without blindly stripping valid reasoning kwargs.
            try:
                return self.tokenizer.apply_chat_template(norm, **kwargs)
            except TypeError:
                pass
            if "tools" in kwargs:
                no_tools = dict(kwargs)
                no_tools.pop("tools", None)
                try:
                    return self.tokenizer.apply_chat_template(norm, **no_tools)
                except TypeError:
                    pass
            if "reasoning_effort" in kwargs:
                no_eff = dict(kwargs)
                no_eff.pop("reasoning_effort", None)
                try:
                    return self.tokenizer.apply_chat_template(norm, **no_eff)
                except TypeError:
                    pass
            if "enable_thinking" in kwargs:
                no_th = dict(kwargs)
                no_th.pop("enable_thinking", None)
                try:
                    return self.tokenizer.apply_chat_template(norm, **no_th)
                except TypeError:
                    pass
            base_kwargs = {"tokenize": False, "add_generation_prompt": True}
            return self.tokenizer.apply_chat_template(norm, **base_kwargs)
        # Clean fallback for custom/minimal tokenizers without a chat template
        lines = [f"{m['role']}: {m['content']}" for m in norm]
        lines.append("assistant:")
        return "\n".join(lines)

    def encode_prompt(self, prompt_text: str) -> List[int]:
        ids = self._get_token_cache().encode_prompt(
            prompt_text, self.tokenizer, namespace=self.model_id
        )
        if not ids:
            bos = getattr(self.tokenizer, "bos_token_id", None)
            if isinstance(bos, int):
                return [bos]
            return [0]
        return [int(x) for x in ids]

    def _prefill_chunk_size(self) -> int:
        if self.is_loyal or self.is_inkling2:
            try:
                mem_gib = float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024.0**3)
            except Exception:
                mem_gib = 16.0
            return 1024 if mem_gib >= 20.0 else 512
        return 512

    @staticmethod
    def _make_prefill_progress_cb(
        *,
        label: str = "Coastline Prefill",
        min_total: int = 1024,
    ) -> Callable[[int, int, float], None]:
        def _on_progress(done: int, total: int, elapsed: float) -> None:
            if total < min_total or done <= 0 or done >= total:
                return
            pct = 100.0 * done / max(total, 1)
            tps = done / max(elapsed, 1e-6)
            eta_s = max(total - done, 0) / max(tps, 1e-6)
            print(
                f"[{label}] {done}/{total} tok ({pct:.0f}%) | "
                f"{tps:.1f} tok/s | elapsed {elapsed:.1f}s | ETA ~{eta_s:.0f}s",
                flush=True,
            )

        return _on_progress

    def cancel_active(self) -> bool:
        """Cooperatively cancel any in-flight prefill or decode on this engine."""
        ev = self._active_cancel_event
        if ev is not None:
            ev.set()
            return True
        return False

    def clear_caches(self) -> Dict[str, Any]:
        """Evict all idle HotSessionPool slots and clear MLX Metal allocator cache."""
        cleared_slots = 0
        remaining_slots = 0
        pool = self._session_pool
        if pool is not None:
            with pool._lock:
                idle = [s for s in pool._slots if not s.in_use]
                cleared_slots = len(idle)
                if cleared_slots == len(pool._slots):
                    pool.clear()
                else:
                    for slot in idle:
                        pool._slots.remove(slot)
                        slot.cache = None
                        slot.ring = None
                        slot.tokens.clear()
                        slot.checkpoints.clear()
                        slot.in_use = False
                remaining_slots = len(pool._slots)
        tc = self.__dict__.get("_token_cache")
        if tc is not None:
            tc.clear()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        return {
            "status": "ok",
            "cleared_slots": cleared_slots,
            "remaining_slots": remaining_slots,
            "active_memory_gb": round(_get_active_memory_gb(), 3),
            "cache_memory_gb": round(_get_cache_memory_gb(), 3),
        }

    def close(self) -> None:
        """Flush & stop SSD Warm Start writer, release HotSessionPool & model refs, and free Metal memory."""
        self.cancel_active()
        pool_disk = getattr(self._session_pool, "_disk_cache", None) if self._session_pool is not None else None
        if self._session_pool is not None:
            try:
                self._session_pool.flush_disk(timeout=10.0)
            except Exception:
                pass
            try:
                self._session_pool.clear()
            except Exception:
                pass
        for dc in (self._disk_cache, pool_disk):
            if dc is None:
                continue
            try:
                if hasattr(dc, "close"):
                    dc.close(timeout=5.0)
                elif hasattr(dc, "flush"):
                    dc.flush(timeout=10.0)
            except Exception:
                pass
        if self._session_pool is not None and hasattr(self._session_pool, "_disk_cache"):
            self._session_pool._disk_cache = None
        self._disk_cache = None
        tc = self.__dict__.get("_token_cache")
        if tc is not None:
            tc.clear()
        self.model = None
        self.drafter = None
        self._session_index = None
        ex = getattr(self, "_executor", None)
        if ex is not None:
            try:
                ex.shutdown(wait=False)
            except Exception:
                pass
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    def shutdown(self) -> None:
        """Alias for `close()`."""
        self.close()

    def _turn_end_token_ids(self) -> Set[int]:
        """Collect turn-delimiter special token IDs (`<|im_end|>`, `<|end_message|>`, `<|eot_id|>`)."""
        ids: Set[int] = set()
        for tok_str in ("<|im_end|>", "<|end_message|>", "<|eot_id|>"):
            tid = _lookup_special_token_id(self.tokenizer, tok_str)
            if tid is not None:
                ids.add(tid)
        return ids

    def _resolve_thinking_wrap_ids(self) -> List[int]:
        """Pre-tokenize the exact model-specific wrap-up sequence that closes thinking cleanly."""
        if self.is_inkling2:
            end_msg = _lookup_special_token_id(self.tokenizer, "<|end_message|>")
            msg_model = _lookup_special_token_id(self.tokenizer, "<|message_model|>")
            content_text = _lookup_special_token_id(self.tokenizer, "<|content_text|>")
            if end_msg is not None and msg_model is not None and content_text is not None:
                return [end_msg, msg_model, content_text]
            try:
                enc = [
                    int(t)
                    for t in self.tokenizer.encode(
                        "<|end_message|><|message_model|><|content_text|>",
                        add_special_tokens=False,
                    )
                ]
                if enc and hasattr(self.tokenizer, "decode"):
                    dec = self.tokenizer.decode(enc, skip_special_tokens=False)
                    if "<|content_text|>" in dec:
                        return enc
            except Exception:
                pass
            # Fallback if Inkling tokenizer lacks those special tokens
            think_close = _lookup_special_token_id(self.tokenizer, "</think>")
            if think_close is not None:
                return [think_close]
            try:
                return [int(t) for t in self.tokenizer.encode("</think>\n", add_special_tokens=False)]
            except Exception:
                return []

        think_close = _lookup_special_token_id(self.tokenizer, "</think>")
        if think_close is not None:
            nl1: List[int] = []
            nl2: List[int] = []
            try:
                c1 = [int(t) for t in self.tokenizer.encode("\n", add_special_tokens=False)]
                if c1 and self.tokenizer.decode(c1, skip_special_tokens=False) == "\n":
                    nl1 = c1
                c2 = [int(t) for t in self.tokenizer.encode("\n\n", add_special_tokens=False)]
                if c2 and self.tokenizer.decode(c2, skip_special_tokens=False) == "\n\n":
                    nl2 = c2
                elif nl1:
                    nl2 = nl1 + nl1
            except Exception:
                pass
            return nl1 + [think_close] + nl2

        try:
            return [int(t) for t in self.tokenizer.encode("\n</think>\n\n", add_special_tokens=False)]
        except Exception:
            return []

    def compute_checkpoint_offsets(
        self,
        prompt_ids: Sequence[int],
        *,
        messages: Optional[Sequence[ChatMessage]] = None,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        tool_choice: Optional[Union[str, Mapping[str, Any]]] = None,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        preserve_thinking: Optional[bool] = None,
        chat_template_kwargs: Optional[Mapping[str, Any]] = None,
        reasoning: Any = None,
        thinking: Any = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        periodic_interval: Optional[int] = None,
        working_set_bytes: Optional[int] = None,
    ) -> List[int]:
        """Compute high-value Warm Start prefix checkpoint offsets for `prompt_ids`.

        Combines:
          1. Zero-probe O(N) penultimate turn-boundary detection (`<|im_end|>` / `<|end_message|>`),
             so editing or regenerating the last user turn hits instant Warm Start.
          2. Exact system+tools prefix boundary (and pre-dynamic-footer boundary for long system
             prompts) via sentinel user probe for new chats.
          3. Coarse chunk-aligned interior checkpoints (`2048, 4096, 6144, ...`) across long prompts
             so dynamic tails near the end of long system prompts still hit interior RAM/SSD caches.
        """
        total = len(prompt_ids)
        if total < 40:
            return []
        cps: Set[int] = set()

        # 0. Zero-probe O(N) penultimate turn-boundary checkpoint
        turn_end_ids = self._turn_end_token_ids()
        if turn_end_ids:
            for tb in find_turn_boundary_checkpoints(prompt_ids, turn_end_ids):
                if 0 < tb < total - 1:
                    cps.add(tb)
            if messages is None and total >= 80:
                for idx, tid in enumerate(prompt_ids):
                    if int(tid) in turn_end_ids:
                        first_tb = idx + 1
                        if 64 <= first_tb <= total - 16:
                            cps.add(first_tb)
                        break

        if total < 80:
            return sorted(cps)

        max_cp = total - 16

        # 1. Exact system + tools prefix boundary (and optional pre-dynamic-footer boundary)
        if messages:
            sys_prefix: List[ChatMessage] = []
            for m in messages:
                if str(m.role).strip().lower() in ("system", "developer"):
                    sys_prefix.append(m)
                else:
                    break
            has_tools = bool(tools) and not _is_tool_choice_none(tool_choice)
            if (sys_prefix and len(sys_prefix) < len(messages)) or has_tools:
                try:
                    probe_msgs = list(sys_prefix) + [
                        ChatMessage(role="user", content="__COASTLINE_WARM_CP_SENTINEL__")
                    ]
                    probe_text = self.format_chat_prompt(
                        probe_msgs,
                        tools=tools,
                        tool_choice=tool_choice,
                        enable_thinking=enable_thinking,
                        reasoning_effort=reasoning_effort,
                        preserve_thinking=preserve_thinking,
                        chat_template_kwargs=chat_template_kwargs,
                        reasoning=reasoning,
                        thinking=thinking,
                        extra_body=extra_body,
                    )
                    probe_ids = self.encode_prompt(probe_text)
                    lcp = 0
                    lim = min(len(prompt_ids), len(probe_ids))
                    while lcp < lim and int(prompt_ids[lcp]) == int(probe_ids[lcp]):
                        lcp += 1
                    if 64 <= lcp <= max_cp:
                        cps.add(lcp)
                except Exception:
                    pass

            if sys_prefix and total >= 1024:
                last_sys_text = _extract_message_text(sys_prefix[-1].content)
                split_pos = _find_dynamic_system_split_pos(last_sys_text)
                if split_pos is not None:
                    try:
                        dyn_probe_msgs = (
                            list(sys_prefix[:-1])
                            + [
                                ChatMessage(
                                    role=sys_prefix[-1].role,
                                    content=last_sys_text[:split_pos] + "__COASTLINE_WARM_CP_SENTINEL__",
                                ),
                                ChatMessage(role="user", content="x"),
                            ]
                        )
                        dyn_text = self.format_chat_prompt(
                            dyn_probe_msgs,
                            tools=tools,
                            tool_choice=tool_choice,
                            enable_thinking=enable_thinking,
                            reasoning_effort=reasoning_effort,
                            preserve_thinking=preserve_thinking,
                            chat_template_kwargs=chat_template_kwargs,
                            reasoning=reasoning,
                            thinking=thinking,
                            extra_body=extra_body,
                        )
                        dyn_ids = self.encode_prompt(dyn_text)
                        dyn_lcp = 0
                        dyn_lim = min(len(prompt_ids), len(dyn_ids))
                        while dyn_lcp < dyn_lim and int(prompt_ids[dyn_lcp]) == int(dyn_ids[dyn_lcp]):
                            dyn_lcp += 1
                        if 64 <= dyn_lcp <= max_cp and all(abs(dyn_lcp - existing) >= 8 for existing in cps):
                            cps.add(dyn_lcp)
                    except Exception:
                        pass

        # 2. Coarse interior checkpoints aligned with prefill chunks across the full prompt.
        # On tight unified-memory Macs (`ws < 20 GiB`), suppress non-root interior checkpoints
        # so multi-chunk prefills don't accumulate extra ~72 MiB GDN snapshots mid-prefill.
        ws_bytes = (
            int(working_set_bytes)
            if working_set_bytes is not None
            else get_metal_working_set_bytes()
        )
        suppress_interior = (periodic_interval is None) and (0 < ws_bytes < 20 * GIB)
        if periodic_interval is not None:
            interval = max(256, int(periodic_interval))
            off = interval
            added_periodic = 0
            while off <= max_cp and added_periodic < 12:
                if all(abs(off - existing) >= 64 for existing in cps):
                    cps.add(off)
                    added_periodic += 1
                off += interval
        elif not suppress_interior and max_cp >= 2048:
            # Long prompts (>= 2048 tokens): place coarse interior checkpoints every 2048 tokens
            # up to 16K (exact multiple of both 512 and 1024 prefill chunk sizes), then stride
            # 4096 up to 32K and 8192 beyond so dynamic tails never force cold prefill from 0.
            off = 2048
            added_periodic = 0
            while off <= max_cp and added_periodic < 12:
                if all(abs(off - existing) >= 64 for existing in cps):
                    cps.add(off)
                    added_periodic += 1
                if off < 16384:
                    off += 2048
                elif off < 32768:
                    off += 4096
                else:
                    off += 8192
        elif not suppress_interior:
            interval = max(512, int(self._prefill_chunk_size()))
            off = interval
            added_periodic = 0
            while off <= max_cp and added_periodic < 4:
                if all(abs(off - existing) >= 64 for existing in cps):
                    cps.add(off)
                    added_periodic += 1
                off += interval

        return sorted(cps)

    def _prefill_sync(
        self,
        prompt_ids: List[int],
        *,
        complete: bool = True,
        checkpoint_offsets: Optional[Sequence[int]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Zero-Wait prefill-only pass that warms HotSessionPool + SSD Warm Start without decoding."""
        total_len = len(prompt_ids)
        if self._session_pool is None:
            return {
                "status": "noop",
                "prompt_tokens": total_len,
                "cached_tokens": 0,
                "prefilled_tokens": 0,
                "total_cached_tokens": 0,
                "source": "cold",
                "elapsed_ms": 0.0,
                "prefill_ms": 0.0,
                "match_mode": "disabled",
            }

        target_len = max(total_len - 1, 0) if complete else total_len
        if target_len <= 0:
            return {
                "status": "ok",
                "prompt_tokens": total_len,
                "cached_tokens": 0,
                "prefilled_tokens": 0,
                "total_cached_tokens": 0,
                "source": "cold",
                "elapsed_ms": 0.0,
                "prefill_ms": 0.0,
                "match_mode": "noop",
            }

        target_ids = [int(t) for t in prompt_ids[:target_len]]
        # Sentinel `-1` ensures `acquire()` allows exact matches up to `len == target_len`.
        probe_ids = target_ids + [-1]
        t0 = time.perf_counter()
        acquired = self._session_pool.acquire(
            probe_ids,
            make_cache_fn=self.model.make_cache,
            make_ring_fn=self._make_session_ring_fn(),
        )
        prefix_len = int(acquired.prefix_len)
        uncached_len = max(target_len - prefix_len, 0)
        prefix_source = self._record_prefix_cache_outcome(
            cached_tokens=prefix_len,
            prompt_len=total_len,
            match_mode=acquired.match_mode,
        )
        had_error = False
        was_cancelled = False
        extra_checkpoints: List[Tuple[Any, Optional[Any]]] = []
        progress_cb = self._make_prefill_progress_cb(label="Coastline /v1/prefill")
        if total_len >= 64:
            print(
                _format_prefix_cache_log(
                    cached_tokens=prefix_len,
                    prompt_len=total_len,
                    source=prefix_source,
                ),
                flush=True,
            )

        try:
            if prefix_len < target_len:
                from coastline_mlx.qwen4.session import eval_qwen4_cache, snapshot_qwen4_cache

                cp_set = {
                    int(off)
                    for off in (checkpoint_offsets or ())
                    if prefix_len < int(off) < target_len
                }
                cp_sorted = sorted(cp_set)
                chunk_step = self._prefill_chunk_size()

                arr = mx.array(target_ids, dtype=mx.int32)
                pos = prefix_len
                prev_last_hidden: Optional[mx.array] = (
                    acquired.ring.last_hidden
                    if (
                        prefix_len > 0
                        and isinstance(acquired.ring, MTPStateHandle)
                        and acquired.ring.last_hidden is not None
                    )
                    else None
                )

                while pos < target_len:
                    if cancel_event is not None and cancel_event.is_set():
                        raise _PrefillCancelled()
                    end = min(pos + chunk_step, target_len)
                    for cp_off in cp_sorted:
                        if pos < cp_off < end:
                            end = cp_off
                            break
                    chunk = arr[pos:end]
                    if self.is_inkling2:
                        if isinstance(self.drafter, CoastlineInkling2Drafter) and isinstance(
                            acquired.ring, Inkling2DraftCacheHandle
                        ):
                            h_c, taps = self.model.forward_hidden(
                                chunk[None, :],
                                cache=acquired.cache,
                                capture_taps=True,
                                last_only=True,
                            )
                            last_tap = self.drafter.ingest_context_taps(taps, acquired.ring.layers)
                            acquired.ring.last_tap = last_tap
                            acquired.ring.materialize()
                            mx.eval(h_c)
                        else:
                            h_c, _ = self.model.forward_hidden(
                                chunk[None, :], cache=acquired.cache, last_only=True
                            )
                            mx.eval(h_c)
                    elif self.is_qwen4:
                        if isinstance(self.drafter, CoastlineQwen4DFlashDrafter) and acquired.ring is not None:
                            h_c, taps = self.model.forward_hidden(
                                chunk[None, :],
                                cache=acquired.cache,
                                tap_layers=self.drafter.config.target_layer_ids,
                                tap_mode=self.drafter.tap_mode,
                            )
                            self.drafter.append_context_hidden(taps, acquired.ring)
                            mx.eval(h_c)
                        else:
                            h_c = self.model.forward_hidden(chunk[None, :], cache=acquired.cache)
                            mx.eval(h_c)
                    else:
                        h_c = self.model.forward_hidden(chunk[None, :], cache=acquired.cache)
                        if isinstance(self.drafter, CoastlineMTPDrafter) and isinstance(
                            acquired.ring, MTPStateHandle
                        ):
                            step_len = end - pos
                            if prev_last_hidden is not None:
                                h_for_mtp = mx.concatenate([prev_last_hidden, h_c[:, :-1, :]], axis=1)
                                emb_for_mtp = self.model.embed_tokens(chunk[None, :])
                                _ = self.drafter.step_hidden(emb_for_mtp, h_for_mtp, acquired.ring.mtp_cache)
                            elif step_len > 1:
                                h_for_mtp = h_c[:, :-1, :]
                                emb_for_mtp = self.model.embed_tokens(chunk[1:][None, :])
                                _ = self.drafter.step_hidden(emb_for_mtp, h_for_mtp, acquired.ring.mtp_cache)
                            prev_last_hidden = h_c[:, -1:, :]
                            acquired.ring.last_hidden = prev_last_hidden
                        mx.eval(h_c)

                    eval_qwen4_cache(acquired.cache)
                    if end in cp_set:
                        max_extra_cps = self._resolve_max_extra_checkpoints()
                        if self.is_inkling2:
                            if self._disk_cache is not None or getattr(self._session_pool, "_disk_cache", None) is not None:
                                self._session_pool.persist_prefix(target_ids[:end], acquired.cache)
                            if self._session_pool.max_checkpoints > 0:
                                cp_snap = snapshot_qwen4_cache(acquired.cache)
                                cp_ring = (
                                    acquired.ring.snapshot()
                                    if (acquired.ring is not None and hasattr(acquired.ring, "snapshot"))
                                    else None
                                )
                                extra_checkpoints.append((cp_snap, cp_ring))
                                extra_checkpoints = self._session_pool.prune_extra_checkpoints(
                                    extra_checkpoints
                                )
                        else:
                            cp_snap = snapshot_qwen4_cache(acquired.cache)
                            cp_ring = (
                                acquired.ring.snapshot()
                                if (acquired.ring is not None and hasattr(acquired.ring, "snapshot"))
                                else None
                            )
                            extra_checkpoints.append((cp_snap, cp_ring))
                            if max_extra_cps is not None:
                                _prune_extra_checkpoints(
                                    extra_checkpoints, max_keep=max_extra_cps
                                )
                    check_mid_prefill_pressure(
                        self._get_memory_manager(),
                        hot_pool=self._session_pool,
                        disk_cache=self._disk_cache,
                        token_cache=self.__dict__.get("_token_cache"),
                        extra_checkpoints=extra_checkpoints,
                    )
                    pos = end
                    progress_cb(pos - prefix_len, uncached_len, time.perf_counter() - t0)
                mx.synchronize()
        except _PrefillCancelled:
            was_cancelled = True
        except Exception:
            had_error = True
            raise
        finally:
            aborted = bool(had_error or was_cancelled or (cancel_event is not None and cancel_event.is_set()))
            self._session_pool.commit(
                acquired,
                target_ids,
                cancelled=aborted,
                extra_checkpoints=extra_checkpoints,
            )
            if not aborted and self._session_index is not None:
                self._session_index.ingest(target_ids)
            self._get_memory_manager().post_turn_housekeeping(
                hot_pool=self._session_pool,
                disk_cache=self._disk_cache,
                token_cache=self.__dict__.get("_token_cache"),
            )
            get_shared_cpu_preramp().notify_work_done()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rounded_ms = round(elapsed_ms, 2)
        if was_cancelled:
            return {
                "status": "cancelled",
                "prompt_tokens": total_len,
                "cached_tokens": prefix_len,
                "prefilled_tokens": 0,
                "total_cached_tokens": prefix_len,
                "source": prefix_source,
                "elapsed_ms": rounded_ms,
                "prefill_ms": rounded_ms,
                "match_mode": acquired.match_mode,
            }
        if target_len >= 256 or prefix_len > 0:
            tps = uncached_len / max(elapsed_ms / 1000.0, 1e-6)
            print(
                f"[Coastline /v1/prefill] done in {elapsed_ms / 1000.0:.2f}s "
                f"(cached={prefix_len}, prefilled={uncached_len} tok, {tps:.1f} tok/s)",
                flush=True,
            )
        return {
            "status": "ok",
            "prompt_tokens": total_len,
            "cached_tokens": prefix_len,
            "prefilled_tokens": max(target_len - prefix_len, 0),
            "total_cached_tokens": target_len,
            "source": prefix_source,
            "elapsed_ms": rounded_ms,
            "prefill_ms": rounded_ms,
            "match_mode": acquired.match_mode,
        }

    async def prefill_prefix(
        self,
        prompt_ids: List[int],
        *,
        complete: bool = True,
        checkpoint_offsets: Optional[Sequence[int]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Run a Zero-Wait prefill-only request under the single-GPU lock."""
        loop = asyncio.get_running_loop()
        ev = cancel_event if cancel_event is not None else threading.Event()
        async with self._gpu_lock:
            self._active_cancel_event = ev
            try:
                return await loop.run_in_executor(
                    self._executor,
                    lambda: self._prefill_sync(
                        prompt_ids,
                        complete=complete,
                        checkpoint_offsets=checkpoint_offsets,
                        cancel_event=ev,
                    ),
                )
            finally:
                if self._active_cancel_event is ev:
                    self._active_cancel_event = None

    def _resolve_max_extra_checkpoints(self) -> Optional[int]:
        pool = self._session_pool
        if pool is not None:
            mc = getattr(pool, "max_checkpoints", None)
            if isinstance(mc, int) and mc >= 0:
                return mc
        ws = get_metal_working_set_bytes()
        if 0 < ws < 20 * GIB:
            return 1
        return None

    def _call_make_step_iter(
        self,
        prompt_ids: List[int],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        presence_penalty: float,
        acquired: Any,
        state_out: Optional[Dict[str, Any]],
        checkpoint_offsets: Optional[Sequence[int]],
        progress_cb: Optional[Callable[[int, int, float], None]],
        max_extra_checkpoints: Optional[int],
    ) -> Any:
        kw: Dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": presence_penalty,
            "acquired": acquired,
            "state_out": state_out,
            "checkpoint_offsets": checkpoint_offsets,
            "progress_cb": progress_cb,
        }
        if type(self)._make_step_iter is CoastlineEngine._make_step_iter:
            kw["min_p"] = min_p
            kw["max_extra_checkpoints"] = max_extra_checkpoints
        else:
            if _callable_supports_kwarg(self._make_step_iter, "min_p"):
                kw["min_p"] = min_p
            if _callable_supports_kwarg(self._make_step_iter, "max_extra_checkpoints"):
                kw["max_extra_checkpoints"] = max_extra_checkpoints
        return self._make_step_iter(prompt_ids, **kw)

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
    ) -> Any:
        eff_min_p = float(min_p or 0.0)
        if self.is_inkling2:
            has_disk = self._disk_cache is not None or (
                self._session_pool is not None
                and getattr(self._session_pool, "_disk_cache", None) is not None
            )
            persist_fn = (
                self._session_pool.persist_prefix
                if (self._session_pool is not None and has_disk)
                else None
            )
            if isinstance(self.drafter, CoastlineInkling2Drafter):
                istats = Inkling2SpecStats()
                k_d = min(max(int(self.mtp_steps), 1), 6)
                extra_kw: Dict[str, Any] = {}
                if eff_min_p > 0.0 and _callable_supports_kwarg(speculative_stream_generate_inkling2, "min_p"):
                    extra_kw["min_p"] = eff_min_p
                if max_extra_checkpoints is not None and _callable_supports_kwarg(
                    speculative_stream_generate_inkling2, "max_extra_checkpoints"
                ):
                    extra_kw["max_extra_checkpoints"] = max_extra_checkpoints
                return speculative_stream_generate_inkling2(
                    self.model,
                    self.drafter,
                    prompt_ids,
                    max_tokens=max_tokens,
                    k_draft=k_d,
                    temp=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    eos_token_ids=self.eos_token_ids,
                    adaptive_gate=(self.speculative_mode == "auto"),
                    enable_rad1=self.enable_rad1,
                    session_index=self._session_index,
                    cache=acquired.cache if acquired is not None else None,
                    draft_handle=(
                        acquired.ring
                        if (acquired is not None and isinstance(acquired.ring, Inkling2DraftCacheHandle))
                        else None
                    ),
                    prefix_len=acquired.prefix_len if acquired is not None else 0,
                    cache_state_out=state_out,
                    checkpoint_offsets=checkpoint_offsets,
                    persist_prefix_fn=persist_fn,
                    prefill_progress_cb=progress_cb,
                    stats_out=istats,
                    **extra_kw,
                )
            extra_kw = {}
            if eff_min_p > 0.0 and _callable_supports_kwarg(stream_generate_inkling2, "min_p"):
                extra_kw["min_p"] = eff_min_p
            if max_extra_checkpoints is not None and _callable_supports_kwarg(
                stream_generate_inkling2, "max_extra_checkpoints"
            ):
                extra_kw["max_extra_checkpoints"] = max_extra_checkpoints
            return stream_generate_inkling2(
                self.model,
                prompt_ids,
                max_tokens=max_tokens,
                temp=temperature,
                top_p=top_p,
                top_k=top_k,
                eos_token_ids=self.eos_token_ids,
                cache=acquired.cache if acquired is not None else None,
                prefix_len=acquired.prefix_len if acquired is not None else 0,
                cache_state_out=state_out,
                checkpoint_offsets=checkpoint_offsets,
                persist_prefix_fn=persist_fn,
                prefill_progress_cb=progress_cb,
                **extra_kw,
            )
        eff_presence = float(presence_penalty or 0.0)
        if isinstance(self.drafter, CoastlineQwen4DFlashDrafter):
            dstats = DFlashSpecStats()
            extra_kw = {}
            if eff_min_p > 0.0 and _callable_supports_kwarg(
                speculative_stream_generate_qwen4_dflash, "min_p"
            ):
                extra_kw["min_p"] = eff_min_p
            if max_extra_checkpoints is not None and _callable_supports_kwarg(
                speculative_stream_generate_qwen4_dflash, "max_extra_checkpoints"
            ):
                extra_kw["max_extra_checkpoints"] = max_extra_checkpoints
            return speculative_stream_generate_qwen4_dflash(
                self.model,
                self.drafter,
                prompt_ids,
                max_tokens=max_tokens,
                temp=temperature,
                top_p=top_p,
                top_k=top_k,
                presence_penalty=eff_presence,
                eos_token_ids=self.eos_token_ids,
                adaptive_l1=(self.speculative_mode == "auto"),
                enable_rad1=self.enable_rad1,
                session_index=self._session_index,
                cache=acquired.cache if acquired is not None else None,
                ring=acquired.ring if acquired is not None else None,
                prefix_len=acquired.prefix_len if acquired is not None else 0,
                checkpoint_offsets=checkpoint_offsets,
                cache_state_out=state_out,
                prefill_progress_cb=progress_cb,
                stats_out=dstats,
                **extra_kw,
            )
        if self.drafter is not None:
            stats = SpeculativeStats()
            extra_kw = {}
            if eff_min_p > 0.0 and _callable_supports_kwarg(speculative_stream_generate, "min_p"):
                extra_kw["min_p"] = eff_min_p
            if max_extra_checkpoints is not None and _callable_supports_kwarg(
                speculative_stream_generate, "max_extra_checkpoints"
            ):
                extra_kw["max_extra_checkpoints"] = max_extra_checkpoints
            return speculative_stream_generate(
                self.model,
                self.drafter,
                prompt_ids,
                max_tokens=max_tokens,
                num_draft_tokens=self.mtp_steps,
                temp=temperature,
                top_p=top_p,
                top_k=top_k,
                presence_penalty=presence_penalty,
                eos_token_ids=self.eos_token_ids,
                shortlist_size=self.mtp_shortlist,
                dynamic_mode=self.mtp_dynamic,
                conf_threshold=self.mtp_conf_thresh,
                k_min=self.mtp_k_min,
                k_max=self.mtp_k_max,
                enable_rad1=self.enable_rad1,
                session_index=self._session_index,
                cache=acquired.cache if acquired is not None else None,
                mtp_state=acquired.ring if (acquired is not None and isinstance(acquired.ring, MTPStateHandle)) else None,
                prefix_len=acquired.prefix_len if acquired is not None else 0,
                checkpoint_offsets=checkpoint_offsets,
                cache_state_out=state_out,
                prefill_progress_cb=progress_cb,
                stats_out=stats,
                **extra_kw,
            )
        extra_kw = {}
        if eff_min_p > 0.0 and _callable_supports_kwarg(stream_generate_tokens, "min_p"):
            extra_kw["min_p"] = eff_min_p
        if max_extra_checkpoints is not None and _callable_supports_kwarg(
            stream_generate_tokens, "max_extra_checkpoints"
        ):
            extra_kw["max_extra_checkpoints"] = max_extra_checkpoints
        return stream_generate_tokens(
            self.model,
            prompt_ids,
            max_tokens=max_tokens,
            temp=temperature,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            eos_token_ids=self.eos_token_ids,
            cache=acquired.cache if acquired is not None else None,
            prefix_len=acquired.prefix_len if acquired is not None else 0,
            checkpoint_offsets=checkpoint_offsets,
            cache_state_out=state_out,
            prefill_progress_cb=progress_cb,
            **extra_kw,
        )

    def _prefill_to_last_logits(
        self,
        prompt_ids: List[int],
        *,
        acquired: Any,
        state_out: Optional[Dict[str, Any]],
        checkpoint_offsets: Optional[Sequence[int]],
        progress_cb: Optional[Callable[[int, int, float], None]],
        max_extra_checkpoints: Optional[int],
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[Any, int, Any, Optional[Any], List[Tuple[Any, Optional[Any]]], float]:
        """Prefill `prompt_ids` from `acquired.prefix_len` and return `(cache, prefix_len, last_logits_1d, post_prefill_snap, extra_checkpoints, prompt_tps)`."""
        from coastline_mlx.qwen4.session import eval_qwen4_cache, snapshot_qwen4_cache

        total_prompt = len(prompt_ids)
        if acquired is not None and acquired.cache is not None:
            cache = acquired.cache
            prefix_len = int(acquired.prefix_len)
        else:
            cache = self.model.make_cache() if hasattr(self.model, "make_cache") else None
            prefix_len = 0

        if prefix_len >= total_prompt:
            prefix_len = max(0, total_prompt - 1)

        suffix_len = max(total_prompt - prefix_len, 1)
        chunk_step = self._prefill_chunk_size()
        cp_set = {
            int(off)
            for off in (checkpoint_offsets or ())
            if prefix_len < int(off) < total_prompt
        }
        cp_sorted = sorted(cp_set)
        extra_checkpoints: List[Tuple[Any, Optional[Any]]] = []
        if state_out is not None:
            state_out["extra_checkpoints"] = extra_checkpoints

        arr = mx.array(prompt_ids, dtype=mx.int32)
        t0 = time.perf_counter()
        pos = prefix_len
        while pos < total_prompt - 1:
            if cancel_event is not None and cancel_event.is_set():
                raise _PrefillCancelled()
            end = min(pos + chunk_step, total_prompt - 1)
            for cp_off in cp_sorted:
                if pos < cp_off < end:
                    end = cp_off
                    break
            chunk = arr[pos:end]
            if hasattr(self.model, "forward_hidden"):
                try:
                    self.model.forward_hidden(chunk[None, :], cache=cache, last_only=True)
                except TypeError:
                    self.model.forward_hidden(chunk[None, :], cache=cache)
            else:
                _model_forward_last_logits(self.model, chunk[None, :], cache)
            if cache is not None:
                try:
                    eval_qwen4_cache(cache)
                except Exception:
                    pass
            if end in cp_set and state_out is not None and cache is not None:
                try:
                    cp_snap = snapshot_qwen4_cache(cache)
                    extra_checkpoints.append((cp_snap, None))
                    if max_extra_checkpoints is not None:
                        _prune_extra_checkpoints(
                            extra_checkpoints, max_keep=max_extra_checkpoints
                        )
                except Exception:
                    pass
            pos = end
            if progress_cb is not None:
                progress_cb(pos - prefix_len, suffix_len, time.perf_counter() - t0)

        if cancel_event is not None and cancel_event.is_set():
            raise _PrefillCancelled()
        last_chunk = arr[pos:total_prompt]
        logits_1d = _model_forward_last_logits(self.model, last_chunk[None, :], cache)
        if not isinstance(logits_1d, (np.ndarray, list, tuple)):
            mx.eval(logits_1d)
        post_prefill_snap: Optional[Any] = None
        if state_out is not None and cache is not None:
            try:
                post_prefill_snap = snapshot_qwen4_cache(cache)
            except Exception:
                post_prefill_snap = None
        prefill_sec = max(time.perf_counter() - t0, 1e-9)
        prompt_tps = suffix_len / prefill_sec
        if progress_cb is not None:
            progress_cb(suffix_len, suffix_len, prefill_sec)
        return cache, prefix_len, logits_1d, post_prefill_snap, extra_checkpoints, prompt_tps

    def _constrained_step_iter(
        self,
        prompt_ids: List[int],
        *,
        decoder: TwoPhaseConstrainedDecoder,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        presence_penalty: float,
        seen_tokens: Set[int],
        rng: Optional[random.Random],
        acquired: Any,
        state_out: Optional[Dict[str, Any]],
        checkpoint_offsets: Optional[Sequence[int]],
        progress_cb: Optional[Callable[[int, int, float], None]],
        max_extra_checkpoints: Optional[int],
        cancel_event: Optional[threading.Event] = None,
    ) -> Generator[StreamStep, None, None]:
        """Single-token exact grammar-constrained streaming generator using `TwoPhaseConstrainedDecoder`."""
        total_prompt = len(prompt_ids)
        ingested_gen_tokens: List[int] = []
        cache: Any = None
        prefix_len = 0
        post_prefill_snap: Optional[Any] = None
        extra_checkpoints: List[Tuple[Any, Optional[Any]]] = []

        try:
            (
                cache,
                prefix_len,
                logits_1d,
                post_prefill_snap,
                extra_checkpoints,
                prompt_tps,
            ) = self._prefill_to_last_logits(
                prompt_ids,
                acquired=acquired,
                state_out=state_out,
                checkpoint_offsets=checkpoint_offsets,
                progress_cb=progress_cb,
                max_extra_checkpoints=max_extra_checkpoints,
                cancel_event=cancel_event,
            )

            t_gen_start = time.perf_counter()
            for n in range(int(max_tokens)):
                if cancel_event is not None and cancel_event.is_set():
                    break
                tok_id = int(
                    decoder.constrain_and_sample(
                        logits_1d,
                        temp=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        presence_penalty=presence_penalty,
                        seen_tokens=seen_tokens if presence_penalty != 0.0 else None,
                        rng=rng,
                    )
                )
                decoder.advance_token(tok_id)
                if presence_penalty != 0.0:
                    seen_tokens.add(tok_id)
                gen_count = n + 1
                gen_sec = max(time.perf_counter() - t_gen_start, 1e-9)
                gen_tps = (gen_count - 1) / gen_sec if gen_count > 1 else 0.0

                yield StreamStep(
                    token=tok_id,
                    prompt_tokens=total_prompt,
                    generation_tokens=gen_count,
                    prompt_tps=prompt_tps,
                    generation_tps=gen_tps,
                    peak_memory_gb=_get_peak_memory_gb(),
                )

                if tok_id in self.eos_token_ids:
                    break
                if n + 1 < int(max_tokens):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    tok_arr = mx.array([[tok_id]], dtype=mx.int32)
                    logits_1d = _model_forward_last_logits(self.model, tok_arr, cache)
                    if not isinstance(logits_1d, (np.ndarray, list, tuple)):
                        mx.eval(logits_1d)
                    ingested_gen_tokens.append(tok_id)
        finally:
            if state_out is not None:
                state_out["cache"] = cache
                state_out["prefix_len"] = prefix_len
                state_out["prompt_tokens"] = total_prompt
                state_out["ingested_gen_tokens"] = list(ingested_gen_tokens)
                if cache is not None and hasattr(cache, "offset"):
                    state_out["cache_offset"] = int(cache.offset)
                if post_prefill_snap is not None:
                    state_out["post_prefill_snap"] = post_prefill_snap
                if extra_checkpoints:
                    state_out["extra_checkpoints"] = list(extra_checkpoints)

    def _generate_sync(
        self,
        prompt_ids: List[int],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        stop_strings: List[str],
        seed: Optional[int],
        presence_penalty: float = 0.0,
        min_p: float = 0.0,
        cancel_event: Optional[threading.Event] = None,
        structured_chat: bool = False,
        starts_in_thinking: bool = False,
        parse_tools: bool = False,
        param_types_by_tool: Optional[Mapping[str, Mapping[str, str]]] = None,
        declared_tools: Optional[Sequence[Any]] = None,
        constraint: Optional[ResolvedConstraint] = None,
        checkpoint_offsets: Optional[Sequence[int]] = None,
        thinking_budget_tokens: Optional[int] = None,
        answer_room_tokens: Optional[int] = None,
    ) -> Generator[GenerationDelta, None, None]:
        rng: Optional[random.Random] = None
        if seed is not None:
            mx.random.seed(int(seed))
            rng = random.Random(int(seed))

        prompt_len = len(prompt_ids)
        active_prompt_ids = list(prompt_ids)
        acquired = None
        state_out: Optional[Dict[str, Any]] = None
        if self._session_pool is not None:
            acquired = self._session_pool.acquire(
                active_prompt_ids,
                make_cache_fn=self.model.make_cache,
                make_ring_fn=self._make_session_ring_fn(),
            )
            state_out = {}
        cached_tokens = int(acquired.prefix_len) if acquired is not None else 0
        uncached_tokens = max(prompt_len - cached_tokens, 0)
        match_mode = acquired.match_mode if acquired is not None else "disabled"
        prefix_source = self._record_prefix_cache_outcome(
            cached_tokens=cached_tokens,
            prompt_len=prompt_len,
            match_mode=match_mode,
        )
        log_prefill = prompt_len >= 256 or cached_tokens > 0
        t_req_start = time.perf_counter()
        if prompt_len >= 64:
            print(
                _format_prefix_cache_log(
                    cached_tokens=cached_tokens,
                    prompt_len=prompt_len,
                    source=prefix_source,
                ),
                flush=True,
            )

        base_progress_cb = self._make_prefill_progress_cb()
        max_extra_cps = self._resolve_max_extra_checkpoints()

        def _cooperative_progress_cb(done: int, total: int, elapsed: float) -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise _PrefillCancelled()
            extra_cps = state_out.get("extra_checkpoints") if isinstance(state_out, dict) else None
            check_mid_prefill_pressure(
                self._get_memory_manager(),
                hot_pool=self._session_pool,
                disk_cache=self._disk_cache,
                token_cache=self.__dict__.get("_token_cache"),
                extra_checkpoints=extra_cps if isinstance(extra_cps, list) else None,
            )
            if isinstance(extra_cps, list) and max_extra_cps is not None:
                _prune_extra_checkpoints(extra_cps, max_keep=max_extra_cps)
            base_progress_cb(done, total, elapsed)

        generated_ids: List[int] = []
        seen_generated: Set[int] = set()
        emitted_len = 0
        hold_back = (max(len(s) for s in stop_strings) - 1) if stop_strings else 0
        finish_reason: Optional[str] = None
        last_tps = 0.0
        had_error = False
        cancelled_prefill = False
        has_emitted_non_ws_content = False

        parser: Optional[Union[QwenStreamParser, Inkling2StreamParser]] = None
        stop_filter: Optional[_StopStringFilter] = None
        if structured_chat:
            if self.is_inkling2:
                parser = Inkling2StreamParser(self.tokenizer, parse_tools=parse_tools)
            else:
                parser = QwenStreamParser(
                    self.tokenizer,
                    starts_in_thinking=starts_in_thinking,
                    parse_tools=parse_tools,
                    param_types_by_tool=param_types_by_tool,
                    declared_tools=declared_tools,
                )
            stop_filter = _StopStringFilter(stop_strings)

        decoder: Optional[TwoPhaseConstrainedDecoder] = None
        if constraint is not None and constraint.is_active and callable(self.model):
            decoder = TwoPhaseConstrainedDecoder(
                self.tokenizer,
                constraint,
                eos_token_ids=self.eos_token_ids,
                starts_in_thinking=starts_in_thinking,
            )

        eff_budget = (
            int(thinking_budget_tokens)
            if thinking_budget_tokens is not None
            else self.default_thinking_budget
        )
        wrap_enabled = bool(
            structured_chat and (eff_budget is not None or answer_room_tokens is not None)
        )
        if wrap_enabled:
            if answer_room_tokens is not None:
                eff_answer_room = max(0, int(answer_room_tokens))
            else:
                eff_answer_room = min(128, max(max_tokens // 4, 1)) if max_tokens > 4 else 0
            wrap_ids = self._resolve_thinking_wrap_ids()
        else:
            eff_answer_room = 0
            wrap_ids = []

        thinking_tokens = 0
        forced_close = False
        did_empty_eos_recovery = False
        step_iter: Any = None
        phase_a_spec_active = False

        def _has_visible_output_now() -> bool:
            if parser is None or stop_filter is None:
                return has_emitted_non_ws_content
            if isinstance(parser, QwenStreamParser):
                return parser.has_visible_output_or_tool(pending_stop_text=stop_filter._buf)
            return bool(
                parser.emitted_tool_calls > 0
                or has_emitted_non_ws_content
                or any(not c.isspace() for c in stop_filter._buf)
            )

        def _commit_and_reacquire() -> None:
            nonlocal acquired, state_out, active_prompt_ids
            if self._session_pool is not None and acquired is not None:
                ingested_gen_cur = (state_out or {}).get("ingested_gen_tokens", ())
                full_ingested_cur = list(active_prompt_ids) + [int(t) for t in ingested_gen_cur]
                self._session_pool.commit(
                    acquired,
                    full_ingested_cur,
                    cancelled=False,
                    post_prefill_snap=(state_out or {}).get("post_prefill_snap"),
                    post_prefill_ring_snap=(state_out or {}).get("post_prefill_ring_snap"),
                    extra_checkpoints=(state_out or {}).get("extra_checkpoints"),
                )
                acquired = None
            active_prompt_ids = list(prompt_ids) + list(generated_ids)
            if self._session_pool is not None:
                acquired = self._session_pool.acquire(
                    active_prompt_ids,
                    make_cache_fn=self.model.make_cache,
                    make_ring_fn=self._make_session_ring_fn(),
                )
                state_out = {}

        def _start_next_iter(rem_toks: int, cp_offs: Optional[Sequence[int]]) -> Tuple[Any, bool]:
            if decoder is not None:
                if (
                    decoder.in_think
                    and self.drafter is not None
                    and self._session_pool is not None
                    and acquired is not None
                ):
                    it = self._call_make_step_iter(
                        active_prompt_ids,
                        max_tokens=rem_toks,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        presence_penalty=presence_penalty,
                        acquired=acquired,
                        state_out=state_out,
                        checkpoint_offsets=cp_offs,
                        progress_cb=_cooperative_progress_cb,
                        max_extra_checkpoints=max_extra_cps,
                    )
                    return it, True
                it = self._constrained_step_iter(
                    active_prompt_ids,
                    decoder=decoder,
                    max_tokens=rem_toks,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    presence_penalty=presence_penalty,
                    seen_tokens=seen_generated,
                    rng=rng,
                    acquired=acquired,
                    state_out=state_out,
                    checkpoint_offsets=cp_offs,
                    progress_cb=_cooperative_progress_cb,
                    max_extra_checkpoints=max_extra_cps,
                    cancel_event=cancel_event,
                )
                return it, False
            it = self._call_make_step_iter(
                active_prompt_ids,
                max_tokens=rem_toks,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                presence_penalty=presence_penalty,
                acquired=acquired,
                state_out=state_out,
                checkpoint_offsets=cp_offs,
                progress_cb=_cooperative_progress_cb,
                max_extra_checkpoints=max_extra_cps,
            )
            return it, False

        try:
            if cancel_event is not None and cancel_event.is_set():
                raise _PrefillCancelled()

            step_iter, phase_a_spec_active = _start_next_iter(max_tokens, checkpoint_offsets)

            logged_ttft = False
            while True:
                trigger_wrap = False
                trigger_phase_b_handoff = False
                phase_b_force_close = False
                trigger_empty_eos_recovery = False

                for step in step_iter:
                    if log_prefill and not logged_ttft:
                        logged_ttft = True
                        ttft_s = max(time.perf_counter() - t_req_start, 1e-6)
                        pp_tps = uncached_tokens / ttft_s
                        print(
                            f"[Coastline] TTFT {ttft_s:.2f}s "
                            f"(prompt={prompt_len}, cached={cached_tokens}, "
                            f"prefill={uncached_tokens} tok, {pp_tps:.1f} tok/s)",
                            flush=True,
                        )
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    last_tps = float(step.generation_tps)
                    cand_tok = int(step.token)

                    # Phase A speculative guard for TwoPhaseConstrainedDecoder:
                    # allows full speculative speed in `<think>` and intercepts premature EOS,
                    # `<tool_call>`, or `</think>` boundary cleanly before emission.
                    if phase_a_spec_active and decoder is not None and decoder.in_think:
                        verdict = decoder.preview_think_token(cand_tok)
                        if verdict == ThinkStep.REJECT_AND_FORCE_CLOSE:
                            trigger_phase_b_handoff = True
                            phase_b_force_close = True
                            break
                        decoder.advance_token(cand_tok)
                        if verdict == ThinkStep.TRANSITION_CLEAN:
                            trigger_phase_b_handoff = True

                    if cand_tok in self.eos_token_ids:
                        if (
                            structured_chat
                            and parse_tools
                            and decoder is None
                            and not did_empty_eos_recovery
                            and not _has_visible_output_now()
                            and len(generated_ids) < max_tokens
                        ):
                            trigger_empty_eos_recovery = True
                            break
                        finish_reason = "stop"
                        break

                    tok_id = cand_tok
                    generated_ids.append(tok_id)
                    if presence_penalty != 0.0:
                        seen_generated.add(tok_id)

                    if parser is not None and stop_filter is not None:
                        was_thinking = parser.mode == "thinking"
                        parsed = parser.push_token(tok_id)
                        now_thinking = parser.mode == "thinking"
                        if (was_thinking and now_thinking) or (now_thinking and bool(parsed.reasoning)):
                            thinking_tokens += 1

                        safe_content = ""
                        matched_stop = False
                        if parsed.content:
                            safe_content, matched_stop = stop_filter.push(parsed.content)
                        if safe_content and any(not c.isspace() for c in safe_content):
                            has_emitted_non_ws_content = True
                        if matched_stop:
                            finish_reason = "stop"
                            yield GenerationDelta(
                                text=safe_content,
                                reasoning=parsed.reasoning,
                                tool_calls=parsed.tool_calls,
                                finish_reason="stop",
                                prompt_tokens=prompt_len,
                                cached_tokens=cached_tokens,
                                completion_tokens=len(generated_ids),
                                generation_tps=last_tps,
                                thinking_budget_forced_close=forced_close,
                                matched_stop_sequence=stop_filter.matched_stop,
                            )
                            return
                        if safe_content or parsed.reasoning or parsed.tool_calls:
                            yield GenerationDelta(
                                text=safe_content,
                                reasoning=parsed.reasoning,
                                tool_calls=parsed.tool_calls,
                                finish_reason=None,
                                prompt_tokens=prompt_len,
                                cached_tokens=cached_tokens,
                                completion_tokens=len(generated_ids),
                                generation_tps=last_tps,
                            )

                        if trigger_phase_b_handoff:
                            break

                        if wrap_enabled and not forced_close and now_thinking and wrap_ids:
                            hit_budget = eff_budget is not None and thinking_tokens >= eff_budget
                            hit_room = (
                                eff_answer_room > 0
                                and (len(generated_ids) + eff_answer_room + len(wrap_ids)) >= max_tokens
                            )
                            if (hit_budget or hit_room) and (len(generated_ids) + len(wrap_ids) < max_tokens):
                                trigger_wrap = True
                                break
                        continue

                    decoded = (
                        _decode_inkling2_display(self.tokenizer, generated_ids)
                        if self.is_inkling2
                        else self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                    )

                    # Check stop strings across any unemitted tail
                    if stop_strings:
                        tail = decoded[emitted_len:]
                        hit_pos: Optional[int] = None
                        hit_str: Optional[str] = None
                        for s in stop_strings:
                            idx = tail.find(s)
                            if idx != -1 and (hit_pos is None or idx < hit_pos):
                                hit_pos = idx
                                hit_str = s
                        if hit_pos is not None:
                            delta_txt = tail[:hit_pos]
                            emitted_len = len(decoded)
                            finish_reason = "stop"
                            yield GenerationDelta(
                                text=delta_txt,
                                finish_reason="stop",
                                prompt_tokens=prompt_len,
                                cached_tokens=cached_tokens,
                                completion_tokens=len(generated_ids),
                                generation_tps=last_tps,
                                matched_stop_sequence=hit_str,
                            )
                            return

                    # Emit safe prefix (avoid splitting incomplete UTF-8 or potential stop string prefix)
                    safe_end = len(decoded) - hold_back
                    if safe_end > emitted_len:
                        candidate = decoded[emitted_len:safe_end]
                        if candidate.endswith("\ufffd"):
                            candidate = candidate.rstrip("\ufffd")
                        if candidate:
                            emitted_len += len(candidate)
                            if any(not c.isspace() for c in candidate):
                                has_emitted_non_ws_content = True
                            yield GenerationDelta(
                                text=candidate,
                                finish_reason=None,
                                prompt_tokens=prompt_len,
                                cached_tokens=cached_tokens,
                                completion_tokens=len(generated_ids),
                                generation_tps=last_tps,
                            )

                    if trigger_phase_b_handoff:
                        break

                if trigger_phase_b_handoff and decoder is not None:
                    if hasattr(step_iter, "close"):
                        try:
                            step_iter.close()
                        except Exception:
                            pass
                    step_iter = None
                    if phase_b_force_close and decoder.in_think and len(generated_ids) < max_tokens:
                        close_id = decoder.force_close_think()
                        inject_ids: List[int]
                        if close_id is not None:
                            inject_ids = [close_id]
                        else:
                            try:
                                inject_ids = [
                                    int(t)
                                    for t in self.tokenizer.encode("</think>", add_special_tokens=False)
                                ]
                            except Exception:
                                inject_ids = []
                        inj_r: List[str] = []
                        inj_c: List[str] = []
                        inj_tc: List[ParsedToolCall] = []
                        for iid in inject_ids:
                            if len(generated_ids) >= max_tokens:
                                break
                            generated_ids.append(int(iid))
                            if presence_penalty != 0.0:
                                seen_generated.add(int(iid))
                            if parser is not None and stop_filter is not None:
                                ip = parser.push_token(int(iid))
                                if ip.reasoning:
                                    inj_r.append(ip.reasoning)
                                if ip.content:
                                    sc, _ = stop_filter.push(ip.content)
                                    if sc:
                                        inj_c.append(sc)
                                if ip.tool_calls:
                                    inj_tc.extend(ip.tool_calls)
                        if inj_r or inj_c or inj_tc:
                            yield GenerationDelta(
                                text="".join(inj_c),
                                reasoning="".join(inj_r),
                                tool_calls=inj_tc,
                                finish_reason=None,
                                prompt_tokens=prompt_len,
                                cached_tokens=cached_tokens,
                                completion_tokens=len(generated_ids),
                                generation_tps=last_tps,
                            )

                    _commit_and_reacquire()
                    rem_tokens = max_tokens - len(generated_ids)
                    if rem_tokens <= 0 or (cancel_event is not None and cancel_event.is_set()):
                        break
                    step_iter, phase_a_spec_active = _start_next_iter(rem_tokens, None)
                    continue

                if trigger_empty_eos_recovery and parser is not None and stop_filter is not None:
                    did_empty_eos_recovery = True
                    if hasattr(step_iter, "close"):
                        try:
                            step_iter.close()
                        except Exception:
                            pass
                    step_iter = None

                    was_in_think = parser.mode == "thinking"
                    bridge_ids: List[int] = []
                    if len(generated_ids) + 1 < max_tokens:
                        if was_in_think:
                            if self.is_inkling2:
                                bridge_ids = self._resolve_thinking_wrap_ids()
                            else:
                                tc_id = _lookup_special_token_id(self.tokenizer, "</think>")
                                if tc_id is not None:
                                    bridge_ids = [tc_id]
                                else:
                                    try:
                                        bridge_ids = [
                                            int(t)
                                            for t in self.tokenizer.encode(
                                                "</think>", add_special_tokens=False
                                            )
                                        ]
                                    except Exception:
                                        bridge_ids = []
                        else:
                            try:
                                nl_ids = [
                                    int(t)
                                    for t in self.tokenizer.encode("\n", add_special_tokens=False)
                                ]
                                if nl_ids:
                                    bridge_ids = [nl_ids[0]]
                            except Exception:
                                bridge_ids = []
                        max_bridge = max(0, max_tokens - len(generated_ids) - 1)
                        if len(bridge_ids) > max_bridge:
                            bridge_ids = bridge_ids[:max_bridge]

                    br_r: List[str] = []
                    br_c: List[str] = []
                    br_tc: List[ParsedToolCall] = []
                    for bid in bridge_ids:
                        generated_ids.append(int(bid))
                        if presence_penalty != 0.0:
                            seen_generated.add(int(bid))
                        bp = parser.push_token(int(bid))
                        if bp.reasoning:
                            br_r.append(bp.reasoning)
                        if bp.content:
                            sc, _ = stop_filter.push(bp.content)
                            if sc:
                                br_c.append(sc)
                        if bp.tool_calls:
                            br_tc.extend(bp.tool_calls)
                    if br_r or br_c or br_tc:
                        yield GenerationDelta(
                            text="".join(br_c),
                            reasoning="".join(br_r),
                            tool_calls=br_tc,
                            finish_reason=None,
                            prompt_tokens=prompt_len,
                            cached_tokens=cached_tokens,
                            completion_tokens=len(generated_ids),
                            generation_tps=last_tps,
                        )

                    _commit_and_reacquire()
                    if callable(self.model) and len(generated_ids) < max_tokens:
                        (
                            rec_cache,
                            _rec_pref,
                            rec_logits_1d,
                            rec_post_snap,
                            rec_extra_cps,
                            _rec_ptps,
                        ) = self._prefill_to_last_logits(
                            active_prompt_ids,
                            acquired=acquired,
                            state_out=state_out,
                            checkpoint_offsets=None,
                            progress_cb=_cooperative_progress_cb,
                            max_extra_checkpoints=max_extra_cps,
                            cancel_event=cancel_event,
                        )
                        rec_tok = _sample_logits_1d_excluding_ids(
                            rec_logits_1d,
                            self.eos_token_ids,
                            temp=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            min_p=min_p,
                            presence_penalty=presence_penalty,
                            seen_tokens=seen_generated if presence_penalty != 0.0 else None,
                            rng=rng,
                        )
                        generated_ids.append(rec_tok)
                        if presence_penalty != 0.0:
                            seen_generated.add(rec_tok)
                        rp = parser.push_token(rec_tok)
                        safe_rec = ""
                        rec_matched = False
                        if rp.content:
                            safe_rec, rec_matched = stop_filter.push(rp.content)
                        if safe_rec and any(not c.isspace() for c in safe_rec):
                            has_emitted_non_ws_content = True
                        if state_out is not None:
                            state_out["ingested_gen_tokens"] = []
                            if rec_post_snap is not None:
                                state_out["post_prefill_snap"] = rec_post_snap
                            if rec_extra_cps:
                                state_out["extra_checkpoints"] = rec_extra_cps
                        if rec_matched:
                            finish_reason = "stop"
                            yield GenerationDelta(
                                text=safe_rec,
                                reasoning=rp.reasoning,
                                tool_calls=rp.tool_calls,
                                finish_reason="stop",
                                prompt_tokens=prompt_len,
                                cached_tokens=cached_tokens,
                                completion_tokens=len(generated_ids),
                                generation_tps=last_tps,
                                thinking_budget_forced_close=forced_close,
                                matched_stop_sequence=stop_filter.matched_stop,
                            )
                            return
                        if safe_rec or rp.reasoning or rp.tool_calls:
                            yield GenerationDelta(
                                text=safe_rec,
                                reasoning=rp.reasoning,
                                tool_calls=rp.tool_calls,
                                finish_reason=None,
                                prompt_tokens=prompt_len,
                                cached_tokens=cached_tokens,
                                completion_tokens=len(generated_ids),
                                generation_tps=last_tps,
                            )

                        prev_active_len = len(active_prompt_ids)
                        _commit_and_reacquire()
                        rem_tokens = max_tokens - len(generated_ids)
                        if rem_tokens <= 0 or (cancel_event is not None and cancel_event.is_set()):
                            break
                        rec_acq = acquired
                        if (
                            rec_acq is None
                            and self._session_pool is None
                            and self.drafter is None
                            and rec_cache is not None
                            and hasattr(rec_cache, "offset")
                            and int(rec_cache.offset) == prev_active_len
                        ):
                            rec_acq = SimpleNamespace(
                                cache=rec_cache,
                                ring=None,
                                prefix_len=prev_active_len,
                                match_mode="hot_live",
                            )
                        step_iter = self._call_make_step_iter(
                            active_prompt_ids,
                            max_tokens=rem_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            min_p=min_p,
                            presence_penalty=presence_penalty,
                            acquired=rec_acq,
                            state_out=state_out,
                            checkpoint_offsets=None,
                            progress_cb=_cooperative_progress_cb,
                            max_extra_checkpoints=max_extra_cps,
                        )
                        phase_a_spec_active = False
                        continue

                    rem_tokens = max_tokens - len(generated_ids)
                    if rem_tokens <= 0 or (cancel_event is not None and cancel_event.is_set()):
                        break
                    step_iter, phase_a_spec_active = _start_next_iter(rem_tokens, None)
                    continue

                if not trigger_wrap:
                    break

                # Phase 1 -> Forced Thinking Wrap-Up -> Phase 2 HotSessionPool Warm Start Continuation
                forced_close = True
                if hasattr(step_iter, "close"):
                    try:
                        step_iter.close()
                    except Exception:
                        pass
                step_iter = None

                wrap_reasoning_parts: List[str] = []
                wrap_content_parts: List[str] = []
                wrap_tcs: List[ParsedToolCall] = []
                wrap_stop_hit = False
                for wid in wrap_ids:
                    generated_ids.append(int(wid))
                    if presence_penalty != 0.0:
                        seen_generated.add(int(wid))
                    if decoder is not None and decoder.in_think:
                        if not decoder.advance_token(int(wid)):
                            decoder.force_close_think()
                    if parser is not None and stop_filter is not None:
                        wp = parser.push_token(int(wid))
                        if wp.reasoning:
                            wrap_reasoning_parts.append(wp.reasoning)
                        if wp.content:
                            sc, hit = stop_filter.push(wp.content)
                            if sc:
                                wrap_content_parts.append(sc)
                            if hit:
                                wrap_stop_hit = True
                        if wp.tool_calls:
                            wrap_tcs.extend(wp.tool_calls)
                if decoder is not None and decoder.in_think:
                    decoder.force_close_think()

                if wrap_stop_hit:
                    finish_reason = "stop"
                    yield GenerationDelta(
                        text="".join(wrap_content_parts),
                        reasoning="".join(wrap_reasoning_parts),
                        tool_calls=wrap_tcs,
                        finish_reason="stop",
                        prompt_tokens=prompt_len,
                        cached_tokens=cached_tokens,
                        completion_tokens=len(generated_ids),
                        generation_tps=last_tps,
                        thinking_budget_forced_close=True,
                        matched_stop_sequence=stop_filter.matched_stop if stop_filter is not None else None,
                    )
                    return

                if wrap_content_parts or wrap_reasoning_parts or wrap_tcs:
                    yield GenerationDelta(
                        text="".join(wrap_content_parts),
                        reasoning="".join(wrap_reasoning_parts),
                        tool_calls=wrap_tcs,
                        finish_reason=None,
                        prompt_tokens=prompt_len,
                        cached_tokens=cached_tokens,
                        completion_tokens=len(generated_ids),
                        generation_tps=last_tps,
                    )

                _commit_and_reacquire()
                rem_tokens = max_tokens - len(generated_ids)
                if rem_tokens <= 0 or (cancel_event is not None and cancel_event.is_set()):
                    break

                step_iter, phase_a_spec_active = _start_next_iter(rem_tokens, None)

            # Flush any buffered tail characters / reasoning / tool calls at completion
            if parser is not None and stop_filter is not None:
                if finish_reason is None:
                    finish_reason = "length" if len(generated_ids) >= max_tokens else "stop"
                voluntary_eos = finish_reason != "length"
                fin = (
                    parser.finish(voluntary_eos=voluntary_eos)
                    if isinstance(parser, QwenStreamParser)
                    else parser.finish()
                )
                tail_content = ""
                matched_stop = False
                if fin.content:
                    tail_content, matched_stop = stop_filter.push(fin.content)
                if not matched_stop:
                    tail_content += stop_filter.finish()
                if parser.emitted_tool_calls > 0 and finish_reason == "stop":
                    finish_reason = "tool_calls"
                yield GenerationDelta(
                    text=tail_content,
                    reasoning=fin.reasoning,
                    tool_calls=fin.tool_calls,
                    finish_reason=finish_reason,
                    prompt_tokens=prompt_len,
                    cached_tokens=cached_tokens,
                    completion_tokens=len(generated_ids),
                    generation_tps=last_tps,
                    thinking_budget_forced_close=forced_close,
                    matched_stop_sequence=stop_filter.matched_stop if matched_stop else None,
                )
            else:
                if generated_ids:
                    decoded_final = (
                        _decode_inkling2_display(self.tokenizer, generated_ids)
                        if self.is_inkling2
                        else self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                    )
                    tail = decoded_final[emitted_len:]
                else:
                    tail = ""

                if finish_reason is None:
                    finish_reason = "length" if len(generated_ids) >= max_tokens else "stop"

                yield GenerationDelta(
                    text=tail,
                    finish_reason=finish_reason,
                    prompt_tokens=prompt_len,
                    cached_tokens=cached_tokens,
                    completion_tokens=len(generated_ids),
                    generation_tps=last_tps,
                    thinking_budget_forced_close=forced_close,
                )
        except _PrefillCancelled:
            cancelled_prefill = True
            return
        except Exception:
            had_error = True
            raise
        finally:
            if step_iter is not None and hasattr(step_iter, "close"):
                try:
                    step_iter.close()
                except Exception:
                    pass
            was_cancelled = bool(
                had_error
                or cancelled_prefill
                or (cancel_event is not None and cancel_event.is_set())
            )
            ingested_gen = (state_out or {}).get("ingested_gen_tokens", ())
            full_ingested = list(active_prompt_ids) + [int(t) for t in ingested_gen]
            if self._session_pool is not None and acquired is not None:
                self._session_pool.commit(
                    acquired,
                    full_ingested,
                    cancelled=was_cancelled,
                    post_prefill_snap=(state_out or {}).get("post_prefill_snap"),
                    post_prefill_ring_snap=(state_out or {}).get("post_prefill_ring_snap"),
                    extra_checkpoints=(state_out or {}).get("extra_checkpoints"),
                )
            if self._session_index is not None and not was_cancelled:
                self._session_index.ingest(list(prompt_ids) + generated_ids)
            self._get_memory_manager().post_turn_housekeeping(
                hot_pool=self._session_pool,
                disk_cache=self._disk_cache,
                token_cache=self.__dict__.get("_token_cache"),
            )
            get_shared_cpu_preramp().notify_work_done()

    async def _generate_complete_details(
        self,
        prompt_ids: List[int],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        stop_strings: List[str],
        seed: Optional[int],
        presence_penalty: float = 0.0,
        min_p: float = 0.0,
        checkpoint_offsets: Optional[Sequence[int]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[str, str, int, int, int, float]:
        """Run a full non-streaming text generation returning `(text, finish, prompt_tokens, cached_tokens, completion_tokens, tps)`."""
        ev = cancel_event if cancel_event is not None else threading.Event()

        def _run() -> Tuple[str, str, int, int, int, float]:
            chunks: List[str] = []
            finish = "stop"
            p_toks = len(prompt_ids)
            cached = 0
            c_toks = 0
            tps = 0.0
            for d in self._generate_sync(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                presence_penalty=presence_penalty,
                min_p=min_p,
                stop_strings=stop_strings,
                seed=seed,
                cancel_event=ev,
                checkpoint_offsets=checkpoint_offsets,
            ):
                if d.text:
                    chunks.append(d.text)
                if d.finish_reason is not None:
                    finish = d.finish_reason
                p_toks = d.prompt_tokens
                cached = d.cached_tokens
                c_toks = d.completion_tokens
                tps = d.generation_tps
            return "".join(chunks), finish, p_toks, cached, c_toks, tps

        loop = asyncio.get_running_loop()
        async with self._gpu_lock:
            self._active_cancel_event = ev
            try:
                return await loop.run_in_executor(self._executor, _run)
            finally:
                if self._active_cancel_event is ev:
                    self._active_cancel_event = None

    async def generate_complete(
        self,
        prompt_ids: List[int],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        stop_strings: List[str],
        seed: Optional[int],
        presence_penalty: float = 0.0,
        min_p: float = 0.0,
        checkpoint_offsets: Optional[Sequence[int]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[str, str, int, int, float]:
        """Run a full non-streaming generation under the single-GPU lock."""
        text, finish, p_toks, _cached, c_toks, tps = await self._generate_complete_details(
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            min_p=min_p,
            stop_strings=stop_strings,
            seed=seed,
            checkpoint_offsets=checkpoint_offsets,
            cancel_event=cancel_event,
        )
        return text, finish, p_toks, c_toks, tps

    async def generate_chat_complete(
        self,
        prompt_ids: List[int],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        stop_strings: List[str],
        seed: Optional[int],
        presence_penalty: float = 0.0,
        min_p: float = 0.0,
        starts_in_thinking: bool = False,
        parse_tools: bool = False,
        param_types_by_tool: Optional[Mapping[str, Mapping[str, str]]] = None,
        declared_tools: Optional[Sequence[Any]] = None,
        constraint: Optional[ResolvedConstraint] = None,
        checkpoint_offsets: Optional[Sequence[int]] = None,
        thinking_budget_tokens: Optional[int] = None,
        answer_room_tokens: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> ChatCompletionResult:
        """Run a full non-streaming structured chat generation (content + reasoning + tool_calls)."""
        ev = cancel_event if cancel_event is not None else threading.Event()

        def _run() -> ChatCompletionResult:
            chunks: List[str] = []
            r_chunks: List[str] = []
            tcs: List[ParsedToolCall] = []
            finish = "stop"
            p_toks = len(prompt_ids)
            cached = 0
            c_toks = 0
            tps = 0.0
            forced_close = False
            matched_stop: Optional[str] = None
            for d in self._generate_sync(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                presence_penalty=presence_penalty,
                min_p=min_p,
                stop_strings=stop_strings,
                seed=seed,
                cancel_event=ev,
                structured_chat=True,
                starts_in_thinking=starts_in_thinking,
                parse_tools=parse_tools,
                param_types_by_tool=param_types_by_tool,
                declared_tools=declared_tools,
                constraint=constraint,
                checkpoint_offsets=checkpoint_offsets,
                thinking_budget_tokens=thinking_budget_tokens,
                answer_room_tokens=answer_room_tokens,
            ):
                if d.text:
                    chunks.append(d.text)
                if d.reasoning:
                    r_chunks.append(d.reasoning)
                if d.tool_calls:
                    tcs.extend(d.tool_calls)
                if d.finish_reason is not None:
                    finish = d.finish_reason
                if d.thinking_budget_forced_close:
                    forced_close = True
                if d.matched_stop_sequence is not None:
                    matched_stop = d.matched_stop_sequence
                p_toks = d.prompt_tokens
                cached = d.cached_tokens
                c_toks = d.completion_tokens
                tps = d.generation_tps
            return ChatCompletionResult(
                content="".join(chunks),
                reasoning="".join(r_chunks),
                tool_calls=tcs,
                finish_reason=finish,
                prompt_tokens=p_toks,
                cached_tokens=cached,
                completion_tokens=c_toks,
                generation_tps=tps,
                thinking_budget_forced_close=forced_close,
                matched_stop_sequence=matched_stop,
            )

        loop = asyncio.get_running_loop()
        async with self._gpu_lock:
            self._active_cancel_event = ev
            try:
                return await loop.run_in_executor(self._executor, _run)
            finally:
                if self._active_cancel_event is ev:
                    self._active_cancel_event = None

    async def generate_stream(
        self,
        prompt_ids: List[int],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        stop_strings: List[str],
        seed: Optional[int],
        presence_penalty: float = 0.0,
        min_p: float = 0.0,
        structured_chat: bool = False,
        starts_in_thinking: bool = False,
        parse_tools: bool = False,
        param_types_by_tool: Optional[Mapping[str, Mapping[str, str]]] = None,
        declared_tools: Optional[Sequence[Any]] = None,
        constraint: Optional[ResolvedConstraint] = None,
        checkpoint_offsets: Optional[Sequence[int]] = None,
        thinking_budget_tokens: Optional[int] = None,
        answer_room_tokens: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> AsyncGenerator[GenerationDelta, None]:
        """Stream generation deltas under the single-GPU lock without blocking the event loop."""
        loop = asyncio.get_running_loop()
        ev = cancel_event if cancel_event is not None else threading.Event()
        async with self._gpu_lock:
            if ev.is_set():
                return
            queue: asyncio.Queue[Optional[Union[GenerationDelta, BaseException]]] = asyncio.Queue()
            self._active_cancel_event = ev

            def _producer() -> None:
                try:
                    for delta in self._generate_sync(
                        prompt_ids,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        presence_penalty=presence_penalty,
                        min_p=min_p,
                        stop_strings=stop_strings,
                        seed=seed,
                        cancel_event=ev,
                        structured_chat=structured_chat,
                        starts_in_thinking=starts_in_thinking,
                        parse_tools=parse_tools,
                        param_types_by_tool=param_types_by_tool,
                        declared_tools=declared_tools,
                        constraint=constraint,
                        checkpoint_offsets=checkpoint_offsets,
                        thinking_budget_tokens=thinking_budget_tokens,
                        answer_room_tokens=answer_room_tokens,
                    ):
                        loop.call_soon_threadsafe(queue.put_nowait, delta)
                except BaseException as exc:  # pragma: no cover - propagated to caller
                    loop.call_soon_threadsafe(queue.put_nowait, exc)
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            fut = loop.run_in_executor(self._executor, _producer)
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    yield item
            finally:
                ev.set()
                try:
                    await asyncio.shield(fut)
                finally:
                    if self._active_cancel_event is ev:
                        self._active_cancel_event = None


# ==============================================================================
# Multi-Model LRU Hot-Swap Registry (`max_loaded_models=1`)
# ==============================================================================


@dataclass
class _RegisteredModelSpec:
    model_id: str
    loader_fn: Callable[[], Any]
    engine_kwargs: Dict[str, Any] = field(default_factory=dict)
    aliases: Tuple[str, ...] = ()
    created_ts: int = field(default_factory=lambda: int(time.time()))


class ModelRegistry:
    """Thread-safe LRU registry supporting on-demand model hot-swap (default `max_loaded_models=1`)."""

    def __init__(
        self,
        models: Optional[Mapping[str, Tuple[Callable[[], Any], Dict[str, Any]]]] = None,
        *,
        max_loaded_models: int = 1,
        default_model: Optional[str] = None,
    ) -> None:
        self.max_loaded_models = max(1, int(max_loaded_models))
        self._lock = threading.RLock()
        self._specs: Dict[str, _RegisteredModelSpec] = {}
        self._aliases: Dict[str, str] = {}
        self._loaded: "OrderedDict[str, CoastlineEngine]" = OrderedDict()
        self._default_model: Optional[str] = default_model

        if models:
            for mid, entry in models.items():
                loader_fn, eng_kwargs = entry
                self.register(mid, loader_fn, engine_kwargs=eng_kwargs)

    def register(
        self,
        model_id: str,
        loader_fn: Callable[[], Any],
        engine_kwargs: Optional[Dict[str, Any]] = None,
        *,
        aliases: Sequence[str] = (),
        preloaded_engine: Optional[CoastlineEngine] = None,
    ) -> None:
        """Register a model ID/aliases with its loader callable and optional preloaded engine."""
        mid = str(model_id).strip()
        if not mid:
            raise ValueError("model_id must be non-empty")
        alias_tuple = tuple(str(a).strip() for a in aliases if str(a).strip())
        with self._lock:
            created_ts = (
                int(preloaded_engine.created_ts)
                if preloaded_engine is not None
                else int(time.time())
            )
            self._specs[mid] = _RegisteredModelSpec(
                model_id=mid,
                loader_fn=loader_fn,
                engine_kwargs=dict(engine_kwargs or {}),
                aliases=alias_tuple,
                created_ts=created_ts,
            )
            self._aliases[mid.lower()] = mid
            short = mid.split("/")[-1].lower()
            if short and short not in self._aliases:
                self._aliases[short] = mid
            for al in alias_tuple:
                self._aliases[al.lower()] = mid
            if self._default_model is None:
                self._default_model = mid
            if preloaded_engine is not None:
                while len(self._loaded) >= self.max_loaded_models and mid not in self._loaded:
                    _, victim = self._loaded.popitem(last=False)
                    victim.close()
                self._loaded[mid] = preloaded_engine
                self._loaded.move_to_end(mid)

    def list_models(self) -> List[str]:
        with self._lock:
            return list(self._specs.keys())

    def loaded_models(self) -> List[str]:
        with self._lock:
            return list(self._loaded.keys())

    def active_engine(self) -> Optional[CoastlineEngine]:
        with self._lock:
            if not self._loaded:
                return None
            return next(reversed(self._loaded.values()))

    @staticmethod
    def _extract_context_length(
        eng: Optional[CoastlineEngine],
        spec: _RegisteredModelSpec,
    ) -> int:
        if eng is not None:
            cfg = getattr(eng.model, "config", None)
            if cfg is not None:
                for attr in ("max_position_embeddings", "max_seq_len", "context_length", "seq_length"):
                    val = getattr(cfg, attr, None)
                    if isinstance(val, int) and val > 0:
                        return int(val)
            tok_max = getattr(eng.tokenizer, "model_max_length", None)
            if isinstance(tok_max, int) and 0 < tok_max < 10_000_000:
                return int(tok_max)
        for key in ("context_length", "max_model_len", "context_window"):
            val = spec.engine_kwargs.get(key)
            if isinstance(val, int) and val > 0:
                return int(val)
        low = spec.model_id.lower()
        if "qwen4" in low or (eng is not None and eng.is_qwen4):
            return 262_144
        return 131_072

    def _build_model_record_locked(self, spec: _RegisteredModelSpec) -> Dict[str, Any]:
        eng = self._loaded.get(spec.model_id)
        ctx_len = self._extract_context_length(eng, spec)
        return {
            "id": spec.model_id,
            "object": "model",
            "created": spec.created_ts,
            "owned_by": "inductive.ml",
            "loaded": eng is not None,
            "context_length": ctx_len,
            "max_model_len": ctx_len,
            "context_window": ctx_len,
        }

    def list_model_records(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [self._build_model_record_locked(spec) for spec in self._specs.values()]

    def get_model_record(self, requested_id: str) -> Optional[Dict[str, Any]]:
        """Look up a registered model by exact ID, stripped trailing `/`, or single `org/model` basename."""
        req = str(requested_id or "").strip().strip("/")
        if not req:
            return None
        with self._lock:
            if req in self._specs:
                return self._build_model_record_locked(self._specs[req])
            # Single-segment alias or exact basename match
            if "/" not in req:
                canon = self._aliases.get(req.lower())
                if canon is not None and canon in self._specs:
                    return self._build_model_record_locked(self._specs[canon])
                for spec in self._specs.values():
                    if spec.model_id.split("/")[-1] == req:
                        return self._build_model_record_locked(spec)
                return None
            # Single `org/model` basename match (reject deep multi-slash paths like `a/b/c/model`)
            parts = req.split("/")
            if len(parts) == 2 and parts[0] and parts[1]:
                basename = parts[1]
                for spec in self._specs.values():
                    if spec.model_id == basename or spec.model_id.split("/")[-1] == basename:
                        return self._build_model_record_locked(spec)
            return None

    def resolve_model_id(self, requested_model: Optional[str]) -> str:
        with self._lock:
            if not self._specs:
                raise KeyError("No models registered in ModelRegistry")
            if requested_model is None or not str(requested_model).strip():
                if self._loaded:
                    return next(reversed(self._loaded.keys()))
                return self._default_model or next(iter(self._specs.keys()))
            req = str(requested_model).strip()
            if req in self._specs:
                return req
            canon = self._aliases.get(req.lower())
            if canon is not None:
                return canon
            # Single-model servers accept any client-supplied model name (e.g. Claude Code / OpenAI SDKs).
            if len(self._specs) == 1:
                return next(iter(self._specs.keys()))
            raise KeyError(
                f"Model '{req}' is not registered. Available models: {', '.join(self._specs.keys())}"
            )

    def _load_spec(self, spec: _RegisteredModelSpec) -> CoastlineEngine:
        kw = dict(spec.engine_kwargs)
        warmup = bool(kw.pop("warmup", True))
        kw.setdefault("model_id", spec.model_id)

        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="coastline-metal")

        def _init() -> CoastlineEngine:
            loaded = spec.loader_fn()
            if isinstance(loaded, CoastlineEngine):
                return loaded
            model, drafter, tokenizer, eos_ids = loaded
            if hasattr(model, "state"):
                mx.eval(model.state)
            _materialize_all_arrays(model)
            if drafter is not None:
                if hasattr(drafter, "state"):
                    mx.eval(drafter.state)
                _materialize_all_arrays(drafter)
            mx.synchronize()
            eng = CoastlineEngine(
                model,
                tokenizer,
                eos_ids,
                drafter=drafter,
                _executor=executor,
                **kw,
            )
            if warmup:
                eng._warmup_on_worker()
            return eng

        try:
            eng = executor.submit(_init).result()
        except Exception:
            executor.shutdown(wait=False)
            raise
        if getattr(eng, "_executor", None) is not executor:
            executor.shutdown(wait=False)
        return eng

    def get_engine(self, requested_model: Optional[str] = None) -> CoastlineEngine:
        """Return loaded engine for `requested_model`, evicting LRU models when swapping."""
        target_id = self.resolve_model_id(requested_model)
        with self._lock:
            existing = self._loaded.get(target_id)
            if existing is not None:
                self._loaded.move_to_end(target_id)
                return existing

            while len(self._loaded) >= self.max_loaded_models:
                evict_id, victim = self._loaded.popitem(last=False)
                print(f"[Coastline Registry] Evicting model '{evict_id}' to load '{target_id}'", flush=True)
                victim.close()

            spec = self._specs[target_id]
            print(f"[Coastline Registry] Loading model '{target_id}'...", flush=True)
            eng = self._load_spec(spec)
            self._loaded[target_id] = eng
            self._loaded.move_to_end(target_id)
            return eng

    async def aget_engine(self, requested_model: Optional[str] = None) -> CoastlineEngine:
        """Async wrapper around `get_engine` that drains GPU locks before off-loop hot-swap."""
        target_id = self.resolve_model_id(requested_model)
        with self._lock:
            existing = self._loaded.get(target_id)
            if existing is not None:
                self._loaded.move_to_end(target_id)
                return existing
            victims: List[CoastlineEngine] = []
            if len(self._loaded) >= self.max_loaded_models:
                n_evict = len(self._loaded) - self.max_loaded_models + 1
                for mid, eng in list(self._loaded.items())[:n_evict]:
                    if mid != target_id:
                        victims.append(eng)

        for victim in victims:
            lock = getattr(victim, "_gpu_lock", None)
            if lock is not None:
                async with lock:
                    pass
        return await asyncio.to_thread(self.get_engine, target_id)

    def cancel_active(self) -> bool:
        with self._lock:
            engines = list(self._loaded.values())
        any_cancelled = False
        for eng in engines:
            if eng.cancel_active():
                any_cancelled = True
        return any_cancelled

    def clear_caches(self) -> Dict[str, Any]:
        with self._lock:
            engines = list(self._loaded.values())
        total_cleared = 0
        total_remaining = 0
        for eng in engines:
            res = eng.clear_caches()
            total_cleared += int(res.get("cleared_slots", 0))
            total_remaining += int(res.get("remaining_slots", 0))
        if not engines and hasattr(mx, "clear_cache"):
            mx.clear_cache()
        return {
            "status": "ok",
            "cleared_slots": total_cleared,
            "remaining_slots": total_remaining,
            "active_memory_gb": round(_get_active_memory_gb(), 3),
            "cache_memory_gb": round(_get_cache_memory_gb(), 3),
        }

    def close_all(self) -> None:
        with self._lock:
            engines = list(self._loaded.values())
            self._loaded.clear()
        for eng in engines:
            eng.close()


# ==============================================================================
# Anthropic Messages API Conversion Helpers & SSE Keep-Alive Wrapper
# ==============================================================================


def _anthropic_blocks_to_text(content: Any, *, joiner: str = "") -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for blk in content:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, Mapping):
                btype = str(blk.get("type") or "").strip().lower()
                if btype in ("", "text"):
                    txt = blk.get("text")
                    if txt is not None:
                        parts.append(str(txt))
                elif btype == "tool_reference" or blk.get("tool_name") is not None:
                    tname = blk.get("tool_name") or blk.get("name")
                    if tname:
                        parts.append(f"Loaded tool: {tname}")
        return joiner.join(parts)
    return str(content)


def _anthropic_to_chat_messages(
    system: Optional[Union[str, List[Dict[str, Any]]]],
    messages: Sequence[Mapping[str, Any]],
) -> List[ChatMessage]:
    """Convert Anthropic `system` + `messages` (including `thinking`, `tool_use`, `tool_result`, `tool_reference`) to `ChatMessage`s."""
    out: List[ChatMessage] = []
    if system is not None:
        sys_txt = _anthropic_blocks_to_text(system)
        if sys_txt:
            out.append(ChatMessage(role="system", content=sys_txt))

    for m in messages:
        if not isinstance(m, Mapping):
            raise HTTPException(status_code=400, detail="Each message must be a JSON object")
        role = str(m.get("role") or "").strip().lower()
        if role not in _VALID_ANTHROPIC_ROLES:
            raise HTTPException(status_code=400, detail=f"Unsupported Anthropic role: '{m.get('role')}'")
        content = m.get("content")
        if isinstance(content, str) or content is None:
            out.append(ChatMessage(role=role, content=content or ""))
            continue
        if not isinstance(content, list):
            out.append(ChatMessage(role=role, content=str(content)))
            continue

        if role == "assistant":
            text_parts: List[str] = []
            think_parts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []
            for idx, blk in enumerate(content):
                if isinstance(blk, str):
                    text_parts.append(blk)
                    continue
                if not isinstance(blk, Mapping):
                    continue
                btype = str(blk.get("type", "")).strip().lower()
                if btype == "text":
                    text_parts.append(str(blk.get("text", "")))
                elif btype == "thinking":
                    think_parts.append(str(blk.get("thinking", "")))
                elif btype == "tool_use":
                    tc_id = str(blk.get("id") or f"toolu_{idx}")
                    tc_name = str(blk.get("name") or "")
                    tc_input = blk.get("input")
                    args_str = (
                        tc_input
                        if isinstance(tc_input, str)
                        else json.dumps(tc_input if tc_input is not None else {}, ensure_ascii=False)
                    )
                    tool_calls.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {"name": tc_name, "arguments": args_str},
                        }
                    )
            out.append(
                ChatMessage(
                    role="assistant",
                    content="".join(text_parts),
                    reasoning_content="".join(think_parts) or None,
                    tool_calls=tool_calls or None,
                )
            )
        else:
            # Anthropic puts `tool_result` blocks inside `role: "user"` messages.
            user_text_parts: List[str] = []
            emitted_tool = False
            for blk in content:
                if isinstance(blk, str):
                    user_text_parts.append(blk)
                    continue
                if not isinstance(blk, Mapping):
                    continue
                btype = str(blk.get("type", "")).strip().lower()
                if btype == "tool_result":
                    tool_use_id = str(blk.get("tool_use_id") or "")
                    res_txt = _anthropic_blocks_to_text(blk.get("content"), joiner="\n")
                    out.append(
                        ChatMessage(
                            role="tool",
                            tool_call_id=tool_use_id or None,
                            content=res_txt,
                        )
                    )
                    emitted_tool = True
                elif btype == "text":
                    user_text_parts.append(str(blk.get("text", "")))
            if user_text_parts or not emitted_tool:
                out.append(ChatMessage(role=role, content="".join(user_text_parts)))
    return out


def _parse_anthropic_thinking(
    thinking: Optional[Mapping[str, Any]],
    output_config: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[bool], Optional[str], Optional[int]]:
    """Resolve Anthropic `(enable_thinking, reasoning_effort, budget_tokens)` from `thinking` and `output_config`.

    Matches `oxil` `anthropic.rs`:
      - `thinking: {"type": "enabled", "budget_tokens": 0}` -> DISABLES thinking (`(False, "off", None)`).
      - `output_config: {"effort": "low"|"medium"|"high"|"max"|"off"}` controls adaptive reasoning effort.
    """
    explicit_effort: Optional[str] = None
    if isinstance(output_config, Mapping):
        explicit_effort = _normalize_effort_label(output_config.get("effort"))

    if not thinking:
        if explicit_effort is not None:
            if explicit_effort in ("off", "none", "disabled", "0", "false"):
                return False, "off", None
            return True, explicit_effort, None
        return None, None, None

    t_type = str(thinking.get("type") or "").strip().lower()
    raw_bt = thinking.get("budget_tokens")
    if (isinstance(raw_bt, int) and not isinstance(raw_bt, bool) and raw_bt == 0) or (
        t_type not in ("enabled", "adaptive")
    ):
        return False, "off", None

    budget = (
        int(raw_bt)
        if isinstance(raw_bt, int) and not isinstance(raw_bt, bool) and raw_bt > 0
        else None
    )
    if explicit_effort is not None and explicit_effort not in ("off", "none", "disabled", "0", "false"):
        eff = explicit_effort
    elif budget is not None and 1 <= budget <= 2048:
        eff = "low"
    elif budget is not None and budget > 16384:
        eff = "xhigh"
    else:
        eff = "high"
    return True, eff, budget


def _map_anthropic_stop_reason(
    finish_reason: Optional[str],
    matched_stop_sequence: Optional[str],
) -> Tuple[str, Optional[str]]:
    if matched_stop_sequence is not None:
        return "stop_sequence", matched_stop_sequence
    if finish_reason == "tool_calls":
        return "tool_use", None
    if finish_reason == "length":
        return "max_tokens", None
    return "end_turn", None


async def _iter_sse_with_keepalive(
    aiter: AsyncGenerator[GenerationDelta, None],
    request: Request,
    cancel_event: threading.Event,
    keepalive_interval: float,
) -> AsyncGenerator[Optional[GenerationDelta], None]:
    """Yield `GenerationDelta` or `None` (keep-alive tick); aborts prefill/decode on disconnect."""
    next_task: Optional[asyncio.Task[GenerationDelta]] = None
    interval = max(0.01, float(keepalive_interval))
    try:
        while True:
            if next_task is None:
                next_task = asyncio.ensure_future(aiter.__anext__())
            done, _ = await asyncio.wait({next_task}, timeout=interval)
            if next_task in done:
                task = next_task
                next_task = None
                try:
                    delta = task.result()
                except StopAsyncIteration:
                    break
                yield delta
            else:
                if await request.is_disconnected():
                    cancel_event.set()
                    break
                yield None
    finally:
        cancel_event.set()
        if next_task is not None:
            if not next_task.done():
                next_task.cancel()
            try:
                await next_task
            except (StopAsyncIteration, asyncio.CancelledError):
                pass
            except Exception:
                pass
        try:
            await aiter.aclose()
        except Exception:
            pass


def _engine_mode_header(eng: CoastlineEngine) -> str:
    if eng.is_dflash:
        return "dflash"
    if eng.is_dspark:
        return "dspark"
    if eng.drafter is not None:
        return "mtp"
    return "plain"


# ==============================================================================
# FastAPI Application Factory
# ==============================================================================


def create_app(
    engine_or_registry: Union[CoastlineEngine, ModelRegistry],
    *,
    api_key: Optional[str] = None,
    allowed_hosts: Optional[Sequence[str]] = None,
    cors_origins: Optional[Sequence[str]] = None,
    sse_keepalive_interval: float = 1.0,
) -> FastAPI:
    """Create the OpenAI & Anthropic-compatible FastAPI app bound to `engine_or_registry`."""
    if isinstance(engine_or_registry, ModelRegistry):
        registry = engine_or_registry
    else:
        registry = ModelRegistry(max_loaded_models=1, default_model=engine_or_registry.model_id)
        registry.register(
            engine_or_registry.model_id,
            lambda _e=engine_or_registry: _e,
            preloaded_engine=engine_or_registry,
        )

    # Resolve security settings
    eff_api_key = (
        (os.environ.get("COASTLINE_API_KEY") or "").strip() or None
        if api_key is None
        else (str(api_key).strip() or None)
    )

    host_set: Set[str] = set(DEFAULT_ALLOWED_HOSTS)
    env_hosts = os.environ.get("COASTLINE_ALLOWED_HOSTS", "")
    for raw_h in env_hosts.split(","):
        hn = _extract_hostname(raw_h)
        if hn:
            host_set.add(hn)
    if allowed_hosts:
        for raw_h in allowed_hosts:
            hn = _extract_hostname(str(raw_h))
            if hn and hn not in ("0.0.0.0", "::"):
                host_set.add(hn)
    allow_all_hosts = "*" in host_set

    eff_cors_origins: List[str] = list(DEFAULT_CORS_ORIGINS)
    env_cors = os.environ.get("COASTLINE_CORS_ORIGINS", "")
    for raw_o in env_cors.split(","):
        orig = raw_o.strip()
        if orig and orig not in eff_cors_origins:
            eff_cors_origins.append(orig)
    if cors_origins:
        for raw_o in cors_origins:
            orig = str(raw_o).strip()
            if orig and orig not in eff_cors_origins:
                eff_cors_origins.append(orig)

    cpu_preramp: CPUPreramp = get_shared_cpu_preramp()

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            cpu_preramp.shutdown()

    app = FastAPI(
        title="Coastline MLX Server",
        version="0.3.4",
        description="OpenAI & Anthropic-compatible Apple Silicon MLX inference server by inductive.ml",
        lifespan=_lifespan,
    )
    app.state.cpu_preramp = cpu_preramp

    # Middleware order (Starlette executes LIFO: Host check -> CORS -> API key auth -> route).
    if eff_api_key is not None:

        @app.middleware("http")
        async def api_key_auth_middleware(request: Request, call_next: Callable[[Request], Any]):
            if request.url.path == "/health" or request.method.upper() == "OPTIONS":
                return await call_next(request)
            presented: Optional[str] = None
            auth_hdr = request.headers.get("authorization")
            if auth_hdr and auth_hdr.lower().startswith("bearer "):
                presented = auth_hdr[7:].strip()
            else:
                x_key = request.headers.get("x-api-key")
                if x_key is not None:
                    presented = x_key.strip()
            if not presented or not hmac.compare_digest(presented, eff_api_key):
                return JSONResponse(
                    status_code=401,
                    content={
                        "error": {
                            "message": "Unauthorized: invalid or missing API key",
                            "type": "authentication_error",
                        }
                    },
                    headers={"WWW-Authenticate": "Bearer"},
                )
            return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=eff_cors_origins,
        allow_origin_regex=DEFAULT_CORS_ORIGIN_REGEX,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "Retry-After",
            "X-Coastline-TPS",
            "X-Coastline-Mode",
            "X-Coastline-Thinking-Forced-Close",
        ],
    )

    if not allow_all_hosts:

        @app.middleware("http")
        async def host_validation_middleware(request: Request, call_next: Callable[[Request], Any]):
            host_hdr = request.headers.get("host")
            if host_hdr:
                hostname = _extract_hostname(host_hdr)
                if hostname not in host_set:
                    return JSONResponse(
                        status_code=403,
                        content={
                            "type": "error",
                            "error": {
                                "type": "invalid_request_error",
                                "message": f"Forbidden: disallowed Host header '{host_hdr}'",
                                "param": None,
                                "code": "forbidden_host",
                            },
                        },
                    )
            return await call_next(request)

    def _error_envelope(
        status_code: int,
        message: str,
        *,
        error_type: str,
        code: str,
        param: Optional[str] = None,
        headers: Optional[Mapping[str, str]] = None,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status_code,
            content={
                "type": "error",
                "error": {
                    "type": error_type,
                    "message": str(message),
                    "param": param,
                    "code": code,
                },
            },
            headers=dict(headers) if headers else None,
        )

    @app.exception_handler(ConstraintValidationError)
    async def _constraint_validation_handler(_request: Request, exc: ConstraintValidationError):
        return _error_envelope(
            400,
            str(exc),
            error_type="invalid_request_error",
            code="invalid_request",
            param=getattr(exc, "param", None),
        )

    @app.exception_handler(MidPrefillMemoryPressureError)
    async def _mid_prefill_memory_pressure_handler(
        _request: Request, exc: MidPrefillMemoryPressureError
    ):
        retry_after = getattr(exc, "retry_after_secs", 2)
        return _error_envelope(
            503,
            str(exc),
            error_type="overloaded_error",
            code="overloaded",
            headers={"Retry-After": str(retry_after)},
        )

    @app.exception_handler(MemoryPressureError)
    async def _memory_pressure_handler(_request: Request, exc: MemoryPressureError):
        return _error_envelope(
            503,
            str(exc),
            error_type="overloaded_error",
            code="overloaded",
            headers={"Retry-After": str(exc.retry_after_secs)},
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(_request: Request, exc: RequestValidationError):
        errs = exc.errors()
        if errs:
            first = errs[0]
            loc = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
            msg = str(first.get("msg", "Invalid request payload"))
            param = loc or None
            full_msg = f"{loc}: {msg}" if loc else msg
        else:
            param = None
            full_msg = "Invalid request payload"
        return _error_envelope(
            400,
            full_msg,
            error_type="invalid_request_error",
            code="invalid_request",
            param=param,
        )

    @app.exception_handler(HTTPException)
    async def _http_exception_handler(_request: Request, exc: HTTPException):
        status = int(exc.status_code)
        detail = exc.detail
        if isinstance(detail, Mapping) and "error" in detail:
            return JSONResponse(status_code=status, content=dict(detail), headers=exc.headers)
        msg = str(detail) if detail is not None else f"HTTP {status}"
        if status == 404:
            etype, code = "not_found_error", "model_not_found"
        elif status == 400:
            etype, code = "invalid_request_error", "invalid_request"
        elif status == 401:
            etype, code = "authentication_error", "unauthorized"
        elif status == 403:
            etype, code = "permission_error", "forbidden"
        elif status == 503:
            etype, code = "overloaded_error", "overloaded"
        else:
            etype, code = "api_error", "api_error"
        return _error_envelope(status, msg, error_type=etype, code=code, headers=exc.headers)

    async def _resolve_engine(requested_model: Optional[str]) -> CoastlineEngine:
        try:
            return await registry.aget_engine(requested_model)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        eng = registry.active_engine()
        mem_mgr = eng._get_memory_manager() if eng is not None else MemoryPressureManager()
        mem_tel = mem_mgr.telemetry()
        pressure_label = str(mem_tel["pressure"])
        payload: Dict[str, Any] = {
            "status": "degraded" if pressure_label == MemoryPressureLevel.HARD.value else "ok",
            "model": eng.model_id if eng is not None else (registry.list_models()[0] if registry.list_models() else None),
            "mtp_enabled": (eng.drafter is not None) if eng is not None else False,
            "dflash_enabled": eng.is_dflash if eng is not None else False,
            "dspark_enabled": eng.is_dspark if eng is not None else False,
            "rad1_enabled": eng.enable_rad1 if eng is not None else False,
            "kv_quant": getattr(eng.model, "kv_quant", "bf16") if eng is not None else "bf16",
            "active_memory_gb": round(_get_active_memory_gb(), 3),
            "peak_memory_gb": round(_get_peak_memory_gb(), 3),
            "phys_footprint_bytes": mem_tel["phys_footprint_bytes"],
            "gpu_active_bytes": mem_tel["gpu_active_bytes"],
            "memory_ceiling_bytes": mem_tel["ceiling_bytes"],
            "memory_pressure": pressure_label,
            "memory": mem_tel,
            "loaded_models": registry.loaded_models(),
            "registered_models": registry.list_models(),
        }
        if eng is not None and eng._session_pool is not None:
            payload["session_cache"] = eng._session_pool.stats()
        return payload

    @app.get("/v1/models")
    async def list_models() -> Dict[str, Any]:
        return {
            "object": "list",
            "data": registry.list_model_records(),
        }

    @app.get("/v1/models/{model_id:path}")
    async def get_model(model_id: str):
        rec = registry.get_model_record(model_id)
        if rec is None:
            requested = str(model_id or "").strip().strip("/")
            return _error_envelope(
                404,
                f"Model '{requested}' not found",
                error_type="not_found_error",
                code="model_not_found",
                param="model",
            )
        return JSONResponse(content=rec)

    @app.post("/v1/cancel")
    async def cancel_generation() -> Dict[str, Any]:
        """Cooperatively abort any active prefill or decode generation."""
        cancelled = registry.cancel_active()
        return {
            "status": "cancelling" if cancelled else "idle",
            "cancelled": bool(cancelled),
        }

    @app.post("/v1/cache/clear")
    async def clear_cache_endpoint() -> Dict[str, Any]:
        """Evict idle HotSessionPool slots and clear MLX Metal allocator buffer cache."""
        return registry.clear_caches()

    @app.get("/v1/telemetry")
    async def telemetry_endpoint() -> Dict[str, Any]:
        """Return live Metal RAM, HotSessionPool, WarmDiskCache, and macOS VM telemetry."""
        eng = registry.active_engine()
        active_gb = round(_get_active_memory_gb(), 3)
        peak_gb = round(_get_peak_memory_gb(), 3)
        cache_gb = round(_get_cache_memory_gb(), 3)
        session_stats = (
            eng._session_pool.stats()
            if (eng is not None and eng._session_pool is not None)
            else None
        )
        disk_stats = (
            eng._disk_cache.stats()
            if (eng is not None and eng._disk_cache is not None)
            else None
        )
        prefix_stats = (
            eng.prefix_cache_stats()
            if eng is not None
            else {
                "prefix_cache_hits": 0,
                "prefix_cache_misses": 0,
                "prefix_tokens_saved": 0,
                "prefix_ram_hits": 0,
                "prefix_ssd_hits": 0,
                "hit_rate": 0.0,
            }
        )
        mem_tel = eng._get_memory_manager().telemetry() if eng is not None else MemoryPressureManager().telemetry()
        tok_cache_stats = eng._get_token_cache().stats() if eng is not None else None
        macos_stats = get_macos_memory_stats()
        return {
            "status": "degraded" if mem_tel["pressure"] == MemoryPressureLevel.HARD.value else "ok",
            "model": eng.model_id if eng is not None else None,
            "loaded_models": registry.loaded_models(),
            "registered_models": registry.list_models(),
            "active_memory_gb": active_gb,
            "peak_memory_gb": peak_gb,
            "cache_memory_gb": cache_gb,
            "memory_pressure": mem_tel["pressure"],
            "memory": mem_tel,
            "prefix_cache_hits": prefix_stats["prefix_cache_hits"],
            "prefix_cache_misses": prefix_stats["prefix_cache_misses"],
            "prefix_tokens_saved": prefix_stats["prefix_tokens_saved"],
            "prefix_ram_hits": prefix_stats["prefix_ram_hits"],
            "prefix_ssd_hits": prefix_stats["prefix_ssd_hits"],
            "prefix_cache": prefix_stats,
            "metal": {
                "active_memory_gb": active_gb,
                "peak_memory_gb": peak_gb,
                "cache_memory_gb": cache_gb,
                "max_cache_gb": eng.max_cache_gb if eng is not None else None,
            },
            "session_cache": session_stats,
            "disk_cache": disk_stats,
            "turn_token_cache": tok_cache_stats,
            "macos": macos_stats,
        }

    @app.post("/v1/prefill")
    async def prefill_endpoint(req: PrefillRequest):
        """Zero-Wait prefill endpoint: warms HotSessionPool + SSD cache before client submits."""
        cpu_preramp.notify_work_start()
        eng = await _resolve_engine(req.model)
        await eng.check_memory_admission()
        if req.messages:
            _validate_openai_messages(req.messages)
            tools_disabled = _is_tool_choice_none(req.tool_choice)
            eff_tools = None if tools_disabled else normalize_tool_schemas(req.tools)
            prompt_text = eng.format_chat_prompt(
                req.messages,
                tools=eff_tools,
                tool_choice="none" if tools_disabled else req.tool_choice,
                enable_thinking=req.enable_thinking,
                reasoning_effort=req.reasoning_effort,
                preserve_thinking=req.preserve_thinking,
                chat_template_kwargs=req.chat_template_kwargs,
                reasoning=req.reasoning,
                thinking=req.thinking,
                extra_body=req.extra_body,
            )
            prompt_ids = eng.encode_prompt(prompt_text)
            checkpoint_offsets = eng.compute_checkpoint_offsets(
                prompt_ids,
                messages=req.messages,
                tools=eff_tools,
                tool_choice="none" if tools_disabled else req.tool_choice,
                enable_thinking=req.enable_thinking,
                reasoning_effort=req.reasoning_effort,
                preserve_thinking=req.preserve_thinking,
                chat_template_kwargs=req.chat_template_kwargs,
                reasoning=req.reasoning,
                thinking=req.thinking,
                extra_body=req.extra_body,
            )
        elif req.prompt is not None:
            prompt_text = req.prompt[0] if isinstance(req.prompt, list) else req.prompt
            if not prompt_text:
                raise HTTPException(status_code=400, detail="prompt must be non-empty")
            prompt_ids = eng.encode_prompt(prompt_text)
            checkpoint_offsets = eng.compute_checkpoint_offsets(prompt_ids)
        else:
            raise HTTPException(status_code=400, detail="Either messages or prompt must be provided")

        res = await eng.prefill_prefix(
            prompt_ids,
            complete=bool(req.complete),
            checkpoint_offsets=checkpoint_offsets,
        )
        return JSONResponse(content=res)

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, request: Request):
        _validate_openai_messages(req.messages)
        # Validate structured output / forced tool_choice constraints upfront BEFORE queueing/prefill.
        constraint = resolve_openai_constraint(
            req.response_format,
            req.tool_choice,
            req.tools,
            parallel_tool_calls=req.parallel_tool_calls,
        )
        cpu_preramp.notify_work_start()

        eng = await _resolve_engine(req.model)
        await eng.check_memory_admission()
        eff_tools = None if constraint.strip_tools else normalize_tool_schemas(req.tools)
        parse_tools = bool(eff_tools)
        param_types_by_tool = extract_tool_param_types(eff_tools) if parse_tools else None
        prompt_tool_choice = "none" if constraint.strip_tools else req.tool_choice

        eff_enable_thinking, eff_reasoning_effort, resolved_budget = req.resolve_reasoning_controls()
        eff_preserve_thinking = req.resolve_preserve_thinking()
        eff_thinking_budget = (
            req.thinking_budget_tokens
            if req.thinking_budget_tokens is not None
            else resolved_budget
        )

        prompt_text = eng.format_chat_prompt(
            req.messages,
            tools=eff_tools,
            tool_choice=prompt_tool_choice,
            enable_thinking=eff_enable_thinking,
            reasoning_effort=eff_reasoning_effort,
            preserve_thinking=eff_preserve_thinking,
            chat_template_kwargs=req.chat_template_kwargs,
            reasoning=req.reasoning,
            thinking=req.thinking,
            extra_body=req.extra_body,
        )
        starts_in_thinking = prompt_text.rstrip(" \t\r\n").endswith("<think>")
        prompt_ids = eng.encode_prompt(prompt_text)
        checkpoint_offsets = eng.compute_checkpoint_offsets(
            prompt_ids,
            messages=req.messages,
            tools=eff_tools,
            tool_choice=prompt_tool_choice,
            enable_thinking=eff_enable_thinking,
            reasoning_effort=eff_reasoning_effort,
            preserve_thinking=eff_preserve_thinking,
            chat_template_kwargs=req.chat_template_kwargs,
            reasoning=req.reasoning,
            thinking=req.thinking,
            extra_body=req.extra_body,
        )
        max_tokens = (
            req.max_completion_tokens
            if req.max_completion_tokens is not None
            else (req.max_tokens if req.max_tokens is not None else eng.default_max_tokens)
        )
        eff_min_p = 0.0 if req.min_p is None else float(req.min_p)
        stop_strings = _normalize_stop_list(req.stop)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model_name = req.model or eng.model_id
        budget_active = (
            eff_thinking_budget is not None
            or req.answer_room_tokens is not None
            or eng.default_thinking_budget is not None
        )

        if not req.stream:
            res = await eng.generate_chat_complete(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                min_p=eff_min_p,
                presence_penalty=req.presence_penalty,
                stop_strings=stop_strings,
                seed=req.seed,
                starts_in_thinking=starts_in_thinking,
                parse_tools=parse_tools,
                param_types_by_tool=param_types_by_tool,
                declared_tools=eff_tools,
                constraint=constraint if constraint.is_active else None,
                checkpoint_offsets=checkpoint_offsets,
                thinking_budget_tokens=eff_thinking_budget,
                answer_room_tokens=req.answer_room_tokens,
            )
            msg_out: Dict[str, Any] = {
                "role": "assistant",
                "content": None if (not res.content and res.tool_calls) else res.content,
            }
            if res.reasoning:
                msg_out["reasoning_content"] = res.reasoning
            if res.tool_calls:
                msg_out["tool_calls"] = [tc.to_openai_dict() for tc in res.tool_calls]
            usage_out: Dict[str, Any] = {
                "prompt_tokens": int(res.prompt_tokens),
                "completion_tokens": int(res.completion_tokens),
                "total_tokens": int(res.prompt_tokens) + int(res.completion_tokens),
                "prompt_tokens_details": {"cached_tokens": int(res.cached_tokens)},
            }
            if budget_active or res.thinking_budget_forced_close:
                usage_out["thinking_budget_forced_close"] = bool(res.thinking_budget_forced_close)
            payload: Dict[str, Any] = {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": msg_out,
                        "finish_reason": res.finish_reason,
                    }
                ],
                "usage": usage_out,
            }
            if budget_active or res.thinking_budget_forced_close:
                payload["thinking_budget_forced_close"] = bool(res.thinking_budget_forced_close)
            headers = {"X-Coastline-TPS": f"{res.generation_tps:.2f}"}
            if res.thinking_budget_forced_close:
                headers["X-Coastline-Thinking-Forced-Close"] = "true"
            return JSONResponse(content=payload, headers=headers)

        include_usage = bool(req.stream_options and req.stream_options.include_usage)

        async def _sse_chat() -> AsyncGenerator[str, None]:
            sent_role = False
            tc_index = 0
            last_p, last_c, last_cached = len(prompt_ids), 0, 0
            forced_close = False
            cancel_event = threading.Event()
            stream_aiter = eng.generate_stream(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                min_p=eff_min_p,
                presence_penalty=req.presence_penalty,
                stop_strings=stop_strings,
                seed=req.seed,
                structured_chat=True,
                starts_in_thinking=starts_in_thinking,
                parse_tools=parse_tools,
                param_types_by_tool=param_types_by_tool,
                declared_tools=eff_tools,
                constraint=constraint if constraint.is_active else None,
                checkpoint_offsets=checkpoint_offsets,
                thinking_budget_tokens=eff_thinking_budget,
                answer_room_tokens=req.answer_room_tokens,
                cancel_event=cancel_event,
            )
            try:
                async for delta in _iter_sse_with_keepalive(
                    stream_aiter, request, cancel_event, sse_keepalive_interval
                ):
                    if delta is None:
                        yield ": keep-alive\n\n"
                        continue
                    last_p = delta.prompt_tokens
                    last_c = delta.completion_tokens
                    last_cached = delta.cached_tokens
                    if delta.thinking_budget_forced_close:
                        forced_close = True
                    if not sent_role:
                        role_chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": ""},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(role_chunk)}\n\n"
                        sent_role = True

                    if delta.reasoning:
                        r_chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"reasoning_content": delta.reasoning},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(r_chunk)}\n\n"

                    if delta.text:
                        txt_chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": delta.text},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(txt_chunk)}\n\n"

                    for tc in delta.tool_calls:
                        tc_chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"tool_calls": [tc.to_openai_delta_dict(tc_index)]},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        tc_index += 1
                        yield f"data: {json.dumps(tc_chunk)}\n\n"

                    if delta.finish_reason is not None:
                        end_chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": delta.finish_reason,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(end_chunk)}\n\n"
            except (MidPrefillMemoryPressureError, MemoryPressureError) as exc:
                err_payload = {
                    "error": {
                        "type": "overloaded_error",
                        "code": "overloaded",
                        "message": str(exc),
                    }
                }
                yield f"data: {json.dumps(err_payload)}\n\n"
                yield "data: [DONE]\n\n"
                return

            if cancel_event.is_set() and await request.is_disconnected():
                return

            if include_usage:
                u_obj: Dict[str, Any] = {
                    "prompt_tokens": int(last_p),
                    "completion_tokens": int(last_c),
                    "total_tokens": int(last_p) + int(last_c),
                    "prompt_tokens_details": {"cached_tokens": int(last_cached)},
                }
                if budget_active or forced_close:
                    u_obj["thinking_budget_forced_close"] = bool(forced_close)
                usage_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": u_obj,
                }
                yield f"data: {json.dumps(usage_chunk)}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _sse_chat(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Coastline-Mode": _engine_mode_header(eng),
            },
        )

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, request: Request):
        prompt_text = req.prompt[0] if isinstance(req.prompt, list) else req.prompt
        if not prompt_text:
            raise HTTPException(status_code=400, detail="prompt must be non-empty")
        cpu_preramp.notify_work_start()

        eng = await _resolve_engine(req.model)
        await eng.check_memory_admission()
        prompt_ids = eng.encode_prompt(prompt_text)
        checkpoint_offsets = eng.compute_checkpoint_offsets(prompt_ids)
        stop_strings = _normalize_stop_list(req.stop)
        completion_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model_name = req.model or eng.model_id

        eff_min_p = 0.0 if req.min_p is None else float(req.min_p)
        if not req.stream:
            text, finish_reason, p_toks, cached_toks, c_toks, tps = await eng._generate_complete_details(
                prompt_ids,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                min_p=eff_min_p,
                presence_penalty=req.presence_penalty,
                stop_strings=stop_strings,
                seed=req.seed,
                checkpoint_offsets=checkpoint_offsets,
            )
            payload = {
                "id": completion_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "text": text,
                        "logprobs": None,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": int(p_toks),
                    "completion_tokens": int(c_toks),
                    "total_tokens": int(p_toks) + int(c_toks),
                    "prompt_tokens_details": {"cached_tokens": int(cached_toks)},
                },
            }
            return JSONResponse(
                content=payload,
                headers={"X-Coastline-TPS": f"{tps:.2f}"},
            )

        include_usage = bool(req.stream_options and req.stream_options.include_usage)

        async def _sse_text() -> AsyncGenerator[str, None]:
            last_p, last_c, last_cached = len(prompt_ids), 0, 0
            cancel_event = threading.Event()
            stream_aiter = eng.generate_stream(
                prompt_ids,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                min_p=eff_min_p,
                presence_penalty=req.presence_penalty,
                stop_strings=stop_strings,
                seed=req.seed,
                checkpoint_offsets=checkpoint_offsets,
                cancel_event=cancel_event,
            )
            try:
                async for delta in _iter_sse_with_keepalive(
                    stream_aiter, request, cancel_event, sse_keepalive_interval
                ):
                    if delta is None:
                        yield ": keep-alive\n\n"
                        continue
                    last_p = delta.prompt_tokens
                    last_c = delta.completion_tokens
                    last_cached = delta.cached_tokens
                    if delta.text or delta.finish_reason is not None:
                        chunk = {
                            "id": completion_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "text": delta.text,
                                    "logprobs": None,
                                    "finish_reason": delta.finish_reason,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
            except (MidPrefillMemoryPressureError, MemoryPressureError) as exc:
                err_payload = {
                    "error": {
                        "type": "overloaded_error",
                        "code": "overloaded",
                        "message": str(exc),
                    }
                }
                yield f"data: {json.dumps(err_payload)}\n\n"
                yield "data: [DONE]\n\n"
                return

            if cancel_event.is_set() and await request.is_disconnected():
                return

            if include_usage:
                usage_chunk = {
                    "id": completion_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": int(last_p),
                        "completion_tokens": int(last_c),
                        "total_tokens": int(last_p) + int(last_c),
                        "prompt_tokens_details": {"cached_tokens": int(last_cached)},
                    },
                }
                yield f"data: {json.dumps(usage_chunk)}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _sse_text(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Coastline-Mode": _engine_mode_header(eng),
            },
        )

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(req: AnthropicCountTokensRequest):
        """Anthropic-compatible token counting endpoint."""
        if not req.messages:
            raise HTTPException(status_code=400, detail="messages must be non-empty")
        constraint = resolve_anthropic_constraint(
            req.output_config,
            req.tool_choice,
            req.tools,
        )
        eng = await _resolve_engine(req.model)
        chat_msgs = _anthropic_to_chat_messages(req.system, req.messages)
        eff_tools = None if constraint.strip_tools else normalize_tool_schemas(req.tools)
        enable_thinking, reasoning_effort, _ = _parse_anthropic_thinking(
            req.thinking, req.output_config
        )
        eff_preserve = _resolve_preserve_thinking(
            preserve_thinking=req.preserve_thinking,
            extra_body=req.extra_body,
        )
        prompt_text = eng.format_chat_prompt(
            chat_msgs,
            tools=eff_tools,
            tool_choice="none" if constraint.strip_tools else None,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=eff_preserve,
        )
        prompt_ids = eng.encode_prompt(prompt_text)
        return JSONResponse(content={"input_tokens": len(prompt_ids)})

    @app.post("/v1/messages")
    async def anthropic_messages(req: AnthropicMessagesRequest, request: Request):
        """Anthropic `/v1/messages` endpoint (streaming & non-streaming, thinking & tool_use)."""
        if not req.messages:
            raise HTTPException(status_code=400, detail="messages must be non-empty")
        chat_msgs = _anthropic_to_chat_messages(req.system, req.messages)
        # Validate Anthropic output_config.format / tool_choice constraints upfront BEFORE queueing/prefill.
        constraint = resolve_anthropic_constraint(
            req.output_config,
            req.tool_choice,
            req.tools,
        )
        cpu_preramp.notify_work_start()

        eng = await _resolve_engine(req.model)
        await eng.check_memory_admission()
        eff_tools = None if constraint.strip_tools else normalize_tool_schemas(req.tools)
        parse_tools = bool(eff_tools)
        param_types_by_tool = extract_tool_param_types(eff_tools) if parse_tools else None
        enable_thinking, reasoning_effort, thinking_budget = _parse_anthropic_thinking(
            req.thinking, req.output_config
        )
        eff_preserve = _resolve_preserve_thinking(
            preserve_thinking=req.preserve_thinking,
            extra_body=req.extra_body,
        )

        prompt_text = eng.format_chat_prompt(
            chat_msgs,
            tools=eff_tools,
            tool_choice="none" if constraint.strip_tools else None,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=eff_preserve,
        )
        starts_in_thinking = prompt_text.rstrip(" \t\r\n").endswith("<think>")
        prompt_ids = eng.encode_prompt(prompt_text)
        checkpoint_offsets = eng.compute_checkpoint_offsets(
            prompt_ids,
            messages=chat_msgs,
            tools=eff_tools,
            tool_choice="none" if constraint.strip_tools else None,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=eff_preserve,
        )

        temperature = 0.0 if req.temperature is None else float(req.temperature)
        top_p = 0.95 if req.top_p is None else float(req.top_p)
        top_k = 20 if req.top_k is None else int(req.top_k)
        stop_strings = _normalize_stop_list(req.stop_sequences)
        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        model_name = req.model or eng.model_id

        if not req.stream:
            res = await eng.generate_chat_complete(
                prompt_ids,
                max_tokens=int(req.max_tokens),
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_strings=stop_strings,
                seed=None,
                starts_in_thinking=starts_in_thinking,
                parse_tools=parse_tools,
                param_types_by_tool=param_types_by_tool,
                declared_tools=eff_tools,
                constraint=constraint if constraint.is_active else None,
                checkpoint_offsets=checkpoint_offsets,
                thinking_budget_tokens=thinking_budget,
            )
            content_blocks: List[Dict[str, Any]] = []
            if res.reasoning:
                content_blocks.append({"type": "thinking", "thinking": res.reasoning, "signature": ""})
            if res.content or (not res.tool_calls and not res.reasoning):
                content_blocks.append({"type": "text", "text": res.content})
            for tc in res.tool_calls:
                content_blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments,
                    }
                )
            stop_reason, stop_seq = _map_anthropic_stop_reason(
                res.finish_reason, res.matched_stop_sequence
            )
            cached_in = min(int(res.cached_tokens), int(res.prompt_tokens))
            uncached_in = max(int(res.prompt_tokens) - cached_in, 0)
            usage_out: Dict[str, Any] = {
                "input_tokens": uncached_in,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": cached_in,
                "output_tokens": int(res.completion_tokens),
            }
            if res.thinking_budget_forced_close:
                usage_out["thinking_budget_forced_close"] = True
            payload = {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model_name,
                "content": content_blocks,
                "stop_reason": stop_reason,
                "stop_sequence": stop_seq,
                "usage": usage_out,
            }
            headers = {"X-Coastline-TPS": f"{res.generation_tps:.2f}"}
            if res.thinking_budget_forced_close:
                headers["X-Coastline-Thinking-Forced-Close"] = "true"
            return JSONResponse(content=payload, headers=headers)

        async def _sse_anthropic() -> AsyncGenerator[str, None]:
            def _evt(event_name: str, data_obj: Dict[str, Any]) -> str:
                return f"event: {event_name}\ndata: {json.dumps(data_obj)}\n\n"

            sent_start = False
            open_block_type: Optional[str] = None
            block_index = 0
            last_p, last_c, last_cached = len(prompt_ids), 0, 0
            last_finish: Optional[str] = "stop"
            matched_stop_seq: Optional[str] = None
            cancel_event = threading.Event()

            def _make_message_start(inp_toks: int, cached_toks: int) -> str:
                cached_in = min(int(cached_toks), int(inp_toks))
                uncached_in = max(int(inp_toks) - cached_in, 0)
                return _evt(
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "id": msg_id,
                            "type": "message",
                            "role": "assistant",
                            "model": model_name,
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {
                                "input_tokens": uncached_in,
                                "cache_creation_input_tokens": 0,
                                "cache_read_input_tokens": cached_in,
                                "output_tokens": 0,
                            },
                        },
                    },
                )

            stream_aiter = eng.generate_stream(
                prompt_ids,
                max_tokens=int(req.max_tokens),
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_strings=stop_strings,
                seed=None,
                structured_chat=True,
                starts_in_thinking=starts_in_thinking,
                parse_tools=parse_tools,
                param_types_by_tool=param_types_by_tool,
                declared_tools=eff_tools,
                constraint=constraint if constraint.is_active else None,
                checkpoint_offsets=checkpoint_offsets,
                thinking_budget_tokens=thinking_budget,
                cancel_event=cancel_event,
            )
            try:
                async for delta in _iter_sse_with_keepalive(
                    stream_aiter, request, cancel_event, sse_keepalive_interval
                ):
                    if delta is None:
                        yield ": keep-alive\n\n"
                        continue
                    last_p = delta.prompt_tokens
                    last_c = delta.completion_tokens
                    last_cached = delta.cached_tokens
                    if delta.finish_reason is not None:
                        last_finish = delta.finish_reason
                    if delta.matched_stop_sequence is not None:
                        matched_stop_seq = delta.matched_stop_sequence

                    if not sent_start:
                        yield _make_message_start(last_p, last_cached)
                        sent_start = True

                    if delta.reasoning:
                        if open_block_type != "thinking":
                            if open_block_type is not None:
                                yield _evt(
                                    "content_block_stop",
                                    {"type": "content_block_stop", "index": block_index},
                                )
                                block_index += 1
                            yield _evt(
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": block_index,
                                    "content_block": {"type": "thinking", "thinking": ""},
                                },
                            )
                            open_block_type = "thinking"
                        yield _evt(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": {"type": "thinking_delta", "thinking": delta.reasoning},
                            },
                        )

                    if delta.text:
                        if open_block_type != "text":
                            if open_block_type is not None:
                                yield _evt(
                                    "content_block_stop",
                                    {"type": "content_block_stop", "index": block_index},
                                )
                                block_index += 1
                            yield _evt(
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": block_index,
                                    "content_block": {"type": "text", "text": ""},
                                },
                            )
                            open_block_type = "text"
                        yield _evt(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": {"type": "text_delta", "text": delta.text},
                            },
                        )

                    for tc in delta.tool_calls:
                        if open_block_type is not None:
                            yield _evt(
                                "content_block_stop",
                                {"type": "content_block_stop", "index": block_index},
                            )
                            block_index += 1
                            open_block_type = None
                        yield _evt(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": block_index,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": tc.id,
                                    "name": tc.name,
                                    "input": {},
                                },
                            },
                        )
                        yield _evt(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": tc.arguments_json,
                                },
                            },
                        )
                        yield _evt(
                            "content_block_stop",
                            {"type": "content_block_stop", "index": block_index},
                        )
                        block_index += 1
            except (MidPrefillMemoryPressureError, MemoryPressureError) as exc:
                yield _evt(
                    "error",
                    {
                        "type": "error",
                        "error": {"type": "overloaded_error", "message": str(exc)},
                    },
                )
                return

            if cancel_event.is_set() and await request.is_disconnected():
                return

            if not sent_start:
                yield _make_message_start(last_p, last_cached)
            if open_block_type is not None:
                yield _evt(
                    "content_block_stop",
                    {"type": "content_block_stop", "index": block_index},
                )
                block_index += 1

            stop_reason, stop_seq = _map_anthropic_stop_reason(last_finish, matched_stop_seq)
            cached_in_final = min(int(last_cached), int(last_p))
            uncached_in_final = max(int(last_p) - cached_in_final, 0)
            yield _evt(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": stop_seq},
                    "usage": {
                        "input_tokens": uncached_in_final,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": cached_in_final,
                        "output_tokens": int(last_c),
                    },
                },
            )
            yield _evt("message_stop", {"type": "message_stop"})

        return StreamingResponse(
            _sse_anthropic(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Coastline-Mode": _engine_mode_header(eng),
            },
        )

    return app


def run_server(
    engine: Union[CoastlineEngine, ModelRegistry],
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    api_key: Optional[str] = None,
    allowed_hosts: Optional[Sequence[str]] = None,
    cors_origins: Optional[Sequence[str]] = None,
    sse_keepalive_interval: float = 1.0,
) -> None:
    """Start the Uvicorn HTTP server for `engine` or `ModelRegistry`."""
    import uvicorn

    eff_allowed: List[str] = list(allowed_hosts) if allowed_hosts else []
    if host and host not in ("0.0.0.0", "::") and host not in eff_allowed:
        eff_allowed.append(host)

    app = create_app(
        engine,
        api_key=api_key,
        allowed_hosts=eff_allowed or None,
        cors_origins=cors_origins,
        sse_keepalive_interval=sse_keepalive_interval,
    )
    try:
        uvicorn.run(app, host=host, port=int(port), log_level="info")
    finally:
        shutdown_shared_cpu_preramp()
        if isinstance(engine, ModelRegistry):
            engine.close_all()
        elif hasattr(engine, "close"):
            engine.close()


__all__ = [
    "DEFAULT_ALLOWED_HOSTS",
    "DEFAULT_CORS_ORIGINS",
    "DEFAULT_CORS_ORIGIN_REGEX",
    "ChatMessage",
    "ChatCompletionRequest",
    "CompletionRequest",
    "PrefillRequest",
    "AnthropicMessagesRequest",
    "AnthropicCountTokensRequest",
    "GenerationDelta",
    "ChatCompletionResult",
    "CoastlineEngine",
    "ModelRegistry",
    "find_turn_boundary_checkpoints",
    "get_macos_memory_stats",
    "create_app",
    "run_server",
]
