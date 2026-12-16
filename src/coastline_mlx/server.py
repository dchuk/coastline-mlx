"""OpenAI-compatible HTTP/SSE inference server for Coastline MLX."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Callable, Dict, Generator, List, Mapping, Optional, Sequence, Set, Tuple, Union

import mlx.core as mx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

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
from coastline_mlx.tool_parsing import (
    Inkling2StreamParser,
    ParsedToolCall,
    QwenStreamParser,
    extract_message_text,
    extract_tool_param_types,
    normalize_qwen4_reasoning_controls,
    normalize_template_messages,
    normalize_tool_schemas,
)
from coastline_mlx.warm_cache import WarmDiskCache, compute_model_fingerprint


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
# OpenAI Request Schemas
# ==============================================================================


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
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=20, ge=0)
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


class CompletionRequest(BaseModel):
    model: Optional[str] = None
    prompt: Union[str, List[str]]
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=20, ge=0)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1)
    stop: Optional[Union[str, List[str]]] = None
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    seed: Optional[int] = None
    enable_thinking: Optional[bool] = None
    reasoning_effort: Optional[str] = None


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
    complete: bool = True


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


class _StopStringFilter:
    """Streaming stop-sequence filter with exact prefix holdback."""

    def __init__(self, stop_strings: Sequence[str]) -> None:
        self.stops = [s for s in stop_strings if s]
        self.hold_back = (max(len(s) for s in self.stops) - 1) if self.stops else 0
        self._buf = ""

    def push(self, text: str) -> Tuple[str, bool]:
        if not self.stops:
            return text, False
        self._buf += text
        hit_pos: Optional[int] = None
        for s in self.stops:
            idx = self._buf.find(s)
            if idx != -1 and (hit_pos is None or idx < hit_pos):
                hit_pos = idx
        if hit_pos is not None:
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
    _session_index: Optional[CrossRequestSessionIndex] = None
    _disk_cache: Optional[WarmDiskCache] = None
    _session_pool: Optional[HotSessionPool] = None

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
        session_cache: bool = True,
        session_max_slots: int = 2,
        session_max_checkpoints: Optional[int] = None,
        disk_cache_dir: Optional[str] = None,
        max_disk_gb: float = 4.0,
        max_cache_gb: Optional[float] = None,
        enable_rad1: bool = True,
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

        eff_max_cache_gb = _resolve_max_cache_gb(max_cache_gb, is_inkling2=self.is_inkling2)
        self.max_cache_gb = eff_max_cache_gb
        _apply_mlx_cache_limit(eff_max_cache_gb)

        self._session_index: Optional[CrossRequestSessionIndex] = (
            CrossRequestSessionIndex() if self.enable_rad1 else None
        )
        supports_session = self.is_inkling2 or self.is_qwen4 or self.is_loyal or self.is_qwen38
        self._disk_cache: Optional[WarmDiskCache] = None
        if session_cache and supports_session and disk_cache_dir:
            fp = compute_model_fingerprint(self.model, model_id=self.model_id)
            self._disk_cache = WarmDiskCache(
                disk_cache_dir,
                fingerprint=fp,
                max_disk_bytes=int(max(0.1, float(max_disk_gb)) * (1024**3)),
            )
        # Inkling-2-Mini local-ring checkpoints hold ~168 MB via COW; default to 2 in RAM
        # (earliest system+tools root + latest post-prefill) while SSD holds older checkpoints.
        eff_max_checkpoints = (
            (2 if self.is_inkling2 else 6)
            if session_max_checkpoints is None
            else max(0, int(session_max_checkpoints))
        )
        self._session_pool: Optional[HotSessionPool] = (
            HotSessionPool(
                max_slots=max(1, int(session_max_slots)),
                max_checkpoints=eff_max_checkpoints,
                disk_cache=self._disk_cache,
            )
            if (session_cache and supports_session)
            else None
        )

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
    ) -> str:
        ctk = chat_template_kwargs or {}
        if enable_thinking is None and "enable_thinking" in ctk:
            enable_thinking = ctk.get("enable_thinking")
        if reasoning_effort is None and "reasoning_effort" in ctk:
            reasoning_effort = ctk.get("reasoning_effort")
        if preserve_thinking is None and "preserve_thinking" in ctk:
            preserve_thinking = ctk.get("preserve_thinking")

        norm = normalize_template_messages(
            messages,
            map_developer_to_system=self.is_inkling2,
        )
        eff_tools: Optional[List[Dict[str, Any]]] = None
        if not (isinstance(tool_choice, str) and tool_choice.strip().lower() == "none"):
            eff_tools = normalize_tool_schemas(tools)

        if hasattr(self.tokenizer, "apply_chat_template") and getattr(
            self.tokenizer, "chat_template", None
        ):
            kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if eff_tools:
                kwargs["tools"] = eff_tools
            if self.is_inkling2:
                eff = _normalize_reasoning_effort(reasoning_effort, enable_thinking)
                if eff is not None:
                    kwargs["reasoning_effort"] = eff
            elif self.is_qwen4:
                eff_think, eff_effort = normalize_qwen4_reasoning_controls(
                    reasoning_effort, enable_thinking
                )
                if eff_think is not None:
                    kwargs["enable_thinking"] = eff_think
                if eff_effort is not None:
                    kwargs["reasoning_effort"] = eff_effort
                if preserve_thinking is not None:
                    kwargs["preserve_thinking"] = bool(preserve_thinking)
            elif enable_thinking is not None:
                kwargs["enable_thinking"] = bool(enable_thinking)
            try:
                return self.tokenizer.apply_chat_template(norm, **kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
                kwargs.pop("reasoning_effort", None)
                kwargs.pop("preserve_thinking", None)
                try:
                    return self.tokenizer.apply_chat_template(norm, **kwargs)
                except TypeError:
                    kwargs.pop("tools", None)
                    return self.tokenizer.apply_chat_template(norm, **kwargs)
        # Clean fallback for custom/minimal tokenizers without a chat template
        lines = [f"{m['role']}: {m['content']}" for m in norm]
        lines.append("assistant:")
        return "\n".join(lines)

    def encode_prompt(self, prompt_text: str) -> List[int]:
        ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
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
        periodic_interval: Optional[int] = None,
    ) -> List[int]:
        """Compute high-value Warm Start prefix checkpoint offsets for `prompt_ids`.

        Detects the exact system+tools prefix boundary (via a sentinel user probe so new
        chats sharing the same system prompt & tool schemas hit instant Warm Start on RAM
        or SSD) plus periodic checkpoints on long prompts.
        """
        total = len(prompt_ids)
        if total < 80:
            return []
        max_cp = total - 16
        cps: Set[int] = set()

        # 1. Exact system + tools prefix boundary via sentinel probe LCP
        if messages:
            sys_prefix: List[ChatMessage] = []
            for m in messages:
                if str(m.role).strip().lower() in ("system", "developer"):
                    sys_prefix.append(m)
                else:
                    break
            has_tools = bool(tools) and not (
                isinstance(tool_choice, str) and tool_choice.strip().lower() == "none"
            )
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

        # 2. Periodic checkpoints for long prompts (aligned with model chunk step, spaced >=256 from system boundary)
        interval = max(256, int(periodic_interval if periodic_interval is not None else self._prefill_chunk_size()))
        off = interval
        added_periodic = 0
        while off <= max_cp and added_periodic < 4:
            if all(abs(off - existing) >= 256 for existing in cps):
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
                "prefill_ms": 0.0,
                "match_mode": "noop",
            }

        target_ids = [int(t) for t in prompt_ids[:target_len]]
        # Sentinel `-1` ensures `acquire()` allows exact matches up to `len == target_len`.
        probe_ids = target_ids + [-1]
        acquired = self._session_pool.acquire(
            probe_ids,
            make_cache_fn=self.model.make_cache,
            make_ring_fn=self._make_session_ring_fn(),
        )
        t0 = time.perf_counter()
        prefix_len = int(acquired.prefix_len)
        uncached_len = max(target_len - prefix_len, 0)
        had_error = False
        extra_checkpoints: List[Tuple[Any, Optional[Any]]] = []
        progress_cb = self._make_prefill_progress_cb(label="Coastline /v1/prefill")
        if target_len >= 256 or prefix_len > 0:
            print(
                f"[Coastline /v1/prefill] prompt={total_len} tok "
                f"(cached={prefix_len} [{acquired.match_mode}], prefill={uncached_len})",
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
                        cp_snap = snapshot_qwen4_cache(acquired.cache)
                        cp_ring = (
                            acquired.ring.snapshot()
                            if (acquired.ring is not None and hasattr(acquired.ring, "snapshot"))
                            else None
                        )
                        extra_checkpoints.append((cp_snap, cp_ring))
                    pos = end
                    progress_cb(pos - prefix_len, uncached_len, time.perf_counter() - t0)
                mx.synchronize()
        except Exception:
            had_error = True
            raise
        finally:
            self._session_pool.commit(
                acquired,
                target_ids,
                cancelled=had_error,
                extra_checkpoints=extra_checkpoints,
            )
            if not had_error and self._session_index is not None:
                self._session_index.ingest(target_ids)
            mx.clear_cache()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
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
            "prefill_ms": round(elapsed_ms, 2),
            "match_mode": acquired.match_mode,
        }

    async def prefill_prefix(
        self,
        prompt_ids: List[int],
        *,
        complete: bool = True,
        checkpoint_offsets: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Run a Zero-Wait prefill-only request under the single-GPU lock."""
        loop = asyncio.get_running_loop()
        async with self._gpu_lock:
            return await loop.run_in_executor(
                self._executor,
                lambda: self._prefill_sync(
                    prompt_ids,
                    complete=complete,
                    checkpoint_offsets=checkpoint_offsets,
                ),
            )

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
        cancel_event: Optional[threading.Event] = None,
        structured_chat: bool = False,
        starts_in_thinking: bool = False,
        parse_tools: bool = False,
        param_types_by_tool: Optional[Mapping[str, Mapping[str, str]]] = None,
        checkpoint_offsets: Optional[Sequence[int]] = None,
    ) -> Generator[GenerationDelta, None, None]:
        if seed is not None:
            mx.random.seed(int(seed))

        prompt_len = len(prompt_ids)
        acquired = None
        state_out: Optional[Dict[str, Any]] = None
        if self._session_pool is not None:
            acquired = self._session_pool.acquire(
                prompt_ids,
                make_cache_fn=self.model.make_cache,
                make_ring_fn=self._make_session_ring_fn(),
            )
            state_out = {}
        cached_tokens = int(acquired.prefix_len) if acquired is not None else 0
        uncached_tokens = max(prompt_len - cached_tokens, 0)
        match_mode = acquired.match_mode if acquired is not None else "disabled"
        log_prefill = prompt_len >= 256 or cached_tokens > 0
        t_req_start = time.perf_counter()
        if log_prefill:
            print(
                f"[Coastline] prompt={prompt_len} tok "
                f"(cached={cached_tokens} [{match_mode}], prefill={uncached_tokens})",
                flush=True,
            )
        progress_cb = self._make_prefill_progress_cb()

        if self.is_inkling2:
            if isinstance(self.drafter, CoastlineInkling2Drafter):
                istats = Inkling2SpecStats()
                k_d = min(max(int(self.mtp_steps), 1), 6)
                step_iter: Any = speculative_stream_generate_inkling2(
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
                    prefill_progress_cb=progress_cb,
                    stats_out=istats,
                )
            else:
                step_iter = stream_generate_inkling2(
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
                    prefill_progress_cb=progress_cb,
                )
        elif isinstance(self.drafter, CoastlineQwen4DFlashDrafter):
            dstats = DFlashSpecStats()
            step_iter = speculative_stream_generate_qwen4_dflash(
                self.model,
                self.drafter,
                prompt_ids,
                max_tokens=max_tokens,
                temp=temperature,
                top_p=top_p,
                top_k=top_k,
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
            )
        elif self.drafter is not None:
            stats = SpeculativeStats()
            step_iter = speculative_stream_generate(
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
            )
        else:
            step_iter = stream_generate_tokens(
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
            )

        generated_ids: List[int] = []
        emitted_len = 0
        hold_back = (max(len(s) for s in stop_strings) - 1) if stop_strings else 0
        finish_reason: Optional[str] = None
        last_tps = 0.0
        had_error = False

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
                )
            stop_filter = _StopStringFilter(stop_strings)

        try:
            logged_ttft = False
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
                if step.token in self.eos_token_ids:
                    finish_reason = "stop"
                    break

                generated_ids.append(int(step.token))

                if parser is not None and stop_filter is not None:
                    parsed = parser.push_token(int(step.token))
                    safe_content = ""
                    matched_stop = False
                    if parsed.content:
                        safe_content, matched_stop = stop_filter.push(parsed.content)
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
                    for s in stop_strings:
                        idx = tail.find(s)
                        if idx != -1 and (hit_pos is None or idx < hit_pos):
                            hit_pos = idx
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
                        yield GenerationDelta(
                            text=candidate,
                            finish_reason=None,
                            prompt_tokens=prompt_len,
                            cached_tokens=cached_tokens,
                            completion_tokens=len(generated_ids),
                            generation_tps=last_tps,
                        )

            # Flush any buffered tail characters / reasoning / tool calls at completion
            if parser is not None and stop_filter is not None:
                fin = parser.finish()
                tail_content = ""
                matched_stop = False
                if fin.content:
                    tail_content, matched_stop = stop_filter.push(fin.content)
                if not matched_stop:
                    tail_content += stop_filter.finish()
                if finish_reason is None:
                    finish_reason = "length" if len(generated_ids) >= max_tokens else "stop"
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
                )
        except Exception:
            had_error = True
            raise
        finally:
            if hasattr(step_iter, "close"):
                try:
                    step_iter.close()
                except Exception:
                    pass
            was_cancelled = bool(had_error or (cancel_event is not None and cancel_event.is_set()))
            ingested_gen = (state_out or {}).get("ingested_gen_tokens", ())
            full_ingested = list(prompt_ids) + [int(t) for t in ingested_gen]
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
            mx.clear_cache()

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
        checkpoint_offsets: Optional[Sequence[int]] = None,
    ) -> Tuple[str, str, int, int, float]:
        """Run a full non-streaming generation under the single-GPU lock."""
        def _run() -> Tuple[str, str, int, int, float]:
            chunks: List[str] = []
            finish = "stop"
            p_toks = len(prompt_ids)
            c_toks = 0
            tps = 0.0
            for d in self._generate_sync(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                presence_penalty=presence_penalty,
                stop_strings=stop_strings,
                seed=seed,
                checkpoint_offsets=checkpoint_offsets,
            ):
                if d.text:
                    chunks.append(d.text)
                if d.finish_reason is not None:
                    finish = d.finish_reason
                p_toks = d.prompt_tokens
                c_toks = d.completion_tokens
                tps = d.generation_tps
            return "".join(chunks), finish, p_toks, c_toks, tps

        loop = asyncio.get_running_loop()
        async with self._gpu_lock:
            return await loop.run_in_executor(self._executor, _run)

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
        starts_in_thinking: bool = False,
        parse_tools: bool = False,
        param_types_by_tool: Optional[Mapping[str, Mapping[str, str]]] = None,
        checkpoint_offsets: Optional[Sequence[int]] = None,
    ) -> ChatCompletionResult:
        """Run a full non-streaming structured chat generation (content + reasoning + tool_calls)."""

        def _run() -> ChatCompletionResult:
            chunks: List[str] = []
            r_chunks: List[str] = []
            tcs: List[ParsedToolCall] = []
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
                stop_strings=stop_strings,
                seed=seed,
                structured_chat=True,
                starts_in_thinking=starts_in_thinking,
                parse_tools=parse_tools,
                param_types_by_tool=param_types_by_tool,
                checkpoint_offsets=checkpoint_offsets,
            ):
                if d.text:
                    chunks.append(d.text)
                if d.reasoning:
                    r_chunks.append(d.reasoning)
                if d.tool_calls:
                    tcs.extend(d.tool_calls)
                if d.finish_reason is not None:
                    finish = d.finish_reason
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
            )

        loop = asyncio.get_running_loop()
        async with self._gpu_lock:
            return await loop.run_in_executor(self._executor, _run)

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
        structured_chat: bool = False,
        starts_in_thinking: bool = False,
        parse_tools: bool = False,
        param_types_by_tool: Optional[Mapping[str, Mapping[str, str]]] = None,
        checkpoint_offsets: Optional[Sequence[int]] = None,
    ) -> AsyncGenerator[GenerationDelta, None]:
        """Stream generation deltas under the single-GPU lock without blocking the event loop."""
        loop = asyncio.get_running_loop()
        async with self._gpu_lock:
            queue: asyncio.Queue[Optional[Union[GenerationDelta, BaseException]]] = asyncio.Queue()
            cancel_event = threading.Event()

            def _producer() -> None:
                try:
                    for delta in self._generate_sync(
                        prompt_ids,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        presence_penalty=presence_penalty,
                        stop_strings=stop_strings,
                        seed=seed,
                        cancel_event=cancel_event,
                        structured_chat=structured_chat,
                        starts_in_thinking=starts_in_thinking,
                        parse_tools=parse_tools,
                        param_types_by_tool=param_types_by_tool,
                        checkpoint_offsets=checkpoint_offsets,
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
                cancel_event.set()
                await fut


# ==============================================================================
# FastAPI Application Factory
# ==============================================================================


def create_app(engine: CoastlineEngine) -> FastAPI:
    """Create the OpenAI-compatible FastAPI app bound to `engine`."""
    app = FastAPI(
        title="Coastline MLX Server",
        version="0.3.3",
        description="OpenAI-compatible Apple Silicon MLX inference server by inductive.ml",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "status": "ok",
            "model": engine.model_id,
            "mtp_enabled": engine.drafter is not None,
            "dflash_enabled": engine.is_dflash,
            "dspark_enabled": engine.is_dspark,
            "rad1_enabled": engine.enable_rad1,
            "kv_quant": getattr(engine.model, "kv_quant", "bf16"),
            "active_memory_gb": round(_get_active_memory_gb(), 3),
            "peak_memory_gb": round(_get_peak_memory_gb(), 3),
        }
        if engine._session_pool is not None:
            payload["session_cache"] = engine._session_pool.stats()
        return payload

    @app.get("/v1/models")
    async def list_models() -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": engine.model_id,
                    "object": "model",
                    "created": engine.created_ts,
                    "owned_by": "inductive.ml",
                }
            ],
        }

    @app.post("/v1/prefill")
    async def prefill_endpoint(req: PrefillRequest):
        """Zero-Wait prefill endpoint: warms HotSessionPool + SSD cache before client submits."""
        if req.messages:
            tools_disabled = isinstance(req.tool_choice, str) and req.tool_choice.strip().lower() == "none"
            eff_tools = None if tools_disabled else normalize_tool_schemas(req.tools)
            prompt_text = engine.format_chat_prompt(
                req.messages,
                tools=eff_tools,
                tool_choice=req.tool_choice,
                enable_thinking=req.enable_thinking,
                reasoning_effort=req.reasoning_effort,
                preserve_thinking=req.preserve_thinking,
                chat_template_kwargs=req.chat_template_kwargs,
            )
            prompt_ids = engine.encode_prompt(prompt_text)
            checkpoint_offsets = engine.compute_checkpoint_offsets(
                prompt_ids,
                messages=req.messages,
                tools=eff_tools,
                tool_choice=req.tool_choice,
                enable_thinking=req.enable_thinking,
                reasoning_effort=req.reasoning_effort,
                preserve_thinking=req.preserve_thinking,
                chat_template_kwargs=req.chat_template_kwargs,
            )
        elif req.prompt is not None:
            prompt_text = req.prompt[0] if isinstance(req.prompt, list) else req.prompt
            if not prompt_text:
                raise HTTPException(status_code=400, detail="prompt must be non-empty")
            prompt_ids = engine.encode_prompt(prompt_text)
            checkpoint_offsets = engine.compute_checkpoint_offsets(prompt_ids)
        else:
            raise HTTPException(status_code=400, detail="Either messages or prompt must be provided")

        res = await engine.prefill_prefix(
            prompt_ids,
            complete=bool(req.complete),
            checkpoint_offsets=checkpoint_offsets,
        )
        return JSONResponse(content=res)

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        if not req.messages:
            raise HTTPException(status_code=400, detail="messages must be non-empty")

        tools_disabled = isinstance(req.tool_choice, str) and req.tool_choice.strip().lower() == "none"
        eff_tools = None if tools_disabled else normalize_tool_schemas(req.tools)
        parse_tools = bool(eff_tools)
        param_types_by_tool = extract_tool_param_types(eff_tools) if parse_tools else None

        prompt_text = engine.format_chat_prompt(
            req.messages,
            tools=eff_tools,
            tool_choice=req.tool_choice,
            enable_thinking=req.enable_thinking,
            reasoning_effort=req.reasoning_effort,
            preserve_thinking=req.preserve_thinking,
            chat_template_kwargs=req.chat_template_kwargs,
        )
        starts_in_thinking = prompt_text.rstrip(" \t\r\n").endswith("<think>")
        prompt_ids = engine.encode_prompt(prompt_text)
        checkpoint_offsets = engine.compute_checkpoint_offsets(
            prompt_ids,
            messages=req.messages,
            tools=eff_tools,
            tool_choice=req.tool_choice,
            enable_thinking=req.enable_thinking,
            reasoning_effort=req.reasoning_effort,
            preserve_thinking=req.preserve_thinking,
            chat_template_kwargs=req.chat_template_kwargs,
        )
        max_tokens = (
            req.max_completion_tokens
            if req.max_completion_tokens is not None
            else (req.max_tokens if req.max_tokens is not None else engine.default_max_tokens)
        )
        stop_strings = _normalize_stop_list(req.stop)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model_name = req.model or engine.model_id

        if not req.stream:
            res = await engine.generate_chat_complete(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                presence_penalty=req.presence_penalty,
                stop_strings=stop_strings,
                seed=req.seed,
                starts_in_thinking=starts_in_thinking,
                parse_tools=parse_tools,
                param_types_by_tool=param_types_by_tool,
                checkpoint_offsets=checkpoint_offsets,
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
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "total_tokens": res.prompt_tokens + res.completion_tokens,
                "prompt_tokens_details": {"cached_tokens": res.cached_tokens},
            }
            payload = {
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
            return JSONResponse(
                content=payload,
                headers={"X-Coastline-TPS": f"{res.generation_tps:.2f}"},
            )

        include_usage = bool(req.stream_options and req.stream_options.include_usage)

        async def _sse_chat() -> AsyncGenerator[str, None]:
            sent_role = False
            tc_index = 0
            last_p, last_c, last_cached = len(prompt_ids), 0, 0
            async for delta in engine.generate_stream(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                presence_penalty=req.presence_penalty,
                stop_strings=stop_strings,
                seed=req.seed,
                structured_chat=True,
                starts_in_thinking=starts_in_thinking,
                parse_tools=parse_tools,
                param_types_by_tool=param_types_by_tool,
                checkpoint_offsets=checkpoint_offsets,
            ):
                last_p = delta.prompt_tokens
                last_c = delta.completion_tokens
                last_cached = delta.cached_tokens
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

            if include_usage:
                usage_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": last_p,
                        "completion_tokens": last_c,
                        "total_tokens": last_p + last_c,
                        "prompt_tokens_details": {"cached_tokens": last_cached},
                    },
                }
                yield f"data: {json.dumps(usage_chunk)}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _sse_chat(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Coastline-Mode": (
                    "dflash"
                    if engine.is_dflash
                    else ("dspark" if engine.is_dspark else ("mtp" if engine.drafter is not None else "plain"))
                ),
            },
        )

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        prompt_text = req.prompt[0] if isinstance(req.prompt, list) else req.prompt
        if not prompt_text:
            raise HTTPException(status_code=400, detail="prompt must be non-empty")

        prompt_ids = engine.encode_prompt(prompt_text)
        checkpoint_offsets = engine.compute_checkpoint_offsets(prompt_ids)
        stop_strings = _normalize_stop_list(req.stop)
        completion_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model_name = req.model or engine.model_id

        if not req.stream:
            text, finish_reason, p_toks, c_toks, tps = await engine.generate_complete(
                prompt_ids,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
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
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "total_tokens": p_toks + c_toks,
                },
            }
            return JSONResponse(
                content=payload,
                headers={"X-Coastline-TPS": f"{tps:.2f}"},
            )

        include_usage = bool(req.stream_options and req.stream_options.include_usage)

        async def _sse_text() -> AsyncGenerator[str, None]:
            last_p, last_c = len(prompt_ids), 0
            async for delta in engine.generate_stream(
                prompt_ids,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                presence_penalty=req.presence_penalty,
                stop_strings=stop_strings,
                seed=req.seed,
                checkpoint_offsets=checkpoint_offsets,
            ):
                last_p = delta.prompt_tokens
                last_c = delta.completion_tokens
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

            if include_usage:
                usage_chunk = {
                    "id": completion_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": last_p,
                        "completion_tokens": last_c,
                        "total_tokens": last_p + last_c,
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
                "X-Coastline-Mode": (
                    "dflash"
                    if engine.is_dflash
                    else ("dspark" if engine.is_dspark else ("mtp" if engine.drafter is not None else "plain"))
                ),
            },
        )

    return app


def run_server(
    engine: CoastlineEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> None:
    """Start the Uvicorn HTTP server for `engine`."""
    import uvicorn

    app = create_app(engine)
    uvicorn.run(app, host=host, port=int(port), log_level="info")


__all__ = [
    "ChatMessage",
    "ChatCompletionRequest",
    "CompletionRequest",
    "PrefillRequest",
    "GenerationDelta",
    "ChatCompletionResult",
    "CoastlineEngine",
    "create_app",
    "run_server",
]
