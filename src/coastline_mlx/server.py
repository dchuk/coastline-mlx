"""OpenAI-compatible HTTP/SSE inference server for Coastline MLX."""

from __future__ import annotations

import asyncio
import json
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
        _executor: Optional[ThreadPoolExecutor] = None,
    ) -> None:
        self.model = model
        self.drafter = drafter
        self.speculative_mode = str(speculative_mode).lower()
        self.is_inkling2 = isinstance(model, CoastlineInkling2Model)
        self.is_qwen4 = isinstance(model, CoastlineQwen4Model)
        self.is_loyal = isinstance(model, LoyalQwen38Model)
        self.is_dflash = isinstance(drafter, CoastlineQwen4DFlashDrafter)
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

        self._session_pool: Optional[HotSessionPool] = (
            HotSessionPool(max_slots=max(1, int(session_max_slots)), max_checkpoints=3)
            if (session_cache and (self.is_qwen4 or self.is_loyal))
            else None
        )

    def _warmup_on_worker(self, *, prefill_len: int = 512, decode_steps: int = 2) -> Dict[str, float]:
        """Warm up MLX GPU stream and compiled Metal kernels on the dedicated worker thread."""
        t0 = time.perf_counter()
        if self.is_loyal:
            # Compile all 3 prefill buckets (L=16 MMA_64x16, L=32 MMA_64x32, L=80 dequant+matmul)
            # so Turn 1 AND HotSessionPool Turn 2 suffixes have zero Metal JIT stalls.
            for w_len in (16, 32, 80):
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
        prompt_ids = [1, 2]
        if self.is_inkling2:
            # Exercise both T > 7 prefill (gather_mm) and B = 1..K decode paths
            warm_prefill = self.model(
                mx.array([[1] * 8], dtype=mx.int32),
                cache=self.model.make_cache(),
                last_only=True,
            )
            mx.eval(warm_prefill)
            for _ in stream_generate_inkling2(
                self.model, prompt_ids, max_tokens=2, temp=0.0, eos_token_ids=self.eos_token_ids
            ):
                pass
            if isinstance(self.drafter, CoastlineInkling2Drafter):
                k_d = min(max(int(self.mtp_steps), 1), 7)
                for _ in speculative_stream_generate_inkling2(
                    self.model,
                    self.drafter,
                    prompt_ids,
                    max_tokens=2,
                    k_draft=k_d,
                    temp=0.0,
                    eos_token_ids=self.eos_token_ids,
                    adaptive_gate=(self.speculative_mode == "auto"),
                ):
                    pass
        elif self.drafter is not None:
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
    ) -> Generator[GenerationDelta, None, None]:
        if seed is not None:
            mx.random.seed(int(seed))

        prompt_len = len(prompt_ids)
        acquired = None
        state_out: Optional[Dict[str, Any]] = None
        if self._session_pool is not None and (self.is_qwen4 or self.is_loyal):
            if isinstance(self.drafter, CoastlineQwen4DFlashDrafter):
                make_ring = lambda: self.drafter.make_ring()
            elif isinstance(self.drafter, CoastlineMTPDrafter):
                make_ring = lambda: MTPStateHandle(self.drafter)
            else:
                make_ring = None
            acquired = self._session_pool.acquire(
                prompt_ids,
                make_cache_fn=self.model.make_cache,
                make_ring_fn=make_ring,
            )
            state_out = {}
        cached_tokens = int(acquired.prefix_len) if acquired is not None else 0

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
                cache=acquired.cache if acquired is not None else None,
                ring=acquired.ring if acquired is not None else None,
                prefix_len=acquired.prefix_len if acquired is not None else 0,
                cache_state_out=state_out,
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
                cache=acquired.cache if acquired is not None else None,
                mtp_state=acquired.ring if (acquired is not None and isinstance(acquired.ring, MTPStateHandle)) else None,
                prefix_len=acquired.prefix_len if acquired is not None else 0,
                cache_state_out=state_out,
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
                cache_state_out=state_out,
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
            for step in step_iter:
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
            if self._session_pool is not None and acquired is not None:
                was_cancelled = bool(had_error or (cancel_event is not None and cancel_event.is_set()))
                ingested_gen = (state_out or {}).get("ingested_gen_tokens", ())
                full_ingested = list(prompt_ids) + [int(t) for t in ingested_gen]
                self._session_pool.commit(
                    acquired,
                    full_ingested,
                    cancelled=was_cancelled,
                    post_prefill_snap=(state_out or {}).get("post_prefill_snap"),
                    post_prefill_ring_snap=(state_out or {}).get("post_prefill_ring_snap"),
                )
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
                    else ("mtp" if engine.drafter is not None else "plain")
                ),
            },
        )

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        prompt_text = req.prompt[0] if isinstance(req.prompt, list) else req.prompt
        if not prompt_text:
            raise HTTPException(status_code=400, detail="prompt must be non-empty")

        prompt_ids = engine.encode_prompt(prompt_text)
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
                    else ("mtp" if engine.drafter is not None else "plain")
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
    "GenerationDelta",
    "ChatCompletionResult",
    "CoastlineEngine",
    "create_app",
    "run_server",
]
