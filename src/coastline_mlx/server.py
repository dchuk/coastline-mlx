"""OpenAI-compatible HTTP/SSE inference server for Coastline MLX."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Callable, Dict, Generator, List, Optional, Sequence, Set, Tuple, Union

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
from coastline_mlx.model import CoastlineQwen38Model
from coastline_mlx.mtp import (
    CoastlineMTPDrafter,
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


# ==============================================================================
# OpenAI Request Schemas
# ==============================================================================


class ChatMessage(BaseModel):
    role: str
    content: Union[str, List[Dict[str, Any]], None] = ""


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=20, ge=0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    stop: Optional[Union[str, List[str]]] = None
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    seed: Optional[int] = None
    enable_thinking: Optional[bool] = None
    reasoning_effort: Optional[str] = None


class CompletionRequest(BaseModel):
    model: Optional[str] = None
    prompt: Union[str, List[str]]
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=20, ge=0)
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


def _normalize_stop_list(stop: Optional[Union[str, List[str]]]) -> List[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    return [s for s in stop if isinstance(s, str) and len(s) > 0]


def _extract_message_text(content: Union[str, List[Dict[str, Any]], None]) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: List[str] = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            parts.append(str(item.get("text", "")))
    return "".join(parts)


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
        mtp_steps: int = 5,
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
        self.is_dflash = isinstance(drafter, CoastlineQwen4DFlashDrafter)
        self.tokenizer = tokenizer
        self.eos_token_ids = set(eos_token_ids)
        self.model_id = str(model_id)
        self.created_ts = int(time.time())

        self.mtp_steps = int(mtp_steps)
        self.mtp_shortlist = int(mtp_shortlist)
        self.mtp_dynamic = str(mtp_dynamic)
        self.mtp_conf_thresh = float(mtp_conf_thresh)
        self.mtp_k_min = int(mtp_k_min)
        self.mtp_k_max = int(mtp_k_max)
        self.default_max_tokens = int(default_max_tokens)

        self._gpu_lock = asyncio.Lock()
        if _executor is None:
            # Materialize weights on the owning thread when constructed directly
            mx.eval(self.model.state)
            if self.drafter is not None:
                mx.eval(self.drafter.state)
            mx.synchronize()
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="coastline-metal")
        else:
            self._executor = _executor
        self._session_pool: Optional[HotSessionPool] = (
            HotSessionPool(max_slots=max(1, int(session_max_slots)), max_checkpoints=3)
            if (session_cache and self.is_qwen4)
            else None
        )

    def _warmup_on_worker(self) -> None:
        """Warm up MLX GPU stream and compiled kernels on the dedicated worker thread."""
        prompt_ids = [1, 2]
        if self.is_qwen4:
            w = warmup_qwen4_engine(
                self.model,
                drafter=self.drafter if self.is_dflash else None,
                prefill_len=512,
                decode_steps=2,
            )
            print(
                f"[Coastline Server] Boot Metal shader warmup complete in {w['total_ms']:.0f} ms "
                f"(pp={w['prefill_ms']:.0f}ms, dec={w['decode_ms']:.0f}ms, dflash={w['dflash_ms']:.0f}ms)"
            )
            return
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
            mx.eval(model.state)
            if drafter is not None:
                mx.eval(drafter.state)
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

    def warmup(self, *, prefill_len: int = 512, decode_steps: int = 2) -> Dict[str, float]:
        """Pre-warm Metal shaders on the owning worker thread before accepting requests."""
        if not self.is_qwen4:
            return {"total_ms": 0.0}

        def _run_warmup() -> Dict[str, float]:
            return warmup_qwen4_engine(
                self.model,
                drafter=self.drafter if self.is_dflash else None,
                prefill_len=prefill_len,
                decode_steps=decode_steps,
            )

        return self._executor.submit(_run_warmup).result()

    def format_chat_prompt(
        self,
        messages: Sequence[ChatMessage],
        *,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
    ) -> str:
        norm = [{"role": m.role, "content": _extract_message_text(m.content)} for m in messages]
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(
            self.tokenizer, "chat_template", None
        ):
            kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if self.is_inkling2:
                eff = _normalize_reasoning_effort(reasoning_effort, enable_thinking)
                if eff is not None:
                    kwargs["reasoning_effort"] = eff
            elif enable_thinking is not None:
                kwargs["enable_thinking"] = bool(enable_thinking)
            try:
                return self.tokenizer.apply_chat_template(norm, **kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
                kwargs.pop("reasoning_effort", None)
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
        cancel_event: Optional[threading.Event] = None,
    ) -> Generator[GenerationDelta, None, None]:
        if seed is not None:
            mx.random.seed(int(seed))

        prompt_len = len(prompt_ids)
        acquired = None
        state_out: Optional[Dict[str, Any]] = None
        if self._session_pool is not None and self.is_qwen4:
            make_ring = (
                (lambda: self.drafter.make_ring())
                if isinstance(self.drafter, CoastlineQwen4DFlashDrafter)
                else None
            )
            acquired = self._session_pool.acquire(
                prompt_ids,
                make_cache_fn=self.model.make_cache,
                make_ring_fn=make_ring,
            )
            state_out = {}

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
                eos_token_ids=self.eos_token_ids,
                shortlist_size=self.mtp_shortlist,
                dynamic_mode=self.mtp_dynamic,
                conf_threshold=self.mtp_conf_thresh,
                k_min=self.mtp_k_min,
                k_max=self.mtp_k_max,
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

        try:
            for step in step_iter:
                if cancel_event is not None and cancel_event.is_set():
                    break
                last_tps = float(step.generation_tps)
                if step.token in self.eos_token_ids:
                    finish_reason = "stop"
                    break

                generated_ids.append(int(step.token))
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
                            completion_tokens=len(generated_ids),
                            generation_tps=last_tps,
                        )

            # Flush any buffered tail characters at completion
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
                        stop_strings=stop_strings,
                        seed=seed,
                        cancel_event=cancel_event,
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

        prompt_text = engine.format_chat_prompt(
            req.messages,
            enable_thinking=req.enable_thinking,
            reasoning_effort=req.reasoning_effort,
        )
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
            text, finish_reason, p_toks, c_toks, tps = await engine.generate_complete(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                stop_strings=stop_strings,
                seed=req.seed,
            )
            payload = {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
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

        async def _sse_chat() -> AsyncGenerator[str, None]:
            sent_role = False
            last_p, last_c = len(prompt_ids), 0
            async for delta in engine.generate_stream(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                stop_strings=stop_strings,
                seed=req.seed,
            ):
                last_p = delta.prompt_tokens
                last_c = delta.completion_tokens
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
    "CoastlineEngine",
    "create_app",
    "run_server",
]
