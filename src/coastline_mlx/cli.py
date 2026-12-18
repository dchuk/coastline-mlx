"""Coastline MLX Command-Line Interface (`coastline serve | chat | bench`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


_CLI_SUBCOMMANDS = frozenset({"serve", "chat", "generate", "bench"})
_CLI_VALUE_FLAGS = frozenset(
    {
        # Common model args
        "--engram-mode",
        "--kv-quant",
        "--dflash-dir",
        "--speculative",
        "--mtp-model",
        "--mtp-steps",
        "--mtp-shortlist",
        "--mtp-dynamic",
        "--mtp-conf-thresh",
        "--mtp-k-min",
        "--mtp-k-max",
        "--max-cache-gb",
        # serve
        "--host",
        "--port",
        "--served-model-name",
        "--default-max-tokens",
        "--session-slots",
        "--cache-dir",
        "--max-disk-gb",
        "--thinking-budget",
        "--api-key",
        "--cors-origin",
        "--models",
        # chat / generate
        "--prompt",
        "--system",
        "--max-tokens",
        "--temp",
        "--top-p",
        "--top-k",
        "--presence-penalty",
        "--seed",
        "--reasoning-effort",
        # bench
        "--pp-len",
        "--tg-len",
        "--json-out",
    }
)


def _extract_cli_model_targets(argv: Sequence[str]) -> List[str]:
    """Extract ONLY positional model arguments and `--models` entries from raw CLI argv."""
    targets: List[str] = []
    seen_subcommand = False
    positional_only = False
    i = 0
    n = len(argv)
    while i < n:
        raw = str(argv[i])
        i += 1
        if positional_only:
            if not seen_subcommand and raw in _CLI_SUBCOMMANDS:
                seen_subcommand = True
                continue
            targets.append(raw)
            continue
        if raw == "--":
            positional_only = True
            continue
        if raw.startswith("-"):
            if "=" in raw:
                flag, val = raw.split("=", 1)
                if flag == "--models":
                    targets.extend(p.strip() for p in val.split(",") if p.strip())
                continue
            if raw == "--models":
                if i < n:
                    val = str(argv[i])
                    i += 1
                    targets.extend(p.strip() for p in val.split(",") if p.strip())
                continue
            if raw in _CLI_VALUE_FLAGS:
                # Skip value belonging to a non-model option (--prompt, --system, --api-key, etc.).
                if i < n:
                    i += 1
                continue
            continue
        if not seen_subcommand and raw in _CLI_SUBCOMMANDS:
            seen_subcommand = True
            continue
        targets.append(raw)
    return targets


def _maybe_apply_inkling_cb_boost(argv: Optional[Sequence[str]] = None) -> bool:
    """Apply M1 Pro G13 MLX command-buffer boost ONLY when invoking Inkling (pre-MLX import).

    Inspects ONLY positional model arguments and `--models` entries (ignoring values after
    `--prompt`, `--system`, `--host`, `--api-key`, `--served-model-name`, etc.).
    Benchmarked +20.4% decode speedup on Inkling-2-Mini (11.3 -> 13.6 tok/s), while
    regressing Qwen4 (-8.7%) and Loyal (-3.2%). Respects explicit user env overrides.
    """
    args_seq = sys.argv[1:] if argv is None else argv
    targets = _extract_cli_model_targets(args_seq)
    if any("inkling" in t.lower() for t in targets):
        os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "400")
        os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "1048576")
        return True
    return False


from coastline_mlx.reclaim import configure_mlx_cb_env, configure_mlx_memory_limits

_maybe_apply_inkling_cb_boost()
configure_mlx_cb_env()

import mlx.core as mx

from coastline_mlx.hub import (
    DEFAULT_INKLING2_MODEL_ID,
    DEFAULT_LOYAL_MODEL_ID,
    DEFAULT_MODEL_ID,
    DEFAULT_QWEN4_MODEL_ID,
    load_model_and_tokenizer,
)
from coastline_mlx.inkling2 import (
    CoastlineInkling2Drafter,
    CoastlineInkling2Model,
    Inkling2SpecStats,
    sample_inkling2_token,
    speculative_stream_generate_inkling2,
    stream_generate_inkling2,
)
from coastline_mlx.loyal import LoyalQwen38Model
from coastline_mlx.mtp import (
    SpeculativeStats,
    sample_next_token,
    speculative_stream_generate,
    stream_generate_tokens,
)
from coastline_mlx.qwen4 import (
    CoastlineQwen4DFlashDrafter,
    DFlashSpecStats,
    speculative_stream_generate_qwen4_dflash,
)
from coastline_mlx.server import (
    CoastlineEngine,
    ModelRegistry,
    _apply_mlx_cache_limit,
    _decode_inkling2_display,
    _normalize_reasoning_effort,
    _resolve_max_cache_gb,
    run_server,
)


MODEL_SHORTCUTS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "inkling": (DEFAULT_INKLING2_MODEL_ID, ("inkling", "inkling2", "inkling-2", "inkling-2-mini")),
    "inkling2": (DEFAULT_INKLING2_MODEL_ID, ("inkling", "inkling2", "inkling-2", "inkling-2-mini")),
    "inkling-2": (DEFAULT_INKLING2_MODEL_ID, ("inkling", "inkling2", "inkling-2", "inkling-2-mini")),
    "inkling-2-mini": (DEFAULT_INKLING2_MODEL_ID, ("inkling", "inkling2", "inkling-2", "inkling-2-mini")),
    "qwen4": (DEFAULT_QWEN4_MODEL_ID, ("qwen4", "qwen4-35b")),
    "qwen4-35b": (DEFAULT_QWEN4_MODEL_ID, ("qwen4", "qwen4-35b")),
    "loyal": (DEFAULT_LOYAL_MODEL_ID, ("loyal", "loyal-6gb")),
    "loyal-6gb": (DEFAULT_LOYAL_MODEL_ID, ("loyal", "loyal-6gb")),
    "qwen38": (DEFAULT_MODEL_ID, ("qwen38", "qwen3.8", "27b")),
    "qwen3.8": (DEFAULT_MODEL_ID, ("qwen38", "qwen3.8", "27b")),
}


def expand_model_shortcut(spec: str) -> Tuple[str, Tuple[str, ...]]:
    """Expand friendly CLI shortcuts (`inkling`, `qwen4`, `loyal`, `qwen38`) to canonical model IDs."""
    raw = str(spec).strip()
    hit = MODEL_SHORTCUTS.get(raw.lower())
    if hit is not None:
        return hit
    return raw, ()


def parse_models_spec(models_csv: str) -> List[Tuple[str, Tuple[str, ...]]]:
    """Parse a comma-separated `--models` list into deduplicated `(model_id, aliases)` entries."""
    out: List[Tuple[str, Tuple[str, ...]]] = []
    seen: set[str] = set()
    for part in str(models_csv).split(","):
        tok = part.strip()
        if not tok:
            continue
        mid, aliases = expand_model_shortcut(tok)
        if mid not in seen:
            seen.add(mid)
            out.append((mid, aliases))
    return out


def _get_active_gb() -> float:
    return float(mx.get_active_memory()) / 1e9 if hasattr(mx, "get_active_memory") else 0.0


def _get_peak_gb() -> float:
    return float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0


def _reset_peak_memory() -> None:
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "model",
        nargs="?",
        default=DEFAULT_MODEL_ID,
        help=f"Local model directory or Hugging Face repo ID (default: {DEFAULT_MODEL_ID})",
    )
    p.add_argument(
        "--engram-mode",
        type=str,
        default="auto",
        choices=["auto", "metal_nocopy", "cpu_mmap", "ssd_stream"],
        help="Qwen4 Layer-2 Engram backing: auto (>=36G metal_nocopy, 20-35G cpu_mmap, <=18G ssd_stream)",
    )
    p.add_argument(
        "--kv-quant",
        type=str,
        default="auto",
        choices=["auto", "bf16", "tq4"],
        help="KV cache quantization (Qwen4 QSA & Inkling global): auto (<=36G tq4, >36G bf16/fp16), bf16, or tq4 (4-bit TurboQuant)",
    )
    p.add_argument(
        "--dflash-dir",
        type=str,
        default=None,
        help="Override DFlash2 companion draft dir/repo for Qwen4 (auto-downloaded on >=20G Macs or used if cached)",
    )
    p.add_argument(
        "--no-dflash-q8",
        dest="dflash_q8",
        action="store_false",
        default=True,
        help="Keep DFlash2 draft linear projections in BF16 instead of on-the-fly affine Q8 quantization",
    )
    p.add_argument(
        "--speculative",
        type=str,
        default="auto",
        choices=["auto", "on", "off"],
        help="Speculative decoding mode: auto (default ON with adaptive gating), on (fixed), or off",
    )
    p.add_argument(
        "--mtp",
        dest="use_mtp",
        action="store_true",
        default=True,
        help="Enable lossless native speculative decoding (default: enabled)",
    )
    p.add_argument(
        "--no-mtp",
        dest="use_mtp",
        action="store_false",
        help="Disable MTP speculative decoding and run standalone single-token decode",
    )
    p.add_argument(
        "--mtp-model",
        type=str,
        default=None,
        help="Override path or Hugging Face repo ID for the 4-bit MTP drafter",
    )
    p.add_argument(
        "--mtp-steps",
        type=int,
        default=None,
        help="Speculative draft tokens per verification cycle (default: 3 for Loyal 6GB, 5 for Coastline Qwen3.8)",
    )
    p.add_argument(
        "--mtp-shortlist",
        type=int,
        default=32768,
        help="Draft-only vocabulary shortlist base size (default: 32768; 0 = full vocabulary)",
    )
    p.add_argument(
        "--mtp-dynamic",
        type=str,
        default="fixed",
        choices=["fixed", "two_stage", "per_step"],
        help="Draft length schedule: fixed (zero-sync default), two_stage, or per_step",
    )
    p.add_argument(
        "--mtp-conf-thresh",
        type=float,
        default=0.45,
        help="Confidence threshold for dynamic draft schedules (default: 0.45)",
    )
    p.add_argument(
        "--mtp-k-min",
        type=int,
        default=3,
        help="Minimum draft steps for dynamic schedules (default: 3)",
    )
    p.add_argument(
        "--mtp-k-max",
        type=int,
        default=5,
        help="Maximum draft steps for dynamic schedules (default: 5)",
    )
    p.add_argument(
        "--max-cache-gb",
        type=float,
        default=None,
        help="MLX Metal allocator buffer cache limit in GB (overrides $COASTLINE_MAX_CACHE_GB; default: 2.0 for Inkling-2-Mini)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coastline",
        description="Coastline MLX — Apple Silicon sub-2-bit inference runtime & OpenAI server by inductive.ml",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. serve
    p_serve = sub.add_parser(
        "serve",
        help="Start a local OpenAI-compatible HTTP/SSE server (/v1/chat/completions, /v1/completions)",
    )
    _add_model_args(p_serve)
    p_serve.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    p_serve.add_argument(
        "--served-model-name",
        type=str,
        default=None,
        help="Model ID reported by /v1/models (defaults to model argument)",
    )
    p_serve.add_argument(
        "--default-max-tokens",
        type=int,
        default=512,
        help="Default max_tokens when omitted by a client (default: 512)",
    )
    p_serve.add_argument(
        "--no-warmup",
        dest="warmup",
        action="store_false",
        default=True,
        help="Skip boot Metal shader pre-warming (Inkling, Qwen4, Loyal)",
    )
    p_serve.add_argument(
        "--session-cache",
        dest="session_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable multi-turn HotSession prefix KV/GDN/PLE caching across all models (default: enabled)",
    )
    p_serve.add_argument(
        "--session-slots",
        type=int,
        default=2,
        help="Max concurrent resident HotSessionPool slots in RAM (default: 2; use 1 on <=18GB Macs)",
    )
    p_serve.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="SSD Warm Start cache directory (default: $COASTLINE_CACHE_DIR or ~/.cache/coastline-mlx/warm)",
    )
    p_serve.add_argument(
        "--disk-cache",
        dest="disk_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Persist Warm Start session checkpoints to SSD across restarts (default: enabled)",
    )
    p_serve.add_argument(
        "--max-disk-gb",
        type=float,
        default=4.0,
        help="Max SSD Warm Start cache size in GB (default: 4.0)",
    )
    p_serve.add_argument(
        "--rad1",
        dest="rad1",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable RAD-1 multi-source prompt/session lookup & adaptive speculation (default: enabled)",
    )
    p_serve.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help="Default thinking token budget before forced wrap-up (default: unlimited)",
    )
    p_serve.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional API key required via Authorization: Bearer or x-api-key header (or $COASTLINE_API_KEY)",
    )
    p_serve.add_argument(
        "--cors-origin",
        action="append",
        default=None,
        help="Additional allowed CORS origin (repeatable; merges with $COASTLINE_CORS_ORIGINS)",
    )
    p_serve.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated models for multi-model LRU hot-swap registry (e.g. inkling,qwen4,loyal)",
    )

    # 2. chat
    p_chat = sub.add_parser(
        "chat",
        help="Stream a response for --prompt or launch an interactive terminal chat session",
    )
    _add_model_args(p_chat)
    p_chat.add_argument("--prompt", type=str, default=None, help="Single prompt (omit for interactive REPL)")
    p_chat.add_argument("--system", type=str, default=None, help="Optional system prompt")
    p_chat.add_argument("--max-tokens", type=int, default=512, help="Maximum tokens to generate (default: 512)")
    p_chat.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (default: 0.0 greedy)")
    p_chat.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling top-p (default: 0.95)")
    p_chat.add_argument("--top-k", type=int, default=20, help="Top-k sampling cutoff (default: 20)")
    p_chat.add_argument("--presence-penalty", type=float, default=0.0, help="OpenAI presence penalty (default: 0.0; 1.5 recommended for Loyal 6GB)")
    p_chat.add_argument("--seed", type=int, default=42, help="PRNG seed (default: 42)")
    p_chat.add_argument(
        "--no-chat-template",
        action="store_true",
        help="Send raw prompt text without applying the tokenizer chat template",
    )
    p_chat.add_argument(
        "--enable-thinking",
        dest="enable_thinking",
        action="store_true",
        default=None,
        help="Enable thinking mode in chat templates that support it",
    )
    p_chat.add_argument(
        "--no-thinking",
        dest="enable_thinking",
        action="store_false",
        help="Disable thinking mode in chat templates that support it",
    )
    p_chat.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        choices=["off", "none", "minimal", "low", "medium", "high", "xhigh", "max"],
        help="Reasoning effort level for Inkling-2-Mini (off|low|medium|high)",
    )

    # 2b. generate (single-shot convenience alias)
    p_gen = sub.add_parser(
        "generate",
        help="Generate a single completion from --prompt (non-interactive)",
    )
    _add_model_args(p_gen)
    p_gen.add_argument("--prompt", type=str, required=True, help="Input prompt text")
    p_gen.add_argument("--system", type=str, default=None, help="Optional system prompt")
    p_gen.add_argument("--max-tokens", type=int, default=512, help="Maximum tokens to generate (default: 512)")
    p_gen.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (default: 0.0 greedy)")
    p_gen.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling top-p (default: 0.95)")
    p_gen.add_argument("--top-k", type=int, default=20, help="Top-k sampling cutoff (default: 20)")
    p_gen.add_argument("--presence-penalty", type=float, default=0.0, help="OpenAI presence penalty (default: 0.0; 1.5 recommended for Loyal 6GB)")
    p_gen.add_argument("--seed", type=int, default=42, help="PRNG seed (default: 42)")
    p_gen.add_argument(
        "--no-chat-template",
        action="store_true",
        help="Send raw prompt text without applying the tokenizer chat template",
    )
    p_gen.add_argument(
        "--enable-thinking",
        dest="enable_thinking",
        action="store_true",
        default=None,
        help="Enable thinking mode in chat templates that support it",
    )
    p_gen.add_argument(
        "--no-thinking",
        dest="enable_thinking",
        action="store_false",
        help="Disable thinking mode in chat templates that support it",
    )
    p_gen.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        choices=["off", "none", "minimal", "low", "medium", "high", "xhigh", "max"],
        help="Reasoning effort level for Inkling-2-Mini (off|low|medium|high)",
    )

    # 3. bench
    p_bench = sub.add_parser(
        "bench",
        help="Benchmark Apple Silicon prompt processing (pp512), decode speed (tg128), and Metal RAM",
    )
    _add_model_args(p_bench)
    p_bench.add_argument("--pp-len", type=int, default=512, help="Prompt processing length (default: 512)")
    p_bench.add_argument("--tg-len", type=int, default=128, help="Decode generation length (default: 128)")
    p_bench.add_argument("--json-out", type=str, default=None, help="Optional JSON file path for metrics")

    return parser


def _stream_single_turn(
    model: Any,
    drafter: Any,
    tokenizer: Any,
    eos_ids: set[int],
    prompt_ids: List[int],
    args: argparse.Namespace,
) -> tuple[str, Any, Any]:
    _reset_peak_memory()
    generated_ids: List[int] = []
    printed_len = 0
    last_step: Any = None
    spec_stats: Any = None
    is_inkling2 = isinstance(model, CoastlineInkling2Model)
    is_loyal = isinstance(model, LoyalQwen38Model)
    eff_mtp_steps = int(args.mtp_steps) if args.mtp_steps is not None else (3 if is_loyal else 5)
    eff_presence = float(getattr(args, "presence_penalty", 0.0) or 0.0)

    if is_inkling2:
        if isinstance(drafter, CoastlineInkling2Drafter):
            spec_stats = Inkling2SpecStats()
            k_d = min(max(eff_mtp_steps, 1), 7)
            gen_iter: Any = speculative_stream_generate_inkling2(
                model,
                drafter,
                prompt_ids,
                max_tokens=args.max_tokens,
                k_draft=k_d,
                temp=args.temp,
                top_p=args.top_p,
                top_k=args.top_k,
                eos_token_ids=eos_ids,
                adaptive_gate=(str(args.speculative).lower() == "auto"),
                stats_out=spec_stats,
            )
        else:
            gen_iter = stream_generate_inkling2(
                model,
                prompt_ids,
                max_tokens=args.max_tokens,
                temp=args.temp,
                top_p=args.top_p,
                top_k=args.top_k,
                eos_token_ids=eos_ids,
            )
    elif isinstance(drafter, CoastlineQwen4DFlashDrafter):
        spec_stats = DFlashSpecStats()
        gen_iter = speculative_stream_generate_qwen4_dflash(
            model,
            drafter,
            prompt_ids,
            max_tokens=args.max_tokens,
            temp=args.temp,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=eff_presence,
            eos_token_ids=eos_ids,
            adaptive_l1=(str(args.speculative).lower() == "auto"),
            stats_out=spec_stats,
        )
    elif drafter is not None:
        spec_stats = SpeculativeStats()
        gen_iter = speculative_stream_generate(
            model,
            drafter,
            prompt_ids,
            max_tokens=args.max_tokens,
            num_draft_tokens=eff_mtp_steps,
            temp=args.temp,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=eff_presence,
            eos_token_ids=eos_ids,
            shortlist_size=args.mtp_shortlist,
            dynamic_mode=args.mtp_dynamic,
            conf_threshold=args.mtp_conf_thresh,
            k_min=args.mtp_k_min,
            k_max=args.mtp_k_max,
            stats_out=spec_stats,
        )
    else:
        gen_iter = stream_generate_tokens(
            model,
            prompt_ids,
            max_tokens=args.max_tokens,
            temp=args.temp,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=eff_presence,
            eos_token_ids=eos_ids,
        )

    for step in gen_iter:
        last_step = step
        if step.token in eos_ids:
            break
        generated_ids.append(int(step.token))
        decoded = (
            _decode_inkling2_display(tokenizer, generated_ids)
            if is_inkling2
            else tokenizer.decode(generated_ids, skip_special_tokens=True)
        )
        safe = decoded.rstrip("\ufffd")
        if len(safe) > printed_len:
            sys.stdout.write(safe[printed_len:])
            sys.stdout.flush()
            printed_len = len(safe)

    final_text = (
        _decode_inkling2_display(tokenizer, generated_ids)
        if is_inkling2
        else tokenizer.decode(generated_ids, skip_special_tokens=True)
    )
    if len(final_text) > printed_len:
        sys.stdout.write(final_text[printed_len:])
        sys.stdout.flush()
    sys.stdout.write("\n")
    sys.stdout.flush()
    return final_text, last_step, spec_stats


def _cmd_serve(args: argparse.Namespace) -> int:
    configure_mlx_cb_env()
    disk_cache_dir = (
        (
            args.cache_dir
            or os.environ.get("COASTLINE_CACHE_DIR")
            or str(Path.home() / ".cache" / "coastline-mlx" / "warm")
        )
        if (args.session_cache and args.disk_cache)
        else None
    )

    def _make_loader(model_spec: str):
        def _load() -> tuple[Any, Any, Any, set[int]]:
            model, drafter, tokenizer, eos_ids, manifest, model_dir = load_model_and_tokenizer(
                model_spec,
                use_mtp=args.use_mtp,
                speculative=args.speculative,
                mtp_model=args.mtp_model,
                dflash_dir=args.dflash_dir,
                dflash_q8=args.dflash_q8,
                engram_mode=args.engram_mode,
                kv_quant=args.kv_quant,
                verbose=True,
            )
            if getattr(model, "checkpoint_path", None) is None and model_dir is not None:
                try:
                    setattr(model, "checkpoint_path", str(model_dir))
                except Exception:
                    pass
            if getattr(model, "checkpoint_weights_bytes", None) is None and isinstance(manifest, dict):
                w_bytes = manifest.get("weights_bytes") or (manifest.get("audit") or {}).get("total_bytes")
                if w_bytes is not None:
                    try:
                        setattr(model, "checkpoint_weights_bytes", int(w_bytes))
                    except Exception:
                        pass
            return model, drafter, tokenizer, eos_ids

        return _load

    common_engine_kwargs: Dict[str, Any] = {
        "speculative_mode": args.speculative,
        "mtp_steps": args.mtp_steps,
        "mtp_shortlist": args.mtp_shortlist,
        "mtp_dynamic": args.mtp_dynamic,
        "mtp_conf_thresh": args.mtp_conf_thresh,
        "mtp_k_min": args.mtp_k_min,
        "mtp_k_max": args.mtp_k_max,
        "default_max_tokens": args.default_max_tokens,
        "default_thinking_budget": args.thinking_budget,
        "session_cache": args.session_cache,
        "session_max_slots": args.session_slots,
        "disk_cache_dir": disk_cache_dir,
        "max_disk_gb": args.max_disk_gb,
        "max_cache_gb": args.max_cache_gb,
        "enable_rad1": args.rad1,
    }

    if args.models:
        model_specs = parse_models_spec(args.models)
        if not model_specs:
            raise ValueError("--models must contain at least one model ID or shortcut")
        registry = ModelRegistry(max_loaded_models=1)
        for mid, aliases in model_specs:
            eng_kw = dict(common_engine_kwargs)
            eng_kw["model_id"] = mid
            eng_kw["warmup"] = bool(args.warmup)
            registry.register(mid, _make_loader(mid), engine_kwargs=eng_kw, aliases=aliases)
        first_id = model_specs[0][0]
        engine = registry.get_engine(first_id)
        spec_label = (
            "dflash"
            if engine.is_dflash
            else ("dspark" if engine.is_dspark else ("mtp" if engine.drafter is not None else "off"))
        )
        print(
            f"[Coastline Server] Serving multi-model registry ({len(model_specs)} models, "
            f"active={first_id}) on http://{args.host}:{args.port}/v1 "
            f"(speculative={spec_label}, rad1={'on' if engine.enable_rad1 else 'off'}, "
            f"kv={getattr(engine.model, 'kv_quant', 'bf16')}, "
            f"active RAM={_get_active_gb():.2f} GB)"
        )
        run_server(
            registry,
            host=args.host,
            port=args.port,
            api_key=args.api_key,
            cors_origins=args.cors_origin,
        )
        return 0

    resolved_model, _ = expand_model_shortcut(str(args.model))
    served_name = args.served_model_name or resolved_model

    engine = CoastlineEngine.create_from_loader(
        _make_loader(resolved_model),
        warmup=bool(args.warmup),
        model_id=served_name,
        **common_engine_kwargs,
    )
    spec_label = (
        "dflash"
        if engine.is_dflash
        else ("dspark" if engine.is_dspark else ("mtp" if engine.drafter is not None else "off"))
    )
    print(
        f"[Coastline Server] Serving {served_name} on http://{args.host}:{args.port}/v1 "
        f"(speculative={spec_label}, rad1={'on' if engine.enable_rad1 else 'off'}, "
        f"kv={getattr(engine.model, 'kv_quant', 'bf16')}, "
        f"session_cache={'on' if engine._session_pool is not None else 'off'}, "
        f"disk_cache={'on' if engine._disk_cache is not None else 'off'}, "
        f"active RAM={_get_active_gb():.2f} GB)"
    )
    run_server(
        engine,
        host=args.host,
        port=args.port,
        api_key=args.api_key,
        cors_origins=args.cors_origin,
    )
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    mx.random.seed(int(args.seed))
    resolved_model, _ = expand_model_shortcut(str(args.model))
    model, drafter, tokenizer, eos_ids, _, _ = load_model_and_tokenizer(
        resolved_model,
        use_mtp=args.use_mtp,
        speculative=args.speculative,
        mtp_model=args.mtp_model,
        dflash_dir=args.dflash_dir,
        dflash_q8=args.dflash_q8,
        engram_mode=args.engram_mode,
        kv_quant=args.kv_quant,
        verbose=True,
    )
    is_inkling2 = isinstance(model, CoastlineInkling2Model)
    is_loyal = isinstance(model, LoyalQwen38Model)
    model_family = "inkling2" if is_inkling2 else ("loyal" if is_loyal else "qwen4")
    configure_mlx_memory_limits(args.max_cache_gb, model_family=model_family)

    def _encode_messages(msgs: List[Dict[str, str]]) -> List[int]:
        if (not args.no_chat_template) and hasattr(tokenizer, "apply_chat_template"):
            kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if is_inkling2:
                eff = _normalize_reasoning_effort(
                    getattr(args, "reasoning_effort", None),
                    getattr(args, "enable_thinking", None),
                )
                if eff is not None:
                    kwargs["reasoning_effort"] = eff
            elif getattr(args, "enable_thinking", None) is not None:
                kwargs["enable_thinking"] = bool(args.enable_thinking)
            try:
                text = tokenizer.apply_chat_template(msgs, **kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
                kwargs.pop("reasoning_effort", None)
                text = tokenizer.apply_chat_template(msgs, **kwargs)
        else:
            text = msgs[-1]["content"]
        return tokenizer.encode(text, add_special_tokens=False)

    if args.prompt is not None:
        msgs: List[Dict[str, str]] = []
        if args.system:
            msgs.append({"role": "system", "content": args.system})
        msgs.append({"role": "user", "content": args.prompt})
        pids = _encode_messages(msgs)
        print("=" * 72)
        _, last_step, mtp_stats = _stream_single_turn(
            model, drafter, tokenizer, eos_ids, pids, args
        )
        print("=" * 72)
        if last_step is not None:
            extra = ""
            if mtp_stats is not None:
                if isinstance(mtp_stats, Inkling2SpecStats):
                    extra = (
                        f" | Spec: {mtp_stats.mean_emitted_per_cycle:.2f} tok/cyc "
                        f"({mtp_stats.acceptance_rate * 100.0:.1f}% acc)"
                    )
                elif isinstance(mtp_stats, DFlashSpecStats):
                    extra = (
                        f" | DFlash2: {mtp_stats.mean_emitted_per_cycle:.2f} tok/cyc "
                        f"({mtp_stats.acceptance_rate_pct:.1f}% acc)"
                    )
                else:
                    extra = (
                        f" | MTP: {mtp_stats.mean_accepted_per_cycle:.2f} tok/cyc "
                        f"({mtp_stats.acceptance_rate_pct:.1f}% acc)"
                    )
            print(
                f"Prompt: {last_step.prompt_tokens} tok ({last_step.prompt_tps:.2f} tok/s) | "
                f"Gen: {last_step.generation_tokens} tok ({last_step.generation_tps:.2f} tok/s){extra} | "
                f"Active/Peak RAM: {_get_active_gb():.2f}/{last_step.peak_memory_gb:.2f} GB"
            )
        return 0

    # Interactive multi-turn terminal REPL
    history: List[Dict[str, str]] = []
    if args.system:
        history.append({"role": "system", "content": args.system})
    print("Coastline interactive chat (type 'exit' or Ctrl-D to quit, '/clear' to reset).")
    while True:
        try:
            user_input = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break
        if user_input == "/clear":
            history = [{"role": "system", "content": args.system}] if args.system else []
            print("[History cleared]")
            continue

        history.append({"role": "user", "content": user_input})
        pids = _encode_messages(history)
        reply, last_step, _ = _stream_single_turn(model, drafter, tokenizer, eos_ids, pids, args)
        history.append({"role": "assistant", "content": reply})
        if last_step is not None:
            print(
                f"[{last_step.generation_tokens} tok | {last_step.generation_tps:.2f} tok/s | "
                f"RAM {_get_active_gb():.2f} GB]"
            )
    return 0


_BENCH_PROMPTS: Dict[str, str] = {
    "code": (
        "Write a complete, well-structured Python implementation of an LRU Cache using a "
        "doubly linked list and hash map with O(1) get and put operations, type annotations, "
        "and a small self-test suite."
    ),
    "math": (
        "Solve step by step and verify your answer: A bakery makes 14 trays of 24 croissants "
        "each morning. On Monday it sells 5/8 of the croissants at $3.50 each and donates the "
        "remainder. On Tuesday it bakes 25% more croissants and sells 3/4 of them at $3.20 each. "
        "What is the total revenue across Monday and Tuesday, and how many croissants were donated?"
    ),
    "prose": (
        "Explain how memory bandwidth, cache hierarchy, and speculative decoding interact on "
        "unified-memory laptop GPUs during large language model inference in clear technical prose."
    ),
}


def _cmd_bench(args: argparse.Namespace) -> int:
    resolved_model, _ = expand_model_shortcut(str(args.model))
    model, drafter, tokenizer, eos_ids, manifest, _ = load_model_and_tokenizer(
        resolved_model,
        use_mtp=args.use_mtp,
        speculative=args.speculative,
        mtp_model=args.mtp_model,
        dflash_dir=args.dflash_dir,
        dflash_q8=args.dflash_q8,
        engram_mode=args.engram_mode,
        kv_quant=args.kv_quant,
        verbose=True,
    )
    is_inkling2 = isinstance(model, CoastlineInkling2Model)
    is_loyal = isinstance(model, LoyalQwen38Model)
    is_dflash = isinstance(drafter, CoastlineQwen4DFlashDrafter)
    model_family = "inkling2" if is_inkling2 else ("loyal" if is_loyal else "qwen4")
    configure_mlx_memory_limits(args.max_cache_gb, model_family=model_family)
    eff_mtp_steps = int(args.mtp_steps) if args.mtp_steps is not None else (3 if is_loyal else 5)
    k_ink = min(max(eff_mtp_steps, 1), 6)

    # Warmup compile all Metal pipelines
    print("[Bench] Warming up Apple Silicon Metal pipelines...")
    warm_ids = mx.arange(1, 17, dtype=mx.int32)
    if is_inkling2:
        for _ in stream_generate_inkling2(model, warm_ids, max_tokens=4, temp=0.0):
            pass
        if isinstance(drafter, CoastlineInkling2Drafter):
            for _ in speculative_stream_generate_inkling2(
                model,
                drafter,
                warm_ids,
                max_tokens=k_ink + 2,
                k_draft=k_ink,
                temp=0.0,
                adaptive_gate=(str(args.speculative).lower() == "auto"),
            ):
                pass
    else:
        for _ in stream_generate_tokens(model, warm_ids, max_tokens=4, temp=0.0):
            pass
        if is_dflash:
            for _ in speculative_stream_generate_qwen4_dflash(
                model,
                drafter,
                warm_ids,
                max_tokens=10,
                temp=0.0,
                adaptive_l1=(str(args.speculative).lower() == "auto"),
            ):
                pass
        elif drafter is not None:
            for _ in speculative_stream_generate(
                model,
                drafter,
                warm_ids,
                max_tokens=eff_mtp_steps + 2,
                num_draft_tokens=eff_mtp_steps,
                temp=0.0,
                shortlist_size=args.mtp_shortlist,
                dynamic_mode=args.mtp_dynamic,
                conf_threshold=args.mtp_conf_thresh,
                k_min=args.mtp_k_min,
                k_max=args.mtp_k_max,
            ):
                pass
    mx.synchronize()
    mx.clear_cache()
    _reset_peak_memory()

    # 1. Prompt processing benchmark (pp512)
    pp_len = int(args.pp_len)
    v_lim = getattr(model.config, "unpadded_vocab_size", model.config.vocab_size)
    prompt_ids = mx.array([(i * 131 + 17) % v_lim for i in range(pp_len)], dtype=mx.int32)
    cache = model.make_cache()
    t0 = time.perf_counter()
    logits = model(prompt_ids[None, :], cache=cache, last_only=True)
    if is_inkling2:
        first_tok = sample_inkling2_token(logits[0, -1], temp=0.0)
        mx.eval(cache.state)
    else:
        first_tok = sample_next_token(logits[:, -1, :], temp=0.0)
        mx.eval(first_tok, [c.state for c in cache])
    mx.synchronize()
    pp_sec = max(time.perf_counter() - t0, 1e-9)
    pp_tps = float(pp_len) / pp_sec
    del cache, logits, first_tok
    mx.clear_cache()

    # 2. Decode benchmark (tg128 across Code, Math, Prose)
    tg_len = int(args.tg_len)
    domain_results: Dict[str, Any] = {}
    tps_vals: List[float] = []

    for dom, txt in _BENCH_PROMPTS.items():
        if hasattr(tokenizer, "apply_chat_template"):
            fmt = tokenizer.apply_chat_template(
                [{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True
            )
        else:
            fmt = txt
        pids = tokenizer.encode(fmt, add_special_tokens=False)
        mx.clear_cache()
        _reset_peak_memory()

        if is_inkling2 and isinstance(drafter, CoastlineInkling2Drafter):
            istats = Inkling2SpecStats()
            for st in speculative_stream_generate_inkling2(
                model,
                drafter,
                pids,
                max_tokens=tg_len,
                k_draft=k_ink,
                temp=0.0,
                eos_token_ids=eos_ids,
                adaptive_gate=(str(args.speculative).lower() == "auto"),
                stats_out=istats,
            ):
                if st.token in eos_ids:
                    break
            mx.synchronize()
            d = istats.to_dict()
            domain_results[dom] = {
                "generation_tps": d["generation_tps"],
                "mean_emitted_per_cycle": d["mean_emitted_per_cycle"],
                "acceptance_rate_pct": d["acceptance_rate_pct"],
                "active_memory_gb": d["active_memory_gb"],
                "peak_memory_gb": d["peak_memory_gb"],
            }
            tps_vals.append(d["generation_tps"])
        elif is_inkling2:
            last_st = None
            for st in stream_generate_inkling2(
                model, pids, max_tokens=tg_len, temp=0.0, eos_token_ids=eos_ids
            ):
                last_st = st
                if st.token in eos_ids:
                    break
            mx.synchronize()
            tps = round(last_st.generation_tps if last_st is not None else 0.0, 2)
            domain_results[dom] = {
                "generation_tps": tps,
                "active_memory_gb": round(_get_active_gb(), 3),
                "peak_memory_gb": round(_get_peak_gb(), 3),
            }
            tps_vals.append(tps)
        elif is_dflash and isinstance(drafter, CoastlineQwen4DFlashDrafter):
            dstats = DFlashSpecStats()
            for st in speculative_stream_generate_qwen4_dflash(
                model,
                drafter,
                pids,
                max_tokens=tg_len,
                temp=0.0,
                eos_token_ids=eos_ids,
                adaptive_l1=(str(args.speculative).lower() == "auto"),
                stats_out=dstats,
            ):
                if st.token in eos_ids:
                    break
            mx.synchronize()
            d = dstats.to_dict()
            domain_results[dom] = {
                "generation_tps": d["generation_tps"],
                "mean_emitted_per_cycle": d["mean_emitted_per_cycle"],
                "acceptance_rate_pct": d["acceptance_rate_pct"],
                "active_memory_gb": d["active_memory_gb"],
                "peak_memory_gb": d["peak_memory_gb"],
            }
            tps_vals.append(d["generation_tps"])
        elif drafter is not None:
            stats = SpeculativeStats()
            for st in speculative_stream_generate(
                model,
                drafter,
                pids,
                max_tokens=tg_len,
                num_draft_tokens=eff_mtp_steps,
                temp=0.0,
                eos_token_ids=eos_ids,
                shortlist_size=args.mtp_shortlist,
                dynamic_mode=args.mtp_dynamic,
                conf_threshold=args.mtp_conf_thresh,
                k_min=args.mtp_k_min,
                k_max=args.mtp_k_max,
                stats_out=stats,
            ):
                if st.token in eos_ids:
                    break
            mx.synchronize()
            d = stats.to_dict()
            domain_results[dom] = {
                "generation_tps": d["generation_tps"],
                "mean_emitted_per_cycle": d["mean_emitted_per_cycle"],
                "acceptance_rate_pct": d["acceptance_rate_pct"],
                "active_memory_gb": d["active_memory_gb"],
                "peak_memory_gb": d["peak_memory_gb"],
            }
            tps_vals.append(d["generation_tps"])
        else:
            last_st = None
            for st in stream_generate_tokens(
                model, pids, max_tokens=tg_len, temp=0.0, eos_token_ids=eos_ids
            ):
                last_st = st
                if st.token in eos_ids:
                    break
            mx.synchronize()
            tps = round(last_st.generation_tps if last_st is not None else 0.0, 2)
            domain_results[dom] = {
                "generation_tps": tps,
                "active_memory_gb": round(_get_active_gb(), 3),
                "peak_memory_gb": round(_get_peak_gb(), 3),
            }
            tps_vals.append(tps)

    mean_tps = round(sum(tps_vals) / max(len(tps_vals), 1), 2)
    payload_gb = int(
        manifest.get("weights_bytes", manifest.get("audit", {}).get("total_bytes", 5_940_824_064))
    ) / 1e9
    active_gb = round(_get_active_gb(), 3)
    peak_gb = round(_get_peak_gb(), 3)

    summary = {
        "model": str(args.model),
        "mtp_enabled": drafter is not None,
        "mtp_steps": eff_mtp_steps if drafter is not None else 0,
        "mtp_shortlist": args.mtp_shortlist if drafter is not None else 0,
        "mtp_dynamic": args.mtp_dynamic if drafter is not None else "none",
        "pp_len": pp_len,
        "pp_tps": round(pp_tps, 2),
        "tg_len": tg_len,
        "mean_tg_tps": mean_tps,
        "domains": domain_results,
        "model_payload_gb": round(payload_gb, 4),
        "active_memory_gb": active_gb,
        "peak_memory_gb": peak_gb,
    }

    print("=" * 72)
    mode_desc = (
        f"DFlash2(L={drafter.config.block_size}, kv={getattr(model, 'kv_quant', 'bf16')})"
        if is_dflash and isinstance(drafter, CoastlineQwen4DFlashDrafter)
        else (
            f"MTP(K={args.mtp_steps}, S={args.mtp_shortlist}, {args.mtp_dynamic})"
            if drafter is not None
            else f"Standalone (no MTP, kv={getattr(model, 'kv_quant', 'bf16')})"
        )
    )
    print(f"Coastline MLX Benchmark — {mode_desc}")
    print(f"  Prompt Processing (pp{pp_len}): {summary['pp_tps']:8.2f} tok/s  ({pp_sec:.3f}s)")
    for dom, d in domain_results.items():
        extra = (
            f"  (emit={d['mean_emitted_per_cycle']:.2f}/cyc, acc={d['acceptance_rate_pct']:.1f}%)"
            if "mean_emitted_per_cycle" in d
            else ""
        )
        print(f"  Decode tg{tg_len} [{dom:5s}]       : {d['generation_tps']:8.2f} tok/s{extra}")
    print(f"  3-Domain Mean (tg{tg_len})     : {mean_tps:8.2f} tok/s")
    print(f"  Active / Peak Metal RAM   : {active_gb:6.3f} / {peak_gb:.3f} GB")
    print("=" * 72)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command in ("chat", "generate"):
        return _cmd_chat(args)
    if args.command == "bench":
        return _cmd_bench(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
