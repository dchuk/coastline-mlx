"""DFlash2 Companion Block-Diffusion Speculative Drafter for Coastline Qwen4.

Loads `RadixArk/Qwen4-35B-A3B-Dflash2` (`DFlash2DraftModel`, 5-layer causal sliding-window
block-diffusion transformer with K-tap grouped dynamic causal convolutions and low-rank
bilinear `CandidateSelector`) and pairs it with `CoastlineQwen4Model` for 100% lossless
greedy (`temp <= 0.0`) and exact Leviathan/Chen stochastic (`temp > 0.0`) speculative
decoding with adaptive `L=1` fallback.

Verified `RadixArk/Qwen4-35B-A3B-Dflash2` weight contract:
  - Shared target `embed_tokens` and `lm_head` (supplied at runtime by `CoastlineQwen4Model`).
  - Target tap layers `[19, 23, 27, 31, 35]` concatenated along the feature axis -> `[1, N, 10240]`.
  - Default tap reduction: `"post_next_hc_mix"` (mixed single stream entering layer `k + 1`).
  - Standard (non-zero-centered) RMSNorm weights on all draft norms (`hidden_norm`, `norm`,
    `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`).
  - NeoX-style RoPE (`traditional=False`, `base=1e7`, `dims=head_dim=128`).
  - Constant-size sliding-window context KV ring (`max_ctx_tokens = sliding_window - block_size = 2040`).
  - Optional on-the-fly affine Q8 quantization (`group_size=64, bits=8`) of 2D draft linears
    (`fc`, `q_proj`, fused `kv_proj`, `o_proj`, fused `gate_up_proj`, `down_proj`), cutting
    draft projection RAM by ~2x while keeping conv projections and selector codebooks in BF16.
"""

from __future__ import annotations

import bisect
import gc
import inspect
import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence, Set, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from coastline_mlx.kernels.parallel_argmax import (
    logits_tail_pruned,
    parallel_argmax,
    parallel_argmax_top2,
    parallel_topk,
    qwen4_valid_vocab,
)
from coastline_mlx.mtp import (
    DEFAULT_MANDATORY_SPECIAL_TILES,
    StreamStep,
    _apply_presence_penalty,
    _compute_filtered_probs,
    _eval_prefill_cache,
    _maybe_clear_prefill_cache,
    build_draft_shortlist_tiles,
    shortlist_tiles_to_row_ids,
)
from coastline_mlx.qwen4.dflash_kernels import (
    dflash_ctx_kv_prep,
    dflash_fused_kernels_enabled,
    dflash_grouped_conv_packed,
    dflash_pair_from_cands,
    dflash_qkv_prep,
    dflash_ring_attn,
    dflash_swiglu_split,
)
from coastline_mlx.qwen4.spec_tree import (
    EdgeObs,
    SparseDist,
    SpecTreePlan,
    StepCosts,
    VerifyBudget,
    build_adaptive_spec_tree,
    build_stochastic_tree_unbiased,
    penalize_tree_logits_rows,
    resolve_spec_tree_max_nodes,
    spec_tree_enabled,
    tree_row_seen_sets,
    verify_greedy_tree_observed,
    verify_stochastic_tree,
)
from coastline_mlx.rad1 import (
    CrossRequestSessionIndex,
    EmpiricalSpecController,
    StatefulPromptLookup,
    propose_chain_suffix,
    propose_free_lookup,
    rad1_chain_enabled,
)
from coastline_mlx.runtime_qos import MacOSWorkInterval, get_shared_cpu_preramp

DFLASH_DEFAULT_REPO_ID: str = "RadixArk/Qwen4-35B-A3B-Dflash2"

# Qwen4 special token IDs used by the adaptive DFlash2 <-> L=1 controller.
TOOL_CALL_OPEN_ID: int = 248_058
TOOL_CALL_CLOSE_ID: int = 248_059
THINK_OPEN_ID: int = 248_068
THINK_CLOSE_ID: int = 248_069
CODE_FENCE_IDS: Tuple[int, int] = (71_093, 52_451)  # "```" and " ```"

# AdaptivePolicy v0.1.8 constants (matching oxil adaptive_policy.rs).
DFLASH_STOCHASTIC_EVAL_WINDOW: int = 10
DFLASH_CODE_REPROBE_INTERVAL: int = 12
DFLASH_REPROBE_MIN_INTERVAL: int = 24
DFLASH_REPROBE_MAX_INTERVAL: int = 48

# Max deferred L=1 / lookup tap tokens queued before a single batched DFlashKvRing flush.
MAX_DEFERRED_DFLASH_TOKENS: int = 512

VALID_TAP_MODES: Tuple[str, str] = ("post_next_hc_mix", "layer_output_mean")

DFLASH_SHORTLIST_BASE_SIZE: int = 49152


def dflash_shortlist_enabled() -> bool:
    """Return True unless disabled via `COASTLINE_DFLASH_SHORTLIST=0`."""
    raw = os.environ.get("COASTLINE_DFLASH_SHORTLIST", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def dflash_parallel_topk_enabled() -> bool:
    """Return True unless disabled via `COASTLINE_DFLASH_PARALLEL_TOPK=0`."""
    raw = os.environ.get("COASTLINE_DFLASH_PARALLEL_TOPK", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def dflash_conf_trunc_enabled() -> bool:
    """Return True unless confidence-gated verify truncation is disabled via `COASTLINE_DFLASH_CONF_TRUNC=0`."""
    raw = os.environ.get("COASTLINE_DFLASH_CONF_TRUNC", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def dflash_gap_reorder_enabled() -> bool:
    """Return True unless post-verify GapReorder is disabled via `COASTLINE_DFLASH_GAP_REORDER=0`."""
    raw = os.environ.get("COASTLINE_DFLASH_GAP_REORDER", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def dflash_static_prefix_shortlist_enabled() -> bool:
    """Return True unless static-prefix + dynamic-tail shortlist is disabled via `COASTLINE_DFLASH_STATIC_PREFIX_SHORTLIST=0`."""
    raw = os.environ.get("COASTLINE_DFLASH_STATIC_PREFIX_SHORTLIST", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def resolve_dflash_quant(quant_mode: Optional[str] = None) -> str:
    """Resolve `COASTLINE_DFLASH_QUANT` (`'q8'` default, `'q4'` = Q4-G64 decoder + Q8-G64 codebooks, or `'bf16'`)."""
    raw = os.environ.get("COASTLINE_DFLASH_QUANT") if quant_mode is None else quant_mode
    if raw is None:
        return "q8"
    norm = str(raw).strip().lower()
    if norm in ("", "auto", "q8"):
        return "q8"
    if norm == "q4":
        return "q4"
    if norm in ("bf16", "none", "off", "0"):
        return "bf16"
    raise ValueError(
        f"Invalid COASTLINE_DFLASH_QUANT={raw!r}; expected 'q8', 'q4', 'bf16', or 'auto'."
    )


def _get_peak_gb() -> float:
    return float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0


def _get_active_gb() -> float:
    return float(mx.get_active_memory()) / 1e9 if hasattr(mx, "get_active_memory") else 0.0


def _rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    w = weight if weight.dtype == x.dtype else weight.astype(x.dtype)
    return mx.fast.rms_norm(x, w, eps)


def _draw_uniform(rng: Optional[Any]) -> float:
    if rng is None:
        return float(mx.random.uniform().item())
    if hasattr(rng, "random"):
        return float(rng.random())
    if callable(rng):
        return float(rng())
    raise TypeError(f"Unsupported rng object: {type(rng)!r}")


def _materialize_target_cache(cache: Any) -> None:
    if cache is None:
        return
    if hasattr(cache, "__iter__"):
        items = list(cache)
        if items and all(hasattr(c, "state") for c in items):
            _eval_prefill_cache(cache)
            return
    if hasattr(cache, "materialize"):
        cache.materialize()


def _unpack_forward_hidden(res: Any) -> Tuple[mx.array, Optional[mx.array]]:
    if isinstance(res, tuple):
        if len(res) != 2:
            raise ValueError(f"Expected (h_out, taps) 2-tuple from forward_hidden, got len={len(res)}")
        return res[0], res[1]
    return res, None


# ==============================================================================
# 1. Configuration & Constant-Size Sliding-Window KV Ring
# ==============================================================================


@dataclass
class DFlashConfig:
    """Parsed configuration for a `DFlash2DraftModel` checkpoint directory."""

    hidden_size: int = 2048
    vocab_size: int = 248320
    num_hidden_layers: int = 5
    intermediate_size: int = 6144
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    sliding_window: int = 2048
    is_causal: bool = True
    rope_theta: float = 10_000_000.0
    rms_norm_eps: float = 1e-6
    block_size: int = 8
    target_layer_ids: List[int] = field(default_factory=lambda: [19, 23, 27, 31, 35])
    mask_token_id: int = 248077
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    output_multiplier: float = 1.0
    final_logit_softcapping: Optional[float] = None

    def __post_init__(self) -> None:
        self.hidden_size = int(self.hidden_size)
        self.vocab_size = int(self.vocab_size)
        self.num_hidden_layers = int(self.num_hidden_layers)
        self.intermediate_size = int(self.intermediate_size)
        self.num_attention_heads = int(self.num_attention_heads)
        self.num_key_value_heads = int(self.num_key_value_heads)
        self.head_dim = int(self.head_dim)
        self.sliding_window = int(self.sliding_window)
        self.is_causal = bool(self.is_causal)
        self.rope_theta = float(self.rope_theta)
        self.rms_norm_eps = float(self.rms_norm_eps)
        self.block_size = int(self.block_size)
        self.target_layer_ids = [int(x) for x in self.target_layer_ids]
        self.mask_token_id = int(self.mask_token_id)
        self.conv_kernel_size = int(self.conv_kernel_size)
        self.conv_group_size = int(self.conv_group_size)
        self.selector_rank = int(self.selector_rank)
        self.selector_top_k = int(self.selector_top_k)
        self.output_multiplier = float(self.output_multiplier)
        if self.final_logit_softcapping is not None:
            self.final_logit_softcapping = float(self.final_logit_softcapping)

        if not (2 <= self.block_size <= 8):
            raise ValueError(f"DFlash2 block_size {self.block_size} must be in 2..=8")
        if not self.target_layer_ids:
            raise ValueError("DFlash2 target_layer_ids must not be empty")
        if self.conv_kernel_size > 0 and (
            self.conv_group_size <= 0 or (self.hidden_size % self.conv_group_size) != 0
        ):
            raise ValueError(
                f"DFlash2 hidden_size {self.hidden_size} not divisible by "
                f"conv_group_size {self.conv_group_size}"
            )
        if self.selector_top_k <= 0:
            raise ValueError(f"DFlash2 selector_top_k must be > 0, got {self.selector_top_k}")

    @property
    def num_proposals(self) -> int:
        """Number of drafted proposal tokens per verification block (`block_size - 1`)."""
        return self.block_size - 1

    @property
    def max_ctx_tokens(self) -> int:
        """Maximum context tokens kept inside the sliding window (`sliding_window - block_size`)."""
        return max(1, self.sliding_window - self.block_size)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DFlashConfig":
        """Parse `DFlashConfig` from a decoded `config.json` dictionary."""
        inner = data.get("dflash_config")
        if not isinstance(inner, dict):
            raise ValueError("DFlash2 config.json is missing required 'dflash_config' object")

        block_size = inner.get("block_size")
        if block_size is None:
            block_size = data.get("block_size", 8)

        rope_params = data.get("rope_parameters") or data.get("rope_scaling") or {}
        rope_theta = data.get("rope_theta")
        if rope_theta is None:
            rope_theta = rope_params.get("rope_theta", 10_000_000.0)

        if "target_layer_ids" not in inner:
            raise ValueError("DFlash2 dflash_config is missing required 'target_layer_ids'")
        if "mask_token_id" not in inner:
            raise ValueError("DFlash2 dflash_config is missing required 'mask_token_id'")

        return cls(
            hidden_size=int(data.get("hidden_size", 2048)),
            vocab_size=int(data.get("vocab_size", 248320)),
            num_hidden_layers=int(data.get("num_hidden_layers", 5)),
            intermediate_size=int(data.get("intermediate_size", 6144)),
            num_attention_heads=int(data.get("num_attention_heads", 16)),
            num_key_value_heads=int(data.get("num_key_value_heads", 2)),
            head_dim=int(data.get("head_dim", 128)),
            sliding_window=int(data.get("sliding_window", 2048)),
            is_causal=bool(data.get("is_causal", True)),
            rope_theta=float(rope_theta),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            block_size=int(block_size),
            target_layer_ids=[int(x) for x in inner["target_layer_ids"]],
            mask_token_id=int(inner["mask_token_id"]),
            conv_kernel_size=int(inner.get("conv_kernel_size", 0)),
            conv_group_size=int(inner.get("conv_group_size", 16)),
            selector_rank=int(inner.get("selector_rank", 0)),
            selector_top_k=int(inner.get("selector_top_k", 16)),
            output_multiplier=float(inner.get("output_multiplier", 1.0)),
            final_logit_softcapping=(
                float(inner["final_logit_softcapping"])
                if inner.get("final_logit_softcapping") is not None
                else None
            ),
        )

    @classmethod
    def from_dir(cls, dflash_dir: str | Path) -> "DFlashConfig":
        """Parse `<dflash_dir>/config.json` without resolving HF cache symlinks."""
        cfg_path = Path(dflash_dir).expanduser().absolute() / "config.json"
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return cls.from_dict(data)


@dataclass
class DFlashRingSnapshot:
    """Exact O(1) rewind snapshot of `DFlashKvRing` for HotSession cancel/divergence recovery."""

    seq_pos: int
    ctx_len: int
    max_ctx_tokens: int
    layers: List[Tuple[Optional[mx.array], Optional[mx.array]]]
    write_head: int = 0

    def nbytes(self) -> int:
        total = 0
        for k, v in self.layers:
            if k is not None:
                total += int(k.nbytes)
            if v is not None:
                total += int(v.nbytes)
        return total


def _ring_slice_update(buf: mx.array, start: int, end: int, val: mx.array) -> mx.array:
    """CoW-safe functional circular-ring slice update `buf[:, :, start:end, :] = val`.

    Allocates a fresh MLX array descriptor (`mx.array(buf)`) before indexed assignment so
    saved `DFlashRingSnapshot` references are NEVER mutated, while still allowing MLX's
    in-place donor optimization when no snapshot aliases `buf`.
    """
    out = mx.array(buf)
    out[:, :, start:end, :] = val
    return out


class DFlashKvRing:
    """Constant-size (`<= sliding_window - block_size`) preallocated circular KV ring."""

    def __init__(self, num_hidden_layers: int, max_ctx_tokens: int = 2040) -> None:
        self.layers: List[Tuple[Optional[mx.array], Optional[mx.array]]] = [
            (None, None) for _ in range(int(num_hidden_layers))
        ]
        self.seq_pos: int = 0
        self.ctx_len: int = 0
        self.write_head: int = 0
        self.max_ctx_tokens: int = max(1, int(max_ctx_tokens))

    @classmethod
    def from_config(cls, cfg: DFlashConfig) -> "DFlashKvRing":
        return cls(cfg.num_hidden_layers, max_ctx_tokens=cfg.max_ctx_tokens)

    def advance_skipped_prefix(self, skipped_tokens: int) -> None:
        """Advance `seq_pos` across skipped prefix spans without bridging a RoPE gap."""
        skip = int(skipped_tokens)
        if skip <= 0:
            return
        self.layers = [(None, None) for _ in range(len(self.layers))]
        self.ctx_len = 0
        self.write_head = 0
        self.seq_pos += skip

    def materialize(self) -> None:
        """Evaluate all resident KV tensors in a single MLX eval call."""
        arrs: List[mx.array] = []
        for k, v in self.layers:
            if k is not None:
                arrs.append(k)
            if v is not None:
                arrs.append(v)
        if arrs:
            mx.eval(arrs)

    def snapshot(self) -> DFlashRingSnapshot:
        """Capture an exact O(1) snapshot (shallow copy of immutable MLX KV arrays)."""
        return DFlashRingSnapshot(
            seq_pos=self.seq_pos,
            ctx_len=self.ctx_len,
            max_ctx_tokens=self.max_ctx_tokens,
            layers=list(self.layers),
            write_head=self.write_head,
        )

    def rewind(self, snap: DFlashRingSnapshot) -> None:
        """Restore the ring to an earlier `DFlashRingSnapshot` in O(1)."""
        self.seq_pos = int(snap.seq_pos)
        self.ctx_len = int(snap.ctx_len)
        self.max_ctx_tokens = int(snap.max_ctx_tokens)
        self.write_head = int(snap.write_head)
        self.layers = list(snap.layers)

    def clone(self) -> "DFlashKvRing":
        """Create an independent shallow clone of this ring."""
        out = DFlashKvRing(len(self.layers), max_ctx_tokens=self.max_ctx_tokens)
        out.seq_pos = self.seq_pos
        out.ctx_len = self.ctx_len
        out.write_head = self.write_head
        out.layers = list(self.layers)
        return out

    def reset(self) -> None:
        """Reset all KV layers and sequence cursors to empty."""
        self.layers = [(None, None) for _ in range(len(self.layers))]
        self.seq_pos = 0
        self.ctx_len = 0
        self.write_head = 0

    def nbytes(self) -> int:
        total = 0
        for k, v in self.layers:
            if k is not None:
                total += int(k.nbytes)
            if v is not None:
                total += int(v.nbytes)
        return total


# ==============================================================================
# 2. Lightweight Dense / Affine-Q8 Linear Projection
# ==============================================================================


class _LinearProj:
    """Lightweight linear projection supporting dense BF16/FP32 and on-the-fly affine Q8."""

    def __init__(
        self,
        weight: mx.array,
        *,
        quantize_q8: bool = True,
        group_size: int = 64,
        bits: int = 8,
    ) -> None:
        if weight.ndim != 2:
            raise ValueError(f"_LinearProj expects 2D weight, got shape {weight.shape}")
        in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])
        self.in_features = in_features
        self.group_size = int(group_size)
        self.bits = int(bits)

        if quantize_q8 and (in_features % self.group_size == 0):
            qw, scales, biases = mx.quantize(
                weight, group_size=self.group_size, bits=self.bits, mode="affine"
            )
            self.quantized = True
            self.weight: Optional[mx.array] = None
            self.qweight: Optional[mx.array] = qw
            self.scales: Optional[mx.array] = scales
            self.biases: Optional[mx.array] = biases
        else:
            self.quantized = False
            self.weight = weight
            self.qweight = None
            self.scales = None
            self.biases = None

    def __call__(self, x: mx.array) -> mx.array:
        if self.quantized:
            assert (
                self.qweight is not None
                and self.scales is not None
                and self.biases is not None
            )
            x_in = x if x.dtype == self.scales.dtype else x.astype(self.scales.dtype)
            return mx.quantized_matmul(
                x_in,
                self.qweight,
                self.scales,
                self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode="affine",
            )
        assert self.weight is not None
        x_in = x if x.dtype == self.weight.dtype else x.astype(self.weight.dtype)
        return mx.matmul(x_in, self.weight.T)

    def arrays(self) -> List[mx.array]:
        if self.quantized:
            assert (
                self.qweight is not None
                and self.scales is not None
                and self.biases is not None
            )
            return [self.qweight, self.scales, self.biases]
        assert self.weight is not None
        return [self.weight]

    @classmethod
    def from_components(
        cls,
        *,
        out_features: int,
        in_features: int,
        quantized: bool,
        group_size: int = 64,
        bits: int = 8,
        weight: Optional[mx.array] = None,
        qweight: Optional[mx.array] = None,
        scales: Optional[mx.array] = None,
        biases: Optional[mx.array] = None,
    ) -> "_LinearProj":
        obj = cls.__new__(cls)
        obj.out_features = int(out_features)
        obj.in_features = int(in_features)
        obj.group_size = int(group_size)
        obj.bits = int(bits)
        obj.quantized = bool(quantized)
        obj.weight = weight
        obj.qweight = qweight
        obj.scales = scales
        obj.biases = biases
        return obj

    def slice_rows(self, start: int, end: int) -> "_LinearProj":
        """Create a zero-copy row slice view `[start:end]` sharing underlying weight buffers."""
        s = int(start)
        e = int(end)
        if self.quantized:
            assert (
                self.qweight is not None
                and self.scales is not None
                and self.biases is not None
            )
            return _LinearProj.from_components(
                out_features=e - s,
                in_features=self.in_features,
                quantized=True,
                group_size=self.group_size,
                bits=self.bits,
                qweight=self.qweight[s:e],
                scales=self.scales[s:e],
                biases=self.biases[s:e],
            )
        assert self.weight is not None
        return _LinearProj.from_components(
            out_features=e - s,
            in_features=self.in_features,
            quantized=False,
            group_size=self.group_size,
            bits=self.bits,
            weight=self.weight[s:e],
        )

    @classmethod
    def concat_rows(cls, first: "_LinearProj", second: "_LinearProj") -> Optional["_LinearProj"]:
        """Fuse two compatible `_LinearProj` layers along the output row axis."""
        if (
            first.in_features != second.in_features
            or first.quantized != second.quantized
            or first.group_size != second.group_size
            or first.bits != second.bits
        ):
            return None
        if first.quantized:
            assert (
                first.qweight is not None
                and first.scales is not None
                and first.biases is not None
                and second.qweight is not None
                and second.scales is not None
                and second.biases is not None
            )
            return cls.from_components(
                out_features=first.out_features + second.out_features,
                in_features=first.in_features,
                quantized=True,
                group_size=first.group_size,
                bits=first.bits,
                qweight=mx.concatenate([first.qweight, second.qweight], axis=0),
                scales=mx.concatenate([first.scales, second.scales], axis=0),
                biases=mx.concatenate([first.biases, second.biases], axis=0),
            )
        assert first.weight is not None and second.weight is not None
        return cls.from_components(
            out_features=first.out_features + second.out_features,
            in_features=first.in_features,
            quantized=False,
            group_size=first.group_size,
            bits=first.bits,
            weight=mx.concatenate([first.weight, second.weight], axis=0),
        )


# ==============================================================================
# 3. Wrapped Sublayer Grouped Causal Dynamic Convolution
# ==============================================================================


class DFlashGroupedConv:
    """Wrapped sublayer K-tap grouped causal dynamic convolution (`DFlash2`).

    For each block position `t`, channel group `g = c // group_size`, and tap `j`:
      `out[t, c] = sum_{j=0..taps-1, t >= j} (base[side, j, c] + delta[t, side, j, g]) * x[t - j, c]`
    accumulated in FP32 and cast back to `x.dtype`.
    """

    def __init__(
        self,
        base_kernel: mx.array,
        kernel_projection_weight: mx.array,
        *,
        taps: int,
        num_groups: int,
        group_size: int,
    ) -> None:
        self.taps = int(taps)
        self.num_groups = int(num_groups)
        self.group_size = int(group_size)
        self.hidden_size = self.num_groups * self.group_size

        base_f32 = base_kernel.astype(mx.float32)
        if base_f32.shape != (2, self.taps, self.hidden_size):
            raise ValueError(
                f"Expected base_kernel shape (2, {self.taps}, {self.hidden_size}), got {base_f32.shape}"
            )
        self.base_side0_f32 = base_f32[0].reshape(1, self.taps, self.num_groups, self.group_size)
        self.base_side1_f32 = base_f32[1].reshape(1, self.taps, self.num_groups, self.group_size)
        # Keep kernel_projection dense (tiny [512, 2048]) to preserve exact conv coefficients.
        self.kernel_projection = _LinearProj(kernel_projection_weight, quantize_q8=False)

    @classmethod
    def from_weights(
        cls,
        weights: Dict[str, mx.array],
        prefix: str,
        cfg: DFlashConfig,
    ) -> "DFlashGroupedConv":
        base_raw = weights.pop(f"{prefix}.base_kernel")
        proj_w = weights.pop(f"{prefix}.kernel_projection.weight")
        num_groups = cfg.hidden_size // cfg.conv_group_size
        return cls(
            base_raw,
            proj_w,
            taps=cfg.conv_kernel_size,
            num_groups=num_groups,
            group_size=cfg.conv_group_size,
        )

    def arrays(self) -> List[mx.array]:
        return [self.base_side0_f32, self.base_side1_f32, *self.kernel_projection.arrays()]

    def prepare(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        """Compute `(convolved_input, side1_state)` from sublayer input `[1, L, H]`.

        When `COASTLINE_DFLASH_FUSED_KERNELS=1`, runs 1-launch packed Metal grouped conv
        and returns the raw packed `proj [1, L, 2*taps*G]` directly for `finish(...)`.
        """
        seq_len = int(x.shape[1])
        proj = self.kernel_projection(x)
        if dflash_fused_kernels_enabled():
            y = dflash_grouped_conv_packed(
                x,
                proj,
                self.base_side0_f32,
                0,
                taps=self.taps,
                num_groups=self.num_groups,
                group_size=self.group_size,
            )
            return y, proj
        coeffs = proj.astype(mx.float32).reshape(seq_len, 2, self.taps, self.num_groups)
        d0_f32 = coeffs[:, 0, :, :]
        d1_f32 = coeffs[:, 1, :, :]
        y = self._convolve(x, d0_f32, self.base_side0_f32)
        return y, d1_f32

    def finish(
        self,
        x: mx.array,
        d1_or_proj: mx.array,
        residual: Optional[mx.array] = None,
    ) -> mx.array:
        """Apply deferred side-1 convolution to sublayer output `[1, L, H]` with optional residual add."""
        is_packed = (
            d1_or_proj.ndim == 3
            and int(d1_or_proj.shape[0]) == 1
            and int(d1_or_proj.shape[2]) == 2 * self.taps * self.num_groups
        )
        if is_packed and dflash_fused_kernels_enabled():
            return dflash_grouped_conv_packed(
                x,
                d1_or_proj,
                self.base_side1_f32,
                1,
                residual=residual,
                taps=self.taps,
                num_groups=self.num_groups,
                group_size=self.group_size,
            )
        if is_packed:
            seq_len = int(x.shape[1])
            d1_f32 = d1_or_proj.astype(mx.float32).reshape(
                seq_len, 2, self.taps, self.num_groups
            )[:, 1, :, :]
        else:
            d1_f32 = d1_or_proj
        y = self._convolve(x, d1_f32, self.base_side1_f32)
        return (residual + y) if residual is not None else y

    def _convolve(self, x: mx.array, delta_f32: mx.array, base_f32: mx.array) -> mx.array:
        seq_len = int(x.shape[1])
        x_f32 = x.astype(mx.float32).reshape(seq_len, self.num_groups, self.group_size)
        # w: [L, taps, num_groups, group_size]
        w = base_f32 + delta_f32[:, :, :, None]

        if self.taps == 2:
            if seq_len == 1:
                out = w[:, 0] * x_f32
            else:
                out_0 = w[:1, 0] * x_f32[:1]
                out_rest = w[1:, 0] * x_f32[1:] + w[1:, 1] * x_f32[:-1]
                out = mx.concatenate([out_0, out_rest], axis=0)
        else:
            out = w[:, 0] * x_f32
            for j in range(1, min(self.taps, seq_len)):
                zeros = mx.zeros((j, self.num_groups, self.group_size), dtype=mx.float32)
                shifted_term = mx.concatenate([zeros, w[j:, j] * x_f32[:-j]], axis=0)
                out = out + shifted_term

        return out.reshape(1, seq_len, self.hidden_size).astype(x.dtype)


# ==============================================================================
# 4. DFlash2 Causal Sliding-Window Decoder Layer
# ==============================================================================


class DFlashDecoderLayer:
    """Single `DFlash2` causal sliding-window decoder layer (grouped conv + GQA + SwiGLU MLP)."""

    def __init__(
        self,
        *,
        input_layernorm: mx.array,
        post_attention_layernorm: mx.array,
        attention_conv: Optional[DFlashGroupedConv],
        mlp_conv: Optional[DFlashGroupedConv],
        q_proj: _LinearProj,
        kv_proj: _LinearProj,
        o_proj: _LinearProj,
        q_norm: mx.array,
        k_norm: mx.array,
        gate_up_proj: _LinearProj,
        down_proj: _LinearProj,
        qkv_proj: Optional[_LinearProj] = None,
    ) -> None:
        self.input_layernorm = input_layernorm
        self.post_attention_layernorm = post_attention_layernorm
        self.attention_conv = attention_conv
        self.mlp_conv = mlp_conv
        self.q_proj = q_proj
        self.kv_proj = kv_proj
        self.qkv_proj: Optional[_LinearProj] = qkv_proj
        self._owns_fused_qkv: bool = qkv_proj is not None
        self.o_proj = o_proj
        self.q_norm = q_norm
        self.k_norm = k_norm
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj

    def _get_qkv_proj(self) -> Optional[_LinearProj]:
        if self.qkv_proj is None:
            fused = _LinearProj.concat_rows(self.q_proj, self.kv_proj)
            if fused is not None:
                self.qkv_proj = fused
        return self.qkv_proj

    @classmethod
    def from_weights(
        cls,
        weights: Dict[str, mx.array],
        idx: int,
        cfg: DFlashConfig,
        *,
        quantize_q8: bool = True,
        bits: int = 8,
    ) -> "DFlashDecoderLayer":
        lp = f"layers.{idx}"
        input_layernorm = weights.pop(f"{lp}.input_layernorm.weight")
        post_attention_layernorm = weights.pop(f"{lp}.post_attention_layernorm.weight")

        attention_conv = (
            DFlashGroupedConv.from_weights(weights, f"{lp}.attention_conv", cfg)
            if cfg.conv_kernel_size > 0
            else None
        )
        mlp_conv = (
            DFlashGroupedConv.from_weights(weights, f"{lp}.mlp_conv", cfg)
            if cfg.conv_kernel_size > 0
            else None
        )

        q_raw = weights.pop(f"{lp}.self_attn.q_proj.weight")
        k_raw = weights.pop(f"{lp}.self_attn.k_proj.weight")
        v_raw = weights.pop(f"{lp}.self_attn.v_proj.weight")
        q_rows = int(q_raw.shape[0])
        qkv_raw = mx.concatenate([q_raw, k_raw, v_raw], axis=0)
        qkv_proj = _LinearProj(qkv_raw, quantize_q8=quantize_q8, bits=bits)
        q_proj = qkv_proj.slice_rows(0, q_rows)
        kv_proj = qkv_proj.slice_rows(q_rows, qkv_proj.out_features)
        o_raw = weights.pop(f"{lp}.self_attn.o_proj.weight")
        q_norm = weights.pop(f"{lp}.self_attn.q_norm.weight")
        k_norm = weights.pop(f"{lp}.self_attn.k_norm.weight")

        gate_raw = weights.pop(f"{lp}.mlp.gate_proj.weight")
        up_raw = weights.pop(f"{lp}.mlp.up_proj.weight")
        gu_raw = mx.concatenate([gate_raw, up_raw], axis=0)
        down_raw = weights.pop(f"{lp}.mlp.down_proj.weight")

        return cls(
            input_layernorm=input_layernorm,
            post_attention_layernorm=post_attention_layernorm,
            attention_conv=attention_conv,
            mlp_conv=mlp_conv,
            q_proj=q_proj,
            kv_proj=kv_proj,
            qkv_proj=qkv_proj,
            o_proj=_LinearProj(o_raw, quantize_q8=quantize_q8, bits=bits),
            q_norm=q_norm,
            k_norm=k_norm,
            gate_up_proj=_LinearProj(gu_raw, quantize_q8=quantize_q8, bits=bits),
            down_proj=_LinearProj(down_raw, quantize_q8=quantize_q8, bits=bits),
        )

    def arrays(self) -> List[mx.array]:
        arrs: List[mx.array] = [
            self.input_layernorm,
            self.post_attention_layernorm,
            self.q_norm,
            self.k_norm,
        ]
        if self.attention_conv is not None:
            arrs.extend(self.attention_conv.arrays())
        if self.mlp_conv is not None:
            arrs.extend(self.mlp_conv.arrays())
        if self._owns_fused_qkv and self.qkv_proj is not None:
            arrs.extend(self.qkv_proj.arrays())
        else:
            arrs.extend(self.q_proj.arrays())
            arrs.extend(self.kv_proj.arrays())
        arrs.extend(self.o_proj.arrays())
        arrs.extend(self.gate_up_proj.arrays())
        arrs.extend(self.down_proj.arrays())
        return arrs

    def project_context_kv(
        self,
        ctx_h: mx.array,
        cfg: DFlashConfig,
        pos_offset: int,
    ) -> Tuple[mx.array, mx.array]:
        """Project `ctx_h [1, N, H]` to rotated K and V `[1, num_kv_heads, N, head_dim]`."""
        n = int(ctx_h.shape[1])
        n_kv = cfg.num_key_value_heads
        d = cfg.head_dim

        kv = self.kv_proj(ctx_h)
        if dflash_fused_kernels_enabled() and d == 128:
            return dflash_ctx_kv_prep(
                kv,
                self.k_norm,
                int(pos_offset),
                n_kv,
                d,
                cfg.rope_theta,
                eps=cfg.rms_norm_eps,
            )

        kv_w = n_kv * d
        k_raw = kv[:, :, :kv_w].reshape(1, n, n_kv, d)
        v_raw = kv[:, :, kv_w:].reshape(1, n, n_kv, d)

        k_normed = _rms_norm(k_raw, self.k_norm, cfg.rms_norm_eps).transpose(0, 2, 1, 3)
        k_rot = mx.fast.rope(
            k_normed,
            dims=d,
            traditional=False,
            base=cfg.rope_theta,
            scale=1.0,
            offset=int(pos_offset),
        )
        v_t = v_raw.transpose(0, 2, 1, 3)
        return k_rot, v_t

    def forward_block(
        self,
        hidden: mx.array,
        slot_kv: Tuple[Optional[mx.array], Optional[mx.array]],
        cfg: DFlashConfig,
        attn_scale: float,
        pos_offset: int,
        *,
        ctx_len: Optional[int] = None,
    ) -> mx.array:
        """Run one draft decoder layer over `[1, block, H]` attending to `slot_kv` + self block."""
        b_len = int(hidden.shape[1])
        n_q = cfg.num_attention_heads
        n_kv = cfg.num_key_value_heads
        d = cfg.head_dim
        kv_w = n_kv * d
        eps = cfg.rms_norm_eps
        fused = dflash_fused_kernels_enabled()

        x = _rms_norm(hidden, self.input_layernorm, eps)
        attn_d1: Optional[mx.array] = None
        if self.attention_conv is not None:
            x, attn_d1 = self.attention_conv.prepare(x)

        qkv_lin = self._get_qkv_proj() if (fused and d == 128) else None
        if qkv_lin is not None:
            qkv = qkv_lin(x)
            q_rot, k_rot, v_t = dflash_qkv_prep(
                qkv,
                self.q_norm,
                self.k_norm,
                int(pos_offset),
                n_q,
                n_kv,
                d,
                cfg.rope_theta,
                eps=eps,
            )
        else:
            q_raw = self.q_proj(x).reshape(1, b_len, n_q, d)
            kv = self.kv_proj(x)
            k_raw = kv[:, :, :kv_w].reshape(1, b_len, n_kv, d)
            v_raw = kv[:, :, kv_w:].reshape(1, b_len, n_kv, d)

            q_rot = mx.fast.rope(
                _rms_norm(q_raw, self.q_norm, eps).transpose(0, 2, 1, 3),
                dims=d,
                traditional=False,
                base=cfg.rope_theta,
                scale=1.0,
                offset=int(pos_offset),
            )
            k_rot = mx.fast.rope(
                _rms_norm(k_raw, self.k_norm, eps).transpose(0, 2, 1, 3),
                dims=d,
                traditional=False,
                base=cfg.rope_theta,
                scale=1.0,
                offset=int(pos_offset),
            )
            v_t = v_raw.transpose(0, 2, 1, 3)

        ck, cv = slot_kv
        eff_ctx = int(ctx_len) if ctx_len is not None else (int(ck.shape[2]) if ck is not None else 0)
        if (
            fused
            and ck is not None
            and cv is not None
            and eff_ctx > 0
            and d == 128
            and n_q == n_kv * 8
            and b_len <= 16
        ):
            merged = dflash_ring_attn(
                q_rot,
                ck,
                cv,
                k_rot,
                v_t,
                eff_ctx,
                attn_scale,
                is_causal=cfg.is_causal,
            )
        else:
            if ck is not None and cv is not None and eff_ctx > 0:
                ck_v = ck[:, :, :eff_ctx, :] if eff_ctx < int(ck.shape[2]) else ck
                cv_v = cv[:, :, :eff_ctx, :] if eff_ctx < int(cv.shape[2]) else cv
                k_full = mx.concatenate([ck_v, k_rot], axis=2)
                v_full = mx.concatenate([cv_v, v_t], axis=2)
            else:
                k_full = k_rot
                v_full = v_t

            # MLX `"causal"` aligns bottom-right so query i attends to all ctx_len prefix keys + block keys 0..i.
            mask = "causal" if cfg.is_causal else None
            attn = mx.fast.scaled_dot_product_attention(
                q_rot, k_full, v_full, scale=attn_scale, mask=mask
            )
            merged = attn.transpose(0, 2, 1, 3).reshape(1, b_len, n_q * d)

        attn_out = self.o_proj(merged)
        if self.attention_conv is not None and attn_d1 is not None:
            after_attn = self.attention_conv.finish(attn_out, attn_d1, residual=hidden)
        else:
            after_attn = hidden + attn_out

        x_mlp = _rms_norm(after_attn, self.post_attention_layernorm, eps)
        mlp_d1: Optional[mx.array] = None
        if self.mlp_conv is not None:
            x_mlp, mlp_d1 = self.mlp_conv.prepare(x_mlp)
        gu = self.gate_up_proj(x_mlp)
        if fused:
            act = dflash_swiglu_split(gu)
        else:
            gate, up = mx.split(gu, 2, axis=-1)
            act = nn.silu(gate) * up
        mlp_out = self.down_proj(act)
        if self.mlp_conv is not None and mlp_d1 is not None:
            return self.mlp_conv.finish(mlp_out, mlp_d1, residual=after_attn)
        return after_attn + mlp_out


# ==============================================================================
# 5. Low-Rank Bilinear CandidateSelector & Lattice Walk
# ==============================================================================


@dataclass
class SelectedDraftPath:
    """Selected draft path and per-slot proposal distribution (for lossless stochastic verification)."""

    tokens: List[int]
    candidate_ids: List[List[int]]
    q_rows: List[List[float]]
    slot0_prob: Optional[float] = None
    unary_logits: Optional[List[List[float]]] = None
    pair_scores: Optional[Any] = None


def walk_lattice(
    cand_ids: Sequence[Sequence[int]],
    unary_logits: Sequence[Sequence[float]],
    pair_scores: np.ndarray | Sequence[Any],
    temperature: float = 0.0,
    rng: Optional[Any] = None,
    *,
    uniforms: Optional[Sequence[float]] = None,
    return_lattice: bool = False,
) -> SelectedDraftPath:
    """Walk the unary + bilinear transition lattice greedily (`temp <= 0`) or stochastically (`temp > 0`).

    `pair_scores` may be shaped `[S, K, K]` or flat `[S * K * K]`, indexed as
    `pair_scores[slot, prev_cand_idx, cur_cand_idx]`.
    When `return_lattice=True`, attaches `unary_logits` and flattened `float32` `pair_scores`
    onto `SelectedDraftPath` for adaptive speculative tree construction.
    """
    slots = len(cand_ids)
    k = len(cand_ids[0]) if slots > 0 else 0
    if slots == 0 or k == 0:
        return SelectedDraftPath(
            tokens=[],
            candidate_ids=[],
            q_rows=[],
            slot0_prob=None,
            unary_logits=[] if return_lattice else None,
            pair_scores=np.empty((0,), dtype=np.float32) if return_lattice else None,
        )

    pair_np = np.asarray(pair_scores, dtype=np.float32).reshape(slots, k, k)
    greedy = float(temperature) <= 0.0
    inv_t = 1.0 if greedy else (1.0 / max(float(temperature), 1e-5))

    tokens: List[int] = []
    q_rows: List[List[float]] = []
    slot0_prob: Optional[float] = None
    prev_idx = 0

    for s in range(slots):
        u_row = unary_logits[s]
        p_row = pair_np[s, prev_idx]
        row_scores = [float(u_row[c]) + float(p_row[c]) for c in range(k)]

        if greedy:
            best = 0
            best_score = row_scores[0]
            for c in range(1, k):
                if row_scores[c] > best_score:
                    best = c
                    best_score = row_scores[c]
            if s == 0:
                if math.isfinite(best_score):
                    denom = sum(
                        math.exp(v - best_score) for v in row_scores if math.isfinite(v)
                    )
                    slot0_prob = (1.0 / denom) if denom > 0.0 else 1.0
                else:
                    slot0_prob = None
            q_row = [0.0] * k
            q_row[best] = 1.0
            chosen = best
        else:
            max_v = max(row_scores)
            exps = [math.exp((v - max_v) * inv_t) for v in row_scores]
            total = sum(exps)
            if total > 0.0:
                inv_sum = 1.0 / total
                probs = [e * inv_sum for e in exps]
            else:
                probs = [1.0 / k] * k

            if uniforms is not None and s < len(uniforms):
                u = float(uniforms[s])
            else:
                u = _draw_uniform(rng)
            if u < 0.0:
                u = 0.0
            elif u >= 1.0:
                u = math.nextafter(1.0, 0.0)

            cdf = 0.0
            chosen = -1
            for c, p in enumerate(probs):
                if p > 0.0:
                    chosen = c
                cdf += p
                if u < cdf:
                    chosen = c
                    break
            if chosen < 0:
                chosen = k - 1
            if s == 0:
                slot0_prob = float(probs[chosen])
            q_row = probs

        tokens.append(int(cand_ids[s][chosen]))
        q_rows.append(q_row)
        prev_idx = chosen

    return SelectedDraftPath(
        tokens=tokens,
        candidate_ids=[[int(x) for x in row] for row in cand_ids],
        q_rows=q_rows,
        slot0_prob=slot0_prob,
        unary_logits=[[float(x) for x in row] for row in unary_logits] if return_lattice else None,
        pair_scores=np.ascontiguousarray(pair_np, dtype=np.float32).reshape(-1)
        if return_lattice
        else None,
    )


class CandidateSelector:
    """Low-rank bilinear `CandidateSelector` scoring adjacent proposal transitions in 1 GPU sync."""

    def __init__(
        self,
        hidden_projection_weight: mx.array,
        predecessor_codebook: mx.array,
        successor_codebook: mx.array,
        *,
        rank: int,
        top_k: int = 16,
        output_multiplier: float = 1.0,
        softcap: Optional[float] = None,
        quantize_codebooks_q8: bool = False,
        codebook_group_size: int = 64,
    ) -> None:
        self.rank = int(rank)
        self.top_k = int(top_k)
        self.output_multiplier = float(output_multiplier)
        self.softcap = float(softcap) if softcap is not None else None
        self.hidden_projection = _LinearProj(hidden_projection_weight, quantize_q8=False)
        self.codebook_group_size = int(codebook_group_size)
        if quantize_codebooks_q8 and (self.rank % self.codebook_group_size == 0):
            pq, ps, pb = mx.quantize(
                predecessor_codebook,
                group_size=self.codebook_group_size,
                bits=8,
                mode="affine",
            )
            sq, ss, sb = mx.quantize(
                successor_codebook,
                group_size=self.codebook_group_size,
                bits=8,
                mode="affine",
            )
            self.codebooks_quantized_q8 = True
            self.predecessor_codebook: Optional[mx.array] = None
            self.successor_codebook: Optional[mx.array] = None
            self.pred_q: Optional[mx.array] = pq
            self.pred_s: Optional[mx.array] = ps
            self.pred_b: Optional[mx.array] = pb
            self.succ_q: Optional[mx.array] = sq
            self.succ_s: Optional[mx.array] = ss
            self.succ_b: Optional[mx.array] = sb
        else:
            self.codebooks_quantized_q8 = False
            self.predecessor_codebook = predecessor_codebook
            self.successor_codebook = successor_codebook
            self.pred_q = None
            self.pred_s = None
            self.pred_b = None
            self.succ_q = None
            self.succ_s = None
            self.succ_b = None

    @classmethod
    def from_weights(
        cls,
        weights: Dict[str, mx.array],
        cfg: DFlashConfig,
        *,
        quantize_codebooks_q8: bool = False,
    ) -> "CandidateSelector":
        hp_w = weights.pop("candidate_selector.hidden_projection.weight")
        pred = weights.pop("candidate_selector.predecessor_codebook")
        succ = weights.pop("candidate_selector.successor_codebook")
        rank = cfg.selector_rank if cfg.selector_rank > 0 else int(hp_w.shape[0])
        return cls(
            hp_w,
            pred,
            succ,
            rank=rank,
            top_k=cfg.selector_top_k,
            output_multiplier=cfg.output_multiplier,
            softcap=cfg.final_logit_softcapping,
            quantize_codebooks_q8=quantize_codebooks_q8,
        )

    def arrays(self) -> List[mx.array]:
        if self.codebooks_quantized_q8:
            assert (
                self.pred_q is not None
                and self.pred_s is not None
                and self.pred_b is not None
                and self.succ_q is not None
                and self.succ_s is not None
                and self.succ_b is not None
            )
            return [
                *self.hidden_projection.arrays(),
                self.pred_q,
                self.pred_s,
                self.pred_b,
                self.succ_q,
                self.succ_s,
                self.succ_b,
            ]
        assert self.predecessor_codebook is not None and self.successor_codebook is not None
        return [
            *self.hidden_projection.arrays(),
            self.predecessor_codebook,
            self.successor_codebook,
        ]

    def select_path(
        self,
        logits: mx.array,
        hs: mx.array,
        anchor: int,
        *,
        temperature: float = 0.0,
        rng: Optional[Any] = None,
        uniforms: Optional[Sequence[float]] = None,
        shortlist_row_ids: Optional[mx.array] = None,
        return_lattice: bool = False,
    ) -> SelectedDraftPath:
        """Score unary top-K candidates from `logits [1, S, V]` & `hs [1, S, H]` and walk lattice."""
        if logits.ndim != 3 or int(logits.shape[0]) != 1:
            raise ValueError(f"CandidateSelector expects logits [1, S, V], got {logits.shape}")
        slots = int(hs.shape[1])
        vocab = int(logits.shape[2])
        if slots <= 0 or vocab <= 0:
            raise ValueError(f"CandidateSelector requires slots > 0 and vocab > 0, got {slots}, {vocab}")

        k = min(self.top_k, vocab)
        used_parallel_topk = bool(k < vocab and dflash_parallel_topk_enabled() and k <= 32)
        if used_parallel_topk:
            raw_vals, raw_idx_u32 = parallel_topk(
                logits[0], k=k, axis=-1, sanitize_nonfinite=True
            )
            raw_idx = raw_idx_u32.astype(mx.int32)
        else:
            logits_f32 = logits[0].astype(mx.float32)
            logits_f32 = mx.where(
                mx.isfinite(logits_f32),
                logits_f32,
                mx.array(-float("inf"), dtype=mx.float32),
            )
            if k < vocab:
                raw_idx = mx.argpartition(-logits_f32, kth=k - 1, axis=-1)[:, :k].astype(mx.int32)
                raw_vals = mx.take_along_axis(logits_f32, raw_idx, axis=-1)
            else:
                raw_idx = mx.broadcast_to(mx.arange(vocab, dtype=mx.int32)[None, :], (slots, vocab))
                raw_vals = logits_f32

        if self.output_multiplier != 1.0:
            raw_vals = raw_vals * float(self.output_multiplier)
        if self.softcap is not None and self.softcap > 0.0:
            raw_vals = mx.tanh(raw_vals / float(self.softcap)) * float(self.softcap)

        # Map compact shortlist indices back to real vocabulary token IDs on GPU
        # before codebook lookup so the entire propose_block + selector runs in 1 GPU sync.
        token_idx = (
            shortlist_row_ids[raw_idx].astype(mx.int32)
            if shortlist_row_ids is not None
            else raw_idx
        )

        # Compute bilinear pair scores directly on GPU from raw top-K indices so the entire
        # propose_block + selector runs in ONE single GPU sync.
        if dflash_fused_kernels_enabled() and not self.codebooks_quantized_q8:
            assert self.predecessor_codebook is not None and self.successor_codebook is not None
            h_proj_2d = self.hidden_projection(hs).reshape(slots, self.rank)
            pair_raw = dflash_pair_from_cands(
                token_idx,
                h_proj_2d,
                self.predecessor_codebook,
                self.successor_codebook,
                anchor_id=int(anchor),
            )
        else:
            anchor_row = mx.full((1, k), int(anchor), dtype=mx.int32)
            pred_t = (
                mx.concatenate([anchor_row, token_idx[:-1]], axis=0) if slots > 1 else anchor_row
            )
            succ_t = token_idx

            if self.codebooks_quantized_q8:
                assert (
                    self.pred_q is not None
                    and self.pred_s is not None
                    and self.pred_b is not None
                    and self.succ_q is not None
                    and self.succ_s is not None
                    and self.succ_b is not None
                )
                preds = mx.dequantize(
                    self.pred_q[pred_t],
                    self.pred_s[pred_t],
                    self.pred_b[pred_t],
                    group_size=self.codebook_group_size,
                    bits=8,
                    mode="affine",
                )
                succs = mx.dequantize(
                    self.succ_q[succ_t],
                    self.succ_s[succ_t],
                    self.succ_b[succ_t],
                    group_size=self.codebook_group_size,
                    bits=8,
                    mode="affine",
                )
            else:
                assert self.predecessor_codebook is not None and self.successor_codebook is not None
                preds = self.predecessor_codebook[pred_t]  # [S, K, R]
                succs = self.successor_codebook[succ_t]  # [S, K, R]
            h_proj = self.hidden_projection(hs).reshape(slots, 1, self.rank).astype(preds.dtype)
            scaled = preds * h_proj  # [S, K, R]
            pair_raw = mx.matmul(scaled, succs.transpose(0, 2, 1)).astype(mx.float32)  # [S, K, K]

        mx.eval(token_idx, raw_vals, pair_raw)

        raw_idx_list = token_idx.tolist()
        raw_vals_list = raw_vals.tolist()
        pair_raw_np = np.asarray(pair_raw, dtype=np.float32)

        # `parallel_topk` already emits exact `(unary desc, token_id asc)` order (and
        # `shortlist_row_ids` is strictly monotonic), so skip redundant CPU sort + np.ix_
        # permutation whenever scaling cannot introduce new ties (`out_mult > 0` and no softcap).
        already_sorted = (
            used_parallel_topk
            and self.output_multiplier > 0.0
            and (self.softcap is None or self.softcap <= 0.0)
        )
        if already_sorted:
            cand_ids = [[int(x) for x in row] for row in raw_idx_list]
            unary_logits = [[float(x) for x in row] for row in raw_vals_list]
            pair_sorted = pair_raw_np
        else:
            perms: List[List[int]] = []
            cand_ids = []
            unary_logits = []
            for s in range(slots):
                r_ids = raw_idx_list[s]
                r_vals = raw_vals_list[s]
                order = sorted(range(k), key=lambda c: (-float(r_vals[c]), int(r_ids[c])))
                perms.append(order)
                cand_ids.append([int(r_ids[c]) for c in order])
                unary_logits.append([float(r_vals[c]) for c in order])

            pair_sorted = np.empty((slots, k, k), dtype=np.float32)
            p0 = np.asarray(perms[0], dtype=np.intp)
            pair_sorted[0, :, :] = pair_raw_np[0, 0, p0][None, :]
            for s in range(1, slots):
                prev_p = np.asarray(perms[s - 1], dtype=np.intp)
                cur_p = np.asarray(perms[s], dtype=np.intp)
                pair_sorted[s] = pair_raw_np[s][np.ix_(prev_p, cur_p)]

        return walk_lattice(
            cand_ids,
            unary_logits,
            pair_sorted,
            temperature=temperature,
            rng=rng,
            uniforms=uniforms,
            return_lattice=return_lattice,
        )


# ==============================================================================
# 6. Complete CoastlineQwen4DFlashDrafter & Checkpoint Loader
# ==============================================================================


class CoastlineQwen4DFlashDrafter:
    """`DFlash2` 5-layer block-diffusion speculative drafter for `CoastlineQwen4Model`.

    Shares the target model's `embed_tokens` and `lm_head` at runtime.
    """

    def __init__(
        self,
        config: DFlashConfig,
        *,
        fc: _LinearProj,
        hidden_norm: mx.array,
        layers: List[DFlashDecoderLayer],
        norm: mx.array,
        selector: CandidateSelector,
        quantized_q8: bool = True,
        quant_mode: Optional[str] = None,
        tap_mode: str = "post_next_hc_mix",
    ) -> None:
        if tap_mode not in VALID_TAP_MODES:
            raise ValueError(f"Unsupported tap_mode={tap_mode!r}; expected one of {VALID_TAP_MODES}")
        self.config = config
        self.tap_mode = str(tap_mode)
        self.quant_mode = str(quant_mode) if quant_mode is not None else ("q8" if quantized_q8 else "bf16")
        self.quantized_q8 = bool(self.quant_mode == "q8")
        self.fc = fc
        self.hidden_norm = hidden_norm
        self.layers = layers
        self.norm = norm
        self.selector = selector
        self.attn_scale = float(config.head_dim) ** -0.5
        # Cached constant tiled MASK embedding `[1, B-1, H]` keyed by `id(target_model)`.
        self.mask_tiled_cache: Optional[Tuple[int, mx.array]] = None

    @classmethod
    def from_weights(
        cls,
        config: DFlashConfig,
        weights: Dict[str, mx.array],
        *,
        quantize_q8: bool = True,
        quant_mode: Optional[str] = None,
        tap_mode: str = "post_next_hc_mix",
        eval_per_layer: bool = False,
    ) -> "CoastlineQwen4DFlashDrafter":
        """Construct `CoastlineQwen4DFlashDrafter` from an in-memory weight dict (mutates `weights`)."""
        if quant_mode is not None:
            eff_quant = resolve_dflash_quant(quant_mode)
        elif not quantize_q8:
            eff_quant = "bf16"
        else:
            eff_quant = resolve_dflash_quant()
        use_quant = eff_quant in ("q8", "q4")
        linear_bits = 4 if eff_quant == "q4" else 8
        quant_cb_q8 = eff_quant == "q4"

        fc = _LinearProj(weights.pop("fc.weight"), quantize_q8=use_quant, bits=linear_bits)
        hidden_norm = weights.pop("hidden_norm.weight")
        norm = weights.pop("norm.weight")
        selector = CandidateSelector.from_weights(
            weights, config, quantize_codebooks_q8=quant_cb_q8
        )

        layers: List[DFlashDecoderLayer] = []
        for idx in range(config.num_hidden_layers):
            layer = DFlashDecoderLayer.from_weights(
                weights, idx, config, quantize_q8=use_quant, bits=linear_bits
            )
            if eval_per_layer:
                mx.eval(layer.arrays())
                mx.clear_cache()
            layers.append(layer)

        drafter = cls(
            config,
            fc=fc,
            hidden_norm=hidden_norm,
            layers=layers,
            norm=norm,
            selector=selector,
            quantized_q8=(eff_quant == "q8"),
            quant_mode=eff_quant,
            tap_mode=tap_mode,
        )
        return drafter

    @property
    def state(self) -> List[mx.array]:
        """Flat list of all underlying MLX parameter arrays (compatible with `mx.eval(drafter.state)`)."""
        arrs: List[mx.array] = [
            *self.fc.arrays(),
            self.hidden_norm,
            self.norm,
            *self.selector.arrays(),
        ]
        for layer in self.layers:
            arrs.extend(layer.arrays())
        return arrs

    def make_ring(self) -> DFlashKvRing:
        """Allocate a fresh constant-size sliding-window `DFlashKvRing`."""
        return DFlashKvRing.from_config(self.config)

    def append_context_hidden(
        self,
        target_hidden: mx.array,
        ring: DFlashKvRing,
        *,
        lazy: bool = False,
    ) -> None:
        """Project concatenated target tap features `[1, N, K * H]` and append into `ring`.

        Trims the sliding window to `<= ring.max_ctx_tokens` (`2040`). When `lazy=True`,
        defers GPU synchronization so the next `propose_block` evaluates the ring update in
        the same Metal command buffer.
        """
        if target_hidden.ndim != 3 or int(target_hidden.shape[0]) != 1:
            raise ValueError(
                f"DFlash2 target_hidden expects shape [1, N, K*H], got {target_hidden.shape}"
            )
        n_total = int(target_hidden.shape[1])
        if n_total == 0:
            return
        expected_w = len(self.config.target_layer_ids) * self.config.hidden_size
        width = int(target_hidden.shape[2])
        if width != expected_w:
            raise ValueError(
                f"DFlash2 target_hidden width {width} != expected {expected_w}"
            )

        max_ctx = ring.max_ctx_tokens
        skip = max(0, n_total - max_ctx)
        n = n_total - skip
        start_pos = ring.seq_pos + skip
        trimmed = target_hidden[:, skip:, :] if skip > 0 else target_hidden

        projected = self.fc(trimmed)
        ctx_h = _rms_norm(projected, self.hidden_norm, self.config.rms_norm_eps)

        if skip > 0:
            write_pos = 0
            prev_ctx = 0
        else:
            write_pos = ring.write_head
            prev_ctx = ring.ctx_len

        first = min(n, max_ctx - write_pos)
        new_ctx_len = min(prev_ctx + n, max_ctx)
        n_kv = self.config.num_key_value_heads
        d = self.config.head_dim

        for i, layer in enumerate(self.layers):
            k_rot, v_t = layer.project_context_kv(ctx_h, self.config, pos_offset=start_pos)
            prev_k, prev_v = ring.layers[i]
            # Drop ring's own reference before slice update so unaliased buffers can donate in-place
            # while snapshots remain 100% CoW-safe via `_ring_slice_update`.
            ring.layers[i] = (None, None)
            if skip > 0 or prev_k is None or prev_v is None or int(prev_k.shape[2]) != max_ctx:
                if n == max_ctx:
                    k_buf, v_buf = k_rot, v_t
                else:
                    k_buf = mx.zeros((1, n_kv, max_ctx, d), dtype=k_rot.dtype)
                    v_buf = mx.zeros((1, n_kv, max_ctx, d), dtype=v_t.dtype)
                    k_buf = _ring_slice_update(k_buf, 0, n, k_rot)
                    v_buf = _ring_slice_update(v_buf, 0, n, v_t)
            elif first == n:
                we = write_pos + n
                k_buf = _ring_slice_update(prev_k, write_pos, we, k_rot)
                v_buf = _ring_slice_update(prev_v, write_pos, we, v_t)
            else:
                rem = n - first
                k_buf = _ring_slice_update(prev_k, write_pos, max_ctx, k_rot[:, :, :first, :])
                v_buf = _ring_slice_update(prev_v, write_pos, max_ctx, v_t[:, :, :first, :])
                k_buf = _ring_slice_update(k_buf, 0, rem, k_rot[:, :, first:, :])
                v_buf = _ring_slice_update(v_buf, 0, rem, v_t[:, :, first:, :])
            ring.layers[i] = (k_buf, v_buf)

        ring.seq_pos = start_pos + n
        ring.ctx_len = new_ctx_len
        ring.write_head = (write_pos + n) % max_ctx

        if not lazy:
            ring.materialize()

    def propose_block(
        self,
        target_model: Any,
        anchor_tok: int,
        ring: DFlashKvRing,
        *,
        temp: float = 0.0,
        rng: Optional[Any] = None,
        uniforms: Optional[Sequence[float]] = None,
        shortlist_tiles: Optional[mx.array] = None,
        shortlist_row_ids: Optional[mx.array] = None,
        return_lattice: bool = False,
    ) -> SelectedDraftPath:
        """Run one parallel DFlash2 block pass on `[anchor, MASK * (block_size - 1)]` without mutating `ring`."""
        block = self.config.block_size
        pos_offset = ring.seq_pos

        # Embed ONLY 1 anchor token and concatenate with cached constant `[1, B-1, H]` MASK embeddings.
        anchor_emb = target_model.embed_tokens(
            mx.array([[int(anchor_tok)]], dtype=mx.int32)
        )  # [1, 1, H]
        if block == 1:
            hidden = anchor_emb
        else:
            target_key = id(target_model)
            if self.mask_tiled_cache is not None and self.mask_tiled_cache[0] == target_key:
                mask_tiled = self.mask_tiled_cache[1]
            else:
                mask_emb = target_model.embed_tokens(
                    mx.array([[int(self.config.mask_token_id)]], dtype=mx.int32)
                )  # [1, 1, H]
                mask_tiled = mx.contiguous(
                    mx.broadcast_to(mask_emb, (1, block - 1, int(mask_emb.shape[2])))
                )
                mx.eval(mask_tiled)
                self.mask_tiled_cache = (target_key, mask_tiled)
            if mask_tiled.dtype != anchor_emb.dtype:
                mask_tiled = mask_tiled.astype(anchor_emb.dtype)
            hidden = mx.concatenate([anchor_emb, mask_tiled], axis=1)

        for layer, slot_kv in zip(self.layers, ring.layers):
            hidden = layer.forward_block(
                hidden,
                slot_kv,
                self.config,
                self.attn_scale,
                pos_offset,
                ctx_len=ring.ctx_len,
            )

        normed = _rms_norm(hidden, self.norm, self.config.rms_norm_eps)
        proposal_hs = normed[:, 1:, :]  # [1, block_size - 1, H]
        if shortlist_tiles is not None and hasattr(target_model.lm_head, "forward_shortlist"):
            logits = target_model.lm_head.forward_shortlist(proposal_hs, shortlist_tiles)
            row_ids = (
                shortlist_row_ids
                if shortlist_row_ids is not None
                else shortlist_tiles_to_row_ids(shortlist_tiles).astype(mx.int32)
            )
        else:
            logits = target_model.lm_head(proposal_hs)  # [1, block_size - 1, V]
            row_ids = None
        return self.selector.select_path(
            logits,
            proposal_hs,
            int(anchor_tok),
            temperature=temp,
            rng=rng,
            uniforms=uniforms,
            shortlist_row_ids=row_ids,
            return_lattice=return_lattice,
        )


def _load_safetensors_dir(dflash_path: Path) -> Dict[str, mx.array]:
    """Load single or sharded `.safetensors` from `dflash_path` using `.absolute()` paths."""
    index_path = dflash_path / "model.safetensors.index.json"
    weights: Dict[str, mx.array] = {}
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map") or {}
        shards = sorted(set(weight_map.values()))
        if not shards:
            raise FileNotFoundError(f"No shards listed in {index_path}")
        for shard in shards:
            shard_path = (dflash_path / shard).absolute()
            weights.update(mx.load(str(shard_path)))
        return weights

    single = (dflash_path / "model.safetensors").absolute()
    if single.is_file():
        weights.update(mx.load(str(single)))
        return weights

    sf_files = sorted(f.absolute() for f in dflash_path.glob("*.safetensors"))
    if not sf_files:
        raise FileNotFoundError(f"No .safetensors files found in DFlash2 directory {dflash_path}")
    for sf in sf_files:
        weights.update(mx.load(str(sf)))
    return weights


def load_qwen4_dflash(
    dflash_dir: str | Path,
    *,
    quantize_q8: bool = True,
    quant_mode: Optional[str] = None,
    tap_mode: str = "post_next_hc_mix",
    verbose: bool = True,
) -> CoastlineQwen4DFlashDrafter:
    """Load `CoastlineQwen4DFlashDrafter` from a local directory or Hugging Face repo ID.

    Uses `Path.absolute()` (never `Path.resolve()`) so HF cache symlinks stay intact.
    Respects `COASTLINE_DFLASH_QUANT` (`"q8"` default, `"q4"` = Q4-G64 decoder/fc +
    Q8-G64 selector codebooks saving ~247 MB RAM, or `"bf16"`). Explicit `quantize_q8=False`
    keeps `"bf16"` unless `quant_mode` is explicitly specified.
    """
    if tap_mode not in VALID_TAP_MODES:
        raise ValueError(f"Unsupported tap_mode={tap_mode!r}; expected one of {VALID_TAP_MODES}")

    if quant_mode is not None:
        eff_quant = resolve_dflash_quant(quant_mode)
    elif not quantize_q8:
        eff_quant = "bf16"
    else:
        eff_quant = resolve_dflash_quant()

    t0 = time.perf_counter()
    p = Path(dflash_dir).expanduser().absolute()
    if not p.is_dir():
        from huggingface_hub import snapshot_download  # type: ignore

        local_dir = snapshot_download(
            repo_id=str(dflash_dir),
            allow_patterns=["*.safetensors", "*.json", "LICENSE", "README.md"],
        )
        p = Path(local_dir).absolute()

    config = DFlashConfig.from_dir(p)
    weights = _load_safetensors_dir(p)

    drafter = CoastlineQwen4DFlashDrafter.from_weights(
        config,
        weights,
        quantize_q8=(eff_quant == "q8"),
        quant_mode=eff_quant,
        tap_mode=tap_mode,
        eval_per_layer=True,
    )
    weights.clear()
    gc.collect()
    mx.eval(drafter.state)
    mx.clear_cache()
    mx.synchronize()

    if verbose:
        wall = time.perf_counter() - t0
        q_label = (
            "q4-g64+cb-q8"
            if eff_quant == "q4"
            else ("q8-g64" if eff_quant == "q8" else "bf16")
        )
        print(
            f"[Coastline DFlash2] Loaded {p.name} "
            f"({config.num_hidden_layers}L, L={config.block_size}, {q_label}, tap={tap_mode}) "
            f"in {wall:.2f}s | active={_get_active_gb():.2f} GB"
        )
    return drafter


# ==============================================================================
# 7. Adaptive DFlash2 <-> L=1 Controller & Speculative Telemetry
# ==============================================================================


class DFlashAdaptiveController:
    """Hardware-bandwidth-invariant adaptive controller (`DFlash2 L=8` <-> `L=1` fallback).

    Port of `oxil v0.1.8` `oxil-models/src/qwen4/adaptive_policy.rs`:
      - Tracks `ema_accept` and windowed acceptance length vs measured `(df_step_secs / l1_ema_secs)`.
      - Stochastic (`temp > 0`) hysteresis: `window=10` (`DFLASH_STOCHASTIC_EVAL_WINDOW`) and
        requires `df_low_streak >= 2` consecutive low windows before dropping DFlash2.
      - Long `<tool_call>` re-probe: resets `l1_steps_since_probe` ONLY on `<tool_call>` /
        `</tool_call>` boundaries so long `write`/`edit` tool calls (>24 steps) re-probe DFlash2
        with `code_like = in_code_fence or in_tool_call` tolerance.
      - Fenced code exponential backoff `12 -> 24 -> 48`, max backoff cap `48` (reset to `12`
        on passing window in code, `24` outside code).
      - Cold-window backoff guard: only doubles backoff when `l1_ema_secs is not None`.
      - `observe_lookup(...)`: synchronizes `<tool_call>` / code-fence flags without blaming
        DFlash2's window, switching cleanly to `L=1` (`backoff_probe=False`) on `<tool_call>`.
      - Immediately re-engages `DFlash2` on `</think>` or opening triple-backtick code fences.
      - When `enabled=False`, stays unconditionally in `DFlash2`.
    """

    def __init__(
        self,
        first_token: int = -1,
        *,
        enabled: bool = True,
        stochastic: bool = False,
        dflash_eval_window: int = 4,
        dflash_code_eval_window: int = 6,
        dflash_stochastic_eval_window: int = DFLASH_STOCHASTIC_EVAL_WINDOW,
        reprobe_code_interval: int = DFLASH_CODE_REPROBE_INTERVAL,
        reprobe_min_interval: int = DFLASH_REPROBE_MIN_INTERVAL,
        reprobe_max_interval: int = DFLASH_REPROBE_MAX_INTERVAL,
        default_step_time_ratio: float = 3.5,
        ratio_bounds: Tuple[float, float] = (1.8, 5.0),
        switch_to_l1_ratio: float = 0.95,
        switch_to_l1_code_ratio: float = 0.88,
        ema_alpha: float = 0.15,
    ) -> None:
        self.enabled = bool(enabled)
        self.stochastic = bool(stochastic)
        self.dflash_eval_window = max(1, int(dflash_eval_window))
        self.dflash_code_eval_window = max(1, int(dflash_code_eval_window))
        self.dflash_stochastic_eval_window = max(1, int(dflash_stochastic_eval_window))
        self.reprobe_code_interval = max(1, int(reprobe_code_interval))
        self.reprobe_min_interval = max(1, int(reprobe_min_interval))
        self.reprobe_max_interval = max(self.reprobe_min_interval, int(reprobe_max_interval))
        self.default_step_time_ratio = float(default_step_time_ratio)
        self.ratio_bounds = (float(ratio_bounds[0]), float(ratio_bounds[1]))
        self.switch_to_l1_ratio = float(switch_to_l1_ratio)
        self.switch_to_l1_code_ratio = float(switch_to_l1_code_ratio)
        self.ema_alpha = float(ema_alpha)

        self.in_tool_call: bool = int(first_token) == TOOL_CALL_OPEN_ID
        self.in_code_fence: bool = (not self.in_tool_call) and (int(first_token) in CODE_FENCE_IDS)
        self.in_think: bool = int(first_token) == THINK_OPEN_ID
        self.active_dflash: bool = (not self.enabled) or (not self.in_tool_call)

        self.df_win_steps: int = 0
        self.df_win_toks: int = 0
        self.df_win_secs: float = 0.0
        self.df_windows_passed: int = 0
        self.df_low_streak: int = 0

        self.l1_steps_since_probe: int = 0
        self.reprobe_interval: int = self.reprobe_min_interval
        self.l1_ema_al: float = 1.0
        self.l1_ema_secs: Optional[float] = None
        self.ema_accept: float = float(default_step_time_ratio)
        self.last_top2_margin: Optional[float] = None

    @property
    def use_dflash(self) -> bool:
        return (not self.enabled) or self.active_dflash

    def seed_prompt_context(self, prompt_tail: Sequence[int], first_tok: int) -> None:
        """Seed initial `<think>` state from the prompt tail and `first_tok`.

        Detects an unclosed `<think>` tag at the end of a prompt (e.g.
        `<|im_start|>assistant\\n<think>\\n`) so algorithmic reasoning traces do not
        prematurely eject `DFlash2` on a single low-acceptance window.
        """
        thinking = False
        for tok in prompt_tail:
            tid = int(tok)
            if tid == THINK_OPEN_ID:
                thinking = True
            elif tid == THINK_CLOSE_ID:
                thinking = False
        ft = int(first_tok)
        if ft == THINK_OPEN_ID:
            thinking = True
        elif ft == THINK_CLOSE_ID:
            thinking = False
        self.in_think = thinking

    def update_margin(self, margin: Optional[float]) -> None:
        """Record the latest target top-2 logit margin (`top1 - top2`) at the carry position."""
        if margin is None:
            self.last_top2_margin = None
            return
        m = float(margin)
        if math.isfinite(m) and m >= 0.0:
            self.last_top2_margin = m

    def _reset_dflash_window(self) -> None:
        self.df_win_steps = 0
        self.df_win_toks = 0
        self.df_win_secs = 0.0

    def _switch_to_l1(self, backoff_probe: bool) -> None:
        self.active_dflash = False
        self._reset_dflash_window()
        self.df_windows_passed = 0
        self.df_low_streak = 0
        self.l1_steps_since_probe = 0
        min_iv = (
            self.reprobe_code_interval
            if ((self.in_code_fence or self.in_think) and not self.in_tool_call)
            else self.reprobe_min_interval
        )
        if backoff_probe:
            self.reprobe_interval = min(
                max(self.reprobe_interval * 2, min_iv),
                self.reprobe_max_interval,
            )
        else:
            self.reprobe_interval = min_iv

    def observe_lookup(self, emitted: Sequence[int]) -> bool:
        """Observe tokens emitted by a lookup round without blaming DFlash2's window.

        Keeps `<tool_call>`, `<think>`, and code-fence state synchronized, and switches to `L=1`
        with `backoff_probe=False` if `TOOL_CALL_OPEN_ID` appears.
        """
        saw_tool_open = False
        for tok in emitted:
            tid = int(tok)
            if tid == TOOL_CALL_OPEN_ID:
                self.in_tool_call = True
                saw_tool_open = True
            elif tid == TOOL_CALL_CLOSE_ID:
                self.in_tool_call = False
            elif tid == THINK_OPEN_ID:
                self.in_think = True
            elif tid == THINK_CLOSE_ID:
                self.in_think = False
            elif (not self.in_tool_call) and (tid in CODE_FENCE_IDS):
                self.in_code_fence = not self.in_code_fence

        if not self.enabled:
            return False

        if saw_tool_open:
            self._switch_to_l1(backoff_probe=False)
            return True

        return False

    def observe_dflash(self, emitted: Sequence[int], step_secs: float) -> bool:
        """Record one completed DFlash2 cycle; returns `True` if switching to `L=1`."""
        n_emitted = len(emitted)
        self.ema_accept = (1.0 - self.ema_alpha) * self.ema_accept + self.ema_alpha * float(n_emitted)

        saw_tool_open = False
        for tok in emitted:
            tid = int(tok)
            if tid == TOOL_CALL_OPEN_ID:
                self.in_tool_call = True
                saw_tool_open = True
            elif tid == TOOL_CALL_CLOSE_ID:
                self.in_tool_call = False
            elif tid == THINK_OPEN_ID:
                self.in_think = True
            elif tid == THINK_CLOSE_ID:
                self.in_think = False
            elif (not self.in_tool_call) and (tid in CODE_FENCE_IDS):
                self.in_code_fence = not self.in_code_fence

        if not self.enabled:
            return False

        if saw_tool_open:
            self._switch_to_l1(backoff_probe=False)
            return True

        self.df_win_steps += 1
        self.df_win_toks += n_emitted
        self.df_win_secs += max(float(step_secs), 1e-6)

        code_like = self.in_code_fence or self.in_tool_call or self.in_think
        require_streak = self.stochastic or (self.in_think and not self.in_tool_call)
        if require_streak:
            eval_win = self.dflash_stochastic_eval_window
            ratio = self.switch_to_l1_code_ratio if code_like else self.switch_to_l1_ratio
        elif code_like:
            eval_win = self.dflash_code_eval_window
            ratio = self.switch_to_l1_code_ratio
        else:
            eval_win = self.dflash_eval_window
            ratio = self.switch_to_l1_ratio

        if self.df_win_steps >= eval_win:
            df_al = self.df_win_toks / float(self.df_win_steps)
            df_step_secs = max(self.df_win_secs / float(self.df_win_steps), 1e-6)
            if self.l1_ema_secs is None:
                time_ratio = self.default_step_time_ratio
            else:
                raw_ratio = df_step_secs / self.l1_ema_secs
                time_ratio = min(max(raw_ratio, self.ratio_bounds[0]), self.ratio_bounds[1])
            min_df_al = self.l1_ema_al * time_ratio * ratio
            self._reset_dflash_window()
            if df_al < min_df_al:
                if require_streak:
                    self.df_low_streak += 1
                    if self.df_low_streak < 2:
                        return False
                # Only back off on a failed re-probe once L=1 latency has actually been observed.
                backoff = (self.df_windows_passed == 0) and (self.l1_ema_secs is not None)
                self._switch_to_l1(backoff_probe=backoff)
                return True
            self.df_low_streak = 0
            self.df_windows_passed += 1
            self.reprobe_interval = (
                self.reprobe_code_interval
                if ((self.in_code_fence or self.in_think) and not self.in_tool_call)
                else self.reprobe_min_interval
            )

        return False

    def observe_l1(self, emitted: Sequence[int], step_secs: float) -> bool:
        """Record one completed `L=1` fallback step; returns `True` if re-engaging `DFlash2`."""
        saw_think_close = False
        saw_tool_open = False
        saw_tool_close = False
        saw_code_open = False

        for tok in emitted:
            tid = int(tok)
            if tid == TOOL_CALL_OPEN_ID:
                self.in_tool_call = True
                saw_tool_open = True
            elif tid == TOOL_CALL_CLOSE_ID:
                self.in_tool_call = False
                saw_tool_close = True
            elif tid == THINK_OPEN_ID:
                self.in_think = True
            elif tid == THINK_CLOSE_ID:
                self.in_think = False
                saw_think_close = True
            elif (not self.in_tool_call) and (tid in CODE_FENCE_IDS):
                self.in_code_fence = not self.in_code_fence
                if self.in_code_fence:
                    saw_code_open = True

        if not self.enabled:
            return False

        step_al = min(max(float(len(emitted)), 1.0), 2.0)
        s = max(float(step_secs), 1e-6)
        self.l1_ema_al = (1.0 - self.ema_alpha) * self.l1_ema_al + self.ema_alpha * step_al
        if self.l1_ema_secs is None:
            self.l1_ema_secs = s
        else:
            self.l1_ema_secs = (1.0 - self.ema_alpha) * self.l1_ema_secs + self.ema_alpha * s

        # Reset probe timer ONLY on `<tool_call>` / `</tool_call>` boundaries so short tool calls
        # stay in L=1 while long `write`/`edit` tool-call bodies (>24 steps) re-probe DFlash2!
        if saw_tool_open or saw_tool_close:
            self.l1_steps_since_probe = 0
        else:
            self.l1_steps_since_probe += 1

        if saw_think_close or saw_code_open:
            self.reprobe_interval = self.reprobe_min_interval

        if (
            not saw_tool_open
            and not saw_tool_close
            and (
                saw_think_close
                or saw_code_open
                or self.l1_steps_since_probe >= self.reprobe_interval
            )
        ):
            self.active_dflash = True
            self._reset_dflash_window()
            self.df_windows_passed = 0
            self.df_low_streak = 0
            self.l1_steps_since_probe = 0
            return True

        return False


@dataclass
class DFlashSpecStats:
    """Telemetry for `speculative_stream_generate_qwen4_dflash`."""

    prompt_tokens: int = 0
    uncached_prompt_tokens: int = 0
    generation_tokens: int = 0
    prompt_sec: float = 0.0
    generation_sec: float = 0.0
    dflash_cycles: int = 0
    lookup_cycles: int = 0
    l1_fallback_steps: int = 0
    total_drafted: int = 0
    total_accepted_draft: int = 0
    lookup_drafted: int = 0
    lookup_accepted: int = 0
    draft_ms: float = 0.0
    verify_ms: float = 0.0
    l1_ms: float = 0.0
    rollback_ms: float = 0.0
    active_memory_gb: float = 0.0
    peak_memory_gb: float = 0.0
    accepted_hist: List[int] = field(default_factory=list)

    @property
    def total_cycles(self) -> int:
        return self.dflash_cycles + self.l1_fallback_steps

    @property
    def neural_cycles(self) -> int:
        return max(0, self.dflash_cycles - self.lookup_cycles)

    @property
    def mean_neural_draft_ms(self) -> float:
        nc = self.neural_cycles
        return self.draft_ms / float(nc) if nc > 0 else 0.0

    @property
    def prompt_tps(self) -> float:
        eff_toks = self.uncached_prompt_tokens if self.uncached_prompt_tokens > 0 else self.prompt_tokens
        return eff_toks / max(self.prompt_sec, 1e-9)

    @property
    def generation_tps(self) -> float:
        toks = (
            max(self.generation_tokens - 1, 1)
            if self.generation_tokens > 1
            else self.generation_tokens
        )
        return toks / max(self.generation_sec, 1e-9)

    @property
    def mean_emitted_per_cycle(self) -> float:
        if self.total_cycles == 0:
            return 0.0
        decode_toks = max(self.generation_tokens - 1, 0)
        return decode_toks / float(self.total_cycles)

    @property
    def acceptance_rate_pct(self) -> float:
        if self.total_drafted == 0:
            return 0.0
        return 100.0 * self.total_accepted_draft / float(self.total_drafted)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "uncached_prompt_tokens": self.uncached_prompt_tokens,
            "generation_tokens": self.generation_tokens,
            "prompt_tps": round(self.prompt_tps, 2),
            "generation_tps": round(self.generation_tps, 2),
            "mean_emitted_per_cycle": round(self.mean_emitted_per_cycle, 3),
            "acceptance_rate_pct": round(self.acceptance_rate_pct, 2),
            "draft_ms": round(self.draft_ms, 2),
            "mean_neural_draft_ms": round(self.mean_neural_draft_ms, 2),
            "verify_ms": round(self.verify_ms, 2),
            "l1_ms": round(self.l1_ms, 2),
            "rollback_ms": round(self.rollback_ms, 3),
            "dflash_cycles": self.dflash_cycles,
            "neural_cycles": self.neural_cycles,
            "lookup_cycles": self.lookup_cycles,
            "l1_fallback_steps": self.l1_fallback_steps,
            "total_cycles": self.total_cycles,
            "total_drafted": self.total_drafted,
            "total_accepted_draft": self.total_accepted_draft,
            "lookup_drafted": self.lookup_drafted,
            "lookup_accepted": self.lookup_accepted,
            "active_memory_gb": round(self.active_memory_gb, 3),
            "peak_memory_gb": round(self.peak_memory_gb, 3),
        }


# ==============================================================================
# 8. Exact Greedy & Stochastic Leviathan Verification Helpers
# ==============================================================================


def verify_greedy_chain(
    drafts: Sequence[int],
    target_argmax: Sequence[int],
) -> Tuple[int, int]:
    """Compare drafted tokens against `target_argmax` and return `(n_accepted, bonus_or_fix)`."""
    n_accepted = 0
    bonus_or_fix = int(target_argmax[0])
    for i, d_tok in enumerate(drafts):
        pred = int(target_argmax[i])
        if pred == int(d_tok):
            n_accepted += 1
            bonus_or_fix = int(target_argmax[i + 1])
        else:
            bonus_or_fix = pred
            break
    return n_accepted, bonus_or_fix


def _sparse_dist_from_topk_row(
    ids: Sequence[int],
    scaled_vals: Sequence[float],
    *,
    top_p: float,
) -> List[Tuple[int, float]]:
    """Build exact FP64 normalized nucleus-filtered sparse distribution `[(id, prob), ...]`."""
    pairs = sorted(
        ((int(tid), float(val)) for tid, val in zip(ids, scaled_vals) if math.isfinite(float(val))),
        key=lambda item: (-item[1], item[0]),
    )
    if not pairs:
        return [(0, 1.0)]

    max_v = pairs[0][1]
    exps = [(tid, math.exp(val - max_v)) for tid, val in pairs]
    total = sum(w for _, w in exps)
    if total <= 0.0:
        return [(pairs[0][0], 1.0)]

    probs = [(tid, w / total) for tid, w in exps]
    if 0.0 < top_p < 1.0:
        cum = 0.0
        keep = len(probs)
        for i, (_, p) in enumerate(probs):
            cum += p
            if cum >= top_p:
                keep = i + 1
                break
        probs = probs[: max(1, keep)]
        norm = sum(p for _, p in probs)
        if norm > 0.0:
            probs = [(tid, p / norm) for tid, p in probs]
    return probs


def _sample_sparse_dist(entries: Sequence[Tuple[int, float]], rng: Any) -> int:
    u = _draw_uniform(rng)
    acc = 0.0
    for tid, p in entries:
        acc += p
        if u <= acc:
            return int(tid)
    return int(entries[0][0]) if entries else 0


def _sample_sparse_residual(
    target_entries: Sequence[Tuple[int, float]],
    q_map: Dict[int, float],
    rng: Any,
) -> int:
    residuals: List[Tuple[int, float]] = []
    total = 0.0
    for tid, p_t in target_entries:
        diff = p_t - q_map.get(tid, 0.0)
        if diff > 0.0:
            total += diff
            residuals.append((tid, diff))
    if total <= 0.0:
        return _sample_sparse_dist(target_entries, rng)
    draw = _draw_uniform(rng) * total
    acc = 0.0
    for tid, w in residuals:
        acc += w
        if draw <= acc:
            return int(tid)
    return int(residuals[0][0])


def verify_stochastic_chain_sparse(
    drafts: Sequence[int],
    candidate_ids: Sequence[Sequence[int]],
    q_rows: Sequence[Sequence[float]],
    target_dists: Sequence[Sequence[Tuple[int, float]]],
    rng: Any,
) -> Tuple[int, int]:
    """Exact Leviathan/Chen rejection sampling against sparse filtered target distributions."""
    n_accepted = 0
    for s, d_tok in enumerate(drafts):
        d = int(d_tok)
        q_map = {int(cid): max(0.0, float(qp)) for cid, qp in zip(candidate_ids[s], q_rows[s])}
        p_map = {int(tid): float(pt) for tid, pt in target_dists[s]}
        q_d = q_map.get(d, 0.0)
        p_d = p_map.get(d, 0.0)
        if p_d > 0.0 and q_d > 0.0 and _draw_uniform(rng) * q_d <= p_d:
            n_accepted += 1
        else:
            fix = _sample_sparse_residual(target_dists[s], q_map, rng)
            return n_accepted, fix
    bonus = _sample_sparse_dist(target_dists[len(drafts)], rng)
    return n_accepted, bonus


def _sample_dense_probs_mx(probs: mx.array, rng: Any) -> int:
    """Sample a token index from a 1D FP32 probability vector using `rng`."""
    probs_np = np.asarray(probs, dtype=np.float64)
    total = float(probs_np.sum())
    if total <= 0.0:
        return int(np.argmax(probs_np))
    u = _draw_uniform(rng) * total
    cdf = np.cumsum(probs_np)
    idx = int(np.searchsorted(cdf, u, side="right"))
    return min(idx, int(probs_np.shape[0]) - 1)


def _penalized_argmax_from_pruned_row(
    ids_row: Sequence[int],
    vals_row: Sequence[float],
    count: int,
    seen_set: Optional[Set[int]],
    penalty: float,
) -> Tuple[int, float, float]:
    """Exact penalized `(top1_id, top1_val, top2_val)` with lowest-ID tie-break from pruned candidates."""
    best_id = -1
    best_v1 = -float("inf")
    best_v2 = -float("inf")
    apply_pen = penalty != 0.0 and bool(seen_set)
    for i in range(int(count)):
        tid = int(ids_row[i])
        v = float(vals_row[i])
        if not math.isfinite(v):
            continue
        if apply_pen and seen_set is not None and tid in seen_set:
            v -= penalty
        if best_id < 0 or v > best_v1 or (v == best_v1 and tid < best_id):
            best_v2 = best_v1
            best_v1 = v
            best_id = tid
        elif v > best_v2:
            best_v2 = v
    if best_id < 0:
        return 0, -float("inf"), -float("inf")
    return best_id, best_v1, best_v2


def _sparse_dist_from_raw_candidates(
    ids_row: Sequence[int],
    vals_row: Sequence[float],
    count: int,
    *,
    temp: float,
    top_p: float,
    top_k: int,
    seen_set: Optional[Set[int]] = None,
    penalty: float = 0.0,
) -> List[Tuple[int, float]]:
    """Build exact FP64 `(temp, top_k, top_p)` sparse distribution from raw unscaled candidates."""
    apply_pen = penalty != 0.0 and bool(seen_set)
    pairs: List[Tuple[int, float]] = []
    for i in range(int(count)):
        v = float(vals_row[i])
        if not math.isfinite(v):
            continue
        tid = int(ids_row[i])
        if apply_pen and seen_set is not None and tid in seen_set:
            v -= penalty
        pairs.append((tid, v))
    if not pairs:
        return [(0, 1.0)]

    pairs.sort(key=lambda item: (-item[1], item[0]))
    tk = int(top_k)
    if 0 < tk < len(pairs):
        pairs = pairs[:tk]

    inv_t = 1.0 / max(float(temp), 1e-5)
    max_raw = pairs[0][1]
    exps = [(tid, math.exp((val - max_raw) * inv_t)) for tid, val in pairs]
    total = sum(w for _, w in exps)
    if total <= 0.0:
        return [(pairs[0][0], 1.0)]

    probs = [(tid, w / total) for tid, w in exps]
    tp = float(top_p)
    if 0.0 < tp < 1.0:
        cum = 0.0
        keep = len(probs)
        for i, (_, p) in enumerate(probs):
            cum += p
            if cum >= tp:
                keep = i + 1
                break
        probs = probs[: max(1, keep)]
        norm = sum(p for _, p in probs)
        if norm > 0.0:
            probs = [(tid, p / norm) for tid, p in probs]
    return probs


def _sample_single_logits_row_with_margin(
    logits_1d: mx.array,
    *,
    temp: float,
    top_p: float,
    top_k: int,
    rng: Optional[Any],
    presence_penalty: float = 0.0,
    seen_tokens: Optional[Set[int]] = None,
    extra_eval: Optional[mx.array] = None,
) -> Tuple[int, Optional[float]]:
    """Sample one token from a `[V]` logits vector and return `(token_id, top2_margin_or_None)`.

    Supports zero-copy Qwen4 reserved-token masking (`valid_vocab = 248077` when `V == 248320`),
    exact `presence_penalty` via `logits_tail_pruned` (with clean GPU `_apply_presence_penalty`
    fallback), `parallel_topk` for `0 < top_k <= 32`, and `logits_tail_pruned` for `top_k == 0`.
    """
    vocab = int(logits_1d.shape[-1])
    valid_v = qwen4_valid_vocab(vocab)
    scan_v = valid_v if valid_v is not None else vocab
    pen = float(presence_penalty or 0.0)
    has_pen = pen != 0.0 and bool(seen_tokens)
    seen_len = len(seen_tokens) if (has_pen and seen_tokens is not None) else 0
    tk = int(top_k)

    if temp <= 0.0:
        if not has_pen:
            tok_arr, v1_arr, v2_arr = parallel_argmax_top2(
                logits_1d, axis=-1, valid_vocab=valid_v
            )
            if extra_eval is not None:
                mx.eval(tok_arr, v1_arr, v2_arr, extra_eval)
            else:
                mx.eval(tok_arr, v1_arr, v2_arr)
            v1 = float(v1_arr.item())
            v2 = float(v2_arr.item())
            margin_raw = v1 - v2
            margin = margin_raw if (math.isfinite(margin_raw) and margin_raw >= 0.0) else None
            return int(tok_arr.item()), margin

        if pen > 0.0 and (1 + seen_len) <= 4096:
            c_ids, c_vals, c_cnts, ovf = logits_tail_pruned(
                logits_1d,
                top_k=0,
                temp=0.0,
                presence_penalty=pen,
                seen_len=seen_len,
                valid_vocab=valid_v,
                max_cands=4096,
            )
            if extra_eval is not None:
                mx.eval(c_ids, c_vals, c_cnts, ovf, extra_eval)
            else:
                mx.eval(c_ids, c_vals, c_cnts, ovf)
            cnt = int(c_cnts[0].item())
            if (not bool(ovf.item())) and 0 < cnt <= 4096:
                tok, v1, v2 = _penalized_argmax_from_pruned_row(
                    c_ids[0].tolist(), c_vals[0].tolist(), cnt, seen_tokens, pen
                )
                margin_raw = v1 - v2
                margin = (
                    margin_raw if (math.isfinite(margin_raw) and margin_raw >= 0.0) else None
                )
                return tok, margin

        # Clean GPU fallback for `penalty < 0`, `1 + seen_len > 4096`, or histogram overflow.
        pen_logits = _apply_presence_penalty(logits_1d, seen_tokens, pen)
        tok_arr, v1_arr, v2_arr = parallel_argmax_top2(
            pen_logits, axis=-1, valid_vocab=valid_v
        )
        if extra_eval is not None:
            mx.eval(tok_arr, v1_arr, v2_arr, extra_eval)
        else:
            mx.eval(tok_arr, v1_arr, v2_arr)
        v1 = float(v1_arr.item())
        v2 = float(v2_arr.item())
        margin_raw = v1 - v2
        margin = margin_raw if (math.isfinite(margin_raw) and margin_raw >= 0.0) else None
        return int(tok_arr.item()), margin

    # Stochastic (`temp > 0.0`)
    if not has_pen:
        if 0 < tk <= 32 and tk < scan_v:
            raw_vals, raw_idx = parallel_topk(
                logits_1d, k=tk, axis=-1, sanitize_nonfinite=True, valid_vocab=valid_v
            )
            if extra_eval is not None:
                mx.eval(raw_idx, raw_vals, extra_eval)
            else:
                mx.eval(raw_idx, raw_vals)
            dist = _sparse_dist_from_raw_candidates(
                raw_idx.tolist(),
                raw_vals.tolist(),
                tk,
                temp=temp,
                top_p=top_p,
                top_k=tk,
            )
            return _sample_sparse_dist(dist, rng), None

        c_ids, c_vals, c_cnts, ovf = logits_tail_pruned(
            logits_1d,
            top_k=max(0, tk),
            temp=temp,
            presence_penalty=0.0,
            seen_len=0,
            valid_vocab=valid_v,
            max_cands=4096,
        )
        if extra_eval is not None:
            mx.eval(c_ids, c_vals, c_cnts, ovf, extra_eval)
        else:
            mx.eval(c_ids, c_vals, c_cnts, ovf)
        cnt = int(c_cnts[0].item())
        if (not bool(ovf.item())) and 0 < cnt <= 4096:
            dist = _sparse_dist_from_raw_candidates(
                c_ids[0].tolist(),
                c_vals[0].tolist(),
                cnt,
                temp=temp,
                top_p=top_p,
                top_k=tk,
            )
            return _sample_sparse_dist(dist, rng), None

        src = logits_1d[:scan_v] if valid_v is not None else logits_1d
        probs = _compute_filtered_probs(src, temp=temp, top_p=top_p, top_k=tk)
        mx.eval(probs)
        return _sample_dense_probs_mx(probs, rng), None

    # Stochastic with `presence_penalty != 0` and non-empty `seen_tokens`
    if pen > 0.0 and tk > 0 and (tk + seen_len) <= 4096:
        c_ids, c_vals, c_cnts, ovf = logits_tail_pruned(
            logits_1d,
            top_k=tk,
            temp=temp,
            presence_penalty=pen,
            seen_len=seen_len,
            valid_vocab=valid_v,
            max_cands=4096,
        )
        if extra_eval is not None:
            mx.eval(c_ids, c_vals, c_cnts, ovf, extra_eval)
        else:
            mx.eval(c_ids, c_vals, c_cnts, ovf)
        cnt = int(c_cnts[0].item())
        if (not bool(ovf.item())) and 0 < cnt <= 4096:
            dist = _sparse_dist_from_raw_candidates(
                c_ids[0].tolist(),
                c_vals[0].tolist(),
                cnt,
                temp=temp,
                top_p=top_p,
                top_k=tk,
                seen_set=seen_tokens,
                penalty=pen,
            )
            return _sample_sparse_dist(dist, rng), None

    # Fallback: apply presence_penalty on GPU first, then prune / topk / dense.
    pen_logits = _apply_presence_penalty(logits_1d, seen_tokens, pen)
    if 0 < tk <= 32 and tk < scan_v:
        raw_vals, raw_idx = parallel_topk(
            pen_logits, k=tk, axis=-1, sanitize_nonfinite=True, valid_vocab=valid_v
        )
        if extra_eval is not None:
            mx.eval(raw_idx, raw_vals, extra_eval)
        else:
            mx.eval(raw_idx, raw_vals)
        dist = _sparse_dist_from_raw_candidates(
            raw_idx.tolist(),
            raw_vals.tolist(),
            tk,
            temp=temp,
            top_p=top_p,
            top_k=tk,
        )
        return _sample_sparse_dist(dist, rng), None

    c_ids, c_vals, c_cnts, ovf = logits_tail_pruned(
        pen_logits,
        top_k=max(0, tk),
        temp=temp,
        presence_penalty=0.0,
        seen_len=0,
        valid_vocab=valid_v,
        max_cands=4096,
    )
    if extra_eval is not None:
        mx.eval(c_ids, c_vals, c_cnts, ovf, extra_eval)
    else:
        mx.eval(c_ids, c_vals, c_cnts, ovf)
    cnt = int(c_cnts[0].item())
    if (not bool(ovf.item())) and 0 < cnt <= 4096:
        dist = _sparse_dist_from_raw_candidates(
            c_ids[0].tolist(),
            c_vals[0].tolist(),
            cnt,
            temp=temp,
            top_p=top_p,
            top_k=tk,
        )
        return _sample_sparse_dist(dist, rng), None

    src = pen_logits[:scan_v] if valid_v is not None else pen_logits
    probs = _compute_filtered_probs(src, temp=temp, top_p=top_p, top_k=tk)
    mx.eval(probs)
    return _sample_dense_probs_mx(probs, rng), None


def _sample_single_logits_row(
    logits_1d: mx.array,
    *,
    temp: float,
    top_p: float,
    top_k: int,
    rng: Optional[Any],
    presence_penalty: float = 0.0,
    seen_tokens: Optional[Set[int]] = None,
    extra_eval: Optional[mx.array] = None,
) -> int:
    """Sample one token from a `[V]` logits vector using exact `(temp, top_p, top_k, presence_penalty)`."""
    tok, _ = _sample_single_logits_row_with_margin(
        logits_1d,
        temp=temp,
        top_p=top_p,
        top_k=top_k,
        rng=rng,
        presence_penalty=presence_penalty,
        seen_tokens=seen_tokens,
        extra_eval=extra_eval,
    )
    return tok


_STATIC_PREFIX_SHORTLIST_CACHE: Dict[int, Tuple[mx.array, mx.array]] = {}


def _get_static_prefix_shortlist_arrays(base_tiles: int) -> Tuple[mx.array, mx.array]:
    """Return cached static `[0..base_tiles)` tile IDs (`uint32`) and row IDs (`int32`)."""
    n_base = max(1, int(base_tiles))
    cached = _STATIC_PREFIX_SHORTLIST_CACHE.get(n_base)
    if cached is not None:
        return cached
    p_tiles = mx.arange(n_base, dtype=mx.uint32)
    p_rows = mx.arange(n_base * 16, dtype=mx.int32)
    mx.eval(p_tiles, p_rows)
    if len(_STATIC_PREFIX_SHORTLIST_CACHE) < 8:
        _STATIC_PREFIX_SHORTLIST_CACHE[n_base] = (p_tiles, p_rows)
    return p_tiles, p_rows


class DFlashStaticPrefixShortlist:
    """Static base-prefix `[0..base_size)` + tiny sorted dynamic tail shortlist manager.

    Avoids sorting and reallocating all 3,072+ base tiles (`49,152` rows) whenever a new
    rare token `>= base_size` appears: keeps `[0..base_tiles)` static and updates only
    the small dynamic tail (`>= base_tiles`) via `bisect.insort`.
    """

    def __init__(
        self,
        initial_tokens: Sequence[int],
        vocab_size: int,
        *,
        base_size: int = DFLASH_SHORTLIST_BASE_SIZE,
        extra_special_ids: Optional[Sequence[int] | Set[int]] = None,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.max_tiles = self.vocab_size // 16
        if self.max_tiles <= 0:
            raise ValueError(f"vocab_size must be >= 16, got {vocab_size}")
        self.base_tiles = min(max(int(base_size) // 16, 1), self.max_tiles)
        self._prefix_tiles, self._prefix_row_ids = _get_static_prefix_shortlist_arrays(
            self.base_tiles
        )

        tail_set: Set[int] = set()
        for st in DEFAULT_MANDATORY_SPECIAL_TILES:
            if self.base_tiles <= st < self.max_tiles:
                tail_set.add(int(st))
        if extra_special_ids is not None:
            for tid in extra_special_ids:
                mt = int(tid) // 16
                if self.base_tiles <= mt < self.max_tiles:
                    tail_set.add(mt)
        for tid in initial_tokens:
            mt = int(tid) // 16
            if self.base_tiles <= mt < self.max_tiles:
                tail_set.add(mt)

        self._tail_set: Set[int] = tail_set
        self._tail_sorted: List[int] = sorted(tail_set)
        self._tiles: mx.array = self._prefix_tiles
        self._row_ids: mx.array = self._prefix_row_ids
        self._rebuild_tail(eval_now=True)

    def _rebuild_tail(self, *, eval_now: bool = False) -> None:
        if not self._tail_sorted:
            self._tiles = self._prefix_tiles
            self._row_ids = self._prefix_row_ids
            return
        tail_tiles = mx.array(self._tail_sorted, dtype=mx.uint32)
        tail_rows = shortlist_tiles_to_row_ids(tail_tiles).astype(mx.int32)
        self._tiles = mx.concatenate([self._prefix_tiles, tail_tiles], axis=0)
        self._row_ids = mx.concatenate([self._prefix_row_ids, tail_rows], axis=0)
        if eval_now:
            mx.eval(self._tiles, self._row_ids)

    @property
    def tiles(self) -> mx.array:
        return self._tiles

    @property
    def row_ids(self) -> mx.array:
        return self._row_ids

    @property
    def tail_tiles(self) -> List[int]:
        return list(self._tail_sorted)

    def extend(self, new_tokens: Sequence[int]) -> bool:
        """Add any unseen dynamic tail tiles (`>= base_tiles`) without touching the static prefix."""
        added = False
        base_t = self.base_tiles
        max_t = self.max_tiles
        tail_set = self._tail_set
        tail_sorted = self._tail_sorted
        for tid in new_tokens:
            mt = int(tid) // 16
            if base_t <= mt < max_t and mt not in tail_set:
                tail_set.add(mt)
                bisect.insort(tail_sorted, mt)
                added = True
        if added:
            self._rebuild_tail(eval_now=False)
        return added


class GapReorderBuffer:
    """Defer dropping stale verify MLX arrays until after the next GPU round is queued.

    Mirrors `CBv2MTPGapReorder`: freeing a stale MLX graph costs host time on the
    critical serial path between GPU readback and next GPU submission; holding refs
    until after the next step's work is queued removes that destruction cost from the
    inter-round GPU bubble without changing any computed value.
    """

    def __init__(self) -> None:
        self._held: List[Any] = []

    def hold(self, *items: Any) -> None:
        for item in items:
            if item is not None:
                self._held.append(item)

    def release(self) -> int:
        n = len(self._held)
        if n:
            self._held.clear()
        return n

    def __len__(self) -> int:
        return len(self._held)


def _async_eval_ring(ring: DFlashKvRing) -> None:
    """Queue non-blocking GPU evaluation of updated `DFlashKvRing` KV arrays."""
    if not hasattr(mx, "async_eval"):
        return
    arrs: List[mx.array] = []
    for k, v in ring.layers:
        if k is not None:
            arrs.append(k)
        if v is not None:
            arrs.append(v)
    if arrs:
        mx.async_eval(*arrs)


def compute_conf_truncated_props(
    eff_props: int,
    *,
    slot0_prob: Optional[float],
    last_top2_margin: Optional[float],
    rad1_ctrl: Optional[EmpiricalSpecController] = None,
    controller: Optional[DFlashAdaptiveController] = None,
    temp: float = 0.0,
) -> int:
    """Confidence-gated verify window truncation (`COASTLINE_DFLASH_CONF_TRUNC`, default `"1"`).

    Strictly gated to greedy (`temp <= 0.0`): under stochastic sampling (`temp > 0.0`),
    sampled `slot0_prob` is naturally small (e.g. `0.05..0.20`) even when `p == q` and
    Leviathan acceptance is 100%, so throttling `k` would destroy stochastic throughput.

    When neural slot-0 confidence or previous target top-2 margin indicates very low
    expected acceptance AND the adaptive controller / RAD-1 controller agrees, truncates
    the neural verify draft length (e.g. `2..4` instead of `7`) while remaining 100% lossless.
    """
    n = int(eff_props)
    if float(temp) > 0.0:
        return n
    if n <= 2 or not dflash_conf_trunc_enabled():
        return n
    if controller is not None and not controller.enabled:
        return n

    p0 = (
        float(slot0_prob)
        if (slot0_prob is not None and math.isfinite(float(slot0_prob)))
        else None
    )
    margin = (
        float(last_top2_margin)
        if (
            last_top2_margin is not None
            and math.isfinite(float(last_top2_margin))
            and float(last_top2_margin) >= 0.0
        )
        else None
    )
    if p0 is None and margin is None:
        return n

    k_rad1: Optional[int] = None
    if rad1_ctrl is not None:
        k_opt, _ = rad1_ctrl.choose_optimal_k(
            "neural",
            n,
            min_k=1,
            allow_pause=False,
            last_top2_margin=margin,
        )
        k_rad1 = int(k_opt)

    if p0 is not None and p0 < 0.30 and (margin is None or margin < 2.0):
        if k_rad1 is not None:
            if k_rad1 <= 4:
                return max(2, min(n, max(2, k_rad1)))
        elif controller is None or controller.enabled:
            return min(n, 2)

    if p0 is not None and p0 < 0.50 and margin is not None and margin < 1.5:
        if k_rad1 is not None:
            if k_rad1 < n:
                return max(2, min(n, min(4, k_rad1)))
        elif controller is None or controller.enabled:
            return min(n, 4)

    if margin is not None and margin < 0.75 and k_rad1 is not None and k_rad1 < n:
        return max(2, min(n, max(k_rad1, 3)))

    return n


def _verify_greedy_logits(
    verify_logits: mx.array,
    verify_taps: Optional[mx.array],
    drafts: Sequence[int],
    *,
    presence_penalty: float = 0.0,
    seen_tokens: Optional[Set[int]] = None,
) -> Tuple[int, int, Optional[float]]:
    """Run exact greedy verification (`temp <= 0.0`) with optional `presence_penalty`.

    Returns `(n_accepted, bonus_or_fix, last_top2_margin)`.
    """
    rows_2d = verify_logits[0]  # [L, V]
    n_rows = int(rows_2d.shape[0])
    vocab = int(rows_2d.shape[1])
    valid_v = qwen4_valid_vocab(vocab)
    pen = float(presence_penalty or 0.0)
    base_seen: Set[int] = set(seen_tokens) if seen_tokens is not None else set()
    max_seen_len = len(base_seen) + len(drafts)

    if pen == 0.0 or max_seen_len == 0:
        target_preds, target_v1, target_v2 = parallel_argmax_top2(
            rows_2d, axis=-1, valid_vocab=valid_v
        )
        if verify_taps is not None:
            mx.eval(target_preds, target_v1, target_v2, verify_taps)
        else:
            mx.eval(target_preds, target_v1, target_v2)
        pred_list = [int(x) for x in target_preds.tolist()]
        v1_list = target_v1.tolist()
        v2_list = target_v2.tolist()
        n_accepted, bonus_or_fix = verify_greedy_chain(drafts, pred_list)
        carry_row = min(n_accepted, len(pred_list) - 1)
        margin_raw = float(v1_list[carry_row]) - float(v2_list[carry_row])
        margin = margin_raw if (math.isfinite(margin_raw) and margin_raw >= 0.0) else None
        return n_accepted, bonus_or_fix, margin

    if pen > 0.0 and (1 + max_seen_len) <= 4096:
        c_ids, c_vals, c_cnts, ovf = logits_tail_pruned(
            rows_2d,
            top_k=0,
            temp=0.0,
            presence_penalty=pen,
            seen_len=max_seen_len,
            valid_vocab=valid_v,
            max_cands=4096,
        )
        if verify_taps is not None:
            mx.eval(c_ids, c_vals, c_cnts, ovf, verify_taps)
        else:
            mx.eval(c_ids, c_vals, c_cnts, ovf)
        cnt_list = [int(x) for x in c_cnts.tolist()]
        if (not bool(ovf.item())) and all(0 < c <= 4096 for c in cnt_list):
            ids_list = c_ids.tolist()
            vals_list = c_vals.tolist()
            pred_list: List[int] = []
            v1_list_f: List[float] = []
            v2_list_f: List[float] = []
            row_seen = set(base_seen)
            for r in range(n_rows):
                if r > 0 and (r - 1) < len(drafts):
                    row_seen.add(int(drafts[r - 1]))
                tok_r, v1_r, v2_r = _penalized_argmax_from_pruned_row(
                    ids_list[r], vals_list[r], cnt_list[r], row_seen, pen
                )
                pred_list.append(tok_r)
                v1_list_f.append(v1_r)
                v2_list_f.append(v2_r)
            n_accepted, bonus_or_fix = verify_greedy_chain(drafts, pred_list)
            carry_row = min(n_accepted, len(pred_list) - 1)
            margin_raw = float(v1_list_f[carry_row]) - float(v2_list_f[carry_row])
            margin = margin_raw if (math.isfinite(margin_raw) and margin_raw >= 0.0) else None
            return n_accepted, bonus_or_fix, margin

    # Clean GPU fallback (`penalty < 0`, `1 + max_seen_len > 4096`, or histogram overflow).
    pen_rows_list: List[mx.array] = []
    row_seen = set(base_seen)
    for r in range(n_rows):
        if r > 0 and (r - 1) < len(drafts):
            row_seen.add(int(drafts[r - 1]))
        pen_rows_list.append(_apply_presence_penalty(rows_2d[r], row_seen, pen))
    pen_rows = mx.stack(pen_rows_list, axis=0)
    target_preds, target_v1, target_v2 = parallel_argmax_top2(
        pen_rows, axis=-1, valid_vocab=valid_v
    )
    if verify_taps is not None:
        mx.eval(target_preds, target_v1, target_v2, verify_taps)
    else:
        mx.eval(target_preds, target_v1, target_v2)
    pred_list = [int(x) for x in target_preds.tolist()]
    v1_list = target_v1.tolist()
    v2_list = target_v2.tolist()
    n_accepted, bonus_or_fix = verify_greedy_chain(drafts, pred_list)
    carry_row = min(n_accepted, len(pred_list) - 1)
    margin_raw = float(v1_list[carry_row]) - float(v2_list[carry_row])
    margin = margin_raw if (math.isfinite(margin_raw) and margin_raw >= 0.0) else None
    return n_accepted, bonus_or_fix, margin


def _verify_stochastic_logits(
    verify_logits: mx.array,
    verify_taps: Optional[mx.array],
    drafts: Sequence[int],
    candidate_ids: Sequence[Sequence[int]],
    q_rows: Sequence[Sequence[float]],
    *,
    temp: float,
    top_p: float,
    top_k: int,
    rng: Any,
    presence_penalty: float = 0.0,
    seen_tokens: Optional[Set[int]] = None,
) -> Tuple[int, int]:
    """Run exact Leviathan/Chen stochastic verification over `verify_logits [1, L, V]`."""
    rows_2d = verify_logits[0]  # [L, V]
    n_rows = int(rows_2d.shape[0])
    vocab = int(rows_2d.shape[1])
    valid_v = qwen4_valid_vocab(vocab)
    scan_v = valid_v if valid_v is not None else vocab
    tk = int(top_k)
    pen = float(presence_penalty or 0.0)
    base_seen: Set[int] = set(seen_tokens) if seen_tokens is not None else set()
    max_seen_len = len(base_seen) + len(drafts)
    has_pen = pen != 0.0 and max_seen_len > 0

    if not has_pen:
        if 0 < tk <= 32 and tk < scan_v:
            raw_vals, raw_idx = parallel_topk(
                rows_2d, k=tk, axis=-1, sanitize_nonfinite=True, valid_vocab=valid_v
            )
            if verify_taps is not None:
                mx.eval(raw_idx, raw_vals, verify_taps)
            else:
                mx.eval(raw_idx, raw_vals)
            idx_rows = raw_idx.tolist()
            val_rows = raw_vals.tolist()
            target_dists = [
                _sparse_dist_from_raw_candidates(
                    idx_rows[r], val_rows[r], tk, temp=temp, top_p=top_p, top_k=tk
                )
                for r in range(n_rows)
            ]
            return verify_stochastic_chain_sparse(
                drafts, candidate_ids, q_rows, target_dists, rng
            )

        c_ids, c_vals, c_cnts, ovf = logits_tail_pruned(
            rows_2d,
            top_k=max(0, tk),
            temp=temp,
            presence_penalty=0.0,
            seen_len=0,
            valid_vocab=valid_v,
            max_cands=4096,
        )
        if verify_taps is not None:
            mx.eval(c_ids, c_vals, c_cnts, ovf, verify_taps)
        else:
            mx.eval(c_ids, c_vals, c_cnts, ovf)
        cnt_list = [int(x) for x in c_cnts.tolist()]
        if (not bool(ovf.item())) and all(0 < c <= 4096 for c in cnt_list):
            idx_rows = c_ids.tolist()
            val_rows = c_vals.tolist()
            target_dists = [
                _sparse_dist_from_raw_candidates(
                    idx_rows[r], val_rows[r], cnt_list[r], temp=temp, top_p=top_p, top_k=tk
                )
                for r in range(n_rows)
            ]
            return verify_stochastic_chain_sparse(
                drafts, candidate_ids, q_rows, target_dists, rng
            )
    elif pen > 0.0 and tk > 0 and (tk + max_seen_len) <= 4096:
        c_ids, c_vals, c_cnts, ovf = logits_tail_pruned(
            rows_2d,
            top_k=tk,
            temp=temp,
            presence_penalty=pen,
            seen_len=max_seen_len,
            valid_vocab=valid_v,
            max_cands=4096,
        )
        if verify_taps is not None:
            mx.eval(c_ids, c_vals, c_cnts, ovf, verify_taps)
        else:
            mx.eval(c_ids, c_vals, c_cnts, ovf)
        cnt_list = [int(x) for x in c_cnts.tolist()]
        if (not bool(ovf.item())) and all(0 < c <= 4096 for c in cnt_list):
            idx_rows = c_ids.tolist()
            val_rows = c_vals.tolist()
            target_dists = []
            row_seen = set(base_seen)
            for r in range(n_rows):
                if r > 0 and (r - 1) < len(drafts):
                    row_seen.add(int(drafts[r - 1]))
                target_dists.append(
                    _sparse_dist_from_raw_candidates(
                        idx_rows[r],
                        val_rows[r],
                        cnt_list[r],
                        temp=temp,
                        top_p=top_p,
                        top_k=tk,
                        seen_set=row_seen,
                        penalty=pen,
                    )
                )
            return verify_stochastic_chain_sparse(
                drafts, candidate_ids, q_rows, target_dists, rng
            )

    # Clean GPU fallback (`penalty < 0`, `penalty > 0 & top_k == 0`, `padded > 4096`, or overflow).
    if has_pen:
        pen_list: List[mx.array] = []
        row_seen = set(base_seen)
        for r in range(n_rows):
            if r > 0 and (r - 1) < len(drafts):
                row_seen.add(int(drafts[r - 1]))
            pen_list.append(_apply_presence_penalty(rows_2d[r], row_seen, pen))
        eff_rows = mx.stack(pen_list, axis=0)
    else:
        eff_rows = rows_2d

    if 0 < tk <= 32 and tk < scan_v:
        raw_vals, raw_idx = parallel_topk(
            eff_rows, k=tk, axis=-1, sanitize_nonfinite=True, valid_vocab=valid_v
        )
        if verify_taps is not None:
            mx.eval(raw_idx, raw_vals, verify_taps)
        else:
            mx.eval(raw_idx, raw_vals)
        idx_rows = raw_idx.tolist()
        val_rows = raw_vals.tolist()
        target_dists = [
            _sparse_dist_from_raw_candidates(
                idx_rows[r], val_rows[r], tk, temp=temp, top_p=top_p, top_k=tk
            )
            for r in range(n_rows)
        ]
        return verify_stochastic_chain_sparse(
            drafts, candidate_ids, q_rows, target_dists, rng
        )

    if has_pen:
        c_ids, c_vals, c_cnts, ovf = logits_tail_pruned(
            eff_rows,
            top_k=max(0, tk),
            temp=temp,
            presence_penalty=0.0,
            seen_len=0,
            valid_vocab=valid_v,
            max_cands=4096,
        )
        if verify_taps is not None:
            mx.eval(c_ids, c_vals, c_cnts, ovf, verify_taps)
        else:
            mx.eval(c_ids, c_vals, c_cnts, ovf)
        cnt_list = [int(x) for x in c_cnts.tolist()]
        if (not bool(ovf.item())) and all(0 < c <= 4096 for c in cnt_list):
            idx_rows = c_ids.tolist()
            val_rows = c_vals.tolist()
            target_dists = [
                _sparse_dist_from_raw_candidates(
                    idx_rows[r], val_rows[r], cnt_list[r], temp=temp, top_p=top_p, top_k=tk
                )
                for r in range(n_rows)
            ]
            return verify_stochastic_chain_sparse(
                drafts, candidate_ids, q_rows, target_dists, rng
            )

    # Full-vocab filtered distribution fallback.
    src_rows = eff_rows[:, :scan_v] if valid_v is not None else eff_rows
    if verify_taps is not None:
        mx.eval(src_rows, verify_taps)
    else:
        mx.eval(src_rows)

    n_accepted = 0
    for s, d_tok in enumerate(drafts):
        d = int(d_tok)
        p_s = _compute_filtered_probs(src_rows[s], temp=temp, top_p=top_p, top_k=tk)
        q_map = {int(cid): max(0.0, float(qp)) for cid, qp in zip(candidate_ids[s], q_rows[s])}
        q_d = q_map.get(d, 0.0)
        p_d = float(p_s[d].item()) if 0 <= d < scan_v else 0.0
        if p_d > 0.0 and q_d > 0.0 and _draw_uniform(rng) * q_d <= p_d:
            n_accepted += 1
        else:
            q_full = mx.zeros(p_s.shape, dtype=mx.float32)
            valid_cands = [
                (int(c), max(0.0, float(q)))
                for c, q in zip(candidate_ids[s], q_rows[s])
                if 0 <= int(c) < scan_v
            ]
            if valid_cands:
                q_idx = mx.array([c for c, _ in valid_cands], dtype=mx.int32)
                q_vals = mx.array([q for _, q in valid_cands], dtype=mx.float32)
                q_full[q_idx] = q_vals
            residual = mx.maximum(p_s.astype(mx.float32) - q_full, 0.0)
            res_sum = float(mx.sum(residual).item())
            if res_sum > 1e-12:
                res_probs = residual / res_sum
                mx.eval(res_probs)
                fix = _sample_dense_probs_mx(res_probs, rng)
            else:
                mx.eval(p_s)
                fix = _sample_dense_probs_mx(p_s, rng)
            return n_accepted, fix

    p_bonus = _compute_filtered_probs(src_rows[len(drafts)], temp=temp, top_p=top_p, top_k=tk)
    mx.eval(p_bonus)
    return n_accepted, _sample_dense_probs_mx(p_bonus, rng)


def _verify_greedy_tree_logits(
    verify_logits: mx.array,
    verify_taps: Optional[mx.array],
    tree_plan: SpecTreePlan,
    *,
    presence_penalty: float = 0.0,
    seen_tokens: Optional[Set[int]] = None,
) -> Tuple[List[int], int, List[EdgeObs], Optional[float]]:
    """Run exact greedy tree verification with tree-scoped `presence_penalty` (no sibling leak).

    Returns `(commit_indices, bonus_or_fix, edge_obs, last_top2_margin)`.
    """
    rows_2d = verify_logits[0]  # [L, V]
    n_rows = int(rows_2d.shape[0])
    vocab = int(rows_2d.shape[1])
    valid_v = qwen4_valid_vocab(vocab)
    pen = float(presence_penalty or 0.0)
    row_seens = tree_row_seen_sets(tree_plan, seen_tokens)
    max_seen_len = max((len(s) for s in row_seens), default=0)

    if pen == 0.0 or max_seen_len == 0:
        target_preds, target_v1, target_v2 = parallel_argmax_top2(
            rows_2d, axis=-1, valid_vocab=valid_v
        )
        if verify_taps is not None:
            mx.eval(target_preds, target_v1, target_v2, verify_taps)
        else:
            mx.eval(target_preds, target_v1, target_v2)
        pred_list = [int(x) for x in target_preds.tolist()]
        v1_list = target_v1.tolist()
        v2_list = target_v2.tolist()
        commit_indices, bonus_or_fix, edge_obs = verify_greedy_tree_observed(tree_plan, pred_list)
        carry_row = min(commit_indices[-1], len(pred_list) - 1)
        margin_raw = float(v1_list[carry_row]) - float(v2_list[carry_row])
        margin = margin_raw if (math.isfinite(margin_raw) and margin_raw >= 0.0) else None
        return commit_indices, bonus_or_fix, edge_obs, margin

    if pen > 0.0 and (1 + max_seen_len) <= 4096:
        c_ids, c_vals, c_cnts, ovf = logits_tail_pruned(
            rows_2d,
            top_k=0,
            temp=0.0,
            presence_penalty=pen,
            seen_len=max_seen_len,
            valid_vocab=valid_v,
            max_cands=4096,
        )
        if verify_taps is not None:
            mx.eval(c_ids, c_vals, c_cnts, ovf, verify_taps)
        else:
            mx.eval(c_ids, c_vals, c_cnts, ovf)
        cnt_list = [int(x) for x in c_cnts.tolist()]
        if (not bool(ovf.item())) and all(0 < c <= 4096 for c in cnt_list):
            ids_list = c_ids.tolist()
            vals_list = c_vals.tolist()
            pred_list = []
            v1_list_f: List[float] = []
            v2_list_f: List[float] = []
            for r in range(n_rows):
                tok_r, v1_r, v2_r = _penalized_argmax_from_pruned_row(
                    ids_list[r], vals_list[r], cnt_list[r], row_seens[r], pen
                )
                pred_list.append(tok_r)
                v1_list_f.append(v1_r)
                v2_list_f.append(v2_r)
            commit_indices, bonus_or_fix, edge_obs = verify_greedy_tree_observed(
                tree_plan, pred_list
            )
            carry_row = min(commit_indices[-1], len(pred_list) - 1)
            margin_raw = float(v1_list_f[carry_row]) - float(v2_list_f[carry_row])
            margin = margin_raw if (math.isfinite(margin_raw) and margin_raw >= 0.0) else None
            return commit_indices, bonus_or_fix, edge_obs, margin

    pen_rows = penalize_tree_logits_rows(rows_2d, tree_plan, seen_tokens, pen)
    target_preds, target_v1, target_v2 = parallel_argmax_top2(
        pen_rows, axis=-1, valid_vocab=valid_v
    )
    if verify_taps is not None:
        mx.eval(target_preds, target_v1, target_v2, verify_taps)
    else:
        mx.eval(target_preds, target_v1, target_v2)
    pred_list = [int(x) for x in target_preds.tolist()]
    v1_list = target_v1.tolist()
    v2_list = target_v2.tolist()
    commit_indices, bonus_or_fix, edge_obs = verify_greedy_tree_observed(tree_plan, pred_list)
    carry_row = min(commit_indices[-1], len(pred_list) - 1)
    margin_raw = float(v1_list[carry_row]) - float(v2_list[carry_row])
    margin = margin_raw if (math.isfinite(margin_raw) and margin_raw >= 0.0) else None
    return commit_indices, bonus_or_fix, edge_obs, margin


def _verify_stochastic_tree_logits(
    verify_logits: mx.array,
    verify_taps: Optional[mx.array],
    tree_plan: SpecTreePlan,
    *,
    temp: float,
    top_p: float,
    top_k: int,
    rng: Any,
    presence_penalty: float = 0.0,
    seen_tokens: Optional[Set[int]] = None,
) -> Tuple[List[int], int, List[EdgeObs]]:
    """Run exact Multi-Draft Leviathan tree verification (`KL = 0`) with tree-scoped penalty."""
    rows_2d = verify_logits[0]  # [L, V]
    n_rows = int(rows_2d.shape[0])
    vocab = int(rows_2d.shape[1])
    valid_v = qwen4_valid_vocab(vocab)
    scan_v = valid_v if valid_v is not None else vocab
    tk = int(top_k)
    pen = float(presence_penalty or 0.0)
    row_seens = tree_row_seen_sets(tree_plan, seen_tokens)
    max_seen_len = max((len(s) for s in row_seens), default=0)
    has_pen = pen != 0.0 and max_seen_len > 0

    if not has_pen:
        if 0 < tk <= 32 and tk < scan_v:
            raw_vals, raw_idx = parallel_topk(
                rows_2d, k=tk, axis=-1, sanitize_nonfinite=True, valid_vocab=valid_v
            )
            if verify_taps is not None:
                mx.eval(raw_idx, raw_vals, verify_taps)
            else:
                mx.eval(raw_idx, raw_vals)
            idx_rows = raw_idx.tolist()
            val_rows = raw_vals.tolist()
            target_dists = [
                SparseDist(
                    _sparse_dist_from_raw_candidates(
                        idx_rows[r], val_rows[r], tk, temp=temp, top_p=top_p, top_k=tk
                    )
                )
                for r in range(n_rows)
            ]
            return verify_stochastic_tree(tree_plan, target_dists, rng=rng)

        c_ids, c_vals, c_cnts, ovf = logits_tail_pruned(
            rows_2d,
            top_k=max(0, tk),
            temp=temp,
            presence_penalty=0.0,
            seen_len=0,
            valid_vocab=valid_v,
            max_cands=4096,
        )
        if verify_taps is not None:
            mx.eval(c_ids, c_vals, c_cnts, ovf, verify_taps)
        else:
            mx.eval(c_ids, c_vals, c_cnts, ovf)
        cnt_list = [int(x) for x in c_cnts.tolist()]
        if (not bool(ovf.item())) and all(0 < c <= 4096 for c in cnt_list):
            idx_rows = c_ids.tolist()
            val_rows = c_vals.tolist()
            target_dists = [
                SparseDist(
                    _sparse_dist_from_raw_candidates(
                        idx_rows[r], val_rows[r], cnt_list[r], temp=temp, top_p=top_p, top_k=tk
                    )
                )
                for r in range(n_rows)
            ]
            return verify_stochastic_tree(tree_plan, target_dists, rng=rng)
    elif pen > 0.0 and tk > 0 and (tk + max_seen_len) <= 4096:
        c_ids, c_vals, c_cnts, ovf = logits_tail_pruned(
            rows_2d,
            top_k=tk,
            temp=temp,
            presence_penalty=pen,
            seen_len=max_seen_len,
            valid_vocab=valid_v,
            max_cands=4096,
        )
        if verify_taps is not None:
            mx.eval(c_ids, c_vals, c_cnts, ovf, verify_taps)
        else:
            mx.eval(c_ids, c_vals, c_cnts, ovf)
        cnt_list = [int(x) for x in c_cnts.tolist()]
        if (not bool(ovf.item())) and all(0 < c <= 4096 for c in cnt_list):
            idx_rows = c_ids.tolist()
            val_rows = c_vals.tolist()
            target_dists = [
                SparseDist(
                    _sparse_dist_from_raw_candidates(
                        idx_rows[r],
                        val_rows[r],
                        cnt_list[r],
                        temp=temp,
                        top_p=top_p,
                        top_k=tk,
                        seen_set=row_seens[r],
                        penalty=pen,
                    )
                )
                for r in range(n_rows)
            ]
            return verify_stochastic_tree(tree_plan, target_dists, rng=rng)

    eff_rows = (
        penalize_tree_logits_rows(rows_2d, tree_plan, seen_tokens, pen) if has_pen else rows_2d
    )

    if 0 < tk <= 32 and tk < scan_v:
        raw_vals, raw_idx = parallel_topk(
            eff_rows, k=tk, axis=-1, sanitize_nonfinite=True, valid_vocab=valid_v
        )
        if verify_taps is not None:
            mx.eval(raw_idx, raw_vals, verify_taps)
        else:
            mx.eval(raw_idx, raw_vals)
        idx_rows = raw_idx.tolist()
        val_rows = raw_vals.tolist()
        target_dists = [
            SparseDist(
                _sparse_dist_from_raw_candidates(
                    idx_rows[r], val_rows[r], tk, temp=temp, top_p=top_p, top_k=tk
                )
            )
            for r in range(n_rows)
        ]
        return verify_stochastic_tree(tree_plan, target_dists, rng=rng)

    if has_pen:
        c_ids, c_vals, c_cnts, ovf = logits_tail_pruned(
            eff_rows,
            top_k=max(0, tk),
            temp=temp,
            presence_penalty=0.0,
            seen_len=0,
            valid_vocab=valid_v,
            max_cands=4096,
        )
        if verify_taps is not None:
            mx.eval(c_ids, c_vals, c_cnts, ovf, verify_taps)
        else:
            mx.eval(c_ids, c_vals, c_cnts, ovf)
        cnt_list = [int(x) for x in c_cnts.tolist()]
        if (not bool(ovf.item())) and all(0 < c <= 4096 for c in cnt_list):
            idx_rows = c_ids.tolist()
            val_rows = c_vals.tolist()
            target_dists = [
                SparseDist(
                    _sparse_dist_from_raw_candidates(
                        idx_rows[r], val_rows[r], cnt_list[r], temp=temp, top_p=top_p, top_k=tk
                    )
                )
                for r in range(n_rows)
            ]
            return verify_stochastic_tree(tree_plan, target_dists, rng=rng)

    # Full-vocab filtered distribution fallback.
    src_rows = eff_rows[:, :scan_v] if valid_v is not None else eff_rows
    if verify_taps is not None:
        mx.eval(src_rows, verify_taps)
    else:
        mx.eval(src_rows)
    target_dists = []
    for r in range(n_rows):
        p_r = _compute_filtered_probs(src_rows[r], temp=temp, top_p=top_p, top_k=tk)
        mx.eval(p_r)
        p_np = np.asarray(p_r, dtype=np.float64)
        nz = np.flatnonzero(p_np > 0.0)
        if nz.size > 0:
            entries = sorted(
                ((int(idx), float(p_np[idx])) for idx in nz),
                key=lambda item: (-item[1], item[0]),
            )
            dist = SparseDist.from_f64_pairs(
                [e[0] for e in entries], [e[1] for e in entries]
            )
            target_dists.append(
                dist if dist is not None else SparseDist([(int(np.argmax(p_np)), 1.0)])
            )
        else:
            target_dists.append(SparseDist([(int(np.argmax(p_np)), 1.0)]))
    return verify_stochastic_tree(tree_plan, target_dists, rng=rng)


def _gather_kept_taps(
    verify_taps: mx.array,
    plan: SpecTreePlan,
    commit_indices: Sequence[int],
) -> mx.array:
    """Gather `[1, keep, K*H]` target taps along the winning branch in chronological order."""
    keep = len(commit_indices)
    if plan.is_linear_prefix(commit_indices):
        return verify_taps[:, :keep, :]
    return verify_taps[:, mx.array(list(commit_indices), dtype=mx.int32), :]


def _rollback_target_cache(
    target_cache: Any,
    plan: SpecTreePlan,
    commit_indices: Sequence[int],
    verify_len: int,
) -> None:
    """Commit winning branch in `target_cache`, keeping 2-arg rollback compatibility on linear prefixes."""
    keep = len(commit_indices)
    if plan.is_linear_prefix(commit_indices):
        target_cache.rollback(keep, verify_len)
    else:
        target_cache.rollback(keep, verify_len, commit_indices=list(commit_indices))


def _prune_extra_checkpoints(
    checkpoints: Sequence[Tuple[Any, Optional[Any]]],
    max_checkpoints: int,
) -> List[Tuple[Any, Optional[Any]]]:
    """Prune in-flight `(cache_snap, ring_snap)` checkpoints to `max_checkpoints` (keeps first + newest)."""
    cap = int(max_checkpoints)
    if cap <= 0 or not checkpoints:
        return []
    by_off: Dict[int, Tuple[Any, Optional[Any]]] = {}
    for cp_snap, cp_ring in checkpoints:
        if cp_snap is None:
            continue
        off = int(getattr(cp_snap, "offset", 0))
        if off > 0:
            by_off[off] = (cp_snap, cp_ring)
    ordered = [by_off[off] for off in sorted(by_off)]
    if len(ordered) <= cap:
        return ordered
    if cap == 1:
        return [ordered[-1]]
    return [ordered[0]] + ordered[-(cap - 1) :]


# ==============================================================================
# 9. Lossless DFlash2 Speculative Streaming Decode Loop
# ==============================================================================


def _resolve_qwen4_prefill_step_size(prefill_step_size: Optional[int]) -> Tuple[int, bool]:
    """Return `(step_size, low_mem)` for Qwen4 chunked prefill.

    Delegates to `coastline_mlx.reclaim.resolve_prefill_step_tokens` for working-set-aware
    micro-step sizing (`256` on compact `< 20 GiB` working-set Macs, `1024` on `>= 20 GiB`
    Macs with GPU MoE prefill enabled, capped at `512` when GPU MoE prefill is disabled
    unless `COASTLINE_PREFILL_STEP_TOKENS` is explicitly set).
    """
    from coastline_mlx.qwen4.model import _qwen4_gpu_moe_prefill_enabled, get_host_memory_gib
    from coastline_mlx.reclaim import get_metal_working_set_bytes, resolve_prefill_step_tokens

    ram_gib = get_host_memory_gib()
    low_mem = ram_gib < 20.0
    if prefill_step_size is not None:
        return max(int(prefill_step_size), 1), low_mem

    ws = get_metal_working_set_bytes()
    step = resolve_prefill_step_tokens(
        is_trellis=True,
        working_set_bytes=ws if ws > 0 else None,
        host_ram_gib=ram_gib,
    )
    has_explicit_env = bool(os.environ.get("COASTLINE_PREFILL_STEP_TOKENS", "").strip())
    if not has_explicit_env and not _qwen4_gpu_moe_prefill_enabled():
        step = min(step, 512)
    return max(int(step), 1), (low_mem or step <= 256)


def _prefetch_engram_tokens(model: Any, target_cache: Any, token_ids: Sequence[int]) -> None:
    """Kick non-blocking Engram prefetch for upcoming verify/decode tokens (no-op on mocks/metal_nocopy)."""
    if not token_ids:
        return
    tbl = getattr(model, "engram_table", None)
    if tbl is None or not hasattr(tbl, "prefetch_tokens_async"):
        return
    if getattr(tbl, "mode", None) == "metal_nocopy":
        return
    if hasattr(tbl, "has_ngram_spec") and not tbl.has_ngram_spec() and hasattr(model, "_ple_layer"):
        ple = model._ple_layer()
        if ple is not None and hasattr(tbl, "bind_ple_layer"):
            tbl.bind_ple_layer(ple)
    ple_c = getattr(target_cache, "ple_cache", None)
    ng_ctx = (
        ple_c.get("ngram_ctx")
        if (isinstance(ple_c, dict) and not ple_c.get("ngram_ctx_gpu_dirty", False))
        else None
    )
    tbl.prefetch_tokens_async(token_ids, ngram_ctx=ng_ctx)


def _clear_engram_prefetch(model: Any) -> None:
    tbl = getattr(model, "engram_table", None)
    if tbl is not None and hasattr(tbl, "clear_pending_prefetch"):
        tbl.clear_pending_prefetch()


def speculative_stream_generate_qwen4_dflash(
    model: Any,
    drafter: CoastlineQwen4DFlashDrafter,
    prompt_tokens: Sequence[int] | mx.array,
    *,
    max_tokens: int = 128,
    temp: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 0.0,
    eos_token_ids: Optional[Set[int]] = None,
    prefill_step_size: Optional[int] = None,
    adaptive_l1: bool = True,
    enable_rad1: bool = True,
    session_index: Optional[CrossRequestSessionIndex] = None,
    cache: Optional[Any] = None,
    ring: Optional[DFlashKvRing] = None,
    prefix_len: int = 0,
    checkpoint_offsets: Optional[Sequence[int]] = None,
    cache_state_out: Optional[Dict[str, Any]] = None,
    prefill_progress_cb: Optional[Callable[[int, int, float], None]] = None,
    mid_prefill_check_cb: Optional[Callable[[], None]] = None,
    max_extra_checkpoints: Optional[int] = None,
    cancel_event: Optional[Any] = None,
    stats_out: Optional[DFlashSpecStats] = None,
) -> Generator[StreamStep, None, None]:
    """Lossless DFlash2 block-diffusion speculative streaming generator for Coastline Qwen4.

    - `temp <= 0.0`: 100% bit-identical greedy output vs plain single-token decode (including
      exact OpenAI `presence_penalty` with lowest-ID tie-breaking).
    - `temp > 0.0`: exact Leviathan/Chen rejection sampling preserving the filtered target
      `(temp, top_p, top_k, presence_penalty)` marginal distribution.
    - Supports HotSession prefix reuse (`cache`, `ring`, `prefix_len`) and records exact
      `ingested_gen_tokens` in `cache_state_out` even on mid-block EOS or generator close.
    """
    prompt_arr = (
        prompt_tokens.astype(mx.int32)
        if isinstance(prompt_tokens, mx.array)
        else mx.array(list(prompt_tokens), dtype=mx.int32)
    )
    if prompt_arr.ndim == 2:
        prompt_arr = prompt_arr[0]
    total_prompt = int(prompt_arr.shape[0])
    if total_prompt == 0:
        raise ValueError("Prompt must contain at least one token.")

    eff_prefix = int(prefix_len)
    if eff_prefix < 0:
        raise ValueError(f"prefix_len ({eff_prefix}) must be >= 0")
    if eff_prefix >= total_prompt:
        raise ValueError(
            f"prefix_len ({eff_prefix}) must be strictly less than len(prompt_tokens) ({total_prompt})"
        )
    if eff_prefix > 0 and cache is None:
        raise ValueError(
            f"prefix_len ({eff_prefix}) > 0 requires a pre-populated target cache matching that prefix."
        )

    eos_set = set(eos_token_ids) if eos_token_ids is not None else set()
    eff_presence = float(presence_penalty or 0.0)
    seen_tokens: Set[int] = set()
    target_cache = cache if cache is not None else model.make_cache()
    dflash_ring = ring if ring is not None else drafter.make_ring()

    if eff_prefix > 0 and hasattr(target_cache, "offset"):
        cache_off = int(target_cache.offset)
        if cache_off != eff_prefix:
            raise ValueError(
                f"Target cache offset ({cache_off}) does not match prefix_len ({eff_prefix})."
            )
    if dflash_ring.seq_pos > eff_prefix:
        raise ValueError(
            f"DFlashKvRing seq_pos ({dflash_ring.seq_pos}) is ahead of prefix_len ({eff_prefix})."
        )
    # Align ring cursor if a warm target cache was reused without a matching warm ring.
    if eff_prefix > dflash_ring.seq_pos:
        dflash_ring.advance_skipped_prefix(eff_prefix - dflash_ring.seq_pos)

    tap_layers = drafter.config.target_layer_ids
    num_props = drafter.config.num_proposals

    stats = stats_out if stats_out is not None else DFlashSpecStats()
    stats.prompt_tokens = total_prompt
    stats.uncached_prompt_tokens = total_prompt - eff_prefix
    stats.accepted_hist = [0] * (num_props + 1)

    ingested_gen_tokens: List[int] = []
    deferred_taps: List[mx.array] = []
    deferred_tap_tokens: int = 0
    # (verify_toks, verify_taps, tree_plan, commit_indices, emitted_drafts, pre_ring_snap, cache_committed)
    pending_verify: Optional[
        Tuple[
            List[int],
            Optional[mx.array],
            SpecTreePlan,
            List[int],
            int,
            Optional[DFlashRingSnapshot],
            bool,
        ]
    ] = None
    post_prefill_snap: Optional[Any] = None
    post_prefill_ring_snap: Optional[Any] = None
    extra_checkpoints: List[Tuple[Any, Optional[Any]]] = []

    def _flush_deferred_taps() -> None:
        nonlocal deferred_tap_tokens
        if not deferred_taps:
            return
        cat = deferred_taps[0] if len(deferred_taps) == 1 else mx.concatenate(deferred_taps, axis=1)
        drafter.append_context_hidden(cat, dflash_ring, lazy=False)
        deferred_taps.clear()
        deferred_tap_tokens = 0

    def _record_cache_state() -> None:
        if cache_state_out is not None:
            cache_state_out["cache"] = target_cache
            cache_state_out["ring"] = dflash_ring
            cache_state_out["prefix_len"] = eff_prefix
            cache_state_out["prompt_tokens"] = total_prompt
            cache_state_out["ingested_gen_tokens"] = list(ingested_gen_tokens)
            cache_state_out["cache_offset"] = int(
                getattr(target_cache, "offset", total_prompt + len(ingested_gen_tokens))
            )
            cache_state_out["ring_seq_pos"] = int(dflash_ring.seq_pos)
            cache_state_out["ring_ctx_len"] = int(dflash_ring.ctx_len)
            if post_prefill_snap is not None:
                cache_state_out["post_prefill_snap"] = post_prefill_snap
                cache_state_out["post_prefill_ring_snap"] = post_prefill_ring_snap
            if extra_checkpoints:
                cache_state_out["extra_checkpoints"] = list(extra_checkpoints)

    if int(max_tokens) <= 0:
        _record_cache_state()
        return

    # Seed a fast CPU PRNG from MLX RNG so `mx.random.seed(...)` makes stochastic decode reproducible.
    rng: Optional[random.Random] = None
    if temp > 0.0:
        seed_val = int(mx.random.randint(0, 2_147_483_647, shape=()).item())
        rng = random.Random(seed_val)

    _has_fused_argmax_top2 = hasattr(getattr(model, "lm_head", None), "forward_argmax_top2")
    t_gen_start = 0.0
    preramp = get_shared_cpu_preramp()
    work_interval = MacOSWorkInterval(name="com.coastline.qwen4.dflash")
    gap_holder = GapReorderBuffer()
    gap_reorder = dflash_gap_reorder_enabled()
    try:
        preramp.notify_work_start()
        work_interval.enter()

        # 1. Chunked suffix prefill capturing target taps ONLY for trailing <= max_ctx_tokens,
        # honoring any Warm Start `checkpoint_offsets` (e.g. system+tools boundary or periodic marks).
        t_prefill_start = time.perf_counter()
        step_size, low_mem = _resolve_qwen4_prefill_step_size(prefill_step_size)
        tap_start_global = max(eff_prefix, total_prompt - dflash_ring.max_ctx_tokens)
        cp_set = {
            int(off)
            for off in (checkpoint_offsets or ())
            if eff_prefix < int(off) < total_prompt
        }
        cp_sorted = sorted(cp_set)

        _supports_fh_last_only = bool(getattr(model, "_supports_forward_hidden_last_only", False))
        if not _supports_fh_last_only:
            try:
                _supports_fh_last_only = "last_only" in inspect.signature(model.forward_hidden).parameters
            except (TypeError, ValueError):
                _supports_fh_last_only = False

        pos = eff_prefix
        last_hidden: Optional[mx.array] = None
        prefill_cancelled = False
        while pos < total_prompt:
            if cancel_event is not None and cancel_event.is_set():
                prefill_cancelled = True
                break
            end = min(pos + step_size, total_prompt)
            for cp_off in cp_sorted:
                if pos < cp_off < end:
                    end = cp_off
                    break
            chunk = prompt_arr[pos:end]
            need_taps = end > tap_start_global

            fh_kwargs: Dict[str, Any] = {
                "cache": target_cache,
                "tap_layers": tap_layers if need_taps else None,
                "tap_mode": drafter.tap_mode,
                "capture_snapshots": False,
            }
            if _supports_fh_last_only:
                fh_kwargs["last_only"] = True
            res = model.forward_hidden(chunk[None, :], **fh_kwargs)
            h_chunk, chunk_taps = _unpack_forward_hidden(res)

            if need_taps and chunk_taps is not None:
                skip_in_chunk = max(0, tap_start_global - pos)
                if skip_in_chunk > 0:
                    dflash_ring.advance_skipped_prefix(skip_in_chunk)
                    chunk_taps = chunk_taps[:, skip_in_chunk:, :]
                drafter.append_context_hidden(chunk_taps, dflash_ring, lazy=False)
            else:
                dflash_ring.advance_skipped_prefix(end - pos)

            if end < total_prompt:
                _materialize_target_cache(target_cache)
                if (
                    end in cp_set
                    and cache_state_out is not None
                    and hasattr(target_cache, "layer_caches")
                    and hasattr(target_cache, "ple_cache")
                ):
                    from coastline_mlx.qwen4.session import snapshot_qwen4_cache

                    dflash_ring.materialize()
                    extra_checkpoints.append(
                        (snapshot_qwen4_cache(target_cache), dflash_ring.snapshot())
                    )
                    if max_extra_checkpoints is not None:
                        extra_checkpoints = _prune_extra_checkpoints(
                            extra_checkpoints, int(max_extra_checkpoints)
                        )
                _maybe_clear_prefill_cache(low_mem)
                if prefill_progress_cb is not None:
                    prefill_progress_cb(
                        end - eff_prefix,
                        total_prompt - eff_prefix,
                        time.perf_counter() - t_prefill_start,
                    )
                if mid_prefill_check_cb is not None:
                    mid_prefill_check_cb()
            else:
                last_hidden = h_chunk[:, -1:, :]
            pos = end

        if prefill_cancelled or last_hidden is None:
            return
        if temp <= 0.0 and eff_presence == 0.0 and _has_fused_argmax_top2:
            tok_arr, v1_arr, v2_arr = model.lm_head.forward_argmax_top2(last_hidden)
            mx.eval(tok_arr, v1_arr, v2_arr)
            first_tok = int(tok_arr.reshape(-1)[0].item())
            v1_f = float(v1_arr.reshape(-1)[0].item())
            v2_f = float(v2_arr.reshape(-1)[0].item())
            m_raw = v1_f - v2_f
            last_top2_margin = m_raw if (math.isfinite(m_raw) and m_raw >= 0.0) else None
        else:
            first_logits = model.lm_head(last_hidden)
            first_tok, last_top2_margin = _sample_single_logits_row_with_margin(
                first_logits[0, 0],
                temp=temp,
                top_p=top_p,
                top_k=top_k,
                rng=rng,
                presence_penalty=eff_presence,
                seen_tokens=seen_tokens,
            )
        work_interval.restart_period()
        if first_tok not in eos_set and int(max_tokens) > 1:
            _prefetch_engram_tokens(model, target_cache, [first_tok])
        _materialize_target_cache(target_cache)
        dflash_ring.materialize()
        if cache_state_out is not None and hasattr(target_cache, "layer_caches") and hasattr(target_cache, "ple_cache"):
            from coastline_mlx.qwen4.session import snapshot_qwen4_cache

            post_prefill_snap = snapshot_qwen4_cache(target_cache)
            post_prefill_ring_snap = dflash_ring.snapshot()

        t_prefill_end = time.perf_counter()
        stats.prompt_sec = max(t_prefill_end - t_prefill_start, 1e-9)
        if prefill_progress_cb is not None:
            prefill_progress_cb(
                total_prompt - eff_prefix,
                total_prompt - eff_prefix,
                t_prefill_end - t_prefill_start,
            )
        t_gen_start = t_prefill_end

        gen_count = 1
        stats.generation_tokens = gen_count
        yield StreamStep(
            token=first_tok,
            prompt_tokens=total_prompt,
            generation_tokens=gen_count,
            prompt_tps=stats.prompt_tps,
            generation_tps=0.0,
            peak_memory_gb=_get_peak_gb(),
        )
        if first_tok in eos_set or gen_count >= int(max_tokens):
            return

        seen_tokens.add(int(first_tok))
        prompt_list: List[int] = [int(x) for x in prompt_arr.tolist()]
        controller = DFlashAdaptiveController(
            first_token=first_tok, enabled=adaptive_l1, stochastic=(temp > 0.0)
        )
        controller.seed_prompt_context(prompt_list[-64:], first_tok)
        controller.update_margin(last_top2_margin)
        prompt_lookup = StatefulPromptLookup(min_ngram=2, max_ngram=4) if enable_rad1 else None
        rad1_ctrl = (
            EmpiricalSpecController(
                # Qwen4 B>=2 exits B=1 hc_fuse/moe_9slot_split_v2 into batched MoE (~2.0-2.45x of B=1).
                prior_width_ratios={2: 2.00, 3: 2.10, 4: 2.18, 5: 2.25, 6: 2.32, 7: 2.38, 8: 2.45},
                prior_slope=0.08,
                prior_neural_draft_ratio=0.31,
                neural_prior_accept=0.75,
                lookup_prior_accept=0.84,
                max_pause_steps=8,
                min_gain_margin=1.05,
            )
            if enable_rad1
            else None
        )
        if rad1_ctrl is not None and last_top2_margin is not None:
            rad1_ctrl.set_last_top2_margin(last_top2_margin)
        context_tokens: List[int] = prompt_list + [int(first_tok)]
        cur_tok = first_tok
        _pass_ids_np = bool(
            getattr(model, "_supports_input_ids_np", False)
            and getattr(getattr(model, "engram_table", None), "mode", None) != "metal_nocopy"
        )
        use_spec_tree = spec_tree_enabled() and bool(getattr(model, "_supports_spec_tree", False))
        max_tree_nodes = resolve_spec_tree_max_nodes()
        spec_budget = VerifyBudget(is_stochastic=(temp > 0.0))
        step_costs = StepCosts()
        _propose_accepts_lattice = False
        try:
            _psig = inspect.signature(drafter.propose_block)
            _propose_accepts_lattice = (
                "return_lattice" in _psig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _psig.parameters.values())
            )
        except (TypeError, ValueError):
            _propose_accepts_lattice = False

        # Zero-RAM draft vocab shortlist (target verification ALWAYS runs full 248K vocab -> 100% lossless!)
        static_shortlist: Optional[DFlashStaticPrefixShortlist] = None
        shortlist_tiles: Optional[mx.array] = None
        shortlist_row_ids: Optional[mx.array] = None
        shortlist_tile_set: Set[int] = set()
        shortlist_max_tiles: int = 0
        if (
            dflash_shortlist_enabled()
            and hasattr(getattr(model, "lm_head", None), "forward_shortlist")
        ):
            lm_vocab = int(
                getattr(model.lm_head, "vocab_size", 0)
                or getattr(getattr(model, "config", None), "vocab_size", 0)
            )
            if lm_vocab > DFLASH_SHORTLIST_BASE_SIZE and (lm_vocab % 16 == 0):
                extra_special = set(eos_set) | {
                    TOOL_CALL_OPEN_ID,
                    TOOL_CALL_CLOSE_ID,
                    THINK_OPEN_ID,
                    THINK_CLOSE_ID,
                    *CODE_FENCE_IDS,
                }
                if dflash_static_prefix_shortlist_enabled():
                    static_shortlist = DFlashStaticPrefixShortlist(
                        context_tokens,
                        lm_vocab,
                        base_size=DFLASH_SHORTLIST_BASE_SIZE,
                        extra_special_ids=extra_special,
                    )
                    shortlist_tiles = static_shortlist.tiles
                    shortlist_row_ids = static_shortlist.row_ids
                else:
                    shortlist_tiles = build_draft_shortlist_tiles(
                        context_tokens,
                        lm_vocab,
                        base_size=DFLASH_SHORTLIST_BASE_SIZE,
                        extra_special_ids=extra_special,
                    )
                    shortlist_row_ids = shortlist_tiles_to_row_ids(shortlist_tiles).astype(mx.int32)
                    mx.eval(shortlist_tiles, shortlist_row_ids)
                    shortlist_tile_set = {int(x) for x in shortlist_tiles.tolist()}
                    shortlist_max_tiles = lm_vocab // 16

        def _maybe_extend_shortlist(new_toks: Sequence[int]) -> None:
            nonlocal shortlist_tiles, shortlist_row_ids
            if static_shortlist is not None:
                if static_shortlist.extend(new_toks):
                    shortlist_tiles = static_shortlist.tiles
                    shortlist_row_ids = static_shortlist.row_ids
                return
            if shortlist_tiles is None:
                return
            added = False
            for tid in new_toks:
                mt = int(tid) // 16
                if 0 <= mt < shortlist_max_tiles and mt not in shortlist_tile_set:
                    shortlist_tile_set.add(mt)
                    added = True
            if added:
                shortlist_tiles = mx.array(sorted(shortlist_tile_set), dtype=mx.uint32)
                shortlist_row_ids = shortlist_tiles_to_row_ids(shortlist_tiles).astype(mx.int32)

        # 2. Main speculative decode loop (RAD-1 Lookup + `DFlash2 L=8` <-> adaptive `L=1`).
        while gen_count < int(max_tokens):
            if cancel_event is not None and cancel_event.is_set():
                break
            remaining = int(max_tokens) - gen_count
            active_props = min(num_props, max(remaining - 1, 0))

            # 2a. RAD-1: check zero-cost StatefulPromptLookup + CrossRequestSessionIndex FIRST
            # (can accelerate copied code/JSON even while DFlash2 is paused in L=1 fallback!).
            lookup_draft_toks: Optional[List[int]] = None
            if (
                enable_rad1
                and active_props > 0
                and prompt_lookup is not None
                and rad1_ctrl is not None
            ):
                rad1_ctrl.judge_shadow_proposals(context_tokens)
                lk_draft, continuing = propose_free_lookup(
                    prompt_lookup,
                    session_index,
                    context_tokens,
                    active_props,
                    fresh_min_ngram=4,
                    use_match_gate=True,
                    stochastic=(temp > 0.0),
                )
                use_lk, k_lk = rad1_ctrl.should_prefer_lookup(
                    lk_draft,
                    continuing_copy=continuing,
                    max_lookup_k=active_props,
                    max_neural_k=active_props if controller.use_dflash else 0,
                    min_fresh_len=min(4, active_props),
                )
                if use_lk and k_lk > 0:
                    lookup_draft_toks = lk_draft[:k_lk]

            if remaining == 1 or (lookup_draft_toks is None and not controller.use_dflash):
                # Single-token L=1 step (final token or adaptive L=1 fallback).
                t_step0 = time.perf_counter()
                l1_kwargs: Dict[str, Any] = {
                    "cache": target_cache,
                    "tap_layers": tap_layers,
                    "tap_mode": drafter.tap_mode,
                    "capture_snapshots": False,
                }
                if _pass_ids_np:
                    l1_kwargs["input_ids_np"] = np.array([[cur_tok]], dtype=np.int64)
                h_1, taps_1 = _unpack_forward_hidden(
                    model.forward_hidden(
                        mx.array([[cur_tok]], dtype=mx.int32),
                        **l1_kwargs,
                    )
                )
                if temp <= 0.0 and eff_presence == 0.0 and _has_fused_argmax_top2:
                    tok_arr, v1_arr, v2_arr = model.lm_head.forward_argmax_top2(h_1)
                    if taps_1 is not None:
                        mx.eval(tok_arr, v1_arr, v2_arr, taps_1)
                    else:
                        mx.eval(tok_arr, v1_arr, v2_arr)
                    next_tok = int(tok_arr.reshape(-1)[0].item())
                    v1_f = float(v1_arr.reshape(-1)[0].item())
                    v2_f = float(v2_arr.reshape(-1)[0].item())
                    m_raw = v1_f - v2_f
                    last_top2_margin = m_raw if (math.isfinite(m_raw) and m_raw >= 0.0) else None
                else:
                    lg_1 = model.lm_head(h_1)
                    next_tok, last_top2_margin = _sample_single_logits_row_with_margin(
                        lg_1[0, 0],
                        temp=temp,
                        top_p=top_p,
                        top_k=top_k,
                        rng=rng,
                        presence_penalty=eff_presence,
                        seen_tokens=seen_tokens,
                        extra_eval=taps_1,
                    )
                work_interval.restart_period()
                if gap_reorder:
                    gap_holder.release()
                if next_tok not in eos_set and (gen_count + 1) < int(max_tokens):
                    _prefetch_engram_tokens(model, target_cache, [next_tok])
                step_elapsed = time.perf_counter() - t_step0
                stats.l1_ms += step_elapsed * 1000.0
                controller.update_margin(last_top2_margin)
                if rad1_ctrl is not None:
                    rad1_ctrl.record_plain_step(step_elapsed, last_top2_margin=last_top2_margin)

                # `cur_tok` is already committed in `target_cache` before yielding `next_tok`.
                ingested_gen_tokens.append(cur_tok)
                context_tokens.append(int(next_tok))
                seen_tokens.add(int(next_tok))
                _maybe_extend_shortlist([next_tok])
                if taps_1 is not None:
                    deferred_taps.append(taps_1)
                    deferred_tap_tokens += 1

                stats.l1_fallback_steps += 1
                gen_count += 1
                stats.generation_tokens = gen_count
                stats.generation_sec = max(time.perf_counter() - t_gen_start, 1e-9)
                yield StreamStep(
                    token=next_tok,
                    prompt_tokens=total_prompt,
                    generation_tokens=gen_count,
                    prompt_tps=stats.prompt_tps,
                    generation_tps=stats.generation_tps,
                    peak_memory_gb=_get_peak_gb(),
                )

                hit_stop = (next_tok in eos_set) or (gen_count >= int(max_tokens))
                switched = (
                    (not hit_stop)
                    and (remaining > 1)
                    and controller.observe_l1([next_tok], step_elapsed)
                )
                if hit_stop or switched or deferred_tap_tokens >= MAX_DEFERRED_DFLASH_TOKENS:
                    _flush_deferred_taps()

                cur_tok = next_tok
                if hit_stop:
                    break
                if stats.total_cycles % 64 == 0:
                    mx.clear_cache()
                continue

            draft_source = "lookup" if lookup_draft_toks is not None else "neural"
            # Rule 6 (v0.1.8): defer DFlashKvRing tap projection during lookup streaks!
            # Only flush before a lookup verify if queued taps hit MAX_DEFERRED_DFLASH_TOKENS;
            # before a neural DFlash2 draft, catch-up flush once and reset timers right after
            # so deferred tap flush cost never pollutes `StepCosts.observe_draft` or policy timing.
            if draft_source == "lookup":
                if deferred_tap_tokens >= MAX_DEFERRED_DFLASH_TOKENS:
                    _flush_deferred_taps()
            elif deferred_taps:
                _flush_deferred_taps()

            t_step0 = time.perf_counter()
            t_draft0 = t_step0
            draft_elapsed = 0.0
            slot0_prob: Optional[float] = None
            built_adaptive_tree = False
            draft_toks: List[int] = []
            cand_ids_for_ver: List[List[int]] = []
            q_rows_for_ver: List[List[float]] = []

            if lookup_draft_toks is not None:
                draft_toks = list(lookup_draft_toks)
                cand_ids_for_ver = [[d] for d in draft_toks]
                q_rows_for_ver = [[1.0] for _ in draft_toks]
                eff_props = len(draft_toks)
                verify_toks = [cur_tok, *draft_toks]
                tree_plan = SpecTreePlan.from_linear(verify_toks)
            else:
                want_tree = bool(use_spec_tree and active_props >= 2 and _propose_accepts_lattice)
                propose_kw: Dict[str, Any] = {"temp": temp, "rng": rng}
                if shortlist_tiles is not None:
                    propose_kw["shortlist_tiles"] = shortlist_tiles
                    propose_kw["shortlist_row_ids"] = shortlist_row_ids
                if want_tree:
                    propose_kw["return_lattice"] = True
                t_draft0 = time.perf_counter()
                path = drafter.propose_block(
                    model,
                    cur_tok,
                    dflash_ring,
                    **propose_kw,
                )
                draft_elapsed = time.perf_counter() - t_draft0
                stats.draft_ms += draft_elapsed * 1000.0
                step_costs.observe_draft(draft_elapsed * 1000.0)

                if (
                    want_tree
                    and path.unary_logits is not None
                    and path.pair_scores is not None
                    and len(path.candidate_ids) > 0
                ):
                    tree_depth_cap = min(max_tree_nodes - 1, max(remaining - 1, 0))
                    sam_peek = (
                        prompt_lookup.peek_continuation(
                            context_tokens, tree_depth_cap, min_match=3
                        )
                        if (enable_rad1 and prompt_lookup is not None and tree_depth_cap > 0)
                        else None
                    )
                    if temp > 0.0:
                        assert rng is not None
                        tree_plan = build_stochastic_tree_unbiased(
                            cur_tok,
                            path.unary_logits,
                            path.candidate_ids,
                            path.pair_scores,
                            spec_budget,
                            step_costs,
                            rng=rng,
                            sam_peek=sam_peek,
                            max_nodes=max_tree_nodes,
                            depth_cap=tree_depth_cap,
                            temp=temp,
                            rad1_ctrl=rad1_ctrl,
                        )
                    else:
                        tree_plan = build_adaptive_spec_tree(
                            cur_tok,
                            path.unary_logits,
                            path.candidate_ids,
                            path.pair_scores,
                            spec_budget,
                            step_costs,
                            sam_peek=sam_peek,
                            max_nodes=max_tree_nodes,
                            depth_cap=tree_depth_cap,
                            temp=0.0,
                            rad1_ctrl=rad1_ctrl,
                        )
                    # Skip `compute_conf_truncated_props` when adaptive tree builder is active
                    # so we never double-truncate a calibrated tree!
                    verify_toks = list(tree_plan.tokens)
                    eff_props = tree_plan.max_depth()
                    built_adaptive_tree = True
                else:
                    draft_toks = list(path.tokens[:active_props])
                    cand_ids_for_ver = list(path.candidate_ids[:active_props])
                    q_rows_for_ver = list(path.q_rows[:active_props])
                    slot0_prob = path.slot0_prob

                    # Confidence-gated verify window truncation (lossless; greedy `temp <= 0.0` ONLY!).
                    if temp <= 0.0 and controller.enabled and len(draft_toks) > 2:
                        trunc_props = compute_conf_truncated_props(
                            len(draft_toks),
                            slot0_prob=slot0_prob,
                            last_top2_margin=last_top2_margin,
                            rad1_ctrl=rad1_ctrl,
                            controller=controller,
                            temp=temp,
                        )
                        if trunc_props < len(draft_toks):
                            draft_toks = draft_toks[:trunc_props]
                            cand_ids_for_ver = cand_ids_for_ver[:trunc_props]
                            q_rows_for_ver = q_rows_for_ver[:trunc_props]

                    # P1.2 linear SAM tail-chaining when `spec_tree` is off or target lacks tree verify.
                    if (
                        enable_rad1
                        and rad1_chain_enabled()
                        and prompt_lookup is not None
                        and len(draft_toks) > 0
                    ):
                        max_sam_props = min(
                            max(active_props, max_tree_nodes - 1), max(remaining - 1, 0)
                        )
                        chained_extra: List[int] = []
                        if max_sam_props > len(draft_toks):
                            min_agree_match = 8 if temp > 0.0 else 6
                            sam_peek = prompt_lookup.peek_continuation(
                                context_tokens, max_sam_props, min_match=min_agree_match
                            )
                            if (
                                sam_peek is not None
                                and len(sam_peek[1]) > len(draft_toks)
                                and sam_peek[1][: len(draft_toks)] == draft_toks
                            ):
                                chained_extra = sam_peek[1][len(draft_toks) : max_sam_props]
                        if not chained_extra and len(draft_toks) < active_props:
                            chained_extra, _ = propose_chain_suffix(
                                context_tokens,
                                draft_toks,
                                prompt_lookup=prompt_lookup,
                                session_index=session_index,
                                max_extra=active_props - len(draft_toks),
                                min_ngram=3,
                            )
                        if chained_extra:
                            draft_toks.extend(chained_extra)
                            for c_tok in chained_extra:
                                cand_ids_for_ver.append([int(c_tok)])
                                q_rows_for_ver.append([1.0])

                    eff_props = len(draft_toks)
                    verify_toks = [cur_tok, *draft_toks]
                    tree_plan = SpecTreePlan.from_linear(verify_toks)

            if not tree_plan.is_tree:
                _prefetch_engram_tokens(model, target_cache, verify_toks)

            t_v0 = time.perf_counter()
            verify_ids = mx.array([verify_toks], dtype=mx.int32)
            ver_kwargs: Dict[str, Any] = {
                "cache": target_cache,
                "tap_layers": tap_layers,
                "tap_mode": drafter.tap_mode,
                "capture_snapshots": True,
            }
            if _pass_ids_np:
                ver_kwargs["input_ids_np"] = np.asarray([verify_toks], dtype=np.int64)
            if tree_plan.is_tree:
                ver_kwargs["tree_plan"] = tree_plan
            h_ver, verify_taps = _unpack_forward_hidden(
                model.forward_hidden(
                    verify_ids,
                    **ver_kwargs,
                )
            )
            use_fused_verify_argmax = (
                temp <= 0.0 and eff_presence == 0.0 and _has_fused_argmax_top2
            )
            verify_logits: Optional[mx.array] = None
            if not use_fused_verify_argmax:
                verify_logits = model.lm_head(h_ver)
            # Release previous round's held verify arrays only AFTER the next GPU graph is built.
            if gap_reorder:
                gap_holder.release()

            edge_obs: List[EdgeObs] = []
            if built_adaptive_tree:
                if temp <= 0.0:
                    if use_fused_verify_argmax:
                        target_preds, target_v1, target_v2 = model.lm_head.forward_argmax_top2(
                            h_ver
                        )
                        if verify_taps is not None:
                            mx.eval(target_preds, target_v1, target_v2, verify_taps)
                        else:
                            mx.eval(target_preds, target_v1, target_v2)
                        work_interval.restart_period()
                        pred_list = [int(x) for x in target_preds.reshape(-1).tolist()]
                        v1_list = target_v1.reshape(-1).tolist()
                        v2_list = target_v2.reshape(-1).tolist()
                        commit_indices, bonus_or_fix, edge_obs = verify_greedy_tree_observed(
                            tree_plan, pred_list
                        )
                        carry_row = min(commit_indices[-1], len(pred_list) - 1)
                        margin_raw = float(v1_list[carry_row]) - float(v2_list[carry_row])
                        last_top2_margin = (
                            margin_raw
                            if (math.isfinite(margin_raw) and margin_raw >= 0.0)
                            else None
                        )
                    else:
                        assert verify_logits is not None
                        (
                            commit_indices,
                            bonus_or_fix,
                            edge_obs,
                            last_top2_margin,
                        ) = _verify_greedy_tree_logits(
                            verify_logits,
                            verify_taps,
                            tree_plan,
                            presence_penalty=eff_presence,
                            seen_tokens=seen_tokens,
                        )
                        work_interval.restart_period()
                else:
                    assert rng is not None and verify_logits is not None
                    commit_indices, bonus_or_fix, edge_obs = _verify_stochastic_tree_logits(
                        verify_logits,
                        verify_taps,
                        tree_plan,
                        temp=temp,
                        top_p=top_p,
                        top_k=top_k,
                        rng=rng,
                        presence_penalty=eff_presence,
                        seen_tokens=seen_tokens,
                    )
                    work_interval.restart_period()
                    last_top2_margin = None
                accepted_toks = [int(tree_plan.tokens[idx]) for idx in commit_indices[1:]]
                n_accepted = len(accepted_toks)
            else:
                if temp <= 0.0:
                    if use_fused_verify_argmax:
                        target_preds, target_v1, target_v2 = model.lm_head.forward_argmax_top2(
                            h_ver
                        )
                        if verify_taps is not None:
                            mx.eval(target_preds, target_v1, target_v2, verify_taps)
                        else:
                            mx.eval(target_preds, target_v1, target_v2)
                        work_interval.restart_period()
                        pred_list = [int(x) for x in target_preds.reshape(-1).tolist()]
                        v1_list = target_v1.reshape(-1).tolist()
                        v2_list = target_v2.reshape(-1).tolist()
                        n_accepted, bonus_or_fix = verify_greedy_chain(draft_toks, pred_list)
                        carry_row = min(n_accepted, len(pred_list) - 1)
                        margin_raw = float(v1_list[carry_row]) - float(v2_list[carry_row])
                        last_top2_margin = (
                            margin_raw
                            if (math.isfinite(margin_raw) and margin_raw >= 0.0)
                            else None
                        )
                    else:
                        assert verify_logits is not None
                        n_accepted, bonus_or_fix, last_top2_margin = _verify_greedy_logits(
                            verify_logits,
                            verify_taps,
                            draft_toks,
                            presence_penalty=eff_presence,
                            seen_tokens=seen_tokens,
                        )
                        work_interval.restart_period()
                else:
                    assert rng is not None and verify_logits is not None
                    n_accepted, bonus_or_fix = _verify_stochastic_logits(
                        verify_logits,
                        verify_taps,
                        draft_toks,
                        cand_ids_for_ver,
                        q_rows_for_ver,
                        temp=temp,
                        top_p=top_p,
                        top_k=top_k,
                        rng=rng,
                        presence_penalty=eff_presence,
                        seen_tokens=seen_tokens,
                    )
                    work_interval.restart_period()
                    last_top2_margin = None
                commit_indices = list(range(n_accepted + 1))
                accepted_toks = list(draft_toks[:n_accepted])

            ver_elapsed = time.perf_counter() - t_v0
            stats.verify_ms += ver_elapsed * 1000.0
            step_costs.observe_verify(len(verify_toks), ver_elapsed * 1000.0)
            if edge_obs:
                spec_budget.observe_step(edge_obs)

            stats.dflash_cycles += 1
            stats.total_drafted += eff_props
            stats.total_accepted_draft += n_accepted
            if draft_source == "lookup":
                stats.lookup_cycles += 1
                stats.lookup_drafted += eff_props
                stats.lookup_accepted += n_accepted
                if prompt_lookup is not None:
                    prompt_lookup.observe_match_gate_outcome(
                        n_accepted, stochastic=(temp > 0.0)
                    )
            while len(stats.accepted_hist) <= n_accepted:
                stats.accepted_hist.append(0)
            stats.accepted_hist[n_accepted] += 1

            controller.update_margin(last_top2_margin)
            if rad1_ctrl is not None:
                rad1_ctrl.record_verify_step(
                    width=len(verify_toks),
                    verify_sec=ver_elapsed,
                    source=draft_source,
                    drafted=eff_props,
                    accepted=n_accepted,
                    draft_sec=draft_elapsed,
                    last_top2_margin=last_top2_margin,
                )

            # Pre-compute planned block stop / keep count for GapReorder.
            planned_stop = False
            planned_emitted_drafts = 0
            sim_gen = gen_count
            for d_tok in accepted_toks:
                sim_gen += 1
                if d_tok in eos_set or sim_gen >= int(max_tokens):
                    planned_stop = True
                    break
                planned_emitted_drafts += 1
            if not planned_stop:
                sim_gen += 1
                if bonus_or_fix in eos_set or sim_gen >= int(max_tokens):
                    planned_stop = True
            planned_keep = planned_emitted_drafts + 1
            planned_commit_indices = commit_indices[:planned_keep]

            # GapReorder: hold stale verify arrays and queue rollback + drafter ring async_eval
            # BEFORE yielding StreamSteps / detokenization so the GPU stays busy during host yield.
            # On lookup rounds (Rule 6), defer ring tap projection instead of eager append.
            eager_ring_done = False
            eager_cache_done = False
            pre_ring_snap: Optional[DFlashRingSnapshot] = None
            if gap_reorder:
                gap_holder.hold(h_ver, verify_logits, verify_ids)
                t_rb0 = time.perf_counter()
                eager_cache_done = (planned_keep == 1) or (
                    cache is None and cache_state_out is None
                )
                if eager_cache_done:
                    _rollback_target_cache(
                        target_cache, tree_plan, planned_commit_indices, len(verify_toks)
                    )
                    ingested_gen_tokens.extend(
                        int(verify_toks[idx]) for idx in planned_commit_indices
                    )
                if draft_source == "neural" and verify_taps is not None:
                    if not eager_cache_done:
                        pre_ring_snap = dflash_ring.snapshot()
                    drafter.append_context_hidden(
                        _gather_kept_taps(verify_taps, tree_plan, planned_commit_indices),
                        dflash_ring,
                        lazy=(not planned_stop),
                    )
                    if not planned_stop:
                        _async_eval_ring(dflash_ring)
                    eager_ring_done = True
                stats.rollback_ms += (time.perf_counter() - t_rb0) * 1000.0
                if not planned_stop:
                    _prefetch_engram_tokens(model, target_cache, [bonus_or_fix])

            # Yield accepted drafts + bonus/fix while preserving exact mid-block EOS and
            # consumer `break` / `gen.close()` cache/ring rollback semantics.
            stop = False
            emitted_drafts = 0
            step_emitted: List[int] = []
            need_pending = (not eager_cache_done) or (
                not eager_ring_done and verify_taps is not None
            )
            pending_verify = (
                (
                    verify_toks,
                    verify_taps,
                    tree_plan,
                    commit_indices,
                    0,
                    pre_ring_snap,
                    eager_cache_done,
                )
                if need_pending
                else None
            )

            for d_tok in accepted_toks:
                gen_count += 1
                step_emitted.append(d_tok)
                context_tokens.append(int(d_tok))
                seen_tokens.add(int(d_tok))
                stats.generation_tokens = gen_count
                stats.generation_sec = max(time.perf_counter() - t_gen_start, 1e-9)
                yield StreamStep(
                    token=d_tok,
                    prompt_tokens=total_prompt,
                    generation_tokens=gen_count,
                    prompt_tps=stats.prompt_tps,
                    generation_tps=stats.generation_tps,
                    peak_memory_gb=_get_peak_gb(),
                )
                if d_tok in eos_set or gen_count >= int(max_tokens):
                    stop = True
                    break
                emitted_drafts += 1
                if need_pending:
                    pending_verify = (
                        verify_toks,
                        verify_taps,
                        tree_plan,
                        commit_indices,
                        emitted_drafts,
                        pre_ring_snap,
                        eager_cache_done,
                    )

            if not stop:
                gen_count += 1
                step_emitted.append(bonus_or_fix)
                context_tokens.append(int(bonus_or_fix))
                seen_tokens.add(int(bonus_or_fix))
                stats.generation_tokens = gen_count
                stats.generation_sec = max(time.perf_counter() - t_gen_start, 1e-9)
                yield StreamStep(
                    token=bonus_or_fix,
                    prompt_tokens=total_prompt,
                    generation_tokens=gen_count,
                    prompt_tps=stats.prompt_tps,
                    generation_tps=stats.generation_tps,
                    peak_memory_gb=_get_peak_gb(),
                )
                if bonus_or_fix in eos_set or gen_count >= int(max_tokens):
                    stop = True

            if not eager_cache_done or not eager_ring_done:
                t_rb0 = time.perf_counter()
                keep = emitted_drafts + 1
                final_commit_indices = commit_indices[:keep]
                if not eager_cache_done:
                    _rollback_target_cache(
                        target_cache, tree_plan, final_commit_indices, len(verify_toks)
                    )
                    ingested_gen_tokens.extend(
                        int(verify_toks[idx]) for idx in final_commit_indices
                    )
                if not eager_ring_done and verify_taps is not None:
                    kept_taps = _gather_kept_taps(verify_taps, tree_plan, final_commit_indices)
                    if draft_source == "lookup":
                        deferred_taps.append(kept_taps)
                        deferred_tap_tokens += keep
                        if stop or deferred_tap_tokens >= MAX_DEFERRED_DFLASH_TOKENS:
                            _flush_deferred_taps()
                    else:
                        drafter.append_context_hidden(kept_taps, dflash_ring, lazy=(not stop))
                pending_verify = None
                stats.rollback_ms += (time.perf_counter() - t_rb0) * 1000.0
            else:
                pending_verify = None

            if draft_source == "neural":
                switched = (not stop) and controller.observe_dflash(
                    step_emitted, time.perf_counter() - t_step0
                )
                # P0.2 + P1.1: gate consecutive_zeros hair-trigger strictly to greedy `temp <= 0.0`
                # and suppress hair-trigger ejection during `<think>` reasoning traces!
                if (
                    not switched
                    and not stop
                    and temp <= 0.0
                    and not controller.in_think
                    and enable_rad1
                    and controller.enabled
                    and rad1_ctrl is not None
                    and rad1_ctrl.reach["neural"].consecutive_zeros >= 3
                ):
                    controller._switch_to_l1(backoff_probe=True)
                    switched = True
                if switched:
                    dflash_ring.materialize()
            else:
                # Rule 5 (v0.1.8): synchronize flags & switch cleanly to L=1 on TOOL_CALL_OPEN_ID.
                if not stop and controller.observe_lookup(step_emitted):
                    if deferred_tap_tokens >= MAX_DEFERRED_DFLASH_TOKENS:
                        _flush_deferred_taps()

            cur_tok = bonus_or_fix
            _maybe_extend_shortlist(step_emitted)
            if stop:
                break
            if not gap_reorder:
                _prefetch_engram_tokens(model, target_cache, [cur_tok])
            if stats.dflash_cycles % 32 == 0:
                mx.clear_cache()

    finally:
        _clear_engram_prefetch(model)
        if pending_verify is not None:
            t_rb0 = time.perf_counter()
            v_toks, v_taps, v_plan, v_cidx, e_drafts, pre_snap, cache_committed = pending_verify
            keep = e_drafts + 1
            final_cidx = v_cidx[:keep]
            if not cache_committed:
                _rollback_target_cache(target_cache, v_plan, final_cidx, len(v_toks))
                ingested_gen_tokens.extend(int(v_toks[idx]) for idx in final_cidx)
            if pre_snap is not None:
                dflash_ring.rewind(pre_snap)
            if v_taps is not None:
                deferred_taps.append(_gather_kept_taps(v_taps, v_plan, final_cidx))
                deferred_tap_tokens += keep
            pending_verify = None
            stats.rollback_ms += (time.perf_counter() - t_rb0) * 1000.0

        gap_holder.release()
        _flush_deferred_taps()
        dflash_ring.materialize()
        work_interval.exit()
        preramp.notify_work_done()

        if t_gen_start > 0.0:
            stats.generation_sec = max(time.perf_counter() - t_gen_start, 1e-9)
        stats.peak_memory_gb = _get_peak_gb()
        stats.active_memory_gb = _get_active_gb()
        _record_cache_state()


__all__ = [
    "DFLASH_DEFAULT_REPO_ID",
    "TOOL_CALL_OPEN_ID",
    "TOOL_CALL_CLOSE_ID",
    "THINK_OPEN_ID",
    "THINK_CLOSE_ID",
    "CODE_FENCE_IDS",
    "DFLASH_STOCHASTIC_EVAL_WINDOW",
    "DFLASH_CODE_REPROBE_INTERVAL",
    "DFLASH_REPROBE_MIN_INTERVAL",
    "DFLASH_REPROBE_MAX_INTERVAL",
    "MAX_DEFERRED_DFLASH_TOKENS",
    "DFLASH_SHORTLIST_BASE_SIZE",
    "dflash_shortlist_enabled",
    "dflash_parallel_topk_enabled",
    "dflash_conf_trunc_enabled",
    "dflash_gap_reorder_enabled",
    "dflash_static_prefix_shortlist_enabled",
    "dflash_fused_kernels_enabled",
    "resolve_dflash_quant",
    "DFlashConfig",
    "DFlashRingSnapshot",
    "DFlashKvRing",
    "DFlashGroupedConv",
    "DFlashDecoderLayer",
    "SelectedDraftPath",
    "walk_lattice",
    "CandidateSelector",
    "CoastlineQwen4DFlashDrafter",
    "load_qwen4_dflash",
    "DFlashAdaptiveController",
    "DFlashSpecStats",
    "DFlashStaticPrefixShortlist",
    "GapReorderBuffer",
    "compute_conf_truncated_props",
    "verify_greedy_chain",
    "verify_stochastic_chain_sparse",
    "speculative_stream_generate_qwen4_dflash",
]
