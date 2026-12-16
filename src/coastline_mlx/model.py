"""Full 64-layer Qwen3.8-27B Coastline MLX Model (`Qwen3_5ForConditionalGeneration` text backbone).

Architectural parity invariants (audited against `transformers/models/qwen3_5/modeling_qwen3_5.py`
and `mlx_lm/models/qwen3_5.py`):
  - 64 hybrid decoder layers: 48 GatedDeltaNet (`L % 4 != 3`) + 16 Full Gated Attention (`L % 4 == 3`).
  - Zero-centered RMSNorm (`1.0 + weight` in FP32!) for `input_layernorm`,
    `post_attention_layernorm`, `q_norm`, `k_norm`, and final `norm`.
  - Raw Gated RMSNorm (NO `+ 1.0`!) for `linear_attn.norm` (`silu(z_f32) * rms_norm(x, w)`).
  - Full Attention: QK-norm BEFORE partial NeoX RoPE (`rotary_dim=64`, `base=10_000_000.0`,
    `traditional=False`), output sigmoid gating `attn * sigmoid(gate)`.
  - GatedDeltaNet: depthwise causal `conv1d` (`kernel_size=4`, zero-overhead `L==1` dot path +
    general `mx.conv1d` for `L>1`) + SiLU, FP32 L2-norm + `Dk**-0.5` scaling on `q`,
    FP32 `A_log` / `dt_bias` decay gates, `mlx_lm.models.gated_delta.gated_delta_update` for
    decode & parity + `mx.fast.gated_delta_update` for long prefill (`L >= 16`).
  - Fused Metal prologue/epilogue/MLP transitions for 27B widths (`d=5120`, `inter=17408`):
      * `fused_rmsnorm_basis_forward_5120` computed ONCE per attention / DeltaNet / MLP block
      * `cquant_dual_gemv_175` for fused `(gate_proj, up_proj)` on single-token decode
      * `fused_mlp_basis_swiglu_basis_17408` for fused `H_L^T -> SwiGLU -> H_R`
      * `fused_basis_inv_residual_add_5120` for fused `H_L^T + residual`
    with exact unfused fallbacks for smaller synthetic test dimensions.
  - 100% cache-compatible with `mlx_lm` (`ArraysCache(size=2)` for DeltaNet, `KVCache()` for Full Attn).
"""

from __future__ import annotations

import gc
import inspect
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import (
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention as mlx_lm_sdpa,
)
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.gated_delta import (
    gated_delta_kernel as mlx_lm_gated_delta_kernel,
    gated_delta_update as mlx_lm_gated_delta_update,
)

from coastline_mlx.kernels.fused import (
    fused_attn_gate_basis_6144,
    fused_gated_delta_with_snapshots,
    fused_gdn_pre_delta_decode,
    fused_gdn_pre_delta_multi,
    fused_qknorm_rope_decode,
    fused_qknorm_rope_multi,
    fused_rmsnorm_gated_basis_6144,
)
from coastline_mlx.kernels.gdn_deferred import (
    MAX_DEFERRED_REPLAY,
    can_use_deferred_gdn_kernel,
    deferred_gdn_enabled,
    fused_gated_delta_deferred_step,
    replay_gated_delta_state,
)
from coastline_mlx.kernels.gemv import (
    cquant_dual_gemv_175,
    cquant_dual_gemv_v5_hyb_175,
)
try:
    from coastline_mlx.kernels.gemv import cquant_dual_gemm_small_b_175
except ImportError:  # pragma: no cover - fallback when gemv_kernels lacks small-B dual
    cquant_dual_gemm_small_b_175 = None  # type: ignore[assignment]
from coastline_mlx.kernels.transforms import (
    BACKBONE_LEFT_SEED,
    BACKBONE_RIGHT_SEED,
    BACKBONE_SEED,
    EMBED_SEED,
    LM_HEAD_SEED,
    OrthogonalBasis1DMLX,
    fused_mlp_basis_swiglu_basis_17408,
    fused_basis_inv_residual_add_5120,
    fused_rmsnorm_basis_forward_5120,
    get_ortho_basis,
)
from coastline_mlx.layers import (
    CoastlineQuantEmbedding,
    CoastlineQuantLinear,
    CoastlineQuantLMHead,
)


# ==============================================================================
# 1. Model Configuration
# ==============================================================================


@dataclass
class CoastlineQwen38Config:
    """Configuration for Qwen3.8-27B (`Qwen3_5ForConditionalGeneration` text backbone)."""

    vocab_size: int = 248320
    hidden_size: int = 5120
    intermediate_size: int = 17408
    num_hidden_layers: int = 64
    full_attention_interval: int = 4
    rms_norm_eps: float = 1e-6

    # Full Gated Self-Attention
    num_attention_heads: int = 24
    num_key_value_heads: int = 4
    head_dim: int = 256
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25

    # Linear Attention (GatedDeltaNet)
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_num_value_heads: int = 48
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4

    # Optional explicit per-layer schedule & metadata
    layer_types: Optional[List[str]] = None
    max_position_embeddings: int = 262144
    bos_token_id: int = 248044
    eos_token_id: Union[int, List[int]] = 248044
    attention_bias: bool = False
    tie_word_embeddings: bool = False

    # Coastline Coastline deterministic Basis seeds
    backbone_seed: int = BACKBONE_SEED
    embed_seed: int = EMBED_SEED
    lm_head_seed: int = LM_HEAD_SEED

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def backbone_left_seed(self) -> int:
        return int(self.backbone_seed) * 1009 + 3

    @property
    def backbone_right_seed(self) -> int:
        return int(self.backbone_seed) * 1009 + 7

    def is_linear_layer(self, layer_idx: int) -> bool:
        if self.layer_types is not None and layer_idx < len(self.layer_types):
            return self.layer_types[layer_idx] == "linear_attention"
        return (layer_idx + 1) % self.full_attention_interval != 0

    @classmethod
    def from_dict(cls, params: Dict[str, Any]) -> "CoastlineQwen38Config":
        """Load from either HF `config.json` (with `text_config`) or a flat config dict."""
        src = params["text_config"] if isinstance(params.get("text_config"), dict) else params
        rope_params = src.get("rope_parameters") or {}

        rope_theta = rope_params.get("rope_theta", src.get("rope_theta", cls.rope_theta))
        partial_rotary_factor = rope_params.get(
            "partial_rotary_factor",
            src.get("partial_rotary_factor", cls.partial_rotary_factor),
        )

        valid_fields = set(inspect.signature(cls).parameters.keys())
        kwargs: Dict[str, Any] = {}
        for k, v in src.items():
            if k in valid_fields:
                kwargs[k] = v
        kwargs["rope_theta"] = float(rope_theta)
        kwargs["partial_rotary_factor"] = float(partial_rotary_factor)
        if kwargs.get("head_dim") is None:
            hs = int(kwargs.get("hidden_size", cls.hidden_size))
            nh = int(kwargs.get("num_attention_heads", cls.num_attention_heads))
            kwargs["head_dim"] = hs // nh
        return cls(**kwargs)

    @classmethod
    def from_json(cls, path: str | Path) -> "CoastlineQwen38Config":
        data = json.loads(Path(path).read_text())
        return cls.from_dict(data)


# ==============================================================================
# 2. Normalization Modules (Zero-Centered FP32 vs. Raw Gated RMSNorm)
# ==============================================================================


class CoastlineZeroCenteredRMSNorm(nn.Module):
    """Zero-centered RMSNorm matching upstream `Qwen3_5RMSNorm`:
        y = (rms_norm(x.float(), eps) * (1.0 + weight.float())).astype(x.dtype)

    Stores `weight_plus_1 = 1.0 + raw_weight.astype(mx.float32)` in FP32 so both
    standalone calls and `fused_rmsnorm_basis_forward_5120` preserve full FP32 ULP accuracy.
    """

    def __init__(self, dims: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dims = int(dims)
        self.eps = float(eps)
        self.weight_plus_1 = mx.ones((self.dims,), dtype=mx.float32)

    def load_raw_weight(self, raw_weight: mx.array) -> None:
        self.weight_plus_1 = 1.0 + raw_weight.astype(mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x.astype(mx.float32), self.weight_plus_1, self.eps).astype(x.dtype)


class CoastlineRMSNormGated(nn.Module):
    """Gated RMSNorm matching upstream `Qwen3_5RMSNormGated` (NO `+ 1.0`!).

    Computes:
        x_norm = mx.fast.rms_norm(x, weight, eps)
        out    = (silu(z.float32) * x_norm.float32).astype(x.dtype)
    """

    def __init__(self, dims: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dims = int(dims)
        self.eps = float(eps)
        self.weight = mx.ones((self.dims,), dtype=mx.bfloat16)

    def __call__(self, x: mx.array, z: mx.array) -> mx.array:
        x_norm = mx.fast.rms_norm(x, self.weight.astype(x.dtype), self.eps)
        return (nn.silu(z.astype(mx.float32)) * x_norm.astype(mx.float32)).astype(x.dtype)


# ==============================================================================
# 2b. Exact-Rollback Hybrid Cache (GatedDeltaNet Snapshots + Full-Attn KV Trim)
# ==============================================================================


class CoastlineGDNCache(ArraysCache):
    """Exact-rollback GatedDeltaNet cache extending `mlx_lm`'s `ArraysCache(size=2)`.

    100% compatible with `mlx_lm` (`self[0]` = `conv_state`, `self[1]` = `ssm_state`,
    `self.state` = `(self.cache, self.left_padding, self.lengths)`).

    During speculative verify (`capture_snapshots=True` on `L` tokens):
      - `conv_history`: `[B, K_conv - 1 + L, conv_dim]` so `conv_state` after token
        `t` (`0 .. L - 1`) is `conv_history[:, t + 1 : t + 1 + n_keep, :]`.
      - Zero-copy deferred replay (`COASTLINE_DEFERRED_GDN=1`): on partial accept
        (`0 <= n_accepted < L - 1`), leaves `self._cache_list[1]` at the untouched
        `pre_ssm` (0 DRAM state write!) and stashes only tiny `(k_rep, v_rep, g_rep,
        beta_rep)` inputs (up to `MAX_DEFERRED_REPLAY` chained tokens) to be fused
        in-register into the next decode or verify step via `fused_gated_delta_deferred_step`.
      - Accessing `self[1]`, `self.cache`, or `self.flush_deferred()` materializes any
        pending replay automatically; `self.state` and `self.get_ssm_and_pending()` do
        NOT flush so `mx.async_eval([c.state ...])` in the decode loop stays zero-copy.
    """

    def __init__(self, left_padding: Optional[List[int]] = None) -> None:
        self._cache_list: List[Optional[mx.array]] = [None, None]
        self._pending_replay: Optional[Tuple[mx.array, mx.array, mx.array, mx.array]] = None
        self._verify_pending_prefix: Optional[
            Tuple[mx.array, mx.array, mx.array, mx.array]
        ] = None
        super().__init__(size=2, left_padding=left_padding)
        self.conv_history: Optional[mx.array] = None
        self.ssm_snapshots: Optional[mx.array] = None
        self.pre_ssm: Optional[mx.array] = None
        self.replay_args: Optional[Tuple[mx.array, ...]] = None
        self._snap_len: int = 0
        self._conv_keep: int = 3

    @property
    def cache(self) -> List[Optional[mx.array]]:
        """Concrete `[conv_state, ssm_state]`, flushing any pending deferred replay first."""
        if self._pending_replay is not None:
            self.flush_deferred()
        return self._cache_list

    @cache.setter
    def cache(self, value: List[Optional[mx.array]]) -> None:
        self._cache_list = value
        self._pending_replay = None
        self._verify_pending_prefix = None

    @property
    def state(self):
        # Never flush here so `mx.async_eval([c.state for c in target_cache])` stays zero-copy.
        return self._cache_list, self.left_padding, self.lengths

    @state.setter
    def state(self, v) -> None:
        cache_list, self.left_padding, self.lengths = v
        self._cache_list = cache_list
        self._pending_replay = None
        self._verify_pending_prefix = None

    @property
    def batch_size(self) -> int:
        for c in self._cache_list:
            if c is not None:
                return c.shape[0]
        if self.left_padding is not None:
            return self.left_padding.size
        if self.lengths is not None:
            return self.lengths.size
        return 1

    def empty(self) -> bool:
        return self._cache_list[0] is None

    @property
    def nbytes(self) -> int:
        total = sum(c.nbytes for c in self._cache_list if c is not None)
        if self._pending_replay is not None:
            total += sum(arr.nbytes for arr in self._pending_replay)
        return total

    @property
    def has_pending_replay(self) -> bool:
        return self._pending_replay is not None

    @property
    def pending_replay_len(self) -> int:
        if self._pending_replay is None:
            return 0
        return int(self._pending_replay[0].shape[1])

    @property
    def raw_ssm_state(self) -> Optional[mx.array]:
        """Return raw base SSM state (`_cache_list[1]`) WITHOUT flushing deferred replay."""
        return self._cache_list[1]

    def get_ssm_and_pending(
        self,
    ) -> Tuple[Optional[mx.array], Optional[Tuple[mx.array, mx.array, mx.array, mx.array]]]:
        """Return `(base_ssm, pending_replay)` WITHOUT triggering a flush."""
        return self._cache_list[1], self._pending_replay

    def set_ssm_state(self, state: Optional[mx.array], *, clear_pending: bool = True) -> None:
        """Update SSM state slot directly."""
        self._cache_list[1] = state
        if clear_pending:
            self._pending_replay = None

    def __getitem__(self, idx: int) -> Optional[mx.array]:
        if idx == 1 and self._pending_replay is not None:
            self.flush_deferred()
        return self._cache_list[idx]

    def __setitem__(self, idx: int, value: Optional[mx.array]) -> None:
        self._cache_list[idx] = value
        if idx == 1:
            self._pending_replay = None

    def flush_deferred(self) -> bool:
        """Materialize any pending deferred replay into `self._cache_list[1]` and clear it."""
        pending = self._pending_replay
        if pending is None:
            return False
        k_rep, v_rep, g_rep, beta_rep = pending
        rewound = replay_gated_delta_state(
            k_rep, v_rep, g_rep, beta_rep, state_in=self._cache_list[1]
        )
        self._cache_list[1] = rewound
        self._pending_replay = None
        return True

    def filter(self, batch_indices) -> None:
        self.flush_deferred()
        super().filter(batch_indices)

    def extend(self, other) -> None:
        self.flush_deferred()
        if hasattr(other, "flush_deferred"):
            other.flush_deferred()
        super().extend(other)

    def extract(self, idx):
        self.flush_deferred()
        return super().extract(idx)

    @classmethod
    def from_state(cls, state):
        obj = super().from_state(state)
        obj.conv_history = None
        obj.ssm_snapshots = None
        obj.pre_ssm = None
        obj.replay_args = None
        obj._pending_replay = None
        obj._verify_pending_prefix = None
        obj._snap_len = 0
        obj._conv_keep = 3
        return obj

    def set_snapshots(
        self,
        conv_history: mx.array,
        ssm_snapshots: Optional[mx.array],
        step_len: int,
        n_keep: int = 3,
    ) -> None:
        self.conv_history = conv_history
        self.ssm_snapshots = ssm_snapshots
        self.pre_ssm = None
        self.replay_args = None
        self._verify_pending_prefix = None
        self._snap_len = int(step_len)
        self._conv_keep = int(n_keep)

    def set_replay_snapshots(
        self,
        conv_history: mx.array,
        pre_ssm: Optional[mx.array],
        replay_args: Tuple[mx.array, ...],
        step_len: int,
        n_keep: int = 3,
        pending_prefix: Optional[Tuple[mx.array, mx.array, mx.array, mx.array]] = None,
    ) -> None:
        """Zero-copy GDN rollback state (0 extra FP32 snapshot bytes written during verify!)."""
        self.conv_history = conv_history
        self.ssm_snapshots = None
        self.pre_ssm = pre_ssm
        self.replay_args = replay_args
        self._verify_pending_prefix = pending_prefix
        self._snap_len = int(step_len)
        self._conv_keep = int(n_keep)

    def clear_snapshots(self) -> None:
        self.conv_history = None
        self.ssm_snapshots = None
        self.pre_ssm = None
        self.replay_args = None
        self._verify_pending_prefix = None
        self._snap_len = 0

    def rollback(self, n_accepted: int) -> None:
        """Roll back `conv_state` and `ssm_state` to after step `n_accepted` (`0 .. L - 1`).

        `n_accepted` is the number of accepted draft tokens in a verify block of
        `L = num_draft_tokens + 1` tokens, meaning tokens `0 .. n_accepted`
        (`n_accepted + 1` tokens total) are kept.
        """
        idx = int(n_accepted)
        if self._snap_len <= 0 or self.conv_history is None:
            raise RuntimeError(
                "CoastlineGDNCache.rollback() called without active snapshots; "
                "run forward with capture_snapshots=True first."
            )
        if not (0 <= idx < self._snap_len):
            raise ValueError(
                f"n_accepted={idx} out of range for snapshot length {self._snap_len} "
                f"(expected 0 <= n_accepted < {self._snap_len})"
            )

        self._cache_list[0] = mx.contiguous(
            self.conv_history[:, idx + 1 : idx + 1 + self._conv_keep, :]
        )
        if idx == self._snap_len - 1:
            # Full accept: `self._cache_list[1]` already holds exact final state!
            self._pending_replay = None
        else:
            if self.replay_args is not None:
                keep_new = idx + 1
                if len(self.replay_args) == 5:
                    _q_r, k_r, v_r, g_r, b_r = self.replay_args
                else:
                    k_r, v_r, g_r, b_r = self.replay_args

                if self._verify_pending_prefix is not None:
                    kp, vp, gp, bp = self._verify_pending_prefix
                    k_tot = mx.concatenate([kp, k_r[:, :keep_new]], axis=1)
                    v_tot = mx.concatenate([vp, v_r[:, :keep_new]], axis=1)
                    g_tot = mx.concatenate([gp, g_r[:, :keep_new]], axis=1)
                    b_tot = mx.concatenate([bp, b_r[:, :keep_new]], axis=1)
                else:
                    k_tot = k_r[:, :keep_new]
                    v_tot = v_r[:, :keep_new]
                    g_tot = g_r[:, :keep_new]
                    b_tot = b_r[:, :keep_new]

                total_keep = int(k_tot.shape[1])
                head_k_dim = int(k_tot.shape[-1])
                if (
                    deferred_gdn_enabled()
                    and total_keep <= MAX_DEFERRED_REPLAY
                    and can_use_deferred_gdn_kernel(head_k_dim)
                ):
                    # Deferred in-register rollback: keep `pre_ssm` untouched (0 DRAM write!)
                    self._cache_list[1] = self.pre_ssm
                    self._pending_replay = (
                        mx.contiguous(k_tot),
                        mx.contiguous(v_tot),
                        mx.contiguous(g_tot),
                        mx.contiguous(b_tot),
                    )
                else:
                    rewound = replay_gated_delta_state(
                        k_tot, v_tot, g_tot, b_tot, state_in=self.pre_ssm
                    )
                    self._cache_list[1] = rewound
                    self._pending_replay = None
            elif self.ssm_snapshots is not None:
                self._cache_list[1] = mx.contiguous(self.ssm_snapshots[idx])
                self._pending_replay = None
            else:
                raise RuntimeError(
                    f"Missing ssm_snapshots/replay_args for rollback to n_accepted={idx} "
                    f"(snap_len={self._snap_len})."
                )

        # Drop temporary verify snapshots immediately so Metal frees peak RAM right away
        self.clear_snapshots()


def flush_hybrid_cache(cache: Any) -> int:
    """Materialize any deferred GDN replay across a hybrid cache (list or Qwen4 cache).

    Returns the number of GDN layers flushed. Safe no-op when nothing is pending.
    """
    if cache is None:
        return 0
    if hasattr(cache, "flush_deferred"):
        res = cache.flush_deferred()
        return int(res) if isinstance(res, (bool, int)) else 0
    layers = cache.layer_caches if hasattr(cache, "layer_caches") else cache
    if not isinstance(layers, (list, tuple)):
        return 0
    flushed = 0
    for c in layers:
        if c is not None and hasattr(c, "flush_deferred"):
            if c.flush_deferred():
                flushed += 1
    return flushed


def rollback_hybrid_cache(
    cache: List[Any],
    n_accepted: int,
    num_draft_tokens: int,
) -> None:
    """Roll back a hybrid Qwen3.8 cache (`48 x CoastlineGDNCache + 16 x KVCache`) in place.

    Verify ran on `L = num_draft_tokens + 1` tokens (index 0 = confirmed token,
    indices `1 .. num_draft_tokens` = draft tokens), keeping `n_accepted + 1` tokens
    and discarding `n_rejected = num_draft_tokens - n_accepted` tokens.
    """
    n_acc = int(n_accepted)
    n_draft = int(num_draft_tokens)
    if not (0 <= n_acc <= n_draft):
        raise ValueError(
            f"Invalid rollback args: n_accepted={n_acc}, num_draft_tokens={n_draft} "
            f"(expected 0 <= n_accepted <= num_draft_tokens)"
        )
    n_rejected = n_draft - n_acc
    for c in cache:
        if c is None:
            continue
        if isinstance(c, CoastlineGDNCache):
            c.rollback(n_acc)
        elif n_rejected > 0:
            c.trim(n_rejected)


# ==============================================================================
# 3. Full Gated Self-Attention (`L % 4 == 3`, 16 layers)
# ==============================================================================


def _can_use_dual_v5_175(
    proj_a: Optional[CoastlineQuantLinear],
    proj_b: Optional[CoastlineQuantLinear],
    n_tok: int,
    variant: str,
) -> bool:
    """Return True when two same-shape 1.75 bpw SoA projections can fuse into V5 Dual HYB-Paired."""
    if n_tok != 1 or variant not in ("auto", "v5", "dual"):
        return False
    return (
        proj_a is not None
        and proj_b is not None
        and proj_a.m == proj_b.m
        and proj_a.n == proj_b.n
        and round(proj_a.bpw, 3) == 1.750
        and round(proj_b.bpw, 3) == 1.750
        and proj_a.is_repacked
        and proj_b.is_repacked
        and (not proj_a.is_u2_or_u4)
        and (not proj_b.is_u2_or_u4)
        and proj_a.group_size == 32
        and proj_b.group_size == 32
        and (proj_a.n % 512 == 0)
        and proj_a.lut_p1 is not None
        and proj_a.lut_p2 is not None
        and proj_b.lut_p1 is not None
        and proj_b.lut_p2 is not None
        and proj_a.bias is None
        and proj_b.bias is None
    )


def _can_use_dual_small_b_175(
    proj_a: Optional[CoastlineQuantLinear],
    proj_b: Optional[CoastlineQuantLinear],
    n_tok: int,
    variant: str,
) -> bool:
    """Return True when two same-shape 1.75 bpw 4D SoA projections can fuse into small-B dual GEMM."""
    if cquant_dual_gemm_small_b_175 is None:
        return False
    if not (2 <= n_tok <= 9) or variant not in ("auto", "v5", "dual"):
        return False
    return (
        proj_a is not None
        and proj_b is not None
        and proj_a.m == proj_b.m
        and proj_a.n == proj_b.n
        and (proj_a.m % 16 == 0)
        and (proj_a.n % 512 == 0)
        and round(proj_a.bpw, 3) == 1.750
        and round(proj_b.bpw, 3) == 1.750
        and proj_a.is_repacked
        and proj_b.is_repacked
        and (not proj_a.is_u2_or_u4)
        and (not proj_b.is_u2_or_u4)
        and proj_a.group_size == 32
        and proj_b.group_size == 32
        and proj_a.lut_p1 is not None
        and proj_a.lut_p2 is not None
        and proj_b.lut_p1 is not None
        and proj_b.lut_p2 is not None
        and proj_a.bias is None
        and proj_b.bias is None
    )


class CoastlineFullAttention(nn.Module):
    """Qwen3.8 Full Gated Multi-Head Attention with QK-Norm and partial NeoX RoPE.

    Expects `x_rot` ALREADY normalized and right-rotated by `H_R` from the layer prologue,
    and returns `o_rot` in `H_L`-rotated space so the layer epilogue fuses `H_L^T + residual`.
    """

    def __init__(self, config: CoastlineQwen38Config, use_dual_gemv: bool = True) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.num_attention_heads = int(config.num_attention_heads)
        self.num_key_value_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.rotary_dim = int(config.rotary_dim)
        self.rope_theta = float(config.rope_theta)
        self.scale = float(self.head_dim ** -0.5)
        self.use_dual_gemv = bool(use_dual_gemv)

        self.q_proj: Optional[CoastlineQuantLinear] = None
        self.k_proj: Optional[CoastlineQuantLinear] = None
        self.v_proj: Optional[CoastlineQuantLinear] = None
        self.o_proj: Optional[CoastlineQuantLinear] = None

        self.q_norm = CoastlineZeroCenteredRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = CoastlineZeroCenteredRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def __call__(
        self,
        x_rot: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
        variant: str = "auto",
    ) -> mx.array:
        B, L, _ = x_rot.shape

        q_out = self.q_proj(x_rot, apply_right=False, apply_left=True, variant=variant)

        if self.use_dual_gemv and _can_use_dual_v5_175(self.k_proj, self.v_proj, B * L, variant):
            k_rot, v_rot = cquant_dual_gemv_v5_hyb_175(
                x_rot,
                self.k_proj.w_packed,
                self.k_proj.lut_p1,
                self.k_proj.lut_p2,
                self.k_proj.row_alpha,
                self.v_proj.w_packed,
                self.v_proj.lut_p1,
                self.v_proj.lut_p2,
                self.v_proj.row_alpha,
                self.k_proj.m,
                self.k_proj.n,
                num_sg=4,
                mode="mt_per_sg",
            )
            k_flat = self.k_proj.basis_left.apply_last_inv(k_rot, out_dtype=x_rot.dtype)
            v_flat = self.v_proj.basis_left.apply_last_inv(v_rot, out_dtype=x_rot.dtype)
        else:
            # For 2 <= B*L <= 9, unfused 2x Single Quarter-Tile / Eighth-Tile beats Dual on M4 Max
            k_flat = self.k_proj(x_rot, apply_right=False, apply_left=True, variant=variant)
            v_flat = self.v_proj(x_rot, apply_right=False, apply_left=True, variant=variant)

        offset = cache.offset if cache is not None else 0
        can_use_fused_qknorm_rope = (
            self.head_dim % 32 == 0
            and (self.rotary_dim % 64 == 0 or self.rotary_dim in (2, 4, 8, 16, 32))
        )
        if L == 1 and can_use_fused_qknorm_rope:
            # Single fused Metal kernel: interleaved [q, gate] split + FP32 1+w QK-norm + partial NeoX RoPE + transpose
            queries, keys, gate = fused_qknorm_rope_decode(
                q_out,
                k_flat,
                self.q_norm.weight_plus_1,
                self.k_norm.weight_plus_1,
                self.q_norm.eps,
                offset,
                rope_theta=self.rope_theta,
                num_q_heads=self.num_attention_heads,
                num_kv_heads=self.num_key_value_heads,
                head_dim=self.head_dim,
                rotary_dim=self.rotary_dim,
            )
            values = v_flat.reshape(B, 1, self.num_key_value_heads, self.head_dim).transpose(0, 2, 1, 3)
        elif 2 <= L <= 9 and can_use_fused_qknorm_rope:
            # Multi-token fused Metal kernel for speculative verify (`L = 2..9`)
            queries, keys, gate = fused_qknorm_rope_multi(
                q_out,
                k_flat,
                self.q_norm.weight_plus_1,
                self.k_norm.weight_plus_1,
                self.q_norm.eps,
                offset,
                rope_theta=self.rope_theta,
                num_q_heads=self.num_attention_heads,
                num_kv_heads=self.num_key_value_heads,
                head_dim=self.head_dim,
                rotary_dim=self.rotary_dim,
            )
            values = v_flat.reshape(B, L, self.num_key_value_heads, self.head_dim).transpose(0, 2, 1, 3)
        else:
            queries, gate = mx.split(
                q_out.reshape(B, L, self.num_attention_heads, self.head_dim * 2),
                2,
                axis=-1,
            )
            gate = gate.reshape(B, L, self.num_attention_heads * self.head_dim)
            k_out = k_flat.reshape(B, L, self.num_key_value_heads, self.head_dim)
            v_out = v_flat.reshape(B, L, self.num_key_value_heads, self.head_dim)

            # QK-norm BEFORE partial NeoX RoPE
            queries = self.q_norm(queries).transpose(0, 2, 1, 3)
            keys = self.k_norm(k_out).transpose(0, 2, 1, 3)
            values = v_out.transpose(0, 2, 1, 3)

            queries = mx.fast.rope(
                queries,
                dims=self.rotary_dim,
                traditional=False,
                base=self.rope_theta,
                scale=1.0,
                offset=offset,
            )
            keys = mx.fast.rope(
                keys,
                dims=self.rotary_dim,
                traditional=False,
                base=self.rope_theta,
                scale=1.0,
                offset=offset,
            )

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        if cache is not None and hasattr(cache, "bits"):
            attn = mlx_lm_sdpa(queries, keys, values, cache=cache, scale=self.scale, mask=mask)
        else:
            attn = mx.fast.scaled_dot_product_attention(
                queries, keys, values, scale=self.scale, mask=mask
            )

        attn = attn.transpose(0, 2, 1, 3).reshape(B, L, self.num_attention_heads * self.head_dim)

        # Fuse sigmoid output gate + H_R(6144) into one 24 KB TG-resident Metal kernel for 27B width
        if (
            self.num_attention_heads * self.head_dim == 6144
            and self.o_proj is not None
            and self.o_proj.basis_right is not None
            and self.o_proj.basis_right.U_p is not None
        ):
            attn_rot = fused_attn_gate_basis_6144(
                attn,
                gate,
                self.o_proj.basis_right.signs,
                self.o_proj.basis_right.U_p,
                out_dtype=x_rot.dtype,
            )
            return self.o_proj(attn_rot, apply_right=False, apply_left=False, variant=variant)

        attn = attn * mx.sigmoid(gate)
        # Leave output in H_L-rotated space for fused `H_L^T + residual` epilogue
        return self.o_proj(attn, apply_right=True, apply_left=False, variant=variant)


# ==============================================================================
# 4. GatedDeltaNet Linear Attention (`L % 4 != 3`, 48 layers)
# ==============================================================================


def _gated_delta_ops_with_snapshots(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Exact step-by-step MLX fallback for Gated DeltaNet with intermediate snapshots.

    Used when `head_k_dim % 32 != 0` (e.g. synthetic mini-models with `head_k_dim=16`),
    masked batches, or non-Metal devices.
    """
    _, T, Hk, _ = q.shape
    Hv = v.shape[-2]
    q_rep = mx.repeat(q, Hv // Hk, axis=-2) if (Hv // Hk) > 1 else q
    k_rep = mx.repeat(k, Hv // Hk, axis=-2) if (Hv // Hk) > 1 else k

    ys: List[mx.array] = []
    snaps: List[mx.array] = []
    cur_state = state.astype(mx.float32)

    for t in range(T):
        qt = q_rep[:, t].astype(mx.float32)
        kt = k_rep[:, t].astype(mx.float32)
        vt = v[:, t].astype(mx.float32)
        gt = g[:, t].astype(mx.float32)
        bt = beta[:, t].astype(mx.float32)

        old_state = cur_state
        cur_state = cur_state * gt[..., None, None]
        kv_mem = mx.sum(cur_state * kt[..., None, :], axis=-1)
        delta = (vt - kv_mem) * bt[..., None]
        cur_state = cur_state + kt[..., None, :] * delta[..., None]
        yt = mx.sum(cur_state * qt[..., None, :], axis=-1)

        if mask is not None:
            m_t = mask[:, t]
            cur_state = mx.where(mx.expand_dims(m_t, axis=(1, 2, 3)), cur_state, old_state)
            yt = mx.where(mx.expand_dims(m_t, axis=(1, 2)), yt, 0)

        ys.append(yt.astype(q.dtype))
        if t < T - 1:
            snaps.append(cur_state.astype(state.dtype))

    y = mx.stack(ys, axis=1)
    state_out = cur_state.astype(state.dtype)
    state_snaps = mx.stack(snaps, axis=0) if snaps else mx.expand_dims(state_out, axis=0)
    return y, state_out, state_snaps


class CoastlineGatedDeltaNet(nn.Module):
    """Qwen3.8 GatedDeltaNet linear-attention block (100% cache-compatible with `mlx_lm`).

    Expects `x_rot` ALREADY normalized and right-rotated by `H_R` from the layer prologue
    (computed ONCE for all four of `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`),
    and returns `o_rot` in `H_L`-rotated space for the fused epilogue.
    """

    def __init__(self, config: CoastlineQwen38Config, use_dual_gemv: bool = True) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.num_k_heads = int(config.linear_num_key_heads)
        self.head_k_dim = int(config.linear_key_head_dim)
        self.num_v_heads = int(config.linear_num_value_heads)
        self.head_v_dim = int(config.linear_value_head_dim)
        self.conv_kernel_size = int(config.linear_conv_kernel_dim)
        self.rms_norm_eps = float(config.rms_norm_eps)
        self.use_dual_gemv = bool(use_dual_gemv)

        if self.num_v_heads % self.num_k_heads != 0:
            raise ValueError(
                f"linear_num_value_heads ({self.num_v_heads}) must be divisible by "
                f"linear_num_key_heads ({self.num_k_heads})"
            )

        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.in_proj_qkv: Optional[CoastlineQuantLinear] = None
        self.in_proj_z: Optional[CoastlineQuantLinear] = None
        self.in_proj_b: Optional[CoastlineQuantLinear] = None
        self.in_proj_a: Optional[CoastlineQuantLinear] = None
        self.out_proj: Optional[CoastlineQuantLinear] = None

        # Depthwise causal conv1d weight in MLX NLC layout `[conv_dim, K, 1]`
        self.conv_weight = mx.zeros((self.conv_dim, self.conv_kernel_size, 1), dtype=mx.bfloat16)
        self._conv_weight_kc_f32: Optional[mx.array] = None
        self._conv_weight_2d: Optional[mx.array] = None

        # Decay & bias parameters stored in FP32 for exact gate computation
        self.A_log = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.dt_bias = mx.ones((self.num_v_heads,), dtype=mx.float32)

        # Raw gated RMSNorm (NO + 1.0!)
        self.norm = CoastlineRMSNormGated(self.head_v_dim, eps=self.rms_norm_eps)

    def set_conv_weight(self, w: mx.array) -> None:
        """Load conv1d weight from NCL `[C, 1, K]` or MLX `[C, K, 1]` layout."""
        if w.ndim != 3:
            raise ValueError(f"Expected 3D conv1d weight, got shape {w.shape}")
        if w.shape[-1] != 1 and w.shape[1] == 1:
            w = mx.moveaxis(w, 2, 1)
        self.conv_weight = mx.contiguous(w)
        # Pre-transpose `[K, conv_dim]` FP32 view & `[conv_dim, K]` contiguous 2D view for fused decode
        self._conv_weight_2d = mx.contiguous(self.conv_weight[:, :, 0])
        self._conv_weight_kc_f32 = mx.contiguous(self._conv_weight_2d.T.astype(mx.float32))
        mx.eval(self.conv_weight, self._conv_weight_2d, self._conv_weight_kc_f32)

    def __call__(
        self,
        x_rot: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        variant: str = "auto",
        capture_snapshots: bool = False,
    ) -> mx.array:
        B, L, _ = x_rot.shape

        mixed_qkv = self.in_proj_qkv(x_rot, apply_right=False, apply_left=True, variant=variant)
        z = self.in_proj_z(x_rot, apply_right=False, apply_left=True, variant=variant).reshape(
            B, L, self.num_v_heads, self.head_v_dim
        )
        if self.use_dual_gemv and self.in_proj_a is not None and self.in_proj_b is not None and B * L == 1 and variant in ("auto", "v5", "dual") and self.in_proj_a.is_repacked and (not self.in_proj_a.is_u2_or_u4) and self.in_proj_a.group_size == 32 and (self.in_proj_a.n % 512 == 0):
            # Empirically fastest on M4 Max for tiny [48 x 5120]x2: 8 KB TG Dual V2 (avoids 32 KB TG load overhead)
            a_rot, b_rot = cquant_dual_gemv_175(
                x_rot,
                self.in_proj_a.w_packed,
                self.in_proj_a.lut,
                self.in_proj_a.row_alpha,
                self.in_proj_b.w_packed,
                self.in_proj_b.lut,
                self.in_proj_b.row_alpha,
                self.in_proj_a.m,
                self.in_proj_a.n,
                num_sg=5,
                m_tiles_per_tg=1,
                use_tg_lut=True,
                is_u2=False,
                mode="grid_y",
            )
            a = self.in_proj_a.basis_left.apply_last_inv(a_rot, out_dtype=x_rot.dtype)
            b = self.in_proj_b.basis_left.apply_last_inv(b_rot, out_dtype=x_rot.dtype)
        elif self.use_dual_gemv and _can_use_dual_small_b_175(self.in_proj_a, self.in_proj_b, B * L, variant):
            a_rot, b_rot = cquant_dual_gemm_small_b_175(
                x_rot,
                self.in_proj_a.w_packed,
                self.in_proj_a.lut_p1,
                self.in_proj_a.lut_p2,
                self.in_proj_a.row_alpha,
                self.in_proj_b.w_packed,
                self.in_proj_b.lut_p1,
                self.in_proj_b.lut_p2,
                self.in_proj_b.row_alpha,
                self.in_proj_a.m,
                self.in_proj_a.n,
            )
            a = self.in_proj_a.basis_left.apply_last_inv(a_rot, out_dtype=x_rot.dtype)
            b = self.in_proj_b.basis_left.apply_last_inv(b_rot, out_dtype=x_rot.dtype)
        else:
            b = self.in_proj_b(x_rot, apply_right=False, apply_left=True, variant=variant)
            a = self.in_proj_a(x_rot, apply_right=False, apply_left=True, variant=variant)

        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)

        # Causal depthwise conv1d + cache[0] management (`[B, K - 1, conv_dim]`)
        n_keep = self.conv_kernel_size - 1
        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros((B, n_keep, self.conv_dim), dtype=mixed_qkv.dtype)

        is_gdn_cache = isinstance(cache, CoastlineGDNCache)
        if not capture_snapshots and is_gdn_cache:
            cache.clear_snapshots()

        can_use_fused_pre = (
            mask is None
            and self.conv_kernel_size == 4
            and self.head_k_dim >= 32
            and self.head_k_dim % 32 == 0
            and self.head_v_dim >= 32
            and self.head_v_dim % 32 == 0
            and (cache is None or getattr(cache, "lengths", None) is None)
        )
        can_use_delta_kernel = (
            mask is None
            and self.head_k_dim >= 32
            and self.head_k_dim % 32 == 0
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        )

        if capture_snapshots and cache is not None and L >= 2:
            if can_use_fused_pre:
                w_2d = (
                    self._conv_weight_2d
                    if self._conv_weight_2d is not None
                    else mx.contiguous(self.conv_weight[:, :, 0])
                )
                q_in, k_in, v, g, beta, conv_input = fused_gdn_pre_delta_multi(
                    mixed_qkv,
                    a,
                    b,
                    conv_state,
                    w_2d,
                    self.A_log,
                    self.dt_bias,
                    key_dim=self.key_dim,
                    value_dim=self.value_dim,
                    num_k_heads=self.num_k_heads,
                    head_k_dim=self.head_k_dim,
                    num_v_heads=self.num_v_heads,
                    head_v_dim=self.head_v_dim,
                )
            else:
                conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
                conv_out = mx.conv1d(
                    conv_input,
                    self.conv_weight.astype(mixed_qkv.dtype),
                    groups=self.conv_dim,
                )
                conv_out = nn.silu(conv_out)
                q_flat, k_flat, v_flat = mx.split(
                    conv_out, [self.key_dim, 2 * self.key_dim], axis=-1
                )
                q = q_flat.reshape(B, L, self.num_k_heads, self.head_k_dim)
                k = k_flat.reshape(B, L, self.num_k_heads, self.head_k_dim)
                v = v_flat.reshape(B, L, self.num_v_heads, self.head_v_dim)

                q_f = q.astype(mx.float32)
                q_norm = (
                    q_f * mx.rsqrt(mx.sum(q_f * q_f, axis=-1, keepdims=True) + 1e-6)
                ) * (self.head_k_dim ** -0.5)
                k_f = k.astype(mx.float32)
                k_norm = k_f * mx.rsqrt(mx.sum(k_f * k_f, axis=-1, keepdims=True) + 1e-6)
                q_in = q_norm.astype(v.dtype)
                k_in = k_norm.astype(v.dtype)

                a_f32 = a.astype(mx.float32)
                b_f32 = b.astype(mx.float32)
                g = mx.exp(-mx.exp(self.A_log) * nn.softplus(a_f32 + self.dt_bias))
                beta = mx.sigmoid(b_f32)

            if getattr(cache, "lengths", None) is not None:
                ends = mx.clip(cache.lengths, 0, L)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])

            if can_use_delta_kernel and is_gdn_cache:
                state, pending = cache.get_ssm_and_pending()
                if state is None:
                    state = mx.zeros(
                        (B, self.num_v_heads, self.head_v_dim, self.head_k_dim),
                        dtype=mx.float32,
                    )
                if pending is not None:
                    out, state_out = fused_gated_delta_deferred_step(
                        q_in, k_in, v, g, beta, state, *pending
                    )
                else:
                    out, state_out = mlx_lm_gated_delta_kernel(
                        q_in, k_in, v, g, beta, state, mask=None
                    )
                cache.set_replay_snapshots(
                    conv_input,
                    state,
                    (q_in, k_in, v, g, beta),
                    step_len=L,
                    n_keep=n_keep,
                    pending_prefix=pending,
                )
                state = state_out
            else:
                if is_gdn_cache:
                    cache.flush_deferred()
                state = cache.raw_ssm_state if is_gdn_cache else cache[1]
                if state is None:
                    state = mx.zeros(
                        (B, self.num_v_heads, self.head_v_dim, self.head_k_dim),
                        dtype=mx.float32,
                    )
                if can_use_delta_kernel:
                    out, state, state_snaps = fused_gated_delta_with_snapshots(
                        q_in, k_in, v, g, beta, state
                    )
                else:
                    out, state, state_snaps = _gated_delta_ops_with_snapshots(
                        q_in, k_in, v, g, beta, state, mask=mask
                    )
                if hasattr(cache, "set_snapshots"):
                    cache.set_snapshots(conv_input, state_snaps, step_len=L, n_keep=n_keep)
        elif L == 1 and can_use_fused_pre and can_use_delta_kernel:
            w_2d = (
                self._conv_weight_2d
                if self._conv_weight_2d is not None
                else mx.contiguous(self.conv_weight[:, :, 0])
            )
            if capture_snapshots and cache is not None and hasattr(cache, "set_snapshots"):
                q_in, k_in, v, g, beta, conv_input = fused_gdn_pre_delta_multi(
                    mixed_qkv,
                    a,
                    b,
                    conv_state,
                    w_2d,
                    self.A_log,
                    self.dt_bias,
                    key_dim=self.key_dim,
                    value_dim=self.value_dim,
                    num_k_heads=self.num_k_heads,
                    head_k_dim=self.head_k_dim,
                    num_v_heads=self.num_v_heads,
                    head_v_dim=self.head_v_dim,
                )
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
                cache.set_snapshots(conv_input, None, step_len=1, n_keep=n_keep)
            else:
                q_in, k_in, v, g, beta, new_conv_state = fused_gdn_pre_delta_decode(
                    mixed_qkv,
                    a,
                    b,
                    conv_state,
                    w_2d,
                    self.A_log,
                    self.dt_bias,
                    key_dim=self.key_dim,
                    value_dim=self.value_dim,
                    num_k_heads=self.num_k_heads,
                    head_k_dim=self.head_k_dim,
                    num_v_heads=self.num_v_heads,
                    head_v_dim=self.head_v_dim,
                )
                if cache is not None:
                    cache[0] = new_conv_state
            if is_gdn_cache:
                state, pending = cache.get_ssm_and_pending()
            else:
                state = cache[1] if cache is not None else None
                pending = None
            if state is None:
                state = mx.zeros(
                    (B, self.num_v_heads, self.head_v_dim, self.head_k_dim),
                    dtype=mx.float32,
                )
            if pending is not None:
                out, state = fused_gated_delta_deferred_step(
                    q_in, k_in, v, g, beta, state, *pending
                )
            else:
                out, state = mlx_lm_gated_delta_kernel(q_in, k_in, v, g, beta, state, mask=None)
        elif not capture_snapshots and 2 <= L <= 9 and can_use_fused_pre and can_use_delta_kernel:
            w_2d = (
                self._conv_weight_2d
                if self._conv_weight_2d is not None
                else mx.contiguous(self.conv_weight[:, :, 0])
            )
            q_in, k_in, v, g, beta, conv_input = fused_gdn_pre_delta_multi(
                mixed_qkv,
                a,
                b,
                conv_state,
                w_2d,
                self.A_log,
                self.dt_bias,
                key_dim=self.key_dim,
                value_dim=self.value_dim,
                num_k_heads=self.num_k_heads,
                head_k_dim=self.head_k_dim,
                num_v_heads=self.num_v_heads,
                head_v_dim=self.head_v_dim,
            )
            if cache is not None:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
            if is_gdn_cache:
                state, pending = cache.get_ssm_and_pending()
            else:
                state = cache[1] if cache is not None else None
                pending = None
            if state is None:
                state = mx.zeros(
                    (B, self.num_v_heads, self.head_v_dim, self.head_k_dim),
                    dtype=mx.float32,
                )
            if pending is not None:
                out, state = fused_gated_delta_deferred_step(
                    q_in, k_in, v, g, beta, state, *pending
                )
            else:
                out, state = mlx_lm_gated_delta_kernel(q_in, k_in, v, g, beta, state, mask=None)
        else:
            if is_gdn_cache:
                cache.flush_deferred()
            state = cache.raw_ssm_state if is_gdn_cache else (cache[1] if cache is not None else None)
            conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
            if cache is not None:
                if getattr(cache, "lengths", None) is not None:
                    ends = mx.clip(cache.lengths, 0, L)
                    positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                    cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
                else:
                    cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])

            if L == 1:
                w_kc = (
                    self._conv_weight_kc_f32
                    if self._conv_weight_kc_f32 is not None
                    else self.conv_weight[:, :, 0].T.astype(mx.float32)
                )
                conv_out = mx.sum(
                    conv_input.astype(mx.float32) * w_kc[None, :, :],
                    axis=1,
                    keepdims=True,
                ).astype(mixed_qkv.dtype)
            else:
                conv_out = mx.conv1d(
                    conv_input,
                    self.conv_weight.astype(mixed_qkv.dtype),
                    groups=self.conv_dim,
                )

            conv_out = nn.silu(conv_out)

            q_flat, k_flat, v_flat = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
            q = q_flat.reshape(B, L, self.num_k_heads, self.head_k_dim)
            k = k_flat.reshape(B, L, self.num_k_heads, self.head_k_dim)
            v = v_flat.reshape(B, L, self.num_v_heads, self.head_v_dim)

            # L2-norm in FP32 + Dk**-0.5 readout scale folded into q
            q_f = q.astype(mx.float32)
            q_norm = (
                q_f * mx.rsqrt(mx.sum(q_f * q_f, axis=-1, keepdims=True) + 1e-6)
            ) * (self.head_k_dim ** -0.5)
            k_f = k.astype(mx.float32)
            k_norm = k_f * mx.rsqrt(mx.sum(k_f * k_f, axis=-1, keepdims=True) + 1e-6)
            q_in = q_norm.astype(v.dtype)
            k_in = k_norm.astype(v.dtype)

            a_f32 = a.astype(mx.float32)
            b_f32 = b.astype(mx.float32)

            # Use native MLX chunked/NAX `mx.fast.gated_delta_update` for long prefill (`L >= 16`)
            # and `mlx_lm.models.gated_delta.gated_delta_update` for decode & exact parity.
            if (
                L >= 16
                and mask is None
                and hasattr(mx.fast, "gated_delta_update")
                and self.head_k_dim >= 32
                and self.head_k_dim % 32 == 0
            ):
                g = mx.exp(-mx.exp(self.A_log) * nn.softplus(a_f32 + self.dt_bias))
                beta = mx.sigmoid(b_f32)
                try:
                    out, state = mx.fast.gated_delta_update(
                        q_in, k_in, v, g, beta, initial_state=state, mask=mask
                    )
                except ValueError:
                    out, state = mlx_lm_gated_delta_update(
                        q_in,
                        k_in,
                        v,
                        a_f32,
                        b_f32,
                        self.A_log,
                        self.dt_bias,
                        state=state,
                        mask=mask,
                        use_kernel=True,
                    )
            else:
                out, state = mlx_lm_gated_delta_update(
                    q_in,
                    k_in,
                    v,
                    a_f32,
                    b_f32,
                    self.A_log,
                    self.dt_bias,
                    state=state,
                    mask=mask,
                    use_kernel=True,
                )

            if capture_snapshots and cache is not None and L == 1 and hasattr(cache, "set_snapshots"):
                cache.set_snapshots(conv_input, None, step_len=1, n_keep=n_keep)

        if cache is not None:
            if is_gdn_cache:
                cache.set_ssm_state(state, clear_pending=True)
            else:
                cache[1] = state
            cache.advance(L)

        # Fuse RMSNormGated (raw weight, NO +1.0!) + H_R(6144) into one 24 KB TG-resident Metal kernel
        if (
            self.value_dim == 6144
            and self.num_v_heads == 48
            and self.head_v_dim == 128
            and self.out_proj is not None
            and self.out_proj.basis_right is not None
            and self.out_proj.basis_right.U_p is not None
        ):
            out_rot_in = fused_rmsnorm_gated_basis_6144(
                out,
                z,
                self.norm.weight,
                self.norm.eps,
                self.out_proj.basis_right.signs,
                self.out_proj.basis_right.U_p,
                out_dtype=x_rot.dtype,
            )
            return self.out_proj(out_rot_in, apply_right=False, apply_left=False, variant=variant)

        out = self.norm(out, z).reshape(B, L, self.value_dim)
        # Leave output in H_L-rotated space for fused `H_L^T + residual` epilogue
        return self.out_proj(out, apply_right=True, apply_left=False, variant=variant)


# ==============================================================================
# 5. SwiGLU MLP (All 64 layers)
# ==============================================================================


class CoastlineSwiGLUMLP(nn.Module):
    """Fused-Basis SwiGLU MLP block (`gate_proj`, `up_proj`, `down_proj`).

    Uses:
      - `cquant_dual_gemv_175` for single-token decode (`B * L == 1`) when enabled & compatible,
        halving input reads of `x_rot` across `gate_proj` and `up_proj`.
      - `fused_mlp_basis_swiglu_basis_17408` when `intermediate_size == 17408` (all 64 layers of 27B),
        with exact unfused Basis fallback for smaller synthetic test models.
    Returns `d_rot` in `H_L`-rotated space for the fused `H_L^T + residual` epilogue.
    """

    def __init__(self, config: CoastlineQwen38Config, use_dual_gemv: bool = True) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.intermediate_size = int(config.intermediate_size)
        self.use_dual_gemv = bool(use_dual_gemv)

        self.gate_proj: Optional[CoastlineQuantLinear] = None
        self.up_proj: Optional[CoastlineQuantLinear] = None
        self.down_proj: Optional[CoastlineQuantLinear] = None

    def _can_use_dual_gemv(self, n_tok: int, variant: str) -> bool:
        if not self.use_dual_gemv or n_tok != 1:
            return False
        if variant not in ("auto", "dual"):
            return False
        gp, up = self.gate_proj, self.up_proj
        return (
            gp is not None
            and up is not None
            and round(gp.bpw, 3) == 1.750
            and round(up.bpw, 3) == 1.750
            and gp.is_repacked
            and up.is_repacked
            and gp.group_size == 32
            and up.group_size == 32
            and (self.hidden_size % 512 == 0)
            and gp.is_u2_or_u4 == up.is_u2_or_u4
        )

    def __call__(self, x_rot: mx.array, variant: str = "auto") -> mx.array:
        orig_shape = x_rot.shape
        n_tok = int(math.prod(orig_shape[:-1]))

        if self.use_dual_gemv and _can_use_dual_v5_175(self.gate_proj, self.up_proj, n_tok, variant):
            dual_mode = "k_split" if self.intermediate_size <= 64 else "mt_per_sg"
            dual_sg = 5 if self.intermediate_size <= 64 else (4 if self.intermediate_size <= 2048 else 6)
            gate_rot, up_rot = cquant_dual_gemv_v5_hyb_175(
                x_rot,
                self.gate_proj.w_packed,
                self.gate_proj.lut_p1,
                self.gate_proj.lut_p2,
                self.gate_proj.row_alpha,
                self.up_proj.w_packed,
                self.up_proj.lut_p1,
                self.up_proj.lut_p2,
                self.up_proj.row_alpha,
                self.intermediate_size,
                self.hidden_size,
                num_sg=dual_sg,
                mode=dual_mode,
            )
        elif self._can_use_dual_gemv(n_tok, variant):
            gate_rot, up_rot = cquant_dual_gemv_175(
                x_rot,
                self.gate_proj.w_packed,
                self.gate_proj.lut,
                self.gate_proj.row_alpha,
                self.up_proj.w_packed,
                self.up_proj.lut,
                self.up_proj.row_alpha,
                self.intermediate_size,
                self.hidden_size,
                group_size=self.gate_proj.group_size,
                is_u2=self.gate_proj.is_u2_or_u4,
            )
        else:
            # For 2 <= n_tok <= 9, unfused 2x Single Quarter-Tile (B=2..6) / Eighth-Tile (B=7..9)
            # avoids dual grid_y=2 register/SRAM pressure (-10.6..13.2 ms across 64L MLP at B=6!)
            gate_rot = self.gate_proj.forward_rot(x_rot, variant=variant)
            up_rot = self.up_proj.forward_rot(x_rot, variant=variant)

        if self.intermediate_size == 17408:
            m_rot = fused_mlp_basis_swiglu_basis_17408(
                gate_rot,
                up_rot,
                self.gate_proj.basis_left.signs,
                self.gate_proj.basis_left.U_p_T,
                self.down_proj.basis_right.signs,
                self.down_proj.basis_right.U_p,
                out_dtype=x_rot.dtype,
            )
        else:
            gate = self.gate_proj.basis_left.apply_last_inv(gate_rot, out_dtype=x_rot.dtype)
            up = self.up_proj.basis_left.apply_last_inv(up_rot, out_dtype=x_rot.dtype)
            act = (nn.silu(gate.astype(mx.float32)) * up.astype(mx.float32)).astype(x_rot.dtype)
            m_rot = self.down_proj.basis_right.apply_last(act, out_dtype=x_rot.dtype)

        return self.down_proj.forward_rot(m_rot, variant=variant)


# ==============================================================================
# 6. Decoder Layer & Full 64-Layer Model
# ==============================================================================


class CoastlineDecoderLayer(nn.Module):
    """Hybrid Qwen3.8 Decoder Layer with fused RMSNorm+H_R prologues and H_L^T+ResAdd epilogues."""

    def __init__(
        self,
        config: CoastlineQwen38Config,
        layer_idx: int,
        basis_hidden_L: Optional[OrthogonalBasis1DMLX] = None,
        basis_hidden_R: Optional[OrthogonalBasis1DMLX] = None,
        use_dual_gemv: bool = True,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_linear = config.is_linear_layer(self.layer_idx)
        self.hidden_size = int(config.hidden_size)
        self.rms_norm_eps = float(config.rms_norm_eps)

        self.input_layernorm = CoastlineZeroCenteredRMSNorm(self.hidden_size, eps=self.rms_norm_eps)
        self.post_attention_layernorm = CoastlineZeroCenteredRMSNorm(
            self.hidden_size, eps=self.rms_norm_eps
        )

        if self.is_linear:
            self.linear_attn = CoastlineGatedDeltaNet(config, use_dual_gemv=use_dual_gemv)
        else:
            self.self_attn = CoastlineFullAttention(config, use_dual_gemv=use_dual_gemv)

        self.mlp = CoastlineSwiGLUMLP(config, use_dual_gemv=use_dual_gemv)

        self.basis_hidden_L = (
            basis_hidden_L
            if basis_hidden_L is not None
            else get_ortho_basis(self.hidden_size, config.backbone_left_seed)
        )
        self.basis_hidden_R = (
            basis_hidden_R
            if basis_hidden_R is not None
            else get_ortho_basis(self.hidden_size, config.backbone_right_seed)
        )

    @property
    def input_layernorm_w1(self) -> mx.array:
        return self.input_layernorm.weight_plus_1

    @property
    def post_attention_layernorm_w1(self) -> mx.array:
        return self.post_attention_layernorm.weight_plus_1

    def _prologue_rmsnorm_basis(self, x: mx.array, norm: CoastlineZeroCenteredRMSNorm) -> mx.array:
        if self.hidden_size == 5120:
            return fused_rmsnorm_basis_forward_5120(
                x,
                norm.weight_plus_1,
                self.rms_norm_eps,
                self.basis_hidden_R.signs,
                self.basis_hidden_R.U_p,
                out_dtype=x.dtype,
            )
        return self.basis_hidden_R.apply_last(norm(x), out_dtype=x.dtype)

    def _epilogue_basis_inv_residual(self, o_rot: mx.array, residual: mx.array) -> mx.array:
        if self.hidden_size == 5120:
            return fused_basis_inv_residual_add_5120(
                o_rot,
                residual,
                self.basis_hidden_L.signs,
                self.basis_hidden_L.U_p_T,
                out_dtype=residual.dtype,
            )
        return residual + self.basis_hidden_L.apply_last_inv(o_rot, out_dtype=residual.dtype)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
        variant: str = "auto",
        capture_snapshots: bool = False,
    ) -> mx.array:
        # 1. Attention / GatedDeltaNet sub-block
        x_rot = self._prologue_rmsnorm_basis(x, self.input_layernorm)
        if self.is_linear:
            o_rot = self.linear_attn(
                x_rot,
                mask=mask,
                cache=cache,
                variant=variant,
                capture_snapshots=capture_snapshots,
            )
        else:
            o_rot = self.self_attn(x_rot, mask=mask, cache=cache, variant=variant)
        h = self._epilogue_basis_inv_residual(o_rot, x)

        # 2. SwiGLU MLP sub-block
        h_rot = self._prologue_rmsnorm_basis(h, self.post_attention_layernorm)
        d_rot = self.mlp(h_rot, variant=variant)
        out = self._epilogue_basis_inv_residual(d_rot, h)
        return out


class CoastlineQwen38Model(nn.Module):
    """Full 64-layer Project Coastline Qwen3.8-27B MLX model (`1.767 bpw` Coastline)."""

    def __init__(
        self,
        config: CoastlineQwen38Config,
        *,
        use_dual_gemv: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.args = config  # Alias for `mlx_lm` utility interoperability
        self.embed_tokens: Optional[CoastlineQuantEmbedding] = None

        basis_hidden_L = get_ortho_basis(config.hidden_size, config.backbone_left_seed)
        basis_hidden_R = get_ortho_basis(config.hidden_size, config.backbone_right_seed)

        self.layers: List[CoastlineDecoderLayer] = [
            CoastlineDecoderLayer(
                config=config,
                layer_idx=i,
                basis_hidden_L=basis_hidden_L,
                basis_hidden_R=basis_hidden_R,
                use_dual_gemv=use_dual_gemv,
            )
            for i in range(config.num_hidden_layers)
        ]
        self.norm = CoastlineZeroCenteredRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head: Optional[CoastlineQuantLMHead] = None

        self.ssm_idx: Optional[int] = next(
            (i for i, lyr in enumerate(self.layers) if lyr.is_linear), None
        )
        self.fa_idx: Optional[int] = next(
            (i for i, lyr in enumerate(self.layers) if not lyr.is_linear), None
        )

    def make_cache(self) -> List[Any]:
        """Return `mlx_lm`-compatible per-layer cache list (`CoastlineGDNCache` / `KVCache`)."""
        return [CoastlineGDNCache() if layer.is_linear else KVCache() for layer in self.layers]

    def forward_hidden(
        self,
        inputs: mx.array,
        cache: Optional[List[Any]] = None,
        input_embeddings: Optional[mx.array] = None,
        *,
        variant: str = "auto",
        capture_snapshots: bool = False,
    ) -> mx.array:
        """Run embedding + 64 decoder layers + final zero-centered RMSNorm."""
        if input_embeddings is not None:
            hidden_states = input_embeddings
        else:
            hidden_states = self.embed_tokens(inputs)

        if cache is None:
            layer_caches: List[Any] = [None] * len(self.layers)
        else:
            layer_caches = cache

        fa_mask = None
        ssm_mask = None
        if self.fa_idx is not None:
            fa_mask = create_attention_mask(hidden_states, layer_caches[self.fa_idx])
        if self.ssm_idx is not None:
            ssm_mask = create_ssm_mask(hidden_states, layer_caches[self.ssm_idx])

        for layer, c in zip(self.layers, layer_caches):
            mask = ssm_mask if layer.is_linear else fa_mask
            hidden_states = layer(
                hidden_states,
                mask=mask,
                cache=c,
                variant=variant,
                capture_snapshots=capture_snapshots,
            )

        return self.norm(hidden_states)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[List[Any]] = None,
        input_embeddings: Optional[mx.array] = None,
        *,
        last_only: bool = False,
        variant: str = "auto",
        capture_snapshots: bool = False,
        return_hidden: bool = False,
    ) -> Union[mx.array, Tuple[mx.array, mx.array]]:
        h = self.forward_hidden(
            inputs,
            cache=cache,
            input_embeddings=input_embeddings,
            variant=variant,
            capture_snapshots=capture_snapshots,
        )
        if last_only:
            h = h[:, -1:, :]
        logits = self.lm_head(h, variant=variant)
        if return_hidden:
            return logits, h
        return logits


# ==============================================================================
# 7. Safetensors Loaders (Zero-Copy Memory-Mapped + Batched GPU Repack)
# ==============================================================================


def _pop_scales(arrays: Dict[str, mx.array], prefix: str) -> mx.array:
    if f"{prefix}.scales" in arrays:
        return arrays.pop(f"{prefix}.scales")
    return arrays.pop(f"{prefix}.row_alpha")


def _set_nested_attr(root: Any, dotted_path: str, value: Any) -> None:
    parts = dotted_path.split(".")
    cur = root
    for part in parts[:-1]:
        cur = getattr(cur, part)
    setattr(cur, parts[-1], value)


def _normalize_raw_param_name(rname: str) -> str:
    """Strip HF model wrapper prefixes (`model.language_model.`, `language_model.model.`, `model.`)."""
    for prefix in (
        "model.language_model.",
        "language_model.model.",
        "language_model.",
        "model.",
    ):
        if rname.startswith(prefix):
            return rname[len(prefix) :]
    return rname


def _install_raw_param(model: CoastlineQwen38Model, rname: str, tensor: mx.array) -> mx.array:
    """Install one unquantized 1D/conv/norm tensor into `CoastlineQwen38Model`."""
    rel = _normalize_raw_param_name(rname)
    if rel == "norm.weight":
        model.norm.load_raw_weight(tensor)
        return model.norm.weight_plus_1

    if rel.startswith("layers."):
        parts = rel.split(".")
        lidx = int(parts[1])
        layer = model.layers[lidx]
        sub = ".".join(parts[2:])

        if sub == "input_layernorm.weight":
            layer.input_layernorm.load_raw_weight(tensor)
            return layer.input_layernorm.weight_plus_1
        if sub == "post_attention_layernorm.weight":
            layer.post_attention_layernorm.load_raw_weight(tensor)
            return layer.post_attention_layernorm.weight_plus_1
        if sub == "self_attn.q_norm.weight":
            layer.self_attn.q_norm.load_raw_weight(tensor)
            return layer.self_attn.q_norm.weight_plus_1
        if sub == "self_attn.k_norm.weight":
            layer.self_attn.k_norm.load_raw_weight(tensor)
            return layer.self_attn.k_norm.weight_plus_1
        if sub == "linear_attn.norm.weight":
            # Raw weight — NO + 1.0!
            layer.linear_attn.norm.weight = mx.contiguous(tensor)
            return layer.linear_attn.norm.weight
        if sub == "linear_attn.conv1d.weight":
            layer.linear_attn.set_conv_weight(tensor)
            return layer.linear_attn.conv_weight
        if sub == "linear_attn.A_log":
            layer.linear_attn.A_log = mx.contiguous(tensor.astype(mx.float32))
            return layer.linear_attn.A_log
        if sub == "linear_attn.dt_bias":
            layer.linear_attn.dt_bias = mx.contiguous(tensor.astype(mx.float32))
            return layer.linear_attn.dt_bias

    raise KeyError(f"Unrecognized Coastline raw parameter name: {rname!r} (normalized={rel!r})")


def load_coastline_from_safetensors_and_config(
    sf_path: str | Path,
    config: CoastlineQwen38Config,
    *,
    repack_mode: str = "soa",
    use_u2_u4: bool = False,
    use_dual_gemv: bool = True,
    n_vocab_blocks: int = 8,
    eval_batch_layers: int = 4,
    verbose: bool = True,
) -> Tuple[CoastlineQwen38Model, Dict[str, Any]]:
    """Load a Coastline packed `.safetensors` model into MLX using an explicit config.

    Supports both full 64-layer Qwen3.8-27B checkpoints and small synthetic test models.
    Evaluates repacked weights in small layer batches so peak RAM during load stays low (< 8 GB).
    """
    t0 = time.perf_counter()
    path = Path(sf_path)
    if not path.is_file():
        raise FileNotFoundError(f"Safetensors file not found: {path}")

    arrays, metadata = mx.load(str(path), format="safetensors", return_metadata=True)
    if not metadata or "manifest_json" not in metadata:
        raise ValueError(f"Missing 'manifest_json' in safetensors metadata of {path}")
    manifest: Dict[str, Any] = json.loads(metadata["manifest_json"])

    # Sync deterministic Basis seeds from manifest
    bb_seed = int(manifest.get("backbone_seed", config.backbone_seed))
    em = manifest["embed_tokens"]
    hm = manifest["lm_head"]
    config.backbone_seed = bb_seed
    config.embed_seed = int(em.get("seed", config.embed_seed))
    config.lm_head_seed = int(hm.get("seed", config.lm_head_seed))

    left_seed = config.backbone_left_seed
    right_seed = config.backbone_right_seed

    model = CoastlineQwen38Model(config, use_dual_gemv=use_dual_gemv)

    # Group backbone keys by layer index so we repack & mx.eval layer-by-layer
    bb_manifest: Dict[str, Dict[str, Any]] = manifest["backbone"]
    per_layer_keys: Dict[int, List[Tuple[str, str, Dict[str, Any]]]] = {
        i: [] for i in range(config.num_hidden_layers)
    }
    for key, bm in bb_manifest.items():
        lidx_str, proj_name = key.split(":", 1)
        lidx = int(lidx_str)
        per_layer_keys[lidx].append((key, proj_name, bm))

    if verbose:
        print(
            f"[Coastline MLX] Loading {path.name} ({len(bb_manifest)} backbone + embed + lm_head, "
            f"repack_mode={repack_mode}, u2_u4={use_u2_u4})..."
        )

    pending_eval: List[mx.array] = []
    n_bb_loaded = 0

    for lidx in range(config.num_hidden_layers):
        layer = model.layers[lidx]
        for key, proj_name, bm in per_layer_keys[lidx]:
            m, n = int(bm["shape"][0]), int(bm["shape"][1])
            bpw = float(bm["bpw"])
            packed_raw = arrays.pop(f"bb.{key}.packed")
            lut = arrays.pop(f"bb.{key}.lut")
            row_alpha = _pop_scales(arrays, f"bb.{key}")
            bias = arrays.pop(f"bb.{key}.bias", None) if bm.get("has_bias", False) else None

            lin = CoastlineQuantLinear.from_raw_packed(
                packed_raw=packed_raw,
                lut=lut,
                row_alpha=row_alpha,
                m=m,
                n=n,
                bpw=bpw,
                left_seed=left_seed,
                right_seed=right_seed,
                repack_mode=repack_mode,
                use_u2_u4=use_u2_u4,
                bias=bias,
            )
            _set_nested_attr(layer, proj_name, lin)
            pending_eval.extend([lin.w_packed, lin.lut, lin.row_alpha])
            if lin.lut_p1 is not None:
                pending_eval.append(lin.lut_p1)
            if lin.lut_p2 is not None:
                pending_eval.append(lin.lut_p2)
            if lin.bias is not None:
                pending_eval.append(lin.bias)
            del packed_raw
            n_bb_loaded += 1

        if ((lidx + 1) % max(1, eval_batch_layers) == 0) or (lidx + 1 == config.num_hidden_layers):
            if pending_eval:
                mx.eval(pending_eval)
                pending_eval.clear()
            mx.clear_cache()

    if n_bb_loaded != len(bb_manifest):
        raise RuntimeError(
            f"Backbone load count mismatch: loaded {n_bb_loaded}, manifest had {len(bb_manifest)}"
        )

    # 2. Load `embed_tokens` (stays `row256` uint8 — never repacked!)
    emb_shape = (int(em["shape"][0]), int(em["shape"][1]))
    emb_packed = arrays.pop("embed.packed")
    emb_lut = arrays.pop("embed.lut")
    emb_alpha = _pop_scales(arrays, "embed")
    model.embed_tokens = CoastlineQuantEmbedding(
        packed=emb_packed,
        lut=emb_lut,
        row_alpha=emb_alpha,
        vocab_size=emb_shape[0],
        hidden_size=emb_shape[1],
        bpw=float(em["bpw"]),
        seed=config.embed_seed,
        out_dtype=mx.bfloat16,
    )
    mx.eval(model.embed_tokens.packed, model.embed_tokens.lut, model.embed_tokens.row_alpha)
    mx.clear_cache()

    # 3. Load `lm_head` (`2.00 bpw` tile16x16 -> repacked SoA)
    hd_shape = (int(hm["shape"][0]), int(hm["shape"][1]))
    hd_packed = arrays.pop("head.packed")
    hd_lut = arrays.pop("head.lut")
    hd_alpha = _pop_scales(arrays, "head")
    model.lm_head = CoastlineQuantLMHead.from_raw_packed(
        packed_raw=hd_packed,
        lut=hd_lut,
        row_alpha=hd_alpha,
        vocab_size=hd_shape[0],
        hidden_size=hd_shape[1],
        bpw=float(hm["bpw"]),
        seed=config.lm_head_seed,
        repack_mode=repack_mode,
        use_u2_u4=use_u2_u4,
        n_vocab_blocks=n_vocab_blocks,
    )
    del hd_packed
    head_eval = [model.lm_head.w_packed, model.lm_head.lut, model.lm_head.row_alpha]
    if model.lm_head.lut_p2 is not None:
        head_eval.append(model.lm_head.lut_p2)
    mx.eval(head_eval)
    mx.clear_cache()

    # 4. Load all unquantized 1D/conv/norm raw parameters
    raw_names: List[str] = list(manifest.get("raw_param_names", []))
    raw_eval: List[mx.array] = []
    for rname in raw_names:
        t_raw = arrays.pop(f"raw.{rname}")
        installed = _install_raw_param(model, rname, t_raw)
        raw_eval.append(installed)
    if raw_eval:
        mx.eval(raw_eval)
        raw_eval.clear()

    # Also force evaluation of all cached `_conv_weight_kc_f32` views
    conv_kc_arrays = [
        lyr.linear_attn._conv_weight_kc_f32
        for lyr in model.layers
        if lyr.is_linear and lyr.linear_attn._conv_weight_kc_f32 is not None
    ]
    if conv_kc_arrays:
        mx.eval(conv_kc_arrays)

    arrays.clear()
    gc.collect()
    mx.clear_cache()

    wall = time.perf_counter() - t0
    manifest["mlx_load_wall_sec"] = round(wall, 3)
    manifest["mlx_repack_mode"] = repack_mode
    manifest["mlx_use_u2_u4"] = bool(use_u2_u4)
    if verbose:
        print(
            f"[Coastline MLX] Loaded {n_bb_loaded} backbone + embed + lm_head + "
            f"{len(raw_names)} raw params in {wall:.2f}s."
        )
    return model, manifest


def _resolve_safetensors_path(model_dir: Path, safetensors_path: Optional[str | Path]) -> Path:
    if safetensors_path is not None:
        return Path(safetensors_path)
    primary = model_dir / "model.safetensors"
    if primary.is_file():
        return primary
    coastline_cands = sorted(model_dir.glob("coastline_*.safetensors"))
    if coastline_cands:
        return coastline_cands[0]
    cands = sorted(model_dir.glob("*.safetensors"))
    if cands:
        return cands[0]
    raise FileNotFoundError(
        f"No .safetensors weights file found in {model_dir}; pass `safetensors_path=` explicitly."
    )


def load_coastline_27b_mlx(
    model_dir: str | Path,
    *,
    safetensors_path: Optional[str | Path] = None,
    repack_mode: str = "soa",
    use_u2_u4: bool = False,
    use_dual_gemv: bool = True,
    n_vocab_blocks: int = 8,
    verbose: bool = True,
) -> Tuple[CoastlineQwen38Model, Dict[str, Any]]:
    """Load the full 64-layer Qwen3.8-27B Coastline model from `model_dir` into MLX."""
    mdir = Path(model_dir)
    cfg_path = mdir / "config.json"
    config = CoastlineQwen38Config.from_json(cfg_path) if cfg_path.is_file() else CoastlineQwen38Config()
    sf_path = _resolve_safetensors_path(mdir, safetensors_path)
    return load_coastline_from_safetensors_and_config(
        sf_path,
        config,
        repack_mode=repack_mode,
        use_u2_u4=use_u2_u4,
        use_dual_gemv=use_dual_gemv,
        n_vocab_blocks=n_vocab_blocks,
        verbose=verbose,
    )


__all__ = [
    "CoastlineQwen38Config",
    "CoastlineZeroCenteredRMSNorm",
    "CoastlineRMSNormGated",
    "CoastlineGDNCache",
    "flush_hybrid_cache",
    "rollback_hybrid_cache",
    "CoastlineFullAttention",
    "CoastlineGatedDeltaNet",
    "CoastlineSwiGLUMLP",
    "CoastlineDecoderLayer",
    "CoastlineQwen38Model",
    "load_coastline_from_safetensors_and_config",
    "load_coastline_27b_mlx",
]
