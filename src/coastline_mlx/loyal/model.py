"""Native Apple Silicon MLX + Metal `LoyalQwen38Model` for `LoyalAI/loyal-6gb` (GGUF TQ1_0 + Prism Hadamard).

Runs all 64 layers (48 GatedDeltaNet + 16 Full Gated Attention) 100% on Metal GPU with:
  - Zero CPU fallbacks and zero CPU<->GPU graph splits (vs 418 splits/token in llama.cpp Metal).
  - Load-time V-head un-tiling (eliminates runtime GDN permutation completely).
  - Load-time vertical projection fusion (400 TQ1_0 tensors -> 256 fused matrices).
  - Fused Prism `H_1024` + `explicit-post` signs + `xsum25` Metal kernels at all 4 sites.
  - Exact GGUF `Q2_K` embedding lookup (417 MB) and `Q3_K` LM-head GEMV (546 MB + shortlist).
  - Full interface parity with `CoastlineQwen38Model` (`CoastlineGDNCache`, `rollback_hybrid_cache`,
    `TQ4KVCache`, `CoastlineMTPDrafter`, `HotSessionPool`, and Pi-Kit OpenAI tool-calling server).
"""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import (
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention as mlx_lm_sdpa,
)
from mlx_lm.models.cache import KVCache
from mlx_lm.models.gated_delta import (
    gated_delta_kernel as mlx_lm_gated_delta_kernel,
    gated_delta_update as mlx_lm_gated_delta_update,
)

from coastline_mlx.kernels.fused import (
    fused_gated_delta_with_snapshots,
    fused_gdn_pre_delta_decode,
    fused_gdn_pre_delta_multi,
    fused_qknorm_rope_decode,
    fused_qknorm_rope_multi,
)
from coastline_mlx.kernels.gdn_deferred import fused_gated_delta_deferred_step
from coastline_mlx.kernels.gdn_wy_prefill import (
    can_use_gdn_wy_prefill,
    gated_delta_wy_prefill,
)
from coastline_mlx.kernels.parallel_argmax import parallel_argmax
from coastline_mlx.loyal.gguf_loader import (
    GGUFReader,
    build_tokenizer_from_gguf,
    resolve_loyal_gguf_path,
)
from coastline_mlx.loyal.kernels import (
    fused_add_rmsnorm_wht1024_signs,
    fused_attn_gate_wht1024_signs,
    fused_gdn_norm_gate_wht1024_signs,
    fused_rmsnorm_wht1024_signs,
    fused_swiglu_wht1024_signs,
    q2k_embed_gather,
    q3k_q4nib_lm_head_gemv,
    q3k_soa32_lm_head_gemv,
    repack_q3k_soa32,
    repack_q3k_to_q4nib_soa32,
    repack_tq1_raw_to_t2b_u4,
    repack_tq1_raw_to_tq1_u4,
    t2b_linear,
    t2b_pack_cols,
    tq1_linear,
)
from coastline_mlx.model import (
    CoastlineGDNCache,
    CoastlineQwen38Config,
    _gated_delta_ops_with_snapshots,
)


def _host_memory_gib() -> float:
    try:
        return float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024.0**3)
    except Exception:
        return 16.0


def tail_narrow_enabled() -> bool:
    """Return True when `COASTLINE_TAIL_NARROW=1` (opt-in on Loyal; default `'0'` after M1 Pro A/B showed T=1 MLP kernel switch slows prefill slightly)."""
    raw = os.environ.get("COASTLINE_TAIL_NARROW", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _resolve_weight_mode(weight_mode: str = "auto") -> str:
    env_mode = os.environ.get("COASTLINE_LOYAL_WEIGHT_MODE", "").strip().lower()
    mode = env_mode if env_mode in ("t2b", "tq1") else (weight_mode or "auto").strip().lower()
    if mode == "auto":
        # >= 16 GiB unified RAM: `t2b` (~7.3 GB total, 135.6 GB/s = +45% faster decode!)
        # <  16 GiB unified RAM: `tq1` (~6.2 GB total, 93.5 GB/s = minimum RAM)
        return "t2b" if _host_memory_gib() >= 15.5 else "tq1"
    if mode not in ("t2b", "tq1"):
        raise ValueError(f"Unsupported Loyal weight_mode={weight_mode!r}; expected 'auto', 't2b', or 'tq1'")
    return mode


def _untile_v_heads_np(arr: np.ndarray, *, axis: int, num_k_heads: int, num_v_heads: int, head_dim: int) -> np.ndarray:
    """Invert llama.cpp GGUF tiled V-head order `[rep, nk, hd]` -> HF/MLX grouped `[nk, rep, hd]`."""
    rep = num_v_heads // num_k_heads
    if axis < 0:
        axis += arr.ndim
    shape = list(arr.shape)
    assert shape[axis] == num_v_heads * head_dim, f"Expected dim {num_v_heads * head_dim}, got {shape[axis]}"
    new_shape = shape[:axis] + [rep, num_k_heads, head_dim] + shape[axis + 1 :]
    x = arr.reshape(new_shape)
    perm = list(range(len(new_shape)))
    perm[axis], perm[axis + 1] = perm[axis + 1], perm[axis]
    return np.ascontiguousarray(np.transpose(x, perm).reshape(shape))


# ==============================================================================
# 1. Quantized Ternary Linear, Q2_K Embedding, and Q3_K LM Head Modules
# ==============================================================================


class LoyalTernaryLinear(nn.Module):
    """Ternary Prism-rotated linear layer supporting both `t2b` (135.6 GB/s) and `tq1` (5.13 GB) layouts."""

    def __init__(
        self,
        m: int,
        k: int,
        *,
        weight_mode: str = "t2b",
        exact_fp16: bool = False,
    ) -> None:
        super().__init__()
        self.m = int(m)
        self.k = int(k)
        self.weight_mode = weight_mode
        self.exact_fp16 = bool(exact_fp16)
        self.q_u4: Optional[mx.array] = None
        self.qh_u1: Optional[mx.array] = None
        self.d_f16: Optional[mx.array] = None

    def load_from_raw_tq1(self, raw_u8_np: np.ndarray) -> None:
        """Upload raw `[M, K//256, 54]` uint8 blocks and GPU-repack into coalesced uint4 SoA."""
        raw_mx = mx.array(raw_u8_np)
        if self.weight_mode == "t2b":
            self.q_u4, self.d_f16 = repack_tq1_raw_to_t2b_u4(raw_mx, self.m, self.k)
            self.qh_u1 = None
        else:
            self.q_u4, self.qh_u1, self.d_f16 = repack_tq1_raw_to_tq1_u4(raw_mx, self.m, self.k)

    def __call__(
        self,
        x_rot_f16: mx.array,
        xsum25: mx.array,
        *,
        out_dtype: mx.Dtype = mx.bfloat16,
        x_is_packed: bool = False,
    ) -> mx.array:
        if self.weight_mode == "t2b":
            return t2b_linear(
                x_rot_f16,
                xsum25,
                self.q_u4,
                self.d_f16,
                out_dtype=out_dtype,
                exact_fp16=self.exact_fp16,
                x_is_packed=x_is_packed,
            )
        return tq1_linear(
            x_rot_f16,
            xsum25,
            self.q_u4,
            self.qh_u1,
            self.d_f16,
            out_dtype=out_dtype,
        )


class LoyalQ2KEmbedding(nn.Module):
    """Bit-exact GGUF Q2_K token embedding (`417 MB` RAM, zero dequantization bloat)."""

    def __init__(self, vocab_size: int, hidden_size: int, out_dtype: mx.Dtype = mx.bfloat16) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.out_dtype = out_dtype
        self.raw_u8: Optional[mx.array] = None

    def load_from_raw_q2k(self, raw_u8_np: np.ndarray) -> None:
        nb = self.hidden_size // 256
        self.raw_u8 = mx.array(raw_u8_np.reshape(self.vocab_size, nb, 84))

    def __call__(self, ids: mx.array) -> mx.array:
        return q2k_embed_gather(self.raw_u8, ids, out_dtype=self.out_dtype)


class LoyalQ3KLMHead(nn.Module):
    """Bit-exact GGUF Q3_K LM head with 1-lane-per-row uint4 SoA (`4.44 ms` q4nib / `6.19 ms` q3k_soa32)."""

    def __init__(self, vocab_size: int, hidden_size: int, *, weight_mode: str = "t2b") -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.weight_mode = weight_mode
        # Compatible with CoastlineMTPDrafter shortlist checks
        self.m = self.vocab_size
        self.n = self.hidden_size
        self.is_repacked = True
        self.is_u2_or_u4 = True
        self.group_size = 32
        self.q4_u4: Optional[mx.array] = None
        self.hm_u4: Optional[mx.array] = None
        self.qs_u4: Optional[mx.array] = None
        self.sc_u3: Optional[mx.array] = None
        self.d_f16: Optional[mx.array] = None

    def load_from_raw_q3k(self, raw_u8_np: np.ndarray) -> None:
        nb = self.hidden_size // 256
        raw_mx = mx.array(raw_u8_np.reshape(self.vocab_size, nb, 110))
        if self.weight_mode == "t2b":
            self.q4_u4, self.sc_u3, self.d_f16 = repack_q3k_to_q4nib_soa32(
                raw_mx, self.vocab_size, self.hidden_size
            )
            self.hm_u4 = None
            self.qs_u4 = None
        else:
            self.hm_u4, self.qs_u4, self.sc_u3, self.d_f16 = repack_q3k_soa32(
                raw_mx, self.vocab_size, self.hidden_size
            )
            self.q4_u4 = None

    def __call__(self, x: mx.array, *, variant: str = "auto") -> mx.array:
        if self.q4_u4 is not None:
            return q3k_q4nib_lm_head_gemv(x, self.q4_u4, self.sc_u3, self.d_f16)
        return q3k_soa32_lm_head_gemv(x, self.hm_u4, self.qs_u4, self.sc_u3, self.d_f16)

    def forward_shortlist(self, x: mx.array, tile_ids: mx.array) -> mx.array:
        if self.q4_u4 is not None:
            return q3k_q4nib_lm_head_gemv(x, self.q4_u4, self.sc_u3, self.d_f16, tile_ids=tile_ids)
        return q3k_soa32_lm_head_gemv(
            x, self.hm_u4, self.qs_u4, self.sc_u3, self.d_f16, tile_ids=tile_ids
        )

    def forward_argmax(self, x: mx.array, *, variant: str = "auto") -> mx.array:
        """Evaluate full logits and return 2-pass parallel argmax token IDs (`uint32`)."""
        return parallel_argmax(self(x, variant=variant), axis=-1)


# ==============================================================================
# 2. Full Attention, GatedDeltaNet, MLP, and Decoder Layer Blocks
# ==============================================================================


class LoyalFullAttention(nn.Module):
    """Full Gated Self-Attention (`L % 4 == 3`, 16 layers) with fused QKV & Prism WHT-1024."""

    def __init__(
        self,
        config: CoastlineQwen38Config,
        signs_6144: mx.array,
        *,
        weight_mode: str = "t2b",
        exact_fp16: bool = False,
    ) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.rope_theta = config.rope_theta
        self.rms_norm_eps = config.rms_norm_eps
        self.scale = self.head_dim**-0.5

        self.q_out_dim = self.num_heads * self.head_dim * 2  # 12288 (interleaved Q + gate)
        self.kv_dim = self.num_kv_heads * self.head_dim      # 1024

        self.in_proj_qkv = LoyalTernaryLinear(
            self.q_out_dim + 2 * self.kv_dim,
            config.hidden_size,
            weight_mode=weight_mode,
            exact_fp16=exact_fp16,
        )
        self.o_proj = LoyalTernaryLinear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            weight_mode=weight_mode,
            exact_fp16=exact_fp16,
        )
        self.q_norm_w = mx.ones((self.head_dim,), dtype=mx.float32)
        self.k_norm_w = mx.ones((self.head_dim,), dtype=mx.float32)
        self._signs_6144 = signs_6144

    def __call__(
        self,
        x_rot_f16: mx.array,
        xsum25: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
        out_dtype: mx.Dtype = mx.bfloat16,
        x_is_packed: bool = False,
    ) -> mx.array:
        B, L = int(xsum25.shape[0]), int(xsum25.shape[1])
        qkv = self.in_proj_qkv(x_rot_f16, xsum25, out_dtype=out_dtype, x_is_packed=x_is_packed)
        q_out = qkv[..., : self.q_out_dim]
        k_flat = qkv[..., self.q_out_dim : self.q_out_dim + self.kv_dim]
        v_flat = qkv[..., self.q_out_dim + self.kv_dim :]

        offset = cache.offset if cache is not None else 0

        if L == 1:
            queries, keys, gate = fused_qknorm_rope_decode(
                q_out,
                k_flat,
                self.q_norm_w,
                self.k_norm_w,
                self.rms_norm_eps,
                offset,
                rope_theta=self.rope_theta,
                num_q_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                rotary_dim=self.rotary_dim,
            )
            values = v_flat.reshape(B, 1, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        elif L <= 9:
            queries, keys, gate = fused_qknorm_rope_multi(
                q_out,
                k_flat,
                self.q_norm_w,
                self.k_norm_w,
                self.rms_norm_eps,
                offset,
                rope_theta=self.rope_theta,
                num_q_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                rotary_dim=self.rotary_dim,
            )
            values = v_flat.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        else:
            queries, gate = mx.split(
                q_out.reshape(B, L, self.num_heads, self.head_dim * 2), 2, axis=-1
            )
            gate = gate.reshape(B, L, self.num_heads * self.head_dim)
            k_out = k_flat.reshape(B, L, self.num_kv_heads, self.head_dim)
            v_out = v_flat.reshape(B, L, self.num_kv_heads, self.head_dim)

            queries = mx.fast.rms_norm(
                queries.astype(mx.float32), self.q_norm_w, self.rms_norm_eps
            ).astype(out_dtype).transpose(0, 2, 1, 3)
            keys = mx.fast.rms_norm(
                k_out.astype(mx.float32), self.k_norm_w, self.rms_norm_eps
            ).astype(out_dtype).transpose(0, 2, 1, 3)
            values = v_out.transpose(0, 2, 1, 3)

            queries = mx.fast.rope(
                queries, dims=self.rotary_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=offset
            )
            keys = mx.fast.rope(
                keys, dims=self.rotary_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=offset
            )

        if cache is not None and hasattr(cache, "quantized_sdpa"):
            cache.update(keys, values)
            attn = cache.quantized_sdpa(
                queries, scale=self.scale, mask=mask, raw_kv=(keys, values), past_len=offset
            )
        else:
            if cache is not None:
                keys, values = cache.update_and_fetch(keys, values)

            if cache is not None and hasattr(cache, "sdpa"):
                attn = cache.sdpa(queries, scale=self.scale, mask=mask)
            elif cache is not None and hasattr(cache, "bits"):
                attn = mlx_lm_sdpa(queries, keys, values, cache=cache, scale=self.scale, mask=mask)
            else:
                attn = mx.fast.scaled_dot_product_attention(
                    queries, keys, values, scale=self.scale, mask=mask
                )

        attn = attn.transpose(0, 2, 1, 3).reshape(B, L, self.num_heads * self.head_dim)
        pack_b = t2b_pack_cols(B * L) if x_is_packed else 0
        attn_rot, attn_xs = fused_attn_gate_wht1024_signs(attn, gate, self._signs_6144, pack_b=pack_b)
        return self.o_proj(attn_rot, attn_xs, out_dtype=out_dtype, x_is_packed=(pack_b > 0))


class LoyalGatedDeltaNet(nn.Module):
    """GatedDeltaNet linear attention (`L % 4 != 3`, 48 layers) with fused QKVZ & Prism WHT-1024."""

    def __init__(
        self,
        config: CoastlineQwen38Config,
        signs_6144: mx.array,
        *,
        weight_mode: str = "t2b",
        exact_fp16: bool = False,
    ) -> None:
        super().__init__()
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.num_v_heads = config.linear_num_value_heads
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim       # 2048
        self.value_dim = self.num_v_heads * self.head_v_dim     # 6144
        self.conv_dim = 2 * self.key_dim + self.value_dim       # 10240
        self.conv_kernel_size = config.linear_conv_kernel_dim   # 4
        self.rms_norm_eps = config.rms_norm_eps

        # Vertically fused [qkv (10240), gate/z (6144)] -> 16384 output rows!
        self.in_proj_qkvz = LoyalTernaryLinear(
            self.conv_dim + self.value_dim,
            config.hidden_size,
            weight_mode=weight_mode,
            exact_fp16=exact_fp16,
        )
        # Vertically fused FP16 [alpha (48), beta (48)]^T -> shape (5120, 96) for single matmul!
        self.in_proj_ab_T = mx.zeros((config.hidden_size, 2 * self.num_v_heads), dtype=mx.float16)

        self.conv_weight_2d = mx.zeros((self.conv_dim, self.conv_kernel_size), dtype=mx.float32)
        self.conv_weight_3d = mx.zeros((self.conv_dim, self.conv_kernel_size, 1), dtype=mx.bfloat16)
        self.A_log = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.dt_bias = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.ssm_norm_w = mx.ones((self.head_v_dim,), dtype=mx.float32)

        self.out_proj = LoyalTernaryLinear(
            config.hidden_size,
            self.value_dim,
            weight_mode=weight_mode,
            exact_fp16=exact_fp16,
        )
        self._signs_6144 = signs_6144

    def __call__(
        self,
        x_rot_f16: mx.array,
        xsum25: mx.array,
        x_norm_f16: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
        capture_snapshots: bool = False,
        out_dtype: mx.Dtype = mx.bfloat16,
        x_is_packed: bool = False,
    ) -> mx.array:
        B, L = int(xsum25.shape[0]), int(xsum25.shape[1])
        qkvz = self.in_proj_qkvz(x_rot_f16, xsum25, out_dtype=out_dtype, x_is_packed=x_is_packed)
        mixed_qkv = qkvz[..., : self.conv_dim]
        z = qkvz[..., self.conv_dim :]  # [B, L, 6144]

        ab = mx.matmul(x_norm_f16, self.in_proj_ab_T).astype(out_dtype)
        a = ab[..., : self.num_v_heads]
        b = ab[..., self.num_v_heads :]

        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)

        n_keep = self.conv_kernel_size - 1
        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros((B, n_keep, self.conv_dim), dtype=out_dtype)

        is_gdn_cache = isinstance(cache, CoastlineGDNCache)
        if not capture_snapshots and is_gdn_cache:
            cache.clear_snapshots()

        if capture_snapshots and cache is not None and L >= 2 and mask is None:
            q_in, k_in, v, g, beta, conv_input = fused_gdn_pre_delta_multi(
                mixed_qkv,
                a,
                b,
                conv_state,
                self.conv_weight_2d,
                self.A_log,
                self.dt_bias,
                key_dim=self.key_dim,
                value_dim=self.value_dim,
                num_k_heads=self.num_k_heads,
                head_k_dim=self.head_k_dim,
                num_v_heads=self.num_v_heads,
                head_v_dim=self.head_v_dim,
            )
            cache[0] = conv_input[:, -n_keep:, :]
            # Deferred in-register GDN rollback: fuse any pending partial-accept replay
            # into this verify step (single DRAM read/write!) and hold `state` ref + tiny inputs.
            if is_gdn_cache:
                state, pending = cache.get_ssm_and_pending()
            else:
                state, pending = cache[1], None
            if state is None:
                state = mx.zeros(
                    (B, self.num_v_heads, self.head_v_dim, self.head_k_dim),
                    dtype=mx.float32,
                )
            if pending is not None:
                y, state_out = fused_gated_delta_deferred_step(
                    q_in, k_in, v, g, beta, state, *pending
                )
            else:
                y, state_out = mlx_lm_gated_delta_kernel(
                    q_in, k_in, v, g, beta, state=state, mask=None
                )
            if is_gdn_cache:
                cache.set_ssm_state(state_out, clear_pending=True)
                cache.set_replay_snapshots(
                    conv_input,
                    state,
                    (q_in, k_in, v, g, beta),
                    step_len=L,
                    n_keep=n_keep,
                    pending_prefix=pending,
                )
            else:
                cache[1] = state_out
        elif L == 1 and mask is None:
            if capture_snapshots and is_gdn_cache:
                q_in, k_in, v, g, beta, conv_input = fused_gdn_pre_delta_multi(
                    mixed_qkv,
                    a,
                    b,
                    conv_state,
                    self.conv_weight_2d,
                    self.A_log,
                    self.dt_bias,
                    key_dim=self.key_dim,
                    value_dim=self.value_dim,
                    num_k_heads=self.num_k_heads,
                    head_k_dim=self.head_k_dim,
                    num_v_heads=self.num_v_heads,
                    head_v_dim=self.head_v_dim,
                )
                cache[0] = conv_input[:, -n_keep:, :]
                cache.set_snapshots(conv_input, None, step_len=1, n_keep=n_keep)
            else:
                q_in, k_in, v, g, beta, new_conv = fused_gdn_pre_delta_decode(
                    mixed_qkv,
                    a,
                    b,
                    conv_state,
                    self.conv_weight_2d,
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
                    cache[0] = new_conv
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
                y, state_out = fused_gated_delta_deferred_step(
                    q_in, k_in, v, g, beta, state, *pending
                )
            else:
                y, state_out = mlx_lm_gated_delta_kernel(
                    q_in, k_in, v, g, beta, state=state, mask=None
                )
            if cache is not None:
                if is_gdn_cache:
                    cache.set_ssm_state(state_out, clear_pending=True)
                else:
                    cache[1] = state_out
        elif (
            not capture_snapshots
            and 2 <= L <= 9
            and mask is None
            and is_gdn_cache
            and cache.has_pending_replay
        ):
            q_in, k_in, v, g, beta, conv_input = fused_gdn_pre_delta_multi(
                mixed_qkv,
                a,
                b,
                conv_state,
                self.conv_weight_2d,
                self.A_log,
                self.dt_bias,
                key_dim=self.key_dim,
                value_dim=self.value_dim,
                num_k_heads=self.num_k_heads,
                head_k_dim=self.head_k_dim,
                num_v_heads=self.num_v_heads,
                head_v_dim=self.head_v_dim,
            )
            cache[0] = conv_input[:, -n_keep:, :]
            state, pending = cache.get_ssm_and_pending()
            if state is None:
                state = mx.zeros(
                    (B, self.num_v_heads, self.head_v_dim, self.head_k_dim),
                    dtype=mx.float32,
                )
            assert pending is not None
            y, state_out = fused_gated_delta_deferred_step(
                q_in, k_in, v, g, beta, state, *pending
            )
            cache.set_ssm_state(state_out, clear_pending=True)
        else:
            if is_gdn_cache:
                cache.flush_deferred()
            state = cache.raw_ssm_state if is_gdn_cache else (cache[1] if cache is not None else None)
            conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
            if cache is not None:
                cache[0] = conv_input[:, -n_keep:, :]
            conv_out = nn.silu(
                mx.conv1d(conv_input, self.conv_weight_3d, groups=self.conv_dim)
            )
            q_flat, k_flat, v_flat = mx.split(
                conv_out, [self.key_dim, 2 * self.key_dim], axis=-1
            )
            q = q_flat.reshape(B, L, self.num_k_heads, self.head_k_dim)
            k = k_flat.reshape(B, L, self.num_k_heads, self.head_k_dim)
            v = v_flat.reshape(B, L, self.num_v_heads, self.head_v_dim)

            q_f = q.astype(mx.float32)
            k_f = k.astype(mx.float32)
            q_in = (
                q_f * mx.rsqrt(mx.sum(q_f * q_f, axis=-1, keepdims=True) + 1e-6) * (self.head_k_dim**-0.5)
            ).astype(out_dtype)
            k_in = (
                k_f * mx.rsqrt(mx.sum(k_f * k_f, axis=-1, keepdims=True) + 1e-6)
            ).astype(out_dtype)

            if can_use_gdn_wy_prefill(L, self.head_k_dim, self.head_v_dim, mask=mask):
                g = mx.exp(
                    -mx.exp(self.A_log.astype(mx.float32))
                    * nn.softplus(a.astype(mx.float32) + self.dt_bias)
                )
                beta = mx.sigmoid(b.astype(mx.float32))
                y, state_out = gated_delta_wy_prefill(q_in, k_in, v, g, beta, state=state)
            else:
                y, state_out = mlx_lm_gated_delta_update(
                    q_in, k_in, v, a, b, self.A_log, self.dt_bias, state=state, mask=mask, use_kernel=True
                )
            if cache is not None:
                if is_gdn_cache:
                    cache.set_ssm_state(state_out, clear_pending=True)
                else:
                    cache[1] = state_out

        # y: [B, L, 48, 128] -> fused raw Gated RMSNorm + H_1024 + explicit-post signs_6144!
        pack_b = t2b_pack_cols(B * L) if x_is_packed else 0
        y_rot, y_xs = fused_gdn_norm_gate_wht1024_signs(
            y, z, self.ssm_norm_w, self._signs_6144, eps=self.rms_norm_eps, pack_b=pack_b
        )
        return self.out_proj(y_rot, y_xs, out_dtype=out_dtype, x_is_packed=(pack_b > 0))


class LoyalMLP(nn.Module):
    """SwiGLU MLP with vertically fused [gate, up] and fused SwiGLU + Prism WHT-1024."""

    def __init__(
        self,
        config: CoastlineQwen38Config,
        signs_17408: mx.array,
        *,
        weight_mode: str = "t2b",
        exact_fp16: bool = False,
    ) -> None:
        super().__init__()
        self.in_proj_gate_up = LoyalTernaryLinear(
            2 * config.intermediate_size,
            config.hidden_size,
            weight_mode=weight_mode,
            exact_fp16=exact_fp16,
        )
        self.down_proj = LoyalTernaryLinear(
            config.hidden_size,
            config.intermediate_size,
            weight_mode=weight_mode,
            exact_fp16=exact_fp16,
        )
        self._signs_17408 = signs_17408

    def __call__(
        self,
        x_rot_f16: mx.array,
        xsum25: mx.array,
        *,
        out_dtype: mx.Dtype = mx.bfloat16,
        x_is_packed: bool = False,
    ) -> mx.array:
        n_tok = int(xsum25.size // xsum25.shape[-1])
        gate_up = self.in_proj_gate_up(x_rot_f16, xsum25, out_dtype=out_dtype, x_is_packed=x_is_packed)
        pack_b = t2b_pack_cols(n_tok) if x_is_packed else 0
        mid_rot, mid_xs = fused_swiglu_wht1024_signs(gate_up, self._signs_17408, pack_b=pack_b)
        return self.down_proj(mid_rot, mid_xs, out_dtype=out_dtype, x_is_packed=(pack_b > 0))


class LoyalDecoderLayer(nn.Module):
    _supports_last_only: bool = True

    def __init__(
        self,
        config: CoastlineQwen38Config,
        layer_idx: int,
        signs_5120: mx.array,
        signs_6144: mx.array,
        signs_17408: mx.array,
        *,
        weight_mode: str = "t2b",
        exact_fp16: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_linear = config.is_linear_layer(layer_idx)
        self.rms_norm_eps = config.rms_norm_eps
        self.attn_norm_w = mx.ones((config.hidden_size,), dtype=mx.float32)
        self.post_attn_norm_w = mx.ones((config.hidden_size,), dtype=mx.float32)
        self._signs_5120 = signs_5120

        if self.is_linear:
            self.linear_attn = LoyalGatedDeltaNet(
                config, signs_6144, weight_mode=weight_mode, exact_fp16=exact_fp16
            )
            self.self_attn = None
        else:
            self.self_attn = LoyalFullAttention(
                config, signs_6144, weight_mode=weight_mode, exact_fp16=exact_fp16
            )
            self.linear_attn = None

        self.mlp = LoyalMLP(
            config, signs_17408, weight_mode=weight_mode, exact_fp16=exact_fp16
        )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
        capture_snapshots: bool = False,
        *,
        precomputed: Optional[Tuple[mx.array, mx.array, Optional[mx.array]]] = None,
        return_pair: bool = False,
        pack_b: int = 0,
        last_only: bool = False,
    ):
        x_is_packed = pack_b > 0
        if precomputed is not None:
            x_rot, x_xs, x_norm = precomputed
        else:
            x_rot, x_xs, x_norm = fused_rmsnorm_wht1024_signs(
                x, self.attn_norm_w, self._signs_5120, eps=self.rms_norm_eps, pack_b=pack_b
            )
        if self.is_linear:
            r = self.linear_attn(
                x_rot, x_xs, x_norm, mask=mask, cache=cache,
                capture_snapshots=capture_snapshots, out_dtype=x.dtype,
                x_is_packed=x_is_packed,
            )
        else:
            r = self.self_attn(
                x_rot, x_xs, mask=mask, cache=cache, out_dtype=x.dtype,
                x_is_packed=x_is_packed,
            )
        if last_only and x.ndim >= 2 and int(x.shape[1]) > 1:
            x = mx.contiguous(x[:, -1:, :])
            r = mx.contiguous(r[:, -1:, :])
            mlp_pack_b = 0
        else:
            mlp_pack_b = pack_b
        # Fused `h = x + r` + post_attn RMSNorm + WHT-1024 + explicit-post signs (eliminates 64 mx.add launches!)
        h, h_rot, h_xs = fused_add_rmsnorm_wht1024_signs(
            x, r, self.post_attn_norm_w, self._signs_5120, eps=self.rms_norm_eps,
            return_norm=False, pack_b=mlp_pack_b,
        )
        mlp_out = self.mlp(h_rot, h_xs, out_dtype=x.dtype, x_is_packed=(mlp_pack_b > 0))
        if return_pair:
            return h, mlp_out
        return h + mlp_out


# ==============================================================================
# 3. Top-Level `LoyalQwen38Model` & Streaming GGUF Loader
# ==============================================================================


class LoyalQwen38Model(nn.Module):
    """Full 64-layer Qwen3.8-27B ternary Prism Hadamard model (`LoyalAI/loyal-6gb`)."""

    _supports_tail_absorb_last_only: bool = True
    _supports_forward_hidden_last_only: bool = True

    def __init__(
        self,
        config: CoastlineQwen38Config,
        signs_5120: mx.array,
        signs_6144: mx.array,
        signs_17408: mx.array,
        *,
        weight_mode: str = "t2b",
        exact_fp16: bool = False,
        kv_quant: str = "bf16",
    ) -> None:
        super().__init__()
        self.config = config
        self.weight_mode = weight_mode
        self.exact_fp16 = bool(exact_fp16)
        self.kv_quant = str(kv_quant).strip().lower()
        self.signs_5120 = signs_5120
        self.signs_6144 = signs_6144
        self.signs_17408 = signs_17408

        self.embed_tokens = LoyalQ2KEmbedding(config.vocab_size, config.hidden_size, out_dtype=mx.bfloat16)
        self.layers = [
            LoyalDecoderLayer(
                config, i, signs_5120, signs_6144, signs_17408,
                weight_mode=weight_mode, exact_fp16=exact_fp16,
            )
            for i in range(config.num_hidden_layers)
        ]
        self.output_norm_w = mx.ones((config.hidden_size,), dtype=mx.float32)
        self.lm_head = LoyalQ3KLMHead(config.vocab_size, config.hidden_size, weight_mode=weight_mode)

        self._fa_idx = next(
            (i for i, lyr in enumerate(self.layers) if not lyr.is_linear), 0
        )
        self._ssm_idx = next(
            (i for i, lyr in enumerate(self.layers) if lyr.is_linear), 0
        )
        self._eval_stride = 4 if _host_memory_gib() >= 24.0 else 2

    def make_cache(self, *, kv_quant: Optional[str] = None) -> List[Any]:
        """Build 64-layer hybrid cache (`48 x CoastlineGDNCache + 16 x KVCache/TQ4KVCache`)."""
        eff_kv = (kv_quant or self.kv_quant or "bf16").strip().lower()
        caches: List[Any] = []
        tq4_cls = None
        if eff_kv == "tq4":
            from coastline_mlx.qwen4.tq4 import TQ4KVCache
            tq4_cls = TQ4KVCache
        for lyr in self.layers:
            if lyr.is_linear:
                caches.append(CoastlineGDNCache())
            elif tq4_cls is not None:
                caches.append(tq4_cls())
            else:
                caches.append(KVCache())
        return caches

    def forward_hidden(
        self,
        inputs: mx.array,
        cache: Optional[List[Any]] = None,
        input_embeddings: Optional[mx.array] = None,
        *,
        variant: str = "auto",
        capture_snapshots: bool = False,
        last_only: bool = False,
    ) -> mx.array:
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)

        fa_mask = create_attention_mask(h, cache[self._fa_idx])
        ssm_mask = create_ssm_mask(h, cache[self._ssm_idx])
        seq_len = int(h.shape[1]) if h.ndim >= 2 else 1
        n_tok = int(h.size // h.shape[-1])
        pack_b = t2b_pack_cols(n_tok) if (self.weight_mode == "t2b" and not self.exact_fp16) else 0

        # Zero-mx.add pipeline: fuse each layer's post-MLP residual add into the NEXT layer's
        # attn RMSNorm + WHT-1024 + explicit-post signs (eliminates all 128 mx.add launches!).
        n_layers = len(self.layers)
        narrow_last = bool(last_only and seq_len >= 32 and tail_narrow_enabled())
        precomputed: Optional[Tuple[mx.array, mx.array, Optional[mx.array]]] = None
        for idx, (layer, c) in enumerate(zip(self.layers, cache)):
            m = ssm_mask if layer.is_linear else fa_mask
            if idx + 1 < n_layers:
                h_prev, mlp_out = layer(
                    h, mask=m, cache=c, capture_snapshots=capture_snapshots,
                    precomputed=precomputed, return_pair=True, pack_b=pack_b,
                )
                nxt = self.layers[idx + 1]
                if nxt.is_linear:
                    h, n_rot, n_xs, n_norm = fused_add_rmsnorm_wht1024_signs(
                        h_prev, mlp_out, nxt.attn_norm_w, self.signs_5120,
                        eps=self.config.rms_norm_eps, return_norm=True, pack_b=pack_b,
                    )
                    precomputed = (n_rot, n_xs, n_norm)
                else:
                    h, n_rot, n_xs = fused_add_rmsnorm_wht1024_signs(
                        h_prev, mlp_out, nxt.attn_norm_w, self.signs_5120,
                        eps=self.config.rms_norm_eps, return_norm=False, pack_b=pack_b,
                    )
                    precomputed = (n_rot, n_xs, None)
                # Evaluate every `_eval_stride` layers (4 on >=24 GiB Macs, 2 on <=18 GiB Macs) only
                # during long prefill (L > 72 uses transient FP16 dequant buffers; L <= 72 uses
                # zero-DRAM-bloat fused MMA so zero mid-trunk syncs needed!)
                if seq_len > 72 and ((idx + 1) % self._eval_stride) == 0:
                    mx.eval(h, precomputed[0], precomputed[1])
            else:
                if narrow_last and getattr(layer, "_supports_last_only", False):
                    h = layer(
                        h, mask=m, cache=c, capture_snapshots=capture_snapshots,
                        precomputed=precomputed, return_pair=False, pack_b=pack_b,
                        last_only=True,
                    )
                else:
                    h = layer(
                        h, mask=m, cache=c, capture_snapshots=capture_snapshots,
                        precomputed=precomputed, return_pair=False, pack_b=pack_b,
                    )

        return mx.fast.rms_norm(
            h.astype(mx.float32), self.output_norm_w, self.config.rms_norm_eps
        ).astype(h.dtype)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[List[Any]] = None,
        input_embeddings: Optional[mx.array] = None,
        *,
        variant: str = "auto",
        last_only: bool = False,
        last_token_only: bool = False,
        capture_snapshots: bool = False,
        return_hidden: bool = False,
    ) -> Union[mx.array, Tuple[mx.array, mx.array]]:
        want_last = bool(last_only or last_token_only)
        h = self.forward_hidden(
            inputs,
            cache=cache,
            input_embeddings=input_embeddings,
            variant=variant,
            capture_snapshots=capture_snapshots,
            last_only=want_last,
        )
        if want_last and h.shape[1] > 1:
            h = h[:, -1:, :]
        logits = self.lm_head(h, variant=variant)
        if return_hidden:
            return logits, h
        return logits


def load_loyal_gguf(
    path_or_repo: str | Path,
    *,
    weight_mode: str = "auto",
    kv_quant: str = "auto",
    exact_fp16: bool = False,
    load_tokenizer: bool = True,
    verbose: bool = True,
) -> Tuple[LoyalQwen38Model, Any]:
    """Load `LoyalAI/loyal-6gb` (or any Prism `TQ1_0` Qwen3.5/3.8 GGUF) straight into Metal MLX."""
    t0 = time.perf_counter()
    gguf_path = resolve_loyal_gguf_path(path_or_repo)
    resolved_mode = _resolve_weight_mode(weight_mode)
    kv_mode = (kv_quant or "auto").strip().lower()
    if kv_mode == "auto":
        # Loyal 6GB has only 16 full-attn layers x 4 KV heads (65 KB/tok in BF16 = 536 MB @ 8K ctx),
        # so bf16 is 0-loss and fast by default; --kv-quant tq4 enables 3.76x KV compression for 32K+ ctx.
        resolved_kv = "bf16"
    elif kv_mode in ("bf16", "tq4"):
        resolved_kv = kv_mode
    else:
        raise ValueError(f"Unsupported kv_quant={kv_quant!r}; expected 'auto', 'bf16', or 'tq4'")

    with GGUFReader(gguf_path, load_tokenizer_meta=load_tokenizer) as reader:
        meta = reader.meta
        arch = str(meta.get("general.architecture", ""))
        if arch != "qwen35":
            raise ValueError(f"Expected GGUF architecture 'qwen35', got {arch!r}")

        # Count actual trunk layers present (block_count may include +1 MTP placeholder)
        n_layers = 0
        while f"blk.{n_layers}.attn_norm.weight" in reader.tensors:
            n_layers += 1

        rec_flags = meta.get("qwen35.attention.recurrent_layers")
        layer_types = None
        if rec_flags is not None and len(rec_flags) >= n_layers:
            layer_types = [
                "linear_attention" if bool(rec_flags[i]) else "full_attention"
                for i in range(n_layers)
            ]

        config = CoastlineQwen38Config(
            vocab_size=int(reader.tensors["token_embd.weight"].shape_rowmajor[0]),
            hidden_size=int(meta["qwen35.embedding_length"]),
            intermediate_size=int(meta["qwen35.feed_forward_length"]),
            num_hidden_layers=n_layers,
            full_attention_interval=int(meta.get("qwen35.full_attention_interval", 4)),
            rms_norm_eps=float(meta.get("qwen35.attention.layer_norm_rms_epsilon", 1e-6)),
            num_attention_heads=int(meta["qwen35.attention.head_count"]),
            num_key_value_heads=int(meta["qwen35.attention.head_count_kv"]),
            head_dim=int(meta["qwen35.attention.key_length"]),
            rope_theta=float(meta.get("qwen35.rope.freq_base", 10_000_000.0)),
            partial_rotary_factor=float(meta.get("qwen35.rope.dimension_count", 64))
            / float(meta["qwen35.attention.key_length"]),
            linear_num_key_heads=int(meta["qwen35.ssm.group_count"]),
            linear_key_head_dim=int(meta["qwen35.ssm.state_size"]),
            linear_num_value_heads=int(meta["qwen35.ssm.time_step_rank"]),
            linear_value_head_dim=int(meta["qwen35.ssm.state_size"]),
            linear_conv_kernel_dim=int(meta["qwen35.ssm.conv_kernel"]),
            layer_types=layer_types,
            max_position_embeddings=int(meta.get("qwen35.context_length", 262144)),
            bos_token_id=int(meta.get("tokenizer.ggml.bos_token_id", 248044)),
            eos_token_id=[
                int(meta.get("tokenizer.ggml.eos_token_id", 248046)),
                int(meta.get("tokenizer.ggml.padding_token_id", 248044)),
            ],
        )

        # Prism Hadamard explicit-post sign vectors
        signs_map = reader.get_prism_hadamard_signs()
        signs_5120 = mx.array(signs_map[config.hidden_size], dtype=mx.float32)
        signs_6144 = mx.array(signs_map[config.linear_num_value_heads * config.linear_value_head_dim], dtype=mx.float32)
        signs_17408 = mx.array(signs_map[config.intermediate_size], dtype=mx.float32)
        mx.eval(signs_5120, signs_6144, signs_17408)

        gdn_v_grouped = bool(meta.get("prism.hadamard.gdn_v_grouped", False))

        tokenizer = build_tokenizer_from_gguf(reader) if load_tokenizer else None

        model = LoyalQwen38Model(
            config,
            signs_5120,
            signs_6144,
            signs_17408,
            weight_mode=resolved_mode,
            exact_fp16=exact_fp16,
            kv_quant=resolved_kv,
        )
        model.gguf_path = gguf_path
        model.weights_bytes = int(gguf_path.stat().st_size)

        # 1. Embeddings (Q2_K) & LM Head (Q3_K) & final norm
        model.embed_tokens.load_from_raw_q2k(reader.get_tensor_bytes("token_embd.weight"))
        model.lm_head.load_from_raw_q3k(reader.get_tensor_bytes("output.weight"))
        model.output_norm_w = mx.array(reader.get_tensor_f32("output_norm.weight"), dtype=mx.float32)
        lm_eval = [model.embed_tokens.raw_u8, model.lm_head.sc_u3, model.lm_head.d_f16, model.output_norm_w]
        if model.lm_head.q4_u4 is not None:
            lm_eval.append(model.lm_head.q4_u4)
        else:
            lm_eval.extend([model.lm_head.hm_u4, model.lm_head.qs_u4])
        mx.eval(*lm_eval)

        # 2. Stream & GPU-repack all 64 layers one layer at a time (tiny peak load RAM!)
        nk = config.linear_num_key_heads
        nv = config.linear_num_value_heads
        hd = config.linear_value_head_dim
        qk_dim = 2 * nk * config.linear_key_head_dim  # 4096

        for i, layer in enumerate(model.layers):
            p = f"blk.{i}"
            layer.attn_norm_w = mx.array(reader.get_tensor_f32(f"{p}.attn_norm.weight"), dtype=mx.float32)
            layer.post_attn_norm_w = mx.array(reader.get_tensor_f32(f"{p}.post_attention_norm.weight"), dtype=mx.float32)
            eval_list: List[mx.array] = [layer.attn_norm_w, layer.post_attn_norm_w]

            if layer.is_linear:
                gdn = layer.linear_attn
                raw_qkv = reader.get_tensor_tq1_blocks(f"{p}.attn_qkv.weight").copy()
                raw_gate = reader.get_tensor_tq1_blocks(f"{p}.attn_gate.weight").copy()
                conv_w = reader.get_tensor_f32(f"{p}.ssm_conv1d.weight")  # (10240, 4)
                alpha_w = reader.get_tensor_f16(f"{p}.ssm_alpha.weight")  # (48, 5120)
                beta_w = reader.get_tensor_f16(f"{p}.ssm_beta.weight")    # (48, 5120)
                ssm_a = reader.get_tensor_f32(f"{p}.ssm_a")               # (48,) = -exp(A_log)
                dt_bias = reader.get_tensor_f32(f"{p}.ssm_dt.bias")       # (48,)

                if gdn_v_grouped:
                    # Invert GGUF tiled V-head order [rep=3, nk=16, hd=128] -> HF grouped [16, 3, 128]
                    # so runtime GDN + ssm_out need ZERO permutation!
                    raw_qkv[qk_dim:] = _untile_v_heads_np(
                        raw_qkv[qk_dim:], axis=0, num_k_heads=nk, num_v_heads=nv, head_dim=hd
                    )
                    raw_gate = _untile_v_heads_np(
                        raw_gate, axis=0, num_k_heads=nk, num_v_heads=nv, head_dim=hd
                    )
                    conv_w[qk_dim:] = _untile_v_heads_np(
                        conv_w[qk_dim:], axis=0, num_k_heads=nk, num_v_heads=nv, head_dim=hd
                    )
                    alpha_w = _untile_v_heads_np(
                        alpha_w, axis=0, num_k_heads=nk, num_v_heads=nv, head_dim=1
                    )
                    beta_w = _untile_v_heads_np(
                        beta_w, axis=0, num_k_heads=nk, num_v_heads=nv, head_dim=1
                    )
                    ssm_a = _untile_v_heads_np(
                        ssm_a, axis=0, num_k_heads=nk, num_v_heads=nv, head_dim=1
                    )
                    dt_bias = _untile_v_heads_np(
                        dt_bias, axis=0, num_k_heads=nk, num_v_heads=nv, head_dim=1
                    )

                raw_qkvz = np.concatenate([raw_qkv, raw_gate], axis=0)
                gdn.in_proj_qkvz.load_from_raw_tq1(raw_qkvz)
                del raw_qkv, raw_gate, raw_qkvz

                ab_w = np.concatenate([alpha_w, beta_w], axis=0)  # (96, 5120)
                gdn.in_proj_ab_T = mx.contiguous(mx.array(ab_w.T, dtype=mx.float16))
                gdn.conv_weight_2d = mx.array(conv_w, dtype=mx.float32)
                gdn.conv_weight_3d = mx.contiguous(mx.array(conv_w[:, :, None], dtype=mx.bfloat16))
                gdn.A_log = mx.array(np.log(np.maximum(-ssm_a.astype(np.float64), 1e-30)).astype(np.float32))
                gdn.dt_bias = mx.array(dt_bias, dtype=mx.float32)
                gdn.ssm_norm_w = mx.array(reader.get_tensor_f32(f"{p}.ssm_norm.weight"), dtype=mx.float32)

                raw_out = reader.get_tensor_tq1_blocks(f"{p}.ssm_out.weight")
                gdn.out_proj.load_from_raw_tq1(raw_out)
                del raw_out

                eval_list.extend([
                    gdn.in_proj_qkvz.q_u4, gdn.in_proj_qkvz.d_f16,
                    gdn.out_proj.q_u4, gdn.out_proj.d_f16,
                    gdn.in_proj_ab_T, gdn.conv_weight_2d, gdn.conv_weight_3d,
                    gdn.A_log, gdn.dt_bias, gdn.ssm_norm_w,
                ])
                if gdn.in_proj_qkvz.qh_u1 is not None:
                    eval_list.extend([gdn.in_proj_qkvz.qh_u1, gdn.out_proj.qh_u1])
            else:
                attn = layer.self_attn
                raw_q = reader.get_tensor_tq1_blocks(f"{p}.attn_q.weight")
                raw_k = reader.get_tensor_tq1_blocks(f"{p}.attn_k.weight")
                raw_v = reader.get_tensor_tq1_blocks(f"{p}.attn_v.weight")
                raw_qkv = np.concatenate([raw_q, raw_k, raw_v], axis=0)
                del raw_q, raw_k, raw_v
                attn.in_proj_qkv.load_from_raw_tq1(raw_qkv)
                del raw_qkv

                attn.q_norm_w = mx.array(reader.get_tensor_f32(f"{p}.attn_q_norm.weight"), dtype=mx.float32)
                attn.k_norm_w = mx.array(reader.get_tensor_f32(f"{p}.attn_k_norm.weight"), dtype=mx.float32)
                raw_o = reader.get_tensor_tq1_blocks(f"{p}.attn_output.weight")
                attn.o_proj.load_from_raw_tq1(raw_o)
                del raw_o

                eval_list.extend([
                    attn.in_proj_qkv.q_u4, attn.in_proj_qkv.d_f16,
                    attn.o_proj.q_u4, attn.o_proj.d_f16,
                    attn.q_norm_w, attn.k_norm_w,
                ])
                if attn.in_proj_qkv.qh_u1 is not None:
                    eval_list.extend([attn.in_proj_qkv.qh_u1, attn.o_proj.qh_u1])

            # MLP: vertically fuse [gate, up] -> single (34816, 5120) matrix!
            raw_gate = reader.get_tensor_tq1_blocks(f"{p}.ffn_gate.weight")
            raw_up = reader.get_tensor_tq1_blocks(f"{p}.ffn_up.weight")
            raw_gu = np.concatenate([raw_gate, raw_up], axis=0)
            del raw_gate, raw_up
            layer.mlp.in_proj_gate_up.load_from_raw_tq1(raw_gu)
            del raw_gu
            raw_down = reader.get_tensor_tq1_blocks(f"{p}.ffn_down.weight")
            layer.mlp.down_proj.load_from_raw_tq1(raw_down)
            del raw_down

            eval_list.extend([
                layer.mlp.in_proj_gate_up.q_u4, layer.mlp.in_proj_gate_up.d_f16,
                layer.mlp.down_proj.q_u4, layer.mlp.down_proj.d_f16,
            ])
            if layer.mlp.in_proj_gate_up.qh_u1 is not None:
                eval_list.extend([layer.mlp.in_proj_gate_up.qh_u1, layer.mlp.down_proj.qh_u1])

            mx.eval(*eval_list)

        mx.clear_cache()
        gc.collect()

    elapsed = time.perf_counter() - t0
    if verbose:
        active_gb = mx.get_active_memory() / 1e9
        peak_gb = mx.get_peak_memory() / 1e9
        print(
            f"[loyal-mlx] Loaded {gguf_path.name} ({n_layers}L, mode={resolved_mode}, kv={resolved_kv}, exact_fp16={exact_fp16}) "
            f"in {elapsed:.2f}s | Metal active={active_gb:.2f} GB, peak={peak_gb:.2f} GB"
        )
    return model, tokenizer
