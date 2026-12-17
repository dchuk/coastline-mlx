"""Real 4-Bit DSpark (`178.74 MB`) Tap-Fused Speculator & Lossless Leviathan/Chen Engine for Inkling-2-Mini.

Features:
  - Loads `dspark_4bit.safetensors` (`178.74 MB`, 4-bit g64 affine weights + BF16 norms/biases).
  - Feeds exact target hidden states entering visits `[5, 23, 41, 48]` through `softmax(fuse_weight [4, 4])`,
    the 3-layer DSpark block transformer (`local_layer_ids = [0, 2]`, `RoPE base=1e6`, `block_size = 8`),
    and the native rank-256 `MarkovHead` with one-time 4-bit folded full-vocab projection (`26.4 MB`,
    exact `200,058`-token draft logits & probabilities `q_k(v)`).
  - Exact post-softcap (`30 * tanh(z / 30)`) Leviathan/Chen rejection sampling:
      * `temp == 0.0`: 100% deterministic greedy token equivalence vs plain `B = 1`.
      * `temp > 0.0`: exact target distribution preservation (`p(v)/q(v)` + residual `max(0, p - q)`).
  - Adaptive confidence gating (`top1_prob` prefix scheduler / early stop) so uncertain stretches never
    drop below plain `B = 1` speed.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Generator, Iterable, List, Optional, Sequence, Set, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from coastline_mlx.inkling2.aosoa import resolve_inkling_opt_flag
from coastline_mlx.inkling2.fused import (
    fused_markov_q4_softcap_argmax_prob,
    fused_vocab_softcap_argmax_prob,
)
from coastline_mlx.inkling2.model import (
    CoastlineInkling2Cache,
    CoastlineInkling2Model,
)
from coastline_mlx.rad1 import (
    CrossRequestSessionIndex,
    EmpiricalSpecController,
    StatefulPromptLookup,
    can_use_sparse_topk,
    extract_sparse_topk_rows,
    propose_chain_suffix,
    propose_free_lookup,
    rad1_chain_enabled,
    sample_single_logits_sparse,
    sample_sparse_topk_token_mx,
    sparse_dist_from_topk_row,
    verify_draft_dists_sampled_sparse,
    verify_point_mass_drafts_sampled,
)


@dataclass
class Inkling2StreamStep:
    token: int
    prompt_tokens: int
    generation_tokens: int
    prompt_tps: float
    generation_tps: float
    peak_memory_gb: float
    accepted_from_draft: bool = False


@dataclass
class Inkling2SpecStats:
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    generation_tokens: int = 0
    prompt_sec: float = 0.0
    generation_sec: float = 0.0
    spec_rounds: int = 0
    plain_steps: int = 0
    total_drafted: int = 0
    total_accepted: int = 0
    lookup_rounds: int = 0
    lookup_drafted: int = 0
    lookup_accepted: int = 0
    chained_rounds: int = 0
    chained_drafted: int = 0
    chained_accepted: int = 0
    discarded_draft_rounds: int = 0
    discarded_draft_sec: float = 0.0
    pre_draft_skips: int = 0
    draft_sec: float = 0.0
    verify_sec: float = 0.0
    rollback_sec: float = 0.0
    active_memory_gb: float = 0.0
    peak_memory_gb: float = 0.0

    @property
    def uncached_prompt_tokens(self) -> int:
        if self.prompt_tokens <= 0:
            return 0
        return max(self.prompt_tokens - self.cached_prompt_tokens, 1)

    @property
    def prompt_tps(self) -> float:
        return self.uncached_prompt_tokens / max(self.prompt_sec, 1e-9)

    @property
    def generation_tps(self) -> float:
        # Generation timer starts after the first token is sampled from prefill.
        if self.generation_tokens <= 1:
            return 0.0
        return (self.generation_tokens - 1) / max(self.generation_sec, 1e-9)

    @property
    def acceptance_rate(self) -> float:
        return self.total_accepted / max(self.total_drafted, 1)

    @property
    def mean_emitted_per_cycle(self) -> float:
        cycles = self.spec_rounds + self.plain_steps
        if cycles <= 0:
            return 0.0
        return max(self.generation_tokens - 1, 0) / cycles

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "cached_prompt_tokens": self.cached_prompt_tokens,
            "generation_tokens": self.generation_tokens,
            "prompt_tps": round(self.prompt_tps, 2),
            "generation_tps": round(self.generation_tps, 2),
            "spec_rounds": self.spec_rounds,
            "plain_steps": self.plain_steps,
            "total_drafted": self.total_drafted,
            "total_accepted": self.total_accepted,
            "lookup_rounds": self.lookup_rounds,
            "lookup_drafted": self.lookup_drafted,
            "lookup_accepted": self.lookup_accepted,
            "chained_rounds": self.chained_rounds,
            "chained_drafted": self.chained_drafted,
            "chained_accepted": self.chained_accepted,
            "discarded_draft_rounds": self.discarded_draft_rounds,
            "discarded_draft_sec": round(self.discarded_draft_sec, 4),
            "pre_draft_skips": self.pre_draft_skips,
            "acceptance_rate": round(self.acceptance_rate, 4),
            "acceptance_rate_pct": round(self.acceptance_rate * 100.0, 2),
            "mean_emitted_per_cycle": round(self.mean_emitted_per_cycle, 3),
            "mean_draft_ms": round(self.draft_sec * 1e3 / max(self.spec_rounds, 1), 3),
            "mean_verify_ms": round(self.verify_sec * 1e3 / max(self.spec_rounds, 1), 3),
            "mean_rollback_ms": round(self.rollback_sec * 1e3 / max(self.spec_rounds, 1), 4),
            "active_memory_gb": round(self.active_memory_gb, 3),
            "peak_memory_gb": round(self.peak_memory_gb, 3),
        }


# ---------------------------------------------------------------------------
# Draft KV Cache (Layers 0, 2 sliding-1024; Layer 1 bounded sliding-4096)
# ---------------------------------------------------------------------------


def _resolve_dspark_global_window(default: int = 4096) -> Optional[int]:
    """Resolve DSpark Layer-1 sliding window from `COASTLINE_DSPARK_GLOBAL_WINDOW` (default 4096)."""
    raw = os.environ.get("COASTLINE_DSPARK_GLOBAL_WINDOW")
    if raw is None or not raw.strip():
        return int(default)
    val = raw.strip().lower()
    if val in ("none", "inf", "unbounded", "0"):
        return None
    parsed = int(val)
    return None if parsed <= 0 else parsed


class _DraftKVCache:
    STEP = 256

    def __init__(self, window: Optional[int], n_kv: int = 8, head_dim: int = 128):
        self.window = window
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.offset = 0
        self.buf_len = 0
        self._epoch = 0
        self.k: Optional[mx.array] = None
        self.v: Optional[mx.array] = None

    def update_and_fetch(self, k_new: mx.array, v_new: mx.array) -> Tuple[mx.array, mx.array]:
        """k_new, v_new: [1, 8, T, 128] bf16 -> return chronological cached K, V up to window."""
        t = int(k_new.shape[2])
        if self.window is not None:
            # Pre-allocated 2*window sliding buffer: avoids O(window) mx.concatenate copy every round
            # while returning the exact chronological last-`window` slice.
            w = self.window
            cap = 2 * w
            if self.k is None:
                self.k = mx.zeros((1, self.n_kv, cap, self.head_dim), dtype=k_new.dtype)
                self.v = mx.zeros((1, self.n_kv, cap, self.head_dim), dtype=v_new.dtype)
                self.buf_len = 0
            if t >= w:
                if self.buf_len > 0:
                    self._epoch += 1
                self.k[:, :, :w, :] = k_new[:, :, -w:, :]
                self.v[:, :, :w, :] = v_new[:, :, -w:, :]
                self.buf_len = w
                self.offset += t
                return self.k[:, :, :w, :], self.v[:, :, :w, :]
            if self.buf_len + t > cap:
                self._epoch += 1
                keep = min(self.buf_len, w)
                self.k[:, :, :keep, :] = self.k[:, :, self.buf_len - keep : self.buf_len, :]
                self.v[:, :, :keep, :] = self.v[:, :, self.buf_len - keep : self.buf_len, :]
                self.buf_len = keep
            end = self.buf_len + t
            self.k[:, :, self.buf_len : end, :] = k_new
            self.v[:, :, self.buf_len : end, :] = v_new
            self.buf_len = end
            self.offset += t
            start = max(0, end - w)
            return self.k[:, :, start:end, :], self.v[:, :, start:end, :]

        # Full-attention dynamic cache: track valid stored length `buf_len` separately from
        # absolute RoPE `offset` so `advance_skipped()` never injects zero-filled KV slots.
        need_buf = self.buf_len + t
        if self.k is None or need_buf > int(self.k.shape[2]):
            cap = ((need_buf + self.STEP - 1) // self.STEP) * self.STEP
            if self.k is None:
                self.k = mx.zeros((1, self.n_kv, cap, self.head_dim), dtype=k_new.dtype)
                self.v = mx.zeros((1, self.n_kv, cap, self.head_dim), dtype=v_new.dtype)
            else:
                pad = cap - int(self.k.shape[2])
                self.k = mx.concatenate([self.k, mx.zeros((1, self.n_kv, pad, self.head_dim), dtype=k_new.dtype)], axis=2)
                self.v = mx.concatenate([self.v, mx.zeros((1, self.n_kv, pad, self.head_dim), dtype=v_new.dtype)], axis=2)
        self.k[:, :, self.buf_len : need_buf, :] = k_new
        self.v[:, :, self.buf_len : need_buf, :] = v_new
        self.buf_len = need_buf
        self.offset += t
        return self.k[:, :, : self.buf_len, :], self.v[:, :, : self.buf_len, :]

    def fetch(self) -> Tuple[Optional[mx.array], Optional[mx.array]]:
        """Return currently cached chronological K, V without appending new tokens."""
        if self.k is None or self.v is None or self.buf_len <= 0:
            return None, None
        if self.window is not None:
            start = max(0, self.buf_len - self.window)
            return self.k[:, :, start : self.buf_len, :], self.v[:, :, start : self.buf_len, :]
        return self.k[:, :, : self.buf_len, :], self.v[:, :, : self.buf_len, :]

    def advance_skipped(self, n: int) -> None:
        """Advance RoPE offset across skipped prefix tokens without bridging a gap."""
        skip = int(n)
        if skip <= 0:
            return
        self.k = None
        self.v = None
        self.buf_len = 0
        self.offset += skip
        self._epoch += 1


@dataclass
class Inkling2DraftCacheSnapshot:
    """True zero-COW O(1) snapshot of `Inkling2DraftCacheHandle` for HotSessionPool.

    Stores ONLY per-layer `(offset, buf_len, epoch)` integers and `last_tap` (`[4, 1, 2304]`,
    ~18.4 KB). NEVER retains references to mutable `_DraftKVCache.k`/`.v` buffers so subsequent
    draft appends trigger 0 B Copy-on-Write duplication (max live draft KV across all 3 bounded
    sliding-window layers 1024/4096/1024 is fixed at <= 50.3 MB regardless of context length).
    """

    layers: List[Tuple[int, int, int]]
    last_tap: Optional[mx.array]


class Inkling2DraftCacheHandle:
    """HotSessionPool-compatible handle wrapping Inkling2's 3-layer DSpark draft KV cache."""

    def __init__(self, layers: List[_DraftKVCache], last_tap: Optional[mx.array] = None) -> None:
        self.layers = layers
        self.last_tap = last_tap

    @property
    def seq_pos(self) -> int:
        return int(self.layers[0].offset) if self.layers else 0

    def advance_skipped_prefix(self, skipped_tokens: int) -> None:
        skip = int(skipped_tokens)
        if skip <= 0:
            return
        for c in self.layers:
            c.advance_skipped(skip)
        self.last_tap = None

    def snapshot(self) -> Inkling2DraftCacheSnapshot:
        """Capture an O(1) zero-COW snapshot without cloning or pinning K/V buffers."""
        last_tap_copy = mx.contiguous(self.last_tap) if self.last_tap is not None else None
        return Inkling2DraftCacheSnapshot(
            layers=[
                (int(c.offset), int(getattr(c, "buf_len", 0)), int(getattr(c, "_epoch", 0)))
                for c in self.layers
            ],
            last_tap=last_tap_copy,
        )

    def rewind(self, snap: Inkling2DraftCacheSnapshot) -> None:
        """Rewind in O(1): restores exact K/V prefix if uncompacted, or safely resets with exact RoPE offset."""
        for c, (off, blen, epoch) in zip(self.layers, snap.layers):
            snap_off = int(off)
            snap_blen = int(blen)
            snap_epoch = int(epoch)
            cur_epoch = int(getattr(c, "_epoch", 0))
            cur_blen = int(getattr(c, "buf_len", 0))
            if (
                cur_epoch == snap_epoch
                and c.k is not None
                and c.v is not None
                and 0 <= snap_blen <= cur_blen
                and snap_blen <= int(c.k.shape[2])
                and 0 <= snap_off <= int(c.offset)
            ):
                c.offset = snap_off
                if hasattr(c, "buf_len"):
                    c.buf_len = snap_blen
            else:
                c.k = None
                c.v = None
                if hasattr(c, "buf_len"):
                    c.buf_len = 0
                c.offset = snap_off
                if hasattr(c, "_epoch"):
                    c._epoch = cur_epoch + 1
        self.last_tap = snap.last_tap

    def materialize(self) -> None:
        arrs: List[mx.array] = []
        for c in self.layers:
            if c.k is not None:
                arrs.append(c.k)
            if c.v is not None:
                arrs.append(c.v)
        if self.last_tap is not None:
            arrs.append(self.last_tap)
        if arrs:
            mx.eval(*arrs)


# ---------------------------------------------------------------------------
# 4-Bit DSpark Drafter
# ---------------------------------------------------------------------------


class CoastlineInkling2Drafter:
    """Real 4-bit DSpark (`178.74 MB`) 3-layer block speculator + rank-256 MarkovHead."""

    BLOCK_SIZE = 8
    N_LAYERS = 3
    LOCAL_LAYERS = (0, 2)
    WINDOW = 1024
    GLOBAL_WINDOW = 4096
    HEADS = 24
    KV_HEADS = 8
    HEAD_DIM = 128
    HIDDEN = 2304
    RANK = 256
    VOCAB_VALID = 200058
    VOCAB_PAD = 200064
    SOFTCAP = 30.0

    def __init__(self, weights: Dict[str, mx.array]):
        self.w = weights
        self.fuse_alpha = mx.softmax(weights["fuse_weight"].astype(mx.float32), axis=-1)  # [4, 4]
        self.mask_embed = weights["mask_embed"].astype(mx.bfloat16).reshape(1, 1, self.HIDDEN)
        self.norm_w = weights["norm.weight"].astype(mx.bfloat16)
        self.rope = nn.RoPE(self.HEAD_DIM, traditional=False, base=1_000_000.0)

        # Dequantize small rnn_proj [768, 5120] once into BF16 (7.86 MB) so head/tail split is zero-overhead!
        rnn_w = mx.dequantize(
            weights["markov_head.rnn_proj.weight.weight_q"],
            weights["markov_head.rnn_proj.weight.scales"],
            weights["markov_head.rnn_proj.weight.biases"],
            group_size=64, bits=4, mode="affine", dtype=mx.bfloat16,
        )
        self.rnn_w_head_t = mx.contiguous(rnn_w[:, : 2 * self.RANK].astype(mx.float32).T)  # [512, 768]
        self.rnn_w_tail_t = mx.contiguous(rnn_w[:, 2 * self.RANK :].astype(mx.float32).T)  # [4608, 768]
        self.rnn_bias = weights["markov_head.rnn_proj.bias"].astype(mx.float32)

        # Folded Markov projection (populated by `bind(target)` -> 4-bit g64 [200064, 256], 26.4 MB!)
        self._fold_q: Optional[Tuple[mx.array, mx.array, mx.array]] = None
        self._fold_bias: Optional[mx.array] = None
        self._target: Optional[CoastlineInkling2Model] = None

    @property
    def state(self) -> List[mx.array]:
        arrs = list(self.w.values()) + [self.fuse_alpha, self.rnn_w_head_t, self.rnn_w_tail_t, self.rnn_bias]
        if self._fold_q is not None:
            arrs.extend(self._fold_q)
        if self._fold_bias is not None:
            arrs.append(self._fold_bias)
        return arrs

    def bind(self, target: CoastlineInkling2Model) -> "CoastlineInkling2Drafter":
        """One-time fold of `markov_head.hidden_out` through target's `lm_head` -> 4-bit `[200064, 256]` (26.4 MB)."""
        if self._target is target and self._fold_q is not None:
            return self
        h_out_w = mx.dequantize(
            self.w["markov_head.hidden_out.weight.weight_q"],
            self.w["markov_head.hidden_out.weight.scales"],
            self.w["markov_head.hidden_out.weight.biases"],
            group_size=64, bits=4, mode="affine", dtype=mx.float32,
        )  # [2304, 256]
        h_out_b = self.w["markov_head.hidden_out.bias"].astype(mx.float32)  # [2304]

        # Compute fold_W = lm_head(hidden_out.weight.T) -> [256, 200058] -> transpose [200064, 256]
        fw_t = target.compute_logits(h_out_w.T, apply_softcap=False)  # [256, 200058] fp32
        pad_cols = self.VOCAB_PAD - self.VOCAB_VALID
        if pad_cols > 0:
            fw_t = mx.concatenate([fw_t, mx.zeros((self.RANK, pad_cols), dtype=mx.float32)], axis=1)
        fw = mx.contiguous(fw_t.T.astype(mx.bfloat16))  # [200064, 256] bf16
        self._fold_q = mx.quantize(fw, group_size=64, bits=4, mode="affine")
        self._fold_bias = target.compute_logits(h_out_b[None, :], apply_softcap=False)[0]  # [200058] fp32
        mx.eval(*self._fold_q, self._fold_bias)
        del h_out_w, fw_t, fw
        mx.clear_cache()
        self._target = target
        return self

    def make_cache(self) -> List[_DraftKVCache]:
        global_window = _resolve_dspark_global_window(self.GLOBAL_WINDOW)
        return [
            _DraftKVCache(self.WINDOW if i in self.LOCAL_LAYERS else global_window)
            for i in range(self.N_LAYERS)
        ]

    def _qmm(self, x: mx.array, prefix: str) -> mx.array:
        return mx.quantized_matmul(
            x.astype(mx.bfloat16),
            self.w[f"{prefix}.weight_q"],
            self.w[f"{prefix}.scales"],
            self.w[f"{prefix}.biases"],
            transpose=True, group_size=64, bits=4, mode="affine",
        )

    def _markov_embed(self, tok_id: mx.array) -> mx.array:
        idx = tok_id.reshape(-1)
        return mx.dequantize(
            self.w["markov_head.markov_w1.weight.weight_q"][idx],
            self.w["markov_head.markov_w1.weight.scales"][idx],
            self.w["markov_head.markov_w1.weight.biases"][idx],
            group_size=64, bits=4, mode="affine", dtype=mx.bfloat16,
        )  # [1, 256]

    def _mix(self, taps: mx.array, row: int, norm_w: mx.array) -> mx.array:
        """taps: [4, T_ctx, 2304] -> weighted sum via softmax(fuse_weight)[row] + RMSNorm -> [1, T_ctx, 2304] bf16."""
        a = self.fuse_alpha[row]  # [4] fp32
        mixed = (
            taps[0].astype(mx.float32) * a[0]
            + taps[1].astype(mx.float32) * a[1]
            + taps[2].astype(mx.float32) * a[2]
            + taps[3].astype(mx.float32) * a[3]
        )
        return mx.fast.rms_norm(mixed, norm_w, 1e-6).astype(mx.bfloat16)[None, :, :]

    def ingest_context_taps(
        self,
        context_taps: mx.array,
        cache: List[_DraftKVCache],
    ) -> mx.array:
        """Append `[4, T_ctx, 2304]` target taps into `cache` without running a block draft.

        Returns `last_tap = context_taps[:, -1:, :]` (`[4, 1, 2304]`) for `MarkovHead`.
        """
        t_ctx = int(context_taps.shape[1])
        if t_ctx <= 0:
            return context_taps
        for i in range(self.N_LAYERS):
            p = f"layers.{i}"
            ctx = self._mix(context_taps, i, self.w[f"{p}.dflare_norm.weight"])
            c_i = cache[i]
            if c_i.window is not None and int(ctx.shape[1]) > c_i.window:
                skip = int(ctx.shape[1]) - c_i.window
                ctx = ctx[:, skip:, :]
                c_i.offset += skip
            off = c_i.offset
            kc = (
                self._qmm(ctx, f"{p}.self_attn.k_proj_ctx.weight")
                .reshape(1, int(ctx.shape[1]), self.KV_HEADS, self.HEAD_DIM)
                .transpose(0, 2, 1, 3)
            )
            vc = (
                self._qmm(ctx, f"{p}.self_attn.v_proj_ctx.weight")
                .reshape(1, int(ctx.shape[1]), self.KV_HEADS, self.HEAD_DIM)
                .transpose(0, 2, 1, 3)
            )
            kc = mx.fast.rms_norm(kc, self.w[f"{p}.self_attn.k_norm_ctx.weight"], 1e-6)
            c_i.update_and_fetch(self.rope(kc, offset=off), vc)
        return mx.contiguous(context_taps[:, -1:, :])

    def draft_round(
        self,
        anchor_tok: int,
        context_taps: Optional[mx.array],  # [4, T_ctx, 2304] bf16 or None if already ingested
        cache: List[_DraftKVCache],
        *,
        last_tap: Optional[mx.array] = None,
        k_draft: int = 4,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
    ) -> Tuple[List[int], List[float], Optional[List[Any]]]:
        """Run one exact 4-bit DSpark block round proposing `k_draft` (1..7) tokens.

        Returns `(draft_tokens, top1_probs, draft_probs_list_or_None)`.
        `draft_probs_list` is returned when `temp > 0` for exact Leviathan/Chen rejection sampling.
        """
        assert self._target is not None and self._fold_q is not None and self._fold_bias is not None
        k_draft = max(1, min(int(k_draft), self.BLOCK_SIZE - 1))
        has_new_ctx = context_taps is not None and int(context_taps.shape[1]) > 0

        # 1) Build block [1, 8, 2304] = [target.embed(anchor), mask_embed * 7]
        anchor_arr = mx.array([int(anchor_tok)], dtype=mx.int32)
        emb = self._target.embed(anchor_arr).reshape(1, 1, self.HIDDEN)
        masks = mx.broadcast_to(self.mask_embed, (1, self.BLOCK_SIZE - 1, self.HIDDEN))
        x = mx.concatenate([emb, masks], axis=1)
        residual: Optional[mx.array] = None

        # 2) 3-layer DSpark block transformer (parallel bidirectional attention over 8 positions!)
        for i in range(self.N_LAYERS):
            p = f"layers.{i}"
            c_i = cache[i]

            summed = x if residual is None else (x.astype(mx.float32) + residual.astype(mx.float32))
            residual = summed.astype(mx.bfloat16)
            xn = mx.fast.rms_norm(summed, self.w[f"{p}.input_layernorm.weight"], 1e-6).astype(mx.bfloat16)

            if has_new_ctx:
                assert context_taps is not None
                ctx = self._mix(context_taps, i, self.w[f"{p}.dflare_norm.weight"])
                if c_i.window is not None and int(ctx.shape[1]) > c_i.window:
                    skip = int(ctx.shape[1]) - c_i.window
                    ctx = ctx[:, skip:, :]
                    c_i.offset += skip
                off = c_i.offset
                kc = self._qmm(ctx, f"{p}.self_attn.k_proj_ctx.weight").reshape(1, int(ctx.shape[1]), self.KV_HEADS, self.HEAD_DIM).transpose(0, 2, 1, 3)
                vc = self._qmm(ctx, f"{p}.self_attn.v_proj_ctx.weight").reshape(1, int(ctx.shape[1]), self.KV_HEADS, self.HEAD_DIM).transpose(0, 2, 1, 3)
                kc = mx.fast.rms_norm(kc, self.w[f"{p}.self_attn.k_norm_ctx.weight"], 1e-6)
                k_cached, v_cached = c_i.update_and_fetch(self.rope(kc, offset=off), vc)
                q_off = off + int(ctx.shape[1])
            else:
                k_cached, v_cached = c_i.fetch()
                q_off = c_i.offset

            q = self._qmm(xn, f"{p}.self_attn.q_proj.weight").reshape(1, self.BLOCK_SIZE, self.HEADS, self.HEAD_DIM).transpose(0, 2, 1, 3)
            kb = self._qmm(xn, f"{p}.self_attn.k_proj.weight").reshape(1, self.BLOCK_SIZE, self.KV_HEADS, self.HEAD_DIM).transpose(0, 2, 1, 3)
            vb = self._qmm(xn, f"{p}.self_attn.v_proj.weight").reshape(1, self.BLOCK_SIZE, self.KV_HEADS, self.HEAD_DIM).transpose(0, 2, 1, 3)
            q = self.rope(mx.fast.rms_norm(q, self.w[f"{p}.self_attn.q_norm.weight"], 1e-6), offset=q_off)
            kb = self.rope(mx.fast.rms_norm(kb, self.w[f"{p}.self_attn.k_norm.weight"], 1e-6), offset=q_off)

            if k_cached is not None and v_cached is not None:
                k_all = mx.concatenate([k_cached, kb], axis=2)
                v_all = mx.concatenate([v_cached, vb], axis=2)
            else:
                k_all, v_all = kb, vb
            attn = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.HEAD_DIM ** -0.5, mask=None)
            attn = attn.transpose(0, 2, 1, 3).reshape(1, self.BLOCK_SIZE, self.HEADS * self.HEAD_DIM)
            x = self._qmm(attn, f"{p}.self_attn.o_proj.weight")

            summed = x.astype(mx.float32) + residual.astype(mx.float32)
            residual = summed.astype(mx.bfloat16)
            mn = mx.fast.rms_norm(summed, self.w[f"{p}.post_attention_layernorm.weight"], 1e-6).astype(mx.bfloat16)
            g = self._qmm(mn, f"{p}.mlp.gate_proj.weight").astype(mx.float32)
            u = self._qmm(mn, f"{p}.mlp.up_proj.weight").astype(mx.float32)
            x = self._qmm((nn.silu(g) * u).astype(mx.bfloat16), f"{p}.mlp.down_proj.weight")

        h_out = mx.fast.rms_norm(
            x.astype(mx.float32) + residual.astype(mx.float32), self.norm_w, 1e-6
        ).astype(mx.bfloat16)[0, 1 : k_draft + 1, :]  # [K, 2304]

        # 3) Parallel base logits via target's 3.00 bpw lm_head (single multi-row stream; fold_bias fused in MarkovHead!)
        base_logits = self._target.compute_logits(h_out, apply_softcap=False)  # [K, 200058]

        # 4) MarkovHead context + K sequential rank-256 RNN steps (26.4 MB 4-bit SLC-hot folded head!)
        tap_tail = (
            context_taps[:, -1:, :]
            if has_new_ctx and context_taps is not None
            else (
                last_tap
                if last_tap is not None
                else mx.zeros((4, 1, self.HIDDEN), dtype=mx.bfloat16)
            )
        )
        f_rnn = self._mix(tap_tail, 3, self.w["markov_head.dflare_norm.weight"])[0]  # [1, 2304]
        rnn_in_tail = mx.concatenate([h_out, mx.broadcast_to(f_rnn, h_out.shape)], axis=-1).astype(mx.float32)
        rnn_ctx = rnn_in_tail @ self.rnn_w_tail_t + self.rnn_bias[None, :]  # [K, 768]

        state = mx.zeros((1, self.RANK), dtype=mx.bfloat16)
        prev_tok = anchor_arr
        draft_toks_mx: List[mx.array] = []
        top1_probs_mx: List[mx.array] = []
        use_sparse_draft = (temp > 0.0) and can_use_sparse_topk(top_k, self.VOCAB_VALID)
        draft_probs_list: Optional[List[mx.array]] = [] if (temp > 0.0 and not use_sparse_draft) else None
        sparse_idx_mx: List[mx.array] = []
        sparse_p_mx: List[mx.array] = []

        fw_q, fw_s, fw_b = self._fold_q
        fold_bias = self._fold_bias
        for step in range(k_draft):
            prev_e = self._markov_embed(prev_tok)  # [1, 256]
            inp_h = mx.concatenate([state, prev_e], axis=-1).astype(mx.float32)
            raw = (inp_h @ self.rnn_w_head_t + rnn_ctx[step : step + 1]).astype(mx.bfloat16)
            g_r, c_r, o_r = mx.split(raw, 3, axis=-1)
            gate = mx.sigmoid(g_r.astype(mx.float32)).astype(mx.bfloat16)
            cand = mx.tanh(c_r.astype(mx.float32)).astype(mx.bfloat16)
            state = gate * state + (1.0 - gate) * cand
            latent = mx.tanh(o_r.astype(mx.float32)).astype(mx.bfloat16)

            if temp <= 0.0:
                tid, prob = fused_markov_q4_softcap_argmax_prob(
                    latent, fw_q, fw_s, fw_b, base_logits[step], fold_bias,
                )
            else:
                dyn = mx.quantized_matmul(
                    latent, fw_q, fw_s, fw_b, transpose=True, group_size=64, bits=4, mode="affine"
                )[0, : self.VOCAB_VALID].astype(mx.float32)
                z = self.SOFTCAP * mx.tanh((base_logits[step] + fold_bias + dyn) * (1.0 / self.SOFTCAP))
                if use_sparse_draft:
                    tk_idx, tk_probs = extract_sparse_topk_rows(z[None, :], temp=temp, top_k=top_k)
                    idx_1d = tk_idx[0]
                    p_1d = mx.where(mx.isfinite(tk_probs[0]), tk_probs[0], 0.0)
                    if 0.0 < float(top_p) < 1.0 and int(p_1d.shape[0]) > 1:
                        order = mx.argsort(-p_1d)
                        sorted_p = p_1d[order]
                        sorted_idx = idx_1d[order]
                        cum = mx.cumsum(sorted_p)
                        cum_prev = mx.concatenate([mx.zeros((1,), dtype=mx.float32), cum[:-1]])
                        keep = cum_prev < float(top_p)
                        p_filt = mx.where(keep, sorted_p, 0.0)
                        p_filt = p_filt / mx.maximum(mx.sum(p_filt), mx.array(1e-12, dtype=mx.float32))
                        log_p = mx.where(
                            keep,
                            mx.log(mx.maximum(p_filt, 1e-30)),
                            mx.array(-float("inf"), dtype=mx.float32),
                        )
                        slot = mx.random.categorical(log_p)
                        tid = sorted_idx[slot].astype(mx.int32)
                        # Peak proposal probability (independent of sampled `tid`, zero selection bias).
                        prob = p_filt[0]
                        sparse_idx_mx.append(sorted_idx)
                        sparse_p_mx.append(p_filt)
                    else:
                        log_p = mx.log(mx.maximum(p_1d, 1e-30))
                        slot = mx.random.categorical(log_p)
                        tid = idx_1d[slot].astype(mx.int32)
                        prob = mx.max(p_1d)
                        sparse_idx_mx.append(idx_1d)
                        sparse_p_mx.append(p_1d)
                else:
                    q_probs = _filtered_probs(z, temp=temp, top_p=top_p, top_k=top_k)
                    tid = mx.random.categorical(mx.log(mx.maximum(q_probs, 1e-30)))
                    # Use proposal peak probability (independent of sampled `tid`) so adaptive
                    # gating never introduces outcome-conditioned selection bias at temp > 0.
                    prob = mx.max(q_probs)
                    assert draft_probs_list is not None
                    draft_probs_list.append(q_probs)

            prev_tok = tid.reshape(1)
            draft_toks_mx.append(tid)
            top1_probs_mx.append(prob)

        toks_arr = mx.stack(draft_toks_mx)
        probs_arr = mx.stack(top1_probs_mx)
        if use_sparse_draft:
            q_idx_arr = mx.stack(sparse_idx_mx)
            q_p_arr = mx.stack(sparse_p_mx)
            mx.eval(toks_arr, probs_arr, q_idx_arr, q_p_arr)
            sparse_dists: List[Dict[int, float]] = [
                {int(t): float(p) for t, p in zip(ir, pr) if float(p) > 0.0}
                for ir, pr in zip(q_idx_arr.tolist(), q_p_arr.tolist())
            ]
            return [int(x) for x in toks_arr.tolist()], [float(x) for x in probs_arr.tolist()], sparse_dists
        if draft_probs_list is not None:
            mx.eval(toks_arr, probs_arr, *draft_probs_list)
        else:
            mx.eval(toks_arr, probs_arr)
        return [int(x) for x in toks_arr.tolist()], [float(x) for x in probs_arr.tolist()], draft_probs_list


def load_coastline_inkling2_drafter(
    speculator_path: str | Path,
    target: Optional[CoastlineInkling2Model] = None,
    *,
    verbose: bool = True,
) -> CoastlineInkling2Drafter:
    t0 = time.perf_counter()
    p = Path(speculator_path).expanduser()
    if p.is_dir():
        cands = [
            f for f in sorted(p.glob("*.safetensors"))
            if "speculator" in f.name.lower() or "dspark" in f.name.lower() or "mtp" in f.name.lower()
        ]
        if not cands:
            raise FileNotFoundError(f"No 4-bit DSpark speculator .safetensors found in {p}")
        p = cands[0]
    w = mx.load(str(p), format="safetensors")
    drafter = CoastlineInkling2Drafter(w)
    if target is not None:
        drafter.bind(target)
    mx.eval(drafter.state)
    mx.synchronize()
    if verbose:
        active_gb = float(mx.get_active_memory()) / 1e9 if hasattr(mx, "get_active_memory") else 0.0
        print(
            f"[Coastline DSpark-4bit] Loaded {p.name} ({p.stat().st_size / 1e6:.2f} MB) "
            f"in {time.perf_counter() - t0:.2f}s | Active Metal RAM: {active_gb:.2f} GB"
        )
    return drafter


# ---------------------------------------------------------------------------
# Exact Sampling & Lossless Leviathan/Chen Speculative Streaming
# ---------------------------------------------------------------------------


def _filtered_probs(logits_1d: mx.array, *, temp: float, top_p: float = 1.0, top_k: int = 0) -> mx.array:
    """Exact target/draft probability distribution over `[V]` after temperature / top-k / top-p.

    Matches `extract_sparse_topk_rows` + `sparse_dist_from_topk_row` filtering contract:
    strictly `top_k` indices via `argpartition` when `0 < top_k < V`, and exclusive-prefix-sum
    `cum_prev < top_p` nucleus cutoff.
    """
    z = logits_1d.astype(mx.float32) / float(temp)
    z = mx.where(mx.isfinite(z), z, mx.array(-float("inf"), dtype=mx.float32))
    vocab = int(z.shape[0])
    if top_k > 0 and top_k < vocab:
        tk = int(top_k)
        top_idx = mx.argpartition(-z, kth=tk - 1)[:tk]
        top_vals = z[top_idx]
        p_sub = mx.softmax(top_vals, axis=-1)
        if 0.0 < top_p < 1.0 and tk > 1:
            order = mx.argsort(-p_sub)
            sorted_p = p_sub[order]
            sorted_idx = top_idx[order]
            cum = mx.cumsum(sorted_p)
            cum_prev = mx.concatenate([mx.zeros((1,), dtype=mx.float32), cum[:-1]])
            keep_sorted = cum_prev < float(top_p)
            filtered = mx.where(keep_sorted, sorted_p, 0.0)
            filtered = filtered / mx.maximum(mx.sum(filtered), 1e-12)
            out = mx.zeros((vocab,), dtype=mx.float32)
            out[sorted_idx] = filtered
            return out
        out = mx.zeros((vocab,), dtype=mx.float32)
        out[top_idx] = p_sub
        return out
    probs = mx.softmax(z, axis=-1)
    if 0.0 < top_p < 1.0:
        order = mx.argsort(-probs)
        sorted_p = probs[order]
        cum = mx.cumsum(sorted_p)
        cum_prev = mx.concatenate([mx.zeros((1,), dtype=mx.float32), cum[:-1]])
        keep_sorted = cum_prev < float(top_p)
        filtered = mx.where(keep_sorted, sorted_p, 0.0)
        filtered = filtered / mx.maximum(mx.sum(filtered), 1e-12)
        out = mx.zeros_like(probs)
        out[order] = filtered
        return out
    return probs


def sample_inkling2_token(
    logits_1d: mx.array,
    *,
    temp: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    rng: Optional[Any] = None,
) -> int:
    if temp <= 0.0:
        return int(mx.argmax(logits_1d, axis=-1).item())
    if can_use_sparse_topk(top_k, int(logits_1d.shape[-1])):
        return sample_single_logits_sparse(logits_1d, temp=temp, top_p=top_p, top_k=top_k, rng=rng)
    probs = _filtered_probs(logits_1d, temp=temp, top_p=top_p, top_k=top_k)
    return int(mx.random.categorical(mx.log(mx.maximum(probs, 1e-30))).item())


def _plan_prefill_segments(
    eff_prefix: int,
    total_len: int,
    checkpoint_offsets: Optional[Sequence[int]] = None,
) -> List[int]:
    """Compute ordered segment end offsets inside `(eff_prefix, total_len]` for prefill."""
    cuts: List[int] = []
    if checkpoint_offsets:
        for off in sorted(set(int(x) for x in checkpoint_offsets)):
            if eff_prefix < off < total_len:
                cuts.append(off)
    cuts.append(total_len)
    return cuts


def stream_generate_inkling2(
    model: CoastlineInkling2Model,
    prompt_ids: Sequence[int] | mx.array,
    *,
    max_tokens: int = 128,
    temp: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    eos_token_ids: Optional[Set[int]] = None,
    cache: Optional[CoastlineInkling2Cache] = None,
    prefix_len: int = 0,
    cache_state_out: Optional[Dict[str, Any]] = None,
    checkpoint_offsets: Optional[Sequence[int]] = None,
    persist_prefix_fn: Optional[Callable[[Sequence[int], Any], Any]] = None,
    prefill_progress_cb: Optional[Callable[[int, int, float], None]] = None,
    seed: Optional[int] = None,
) -> Generator[Inkling2StreamStep, None, None]:
    """Plain B = 1 single-token streaming generator for Inkling-2-Mini with HotSession & Warm Start support."""
    sample_rng: Optional[random.Random] = None
    if seed is not None:
        mx.random.seed(int(seed))
        sample_rng = random.Random(int(seed))
    elif temp > 0.0:
        sample_rng = random.Random(int(mx.random.randint(0, 0x7FFFFFFF).item()))

    eos = eos_token_ids or {model.config.eos_token_id}
    prompt_list = (
        [int(x) for x in prompt_ids.tolist()]
        if isinstance(prompt_ids, mx.array)
        else [int(x) for x in prompt_ids]
    )
    pids = mx.array(prompt_list, dtype=mx.int32)
    p_len = len(prompt_list)
    if int(prefix_len) < 0:
        raise ValueError(f"prefix_len ({prefix_len}) must be >= 0")
    eff_prefix = int(prefix_len)
    if eff_prefix >= p_len:
        raise ValueError(f"prefix_len ({eff_prefix}) must be < len(prompt_ids) ({p_len})")
    if eff_prefix > 0:
        if cache is None:
            raise ValueError(f"prefix_len={eff_prefix} requires a populated cache (got cache=None)")
        cache_off = int(getattr(cache, "offset", -1))
        if cache_off != eff_prefix:
            raise ValueError(
                f"prefix_len={eff_prefix} does not match cache.offset={cache_off}"
            )

    cache = cache if cache is not None else model.make_cache()
    reserve_target = p_len + min(max(int(max_tokens), 0), 2048)
    for kv in getattr(cache, "kv", ()):
        if hasattr(kv, "reserve"):
            kv.reserve(reserve_target)

    ingested_gen_tokens: List[int] = []
    post_prefill_snap = None
    extra_checkpoints: List[Tuple[Any, Optional[Any]]] = []

    def _record_state() -> None:
        if cache_state_out is not None:
            cache_state_out["ingested_gen_tokens"] = list(ingested_gen_tokens)
            cache_state_out["post_prefill_snap"] = post_prefill_snap
            cache_state_out["post_prefill_ring_snap"] = None
            cache_state_out["extra_checkpoints"] = list(extra_checkpoints)

    t_p0 = time.perf_counter()
    seg_ends = _plan_prefill_segments(eff_prefix, p_len, checkpoint_offsets)
    total_uncached = p_len - eff_prefix
    last_reported = 0

    def _report_progress(done_abs: int) -> None:
        nonlocal last_reported
        if prefill_progress_cb is not None and done_abs > last_reported:
            last_reported = done_abs
            prefill_progress_cb(done_abs, total_uncached, time.perf_counter() - t_p0)

    cur_pos = eff_prefix
    logits = None
    for idx_seg, seg_end in enumerate(seg_ends):
        is_last = idx_seg == len(seg_ends) - 1
        seg_base = cur_pos - eff_prefix
        seg_cb = (
            (lambda done, _tot, _el, _b=seg_base: _report_progress(_b + done))
            if prefill_progress_cb is not None
            else None
        )
        chunk = pids[cur_pos:seg_end].reshape(1, -1)
        if is_last:
            logits = model(chunk, cache=cache, last_only=True, prefill_progress_cb=seg_cb)
        else:
            h_seg, _ = model.forward_hidden(
                chunk, cache=cache, capture_taps=False, last_only=True, prefill_progress_cb=seg_cb
            )
            mx.eval(h_seg, *cache.state)
            from coastline_mlx.qwen4.session import snapshot_qwen4_cache

            cp_snap = snapshot_qwen4_cache(cache)
            if persist_prefix_fn is not None:
                persist_prefix_fn(prompt_list[:seg_end], cp_snap)
            extra_checkpoints.append((cp_snap, None))
            if len(extra_checkpoints) > 2:
                extra_checkpoints[:] = [extra_checkpoints[0], extra_checkpoints[-1]]
            _report_progress(seg_end - eff_prefix)
        cur_pos = seg_end

    assert logits is not None
    tok = sample_inkling2_token(logits[0, -1], temp=temp, top_p=top_p, top_k=top_k, rng=sample_rng)
    mx.synchronize()
    _report_progress(total_uncached)
    if cache_state_out is not None:
        from coastline_mlx.qwen4.session import snapshot_qwen4_cache

        post_prefill_snap = snapshot_qwen4_cache(cache)
    p_sec = max(time.perf_counter() - t_p0, 1e-9)
    p_tps = max(p_len - eff_prefix, 1) / p_sec

    pending_nxt: Optional[mx.array] = None
    try:
        t_g0 = time.perf_counter()
        peak_gb = float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0
        yield Inkling2StreamStep(tok, p_len, 1, p_tps, 0.0, peak_gb, False)
        if tok in eos or max_tokens <= 1:
            return

        def _step_tok_arr(in_id_1x1: mx.array) -> mx.array:
            if temp <= 0.0:
                h1, _ = model.forward_hidden(in_id_1x1, cache=cache)
                idx1, _ = model.compute_greedy_argmax(h1)
                return idx1.astype(mx.int32).reshape(1, 1)
            logits1 = model(in_id_1x1, cache=cache, last_only=True)
            if can_use_sparse_topk(top_k, int(logits1.shape[-1])):
                return sample_sparse_topk_token_mx(
                    logits1[0, -1], temp=temp, top_p=top_p, top_k=top_k
                ).reshape(1, 1)
            probs1 = _filtered_probs(logits1[0, -1], temp=temp, top_p=top_p, top_k=top_k)
            return mx.random.categorical(mx.log(mx.maximum(probs1, 1e-30))).astype(mx.int32).reshape(1, 1)

        cur_arr = _step_tok_arr(mx.array([[tok]], dtype=mx.int32))
        ingested_gen_tokens.append(tok)
        mx.async_eval(cur_arr)

        gen = 1
        while gen < max_tokens:
            nxt_arr = None
            if gen + 1 < max_tokens:
                nxt_arr = _step_tok_arr(cur_arr)
                pending_nxt = nxt_arr
                mx.async_eval(nxt_arr)
            tok = int(cur_arr.item())
            if nxt_arr is not None:
                ingested_gen_tokens.append(tok)
            gen += 1
            g_sec = max(time.perf_counter() - t_g0, 1e-9)
            peak_gb = float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0
            yield Inkling2StreamStep(tok, p_len, gen, p_tps, (gen - 1) / g_sec, peak_gb, False)
            if tok in eos:
                break
            cur_arr = nxt_arr
            pending_nxt = None
    finally:
        if pending_nxt is not None:
            mx.eval(pending_nxt)
        if cache_state_out is not None:
            from coastline_mlx.qwen4.session import eval_qwen4_cache

            eval_qwen4_cache(cache)
        _record_state()


def speculative_stream_generate_inkling2(
    model: CoastlineInkling2Model,
    drafter: CoastlineInkling2Drafter,
    prompt_ids: Sequence[int] | mx.array,
    *,
    max_tokens: int = 128,
    k_draft: int = 5,
    temp: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    eos_token_ids: Optional[Set[int]] = None,
    adaptive_gate: bool = True,
    conf_stop_threshold: Optional[float] = None,
    conf_min_first: Optional[float] = None,
    conf_cum_threshold: Optional[float] = None,
    plain_cooldown_steps: Optional[int] = None,
    enable_rad1: bool = True,
    session_index: Optional[CrossRequestSessionIndex] = None,
    cache: Optional[CoastlineInkling2Cache] = None,
    draft_handle: Optional[Inkling2DraftCacheHandle] = None,
    prefix_len: int = 0,
    cache_state_out: Optional[Dict[str, Any]] = None,
    checkpoint_offsets: Optional[Sequence[int]] = None,
    persist_prefix_fn: Optional[Callable[[Sequence[int], Any], Any]] = None,
    prefill_progress_cb: Optional[Callable[[int, int, float], None]] = None,
    stats_out: Optional[Inkling2SpecStats] = None,
    seed: Optional[int] = None,
    verify_rng: Optional[Any] = None,
    rad1_controller: Optional[EmpiricalSpecController] = None,
) -> Generator[Inkling2StreamStep, None, None]:
    """Lossless 4-bit DSpark + RAD-1 speculative streaming generator with exact verification & HotSessionPool.

    - `temp == 0.0`: guaranteed 100% bit-identical token sequence vs `stream_generate_inkling2`.
    - `temp > 0.0`: exact target distribution via Leviathan/Chen rejection sampling (both DSpark
      proposals and RAD-1 point-mass lookup drafts).
    - RAD-1 multi-source drafting: checks stateful copy-cursor `StatefulPromptLookup` + server-wide
      `CrossRequestSessionIndex` first (zero draft latency, up to K=6 tokens), falling back to
      4-bit DSpark with pre-draft `EmpiricalSpecController` cost/reach scheduling (fixed+marginal
      draft cost `D(k) = D_fixed + k * D_marginal`, discarded-draft + rollback accounting) and
      plain B=1 bursts.
    - HotSessionPool & Warm Start: supports prefix reuse (`cache`, `draft_handle`, `prefix_len`),
      periodic / system-boundary checkpoints, and immediate SSD persistence via `persist_prefix_fn`.
    """
    if seed is not None:
        mx.random.seed(int(seed))
        if verify_rng is None:
            verify_rng = random.Random(int(seed))
    elif verify_rng is None:
        verify_rng = (
            random.Random(int(mx.random.randint(0, 0x7FFFFFFF).item()))
            if temp > 0.0
            else random.Random(0)
        )

    g13_spec = resolve_inkling_opt_flag("COASTLINE_INKLING_G13_SPEC")
    if conf_stop_threshold is None:
        conf_stop_threshold = 0.60 if g13_spec else 0.45
    if conf_min_first is None:
        conf_min_first = 0.65 if g13_spec else 0.30
    if conf_cum_threshold is None:
        conf_cum_threshold = 0.35 if g13_spec else 0.20
    if plain_cooldown_steps is None:
        plain_cooldown_steps = 4 if g13_spec else 2
    plain_cooldown_steps = max(0, int(plain_cooldown_steps))

    drafter.bind(model)
    eos = eos_token_ids or {model.config.eos_token_id}
    prompt_list = (
        [int(x) for x in prompt_ids.tolist()]
        if isinstance(prompt_ids, mx.array)
        else [int(x) for x in prompt_ids]
    )
    pids = mx.array(prompt_list, dtype=mx.int32)
    p_len = len(prompt_list)
    if int(prefix_len) < 0:
        raise ValueError(f"prefix_len ({prefix_len}) must be >= 0")
    eff_prefix = int(prefix_len)
    if eff_prefix >= p_len:
        raise ValueError(f"prefix_len ({eff_prefix}) must be < len(prompt_ids) ({p_len})")
    if eff_prefix > 0:
        if cache is None:
            raise ValueError(f"prefix_len={eff_prefix} requires a populated cache (got cache=None)")
        cache_off = int(getattr(cache, "offset", -1))
        if cache_off != eff_prefix:
            raise ValueError(
                f"prefix_len={eff_prefix} does not match cache.offset={cache_off}"
            )

    cache = cache if cache is not None else model.make_cache()
    reserve_target = p_len + min(max(int(max_tokens), 0), 2048)
    for kv in getattr(cache, "kv", ()):
        if hasattr(kv, "reserve"):
            kv.reserve(reserve_target)

    if draft_handle is None:
        draft_handle = Inkling2DraftCacheHandle(drafter.make_cache())
    if eff_prefix > draft_handle.seq_pos:
        draft_handle.advance_skipped_prefix(eff_prefix - draft_handle.seq_pos)
    d_cache = draft_handle.layers

    stats = stats_out if stats_out is not None else Inkling2SpecStats()
    stats.prompt_tokens = p_len
    stats.cached_prompt_tokens = eff_prefix

    ingested_gen_tokens: List[int] = []
    post_prefill_snap = None
    post_prefill_ring_snap = None
    extra_checkpoints: List[Tuple[Any, Optional[Any]]] = []

    def _flush_pending_taps(ptaps: Optional[mx.array]) -> Optional[mx.array]:
        if ptaps is not None and int(ptaps.shape[1]) > 0:
            draft_handle.last_tap = drafter.ingest_context_taps(ptaps, d_cache)
            draft_handle.materialize()
        return None

    # 1) Prompt prefill with tap capture [5, 23, 41, 48] + optional Warm Start checkpoints
    t_p0 = time.perf_counter()
    seg_ends = _plan_prefill_segments(eff_prefix, p_len, checkpoint_offsets)
    total_uncached = p_len - eff_prefix
    last_reported = 0

    def _report_progress(done_abs: int) -> None:
        nonlocal last_reported
        if prefill_progress_cb is not None and done_abs > last_reported:
            last_reported = done_abs
            prefill_progress_cb(done_abs, total_uncached, time.perf_counter() - t_p0)

    cur_pos = eff_prefix
    logits = None
    taps = None
    streamed_last = False
    for idx_seg, seg_end in enumerate(seg_ends):
        is_last = idx_seg == len(seg_ends) - 1
        seg_base = cur_pos - eff_prefix
        seg_cb = (
            (lambda done, _tot, _el, _b=seg_base: _report_progress(_b + done))
            if prefill_progress_cb is not None
            else None
        )
        seg_streamed = False

        def _on_chunk_taps(chunk_taps: mx.array) -> None:
            nonlocal seg_streamed
            seg_streamed = True
            _flush_pending_taps(chunk_taps)

        chunk = pids[cur_pos:seg_end].reshape(1, -1)
        if is_last:
            logits, seg_taps = model(
                chunk,
                cache=cache,
                last_only=True,
                capture_taps=True,
                prefill_progress_cb=seg_cb,
                tap_cb=_on_chunk_taps,
            )
            taps = seg_taps
            streamed_last = seg_streamed
        else:
            h_seg, seg_taps = model.forward_hidden(
                chunk,
                cache=cache,
                capture_taps=True,
                last_only=True,
                prefill_progress_cb=seg_cb,
                tap_cb=_on_chunk_taps,
            )
            from coastline_mlx.qwen4.session import snapshot_qwen4_cache

            mx.eval(h_seg, seg_taps, *cache.state)
            if not seg_streamed:
                _flush_pending_taps(seg_taps)
            cp_snap = snapshot_qwen4_cache(cache)
            cp_ring = draft_handle.snapshot()
            if persist_prefix_fn is not None:
                persist_prefix_fn(prompt_list[:seg_end], cp_snap)
            extra_checkpoints.append((cp_snap, cp_ring))
            if len(extra_checkpoints) > 2:
                extra_checkpoints[:] = [extra_checkpoints[0], extra_checkpoints[-1]]
            _report_progress(seg_end - eff_prefix)
        cur_pos = seg_end

    assert logits is not None and taps is not None
    tok = sample_inkling2_token(logits[0, -1], temp=temp, top_p=top_p, top_k=top_k, rng=verify_rng)
    mx.eval(taps)
    mx.synchronize()
    _report_progress(total_uncached)

    pending_taps: Optional[mx.array] = None if streamed_last else taps  # [4, T_ctx, 2304]
    if not streamed_last or draft_handle.last_tap is None:
        draft_handle.last_tap = mx.contiguous(taps[:, -1:, :])
    if cache_state_out is not None:
        from coastline_mlx.qwen4.session import snapshot_qwen4_cache

        if pending_taps is not None:
            pending_taps = _flush_pending_taps(pending_taps)
        post_prefill_snap = snapshot_qwen4_cache(cache)
        post_prefill_ring_snap = draft_handle.snapshot()

    stats.prompt_sec = max(time.perf_counter() - t_p0, 1e-9)

    t_g0 = time.perf_counter()
    pending_verify: Optional[Tuple[List[int], mx.array, int]] = None
    pending_plain_next: Optional[Tuple[mx.array, mx.array]] = None

    def _record_state() -> None:
        if cache_state_out is not None:
            cache_state_out["ingested_gen_tokens"] = list(ingested_gen_tokens)
            cache_state_out["post_prefill_snap"] = post_prefill_snap
            cache_state_out["post_prefill_ring_snap"] = post_prefill_ring_snap
            cache_state_out["extra_checkpoints"] = list(extra_checkpoints)

    # RAD-1 stateful lookup + empirical cost/reach controller (calibrated to Inkling2 G13S verify slope
    # and DSpark fixed+marginal draft cost `D(k) = D_fixed + k * D_marginal`).
    prompt_lookup = StatefulPromptLookup(min_ngram=2, max_ngram=4) if enable_rad1 else None
    rad1_ctrl = (
        rad1_controller
        if (enable_rad1 and rad1_controller is not None)
        else (
            EmpiricalSpecController(
                prior_width_ratios={2: 1.35, 3: 1.55, 4: 1.75, 5: 1.95, 6: 2.15, 7: 2.35},
                prior_slope=0.20,
                prior_neural_draft_ratio=0.32,
                prior_neural_draft_fixed_ratio=0.20,
                prior_neural_draft_marginal_ratio=0.025,
                neural_prior_accept=0.78,
                lookup_prior_accept=0.84,
                max_pause_steps=6,
                min_gain_margin=1.02,
            )
            if enable_rad1
            else None
        )
    )
    consec_low_conf = 0
    context_tokens: List[int] = list(prompt_list) + [int(tok)]

    def _append_taps(new_taps: mx.array) -> None:
        nonlocal pending_taps
        draft_handle.last_tap = mx.contiguous(new_taps[:, -1:, :])
        if pending_taps is None:
            pending_taps = new_taps
        else:
            pending_taps = mx.concatenate([pending_taps, new_taps], axis=1)
        if int(pending_taps.shape[1]) >= 128:
            pending_taps = _flush_pending_taps(pending_taps)

    try:
        peak_gb = float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0
        stats.generation_tokens = 1
        yield Inkling2StreamStep(tok, p_len, 1, stats.prompt_tps, 0.0, peak_gb, False)
        if tok in eos or max_tokens <= 1:
            stats.generation_sec = max(time.perf_counter() - t_g0, 1e-9)
            return

        gen = 1

        def _run_plain_step_arr(in_id_1x1: mx.array) -> Tuple[mx.array, mx.array]:
            if temp <= 0.0:
                h_1, taps_1 = model.forward_hidden(in_id_1x1, cache=cache, capture_taps=True)
                idx_1, _ = model.compute_greedy_argmax(h_1)
                return idx_1.astype(mx.int32).reshape(1, 1), taps_1
            logits_1, taps_1 = model(in_id_1x1, cache=cache, last_only=True, capture_taps=True)
            if can_use_sparse_topk(top_k, int(logits_1.shape[-1])):
                tid_1 = sample_sparse_topk_token_mx(
                    logits_1[0, -1], temp=temp, top_p=top_p, top_k=top_k
                ).reshape(1, 1)
                return tid_1, taps_1
            probs_1 = _filtered_probs(logits_1[0, -1], temp=temp, top_p=top_p, top_k=top_k)
            tid_1 = mx.random.categorical(mx.log(mx.maximum(probs_1, 1e-30))).astype(mx.int32).reshape(1, 1)
            return tid_1, taps_1

        def _run_plain_burst(start_tok: int, n_steps: int, base_taps: Optional[mx.array]):
            """Run `n_steps` consecutive plain B=1 steps (double-buffered on G13, sequential otherwise).

            Guarantees every completed tap chunk (and any in-flight lookahead tap on early close/EOS)
            is flushed to `pending_taps` in strict chronological order exactly once via `try ... finally`,
            and excludes consumer suspension time inside `yield` from `rad1_ctrl` GPU timing.
            """
            nonlocal gen, tok, pending_taps, pending_plain_next
            if n_steps <= 0:
                return
            if base_taps is not None and base_taps is pending_taps:
                pending_taps = None
            tap_chunks: List[mx.array] = [] if base_taps is None else [base_taps]
            flushed_count = 0
            done_steps = 0
            gpu_sec = 0.0
            t_seg = time.perf_counter()

            def _flush_local_taps() -> None:
                nonlocal flushed_count
                if flushed_count < len(tap_chunks):
                    new_slice = tap_chunks[flushed_count:]
                    flushed_count = len(tap_chunks)
                    merged = mx.concatenate(new_slice, axis=1) if len(new_slice) > 1 else new_slice[0]
                    _append_taps(merged)

            try:
                if g13_spec and n_steps > 1:
                    cur_id, cur_taps = _run_plain_step_arr(mx.array([[start_tok]], dtype=mx.int32))
                    ingested_gen_tokens.append(int(start_tok))
                    mx.async_eval(cur_id, cur_taps)
                    for s_idx in range(n_steps):
                        nxt_id = nxt_taps = None
                        if s_idx + 1 < n_steps:
                            nxt_id, nxt_taps = _run_plain_step_arr(cur_id)
                            pending_plain_next = (nxt_id, nxt_taps)
                            mx.async_eval(nxt_id, nxt_taps)
                        tok = int(cur_id.item())
                        if nxt_id is not None:
                            ingested_gen_tokens.append(tok)
                        context_tokens.append(tok)
                        tap_chunks.append(cur_taps)
                        stats.plain_steps += 1
                        done_steps += 1
                        gen += 1
                        stats.generation_tokens = gen
                        stats.generation_sec = max(time.perf_counter() - t_g0, 1e-9)
                        peak_gb_b = float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0
                        gpu_sec += time.perf_counter() - t_seg
                        yield Inkling2StreamStep(
                            tok, p_len, gen, stats.prompt_tps, (gen - 1) / stats.generation_sec, peak_gb_b, False
                        )
                        t_seg = time.perf_counter()
                        if tok in eos:
                            if nxt_id is not None and nxt_taps is not None:
                                mx.eval(nxt_id, nxt_taps)
                                tap_chunks.append(nxt_taps)
                                pending_plain_next = None
                            break
                        cur_id, cur_taps = nxt_id, nxt_taps  # type: ignore[assignment]
                        pending_plain_next = None
                else:
                    cur_tok = start_tok
                    for _ in range(n_steps):
                        cur_id, cur_taps = _run_plain_step_arr(mx.array([[cur_tok]], dtype=mx.int32))
                        ingested_gen_tokens.append(int(cur_tok))
                        mx.eval(cur_id, cur_taps)
                        tok = int(cur_id.item())
                        cur_tok = tok
                        context_tokens.append(tok)
                        tap_chunks.append(cur_taps)
                        stats.plain_steps += 1
                        done_steps += 1
                        gen += 1
                        stats.generation_tokens = gen
                        stats.generation_sec = max(time.perf_counter() - t_g0, 1e-9)
                        peak_gb_b = float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0
                        gpu_sec += time.perf_counter() - t_seg
                        yield Inkling2StreamStep(
                            tok, p_len, gen, stats.prompt_tps, (gen - 1) / stats.generation_sec, peak_gb_b, False
                        )
                        t_seg = time.perf_counter()
                        if tok in eos:
                            break
            finally:
                if pending_plain_next is not None:
                    mx.eval(pending_plain_next[0], pending_plain_next[1])
                    tap_chunks.append(pending_plain_next[1])
                    pending_plain_next = None
                _flush_local_taps()
                if done_steps > 0 and rad1_ctrl is not None and gpu_sec > 0.0:
                    rad1_ctrl.record_plain_step(gpu_sec / done_steps)

        while gen < max_tokens:
            rem = max_tokens - gen
            if rem <= 1:
                yield from _run_plain_burst(tok, 1, pending_taps)
                break

            # Cap drafts at min(BLOCK_SIZE - 2, 6) so verify batch B = K + 1 <= 7 stays inside
            # the bit-exact rollback-capable small-B decode path (`1 <= B <= 7`).
            max_verify_k = min(rem - 1, drafter.BLOCK_SIZE - 2, 6)
            k_cur = min(int(k_draft), max_verify_k)

            draft_source = "neural"
            draft_toks: List[int] = []
            draft_probs: Optional[List[Any]] = None
            draft_elapsed = 0.0
            k_draft_use = k_cur
            neural_k = 0
            chained_k = 0

            # 2a) RAD-1: Check zero-cost StatefulPromptLookup + CrossRequestSessionIndex FIRST!
            if enable_rad1 and prompt_lookup is not None and rad1_ctrl is not None:
                rad1_ctrl.judge_shadow_proposals(context_tokens)
                lk_draft, continuing = propose_free_lookup(
                    prompt_lookup,
                    session_index,
                    context_tokens,
                    max_verify_k,
                    fresh_min_ngram=4,
                )
                use_lk, k_lk = rad1_ctrl.should_prefer_lookup(
                    lk_draft,
                    continuing_copy=continuing,
                    max_lookup_k=max_verify_k,
                    max_neural_k=k_cur,
                    min_fresh_len=4,
                )
                if use_lk and k_lk > 0:
                    draft_source = "lookup"
                    draft_toks = lk_draft[:k_lk]

            # 2b) Otherwise consult EmpiricalSpecController BEFORE launching DSpark `draft_round()`!
            if draft_source == "neural":
                if enable_rad1 and adaptive_gate and rad1_ctrl is not None:
                    if rad1_ctrl.should_pause_neural():
                        yield from _run_plain_burst(tok, 1, pending_taps)
                        if tok in eos:
                            break
                        continue
                    reprobing = rad1_ctrl.consume_reprobe()
                    k_opt, _ = rad1_ctrl.choose_optimal_k(
                        "neural",
                        k_cur,
                        min_k=1,
                        allow_pause=(not reprobing),
                    )
                    if k_opt <= 0:
                        stats.pre_draft_skips += 1
                        rad1_ctrl.trigger_neural_pause()
                        n_burst = min(max(1, int(plain_cooldown_steps)), rem)
                        yield from _run_plain_burst(tok, n_burst, pending_taps)
                        if tok in eos:
                            break
                        continue
                    k_draft_use = k_opt

                t_d0 = time.perf_counter()
                draft_toks, draft_confs, draft_probs = drafter.draft_round(
                    tok,
                    pending_taps,
                    d_cache,
                    last_tap=draft_handle.last_tap,
                    k_draft=k_draft_use,
                    temp=temp,
                    top_p=top_p,
                    top_k=top_k,
                )
                draft_elapsed = time.perf_counter() - t_d0
                stats.draft_sec += draft_elapsed
                pending_taps = None

                if adaptive_gate:
                    if draft_confs[0] < conf_min_first:
                        stats.discarded_draft_rounds += 1
                        stats.discarded_draft_sec += draft_elapsed
                        if rad1_ctrl is not None:
                            rad1_ctrl.record_discarded_draft(
                                draft_elapsed, source="neural", drafted=k_draft_use
                            )
                        consec_low_conf += 1
                        extra_cool = min(consec_low_conf - 1, 2) * 3 if enable_rad1 else 0
                        n_burst = min(1 + int(plain_cooldown_steps) + extra_cool, rem)
                        yield from _run_plain_burst(tok, n_burst, None)
                        if tok in eos:
                            break
                        continue
                    consec_low_conf = 0
                    k_eff = 1
                    cum_p = draft_confs[0]
                    for j in range(1, len(draft_toks)):
                        cum_p *= draft_confs[j]
                        if draft_confs[j] >= conf_stop_threshold and cum_p >= conf_cum_threshold:
                            k_eff = j + 1
                        else:
                            break
                    draft_toks = draft_toks[:k_eff]
                    if draft_probs is not None:
                        draft_probs = draft_probs[:k_eff]

                neural_k = len(draft_toks)
                # 2c) Neural + N-Gram Hybrid Tail Chaining: default OFF on MoE Inkling (M1 Pro A/B
                # showed MoE verify cost scales linearly with active experts, regressing -17.5% on
                # low-acceptance tails; opt-in via explicit `COASTLINE_RAD1_CHAIN=1` / `COASTLINE_INKLING_RAD1_CHAIN=1`).
                import os as _os
                _inkling_chain_raw = _os.environ.get(
                    "COASTLINE_INKLING_RAD1_CHAIN",
                    _os.environ.get("COASTLINE_RAD1_CHAIN", "0"),
                ).strip().lower()
                _inkling_chain_on = _inkling_chain_raw in ("1", "true", "yes", "on")
                if (
                    enable_rad1
                    and _inkling_chain_on
                    and neural_k > 0
                    and neural_k < max_verify_k
                    and (prompt_lookup is not None or session_index is not None)
                ):
                    extra_toks, _chain_src = propose_chain_suffix(
                        context_tokens,
                        draft_toks,
                        prompt_lookup=prompt_lookup,
                        session_index=session_index,
                        max_extra=max_verify_k - neural_k,
                        min_ngram=3,
                    )
                    if extra_toks:
                        draft_toks = draft_toks + extra_toks
                        chained_k = len(extra_toks)
                        if draft_probs is not None:
                            draft_probs = list(draft_probs) + [None] * chained_k

            k_eff = len(draft_toks)
            ver_ids = [tok, *draft_toks]
            b_ver = len(ver_ids)  # K_eff + 1 <= 7

            # 3) Multi-row deduplicated Small-B target verify with O(1) rollback snapshot
            t_v0 = time.perf_counter()
            cache.begin_verify_snapshot(b_ver)
            use_sparse_ver = False
            tk_idx = tk_probs = None
            ver_logits_2d = None
            if temp <= 0.0:
                h_ver, ver_taps = model.forward_hidden(
                    mx.array([ver_ids], dtype=mx.int32), cache=cache, capture_taps=True,
                )
                tgt_idx_mx, _ = model.compute_greedy_argmax(h_ver)
                mx.eval(tgt_idx_mx, ver_taps)
                ver_elapsed = time.perf_counter() - t_v0
                stats.verify_sec += ver_elapsed
            else:
                ver_logits, ver_taps = model(
                    mx.array([ver_ids], dtype=mx.int32), cache=cache, last_only=False, capture_taps=True,
                )
                ver_logits_2d = ver_logits[0]  # [B_ver, 200058]
                use_sparse_ver = can_use_sparse_topk(top_k, int(ver_logits_2d.shape[-1])) and (
                    draft_source == "lookup"
                    or (
                        draft_probs is not None
                        and (
                            len(draft_probs) == 0
                            or draft_probs[0] is None
                            or isinstance(draft_probs[0], dict)
                        )
                    )
                )
                if use_sparse_ver:
                    tk_idx, tk_probs = extract_sparse_topk_rows(
                        ver_logits_2d, temp=temp, top_k=top_k
                    )
                    mx.eval(tk_idx, tk_probs, ver_taps)
                else:
                    mx.eval(ver_logits_2d, ver_taps)
                ver_elapsed = time.perf_counter() - t_v0
                stats.verify_sec += ver_elapsed

            # 4) Exact verification (bit-identical greedy or Leviathan/Chen rejection sampling)
            n_acc = 0
            bonus_tok = 0
            if temp <= 0.0:
                tgt_argmax = [int(x) for x in tgt_idx_mx.tolist()]
                for j in range(k_eff):
                    if tgt_argmax[j] == draft_toks[j]:
                        n_acc += 1
                    else:
                        bonus_tok = tgt_argmax[j]
                        break
                else:
                    bonus_tok = tgt_argmax[k_eff]
            elif use_sparse_ver:
                assert tk_idx is not None and tk_probs is not None
                idx_rows = tk_idx.tolist()
                prob_rows = tk_probs.tolist()
                target_dists = [
                    sparse_dist_from_topk_row(idx_rows[r], prob_rows[r], top_p=top_p)
                    for r in range(b_ver)
                ]
                n_acc, bonus_tok = verify_draft_dists_sampled_sparse(
                    draft_toks,
                    target_dists,
                    draft_dists=(None if draft_source == "lookup" else draft_probs),
                    rng=verify_rng,
                )
            elif draft_source == "lookup":
                assert ver_logits_2d is not None
                p_rows = [
                    _filtered_probs(ver_logits_2d[j], temp=temp, top_p=top_p, top_k=top_k)
                    for j in range(b_ver)
                ]
                mx.eval(*p_rows)
                n_acc, bonus_tok = verify_point_mass_drafts_sampled(draft_toks, p_rows, rng=verify_rng)
            else:
                assert ver_logits_2d is not None and draft_probs is not None
                for j in range(k_eff):
                    p_j = _filtered_probs(ver_logits_2d[j], temp=temp, top_p=top_p, top_k=top_k)
                    q_j = draft_probs[j]
                    d_tok = draft_toks[j]
                    if q_j is None:
                        # Chained N-gram tail position: exact point-mass rule (`q = e_d`)
                        pv = float(p_j[d_tok].item())
                        if pv > 0.0 and verify_rng.random() < pv:
                            n_acc += 1
                        else:
                            p_np = np.asarray(p_j, dtype=np.float64).copy()
                            p_np[d_tok] = 0.0
                            total = float(p_np.sum())
                            if total <= 1e-12:
                                bonus_tok = d_tok
                            else:
                                u = verify_rng.random() * total
                                cdf = np.cumsum(p_np)
                                bonus_tok = min(
                                    int(np.searchsorted(cdf, u, side="right")),
                                    int(p_np.shape[0]) - 1,
                                )
                            break
                    else:
                        pv = float(p_j[d_tok].item())
                        qv = max(float(q_j[d_tok].item()), 1e-12)
                        if verify_rng.random() < min(1.0, pv / qv):
                            n_acc += 1
                        else:
                            res = mx.maximum(p_j - q_j, 0.0)
                            res_sum = float(mx.sum(res).item())
                            if res_sum > 1e-12:
                                res = res / res_sum
                                bonus_tok = int(mx.random.categorical(mx.log(mx.maximum(res, 1e-30))).item())
                            else:
                                bonus_tok = int(mx.random.categorical(mx.log(mx.maximum(p_j, 1e-30))).item())
                            break
                else:
                    p_last = _filtered_probs(ver_logits_2d[k_eff], temp=temp, top_p=top_p, top_k=top_k)
                    bonus_tok = int(mx.random.categorical(mx.log(mx.maximum(p_last, 1e-30))).item())

            if rad1_ctrl is not None:
                rad1_ctrl.record_verify_step(
                    width=b_ver,
                    verify_sec=ver_elapsed,
                    source=draft_source,
                    drafted=(neural_k if draft_source == "neural" else k_eff),
                    accepted=(min(n_acc, neural_k) if draft_source == "neural" else n_acc),
                    draft_sec=draft_elapsed,
                    draft_k=(k_draft_use if draft_source == "neural" else k_eff),
                )
                if (
                    draft_source == "neural"
                    and n_acc == 0
                    and rad1_ctrl.reach["neural"].consecutive_zeros >= 2
                ):
                    k_opt, _ = rad1_ctrl.choose_optimal_k("neural", k_cur, allow_pause=True)
                    if k_opt == 0:
                        rad1_ctrl.trigger_neural_pause()

            stats.spec_rounds += 1
            stats.total_drafted += k_eff
            stats.total_accepted += n_acc
            if draft_source == "lookup":
                stats.lookup_rounds += 1
                stats.lookup_drafted += k_eff
                stats.lookup_accepted += n_acc
            elif chained_k > 0:
                stats.chained_rounds += 1
                stats.chained_drafted += chained_k
                stats.chained_accepted += max(0, n_acc - neural_k)

            # Yield accepted drafts + bonus token BEFORE committing rollback so mid-block EOS
            # or generator close commits ONLY `keep = emitted_drafts + 1` tokens!
            emitted = [*draft_toks[:n_acc], bonus_tok]
            emitted_drafts = 0
            pending_verify = (ver_ids, ver_taps, 0)
            hit_eos = False
            for idx_e, etok in enumerate(emitted):
                if gen >= max_tokens:
                    break
                gen += 1
                context_tokens.append(int(etok))
                stats.generation_tokens = gen
                stats.generation_sec = max(time.perf_counter() - t_g0, 1e-9)
                peak_gb = float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0
                yield Inkling2StreamStep(
                    etok, p_len, gen, stats.prompt_tps, (gen - 1) / stats.generation_sec, peak_gb, idx_e < n_acc
                )
                if etok in eos:
                    hit_eos = True
                    break
                if idx_e < n_acc:
                    emitted_drafts += 1
                    pending_verify = (ver_ids, ver_taps, emitted_drafts)

            # 5) O(1) KV & conv rollback to `n_keep = emitted_drafts + 1`
            n_keep = emitted_drafts + 1
            t_r0 = time.perf_counter()
            cache.commit_verify(n_keep)
            ingested_gen_tokens.extend(ver_ids[:n_keep])
            _append_taps(ver_taps[:, :n_keep, :])
            pending_verify = None
            rb_elapsed = time.perf_counter() - t_r0
            stats.rollback_sec += rb_elapsed
            if rad1_ctrl is not None:
                rad1_ctrl.record_rollback(rb_elapsed)

            tok = bonus_tok
            if hit_eos:
                break
    finally:
        if pending_verify is not None:
            v_ids, v_taps, e_drafts = pending_verify
            n_keep = e_drafts + 1
            cache.commit_verify(n_keep)
            ingested_gen_tokens.extend(v_ids[:n_keep])
            _append_taps(v_taps[:, :n_keep, :])
            pending_verify = None
        if pending_plain_next is not None:
            mx.eval(pending_plain_next[0], pending_plain_next[1])
            _append_taps(pending_plain_next[1])
            pending_plain_next = None
        if cache_state_out is not None:
            pending_taps = _flush_pending_taps(pending_taps)
            from coastline_mlx.qwen4.session import eval_qwen4_cache

            eval_qwen4_cache(cache)
        stats.active_memory_gb = float(mx.get_active_memory()) / 1e9 if hasattr(mx, "get_active_memory") else 0.0
        stats.peak_memory_gb = float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0
        _record_state()


__all__ = [
    "CoastlineInkling2Drafter",
    "Inkling2DraftCacheHandle",
    "Inkling2DraftCacheSnapshot",
    "Inkling2SpecStats",
    "Inkling2StreamStep",
    "load_coastline_inkling2_drafter",
    "sample_inkling2_token",
    "speculative_stream_generate_inkling2",
    "stream_generate_inkling2",
]
