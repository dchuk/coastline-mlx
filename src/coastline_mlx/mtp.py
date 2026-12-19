"""Native Qwen3.8-27B Multi-Token Prediction (MTP-4bit) Drafter & Lossless Speculative Decoding.

Loads `mlx-community/Qwen3.8-27B-MTP-4bit` (`model_type: qwen3_5_mtp`, MLX affine 4-bit,
group_size=64, ~258 MB) and pairs it directly with `CoastlineQwen38Model` (`Coastline-Qwen3.8-27B-1.77bit`)
using exact O(1) Gated DeltaNet state-snapshot rollback and zero-spill Quarter-Tile Small-B
target verification.

Verified `qwen3_5_mtp` forward contract (audited empirically against `Coastline-Qwen3.8-27B-1.77bit`):
  - Hidden tap point: post-final-`RMSNorm` (`CoastlineQwen38Model.forward_hidden` output).
  - Norm convention: all 7 MTP RMSNorm weights in `Qwen3.8-27B-MTP-4bit` already have `+1.0`
    folded in (standard `nn.RMSNorm`, NOT `1 + w`).
  - `fc` input concatenation order: `[pre_fc_norm_embedding(emb), pre_fc_norm_hidden(hidden)]`.
  - Final MTP norm (`self.norm`) wraps the decoder layer output before `target.lm_head` AND
    feeds into subsequent multi-step draft iterations (`k = 1..K-1`).
  - Shared `embed_tokens` and `lm_head`: supplied at runtime by `CoastlineQwen38Model`.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence, Set, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache

from coastline_mlx.kernels.gemv import shortlist_argmax_and_confidence
from coastline_mlx.kernels.parallel_argmax import parallel_argmax
from coastline_mlx.model import (
    CoastlineQwen38Model,
    rollback_hybrid_cache,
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
    sample_sparse_dist,
    sample_sparse_topk_token_mx,
    sparse_dist_from_topk_row,
    verify_draft_dists_sampled_sparse,
)

# Qwen3.8-27B (248,320 vocab -> 15,520 tiles) mandatory special/EOS/think tiles:
#   tile 15502: 248032..248047 (<|endoftext|>=248044, <|im_start|>=248045, <|im_end|>=248046)
#   tile 15503: 248048..248063 (pad/vision/fim control tokens)
#   tile 15504: 248064..248079 (<think>=248068, </think>=248069)
DEFAULT_MANDATORY_SPECIAL_TILES: Tuple[int, ...] = (15502, 15503, 15504)


def build_draft_shortlist_tiles(
    prompt_ids: Sequence[int] | mx.array,
    vocab_size: int,
    *,
    base_size: int = 32768,
    extra_special_ids: Optional[Sequence[int] | Set[int]] = None,
    extra_token_ids: Optional[Sequence[int] | Set[int]] = None,
) -> mx.array:
    """Build sorted unique `uint32[M_active]` 16-row tile IDs for zero-RAM draft shortlist.

    Combines:
      1. Base frequent BPE tiles `0 .. min(base_size, vocab_size) // 16 - 1`,
      2. Mandatory special/EOS tiles (`[15502, 15503, 15504]` for Qwen3.8 + `extra_special_ids`),
      3. Prompt-local and optional rolling emitted token tiles (`tid // 16`).
    Runs on CPU in `< 10 us` and allocates `< 16 KB` on GPU (`0 MB` extra weight RAM).
    """
    max_tiles = int(vocab_size) // 16
    if max_tiles <= 0:
        raise ValueError(f"vocab_size must be >= 16, got {vocab_size}")
    n_base = min(max(int(base_size) // 16, 1), max_tiles)

    extra_tiles: Set[int] = set()
    for st in DEFAULT_MANDATORY_SPECIAL_TILES:
        if n_base <= st < max_tiles:
            extra_tiles.add(st)

    if extra_special_ids is not None:
        for tid in extra_special_ids:
            mt = int(tid) // 16
            if n_base <= mt < max_tiles:
                extra_tiles.add(mt)

    if isinstance(prompt_ids, mx.array):
        p_list: Sequence[int] = prompt_ids.reshape(-1).tolist()
    else:
        p_list = prompt_ids
    for tid in p_list:
        mt = int(tid) // 16
        if n_base <= mt < max_tiles:
            extra_tiles.add(mt)

    if extra_token_ids is not None:
        for tid in extra_token_ids:
            mt = int(tid) // 16
            if n_base <= mt < max_tiles:
                extra_tiles.add(mt)

    tile_list = list(range(n_base))
    if extra_tiles:
        tile_list.extend(sorted(extra_tiles))
    return mx.array(tile_list, dtype=mx.uint32)


def shortlist_tiles_to_row_ids(tile_ids: mx.array) -> mx.array:
    """Expand sorted unique `uint32[M_active]` tile IDs to `uint32[M_active * 16]` vocab row IDs."""
    tids = tile_ids.reshape(-1).astype(mx.uint32)
    offsets = mx.arange(16, dtype=mx.uint32)
    return (tids[:, None] * mx.array(16, dtype=mx.uint32) + offsets[None, :]).reshape(-1)


def exact_shortlist_rejection_step(
    p_target: mx.array,
    q_shortlist: mx.array,
    shortlist_row_ids: mx.array,
    draft_token: int,
    draft_slot_idx: int,
    u: float,
) -> Tuple[bool, Optional[mx.array]]:
    """Exact Leviathan/Chen rejection step for draft shortlist (`q(x) = 0` outside shortlist).

    Returns `(accepted, residual_probs)`. When rejected, `residual_probs` is the normalized
    full-vocabulary residual distribution `(p_target - q_full)_+ / Z` over all `V` tokens,
    guaranteeing exact marginal `P(X = x) = p_target(x)` even for out-of-shortlist tokens.
    """
    pt_d = float(p_target[int(draft_token)].item())
    pd_d = float(q_shortlist[int(draft_slot_idx)].item())
    accept_prob = min(1.0, pt_d / max(pd_d, 1e-30))
    if float(u) < accept_prob:
        return True, None

    q_full = mx.zeros(p_target.shape, dtype=mx.float32)
    q_full[shortlist_row_ids] = q_shortlist.astype(mx.float32)
    residual = mx.maximum(p_target.astype(mx.float32) - q_full, 0.0)
    res_sum = float(mx.sum(residual).item())
    if res_sum > 1e-12:
        return False, residual / res_sum
    return False, p_target.astype(mx.float32)


# ==============================================================================
# 1. Sampling & Exact Rejection Sampling Helpers
# ==============================================================================


def _apply_presence_penalty(
    logits_1d: mx.array,
    seen_tokens: Optional[Set[int]],
    presence_penalty: float,
) -> mx.array:
    """Apply OpenAI presence_penalty (`logits[t] -= presence_penalty` for generated tokens `t`)."""
    if presence_penalty == 0.0 or not seen_tokens:
        return logits_1d
    v = int(logits_1d.shape[-1])
    valid = [int(t) for t in seen_tokens if 0 <= int(t) < v]
    if not valid:
        return logits_1d
    out = logits_1d.astype(mx.float32)
    idx = mx.array(valid, dtype=mx.int32)
    return out.at[idx].add(-float(presence_penalty))


def _compute_filtered_probs(
    logits_1d: mx.array,
    *,
    temp: float,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 0.0,
    seen_tokens: Optional[Set[int]] = None,
) -> mx.array:
    """Compute exact FP32 probability vector after presence_penalty, temperature, top-k, and top-p filtering."""
    penalized = _apply_presence_penalty(logits_1d, seen_tokens, presence_penalty)
    scaled = penalized.astype(mx.float32) / float(temp)
    vocab_size = int(scaled.shape[-1])

    if top_k > 0 and top_k < vocab_size:
        kth_vals = mx.topk(scaled, k=top_k)
        min_k = mx.min(kth_vals)
        scaled = mx.where(scaled >= min_k, scaled, mx.array(-float("inf"), dtype=mx.float32))

    probs = mx.softmax(scaled, axis=-1)

    if 0.0 < top_p < 1.0:
        sorted_idx = mx.argsort(probs)
        sorted_probs = probs[sorted_idx]
        cum_probs = mx.cumsum(sorted_probs, axis=-1)
        keep_sorted = cum_probs > (1.0 - float(top_p))
        keep_sorted = mx.concatenate([keep_sorted[:-1], mx.array([True])])
        filtered_sorted = mx.where(keep_sorted, sorted_probs, 0.0)
        # Scatter back to original vocabulary positions via inverse permutation
        inv_idx = mx.argsort(sorted_idx)
        probs = filtered_sorted[inv_idx]
        probs = probs / mx.maximum(mx.sum(probs), mx.array(1e-30, dtype=mx.float32))

    return probs


def _sample_from_probs(probs: mx.array) -> int:
    log_p = mx.log(mx.maximum(probs, mx.array(1e-30, dtype=mx.float32)))
    tok = mx.random.categorical(log_p)
    mx.eval(tok)
    return int(tok.item())


# ==============================================================================
# 2. Native Qwen3.8-27B MTP-4bit Drafter Module (`qwen3_5_mtp`)
# ==============================================================================


class _MTPAttention(nn.Module):
    """Single full gated-attention block matching `layers.0.self_attn` of `qwen3_5_mtp`."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rotary_dim: int,
        rope_theta: float,
        rms_norm_eps: float,
        *,
        quant_bits: Optional[int] = 4,
        quant_group_size: int = 64,
        quant_mode: str = "affine",
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.rotary_dim = int(rotary_dim)
        self.rope_theta = float(rope_theta)
        self.scale = self.head_dim ** -0.5

        def _lin(in_dim: int, out_dim: int) -> nn.Module:
            if quant_bits is not None:
                return nn.QuantizedLinear(
                    in_dim,
                    out_dim,
                    bias=False,
                    group_size=quant_group_size,
                    bits=quant_bits,
                    mode=quant_mode,
                )
            return nn.Linear(in_dim, out_dim, bias=False)

        self.q_proj = _lin(self.hidden_size, self.num_heads * self.head_dim * 2)
        self.k_proj = _lin(self.hidden_size, self.num_kv_heads * self.head_dim)
        self.v_proj = _lin(self.hidden_size, self.num_kv_heads * self.head_dim)
        self.o_proj = _lin(self.num_heads * self.head_dim, self.hidden_size)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=rms_norm_eps)

    def __call__(self, x: mx.array, cache: Optional[KVCache] = None) -> mx.array:
        B, L, _ = x.shape
        q_out = self.q_proj(x)
        queries, gate = mx.split(
            q_out.reshape(B, L, self.num_heads, self.head_dim * 2),
            2,
            axis=-1,
        )
        gate = gate.reshape(B, L, self.num_heads * self.head_dim)
        keys = self.k_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim)
        values = self.v_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim)

        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys).transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        offset = cache.offset if cache is not None else 0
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

        mask = "causal" if L > 1 else None
        attn = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )
        attn = attn.transpose(0, 2, 1, 3).reshape(B, L, self.num_heads * self.head_dim)
        attn = attn * mx.sigmoid(gate)
        return self.o_proj(attn)


class _MTPMLP(nn.Module):
    """Single SwiGLU MLP block matching `layers.0.mlp` of `qwen3_5_mtp`."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        quant_bits: Optional[int] = 4,
        quant_group_size: int = 64,
        quant_mode: str = "affine",
    ) -> None:
        super().__init__()

        def _lin(in_dim: int, out_dim: int) -> nn.Module:
            if quant_bits is not None:
                return nn.QuantizedLinear(
                    in_dim,
                    out_dim,
                    bias=False,
                    group_size=quant_group_size,
                    bits=quant_bits,
                    mode=quant_mode,
                )
            return nn.Linear(in_dim, out_dim, bias=False)

        self.gate_proj = _lin(hidden_size, intermediate_size)
        self.up_proj = _lin(hidden_size, intermediate_size)
        self.down_proj = _lin(intermediate_size, hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _MTPDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rotary_dim: int,
        rope_theta: float,
        rms_norm_eps: float,
        *,
        quant_bits: Optional[int] = 4,
        quant_group_size: int = 64,
        quant_mode: str = "affine",
    ) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)
        self.self_attn = _MTPAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            rope_theta=rope_theta,
            rms_norm_eps=rms_norm_eps,
            quant_bits=quant_bits,
            quant_group_size=quant_group_size,
            quant_mode=quant_mode,
        )
        self.mlp = _MTPMLP(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            quant_bits=quant_bits,
            quant_group_size=quant_group_size,
            quant_mode=quant_mode,
        )

    def __call__(self, x: mx.array, cache: Optional[KVCache] = None) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), cache=cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class CoastlineMTPDrafter(nn.Module):
    """Native `Qwen3.8-27B` Multi-Token Prediction (`qwen3_5_mtp`) 4-bit drafter.

    Shares `embed_tokens` and `lm_head` with `CoastlineQwen38Model` at runtime.
    Total parameter footprint in MLX 4-bit: `~258 MB`.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        tc = config.get("text_config", config)
        qcfg = config.get("quantization") or config.get("quantization_config")

        self.hidden_size = int(tc["hidden_size"])
        self.intermediate_size = int(tc["intermediate_size"])
        self.num_heads = int(tc["num_attention_heads"])
        self.num_kv_heads = int(tc["num_key_value_heads"])
        self.head_dim = int(tc["head_dim"])
        rope_p = tc.get("rope_parameters") or {}
        partial_rotary = float(
            rope_p.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))
        )
        self.rotary_dim = int(round(self.head_dim * partial_rotary))
        self.rope_theta = float(rope_p.get("rope_theta", tc.get("rope_theta", 10_000_000.0)))
        self.rms_norm_eps = float(tc.get("rms_norm_eps", 1e-6))
        self.num_mtp_layers = int(tc.get("mtp_num_hidden_layers", 1))
        self.default_block_size = int(config.get("block_size", 3))

        quant_bits = int(qcfg["bits"]) if qcfg is not None else None
        quant_gs = int(qcfg.get("group_size", 64)) if qcfg is not None else 64
        quant_mode = str(qcfg.get("mode", "affine")) if qcfg is not None else "affine"

        self.pre_fc_norm_embedding = nn.RMSNorm(self.hidden_size, eps=self.rms_norm_eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(self.hidden_size, eps=self.rms_norm_eps)
        if quant_bits is not None:
            self.fc: nn.Module = nn.QuantizedLinear(
                self.hidden_size * 2,
                self.hidden_size,
                bias=False,
                group_size=quant_gs,
                bits=quant_bits,
                mode=quant_mode,
            )
        else:
            self.fc = nn.Linear(self.hidden_size * 2, self.hidden_size, bias=False)

        self.layers: List[_MTPDecoderLayer] = [
            _MTPDecoderLayer(
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                rotary_dim=self.rotary_dim,
                rope_theta=self.rope_theta,
                rms_norm_eps=self.rms_norm_eps,
                quant_bits=quant_bits,
                quant_group_size=quant_gs,
                quant_mode=quant_mode,
            )
            for _ in range(self.num_mtp_layers)
        ]
        self.norm = nn.RMSNorm(self.hidden_size, eps=self.rms_norm_eps)

    def make_cache(self) -> List[KVCache]:
        """Return per-MTP-layer `KVCache` list (length 1 for `Qwen3.8-27B-MTP`)."""
        return [KVCache() for _ in range(self.num_mtp_layers)]

    def step_hidden(
        self,
        emb: mx.array,
        hidden: mx.array,
        cache: List[KVCache],
    ) -> mx.array:
        """Advance MTP module on `(emb, hidden)` `[B, L, H]` and return post-`norm` hidden `[B, L, H]`."""
        x = self.fc(
            mx.concatenate(
                [self.pre_fc_norm_embedding(emb), self.pre_fc_norm_hidden(hidden)],
                axis=-1,
            )
        )
        for layer, c in zip(self.layers, cache):
            x = layer(x, cache=c)
        return self.norm(x)

    def prefill(
        self,
        target_model: CoastlineQwen38Model,
        prompt_ids_1d: mx.array,
        target_hidden: mx.array,
        cache: List[KVCache],
    ) -> None:
        """Prefill MTP KV cache on `(emb(prompt[1:]), target_hidden[:, :-1, :])`.

        Establishes the exact speculative invariant: after prefill on `P` prompt tokens,
        `mtp_cache[i].offset == P - 1`, aligned with `last_hidden = target_hidden[:, -1:, :]`
        (position `P - 1`) and `last_token = first_gen_tok` (position `P`).
        """
        total_p = int(prompt_ids_1d.shape[0])
        if total_p <= 1:
            return
        emb_next = target_model.embed_tokens(prompt_ids_1d[1:][None, :])
        _ = self.step_hidden(emb_next, target_hidden[:, :-1, :], cache)

    def sync_accepted(
        self,
        target_model: CoastlineQwen38Model,
        accepted_draft_tokens: Sequence[int],
        accepted_target_hiddens: mx.array,
        cache: List[KVCache],
    ) -> None:
        """Synchronize MTP KV cache with `n_accepted` newly verified exact target hidden states.

        Note: position `pos` (from the prior accepted `last_hidden` and `last_token`) was
        ALREADY populated with exact target hidden states during draft step `k = 0`.
        This feeds positions `pos + 1 .. pos + n_accepted` using exact target hiddens
        `accepted_target_hiddens[:, :n_accepted, :]` paired with `accepted_draft_tokens[:n_accepted]`.
        """
        n_acc = len(accepted_draft_tokens)
        if n_acc <= 0:
            return
        tok_arr = mx.array(list(accepted_draft_tokens), dtype=mx.int32)[None, :]
        emb = target_model.embed_tokens(tok_arr)
        _ = self.step_hidden(emb, accepted_target_hiddens[:, :n_acc, :], cache)

    def draft(
        self,
        target_model: CoastlineQwen38Model,
        last_hidden: mx.array,
        last_token: int | mx.array,
        cache: List[KVCache],
        *,
        num_draft_tokens: int = 5,
        temp: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        variant: str = "auto",
        profile_steps: bool = False,
        shortlist_tiles: Optional[mx.array] = None,
        shortlist_tiles_list: Optional[List[int]] = None,
        dynamic_mode: str = "fixed",
        conf_threshold: float = 0.45,
        k_min: int = 2,
        allow_sparse: bool = True,
        rng: Optional[Any] = None,
    ) -> "DraftResult":
        """Autoregressively draft up to `K = num_draft_tokens` speculative tokens.

        Supports:
          - Zero-RAM draft-only vocab shortlist (`shortlist_tiles`) indexing directly into
            `target_model.lm_head`'s existing `2.00 bpw u4` weights (0 MB extra weight RAM).
          - `dynamic_mode`:
              * `"fixed"`: zero-sync GPU-pipelined fixed `K` steps.
              * `"two_stage"`: draft `k_min` steps zero-sync, 1 sync on `min(top1_prob)`;
                if `>= conf_threshold`, draft remaining `K - k_min` steps zero-sync, else stop.
              * `"per_step"`: draft `k_min` steps zero-sync, then check `top1_prob` per step
                and exit early whenever `< conf_threshold`.

        Leaves `cache[i].offset` advanced by EXACTLY `+1` (keeping the exact KV entry from
        step `k = 0`, which used exact `last_hidden` and `last_token`, and trimming the
        `actual_k - 1` approximate speculative KV entries from steps `k = 1..actual_k-1`).
        """
        K = int(num_draft_tokens)
        assert K >= 1, f"num_draft_tokens must be >= 1, got {K}"
        if dynamic_mode not in ("fixed", "two_stage", "per_step"):
            raise ValueError(
                f"Unsupported dynamic_mode={dynamic_mode!r}; expected 'fixed', 'two_stage', or 'per_step'"
            )
        eff_k_min = min(max(int(k_min), 1), K)
        use_shortlist = shortlist_tiles is not None

        t_draft_start = time.perf_counter()
        mtp_layer_sec = 0.0
        lm_head_sec = 0.0
        sync_sec = 0.0

        draft_tokens: List[int] = []
        draft_tok_arrs: List[mx.array] = []
        vocab_hint = int(target_model.config.vocab_size) if hasattr(target_model, "config") else 1
        use_sparse_draft = (
            temp > 0.0
            and bool(allow_sparse)
            and can_use_sparse_topk(top_k, vocab_hint)
        )
        draft_probs: Optional[List[mx.array]] = [] if (temp > 0.0 and not use_sparse_draft) else None
        draft_sparse_probs: Optional[List[Dict[int, float]]] = [] if use_sparse_draft else None
        draft_slot_indices: Optional[List[int]] = (
            [] if (temp > 0.0 and use_shortlist and not use_sparse_draft) else None
        )
        conf_prob_arrs: List[mx.array] = []
        conf_prob_vals: List[float] = []

        if use_shortlist and temp > 0.0 and shortlist_tiles_list is None:
            assert shortlist_tiles is not None
            shortlist_tiles_list = [int(x) for x in shortlist_tiles.tolist()]

        cur_h = last_hidden  # [1, 1, H]
        cur_tok_arr = (
            last_token.reshape(1, 1).astype(mx.int32)
            if isinstance(last_token, mx.array)
            else mx.array([[int(last_token)]], dtype=mx.int32)
        )

        # Fast path for greedy without per-step profiling: keep token IDs strictly on GPU across
        # all drafted steps (0 mid-cycle syncs for fixed, 1 sync for two_stage).
        gpu_pipelined = (temp <= 0.0) and (not profile_steps)

        for k in range(K):
            if profile_steps:
                t0 = time.perf_counter()
            emb = target_model.embed_tokens(cur_tok_arr)
            h_next = self.step_hidden(emb, cur_h, cache)
            if profile_steps:
                mx.eval(h_next)
                mx.synchronize()
                t1 = time.perf_counter()
                mtp_layer_sec += t1 - t0

            if gpu_pipelined:
                need_conf = (dynamic_mode == "per_step" and k < K - 1) or (
                    dynamic_mode == "two_stage" and k < eff_k_min and eff_k_min < K
                )
                if use_shortlist:
                    assert shortlist_tiles is not None
                    sl_logits = target_model.lm_head.forward_shortlist(h_next, shortlist_tiles)
                    next_tok_1d, conf_k = shortlist_argmax_and_confidence(
                        sl_logits, shortlist_tiles, compute_conf=need_conf
                    )
                    next_tok_arr = next_tok_1d.reshape(1, 1)
                    if need_conf:
                        conf_prob_arrs.append(conf_k[2])
                else:
                    logits = target_model.lm_head(h_next, variant=variant)
                    lg_1d = logits[0, 0]
                    next_tok_arr = mx.argmax(lg_1d, axis=-1).astype(mx.int32).reshape(1, 1)
                    if need_conf:
                        lg_f = lg_1d.astype(mx.float32)
                        max_lg = mx.max(lg_f)
                        prob_k = 1.0 / mx.maximum(mx.sum(mx.exp(lg_f - max_lg)), mx.array(1e-30, dtype=mx.float32))
                        conf_prob_arrs.append(prob_k)

                draft_tok_arrs.append(next_tok_arr)
                cur_h = h_next
                cur_tok_arr = next_tok_arr

                if dynamic_mode == "two_stage" and k == eff_k_min - 1 and eff_k_min < K:
                    t_s0 = time.perf_counter()
                    min_p = mx.min(mx.stack(conf_prob_arrs))
                    mx.eval(min_p, cur_h, cur_tok_arr)
                    min_p_val = float(min_p.item())
                    sync_sec += time.perf_counter() - t_s0
                    if min_p_val < float(conf_threshold):
                        break
                elif dynamic_mode == "per_step" and k >= eff_k_min - 1 and k < K - 1:
                    t_s0 = time.perf_counter()
                    chk_p = mx.min(mx.stack(conf_prob_arrs)) if k == eff_k_min - 1 else conf_prob_arrs[-1]
                    mx.eval(chk_p, cur_h, cur_tok_arr)
                    p_val = float(chk_p.item())
                    sync_sec += time.perf_counter() - t_s0
                    if p_val < float(conf_threshold):
                        break
            elif temp <= 0.0:
                if use_shortlist:
                    assert shortlist_tiles is not None
                    sl_logits = target_model.lm_head.forward_shortlist(h_next, shortlist_tiles)
                    next_tok_1d, conf_k = shortlist_argmax_and_confidence(sl_logits, shortlist_tiles)
                    mx.eval(next_tok_1d, conf_k)
                    if profile_steps:
                        mx.synchronize()
                        lm_head_sec += time.perf_counter() - t1
                    next_tok = int(next_tok_1d[0].item())
                    step_prob = float(conf_k[2].item())
                else:
                    logits = target_model.lm_head(h_next, variant=variant)
                    lg_1d = logits[0, 0]
                    next_tok_arr = mx.argmax(lg_1d, axis=-1).astype(mx.int32)
                    if dynamic_mode != "fixed":
                        lg_f = lg_1d.astype(mx.float32)
                        max_lg = mx.max(lg_f)
                        prob_k = 1.0 / mx.maximum(mx.sum(mx.exp(lg_f - max_lg)), mx.array(1e-30, dtype=mx.float32))
                        mx.eval(next_tok_arr, prob_k)
                        if profile_steps:
                            mx.synchronize()
                            lm_head_sec += time.perf_counter() - t1
                        step_prob = float(prob_k.item())
                    else:
                        mx.eval(next_tok_arr)
                        if profile_steps:
                            mx.synchronize()
                            lm_head_sec += time.perf_counter() - t1
                        step_prob = 1.0
                    next_tok = int(next_tok_arr.item())

                draft_tokens.append(next_tok)
                conf_prob_vals.append(step_prob)
                cur_h = h_next
                cur_tok_arr = mx.array([[next_tok]], dtype=mx.int32)

                if dynamic_mode == "two_stage" and k == eff_k_min - 1 and eff_k_min < K:
                    if min(conf_prob_vals) < float(conf_threshold):
                        break
                elif dynamic_mode == "per_step" and k >= eff_k_min - 1 and k < K - 1:
                    chk_val = min(conf_prob_vals) if k == eff_k_min - 1 else step_prob
                    if chk_val < float(conf_threshold):
                        break
            else:
                if use_sparse_draft:
                    assert draft_sparse_probs is not None
                    if use_shortlist:
                        assert shortlist_tiles is not None and shortlist_tiles_list is not None
                        sl_logits = target_model.lm_head.forward_shortlist(h_next, shortlist_tiles)
                        tk_idx, tk_probs = extract_sparse_topk_rows(
                            sl_logits[0], temp=temp, top_k=top_k
                        )
                        mx.eval(tk_idx, tk_probs)
                        if profile_steps:
                            mx.synchronize()
                            lm_head_sec += time.perf_counter() - t1
                        slot_ids, slot_ps = sparse_dist_from_topk_row(
                            tk_idx[0].tolist(), tk_probs[0].tolist(), top_p=top_p
                        )
                        global_ids = [
                            int(shortlist_tiles_list[s >> 4]) * 16 + (s & 15) for s in slot_ids
                        ]
                        q_sparse = dict(zip(global_ids, slot_ps))
                        draft_sparse_probs.append(q_sparse)
                        next_tok = sample_sparse_dist(global_ids, slot_ps, rng)
                        step_prob = float(slot_ps[0])
                    else:
                        logits = target_model.lm_head(h_next, variant=variant)
                        tk_idx, tk_probs = extract_sparse_topk_rows(
                            logits[0], temp=temp, top_k=top_k
                        )
                        mx.eval(tk_idx, tk_probs)
                        if profile_steps:
                            mx.synchronize()
                            lm_head_sec += time.perf_counter() - t1
                        g_ids, g_ps = sparse_dist_from_topk_row(
                            tk_idx[0].tolist(), tk_probs[0].tolist(), top_p=top_p
                        )
                        q_sparse = dict(zip(g_ids, g_ps))
                        draft_sparse_probs.append(q_sparse)
                        next_tok = sample_sparse_dist(g_ids, g_ps, rng)
                        step_prob = float(g_ps[0])
                elif use_shortlist:
                    assert shortlist_tiles is not None and shortlist_tiles_list is not None
                    sl_logits = target_model.lm_head.forward_shortlist(h_next, shortlist_tiles)
                    probs = _compute_filtered_probs(
                        sl_logits[0, 0], temp=temp, top_p=top_p, top_k=top_k
                    )
                    mx.eval(probs)
                    if profile_steps:
                        mx.synchronize()
                        lm_head_sec += time.perf_counter() - t1
                    assert draft_probs is not None and draft_slot_indices is not None
                    draft_probs.append(probs)
                    slot_idx = _sample_from_probs(probs)
                    draft_slot_indices.append(slot_idx)
                    next_tok = int(shortlist_tiles_list[slot_idx >> 4]) * 16 + (slot_idx & 15)
                    step_prob = float(probs[slot_idx].item())
                else:
                    logits = target_model.lm_head(h_next, variant=variant)
                    probs = _compute_filtered_probs(
                        logits[0, 0], temp=temp, top_p=top_p, top_k=top_k
                    )
                    mx.eval(probs)
                    if profile_steps:
                        mx.synchronize()
                        lm_head_sec += time.perf_counter() - t1
                    assert draft_probs is not None
                    draft_probs.append(probs)
                    next_tok = _sample_from_probs(probs)
                    step_prob = float(probs[next_tok].item())

                draft_tokens.append(next_tok)
                conf_prob_vals.append(step_prob)
                cur_h = h_next
                cur_tok_arr = mx.array([[next_tok]], dtype=mx.int32)

                if dynamic_mode == "two_stage" and k == eff_k_min - 1 and eff_k_min < K:
                    if min(conf_prob_vals) < float(conf_threshold):
                        break
                elif dynamic_mode == "per_step" and k >= eff_k_min - 1 and k < K - 1:
                    chk_val = min(conf_prob_vals) if k == eff_k_min - 1 else step_prob
                    if chk_val < float(conf_threshold):
                        break

        actual_k = len(draft_tok_arrs) if gpu_pipelined else len(draft_tokens)

        # Keep step k=0's exact KV entry; trim steps k=1..actual_k-1 approximate entries
        if actual_k > 1:
            for c in cache:
                c.trim(actual_k - 1)

        draft_tokens_arr: Optional[mx.array] = None
        if gpu_pipelined:
            draft_tokens_arr = mx.concatenate(draft_tok_arrs, axis=1)  # [1, actual_k]

        draft_ms = (time.perf_counter() - t_draft_start) * 1000.0
        return DraftResult(
            tokens=draft_tokens,
            tokens_arr=draft_tokens_arr,
            probs=draft_probs,
            sparse_probs=draft_sparse_probs,
            slot_indices=draft_slot_indices,
            actual_k=actual_k,
            draft_ms=draft_ms,
            mtp_layer_ms=mtp_layer_sec * 1000.0,
            lm_head_ms=lm_head_sec * 1000.0,
            sync_ms=sync_sec * 1000.0,
        )


@dataclass
class DraftResult:
    tokens: List[int]
    tokens_arr: Optional[mx.array] = None
    probs: Optional[List[mx.array]] = None
    sparse_probs: Optional[List[Dict[int, float]]] = None
    slot_indices: Optional[List[int]] = None
    actual_k: int = 0
    draft_ms: float = 0.0
    mtp_layer_ms: float = 0.0
    lm_head_ms: float = 0.0
    sync_ms: float = 0.0


class MTPStateHandle:
    """Zero-COW `HotSessionPool` companion state handle for `CoastlineMTPDrafter`.

    Maintains the exact speculative invariant alongside a live target hybrid cache:
      - `mtp_cache[i].offset == target_cache_offset - 1`
      - `last_hidden` is the exact target post-norm hidden `[1, 1, H]` at `target_cache_offset - 1`

    Snapshots store ONLY integer KV offsets and the 10 KB `last_hidden` tensor (never KV buffers),
    preventing MLX Copy-on-Write duplication during multi-turn decode and O(1) checkpoint rewind.
    """

    def __init__(self, drafter: CoastlineMTPDrafter) -> None:
        self.mtp_cache: List[KVCache] = drafter.make_cache()
        self.last_hidden: Optional[mx.array] = None

    @property
    def offset(self) -> int:
        return int(self.mtp_cache[0].offset) if self.mtp_cache else 0

    def snapshot(self) -> Tuple[List[int], Optional[mx.array]]:
        if self.last_hidden is not None:
            mx.eval(self.last_hidden)
        return ([int(c.offset) for c in self.mtp_cache], self.last_hidden)

    def rewind(self, snap: Tuple[List[int], Optional[mx.array]]) -> None:
        offsets, saved_h = snap
        if len(offsets) != len(self.mtp_cache):
            raise ValueError(
                f"MTPStateHandle snapshot layer mismatch: {len(offsets)} != {len(self.mtp_cache)}"
            )
        for c, target_off in zip(self.mtp_cache, offsets):
            delta = int(c.offset) - int(target_off)
            if delta < 0:
                raise ValueError(
                    f"Cannot rewind MTP KVCache from offset {c.offset} to {target_off}"
                )
            if delta > 0:
                c.trim(delta)
        self.last_hidden = saved_h

    def materialize(self) -> None:
        arrs: List[Any] = [c.state for c in self.mtp_cache]
        if self.last_hidden is not None:
            arrs.append(self.last_hidden)
        if arrs:
            mx.eval(arrs)


def load_coastline_mtp(
    mtp_path_or_repo: str | Path,
    *,
    verbose: bool = True,
) -> CoastlineMTPDrafter:
    """Load `CoastlineMTPDrafter` from a local directory or Hugging Face repo ID.

    Automatically handles MLX 4-bit checkpoints (`mlx-community/Qwen3.8-27B-MTP-4bit`) and
    falls back to local 4-bit quantization (`group_size=64, bits=4`) if given a BF16 MTP repo.
    """
    t0 = time.perf_counter()
    p = Path(mtp_path_or_repo)
    if not p.is_dir():
        from huggingface_hub import snapshot_download  # type: ignore

        try:
            p = Path(snapshot_download(str(mtp_path_or_repo)))
        except Exception:
            if "4bit" in str(mtp_path_or_repo):
                bf16_repo = str(mtp_path_or_repo).replace("4bit", "bf16")
                p = Path(snapshot_download(bf16_repo))
            else:
                raise

    cfg = json.loads((p / "config.json").read_text())
    has_quant = ("quantization" in cfg) or ("quantization_config" in cfg)
    drafter = CoastlineMTPDrafter(cfg)

    sf_files = sorted(p.glob("*.safetensors"))
    if not sf_files:
        raise FileNotFoundError(f"No .safetensors files found in MTP directory {p}")
    weights: Dict[str, mx.array] = {}
    for sf in sf_files:
        weights.update(mx.load(str(sf), format="safetensors"))

    # Handle optional `mtp.` prefix from raw HF exports (split mlx-community repo has no prefix)
    cleaned: Dict[str, mx.array] = {}
    for k, v in weights.items():
        nk = k[4:] if k.startswith("mtp.") else k
        # If BF16 raw HF weights have zero-centered RMSNorm weights (mean < 0.3), add +1.0
        if (not has_quant) and nk.endswith("norm.weight") and v.ndim == 1:
            if float(mx.mean(v.astype(mx.float32)).item()) < 0.35:
                v = (v.astype(mx.float32) + 1.0).astype(v.dtype)
        cleaned[nk] = v

    drafter.load_weights(list(cleaned.items()), strict=True)
    if not has_quant:
        nn.quantize(drafter, group_size=64, bits=4)
    mx.eval(drafter.parameters())
    wall = time.perf_counter() - t0
    if verbose:
        qinfo = cfg.get("quantization") or {"bits": 4, "group_size": 64}
        print(
            f"[Coastline MTP] Loaded {p.name} ({drafter.num_mtp_layers} layer, "
            f"{qinfo.get('bits', 4)}-bit gs={qinfo.get('group_size', 64)}) in {wall:.2f}s."
        )
    return drafter


# ==============================================================================
# 3. Exact Lossless Speculative Decoding Loop & Telemetry
# ==============================================================================


@dataclass
class SpeculativeStep:
    token: int
    prompt_tokens: int
    generation_tokens: int
    prompt_tps: float
    generation_tps: float
    peak_memory_gb: float
    cycle_index: int = 0
    was_draft_accepted: bool = False


@dataclass
class SpeculativeStats:
    num_draft_tokens: int = 0
    dynamic_mode: str = "fixed"
    shortlist_size: int = 32768
    shortlist_tiles_count: int = 0
    prompt_tokens: int = 0
    generation_tokens: int = 0
    prompt_sec: float = 0.0
    generation_sec: float = 0.0
    cycles: int = 0
    total_drafted: int = 0
    total_accepted_draft: int = 0
    lookup_rounds: int = 0
    lookup_drafted: int = 0
    lookup_accepted: int = 0
    chained_rounds: int = 0
    chained_drafted: int = 0
    chained_accepted: int = 0
    total_draft_ms: float = 0.0
    total_mtp_layer_ms: float = 0.0
    total_draft_lm_head_ms: float = 0.0
    total_sync_ms: float = 0.0
    total_verify_ms: float = 0.0
    total_rollback_ms: float = 0.0
    total_mtp_sync_ms: float = 0.0
    peak_memory_gb: float = 0.0
    active_memory_gb: float = 0.0
    accepted_hist: List[int] = field(default_factory=list)
    k_hist: List[int] = field(default_factory=list)

    @property
    def prompt_tps(self) -> float:
        return self.prompt_tokens / max(self.prompt_sec, 1e-9)

    @property
    def generation_tps(self) -> float:
        # Exclude first token emitted during prefill when > 1 token generated
        toks = max(self.generation_tokens - 1, 1) if self.generation_tokens > 1 else self.generation_tokens
        return toks / max(self.generation_sec, 1e-9)

    @property
    def avg_k(self) -> float:
        if self.cycles == 0:
            return 0.0
        return self.total_drafted / float(self.cycles)

    @property
    def mean_accepted_per_cycle(self) -> float:
        # Total emitted per verify cycle = accepted_draft + 1 bonus/corrected token
        if self.cycles == 0:
            return 0.0
        return (self.total_accepted_draft + self.cycles) / float(self.cycles)

    @property
    def mean_draft_accepted(self) -> float:
        if self.cycles == 0:
            return 0.0
        return self.total_accepted_draft / float(self.cycles)

    @property
    def acceptance_rate_pct(self) -> float:
        if self.total_drafted == 0:
            return 0.0
        return 100.0 * self.total_accepted_draft / float(self.total_drafted)

    def to_dict(self) -> Dict[str, Any]:
        c = max(self.cycles, 1)
        return {
            "num_draft_tokens": self.num_draft_tokens,
            "dynamic_mode": self.dynamic_mode,
            "shortlist_size": self.shortlist_size,
            "shortlist_tiles_count": self.shortlist_tiles_count,
            "prompt_tokens": self.prompt_tokens,
            "generation_tokens": self.generation_tokens,
            "prompt_tps": round(self.prompt_tps, 2),
            "generation_tps": round(self.generation_tps, 2),
            "cycles": self.cycles,
            "avg_k": round(self.avg_k, 3),
            "mean_emitted_per_cycle": round(self.mean_accepted_per_cycle, 3),
            "mean_draft_accepted": round(self.mean_draft_accepted, 3),
            "acceptance_rate_pct": round(self.acceptance_rate_pct, 2),
            "chained_rounds": self.chained_rounds,
            "chained_drafted": self.chained_drafted,
            "chained_accepted": self.chained_accepted,
            "avg_draft_ms": round(self.total_draft_ms / c, 2),
            "avg_mtp_layer_ms": round(self.total_mtp_layer_ms / c, 2),
            "avg_draft_lm_head_ms": round(self.total_draft_lm_head_ms / c, 2),
            "avg_sync_ms": round(self.total_sync_ms / c, 2),
            "avg_verify_ms": round(self.total_verify_ms / c, 2),
            "avg_rollback_ms": round(self.total_rollback_ms / c, 3),
            "avg_mtp_sync_ms": round(self.total_mtp_sync_ms / c, 2),
            "peak_memory_gb": round(self.peak_memory_gb, 3),
            "active_memory_gb": round(self.active_memory_gb, 3),
        }


def _get_peak_gb() -> float:
    return float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0


def _get_active_gb() -> float:
    return float(mx.get_active_memory()) / 1e9 if hasattr(mx, "get_active_memory") else 0.0


def _phys_mem_gib() -> float:
    try:
        return float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024.0**3)
    except Exception:
        return 16.0


def _resolve_prefill_step_size(
    prefill_step_size: Optional[int],
    *,
    is_trellis: bool = True,
) -> Tuple[int, bool]:
    """Return `(eff_prefill_step, low_mem)` for chunked prefill via `resolve_prefill_step_tokens()`."""
    ram_gib = _phys_mem_gib()
    low_mem = ram_gib < 20.0
    if prefill_step_size is not None:
        return max(int(prefill_step_size), 1), low_mem
    from coastline_mlx.reclaim import get_metal_working_set_bytes, resolve_prefill_step_tokens

    ws = get_metal_working_set_bytes()
    step = resolve_prefill_step_tokens(
        is_trellis=is_trellis,
        working_set_bytes=ws if ws > 0 else None,
        host_ram_gib=ram_gib,
    )
    return step, (low_mem or step <= 256)


def _maybe_clear_prefill_cache(low_mem: bool, max_cache_bytes: float = 2.5e9) -> None:
    """Clear Metal cache unconditionally on <20 GiB Macs, or only above `max_cache_bytes` on >=20 GiB."""
    if low_mem:
        mx.clear_cache()
        return
    if hasattr(mx, "get_cache_memory") and float(mx.get_cache_memory()) > max_cache_bytes:
        mx.clear_cache()


def speculative_stream_generate(
    target_model: CoastlineQwen38Model,
    drafter: CoastlineMTPDrafter,
    prompt_tokens: Sequence[int] | mx.array,
    *,
    max_tokens: int = 128,
    num_draft_tokens: int = 5,
    temp: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 0.0,
    eos_token_ids: Optional[Set[int]] = None,
    prefill_step_size: Optional[int] = None,
    variant: str = "auto",
    profile_steps: bool = False,
    shortlist_size: int = 32768,
    dynamic_mode: str = "fixed",
    conf_threshold: float = 0.45,
    k_min: int = 3,
    k_max: Optional[int] = None,
    enable_rad1: bool = True,
    session_index: Optional[CrossRequestSessionIndex] = None,
    cache: Optional[Any] = None,
    mtp_state: Optional[MTPStateHandle] = None,
    prefix_len: int = 0,
    checkpoint_offsets: Optional[Sequence[int]] = None,
    cache_state_out: Optional[Dict[str, Any]] = None,
    prefill_progress_cb: Optional[Callable[[int, int, float], None]] = None,
    stats_out: Optional[SpeculativeStats] = None,
    cancel_event: Optional[threading.Event] = None,
    mid_prefill_check_cb: Optional[Callable[[], None]] = None,
    max_extra_checkpoints: Optional[int] = None,
) -> Generator[SpeculativeStep, None, None]:
    """Exact lossless speculative decoding using `CoastlineMTPDrafter` + `CoastlineQwen38Model`.

    - `temp <= 0.0`: Exact greedy verification (accepts longest draft prefix matching
      `argmax(target_logits)` + emits bonus/corrected token).
    - `temp > 0.0`: Exact Leviathan/Chen rejection sampling with full-vocab residual resampling
      (exact target marginal even when draft uses a zero-RAM vocab shortlist!).
    - Uses exact O(1) `rollback_hybrid_cache` across all 48 Gated DeltaNet + 16 Full Attention layers.
    """
    prompt_arr = (
        prompt_tokens
        if isinstance(prompt_tokens, mx.array)
        else mx.array(list(prompt_tokens), dtype=mx.int32)
    )
    if prompt_arr.ndim == 2:
        prompt_arr = prompt_arr[0]
    total_prompt = int(prompt_arr.shape[0])
    if total_prompt == 0:
        raise ValueError("Prompt must contain at least one token.")

    if dynamic_mode not in ("fixed", "two_stage", "per_step"):
        raise ValueError(
            f"Unsupported dynamic_mode={dynamic_mode!r}; expected 'fixed', 'two_stage', or 'per_step'"
        )
    K = int(k_max) if (dynamic_mode != "fixed" and k_max is not None) else int(num_draft_tokens)
    if K < 1 or K > 8:
        raise ValueError(f"num_draft_tokens K must be in [1, 8] (verify L=K+1 <= 9), got {K}")

    eos_set = eos_token_ids or set()
    eff_presence = float(presence_penalty or 0.0)
    seen_generated: Set[int] = set()

    eff_prefill_step, low_mem = _resolve_prefill_step_size(prefill_step_size)

    prefix_len = int(prefix_len)
    if cache is None:
        target_cache = target_model.make_cache()
        mtp_cache = mtp_state.mtp_cache if mtp_state is not None else drafter.make_cache()
        prefix_len = 0
    else:
        target_cache = cache
        if prefix_len < 0 or prefix_len >= total_prompt:
            raise ValueError(
                f"Invalid prefix_len={prefix_len} for total_prompt={total_prompt}; "
                "must satisfy 0 <= prefix_len < total_prompt."
            )
        if prefix_len > 0:
            if (
                mtp_state is not None
                and mtp_state.last_hidden is not None
                and mtp_state.offset != prefix_len - 1
            ):
                raise ValueError(
                    f"Warm MTP state mismatch for prefix_len={prefix_len}: "
                    f"mtp_offset={mtp_state.offset}, has_hidden=True"
                )
            # If restored from SSD Warm Start without a saved MTP KV cache (`last_hidden is None`),
            # start a fresh MTP cache seamlessly on the new suffix (zero effect on exact target output!).
            mtp_cache = mtp_state.mtp_cache if mtp_state is not None else drafter.make_cache()
        else:
            mtp_cache = mtp_state.mtp_cache if mtp_state is not None else drafter.make_cache()

    vocab_size = int(target_model.config.vocab_size)
    max_tiles = vocab_size // 16
    shortlist_tiles: Optional[mx.array] = None
    shortlist_tiles_list: Optional[List[int]] = None
    shortlist_tile_set: Set[int] = set()
    shortlist_row_ids: Optional[mx.array] = None
    eff_shortlist_size = int(shortlist_size)
    if eff_shortlist_size > 0 and eff_shortlist_size < vocab_size and max_tiles >= 1:
        shortlist_tiles = build_draft_shortlist_tiles(
            prompt_arr,
            vocab_size,
            base_size=eff_shortlist_size,
            extra_special_ids=eos_set,
        )
        shortlist_tiles_list = [int(x) for x in shortlist_tiles.tolist()]
        shortlist_tile_set = set(shortlist_tiles_list)
        if temp > 0.0:
            shortlist_row_ids = shortlist_tiles_to_row_ids(shortlist_tiles)

    def _maybe_extend_shortlist(new_toks: Sequence[int]) -> None:
        nonlocal shortlist_tiles, shortlist_tiles_list, shortlist_row_ids
        if shortlist_tiles is None:
            return
        added = False
        for tid in new_toks:
            mt = int(tid) // 16
            if 0 <= mt < max_tiles and mt not in shortlist_tile_set:
                shortlist_tile_set.add(mt)
                added = True
        if added:
            shortlist_tiles_list = sorted(shortlist_tile_set)
            shortlist_tiles = mx.array(shortlist_tiles_list, dtype=mx.uint32)
            if temp > 0.0:
                shortlist_row_ids = shortlist_tiles_to_row_ids(shortlist_tiles)
            stats.shortlist_tiles_count = len(shortlist_tiles_list)

    stats = stats_out if stats_out is not None else SpeculativeStats()
    stats.num_draft_tokens = K
    stats.dynamic_mode = dynamic_mode
    stats.shortlist_size = eff_shortlist_size if shortlist_tiles is not None else 0
    stats.shortlist_tiles_count = len(shortlist_tiles_list) if shortlist_tiles_list is not None else 0
    stats.prompt_tokens = total_prompt
    max_hist_k = max(K, 7 if enable_rad1 else K)
    stats.accepted_hist = [0] * (max_hist_k + 1)
    stats.k_hist = [0] * (max_hist_k + 1)

    # 1. Chunked prompt prefill (simultaneously prefills MTP KV cache with exact post-norm hiddens,
    #    seamlessly resuming from warm `prefix_len` + `mtp_state.last_hidden` when prefix-cached,
    #    and honoring Warm Start `checkpoint_offsets` for system-prompt / periodic snapshots!)
    t_prefill_start = time.perf_counter()
    pos = prefix_len
    prev_last_hidden: Optional[mx.array] = (
        mtp_state.last_hidden
        if (prefix_len > 0 and mtp_state is not None and mtp_state.last_hidden is not None)
        else None
    )
    cp_set = {
        int(off)
        for off in (checkpoint_offsets or ())
        if prefix_len < int(off) < total_prompt
    }
    cp_sorted = sorted(cp_set)
    extra_checkpoints: List[Tuple[Any, Optional[Any]]] = []

    while pos < total_prompt:
        if cancel_event is not None and cancel_event.is_set():
            if cache_state_out is not None:
                cache_state_out["cancelled"] = True
            return
        end = min(pos + eff_prefill_step, total_prompt)
        for cp_off in cp_sorted:
            if pos < cp_off < end:
                end = cp_off
                break
        step = end - pos
        chunk = prompt_arr[pos:end]
        is_last = end == total_prompt

        h_chunk = target_model.forward_hidden(chunk[None, :], cache=target_cache, variant=variant)
        # Feed MTP cache with shifted (emb(tok[1:]), hidden[:-1]) pairs
        if prev_last_hidden is not None:
            # Bridge boundary pair: (emb(chunk[0]), prev_last_hidden) + intra-chunk pairs
            h_for_mtp = mx.concatenate([prev_last_hidden, h_chunk[:, :-1, :]], axis=1)
            emb_for_mtp = target_model.embed_tokens(chunk[None, :])
            _ = drafter.step_hidden(emb_for_mtp, h_for_mtp, mtp_cache)
        elif step > 1:
            drafter.prefill(target_model, chunk, h_chunk, mtp_cache)

        prev_last_hidden = h_chunk[:, -1:, :]
        if is_last:
            last_hidden = prev_last_hidden
            first_logits = target_model.lm_head(last_hidden, variant=variant)
            if temp <= 0.0:
                first_tok_arr = parallel_argmax(first_logits[0, 0], axis=-1)
                mx.eval(first_tok_arr, last_hidden, [c.state for c in target_cache], [c.state for c in mtp_cache])
                first_tok = int(first_tok_arr.item())
            elif can_use_sparse_topk(top_k, int(first_logits.shape[-1])):
                first_tok_arr = sample_sparse_topk_token_mx(
                    first_logits[0, 0], temp=temp, top_p=top_p, top_k=top_k
                )
                mx.eval(first_tok_arr, last_hidden, [c.state for c in target_cache], [c.state for c in mtp_cache])
                first_tok = int(first_tok_arr.item())
            else:
                p0 = _compute_filtered_probs(first_logits[0, 0], temp=temp, top_p=top_p, top_k=top_k)
                mx.eval(p0, last_hidden, [c.state for c in target_cache], [c.state for c in mtp_cache])
                first_tok = _sample_from_probs(p0)
        else:
            mx.eval(prev_last_hidden, [c.state for c in target_cache], [c.state for c in mtp_cache])
            if end in cp_set and cache_state_out is not None:
                from coastline_mlx.qwen4.session import prune_extra_checkpoints, snapshot_qwen4_cache

                if mtp_state is not None:
                    mtp_state.last_hidden = prev_last_hidden
                cp_snap = snapshot_qwen4_cache(target_cache)
                cp_ring = mtp_state.snapshot() if mtp_state is not None else None
                extra_checkpoints.append((cp_snap, cp_ring))
                if max_extra_checkpoints is not None:
                    prune_extra_checkpoints(extra_checkpoints, max_keep=max_extra_checkpoints)
                cache_state_out["extra_checkpoints"] = extra_checkpoints
            _maybe_clear_prefill_cache(low_mem)
        if prefill_progress_cb is not None:
            prefill_progress_cb(
                end - prefix_len,
                total_prompt - prefix_len,
                time.perf_counter() - t_prefill_start,
            )
        if cancel_event is not None and cancel_event.is_set():
            if cache_state_out is not None:
                cache_state_out["cancelled"] = True
            return
        if not is_last and mid_prefill_check_cb is not None:
            mid_prefill_check_cb()
        pos = end

    if mtp_state is not None:
        mtp_state.last_hidden = last_hidden

    post_prefill_snap: Optional[Any] = None
    post_prefill_ring_snap: Optional[Any] = None
    if cache_state_out is not None:
        from coastline_mlx.qwen4.session import snapshot_qwen4_cache

        post_prefill_snap = snapshot_qwen4_cache(target_cache)
        if mtp_state is not None:
            post_prefill_ring_snap = mtp_state.snapshot()

    t_prefill_end = time.perf_counter()
    stats.prompt_sec = max(t_prefill_end - t_prefill_start, 1e-9)
    t_gen_start = t_prefill_end

    ingested_gen_tokens: List[int] = []
    cur_hidden = last_hidden

    try:
        # Yield first token emitted from prefill
        gen_count = 1
        stats.generation_tokens = 1
        yield SpeculativeStep(
            token=first_tok,
            prompt_tokens=total_prompt,
            generation_tokens=gen_count,
            prompt_tps=stats.prompt_tps,
            generation_tps=0.0,
            peak_memory_gb=_get_peak_gb(),
            cycle_index=0,
            was_draft_accepted=False,
        )
        if first_tok in eos_set or gen_count >= int(max_tokens):
            stats.generation_sec = max(time.perf_counter() - t_gen_start, 1e-9)
            stats.peak_memory_gb = _get_peak_gb()
            stats.active_memory_gb = _get_active_gb()
            return

        cur_tok = first_tok
        seen_generated.add(int(first_tok))
        _maybe_extend_shortlist([first_tok])
        cycle = 0

        is_loyal_model = type(target_model).__name__ == "LoyalQwen38Model"
        prompt_lookup = StatefulPromptLookup(min_ngram=2, max_ngram=4) if enable_rad1 else None
        rad1_ctrl = (
            EmpiricalSpecController(
                prior_width_ratios=(
                    {2: 1.45, 3: 1.95, 4: 2.42, 5: 2.85, 6: 3.20, 7: 3.45, 8: 3.70}
                    if is_loyal_model
                    else {2: 1.20, 3: 1.40, 4: 1.60, 5: 1.80, 6: 2.00, 7: 2.20, 8: 2.40}
                ),
                prior_slope=0.42 if is_loyal_model else 0.20,
                prior_neural_draft_ratio=0.02 if is_loyal_model else 0.068,
                neural_draft_scales_with_k=True,
                neural_prior_accept=0.72 if is_loyal_model else 0.80,
                lookup_prior_accept=0.90,
                max_pause_steps=0 if is_loyal_model else 4,
                min_gain_margin=1.01,
            )
            if enable_rad1
            else None
        )
        context_tokens: List[int] = [int(x) for x in prompt_arr.tolist()] + [int(first_tok)]
        max_lookup_cap = 7 if is_loyal_model else min(K, 7)
        verify_rng = random.Random()

        while gen_count < int(max_tokens):
            if cancel_event is not None and cancel_event.is_set():
                break
            cycle += 1
            remaining = int(max_tokens) - gen_count
            max_neural_k = min(K, remaining - 1) if remaining > 1 else 0
            max_lk_k = min(max_lookup_cap, remaining - 1) if remaining > 1 else 0

            draft_source = "neural"
            lookup_draft_toks: Optional[List[int]] = None
            eff_k = max_neural_k

            # 2a. RAD-1: Check zero-cost StatefulPromptLookup + CrossRequestSessionIndex FIRST!
            if (
                enable_rad1
                and max_lk_k > 0
                and prompt_lookup is not None
                and rad1_ctrl is not None
            ):
                rad1_ctrl.judge_shadow_proposals(context_tokens)
                lk_draft, continuing = propose_free_lookup(
                    prompt_lookup,
                    session_index,
                    context_tokens,
                    max_lk_k,
                    fresh_min_ngram=4,
                )
                use_lk, k_lk = rad1_ctrl.should_prefer_lookup(
                    lk_draft,
                    continuing_copy=continuing,
                    max_lookup_k=max_lk_k,
                    max_neural_k=max_neural_k,
                    min_fresh_len=4,
                )
                if use_lk and k_lk > 0:
                    draft_source = "lookup"
                    lookup_draft_toks = lk_draft[:k_lk]
                    eff_k = k_lk

            # 2b. If neural MTP drafting: pick empirical optimal K* in 1..max_neural_k
            # (on Loyal, K=1 B=2 always beats synchronous K=0 plain+MTP sync when p0 > 0.25!).
            if draft_source == "neural" and eff_k > 0 and enable_rad1 and rad1_ctrl is not None:
                if (not is_loyal_model) and rad1_ctrl.should_pause_neural():
                    eff_k = 0
                elif dynamic_mode == "fixed":
                    k_opt, _ = rad1_ctrl.choose_optimal_k(
                        "neural", max_neural_k, min_k=1, allow_pause=(not is_loyal_model)
                    )
                    if k_opt == 0 and not is_loyal_model:
                        rad1_ctrl.trigger_neural_pause()
                    eff_k = k_opt

            if eff_k == 0:
                # Plain B=1 decode step (final token or RAD-1 pause on hard prose; keeps MTP aligned!)
                t_v0 = time.perf_counter()
                inp_1 = mx.array([[cur_tok]], dtype=mx.int32)
                lg_1, h_1 = target_model(inp_1, cache=target_cache, last_only=True, return_hidden=True, variant=variant)
                _ = drafter.step_hidden(target_model.embed_tokens(inp_1), cur_hidden, mtp_cache)
                lg_1_pen = _apply_presence_penalty(lg_1[0, 0], seen_generated, eff_presence)
                if temp <= 0.0:
                    nt_arr = parallel_argmax(lg_1_pen, axis=-1)
                    mx.eval(nt_arr, h_1, [c.state for c in mtp_cache])
                    nt = int(nt_arr.item())
                elif can_use_sparse_topk(top_k, int(lg_1_pen.shape[-1])):
                    nt_arr = sample_sparse_topk_token_mx(
                        lg_1_pen, temp=temp, top_p=top_p, top_k=top_k
                    )
                    mx.eval(nt_arr, h_1, [c.state for c in mtp_cache])
                    nt = int(nt_arr.item())
                else:
                    p_last = _compute_filtered_probs(lg_1_pen, temp=temp, top_p=top_p, top_k=top_k)
                    mx.eval(p_last, h_1, [c.state for c in mtp_cache])
                    nt = _sample_from_probs(p_last)
                step_sec = time.perf_counter() - t_v0
                if rad1_ctrl is not None:
                    rad1_ctrl.record_plain_step(step_sec)
                ingested_gen_tokens.append(int(cur_tok))
                cur_hidden = h_1
                if mtp_state is not None:
                    mtp_state.last_hidden = cur_hidden
                stats.total_verify_ms += step_sec * 1000.0
                stats.cycles += 1
                gen_count += 1
                seen_generated.add(int(nt))
                context_tokens.append(int(nt))
                _maybe_extend_shortlist([nt])
                stats.generation_tokens = gen_count
                stats.generation_sec = max(time.perf_counter() - t_gen_start, 1e-9)
                yield SpeculativeStep(
                    token=nt,
                    prompt_tokens=total_prompt,
                    generation_tokens=gen_count,
                    prompt_tps=stats.prompt_tps,
                    generation_tps=stats.generation_tps,
                    peak_memory_gb=_get_peak_gb(),
                    cycle_index=cycle,
                    was_draft_accepted=False,
                )
                cur_tok = nt
                if nt in eos_set or gen_count >= int(max_tokens):
                    break
                continue

            # 2. Draft up to `eff_k` tokens via free RAD-1 Lookup OR MTP-4bit
            draft_res: Optional[DraftResult] = None
            draft_elapsed_sec = 0.0
            neural_k = 0
            chained_k = 0
            draft_tok_list: Optional[List[int]] = None
            if lookup_draft_toks is not None:
                actual_k = len(lookup_draft_toks)
                draft_tok_list = lookup_draft_toks
            else:
                draft_res = drafter.draft(
                    target_model,
                    cur_hidden,
                    cur_tok,
                    mtp_cache,
                    num_draft_tokens=eff_k,
                    temp=temp,
                    top_p=top_p,
                    top_k=top_k,
                    variant=variant,
                    profile_steps=profile_steps,
                    shortlist_tiles=shortlist_tiles,
                    shortlist_tiles_list=shortlist_tiles_list,
                    dynamic_mode=dynamic_mode,
                    conf_threshold=conf_threshold,
                    k_min=k_min,
                    allow_sparse=(eff_presence == 0.0),
                    rng=verify_rng,
                )
                neural_k = draft_res.actual_k
                actual_k = neural_k
                draft_elapsed_sec = draft_res.draft_ms * 1e-3
                stats.total_draft_ms += draft_res.draft_ms
                stats.total_mtp_layer_ms += draft_res.mtp_layer_ms
                stats.total_draft_lm_head_ms += draft_res.lm_head_ms
                stats.total_sync_ms += draft_res.sync_ms

                # 2c. Neural + N-Gram Hybrid Tail Chaining (extends short neural drafts up to B=8 tile!)
                max_chain_total = min(7, remaining - 1)
                if (
                    enable_rad1
                    and rad1_chain_enabled()
                    and neural_k > 0
                    and neural_k < max_chain_total
                    and (prompt_lookup is not None or session_index is not None)
                ):
                    has_ngrams = (
                        prompt_lookup is not None
                        and any(
                            bool(prompt_lookup._tables.get(g))
                            for g in range(3, prompt_lookup.max_ngram + 1)
                        )
                    ) or (session_index is not None and session_index.num_tokens >= 4)
                    if has_ngrams:
                        if draft_res.tokens_arr is not None:
                            mx.eval(draft_res.tokens_arr)
                            neural_drafts = [int(x) for x in draft_res.tokens_arr[0].tolist()]
                        else:
                            neural_drafts = list(draft_res.tokens)
                        extra_toks, _chain_src = propose_chain_suffix(
                            context_tokens,
                            neural_drafts,
                            prompt_lookup=prompt_lookup,
                            session_index=session_index,
                            max_extra=max_chain_total - neural_k,
                            min_ngram=3,
                        )
                        if extra_toks:
                            draft_tok_list = neural_drafts + extra_toks
                            chained_k = len(extra_toks)
                            actual_k = len(draft_tok_list)
                        else:
                            draft_tok_list = neural_drafts

            # 3. Single batched Target Verification pass on `L = actual_k + 1` tokens with Zero-Copy GDN rollback
            t_v0 = time.perf_counter()
            if draft_tok_list is not None:
                verify_ids = mx.array([[cur_tok] + draft_tok_list], dtype=mx.int32)
            elif draft_res is not None and draft_res.tokens_arr is not None:
                verify_ids = mx.concatenate(
                    [mx.array([[cur_tok]], dtype=mx.int32), draft_res.tokens_arr], axis=1
                )  # [1, actual_k + 1] — zero mid-cycle sync!
            else:
                assert draft_res is not None
                draft_tok_list = list(draft_res.tokens)
                verify_ids = mx.array([[cur_tok] + draft_tok_list], dtype=mx.int32)
            verify_logits, verify_hiddens = target_model(
                verify_ids,
                cache=target_cache,
                last_only=False,
                return_hidden=True,
                capture_snapshots=True,
                variant=variant,
            )

            if temp <= 0.0:
                if eff_presence != 0.0:
                    if draft_tok_list is None:
                        assert draft_res is not None and draft_res.tokens_arr is not None
                        mx.eval(draft_res.tokens_arr, verify_logits, verify_hiddens)
                        t_v1 = time.perf_counter()
                        draft_tok_list = [int(x) for x in draft_res.tokens_arr[0].tolist()]
                    else:
                        mx.eval(verify_logits, verify_hiddens)
                        t_v1 = time.perf_counter()
                    step_seen = set(seen_generated)
                    n_accepted = 0
                    bonus_tok = -1
                    for i in range(actual_k):
                        lg_i = _apply_presence_penalty(verify_logits[0, i], step_seen, eff_presence)
                        pred_i = int(mx.argmax(lg_i, axis=-1).item())
                        if pred_i == draft_tok_list[i]:
                            n_accepted += 1
                            step_seen.add(pred_i)
                        else:
                            bonus_tok = pred_i
                            break
                    if bonus_tok < 0:
                        lg_b = _apply_presence_penalty(verify_logits[0, actual_k], step_seen, eff_presence)
                        bonus_tok = int(mx.argmax(lg_b, axis=-1).item())
                else:
                    target_preds = parallel_argmax(verify_logits[0], axis=-1)  # [actual_k + 1]
                    if draft_tok_list is None:
                        assert draft_res is not None and draft_res.tokens_arr is not None
                        mx.eval(draft_res.tokens_arr, target_preds, verify_hiddens)
                        t_v1 = time.perf_counter()
                        draft_tok_list = [int(x) for x in draft_res.tokens_arr[0].tolist()]
                    else:
                        mx.eval(target_preds, verify_hiddens)
                        t_v1 = time.perf_counter()
                    pred_list = [int(x) for x in target_preds.tolist()]

                    n_accepted = 0
                    for i in range(actual_k):
                        if pred_list[i] == draft_tok_list[i]:
                            n_accepted += 1
                        else:
                            break
                    bonus_tok = pred_list[n_accepted]
            elif draft_source == "lookup":
                assert draft_tok_list is not None
                if eff_presence == 0.0 and can_use_sparse_topk(top_k, int(verify_logits.shape[-1])):
                    tk_idx, tk_probs = extract_sparse_topk_rows(
                        verify_logits[0], temp=temp, top_k=top_k
                    )
                    mx.eval(tk_idx, tk_probs, verify_hiddens)
                    t_v1 = time.perf_counter()
                    idx_rows = tk_idx.tolist()
                    prob_rows = tk_probs.tolist()
                    target_dists = [
                        sparse_dist_from_topk_row(idx_rows[r], prob_rows[r], top_p=top_p)
                        for r in range(actual_k + 1)
                    ]
                    n_accepted, bonus_tok = verify_draft_dists_sampled_sparse(
                        draft_tok_list,
                        target_dists,
                        draft_dists=None,
                        rng=verify_rng,
                    )
                else:
                    mx.eval(verify_logits, verify_hiddens)
                    t_v1 = time.perf_counter()
                    step_seen = set(seen_generated) if eff_presence != 0.0 else None
                    n_accepted = 0
                    bonus_tok = -1
                    for i in range(actual_k):
                        p_tgt = _compute_filtered_probs(
                            verify_logits[0, i],
                            temp=temp,
                            top_p=top_p,
                            top_k=top_k,
                            presence_penalty=eff_presence,
                            seen_tokens=step_seen,
                        )
                        d_tok = draft_tok_list[i]
                        pt_d = float(p_tgt[d_tok].item())
                        if pt_d > 0.0 and verify_rng.random() < pt_d:
                            n_accepted += 1
                            if step_seen is not None:
                                step_seen.add(int(d_tok))
                        else:
                            p_res = mx.array(p_tgt, dtype=mx.float32)
                            p_res[d_tok] = 0.0
                            res_sum = float(mx.sum(p_res).item())
                            if res_sum > 1e-12:
                                bonus_tok = _sample_from_probs(p_res / res_sum)
                            else:
                                bonus_tok = d_tok
                            break
                    if bonus_tok < 0:
                        p_bonus = _compute_filtered_probs(
                            verify_logits[0, actual_k],
                            temp=temp,
                            top_p=top_p,
                            top_k=top_k,
                            presence_penalty=eff_presence,
                            seen_tokens=step_seen,
                        )
                        bonus_tok = _sample_from_probs(p_bonus)
            else:
                assert draft_res is not None
                if draft_tok_list is None:
                    draft_tok_list = list(draft_res.tokens)
                use_sparse_ver = (
                    eff_presence == 0.0
                    and can_use_sparse_topk(top_k, int(verify_logits.shape[-1]))
                    and draft_res.sparse_probs is not None
                )
                if use_sparse_ver:
                    assert draft_res.sparse_probs is not None
                    tk_idx, tk_probs = extract_sparse_topk_rows(
                        verify_logits[0], temp=temp, top_k=top_k
                    )
                    mx.eval(tk_idx, tk_probs, verify_hiddens)
                    t_v1 = time.perf_counter()
                    idx_rows = tk_idx.tolist()
                    prob_rows = tk_probs.tolist()
                    target_dists = [
                        sparse_dist_from_topk_row(idx_rows[r], prob_rows[r], top_p=top_p)
                        for r in range(actual_k + 1)
                    ]
                    draft_dists_ver: List[Optional[Dict[int, float]]] = list(
                        draft_res.sparse_probs
                    ) + [None] * chained_k
                    n_accepted, bonus_tok = verify_draft_dists_sampled_sparse(
                        draft_tok_list,
                        target_dists,
                        draft_dists=draft_dists_ver,
                        rng=verify_rng,
                    )
                else:
                    mx.eval(verify_logits, verify_hiddens)
                    t_v1 = time.perf_counter()
                    assert draft_res.probs is not None
                    step_seen = set(seen_generated) if eff_presence != 0.0 else None
                    n_accepted = 0
                    bonus_tok = -1
                    for i in range(actual_k):
                        p_tgt = _compute_filtered_probs(
                            verify_logits[0, i],
                            temp=temp,
                            top_p=top_p,
                            top_k=top_k,
                            presence_penalty=eff_presence,
                            seen_tokens=step_seen,
                        )
                        d_tok = draft_tok_list[i]
                        if i >= neural_k:
                            # Chained N-gram tail position: exact point-mass rule (`q = e_d`)
                            pt_d = float(p_tgt[d_tok].item())
                            if pt_d > 0.0 and verify_rng.random() < pt_d:
                                n_accepted += 1
                                if step_seen is not None:
                                    step_seen.add(int(d_tok))
                            else:
                                p_res = mx.array(p_tgt, dtype=mx.float32)
                                p_res[d_tok] = 0.0
                                res_sum = float(mx.sum(p_res).item())
                                if res_sum > 1e-12:
                                    bonus_tok = _sample_from_probs(p_res / res_sum)
                                else:
                                    bonus_tok = d_tok
                                break
                        else:
                            p_dft = draft_res.probs[i]
                            u = verify_rng.random()
                            if shortlist_row_ids is not None and draft_res.slot_indices is not None:
                                accepted, res_probs = exact_shortlist_rejection_step(
                                    p_tgt,
                                    p_dft,
                                    shortlist_row_ids,
                                    draft_token=d_tok,
                                    draft_slot_idx=draft_res.slot_indices[i],
                                    u=u,
                                )
                                if accepted:
                                    n_accepted += 1
                                    if step_seen is not None:
                                        step_seen.add(int(d_tok))
                                else:
                                    assert res_probs is not None
                                    bonus_tok = _sample_from_probs(res_probs)
                                    break
                            else:
                                pt_d = float(p_tgt[d_tok].item())
                                pd_d = float(p_dft[d_tok].item())
                                accept_prob = min(1.0, pt_d / max(pd_d, 1e-30))
                                if u < accept_prob:
                                    n_accepted += 1
                                    if step_seen is not None:
                                        step_seen.add(int(d_tok))
                                else:
                                    residual = mx.maximum(p_tgt - p_dft, 0.0)
                                    res_sum = float(mx.sum(residual).item())
                                    if res_sum > 1e-12:
                                        bonus_tok = _sample_from_probs(residual / res_sum)
                                    else:
                                        bonus_tok = _sample_from_probs(p_tgt)
                                    break
                    if bonus_tok < 0:
                        p_bonus = _compute_filtered_probs(
                            verify_logits[0, actual_k],
                            temp=temp,
                            top_p=top_p,
                            top_k=top_k,
                            presence_penalty=eff_presence,
                            seen_tokens=step_seen,
                        )
                        bonus_tok = _sample_from_probs(p_bonus)

            ver_sec = t_v1 - t_v0
            stats.total_verify_ms += ver_sec * 1000.0
            if rad1_ctrl is not None:
                rad1_ctrl.record_verify_step(
                    width=actual_k + 1,
                    verify_sec=ver_sec,
                    source=draft_source,
                    drafted=(neural_k if draft_source == "neural" else actual_k),
                    accepted=(min(n_accepted, neural_k) if draft_source == "neural" else n_accepted),
                    draft_sec=draft_elapsed_sec,
                )

            # 4. Exact rollback of all 48 GDN (Zero-Copy replay-on-rejection!) + 16 Full Attention caches
            t_rb0 = time.perf_counter()
            rollback_hybrid_cache(target_cache, n_accepted=n_accepted, num_draft_tokens=actual_k)
            next_hidden = mx.contiguous(verify_hiddens[:, n_accepted : n_accepted + 1, :])
            if draft_source == "lookup":
                sync_toks_mtp = [int(cur_tok)] + [int(t) for t in draft_tok_list[:n_accepted]]
                sync_h_mtp = (
                    mx.concatenate([cur_hidden, verify_hiddens[:, :n_accepted, :]], axis=1)
                    if n_accepted > 0
                    else cur_hidden
                )
            else:
                sync_toks_mtp = [int(t) for t in draft_tok_list[:n_accepted]] if n_accepted > 0 else []
                sync_h_mtp = (
                    mx.contiguous(verify_hiddens[:, :n_accepted, :]) if n_accepted > 0 else None
                )
            if profile_steps:
                mx.eval(next_hidden, [c.state for c in target_cache])
                mx.synchronize()
                t_rb1 = time.perf_counter()
                stats.total_rollback_ms += (t_rb1 - t_rb0) * 1000.0
                t_ms0 = time.perf_counter()
                if sync_toks_mtp and sync_h_mtp is not None:
                    drafter.sync_accepted(
                        target_model,
                        sync_toks_mtp,
                        sync_h_mtp,
                        mtp_cache,
                    )
                    mx.eval([c.state for c in mtp_cache])
                    mx.synchronize()
                stats.total_mtp_sync_ms += (time.perf_counter() - t_ms0) * 1000.0
            else:
                if sync_toks_mtp and sync_h_mtp is not None:
                    drafter.sync_accepted(
                        target_model,
                        sync_toks_mtp,
                        sync_h_mtp,
                        mtp_cache,
                    )
                mx.async_eval(next_hidden, [c.state for c in target_cache], [c.state for c in mtp_cache])
                t_rb1 = time.perf_counter()
                stats.total_rollback_ms += (t_rb1 - t_rb0) * 1000.0

            # Exact tokens now permanently ingested in `target_cache` (and synced in `mtp_cache`!)
            ingested_gen_tokens.append(int(cur_tok))
            if n_accepted > 0:
                ingested_gen_tokens.extend(int(t) for t in draft_tok_list[:n_accepted])
            cur_hidden = next_hidden
            if mtp_state is not None:
                mtp_state.last_hidden = cur_hidden

            stats.cycles += 1
            stats.total_drafted += actual_k
            stats.total_accepted_draft += n_accepted
            if draft_source == "lookup":
                stats.lookup_rounds += 1
                stats.lookup_drafted += actual_k
                stats.lookup_accepted += n_accepted
            elif chained_k > 0:
                stats.chained_rounds += 1
                stats.chained_drafted += chained_k
                stats.chained_accepted += max(0, n_accepted - neural_k)
            if n_accepted < len(stats.accepted_hist):
                stats.accepted_hist[n_accepted] += 1
            if actual_k < len(stats.k_hist):
                stats.k_hist[actual_k] += 1

            # 6. Yield accepted draft tokens + bonus/corrected token
            emitted = draft_tok_list[:n_accepted] + [bonus_tok]
            for tok_id in emitted:
                seen_generated.add(int(tok_id))
                context_tokens.append(int(tok_id))
            _maybe_extend_shortlist(emitted)
            hit_eos = False
            for idx_e, tok_id in enumerate(emitted):
                if gen_count >= int(max_tokens):
                    break
                gen_count += 1
                stats.generation_tokens = gen_count
                stats.generation_sec = max(time.perf_counter() - t_gen_start, 1e-9)
                yield SpeculativeStep(
                    token=tok_id,
                    prompt_tokens=total_prompt,
                    generation_tokens=gen_count,
                    prompt_tps=stats.prompt_tps,
                    generation_tps=stats.generation_tps,
                    peak_memory_gb=_get_peak_gb(),
                    cycle_index=cycle,
                    was_draft_accepted=(idx_e < n_accepted),
                )
                if tok_id in eos_set:
                    hit_eos = True
                    break

            if hit_eos:
                break

            cur_tok = bonus_tok
            if cycle % 32 == 0:
                mx.clear_cache()
    finally:
        if mtp_state is not None:
            mtp_state.last_hidden = cur_hidden
        if cache_state_out is not None:
            mx.eval(cur_hidden, [c.state for c in target_cache], [c.state for c in mtp_cache])
            cache_state_out["cache"] = target_cache
            cache_state_out["prefix_len"] = prefix_len
            cache_state_out["prompt_tokens"] = total_prompt
            cache_state_out["ingested_gen_tokens"] = list(ingested_gen_tokens)
            if post_prefill_snap is not None:
                cache_state_out["post_prefill_snap"] = post_prefill_snap
            if post_prefill_ring_snap is not None:
                cache_state_out["post_prefill_ring_snap"] = post_prefill_ring_snap
            if extra_checkpoints:
                cache_state_out["extra_checkpoints"] = list(extra_checkpoints)
            else:
                cache_state_out.pop("extra_checkpoints", None)

    stats.generation_sec = max(time.perf_counter() - t_gen_start, 1e-9)
    stats.peak_memory_gb = _get_peak_gb()
    stats.active_memory_gb = _get_active_gb()



# ==============================================================================
# 4. Standalone Double-Buffered Streaming Generation (No-MTP Mode)
# ==============================================================================


def sample_next_token(
    logits: mx.array,
    *,
    temp: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 0.0,
    seen_tokens: Optional[Set[int]] = None,
) -> mx.array:
    """Sample a single token ID (shape `(1,)`) from `(1, V)` logits."""
    logits_1d = _apply_presence_penalty(logits.reshape(-1), seen_tokens, float(presence_penalty or 0.0))
    if temp <= 0.0:
        return parallel_argmax(logits_1d, axis=-1).reshape(1)

    vocab_size = int(logits_1d.shape[-1])
    if can_use_sparse_topk(top_k, vocab_size):
        return sample_sparse_topk_token_mx(
            logits_1d, temp=temp, top_p=top_p, top_k=top_k
        ).reshape(1)

    scaled = logits_1d.astype(mx.float32) / float(temp)

    if top_k > 0 and top_k < vocab_size:
        kth_vals = mx.topk(scaled, k=top_k)
        min_k = mx.min(kth_vals)
        scaled = mx.where(scaled >= min_k, scaled, mx.array(-float("inf"), dtype=mx.float32))

    if 0.0 < top_p < 1.0:
        probs = mx.softmax(scaled, axis=-1)
        sorted_indices = mx.argsort(probs)
        sorted_probs = probs[sorted_indices]
        cum_probs = mx.cumsum(sorted_probs, axis=-1)
        keep_sorted = cum_probs > (1.0 - float(top_p))
        keep_sorted = mx.concatenate([keep_sorted[:-1], mx.array([True])])
        filtered_probs = mx.where(keep_sorted, sorted_probs, 0.0)
        log_filtered = mx.log(mx.maximum(filtered_probs, 1e-30))
        chosen_pos = mx.random.categorical(log_filtered)
        return sorted_indices[chosen_pos].reshape(1)

    return mx.random.categorical(scaled).reshape(1)


@dataclass
class StreamStep:
    token: int
    prompt_tokens: int
    generation_tokens: int
    prompt_tps: float
    generation_tps: float
    peak_memory_gb: float


def plan_prefill_chunks(
    total_prompt: int,
    prefill_step_size: int = 512,
    tail_absorb: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """Plan `(start, end)` prompt prefill chunks, absorbing small final tails into the last chunk."""
    step_sz = max(int(prefill_step_size), 1)
    absorb = min(64, step_sz // 8) if tail_absorb is None else max(int(tail_absorb), 0)
    chunks: List[Tuple[int, int]] = []
    pos = 0
    while total_prompt - pos > step_sz + absorb:
        chunks.append((pos, pos + step_sz))
        pos += step_sz
    chunks.append((pos, total_prompt))
    return chunks


def _eval_prefill_cache(cache: Any) -> None:
    to_eval: List[Any] = [c.state for c in cache]
    if hasattr(cache, "idx_caches"):
        for d in cache.idx_caches.values():
            for key in ("pooled_keys", "partial_keys"):
                arr = d.get(key)
                if arr is not None:
                    to_eval.append(arr)
            pending = d.get("pending_chunks")
            if pending:
                to_eval.extend(pending)
    if hasattr(cache, "ple_cache"):
        for key in ("conv_state", "ngram_ctx_mx"):
            arr = cache.ple_cache.get(key)
            if arr is not None:
                to_eval.append(arr)
    mx.eval(to_eval)


def stream_generate_tokens(
    model: CoastlineQwen38Model,
    prompt_tokens: Sequence[int] | mx.array,
    *,
    max_tokens: int = 128,
    temp: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 0.0,
    eos_token_ids: Optional[Set[int]] = None,
    prefill_step_size: Optional[int] = None,
    tail_absorb: Optional[int] = None,
    variant: str = "auto",
    cache: Optional[Any] = None,
    prefix_len: int = 0,
    checkpoint_offsets: Optional[Sequence[int]] = None,
    cache_state_out: Optional[Dict[str, Any]] = None,
    prefill_progress_cb: Optional[Callable[[int, int, float], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    mid_prefill_check_cb: Optional[Callable[[], None]] = None,
    max_extra_checkpoints: Optional[int] = None,
) -> Generator[StreamStep, None, None]:
    """Double-buffered streaming token generator using `mx.async_eval` pipelining."""
    prompt_arr = (
        prompt_tokens
        if isinstance(prompt_tokens, mx.array)
        else mx.array(list(prompt_tokens), dtype=mx.int32)
    )
    if prompt_arr.ndim == 2:
        prompt_arr = prompt_arr[0]
    total_prompt = int(prompt_arr.shape[0])
    if total_prompt == 0:
        raise ValueError("Prompt must contain at least one token.")

    if cache is None:
        cache = model.make_cache()
        prefix_len = 0
    else:
        prefix_len = int(prefix_len)
        if prefix_len < 0 or prefix_len >= total_prompt:
            raise ValueError(
                f"Invalid prefix_len={prefix_len} for total_prompt={total_prompt}; "
                "must satisfy 0 <= prefix_len < total_prompt."
            )
        if hasattr(cache, "offset") and int(cache.offset) != prefix_len:
            raise ValueError(
                f"Warm cache offset ({int(cache.offset)}) does not match prefix_len ({prefix_len})."
            )

    suffix_arr = prompt_arr[prefix_len:]
    suffix_len = int(suffix_arr.shape[0])
    eos_set = eos_token_ids or set()
    eff_presence = float(presence_penalty or 0.0)
    seen_generated: Set[int] = set()
    ingested_gen_tokens: List[int] = []

    def _decode_step(tok_1d: mx.array) -> mx.array:
        logits = model(tok_1d[None, :], cache=cache, last_only=True, variant=variant)
        return sample_next_token(
            logits[:, -1, :],
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=eff_presence,
            seen_tokens=seen_generated if eff_presence != 0.0 else None,
        )

    t_prefill_start = time.perf_counter()
    eff_prefill_step, low_mem = _resolve_prefill_step_size(prefill_step_size)
    cp_rel_set = {
        int(off) - prefix_len
        for off in (checkpoint_offsets or ())
        if prefix_len < int(off) < total_prompt
    }
    cp_rel_sorted = sorted(cp_rel_set)
    extra_checkpoints: List[Tuple[Any, Optional[Any]]] = []

    if getattr(model, "_supports_tail_absorb_last_only", False):
        if cp_rel_sorted:
            chunks = []
            seg_start = 0
            for cp_r in cp_rel_sorted:
                for cs, ce in plan_prefill_chunks(cp_r - seg_start, prefill_step_size=eff_prefill_step, tail_absorb=0):
                    chunks.append((seg_start + cs, seg_start + ce))
                seg_start = cp_r
            for cs, ce in plan_prefill_chunks(suffix_len - seg_start, prefill_step_size=eff_prefill_step, tail_absorb=tail_absorb):
                chunks.append((seg_start + cs, seg_start + ce))
        else:
            chunks = plan_prefill_chunks(suffix_len, prefill_step_size=eff_prefill_step, tail_absorb=tail_absorb)
        for c_start, c_end in chunks[:-1]:
            if cancel_event is not None and cancel_event.is_set():
                if cache_state_out is not None:
                    cache_state_out["cancelled"] = True
                return
            chunk = suffix_arr[c_start:c_end]
            model.forward_hidden(chunk[None, :], cache=cache, variant=variant)
            _eval_prefill_cache(cache)
            if c_end in cp_rel_set and cache_state_out is not None:
                from coastline_mlx.qwen4.session import prune_extra_checkpoints, snapshot_qwen4_cache

                extra_checkpoints.append((snapshot_qwen4_cache(cache), None))
                if max_extra_checkpoints is not None:
                    prune_extra_checkpoints(extra_checkpoints, max_keep=max_extra_checkpoints)
                cache_state_out["extra_checkpoints"] = extra_checkpoints
            _maybe_clear_prefill_cache(low_mem)
            if prefill_progress_cb is not None:
                prefill_progress_cb(c_end, suffix_len, time.perf_counter() - t_prefill_start)
            if cancel_event is not None and cancel_event.is_set():
                if cache_state_out is not None:
                    cache_state_out["cancelled"] = True
                return
            if mid_prefill_check_cb is not None:
                mid_prefill_check_cb()
        if cancel_event is not None and cancel_event.is_set():
            if cache_state_out is not None:
                cache_state_out["cancelled"] = True
            return
        last_start, last_end = chunks[-1]
        y = _decode_step(suffix_arr[last_start:last_end])
        if cancel_event is not None and cancel_event.is_set():
            if cache_state_out is not None:
                cache_state_out["cancelled"] = True
            return
    else:
        prompt_prefix = suffix_arr[:-1]
        pos = 0
        while pos < int(prompt_prefix.shape[0]):
            if cancel_event is not None and cancel_event.is_set():
                if cache_state_out is not None:
                    cache_state_out["cancelled"] = True
                return
            end = min(pos + eff_prefill_step, int(prompt_prefix.shape[0]))
            for cp_r in cp_rel_sorted:
                if pos < cp_r < end:
                    end = cp_r
                    break
            chunk = prompt_prefix[pos:end]
            model.forward_hidden(chunk[None, :], cache=cache, variant=variant)
            mx.eval([c.state for c in cache])
            if end in cp_rel_set and cache_state_out is not None:
                from coastline_mlx.qwen4.session import prune_extra_checkpoints, snapshot_qwen4_cache

                extra_checkpoints.append((snapshot_qwen4_cache(cache), None))
                if max_extra_checkpoints is not None:
                    prune_extra_checkpoints(extra_checkpoints, max_keep=max_extra_checkpoints)
                cache_state_out["extra_checkpoints"] = extra_checkpoints
            _maybe_clear_prefill_cache(low_mem)
            if prefill_progress_cb is not None:
                prefill_progress_cb(end, suffix_len, time.perf_counter() - t_prefill_start)
            if cancel_event is not None and cancel_event.is_set():
                if cache_state_out is not None:
                    cache_state_out["cancelled"] = True
                return
            if mid_prefill_check_cb is not None:
                mid_prefill_check_cb()
            pos = end
        if cancel_event is not None and cancel_event.is_set():
            if cache_state_out is not None:
                cache_state_out["cancelled"] = True
            return
        y = _decode_step(suffix_arr[-1:])
        if cancel_event is not None and cancel_event.is_set():
            if cache_state_out is not None:
                cache_state_out["cancelled"] = True
            return
    post_prefill_snap: Optional[Any] = None
    if cache_state_out is not None:
        from coastline_mlx.qwen4.session import snapshot_qwen4_cache

        mx.eval(y)
        post_prefill_snap = snapshot_qwen4_cache(cache)
        t_prefill_end = time.perf_counter()
        prefill_sec = max(t_prefill_end - t_prefill_start, 1e-9)
        prompt_tps = suffix_len / prefill_sec
        if prefill_progress_cb is not None:
            prefill_progress_cb(suffix_len, suffix_len, prefill_sec)
        t_gen_start = t_prefill_end
    else:
        mx.async_eval(y)
        t_gen_start = 0.0
        prompt_tps = 0.0

    gen_count = 0
    next_y: Optional[mx.array] = None
    in_flight_tok: Optional[int] = None

    try:
        for n in range(int(max_tokens)):
            if cancel_event is not None and cancel_event.is_set():
                break
            next_y = None
            in_flight_tok = None
            if eff_presence == 0.0 and n + 1 < int(max_tokens):
                next_y = _decode_step(y)
                mx.async_eval(next_y)

            if n == 0 and t_gen_start == 0.0:
                mx.eval(y)
                t_prefill_end = time.perf_counter()
                prefill_sec = max(t_prefill_end - t_prefill_start, 1e-9)
                prompt_tps = suffix_len / prefill_sec
                if prefill_progress_cb is not None:
                    prefill_progress_cb(suffix_len, suffix_len, prefill_sec)
                t_gen_start = t_prefill_end

            tok_id = int(y.item())
            if eff_presence != 0.0:
                seen_generated.add(tok_id)
                if n + 1 < int(max_tokens) and tok_id not in eos_set:
                    next_y = _decode_step(y)
                    mx.async_eval(next_y)
            if next_y is not None:
                in_flight_tok = tok_id
            gen_count = n + 1
            gen_sec = max(time.perf_counter() - t_gen_start, 1e-9)
            gen_tps = (gen_count - 1) / gen_sec if gen_count > 1 else 0.0

            yield StreamStep(
                token=tok_id,
                prompt_tokens=total_prompt,
                generation_tokens=gen_count,
                prompt_tps=prompt_tps,
                generation_tps=gen_tps,
                peak_memory_gb=_get_peak_gb(),
            )

            if in_flight_tok is not None:
                ingested_gen_tokens.append(in_flight_tok)
                in_flight_tok = None

            if tok_id in eos_set:
                if next_y is not None:
                    mx.eval(next_y)
                    next_y = None
                break

            if (n + 1) % 256 == 0:
                mx.clear_cache()

            if next_y is not None:
                y = next_y
                next_y = None
    finally:
        if next_y is not None:
            mx.eval(next_y)
            if in_flight_tok is not None:
                ingested_gen_tokens.append(in_flight_tok)
        if cache_state_out is not None:
            cache_state_out["cache"] = cache
            cache_state_out["prefix_len"] = prefix_len
            cache_state_out["prompt_tokens"] = total_prompt
            cache_state_out["ingested_gen_tokens"] = list(ingested_gen_tokens)
            cache_state_out["cache_offset"] = int(cache.offset) if hasattr(cache, "offset") else None
            if post_prefill_snap is not None:
                cache_state_out["post_prefill_snap"] = post_prefill_snap
            if extra_checkpoints:
                cache_state_out["extra_checkpoints"] = list(extra_checkpoints)
            else:
                cache_state_out.pop("extra_checkpoints", None)


__all__ = [
    "sample_next_token",
    "StreamStep",
    "stream_generate_tokens",
    "DEFAULT_MANDATORY_SPECIAL_TILES",
    "build_draft_shortlist_tiles",
    "shortlist_tiles_to_row_ids",
    "exact_shortlist_rejection_step",
    "CoastlineMTPDrafter",
    "DraftResult",
    "MTPStateHandle",
    "SpeculativeStep",
    "SpeculativeStats",
    "load_coastline_mtp",
    "speculative_stream_generate",
]
