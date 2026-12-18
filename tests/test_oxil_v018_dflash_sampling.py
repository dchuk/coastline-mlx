"""Unit and end-to-end parity tests for Wave 4 (oxil v0.1.8) Track 1 optimizations:

  1. `logits_tail_pruned` 3-stage GPU histogram pruner (`parallel_argmax.py`)
  2. All 6 fused Metal DFlash2 kernels (`dflash_kernels.py`) + circular `DFlashKvRing`
     + `mask_tiled_cache` single-anchor embedding
  3. P0.2 regression: `temp > 0` never truncates `k` or hair-trigger ejects DFlash2
  4. P0.3 lossless `presence_penalty` (greedy & stochastic) + optional `forward_argmax_top2` hook
  5. P1.3 all 6 `DFlashAdaptiveController` v0.1.8 rules + deferred ring taps on lookup streaks
  6. `rad1.py` `COASTLINE_RAD1_MAX_INDEX_TOKENS` cap + stochastic/greedy match-len gating
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from coastline_mlx.kernels.parallel_argmax import (
    QWEN4_VALID_VOCAB,
    QWEN4_VOCAB_SIZE,
    logits_tail_pruned,
    parallel_argmax_top2,
)
from coastline_mlx.mtp import StreamStep, stream_generate_tokens
from coastline_mlx.qwen4.dflash import (
    CODE_FENCE_IDS,
    DFLASH_CODE_REPROBE_INTERVAL,
    DFLASH_REPROBE_MAX_INTERVAL,
    DFLASH_REPROBE_MIN_INTERVAL,
    DFLASH_STOCHASTIC_EVAL_WINDOW,
    THINK_CLOSE_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    CoastlineQwen4DFlashDrafter,
    DFlashAdaptiveController,
    DFlashConfig,
    DFlashGroupedConv,
    DFlashKvRing,
    DFlashSpecStats,
    SelectedDraftPath,
    _penalized_argmax_from_pruned_row,
    _sparse_dist_from_raw_candidates,
    _verify_greedy_logits,
    _verify_stochastic_logits,
    compute_conf_truncated_props,
    speculative_stream_generate_qwen4_dflash,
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
from coastline_mlx.rad1 import (
    DEFAULT_RAD1_MAX_INDEX_TOKENS,
    EmpiricalSpecController,
    StatefulPromptLookup,
    propose_free_lookup,
    rad1_match_gate_enabled,
    rad1_max_index_tokens,
)


# ==============================================================================
# Shared Helpers & Synthetic Fixtures
# ==============================================================================


class _MiniLayerKV:
    def __init__(self) -> None:
        self.k: Optional[mx.array] = None
        self.v: Optional[mx.array] = None

    @property
    def state(self) -> List[mx.array]:
        out: List[mx.array] = []
        if self.k is not None:
            out.append(self.k)
        if self.v is not None:
            out.append(self.v)
        return out


class _MiniTargetCache:
    """Stateful KV cache with exact `rollback(keep, verify_len)`."""

    def __init__(self, num_layers: int) -> None:
        self.layers: List[_MiniLayerKV] = [_MiniLayerKV() for _ in range(num_layers)]
        self.offset: int = 0
        self.has_snapshot: bool = False

    def __iter__(self):
        return iter(self.layers)

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, idx: int) -> _MiniLayerKV:
        return self.layers[idx]

    def rollback(self, keep: int, verify_len: int) -> None:
        assert 1 <= keep <= verify_len
        assert self.offset >= verify_len
        trim = verify_len - keep
        if trim > 0:
            for layer_kv in self.layers:
                if layer_kv.k is not None and layer_kv.v is not None:
                    layer_kv.k = layer_kv.k[:, :, :-trim, :]
                    layer_kv.v = layer_kv.v[:, :, :-trim, :]
            self.offset -= trim
        self.has_snapshot = False


class _CallableLMHead:
    """Dense LM head callable with optional `forward_argmax_top2` hook instrumentation."""

    def __init__(self, weight: mx.array, *, expose_fused_top2: bool = False) -> None:
        self.weight = weight
        self.vocab_size = int(weight.shape[0])
        self.call_count: int = 0
        self.argmax_top2_count: int = 0
        if expose_fused_top2:
            self.forward_argmax_top2 = self._forward_argmax_top2  # type: ignore[method-assign]

    def __call__(self, hidden: mx.array) -> mx.array:
        self.call_count += 1
        return mx.matmul(hidden.astype(mx.float32), self.weight.T)

    def _forward_argmax_top2(self, hidden: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
        self.argmax_top2_count += 1
        logits = mx.matmul(hidden.astype(mx.float32), self.weight.T)
        return parallel_argmax_top2(logits, axis=-1)


class _MiniQwen4Target:
    """Deterministic causal target supporting both `stream_generate_tokens` and DFlash2 hooks."""

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        hidden_size: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        head_dim: int = 32,
        seed: int = 2026,
        expose_fused_top2: bool = False,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.embed_calls: List[Tuple[int, ...]] = []
        self.verify_lengths: List[int] = []

        mx.random.seed(seed)
        self._embed_w = (mx.random.normal((vocab_size, hidden_size)) * 0.25).astype(mx.float32)
        lm_w = (
            mx.random.normal((vocab_size, hidden_size)) * 0.30
            + mx.roll(self._embed_w, shift=1, axis=0) * 0.60
        ).astype(mx.float32)
        self.lm_head = _CallableLMHead(lm_w, expose_fused_top2=expose_fused_top2)
        self._final_norm = mx.ones((hidden_size,), dtype=mx.float32)

        self._layers: List[Dict[str, mx.array]] = []
        for _ in range(num_layers):
            self._layers.append(
                {
                    "in_norm": mx.ones((hidden_size,), dtype=mx.float32),
                    "q": (mx.random.normal((hidden_size, hidden_size)) * 0.12).astype(mx.float32),
                    "k": (mx.random.normal((hidden_size, hidden_size)) * 0.12).astype(mx.float32),
                    "v": (mx.random.normal((hidden_size, hidden_size)) * 0.12).astype(mx.float32),
                    "o": (mx.random.normal((hidden_size, hidden_size)) * 0.12).astype(mx.float32),
                    "mlp_norm": mx.ones((hidden_size,), dtype=mx.float32),
                    "w1": (mx.random.normal((hidden_size * 2, hidden_size)) * 0.12).astype(mx.float32),
                    "w2": (mx.random.normal((hidden_size, hidden_size * 2)) * 0.12).astype(mx.float32),
                }
            )
        mx.eval(
            self._embed_w,
            self.lm_head.weight,
            self._final_norm,
            *[v for layer in self._layers for v in layer.values()],
        )

    def make_cache(self) -> _MiniTargetCache:
        return _MiniTargetCache(self.num_layers)

    def embed_tokens(self, input_ids: mx.array) -> mx.array:
        self.embed_calls.append(tuple(int(s) for s in input_ids.shape))
        return self._embed_w[input_ids]

    def __call__(
        self,
        input_ids: mx.array,
        cache: Optional[_MiniTargetCache] = None,
        *,
        last_only: bool = False,
        variant: str = "auto",
    ) -> mx.array:
        del variant
        h = self.forward_hidden(input_ids, cache=cache, last_only=last_only)
        return self.lm_head(h)

    def forward_hidden(
        self,
        input_ids: mx.array,
        cache: Optional[_MiniTargetCache] = None,
        *,
        tap_layers: Optional[Sequence[int]] = None,
        tap_mode: str = "post_next_hc_mix",
        capture_snapshots: bool = False,
        last_only: bool = False,
        variant: str = "auto",
    ) -> Any:
        del tap_mode, variant
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        if capture_snapshots:
            self.verify_lengths.append(seq_len)
        h = self._embed_w[input_ids]
        pos_offset = cache.offset if cache is not None else 0
        tap_set = set(int(x) for x in tap_layers) if tap_layers else set()
        captured: Dict[int, mx.array] = {}

        if cache is not None and capture_snapshots:
            cache.has_snapshot = True

        for idx, lw in enumerate(self._layers):
            xn = mx.fast.rms_norm(h, lw["in_norm"], 1e-6)
            q = (
                mx.matmul(xn, lw["q"].T)
                .reshape(bsz, seq_len, self.num_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )
            k = (
                mx.matmul(xn, lw["k"].T)
                .reshape(bsz, seq_len, self.num_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )
            v = (
                mx.matmul(xn, lw["v"].T)
                .reshape(bsz, seq_len, self.num_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )

            q = mx.fast.rope(
                q, dims=self.head_dim, traditional=False, base=1e7, scale=1.0, offset=pos_offset
            )
            k = mx.fast.rope(
                k, dims=self.head_dim, traditional=False, base=1e7, scale=1.0, offset=pos_offset
            )

            if cache is not None:
                lkv = cache.layers[idx]
                if lkv.k is not None and lkv.v is not None:
                    k_full = mx.concatenate([lkv.k, k], axis=2)
                    v_full = mx.concatenate([lkv.v, v], axis=2)
                else:
                    k_full, v_full = k, v
                lkv.k = k_full
                lkv.v = v_full
            else:
                k_full, v_full = k, v

            mask = "causal" if seq_len > 1 else None
            attn = mx.fast.scaled_dot_product_attention(
                q, k_full, v_full, scale=self.scale, mask=mask
            )
            attn_merged = attn.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.hidden_size)
            h = h + mx.matmul(attn_merged, lw["o"].T)

            xm = mx.fast.rms_norm(h, lw["mlp_norm"], 1e-6)
            h = h + mx.matmul(nn.silu(mx.matmul(xm, lw["w1"].T)), lw["w2"].T)

            if idx in tap_set:
                captured[idx] = h

        if cache is not None:
            cache.offset += seq_len

        h_out = mx.fast.rms_norm(h, self._final_norm, 1e-6)
        if last_only and not tap_layers:
            return h_out[:, -1:, :]
        if tap_layers:
            taps = mx.concatenate([captured[int(li)] for li in tap_layers], axis=-1)
            return (h_out[:, -1:, :] if last_only else h_out), taps
        return h_out


def _make_dflash_weights(
    cfg: DFlashConfig,
    *,
    seed: int = 777,
    dtype: mx.Dtype = mx.bfloat16,
) -> Dict[str, mx.array]:
    mx.random.seed(seed)
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    n_q = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    d = cfg.head_dim
    taps = cfg.conv_kernel_size
    n_groups = h // cfg.conv_group_size if taps > 0 else 0
    r = cfg.selector_rank
    v = cfg.vocab_size
    k_taps = len(cfg.target_layer_ids)

    w: Dict[str, mx.array] = {
        "fc.weight": (mx.random.normal((h, k_taps * h)) * 0.05).astype(dtype),
        "hidden_norm.weight": mx.ones((h,), dtype=dtype),
        "norm.weight": mx.ones((h,), dtype=dtype),
        "candidate_selector.hidden_projection.weight": (
            mx.random.normal((r, h)) * 0.05
        ).astype(dtype),
        "candidate_selector.predecessor_codebook": (
            mx.random.normal((v, r)) * 0.05
        ).astype(dtype),
        "candidate_selector.successor_codebook": (
            mx.random.normal((v, r)) * 0.05
        ).astype(dtype),
    }
    for i in range(cfg.num_hidden_layers):
        lp = f"layers.{i}"
        w[f"{lp}.input_layernorm.weight"] = mx.ones((h,), dtype=dtype)
        w[f"{lp}.post_attention_layernorm.weight"] = mx.ones((h,), dtype=dtype)
        if taps > 0:
            for conv_name in ("attention_conv", "mlp_conv"):
                w[f"{lp}.{conv_name}.base_kernel"] = (
                    mx.random.normal((2, taps, h)) * 0.1
                ).astype(dtype)
                w[f"{lp}.{conv_name}.kernel_projection.weight"] = (
                    mx.random.normal((2 * taps * n_groups, h)) * 0.05
                ).astype(dtype)
        w[f"{lp}.self_attn.q_proj.weight"] = (
            mx.random.normal((n_q * d, h)) * 0.05
        ).astype(dtype)
        w[f"{lp}.self_attn.k_proj.weight"] = (
            mx.random.normal((n_kv * d, h)) * 0.05
        ).astype(dtype)
        w[f"{lp}.self_attn.v_proj.weight"] = (
            mx.random.normal((n_kv * d, h)) * 0.05
        ).astype(dtype)
        w[f"{lp}.self_attn.o_proj.weight"] = (
            mx.random.normal((h, n_q * d)) * 0.05
        ).astype(dtype)
        w[f"{lp}.self_attn.q_norm.weight"] = mx.ones((d,), dtype=dtype)
        w[f"{lp}.self_attn.k_norm.weight"] = mx.ones((d,), dtype=dtype)
        w[f"{lp}.mlp.gate_proj.weight"] = (mx.random.normal((inter, h)) * 0.05).astype(dtype)
        w[f"{lp}.mlp.up_proj.weight"] = (mx.random.normal((inter, h)) * 0.05).astype(dtype)
        w[f"{lp}.mlp.down_proj.weight"] = (mx.random.normal((h, inter)) * 0.05).astype(dtype)
    mx.eval(*w.values())
    return w


def _build_mini_drafter(
    *,
    vocab_size: int = 256,
    hidden_size: int = 128,
    num_layers: int = 2,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 32,
    block_size: int = 8,
    sliding_window: int = 64,
    target_layer_ids: Sequence[int] = (1, 3),
    quantize_q8: bool = False,
    seed: int = 777,
    dtype: mx.Dtype = mx.float32,
) -> CoastlineQwen4DFlashDrafter:
    cfg = DFlashConfig(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        num_hidden_layers=num_layers,
        intermediate_size=hidden_size * 2,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        sliding_window=sliding_window,
        is_causal=True,
        rope_theta=10_000_000.0,
        rms_norm_eps=1e-6,
        block_size=block_size,
        target_layer_ids=list(target_layer_ids),
        mask_token_id=vocab_size - 1,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=32,
        selector_top_k=8,
    )
    weights = _make_dflash_weights(cfg, seed=seed, dtype=dtype)
    drafter = CoastlineQwen4DFlashDrafter.from_weights(cfg, weights, quantize_q8=quantize_q8)
    mx.eval(drafter.state)
    return drafter


def _np_filtered_dist(
    logits_1d: np.ndarray,
    *,
    temp: float,
    top_k: int = 0,
    top_p: float = 1.0,
    seen: Optional[Set[int]] = None,
    presence_penalty: float = 0.0,
) -> Dict[int, float]:
    """Exact FP64 full-vocab reference filtered probability distribution."""
    vals = np.asarray(logits_1d, dtype=np.float64).copy()
    if presence_penalty != 0.0 and seen:
        for tid in seen:
            if 0 <= tid < vals.shape[0]:
                vals[tid] -= float(presence_penalty)
    pairs = [
        (i, float(vals[i])) for i in range(vals.shape[0]) if math.isfinite(float(vals[i]))
    ]
    pairs.sort(key=lambda item: (-item[1], item[0]))
    if 0 < top_k < len(pairs):
        pairs = pairs[:top_k]
    inv_t = 1.0 / max(float(temp), 1e-5)
    m = pairs[0][1]
    exps = [(tid, math.exp((v - m) * inv_t)) for tid, v in pairs]
    s = sum(w for _, w in exps)
    probs = [(tid, w / s) for tid, w in exps]
    if 0.0 < top_p < 1.0:
        cum = 0.0
        keep = len(probs)
        for idx, (_, p) in enumerate(probs):
            cum += p
            if cum >= top_p:
                keep = idx + 1
                break
        probs = probs[: max(1, keep)]
        norm = sum(p for _, p in probs)
        probs = [(tid, p / norm) for tid, p in probs]
    return {tid: p for tid, p in probs}


# ==============================================================================
# 1. `logits_tail_pruned` 3-Stage GPU Histogram Pruner Tests
# ==============================================================================


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize("top_k", [0, 20])
def test_logits_tail_pruned_topk0_and_topk20_parity(dtype: mx.Dtype, top_k: int) -> None:
    rng = np.random.default_rng(1001 + top_k)
    rows, vocab = 4, 16384
    temp = 0.8
    top_p = 0.95

    # Realistic peaked LLM distribution: bulk around -8, ~35 active peaks near [0..6].
    logits_np = rng.normal(-8.0, 1.5, size=(rows, vocab)).astype(np.float32)
    for r in range(rows):
        hot = rng.choice(vocab, size=35, replace=False)
        logits_np[r, hot] = rng.uniform(0.0, 6.0, size=35).astype(np.float32)

    logits_mx = mx.array(logits_np).astype(dtype)
    exact_np = np.asarray(logits_mx.astype(mx.float32), dtype=np.float32)

    c_ids, c_vals, c_cnts, ovf = logits_tail_pruned(
        logits_mx,
        top_k=top_k,
        temp=temp,
        presence_penalty=0.0,
        seen_len=0,
        max_cands=4096,
    )
    mx.eval(c_ids, c_vals, c_cnts, ovf)
    assert bool(ovf.item()) is False
    assert c_ids.shape == (rows, 4096) and c_ids.dtype == mx.int32
    assert c_vals.shape == (rows, 4096) and c_vals.dtype == mx.float32
    assert c_cnts.shape == (rows,) and c_cnts.dtype == mx.int32

    ids_rows = c_ids.tolist()
    vals_rows = c_vals.tolist()
    cnt_list = c_cnts.tolist()

    for r in range(rows):
        cnt = int(cnt_list[r])
        assert 0 < cnt <= 4096
        if top_k > 0:
            assert cnt >= top_k
        got_dist = dict(
            _sparse_dist_from_raw_candidates(
                ids_rows[r], vals_rows[r], cnt, temp=temp, top_p=top_p, top_k=top_k
            )
        )
        ref_dist = _np_filtered_dist(exact_np[r], temp=temp, top_k=top_k, top_p=top_p)
        all_keys = set(got_dist.keys()) | set(ref_dist.keys())
        max_diff = max(abs(got_dist.get(k, 0.0) - ref_dist.get(k, 0.0)) for k in all_keys)
        assert max_diff < 1e-4, f"row={r} top_k={top_k} dtype={dtype} max_diff={max_diff}"


def test_logits_tail_pruned_presence_penalty_greedy_and_stochastic() -> None:
    rng = np.random.default_rng(2026)
    rows, vocab = 3, 8192
    penalty = 1.5
    seen_set = set(range(10, 35))  # 25 seen tokens

    logits_np = rng.normal(-6.0, 1.0, size=(rows, vocab)).astype(np.float32)
    # Put strong seen tokens on top AND an unseen runner-up within penalty distance, plus a tie.
    for r in range(rows):
        logits_np[r, 10] = 5.0   # penalized -> 3.5
        logits_np[r, 15] = 4.9   # penalized -> 3.4
        logits_np[r, 200] = 3.6  # unseen -> wins greedy!
        logits_np[r, 150] = 3.6 if r == 1 else 3.55  # row 1 tests lowest-ID tie-break (150 < 200)
        for j in range(25):
            logits_np[r, 300 + j] = 2.0 + 0.05 * j

    logits_mx = mx.array(logits_np, dtype=mx.float32)

    # A. Greedy (`temp=0.0, presence_penalty=1.5`)
    c_ids, c_vals, c_cnts, ovf = logits_tail_pruned(
        logits_mx,
        top_k=0,
        temp=0.0,
        presence_penalty=penalty,
        seen_len=len(seen_set),
        max_cands=4096,
    )
    mx.eval(c_ids, c_vals, c_cnts, ovf)
    assert bool(ovf.item()) is False
    for r in range(rows):
        cnt = int(c_cnts[r].item())
        assert 0 < cnt <= 4096
        tok, v1, v2 = _penalized_argmax_from_pruned_row(
            c_ids[r].tolist(), c_vals[r].tolist(), cnt, seen_set, penalty
        )
        pen_row = logits_np[r].copy()
        for sid in seen_set:
            pen_row[sid] -= penalty
        ref_order = sorted(range(vocab), key=lambda i: (-float(pen_row[i]), i))
        assert tok == ref_order[0]
        assert v1 == pytest.approx(float(pen_row[ref_order[0]]), abs=1e-5)
        assert v2 == pytest.approx(float(pen_row[ref_order[1]]), abs=1e-5)
        if r == 1:
            assert tok == 150  # lowest-ID tie-break between 150 and 200

    # B. Stochastic (`temp=0.8, top_k=20, presence_penalty=1.5`)
    s_ids, s_vals, s_cnts, s_ovf = logits_tail_pruned(
        logits_mx,
        top_k=20,
        temp=0.8,
        presence_penalty=penalty,
        seen_len=len(seen_set),
        max_cands=4096,
    )
    mx.eval(s_ids, s_vals, s_cnts, s_ovf)
    assert bool(s_ovf.item()) is False
    for r in range(rows):
        cnt = int(s_cnts[r].item())
        got = dict(
            _sparse_dist_from_raw_candidates(
                s_ids[r].tolist(),
                s_vals[r].tolist(),
                cnt,
                temp=0.8,
                top_p=0.95,
                top_k=20,
                seen_set=seen_set,
                penalty=penalty,
            )
        )
        ref = _np_filtered_dist(
            logits_np[r],
            temp=0.8,
            top_k=20,
            top_p=0.95,
            seen=seen_set,
            presence_penalty=penalty,
        )
        assert set(got.keys()) == set(ref.keys())
        for k in ref:
            assert got[k] == pytest.approx(ref[k], abs=1e-5)


def test_logits_tail_pruned_valid_vocab_qwen4_248077_zero_copy() -> None:
    rng = np.random.default_rng(4242)
    rows = 2
    logits_np = np.full((rows, QWEN4_VOCAB_SIZE), -12.0, dtype=np.float32)
    # Place valid winners inside `0 ..< 248077`
    logits_np[0, 12345] = 8.5
    logits_np[0, 248076] = 8.0  # last valid Qwen4 token
    logits_np[1, 77] = 7.25
    logits_np[1, 100000] = 6.75
    # Poison reserved tail `[248077 .. 248320)` with huge logits and NaN
    logits_np[:, QWEN4_VALID_VOCAB:] = 1e4
    logits_np[0, QWEN4_VALID_VOCAB + 3] = float("nan")
    logits_np[1, QWEN4_VOCAB_SIZE - 1] = float("inf")

    logits_bf16 = mx.array(logits_np).astype(mx.bfloat16)
    c_ids, c_vals, c_cnts, ovf = logits_tail_pruned(
        logits_bf16,
        top_k=16,
        temp=0.7,
        valid_vocab=QWEN4_VALID_VOCAB,
        max_cands=4096,
    )
    mx.eval(c_ids, c_vals, c_cnts, ovf)
    assert bool(ovf.item()) is False
    for r in range(rows):
        cnt = int(c_cnts[r].item())
        assert 0 < cnt <= 4096
        ids = c_ids[r].tolist()[:cnt]
        vals = c_vals[r].tolist()[:cnt]
        assert all(0 <= tid < QWEN4_VALID_VOCAB for tid in ids)
        top_tid = max(zip(vals, [-i for i in ids]))
        expected_top = 12345 if r == 0 else 77
        assert -top_tid[1] == expected_top
        if r == 0:
            assert 248076 in ids


def test_logits_tail_pruned_overflow_ineligible_and_cpu_fallback() -> None:
    # 1. Negative penalty signals clean fallback (`overflow=True`)
    x = mx.zeros((2, 1024), dtype=mx.float32)
    _, _, cnts_neg, ovf_neg = logits_tail_pruned(x, top_k=10, temp=0.8, presence_penalty=-0.5)
    mx.eval(cnts_neg, ovf_neg)
    assert bool(ovf_neg.item()) is True
    assert all(int(c) > 4096 for c in cnts_neg.tolist())

    # 2. `penalty > 0, seen_len > 0, temp > 0, top_k == 0` signals fallback (`overflow=True`)
    _, _, _, ovf_tk0 = logits_tail_pruned(
        x, top_k=0, temp=0.8, presence_penalty=1.2, seen_len=5
    )
    mx.eval(ovf_tk0)
    assert bool(ovf_tk0.item()) is True

    # 3. Flat logits exceeding `max_cands` trigger exact overflow detection
    flat = mx.zeros((1, 1024), dtype=mx.float32)
    _, _, cnts_flat, ovf_flat = logits_tail_pruned(
        flat, top_k=0, temp=1.0, max_cands=128
    )
    mx.eval(cnts_flat, ovf_flat)
    assert bool(ovf_flat.item()) is True
    assert int(cnts_flat[0].item()) == 1024

    # 4. CPU fallback parity against GPU Metal path
    rng = np.random.default_rng(77)
    arr_np = rng.normal(-5.0, 1.2, size=(2, 2048)).astype(np.float32)
    arr_np[0, 512] = 6.0
    arr_np[1, 1024] = 5.5
    arr_mx = mx.array(arr_np, dtype=mx.float32)

    g_ids, g_vals, g_cnts, g_ovf = logits_tail_pruned(
        arr_mx, top_k=12, temp=0.7, valid_vocab=1800, max_cands=512
    )
    mx.eval(g_ids, g_vals, g_cnts, g_ovf)

    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        c_ids, c_vals, c_cnts, c_ovf = logits_tail_pruned(
            arr_mx, top_k=12, temp=0.7, valid_vocab=1800, max_cands=512
        )
        mx.eval(c_ids, c_vals, c_cnts, c_ovf)
    finally:
        mx.set_default_device(prev_dev)

    assert bool(g_ovf.item()) == bool(c_ovf.item()) is False
    for r in range(2):
        gc = int(g_cnts[r].item())
        cc = int(c_cnts[r].item())
        assert gc == cc
        g_map = dict(zip(g_ids[r].tolist()[:gc], g_vals[r].tolist()[:gc]))
        c_map = dict(zip(c_ids[r].tolist()[:cc], c_vals[r].tolist()[:cc]))
        assert set(g_map.keys()) == set(c_map.keys())
        for k in g_map:
            assert g_map[k] == pytest.approx(c_map[k], abs=1e-5)


# ==============================================================================
# 2. All 6 `dflash_kernels.py` Metal Kernels + Circular Ring + `mask_tiled_cache`
# ==============================================================================


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize("taps,seq_len", [(2, 8), (2, 1), (3, 6)])
def test_dflash_grouped_conv_packed_metal_parity_and_fused_residual(
    dtype: mx.Dtype, taps: int, seq_len: int
) -> None:
    rng = np.random.default_rng(300 + taps * 13 + seq_len)
    num_groups, group_size = 8, 16
    hidden = num_groups * group_size

    x_np = rng.normal(0.0, 0.5, size=(1, seq_len, hidden)).astype(np.float32)
    proj_np = rng.normal(0.0, 0.2, size=(1, seq_len, 2 * taps * num_groups)).astype(np.float32)
    base_np = rng.normal(0.0, 0.3, size=(2, taps, hidden)).astype(np.float32)
    res_np = rng.normal(0.0, 0.5, size=(1, seq_len, hidden)).astype(np.float32)

    x_mx = mx.array(x_np).astype(dtype)
    proj_mx = mx.array(proj_np).astype(dtype)
    base_mx = mx.array(base_np, dtype=mx.float32)
    res_mx = mx.array(res_np).astype(dtype)

    # Exact MLX unfused reference
    coeffs = proj_mx.astype(mx.float32).reshape(seq_len, 2, taps, num_groups)
    x_f32 = x_mx.astype(mx.float32).reshape(seq_len, num_groups, group_size)

    def _ref(side: int, residual: Optional[mx.array] = None) -> mx.array:
        b4 = base_mx[side].reshape(1, taps, num_groups, group_size)
        w = b4 + coeffs[:, side, :, :, None]
        out = w[:, 0] * x_f32
        for j in range(1, min(taps, seq_len)):
            zeros = mx.zeros((j, num_groups, group_size), dtype=mx.float32)
            out = out + mx.concatenate([zeros, w[j:, j] * x_f32[:-j]], axis=0)
        y = out.reshape(1, seq_len, hidden).astype(dtype)
        return (residual + y) if residual is not None else y

    y0_got = dflash_grouped_conv_packed(x_mx, proj_mx, base_mx, side=0)
    y1_got = dflash_grouped_conv_packed(x_mx, proj_mx, base_mx[1], side=1)
    y1_res_got = dflash_grouped_conv_packed(
        x_mx,
        proj_mx,
        base_mx[1].reshape(1, taps, num_groups, group_size),
        side=1,
        residual=res_mx,
    )
    y0_ref = _ref(0)
    y1_ref = _ref(1)
    y1_res_ref = _ref(1, res_mx)
    mx.eval(y0_got, y1_got, y1_res_got, y0_ref, y1_ref, y1_res_ref)

    tol = 1e-5 if dtype == mx.float32 else 2e-2
    for got, ref in ((y0_got, y0_ref), (y1_got, y1_ref), (y1_res_got, y1_res_ref)):
        assert got.dtype == dtype and got.shape == (1, seq_len, hidden)
        diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
        assert diff < tol, f"dtype={dtype} taps={taps} L={seq_len} diff={diff}"


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rope_offset", [0, 37, 1025])
def test_dflash_qkv_prep_and_ctx_kv_prep_metal_parity(
    dtype: mx.Dtype, rope_offset: int
) -> None:
    rng = np.random.default_rng(400 + rope_offset)
    n_q, n_kv, d = 16, 2, 128
    l_seq = 8
    theta = 10_000_000.0
    eps = 1e-6

    qkv_mx = mx.array(rng.normal(0.0, 0.5, size=(1, l_seq, (n_q + 2 * n_kv) * d))).astype(dtype)
    q_nw = mx.array(rng.uniform(0.5, 1.5, size=(d,))).astype(dtype)
    k_nw = mx.array(rng.uniform(0.5, 1.5, size=(d,))).astype(dtype)

    q_got, k_got, v_got = dflash_qkv_prep(
        qkv_mx, q_nw, k_nw, rope_offset, n_q, n_kv, d, theta, eps=eps
    )
    # Reference
    qw, kvw = n_q * d, n_kv * d
    q_ref = mx.fast.rope(
        mx.fast.rms_norm(qkv_mx[:, :, :qw].reshape(1, l_seq, n_q, d), q_nw, eps).transpose(0, 2, 1, 3),
        dims=d,
        traditional=False,
        base=theta,
        scale=1.0,
        offset=rope_offset,
    )
    k_ref = mx.fast.rope(
        mx.fast.rms_norm(qkv_mx[:, :, qw : qw + kvw].reshape(1, l_seq, n_kv, d), k_nw, eps).transpose(0, 2, 1, 3),
        dims=d,
        traditional=False,
        base=theta,
        scale=1.0,
        offset=rope_offset,
    )
    v_ref = qkv_mx[:, :, qw + kvw :].reshape(1, l_seq, n_kv, d).transpose(0, 2, 1, 3)

    # Also test `dflash_ctx_kv_prep`
    kv_only = qkv_mx[:, :, qw:]
    ck_got, cv_got = dflash_ctx_kv_prep(kv_only, k_nw, rope_offset, n_kv, d, theta, eps=eps)
    mx.eval(q_got, k_got, v_got, q_ref, k_ref, v_ref, ck_got, cv_got)

    # `dflash_qkv_prep` uses `precise::cos/sin` vs MLX `mx.fast.rope` SFU `fast::cos/sin` (~2.3e-4 at pos=1025);
    # BF16 1 ULP around magnitude 4.0 is 0.03125.
    tol = 5e-4 if dtype == mx.float32 else 5e-2
    for got, ref, name in (
        (q_got, q_ref, "q"),
        (k_got, k_ref, "k"),
        (v_got, v_ref, "v"),
        (ck_got, k_ref, "ctx_k"),
        (cv_got, v_ref, "ctx_v"),
    ):
        assert got.dtype == dtype and got.shape == ref.shape
        diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
        assert diff < tol, f"{name} dtype={dtype} offset={rope_offset} diff={diff}"


@pytest.mark.parametrize("ctx_len,cap", [(64, 128), (600, 1024), (0, 64)])
@pytest.mark.parametrize("is_causal", [True, False])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_dflash_ring_attn_splits1_splits4_and_circular_invariance(
    ctx_len: int, cap: int, is_causal: bool, dtype: mx.Dtype
) -> None:
    rng = np.random.default_rng(500 + ctx_len + int(is_causal))
    h_kv, h_q, d, blk_len = 2, 16, 128, 8
    scale = d**-0.5

    q = mx.array(rng.normal(0.0, 0.3, size=(1, h_q, blk_len, d))).astype(dtype)
    ring_k = mx.array(rng.normal(0.0, 0.3, size=(1, h_kv, cap, d))).astype(dtype)
    ring_v = mx.array(rng.normal(0.0, 0.3, size=(1, h_kv, cap, d))).astype(dtype)
    blk_k = mx.array(rng.normal(0.0, 0.3, size=(1, h_kv, blk_len, d))).astype(dtype)
    blk_v = mx.array(rng.normal(0.0, 0.3, size=(1, h_kv, blk_len, d))).astype(dtype)

    got = dflash_ring_attn(
        q, ring_k, ring_v, blk_k, blk_v, ctx_len, scale, is_causal=is_causal
    )
    if ctx_len > 0:
        k_full = mx.concatenate([ring_k[:, :, :ctx_len, :], blk_k], axis=2)
        v_full = mx.concatenate([ring_v[:, :, :ctx_len, :], blk_v], axis=2)
    else:
        k_full, v_full = blk_k, blk_v
    ref = (
        mx.fast.scaled_dot_product_attention(
            q, k_full, v_full, scale=scale, mask=("causal" if is_causal else None)
        )
        .transpose(0, 2, 1, 3)
        .reshape(1, blk_len, h_q * d)
    )
    mx.eval(got, ref)
    assert got.dtype == dtype and got.shape == (1, blk_len, h_q * d)
    diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    # MMA uses FP16 inputs + FP32 accumulation
    assert diff < (2e-2 if dtype == mx.bfloat16 else 5e-3), f"ctx={ctx_len} diff={diff}"

    # Verify circular-ring permutation invariance on full ring (`ctx_len == 600` rotated)
    if ctx_len >= 64 and is_causal and dtype == mx.bfloat16:
        shift = 19
        active_k = ring_k[:, :, :ctx_len, :]
        active_v = ring_v[:, :, :ctx_len, :]
        rot_k = mx.concatenate([active_k[:, :, shift:, :], active_k[:, :, :shift, :]], axis=2)
        rot_v = mx.concatenate([active_v[:, :, shift:, :], active_v[:, :, :shift, :]], axis=2)
        got_rot = dflash_ring_attn(
            q, rot_k, rot_v, blk_k, blk_v, ctx_len, scale, is_causal=True
        )
        mx.eval(got_rot)
        perm_diff = float(
            mx.max(mx.abs(got_rot.astype(mx.float32) - got.astype(mx.float32))).item()
        )
        assert perm_diff < 2e-2, f"Circular permutation invariance diff={perm_diff}"


def test_dflash_ring_attn_g13_bf16_to_fp16_overflow_clamping() -> None:
    """BF16 inputs exceeding FP16 max (`65504`) must clamp cleanly instead of producing NaN/Inf."""
    h_kv, h_q, d, blk_len, cap = 2, 16, 128, 4, 32
    q = mx.full((1, h_q, blk_len, d), 1.0, dtype=mx.bfloat16)
    ring_k = mx.full((1, h_kv, cap, d), 1e6, dtype=mx.bfloat16)  # > 65504 in BF16!
    ring_v = mx.full((1, h_kv, cap, d), -1e6, dtype=mx.bfloat16)
    blk_k = mx.full((1, h_kv, blk_len, d), 0.5, dtype=mx.bfloat16)
    blk_v = mx.full((1, h_kv, blk_len, d), 0.25, dtype=mx.bfloat16)

    out = dflash_ring_attn(q, ring_k, ring_v, blk_k, blk_v, 16, d**-0.5, is_causal=True)
    mx.eval(out)
    out_np = np.asarray(out.astype(mx.float32))
    assert np.all(np.isfinite(out_np)), "BF16->FP16 clamping failed: produced NaN/Inf!"


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_dflash_pair_from_cands_metal_parity(dtype: mx.Dtype) -> None:
    rng = np.random.default_rng(606)
    s_dim, k_dim, rank, vocab = 7, 16, 256, 512
    anchor = 42

    cand_ids = mx.array(rng.integers(0, vocab, size=(s_dim, k_dim)), dtype=mx.int32)
    h_proj = mx.array(rng.normal(0.0, 0.3, size=(s_dim, rank))).astype(dtype)
    pred_cb = mx.array(rng.normal(0.0, 0.3, size=(vocab, rank))).astype(dtype)
    succ_cb = mx.array(rng.normal(0.0, 0.3, size=(vocab, rank))).astype(dtype)

    got = dflash_pair_from_cands(cand_ids, h_proj, pred_cb, succ_cb, anchor_id=anchor)

    anchor_row = mx.full((1, k_dim), anchor, dtype=mx.int32)
    pred_t = mx.concatenate([anchor_row, cand_ids[:-1]], axis=0)
    preds = pred_cb[pred_t]
    succs = succ_cb[cand_ids]
    ref = mx.matmul(preds * h_proj.reshape(s_dim, 1, rank), succs.transpose(0, 2, 1)).astype(
        mx.float32
    )
    mx.eval(got, ref)
    assert got.dtype == mx.float32 and got.shape == (s_dim, k_dim, k_dim)
    # `dflash_qkv_prep` uses `precise::cos/sin` vs MLX `mx.fast.rope` SFU `fast::cos/sin` (~2.3e-4 at pos=1025);
    # BF16 1 ULP around magnitude 4.0 is 0.03125.
    tol = 5e-4 if dtype == mx.float32 else 5e-2
    diff = float(mx.max(mx.abs(got - ref)).item())
    assert diff < tol, f"pair_from_cands dtype={dtype} diff={diff}"


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_dflash_swiglu_split_metal_parity_and_stability(dtype: mx.Dtype) -> None:
    rng = np.random.default_rng(707)
    arr_np = rng.normal(0.0, 2.0, size=(1, 8, 2 * 512)).astype(np.float32)
    # Inject extreme negative & positive gate values to verify overflow-safe sigmoid
    arr_np[0, 0, 0] = -1000.0
    arr_np[0, 0, 1] = 1000.0
    arr_np[0, 0, 512] = 1.0
    arr_np[0, 0, 513] = 0.25

    gu = mx.array(arr_np).astype(dtype)
    got = dflash_swiglu_split(gu)
    g, u = mx.split(gu, 2, axis=-1)
    ref = nn.silu(g) * u
    mx.eval(got, ref)

    assert got.dtype == dtype and got.shape == (1, 8, 512)
    got_f32 = np.asarray(got.astype(mx.float32))
    ref_f32 = np.asarray(ref.astype(mx.float32))
    assert np.all(np.isfinite(got_f32))
    if dtype == mx.float32:
        diff = float(np.max(np.abs(got_f32 - ref_f32)))
        assert diff < 1e-4, f"swiglu dtype={dtype} diff={diff}"
    else:
        # Extreme gate=1000.0 * u=0.25 -> 250.0 (BF16 1 ULP at 20..250 is 0.125..2.0).
        np.testing.assert_allclose(got_f32, ref_f32, rtol=2e-2, atol=5e-2)


def test_circular_kv_ring_rewind_fused_drafter_parity_and_mask_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise ALL 6 fused Metal kernels inside `CoastlineQwen4DFlashDrafter` (`D=128, GQA=8`),
    circular `DFlashKvRing` wraparound + CoW-safe `snapshot`/`rewind`, and `mask_tiled_cache`."""
    drafter = _build_mini_drafter(
        vocab_size=256,
        hidden_size=256,
        num_layers=2,
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=128,
        block_size=4,
        sliding_window=24,  # max_ctx_tokens = 20
        target_layer_ids=(1, 3),
        quantize_q8=False,
        seed=909,
        dtype=mx.bfloat16,
    )
    target = _MiniQwen4Target(
        vocab_size=256, hidden_size=256, num_layers=4, num_heads=8, head_dim=32, seed=909
    )

    ring = drafter.make_ring()
    assert ring.max_ctx_tokens == 20
    tap_w = len(drafter.config.target_layer_ids) * drafter.config.hidden_size

    mx.random.seed(123)
    taps_10 = mx.random.normal((1, 10, tap_w)).astype(mx.bfloat16)
    taps_15 = mx.random.normal((1, 15, tap_w)).astype(mx.bfloat16)

    # 1. Append 10 -> preallocated circular buffer `[1, 1, 20, 128]`, `ctx_len=10, write_head=10`
    drafter.append_context_hidden(taps_10, ring)
    assert ring.seq_pos == 10 and ring.ctx_len == 10 and ring.write_head == 10
    assert ring.layers[0][0] is not None
    assert tuple(int(s) for s in ring.layers[0][0].shape) == (1, 1, 20, 128)

    snap_10 = ring.snapshot()
    snap_k0_copy = np.asarray(snap_10.layers[0][0].astype(mx.float32)).copy()  # type: ignore[union-attr]

    # 2. Append 15 -> circular wraparound (`10 + 15 = 25 > 20`): `ctx_len=20, write_head=5`
    drafter.append_context_hidden(taps_15, ring)
    assert ring.seq_pos == 25 and ring.ctx_len == 20 and ring.write_head == 5
    assert tuple(int(s) for s in ring.layers[0][0].shape) == (1, 1, 20, 128)  # type: ignore[union-attr]

    # CoW safety: snapshot was NOT mutated by subsequent circular slice writes!
    after_snap_k0 = np.asarray(snap_10.layers[0][0].astype(mx.float32))  # type: ignore[union-attr]
    assert np.array_equal(snap_k0_copy, after_snap_k0)

    # 3. Fused vs Unfused `propose_block` parity on wrapped circular ring
    monkeypatch.setenv("COASTLINE_DFLASH_FUSED_KERNELS", "1")
    assert dflash_fused_kernels_enabled() is True
    target.embed_calls.clear()
    path_fused = drafter.propose_block(target, anchor_tok=12, ring=ring, temp=0.0)
    # First call embeds anchor (1, 1) + caches MASK (1, 1)
    assert drafter.mask_tiled_cache is not None
    assert tuple(int(s) for s in drafter.mask_tiled_cache[1].shape) == (1, 3, 256)
    target.embed_calls.clear()
    path_fused_2 = drafter.propose_block(target, anchor_tok=12, ring=ring, temp=0.0)
    # Second call embeds ONLY the single anchor token `(1, 1)`!
    assert target.embed_calls == [(1, 1)]
    assert path_fused.tokens == path_fused_2.tokens

    monkeypatch.setenv("COASTLINE_DFLASH_FUSED_KERNELS", "0")
    assert dflash_fused_kernels_enabled() is False
    path_unfused = drafter.propose_block(target, anchor_tok=12, ring=ring, temp=0.0)
    assert path_fused.candidate_ids[0][:4] == path_unfused.candidate_ids[0][:4]

    # 4. O(1) rewind restores exact pre-wraparound ring state
    ring.rewind(snap_10)
    assert ring.seq_pos == 10 and ring.ctx_len == 10 and ring.write_head == 10
    assert np.array_equal(
        np.asarray(ring.layers[0][0].astype(mx.float32)),  # type: ignore[union-attr]
        snap_k0_copy,
    )


# ==============================================================================
# 3. P0.2 Regression: `temp > 0` Non-Throttling & Non-Ejection Tests
# ==============================================================================


def test_p02_compute_conf_truncated_props_never_truncates_when_stochastic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COASTLINE_DFLASH_CONF_TRUNC", "1")
    ctrl = DFlashAdaptiveController(first_token=10, enabled=True, stochastic=True)
    rad1 = EmpiricalSpecController()

    # Stochastic (`temp > 0`): MUST NEVER truncate even with terrible slot0_prob & 0 margin!
    assert (
        compute_conf_truncated_props(
            7,
            slot0_prob=0.02,
            last_top2_margin=0.0,
            rad1_ctrl=rad1,
            controller=ctrl,
            temp=0.8,
        )
        == 7
    )
    # Greedy (`temp <= 0`): allowed to truncate when confidence and margin are low
    assert (
        compute_conf_truncated_props(
            7,
            slot0_prob=0.02,
            last_top2_margin=0.0,
            rad1_ctrl=None,
            controller=DFlashAdaptiveController(first_token=10, enabled=True, stochastic=False),
            temp=0.0,
        )
        <= 2
    )


def test_p02_stochastic_never_throttles_k_or_hair_trigger_ejects_on_consecutive_zeros(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COASTLINE_DFLASH_CONF_TRUNC", "1")
    target = _MiniQwen4Target(vocab_size=256, hidden_size=128, seed=2026)
    base_drafter = _build_mini_drafter(vocab_size=256, hidden_size=128, block_size=8, seed=777)

    class _LowConfZeroAcceptDrafter:
        def __init__(self, base: CoastlineQwen4DFlashDrafter) -> None:
            self.base = base
            self.config = base.config
            self.tap_mode = base.tap_mode

        def make_ring(self) -> DFlashKvRing:
            return self.base.make_ring()

        def append_context_hidden(
            self, target_hidden: mx.array, ring: DFlashKvRing, *, lazy: bool = False
        ) -> None:
            self.base.append_context_hidden(target_hidden, ring, lazy=lazy)

        def propose_block(self, *args: Any, **kwargs: Any) -> SelectedDraftPath:
            # Propose token 255 with tiny `slot0_prob=0.03` and disjoint support so `top_k=5` rejects.
            k = self.config.num_proposals
            return SelectedDraftPath(
                tokens=[255] * k,
                candidate_ids=[[255]] * k,
                q_rows=[[1.0]] * k,
                slot0_prob=0.03,
            )

    # Make token 255 strictly impossible under target logits (independent of hidden sign)
    # so every draft rejects at slot 0.
    base_lm_head = target.lm_head

    class _MaskTok255LMHead:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.vocab_size = inner.vocab_size

        def __call__(self, hidden: mx.array) -> mx.array:
            logits = self._inner(hidden)
            bias = mx.zeros((self.vocab_size,), dtype=logits.dtype)
            bias = bias.at[255].add(-1e4)
            return logits + bias

    target.lm_head = _MaskTok255LMHead(base_lm_head)  # type: ignore[assignment]

    drafter = _LowConfZeroAcceptDrafter(base_drafter)
    prompt = [1, 2, 3, 4, 5, 6]
    stats = DFlashSpecStats()
    mx.random.seed(42)
    # 1 first token + 5 speculative cycles (6 tokens total -> every cycle has remaining > 7 -> active_props=7)
    steps = list(
        speculative_stream_generate_qwen4_dflash(
            target,
            drafter,  # type: ignore[arg-type]
            prompt,
            max_tokens=14,
            temp=0.8,
            top_p=0.95,
            top_k=5,
            adaptive_l1=True,
            enable_rad1=True,
            stats_out=stats,
        )
    )
    assert len(steps) == 14
    # First 6 verify cycles have remaining >= 8, so verify_len MUST stay full `8` (never truncated!)
    assert len(target.verify_lengths) >= 5
    assert all(vl == 8 for vl in target.verify_lengths[:5]), (
        f"Stochastic verify_len was throttled: {target.verify_lengths[:5]}"
    )
    # Despite >= 5 consecutive 0-accept cycles, stochastic hysteresis (`window=10, streak>=2`)
    # MUST NOT hair-trigger eject DFlash2 to L=1!
    assert stats.l1_fallback_steps <= 1  # at most the final `remaining == 1` token!
    assert stats.dflash_cycles >= 5


# ==============================================================================
# 4. P0.3 Lossless `presence_penalty` & Optional `forward_argmax_top2` Hook
# ==============================================================================


@pytest.mark.parametrize("presence_penalty", [1.5, -0.5])
@pytest.mark.parametrize("adaptive_l1", [False, True])
def test_p03_presence_penalty_greedy_bit_exact_vs_stream_generate_tokens(
    presence_penalty: float, adaptive_l1: bool
) -> None:
    target = _MiniQwen4Target(vocab_size=256, hidden_size=128, seed=31415)
    drafter = _build_mini_drafter(vocab_size=256, hidden_size=128, seed=27182)
    prompt = [4, 19, 42, 88, 120, 7, 55]
    max_tokens = 24

    plain_steps = list(
        stream_generate_tokens(
            target,  # type: ignore[arg-type]
            prompt,
            max_tokens=max_tokens,
            temp=0.0,
            presence_penalty=presence_penalty,
        )
    )
    ref_tokens = [s.token for s in plain_steps]

    # Scripted drafter exercising 0, partial, repeated-token, and full acceptance blocks!
    class _ScriptedDrafter:
        def __init__(self, base: CoastlineQwen4DFlashDrafter) -> None:
            self.base = base
            self.config = base.config
            self.tap_mode = base.tap_mode
            self._cycle = 0

        def make_ring(self) -> DFlashKvRing:
            return self.base.make_ring()

        def append_context_hidden(
            self, target_hidden: mx.array, ring: DFlashKvRing, *, lazy: bool = False
        ) -> None:
            self.base.append_context_hidden(target_hidden, ring, lazy=lazy)

        def propose_block(self, target_model: Any, anchor_tok: int, ring: DFlashKvRing, **kw: Any) -> SelectedDraftPath:
            real = self.base.propose_block(target_model, anchor_tok, ring, **kw)
            want_acc = [0, 3, 7, 2][self._cycle % 4]
            self._cycle += 1
            cur_pos = (ring.seq_pos - len(prompt)) + 1
            props = []
            for j in range(self.config.num_proposals):
                idx = cur_pos + j
                t = ref_tokens[idx] if idx < len(ref_tokens) else 0
                props.append(t if j < want_acc else ((t + 1) % 256))
            return SelectedDraftPath(
                tokens=props,
                candidate_ids=real.candidate_ids,
                q_rows=real.q_rows,
                slot0_prob=real.slot0_prob,
            )

    cache_state: Dict[str, Any] = {}
    spec_steps = list(
        speculative_stream_generate_qwen4_dflash(
            target,
            _ScriptedDrafter(drafter),  # type: ignore[arg-type]
            prompt,
            max_tokens=max_tokens,
            temp=0.0,
            presence_penalty=presence_penalty,
            adaptive_l1=adaptive_l1,
            cache_state_out=cache_state,
        )
    )
    assert [s.token for s in spec_steps] == ref_tokens
    assert cache_state["ring_seq_pos"] == cache_state["cache_offset"]


def test_p03_verify_greedy_logits_repeated_draft_penalized_once_and_tiebreak() -> None:
    """Verify row `r` penalizes `base_seen | set(drafts[:r])` ONCE per unique token + lowest-ID tie-break."""
    vocab = 64
    logits = np.full((1, 4, vocab), -10.0, dtype=np.float32)
    # base_seen = {5}, drafts = [10, 10, 20], penalty = 2.0
    # Row 0 (seen={5}): token 5 raw=6.0 -> 4.0, token 10 raw=5.0 -> 5.0 (accepted!)
    logits[0, 0, 5] = 6.0
    logits[0, 0, 10] = 5.0
    # Row 1 (seen={5, 10}): token 10 raw=6.5 -> 4.5, token 12 raw=4.4 -> 4.4 -> 10 accepted again!
    logits[0, 1, 10] = 6.5
    logits[0, 1, 12] = 4.4
    # Row 2 (seen={5, 10} — NOT penalized twice for duplicate 10!):
    # token 10 raw=6.0 -> 4.0 (would be 2.0 if double-penalized!), token 20 raw=4.0 -> 4.0!
    # Lowest-ID tie-break picks 10 (< 20), rejecting draft 20!
    logits[0, 2, 10] = 6.0
    logits[0, 2, 20] = 4.0
    logits[0, 3, 30] = 5.0

    n_acc, bonus, margin = _verify_greedy_logits(
        mx.array(logits),
        None,
        drafts=[10, 10, 20],
        presence_penalty=2.0,
        seen_tokens={5},
    )
    assert n_acc == 2
    assert bonus == 10  # tie between 10 (4.0) and 20 (4.0) -> lowest ID 10 wins!
    assert margin == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("top_k", [10, 0])
@pytest.mark.parametrize("presence_penalty", [1.5, -0.5])
def test_p03_verify_stochastic_logits_presence_penalty_exact_marginal(
    top_k: int, presence_penalty: float
) -> None:
    """Monte Carlo verification that `_verify_stochastic_logits` preserves the exact penalized
    target distribution under Leviathan rejection sampling for both `top_k > 0` and `top_k == 0`."""
    vocab = 32
    temp = 0.9
    top_p = 0.92
    seen = {2, 5}
    rng_np = np.random.default_rng(1234 + top_k)
    row0 = rng_np.normal(0.0, 1.2, size=(vocab,)).astype(np.float32)
    row0[2] = 2.5
    row0[5] = 2.2
    row0[7] = 1.6
    row0[9] = 1.4
    row1 = np.zeros((vocab,), dtype=np.float32)
    row1[0] = 10.0

    verify_logits = mx.array(np.stack([row0, row1], axis=0)[None, :, :], dtype=mx.float32)
    target_p = _np_filtered_dist(
        row0,
        temp=temp,
        top_k=top_k,
        top_p=top_p,
        seen=seen,
        presence_penalty=presence_penalty,
    )

    cand_ids = [[2, 5, 7, 9]]
    q_rows = [[0.35, 0.30, 0.20, 0.15]]

    py_rng = random.Random(2026)
    trials = 1500
    counts: Dict[int, int] = {}
    for _ in range(trials):
        u = py_rng.random()
        cdf = 0.0
        d = cand_ids[0][-1]
        for cid, qp in zip(cand_ids[0], q_rows[0]):
            cdf += qp
            if u < cdf:
                d = cid
                break
        acc, tok = _verify_stochastic_logits(
            verify_logits,
            None,
            [d],
            cand_ids,
            q_rows,
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            rng=py_rng,
            presence_penalty=presence_penalty,
            seen_tokens=seen,
        )
        emitted = d if acc == 1 else tok
        counts[emitted] = counts.get(emitted, 0) + 1

    # Zero mass must ever be emitted outside the penalized filtered support!
    for tok in counts:
        assert tok in target_p, f"Emitted out-of-support token {tok} (top_k={top_k}, pen={presence_penalty})"
    tvd = 0.5 * sum(
        abs(counts.get(k, 0) / float(trials) - p) for k, p in target_p.items()
    )
    assert tvd < 0.06, f"TVD={tvd:.4f} too large (top_k={top_k}, pen={presence_penalty})"

    # Also verify end-to-end stochastic `speculative_stream_generate_qwen4_dflash` with `presence_penalty` & `top_k`
    target = _MiniQwen4Target(vocab_size=256, hidden_size=128, seed=999)
    drafter = _build_mini_drafter(vocab_size=256, hidden_size=128, seed=888)
    cache_state: Dict[str, Any] = {}
    mx.random.seed(1234 + top_k)
    steps = list(
        speculative_stream_generate_qwen4_dflash(
            target,
            drafter,
            [3, 9, 27, 45, 61],
            max_tokens=16,
            temp=0.8,
            top_p=0.95,
            top_k=top_k,
            presence_penalty=presence_penalty,
            cache_state_out=cache_state,
        )
    )
    assert len(steps) == 16
    assert cache_state["ring_seq_pos"] == cache_state["cache_offset"]


def test_optional_lm_head_forward_argmax_top2_hook() -> None:
    prompt = [3, 17, 42, 99, 120, 7]
    max_tokens = 16

    target_plain = _MiniQwen4Target(vocab_size=256, hidden_size=128, seed=2026, expose_fused_top2=False)
    ref_tokens = [
        s.token
        for s in stream_generate_tokens(target_plain, prompt, max_tokens=max_tokens, temp=0.0)  # type: ignore[arg-type]
    ]

    # A. `temp=0.0, presence_penalty=0.0` -> MUST invoke `forward_argmax_top2` and match greedy bit-for-bit
    target_hook = _MiniQwen4Target(vocab_size=256, hidden_size=128, seed=2026, expose_fused_top2=True)
    drafter = _build_mini_drafter(vocab_size=256, hidden_size=128, seed=777)
    stats = DFlashSpecStats()
    steps = list(
        speculative_stream_generate_qwen4_dflash(
            target_hook,
            drafter,
            prompt,
            max_tokens=max_tokens,
            temp=0.0,
            presence_penalty=0.0,
            adaptive_l1=True,
            stats_out=stats,
        )
    )
    assert [s.token for s in steps] == ref_tokens
    # First token + every verify/L=1 step used `forward_argmax_top2`!
    assert target_hook.lm_head.argmax_top2_count >= 1 + stats.total_cycles
    # `lm_head.__call__` was ONLY invoked by `drafter.propose_block` (neural cycles)
    assert target_hook.lm_head.call_count == stats.neural_cycles

    # B. `presence_penalty != 0.0` -> MUST NOT invoke `forward_argmax_top2`
    target_pen = _MiniQwen4Target(vocab_size=256, hidden_size=128, seed=2026, expose_fused_top2=True)
    _ = list(
        speculative_stream_generate_qwen4_dflash(
            target_pen,
            drafter,
            prompt,
            max_tokens=10,
            temp=0.0,
            presence_penalty=1.5,
            adaptive_l1=False,
        )
    )
    assert target_pen.lm_head.argmax_top2_count == 0

    # C. `temp > 0.0` -> MUST NOT invoke `forward_argmax_top2`
    target_stoch = _MiniQwen4Target(vocab_size=256, hidden_size=128, seed=2026, expose_fused_top2=True)
    mx.random.seed(7)
    _ = list(
        speculative_stream_generate_qwen4_dflash(
            target_stoch,
            drafter,
            prompt,
            max_tokens=10,
            temp=0.7,
            presence_penalty=0.0,
            adaptive_l1=False,
        )
    )
    assert target_stoch.lm_head.argmax_top2_count == 0


# ==============================================================================
# 5. P1.3 All 6 `DFlashAdaptiveController` v0.1.8 Rules
# ==============================================================================


def test_adaptive_v018_rule1_stochastic_hysteresis() -> None:
    ctrl = DFlashAdaptiveController(first_token=42, enabled=True, stochastic=True)
    assert ctrl.dflash_stochastic_eval_window == DFLASH_STOCHASTIC_EVAL_WINDOW == 10

    # First low window (10 steps of 2 tokens): `df_low_streak == 1`, stays in DFlash2!
    for _ in range(10):
        assert ctrl.observe_dflash([1, 2], 0.055) is False
    assert ctrl.use_dflash is True
    assert ctrl.df_low_streak == 1

    # A passing window (10 steps of 6 tokens) resets `df_low_streak == 0`!
    for _ in range(10):
        assert ctrl.observe_dflash([1, 2, 3, 4, 5, 6], 0.055) is False
    assert ctrl.use_dflash is True
    assert ctrl.df_low_streak == 0
    assert ctrl.df_windows_passed == 1

    # Two consecutive low windows (20 steps) finally drop to L=1!
    for _ in range(10):
        assert ctrl.observe_dflash([1, 2], 0.055) is False
    assert ctrl.df_low_streak == 1
    assert ctrl.use_dflash is True
    for _ in range(9):
        assert ctrl.observe_dflash([1, 2], 0.055) is False
    assert ctrl.observe_dflash([1, 2], 0.055) is True
    assert ctrl.use_dflash is False


def test_adaptive_v018_rule2_long_tool_call_reprobe_and_boundary_reset() -> None:
    ctrl = DFlashAdaptiveController(first_token=42, enabled=True)
    # Open `<tool_call>` drops to L=1 and resets `l1_steps_since_probe = 0`
    assert ctrl.observe_dflash([TOOL_CALL_OPEN_ID], 0.050) is True
    assert ctrl.use_dflash is False
    assert ctrl.in_tool_call is True
    assert ctrl.reprobe_interval == DFLASH_REPROBE_MIN_INTERVAL == 24

    # Long write/edit tool call (>24 steps): steps 1..23 stay in L=1, step 24 re-probes DFlash2!
    for _ in range(23):
        assert ctrl.observe_l1([100], 0.020) is False
    assert ctrl.observe_l1([100], 0.020) is True
    assert ctrl.use_dflash is True
    assert ctrl.in_tool_call is True

    # Inside `<tool_call>`, `code_like` is True -> uses 6-step code eval window (not 4-step)!
    for _ in range(5):
        assert ctrl.observe_dflash([1], 0.055) is False
    assert ctrl.observe_dflash([1], 0.055) is True  # 6th step fails probe -> drops to L=1
    assert ctrl.use_dflash is False

    # Advance 10 L=1 steps inside `<tool_call>`, then `</tool_call>` resets `l1_steps_since_probe = 0`
    for _ in range(10):
        assert ctrl.observe_l1([101], 0.020) is False
    assert ctrl.l1_steps_since_probe == 10
    assert ctrl.observe_l1([TOOL_CALL_CLOSE_ID], 0.020) is False
    assert ctrl.in_tool_call is False
    assert ctrl.l1_steps_since_probe == 0


def test_adaptive_v018_rule3_and_rule4_code_backoff_cap48_and_cold_guard() -> None:
    ctrl = DFlashAdaptiveController(first_token=42, enabled=True)
    assert ctrl.l1_ema_secs is None

    # Rule 4 (cold-window backoff guard): first failed window before any L=1 observation
    # MUST NOT double `reprobe_interval` (stays 24, NOT 48)!
    for _ in range(3):
        assert ctrl.observe_dflash([1, 2], 0.055) is False
    assert ctrl.observe_dflash([1, 2], 0.055) is True
    assert ctrl.use_dflash is False
    assert ctrl.reprobe_interval == DFLASH_REPROBE_MIN_INTERVAL == 24

    # Establish `l1_ema_secs` and open a fenced code block (re-engages DFlash2)
    assert ctrl.observe_l1([CODE_FENCE_IDS[0]], 0.020) is True
    assert ctrl.l1_ema_secs is not None
    assert ctrl.in_code_fence is True
    assert ctrl.use_dflash is True

    # Passing window in code resets `reprobe_interval` to `12` (`DFLASH_CODE_REPROBE_INTERVAL`)
    for _ in range(6):
        assert ctrl.observe_dflash([1, 2, 3, 4, 5, 6], 0.055) is False
    assert ctrl.reprobe_interval == DFLASH_CODE_REPROBE_INTERVAL == 12

    # First drop after passing window -> `backoff_probe=False`, interval stays `12`
    for _ in range(5):
        assert ctrl.observe_dflash([1], 0.055) is False
    assert ctrl.observe_dflash([1], 0.055) is True
    assert ctrl.reprobe_interval == 12

    # Wait 12 L=1 steps -> re-probes DFlash2 -> fail -> backs off `12 -> 24`
    for _ in range(11):
        assert ctrl.observe_l1([10], 0.020) is False
    assert ctrl.observe_l1([10], 0.020) is True
    for _ in range(5):
        assert ctrl.observe_dflash([1], 0.055) is False
    assert ctrl.observe_dflash([1], 0.055) is True
    assert ctrl.reprobe_interval == 24

    # Wait 24 L=1 steps -> re-probes -> fail -> backs off `24 -> 48`
    for _ in range(23):
        assert ctrl.observe_l1([10], 0.020) is False
    assert ctrl.observe_l1([10], 0.020) is True
    for _ in range(5):
        assert ctrl.observe_dflash([1], 0.055) is False
    assert ctrl.observe_dflash([1], 0.055) is True
    assert ctrl.reprobe_interval == DFLASH_REPROBE_MAX_INTERVAL == 48

    # Wait 48 L=1 steps -> re-probes -> fail -> capped at `48` (NEVER 96 or 192!)
    for _ in range(47):
        assert ctrl.observe_l1([10], 0.020) is False
    assert ctrl.observe_l1([10], 0.020) is True
    for _ in range(5):
        assert ctrl.observe_dflash([1], 0.055) is False
    assert ctrl.observe_dflash([1], 0.055) is True
    assert ctrl.reprobe_interval == 48


def test_adaptive_v018_rule5_observe_lookup_tool_call_switch() -> None:
    ctrl = DFlashAdaptiveController(first_token=42, enabled=True)
    # Normal lookup round neither advances DFlash2 window nor drops DFlash2
    assert ctrl.observe_lookup([10, 11, 12]) is False
    assert ctrl.df_win_steps == 0
    assert ctrl.use_dflash is True

    # Code fence toggle via lookup keeps state synced without dropping DFlash2
    assert ctrl.observe_lookup([CODE_FENCE_IDS[0], 13]) is False
    assert ctrl.in_code_fence is True
    assert ctrl.use_dflash is True

    # `<tool_call>` during lookup switches cleanly to L=1 with `backoff_probe=False`!
    assert ctrl.observe_lookup([14, TOOL_CALL_OPEN_ID]) is True
    assert ctrl.in_tool_call is True
    assert ctrl.use_dflash is False
    assert ctrl.reprobe_interval == DFLASH_REPROBE_MIN_INTERVAL == 24


def test_adaptive_v018_rule6_deferred_ring_taps_during_lookup_streak() -> None:
    """Verify lookup streaks do NOT eagerly call `append_context_hidden` on each lookup hit,
    batching deferred taps cleanly until neural transition / completion / mid-block close."""

    class _RepeatingPatternTarget:
        """Always predicts `(tok + 1) % 64` for tokens in `10..49`, triggering multi-round lookup streaks."""

        def __init__(self, vocab_size: int = 128, hidden_size: int = 64) -> None:
            self.vocab_size = vocab_size
            self.hidden_size = hidden_size
            mx.random.seed(11)
            self._emb = mx.random.normal((vocab_size, hidden_size)).astype(mx.float32) * 0.1
            mx.eval(self._emb)

        def make_cache(self) -> _MiniTargetCache:
            return _MiniTargetCache(1)

        def embed_tokens(self, input_ids: mx.array) -> mx.array:
            return self._emb[input_ids]

        def lm_head(self, hidden: mx.array) -> mx.array:
            # `hidden` stores the target next token ID encoded in channel 0.
            bsz, seq_len, _ = hidden.shape
            ids_np = np.rint(np.asarray(hidden[:, :, 0], dtype=np.float32)).astype(np.int64)
            logits = np.full((bsz, seq_len, self.vocab_size), -10.0, dtype=np.float32)
            for b in range(bsz):
                for s in range(seq_len):
                    nxt = int(ids_np[b, s]) % self.vocab_size
                    logits[b, s, nxt] = 10.0
            return mx.array(logits, dtype=mx.float32)

        def forward_hidden(
            self,
            input_ids: mx.array,
            cache: Optional[_MiniTargetCache] = None,
            *,
            tap_layers: Optional[Sequence[int]] = None,
            tap_mode: str = "post_next_hc_mix",
            capture_snapshots: bool = False,
            last_only: bool = False,
        ) -> Any:
            del tap_mode
            bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            if cache is not None:
                if capture_snapshots:
                    cache.has_snapshot = True
                lkv = cache.layers[0]
                dummy = mx.zeros((bsz, 1, seq_len, 4), dtype=mx.float32)
                lkv.k = dummy if lkv.k is None else mx.concatenate([lkv.k, dummy], axis=2)
                lkv.v = dummy if lkv.v is None else mx.concatenate([lkv.v, dummy], axis=2)
                cache.offset += seq_len

            toks_np = np.asarray(input_ids, dtype=np.int64)
            h_np = np.zeros((bsz, seq_len, self.hidden_size), dtype=np.float32)
            for b in range(bsz):
                for s in range(seq_len):
                    t = int(toks_np[b, s])
                    nxt = (t + 1) if (10 <= t < 55) else 10
                    h_np[b, s, 0] = float(nxt)
            h_out = mx.array(h_np, dtype=mx.float32)
            if tap_layers:
                taps = mx.concatenate([h_out for _ in tap_layers], axis=-1)
                return (h_out[:, -1:, :] if last_only else h_out), taps
            return h_out[:, -1:, :] if last_only else h_out

    class _CountingDrafter:
        def __init__(self, base: CoastlineQwen4DFlashDrafter) -> None:
            self.base = base
            self.config = base.config
            self.tap_mode = base.tap_mode
            self.append_calls: List[int] = []

        def make_ring(self) -> DFlashKvRing:
            return self.base.make_ring()

        def append_context_hidden(
            self, target_hidden: mx.array, ring: DFlashKvRing, *, lazy: bool = False
        ) -> None:
            self.append_calls.append(int(target_hidden.shape[1]))
            self.base.append_context_hidden(target_hidden, ring, lazy=lazy)

        def propose_block(self, *args: Any, **kwargs: Any) -> SelectedDraftPath:
            return self.base.propose_block(*args, **kwargs)

    base = _build_mini_drafter(
        vocab_size=128,
        hidden_size=64,
        num_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        block_size=8,
        sliding_window=128,
        target_layer_ids=(0,),
        quantize_q8=False,
        dtype=mx.float32,
    )
    target = _RepeatingPatternTarget(vocab_size=128, hidden_size=64)
    drafter = _CountingDrafter(base)

    # Prompt contains `10..55` followed by `10..14`; prefill emits `15`, giving a 6-token suffix match
    # with 40 trailing tokens available -> triggers a clean multi-round lookup streak!
    prompt = list(range(10, 56)) + [10, 11, 12, 13, 14]
    stats = DFlashSpecStats()
    cache_state: Dict[str, Any] = {}
    steps = list(
        speculative_stream_generate_qwen4_dflash(
            target,
            drafter,  # type: ignore[arg-type]
            prompt,
            max_tokens=25,
            temp=0.0,
            enable_rad1=True,
            cache_state_out=cache_state,
            stats_out=stats,
        )
    )
    assert [s.token for s in steps] == list(range(15, 40))
    assert stats.lookup_cycles >= 3
    assert stats.neural_cycles == 0
    # Only 2 `append_context_hidden` calls total: 1 for prefill + 1 batched flush at stop!
    # (NOT 1 per lookup cycle!)
    assert len(drafter.append_calls) == 2, f"Expected [prefill, batched_flush], got {drafter.append_calls}"
    assert cache_state["ring_seq_pos"] == cache_state["cache_offset"]

    # Also test mid-block `gen.close()` during a lookup round preserves exact cache/ring alignment!
    drafter2 = _CountingDrafter(base)
    close_state: Dict[str, Any] = {}
    gen = speculative_stream_generate_qwen4_dflash(
        target,
        drafter2,  # type: ignore[arg-type]
        prompt,
        max_tokens=25,
        temp=0.0,
        enable_rad1=True,
        cache_state_out=close_state,
    )
    got_prefix = [next(gen).token for _ in range(4)]  # first tok + 3 drafts mid-lookup-block
    gen.close()
    assert got_prefix == [15, 16, 17, 18]
    assert close_state["cache_offset"] == len(prompt) + len(close_state["ingested_gen_tokens"])
    assert close_state["ring_seq_pos"] == close_state["cache_offset"]


# ==============================================================================
# 6. `rad1.py` Max Prompt Index Cap & Stochastic Match-Len Gating Tests
# ==============================================================================


def test_rad1_max_index_tokens_cap_env_and_init(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COASTLINE_RAD1_MAX_INDEX_TOKENS", raising=False)
    assert rad1_max_index_tokens() == DEFAULT_RAD1_MAX_INDEX_TOKENS == 65536

    monkeypatch.setenv("COASTLINE_RAD1_MAX_INDEX_TOKENS", "64")
    assert rad1_max_index_tokens() == 64

    # Early unique 8-gram at positions [0..8] followed by 150 distinct tokens, then repeated at tail.
    early_pat = [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008]
    filler = list(range(2000, 2150))
    late_pat = [3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008]
    late_follow = [4001, 4002, 4003, 4004, 4005]

    # Case A: early pattern lies outside the trailing 64-token cap -> NOT matched
    ctx_early = early_pat + [9001, 9002, 9003, 9004] + filler + early_pat
    lk = StatefulPromptLookup(min_ngram=2, max_ngram=4)
    draft_early, _ = lk.propose_with_match_len_gate(ctx_early, limit=6, stochastic=False)
    assert draft_early == []
    assert lk._indexed_start > len(early_pat)

    # Case B: late pattern lies inside the trailing 64-token cap -> matched!
    ctx_late = filler + late_pat + late_follow + [5555, 5556] + late_pat
    lk2 = StatefulPromptLookup(min_ngram=2, max_ngram=4, max_index_tokens=64)
    draft_late, _ = lk2.propose_with_match_len_gate(ctx_late, limit=4, stochastic=False)
    assert draft_late == late_follow[:4]

    # Case C: cap disabled (`0`) indexes full history including early pattern
    lk_uncapped = StatefulPromptLookup(min_ngram=2, max_ngram=4, max_index_tokens=0)
    draft_uncapped, _ = lk_uncapped.propose_with_match_len_gate(ctx_early, limit=4, stochastic=False)
    assert draft_uncapped == [9001, 9002, 9003, 9004]


def test_rad1_match_len_gate_greedy_stochastic_tightening_cooldown_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COASTLINE_RAD1_MATCH_GATE", "1")
    assert rad1_match_gate_enabled() is True

    def _append_match_segment(
        ctx: List[int], base_id: int, match_len: int, follow_len: int = 6
    ) -> Tuple[List[int], List[int]]:
        """Append a disjoint `[guard, pat, follow, sep, pat]` segment to a monotonically growing context."""
        pat = [base_id + i for i in range(match_len)]
        follow = [base_id + 100 + i for i in range(follow_len)]
        sep = [base_id + 200, base_id + 201, base_id + 202]
        ctx.extend([base_id + 300] + pat + follow + sep + pat)
        return ctx, follow

    # 1. Greedy (`stochastic=False`): requires >= 6 initially
    lk_g = StatefulPromptLookup(min_ngram=2, max_ngram=4)
    ctx_g: List[int] = [1, 2]
    ctx_g, _ = _append_match_segment(ctx_g, 1000, match_len=5)
    assert lk_g.propose_with_match_len_gate(ctx_g, limit=6, stochastic=False) == ([], False)

    ctx_g, follow6 = _append_match_segment(ctx_g, 2000, match_len=6)
    draft6, _ = lk_g.propose_with_match_len_gate(ctx_g, limit=6, stochastic=False)
    assert draft6 == follow6

    # Two weak accepts (`< 2`) apply cooldown `2` AND tighten threshold to `>= 8`
    lk_g.observe_match_gate_outcome(0, stochastic=False)
    assert lk_g._gate_cooldown == 2
    ctx_g, _ = _append_match_segment(ctx_g, 3000, match_len=8)
    assert lk_g.propose_with_match_len_gate(ctx_g, limit=6, stochastic=False) == ([], False)
    assert lk_g.propose_with_match_len_gate(ctx_g, limit=6, stochastic=False) == ([], False)

    # Record second weak accept -> cooldown `2` & EWMA < 4.5 with attempts >= 2
    lk_g.observe_match_gate_outcome(1, stochastic=False)
    assert lk_g._gate_cooldown == 2
    # Drain cooldown via `propose_free_lookup(..., use_match_gate=True)`
    assert propose_free_lookup(lk_g, None, ctx_g, 6, use_match_gate=True, stochastic=False) == ([], False)
    assert propose_free_lookup(lk_g, None, ctx_g, 6, use_match_gate=True, stochastic=False) == ([], False)

    # Now tightened to >= 8: match len 7 rejected, match len 8 accepted!
    ctx_g, _ = _append_match_segment(ctx_g, 4000, match_len=7)
    assert lk_g.propose_with_match_len_gate(ctx_g, limit=6, stochastic=False) == ([], False)
    ctx_g, follow8 = _append_match_segment(ctx_g, 5000, match_len=8)
    draft8, _ = lk_g.propose_with_match_len_gate(ctx_g, limit=6, stochastic=False)
    assert draft8 == follow8

    # 2. Stochastic (`stochastic=True`): requires >= 8 initially, cooldown 4 on `< 3`, tightens to >= 10
    lk_s = StatefulPromptLookup(min_ngram=2, max_ngram=4)
    ctx_s: List[int] = [3, 4]
    ctx_s, _ = _append_match_segment(ctx_s, 10000, match_len=7)
    assert lk_s.propose_with_match_len_gate(ctx_s, limit=6, stochastic=True) == ([], False)
    ctx_s, follow_s8 = _append_match_segment(ctx_s, 11000, match_len=8)
    draft_s8, _ = lk_s.propose_with_match_len_gate(ctx_s, limit=6, stochastic=True)
    assert draft_s8 == follow_s8

    lk_s.observe_match_gate_outcome(2, stochastic=True)  # < 3 -> cooldown 4!
    assert lk_s._gate_cooldown == 4
    ctx_s, _ = _append_match_segment(ctx_s, 12000, match_len=12)
    for _ in range(4):
        assert lk_s.propose_with_match_len_gate(ctx_s, limit=6, stochastic=True) == ([], False)
    lk_s.observe_match_gate_outcome(2, stochastic=True)  # attempts == 2, ewma < 5.0 -> tightens to >= 10!
    for _ in range(4):
        assert lk_s.propose_with_match_len_gate(ctx_s, limit=6, stochastic=True) == ([], False)

    ctx_s, _ = _append_match_segment(ctx_s, 13000, match_len=9)
    assert lk_s.propose_with_match_len_gate(ctx_s, limit=6, stochastic=True) == ([], False)
    ctx_s, follow_s10 = _append_match_segment(ctx_s, 14000, match_len=10)
    draft_s10, _ = lk_s.propose_with_match_len_gate(ctx_s, limit=6, stochastic=True)
    assert draft_s10 == follow_s10

    # 3. `COASTLINE_RAD1_MATCH_GATE=0` disables match-len gate (4-gram succeeds)
    monkeypatch.setenv("COASTLINE_RAD1_MATCH_GATE", "0")
    assert rad1_match_gate_enabled() is False
    lk_off = StatefulPromptLookup(min_ngram=2, max_ngram=4)
    ctx_off, follow4 = _append_match_segment([5, 6], 20000, match_len=4)
    draft4, _ = lk_off.propose_with_match_len_gate(ctx_off, limit=6, stochastic=True)
    assert draft4 == follow4
