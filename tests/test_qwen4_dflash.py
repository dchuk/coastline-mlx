"""Unit and end-to-end parity tests for Coastline Qwen4 DFlash2 speculative decoding."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from coastline_mlx.mtp import StreamStep
from coastline_mlx.qwen4.dflash import (
    CODE_FENCE_IDS,
    THINK_CLOSE_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    CandidateSelector,
    CoastlineQwen4DFlashDrafter,
    DFlashAdaptiveController,
    DFlashConfig,
    DFlashGroupedConv,
    DFlashKvRing,
    DFlashSpecStats,
    SelectedDraftPath,
    load_qwen4_dflash,
    speculative_stream_generate_qwen4_dflash,
    verify_greedy_chain,
    verify_stochastic_chain_sparse,
    walk_lattice,
)


# ==============================================================================
# Helpers: Mini Target Model & Mini DFlash2 Drafter Builders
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
    """Exact stateful KV cache with `rollback(keep, verify_len)` matching CoastlineQwen4Cache."""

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
        assert 1 <= keep <= verify_len, f"invalid rollback keep={keep}, verify_len={verify_len}"
        assert self.offset >= verify_len, f"cache offset {self.offset} < verify_len {verify_len}"
        trim = verify_len - keep
        if trim > 0:
            for layer_kv in self.layers:
                if layer_kv.k is not None and layer_kv.v is not None:
                    layer_kv.k = layer_kv.k[:, :, :-trim, :]
                    layer_kv.v = layer_kv.v[:, :, :-trim, :]
            self.offset -= trim
        self.has_snapshot = False


class _MiniQwen4Target:
    """Deterministic 4-layer causal transformer matching CoastlineQwen4Model's DFlash2 hook contract."""

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        hidden_size: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        head_dim: int = 32,
        seed: int = 2026,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        mx.random.seed(seed)
        self._embed_w = (mx.random.normal((vocab_size, hidden_size)) * 0.25).astype(mx.float32)
        # Add a mild cyclic preference (t -> (t + 1) % V) on top of random weights so untrained
        # mini target sequences stay diverse and crisp while still depending on all 4 causal layers.
        self._lm_head_w = (
            mx.random.normal((vocab_size, hidden_size)) * 0.30
            + mx.roll(self._embed_w, shift=1, axis=0) * 0.60
        ).astype(mx.float32)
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
            self._lm_head_w,
            self._final_norm,
            *[v for layer in self._layers for v in layer.values()],
        )

    def make_cache(self) -> _MiniTargetCache:
        return _MiniTargetCache(self.num_layers)

    def embed_tokens(self, input_ids: mx.array) -> mx.array:
        return self._embed_w[input_ids]

    def lm_head(self, hidden: mx.array) -> mx.array:
        return mx.matmul(hidden.astype(mx.float32), self._lm_head_w.T)

    def forward_hidden(
        self,
        input_ids: mx.array,
        cache: Optional[_MiniTargetCache] = None,
        *,
        tap_layers: Optional[Sequence[int]] = None,
        tap_mode: str = "post_next_hc_mix",
        capture_snapshots: bool = False,
    ) -> Any:
        del tap_mode
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        h = self.embed_tokens(input_ids)
        pos_offset = cache.offset if cache is not None else 0
        tap_set = set(int(x) for x in tap_layers) if tap_layers else set()
        captured: Dict[int, mx.array] = {}

        if cache is not None and capture_snapshots:
            cache.has_snapshot = True

        for idx, lw in enumerate(self._layers):
            xn = mx.fast.rms_norm(h, lw["in_norm"], 1e-6)
            q = mx.matmul(xn, lw["q"].T).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = mx.matmul(xn, lw["k"].T).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = mx.matmul(xn, lw["v"].T).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

            q = mx.fast.rope(q, dims=self.head_dim, traditional=False, base=1e7, scale=1.0, offset=pos_offset)
            k = mx.fast.rope(k, dims=self.head_dim, traditional=False, base=1e7, scale=1.0, offset=pos_offset)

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
            attn = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=self.scale, mask=mask)
            attn_merged = attn.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.hidden_size)
            h = h + mx.matmul(attn_merged, lw["o"].T)

            xm = mx.fast.rms_norm(h, lw["mlp_norm"], 1e-6)
            h = h + mx.matmul(nn.silu(mx.matmul(xm, lw["w1"].T)), lw["w2"].T)

            if idx in tap_set:
                captured[idx] = h

        if cache is not None:
            cache.offset += seq_len

        h_out = mx.fast.rms_norm(h, self._final_norm, 1e-6)
        if tap_layers:
            taps = mx.concatenate([captured[int(li)] for li in tap_layers], axis=-1)
            return h_out, taps
        return h_out


def _plain_greedy_decode(
    model: _MiniQwen4Target,
    prompt: Sequence[int],
    max_tokens: int,
    eos_token_ids: Optional[set[int]] = None,
) -> List[int]:
    eos = eos_token_ids or set()
    cache = model.make_cache()
    p_arr = mx.array([list(prompt)], dtype=mx.int32)
    h = model.forward_hidden(p_arr, cache=cache)
    logits = model.lm_head(h[:, -1:, :])
    tok = int(mx.argmax(logits[0, 0], axis=-1).item())
    out = [tok]
    if tok in eos:
        return out
    while len(out) < max_tokens:
        h1 = model.forward_hidden(mx.array([[tok]], dtype=mx.int32), cache=cache)
        lg1 = model.lm_head(h1)
        tok = int(mx.argmax(lg1[0, 0], axis=-1).item())
        out.append(tok)
        if tok in eos:
            break
    return out


def _make_mini_dflash_weights(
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
        "candidate_selector.hidden_projection.weight": (mx.random.normal((r, h)) * 0.05).astype(dtype),
        "candidate_selector.predecessor_codebook": (mx.random.normal((v, r)) * 0.05).astype(dtype),
        "candidate_selector.successor_codebook": (mx.random.normal((v, r)) * 0.05).astype(dtype),
    }
    for i in range(cfg.num_hidden_layers):
        lp = f"layers.{i}"
        w[f"{lp}.input_layernorm.weight"] = mx.ones((h,), dtype=dtype)
        w[f"{lp}.post_attention_layernorm.weight"] = mx.ones((h,), dtype=dtype)
        if taps > 0:
            for conv_name in ("attention_conv", "mlp_conv"):
                w[f"{lp}.{conv_name}.base_kernel"] = (mx.random.normal((2, taps, h)) * 0.1).astype(dtype)
                w[f"{lp}.{conv_name}.kernel_projection.weight"] = (
                    mx.random.normal((2 * taps * n_groups, h)) * 0.05
                ).astype(dtype)
        w[f"{lp}.self_attn.q_proj.weight"] = (mx.random.normal((n_q * d, h)) * 0.05).astype(dtype)
        w[f"{lp}.self_attn.k_proj.weight"] = (mx.random.normal((n_kv * d, h)) * 0.05).astype(dtype)
        w[f"{lp}.self_attn.v_proj.weight"] = (mx.random.normal((n_kv * d, h)) * 0.05).astype(dtype)
        w[f"{lp}.self_attn.o_proj.weight"] = (mx.random.normal((h, n_q * d)) * 0.05).astype(dtype)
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
    block_size: int = 8,
    sliding_window: int = 64,
    target_layer_ids: Sequence[int] = (1, 3),
    quantize_q8: bool = True,
    seed: int = 777,
    dtype: mx.Dtype = mx.bfloat16,
) -> CoastlineQwen4DFlashDrafter:
    cfg = DFlashConfig(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        num_hidden_layers=num_layers,
        intermediate_size=hidden_size * 2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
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
    weights = _make_mini_dflash_weights(cfg, seed=seed, dtype=dtype)
    drafter = CoastlineQwen4DFlashDrafter.from_weights(cfg, weights, quantize_q8=quantize_q8)
    mx.eval(drafter.state)
    return drafter


class _ScriptedAcceptDrafter:
    """Wraps a real `CoastlineQwen4DFlashDrafter` to script exact 0/partial/full accept counts."""

    def __init__(
        self,
        base: CoastlineQwen4DFlashDrafter,
        reference_tokens: Sequence[int],
        accept_schedule: Sequence[int],
        prompt_len: int,
        vocab_size: int,
    ) -> None:
        self.base = base
        self.config = base.config
        self.tap_mode = base.tap_mode
        self.quantized_q8 = base.quantized_q8
        self._ref = list(reference_tokens)
        self._schedule = list(accept_schedule)
        self._prompt_len = int(prompt_len)
        self._vocab = int(vocab_size)
        self._cycle = 0

    def make_ring(self) -> DFlashKvRing:
        return self.base.make_ring()

    def append_context_hidden(
        self, target_hidden: mx.array, ring: DFlashKvRing, *, lazy: bool = False
    ) -> None:
        self.base.append_context_hidden(target_hidden, ring, lazy=lazy)

    def propose_block(
        self,
        target_model: Any,
        anchor_tok: int,
        ring: DFlashKvRing,
        *,
        temp: float = 0.0,
        rng: Optional[Any] = None,
    ) -> SelectedDraftPath:
        # Exercise the real drafter forward pass too, then override tokens to hit exact accept lengths.
        real_path = self.base.propose_block(target_model, anchor_tok, ring, temp=temp, rng=rng)
        num_props = self.config.num_proposals
        want_acc = self._schedule[self._cycle % len(self._schedule)]
        self._cycle += 1

        # `ring.seq_pos - prompt_len` is the index of `anchor_tok` in `reference_tokens`;
        # proposals start at `cur_pos = (ring.seq_pos - prompt_len) + 1`.
        cur_pos = (ring.seq_pos - self._prompt_len) + 1
        proposals: List[int] = []
        for j in range(num_props):
            ref_idx = cur_pos + j
            true_tok = self._ref[ref_idx] if ref_idx < len(self._ref) else 0
            if j < want_acc:
                proposals.append(true_tok)
            else:
                proposals.append((true_tok + 1) % self._vocab)

        return SelectedDraftPath(
            tokens=proposals,
            candidate_ids=real_path.candidate_ids,
            q_rows=real_path.q_rows,
        )


# ==============================================================================
# 1. DFlashConfig Tests
# ==============================================================================


def test_dflash_config_from_dir_synthetic_and_validation(tmp_path: Path) -> None:
    cfg_json = {
        "hidden_size": 1024,
        "vocab_size": 32000,
        "num_hidden_layers": 3,
        "intermediate_size": 2048,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "sliding_window": 512,
        "is_causal": True,
        "rope_parameters": {"rope_theta": 5_000_000.0},
        "rms_norm_eps": 1e-5,
        "dflash_config": {
            "block_size": 6,
            "target_layer_ids": [3, 7, 11],
            "mask_token_id": 31999,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 64,
            "selector_top_k": 12,
            "output_multiplier": 0.9,
            "final_logit_softcapping": 30.0,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg_json), encoding="utf-8")
    cfg = DFlashConfig.from_dir(tmp_path)
    assert cfg.hidden_size == 1024
    assert cfg.vocab_size == 32000
    assert cfg.num_hidden_layers == 3
    assert cfg.block_size == 6
    assert cfg.num_proposals == 5
    assert cfg.max_ctx_tokens == 506
    assert cfg.target_layer_ids == [3, 7, 11]
    assert cfg.mask_token_id == 31999
    assert cfg.rope_theta == pytest.approx(5_000_000.0)
    assert cfg.output_multiplier == pytest.approx(0.9)
    assert cfg.final_logit_softcapping == pytest.approx(30.0)

    # Validation invariants
    with pytest.raises(ValueError, match="block_size"):
        DFlashConfig(block_size=1)
    with pytest.raises(ValueError, match="block_size"):
        DFlashConfig(block_size=9)
    with pytest.raises(ValueError, match="target_layer_ids"):
        DFlashConfig(target_layer_ids=[])
    with pytest.raises(ValueError, match="conv_group_size"):
        DFlashConfig(hidden_size=100, conv_kernel_size=2, conv_group_size=16)


def test_dflash_config_real_checkpoint_if_cached() -> None:
    hub_root = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--RadixArk--Qwen4-35B-A3B-Dflash2"
        / "snapshots"
    )
    if not hub_root.is_dir():
        pytest.skip("RadixArk/Qwen4-35B-A3B-Dflash2 snapshot not cached locally")
    snaps = [p for p in sorted(hub_root.iterdir()) if (p / "config.json").is_file()]
    if not snaps:
        pytest.skip("No config.json found in RadixArk/Qwen4-35B-A3B-Dflash2 snapshots")

    cfg = DFlashConfig.from_dir(snaps[0])
    assert cfg.hidden_size == 2048
    assert cfg.vocab_size == 248320
    assert cfg.num_hidden_layers == 5
    assert cfg.intermediate_size == 6144
    assert cfg.num_attention_heads == 16
    assert cfg.num_key_value_heads == 2
    assert cfg.head_dim == 128
    assert cfg.sliding_window == 2048
    assert cfg.is_causal is True
    assert cfg.rope_theta == pytest.approx(10_000_000.0)
    assert cfg.rms_norm_eps == pytest.approx(1e-6)
    assert cfg.block_size == 8
    assert cfg.num_proposals == 7
    assert cfg.max_ctx_tokens == 2040
    assert cfg.target_layer_ids == [19, 23, 27, 31, 35]
    assert cfg.mask_token_id == 248077
    assert cfg.conv_kernel_size == 2
    assert cfg.conv_group_size == 16
    assert cfg.selector_rank == 256
    assert cfg.selector_top_k == 16
    assert cfg.output_multiplier == pytest.approx(1.0)
    assert cfg.final_logit_softcapping is None


# ==============================================================================
# 2. DFlashGroupedConv Exact Causal Parity Tests
# ==============================================================================


def _manual_grouped_conv_np(
    x_np: np.ndarray,
    base_np: np.ndarray,
    proj_w_np: np.ndarray,
    *,
    taps: int,
    num_groups: int,
    group_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reference manual loop matching `dflash_conv.rs` / `kernels_dflash.cpp`."""
    _, seq_len, hidden = x_np.shape
    proj = x_np[0] @ proj_w_np.T  # [L, 2 * taps * G]
    coeffs = proj.reshape(seq_len, 2, taps, num_groups)

    def _run_side(inp: np.ndarray, side: int) -> np.ndarray:
        out = np.zeros_like(inp, dtype=np.float32)
        for pos in range(seq_len):
            for c in range(hidden):
                g = c // group_size
                acc = 0.0
                for j in range(taps):
                    if pos >= j:
                        coef = float(base_np[side, j, c]) + float(coeffs[pos, side, j, g])
                        acc += coef * float(inp[0, pos - j, c])
                out[0, pos, c] = acc
        return out

    y0 = _run_side(x_np, side=0)
    y1 = _run_side(y0, side=1)
    return y0, y1


@pytest.mark.parametrize("taps,seq_len", [(2, 8), (2, 1), (3, 6)])
def test_dflash_grouped_conv_exact_numpy_parity(taps: int, seq_len: int) -> None:
    rng = np.random.default_rng(100 + taps * 10 + seq_len)
    num_groups = 4
    group_size = 16
    hidden = num_groups * group_size

    x_np = rng.normal(0.0, 0.5, size=(1, seq_len, hidden)).astype(np.float32)
    base_np = rng.normal(0.0, 0.3, size=(2, taps, hidden)).astype(np.float32)
    proj_w_np = rng.normal(0.0, 0.2, size=(2 * taps * num_groups, hidden)).astype(np.float32)

    conv = DFlashGroupedConv(
        mx.array(base_np),
        mx.array(proj_w_np),
        taps=taps,
        num_groups=num_groups,
        group_size=group_size,
    )
    y0_mx, d1_mx = conv.prepare(mx.array(x_np))
    y1_mx = conv.finish(y0_mx, d1_mx)
    mx.eval(y0_mx, y1_mx)

    ref_y0, ref_y1 = _manual_grouped_conv_np(
        x_np, base_np, proj_w_np, taps=taps, num_groups=num_groups, group_size=group_size
    )
    diff0 = float(np.max(np.abs(np.asarray(y0_mx, dtype=np.float32) - ref_y0)))
    diff1 = float(np.max(np.abs(np.asarray(y1_mx, dtype=np.float32) - ref_y1)))
    assert diff0 < 1e-5, f"prepare max_abs_diff={diff0}"
    assert diff1 < 1e-5, f"finish max_abs_diff={diff1}"

    # Verify BF16 input preserves BF16 output dtype and matches FP32 reference within BF16 precision
    conv_bf16 = DFlashGroupedConv(
        mx.array(base_np).astype(mx.bfloat16),
        mx.array(proj_w_np).astype(mx.bfloat16),
        taps=taps,
        num_groups=num_groups,
        group_size=group_size,
    )
    y0_bf, d1_bf = conv_bf16.prepare(mx.array(x_np).astype(mx.bfloat16))
    y1_bf = conv_bf16.finish(y0_bf, d1_bf)
    mx.eval(y0_bf, y1_bf)
    assert y0_bf.dtype == mx.bfloat16 and y1_bf.dtype == mx.bfloat16
    assert float(np.max(np.abs(np.asarray(y0_bf.astype(mx.float32)) - ref_y0))) < 5e-2
    assert float(np.max(np.abs(np.asarray(y1_bf.astype(mx.float32)) - ref_y1))) < 5e-2


# ==============================================================================
# 3. CandidateSelector, walk_lattice & Leviathan Rejection Sampling Tests
# ==============================================================================


def test_walk_lattice_greedy_and_stochastic() -> None:
    # Exact match to `dflash_selector.rs` unit test: pair transition beats raw unary top-1.
    cand_ids = [[10, 20], [30, 40]]
    unary = [[5.0, 4.0], [5.0, 4.5]]
    pair_flat = [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0]
    path = walk_lattice(cand_ids, unary, pair_flat, temperature=0.0)
    assert path.tokens == [20, 40]
    assert path.q_rows == [[0.0, 1.0], [0.0, 1.0]]

    # Stochastic mode: verify exact softmax distribution and deterministic uniform draws.
    # Slot 0 scores (prev=0): [5.0, 6.0] at T=1.0 -> p0 = [1/(1+e), e/(1+e)] = [0.26894, 0.73106]
    # Uniform 0.10 picks index 0 (tok 10); then Slot 1 (prev=0) scores [5.0, 4.5] -> p1 = [0.62246, 0.37754]
    # Uniform 0.80 picks index 1 (tok 40).
    spath = walk_lattice(cand_ids, unary, pair_flat, temperature=1.0, uniforms=[0.10, 0.80])
    assert spath.tokens == [10, 40]
    assert sum(spath.q_rows[0]) == pytest.approx(1.0, abs=1e-6)
    assert sum(spath.q_rows[1]) == pytest.approx(1.0, abs=1e-6)
    expected_p0_1 = np.exp(1.0) / (1.0 + np.exp(1.0))
    assert spath.q_rows[0][1] == pytest.approx(expected_p0_1, abs=1e-5)
    expected_p1_0 = np.exp(0.5) / (1.0 + np.exp(0.5))
    assert spath.q_rows[1][0] == pytest.approx(expected_p1_0, abs=1e-5)


def test_candidate_selector_select_path_exact_bilinear_and_tiebreak() -> None:
    rng = np.random.default_rng(42)
    vocab, slots, k, rank, hidden = 64, 4, 8, 16, 32
    anchor = 5
    out_mult = 0.8
    softcap = 12.0

    logits_np = rng.normal(-2.0, 1.0, size=(1, slots, vocab)).astype(np.float32)
    # Inject an intentional exact tie in slot 0 between tokens 12 and 7 so tie-break (7 < 12) is tested.
    logits_np[0, 0, 12] = 9.0
    logits_np[0, 0, 7] = 9.0

    hs_np = rng.normal(0.0, 0.5, size=(1, slots, hidden)).astype(np.float32)
    hp_w = rng.normal(0.0, 0.25, size=(rank, hidden)).astype(np.float32)
    pred_cb = rng.normal(0.0, 0.4, size=(vocab, rank)).astype(np.float32)
    succ_cb = rng.normal(0.0, 0.4, size=(vocab, rank)).astype(np.float32)

    sel = CandidateSelector(
        mx.array(hp_w),
        mx.array(pred_cb),
        mx.array(succ_cb),
        rank=rank,
        top_k=k,
        output_multiplier=out_mult,
        softcap=softcap,
    )

    got_greedy = sel.select_path(mx.array(logits_np), mx.array(hs_np), anchor, temperature=0.0)
    uniforms = [0.25, 0.65, 0.15, 0.85]
    got_stoch = sel.select_path(
        mx.array(logits_np), mx.array(hs_np), anchor, temperature=0.7, uniforms=uniforms
    )

    # Manual NumPy reference
    ref_cands: List[List[int]] = []
    ref_unary: List[List[float]] = []
    for s in range(slots):
        scaled = np.tanh((logits_np[0, s] * out_mult) / softcap) * softcap
        order = sorted(range(vocab), key=lambda tid: (-float(scaled[tid]), tid))[:k]
        ref_cands.append(order)
        ref_unary.append([float(scaled[tid]) for tid in order])

    # Verify ascending token_id tie-break at slot 0: token 7 must precede token 12.
    assert got_greedy.candidate_ids[0][0] == 7
    assert got_greedy.candidate_ids[0][1] == 12
    assert got_greedy.candidate_ids == ref_cands

    h_proj = hs_np[0] @ hp_w.T  # [S, R]
    ref_pair = np.zeros((slots, k, k), dtype=np.float32)
    for s in range(slots):
        for p in range(k):
            pid = anchor if s == 0 else ref_cands[s - 1][p]
            for c in range(k):
                sid = ref_cands[s][c]
                ref_pair[s, p, c] = float(np.dot(pred_cb[pid] * h_proj[s], succ_cb[sid]))

    ref_greedy = walk_lattice(ref_cands, ref_unary, ref_pair, temperature=0.0)
    ref_stoch = walk_lattice(ref_cands, ref_unary, ref_pair, temperature=0.7, uniforms=uniforms)

    assert got_greedy.tokens == ref_greedy.tokens
    assert got_stoch.tokens == ref_stoch.tokens
    for s in range(slots):
        assert np.allclose(got_stoch.q_rows[s], ref_stoch.q_rows[s], atol=1e-5)


def test_leviathan_stochastic_rejection_preserves_exact_target_marginal() -> None:
    # Include:
    #   - Tokens inside both q and p (0, 1, 2)
    #   - Token inside q with p == 0 (token 3, outside target filtered support)
    #   - Token outside q with p > 0 (token 4, out-of-shortlist target mass)
    cand_ids = [[0, 1, 2, 3]]
    q_rows = [[0.40, 0.30, 0.20, 0.10]]
    target_p = {0: 0.15, 1: 0.40, 2: 0.25, 4: 0.20}
    target_dists = [
        [(1, 0.40), (2, 0.25), (4, 0.20), (0, 0.15)],
        [(0, 1.0)],
    ]

    rng = random.Random(12345)
    counts = {tok: 0 for tok in range(5)}
    trials = 60_000
    for _ in range(trials):
        u = rng.random()
        cdf = 0.0
        d = cand_ids[0][-1]
        for cid, qp in zip(cand_ids[0], q_rows[0]):
            cdf += qp
            if u < cdf:
                d = cid
                break
        acc, tok = verify_stochastic_chain_sparse([d], cand_ids, q_rows, target_dists, rng)
        emitted = d if acc == 1 else tok
        counts[emitted] += 1

    # Token 3 has target_p == 0 so it must NEVER be emitted!
    assert counts[3] == 0
    tvd = 0.0
    for tok, p_true in target_p.items():
        emp = counts[tok] / float(trials)
        assert abs(emp - p_true) < 0.01, f"tok={tok}: emp={emp:.4f} vs target={p_true:.4f}"
        tvd += abs(emp - p_true)
    assert 0.5 * tvd < 0.01


# ==============================================================================
# 4. DFlashKvRing & DFlashRingSnapshot Tests
# ==============================================================================


def test_dflash_kv_ring_sliding_window_snapshot_rewind_clone_reset() -> None:
    drafter = _build_mini_drafter(
        vocab_size=128,
        hidden_size=128,
        num_layers=2,
        block_size=4,
        sliding_window=16,  # max_ctx_tokens = 12
        target_layer_ids=(1, 3),
        quantize_q8=False,
        dtype=mx.float32,
    )
    ring = drafter.make_ring()
    assert ring.max_ctx_tokens == 12
    assert ring.seq_pos == 0 and ring.ctx_len == 0

    tap_w = len(drafter.config.target_layer_ids) * drafter.config.hidden_size
    mx.random.seed(99)
    taps_5 = mx.random.normal((1, 5, tap_w)).astype(mx.float32)
    taps_10 = mx.random.normal((1, 10, tap_w)).astype(mx.float32)
    taps_20 = mx.random.normal((1, 20, tap_w)).astype(mx.float32)

    drafter.append_context_hidden(taps_5, ring)
    assert ring.seq_pos == 5
    assert ring.ctx_len == 5
    assert ring.layers[0][0] is not None
    # Wave 4 circular ring preallocates full max_ctx_tokens capacity (12) while tracking ctx_len=5.
    assert int(ring.layers[0][0].shape[2]) == 12

    snap = ring.snapshot()
    cloned = ring.clone()
    assert snap.nbytes() == ring.nbytes() and snap.nbytes() > 0

    # Overflow sliding window across incremental append (5 + 10 = 15 > 12 -> keep trailing 12)
    drafter.append_context_hidden(taps_10, ring)
    assert ring.seq_pos == 15
    assert ring.ctx_len == 12
    for k_arr, v_arr in ring.layers:
        assert k_arr is not None and v_arr is not None
        assert int(k_arr.shape[2]) == 12
        assert int(v_arr.shape[2]) == 12

    # Clone remained untouched at 5 tokens
    assert cloned.seq_pos == 5 and cloned.ctx_len == 5

    # Single oversized append (n_total = 20 > max_ctx_tokens = 12)
    drafter.append_context_hidden(taps_20, ring)
    assert ring.seq_pos == 35
    assert ring.ctx_len == 12
    assert int(ring.layers[0][0].shape[2]) == 12

    # Rewind restores exact 5-token state matching `cloned`
    ring.rewind(snap)
    assert ring.seq_pos == 5 and ring.ctx_len == 5
    for (rk, rv), (ck, cv) in zip(ring.layers, cloned.layers):
        assert rk is not None and ck is not None and rv is not None and cv is not None
        assert float(mx.max(mx.abs(rk - ck)).item()) == 0.0
        assert float(mx.max(mx.abs(rv - cv)).item()) == 0.0

    # Skipping prefix clears KV to avoid RoPE gap
    ring.advance_skipped_prefix(7)
    assert ring.seq_pos == 12 and ring.ctx_len == 0
    assert all(k is None and v is None for k, v in ring.layers)

    ring.reset()
    assert ring.seq_pos == 0 and ring.ctx_len == 0


# ==============================================================================
# 5. DFlashAdaptiveController Tests
# ==============================================================================


def test_adaptive_controller_fallback_backoff_and_recovery() -> None:
    # 1. Cold-window low acceptance (l1_ema_secs is None): drops to L=1 WITHOUT doubling backoff (24)
    ctrl = DFlashAdaptiveController(first_token=42, enabled=True)
    assert ctrl.use_dflash is True
    for _ in range(3):
        assert ctrl.observe_dflash([1, 2], 0.055) is False
    assert ctrl.observe_dflash([3, 4], 0.055) is True
    assert ctrl.use_dflash is False
    assert ctrl.reprobe_interval == 24
    assert ctrl.ema_accept < ctrl.default_step_time_ratio

    # Stays in L=1 for 23 steps (calibrating l1_ema_secs); 24th step re-probes DFlash2
    for _ in range(23):
        assert ctrl.observe_l1([10], 0.020) is False
    assert ctrl.observe_l1([10], 0.020) is True
    assert ctrl.use_dflash is True

    # Immediate warm probe failure (l1_ema_secs measured) -> backs off 24 -> 48 (v0.1.8 cap = 48)
    for _ in range(3):
        assert ctrl.observe_dflash([1], 0.055) is False
    assert ctrl.observe_dflash([2], 0.055) is True
    assert ctrl.use_dflash is False
    assert ctrl.reprobe_interval == 48

    # Opening code fence immediately resets backoff to 24 and switches back to DFlash2
    assert ctrl.observe_l1([CODE_FENCE_IDS[0]], 0.020) is True
    assert ctrl.use_dflash is True
    assert ctrl.in_code_fence is True
    assert ctrl.reprobe_interval == 24

    # Tool-call open immediately drops to L=1 (reprobe_interval=24); short tool calls hold in L=1,
    # while long tool calls (>24 steps) re-probe DFlash2 cleanly (v0.1.8 boundary-only reset).
    assert ctrl.observe_dflash([TOOL_CALL_OPEN_ID, 99], 0.050) is True
    assert ctrl.use_dflash is False
    assert ctrl.reprobe_interval == 24
    for _ in range(20):
        assert ctrl.observe_l1([100], 0.020) is False
    assert ctrl.observe_l1([TOOL_CALL_CLOSE_ID], 0.020) is False
    assert ctrl.use_dflash is False

    # </think> immediately re-engages DFlash2
    assert ctrl.observe_l1([THINK_CLOSE_ID], 0.020) is True
    assert ctrl.use_dflash is True

    # Disabled controller never switches out of DFlash2
    disabled = DFlashAdaptiveController(first_token=TOOL_CALL_OPEN_ID, enabled=False)
    assert disabled.use_dflash is True
    for _ in range(10):
        assert disabled.observe_dflash([1], 0.100) is False
        assert disabled.use_dflash is True


# ==============================================================================
# 6. Checkpoint Roundtrip (`load_qwen4_dflash`) Tests
# ==============================================================================


def test_load_qwen4_dflash_roundtrip_q8_and_bf16(tmp_path: Path) -> None:
    cfg = DFlashConfig(
        hidden_size=128,
        vocab_size=256,
        num_hidden_layers=2,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        sliding_window=64,
        is_causal=True,
        rope_theta=10_000_000.0,
        rms_norm_eps=1e-6,
        block_size=8,
        target_layer_ids=[1, 3],
        mask_token_id=255,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=32,
        selector_top_k=8,
    )
    cfg_dict = {
        "hidden_size": cfg.hidden_size,
        "vocab_size": cfg.vocab_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "intermediate_size": cfg.intermediate_size,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "sliding_window": cfg.sliding_window,
        "is_causal": cfg.is_causal,
        "rope_theta": cfg.rope_theta,
        "rms_norm_eps": cfg.rms_norm_eps,
        "dflash_config": {
            "block_size": cfg.block_size,
            "target_layer_ids": cfg.target_layer_ids,
            "mask_token_id": cfg.mask_token_id,
            "conv_kernel_size": cfg.conv_kernel_size,
            "conv_group_size": cfg.conv_group_size,
            "selector_rank": cfg.selector_rank,
            "selector_top_k": cfg.selector_top_k,
            "output_multiplier": cfg.output_multiplier,
            "final_logit_softcapping": cfg.final_logit_softcapping,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    weights = _make_mini_dflash_weights(cfg, seed=555, dtype=mx.bfloat16)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)

    d_q8 = load_qwen4_dflash(tmp_path, quantize_q8=True, verbose=False)
    d_bf16 = load_qwen4_dflash(tmp_path, quantize_q8=False, verbose=False)
    assert d_q8.quantized_q8 is True
    assert d_bf16.quantized_q8 is False
    assert d_q8.fc.quantized is True
    assert d_bf16.fc.quantized is False
    assert len(d_q8.state) > 0 and len(d_bf16.state) > 0
    mx.eval(d_q8.state, d_bf16.state)

    target = _MiniQwen4Target(vocab_size=256, hidden_size=128, seed=2026)
    ring_q8 = d_q8.make_ring()
    ring_bf16 = d_bf16.make_ring()
    path_q8 = d_q8.propose_block(target, 12, ring_q8, temp=0.0)
    path_bf16 = d_bf16.propose_block(target, 12, ring_bf16, temp=0.0)
    assert len(path_q8.tokens) == cfg.num_proposals
    assert len(path_bf16.tokens) == cfg.num_proposals


# ==============================================================================
# 7. End-to-End Speculative Decode Parity, EOS, Cancel & Stochastic Tests
# ==============================================================================


def test_verify_greedy_chain_exact() -> None:
    assert verify_greedy_chain([10, 20, 30], [99, 20, 30, 40]) == (0, 99)
    assert verify_greedy_chain([10, 20, 30], [10, 20, 88, 40]) == (2, 88)
    assert verify_greedy_chain([10, 20, 30], [10, 20, 30, 40]) == (3, 40)


@pytest.mark.parametrize("adaptive_l1", [False, True])
def test_speculative_greedy_bit_exact_parity_real_and_scripted(adaptive_l1: bool) -> None:
    target = _MiniQwen4Target(vocab_size=256, hidden_size=128, seed=2026)
    drafter = _build_mini_drafter(vocab_size=256, hidden_size=128, quantize_q8=True, seed=777)
    prompt = [3, 17, 42, 99, 120, 7, 55, 88, 14]
    max_tokens = 24

    ref_tokens = _plain_greedy_decode(target, prompt, max_tokens=max_tokens)

    # A. Real mini DFlash2 drafter
    cache_state: Dict[str, Any] = {}
    stats = DFlashSpecStats()
    steps = list(
        speculative_stream_generate_qwen4_dflash(
            target,
            drafter,
            prompt,
            max_tokens=max_tokens,
            temp=0.0,
            adaptive_l1=adaptive_l1,
            cache_state_out=cache_state,
            stats_out=stats,
        )
    )
    assert all(isinstance(s, StreamStep) for s in steps)
    assert [s.token for s in steps] == ref_tokens
    assert cache_state["cache_offset"] == len(prompt) + len(cache_state["ingested_gen_tokens"])
    assert cache_state["ring_seq_pos"] == cache_state["cache_offset"]
    assert cache_state["cache"].has_snapshot is False

    stats_dict = stats.to_dict()
    for required_key in (
        "prompt_tokens",
        "generation_tokens",
        "prompt_tps",
        "generation_tps",
        "mean_emitted_per_cycle",
        "acceptance_rate_pct",
        "draft_ms",
        "verify_ms",
        "rollback_ms",
        "l1_fallback_steps",
        "total_cycles",
        "active_memory_gb",
        "peak_memory_gb",
    ):
        assert required_key in stats_dict
    assert stats_dict["prompt_tokens"] == len(prompt)
    assert stats_dict["generation_tokens"] == len(ref_tokens)

    # B. Scripted 0 / partial (2, 4) / full (7) acceptance schedule
    scripted = _ScriptedAcceptDrafter(
        drafter, ref_tokens, accept_schedule=[0, 2, 7, 4], prompt_len=len(prompt), vocab_size=256
    )
    scripted_state: Dict[str, Any] = {}
    scripted_stats = DFlashSpecStats()
    scripted_steps = list(
        speculative_stream_generate_qwen4_dflash(
            target,
            scripted,  # type: ignore[arg-type]
            prompt,
            max_tokens=max_tokens,
            temp=0.0,
            adaptive_l1=False,
            cache_state_out=scripted_state,
            stats_out=scripted_stats,
        )
    )
    assert [s.token for s in scripted_steps] == ref_tokens
    assert scripted_stats.total_accepted_draft >= 9
    assert scripted_state["cache_offset"] == len(prompt) + len(scripted_state["ingested_gen_tokens"])
    assert scripted_state["ring_seq_pos"] == scripted_state["cache_offset"]
    assert scripted_state["cache"].has_snapshot is False


def test_speculative_mid_block_eos_generator_close_and_prefix_reuse() -> None:
    target = _MiniQwen4Target(vocab_size=256, hidden_size=128, seed=3030)
    base_drafter = _build_mini_drafter(vocab_size=256, hidden_size=128, quantize_q8=False, seed=888)
    prompt = [5, 11, 23, 47, 71, 89]
    full_ref = _plain_greedy_decode(target, prompt, max_tokens=18)

    # Pick a distinct mid-block token inside the first full-acceptance 7-draft block (`2 <= idx <= 6`).
    eos_idx = next(
        (idx for idx in (3, 4, 2, 5, 6) if full_ref[idx] not in full_ref[:idx]),
        None,
    )
    assert eos_idx is not None, f"Expected distinct mid-block token in {full_ref[:7]}"
    eos_tok = full_ref[eos_idx]

    # 1. Mid-block EOS: stops immediately at `eos_idx` and commits ONLY `full_ref[:eos_idx]`
    scripted_eos = _ScriptedAcceptDrafter(
        base_drafter, full_ref, accept_schedule=[7], prompt_len=len(prompt), vocab_size=256
    )
    eos_state: Dict[str, Any] = {}
    eos_steps = list(
        speculative_stream_generate_qwen4_dflash(
            target,
            scripted_eos,  # type: ignore[arg-type]
            prompt,
            max_tokens=18,
            temp=0.0,
            eos_token_ids={eos_tok},
            adaptive_l1=False,
            cache_state_out=eos_state,
        )
    )
    assert [s.token for s in eos_steps] == full_ref[: eos_idx + 1]
    assert eos_state["ingested_gen_tokens"] == full_ref[:eos_idx]
    assert eos_state["cache_offset"] == len(prompt) + eos_idx
    assert eos_state["ring_seq_pos"] == len(prompt) + eos_idx
    assert eos_state["cache"].has_snapshot is False

    # 2. Turn 2 continuation using warm `cache`, warm `ring`, and `prefix_len = cache_offset`
    #    matches single-pass reference decode bit-for-bit!
    turn2_prompt = list(prompt) + list(full_ref[: eos_idx + 1])
    rem_tokens = 18 - (eos_idx + 1)
    turn2_state: Dict[str, Any] = {}
    turn2_steps = list(
        speculative_stream_generate_qwen4_dflash(
            target,
            base_drafter,
            turn2_prompt,
            max_tokens=rem_tokens,
            temp=0.0,
            adaptive_l1=False,
            cache=eos_state["cache"],
            ring=eos_state["ring"],
            prefix_len=eos_state["cache_offset"],
            cache_state_out=turn2_state,
        )
    )
    assert [s.token for s in turn2_steps] == full_ref[eos_idx + 1 : 18]
    assert turn2_state["cache_offset"] == len(turn2_prompt) + len(turn2_state["ingested_gen_tokens"])
    assert turn2_state["ring_seq_pos"] == turn2_state["cache_offset"]

    # 3. Mid-block generator close (`break` on draft index 1 of a full-acceptance block)
    scripted_close = _ScriptedAcceptDrafter(
        base_drafter, full_ref, accept_schedule=[7], prompt_len=len(prompt), vocab_size=256
    )
    close_state: Dict[str, Any] = {}
    gen = speculative_stream_generate_qwen4_dflash(
        target,
        scripted_close,  # type: ignore[arg-type]
        prompt,
        max_tokens=18,
        temp=0.0,
        adaptive_l1=False,
        cache_state_out=close_state,
    )
    got_early: List[int] = []
    for step in gen:
        got_early.append(step.token)
        if len(got_early) == 3:  # first_tok + draft[0] + draft[1] -> break mid-block!
            break
    gen.close()

    assert got_early == full_ref[:3]
    assert close_state["ingested_gen_tokens"] == full_ref[:2]
    assert close_state["cache_offset"] == len(prompt) + 2
    assert close_state["ring_seq_pos"] == len(prompt) + 2
    assert close_state["cache"].has_snapshot is False


def test_speculative_long_prompt_sliding_window_and_stochastic_sanity() -> None:
    target = _MiniQwen4Target(vocab_size=256, hidden_size=128, seed=4040)
    drafter = _build_mini_drafter(
        vocab_size=256,
        hidden_size=128,
        block_size=4,
        sliding_window=16,  # max_ctx_tokens = 12
        quantize_q8=True,
        seed=999,
    )
    # Prompt length 28 > max_ctx_tokens=12 with chunk size 5 (exercises skipped + boundary chunks!)
    long_prompt = [((i * 19 + 7) % 250) for i in range(28)]
    ref_greedy = _plain_greedy_decode(target, long_prompt, max_tokens=12)

    greedy_state: Dict[str, Any] = {}
    greedy_steps = list(
        speculative_stream_generate_qwen4_dflash(
            target,
            drafter,
            long_prompt,
            max_tokens=12,
            temp=0.0,
            prefill_step_size=5,
            adaptive_l1=False,
            cache_state_out=greedy_state,
        )
    )
    assert [s.token for s in greedy_steps] == ref_greedy
    assert greedy_state["ring_ctx_len"] == 12
    assert greedy_state["cache_offset"] == len(long_prompt) + len(greedy_state["ingested_gen_tokens"])
    assert greedy_state["ring_seq_pos"] == greedy_state["cache_offset"]

    # Stochastic mode (`top_k=20` AND `top_k=0`) reproducibility & cache/ring invariants
    for top_k in (20, 0):
        mx.random.seed(1234)
        st_a: Dict[str, Any] = {}
        stats_a = DFlashSpecStats()
        toks_a = [
            s.token
            for s in speculative_stream_generate_qwen4_dflash(
                target,
                drafter,
                long_prompt[:10],
                max_tokens=14,
                temp=0.8,
                top_p=0.95,
                top_k=top_k,
                adaptive_l1=True,
                cache_state_out=st_a,
                stats_out=stats_a,
            )
        ]
        mx.random.seed(1234)
        st_b: Dict[str, Any] = {}
        toks_b = [
            s.token
            for s in speculative_stream_generate_qwen4_dflash(
                target,
                drafter,
                long_prompt[:10],
                max_tokens=14,
                temp=0.8,
                top_p=0.95,
                top_k=top_k,
                adaptive_l1=True,
                cache_state_out=st_b,
            )
        ]
        assert len(toks_a) == 14
        assert all(0 <= t < 256 for t in toks_a)
        assert toks_a == toks_b
        assert st_a["cache_offset"] == 10 + len(st_a["ingested_gen_tokens"])
        assert st_a["ring_seq_pos"] == st_a["cache_offset"]
        assert st_a["cache"].has_snapshot is False
        assert stats_a.generation_tokens == 14


def test_qwen4_auto_kv_quant_and_dflash_discovery(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from coastline_mlx import hub
    from coastline_mlx.qwen4 import model as q4_model

    # 1. resolve_kv_quant auto-tiering (<= 36 GiB -> tq4, > 36 GiB -> bf16)
    monkeypatch.setattr(q4_model, "get_host_memory_gib", lambda: 16.0)
    assert q4_model.resolve_kv_quant("auto") == "tq4"
    monkeypatch.setattr(q4_model, "get_host_memory_gib", lambda: 32.0)
    assert q4_model.resolve_kv_quant("auto") == "tq4"
    monkeypatch.setattr(q4_model, "get_host_memory_gib", lambda: 36.0)
    assert q4_model.resolve_kv_quant("auto") == "tq4"
    monkeypatch.setattr(q4_model, "get_host_memory_gib", lambda: 64.0)
    assert q4_model.resolve_kv_quant("auto") == "bf16"
    assert q4_model.resolve_kv_quant("tq4") == "tq4"
    assert q4_model.resolve_kv_quant("bf16") == "bf16"

    # 2. _find_qwen4_dflash_source: explicit override wins
    assert hub._find_qwen4_dflash_source(tmp_path, override="/custom/dflash") == "/custom/dflash"

    # 3. Bundled model_dir/dflash wins when config.json + *.safetensors exist
    bundled = tmp_path / "dflash"
    bundled.mkdir()
    (bundled / "config.json").write_text("{}", encoding="utf-8")
    (bundled / "model.safetensors").write_bytes(b"")
    assert hub._find_qwen4_dflash_source(tmp_path, allow_download=False) == bundled.absolute()

    # 4. Empty model_dir with HF local cache miss -> None in auto mode, repo ID in on mode
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    import huggingface_hub

    def _raise_miss(*args: Any, **kwargs: Any) -> str:
        assert kwargs.get("local_files_only") is True
        raise FileNotFoundError("not cached")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _raise_miss)
    assert hub._find_qwen4_dflash_source(empty_dir, allow_download=False) is None
    assert hub._find_qwen4_dflash_source(empty_dir, allow_download=True) == hub.DEFAULT_QWEN4_DFLASH_ID

    # 5. End-to-end hub policy: >=20 GiB auto-downloads (with offline fallback); 16 GiB skips auto-download;
    #    explicit --speculative on raises if download fails.
    from types import SimpleNamespace

    (empty_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
    dummy_model = SimpleNamespace(config=SimpleNamespace(eos_token_id=None))
    dummy_tok = SimpleNamespace(eos_token_id=2, convert_tokens_to_ids=lambda _s: -1)
    import transformers

    monkeypatch.setattr(hub, "load_coastline_qwen4", lambda *a, **kw: (dummy_model, {}))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: dummy_tok)

    seen_dflash_calls: List[Any] = []

    def _fake_load_dflash(src: Any, **kw: Any) -> Any:
        seen_dflash_calls.append(src)
        return "fake_drafter"

    monkeypatch.setattr(hub, "load_qwen4_dflash", _fake_load_dflash)

    # 32 GiB Mac -> auto-downloads default DFlash2 repo
    monkeypatch.setattr(hub, "get_host_memory_gib", lambda: 32.0)
    _, d32, _, _, _, _ = hub.load_model_and_tokenizer(empty_dir, speculative="auto", verbose=False)
    assert d32 == "fake_drafter"
    assert seen_dflash_calls == [hub.DEFAULT_QWEN4_DFLASH_ID]

    # 16 GiB Mac -> skips uncached auto-download in `auto` mode to stay under <11 GB RAM
    seen_dflash_calls.clear()
    monkeypatch.setattr(hub, "get_host_memory_gib", lambda: 16.0)
    _, d16, _, _, _, _ = hub.load_model_and_tokenizer(empty_dir, speculative="auto", verbose=False)
    assert d16 is None and seen_dflash_calls == []

    # Offline fallback on 32 GiB Mac in `auto` mode -> falls back cleanly to standalone
    def _fail_offline(*a: Any, **kw: Any) -> Any:
        raise OSError("offline")

    monkeypatch.setattr(hub, "get_host_memory_gib", lambda: 32.0)
    monkeypatch.setattr(hub, "load_qwen4_dflash", _fail_offline)
    _, d_off, _, _, _, _ = hub.load_model_and_tokenizer(empty_dir, speculative="auto", verbose=False)
    assert d_off is None

    # Explicit `--speculative on` raises when download fails
    with pytest.raises(OSError, match="offline"):
        hub.load_model_and_tokenizer(empty_dir, speculative="on", verbose=False)
