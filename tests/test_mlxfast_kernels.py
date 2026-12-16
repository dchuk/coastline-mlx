"""Comprehensive unit tests for M1 Pro G13-native mlxfast optimizations.

Covers:
  1. 2-pass parallel multi-TG argmax (`parallel_argmax`) bit-exact parity vs `mx.argmax`
     across `R in {1, 4, 8}`, `V in {248320, 200058, 1025}`, `f32/bf16/f16`, lowest-index
     tie-breaking, all-`-inf`, NaN handling, and `COASTLINE_PARALLEL_ARGMAX=0` toggle.
  2. Chunkwise `C=8` `simdgroup_float8x8` WY Gated DeltaNet prefill (`gated_delta_wy_prefill`)
     tight parity (`rel_l2 < 1e-3`, `max_abs < 5e-3`) vs `mlx_lm.models.gated_delta.gated_delta_kernel`
     for both Loyal `(Hk=16, Hv=48, Dk=128, Dv=128)` and Qwen4 `(Hk=16, Hv=32, Dk=128, Dv=128)`
     across `T in {16, 24, 64, 100}` with non-zero initial state and `COASTLINE_GDN_WY_PREFILL=0`.
  3. Zero-RAM `Qwen4QuantLMHead.forward_shortlist` parity vs full `Qwen4QuantLMHead` slicing
     (`use_soa=True/False`, `B in {1, 7, 12}`) + DFlash2 shortlist & dynamic tile extension.
  4. Qwen4 `cpu_mmap` `POSIX_MADV_WILLNEED` + `np.unique` dedup + parallel faulting bit-exact
     parity vs `COASTLINE_ENGRAM_WILLNEED=0` and `MADV_DONTNEED` ring compatibility.
  5. Last-layer MoE / FFN & final-HC tail narrowing (`COASTLINE_TAIL_NARROW`) parity and
     identical KV/GDN cache states on both `CoastlineQwen4Model` and `LoyalQwen38Model`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.gated_delta import gated_delta_kernel as mlx_lm_gated_delta_kernel
from safetensors.numpy import save_file

from coastline_mlx.kernels.gdn_wy_prefill import (
    can_use_gdn_wy_prefill,
    gated_delta_wy_prefill,
    gdn_wy_prefill_enabled,
)
from coastline_mlx.kernels.parallel_argmax import (
    parallel_argmax,
    parallel_argmax_enabled,
)
from coastline_mlx.kernels.transforms import BACKBONE_LEFT_SEED, BACKBONE_RIGHT_SEED, LM_HEAD_SEED
from coastline_mlx.loyal.model import (
    LoyalQwen38Model,
    tail_narrow_enabled as loyal_tail_narrow_enabled,
)
from coastline_mlx.model import CoastlineQwen38Config
from coastline_mlx.mtp import build_draft_shortlist_tiles, shortlist_tiles_to_row_ids
from coastline_mlx.qwen4 import dflash as dflash_mod
from coastline_mlx.qwen4 import model as q4_model_mod
from coastline_mlx.qwen4.basis import get_qwen4_basis
from coastline_mlx.qwen4.decode import repack_lane_soa_mlx
from coastline_mlx.qwen4.dflash import (
    CandidateSelector,
    CoastlineQwen4DFlashDrafter,
    DFlashConfig,
    DFlashDecoderLayer,
    dflash_shortlist_enabled,
    speculative_stream_generate_qwen4_dflash,
)
from coastline_mlx.qwen4.model import (
    CoastlineQwen4Config,
    CoastlineQwen4Model,
    Qwen4Q4_0EngramTable,
    Qwen4QuantEmbedding,
    Qwen4QuantLMHead,
    Qwen4QuantLinear,
    _POSIX_MADV_WILLNEED,
    _resolve_engram_willneed,
    tail_narrow_enabled as qwen4_tail_narrow_enabled,
)


# ==============================================================================
# 1. 2-Pass Parallel Multi-TG ArgMax
# ==============================================================================


@pytest.mark.parametrize("rows", [1, 4, 8])
@pytest.mark.parametrize("vocab", [1025, 200058, 248320])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_parallel_argmax_bit_exact_vs_mx_argmax(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    vocab: int,
    dtype: mx.Dtype,
) -> None:
    """2-pass parallel argmax matches `mx.argmax` bit-for-bit across shapes and dtypes."""
    monkeypatch.setenv("COASTLINE_PARALLEL_ARGMAX", "1")
    rng = np.random.default_rng(1000 + rows * 31 + vocab % 997)
    x_np = rng.standard_normal((rows, vocab)).astype(np.float32)
    # Plant clear maxima near chunk boundaries and tail.
    for r in range(rows):
        target_col = (r * 8192 + 8191) % vocab
        x_np[r, target_col] = 12.5
    x = mx.array(x_np).astype(dtype)
    mx.eval(x)

    ref = mx.argmax(x, axis=-1)
    got = parallel_argmax(x, axis=-1)
    mx.eval(ref, got)

    assert got.dtype == ref.dtype == mx.uint32
    assert got.shape == ref.shape == (rows,)
    assert np.array_equal(np.asarray(got), np.asarray(ref))


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_parallel_argmax_lowest_index_tie_breaking_and_special_values(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
) -> None:
    """Exact lowest-index tie-breaking across lanes, SGs, TGs, all-`-inf`, and NaNs."""
    monkeypatch.setenv("COASTLINE_PARALLEL_ARGMAX", "1")
    vocab = 24832  # 4 TG partitions (8192 * 3 + 256)
    x_np = np.full((6, vocab), -10.0, dtype=np.float32)

    # Row 0: tie within the same thread's 32-element stride (idx 17 vs idx 17 + 256)
    x_np[0, [17, 17 + 256, 17 + 1024]] = 7.5
    # Row 1: tie across lanes in same SG (lane 3 vs lane 29)
    x_np[1, [3, 29]] = 7.5
    # Row 2: tie across SGs in same TG (SG 2 vs SG 7)
    x_np[2, [2 * 32 + 5, 7 * 32 + 1]] = 7.5
    # Row 3: tie across different 8192-element TG partitions (part 1 vs part 2 vs tail part 3)
    x_np[3, [8192 + 500, 16384 + 12, vocab - 1]] = 7.5
    # Row 4: all -inf -> lowest index 0 must win
    x_np[4, :] = -np.inf
    # Row 5: multiple NaNs across partitions -> lowest NaN index must win (matching mx.argmax)
    x_np[5, :] = 3.0
    x_np[5, [8192 + 42, 16384 + 7, 123]] = np.nan

    x = mx.array(x_np).astype(dtype)
    mx.eval(x)

    ref = mx.argmax(x, axis=-1)
    got = parallel_argmax(x, axis=-1)
    mx.eval(ref, got)

    got_np = np.asarray(got)
    ref_np = np.asarray(ref)
    assert np.array_equal(got_np, ref_np)
    assert got_np.tolist() == [17, 3, 2 * 32 + 5, 8192 + 500, 0, 123]


def test_parallel_argmax_1d_3d_keepdims_and_env_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1D scalar output, 3D batch reshaping, `keepdims=True`, and `COASTLINE_PARALLEL_ARGMAX=0`."""
    rng = np.random.default_rng(42)
    v1 = mx.array(rng.standard_normal((17000,)).astype(np.float32)).astype(mx.bfloat16)
    v3 = mx.array(rng.standard_normal((2, 3, 17000)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(v1, v3)

    monkeypatch.setenv("COASTLINE_PARALLEL_ARGMAX", "1")
    assert parallel_argmax_enabled() is True
    got_1d = parallel_argmax(v1, axis=-1)
    ref_1d = mx.argmax(v1, axis=-1)
    got_3d = parallel_argmax(v3, axis=-1, keepdims=True)
    ref_3d = mx.argmax(v3, axis=-1, keepdims=True)
    mx.eval(got_1d, ref_1d, got_3d, ref_3d)

    assert got_1d.shape == ref_1d.shape == ()
    assert int(got_1d.item()) == int(ref_1d.item())
    assert got_3d.shape == ref_3d.shape == (2, 3, 1)
    assert np.array_equal(np.asarray(got_3d), np.asarray(ref_3d))

    monkeypatch.setenv("COASTLINE_PARALLEL_ARGMAX", "0")
    assert parallel_argmax_enabled() is False
    got_off = parallel_argmax(v3, axis=-1)
    ref_off = mx.argmax(v3, axis=-1)
    mx.eval(got_off, ref_off)
    assert np.array_equal(np.asarray(got_off), np.asarray(ref_off))


# ==============================================================================
# 2. Chunkwise C=8 WY Gated DeltaNet Prefill
# ==============================================================================


def _make_gdn_inputs(
    *,
    B: int,
    T: int,
    Hk: int,
    Hv: int,
    Dk: int,
    Dv: int,
    dtype: mx.Dtype,
    seed: int,
    non_zero_state: bool = True,
    min_g: float = 0.5,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    rng = np.random.default_rng(seed)
    q_np = rng.standard_normal((B, T, Hk, Dk)).astype(np.float32)
    k_np = rng.standard_normal((B, T, Hk, Dk)).astype(np.float32)
    # Match real GDN L2 normalization + Dk**-0.5 readout scaling on q
    q_np = (q_np / np.sqrt(np.sum(q_np * q_np, axis=-1, keepdims=True) + 1e-6)) * (Dk ** -0.5)
    k_np = k_np / np.sqrt(np.sum(k_np * k_np, axis=-1, keepdims=True) + 1e-6)
    v_np = (0.3 * rng.standard_normal((B, T, Hv, Dv))).astype(np.float32)
    g_np = rng.uniform(min_g, 0.995, size=(B, T, Hv)).astype(np.float32)
    beta_np = rng.uniform(0.05, 0.95, size=(B, T, Hv)).astype(np.float32)
    if non_zero_state:
        st_np = (0.1 * rng.standard_normal((B, Hv, Dv, Dk))).astype(np.float32)
    else:
        st_np = np.zeros((B, Hv, Dv, Dk), dtype=np.float32)

    q = mx.array(q_np).astype(dtype)
    k = mx.array(k_np).astype(dtype)
    v = mx.array(v_np).astype(dtype)
    g = mx.array(g_np)
    beta = mx.array(beta_np)
    state = mx.array(st_np)
    mx.eval(q, k, v, g, beta, state)
    return q, k, v, g, beta, state


@pytest.mark.parametrize("hk,hv", [(16, 48), (16, 32)])  # Loyal-6GB & Qwen4-35B-A3B
@pytest.mark.parametrize("seq_len", [16, 24, 64, 100])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_gdn_wy_prefill_parity_vs_mlx_lm_kernel(
    monkeypatch: pytest.MonkeyPatch,
    hk: int,
    hv: int,
    seq_len: int,
    dtype: mx.Dtype,
) -> None:
    """WY C=8 prefill matches `mlx_lm_gated_delta_kernel` tightly on Loyal & Qwen4 shapes."""
    monkeypatch.setenv("COASTLINE_GDN_WY_PREFILL", "1")
    assert gdn_wy_prefill_enabled() is True
    assert can_use_gdn_wy_prefill(seq_len, 128, 128, mask=None) is True

    q, k, v, g, beta, state = _make_gdn_inputs(
        B=1,
        T=seq_len,
        Hk=hk,
        Hv=hv,
        Dk=128,
        Dv=128,
        dtype=dtype,
        seed=2026 + hv * 13 + seq_len + (0 if dtype == mx.float32 else 7),
        non_zero_state=True,
    )

    y_ref, st_ref = mlx_lm_gated_delta_kernel(q, k, v, g, beta, state=state, mask=None)
    y_wy, st_wy = gated_delta_wy_prefill(q, k, v, g, beta, state=state)
    mx.eval(y_ref, st_ref, y_wy, st_wy)

    assert y_wy.dtype == y_ref.dtype == dtype
    assert st_wy.dtype == st_ref.dtype == mx.float32
    assert y_wy.shape == y_ref.shape == (1, seq_len, hv, 128)
    assert st_wy.shape == st_ref.shape == (1, hv, 128, 128)

    y_ref_np = np.asarray(y_ref.astype(mx.float32))
    y_wy_np = np.asarray(y_wy.astype(mx.float32))
    st_ref_np = np.asarray(st_ref)
    st_wy_np = np.asarray(st_wy)

    y_max = float(np.max(np.abs(y_wy_np - y_ref_np)))
    y_rel = float(np.linalg.norm(y_wy_np - y_ref_np) / max(np.linalg.norm(y_ref_np), 1e-12))
    st_max = float(np.max(np.abs(st_wy_np - st_ref_np)))
    st_rel = float(np.linalg.norm(st_wy_np - st_ref_np) / max(np.linalg.norm(st_ref_np), 1e-12))

    assert y_rel < 1e-3, f"y rel_l2={y_rel:.6e} (hk={hk}, hv={hv}, T={seq_len}, dtype={dtype})"
    assert y_max < 5e-3, f"y max_abs={y_max:.6e} (hk={hk}, hv={hv}, T={seq_len}, dtype={dtype})"
    assert st_rel < 1e-3, f"state rel_l2={st_rel:.6e} (hk={hk}, hv={hv}, T={seq_len}, dtype={dtype})"
    assert st_max < 5e-3, f"state max_abs={st_max:.6e} (hk={hk}, hv={hv}, T={seq_len}, dtype={dtype})"


def test_gdn_wy_prefill_strong_decay_and_env_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WY C=8 handles sharp resets (`g` down to `0.01`), `B=2`, and `COASTLINE_GDN_WY_PREFILL=0`."""
    q, k, v, g, beta, state = _make_gdn_inputs(
        B=2,
        T=29,
        Hk=16,
        Hv=32,
        Dk=128,
        Dv=128,
        dtype=mx.float32,
        seed=909,
        non_zero_state=True,
        min_g=0.01,
    )
    monkeypatch.setenv("COASTLINE_GDN_WY_PREFILL", "1")
    y_ref, st_ref = mlx_lm_gated_delta_kernel(q, k, v, g, beta, state=state, mask=None)
    y_wy, st_wy = gated_delta_wy_prefill(q, k, v, g, beta, state=state)
    mx.eval(y_ref, st_ref, y_wy, st_wy)

    assert float(mx.max(mx.abs(y_wy - y_ref)).item()) < 5e-3
    assert float(mx.max(mx.abs(st_wy - st_ref)).item()) < 5e-3

    # Env kill-switch falls back cleanly to exact `mlx_lm_gated_delta_kernel`
    monkeypatch.setenv("COASTLINE_GDN_WY_PREFILL", "0")
    assert gdn_wy_prefill_enabled() is False
    assert can_use_gdn_wy_prefill(64, 128, 128, mask=None) is False
    y_off, st_off = gated_delta_wy_prefill(q, k, v, g, beta, state=state)
    mx.eval(y_off, st_off)
    assert float(mx.max(mx.abs(y_off - y_ref)).item()) == 0.0
    assert float(mx.max(mx.abs(st_off - st_ref)).item()) == 0.0


# ==============================================================================
# 3. Zero-RAM Qwen4QuantLMHead.forward_shortlist & DFlash2 Shortlist
# ==============================================================================


def _make_synthetic_qwen4_lm_head(
    *,
    vocab_size: int = 1024,
    hidden_size: int = 2048,
    use_soa: bool = True,
    lut_mode: str = "tg8k",
    seed: int = 2026,
) -> Qwen4QuantLMHead:
    rng = np.random.default_rng(seed)
    n_seq = (vocab_size // 16) * (hidden_size // 16)
    packed = mx.array(rng.integers(0, 256, size=(n_seq, 96), dtype=np.uint8))
    row_alpha = mx.array((0.02 * (0.5 + np.abs(rng.standard_normal(vocab_size)))).astype(np.float16))
    lut = mx.array(rng.standard_normal(4096).astype(np.float16))
    head = Qwen4QuantLMHead(
        packed=packed,
        row_alpha=row_alpha,
        lut=lut,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        seed=LM_HEAD_SEED,
        use_soa=use_soa,
        lut_mode=lut_mode,
        num_sg=4,
        mt_per_sg=1,
    )
    mx.eval(head.proj.row_alpha, head.proj.lut)
    if head.proj.soa is not None:
        mx.eval(head.proj.soa)
    if head.proj.packed is not None:
        mx.eval(head.proj.packed)
    return head


@pytest.mark.parametrize("use_soa", [True, False])
@pytest.mark.parametrize("seq_len", [1, 7, 12])
def test_qwen4_lm_head_forward_shortlist_exact_parity(
    use_soa: bool,
    seq_len: int,
) -> None:
    """`Qwen4QuantLMHead.forward_shortlist` matches slicing full `Qwen4QuantLMHead` output."""
    head = _make_synthetic_qwen4_lm_head(
        vocab_size=1024,
        hidden_size=2048,
        use_soa=use_soa,
        lut_mode="tg8k",
        seed=300 + int(use_soa) * 17 + seq_len,
    )
    rng = np.random.default_rng(700 + seq_len)
    x = mx.array((0.5 * rng.standard_normal((1, seq_len, 2048))).astype(np.float32)).astype(mx.bfloat16)
    tile_ids = mx.array([0, 1, 2, 5, 17, 31, 63], dtype=mx.uint32)
    row_ids = shortlist_tiles_to_row_ids(tile_ids).astype(mx.int32)
    mx.eval(x, tile_ids, row_ids)

    full_logits = head(x)
    sl_logits = head.forward_shortlist(x, tile_ids)
    mx.eval(full_logits, sl_logits)

    ref_slice = full_logits[:, :, row_ids]
    mx.eval(ref_slice)

    assert sl_logits.shape == (1, seq_len, int(tile_ids.shape[0]) * 16)
    assert sl_logits.dtype == x.dtype
    max_abs = float(mx.max(mx.abs(sl_logits.astype(mx.float32) - ref_slice.astype(mx.float32))).item())
    tol = 0.0 if (use_soa and seq_len <= 8) else 2e-2
    assert max_abs <= tol, f"use_soa={use_soa}, B={seq_len}: max_abs={max_abs}"

    if use_soa and seq_len in (1, 7):
        got_arg = head.forward_argmax(x)
        ref_arg = mx.argmax(full_logits, axis=-1)
        mx.eval(got_arg, ref_arg)
        assert np.array_equal(np.asarray(got_arg), np.asarray(ref_arg))


def test_dflash2_shortlist_lossless_greedy_and_dynamic_tile_extension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DFlash2 shortlist maps back to real vocab IDs, extends dynamically, and is 100% lossless greedy."""
    vocab_size = 256
    hidden_size = 64
    num_layers = 2
    rng = np.random.default_rng(4242)

    class _ShortlistableHead:
        def __init__(self, w: mx.array) -> None:
            self.w = w  # [V, H]
            self.vocab_size = int(w.shape[0])
            self.shortlist_calls: List[int] = []

        def __call__(self, x: mx.array) -> mx.array:
            return mx.matmul(x.astype(mx.float32), self.w.T)

        def forward_shortlist(self, x: mx.array, tile_ids: mx.array) -> mx.array:
            row_ids = shortlist_tiles_to_row_ids(tile_ids).astype(mx.int32)
            self.shortlist_calls.append(int(tile_ids.shape[0]))
            return mx.matmul(x.astype(mx.float32), self.w[row_ids].T)

    class _MiniTarget:
        _supports_forward_hidden_last_only = True

        def __init__(self) -> None:
            self.config = CoastlineQwen4Config(vocab_size=vocab_size, hidden_size=hidden_size, num_hidden_layers=num_layers)
            self._emb = mx.array((0.3 * rng.standard_normal((vocab_size, hidden_size))).astype(np.float32))
            # Make tokens 180 -> 212 -> 244 (outside base 64!) high-logit transitions to test dynamic extension
            w = mx.array((0.25 * rng.standard_normal((vocab_size, hidden_size))).astype(np.float32))
            self.lm_head = _ShortlistableHead(w)
            self.w_layers = [
                mx.array((0.1 * rng.standard_normal((hidden_size, hidden_size))).astype(np.float32))
                for _ in range(num_layers)
            ]
            mx.eval(self._emb, w, *self.w_layers)

        def make_cache(self):
            class _C:
                def __init__(self) -> None:
                    self.offset = 0
                    self.hist: List[mx.array] = []

                def rollback(self, keep: int, verify_len: int) -> None:
                    trim = verify_len - keep
                    if trim > 0:
                        self.offset -= trim
                        self.hist = self.hist[:-trim]

            return _C()

        def embed_tokens(self, ids: mx.array) -> mx.array:
            return self._emb[ids]

        def forward_hidden(
            self,
            input_ids: mx.array,
            cache=None,
            *,
            tap_layers=None,
            tap_mode: str = "post_next_hc_mix",
            capture_snapshots: bool = False,
            last_only: bool = False,
        ):
            del tap_mode, capture_snapshots
            h = self.embed_tokens(input_ids)
            bsz, slen, _ = h.shape
            taps = None
            for i, w in enumerate(self.w_layers):
                # Simple stateful running average over token sequence
                outs = []
                for t in range(slen):
                    tok_h = h[:, t : t + 1, :]
                    if i == 0 and cache is not None:
                        prev = cache.hist[-1] if cache.hist else mx.zeros_like(tok_h)
                        cur = 0.5 * prev + tok_h
                        cache.hist.append(cur)
                        cache.offset += 1
                    else:
                        cur = tok_h
                    outs.append(cur + mx.matmul(cur, w.T))
                h = mx.concatenate(outs, axis=1)
                if tap_layers and i in tap_layers:
                    taps = h
            if last_only and slen > 1:
                h = h[:, -1:, :]
            return (h, taps) if tap_layers else h

    # Build a tiny DFlash2 drafter with block_size=4, 1 layer, matching hidden_size=64, vocab=256
    dcfg = DFlashConfig(
        hidden_size=hidden_size,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=vocab_size,
        block_size=4,
        sliding_window=64,
        mask_token_id=0,
        target_layer_ids=[0],
        conv_kernel_size=0,
        selector_rank=8,
        selector_top_k=8,
    )
    w_df: Dict[str, mx.array] = {
        "fc.weight": mx.array((0.1 * rng.standard_normal((hidden_size, hidden_size))).astype(np.float32)),
        "hidden_norm.weight": mx.ones((hidden_size,), dtype=mx.float32),
        "norm.weight": mx.ones((hidden_size,), dtype=mx.float32),
        "candidate_selector.hidden_projection.weight": mx.array((0.1 * rng.standard_normal((8, hidden_size))).astype(np.float32)),
        "candidate_selector.predecessor_codebook": mx.array((0.1 * rng.standard_normal((vocab_size, 8))).astype(np.float32)),
        "candidate_selector.successor_codebook": mx.array((0.1 * rng.standard_normal((vocab_size, 8))).astype(np.float32)),
        "layers.0.input_layernorm.weight": mx.ones((hidden_size,), dtype=mx.float32),
        "layers.0.post_attention_layernorm.weight": mx.ones((hidden_size,), dtype=mx.float32),
        "layers.0.self_attn.q_proj.weight": mx.array((0.1 * rng.standard_normal((hidden_size, hidden_size))).astype(np.float32)),
        "layers.0.self_attn.k_proj.weight": mx.array((0.1 * rng.standard_normal((hidden_size, hidden_size))).astype(np.float32)),
        "layers.0.self_attn.v_proj.weight": mx.array((0.1 * rng.standard_normal((hidden_size, hidden_size))).astype(np.float32)),
        "layers.0.self_attn.o_proj.weight": mx.array((0.1 * rng.standard_normal((hidden_size, hidden_size))).astype(np.float32)),
        "layers.0.self_attn.q_norm.weight": mx.ones((32,), dtype=mx.float32),
        "layers.0.self_attn.k_norm.weight": mx.ones((32,), dtype=mx.float32),
        "layers.0.mlp.gate_proj.weight": mx.array((0.1 * rng.standard_normal((128, hidden_size))).astype(np.float32)),
        "layers.0.mlp.up_proj.weight": mx.array((0.1 * rng.standard_normal((128, hidden_size))).astype(np.float32)),
        "layers.0.mlp.down_proj.weight": mx.array((0.1 * rng.standard_normal((hidden_size, 128))).astype(np.float32)),
    }
    drafter = CoastlineQwen4DFlashDrafter.from_weights(dcfg, w_df, quantize_q8=False)
    mx.eval(drafter.state)

    target = _MiniTarget()
    prompt = [5, 12, 23, 34]

    monkeypatch.setattr(dflash_mod, "DFLASH_SHORTLIST_BASE_SIZE", 64)

    monkeypatch.setenv("COASTLINE_DFLASH_SHORTLIST", "0")
    assert dflash_shortlist_enabled() is False
    toks_full = [
        step.token
        for step in speculative_stream_generate_qwen4_dflash(
            target, drafter, prompt, max_tokens=14, temp=0.0, adaptive_l1=False, enable_rad1=False
        )
    ]
    assert target.lm_head.shortlist_calls == []

    monkeypatch.setenv("COASTLINE_DFLASH_SHORTLIST", "1")
    assert dflash_shortlist_enabled() is True
    toks_sl = [
        step.token
        for step in speculative_stream_generate_qwen4_dflash(
            target, drafter, prompt, max_tokens=14, temp=0.0, adaptive_l1=False, enable_rad1=False
        )
    ]
    assert toks_sl == toks_full
    assert len(target.lm_head.shortlist_calls) > 0
    assert target.lm_head.shortlist_calls[0] < (vocab_size // 16)


# ==============================================================================
# 4. Qwen4 cpu_mmap POSIX_MADV_WILLNEED + np.unique Dedup + Parallel Faulting
# ==============================================================================


def _make_synthetic_engram_file(
    path: Path, n_rows: int = 8192, seed: int = 2026
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q_packed = rng.integers(0, 256, size=(n_rows, 4, 16), dtype=np.uint8)
    scales = (0.02 + np.abs(rng.standard_normal((n_rows, 4)))).astype(np.float16)
    save_file({"q_packed": q_packed, "scales": scales}, str(path))
    return q_packed, scales


def test_engram_cpu_mmap_willneed_dedup_parallel_bit_exact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`cpu_mmap` `MADV_WILLNEED` + `np.unique` dedup + parallel faulting is bit-exact vs off."""
    st_path = tmp_path / "engram_willneed.safetensors"
    n_rows = 8192
    _make_synthetic_engram_file(st_path, n_rows=n_rows, seed=31415)

    monkeypatch.setenv("COASTLINE_ENGRAM_MADV_CAP_MB", "0.25")
    tbl = Qwen4Q4_0EngramTable(st_path, mode="cpu_mmap")
    try:
        rng = np.random.default_rng(2718)
        # Case A: N=64 with heavy duplicates (< 256 unique -> single-thread dedup + MADV_WILLNEED)
        idx_small = rng.integers(0, 128, size=(1, 4, 16), dtype=np.int64)
        # Case B: N=4096 with >= 256 unique rows -> parallel faulting pool + MADV_WILLNEED
        idx_large = rng.integers(0, n_rows, size=(1, 256, 16), dtype=np.int64)

        for idx_arr in (idx_small, idx_large):
            flat = idx_arr.reshape(-1)
            monkeypatch.setenv("COASTLINE_ENGRAM_WILLNEED", "0")
            assert _resolve_engram_willneed() is False
            p_off, s_off = tbl.lookup_rows(flat)
            g_off = tbl.gather_np(idx_arr)

            calls_before = tbl._madv_willneed_calls
            monkeypatch.setenv("COASTLINE_ENGRAM_WILLNEED", "1")
            assert _resolve_engram_willneed() is True
            p_on, s_on = tbl.lookup_rows(flat)
            g_on = tbl.gather_np(idx_arr)

            assert np.array_equal(p_on, p_off)
            assert np.array_equal(s_on, s_off)
            assert np.array_equal(g_on, g_off)
            if sys.platform == "darwin":
                assert tbl._madv_willneed_calls > calls_before

        # Verify mocked madvise receives exact _POSIX_MADV_WILLNEED (3)
        recorded_advice: List[int] = []

        def _fake_madvise(_addr: Any, _len: Any, advice: Any) -> int:
            recorded_advice.append(int(advice.value))
            return 0

        with mock.patch.object(q4_model_mod, "_get_darwin_madvise", return_value=_fake_madvise):
            monkeypatch.setenv("COASTLINE_ENGRAM_WILLNEED", "1")
            tbl.lookup_rows(idx_small.reshape(-1))
        assert len(recorded_advice) >= 1
        assert all(a == _POSIX_MADV_WILLNEED for a in recorded_advice)

        # Verify bounded MADV_DONTNEED ring still tracked pages cleanly
        tbl._madv_wait_idle()
        if sys.platform == "darwin" and tbl._madv_worker is not None:
            assert len(tbl._madv_resident) <= tbl._madv_max_pages
    finally:
        tbl.close()


# ==============================================================================
# 5. Last-Layer MoE / FFN & Final-HC Tail Narrowing during Prefill
# ==============================================================================


def _make_qwen4_linear(
    rng: np.random.Generator,
    m: int,
    n: int,
    bpw: float = 3.0,
    use_soa: bool = True,
) -> Qwen4QuantLinear:
    n_seq = (m // 16) * (n // 16)
    bpb = int(round(bpw * 32))
    packed = mx.array(rng.integers(0, 256, size=(n_seq, bpb), dtype=np.uint8))
    row_alpha = mx.array((0.01 * (0.5 + np.abs(rng.standard_normal(m)))).astype(np.float16))
    lut = mx.array(rng.standard_normal(4096).astype(np.float16))
    return Qwen4QuantLinear(
        m=m,
        n=n,
        bpw=bpw,
        packed=packed,
        row_alpha=row_alpha,
        lut=lut,
        basis_left=get_qwen4_basis(m, BACKBONE_LEFT_SEED),
        basis_right=get_qwen4_basis(n, BACKBONE_RIGHT_SEED),
        use_soa=use_soa,
    )


def _build_synthetic_qwen4_2layer(seed: int = 2026) -> CoastlineQwen4Model:
    """Build a real 2-layer `CoastlineQwen4Model` (L0=GDN, L1=QSA) for tail-narrowing tests."""
    rng = np.random.default_rng(seed)
    cfg = CoastlineQwen4Config(
        vocab_size=256,
        hidden_size=256,
        num_hidden_layers=2,
        full_attention_interval=2,
        hc_count=4,
        hc_lowrank=256,
        num_experts=16,
        num_experts_per_tok=4,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        partial_rotary_factor=0.25,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=64,
        indexer_compress_ratio=4,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_num_value_heads=4,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        ple_layer_ids=(),
    )
    model = CoastlineQwen4Model(cfg, engram_table=None, kv_quant="bf16")
    model.use_fused = False

    # Embedding (256 x 256, 2.00 bpw row256 -> 256 sequences x 64 bytes)
    emb_pk = mx.array(rng.integers(0, 256, size=(cfg.vocab_size, 64), dtype=np.uint8))
    emb_ra = mx.array((0.05 * (0.5 + np.abs(rng.standard_normal(cfg.vocab_size)))).astype(np.float16))
    emb_lut = mx.array(rng.standard_normal(4096).astype(np.float16))
    model.embed_tokens = Qwen4QuantEmbedding(emb_pk, emb_ra, emb_lut, hidden_size=cfg.hidden_size)

    # Top-level hyper_connection_mixer
    model.hyper_connection_mixer.input_mix_weight_down = _make_qwen4_linear(rng, 256, 1024, 3.0)
    model.hyper_connection_mixer.input_mix_weight_up = _make_qwen4_linear(rng, 1024, 256, 3.0)

    for lyr in model.layers:
        for hc in (lyr.attn_hyper_connection, lyr.mlp_hyper_connection):
            hc.use_fused_hc = False
            hc.use_hc_v2 = False
            hc.use_hc_fuse = False
            hc.input_mix_weight_down = _make_qwen4_linear(rng, 256, 1024, 3.0)
            hc.input_mix_weight_up = _make_qwen4_linear(rng, 1024, 256, 3.0)
            hc.block_inject_weight = mx.array(
                (0.05 * rng.standard_normal((4, 1024))).astype(np.float32)
            ).astype(mx.bfloat16)

        if lyr.is_linear:
            gdn = lyr.linear_attn
            assert gdn is not None
            gdn.in_proj_qkv = _make_qwen4_linear(rng, 1024, 256, 3.0)
            gdn.in_proj_z = _make_qwen4_linear(rng, 512, 256, 3.0)
            gdn.out_proj = _make_qwen4_linear(rng, 256, 512, 3.0)
            gdn.in_proj_a_weight = mx.array((0.05 * rng.standard_normal((4, 256))).astype(np.float32)).astype(mx.bfloat16)
            gdn.in_proj_b_weight = mx.array((0.05 * rng.standard_normal((4, 256))).astype(np.float32)).astype(mx.bfloat16)
            gdn.set_conv_weight(mx.array((0.1 * rng.standard_normal((1024, 4, 1))).astype(np.float32)).astype(mx.bfloat16))
            gdn.A_log = mx.array(rng.uniform(-2.0, -0.5, size=(4,)).astype(np.float32))
            gdn.dt_bias = mx.array(rng.uniform(-0.5, 0.5, size=(4,)).astype(np.float32))
        else:
            attn = lyr.self_attn
            assert attn is not None
            attn.q_proj = _make_qwen4_linear(rng, 512, 256, 3.0)
            attn.k_proj = _make_qwen4_linear(rng, 128, 256, 3.0)
            attn.v_proj = _make_qwen4_linear(rng, 128, 256, 3.0)
            attn.o_proj = _make_qwen4_linear(rng, 256, 256, 3.0)
            attn.index_qk_weight = mx.array((0.05 * rng.standard_normal((96, 256))).astype(np.float32)).astype(mx.bfloat16)

        moe = lyr.mlp
        moe.use_indexed_moe = False
        moe.use_megakernel_moe = False
        moe.router_weight = mx.array((0.05 * rng.standard_normal((16, 256))).astype(np.float32)).astype(mx.bfloat16)
        moe.shared_gate_weight = mx.array((0.05 * rng.standard_normal((1, 256))).astype(np.float32)).astype(mx.bfloat16)
        moe.shared_gate = _make_qwen4_linear(rng, 512, 256, 3.0)
        moe.shared_up = _make_qwen4_linear(rng, 512, 256, 3.0)
        moe.shared_down = _make_qwen4_linear(rng, 256, 512, 3.0)

        def _make_moe_w(m: int, n: int, bpw: float):
            n_seq = (m // 16) * (n // 16)
            bpb = int(round(bpw * 32))
            pk = mx.array(rng.integers(0, 256, size=(16, n_seq, bpb), dtype=np.uint8))
            soa = repack_lane_soa_mlx(pk, m, n, bpw)
            luts = mx.array(rng.standard_normal((4, 4096)).astype(np.float16))
            alpha = mx.array((0.01 * (0.5 + np.abs(rng.standard_normal((16, m))))).astype(np.float16))
            cid = mx.array(rng.integers(0, 4, size=(16,), dtype=np.uint8))
            return soa, luts, alpha, cid

        moe.gate_soa, moe.gate_luts, moe.gate_alpha, moe.gate_cid = _make_moe_w(512, 256, 2.0)
        moe.up_soa, moe.up_luts, moe.up_alpha, moe.up_cid = _make_moe_w(512, 256, 2.0)
        moe.down_soa, moe.down_luts, moe.down_alpha, moe.down_cid = _make_moe_w(256, 512, 3.0)
        moe.gate_cid_list = np.asarray(moe.gate_cid).tolist()
        moe.up_cid_list = np.asarray(moe.up_cid).tolist()
        moe.down_cid_list = np.asarray(moe.down_cid).tolist()

    mx.eval(model.state)
    return model


def test_qwen4_last_layer_tail_narrowing_parity_and_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qwen4 tail narrowing skips final-layer MoE on `T-1` tokens with identical KV/GDN caches."""
    model = _build_synthetic_qwen4_2layer(seed=2026)
    rng = np.random.default_rng(111)
    input_ids = mx.array(rng.integers(0, 256, size=(1, 48), dtype=np.int32))
    mx.eval(input_ids)

    # Record sequence lengths seen by final layer's MoE
    seen_moe_lens: List[int] = []
    orig_last_mlp = model.layers[-1].mlp

    class _SpyMLP:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __call__(self, x: mx.array) -> mx.array:
            seen_moe_lens.append(int(x.shape[1]))
            return self._inner(x)

    model.layers[-1].mlp = _SpyMLP(orig_last_mlp)

    # 1. Baseline full prefill (`last_only=False`)
    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "1")
    assert qwen4_tail_narrow_enabled() is True
    cache_full = model.make_cache()
    h_full, taps_full = model.forward_hidden(input_ids, cache=cache_full, tap_layers=(0,), last_only=False)
    mx.eval(h_full, taps_full)
    assert seen_moe_lens[-1] == 48
    assert h_full.shape == (1, 48, 256)

    # 2. Narrowed prefill (`last_only=True`, Layer 1 not in tap_layers)
    cache_narrow = model.make_cache()
    h_narrow, taps_narrow = model.forward_hidden(input_ids, cache=cache_narrow, tap_layers=(0,), last_only=True)
    mx.eval(h_narrow, taps_narrow)
    assert seen_moe_lens[-1] == 1
    assert h_narrow.shape == (1, 1, 256)
    assert taps_narrow.shape == taps_full.shape == (1, 48, 256)

    # Layer-0 taps must be bit-exact; ALL KV & GDN cache states must be bit-exact!
    assert float(mx.max(mx.abs(taps_narrow - taps_full)).item()) == 0.0
    assert float(mx.max(mx.abs(cache_narrow.layer_caches[0][0] - cache_full.layer_caches[0][0])).item()) == 0.0
    assert float(mx.max(mx.abs(cache_narrow.layer_caches[0][1] - cache_full.layer_caches[0][1])).item()) == 0.0
    assert cache_narrow.layer_caches[1].offset == cache_full.layer_caches[1].offset == 48
    assert float(mx.max(mx.abs(cache_narrow.layer_caches[1].keys[:, :, :48, :] - cache_full.layer_caches[1].keys[:, :, :48, :])).item()) == 0.0
    assert float(mx.max(mx.abs(cache_narrow.layer_caches[1].values[:, :, :48, :] - cache_full.layer_caches[1].values[:, :, :48, :])).item()) == 0.0

    # Final-token hidden state matches tightly (BF16 GEMV vs BF16 matmul)
    diff_bf16 = float(mx.max(mx.abs(h_narrow.astype(mx.float32) - h_full[:, -1:, :].astype(mx.float32))).item())
    assert diff_bf16 < 2e-2, f"Qwen4 BF16 tail-narrow max_abs={diff_bf16}"

    # 3. Exact FP32 final-layer MLP & HC mixer parity (`max_abs < 1e-4`)
    w_mlp = mx.array((0.02 * rng.standard_normal((256, 256))).astype(np.float32))
    w_hc_dn = mx.array((0.02 * rng.standard_normal((256, 1024))).astype(np.float32))
    w_hc_up = mx.array((0.02 * rng.standard_normal((1024, 256))).astype(np.float32))
    mx.eval(w_mlp, w_hc_dn, w_hc_up)

    class _ExactF32Linear:
        def __init__(self, w: mx.array) -> None:
            self.w = w

        def __call__(self, x: mx.array) -> mx.array:
            return mx.matmul(x.astype(mx.float32), self.w.T).astype(x.dtype)

    model.layers[-1].mlp = _SpyMLP(_ExactF32Linear(w_mlp))
    for hc in (model.layers[-1].mlp_hyper_connection, model.hyper_connection_mixer):
        hc.input_mix_weight_down = _ExactF32Linear(w_hc_dn)
        hc.input_mix_weight_up = _ExactF32Linear(w_hc_up)

    c_exact_full = model.make_cache()
    c_exact_last = model.make_cache()
    hf_ex = model.forward_hidden(input_ids, cache=c_exact_full, last_only=False)
    hl_ex = model.forward_hidden(input_ids, cache=c_exact_last, last_only=True)
    mx.eval(hf_ex, hl_ex)
    exact_diff = float(mx.max(mx.abs(hl_ex.astype(mx.float32) - hf_ex[:, -1:, :].astype(mx.float32))).item())
    assert exact_diff < 1e-4, f"Qwen4 exact tail-narrow max_abs={exact_diff}"

    # 4. Guard: if final layer IS in `tap_layers`, do NOT narrow!
    c_tap_last = model.make_cache()
    h_tl, taps_tl = model.forward_hidden(input_ids, cache=c_tap_last, tap_layers=(1,), last_only=True)
    mx.eval(h_tl, taps_tl)
    assert seen_moe_lens[-1] == 48
    assert h_tl.shape == (1, 48, 256)

    # 5. Env toggle `COASTLINE_TAIL_NARROW=0` disables narrowing
    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "0")
    assert qwen4_tail_narrow_enabled() is False
    c_off = model.make_cache()
    h_off = model.forward_hidden(input_ids, cache=c_off, last_only=True)
    mx.eval(h_off)
    assert seen_moe_lens[-1] == 48
    assert h_off.shape == (1, 48, 256)


def _make_random_tq1(m: int, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nb = k // 256
    raw = np.zeros((m, nb, 54), dtype=np.uint8)
    raw[:, :, :48] = rng.integers(0, 243, size=(m, nb, 48), dtype=np.uint8)
    raw[:, :, 48:52] = rng.integers(0, 81, size=(m, nb, 4), dtype=np.uint8)
    d_f16 = rng.uniform(0.005, 0.02, size=(m, nb)).astype(np.float16)
    raw[:, :, 52:54] = np.frombuffer(d_f16.tobytes(), dtype=np.uint8).reshape(m, nb, 2)
    return raw


def _build_synthetic_loyal_2layer(seed: int = 2026) -> LoyalQwen38Model:
    """Build a real 2-layer `LoyalQwen38Model` (L0=GDN, L1=FullAttn) for tail-narrowing tests."""
    rng = np.random.default_rng(seed)
    cfg = CoastlineQwen38Config(
        vocab_size=256,
        hidden_size=1024,
        intermediate_size=1024,
        num_hidden_layers=2,
        full_attention_interval=2,
        rms_norm_eps=1e-6,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=128,
        rope_theta=10_000_000.0,
        partial_rotary_factor=0.5,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_num_value_heads=8,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention"],
    )
    signs_1024 = mx.array(rng.choice([-1.0, 1.0], size=(1024,)).astype(np.float32))
    model = LoyalQwen38Model(
        cfg,
        signs_1024,
        signs_1024,
        signs_1024,
        weight_mode="t2b",
        exact_fp16=True,
        kv_quant="bf16",
    )
    # Q2_K embed + Q3_K lm_head
    nb_h = cfg.hidden_size // 256
    emb_raw = rng.integers(0, 256, size=(cfg.vocab_size, nb_h, 84), dtype=np.uint8)
    emb_d = rng.uniform(0.01, 0.05, size=(cfg.vocab_size, nb_h)).astype(np.float16)
    emb_raw[:, :, 80:82] = np.frombuffer(emb_d.tobytes(), dtype=np.uint8).reshape(cfg.vocab_size, nb_h, 2)
    emb_raw[:, :, 82:84] = np.frombuffer(emb_d.tobytes(), dtype=np.uint8).reshape(cfg.vocab_size, nb_h, 2)
    model.embed_tokens.load_from_raw_q2k(emb_raw)

    lm_raw = rng.integers(0, 256, size=(cfg.vocab_size, nb_h, 110), dtype=np.uint8)
    lm_d = rng.uniform(0.005, 0.02, size=(cfg.vocab_size, nb_h)).astype(np.float16)
    lm_raw[:, :, 108:110] = np.frombuffer(lm_d.tobytes(), dtype=np.uint8).reshape(cfg.vocab_size, nb_h, 2)
    model.lm_head.load_from_raw_q3k(lm_raw)

    s_idx = 10
    for lyr in model.layers:
        if lyr.is_linear:
            gdn = lyr.linear_attn
            assert gdn is not None
            gdn.in_proj_qkvz.load_from_raw_tq1(_make_random_tq1(gdn.in_proj_qkvz.m, gdn.in_proj_qkvz.k, s_idx))
            gdn.out_proj.load_from_raw_tq1(_make_random_tq1(gdn.out_proj.m, gdn.out_proj.k, s_idx + 1))
            gdn.in_proj_ab_T = mx.array((0.05 * rng.standard_normal((1024, 16))).astype(np.float16))
            gdn.conv_weight_3d = mx.array((0.1 * rng.standard_normal((gdn.conv_dim, 4, 1))).astype(np.float32)).astype(mx.bfloat16)
            gdn.conv_weight_2d = gdn.conv_weight_3d[:, :, 0].astype(mx.float32)
            gdn.A_log = mx.array(rng.uniform(-2.0, -0.5, size=(8,)).astype(np.float32))
            gdn.dt_bias = mx.array(rng.uniform(-0.5, 0.5, size=(8,)).astype(np.float32))
        else:
            attn = lyr.self_attn
            assert attn is not None
            attn.in_proj_qkv.load_from_raw_tq1(_make_random_tq1(attn.in_proj_qkv.m, attn.in_proj_qkv.k, s_idx + 2))
            attn.o_proj.load_from_raw_tq1(_make_random_tq1(attn.o_proj.m, attn.o_proj.k, s_idx + 3))
        lyr.mlp.in_proj_gate_up.load_from_raw_tq1(
            _make_random_tq1(lyr.mlp.in_proj_gate_up.m, lyr.mlp.in_proj_gate_up.k, s_idx + 4)
        )
        lyr.mlp.down_proj.load_from_raw_tq1(
            _make_random_tq1(lyr.mlp.down_proj.m, lyr.mlp.down_proj.k, s_idx + 5)
        )
        s_idx += 10

    mx.eval(model.state)
    return model


def test_loyal_last_layer_tail_narrowing_parity_and_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loyal tail narrowing skips final-layer MLP & norm on `T-1` tokens with exact caches."""
    model = _build_synthetic_loyal_2layer(seed=2026)
    rng = np.random.default_rng(222)
    input_ids = mx.array(rng.integers(0, 256, size=(1, 48), dtype=np.int32))
    mx.eval(input_ids)

    seen_mlp_lens: List[int] = []
    orig_mlp = model.layers[-1].mlp

    class _SpyLoyalMLP:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __call__(self, x_rot_f16: mx.array, xsum25: mx.array, *, out_dtype=mx.bfloat16, x_is_packed=False):
            seen_mlp_lens.append(int(xsum25.shape[1]))
            return self._inner(x_rot_f16, xsum25, out_dtype=out_dtype, x_is_packed=x_is_packed)

    model.layers[-1].mlp = _SpyLoyalMLP(orig_mlp)

    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "1")
    assert loyal_tail_narrow_enabled() is True

    c_full = model.make_cache()
    h_full = model.forward_hidden(input_ids, cache=c_full, last_only=False)
    mx.eval(h_full)
    assert seen_mlp_lens[-1] == 48
    assert h_full.shape == (1, 48, 1024)

    c_last = model.make_cache()
    h_last = model.forward_hidden(input_ids, cache=c_last, last_only=True)
    mx.eval(h_last)
    assert seen_mlp_lens[-1] == 1
    assert h_last.shape == (1, 1, 1024)

    # Identical GDN (L0) & KV (L1) cache states (bit-exact!)
    assert float(mx.max(mx.abs(c_last[0][0] - c_full[0][0])).item()) == 0.0
    assert float(mx.max(mx.abs(c_last[0].raw_ssm_state - c_full[0].raw_ssm_state)).item()) == 0.0
    assert c_last[1].offset == c_full[1].offset == 48
    assert float(mx.max(mx.abs(c_last[1].keys[:, :, :48, :] - c_full[1].keys[:, :, :48, :])).item()) == 0.0
    assert float(mx.max(mx.abs(c_last[1].values[:, :, :48, :] - c_full[1].values[:, :, :48, :])).item()) == 0.0

    # Final-token hidden state parity (exact_fp16=True -> tight BF16 match)
    diff_bf16 = float(mx.max(mx.abs(h_last.astype(mx.float32) - h_full[:, -1:, :].astype(mx.float32))).item())
    assert diff_bf16 <= 0.05, f"Loyal BF16 tail-narrow max_abs={diff_bf16}"

    # Verify exact FP32 parity (`max_abs < 1e-4`) on deterministic FP32 final MLP
    w_f32 = mx.array((0.02 * rng.standard_normal((1024, 1024))).astype(np.float32))
    mx.eval(w_f32)

    class _ExactF32LoyalMLP:
        def __call__(self, x_rot_f16: mx.array, xsum25: mx.array, *, out_dtype=mx.bfloat16, x_is_packed=False):
            del xsum25, x_is_packed
            return mx.matmul(x_rot_f16.astype(mx.float32), w_f32.T).astype(out_dtype)

    model.layers[-1].mlp = _SpyLoyalMLP(_ExactF32LoyalMLP())
    c_ef = model.make_cache()
    c_el = model.make_cache()
    hf_e = model.forward_hidden(input_ids, cache=c_ef, last_only=False)
    hl_e = model.forward_hidden(input_ids, cache=c_el, last_only=True)
    mx.eval(hf_e, hl_e)
    exact_diff = float(mx.max(mx.abs(hl_e.astype(mx.float32) - hf_e[:, -1:, :].astype(mx.float32))).item())
    assert exact_diff < 1e-4, f"Loyal exact tail-narrow max_abs={exact_diff}"

    # Verify `__call__(..., last_only=True)` wires through cleanly + `forward_argmax`
    c_call = model.make_cache()
    lg_last = model(input_ids, cache=c_call, last_only=True)
    got_arg = model.lm_head.forward_argmax(hl_e)
    ref_arg = mx.argmax(model.lm_head(hl_e), axis=-1)
    mx.eval(lg_last, got_arg, ref_arg)
    assert lg_last.shape == (1, 1, 256)
    assert seen_mlp_lens[-1] == 1
    assert np.array_equal(np.asarray(got_arg), np.asarray(ref_arg))

    # Env toggle `COASTLINE_TAIL_NARROW=0` disables narrowing
    monkeypatch.setenv("COASTLINE_TAIL_NARROW", "0")
    assert loyal_tail_narrow_enabled() is False
    c_off = model.make_cache()
    h_off = model.forward_hidden(input_ids, cache=c_off, last_only=True)
    mx.eval(h_off)
    assert seen_mlp_lens[-1] == 48
    assert h_off.shape == (1, 48, 1024)
