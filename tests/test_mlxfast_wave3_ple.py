"""Synthetic parity & rollback tests for Wave 3.4 All-`T` PLE / Engram Metal kernels.

Covers:
  1. `fused_ple_mix_all_t` vs unfused `Qwen4PLELayer` norm/gate/conv_norm across
     `T in {1, 4, 8, 32}` (BF16), weight layouts, `zero_centered=True`, zero/negative
     gate edge cases, suffix-independence (`T=1` serial vs `T=8` batched), and
     `COASTLINE_QWEN4_PLE_ALL_T=0` toggle.
  2. `fused_ple_conv_all_t` vs `Qwen4PLELayer._short_conv` + SiLU + residual across
     `T in {1, 2, 4, 8, 9, 16, 32}` with both `hidden_in=None` and `hidden_in` provided,
     verifying bit-exact `new_conv_state`, `return_conv_history=True` + DFlash2
     rollback (`reconstruct_ple_conv_state`) across all `keep in 0..T`, end-to-end
     mix+conv vs `Qwen4PLELayer` & `fused_ple_gate_conv_t1`, and env toggle.
  3. `fused_ngram_ids_gpu_all_t` vs CPU NumPy `Qwen4PLELayer.compute_ngram_ids` across
     `T in {1, 4, 8, 64}` (`B in {1, 2}`), BOS/EOS in `prev_ctx` and mid-sequence,
     100% exact integer match on `ngram_ids`, `new_ctx`, and `history`, parity with
     `compute_ngram_ids_gpu_t1`, multi-EOS reset, wrapping int64 / negative-hash
     floor-modulo edge cases, `uint32` output dtype, and `COASTLINE_QWEN4_GPU_NGRAM_ALL_T=0`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np
import pytest

from coastline_mlx.qwen4.megakernel import fused_ple_gate_conv_t1
from coastline_mlx.qwen4.model import (
    CoastlineQwen4Config,
    Qwen4PLELayer,
    compute_engram_indices,
)
from coastline_mlx.qwen4.ple_kernels import (
    can_use_ngram_ids_gpu_all_t,
    can_use_ple_conv_all_t,
    can_use_ple_mix_all_t,
    fused_ngram_ids_gpu_all_t,
    fused_ple_conv_all_t,
    fused_ple_mix_all_t,
    gpu_ngram_all_t_enabled,
    ple_all_t_enabled,
    reconstruct_ngram_ctx,
    reconstruct_ple_conv_state,
)


def _to_f32_np(x: mx.array) -> np.ndarray:
    return np.asarray(x.astype(mx.float32), dtype=np.float32)


def _bit_equal_bf16(a: mx.array, b: mx.array) -> bool:
    """Lossless bit-exact comparison for BF16/FP16/FP32 tensors via FP32 IEEE bit patterns."""
    assert a.dtype == b.dtype and a.shape == b.shape
    return bool(
        np.array_equal(
            np.asarray(a.astype(mx.float32), dtype=np.float32).view(np.uint32),
            np.asarray(b.astype(mx.float32), dtype=np.float32).view(np.uint32),
        )
    )


def _rel_l2(got: mx.array, ref: mx.array) -> float:
    g = _to_f32_np(got)
    r = _to_f32_np(ref)
    denom = float(np.linalg.norm(r))
    diff = float(np.linalg.norm(g - r))
    return diff / max(denom, 1e-12)


def _make_ple_layer(
    hidden_size: int = 2048,
    hc_count: int = 4,
    *,
    seed: int = 123,
    eos_id: int = 248_044,
) -> Qwen4PLELayer:
    rng = np.random.default_rng(seed)
    cfg = CoastlineQwen4Config(
        hidden_size=hidden_size,
        hc_count=hc_count,
        num_hidden_layers=2,
        eos_token_id=eos_id,
    )
    ple = Qwen4PLELayer(cfg)
    W = hc_count * hidden_size
    ple.norm_key.load_raw_weight(mx.array((0.25 * rng.standard_normal((W,))).astype(np.float32)))
    ple.norm_query.load_raw_weight(mx.array((0.25 * rng.standard_normal((W,))).astype(np.float32)))
    ple.norm_conv.load_raw_weight(mx.array((0.25 * rng.standard_normal((W,))).astype(np.float32)))
    ple.conv_weight_2d = mx.array(
        (0.25 * rng.standard_normal((W, 4))).astype(np.float32)
    ).astype(mx.bfloat16)

    # Realistic odd 64-bit multipliers + prime vocab sizes + cumulative head offsets
    primes = np.array(
        [
            10_000_019, 10_000_079, 10_000_103, 10_000_121,
            10_000_139, 10_000_141, 10_000_169, 10_000_189,
            10_000_223, 10_000_229, 10_000_247, 10_000_253,
            10_000_261, 10_000_271, 10_000_273, 10_000_289,
        ],
        dtype=np.int64,
    )
    offsets = np.zeros_like(primes)
    offsets[1:] = np.cumsum(primes[:-1])
    # Include large odd multipliers spanning up to ~3.7e13 (matching Qwen4ExpNGramGeometry)
    mults = np.array([15_234_891_023_457, 29_871_234_567_891, 9_123_456_789_013], dtype=np.int64)

    ple.layer_multipliers_np = mults
    ple.vocab_sizes_np = primes
    ple.offsets_np = offsets
    ple.layer_multipliers_mx = mx.array(mults, dtype=mx.int64)
    ple.vocab_sizes_mx = mx.array(primes, dtype=mx.int64)
    ple.offsets_mx = mx.array(offsets, dtype=mx.int64)
    mx.eval(
        ple.norm_key.weight_plus_1,
        ple.norm_query.weight_plus_1,
        ple.norm_conv.weight_plus_1,
        ple.conv_weight_2d,
        ple.layer_multipliers_mx,
        ple.vocab_sizes_mx,
        ple.offsets_mx,
    )
    return ple


def _unfused_ple_mix(
    ple: Qwen4PLELayer,
    keys: mx.array,
    queries: mx.array,
    values: mx.array,
) -> Tuple[mx.array, mx.array]:
    """Exact unfused `Qwen4PLELayer.__call__` mix math (lines 2725-2733 of qwen4/model.py)."""
    B, T, _ = queries.shape
    key_normed = ple.norm_key(keys).reshape(B, T, ple.hc_count, ple.hidden_size)
    query_normed = ple.norm_query(queries).reshape(B, T, ple.hc_count, ple.hidden_size)
    gate = (
        mx.sum(
            key_normed.astype(mx.float32) * query_normed.astype(mx.float32),
            axis=-1,
            keepdims=True,
        )
        / math.sqrt(float(ple.hidden_size))
    )
    gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
    gated_value = (
        mx.sigmoid(gate) * values.astype(mx.float32)[:, :, None, :]
    ).astype(queries.dtype)
    gated_flat = gated_value.reshape(B, T, ple.hc_hidden_size)
    gated_normed = ple.norm_conv(gated_flat)
    return gated_flat, gated_normed


# ==============================================================================
# 1. `fused_ple_mix_all_t` Tests
# ==============================================================================


@pytest.mark.parametrize("seq_len", [1, 4, 8, 32])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_fused_ple_mix_all_t_parity_vs_qwen4_ple_layer(
    monkeypatch: pytest.MonkeyPatch,
    seq_len: int,
    batch_size: int,
) -> None:
    """`fused_ple_mix_all_t` matches unfused `Qwen4PLELayer` norm/gate/conv_norm in BF16."""
    monkeypatch.setenv("COASTLINE_QWEN4_PLE_ALL_T", "1")
    assert ple_all_t_enabled() is True

    ple = _make_ple_layer(hidden_size=2048, hc_count=4, seed=100 + seq_len * 7 + batch_size)
    rng = np.random.default_rng(2000 + seq_len * 13 + batch_size)
    keys = mx.array(rng.standard_normal((batch_size, seq_len, 8192)).astype(np.float32)).astype(mx.bfloat16)
    queries = mx.array(rng.standard_normal((batch_size, seq_len, 8192)).astype(np.float32)).astype(mx.bfloat16)
    values = mx.array(rng.standard_normal((batch_size, seq_len, 2048)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(keys, queries, values)

    if mx.default_device() == mx.gpu and mx.metal.is_available():
        assert can_use_ple_mix_all_t(
            keys,
            queries,
            values,
            ple.norm_key.weight_plus_1,
            ple.norm_query.weight_plus_1,
            ple.norm_conv.weight_plus_1,
        )

    ref_gated, ref_normed = _unfused_ple_mix(ple, keys, queries, values)
    got_gated, got_normed = fused_ple_mix_all_t(
        keys,
        queries,
        values,
        ple.norm_key.weight_plus_1,
        ple.norm_query.weight_plus_1,
        ple.norm_conv.weight_plus_1,
        eps=ple.norm_key.eps,
    )
    mx.eval(ref_gated, ref_normed, got_gated, got_normed)

    assert got_gated.dtype == mx.bfloat16 and got_normed.dtype == mx.bfloat16
    assert got_gated.shape == ref_gated.shape == (batch_size, seq_len, 8192)
    assert got_normed.shape == ref_normed.shape == (batch_size, seq_len, 8192)
    assert _rel_l2(got_gated, ref_gated) < 3e-3
    assert _rel_l2(got_normed, ref_normed) < 3e-3
    assert np.allclose(_to_f32_np(got_gated), _to_f32_np(ref_gated), rtol=2e-2, atol=2e-2)
    assert np.allclose(_to_f32_np(got_normed), _to_f32_np(ref_normed), rtol=2e-2, atol=2e-2)


def test_fused_ple_mix_all_t_weight_layouts_zero_centered_edges_and_env_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `(4, D)` / `(D,)` weights, `zero_centered=True`, zero/negative gate, and env=0."""
    monkeypatch.setenv("COASTLINE_QWEN4_PLE_ALL_T", "1")
    rng = np.random.default_rng(31415)
    D, HC = 256, 4
    W = D * HC
    B, T = 1, 4

    keys = mx.array(rng.standard_normal((B, T, W)).astype(np.float32)).astype(mx.bfloat16)
    queries = mx.array(rng.standard_normal((B, T, W)).astype(np.float32)).astype(mx.bfloat16)
    values = mx.array(rng.standard_normal((B, T, D)).astype(np.float32)).astype(mx.bfloat16)

    raw_wk = mx.array((0.2 * rng.standard_normal((W,))).astype(np.float32))
    raw_wq = mx.array((0.2 * rng.standard_normal((W,))).astype(np.float32))
    raw_wc = mx.array((0.2 * rng.standard_normal((W,))).astype(np.float32))
    wk1 = 1.0 + raw_wk
    wq1 = 1.0 + raw_wq
    wc1 = 1.0 + raw_wc
    mx.eval(keys, queries, values, raw_wk, raw_wq, raw_wc, wk1, wq1, wc1)

    # 1. `zero_centered=True` with raw weights vs `zero_centered=False` with `weight_plus_1`
    g_w1, n_w1 = fused_ple_mix_all_t(keys, queries, values, wk1, wq1, wc1, eps=1e-6)
    g_zc, n_zc = fused_ple_mix_all_t(
        keys, queries, values, raw_wk, raw_wq, raw_wc, eps=1e-6, zero_centered=True
    )
    # 2. `(HC, D)` 2D weight layout
    g_2d, n_2d = fused_ple_mix_all_t(
        keys,
        queries,
        values,
        wk1.reshape(HC, D),
        wq1.reshape(HC, D),
        wc1.reshape(HC, D),
        eps=1e-6,
    )
    # 3. `(D,)` broadcast weight layout
    w_1d = wk1[:D]
    w_tiled = mx.tile(w_1d, (HC,))
    g_1d, n_1d = fused_ple_mix_all_t(keys, queries, values, w_1d, w_1d, w_1d, eps=1e-6)
    g_tl, n_tl = fused_ple_mix_all_t(keys, queries, values, w_tiled, w_tiled, w_tiled, eps=1e-6)
    mx.eval(g_w1, n_w1, g_zc, n_zc, g_2d, n_2d, g_1d, n_1d, g_tl, n_tl)

    assert _bit_equal_bf16(g_w1, g_zc) and _bit_equal_bf16(n_w1, n_zc)
    assert _bit_equal_bf16(g_w1, g_2d) and _bit_equal_bf16(n_w1, n_2d)
    assert _bit_equal_bf16(g_1d, g_tl) and _bit_equal_bf16(n_1d, n_tl)

    # 4. Zero-key edge case (`gate == 0` -> `sigmoid(0) == 0.5`) and strongly negative dot (`queries = -keys`)
    zero_k = mx.zeros_like(keys)
    g_z, n_z = fused_ple_mix_all_t(zero_k, queries, values, wk1, wq1, wc1, eps=1e-6)
    g_neg, n_neg = fused_ple_mix_all_t(keys, -keys, values, wk1, wk1, wc1, eps=1e-6)
    mx.eval(g_z, n_z, g_neg, n_neg)
    expected_half = (0.5 * values.astype(mx.float32)).astype(mx.bfloat16)
    expected_half = mx.tile(expected_half, (1, 1, HC))
    mx.eval(expected_half)
    assert _bit_equal_bf16(g_z, expected_half)
    assert np.all(np.isfinite(_to_f32_np(n_z)))
    assert np.all(np.isfinite(_to_f32_np(g_neg))) and np.all(np.isfinite(_to_f32_np(n_neg)))

    # 5. Env toggle off (`COASTLINE_QWEN4_PLE_ALL_T=0`) matches kernel path
    monkeypatch.setenv("COASTLINE_QWEN4_PLE_ALL_T", "0")
    assert ple_all_t_enabled() is False
    assert can_use_ple_mix_all_t(keys, queries, values, wk1, wq1, wc1) is False
    g_off, n_off = fused_ple_mix_all_t(keys, queries, values, wk1, wq1, wc1, eps=1e-6)
    mx.eval(g_off, n_off)
    assert _rel_l2(g_w1, g_off) < 3e-3
    assert _rel_l2(n_w1, n_off) < 3e-3


def test_fused_ple_mix_all_t_suffix_independence(monkeypatch: pytest.MonkeyPatch) -> None:
    """`fused_ple_mix_all_t` is 100% bit-identical between `T=1` serial and `T=8` verify."""
    monkeypatch.setenv("COASTLINE_QWEN4_PLE_ALL_T", "1")
    ple = _make_ple_layer(hidden_size=2048, hc_count=4, seed=777)
    rng = np.random.default_rng(778)
    T = 8
    keys = mx.array(rng.standard_normal((1, T, 8192)).astype(np.float32)).astype(mx.bfloat16)
    queries = mx.array(rng.standard_normal((1, T, 8192)).astype(np.float32)).astype(mx.bfloat16)
    values = mx.array(rng.standard_normal((1, T, 2048)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(keys, queries, values)

    g_batched, n_batched = fused_ple_mix_all_t(
        keys,
        queries,
        values,
        ple.norm_key.weight_plus_1,
        ple.norm_query.weight_plus_1,
        ple.norm_conv.weight_plus_1,
        eps=ple.norm_key.eps,
    )
    g_steps = []
    n_steps = []
    for t in range(T):
        gt, nt = fused_ple_mix_all_t(
            keys[:, t : t + 1, :],
            queries[:, t : t + 1, :],
            values[:, t : t + 1, :],
            ple.norm_key.weight_plus_1,
            ple.norm_query.weight_plus_1,
            ple.norm_conv.weight_plus_1,
            eps=ple.norm_key.eps,
        )
        g_steps.append(gt)
        n_steps.append(nt)
    g_serial = mx.concatenate(g_steps, axis=1)
    n_serial = mx.concatenate(n_steps, axis=1)
    mx.eval(g_batched, n_batched, g_serial, n_serial)

    assert _bit_equal_bf16(g_batched, g_serial)
    assert _bit_equal_bf16(n_batched, n_serial)


# ==============================================================================
# 2. `fused_ple_conv_all_t` Tests
# ==============================================================================


@pytest.mark.parametrize("seq_len", [1, 2, 4, 8, 9, 16, 32])
@pytest.mark.parametrize("with_residual", [False, True])
def test_fused_ple_conv_all_t_parity_vs_qwen4_short_conv(
    monkeypatch: pytest.MonkeyPatch,
    seq_len: int,
    with_residual: bool,
) -> None:
    """`fused_ple_conv_all_t` matches `Qwen4PLELayer._short_conv` + residual & exact state."""
    monkeypatch.setenv("COASTLINE_QWEN4_PLE_ALL_T", "1")
    ple = _make_ple_layer(hidden_size=2048, hc_count=4, seed=300 + seq_len * 5)
    rng = np.random.default_rng(4000 + seq_len * 19 + (1 if with_residual else 0))

    gated = mx.array(rng.standard_normal((1, seq_len, 8192)).astype(np.float32)).astype(mx.bfloat16)
    normed = mx.array(rng.standard_normal((1, seq_len, 8192)).astype(np.float32)).astype(mx.bfloat16)
    conv_state = mx.array(rng.standard_normal((1, 9, 8192)).astype(np.float32)).astype(mx.bfloat16)
    hidden_in = (
        mx.array(rng.standard_normal((1, seq_len, 8192)).astype(np.float32)).astype(mx.bfloat16)
        if with_residual
        else None
    )
    mx.eval(gated, normed, conv_state)
    if hidden_in is not None:
        mx.eval(hidden_in)

    if mx.default_device() == mx.gpu and mx.metal.is_available():
        assert can_use_ple_conv_all_t(gated, normed, conv_state, ple.conv_weight_2d, hidden_in=hidden_in)

    # Reference 1: exact `Qwen4PLELayer._short_conv` + `gated` (+ optional `hidden_in`)
    ple_cache: Dict[str, Any] = {"conv_state": conv_state}
    ref_conv = ple._short_conv(normed, ple_cache)
    ref_ple = gated + ref_conv
    ref_out = (hidden_in + ref_ple) if hidden_in is not None else ref_ple
    ref_state = ple_cache["conv_state"]

    # Reference 2: FP32-accumulated dilated conv (matching Metal FMA & mx.conv1d precision)
    full_f = mx.concatenate([conv_state, normed], axis=1).astype(mx.float32)
    w_f = ple.conv_weight_2d.astype(mx.float32)
    acc_f = (
        full_f[:, 0:seq_len, :] * w_f[:, 0]
        + full_f[:, 3 : 3 + seq_len, :] * w_f[:, 1]
        + full_f[:, 6 : 6 + seq_len, :] * w_f[:, 2]
        + full_f[:, 9 : 9 + seq_len, :] * w_f[:, 3]
    )
    sv_f = (acc_f * mx.sigmoid(acc_f)).astype(mx.bfloat16)
    ref_f32acc_ple = gated + sv_f
    ref_f32acc_out = (hidden_in + ref_f32acc_ple) if hidden_in is not None else ref_f32acc_ple

    got_out, got_state = fused_ple_conv_all_t(
        gated,
        normed,
        conv_state,
        ple.conv_weight_2d,
        hidden_in=hidden_in,
        return_conv_history=False,
    )
    mx.eval(ref_out, ref_state, ref_f32acc_out, got_out, got_state)

    assert got_out.dtype == mx.bfloat16 and got_state.dtype == mx.bfloat16
    assert got_out.shape == (1, seq_len, 8192)
    assert got_state.shape == (1, 9, 8192)
    # State rollout must be 100% bit-exact for both T < 9 and T >= 9!
    assert _bit_equal_bf16(got_state, ref_state)
    # Tight parity vs Qwen4PLELayer._short_conv (BF16 taps) and near-exact vs FP32-acc ref
    assert _rel_l2(got_out, ref_out) < 1e-2
    assert np.allclose(_to_f32_np(got_out), _to_f32_np(ref_out), rtol=3e-2, atol=4e-2)
    assert _rel_l2(got_out, ref_f32acc_out) < 2e-3
    assert np.allclose(_to_f32_np(got_out), _to_f32_np(ref_f32acc_out), rtol=1.5e-2, atol=1.5e-2)


def test_fused_ple_conv_all_t_batch_none_state_layouts_fp32_and_env_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test B=2, `conv_state=None`, `(C, 4, 1)`/`(C, 1, 4)` weights, FP32 exactness, env=0."""
    monkeypatch.setenv("COASTLINE_QWEN4_PLE_ALL_T", "1")
    rng = np.random.default_rng(5512)
    B, T, C = 2, 11, 128

    gated = mx.array(rng.standard_normal((B, T, C)).astype(np.float32))
    normed = mx.array(rng.standard_normal((B, T, C)).astype(np.float32))
    hidden_in = mx.array(rng.standard_normal((B, T, C)).astype(np.float32))
    conv_w = mx.array((0.25 * rng.standard_normal((C, 4))).astype(np.float32))
    mx.eval(gated, normed, hidden_in, conv_w)

    # Compare FP32 Metal kernel vs pure-MLX env=0 reference with `conv_state=None`
    out_gpu, st_gpu = fused_ple_conv_all_t(gated, normed, None, conv_w, hidden_in=hidden_in)
    out_c41, st_c41 = fused_ple_conv_all_t(
        gated, normed, None, conv_w.reshape(C, 4, 1), hidden_in=hidden_in
    )
    out_c14, st_c14 = fused_ple_conv_all_t(
        gated, normed, None, conv_w.reshape(C, 1, 4), hidden_in=hidden_in
    )

    monkeypatch.setenv("COASTLINE_QWEN4_PLE_ALL_T", "0")
    assert can_use_ple_conv_all_t(gated, normed, None, conv_w, hidden_in=hidden_in) is False
    out_ref, st_ref = fused_ple_conv_all_t(gated, normed, None, conv_w, hidden_in=hidden_in)
    mx.eval(out_gpu, st_gpu, out_c41, st_c41, out_c14, st_c14, out_ref, st_ref)

    assert _bit_equal_bf16(out_gpu, out_c41) and _bit_equal_bf16(out_gpu, out_c14)
    assert _bit_equal_bf16(st_gpu, st_c41) and _bit_equal_bf16(st_gpu, st_c14)
    assert _bit_equal_bf16(st_gpu, st_ref)
    assert float(np.max(np.abs(_to_f32_np(out_gpu) - _to_f32_np(out_ref)))) < 1e-5


@pytest.mark.parametrize("seq_len", [1, 4, 8, 12])
def test_fused_ple_conv_all_t_return_history_and_dflash2_rollback(
    monkeypatch: pytest.MonkeyPatch,
    seq_len: int,
) -> None:
    """Verify `return_conv_history=True`, `reconstruct_ple_conv_state`, and serial T=1 bit-exactness."""
    monkeypatch.setenv("COASTLINE_QWEN4_PLE_ALL_T", "1")
    rng = np.random.default_rng(6000 + seq_len)
    B, C = 1, 512

    gated = mx.array(rng.standard_normal((B, seq_len, C)).astype(np.float32)).astype(mx.bfloat16)
    normed = mx.array(rng.standard_normal((B, seq_len, C)).astype(np.float32)).astype(mx.bfloat16)
    hidden = mx.array(rng.standard_normal((B, seq_len, C)).astype(np.float32)).astype(mx.bfloat16)
    init_state = mx.array(rng.standard_normal((B, 9, C)).astype(np.float32)).astype(mx.bfloat16)
    conv_w = mx.array((0.25 * rng.standard_normal((C, 4))).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(gated, normed, hidden, init_state, conv_w)

    out_fwd, st_fwd = fused_ple_conv_all_t(
        gated, normed, init_state, conv_w, hidden_in=hidden, return_conv_history=False
    )
    out_hist, st_hist, conv_hist = fused_ple_conv_all_t(
        gated, normed, init_state, conv_w, hidden_in=hidden, return_conv_history=True
    )
    ref_hist = mx.concatenate([init_state, normed], axis=1)
    mx.eval(out_fwd, st_fwd, out_hist, st_hist, conv_hist, ref_hist)

    assert _bit_equal_bf16(out_fwd, out_hist)
    assert _bit_equal_bf16(st_fwd, st_hist)
    assert _bit_equal_bf16(conv_hist, ref_hist)

    # Serial T=1 rollout: outputs and EVERY intermediate conv_state must match bit-for-bit!
    cur_state = init_state
    serial_states: List[mx.array] = [cur_state]
    serial_outs: List[mx.array] = []
    for t in range(seq_len):
        ot, cur_state = fused_ple_conv_all_t(
            gated[:, t : t + 1, :],
            normed[:, t : t + 1, :],
            cur_state,
            conv_w,
            hidden_in=hidden[:, t : t + 1, :],
        )
        serial_outs.append(ot)
        serial_states.append(cur_state)
    serial_out_cat = mx.concatenate(serial_outs, axis=1)
    mx.eval(serial_out_cat, *serial_states)

    assert _bit_equal_bf16(out_hist, serial_out_cat)
    assert _bit_equal_bf16(st_hist, serial_states[-1])

    # DFlash2 rollback parity for every possible acceptance count `keep in 0..seq_len`
    for keep in range(seq_len + 1):
        rb_from_hist = mx.contiguous(conv_hist[:, keep : keep + 9, :])
        rb_from_reconstruct = reconstruct_ple_conv_state(init_state, normed, keep, state_len=9)
        mx.eval(rb_from_hist, rb_from_reconstruct)
        assert _bit_equal_bf16(rb_from_hist, serial_states[keep])
        assert _bit_equal_bf16(rb_from_reconstruct, serial_states[keep])


def test_fused_ple_mix_and_conv_end_to_end_vs_ple_layer_and_t1_megakernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chained `fused_ple_mix_all_t -> fused_ple_conv_all_t` matches `Qwen4PLELayer` & `fused_ple_gate_conv_t1`."""
    monkeypatch.setenv("COASTLINE_QWEN4_PLE_ALL_T", "1")
    ple = _make_ple_layer(hidden_size=2048, hc_count=4, seed=909)
    rng = np.random.default_rng(910)

    keys = mx.array(rng.standard_normal((1, 1, 8192)).astype(np.float32)).astype(mx.bfloat16)
    hidden = mx.array(rng.standard_normal((1, 1, 8192)).astype(np.float32)).astype(mx.bfloat16)
    values = mx.array(rng.standard_normal((1, 1, 2048)).astype(np.float32)).astype(mx.bfloat16)
    state = mx.array(rng.standard_normal((1, 9, 8192)).astype(np.float32)).astype(mx.bfloat16)
    eps_mx = mx.array([ple.norm_key.eps], dtype=mx.float32)
    mx.eval(keys, hidden, values, state, eps_mx)

    # All-T 2-launch path (no outer hidden residual so it matches `fused_ple_gate_conv_t1` output)
    gated, normed = fused_ple_mix_all_t(
        keys,
        hidden,
        values,
        ple.norm_key.weight_plus_1,
        ple.norm_query.weight_plus_1,
        ple.norm_conv.weight_plus_1,
        eps=ple.norm_key.eps,
    )
    out_all_t, st_all_t = fused_ple_conv_all_t(
        gated, normed, state, ple.conv_weight_2d, hidden_in=None
    )

    # Existing T=1 megakernel (`qwen4/megakernel.py`)
    out_t1, st_t1 = fused_ple_gate_conv_t1(
        hidden,
        keys,
        values,
        ple.norm_key.weight_plus_1,
        ple.norm_query.weight_plus_1,
        ple.norm_conv.weight_plus_1,
        state,
        ple.conv_weight_2d,
        eps_mx,
    )

    # Unfused `Qwen4PLELayer` reference
    ref_gated, ref_normed = _unfused_ple_mix(ple, keys, hidden, values)
    ple_c: Dict[str, Any] = {"conv_state": state}
    ref_out = ref_gated + ple._short_conv(ref_normed, ple_c)
    ref_st = ple_c["conv_state"]
    mx.eval(out_all_t, st_all_t, out_t1, st_t1, ref_out, ref_st)

    assert _rel_l2(out_all_t, out_t1) < 3e-3
    assert _rel_l2(st_all_t, st_t1) < 3e-3
    assert _rel_l2(out_all_t, ref_out) < 1e-2
    assert _rel_l2(st_all_t, ref_st) < 3e-3


# ==============================================================================
# 3. `fused_ngram_ids_gpu_all_t` Tests
# ==============================================================================


@pytest.mark.parametrize("seq_len", [1, 4, 8, 64])
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("prev_ctx_mode", ["none", "normal", "eos_at_0", "eos_at_1", "both_eos"])
def test_fused_ngram_ids_gpu_all_t_bit_exact_vs_cpu_compute_ngram_ids(
    monkeypatch: pytest.MonkeyPatch,
    seq_len: int,
    batch_size: int,
    prev_ctx_mode: str,
) -> None:
    """100% exact integer match vs CPU `Qwen4PLELayer.compute_ngram_ids` across BOS/EOS cases."""
    monkeypatch.setenv("COASTLINE_QWEN4_GPU_NGRAM_ALL_T", "1")
    assert gpu_ngram_all_t_enabled() is True

    eos_id = 248_044
    ple = _make_ple_layer(hidden_size=256, hc_count=4, seed=42, eos_id=eos_id)
    rng = np.random.default_rng(7000 + seq_len * 31 + batch_size * 7 + len(prev_ctx_mode))

    ids_np = rng.integers(0, 248_320, size=(batch_size, seq_len), dtype=np.int64)
    # Inject BOS/EOS tokens mid-sequence (including consecutive EOS & boundary positions)
    if seq_len >= 4:
        ids_np[0, 1] = eos_id
    if seq_len >= 8:
        ids_np[0, 4] = eos_id
        ids_np[0, 5] = eos_id  # consecutive EOS
        ids_np[0, 7] = eos_id  # EOS at tail
    if seq_len >= 64:
        ids_np[:, 17] = eos_id
        ids_np[:, 19] = eos_id  # EOS separated by 1 token
        ids_np[:, 22] = eos_id  # EOS separated by 2 tokens
        ids_np[:, 63] = eos_id
    if batch_size > 1:
        ids_np[1, 0] = eos_id  # EOS at t=0 on batch 1

    prev_ctx_np: Optional[np.ndarray]
    if prev_ctx_mode == "none":
        prev_ctx_np = None
    elif prev_ctx_mode == "normal":
        prev_ctx_np = rng.integers(1, 240_000, size=(batch_size, 2), dtype=np.int64)
    elif prev_ctx_mode == "eos_at_0":
        prev_ctx_np = np.tile(np.array([[eos_id, 1337]], dtype=np.int64), (batch_size, 1))
    elif prev_ctx_mode == "eos_at_1":
        prev_ctx_np = np.tile(np.array([[1337, eos_id]], dtype=np.int64), (batch_size, 1))
    else:
        prev_ctx_np = np.full((batch_size, 2), eos_id, dtype=np.int64)

    # CPU reference via `Qwen4PLELayer.compute_ngram_ids`
    ple_cache: Dict[str, Any] = {}
    if prev_ctx_np is not None:
        ple_cache["ngram_ctx"] = prev_ctx_np.copy()
    snap_cpu: Dict[str, Any] = {}
    ref_ids_np = ple.compute_ngram_ids(ids_np, ple_cache, snap_out=snap_cpu)
    ref_ctx_np = ple_cache["ngram_ctx"]
    ref_hist_np = snap_cpu["ngram_history"]

    # GPU 1-launch kernel
    ids_mx = mx.array(ids_np, dtype=mx.int64)
    prev_ctx_mx = mx.array(prev_ctx_np, dtype=mx.int64) if prev_ctx_np is not None else None
    mx.eval(ids_mx)
    if prev_ctx_mx is not None:
        mx.eval(prev_ctx_mx)

    if mx.default_device() == mx.gpu and mx.metal.is_available():
        assert can_use_ngram_ids_gpu_all_t(ids_mx, ngram_size=3, heads_per_ngram=8)

    got_ids, got_ctx = fused_ngram_ids_gpu_all_t(
        ids_mx,
        prev_ctx_mx,
        ple.layer_multipliers_mx,
        ple.vocab_sizes_mx,
        ple.offsets_mx,
        eos_id,
        ngram_size=3,
        heads_per_ngram=8,
    )
    got_ids_h, got_ctx_h, got_hist = fused_ngram_ids_gpu_all_t(
        ids_mx,
        prev_ctx_mx,
        ple.layer_multipliers_mx,
        ple.vocab_sizes_mx,
        ple.offsets_mx,
        eos_id,
        ngram_size=3,
        heads_per_ngram=8,
        return_history=True,
    )
    mx.eval(got_ids, got_ctx, got_ids_h, got_ctx_h, got_hist)

    assert got_ids.dtype == mx.int64 and got_ctx.dtype == mx.int64
    assert got_ids.shape == (batch_size, seq_len, 16)
    assert got_ctx.shape == (batch_size, 2)
    assert got_hist.shape == (batch_size, 2 + seq_len)

    assert np.array_equal(np.asarray(got_ids, dtype=np.int64), ref_ids_np)
    assert np.array_equal(np.asarray(got_ctx, dtype=np.int64), ref_ctx_np)
    assert np.array_equal(np.asarray(got_ids_h, dtype=np.int64), ref_ids_np)
    assert np.array_equal(np.asarray(got_ctx_h, dtype=np.int64), ref_ctx_np)
    assert np.array_equal(np.asarray(got_hist, dtype=np.int64), ref_hist_np)


def test_fused_ngram_ids_gpu_all_t_vs_gpu_t1_and_serial_rollout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bit-exact match between `fused_ngram_ids_gpu_all_t` batched, serial T=1, and `compute_ngram_ids_gpu_t1`."""
    monkeypatch.setenv("COASTLINE_QWEN4_GPU_NGRAM_ALL_T", "1")
    eos_id = 248_044
    ple = _make_ple_layer(hidden_size=256, hc_count=4, seed=108, eos_id=eos_id)

    tokens = [101, 202, eos_id, 303, 404, 505, eos_id, eos_id, 606, 707, 808, 909]
    ids_mx = mx.array([tokens], dtype=mx.int32)
    mx.eval(ids_mx)

    # Single-launch batched run
    batch_ids, batch_ctx, batch_hist = fused_ngram_ids_gpu_all_t(
        ids_mx,
        None,
        ple.layer_multipliers_mx,
        ple.vocab_sizes_mx,
        ple.offsets_mx,
        eos_id,
        out_dtype=mx.uint32,
        return_history=True,
    )

    # Serial T=1 rollout via `fused_ngram_ids_gpu_all_t` AND `Qwen4PLELayer.compute_ngram_ids_gpu_t1`
    cur_ctx: Optional[mx.array] = None
    ple_cache_t1: Dict[str, Any] = {}
    serial_all_t_ids: List[mx.array] = []
    serial_t1_ids: List[mx.array] = []
    serial_ctxs: List[mx.array] = [mx.array([[eos_id, eos_id]], dtype=mx.int64)]

    for tok in tokens:
        tok_mx = mx.array([[tok]], dtype=mx.int32)
        step_ids, cur_ctx = fused_ngram_ids_gpu_all_t(
            tok_mx,
            cur_ctx,
            ple.layer_multipliers_mx,
            ple.vocab_sizes_mx,
            ple.offsets_mx,
            eos_id,
            out_dtype=mx.uint32,
        )
        t1_ids = ple.compute_ngram_ids_gpu_t1(mx.array([tok], dtype=mx.int32), ple_cache_t1)
        serial_all_t_ids.append(step_ids)
        serial_t1_ids.append(t1_ids.reshape(1, 1, 16))
        serial_ctxs.append(cur_ctx)

    serial_all_t_cat = mx.concatenate(serial_all_t_ids, axis=1)
    serial_t1_cat = mx.concatenate(serial_t1_ids, axis=1)
    mx.eval(
        batch_ids,
        batch_ctx,
        batch_hist,
        serial_all_t_cat,
        serial_t1_cat,
        ple_cache_t1["ngram_ctx_mx"],
        *serial_ctxs,
    )

    assert batch_ids.dtype == mx.uint32
    assert np.array_equal(np.asarray(batch_ids), np.asarray(serial_all_t_cat))
    assert np.array_equal(np.asarray(batch_ids), np.asarray(serial_t1_cat))
    assert np.array_equal(np.asarray(batch_ctx), np.asarray(serial_ctxs[-1]))
    assert np.array_equal(np.asarray(batch_ctx), np.asarray(ple_cache_t1["ngram_ctx_mx"]))

    # Verify rollback reconstruction for every `keep in 0..len(tokens)`
    for keep in range(len(tokens) + 1):
        rb_hist = batch_hist[:, keep : keep + 2]
        rb_rec = reconstruct_ngram_ctx(None, ids_mx, keep, eos_id=eos_id, ngram_size=3)
        mx.eval(rb_hist, rb_rec)
        assert np.array_equal(np.asarray(rb_hist), np.asarray(serial_ctxs[keep]))
        assert np.array_equal(np.asarray(rb_rec), np.asarray(serial_ctxs[keep]))


def test_fused_ngram_ids_gpu_all_t_wrapping_int64_multi_eos_and_env_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify negative/wrapping int64 hashes, multi-EOS tokens, 1D inputs, and env=0 fallback."""
    monkeypatch.setenv("COASTLINE_QWEN4_GPU_NGRAM_ALL_T", "1")
    eos_primary = 248_044
    eos_secondary = 248_046

    # Deliberately choose huge odd int64 multipliers whose product wraps 64-bit signed int
    # and produces negative XOR values to stress exact two's-complement & floor-modulo!
    mult_np = np.array(
        [
            np.int64(-3_141_592_653_589_793_239),
            np.int64(7_182_818_284_590_452_353),
            np.int64(-5_772_156_649_015_328_607),
        ],
        dtype=np.int64,
    )
    primes_np = np.array([1009 + 2 * i for i in range(16)], dtype=np.int64)
    offsets_np = np.zeros_like(primes_np)
    offsets_np[1:] = np.cumsum(primes_np[:-1])

    ids_np = np.array([[10, 20, 30, 40, eos_primary, 50, 60, 70]], dtype=np.int64)
    prev_np = np.array([[12345, 67890]], dtype=np.int64)

    # 1. Exact int64 wrapping + negative-hash floor-modulo vs NumPy `compute_engram_indices`
    with np.errstate(over="ignore"):
        ref_ids, ref_hist = compute_engram_indices(
            ids_np,
            prev_np,
            layer_multipliers_np=mult_np,
            vocab_sizes_np=primes_np,
            offsets_np=offsets_np,
            ngram_size=3,
            heads_per_ngram=8,
            eos_id=eos_primary,
        )
    got_ids, got_ctx = fused_ngram_ids_gpu_all_t(
        mx.array(ids_np[0], dtype=mx.uint32),  # 1D uint32 input
        mx.array(prev_np[0], dtype=mx.int64),  # 1D prev_ctx
        mx.array(mult_np, dtype=mx.int64),
        mx.array(primes_np, dtype=mx.int64),
        mx.array(offsets_np, dtype=mx.int64),
        [eos_primary],
        ngram_size=3,
        heads_per_ngram=8,
    )
    mx.eval(got_ids, got_ctx)
    assert np.array_equal(np.asarray(got_ids, dtype=np.int64), ref_ids)
    assert np.array_equal(np.asarray(got_ctx, dtype=np.int64), ref_hist[:, -2:])

    # 2. Multi-EOS token list `[eos_primary, eos_secondary]`: both reset segments, fill with `eos_primary`
    ids_multi = mx.array([[10, 20, eos_secondary, 30, 40, eos_primary, 50]], dtype=mx.int64)
    got_multi, ctx_multi = fused_ngram_ids_gpu_all_t(
        ids_multi,
        None,
        mx.array(mult_np, dtype=mx.int64),
        mx.array(primes_np, dtype=mx.int64),
        mx.array(offsets_np, dtype=mx.int64),
        [eos_primary, eos_secondary],
        ngram_size=3,
        heads_per_ngram=8,
    )
    monkeypatch.setenv("COASTLINE_QWEN4_GPU_NGRAM_ALL_T", "0")
    assert gpu_ngram_all_t_enabled() is False
    assert can_use_ngram_ids_gpu_all_t(ids_multi) is False
    ref_multi, ref_ctx_multi = fused_ngram_ids_gpu_all_t(
        ids_multi,
        None,
        mx.array(mult_np, dtype=mx.int64),
        mx.array(primes_np, dtype=mx.int64),
        mx.array(offsets_np, dtype=mx.int64),
        [eos_primary, eos_secondary],
        ngram_size=3,
        heads_per_ngram=8,
    )
    # Also verify `ids_multi` at position 3 (right after `eos_secondary`) matches position 6 (right after `eos_primary`)
    # when token value is identical -> reset to `[eos_primary, eos_primary]`!
    mx.eval(got_multi, ctx_multi, ref_multi, ref_ctx_multi)
    assert np.array_equal(np.asarray(got_multi), np.asarray(ref_multi))
    assert np.array_equal(np.asarray(ctx_multi), np.asarray(ref_ctx_multi))

    # Position 3 has token=30 right after eos_secondary -> shifts must both be `eos_primary`,
    # which is identical to a fresh sequence starting with `[30]` and `prev_ctx=None`!
    with np.errstate(over="ignore"):
        fresh_30, _ = compute_engram_indices(
            np.array([[30]], dtype=np.int64),
            None,
            layer_multipliers_np=mult_np,
            vocab_sizes_np=primes_np,
            offsets_np=offsets_np,
            ngram_size=3,
            heads_per_ngram=8,
            eos_id=eos_primary,
        )
    assert np.array_equal(np.asarray(got_multi[0, 3:4, :], dtype=np.int64), fresh_30[0])
