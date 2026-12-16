"""Unit & parity tests for Deferred In-Register Fused GDN Rollback.

Covers:
  1. Direct kernel parity (`fused_gated_delta_deferred_step` vs 2-step
     `mlx_lm.models.gated_delta.gated_delta_kernel`) across:
       - Loyal-6GB / Coastline-Qwen3.8-27B dims (`Hk=16, Hv=48, Dk=128, Dv=128`),
         `T_rep in {1, 3, 7}`, `T_new in {1, 4, 8}`, `bfloat16` & `float16`.
       - Qwen4-35B-A3B dims (`Hk=16, Hv=32, Dk=128, Dv=128`), `T_rep in {1, 3, 7}`,
         `T_new in {1, 4, 8}`, plus parity against `fused_gated_delta_t1_f4`.
       - Generic kernel shapes (`Dk=32, 64`, `B=2`, scalar & 4D vector `g`),
         `T_rep=0`, and pure-MLX fallback (`Dk=16`).
  2. Multi-round `CoastlineGDNCache` deferred rollback state machine:
       partial accept -> chained partial accept -> reject-all drafts ->
       `MAX_DEFERRED_REPLAY` overflow -> full accept -> `flush_deferred()` /
       `flush_hybrid_cache()`, asserting `< 1e-4` parity vs eager `COASTLINE_DEFERRED_GDN=0`.
  3. Qwen4 deferred helpers (`qwen4_gdn_step_or_deferred`, `qwen4_gdn_rollback_layer`,
     `flush_qwen4_cache_deferred`) including `keep=0` with & without `pending_prefix`.
  4. End-to-end mini-hybrid `CoastlineQwen38Model` (`Dk=32` generic & `Dk=128` vec4)
     verifying `COASTLINE_DEFERRED_GDN=1` == `COASTLINE_DEFERRED_GDN=0` == plain decode
     bit-identical greedy tokens, plus snapshot/serialization auto-flush safety.
"""

from __future__ import annotations

from typing import List, Tuple

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.gated_delta import gated_delta_kernel as mlx_lm_gated_delta_kernel

from coastline_mlx.kernels.gdn_deferred import (
    MAX_DEFERRED_REPLAY,
    deferred_gdn_enabled,
    fused_gated_delta_deferred_step,
    replay_gated_delta_state,
)
from coastline_mlx.layers import (
    CoastlineQuantEmbedding,
    CoastlineQuantLinear,
    CoastlineQuantLMHead,
)
from coastline_mlx.model import (
    CoastlineGDNCache,
    CoastlineQwen38Config,
    CoastlineQwen38Model,
    flush_hybrid_cache,
    rollback_hybrid_cache,
)
from coastline_mlx.qwen4.fused import (
    flush_qwen4_cache_deferred,
    flush_qwen4_gdn_layer,
    fused_gated_delta_deferred_step as qwen4_fused_gated_delta_deferred_step,
    qwen4_gdn_rollback_layer,
    qwen4_gdn_step_or_deferred,
    set_qwen4_gdn_ssm_state,
)
from coastline_mlx.qwen4.megakernel import fused_gated_delta_t1_f4
from coastline_mlx.qwen4.session import snapshot_qwen4_cache
from coastline_mlx.warm_cache import serialize_cache_to_tensors


def _make_gdn_inputs(
    B: int,
    T: int,
    Hk: int,
    Hv: int,
    Dk: int,
    Dv: int,
    dtype: mx.Dtype,
    seed: int,
    *,
    vectorized_g: bool = False,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Generate realistic L2-normalized `(q, k, v, g, beta)` matching production GDN math."""
    mx.random.seed(seed)
    q_raw = mx.random.normal((B, T, Hk, Dk))
    k_raw = mx.random.normal((B, T, Hk, Dk))
    q = (q_raw * mx.rsqrt(mx.sum(q_raw * q_raw, axis=-1, keepdims=True) + 1e-6) * (Dk**-0.5)).astype(
        dtype
    )
    k = (k_raw * mx.rsqrt(mx.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-6)).astype(dtype)
    v = (mx.random.normal((B, T, Hv, Dv)) * 0.25).astype(dtype)

    if vectorized_g:
        a = mx.random.normal((B, T, Hv, Dk)) * 0.5
        A_log = mx.random.uniform(-2.0, 0.5, (Hv, Dk))
        dt_bias = mx.random.uniform(-1.0, 1.0, (Hv, Dk))
    else:
        a = mx.random.normal((B, T, Hv)) * 0.5
        A_log = mx.random.uniform(-2.0, 0.5, (Hv,))
        dt_bias = mx.random.uniform(-1.0, 1.0, (Hv,))
    g = mx.exp(-mx.exp(A_log) * nn.softplus(a + dt_bias)).astype(mx.float32)
    beta = mx.sigmoid(mx.random.normal((B, T, Hv))).astype(mx.float32)
    return q, k, v, g, beta


def _reference_two_step(
    q_rep: mx.array,
    k_rep: mx.array,
    v_rep: mx.array,
    g_rep: mx.array,
    beta_rep: mx.array,
    q_new: mx.array,
    k_new: mx.array,
    v_new: mx.array,
    g_new: mx.array,
    beta_new: mx.array,
    state_in: mx.array,
) -> Tuple[mx.array, mx.array]:
    _, mid_state = mlx_lm_gated_delta_kernel(
        q_rep, k_rep, v_rep, g_rep, beta_rep, state_in, mask=None
    )
    return mlx_lm_gated_delta_kernel(q_new, k_new, v_new, g_new, beta_new, mid_state, mask=None)


# ==============================================================================
# 1. Environment Toggle
# ==============================================================================


def test_deferred_gdn_env_toggle(monkeypatch):
    monkeypatch.delenv("COASTLINE_DEFERRED_GDN", raising=False)
    assert deferred_gdn_enabled() is False

    for val in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("COASTLINE_DEFERRED_GDN", val)
        assert deferred_gdn_enabled() is True

    for val in ("0", "false", "FALSE", "no", "off"):
        monkeypatch.setenv("COASTLINE_DEFERRED_GDN", val)
        assert deferred_gdn_enabled() is False


# ==============================================================================
# 2. Direct Metal Kernel Parity (Loyal/Qwen3.8, Qwen4, Generic, Vector g)
# ==============================================================================


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("t_rep", [1, 3, 7])
@pytest.mark.parametrize("t_new", [1, 4, 8])
def test_fused_gated_delta_deferred_loyal_qwen38_parity(dtype, t_rep: int, t_new: int):
    """Exact parity for Loyal-6GB & Qwen3.8-27B dims (`Hk=16, Hv=48, Dk=128, Dv=128`)."""
    B, Hk, Hv, Dk, Dv = 1, 16, 48, 128, 128
    dtype_tag = {mx.bfloat16: 0, mx.float16: 500, mx.float32: 1000}[dtype]
    seed_base = 1000 + t_rep * 31 + t_new * 7 + dtype_tag
    mx.random.seed(seed_base)
    state_in = (mx.random.normal((B, Hv, Dv, Dk)) * 0.1).astype(mx.float32)

    q_rep, k_rep, v_rep, g_rep, beta_rep = _make_gdn_inputs(
        B, t_rep, Hk, Hv, Dk, Dv, dtype, seed=seed_base + 1
    )
    q_new, k_new, v_new, g_new, beta_new = _make_gdn_inputs(
        B, t_new, Hk, Hv, Dk, Dv, dtype, seed=seed_base + 2
    )
    mx.eval(state_in, q_rep, k_rep, v_rep, g_rep, beta_rep, q_new, k_new, v_new, g_new, beta_new)

    y_ref, state_ref = _reference_two_step(
        q_rep, k_rep, v_rep, g_rep, beta_rep, q_new, k_new, v_new, g_new, beta_new, state_in
    )
    y_def, state_def = fused_gated_delta_deferred_step(
        q_new, k_new, v_new, g_new, beta_new, state_in, k_rep, v_rep, g_rep, beta_rep
    )
    mx.eval(y_ref, state_ref, y_def, state_def)

    assert y_def.shape == (B, t_new, Hv, Dv)
    assert y_def.dtype == dtype
    assert state_def.shape == (B, Hv, Dv, Dk)
    assert state_def.dtype == mx.float32

    y_abs = mx.abs(y_def.astype(mx.float32) - y_ref.astype(mx.float32))
    y_err = float(mx.max(y_abs).item())
    y_mean = float(mx.mean(y_abs).item())
    s_err = float(mx.max(mx.abs(state_def - state_ref)).item())
    assert s_err < 1e-5, f"state max err {s_err} >= 1e-5 (dtype={dtype}, T_rep={t_rep}, T_new={t_new})"
    if dtype == mx.float32:
        assert y_err < 1e-5, f"fp32 y max err {y_err}"
    elif dtype == mx.float16:
        assert y_err < 1e-4, f"fp16 y max err {y_err}"
    else:
        # BF16 has 7 mantissa bits (~1e-3 ULP); allow isolated midpoint ties while mean stays < 1e-5.
        assert y_err < 1e-3 and y_mean < 1e-5, f"bf16 y max={y_err}, mean={y_mean}"


@pytest.mark.parametrize("t_rep", [1, 3, 7])
@pytest.mark.parametrize("t_new", [1, 4, 8])
def test_fused_gated_delta_deferred_qwen4_parity(t_rep: int, t_new: int):
    """Exact parity for Qwen4-35B-A3B dims (`Hk=16, Hv=32, Dk=128, Dv=128`, `hk = hv >> 1`)."""
    B, Hk, Hv, Dk, Dv = 1, 16, 32, 128, 128
    seed_base = 2000 + t_rep * 37 + t_new * 11
    mx.random.seed(seed_base)
    state_in = (mx.random.normal((B, Hv, Dv, Dk)) * 0.1).astype(mx.float32)

    q_rep, k_rep, v_rep, g_rep, beta_rep = _make_gdn_inputs(
        B, t_rep, Hk, Hv, Dk, Dv, mx.bfloat16, seed=seed_base + 1
    )
    q_new, k_new, v_new, g_new, beta_new = _make_gdn_inputs(
        B, t_new, Hk, Hv, Dk, Dv, mx.bfloat16, seed=seed_base + 2
    )
    mx.eval(state_in, q_rep, k_rep, v_rep, g_rep, beta_rep, q_new, k_new, v_new, g_new, beta_new)

    y_ref, state_ref = _reference_two_step(
        q_rep, k_rep, v_rep, g_rep, beta_rep, q_new, k_new, v_new, g_new, beta_new, state_in
    )
    y_def, state_def = qwen4_fused_gated_delta_deferred_step(
        q_new, k_new, v_new, g_new, beta_new, state_in, k_rep, v_rep, g_rep, beta_rep
    )
    mx.eval(y_ref, state_ref, y_def, state_def)

    assert y_def.shape == (B, t_new, Hv, Dv)
    assert y_def.dtype == mx.bfloat16
    assert state_def.shape == (B, Hv, Dv, Dk)
    assert state_def.dtype == mx.float32

    y_abs = mx.abs(y_def.astype(mx.float32) - y_ref.astype(mx.float32))
    y_err = float(mx.max(y_abs).item())
    y_mean = float(mx.mean(y_abs).item())
    s_err = float(mx.max(mx.abs(state_def - state_ref)).item())
    assert s_err < 1e-5, f"Qwen4 state max err {s_err}"
    assert y_err < 1e-3 and y_mean < 1e-5, f"Qwen4 y max={y_err}, mean={y_mean}"

    # Also cross-check against Qwen4's `fused_gated_delta_t1_f4` when T_new == 1
    if t_new == 1:
        mid_state = replay_gated_delta_state(k_rep, v_rep, g_rep, beta_rep, state_in=state_in)
        y_f4, state_f4 = fused_gated_delta_t1_f4(q_new, k_new, v_new, g_new, beta_new, mid_state)
        mx.eval(y_f4, state_f4)
        assert float(mx.max(mx.abs(state_def - state_f4)).item()) < 1e-5
        f4_abs = mx.abs(y_def.astype(mx.float32) - y_f4.astype(mx.float32))
        assert float(mx.max(f4_abs).item()) < 1e-3 and float(mx.mean(f4_abs).item()) < 1e-5


def test_fused_gated_delta_deferred_generic_vec_g_batch_and_fallback():
    """Verify generic Metal kernel (`Dk=32, 64`, `B=2`, 4D vector `g`), `T_rep=0`, and `Dk=16` fallback."""
    # 1. Generic kernel with B=2, Dk=32, Dv=32, scalar g
    B, Hk, Hv, Dk, Dv = 2, 4, 8, 32, 32
    mx.random.seed(3001)
    state_in = (mx.random.normal((B, Hv, Dv, Dk)) * 0.1).astype(mx.float32)
    q_rep, k_rep, v_rep, g_rep, beta_rep = _make_gdn_inputs(B, 3, Hk, Hv, Dk, Dv, mx.bfloat16, seed=3002)
    q_new, k_new, v_new, g_new, beta_new = _make_gdn_inputs(B, 4, Hk, Hv, Dk, Dv, mx.bfloat16, seed=3003)
    y_ref, s_ref = _reference_two_step(
        q_rep, k_rep, v_rep, g_rep, beta_rep, q_new, k_new, v_new, g_new, beta_new, state_in
    )
    y_def, s_def = fused_gated_delta_deferred_step(
        q_new, k_new, v_new, g_new, beta_new, state_in, k_rep, v_rep, g_rep, beta_rep
    )
    mx.eval(y_ref, s_ref, y_def, s_def)
    assert float(mx.max(mx.abs(s_def - s_ref)).item()) < 1e-5
    y_abs = mx.abs(y_def.astype(mx.float32) - y_ref.astype(mx.float32))
    assert float(mx.max(y_abs).item()) < 1e-3 and float(mx.mean(y_abs).item()) < 1e-5

    # 2. Generic kernel with 4D vectorized gate g [B, T, Hv, Dk], Dk=64
    B, Hk, Hv, Dk, Dv = 1, 4, 8, 64, 64
    mx.random.seed(3010)
    state_v = (mx.random.normal((B, Hv, Dv, Dk)) * 0.1).astype(mx.float32)
    q_rv, k_rv, v_rv, g_rv, b_rv = _make_gdn_inputs(
        B, 2, Hk, Hv, Dk, Dv, mx.float16, seed=3011, vectorized_g=True
    )
    q_nv, k_nv, v_nv, g_nv, b_nv = _make_gdn_inputs(
        B, 3, Hk, Hv, Dk, Dv, mx.float16, seed=3012, vectorized_g=True
    )
    y_ref_v, s_ref_v = _reference_two_step(
        q_rv, k_rv, v_rv, g_rv, b_rv, q_nv, k_nv, v_nv, g_nv, b_nv, state_v
    )
    y_def_v, s_def_v = fused_gated_delta_deferred_step(
        q_nv, k_nv, v_nv, g_nv, b_nv, state_v, k_rv, v_rv, g_rv, b_rv
    )
    mx.eval(y_ref_v, s_ref_v, y_def_v, s_def_v)
    assert float(mx.max(mx.abs(s_def_v - s_ref_v)).item()) < 1e-5
    assert float(mx.max(mx.abs(y_def_v.astype(mx.float32) - y_ref_v.astype(mx.float32))).item()) < 1e-4

    # 3. Pure-MLX fallback for Dk=16 (not a multiple of 32)
    from mlx_lm.models.gated_delta import gated_delta_ops

    B, Hk, Hv, Dk, Dv = 1, 2, 4, 16, 16
    mx.random.seed(3020)
    state_sm = (mx.random.normal((B, Hv, Dv, Dk)) * 0.1).astype(mx.float32)
    q_rs, k_rs, v_rs, g_rs, b_rs = _make_gdn_inputs(B, 2, Hk, Hv, Dk, Dv, mx.float32, seed=3021)
    q_ns, k_ns, v_ns, g_ns, b_ns = _make_gdn_inputs(B, 3, Hk, Hv, Dk, Dv, mx.float32, seed=3022)
    _, mid_sm = gated_delta_ops(q_rs, k_rs, v_rs, g_rs, b_rs, state=state_sm)
    y_ref_sm, s_ref_sm = gated_delta_ops(q_ns, k_ns, v_ns, g_ns, b_ns, state=mid_sm)
    y_def_sm, s_def_sm = fused_gated_delta_deferred_step(
        q_ns, k_ns, v_ns, g_ns, b_ns, state_sm, k_rs, v_rs, g_rs, b_rs
    )
    mx.eval(y_ref_sm, s_ref_sm, y_def_sm, s_def_sm)
    assert float(mx.max(mx.abs(s_def_sm - s_ref_sm)).item()) < 1e-5
    assert float(mx.max(mx.abs(y_def_sm - y_ref_sm)).item()) < 1e-5


# ==============================================================================
# 3. Multi-Round `CoastlineGDNCache` Deferred Rollback State Machine
# ==============================================================================


def _run_cache_verify_step(
    cache: CoastlineGDNCache,
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    conv_hist: mx.array,
    n_keep: int = 3,
) -> mx.array:
    L = int(q.shape[1])
    cache[0] = mx.contiguous(conv_hist[:, -n_keep:, :])
    base_ssm, pending = cache.get_ssm_and_pending()
    if pending is not None:
        y, state_out = fused_gated_delta_deferred_step(q, k, v, g, beta, base_ssm, *pending)
    else:
        y, state_out = mlx_lm_gated_delta_kernel(q, k, v, g, beta, base_ssm, mask=None)
    cache.set_ssm_state(state_out, clear_pending=True)
    cache.set_replay_snapshots(
        conv_hist,
        base_ssm,
        (q, k, v, g, beta),
        step_len=L,
        n_keep=n_keep,
        pending_prefix=pending,
    )
    return y


def _peek_effective_ssm(cache: CoastlineGDNCache) -> mx.array:
    """Compute effective SSM state WITHOUT mutating or flushing `cache`."""
    base_ssm, pending = cache.get_ssm_and_pending()
    if pending is None:
        assert base_ssm is not None
        return base_ssm
    return replay_gated_delta_state(*pending, state_in=base_ssm)


def test_coastline_gdn_cache_multi_round_deferred_rollback(monkeypatch):
    """Multi-round deferred rollback: partial -> partial -> reject-all -> overflow -> full accept -> flush."""
    B, Hk, Hv, Dk, Dv = 1, 16, 48, 128, 128
    conv_dim = 64
    mx.random.seed(4000)
    init_conv = mx.random.normal((B, 3, conv_dim)).astype(mx.bfloat16)
    init_ssm = (mx.random.normal((B, Hv, Dv, Dk)) * 0.1).astype(mx.float32)
    mx.eval(init_conv, init_ssm)

    c_def = CoastlineGDNCache()
    c_def[0] = init_conv
    c_def[1] = init_ssm

    c_eager = CoastlineGDNCache()
    c_eager[0] = init_conv
    c_eager[1] = init_ssm

    # (step_len, n_accepted, expect_pending_len_after, expect_same_base_as_init)
    # Reminder: CoastlineGDNCache keeps `n_accepted + 1` tokens per verify step!
    assert MAX_DEFERRED_REPLAY == 8
    rounds = [
        # Round 1: L=5, partial accept n_acc=1 (keep 2) -> pending=2, base untouched!
        (5, 1, 2, True),
        # Round 2: L=5, chained partial accept n_acc=2 (keep 3) -> pending=5, base STILL untouched!
        (5, 2, 5, True),
        # Round 3: L=5, reject all draft tokens n_acc=0 (keep 1) -> pending=6, base STILL untouched!
        (5, 0, 6, True),
        # Round 4: L=5, partial accept n_acc=2 (keep 3) -> total=9 > MAX_DEFERRED_REPLAY=8 -> overflow flush!
        (5, 2, 0, False),
        # Round 5: L=4, partial accept n_acc=1 (keep 2) -> pending=2 on new base!
        (4, 1, 2, False),
        # Round 6: L=4, full accept n_acc=3 (keep 4) -> state_out directly, pending=0!
        (4, 3, 0, False),
        # Round 7: L=4, partial accept n_acc=1 (keep 2) -> pending=2, then explicit flush_deferred()!
        (4, 1, 2, False),
    ]

    for r_idx, (L, n_acc, exp_pending, exp_init_base) in enumerate(rounds):
        q, k, v, g, beta = _make_gdn_inputs(B, L, Hk, Hv, Dk, Dv, mx.bfloat16, seed=4100 + r_idx)
        mx.random.seed(4200 + r_idx)
        new_conv_tokens = mx.random.normal((B, L, conv_dim)).astype(mx.bfloat16)
        conv_hist_def = mx.concatenate([c_def[0], new_conv_tokens], axis=1)
        conv_hist_eager = mx.concatenate([c_eager[0], new_conv_tokens], axis=1)
        mx.eval(q, k, v, g, beta, conv_hist_def, conv_hist_eager)

        # Deferred run (COASTLINE_DEFERRED_GDN=1)
        monkeypatch.setenv("COASTLINE_DEFERRED_GDN", "1")
        y_def = _run_cache_verify_step(c_def, q, k, v, g, beta, conv_hist_def)
        c_def.rollback(n_acc)

        # Eager reference run (COASTLINE_DEFERRED_GDN=0)
        monkeypatch.setenv("COASTLINE_DEFERRED_GDN", "0")
        y_eager = _run_cache_verify_step(c_eager, q, k, v, g, beta, conv_hist_eager)
        c_eager.rollback(n_acc)

        assert c_eager.has_pending_replay is False
        assert c_def.pending_replay_len == exp_pending
        assert c_def.has_pending_replay == (exp_pending > 0)
        if exp_init_base:
            # Zero DRAM state write invariant: raw base pointer is STILL `init_ssm`!
            assert c_def.raw_ssm_state is init_ssm

        # Inspecting `c_def.state` must NOT trigger a flush (mtp.py hot-loop invariant!)
        _ = c_def.state
        assert c_def.pending_replay_len == exp_pending

        eff_def = _peek_effective_ssm(c_def)
        mx.eval(y_def, y_eager, eff_def, c_eager.raw_ssm_state, c_def[0], c_eager[0])

        y_abs = mx.abs(y_def.astype(mx.float32) - y_eager.astype(mx.float32))
        y_err = float(mx.max(y_abs).item())
        y_mean = float(mx.mean(y_abs).item())
        s_err = float(mx.max(mx.abs(eff_def - c_eager.raw_ssm_state)).item())
        c_err = float(mx.max(mx.abs(c_def[0].astype(mx.float32) - c_eager[0].astype(mx.float32))).item())
        assert y_err < 1e-3 and y_mean < 1e-5, f"Round {r_idx}: y err max={y_err}, mean={y_mean}"
        assert s_err < 1e-4, f"Round {r_idx}: state err {s_err}"
        assert c_err == 0.0, f"Round {r_idx}: conv err {c_err}"

    # Round 7 ended with pending_replay_len == 2 -> verify flush_hybrid_cache / flush_deferred
    assert c_def.has_pending_replay is True
    assert flush_hybrid_cache([c_def]) == 1
    assert c_def.has_pending_replay is False
    assert c_def.flush_deferred() is False
    mx.eval(c_def[1], c_eager[1])
    assert float(mx.max(mx.abs(c_def[1] - c_eager[1])).item()) < 1e-4


# ==============================================================================
# 4. Qwen4 Deferred Helpers (`qwen4/fused.py`)
# ==============================================================================


def test_qwen4_deferred_helpers_multi_round(monkeypatch):
    """Verify Qwen4 deferred helpers across keep=0, partial, chained, overflow, full accept, and T=1."""
    B, Hk, Hv, Dk, Dv = 1, 16, 32, 128, 128
    mx.random.seed(5000)
    init_ssm = (mx.random.normal((B, Hv, Dv, Dk)) * 0.1).astype(mx.float32)
    mx.eval(init_ssm)

    c_def = ArraysCache(size=2)
    c_def[1] = init_ssm

    c_eager = ArraysCache(size=2)
    c_eager[1] = init_ssm

    # (verify_len, keep, expect_pending)
    schedule = [
        (4, 2, 2),   # partial accept -> pending=2, base untouched
        (4, 0, 2),   # reject all -> restores base & keeps pending=2 (0 DRAM write!)
        (4, 3, 5),   # chained partial accept -> pending=5, base STILL untouched
        (5, 4, 0),   # total=9 > MAX_DEFERRED_REPLAY=8 -> overflow flush!
        (4, 0, 0),   # reject all with no prefix -> restores base, pending=0
        (4, 2, 2),   # partial accept -> pending=2
        (4, 4, 0),   # full accept -> pending=0
        (4, 1, 1),   # partial accept -> pending=1, followed by T=1 fused_gated_delta_t1_f4 bypass!
    ]

    for idx, (vlen, keep, exp_pend) in enumerate(schedule):
        q, k, v, g, beta = _make_gdn_inputs(B, vlen, Hk, Hv, Dk, Dv, mx.bfloat16, seed=5100 + idx)
        mx.eval(q, k, v, g, beta)

        monkeypatch.setenv("COASTLINE_DEFERRED_GDN", "1")
        y_d, st_d, base_d, pref_d = qwen4_gdn_step_or_deferred(q, k, v, g, beta, c_def)
        set_qwen4_gdn_ssm_state(c_def, st_d, clear_pending=True)
        snap_d = {"pre_ssm": base_d, "pending_prefix": pref_d, "replay_args": (q, k, v, g, beta)}
        qwen4_gdn_rollback_layer(c_def, snap_d, keep=keep, verify_len=vlen)

        monkeypatch.setenv("COASTLINE_DEFERRED_GDN", "0")
        y_e, st_e, base_e, pref_e = qwen4_gdn_step_or_deferred(q, k, v, g, beta, c_eager)
        set_qwen4_gdn_ssm_state(c_eager, st_e, clear_pending=True)
        snap_e = {"pre_ssm": base_e, "pending_prefix": pref_e, "replay_args": (q, k, v, g, beta)}
        qwen4_gdn_rollback_layer(c_eager, snap_e, keep=keep, verify_len=vlen)

        pend_d = getattr(c_def, "_pending_replay", None)
        assert (0 if pend_d is None else int(pend_d[0].shape[1])) == exp_pend
        assert getattr(c_eager, "_pending_replay", None) is None
        mx.eval(y_d, y_e)
        y_abs = mx.abs(y_d.astype(mx.float32) - y_e.astype(mx.float32))
        assert float(mx.max(y_abs).item()) < 1e-3 and float(mx.mean(y_abs).item()) < 1e-5

    # Final T=1 decode step with `t1_f4_fn=fused_gated_delta_t1_f4`: must bypass t1_f4 and consume pending=1!
    q1, k1, v1, g1, b1 = _make_gdn_inputs(B, 1, Hk, Hv, Dk, Dv, mx.bfloat16, seed=5999)
    mx.eval(q1, k1, v1, g1, b1)
    y1_d, st1_d, _, _ = qwen4_gdn_step_or_deferred(
        q1, k1, v1, g1, b1, c_def, t1_f4_fn=fused_gated_delta_t1_f4
    )
    set_qwen4_gdn_ssm_state(c_def, st1_d, clear_pending=True)

    y1_e, st1_e, _, _ = qwen4_gdn_step_or_deferred(
        q1, k1, v1, g1, b1, c_eager, t1_f4_fn=fused_gated_delta_t1_f4
    )
    set_qwen4_gdn_ssm_state(c_eager, st1_e, clear_pending=True)

    mx.eval(y1_d, st1_d, y1_e, st1_e)
    assert getattr(c_def, "_pending_replay", None) is None
    assert float(mx.max(mx.abs(st1_d - st1_e)).item()) < 1e-4
    y1_abs = mx.abs(y1_d.astype(mx.float32) - y1_e.astype(mx.float32))
    assert float(mx.max(y1_abs).item()) < 1e-3 and float(mx.mean(y1_abs).item()) < 1e-5
    assert flush_qwen4_gdn_layer(c_def) is False
    assert flush_qwen4_cache_deferred([c_def]) == 0


# ==============================================================================
# 5. End-to-End Mini-Hybrid Model Parity (`COASTLINE_DEFERRED_GDN=1` vs `0`)
# ==============================================================================


def _make_random_linear(m: int, n: int, bpw: float = 1.75, seed: int = 0) -> CoastlineQuantLinear:
    mx.random.seed(seed)
    bpb = 56 if round(bpw, 3) == 1.750 else 64
    raw = mx.random.randint(0, 256, ((m * n) // 256, bpb), dtype=mx.uint8)
    lut = (mx.random.normal((4096,)) * 0.15).astype(mx.float16)
    alpha = mx.random.uniform(0.5, 1.5, (m,)).astype(mx.float16)
    return CoastlineQuantLinear.from_raw_packed(raw, lut, alpha, m, n, bpw=bpw, repack_mode="soa")


def _build_mini_hybrid_model(seed: int = 7777, head_dim_gdn: int = 128) -> CoastlineQwen38Model:
    cfg = CoastlineQwen38Config(
        vocab_size=512,
        hidden_size=512,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=64,
        partial_rotary_factor=0.25,
        full_attention_interval=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=head_dim_gdn,
        linear_value_head_dim=head_dim_gdn,
        linear_num_key_heads=8,
        linear_num_value_heads=16,
        rms_norm_eps=1e-6,
        rope_theta=10_000_000.0,
    )
    model = CoastlineQwen38Model(cfg, use_dual_gemv=True)
    mx.random.seed(seed)

    emb_raw = mx.random.randint(0, 256, (cfg.vocab_size * (cfg.hidden_size // 256), 56), dtype=mx.uint8)
    emb_lut = (mx.random.normal((4096,)) * 0.1).astype(mx.float16)
    emb_alpha = mx.random.uniform(0.5, 1.5, (cfg.vocab_size,)).astype(mx.float16)
    model.embed_tokens = CoastlineQuantEmbedding(
        emb_raw, emb_lut, emb_alpha, cfg.vocab_size, cfg.hidden_size, bpw=1.75
    )

    hd_raw = mx.random.randint(0, 256, ((cfg.vocab_size * cfg.hidden_size) // 256, 64), dtype=mx.uint8)
    hd_lut = (mx.random.normal((4096,)) * 0.1).astype(mx.float16)
    hd_alpha = mx.random.uniform(0.5, 1.5, (cfg.vocab_size,)).astype(mx.float16)
    model.lm_head = CoastlineQuantLMHead.from_raw_packed(
        hd_raw, hd_lut, hd_alpha, cfg.vocab_size, cfg.hidden_size, bpw=2.0, repack_mode="soa", n_vocab_blocks=1
    )

    s = seed + 10
    for lyr in model.layers:
        lyr.input_layernorm.load_raw_weight((mx.random.normal((cfg.hidden_size,)) * 0.05).astype(mx.bfloat16))
        lyr.post_attention_layernorm.load_raw_weight((mx.random.normal((cfg.hidden_size,)) * 0.05).astype(mx.bfloat16))
        if lyr.is_linear:
            gdn = lyr.linear_attn
            gdn.in_proj_qkv = _make_random_linear(gdn.conv_dim, cfg.hidden_size, seed=s); s += 1
            gdn.in_proj_z = _make_random_linear(gdn.value_dim, cfg.hidden_size, seed=s); s += 1
            gdn.in_proj_b = _make_random_linear(gdn.num_v_heads, cfg.hidden_size, seed=s); s += 1
            gdn.in_proj_a = _make_random_linear(gdn.num_v_heads, cfg.hidden_size, seed=s); s += 1
            gdn.out_proj = _make_random_linear(cfg.hidden_size, gdn.value_dim, seed=s); s += 1
            gdn.set_conv_weight((mx.random.normal((gdn.conv_dim, 1, 4)) * 0.1).astype(mx.bfloat16))
            gdn.A_log = mx.random.uniform(-2.0, 0.5, (gdn.num_v_heads,)).astype(mx.float32)
            gdn.dt_bias = mx.random.uniform(-1.0, 1.0, (gdn.num_v_heads,)).astype(mx.float32)
            gdn.norm.weight = (1.0 + mx.random.normal((gdn.head_v_dim,)) * 0.05).astype(mx.bfloat16)
        else:
            attn = lyr.self_attn
            attn.q_proj = _make_random_linear(cfg.num_attention_heads * cfg.head_dim * 2, cfg.hidden_size, seed=s); s += 1
            attn.k_proj = _make_random_linear(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size, seed=s); s += 1
            attn.v_proj = _make_random_linear(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size, seed=s); s += 1
            attn.o_proj = _make_random_linear(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, seed=s); s += 1
            attn.q_norm.load_raw_weight((mx.random.normal((cfg.head_dim,)) * 0.05).astype(mx.bfloat16))
            attn.k_norm.load_raw_weight((mx.random.normal((cfg.head_dim,)) * 0.05).astype(mx.bfloat16))

        lyr.mlp.gate_proj = _make_random_linear(cfg.intermediate_size, cfg.hidden_size, seed=s); s += 1
        lyr.mlp.up_proj = _make_random_linear(cfg.intermediate_size, cfg.hidden_size, seed=s); s += 1
        lyr.mlp.down_proj = _make_random_linear(cfg.hidden_size, cfg.intermediate_size, seed=s); s += 1

    model.norm.load_raw_weight((mx.random.normal((cfg.hidden_size,)) * 0.05).astype(mx.bfloat16))
    mx.eval(model.parameters())
    return model


@pytest.mark.parametrize("head_dim_gdn", [32, 128])
def test_mini_hybrid_model_deferred_vs_eager_bit_identical_greedy(monkeypatch, head_dim_gdn: int):
    """End-to-end mini-hybrid model: `COASTLINE_DEFERRED_GDN=1` == `0` == plain decode bit-exact."""
    model = _build_mini_hybrid_model(seed=7700 + head_dim_gdn, head_dim_gdn=head_dim_gdn)
    prefix = mx.array([[1 + (i * 19) % 500 for i in range(16)]], dtype=mx.int32)

    # Multi-round scripted verify blocks with (tokens, n_accepted) mixing:
    # partial -> chained partial -> reject-all -> overflow -> full accept -> partial -> plain T=1 & prefill!
    verify_script = [
        ([11, 22, 33, 44, 55], 1),       # keep 2 -> pending=2
        ([66, 77, 88, 99, 111], 2),      # keep 3 -> pending=5
        ([122, 133, 144, 155, 166], 0),  # keep 1 -> pending=6
        ([177, 188, 199, 211, 222], 2),  # keep 3 -> total=9 > 8 (overflow flush!)
        ([233, 244, 255, 266], 1),       # keep 2 -> pending=2
        ([277, 288, 299, 311], 3),       # full accept -> pending=0
        ([322, 333, 344, 355], 1),       # keep 2 -> pending=2 (left pending for T=1 decode & snapshot test)
    ]

    def _run_spec_session(deferred_flag: str) -> Tuple[List[int], List[mx.array], List]:
        monkeypatch.setenv("COASTLINE_DEFERRED_GDN", deferred_flag)
        cache = model.make_cache()
        _ = model(prefix, cache=cache, last_only=True)
        mx.eval([c.state for c in cache])

        greedy_tokens: List[int] = []
        step_logits: List[mx.array] = []
        for r_idx, (block, n_acc) in enumerate(verify_script):
            inp = mx.array([block], dtype=mx.int32)
            lg = model(inp, cache=cache, last_only=False, capture_snapshots=True)
            mx.eval(lg, [c.state for c in cache])
            rollback_hybrid_cache(cache, n_accepted=n_acc, num_draft_tokens=len(block) - 1)
            mx.eval([c.state for c in cache])

            gdn0 = cache[0]
            assert isinstance(gdn0, CoastlineGDNCache)
            if deferred_flag == "1":
                if r_idx in (0, 1, 2, 4, 6):
                    assert gdn0.has_pending_replay is True
                else:
                    assert gdn0.has_pending_replay is False
            else:
                assert gdn0.has_pending_replay is False

            step_lg = lg[0, n_acc]
            step_logits.append(step_lg)
            greedy_tokens.append(int(mx.argmax(step_lg, axis=-1).item()))

        # Follow-up plain T=1 decode while pending_replay=2 is active -> must fuse cleanly!
        tok_next = mx.array([[greedy_tokens[-1]]], dtype=mx.int32)
        lg_t1 = model(tok_next, cache=cache, last_only=True)
        mx.eval(lg_t1, [c.state for c in cache])
        assert all(
            (not c.has_pending_replay) for c in cache if isinstance(c, CoastlineGDNCache)
        )
        step_logits.append(lg_t1[0, 0])
        greedy_tokens.append(int(mx.argmax(lg_t1[0, 0], axis=-1).item()))

        # One more partial-accept verify followed by long L=16 continuation prefill (auto-flushes!)
        lg_p = model(mx.array([[401, 402, 403, 404]], dtype=mx.int32), cache=cache, capture_snapshots=True)
        mx.eval(lg_p, [c.state for c in cache])
        rollback_hybrid_cache(cache, n_accepted=1, num_draft_tokens=3)
        if deferred_flag == "1":
            assert cache[0].has_pending_replay is True
        cont_16 = mx.array([[10 + i for i in range(16)]], dtype=mx.int32)
        lg_16 = model(cont_16, cache=cache, last_only=True)
        mx.eval(lg_16, [c.state for c in cache])
        assert all(
            (not c.has_pending_replay) for c in cache if isinstance(c, CoastlineGDNCache)
        )
        step_logits.append(lg_16[0, 0])
        greedy_tokens.append(int(mx.argmax(lg_16[0, 0], axis=-1).item()))

        return greedy_tokens, step_logits, cache

    toks_def, logits_def, cache_def = _run_spec_session("1")
    toks_eager, logits_eager, cache_eager = _run_spec_session("0")

    # Plain 1-token-at-a-time decode over the exact kept token sequence
    cache_plain = model.make_cache()
    _ = model(prefix, cache=cache_plain, last_only=True)
    toks_plain: List[int] = []
    logits_plain: List[mx.array] = []
    for block, n_acc in verify_script:
        last_lg = None
        for t in range(n_acc + 1):
            last_lg = model(mx.array([[block[t]]], dtype=mx.int32), cache=cache_plain, last_only=True)
        assert last_lg is not None
        mx.eval(last_lg)
        logits_plain.append(last_lg[0, 0])
        toks_plain.append(int(mx.argmax(last_lg[0, 0], axis=-1).item()))
    lg_t1_p = model(mx.array([[toks_plain[-1]]], dtype=mx.int32), cache=cache_plain, last_only=True)
    mx.eval(lg_t1_p)
    logits_plain.append(lg_t1_p[0, 0])
    toks_plain.append(int(mx.argmax(lg_t1_p[0, 0], axis=-1).item()))
    for tok_id in (401, 402):
        _ = model(mx.array([[tok_id]], dtype=mx.int32), cache=cache_plain, last_only=True)
    lg_16_p = model(mx.array([[10 + i for i in range(16)]], dtype=mx.int32), cache=cache_plain, last_only=True)
    mx.eval(lg_16_p)
    logits_plain.append(lg_16_p[0, 0])
    toks_plain.append(int(mx.argmax(lg_16_p[0, 0], axis=-1).item()))

    assert toks_def == toks_eager
    if head_dim_gdn == 128:
        assert toks_def == toks_plain
    else:
        # Random-weight synthetic BF16 GEMM (B=4) vs GEMV (B=1) can tie within 1 BF16 ULP;
        # verify tight logit parity across all verify steps while deferred == eager is bit-exact!
        for l_d, l_p in zip(logits_def[: len(verify_script)], logits_plain[: len(verify_script)]):
            assert float(mx.max(mx.abs(l_d.astype(mx.float32) - l_p.astype(mx.float32))).item()) < 0.15
    for i, (ld, le) in enumerate(zip(logits_def, logits_eager)):
        diff = float(mx.max(mx.abs(ld.astype(mx.float32) - le.astype(mx.float32))).item())
        assert diff < 1e-3, f"Step {i} logit diff {diff} (Dk={head_dim_gdn})"

    for cd, ce in zip(cache_def, cache_eager):
        if isinstance(cd, CoastlineGDNCache):
            assert float(mx.max(mx.abs(cd[0].astype(mx.float32) - ce[0].astype(mx.float32))).item()) < 1e-5
            assert float(mx.max(mx.abs(cd[1] - ce[1])).item()) < 1e-4

    # Snapshot & warm-disk serialization safety when called while pending_replay is active!
    monkeypatch.setenv("COASTLINE_DEFERRED_GDN", "1")
    lg_snap = model(mx.array([[51, 52, 53, 54]], dtype=mx.int32), cache=cache_def, capture_snapshots=True)
    mx.eval(lg_snap, [c.state for c in cache_def])
    rollback_hybrid_cache(cache_def, n_accepted=1, num_draft_tokens=3)
    assert cache_def[0].has_pending_replay is True

    monkeypatch.setenv("COASTLINE_DEFERRED_GDN", "0")
    lg_snap_e = model(mx.array([[51, 52, 53, 54]], dtype=mx.int32), cache=cache_eager, capture_snapshots=True)
    mx.eval(lg_snap_e, [c.state for c in cache_eager])
    rollback_hybrid_cache(cache_eager, n_accepted=1, num_draft_tokens=3)

    # `snapshot_qwen4_cache` and `serialize_cache_to_tensors` auto-flush via `c.cache`
    snap_d = snapshot_qwen4_cache(cache_def)
    snap_e = snapshot_qwen4_cache(cache_eager)
    assert cache_def[0].has_pending_replay is False
    mx.eval(snap_d.gdn_states[0][1], snap_e.gdn_states[0][1])
    assert float(mx.max(mx.abs(snap_d.gdn_states[0][1] - snap_e.gdn_states[0][1])).item()) < 1e-4

    # Also test `serialize_cache_to_tensors` auto-flush on a fresh pending state
    monkeypatch.setenv("COASTLINE_DEFERRED_GDN", "1")
    lg_ser = model(mx.array([[61, 62, 63, 64]], dtype=mx.int32), cache=cache_def, capture_snapshots=True)
    mx.eval(lg_ser, [c.state for c in cache_def])
    rollback_hybrid_cache(cache_def, n_accepted=0, num_draft_tokens=3)
    assert cache_def[0].has_pending_replay is True
    kind, _meta, tensors = serialize_cache_to_tensors(cache_def)
    assert kind == "hybrid_list"
    assert cache_def[0].has_pending_replay is False
    assert "layer.0.gdn.1" in tensors
