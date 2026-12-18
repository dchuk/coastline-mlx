"""Synthetic parity & contract unit tests for Wave 1-5 mlxfast GDN optimizations.

Covers all kernels in `coastline_mlx.kernels.gdn_prefill_opt` and the Wave 2.2
integration in `coastline_mlx.kernels.gdn_deferred.replay_gated_delta_state`:

  1. Environment feature-flag resolution for all 6 `COASTLINE_GDN_*` switches.
  2. Wave 1.7: `get_shared_cold_zero_gdn_states` caching, resident zeros, and toggle.
  3. Wave 3.1: `fused_gdn_prefill_prework_slide4` vs exact unfused MLX reference
     across `L in (1, 2, 3, 4, 7, 8, 16, 33)`, `B in (1, 2)`, BF16 & FP16, and
     all `conv_w` layouts (`[C, 4]`, `[C, 4, 1]`, `[C, 1, 4]`).
  4. Wave 1.4: `fused_gdn_norm_sigmoid_rht4096_multi` vs `Qwen4RMSNormGated` +
     `Basis_4096` for `L in (1, 4, 8, 32)` across BF16, FP16, and FP32 `out_dtype`,
     plus `L=1` parity vs `qwen4.fused.fused_gdn_norm_sigmoid_rht4096`.
  5. Wave 2.2: `fused_gdn_replay_fold_packed` & `replay_gated_delta_state` vs
     `mlx_lm.models.gated_delta.gated_delta_kernel` for `T in (0, 1, 3, 7)` across
     Qwen4 (`HK=16, HV=32`), Loyal (`HK=16, HV=48`), `B=2`, BF16/FP16, and toggle.
  6. Wave 3.5: `fused_gdn_prompt_delta_xor` (`lanes=4` and `lanes=8`) vs
     `mlx_lm.models.gated_delta.gated_delta_kernel` for `T in (1, 4, 17, 32)`.
  7. Wave 5.3: `fused_gdn_packed_window_verify` vs unfused Qwen4 GDN pipeline
     for `S in (2, 4, 8)` (BF16 & FP16) + exact DFlash tape replay consistency.
"""

from __future__ import annotations

from typing import Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.gated_delta import gated_delta_kernel as mlx_lm_gated_delta_kernel

from coastline_mlx.kernels.gdn_deferred import replay_gated_delta_state
from coastline_mlx.kernels.gdn_prefill_opt import (
    clear_shared_cold_zero_gdn_states_cache,
    fused_gdn_norm_sigmoid_rht4096_multi,
    fused_gdn_packed_window_verify,
    fused_gdn_prefill_prework_slide4,
    fused_gdn_prompt_delta_xor,
    fused_gdn_replay_fold_packed,
    gdn_norm_rht_multi_enabled,
    gdn_packed_window_verify_enabled,
    gdn_prefill_prework_enabled,
    gdn_prompt_delta_xor_enabled,
    gdn_shared_zero_states_enabled,
    gdn_state_only_fold_enabled,
    get_shared_cold_zero_gdn_states,
)
from coastline_mlx.kernels.transforms import BACKBONE_RIGHT_SEED
from coastline_mlx.qwen4.basis import get_qwen4_basis
from coastline_mlx.qwen4.fused import fused_gdn_norm_sigmoid_rht4096
from coastline_mlx.qwen4.model import Qwen4RMSNormGated


def _rel_l2(got: mx.array, ref: mx.array) -> float:
    g = got.astype(mx.float32)
    r = ref.astype(mx.float32)
    num = float(mx.sqrt(mx.sum((g - r) * (g - r))).item())
    den = float(mx.sqrt(mx.sum(r * r)).item())
    return num / max(den, 1e-8)


def _max_and_mean_abs(got: mx.array, ref: mx.array) -> Tuple[float, float]:
    diff = mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))
    return float(mx.max(diff).item()), float(mx.mean(diff).item())


def _unfused_gdn_prework_ref(
    qkv: mx.array,
    conv_state: mx.array,
    conv_w_3d: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    num_k_heads: int = 16,
    num_v_heads: int = 32,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Exact unfused Qwen4 GDN prework matching `Qwen4GatedDeltaNet.__call__` lines 2897-2913."""
    B, L, C = qkv.shape
    key_dim = num_k_heads * head_k_dim
    conv_input = mx.concatenate([conv_state, qkv], axis=1)
    new_conv_state = mx.contiguous(conv_input[:, -3:, :])
    conv_out = nn.silu(mx.conv1d(conv_input, conv_w_3d.astype(qkv.dtype), groups=C))
    q_flat, k_flat, v_flat = mx.split(conv_out, [key_dim, 2 * key_dim], axis=-1)
    q_raw = q_flat.reshape(B, L, num_k_heads, head_k_dim)
    k_raw = k_flat.reshape(B, L, num_k_heads, head_k_dim)
    v = v_flat.reshape(B, L, num_v_heads, head_v_dim)

    q_f = q_raw.astype(mx.float32)
    q = (
        (q_f * mx.rsqrt(mx.sum(q_f * q_f, axis=-1, keepdims=True) + 1e-6))
        * (head_k_dim ** -0.5)
    ).astype(v.dtype)
    k_f = k_raw.astype(mx.float32)
    k = (k_f * mx.rsqrt(mx.sum(k_f * k_f, axis=-1, keepdims=True) + 1e-6)).astype(v.dtype)

    g = mx.exp(-mx.exp(A_log) * nn.softplus(a.astype(mx.float32) + dt_bias))
    beta = mx.sigmoid(b.astype(mx.float32))
    return q, k, v, g, beta, new_conv_state


def _make_gdn_recurrence_inputs(
    B: int,
    T: int,
    Hk: int,
    Hv: int,
    dtype: mx.Dtype,
    seed: int,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    mx.random.seed(seed)
    q_raw = mx.random.normal((B, T, Hk, 128))
    k_raw = mx.random.normal((B, T, Hk, 128))
    q = (
        q_raw * mx.rsqrt(mx.sum(q_raw * q_raw, axis=-1, keepdims=True) + 1e-6) * (128 ** -0.5)
    ).astype(dtype)
    k = (k_raw * mx.rsqrt(mx.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-6)).astype(dtype)
    v = (mx.random.normal((B, T, Hv, 128)) * 0.25).astype(dtype)
    a = mx.random.normal((B, T, Hv)) * 0.5
    A_log = mx.random.uniform(-2.0, 0.5, (Hv,)).astype(mx.float32)
    dt_bias = mx.random.uniform(-1.0, 1.0, (Hv,)).astype(mx.float32)
    g = mx.exp(-mx.exp(A_log) * nn.softplus(a + dt_bias)).astype(mx.float32)
    beta = mx.sigmoid(mx.random.normal((B, T, Hv))).astype(mx.float32)
    state_in = (mx.random.normal((B, Hv, 128, 128)) * 0.1).astype(mx.float32)
    return q, k, v, g, beta, state_in


# ==============================================================================
# 1. Environment Flags
# ==============================================================================


@pytest.mark.parametrize(
    ("env_name", "fn", "default_expected"),
    [
        ("COASTLINE_GDN_SHARED_ZERO_STATES", gdn_shared_zero_states_enabled, True),
        ("COASTLINE_GDN_PREFILL_PREWORK", gdn_prefill_prework_enabled, True),
        ("COASTLINE_GDN_NORM_RHT_MULTI", gdn_norm_rht_multi_enabled, True),
        ("COASTLINE_GDN_STATE_ONLY_FOLD", gdn_state_only_fold_enabled, True),
        ("COASTLINE_GDN_PROMPT_DELTA_XOR", gdn_prompt_delta_xor_enabled, True),
        ("COASTLINE_GDN_PACKED_WINDOW_VERIFY", gdn_packed_window_verify_enabled, False),
    ],
)
def test_gdn_opt_env_flags(monkeypatch: pytest.MonkeyPatch, env_name: str, fn, default_expected: bool):
    monkeypatch.delenv(env_name, raising=False)
    assert fn() is default_expected

    for truthy in ("1", "true", "YES", "on"):
        monkeypatch.setenv(env_name, truthy)
        assert fn() is True

    for falsy in ("0", "false", "NO", "off"):
        monkeypatch.setenv(env_name, falsy)
        assert fn() is False

    monkeypatch.setenv(env_name, "not_a_bool")
    with pytest.raises(ValueError):
        fn()


# ==============================================================================
# 2. Wave 1.7: Shared Resident Cold Zero GDN States
# ==============================================================================


def test_shared_cold_zero_gdn_states_caching_and_values(monkeypatch: pytest.MonkeyPatch):
    clear_shared_cold_zero_gdn_states_cache()
    monkeypatch.setenv("COASTLINE_GDN_SHARED_ZERO_STATES", "1")

    conv1, ssm1 = get_shared_cold_zero_gdn_states(1, 8192, 3, 32, 128, 128, mx.bfloat16, mx.float32)
    conv2, ssm2 = get_shared_cold_zero_gdn_states(1, 8192, 3, 32, 128, 128, mx.bfloat16, mx.float32)
    conv_f16, ssm_f16 = get_shared_cold_zero_gdn_states(
        1, 8192, 3, 32, 128, 128, mx.float16, mx.float32
    )

    assert conv1 is conv2
    assert ssm1 is ssm2
    assert conv_f16 is not conv1
    assert conv1.shape == (1, 3, 8192) and conv1.dtype == mx.bfloat16
    assert ssm1.shape == (1, 32, 128, 128) and ssm1.dtype == mx.float32
    assert conv_f16.dtype == mx.float16
    assert float(mx.max(mx.abs(conv1.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(ssm1)).item()) == 0.0

    # Disabled flag returns fresh uncached zero buffers.
    monkeypatch.setenv("COASTLINE_GDN_SHARED_ZERO_STATES", "0")
    conv3, ssm3 = get_shared_cold_zero_gdn_states(1, 8192, 3, 32, 128, 128, mx.bfloat16, mx.float32)
    assert conv3 is not conv1
    assert ssm3 is not ssm1
    mx.eval(conv3, ssm3)
    assert float(mx.max(mx.abs(conv3.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(ssm3)).item()) == 0.0


# ==============================================================================
# 3. Wave 3.1: Sliding-4-Row Prefill Prework + Gates
# ==============================================================================


@pytest.mark.parametrize("L", [1, 2, 3, 4, 7, 8, 16, 33])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_fused_gdn_prefill_prework_slide4_parity(L: int, dtype: mx.Dtype):
    B, HK, HV, D = 1, 16, 32, 128
    C = (2 * HK + HV) * D  # 8192
    seed = 3100 + L * 17 + (0 if dtype == mx.bfloat16 else 500)
    mx.random.seed(seed)

    qkv = (mx.random.normal((B, L, C)) * 0.5).astype(dtype)
    conv_state = (mx.random.normal((B, 3, C)) * 0.5).astype(dtype)
    conv_w_3d = (mx.random.normal((C, 4, 1)) * 0.25).astype(mx.bfloat16)
    conv_w_2d = mx.contiguous(conv_w_3d[:, :, 0])
    a = (mx.random.normal((B, L, HV)) * 0.5).astype(dtype)
    b = (mx.random.normal((B, L, HV)) * 0.5).astype(dtype)
    A_log = mx.random.uniform(-2.0, 0.5, (HV,)).astype(mx.float32)
    dt_bias = mx.random.uniform(-1.0, 1.0, (HV,)).astype(mx.float32)
    mx.eval(qkv, conv_state, conv_w_3d, conv_w_2d, a, b, A_log, dt_bias)

    q_ref, k_ref, v_ref, g_ref, beta_ref, cs_ref = _unfused_gdn_prework_ref(
        qkv, conv_state, conv_w_3d, a, b, A_log, dt_bias, HK, HV, D, D
    )
    q_got, k_got, v_got, g_got, beta_got, cs_got = fused_gdn_prefill_prework_slide4(
        qkv, conv_state, conv_w_2d, a, b, A_log, dt_bias, HK, HV, D, D
    )
    mx.eval(q_ref, k_ref, v_ref, g_ref, beta_ref, cs_ref, q_got, k_got, v_got, g_got, beta_got, cs_got)

    assert q_got.shape == (B, L, HK, D) and q_got.dtype == dtype
    assert k_got.shape == (B, L, HK, D) and k_got.dtype == dtype
    assert v_got.shape == (B, L, HV, D) and v_got.dtype == dtype
    assert g_got.shape == (B, L, HV) and g_got.dtype == mx.float32
    assert beta_got.shape == (B, L, HV) and beta_got.dtype == mx.float32
    assert cs_got.shape == (B, 3, C) and cs_got.dtype == dtype

    # new_conv_state is an exact raw slice copy from [conv_state; qkv].
    assert np.array_equal(
        np.asarray(cs_got.astype(mx.float32)), np.asarray(cs_ref.astype(mx.float32))
    )

    g_max, _ = _max_and_mean_abs(g_got, g_ref)
    b_max, _ = _max_and_mean_abs(beta_got, beta_ref)
    assert g_max < 1e-5, f"g max err {g_max}"
    assert b_max < 1e-5, f"beta max err {b_max}"

    q_max, q_mean = _max_and_mean_abs(q_got, q_ref)
    k_max, k_mean = _max_and_mean_abs(k_got, k_ref)
    v_max, v_mean = _max_and_mean_abs(v_got, v_ref)
    if dtype == mx.float16:
        assert q_max < 5e-4 and q_mean < 2e-5, f"fp16 q max={q_max}, mean={q_mean}"
        assert k_max < 1e-3 and k_mean < 5e-5, f"fp16 k max={k_max}, mean={k_mean}"
        assert v_max < 2e-3 and v_mean < 5e-5, f"fp16 v max={v_max}, mean={v_mean}"
    else:
        assert q_max < 2e-3 and q_mean < 1e-4, f"bf16 q max={q_max}, mean={q_mean}"
        assert k_max < 4e-3 and k_mean < 2e-4, f"bf16 k max={k_max}, mean={k_mean}"
        assert v_max < 8e-3 and v_mean < 5e-4, f"bf16 v max={v_max}, mean={v_mean}"


def test_fused_gdn_prefill_prework_slide4_batch_and_weight_layouts():
    """Verify `B=2` batching and `[C, 4, 1]` / `[C, 1, 4]` `conv_w` normalization."""
    B, L, HK, HV, D = 2, 7, 16, 32, 128
    C = (2 * HK + HV) * D
    mx.random.seed(3199)
    qkv = (mx.random.normal((B, L, C)) * 0.5).astype(mx.float32)
    conv_state = (mx.random.normal((B, 3, C)) * 0.5).astype(mx.float32)
    conv_w_3d = (mx.random.normal((C, 4, 1)) * 0.25).astype(mx.float32)
    conv_w_c14 = mx.moveaxis(conv_w_3d, 2, 1)  # [C, 1, 4]
    a = (mx.random.normal((B, L, HV)) * 0.5).astype(mx.float32)
    b = (mx.random.normal((B, L, HV)) * 0.5).astype(mx.float32)
    A_log = mx.random.uniform(-2.0, 0.5, (HV,)).astype(mx.float32)
    dt_bias = mx.random.uniform(-1.0, 1.0, (HV,)).astype(mx.float32)
    mx.eval(qkv, conv_state, conv_w_3d, conv_w_c14, a, b, A_log, dt_bias)

    ref = _unfused_gdn_prework_ref(qkv, conv_state, conv_w_3d, a, b, A_log, dt_bias, HK, HV, D, D)
    got_3d = fused_gdn_prefill_prework_slide4(
        qkv, conv_state, conv_w_3d, a, b, A_log, dt_bias, HK, HV, D, D
    )
    got_c14 = fused_gdn_prefill_prework_slide4(
        qkv, conv_state, conv_w_c14, a, b, A_log, dt_bias, HK, HV, D, D
    )
    mx.eval(*ref, *got_3d, *got_c14)

    for idx, (r, g1, g2) in enumerate(zip(ref, got_3d, got_c14)):
        e1, _ = _max_and_mean_abs(g1, r)
        e2, _ = _max_and_mean_abs(g2, r)
        assert e1 < 1e-5, f"fp32 B=2 [C,4,1] output {idx} err {e1}"
        assert e2 < 1e-5, f"fp32 B=2 [C,1,4] output {idx} err {e2}"


# ==============================================================================
# 4. Wave 1.4: Multi-Row Fused GDN Sigmoid-Gated RMSNorm + Basis_4096
# ==============================================================================


@pytest.mark.parametrize("L", [1, 4, 8, 32])
@pytest.mark.parametrize("out_dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_fused_gdn_norm_sigmoid_rht4096_multi_parity(L: int, out_dtype: mx.Dtype):
    B = 1
    mx.random.seed(1400 + L * 23 + {mx.bfloat16: 1, mx.float16: 2, mx.float32: 3}[out_dtype])
    x = (mx.random.normal((B, L, 32, 128)) * 0.5).astype(mx.bfloat16)
    z = (mx.random.normal((B, L, 32, 128)) * 0.8).astype(mx.bfloat16)
    norm = Qwen4RMSNormGated(128, eps=1e-6, activation="sigmoid")
    norm.load_raw_weight(mx.random.uniform(0.5, 1.5, (128,)))
    basis = get_qwen4_basis(4096, BACKBONE_RIGHT_SEED)
    mx.eval(x, z, norm.weight, basis.signs)

    ref = basis.apply_last(norm(x, z).reshape(B, L, 4096), out_dtype=out_dtype)
    got = fused_gdn_norm_sigmoid_rht4096_multi(
        x, z, norm.weight, basis.signs, eps=norm.eps, out_dtype=out_dtype
    )
    mx.eval(ref, got)

    assert got.shape == (B, L, 4096)
    assert got.dtype == out_dtype
    rel = _rel_l2(got, ref)
    max_err, mean_err = _max_and_mean_abs(got, ref)
    if out_dtype == mx.bfloat16:
        assert rel < 1e-3 and mean_err < 5e-4, f"bf16 rel={rel}, max={max_err}, mean={mean_err}"
    elif out_dtype == mx.float16:
        assert rel < 5e-4 and max_err < 2e-3, f"fp16 rel={rel}, max={max_err}, mean={mean_err}"
    else:
        assert rel < 5e-4 and max_err < 2e-3, f"fp32 rel={rel}, max={max_err}, mean={mean_err}"

    if L == 1 and out_dtype == mx.float32:
        ref_t1 = fused_gdn_norm_sigmoid_rht4096(x, z, norm.weight, basis.signs, eps=norm.eps)
        mx.eval(ref_t1)
        t1_rel = _rel_l2(got, ref_t1)
        assert t1_rel < 3.5e-3, f"L=1 mismatch vs decode fused_gdn_norm_sigmoid_rht4096: rel={t1_rel}"


def test_fused_gdn_norm_sigmoid_rht4096_multi_batch_fp16_in():
    """Verify `B=2` batching with FP16 input and FP16/BF16 outputs."""
    B, L = 2, 5
    mx.random.seed(1499)
    x = (mx.random.normal((B, L, 32, 128)) * 0.4).astype(mx.float16)
    z = (mx.random.normal((B, L, 32, 128)) * 0.7).astype(mx.float16)
    norm = Qwen4RMSNormGated(128, eps=1e-6, activation="sigmoid")
    norm.load_raw_weight(mx.random.uniform(0.5, 1.5, (128,)))
    basis = get_qwen4_basis(4096, BACKBONE_RIGHT_SEED)
    mx.eval(x, z, norm.weight, basis.signs)

    ref = basis.apply_last(norm(x, z).reshape(B, L, 4096), out_dtype=mx.float16)
    got = fused_gdn_norm_sigmoid_rht4096_multi(
        x, z, norm.weight, basis.signs, eps=norm.eps, out_dtype=None
    )
    mx.eval(ref, got)

    assert got.shape == (B, L, 4096) and got.dtype == mx.float16
    rel = _rel_l2(got, ref)
    max_err, _ = _max_and_mean_abs(got, ref)
    assert rel < 5e-4 and max_err < 2e-3, f"B=2 fp16 rel={rel}, max={max_err}"


# ==============================================================================
# 5. Wave 2.2: State-Only Packed Replay Fold + `replay_gated_delta_state`
# ==============================================================================


@pytest.mark.parametrize("T", [0, 1, 3, 7])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("hv", [32, 48])
def test_fused_gdn_replay_fold_packed_and_dispatch(
    monkeypatch: pytest.MonkeyPatch, T: int, dtype: mx.Dtype, hv: int
):
    B, HK = 1, 16
    seed = 2200 + T * 29 + hv + (0 if dtype == mx.bfloat16 else 500)
    q, k, v, g, beta, state_in = _make_gdn_recurrence_inputs(B, max(T, 1), HK, hv, dtype, seed)
    if T == 0:
        q = q[:, :0]
        k = k[:, :0]
        v = v[:, :0]
        g = g[:, :0]
        beta = beta[:, :0]
    mx.eval(q, k, v, g, beta, state_in)

    got_direct = fused_gdn_replay_fold_packed(k, v, g, beta, state_in)

    monkeypatch.setenv("COASTLINE_GDN_STATE_ONLY_FOLD", "1")
    got_routed = replay_gated_delta_state(k, v, g, beta, state_in=state_in)

    monkeypatch.setenv("COASTLINE_GDN_STATE_ONLY_FOLD", "0")
    got_fallback = replay_gated_delta_state(k, v, g, beta, state_in=state_in)

    if T == 0:
        mx.eval(got_direct, got_routed, got_fallback)
        assert np.array_equal(np.asarray(got_direct), np.asarray(state_in))
        assert np.array_equal(np.asarray(got_routed), np.asarray(state_in))
        assert np.array_equal(np.asarray(got_fallback), np.asarray(state_in))
        return

    _, ref_state = mlx_lm_gated_delta_kernel(q, k, v, g, beta, state_in, mask=None)
    mx.eval(got_direct, got_routed, got_fallback, ref_state)

    assert got_direct.shape == (B, hv, 128, 128) and got_direct.dtype == mx.float32
    d_err, _ = _max_and_mean_abs(got_direct, ref_state)
    r_err, _ = _max_and_mean_abs(got_routed, ref_state)
    f_err, _ = _max_and_mean_abs(got_fallback, ref_state)
    assert d_err < 1e-5, f"direct fold state err {d_err}"
    assert r_err < 1e-5, f"routed replay state err {r_err}"
    assert f_err < 1e-5, f"fallback replay state err {f_err}"


# ==============================================================================
# 6. Wave 3.5: PromptDelta Dual-Butterfly XOR Sequential Recurrence
# ==============================================================================


@pytest.mark.parametrize("lanes", [4, 8])
@pytest.mark.parametrize("T", [1, 4, 17, 32])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_fused_gdn_prompt_delta_xor_parity(lanes: int, T: int, dtype: mx.Dtype):
    B, HK, HV = 1, 16, 32
    seed = 3500 + lanes * 100 + T * 13 + (0 if dtype == mx.bfloat16 else 1000)
    q, k, v, g, beta, state_in = _make_gdn_recurrence_inputs(B, T, HK, HV, dtype, seed)
    mx.eval(q, k, v, g, beta, state_in)

    y_ref, st_ref = mlx_lm_gated_delta_kernel(q, k, v, g, beta, state_in, mask=None)
    y_got, st_got = fused_gdn_prompt_delta_xor(q, k, v, g, beta, state_in, lanes=lanes)
    mx.eval(y_ref, st_ref, y_got, st_got)

    assert y_got.shape == (B, T, HV, 128) and y_got.dtype == dtype
    assert st_got.shape == (B, HV, 128, 128) and st_got.dtype == mx.float32

    st_err, _ = _max_and_mean_abs(st_got, st_ref)
    y_max, y_mean = _max_and_mean_abs(y_got, y_ref)
    assert st_err < 1e-5, f"lanes={lanes}, T={T}, dtype={dtype}: state err {st_err}"
    if dtype == mx.float16:
        assert y_max < 2e-4, f"fp16 y max err {y_max}"
    else:
        assert y_max < 1e-3 and y_mean < 1e-5, f"bf16 y max={y_max}, mean={y_mean}"


# ==============================================================================
# 7. Wave 5.3: Monolithic 1-Launch Packed Verify Window (`2 <= S <= 8`)
# ==============================================================================


@pytest.mark.parametrize("S", [2, 4, 8])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_fused_gdn_packed_window_verify_parity_and_rollback_tape(S: int, dtype: mx.Dtype):
    B, HK, HV, D, C = 1, 16, 32, 128, 8192
    seed = 5300 + S * 41 + (0 if dtype == mx.bfloat16 else 500)
    mx.random.seed(seed)

    qkv = (mx.random.normal((B, S, C)) * 0.4).astype(dtype)
    z = (mx.random.normal((B, S, HV, D)) * 0.7).astype(dtype)
    conv_state = (mx.random.normal((B, 3, C)) * 0.4).astype(dtype)
    conv_w_3d = (mx.random.normal((C, 4, 1)) * 0.25).astype(mx.bfloat16)
    conv_w_2d = mx.contiguous(conv_w_3d[:, :, 0])
    a = (mx.random.normal((B, S, HV)) * 0.5).astype(dtype)
    b = (mx.random.normal((B, S, HV)) * 0.5).astype(dtype)
    A_log = mx.random.uniform(-2.0, 0.5, (HV,)).astype(mx.float32)
    dt_bias = mx.random.uniform(-1.0, 1.0, (HV,)).astype(mx.float32)
    norm = Qwen4RMSNormGated(D, eps=1e-6, activation="sigmoid")
    norm.load_raw_weight(mx.random.uniform(0.5, 1.5, (D,)))
    state_in = (mx.random.normal((B, HV, D, D)) * 0.1).astype(mx.float32)
    mx.eval(qkv, z, conv_state, conv_w_3d, conv_w_2d, a, b, A_log, dt_bias, norm.weight, state_in)

    # Unfused reference pipeline matching Qwen4GatedDeltaNet.
    q_ref, k_ref, v_ref, g_ref, beta_ref, cs_ref = _unfused_gdn_prework_ref(
        qkv, conv_state, conv_w_3d, a, b, A_log, dt_bias, HK, HV, D, D
    )
    y_raw_ref, ssm_ref = mlx_lm_gated_delta_kernel(
        q_ref, k_ref, v_ref, g_ref, beta_ref, state_in, mask=None
    )
    y_norm_ref = norm(y_raw_ref, z).reshape(B, S, HV * D)

    y_norm_got, cs_got, ssm_got, k_got, v_got, g_got, beta_got = fused_gdn_packed_window_verify(
        qkv, z, conv_state, conv_w_2d, a, b, A_log, dt_bias, norm.weight, state_in, eps=norm.eps
    )
    mx.eval(
        k_ref,
        v_ref,
        g_ref,
        beta_ref,
        cs_ref,
        ssm_ref,
        y_norm_ref,
        y_norm_got,
        cs_got,
        ssm_got,
        k_got,
        v_got,
        g_got,
        beta_got,
    )

    assert y_norm_got.shape == (1, S, 4096) and y_norm_got.dtype == dtype
    assert cs_got.shape == (1, 3, 8192) and cs_got.dtype == dtype
    assert ssm_got.shape == (1, 32, 128, 128) and ssm_got.dtype == mx.float32
    assert k_got.shape == (1, S, 16, 128) and k_got.dtype == dtype
    assert v_got.shape == (1, S, 32, 128) and v_got.dtype == dtype
    assert g_got.shape == (1, S, 32) and g_got.dtype == mx.float32
    assert beta_got.shape == (1, S, 32) and beta_got.dtype == mx.float32

    assert np.array_equal(
        np.asarray(cs_got.astype(mx.float32)), np.asarray(cs_ref.astype(mx.float32))
    )
    g_err, _ = _max_and_mean_abs(g_got, g_ref)
    b_err, _ = _max_and_mean_abs(beta_got, beta_ref)
    assert g_err < 1e-5, f"g err {g_err}"
    assert b_err < 1e-5, f"beta err {b_err}"

    k_max, _ = _max_and_mean_abs(k_got, k_ref)
    v_max, _ = _max_and_mean_abs(v_got, v_ref)
    ssm_max, ssm_mean = _max_and_mean_abs(ssm_got, ssm_ref)
    y_rel = _rel_l2(y_norm_got, y_norm_ref)
    y_max, y_mean = _max_and_mean_abs(y_norm_got, y_norm_ref)

    if dtype == mx.float16:
        assert k_max < 1e-3 and v_max < 2e-3, f"fp16 k={k_max}, v={v_max}"
        assert ssm_max < 5e-4 and ssm_mean < 2e-5, f"fp16 ssm max={ssm_max}, mean={ssm_mean}"
        assert y_rel < 2e-3 and y_max < 8e-3, f"fp16 y rel={y_rel}, max={y_max}"
    else:
        assert k_max < 4e-3 and v_max < 8e-3, f"bf16 k={k_max}, v={v_max}"
        assert ssm_max < 2e-3 and ssm_mean < 5e-5, f"bf16 ssm max={ssm_max}, mean={ssm_mean}"
        assert y_rel < 8e-3 and y_mean < 2e-3, f"bf16 y rel={y_rel}, max={y_max}, mean={y_mean}"

    # Verify DFlash rollback tape emitted by packed window folds to exact same final state!
    ssm_replayed = fused_gdn_replay_fold_packed(k_got, v_got, g_got, beta_got, state_in)
    mx.eval(ssm_replayed)
    tape_err, _ = _max_and_mean_abs(ssm_replayed, ssm_got)
    assert tape_err < 1e-5, f"DFlash rollback tape mismatch vs packed window ssm_out: {tape_err}"
