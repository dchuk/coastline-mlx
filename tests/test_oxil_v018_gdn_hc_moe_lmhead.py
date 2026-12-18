"""Unit tests for Wave 4 (oxil v0.1.8) Track 3 optimizations:
GDN 256-TG 4-Row Verify/Commit, HC Split-K & Parity, Apple7 1-Acc/FP32-Parity Dense,
Wave-Balanced 128-TG Router, L<=16 MoE Verify, and Fused LM-Head Top-2 Argmax.

Covers:
  1. Environment flags for all Wave 4 Track 3 switches:
     - `COASTLINE_GDN_VERIFY_4ROW` (default True)
     - `COASTLINE_GDN_VERIFY_NO_STATE_WRITE` (default True)
     - `COASTLINE_QWEN4_FUSED_LM_HEAD_ARGMAX` (default False)
     - `COASTLINE_QWEN4_SMALLB_1ACC` (default False)
     - `COASTLINE_VERIFY_FP32_PARITY` (default False)
  2. GDN (K2 & P0.4):
     - `fused_gdn_verify_4row` across `L in (1, 4, 8, 12, 16)`, `write_state in (True, False)`,
       `state_in` both provided and `None`, BF16 & FP16 vs `mlx_lm.models.gated_delta.gated_delta_kernel`.
     - `fused_gdn_commit_4row` across `keep in (0, 1, 4, 8, 12)` vs `mlx_lm_gated_delta_kernel`
       and bit-exact vs `fused_gdn_verify_4row(..., write_state=True)`.
     - `fused_gdn_prefill_prework_slide4` with `fp32_silu=True` vs `fused_gdn_pre_delta_multi`,
       and `write_conv_state=False` (returns `None` for 6th element; bit-identical `q,k,v,g,beta`).
     - `fused_gdn_norm_sigmoid_rht4096_multi(..., match_t1_round=True)` vs `L=1`
       `qwen4.fused.fused_gdn_norm_sigmoid_rht4096`.
  3. HC (P1.1 & P0.4):
     - `cquant_gemm_small_b_soa(..., split_k=sk, return_partials=True)` +
       `fused_hc_mid_rht256_silu_rht256_splitk_small_b` (`sk in (4, 8)`, `B in (2, 4, 8)`)
       vs unfused `mx.sum` + `fused_hc_mid_rht256_silu_rht256_small_b`.
     - `cquant_gemm_small_b_soa` safe FP16 clamping on activations `> 65504` (no Inf/NaN).
     - `fp32_inject_mul=True` parity across `fused_hc_residual_inject_8192_small_b`,
       `fused_hc_prologue_8192_small_b`, `fused_hc_double_inject_prologue_8192`,
       and `qwen4_moe_smallb_combine_invbasis_hcinject`.
  4. Fused Greedy LM-Head Top-2 Argmax (K1):
     - `cquant_lm_head_argmax_top2_soa` across `L in (1, 4, 8, 12, 16)` with full vocab,
       reserved-token masking (`valid_vocab`, including planted huge reserved logits),
       partial tiles (`mt=15`), single-row last tile (`valid_vocab=65`), and tie-breaking ->
       exact bit-parity against dense `cquant_gemv_soa`/`cquant_gemm_small_b_soa` +
       `parallel_argmax_top2`.
  5. Apple7 Small-B Dense Variants (K7):
     - `COASTLINE_QWEN4_SMALLB_1ACC=1` bit-exact parity vs baseline (`2.0` & `3.0` bpw, `B=2,4,8`,
       `split_k=1,4,8`, odd `mt`, `mt_per_pair=4`).
     - `COASTLINE_VERIFY_FP32_PARITY=1` bit-exact 0-ULP parity vs `L=1` `cquant_gemv_soa(..., lut_mode="tg8k")`
       (`2.0` & `3.0` bpw, `B=2,3,5,8`).
  6. Wave-Balanced 128-TG Router & `L <= 16` MoE Verify (K7):
     - `qwen4_moe_smallb_router_sgate_gemv` (`B in (1, 4, 8, 12, 16)`, `N=256, H=2048`).
     - `qwen4_moe_smallb_route_and_bucket` (`B in (1, 8, 12, 16)`, `norm_topk_prob=True/False`).
     - `cquant_moe_small_b_gpu_soa` (`B in (1, 8, 16)`, `MOE_4ROW=0/1`, standalone & pre-bucketed).
     - `qwen4_moe_smallb_combine_invbasis` & `qwen4_moe_smallb_combine_invbasis_hcinject` (`B in (1, 8, 16)`).
"""

from __future__ import annotations

from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.gated_delta import gated_delta_kernel as mlx_lm_gated_delta_kernel

from coastline_mlx.kernels.fused import fused_gdn_pre_delta_multi
from coastline_mlx.kernels.gdn_prefill_opt import (
    fused_gdn_commit_4row,
    fused_gdn_norm_sigmoid_rht4096_multi,
    fused_gdn_prefill_prework_slide4,
    fused_gdn_verify_4row,
    gdn_verify_4row_enabled,
    gdn_verify_no_state_write_enabled,
)
from coastline_mlx.kernels.parallel_argmax import parallel_argmax_top2
from coastline_mlx.kernels.transforms import BACKBONE_LEFT_SEED, BACKBONE_RIGHT_SEED
from coastline_mlx.qwen4.basis import fused_moe_rht512_swiglu_rht512, get_qwen4_basis
from coastline_mlx.qwen4.decode import repack_lane_soa_mlx, unpack_soa_to_dense_mlx
from coastline_mlx.qwen4.fused import fused_gdn_norm_sigmoid_rht4096
from coastline_mlx.qwen4.gemv import (
    _get_moe_smallb_reduce_kernel,
    cquant_gemm_small_b_soa,
    cquant_gemv_soa,
    cquant_lm_head_argmax_top2_soa,
    cquant_moe_small_b_gpu_soa,
    fused_hc_double_inject_prologue_8192,
    fused_hc_mid_rht256_silu_rht256_small_b,
    fused_hc_mid_rht256_silu_rht256_splitk_small_b,
    fused_hc_prologue_8192_small_b,
    fused_hc_residual_inject_8192_small_b,
    qwen4_fused_lm_head_argmax_enabled,
    qwen4_smallb_1acc_enabled,
    verify_fp32_parity_enabled,
)
from coastline_mlx.qwen4.model import Qwen4RMSNormGated
from coastline_mlx.qwen4.moe_opt_kernels import (
    qwen4_moe_smallb_combine_invbasis,
    qwen4_moe_smallb_combine_invbasis_hcinject,
    qwen4_moe_smallb_route_and_bucket,
    qwen4_moe_smallb_router_sgate_gemv,
)


# ==============================================================================
# Shared Synthetic Helpers
# ==============================================================================


def _rel_l2(got: mx.array, ref: mx.array) -> float:
    g = got.astype(mx.float32)
    r = ref.astype(mx.float32)
    num = float(mx.sqrt(mx.sum((g - r) * (g - r))).item())
    den = float(mx.sqrt(mx.sum(r * r)).item())
    return num / max(den, 1e-8)


def _max_and_mean_abs(got: mx.array, ref: mx.array) -> Tuple[float, float]:
    diff = mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))
    return float(mx.max(diff).item()), float(mx.mean(diff).item())


def _make_gdn_inputs(
    L: int,
    dtype: mx.Dtype,
    seed: int,
    hk: int = 16,
    hv: int = 32,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    mx.random.seed(seed)
    q_raw = mx.random.normal((1, L, hk, 128))
    k_raw = mx.random.normal((1, L, hk, 128))
    q = (
        q_raw * mx.rsqrt(mx.sum(q_raw * q_raw, axis=-1, keepdims=True) + 1e-6) * (128 ** -0.5)
    ).astype(dtype)
    k = (k_raw * mx.rsqrt(mx.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-6)).astype(dtype)
    v = (mx.random.normal((1, L, hv, 128)) * 0.25).astype(dtype)
    a = mx.random.normal((1, L, hv)) * 0.5
    A_log = mx.random.uniform(-2.0, 0.5, (hv,)).astype(mx.float32)
    dt_bias = mx.random.uniform(-1.0, 1.0, (hv,)).astype(mx.float32)
    g = mx.exp(-mx.exp(A_log) * nn.softplus(a + dt_bias)).astype(mx.float32)
    beta = mx.sigmoid(mx.random.normal((1, L, hv))).astype(mx.float32)
    state_in = (mx.random.normal((1, hv, 128, 128)) * 0.1).astype(mx.float32)
    mx.eval(q, k, v, g, beta, state_in)
    return q, k, v, g, beta, state_in


def _make_soa_matrix(
    rng: np.random.Generator,
    m: int,
    n: int,
    bpw: float,
    alpha_scale: float = 0.02,
) -> Tuple[mx.array, mx.array, mx.array]:
    n_seq = (m // 16) * (n // 16)
    bpb = int(round(bpw * 32))
    packed = mx.array(rng.integers(0, 256, size=(n_seq, bpb), dtype=np.uint8))
    soa = repack_lane_soa_mlx(packed, m, n, bpw)
    lut = mx.array(rng.standard_normal(4096).astype(np.float16))
    alpha = mx.array((alpha_scale * (0.5 + np.abs(rng.standard_normal(m)))).astype(np.float16))
    mx.eval(soa, lut, alpha)
    return soa, lut, alpha


def _make_moe_experts(
    rng: np.random.Generator,
    *,
    num_experts: int = 256,
    h_dim: int = 512,
    inter_dim: int = 512,
    num_clusters: int = 4,
):
    def _mk(m: int, n: int, bpw: float):
        n_seq = (m // 16) * (n // 16)
        bpb = int(round(bpw * 32))
        pk = mx.array(rng.integers(0, 256, size=(num_experts, n_seq, bpb), dtype=np.uint8))
        soa = repack_lane_soa_mlx(pk, m, n, bpw)
        luts = mx.array(rng.standard_normal((num_clusters, 4096)).astype(np.float16))
        alp = mx.array((0.02 * (0.5 + np.abs(rng.standard_normal((num_experts, m))))).astype(np.float16))
        cid = mx.array(rng.integers(0, num_clusters, size=(num_experts,), dtype=np.uint8))
        return soa, luts, alp, cid

    mg = _mk(inter_dim, h_dim, 2.0)
    mu = _mk(inter_dim, h_dim, 2.0)
    md = _mk(h_dim, inter_dim, 3.0)
    mx.eval(*mg, *mu, *md)
    return mg, mu, md


def _ref_softmax_topk_sorted(
    logits_f32: np.ndarray,
    top_k: int,
    norm_topk_prob: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    shifted = logits_f32 - np.max(logits_f32, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=-1, keepdims=True)
    n_tok, n_exp = probs.shape
    out_idx = np.empty((n_tok, top_k), dtype=np.int32)
    out_val = np.empty((n_tok, top_k), dtype=np.float32)
    for b in range(n_tok):
        order = np.lexsort((np.arange(n_exp), -probs[b]))[:top_k]
        vals = probs[b, order].astype(np.float32)
        if norm_topk_prob:
            vals = vals / np.sum(vals)
        out_idx[b] = order.astype(np.int32)
        out_val[b] = vals
    return out_idx, out_val


# ==============================================================================
# 1. Environment Flags
# ==============================================================================


@pytest.mark.parametrize(
    ("env_name", "fn", "default_expected"),
    [
        ("COASTLINE_GDN_VERIFY_4ROW", gdn_verify_4row_enabled, True),
        ("COASTLINE_GDN_VERIFY_NO_STATE_WRITE", gdn_verify_no_state_write_enabled, True),
        ("COASTLINE_QWEN4_FUSED_LM_HEAD_ARGMAX", qwen4_fused_lm_head_argmax_enabled, False),
        ("COASTLINE_QWEN4_SMALLB_1ACC", qwen4_smallb_1acc_enabled, False),
        ("COASTLINE_VERIFY_FP32_PARITY", verify_fp32_parity_enabled, False),
    ],
)
def test_wave4_env_flags(
    monkeypatch: pytest.MonkeyPatch,
    env_name: str,
    fn,
    default_expected: bool,
) -> None:
    monkeypatch.delenv(env_name, raising=False)
    assert fn() is default_expected

    monkeypatch.setenv(env_name, "1")
    assert fn() is True

    monkeypatch.setenv(env_name, "0")
    assert fn() is False


# ==============================================================================
# 2. GDN K2 (256-TG 4-Row Verify/Commit + FP32 Slide4) & P0.4 Parity
# ==============================================================================


@pytest.mark.parametrize("L", [1, 4, 8, 12, 16])
@pytest.mark.parametrize("write_state", [True, False])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_fused_gdn_verify_4row_parity(L: int, write_state: bool, dtype: mx.Dtype) -> None:
    q, k, v, g, beta, state_in = _make_gdn_inputs(
        L=L,
        dtype=dtype,
        seed=4000 + L * 31 + (1 if dtype == mx.bfloat16 else 2) + (10 if write_state else 0),
    )
    y_ref, st_ref = mlx_lm_gated_delta_kernel(q, k, v, g, beta, state_in)
    y_got, st_got = fused_gdn_verify_4row(q, k, v, g, beta, state_in, write_state=write_state)
    if write_state:
        mx.eval(y_ref, st_ref, y_got, st_got)
    else:
        mx.eval(y_ref, y_got)

    assert y_got.shape == (1, L, 32, 128)
    assert y_got.dtype == dtype
    y_rel = _rel_l2(y_got, y_ref)
    y_max, _ = _max_and_mean_abs(y_got, y_ref)
    if dtype == mx.bfloat16:
        assert y_rel < 5e-3 and y_max < 2e-2, f"L={L} bf16 y rel={y_rel}, max={y_max}"
    else:
        assert y_rel < 1e-3 and y_max < 5e-3, f"L={L} fp16 y rel={y_rel}, max={y_max}"

    if write_state:
        assert st_got is not None
        assert st_got.shape == (1, 32, 128, 128)
        assert st_got.dtype == mx.float32
        st_rel = _rel_l2(st_got, st_ref)
        st_max, _ = _max_and_mean_abs(st_got, st_ref)
        assert st_rel < 1e-4 and st_max < 2e-4, f"L={L} state rel={st_rel}, max={st_max}"
    else:
        assert st_got is None


@pytest.mark.parametrize("L", [4, 12])
@pytest.mark.parametrize("write_state", [True, False])
def test_fused_gdn_verify_4row_none_state(L: int, write_state: bool) -> None:
    q, k, v, g, beta, _ = _make_gdn_inputs(L=L, dtype=mx.bfloat16, seed=4100 + L)
    zero_state = mx.zeros((1, 32, 128, 128), dtype=mx.float32)
    y_ref, st_ref = mlx_lm_gated_delta_kernel(q, k, v, g, beta, zero_state)
    y_got, st_got = fused_gdn_verify_4row(q, k, v, g, beta, state_in=None, write_state=write_state)
    if write_state:
        mx.eval(y_ref, st_ref, y_got, st_got)
    else:
        mx.eval(y_ref, y_got)

    assert _rel_l2(y_got, y_ref) < 5e-3
    if write_state:
        assert st_got is not None
        assert _rel_l2(st_got, st_ref) < 1e-4
    else:
        assert st_got is None


@pytest.mark.parametrize("keep", [0, 1, 4, 8, 12])
def test_fused_gdn_commit_4row_parity(keep: int) -> None:
    T = 12
    q, k, v, g, beta, state_in = _make_gdn_inputs(L=T, dtype=mx.bfloat16, seed=4200 + keep)

    st_commit = fused_gdn_commit_4row(k, v, g, beta, state_in, keep=keep)
    if keep == 0:
        mx.eval(st_commit)
        np.testing.assert_array_equal(np.asarray(st_commit), np.asarray(state_in))
        return

    _, st_ref = mlx_lm_gated_delta_kernel(
        q[:, :keep], k[:, :keep], v[:, :keep], g[:, :keep], beta[:, :keep], state_in
    )
    _, st_verify = fused_gdn_verify_4row(
        q[:, :keep], k[:, :keep], v[:, :keep], g[:, :keep], beta[:, :keep], state_in, write_state=True
    )
    st_presliced = fused_gdn_commit_4row(
        k[:, :keep], v[:, :keep], g[:, :keep], beta[:, :keep], state_in
    )
    mx.eval(st_commit, st_ref, st_verify, st_presliced)

    assert st_commit.shape == (1, 32, 128, 128) and st_commit.dtype == mx.float32
    assert _rel_l2(st_commit, st_ref) < 1e-4
    # Exact bit-parity between commit_4row and verify_4row state updates!
    np.testing.assert_array_equal(np.asarray(st_commit), np.asarray(st_verify))
    np.testing.assert_array_equal(np.asarray(st_commit), np.asarray(st_presliced))

    # Also verify state_in=None path matches zero state_in
    st_none = fused_gdn_commit_4row(k, v, g, beta, state_in=None, keep=keep)
    _, st_zero_ref = mlx_lm_gated_delta_kernel(
        q[:, :keep],
        k[:, :keep],
        v[:, :keep],
        g[:, :keep],
        beta[:, :keep],
        mx.zeros((1, 32, 128, 128), dtype=mx.float32),
    )
    mx.eval(st_none, st_zero_ref)
    assert _rel_l2(st_none, st_zero_ref) < 1e-4


@pytest.mark.parametrize("L", [1, 4, 8, 12, 16])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_fused_gdn_prefill_prework_slide4_fp32_silu_and_no_conv_state(
    L: int,
    dtype: mx.Dtype,
) -> None:
    B, hk, hv, dk, dv = 1, 16, 32, 128, 128
    conv_dim = 2 * hk * dk + hv * dv
    mx.random.seed(4300 + L * 17 + (1 if dtype == mx.bfloat16 else 2))
    qkv = (mx.random.normal((B, L, conv_dim)) * 0.5).astype(dtype)
    conv_state = (mx.random.normal((B, 3, conv_dim)) * 0.5).astype(dtype)
    conv_w = (mx.random.normal((conv_dim, 4)) * 0.3).astype(dtype)
    a = (mx.random.normal((B, L, hv)) * 0.5).astype(dtype)
    b = (mx.random.normal((B, L, hv)) * 0.5).astype(dtype)
    A_log = mx.random.uniform(-2.0, 0.5, (hv,)).astype(mx.float32)
    dt_bias = mx.random.uniform(-1.0, 1.0, (hv,)).astype(mx.float32)
    mx.eval(qkv, conv_state, conv_w, a, b, A_log, dt_bias)

    ref_q, ref_k, ref_v, ref_g, ref_beta, ref_hist = fused_gdn_pre_delta_multi(
        qkv,
        a,
        b,
        conv_state,
        conv_w,
        A_log,
        dt_bias,
        key_dim=hk * dk,
        value_dim=hv * dv,
        num_k_heads=hk,
        head_k_dim=dk,
        num_v_heads=hv,
        head_v_dim=dv,
    )
    ref_cs = ref_hist[:, -3:, :]

    got_q, got_k, got_v, got_g, got_beta, got_cs = fused_gdn_prefill_prework_slide4(
        qkv,
        conv_state,
        conv_w,
        a,
        b,
        A_log,
        dt_bias,
        hk,
        hv,
        dk,
        dv,
        fp32_silu=True,
        write_conv_state=True,
    )
    nocs_q, nocs_k, nocs_v, nocs_g, nocs_beta, nocs_cs = fused_gdn_prefill_prework_slide4(
        qkv,
        conv_state,
        conv_w,
        a,
        b,
        A_log,
        dt_bias,
        hk,
        hv,
        dk,
        dv,
        fp32_silu=True,
        write_conv_state=False,
    )
    mx.eval(
        ref_q, ref_k, ref_v, ref_g, ref_beta, ref_cs,
        got_q, got_k, got_v, got_g, got_beta, got_cs,
        nocs_q, nocs_k, nocs_v, nocs_g, nocs_beta,
    )

    assert got_cs is not None and nocs_cs is None
    # Exact FP32 conv+SiLU+L2-norm parity vs fused_gdn_pre_delta_multi
    assert _rel_l2(got_q, ref_q) < 1e-4
    assert _rel_l2(got_k, ref_k) < 1e-4
    assert _rel_l2(got_v, ref_v) < 1e-4
    assert _max_and_mean_abs(got_g, ref_g)[0] < 1e-6
    assert _max_and_mean_abs(got_beta, ref_beta)[0] < 1e-6
    np.testing.assert_array_equal(
        np.asarray(got_cs.view(mx.uint16)), np.asarray(ref_cs.view(mx.uint16))
    )

    # write_conv_state=False must be bit-identical on q, k, v, g, beta
    for got_a, nocs_a in ((got_q, nocs_q), (got_k, nocs_k), (got_v, nocs_v)):
        np.testing.assert_array_equal(
            np.asarray(got_a.view(mx.uint16)), np.asarray(nocs_a.view(mx.uint16))
        )
    np.testing.assert_array_equal(np.asarray(got_g), np.asarray(nocs_g))
    np.testing.assert_array_equal(np.asarray(got_beta), np.asarray(nocs_beta))


def test_fused_gdn_norm_sigmoid_rht4096_multi_match_t1_round() -> None:
    B, L = 1, 8
    mx.random.seed(4400)
    x = (mx.random.normal((B, L, 32, 128)) * 0.5).astype(mx.bfloat16)
    z = (mx.random.normal((B, L, 32, 128)) * 0.8).astype(mx.bfloat16)
    norm = Qwen4RMSNormGated(128, eps=1e-6, activation="sigmoid")
    norm.load_raw_weight(mx.random.uniform(0.5, 1.5, (128,)))
    basis = get_qwen4_basis(4096, BACKBONE_RIGHT_SEED)
    mx.eval(x, z, norm.weight, basis.signs)

    got_t1_matched = fused_gdn_norm_sigmoid_rht4096_multi(
        x, z, norm.weight, basis.signs, eps=norm.eps, out_dtype=mx.float32, match_t1_round=True
    )
    mx.eval(got_t1_matched)

    for tok in (0, 3, 7):
        ref_t1 = fused_gdn_norm_sigmoid_rht4096(
            x[:, tok : tok + 1], z[:, tok : tok + 1], norm.weight, basis.signs, eps=norm.eps
        )
        mx.eval(ref_t1)
        rel = _rel_l2(got_t1_matched[0, tok], ref_t1.reshape(4096))
        max_err, _ = _max_and_mean_abs(got_t1_matched[0, tok], ref_t1.reshape(4096))
        assert rel < 1e-5 and max_err < 1e-4, f"tok={tok} rel={rel}, max={max_err}"


# ==============================================================================
# 3. HC Split-K Fused Reduce (P1.1) & P0.4 Safety/Parity Fixes
# ==============================================================================


@pytest.mark.parametrize("sk", [4, 8])
@pytest.mark.parametrize("B", [2, 4, 8])
@pytest.mark.parametrize("out_dtype", [mx.float16, mx.float32])
def test_fused_hc_mid_splitk_small_b_parity(
    monkeypatch: pytest.MonkeyPatch,
    sk: int,
    B: int,
    out_dtype: mx.Dtype,
) -> None:
    monkeypatch.setenv("COASTLINE_QWEN4_SMALLB_1ACC", "0")
    monkeypatch.setenv("COASTLINE_VERIFY_FP32_PARITY", "0")
    rng = np.random.default_rng(4500 + sk * 13 + B)
    m, n = 256, 2048  # kb_total = 8 >= sk
    soa, lut, alpha = _make_soa_matrix(rng, m, n, bpw=3.0)
    x_rot = mx.array(rng.standard_normal((B, n)).astype(np.float16))
    b256_l = get_qwen4_basis(256, BACKBONE_LEFT_SEED)
    b256_r = get_qwen4_basis(256, BACKBONE_RIGHT_SEED)
    mx.eval(x_rot, b256_l.signs, b256_r.signs)

    partials = cquant_gemm_small_b_soa(
        x_rot, soa, lut, alpha, m, n, bpw=3.0, split_k=sk, return_partials=True
    )
    assert partials.shape == (sk, B, 256)

    got = fused_hc_mid_rht256_silu_rht256_splitk_small_b(
        partials, b256_l.signs, b256_r.signs, out_dtype=out_dtype
    )
    summed = mx.sum(partials, axis=0)
    ref = fused_hc_mid_rht256_silu_rht256_small_b(
        summed, b256_l.signs, b256_r.signs, out_dtype=out_dtype
    )
    got_2d = fused_hc_mid_rht256_silu_rht256_splitk_small_b(
        summed, b256_l.signs, b256_r.signs, out_dtype=out_dtype
    )
    mx.eval(got, ref, got_2d)

    assert got.shape == (B, 256) and got.dtype == out_dtype
    assert _rel_l2(got, ref) < 1e-4
    np.testing.assert_array_equal(np.asarray(got_2d), np.asarray(ref))


@pytest.mark.parametrize("bpw", [2.0, 3.0])
def test_cquant_gemm_small_b_fp16_overflow_safe(
    monkeypatch: pytest.MonkeyPatch,
    bpw: float,
) -> None:
    monkeypatch.setenv("COASTLINE_VERIFY_FP32_PARITY", "0")
    rng = np.random.default_rng(4600 + int(bpw * 10))
    m, n, B = 128, 256, 4
    soa, lut, alpha = _make_soa_matrix(rng, m, n, bpw=bpw, alpha_scale=0.001)
    x_np = rng.standard_normal((B, n)).astype(np.float32)
    # Plant values exceeding FP16 max (65504) that would become +/-Inf without _safe_fp16_cast.
    x_np[0, 0] = 120_000.0
    x_np[2, 13] = -150_000.0
    x_rot = mx.array(x_np)
    mx.eval(x_rot)

    for use_1acc in ("0", "1"):
        monkeypatch.setenv("COASTLINE_QWEN4_SMALLB_1ACC", use_1acc)
        y = cquant_gemm_small_b_soa(x_rot, soa, lut, alpha, m, n, bpw=bpw)
        mx.eval(y)
        y_np = np.asarray(y)
        assert np.all(np.isfinite(y_np)), f"Non-finite output with bpw={bpw}, 1acc={use_1acc}"


def test_hc_inject_fp32_mul_parity() -> None:
    """Verify `fp32_inject_mul=True` matches `bfloat16(h + sub * w)` in FP32 without BF16 mul round."""
    B = 4
    rng = np.random.default_rng(4700)
    # Engineer exact cancellation case: h=-1.0, sub=1+2^-7, w=1-2^-7 ->
    # sub*w = 1 - 2^-14; bf16(sub*w)=1.0 -> h+bf16(sub*w)=0.0,
    # whereas bf16(h + sub*w) = -2^-14 = -6.103515625e-5 (exact in BF16 & FP32!).
    h_np = rng.standard_normal((B, 8192)).astype(np.float32)
    sub_np = rng.standard_normal((B, 2048)).astype(np.float32)
    w_np = rng.uniform(0.5, 1.5, size=(B, 4)).astype(np.float32)
    h_np[0, 0] = -1.0
    sub_np[0, 0] = 1.0078125  # 1 + 2^-7
    w_np[0, 0] = 0.9921875    # 1 - 2^-7

    hyper_in = mx.array(h_np, dtype=mx.bfloat16)
    sub_out = mx.array(sub_np, dtype=mx.bfloat16)
    inj_w = mx.array(w_np, dtype=mx.bfloat16)
    norm_w = mx.ones((8192,), dtype=mx.bfloat16)
    signs_8192 = get_qwen4_basis(8192, BACKBONE_RIGHT_SEED).signs
    mx.eval(hyper_in, sub_out, inj_w, norm_w, signs_8192)

    ref_h = (
        hyper_in.reshape(B, 4, 2048).astype(mx.float32)
        + sub_out.reshape(B, 1, 2048).astype(mx.float32)
        * inj_w.reshape(B, 4, 1).astype(mx.float32)
    ).astype(mx.bfloat16).reshape(B, 8192)

    got_res_fp32 = fused_hc_residual_inject_8192_small_b(
        hyper_in, sub_out, inj_w, fp32_inject_mul=True
    )
    got_res_legacy = fused_hc_residual_inject_8192_small_b(
        hyper_in, sub_out, inj_w, fp32_inject_mul=False
    )
    got_pro_h, _, _, _ = fused_hc_prologue_8192_small_b(
        hyper_in,
        norm_w,
        signs_8192,
        1e-6,
        pending_branch=sub_out,
        pending_inj=inj_w,
        write_hyper=True,
        fp32_inject_mul=True,
    )
    zeros_b2 = mx.zeros((B, 2048), dtype=mx.bfloat16)
    zeros_i2 = mx.zeros((B, 4), dtype=mx.bfloat16)
    got_dbl_h, _, _ = fused_hc_double_inject_prologue_8192(
        hyper_in,
        sub_out,
        inj_w,
        zeros_b2,
        zeros_i2,
        norm_w,
        signs_8192,
        1e-6,
        fp32_inject_mul=True,
    )
    mx.eval(ref_h, got_res_fp32, got_res_legacy, got_pro_h, got_dbl_h)

    # Engineered element proves fp32_inject_mul skips intermediate BF16 mul round
    assert float(got_res_legacy[0, 0].item()) == 0.0
    assert float(got_res_fp32[0, 0].item()) == pytest.approx(-(2.0 ** -14), abs=0.0)
    assert float(got_pro_h[0, 0].item()) == pytest.approx(-(2.0 ** -14), abs=0.0)
    assert float(got_dbl_h[0, 0].item()) == pytest.approx(-(2.0 ** -14), abs=0.0)

    # All three HC kernels must match each other bit-for-bit and match FP32 ref tightly
    np.testing.assert_array_equal(
        np.asarray(got_res_fp32.view(mx.uint16)), np.asarray(got_pro_h.view(mx.uint16))
    )
    np.testing.assert_array_equal(
        np.asarray(got_res_fp32.view(mx.uint16)), np.asarray(got_dbl_h.view(mx.uint16))
    )
    assert _rel_l2(got_res_fp32, ref_h) < 1e-4

    # Also verify qwen4_moe_smallb_combine_invbasis_hcinject(..., fp32_inject_mul=True)
    b2048_l = get_qwen4_basis(2048, BACKBONE_LEFT_SEED)
    b2048_r = get_qwen4_basis(2048, BACKBONE_RIGHT_SEED)
    d_out = mx.zeros((B * 8, 2048), dtype=mx.float32)
    tok_row_map = mx.arange(B * 8, dtype=mx.uint8)
    top_val = mx.zeros((B, 8), dtype=mx.float32)
    # Prepare sh_down_rot such that inv_Basis_2048(sh_down_rot * 1.0) == sub_out
    sh_down_rot = b2048_l.apply_last(sub_out.astype(mx.float32), out_dtype=mx.float32)
    # Note: Basis_2048 is its own inverse only when signs match; use combine_invbasis to get exact `sub_out`!
    s_gate = mx.ones((B, 1), dtype=mx.float32)
    sub_from_combine = qwen4_moe_smallb_combine_invbasis(
        d_out, tok_row_map, top_val, sh_down_rot, s_gate, b2048_l.signs, out_dtype=mx.bfloat16
    )
    got_comb_h = qwen4_moe_smallb_combine_invbasis_hcinject(
        d_out,
        tok_row_map,
        top_val,
        sh_down_rot,
        s_gate,
        b2048_l.signs,
        hyper_in,
        inj_w,
        fp32_inject_mul=True,
    )
    ref_comb_h = fused_hc_residual_inject_8192_small_b(
        hyper_in, sub_from_combine, inj_w, fp32_inject_mul=True
    )
    mx.eval(got_comb_h, ref_comb_h, b2048_r.signs)
    np.testing.assert_array_equal(
        np.asarray(got_comb_h.view(mx.uint16)), np.asarray(ref_comb_h.view(mx.uint16))
    )


# ==============================================================================
# 4. K1 Fused Greedy LM-Head Top-2 Argmax
# ==============================================================================


@pytest.mark.parametrize("L", [1, 4, 8, 12, 16])
@pytest.mark.parametrize(
    ("m", "valid_vocab"),
    [
        (1024, None),   # full vocab, multiple of 64
        (1024, 901),    # Qwen4-like mid-tile reserved tail (248077 / 248320 analog)
        (240, 229),     # odd m_tiles=15 (partial TG in both L<=8 and L=9..16!)
        (128, 65),      # single valid row in tile 1 (tests single-row tile_v2=-inf)
    ],
)
def test_cquant_lm_head_argmax_top2_soa_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
    L: int,
    m: int,
    valid_vocab: Optional[int],
) -> None:
    monkeypatch.setenv("COASTLINE_QWEN4_SMALLB_1ACC", "0")
    monkeypatch.setenv("COASTLINE_VERIFY_FP32_PARITY", "0")
    n = 512
    rng = np.random.default_rng(4800 + L * 53 + m + (valid_vocab or 0))
    soa, lut, alpha = _make_soa_matrix(rng, m, n, bpw=3.0, alpha_scale=0.05)

    # Plant huge row_alpha in reserved tokens [valid_vocab:m] to prove strict masking!
    if valid_vocab is not None and valid_vocab < m:
        alpha_np = np.asarray(alpha).copy()
        alpha_np[valid_vocab:] = np.float16(50.0)
        alpha = mx.array(alpha_np)

    x_rot = mx.array(rng.standard_normal((L, n)).astype(np.float16))
    mx.eval(x_rot, alpha)

    got_i1, got_v1, got_v2 = cquant_lm_head_argmax_top2_soa(
        x_rot, soa, lut, alpha, m, n, valid_vocab=valid_vocab, bpw=3.0
    )

    if L == 1:
        logits_ref = cquant_gemv_soa(
            x_rot, soa, lut, alpha, m, n, bpw=3.0, lut_mode="tg8k", split_k=1, num_sg=4
        )
    elif L <= 8:
        logits_ref = cquant_gemm_small_b_soa(
            x_rot, soa, lut, alpha, m, n, bpw=3.0, num_sg=4, split_k=1
        )
    else:
        logits_lo = cquant_gemm_small_b_soa(
            x_rot[:8], soa, lut, alpha, m, n, bpw=3.0, num_sg=4, split_k=1
        )
        logits_hi = cquant_gemm_small_b_soa(
            x_rot[8:], soa, lut, alpha, m, n, bpw=3.0, num_sg=4, split_k=1
        )
        logits_ref = mx.concatenate([logits_lo, logits_hi], axis=0)

    ref_i1, ref_v1, ref_v2 = parallel_argmax_top2(
        logits_ref, axis=-1, valid_vocab=valid_vocab
    )
    mx.eval(got_i1, got_v1, got_v2, ref_i1, ref_v1, ref_v2)

    assert got_i1.shape == (L,) and got_i1.dtype == mx.uint32
    assert got_v1.shape == (L,) and got_v1.dtype == mx.float32
    assert got_v2.shape == (L,) and got_v2.dtype == mx.float32
    if valid_vocab is not None:
        assert int(mx.max(got_i1).item()) < valid_vocab

    np.testing.assert_array_equal(np.asarray(got_i1), np.asarray(ref_i1))
    np.testing.assert_array_equal(np.asarray(got_v1), np.asarray(ref_v1))
    np.testing.assert_array_equal(np.asarray(got_v2), np.asarray(ref_v2))


def test_cquant_lm_head_argmax_top2_soa_tie_breaking() -> None:
    """Verify lowest-index tie-breaking when all logits are identical across L=1, 4, 12."""
    m, n = 256, 256
    soa = mx.zeros((m // 16, n // 256, 3, 32, 4), dtype=mx.uint32)
    lut = mx.ones((4096,), dtype=mx.float16)
    alpha = mx.ones((m,), dtype=mx.float16)
    for L in (1, 4, 12):
        x_rot = mx.ones((L, n), dtype=mx.float16)
        i1, v1, v2 = cquant_lm_head_argmax_top2_soa(
            x_rot, soa, lut, alpha, m, n, valid_vocab=240, bpw=3.0
        )
        mx.eval(i1, v1, v2)
        np.testing.assert_array_equal(np.asarray(i1), np.zeros((L,), dtype=np.uint32))
        np.testing.assert_array_equal(np.asarray(v1), np.asarray(v2))


# ==============================================================================
# 5. K7 Apple7 Small-B Dense Variants (1-Acc & Pure-FP32 Parity)
# ==============================================================================


@pytest.mark.parametrize("bpw", [2.0, 3.0])
@pytest.mark.parametrize("B", [2, 4, 8])
@pytest.mark.parametrize(
    ("m", "n", "split_k"),
    [
        (256, 2048, 8),   # HC_down tall-K Split-K=8
        (240, 512, 1),    # odd m_tiles=15
        (2048, 256, 1),   # HC_up tiny-K -> mt_per_pair=4
    ],
)
def test_cquant_gemm_small_b_1acc_parity(
    monkeypatch: pytest.MonkeyPatch,
    bpw: float,
    B: int,
    m: int,
    n: int,
    split_k: int,
) -> None:
    monkeypatch.setenv("COASTLINE_VERIFY_FP32_PARITY", "0")
    rng = np.random.default_rng(4900 + int(bpw * 10) + B * 17 + m + n)
    soa, lut, alpha = _make_soa_matrix(rng, m, n, bpw=bpw)
    x_rot = mx.array(rng.standard_normal((B, n)).astype(np.float16))
    mx.eval(x_rot)

    monkeypatch.setenv("COASTLINE_QWEN4_SMALLB_1ACC", "0")
    ref = cquant_gemm_small_b_soa(x_rot, soa, lut, alpha, m, n, bpw=bpw, split_k=split_k)
    monkeypatch.setenv("COASTLINE_QWEN4_SMALLB_1ACC", "1")
    got = cquant_gemm_small_b_soa(x_rot, soa, lut, alpha, m, n, bpw=bpw, split_k=split_k)
    mx.eval(ref, got)

    assert got.shape == ref.shape == (B, m)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


@pytest.mark.parametrize("bpw", [2.0, 3.0])
@pytest.mark.parametrize("B", [2, 3, 5, 8])
def test_cquant_gemm_small_b_fp32_parity_exact_vs_l1(
    monkeypatch: pytest.MonkeyPatch,
    bpw: float,
    B: int,
) -> None:
    """`COASTLINE_VERIFY_FP32_PARITY=1` must match `L=1` `cquant_gemv_soa(..., lut_mode='tg8k')` bit-for-bit."""
    rng = np.random.default_rng(5000 + int(bpw * 10) + B * 29)
    m, n = 256, 512
    soa, lut, alpha = _make_soa_matrix(rng, m, n, bpw=bpw)
    x_rot = mx.array(rng.standard_normal((B, n)).astype(np.float32))
    mx.eval(x_rot)

    monkeypatch.setenv("COASTLINE_VERIFY_FP32_PARITY", "1")
    monkeypatch.setenv("COASTLINE_QWEN4_SMALLB_1ACC", "0")
    got = cquant_gemm_small_b_soa(x_rot, soa, lut, alpha, m, n, bpw=bpw)

    ref_rows = [
        cquant_gemv_soa(x_rot[i : i + 1], soa, lut, alpha, m, n, bpw=bpw, lut_mode="tg8k", split_k=1)
        for i in range(B)
    ]
    ref = mx.concatenate(ref_rows, axis=0)
    mx.eval(got, ref)

    assert got.shape == (B, m)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


# ==============================================================================
# 6. K7 Wave-Balanced 128-TG Router & L <= 16 MoE Verify
# ==============================================================================


@pytest.mark.parametrize("B", [1, 4, 8, 12, 16])
@pytest.mark.parametrize("s_gate_dtype", [mx.float32, mx.bfloat16])
def test_wave_balanced_128tg_router_sgate_gemv(B: int, s_gate_dtype: mx.Dtype) -> None:
    n_experts, h_dim = 256, 2048
    rng = np.random.default_rng(5100 + B * 19 + (1 if s_gate_dtype == mx.float32 else 2))
    x = mx.array((rng.standard_normal((B, h_dim)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    router_w = mx.array((rng.standard_normal((n_experts, h_dim)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
    sg_w = mx.array((rng.standard_normal((1, h_dim)) * 0.05).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x, router_w, sg_w)

    got_logits, got_sg = qwen4_moe_smallb_router_sgate_gemv(
        x, router_w, sg_w, s_gate_dtype=s_gate_dtype
    )
    ref_logits = mx.matmul(x.astype(mx.float32), router_w.astype(mx.float32).T)
    ref_sg = mx.sigmoid(mx.matmul(x.astype(mx.float32), sg_w.astype(mx.float32).T)).astype(s_gate_dtype)
    mx.eval(got_logits, got_sg, ref_logits, ref_sg)

    assert got_logits.shape == (B, n_experts) and got_logits.dtype == mx.float32
    assert got_sg.shape == (B, 1) and got_sg.dtype == s_gate_dtype
    assert _max_and_mean_abs(got_logits, ref_logits)[0] < 1e-4
    sg_tol = 1e-5 if s_gate_dtype == mx.float32 else 5e-3
    assert _max_and_mean_abs(got_sg, ref_sg)[0] < sg_tol


@pytest.mark.parametrize("B", [1, 8, 12, 16])
@pytest.mark.parametrize("norm_topk_prob", [True, False])
def test_moe_smallb_route_and_bucket_l16(B: int, norm_topk_prob: bool) -> None:
    rng = np.random.default_rng(5200 + B * 23 + int(norm_topk_prob))
    logits_np = (rng.standard_normal((B, 256)) * 1.5).astype(np.float32)
    # Plant tied logits on the last token to exercise deterministic lowest-index tie-breaking
    logits_np[-1, 10] = 9.0
    logits_np[-1, 50] = 9.0
    logits_np[-1, 200] = 9.0
    logits = mx.array(logits_np)
    mx.eval(logits)

    ref_idx, ref_val = _ref_softmax_topk_sorted(logits_np, top_k=8, norm_topk_prob=norm_topk_prob)
    top_val, n_active_buf, slot_e, slot_off, slot_cnt, sorted_tok, tok_row_map = (
        qwen4_moe_smallb_route_and_bucket(logits, norm_topk_prob=norm_topk_prob)
    )
    mx.eval(top_val, n_active_buf, slot_e, slot_off, slot_cnt, sorted_tok, tok_row_map)

    assert top_val.shape == (B, 8) and top_val.dtype == mx.float32
    np.testing.assert_allclose(np.asarray(top_val), ref_val, rtol=1e-5, atol=1e-6)

    n_active = int(n_active_buf[0].item())
    se = np.asarray(slot_e)[:n_active]
    so = np.asarray(slot_off)[:n_active]
    sc = np.asarray(slot_cnt)[:n_active]
    st = np.asarray(sorted_tok)
    trm = np.asarray(tok_row_map)

    assert n_active == len(np.unique(ref_idx))
    assert np.all(np.diff(se.astype(np.int32)) > 0), "Active expert slots must be strictly sorted"
    assert int(np.sum(sc)) == B * 8
    assert sorted(trm.tolist()) == list(range(B * 8))

    # Reconstruct (tok, expert) pairs from buckets and verify exact match against ref_idx
    row_to_expert = np.empty(B * 8, dtype=np.int32)
    for s in range(n_active):
        row_to_expert[so[s] : so[s] + sc[s]] = se[s]
    for tok in range(B):
        for k in range(8):
            r = int(trm[tok * 8 + k])
            assert int(st[r]) == tok
            assert int(row_to_expert[r]) == int(ref_idx[tok, k])


@pytest.mark.parametrize("B", [1, 8, 16])
@pytest.mark.parametrize("use_4row", [False, True])
def test_cquant_moe_small_b_gpu_soa_l16(
    monkeypatch: pytest.MonkeyPatch,
    B: int,
    use_4row: bool,
) -> None:
    monkeypatch.setenv("COASTLINE_QWEN4_VERIFY_MOE_4ROW", "1" if use_4row else "0")
    h_dim, inter_dim = 512, 512
    rng = np.random.default_rng(5300 + B * 37 + int(use_4row))
    (g_soa, g_luts, g_alp, g_cid), (u_soa, u_luts, u_alp, u_cid), (d_soa, d_luts, d_alp, d_cid) = (
        _make_moe_experts(rng, num_experts=256, h_dim=h_dim, inter_dim=inter_dim, num_clusters=4)
    )
    x_rot_h = mx.array((rng.standard_normal((B, h_dim)) * 0.5).astype(np.float16))
    # Force high co-routing across a subset of experts so 1/2/3/4+ tokens per expert are all hit!
    logits_np = (rng.standard_normal((B, 256)) * 0.5).astype(np.float32)
    logits_np[:, :12] += 4.0
    logits = mx.array(logits_np)
    b512_l = get_qwen4_basis(inter_dim, BACKBONE_LEFT_SEED)
    b512_r = get_qwen4_basis(inter_dim, BACKBONE_RIGHT_SEED)
    mx.eval(x_rot_h, logits, b512_l.signs, b512_r.signs)

    top_val, n_active_buf, slot_e, slot_off, slot_cnt, sorted_tok, tok_row_map = (
        qwen4_moe_smallb_route_and_bucket(logits, norm_topk_prob=True)
    )
    ref_idx_np, ref_val_np = _ref_softmax_topk_sorted(logits_np, top_k=8, norm_topk_prob=True)
    top_idx = mx.array(ref_idx_np, dtype=mx.int32)
    buckets = (n_active_buf, slot_e, slot_off, slot_cnt, sorted_tok, tok_row_map)

    got_standalone = cquant_moe_small_b_gpu_soa(
        x_rot_h,
        top_idx,
        top_val,
        b512_l.signs,
        b512_r.signs,
        g_soa, g_luts, g_alp, g_cid,
        u_soa, u_luts, u_alp, u_cid,
        d_soa, d_luts, d_alp, d_cid,
    )
    got_d_out = cquant_moe_small_b_gpu_soa(
        x_rot_h,
        None,
        top_val,
        b512_l.signs,
        b512_r.signs,
        g_soa, g_luts, g_alp, g_cid,
        u_soa, u_luts, u_alp, u_cid,
        d_soa, d_luts, d_alp, d_cid,
        buckets=buckets,
        return_d_out=True,
    )
    k_red = _get_moe_smallb_reduce_kernel()
    got_from_buckets = k_red(
        inputs=[got_d_out, tok_row_map, top_val.reshape(B * 8)],
        grid=(h_dim, B, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(B, h_dim)],
        output_dtypes=[mx.float32],
    )[0]
    mx.eval(got_standalone, got_d_out, got_from_buckets)

    # Standalone bucketing and fused route+bucket must produce bit-identical MoE outputs!
    np.testing.assert_array_equal(np.asarray(got_standalone), np.asarray(got_from_buckets))

    # Compare against exact dense unpacked reference per active expert
    active_experts = sorted(set(ref_idx_np.reshape(-1).tolist()))
    g_dense = {}
    u_dense = {}
    d_dense = {}
    for e in active_experts:
        ge = unpack_soa_to_dense_mlx(g_soa[e], g_luts[int(g_cid[e].item())], inter_dim, h_dim, 2.0, mx.float32)
        ue = unpack_soa_to_dense_mlx(u_soa[e], u_luts[int(u_cid[e].item())], inter_dim, h_dim, 2.0, mx.float32)
        de = unpack_soa_to_dense_mlx(d_soa[e], d_luts[int(d_cid[e].item())], h_dim, inter_dim, 3.0, mx.float32)
        g_dense[e] = ge * g_alp[e].astype(mx.float32)[:, None]
        u_dense[e] = ue * u_alp[e].astype(mx.float32)[:, None]
        d_dense[e] = de * d_alp[e].astype(mx.float32)[:, None]

    x_f32 = x_rot_h.astype(mx.float32)
    ref_rows = []
    for tok in range(B):
        acc = mx.zeros((h_dim,), dtype=mx.float32)
        for k in range(8):
            e = int(ref_idx_np[tok, k])
            w = float(ref_val_np[tok, k])
            gr = mx.matmul(x_f32[tok : tok + 1], g_dense[e].T)
            ur = mx.matmul(x_f32[tok : tok + 1], u_dense[e].T)
            mr = fused_moe_rht512_swiglu_rht512(gr, ur, b512_l.signs, b512_r.signs, out_dtype=mx.float16)
            dr = mx.matmul(mr.astype(mx.float32), d_dense[e].T)[0]
            acc = acc + dr * w
        ref_rows.append(acc)
    ref = mx.stack(ref_rows, axis=0)
    mx.eval(ref)

    assert _rel_l2(got_standalone, ref) < 5e-4


@pytest.mark.parametrize("B", [1, 8, 16])
def test_moe_smallb_combine_invbasis_l16(B: int) -> None:
    rng = np.random.default_rng(5400 + B * 41)
    p_rows = B * 8
    d_out = mx.array((rng.standard_normal((p_rows, 2048)) * 0.25).astype(np.float32))
    perm = rng.permutation(p_rows).astype(np.uint8)
    tok_row_map = mx.array(perm, dtype=mx.uint8)
    raw_w = rng.uniform(0.05, 1.0, size=(B, 8)).astype(np.float32)
    top_val = mx.array(raw_w / raw_w.sum(axis=-1, keepdims=True))
    sh_down_rot = mx.array((rng.standard_normal((B, 2048)) * 0.25).astype(np.float32))
    s_gate = mx.array(rng.uniform(0.1, 0.9, size=(B, 1)).astype(np.float32))
    hyper_in = mx.array((rng.standard_normal((1, B, 8192)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    inj_w = mx.array(rng.uniform(0.2, 1.8, size=(1, B, 4)).astype(np.float32), dtype=mx.bfloat16)
    b2048_l = get_qwen4_basis(2048, BACKBONE_LEFT_SEED)
    mx.eval(d_out, tok_row_map, top_val, sh_down_rot, s_gate, hyper_in, inj_w, b2048_l.signs)

    k_red = _get_moe_smallb_reduce_kernel()
    routed_ref = k_red(
        inputs=[d_out, tok_row_map, top_val.reshape(p_rows)],
        grid=(2048, B, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(B, 2048)],
        output_dtypes=[mx.float32],
    )[0]
    comb_rot_ref = routed_ref + sh_down_rot * s_gate
    sub_ref = b2048_l.apply_last_inv(comb_rot_ref, out_dtype=mx.bfloat16)
    hyper_ref = fused_hc_residual_inject_8192_small_b(
        hyper_in, sub_ref.reshape(1, B, 2048), inj_w, fp32_inject_mul=True
    )

    sub_got = qwen4_moe_smallb_combine_invbasis(
        d_out, tok_row_map, top_val, sh_down_rot, s_gate, b2048_l.signs, out_dtype=mx.bfloat16
    )
    hyper_got = qwen4_moe_smallb_combine_invbasis_hcinject(
        d_out,
        tok_row_map,
        top_val,
        sh_down_rot,
        s_gate,
        b2048_l.signs,
        hyper_in,
        inj_w,
        fp32_inject_mul=True,
    )
    mx.eval(sub_ref, hyper_ref, sub_got, hyper_got)

    assert sub_got.shape == (B, 2048) and sub_got.dtype == mx.bfloat16
    assert hyper_got.shape == (1, B, 8192) and hyper_got.dtype == mx.bfloat16
    assert _rel_l2(sub_got, sub_ref) < 2e-3
    assert _rel_l2(hyper_got, hyper_ref) < 1e-3
