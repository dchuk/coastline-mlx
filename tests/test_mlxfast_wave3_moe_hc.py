"""Synthetic unit tests for Track D (mlxfast-qwen4 Wave 1.5/1.7/2.1/3.2/3.3/5.1 MoE & HC kernels).

Covers:
  1. Env-flag helpers and validation for all Wave 1.5/2.1/3.2/3.3/5.1 flags
  2. `qwen4_moe_smallb_router_sgate_gemv` + `qwen4_moe_smallb_route_and_bucket` vs unfused
     MLX router + `qwen4_moe_smallb_bucket_256` across `B=2, 4, 8` (and `norm_topk_prob=True/False`)
  3. `qwen4_moe_smallb_combine_invbasis_hcinject` & `qwen4_moe_smallb_combine_invbasis` vs
     `reduce_k8 + sh_down*s_gate + inv_Basis_2048 + hc_residual_inject` across `B=2, 8` +
     end-to-end `cquant_moe_small_b_gpu_soa(..., buckets=..., return_d_out=True)` with interleaved Gate/Up
  4. `qwen4_moe_prefill_softmax_topk` (`eff_top_k=4, 6, 8`) & `qwen4_moe_prefill_counting_sort_tiles`
     vs `mx.argsort + prepare_perm + build_var_tiles` for `N_tok=16, 64, 512`
  5. `cquant_moe_prefill_mma_soa` with `CHAIN=1, 2, 4`, interleaved Gate/Up, `PREFETCH=0/1`,
     fused `sh_down_rot * s_gate`, counting sort vs unfused reference; plus `cquant_prefill_mma_soa`
     with `BAND=1, 2, 4`
  6. `cquant_gemm_small_b_soa` without `mx.pad` across `B=2, 3, 5, 7, 8` (2.00 & 3.00 bpw)
  7. `fused_hc_prologue_8192_small_b` (`write_hyper=False/True`), `fused_hc_double_inject_prologue_8192`,
     `mid`, `epilogue`, `residual_inject` at prefill `N_tok=32, 128` vs unfused `Qwen4GatedResidual`
  8. `split_v2` `EARLY_RANKS` parity vs fallback indexed MoE on `B=1, T=1`
  9. `qwen4_slc_touch` smoke parity (doesn't corrupt `dep_anchor`, with and without `start_anchor`)
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from coastline_mlx.kernels.transforms import BACKBONE_LEFT_SEED, BACKBONE_RIGHT_SEED
from coastline_mlx.qwen4.basis import fused_moe_rht512_swiglu_rht512, get_qwen4_basis
from coastline_mlx.qwen4.decode import repack_lane_soa_mlx, unpack_soa_to_dense_mlx
from coastline_mlx.qwen4.gemv import (
    _get_moe_smallb_bucket_kernel,
    _get_moe_smallb_reduce_kernel,
    cquant_gemm_small_b_soa,
    cquant_gemv_soa,
    cquant_moe_indexed_down_2d_soa,
    cquant_moe_indexed_gate_up_soa,
    cquant_moe_small_b_gpu_soa,
    fused_hc_double_inject_prologue_8192,
    fused_hc_epilogue_rht8192_mix_small_b,
    fused_hc_mid_rht256_silu_rht256_small_b,
    fused_hc_prologue_8192_small_b,
    fused_hc_residual_inject_8192_small_b,
    fused_moe_router_topk8,
    qwen4_hc_prefill_fused_enabled,
)
from coastline_mlx.qwen4.megakernel import (
    _get_moe_v2_k0_router_basis,
    _get_moe_v2_k1_top8_gate_up,
    fused_inv_basis2048_hc_inject,
    moe_9slot_split_v2,
)
from coastline_mlx.qwen4.model import (
    CoastlineQwen4Config,
    Qwen4GatedResidual,
    Qwen4QuantLinear,
)
from coastline_mlx.qwen4.moe_opt_kernels import (
    qwen4_moe_prefill_counting_sort_tiles,
    qwen4_moe_prefill_softmax_topk,
    qwen4_moe_smallb_combine_invbasis,
    qwen4_moe_smallb_combine_invbasis_hcinject,
    qwen4_moe_smallb_route_and_bucket,
    qwen4_moe_smallb_router_sgate_gemv,
    qwen4_prefill_count_sort_enabled,
    qwen4_prefill_fast_route_enabled,
    qwen4_slc_touch,
    qwen4_slc_warm_enabled,
    qwen4_verify_moe_fused_combine_enabled,
    qwen4_verify_moe_fused_route_enabled,
)
from coastline_mlx.qwen4.prefill_mma import (
    cquant_moe_prefill_build_var_tiles,
    cquant_moe_prefill_mma_soa,
    cquant_moe_prefill_prepare_perm,
    cquant_moe_prefill_weighted_reduce,
    cquant_prefill_mma_soa,
    qwen4_moe_mma_prefetch_enabled,
    resolve_qwen4_dense_mma_band,
    resolve_qwen4_moe_mma_chain,
)


# ==============================================================================
# Shared Synthetic Helpers
# ==============================================================================


def _make_soa_matrix(
    rng: np.random.Generator,
    m: int,
    n: int,
    bpw: float,
    alpha_scale: float = 0.02,
):
    n_seq = (m // 16) * (n // 16)
    bpb = int(round(bpw * 32))
    packed = mx.array(rng.integers(0, 256, size=(n_seq, bpb), dtype=np.uint8))
    soa = repack_lane_soa_mlx(packed, m, n, bpw)
    lut = mx.array(rng.standard_normal(4096).astype(np.float16))
    alpha = mx.array((alpha_scale * (0.5 + np.abs(rng.standard_normal(m)))).astype(np.float16))
    mx.eval(soa, lut, alpha)
    return soa, lut, alpha


def _make_soa_linear(
    rng: np.random.Generator,
    m: int,
    n: int,
    bpw: float = 3.0,
    alpha_scale: float = 0.02,
) -> Qwen4QuantLinear:
    n_seq = (m // 16) * (n // 16)
    bpb = int(round(bpw * 32))
    packed = mx.array(rng.integers(0, 256, size=(n_seq, bpb), dtype=np.uint8))
    lut = mx.array(rng.standard_normal(4096).astype(np.float16))
    alpha = mx.array((alpha_scale * (0.5 + np.abs(rng.standard_normal(m)))).astype(np.float16))
    lin = Qwen4QuantLinear(
        m=m,
        n=n,
        bpw=bpw,
        packed=packed,
        row_alpha=alpha,
        lut=lut,
        basis_left=get_qwen4_basis(m, BACKBONE_LEFT_SEED),
        basis_right=get_qwen4_basis(n, BACKBONE_RIGHT_SEED),
        use_soa=True,
    )
    mx.eval(lin.soa, lin.lut, lin.row_alpha)
    return lin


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
):
    """Exact NumPy FP32 softmax + top-K in descending order with lowest-index tie-breaking."""
    shifted = logits_f32 - np.max(logits_f32, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=-1, keepdims=True)
    n_tok, n_exp = probs.shape
    out_idx = np.empty((n_tok, top_k), dtype=np.int32)
    out_val = np.empty((n_tok, top_k), dtype=np.float32)
    for b in range(n_tok):
        # Stable sort by (-prob, index) gives descending probability, lowest index on tie.
        order = np.lexsort((np.arange(n_exp), -probs[b]))[:top_k]
        vals = probs[b, order].astype(np.float32)
        if norm_topk_prob:
            vals = vals / np.sum(vals)
        out_idx[b] = order.astype(np.int32)
        out_val[b] = vals
    return out_idx, out_val


# ==============================================================================
# 1. Env Flag Resolution & Validation
# ==============================================================================


def test_wave3_env_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify defaults, overrides, and strict validation for Track D env flags."""
    for name in (
        "COASTLINE_QWEN4_VERIFY_MOE_FUSED_ROUTE",
        "COASTLINE_QWEN4_VERIFY_MOE_FUSED_COMBINE",
        "COASTLINE_QWEN4_PREFILL_FAST_ROUTE",
        "COASTLINE_QWEN4_PREFILL_COUNT_SORT",
        "COASTLINE_QWEN4_SLC_WARM",
        "COASTLINE_QWEN4_HC_PREFILL_FUSED",
        "COASTLINE_QWEN4_MOE_MMA_CHAIN",
        "COASTLINE_QWEN4_MOE_MMA_PREFETCH",
        "COASTLINE_QWEN4_DENSE_MMA_BAND",
    ):
        monkeypatch.delenv(name, raising=False)

    assert qwen4_verify_moe_fused_route_enabled() is True
    assert qwen4_verify_moe_fused_combine_enabled() is True
    assert qwen4_prefill_fast_route_enabled() is True
    assert qwen4_prefill_count_sort_enabled() is True
    assert qwen4_hc_prefill_fused_enabled() is True
    assert qwen4_slc_warm_enabled() is False
    assert qwen4_moe_mma_prefetch_enabled() is False
    assert resolve_qwen4_moe_mma_chain("dn") == 2
    assert resolve_qwen4_moe_mma_chain("gu") == 1
    assert resolve_qwen4_dense_mma_band() == 1

    monkeypatch.setenv("COASTLINE_QWEN4_VERIFY_MOE_FUSED_ROUTE", "0")
    monkeypatch.setenv("COASTLINE_QWEN4_SLC_WARM", "1")
    monkeypatch.setenv("COASTLINE_QWEN4_MOE_MMA_CHAIN", "4")
    monkeypatch.setenv("COASTLINE_QWEN4_MOE_MMA_PREFETCH", "1")
    monkeypatch.setenv("COASTLINE_QWEN4_DENSE_MMA_BAND", "2")
    assert qwen4_verify_moe_fused_route_enabled() is False
    assert qwen4_slc_warm_enabled() is True
    assert resolve_qwen4_moe_mma_chain("dn") == 4
    assert resolve_qwen4_moe_mma_chain("gu") == 4
    assert qwen4_moe_mma_prefetch_enabled() is True
    assert resolve_qwen4_dense_mma_band() == 2

    monkeypatch.setenv("COASTLINE_QWEN4_MOE_MMA_CHAIN", "3")
    with pytest.raises(ValueError):
        resolve_qwen4_moe_mma_chain("dn")
    monkeypatch.setenv("COASTLINE_QWEN4_DENSE_MMA_BAND", "8")
    with pytest.raises(ValueError):
        resolve_qwen4_dense_mma_band()


# ==============================================================================
# 2. Wave 2.1: Small-B Router+SGate GEMV & Fused Route+Bucket Parity
# ==============================================================================


@pytest.mark.parametrize("batch_b", [2, 4, 8])
@pytest.mark.parametrize("norm_topk_prob", [True, False])
def test_smallb_router_sgate_and_route_bucket_parity(
    batch_b: int,
    norm_topk_prob: bool,
) -> None:
    """`qwen4_moe_smallb_router_sgate_gemv` + `qwen4_moe_smallb_route_and_bucket` match unfused MLX."""
    rng = np.random.default_rng(1010 + batch_b * 10 + int(norm_topk_prob))
    h_dim = 2048
    n_exp = 256
    x_flat = mx.array((0.3 * rng.standard_normal((batch_b, h_dim))).astype(np.float32)).astype(mx.bfloat16)
    router_w = mx.array((0.05 * rng.standard_normal((n_exp, h_dim))).astype(np.float32)).astype(mx.bfloat16)
    shared_gate_w = mx.array((0.05 * rng.standard_normal((1, h_dim))).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(x_flat, router_w, shared_gate_w)

    # 1. Fused weight-stationary BF16 GEMV for router_w + shared_gate_w
    got_logits, got_sgate = qwen4_moe_smallb_router_sgate_gemv(x_flat, router_w, shared_gate_w)
    ref_logits = mx.matmul(x_flat.astype(mx.float32), router_w.astype(mx.float32).T)
    ref_sgate = mx.sigmoid(mx.matmul(x_flat.astype(mx.float32), shared_gate_w.astype(mx.float32).T))
    mx.eval(got_logits, got_sgate, ref_logits, ref_sgate)

    assert got_logits.shape == (batch_b, n_exp) and got_logits.dtype == mx.float32
    assert got_sgate.shape == (batch_b, 1) and got_sgate.dtype == mx.float32
    np.testing.assert_allclose(np.asarray(got_logits), np.asarray(ref_logits), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(got_sgate), np.asarray(ref_sgate), rtol=1e-4, atol=1e-4)

    # 2. Fused 1-TG softmax + top-8 + bucket vs reference softmax + top-8 + bucket_256
    got_tv, got_nact, got_se, got_soff, got_scnt, got_stok, got_tmap = qwen4_moe_smallb_route_and_bucket(
        got_logits, norm_topk_prob=norm_topk_prob
    )

    ref_idx_np, ref_val_np = _ref_softmax_topk_sorted(np.asarray(got_logits), 8, norm_topk_prob)
    ref_idx = mx.array(ref_idx_np, dtype=mx.int32)
    kb = _get_moe_smallb_bucket_kernel()
    p_rows = batch_b * 8
    ref_nact, ref_se, ref_soff, ref_scnt, ref_stok, ref_tmap = kb(
        inputs=[ref_idx],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1,), (p_rows,), (p_rows,), (p_rows,), (p_rows,), (p_rows,)],
        output_dtypes=[mx.uint32, mx.uint16, mx.uint16, mx.uint16, mx.uint8, mx.uint8],
    )
    mx.eval(
        got_tv, got_nact, got_se, got_soff, got_scnt, got_stok, got_tmap,
        ref_nact, ref_se, ref_soff, ref_scnt, ref_stok, ref_tmap,
    )

    n_act = int(got_nact[0].item())
    assert n_act == int(ref_nact[0].item())
    assert 8 <= n_act <= p_rows
    np.testing.assert_allclose(np.asarray(got_tv), ref_val_np, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(got_se)[:n_act], np.asarray(ref_se)[:n_act])
    np.testing.assert_array_equal(np.asarray(got_soff)[:n_act], np.asarray(ref_soff)[:n_act])
    np.testing.assert_array_equal(np.asarray(got_scnt)[:n_act], np.asarray(ref_scnt)[:n_act])
    np.testing.assert_array_equal(np.asarray(got_stok), np.asarray(ref_stok))
    np.testing.assert_array_equal(np.asarray(got_tmap), np.asarray(ref_tmap))

    # 3. Deterministic lowest-index tie-breaking check on equal logits
    if norm_topk_prob and batch_b == 2:
        tied = mx.zeros((2, 256), dtype=mx.float32)
        t_tv, t_nact, t_se, _t_soff, t_scnt, _t_stok, _t_tmap = qwen4_moe_smallb_route_and_bucket(
            tied, norm_topk_prob=True
        )
        mx.eval(t_tv, t_nact, t_se, t_scnt)
        assert int(t_nact[0].item()) == 8
        np.testing.assert_array_equal(np.asarray(t_se)[:8], np.arange(8, dtype=np.uint16))
        np.testing.assert_array_equal(np.asarray(t_scnt)[:8], np.full(8, 2, dtype=np.uint16))
        np.testing.assert_allclose(np.asarray(t_tv), np.full((2, 8), 0.125, dtype=np.float32), atol=1e-6)


# ==============================================================================
# 3. Wave 2.1: Fused Small-B Combine + inv_Basis_2048 + HC Inject & End-to-End MoE
# ==============================================================================


@pytest.mark.parametrize("batch_b", [2, 8])
def test_smallb_combine_invbasis_hcinject_parity(batch_b: int) -> None:
    """`qwen4_moe_smallb_combine_invbasis_hcinject` matches unfused reduce_k8 + shared + inv_Basis_2048 + HC inject."""
    rng = np.random.default_rng(2020 + batch_b)
    h_dim = 2048
    p_rows = batch_b * 8

    # Construct valid routing & bucketing metadata
    logits = mx.array(rng.standard_normal((batch_b, 256)).astype(np.float32))
    top_val, n_act, slot_e, slot_off, slot_cnt, sorted_tok, tok_row_map = (
        qwen4_moe_smallb_route_and_bucket(logits, norm_topk_prob=True)
    )
    d_out = mx.array((0.25 * rng.standard_normal((p_rows, h_dim))).astype(np.float32))
    sh_down_rot = mx.array((0.25 * rng.standard_normal((batch_b, h_dim))).astype(np.float32))
    s_gate = mx.array(rng.uniform(0.1, 0.9, size=(batch_b, 1)).astype(np.float32))
    hyper_in = mx.array((0.5 * rng.standard_normal((1, batch_b, 4 * h_dim))).astype(np.float32)).astype(mx.bfloat16)
    inj_w = mx.array(rng.uniform(0.5, 1.5, size=(1, batch_b, 4)).astype(np.float32)).astype(mx.bfloat16)
    bh_l = get_qwen4_basis(h_dim, BACKBONE_LEFT_SEED)
    mx.eval(top_val, tok_row_map, d_out, sh_down_rot, s_gate, hyper_in, inj_w)

    # Fused combine + inv_Basis_2048 + HC inject
    got_hyper = qwen4_moe_smallb_combine_invbasis_hcinject(
        d_out, tok_row_map, top_val, sh_down_rot, s_gate, bh_l.signs, hyper_in, inj_w
    )
    got_sub = qwen4_moe_smallb_combine_invbasis(
        d_out, tok_row_map, top_val, sh_down_rot, s_gate, bh_l.signs, out_dtype=mx.bfloat16
    )

    # Reference: reduce_k8 + sh_down_rot * s_gate + inv_Basis_2048 + hc_residual_inject
    k_red = _get_moe_smallb_reduce_kernel()
    routed_rot = k_red(
        inputs=[d_out, tok_row_map, top_val.reshape(p_rows)],
        grid=(h_dim, batch_b, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(batch_b, h_dim)],
        output_dtypes=[mx.float32],
    )[0]
    comb_rot = routed_rot + sh_down_rot * s_gate
    ref_sub = bh_l.apply_last_inv(comb_rot, out_dtype=mx.bfloat16)
    ref_hyper = fused_hc_residual_inject_8192_small_b(hyper_in, ref_sub, inj_w)
    mx.eval(got_hyper, got_sub, ref_hyper, ref_sub)

    assert got_hyper.shape == (1, batch_b, 4 * h_dim) and got_hyper.dtype == mx.bfloat16
    assert got_sub.shape == (batch_b, h_dim) and got_sub.dtype == mx.bfloat16
    sub_diff = float(mx.max(mx.abs(got_sub.astype(mx.float32) - ref_sub.astype(mx.float32))).item())
    hyp_diff = float(mx.max(mx.abs(got_hyper.astype(mx.float32) - ref_hyper.astype(mx.float32))).item())
    assert sub_diff <= 1e-2, f"B={batch_b}: combine_invbasis max_diff={sub_diff:.6e}"
    assert hyp_diff <= 1e-2, f"B={batch_b}: combine_invbasis_hcinject max_diff={hyp_diff:.6e}"


def test_smallb_moe_prebucketed_and_interleaved_gu_parity() -> None:
    """`cquant_moe_small_b_gpu_soa` with precomputed `buckets=` & `return_d_out=True` matches legacy path bit-for-bit."""
    rng = np.random.default_rng(2099)
    batch_b, h_dim, inter_dim = 4, 512, 512
    mg, mu, md = _make_moe_experts(rng, num_experts=256, h_dim=h_dim, inter_dim=inter_dim)
    bi_l = get_qwen4_basis(inter_dim, BACKBONE_LEFT_SEED)
    bi_r = get_qwen4_basis(inter_dim, BACKBONE_RIGHT_SEED)

    x_rot_h = mx.array((0.3 * rng.standard_normal((batch_b, h_dim))).astype(np.float32)).astype(mx.float16)
    logits = mx.array(rng.standard_normal((batch_b, 256)).astype(np.float32))
    mx.eval(x_rot_h, logits)

    ref_idx_np, ref_val_np = _ref_softmax_topk_sorted(np.asarray(logits), 8, True)
    ref_out = cquant_moe_small_b_gpu_soa(
        x_rot_h,
        mx.array(ref_idx_np, dtype=mx.int32),
        mx.array(ref_val_np, dtype=mx.float32),
        bi_l.signs, bi_r.signs,
        *mg, *mu, *md,
    )

    top_val, n_act, slot_e, slot_off, slot_cnt, sorted_tok, tok_row_map = (
        qwen4_moe_smallb_route_and_bucket(logits, norm_topk_prob=True)
    )
    d_out = cquant_moe_small_b_gpu_soa(
        x_rot_h,
        None,
        top_val,
        bi_l.signs, bi_r.signs,
        *mg, *mu, *md,
        buckets=(n_act, slot_e, slot_off, slot_cnt, sorted_tok, tok_row_map),
        return_d_out=True,
    )
    k_red = _get_moe_smallb_reduce_kernel()
    got_out = k_red(
        inputs=[d_out, tok_row_map, top_val.reshape(batch_b * 8)],
        grid=(h_dim, batch_b, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(batch_b, h_dim)],
        output_dtypes=[mx.float32],
    )[0]
    mx.eval(ref_out, got_out)
    np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=1e-5, atol=1e-6)


# ==============================================================================
# 4. Wave 3.2: Prefill 1-SG Softmax+TopK & 1-TG Counting Sort + Var-Tiles
# ==============================================================================


@pytest.mark.parametrize("eff_top_k", [4, 6, 8])
@pytest.mark.parametrize("n_tok", [16, 64, 512])
def test_prefill_softmax_topk_and_counting_sort_parity(eff_top_k: int, n_tok: int) -> None:
    """`qwen4_moe_prefill_softmax_topk` + `qwen4_moe_prefill_counting_sort_tiles` match reference bit-for-bit."""
    rng = np.random.default_rng(3030 + eff_top_k * 100 + n_tok)
    logits = mx.array((0.8 * rng.standard_normal((n_tok, 256))).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(logits)

    got_idx, got_val = qwen4_moe_prefill_softmax_topk(logits, top_k=eff_top_k, norm_topk_prob=True)
    mx.eval(got_idx, got_val)
    assert got_idx.shape == (n_tok, eff_top_k) and got_idx.dtype == mx.int32
    assert got_val.shape == (n_tok, eff_top_k) and got_val.dtype == mx.float32

    ref_idx_np, ref_val_np = _ref_softmax_topk_sorted(
        np.asarray(logits.astype(mx.float32)), eff_top_k, True
    )
    np.testing.assert_array_equal(np.asarray(got_idx), ref_idx_np)
    np.testing.assert_allclose(np.asarray(got_val), ref_val_np, rtol=1e-5, atol=1e-6)

    # Compare 1-TG counting sort + var-tile builder against mx.argsort + prepare_perm + build_var_tiles
    c_stok, c_inv, c_ntiles, c_te, c_toff, c_tlen, c_maxt = qwen4_moe_prefill_counting_sort_tiles(
        got_idx, num_experts=256
    )

    flat_e = got_idx.reshape(-1)
    order = mx.argsort(flat_e)
    r_se, r_stok, r_inv = cquant_moe_prefill_prepare_perm(flat_e, order, eff_top_k)
    r_ntiles, r_te, r_toff, r_tlen, r_maxt = cquant_moe_prefill_build_var_tiles(r_se, 256)
    mx.eval(c_stok, c_inv, c_ntiles, c_te, c_toff, c_tlen, r_stok, r_inv, r_ntiles, r_te, r_toff, r_tlen)

    assert c_maxt == r_maxt
    np.testing.assert_array_equal(np.asarray(c_ntiles), np.asarray(r_ntiles))
    n_tot = int(c_ntiles[0].item()) + int(c_ntiles[1].item())
    np.testing.assert_array_equal(np.asarray(c_te)[:n_tot], np.asarray(r_te)[:n_tot])
    np.testing.assert_array_equal(np.asarray(c_toff)[:n_tot], np.asarray(r_toff)[:n_tot])
    np.testing.assert_array_equal(np.asarray(c_tlen)[:n_tot], np.asarray(r_tlen)[:n_tot])
    np.testing.assert_array_equal(np.asarray(c_stok), np.asarray(r_stok))
    np.testing.assert_array_equal(np.asarray(c_inv), np.asarray(r_inv))


# ==============================================================================
# 5. Wave 3.2 & 3.3: MoE Prefill MMA (CHAIN, Interleaved GU, Prefetch, Shared Fuse, CountSort) & Dense BAND
# ==============================================================================


@pytest.mark.parametrize("n_tok", [19, 128])
def test_prefill_moe_mma_chain_prefetch_shared_countsort_parity(
    monkeypatch: pytest.MonkeyPatch,
    n_tok: int,
) -> None:
    """`cquant_moe_prefill_mma_soa` is 0.0 bit-identical across CHAIN=1/2/4, PREFETCH=0/1, COUNT_SORT=0/1, and matches fused shared combine."""
    rng = np.random.default_rng(4040 + n_tok)
    h_dim, inter_dim = 512, 512
    # Use `m_dn = 320` (5 column blocks, non-multiple of CHAIN=2 and 4) for n_tok=19
    # to exercise the `n_blk >= n_blocks_total` bounds check, and 512 (8 blocks) for n_tok=128.
    m_dn = 320 if n_tok == 19 else 512
    mg, mu, _ = _make_moe_experts(rng, num_experts=256, h_dim=h_dim, inter_dim=inter_dim)
    n_seq_d = (m_dn // 16) * (inter_dim // 16)
    pk_d = mx.array(rng.integers(0, 256, size=(256, n_seq_d, 96), dtype=np.uint8))
    md = (
        repack_lane_soa_mlx(pk_d, m_dn, inter_dim, 3.0),
        mx.array(rng.standard_normal((4, 4096)).astype(np.float16)),
        mx.array((0.02 * (0.5 + np.abs(rng.standard_normal((256, m_dn))))).astype(np.float16)),
        mx.array(rng.integers(0, 4, size=(256,), dtype=np.uint8)),
    )
    mx.eval(*md)
    bi_l = get_qwen4_basis(inter_dim, BACKBONE_LEFT_SEED)
    bi_r = get_qwen4_basis(inter_dim, BACKBONE_RIGHT_SEED)

    x_rot = mx.array((0.25 * rng.standard_normal((n_tok, h_dim))).astype(np.float32)).astype(mx.float16)
    logits = mx.array(rng.standard_normal((n_tok, 256)).astype(np.float32)).astype(mx.bfloat16)
    top_idx, top_val = qwen4_moe_prefill_softmax_topk(logits, top_k=8, norm_topk_prob=True)
    sh_down_rot = mx.array((0.25 * rng.standard_normal((n_tok, m_dn))).astype(np.float32))
    s_gate = mx.array(rng.uniform(0.1, 0.9, size=(n_tok, 1)).astype(np.float32))
    mx.eval(x_rot, top_idx, top_val, sh_down_rot, s_gate)

    monkeypatch.setenv("COASTLINE_QWEN4_MOE_VAR_TILES", "1")

    # Baseline: COUNT_SORT=0, CHAIN=1, PREFETCH=0, unfused shared combine
    monkeypatch.setenv("COASTLINE_QWEN4_PREFILL_COUNT_SORT", "0")
    monkeypatch.setenv("COASTLINE_QWEN4_MOE_MMA_CHAIN", "1")
    monkeypatch.setenv("COASTLINE_QWEN4_MOE_MMA_PREFETCH", "0")
    base_routed = cquant_moe_prefill_mma_soa(
        x_rot, top_idx, top_val, bi_l.signs, bi_r.signs, *mg, *mu, *md
    )
    base_comb = base_routed + sh_down_rot * s_gate
    mx.eval(base_routed, base_comb)
    base_np = np.asarray(base_routed)
    base_comb_np = np.asarray(base_comb)

    for chain in (1, 2, 4):
        for prefetch in (0, 1):
            monkeypatch.setenv("COASTLINE_QWEN4_PREFILL_COUNT_SORT", "1")
            monkeypatch.setenv("COASTLINE_QWEN4_MOE_MMA_CHAIN", str(chain))
            monkeypatch.setenv("COASTLINE_QWEN4_MOE_MMA_PREFETCH", str(prefetch))
            got_routed = cquant_moe_prefill_mma_soa(
                x_rot, top_idx, top_val, bi_l.signs, bi_r.signs, *mg, *mu, *md
            )
            got_comb = cquant_moe_prefill_mma_soa(
                x_rot, top_idx, top_val, bi_l.signs, bi_r.signs, *mg, *mu, *md,
                sh_down_rot=sh_down_rot, s_gate=s_gate,
            )
            mx.eval(got_routed, got_comb)
            np.testing.assert_array_equal(
                np.asarray(got_routed),
                base_np,
                err_msg=f"n_tok={n_tok} chain={chain} prefetch={prefetch} routed mismatch",
            )
            np.testing.assert_allclose(
                np.asarray(got_comb),
                base_comb_np,
                rtol=1e-6,
                atol=1e-6,
                err_msg=f"n_tok={n_tok} chain={chain} prefetch={prefetch} fused shared combine mismatch",
            )


@pytest.mark.parametrize("bpw", [2.0, 3.0])
@pytest.mark.parametrize("tile_mode", ["64x64", "32x32"])
def test_dense_prefill_mma_band_swizzle_bit_exact(bpw: float, tile_mode: str) -> None:
    """`cquant_prefill_mma_soa` `BAND=2, 4` grid swizzling is 0.0 bit-identical to `BAND=1`."""
    rng = np.random.default_rng(4500 + int(bpw * 10) + (0 if tile_mode == "64x64" else 1))
    b, m, n = 96, 320, 512
    soa, lut, alpha = _make_soa_matrix(rng, m, n, bpw)
    x = mx.array((0.25 * rng.standard_normal((b, n))).astype(np.float32)).astype(mx.float16)
    mx.eval(x)

    y1 = cquant_prefill_mma_soa(x, soa, lut, alpha, m, n, bpw, tile_mode=tile_mode, band=1)
    y2 = cquant_prefill_mma_soa(x, soa, lut, alpha, m, n, bpw, tile_mode=tile_mode, band=2)
    y4 = cquant_prefill_mma_soa(x, soa, lut, alpha, m, n, bpw, tile_mode=tile_mode, band=4)
    mx.eval(y1, y2, y4)
    np.testing.assert_array_equal(np.asarray(y2), np.asarray(y1))
    np.testing.assert_array_equal(np.asarray(y4), np.asarray(y1))


# ==============================================================================
# 6. Wave 2.1: `cquant_gemm_small_b_soa` Without `mx.pad` Across B=2, 3, 5, 7, 8
# ==============================================================================


@pytest.mark.parametrize("batch_b", [2, 3, 5, 7, 8])
@pytest.mark.parametrize("bpw", [2.0, 3.0])
def test_cquant_gemm_small_b_soa_no_pad_parity(batch_b: int, bpw: float) -> None:
    """`cquant_gemm_small_b_soa` matches dense unpacked FP16 matmul across `B=2, 3, 5, 7, 8` with zero `mx.pad`."""
    rng = np.random.default_rng(5050 + batch_b * 10 + int(bpw))
    m, n = 256, 512
    soa, lut, alpha = _make_soa_matrix(rng, m, n, bpw)
    x = mx.array((0.3 * rng.standard_normal((1, batch_b, n))).astype(np.float32)).astype(mx.float16)
    mx.eval(x)

    got = cquant_gemm_small_b_soa(x, soa, lut, alpha, m, n, bpw)
    w_dense = unpack_soa_to_dense_mlx(soa, lut, m, n, bpw, out_dtype=mx.float16)
    ref = mx.matmul(x.reshape(batch_b, n), w_dense.T).astype(mx.float32) * alpha.astype(mx.float32)
    ref = ref.reshape(1, batch_b, m)
    mx.eval(got, ref)

    assert got.shape == (1, batch_b, m) and got.dtype == mx.float32
    g_np = np.asarray(got)
    r_np = np.asarray(ref)
    rel = float(np.linalg.norm(g_np - r_np) / max(np.linalg.norm(r_np), 1e-9))
    assert rel < 2e-3, f"B={batch_b} bpw={bpw}: rel_l2={rel:.6e}"


# ==============================================================================
# 7. Wave 1.5: Prefill Fused HyperConnection & Double-Inject (N_tok=32, 128)
# ==============================================================================


@pytest.mark.parametrize("n_tok", [32, 128])
def test_hc_prefill_fused_and_double_inject_parity(n_tok: int) -> None:
    """Fused HC prologue (`write_hyper=False/True`), `double_inject`, mid, epilogue match unfused `Qwen4GatedResidual`."""
    rng = np.random.default_rng(6060 + n_tok)
    cfg = CoastlineQwen4Config(hidden_size=2048, hc_count=4, hc_lowrank=256)

    hc_attn = Qwen4GatedResidual(cfg, use_combine=True)
    hc_attn.hc_norm.load_raw_weight(mx.array((0.05 * rng.standard_normal(8192)).astype(np.float32)))
    hc_attn.input_mix_weight_down = _make_soa_linear(rng, 256, 8192, bpw=3.0)
    hc_attn.input_mix_weight_up = _make_soa_linear(rng, 8192, 256, bpw=3.0)
    hc_attn.block_inject_weight = mx.array((0.05 * rng.standard_normal((4, 8192))).astype(np.float32)).astype(mx.bfloat16)

    hc_mlp = Qwen4GatedResidual(cfg, use_combine=True)
    hc_mlp.hc_norm.load_raw_weight(mx.array((0.05 * rng.standard_normal(8192)).astype(np.float32)))
    hc_mlp.input_mix_weight_down = _make_soa_linear(rng, 256, 8192, bpw=3.0)
    hc_mlp.input_mix_weight_up = _make_soa_linear(rng, 8192, 256, bpw=3.0)
    hc_mlp.block_inject_weight = mx.array((0.05 * rng.standard_normal((4, 8192))).astype(np.float32)).astype(mx.bfloat16)

    hyper_0 = mx.array((0.5 * rng.standard_normal((1, n_tok, 8192))).astype(np.float32)).astype(mx.bfloat16)
    branch1 = mx.array((0.3 * rng.standard_normal((1, n_tok, 2048))).astype(np.float32)).astype(mx.bfloat16)
    inj1 = mx.array(rng.uniform(0.5, 1.5, size=(1, n_tok, 4)).astype(np.float32)).astype(mx.bfloat16)
    branch2 = mx.array((0.3 * rng.standard_normal((1, n_tok, 2048))).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(
        hc_attn.block_inject_weight, hc_mlp.block_inject_weight,
        hyper_0, branch1, inj1, branch2,
    )

    # --- Reference unfused layer flow (Attn HC -> MLP HC) ---
    ref_h1 = hyper_0 + (branch1[:, :, None, :] * inj1[:, :, :, None]).reshape(1, n_tok, 8192)
    ref_attn_mix, _, ref_inj2 = hc_attn(ref_h1)
    ref_h2 = ref_h1 + (branch2[:, :, None, :] * ref_inj2[:, :, :, None]).reshape(1, n_tok, 8192)
    ref_mlp_mix, _, ref_inj_mlp = hc_mlp(ref_h2)

    # --- Fused path: Attn HC with `write_hyper=False` (norm-only) + `write_hyper=True` check ---
    h1_written, normed1_w, rot1_w, inj2_w = fused_hc_prologue_8192_small_b(
        hyper_0,
        hc_attn.hc_norm.weight_plus_1,
        hc_attn.basis_8192_r.signs,
        hc_attn.hc_norm.eps,
        hc_attn.block_inject_weight,
        rot_dtype=mx.float16,
        pending_branch=branch1,
        pending_inj=inj1,
        write_hyper=True,
    )
    normed1_no, rot1_no, inj2_no = fused_hc_prologue_8192_small_b(
        hyper_0,
        hc_attn.hc_norm.weight_plus_1,
        hc_attn.basis_8192_r.signs,
        hc_attn.hc_norm.eps,
        hc_attn.block_inject_weight,
        rot_dtype=mx.float16,
        pending_branch=branch1,
        pending_inj=inj1,
        write_hyper=False,
    )
    # `write_hyper=False` must be 0.0 bit-identical to `write_hyper=True` on normed, rot, inj_w!
    mx.eval(h1_written, normed1_w, rot1_w, inj2_w, normed1_no, rot1_no, inj2_no)
    np.testing.assert_array_equal(
        np.asarray(normed1_no.view(mx.uint16)), np.asarray(normed1_w.view(mx.uint16))
    )
    np.testing.assert_array_equal(
        np.asarray(rot1_no.view(mx.uint16)), np.asarray(rot1_w.view(mx.uint16))
    )
    np.testing.assert_array_equal(
        np.asarray(inj2_no.view(mx.uint16)), np.asarray(inj2_w.view(mx.uint16))
    )
    np.testing.assert_array_equal(
        np.asarray(h1_written.view(mx.uint16)), np.asarray(ref_h1.view(mx.uint16))
    )

    down1 = hc_attn.input_mix_weight_down(rot1_no, apply_right=False, apply_left=False)
    mid1 = fused_hc_mid_rht256_silu_rht256_small_b(
        down1, hc_attn.basis_256_l.signs, hc_attn.basis_256_r.signs, out_dtype=mx.float16
    )
    up1 = hc_attn.input_mix_weight_up(mid1, apply_right=False, apply_left=False)
    got_attn_mix = fused_hc_epilogue_rht8192_mix_small_b(
        up1, normed1_no, hc_attn.basis_8192_l.signs, out_batch_shape=(1, n_tok)
    )

    # --- Fused MLP HC via `fused_hc_double_inject_prologue_8192` ---
    got_h2, normed2, rot2, got_inj_mlp = fused_hc_double_inject_prologue_8192(
        hyper_0,
        branch1,
        inj1,
        branch2,
        inj2_no,
        hc_mlp.hc_norm.weight_plus_1,
        hc_mlp.basis_8192_r.signs,
        eps=hc_mlp.hc_norm.eps,
        out_fp16=True,
        block_inject_w=hc_mlp.block_inject_weight,
    )
    # Also smoke-check 3-tuple variant (without `block_inject_w`)
    got_h2_3, normed2_3, rot2_3 = fused_hc_double_inject_prologue_8192(
        hyper_0,
        branch1,
        inj1,
        branch2,
        inj2_no,
        hc_mlp.hc_norm.weight_plus_1,
        hc_mlp.basis_8192_r.signs,
        eps=hc_mlp.hc_norm.eps,
        out_fp16=False,
    )
    down2 = hc_mlp.input_mix_weight_down(rot2, apply_right=False, apply_left=False)
    mid2 = fused_hc_mid_rht256_silu_rht256_small_b(
        down2, hc_mlp.basis_256_l.signs, hc_mlp.basis_256_r.signs, out_dtype=mx.float16
    )
    up2 = hc_mlp.input_mix_weight_up(mid2, apply_right=False, apply_left=False)
    got_mlp_mix = fused_hc_epilogue_rht8192_mix_small_b(
        up2, normed2, hc_mlp.basis_8192_l.signs, out_batch_shape=(1, n_tok)
    )

    mx.eval(
        ref_attn_mix, ref_inj2, ref_h2, ref_mlp_mix, ref_inj_mlp,
        got_attn_mix, got_h2, got_inj_mlp, got_mlp_mix, got_h2_3, normed2_3, rot2_3,
    )

    assert got_h2.shape == (1, n_tok, 8192) and got_h2.dtype == mx.bfloat16
    assert rot2_3.dtype == mx.float32
    np.testing.assert_array_equal(
        np.asarray(got_h2.view(mx.uint16)), np.asarray(got_h2_3.view(mx.uint16))
    )
    np.testing.assert_array_equal(
        np.asarray(normed2.view(mx.uint16)), np.asarray(normed2_3.view(mx.uint16))
    )

    def _rel_l2(a: mx.array, b: mx.array) -> float:
        an = np.asarray(a.astype(mx.float32))
        bn = np.asarray(b.astype(mx.float32))
        return float(np.linalg.norm(an - bn) / max(np.linalg.norm(bn), 1e-9))

    assert _rel_l2(got_attn_mix, ref_attn_mix) < 5e-3
    assert _rel_l2(got_h2, ref_h2) < 5e-3
    assert _rel_l2(got_mlp_mix, ref_mlp_mix) < 5e-3
    assert float(mx.max(mx.abs(inj2_no.astype(mx.float32) - ref_inj2.astype(mx.float32))).item()) < 2e-2
    assert float(mx.max(mx.abs(got_inj_mlp.astype(mx.float32) - ref_inj_mlp.astype(mx.float32))).item()) < 2e-2


# ==============================================================================
# 8. Wave 1.7: `split_v2` `EARLY_RANKS` Parity on B=1, T=1
# ==============================================================================


def test_split_v2_early_ranks_parity() -> None:
    """`moe_9slot_split_v2` with `EARLY_RANKS` matches fallback indexed MoE on `B=1, T=1`."""
    rng = np.random.default_rng(7070)
    h_dim, inter_dim, n_active_exp, n_clusters = 2048, 512, 16, 2
    x = mx.array(rng.standard_normal((1, 1, h_dim)).astype(np.float32)).astype(mx.bfloat16)
    hyper_in = mx.array(rng.standard_normal((1, 1, 4 * h_dim)).astype(np.float32)).astype(mx.bfloat16)
    inj_w = mx.array(rng.uniform(0.5, 1.5, size=(1, 1, 4)).astype(np.float32)).astype(mx.bfloat16)

    router_head = (
        mx.array(rng.standard_normal((n_active_exp, h_dim)).astype(np.float32)) * 0.05
        + 0.1 * x.reshape(1, h_dim).astype(mx.float32)
    ).astype(mx.bfloat16)
    router_256 = mx.concatenate([router_head, mx.zeros((256 - n_active_exp, h_dim), dtype=mx.bfloat16)], axis=0)
    sh_gate_w = mx.array(rng.standard_normal((1, h_dim)).astype(np.float32)).astype(mx.bfloat16)

    bh_r = get_qwen4_basis(h_dim, BACKBONE_RIGHT_SEED)
    bh_l = get_qwen4_basis(h_dim, BACKBONE_LEFT_SEED)
    bi_l = get_qwen4_basis(inter_dim, BACKBONE_LEFT_SEED)
    bi_r = get_qwen4_basis(inter_dim, BACKBONE_RIGHT_SEED)

    sh_g = _make_soa_matrix(rng, inter_dim, h_dim, 3.0, alpha_scale=0.01)
    sh_u = _make_soa_matrix(rng, inter_dim, h_dim, 3.0, alpha_scale=0.01)
    sh_d = _make_soa_matrix(rng, h_dim, inter_dim, 3.0, alpha_scale=0.01)
    mg, mu, md = _make_moe_experts(
        rng, num_experts=n_active_exp, h_dim=h_dim, inter_dim=inter_dim, num_clusters=n_clusters
    )
    mx.eval(x, hyper_in, inj_w, router_256, sh_gate_w)

    # Direct k0 -> k1 check verifying EARLY_RANKS produces exact exp_ids, exp_w, and all 8 slots' g_out/u_out!
    x_rot_k0, r_logits_k0, s_gate_k0 = _get_moe_v2_k0_router_basis()(
        inputs=[x.reshape(h_dim), router_256, sh_gate_w.reshape(h_dim), bh_r.signs],
        grid=(33 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(h_dim,), (256,), (1,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    k1_g, k1_u, k1_ids, k1_w = _get_moe_v2_k1_top8_gate_up(4, 1)(
        inputs=[
            x_rot_k0, r_logits_k0, s_gate_k0,
            *sh_g, *sh_u, *mg, *mu,
        ],
        grid=(8 * 128, 18, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(9, inter_dim), (9, inter_dim), (8,), (9,)],
        output_dtypes=[mx.float32, mx.float32, mx.uint32, mx.float32],
    )
    mx.eval(x_rot_k0, r_logits_k0, s_gate_k0, k1_g, k1_u, k1_ids, k1_w)
    ref_k1_ids, ref_k1_w = _ref_softmax_topk_sorted(np.asarray(r_logits_k0)[None, :], 8, True)
    np.testing.assert_array_equal(np.asarray(k1_ids), ref_k1_ids[0].astype(np.uint32))
    np.testing.assert_allclose(np.asarray(k1_w)[:8], ref_k1_w[0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(k1_w)[8], np.asarray(s_gate_k0)[0], rtol=1e-6, atol=1e-6)
    # Every slot 0..7 in k1_g/k1_u must match indexed gate/up for exact `k1_ids`
    ref_g_idx, ref_u_idx = cquant_moe_indexed_gate_up_soa(x_rot_k0, k1_ids, *mg, *mu, lut_mode="l1_8k", num_sg=1)
    mx.eval(ref_g_idx, ref_u_idx)
    np.testing.assert_allclose(np.asarray(k1_g)[:8], np.asarray(ref_g_idx), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(k1_u)[:8], np.asarray(ref_u_idx), rtol=1e-4, atol=1e-4)

    got, got_exp_ids = moe_9slot_split_v2(
        x, hyper_in, inj_w,
        router_256, sh_gate_w,
        bh_r.signs, bh_l.signs, bi_l.signs, bi_r.signs,
        *sh_g, *sh_u, *sh_d,
        *mg, *mu, *md,
    )

    x_flat = x.reshape(1, h_dim)
    x_rot = bh_r.apply_last(x_flat, out_dtype=mx.float32)
    # Use the exact verified k1_ids / k1_w[:8] (bit-exact with FP32 reference router above)
    # so BF16 router tie ordering doesn't confound split_v2 numerical parity.
    exp_ids = k1_ids.reshape(1, 8)
    exp_w = k1_w[:8].reshape(1, 8)
    g_rot, u_rot = cquant_moe_indexed_gate_up_soa(x_rot, exp_ids, *mg, *mu, lut_mode="l1_8k", num_sg=1)
    mid_rot = fused_moe_rht512_swiglu_rht512(g_rot, u_rot, bi_l.signs, bi_r.signs, out_dtype=mx.float32)
    routed_rot = cquant_moe_indexed_down_2d_soa(mid_rot, exp_ids, exp_w, *md, lut_mode="l1_8k", num_sg=2)

    sg = cquant_gemv_soa(x_rot, *sh_g, inter_dim, h_dim, 3.0, lut_mode="l1_8k", num_sg=1)
    su = cquant_gemv_soa(x_rot, *sh_u, inter_dim, h_dim, 3.0, lut_mode="l1_8k", num_sg=1)
    sm = fused_moe_rht512_swiglu_rht512(sg, su, bi_l.signs, bi_r.signs, out_dtype=mx.float32)
    sd = cquant_gemv_soa(sm, *sh_d, h_dim, inter_dim, 3.0, lut_mode="l1_8k", num_sg=2)
    s_gate = mx.sigmoid(mx.matmul(x_flat, sh_gate_w.T).astype(mx.float32))
    comb_rot = routed_rot[None, :] + sd * s_gate
    ref = fused_inv_basis2048_hc_inject(comb_rot.reshape(1, 1, h_dim), bh_l.signs, hyper_in, inj_w)
    mx.eval(got, got_exp_ids, ref)

    np.testing.assert_array_equal(np.asarray(got_exp_ids), ref_k1_ids[0].astype(np.uint32))
    got_f = got.astype(mx.float32)
    ref_f = ref.astype(mx.float32)
    diff = float(mx.max(mx.abs(got_f - ref_f)).item())
    rel_l2 = float(
        (mx.sqrt(mx.sum((got_f - ref_f) ** 2)) / mx.maximum(mx.sqrt(mx.sum(ref_f ** 2)), mx.array(1e-8))).item()
    )
    assert rel_l2 < 1e-2, f"split_v2 EARLY_RANKS rel_l2={rel_l2:.6e}, max_diff={diff:.6e}"


# ==============================================================================
# 9. Wave 5.1: `qwen4_slc_touch` Smoke Parity
# ==============================================================================


def test_slc_touch_smoke_preserves_dep_anchor() -> None:
    """`qwen4_slc_touch` warms weights without modifying `dep_anchor` bits."""
    rng = np.random.default_rng(8080)
    weight_buf = mx.array(rng.integers(0, 2**31, size=(1024, 64), dtype=np.uint32))  # 256 KiB
    dep_anchor = mx.array(rng.standard_normal((1, 4, 2048)).astype(np.float32)).astype(mx.bfloat16)
    start_anchor = mx.array(rng.standard_normal((1, 4, 256)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(weight_buf, dep_anchor, start_anchor)

    out1 = qwen4_slc_touch(weight_buf, dep_anchor, max_kb=128)
    out2 = qwen4_slc_touch(weight_buf, dep_anchor, max_kb=4096, start_anchor=start_anchor)
    # Tiny buffer (< 128 bytes) -> clean no-op
    tiny_w = mx.array([1, 2, 3, 4], dtype=mx.uint32)
    out3 = qwen4_slc_touch(tiny_w, dep_anchor, max_kb=64)
    mx.eval(out1, out2, out3)

    ref_bits = np.asarray(dep_anchor.view(mx.uint16))
    for out in (out1, out2, out3):
        assert out.shape == dep_anchor.shape and out.dtype == dep_anchor.dtype
        np.testing.assert_array_equal(np.asarray(out.view(mx.uint16)), ref_bits)
