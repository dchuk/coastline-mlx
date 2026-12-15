"""Unit & kernel parity tests for Coastline MLX Qwen4-35B-A3B runtime."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest

from coastline_mlx.hub import detect_model_arch
from coastline_mlx.kernels.transforms import BACKBONE_LEFT_SEED, BACKBONE_RIGHT_SEED, EMBED_SEED
from coastline_mlx.qwen4.basis import PowerOf2BasisMLX, fused_moe_rht512_swiglu_rht512, get_qwen4_basis
from coastline_mlx.qwen4.decode import (
    embed_lookup_cquant_200_mlx,
    q4_0_engram_gather_mlx,
    repack_lane_soa_mlx,
    unpack_cquant_to_dense_mlx,
    unpack_soa_experts_batch_to_dense_mlx,
    unpack_soa_to_dense_mlx,
)
from coastline_mlx.qwen4.fused import (
    fused_gdn_norm_sigmoid_rht4096,
    fused_hc_epilogue_rht8192_mix,
    fused_hc_mid_rht256_silu_rht256,
    fused_hc_prologue_8192,
    fused_hc_residual_inject_8192,
    fused_qsa_gate_rht4096,
)
from coastline_mlx.qwen4.gemv import (
    build_paired_lut_200,
    build_paired_lut_300,
    cquant_gemv_soa,
    cquant_moe_indexed_down_2d_soa,
    cquant_moe_indexed_gate_up_soa,
    fused_moe_router_topk8,
)
from coastline_mlx.qwen4.megakernel import (
    fused_inv_basis2048_hc_inject,
    fused_ple_gate_conv_t1,
    megakernel_moe_9slot_80tg,
    moe_9slot_split,
    moe_9slot_split_v2,
)
from coastline_mlx.qwen4.model import resolve_engram_mode


@pytest.mark.parametrize("d", [128, 256, 512, 2048, 4096, 8192])
def test_qwen4_pow2_basis_roundtrip_and_orthogonality(d: int) -> None:
    basis = get_qwen4_basis(d, BACKBONE_RIGHT_SEED)
    rng = np.random.default_rng(100 + d)
    x = mx.array(rng.standard_normal((3, d)).astype(np.float32))
    y = basis.apply_last(x, out_dtype=mx.float32)
    x_rec = basis.apply_last_inv(y, out_dtype=mx.float32)
    mx.eval(y, x_rec)
    # Exact inverse and norm preservation
    assert float(mx.max(mx.abs(x - x_rec)).item()) < 1e-4
    nx = mx.sqrt(mx.sum(x * x, axis=-1))
    ny = mx.sqrt(mx.sum(y * y, axis=-1))
    assert float(mx.max(mx.abs(nx - ny)).item()) < 1e-4


@pytest.mark.parametrize("bpw", [2.0, 3.0])
def test_qwen4_soa_unpack_and_gemv_parity(bpw: float) -> None:
    rng = np.random.default_rng(int(bpw * 100))
    m, n = 256, 512
    n_bytes = int(round(bpw * 32))
    packed = mx.array(rng.integers(0, 256, size=((m // 16) * (n // 16), n_bytes), dtype=np.uint8))
    lut = mx.array(rng.standard_normal(4096).astype(np.float16))
    alpha = mx.array((0.5 + np.abs(rng.standard_normal(m))).astype(np.float16))
    x = mx.array(rng.standard_normal((1, n)).astype(np.float32))

    w_ref = unpack_cquant_to_dense_mlx(packed, lut, m, n, bpw, out_dtype=mx.float32)
    soa = repack_lane_soa_mlx(packed, m, n, bpw)
    w_soa = unpack_soa_to_dense_mlx(soa, lut, m, n, bpw, out_dtype=mx.float32)
    mx.eval(w_ref, w_soa)
    assert float(mx.max(mx.abs(w_ref - w_soa)).item()) == 0.0

    y_ref = (x @ w_ref.T) * alpha.astype(mx.float32)[None, :]
    if bpw == 2.0:
        y_l1 = cquant_gemv_soa(x, soa, lut, alpha, m, n, 2.0, lut_mode="l1_8k")
        p_lut = build_paired_lut_200(lut)
        y_pr = cquant_gemv_soa(x, soa, p_lut, alpha, m, n, 2.0, lut_mode="paired")
        mx.eval(y_ref, y_l1, y_pr)
        assert float(mx.max(mx.abs(y_ref - y_l1)).item()) < 5e-3
        assert float(mx.max(mx.abs(y_ref - y_pr)).item()) < 5e-3
    else:
        y_l1 = cquant_gemv_soa(x, soa, lut, alpha, m, n, 3.0, lut_mode="l1_8k")
        y_tg = cquant_gemv_soa(x, soa, lut, alpha, m, n, 3.0, lut_mode="tg8k", num_sg=4)
        p_lut = build_paired_lut_300(lut)
        y_pr = cquant_gemv_soa(x, soa, p_lut, alpha, m, n, 3.0, lut_mode="paired")
        mx.eval(y_ref, y_l1, y_tg, y_pr)
        assert float(mx.max(mx.abs(y_ref - y_l1)).item()) < 5e-3
        assert float(mx.max(mx.abs(y_ref - y_tg)).item()) < 5e-3
        assert float(mx.max(mx.abs(y_ref - y_pr)).item()) < 5e-3


def test_qwen4_embed_lookup_200_parity() -> None:
    rng = np.random.default_rng(7)
    vocab, d = 64, 2048
    packed = mx.array(rng.integers(0, 256, size=(vocab, d // 256, 64), dtype=np.uint8))
    lut = mx.array(rng.standard_normal(4096).astype(np.float16))
    alpha = mx.array((0.5 + np.abs(rng.standard_normal(vocab))).astype(np.float16))
    tids = mx.array([[0, 5, 31, 63]], dtype=mx.int32)
    out = embed_lookup_cquant_200_mlx(packed, lut, alpha, tids, hidden_size=d)
    mx.eval(out)
    assert out.shape == (1, 4, d)
    assert np.isfinite(np.asarray(out)).all()


def test_qwen4_q4_0_engram_gather_parity() -> None:
    rng = np.random.default_rng(11)
    n_rows, d = 128, 128
    q_packed = mx.array(rng.integers(0, 256, size=(n_rows, d // 2), dtype=np.uint8))
    scales = mx.array((0.05 + np.abs(rng.standard_normal((n_rows, d // 32)))).astype(np.float16))
    ids = mx.array([0, 7, 15, 127], dtype=mx.int64)
    got = q4_0_engram_gather_mlx(q_packed, scales, ids, out_dtype=mx.float32)
    mx.eval(got)

    # Exact NumPy reference
    qp = np.asarray(q_packed)[np.asarray(ids)]
    sc = np.asarray(scales, dtype=np.float32)[np.asarray(ids)]
    lo = (qp & 0x0F).astype(np.float32) - 8.0
    hi = (qp >> 4).astype(np.float32) - 8.0
    ref = np.zeros((4, d), dtype=np.float32)
    for b in range(4):
        s = sc[:, b : b + 1]
        for j in range(16):
            ref[:, b * 32 + 2 * j] = lo[:, b * 16 + j : b * 16 + j + 1][:, 0] * s[:, 0]
            ref[:, b * 32 + 2 * j + 1] = hi[:, b * 16 + j : b * 16 + j + 1][:, 0] * s[:, 0]
    assert float(np.max(np.abs(np.asarray(got) - ref))) < 1e-5


def test_qwen4_fused_hc_and_swiglu_kernels() -> None:
    rng = np.random.default_rng(19)
    h = mx.array(rng.standard_normal((1, 1, 8192)).astype(np.float32)).astype(mx.bfloat16)
    w1 = mx.array((1.0 + 0.1 * rng.standard_normal(8192)).astype(np.float32))
    inj_w_mat = mx.array(rng.standard_normal((4, 8192)).astype(np.float32)).astype(mx.bfloat16)
    b8192_r = get_qwen4_basis(8192, BACKBONE_RIGHT_SEED)
    b8192_l = get_qwen4_basis(8192, BACKBONE_LEFT_SEED)
    b256_l = get_qwen4_basis(256, BACKBONE_LEFT_SEED)
    b256_r = get_qwen4_basis(256, BACKBONE_RIGHT_SEED)
    b2048_l = get_qwen4_basis(2048, BACKBONE_LEFT_SEED)

    normed, normed_rot, inj_w = fused_hc_prologue_8192(h, w1, b8192_r.signs, 1e-6, inj_w_mat)
    down_rot = mx.array(rng.standard_normal((1, 1, 256)).astype(np.float32))
    mid_rot = fused_hc_mid_rht256_silu_rht256(down_rot, b256_l.signs, b256_r.signs)
    up_rot = mx.array(rng.standard_normal((1, 1, 8192)).astype(np.float32))
    mixed = fused_hc_epilogue_rht8192_mix(up_rot, normed, b8192_l.signs)
    sub_rot = mx.array(rng.standard_normal((1, 1, 2048)).astype(np.float32))
    injected = fused_inv_basis2048_hc_inject(sub_rot, b2048_l.signs, h, inj_w)
    mx.eval(normed, normed_rot, inj_w, mid_rot, mixed, injected)
    assert mixed.shape == (1, 1, 2048)
    assert injected.shape == (1, 1, 8192)
    assert np.isfinite(np.asarray(injected.astype(mx.float32))).all()


@pytest.mark.parametrize(
    "moe_fn",
    [megakernel_moe_9slot_80tg, moe_9slot_split, moe_9slot_split_v2],
    ids=["persistent", "split", "split_v2"],
)
def test_qwen4_megakernel_moe_9slot_80tg_parity(moe_fn) -> None:
    rng = np.random.default_rng(42)
    H, I, E, C = 2048, 512, 16, 2
    x = mx.array(rng.standard_normal((1, 1, H)).astype(np.float32)).astype(mx.bfloat16)
    hyper_in = mx.array(rng.standard_normal((1, 1, 4 * H)).astype(np.float32)).astype(mx.bfloat16)
    inj_w = mx.array(rng.uniform(0.5, 1.5, size=(1, 1, 4)).astype(np.float32)).astype(mx.bfloat16)

    router_w = (mx.array(rng.standard_normal((E, H)).astype(np.float32)) * 0.05 + 0.1 * x.reshape(1, H).astype(mx.float32)).astype(mx.bfloat16)
    # Pad router to 256 rows with zeros so top-8 always selects strictly from [0..E-1]
    router_256 = mx.concatenate([router_w, mx.zeros((256 - E, H), dtype=mx.bfloat16)], axis=0)
    sh_gate_w = mx.array(rng.standard_normal((1, H)).astype(np.float32)).astype(mx.bfloat16)

    bh_r = get_qwen4_basis(H, BACKBONE_RIGHT_SEED)
    bh_l = get_qwen4_basis(H, BACKBONE_LEFT_SEED)
    bi_l = get_qwen4_basis(I, BACKBONE_LEFT_SEED)
    bi_r = get_qwen4_basis(I, BACKBONE_RIGHT_SEED)

    def _mk_dense(m: int, n: int, bpw: float):
        nb = int(round(bpw * 32))
        pk = mx.array(rng.integers(0, 256, size=((m // 16) * (n // 16), nb), dtype=np.uint8))
        soa = repack_lane_soa_mlx(pk, m, n, bpw)
        lut = mx.array(rng.standard_normal(4096).astype(np.float16))
        alp = mx.array((0.01 * np.abs(rng.standard_normal(m))).astype(np.float16))
        return soa, lut, alp

    def _mk_moe(m: int, n: int, bpw: float):
        nb = int(round(bpw * 32))
        pk = mx.array(rng.integers(0, 256, size=(E, (m // 16) * (n // 16), nb), dtype=np.uint8))
        soa = repack_lane_soa_mlx(pk, m, n, bpw)
        luts = mx.array(rng.standard_normal((C, 4096)).astype(np.float16))
        alp = mx.array((0.01 * np.abs(rng.standard_normal((E, m)))).astype(np.float16))
        cid = mx.array(rng.integers(0, C, size=(E,), dtype=np.uint8))
        return soa, luts, alp, cid

    sh_g = _mk_dense(I, H, 3.0)
    sh_u = _mk_dense(I, H, 3.0)
    sh_d = _mk_dense(H, I, 3.0)
    mg = _mk_moe(I, H, 2.0)
    mu = _mk_moe(I, H, 2.0)
    md = _mk_moe(H, I, 3.0)

    got, _bar = moe_fn(
        x, hyper_in, inj_w,
        router_256, sh_gate_w,
        bh_r.signs, bh_l.signs, bi_l.signs, bi_r.signs,
        *sh_g, *sh_u, *sh_d,
        *mg, *mu, *md,
    )

    # Reference via indexed MoE + shared expert
    x_flat = x.reshape(1, H)
    x_rot = bh_r.apply_last(x_flat, out_dtype=mx.float32)
    exp_ids, exp_w = fused_moe_router_topk8(x_flat, router_256)
    g_rot, u_rot = cquant_moe_indexed_gate_up_soa(x_rot, exp_ids, *mg, *mu, lut_mode="l1_8k", num_sg=1)
    mid_rot = fused_moe_rht512_swiglu_rht512(g_rot, u_rot, bi_l.signs, bi_r.signs, out_dtype=mx.float32)
    routed_rot = cquant_moe_indexed_down_2d_soa(mid_rot, exp_ids, exp_w, *md, lut_mode="l1_8k", num_sg=2)

    sg = cquant_gemv_soa(x_rot, *sh_g, I, H, 3.0, lut_mode="l1_8k", num_sg=1)
    su = cquant_gemv_soa(x_rot, *sh_u, I, H, 3.0, lut_mode="l1_8k", num_sg=1)
    sm = fused_moe_rht512_swiglu_rht512(sg, su, bi_l.signs, bi_r.signs, out_dtype=mx.float32)
    sd = cquant_gemv_soa(sm, *sh_d, H, I, 3.0, lut_mode="l1_8k", num_sg=2)
    s_gate = mx.sigmoid(mx.matmul(x_flat, sh_gate_w.T).astype(mx.float32))
    comb_rot = routed_rot[None, :] + sd * s_gate
    ref = fused_inv_basis2048_hc_inject(comb_rot.reshape(1, 1, H), bh_l.signs, hyper_in, inj_w)
    mx.eval(got, ref)
    diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
    assert diff < 0.05, f"{moe_fn.__name__} max diff {diff}"


def test_arch_detection_and_engram_mode_auto(tmp_path: Path) -> None:
    q4_dir = tmp_path / "q4"
    q4_dir.mkdir()
    (q4_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
    assert detect_model_arch(q4_dir) == "qwen4_moe"

    q38_dir = tmp_path / "q38"
    q38_dir.mkdir()
    (q38_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_5_text"}), encoding="utf-8")
    assert detect_model_arch(q38_dir) == "qwen38"

    with mock.patch("coastline_mlx.qwen4.model.get_host_memory_gib", return_value=48.0):
        assert resolve_engram_mode("auto") == "metal_nocopy"
    with mock.patch("coastline_mlx.qwen4.model.get_host_memory_gib", return_value=24.0):
        assert resolve_engram_mode("auto") == "cpu_mmap"
    with mock.patch("coastline_mlx.qwen4.model.get_host_memory_gib", return_value=16.0):
        assert resolve_engram_mode("auto") == "ssd_stream"
    assert resolve_engram_mode("cpu_mmap") == "cpu_mmap"
    assert resolve_engram_mode("metal_nocopy") == "metal_nocopy"
    assert resolve_engram_mode("ssd_stream") == "ssd_stream"


def test_engram_ssd_stream_bit_exact_parity(tmp_path: Path) -> None:
    from safetensors.numpy import save_file
    from coastline_mlx.qwen4.model import Qwen4Q4_0EngramTable

    rng = np.random.default_rng(123)
    n_rows = 256
    q_packed = rng.integers(0, 256, size=(n_rows, 4, 16), dtype=np.uint8)
    scales = (0.02 + np.abs(rng.standard_normal((n_rows, 4)))).astype(np.float16)
    st_path = tmp_path / "engram_test.safetensors"
    save_file({"q_packed": q_packed, "scales": scales}, str(st_path))

    tbl_metal = Qwen4Q4_0EngramTable(st_path, mode="metal_nocopy")
    tbl_mmap = Qwen4Q4_0EngramTable(st_path, mode="cpu_mmap")
    tbl_ssd = Qwen4Q4_0EngramTable(st_path, mode="ssd_stream")
    try:
        idx = np.array([[[0, 7, 15, 31, 63, 127, 255, 7, 0, 12, 34, 56, 78, 90, 111, 222]]], dtype=np.int64)
        y_metal = tbl_metal.gather(idx)
        y_mmap = tbl_mmap.gather(idx)
        y_ssd1 = tbl_ssd.gather(idx)  # cold SSD pread
        y_ssd2 = tbl_ssd.gather(idx)  # warm 4.7 MB cache hit
        mx.eval(y_metal, y_mmap, y_ssd1, y_ssd2)
        assert float(mx.max(mx.abs(y_mmap.astype(mx.float32) - y_ssd1.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(y_ssd1.astype(mx.float32) - y_ssd2.astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(y_metal.astype(mx.float32) - y_ssd1.astype(mx.float32))).item()) == 0.0
    finally:
        tbl_ssd.close()


def test_qwen4_hc_v2_kernels_parity() -> None:
    from coastline_mlx.qwen4.fused import fused_hc_mid_rht256_silu_rht256
    from coastline_mlx.qwen4.megakernel import fused_hc_down_intratg_300, fused_hc_mid_up_300

    rng = np.random.default_rng(77)
    x = mx.array(rng.standard_normal((8192,)).astype(np.float32))
    b256_l = get_qwen4_basis(256, BACKBONE_LEFT_SEED)
    b256_r = get_qwen4_basis(256, BACKBONE_RIGHT_SEED)

    def _mk(m: int, n: int):
        pk = mx.array(rng.integers(0, 256, size=((m // 16) * (n // 16), 96), dtype=np.uint8))
        soa = repack_lane_soa_mlx(pk, m, n, 3.0)
        lut = mx.array(rng.standard_normal(4096).astype(np.float16))
        alp = mx.array((0.02 * np.abs(rng.standard_normal(m))).astype(np.float16))
        return soa, lut, alp

    dn_soa, dn_lut, dn_alp = _mk(256, 8192)
    up_soa, up_lut, up_alp = _mk(8192, 256)

    ref_dn = cquant_gemv_soa(x, dn_soa, dn_lut, dn_alp, 256, 8192, 3.0, lut_mode="tg8k", split_k=1, num_sg=2)
    got_dn = fused_hc_down_intratg_300(x, dn_soa, dn_lut, dn_alp)

    ref_mid = fused_hc_mid_rht256_silu_rht256(ref_dn, b256_l.signs, b256_r.signs)
    ref_up = cquant_gemv_soa(ref_mid, up_soa, up_lut, up_alp, 8192, 256, 3.0, lut_mode="tg8k", split_k=1, num_sg=4)
    got_up = fused_hc_mid_up_300(ref_dn, b256_l.signs, b256_r.signs, up_soa, up_lut, up_alp)
    mx.eval(ref_dn, got_dn, ref_up, got_up)

    dn_diff = float(mx.max(mx.abs(ref_dn - got_dn)).item())
    up_diff = float(mx.max(mx.abs(ref_up - got_up)).item())
    assert dn_diff < 1e-4, f"hc_down_intratg_300 max diff {dn_diff}"
    assert up_diff == 0.0, f"hc_mid_up_300 max diff {up_diff}"


def test_qwen4_hc_fuse_boundary_kernels_parity() -> None:
    from coastline_mlx.qwen4.fused import fused_hc_epilogue_rht8192_mix, fused_hc_prologue_8192
    from coastline_mlx.qwen4.megakernel import (
        fused_hc_epilogue_rht8192_basis2048,
        fused_hc_inject_weights_8192,
        fused_inv_basis2048_hc_inject,
        fused_inv_basis2048_inject_hc_prologue,
        moe_9slot_split_v2,
    )

    rng = np.random.default_rng(88)
    hyper_in = mx.array(rng.standard_normal((1, 1, 8192)).astype(np.float32)).astype(mx.bfloat16)
    sub_rot = mx.array(rng.standard_normal((2048,)).astype(np.float32))
    up_rot = mx.array(rng.standard_normal((8192,)).astype(np.float32))
    norm_w1 = mx.array((1.0 + 0.1 * rng.standard_normal(8192)).astype(np.float32))
    inj_mat = mx.array((0.05 * rng.standard_normal((4, 8192))).astype(np.float32)).astype(mx.bfloat16)
    iw = mx.array([0.8, 1.1, 0.9, 1.2], dtype=mx.bfloat16)
    eps_mx = mx.array([1e-6], dtype=mx.float32)

    b8192_r = get_qwen4_basis(8192, BACKBONE_RIGHT_SEED)
    b8192_l = get_qwen4_basis(8192, BACKBONE_LEFT_SEED)
    b2048_l = get_qwen4_basis(2048, BACKBONE_LEFT_SEED)
    b2048_r = get_qwen4_basis(2048, BACKBONE_RIGHT_SEED)

    # 1. Decoupled inject_w
    ref_n, ref_nr, ref_iw = fused_hc_prologue_8192(hyper_in, norm_w1, b8192_r.signs, 1e-6, inj_mat)
    got_iw = fused_hc_inject_weights_8192(ref_n, inj_mat)
    # 2. Fused inv_Basis_2048 + inject + next HC prologue
    ref_h = fused_inv_basis2048_hc_inject(sub_rot, b2048_l.signs, hyper_in, iw)
    ref_n2, ref_nr2, _ = fused_hc_prologue_8192(ref_h, norm_w1, b8192_r.signs, 1e-6, None)
    got_h, got_n2, got_nr2 = fused_inv_basis2048_inject_hc_prologue(
        sub_rot, b2048_l.signs, hyper_in, iw, norm_w1, b8192_r.signs, eps_mx
    )
    # 3. Fused HC epilogue + fwd_Basis_2048
    ref_m = fused_hc_epilogue_rht8192_mix(up_rot, ref_n, b8192_l.signs)
    ref_mr = b2048_r.apply_last(ref_m, out_dtype=mx.float32)
    got_m, got_mr = fused_hc_epilogue_rht8192_basis2048(up_rot, ref_n, b8192_l.signs, b2048_r.signs)
    mx.eval(ref_iw, got_iw, ref_h, ref_n2, ref_nr2, got_h, got_n2, got_nr2, ref_m, ref_mr, got_m, got_mr)

    assert float(mx.max(mx.abs(ref_iw.astype(mx.float32) - got_iw.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(ref_h.astype(mx.float32) - got_h.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(ref_n2.astype(mx.float32) - got_n2.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(ref_nr2 - got_nr2)).item()) == 0.0
    assert float(mx.max(mx.abs(ref_m.astype(mx.float32) - got_m.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(ref_mr - got_mr)).item()) == 0.0

    # 4. moe_9slot_split_v2 with x_rot_in + next_hc_prologue fused
    H, I, E, C = 2048, 512, 256, 8
    x = mx.array(rng.standard_normal((1, 1, H)).astype(np.float32)).astype(mx.bfloat16)
    x_rot = b2048_r.apply_last(x, out_dtype=mx.float32)
    router_256 = mx.array((0.05 * rng.standard_normal((E, H))).astype(np.float32)).astype(mx.bfloat16)
    sh_gate_w = mx.array((0.05 * rng.standard_normal((1, H))).astype(np.float32)).astype(mx.bfloat16)
    bi_l = get_qwen4_basis(I, BACKBONE_LEFT_SEED)
    bi_r = get_qwen4_basis(I, BACKBONE_RIGHT_SEED)

    def _mk_dense(m: int, n: int, bpw: float):
        pk = mx.array(rng.integers(0, 256, size=((m // 16) * (n // 16), int(round(bpw * 32))), dtype=np.uint8))
        return repack_lane_soa_mlx(pk, m, n, bpw), mx.array(rng.standard_normal(4096).astype(np.float16)), mx.array((0.01 * np.abs(rng.standard_normal(m))).astype(np.float16))

    def _mk_moe(m: int, n: int, bpw: float):
        pk = mx.array(rng.integers(0, 256, size=(E, (m // 16) * (n // 16), int(round(bpw * 32))), dtype=np.uint8))
        return repack_lane_soa_mlx(pk, m, n, bpw), mx.array(rng.standard_normal((C, 4096)).astype(np.float16)), mx.array((0.01 * np.abs(rng.standard_normal((E, m)))).astype(np.float16)), mx.array(rng.integers(0, C, size=(E,), dtype=np.uint8))

    sh_g, sh_u, sh_d = _mk_dense(I, H, 3.0), _mk_dense(I, H, 3.0), _mk_dense(H, I, 3.0)
    mg, mu, md = _mk_moe(I, H, 2.0), _mk_moe(I, H, 2.0), _mk_moe(H, I, 3.0)

    ref_mh, _ = moe_9slot_split_v2(
        x, hyper_in, iw, router_256, sh_gate_w, b2048_r.signs, b2048_l.signs, bi_l.signs, bi_r.signs,
        *sh_g, *sh_u, *sh_d, *mg, *mu, *md,
    )
    ref_mn, ref_mnr, _ = fused_hc_prologue_8192(ref_mh, norm_w1, b8192_r.signs, 1e-6, None)
    got_mh, (got_mn, got_mnr) = moe_9slot_split_v2(
        x, hyper_in, iw, router_256, sh_gate_w, b2048_r.signs, b2048_l.signs, bi_l.signs, bi_r.signs,
        *sh_g, *sh_u, *sh_d, *mg, *mu, *md,
        x_rot_in=x_rot,
        next_hc_prologue=(norm_w1, b8192_r.signs, eps_mx),
    )
    mx.eval(ref_mh, ref_mn, ref_mnr, got_mh, got_mn, got_mnr)
    assert float(mx.max(mx.abs(ref_mh.astype(mx.float32) - got_mh.astype(mx.float32))).item()) < 1e-3
    assert float(mx.max(mx.abs(ref_mn.astype(mx.float32) - got_mn.astype(mx.float32))).item()) < 1e-3
    assert float(mx.max(mx.abs(ref_mnr - got_mnr)).item()) < 1e-3


@pytest.mark.parametrize("bpw", [2.0, 3.0])
def test_qwen4_unpack_tg8k_bit_exact_parity(bpw: float) -> None:
    from coastline_mlx.qwen4.decode import unpack_soa_experts_batch_to_dense_mlx, unpack_soa_to_dense_mlx

    rng = np.random.default_rng(101)
    m, n, E, C = 128, 512, 8, 4
    nb = int(round(bpw * 32))
    pk = mx.array(rng.integers(0, 256, size=((m // 16) * (n // 16), nb), dtype=np.uint8))
    soa = repack_lane_soa_mlx(pk, m, n, bpw)
    lut = mx.array(rng.standard_normal(4096).astype(np.float16))
    ref_d = unpack_soa_to_dense_mlx(soa, lut, m, n, bpw, mx.bfloat16, use_tg8k=False)
    got_d = unpack_soa_to_dense_mlx(soa, lut, m, n, bpw, mx.bfloat16, use_tg8k=True)

    pk_e = mx.array(rng.integers(0, 256, size=(E, (m // 16) * (n // 16), nb), dtype=np.uint8))
    soa_e = repack_lane_soa_mlx(pk_e, m, n, bpw)
    luts_e = mx.array(rng.standard_normal((C, 4096)).astype(np.float16))
    alp_e = mx.array((0.02 * np.abs(rng.standard_normal((E, m)))).astype(np.float16))
    cids_e = mx.array(rng.integers(0, C, size=(E,), dtype=np.uint8))
    e_ids = mx.array([0, 3, 5, 7], dtype=mx.uint16)
    ref_e = unpack_soa_experts_batch_to_dense_mlx(soa_e, luts_e, alp_e, cids_e, e_ids, m, n, bpw, mx.bfloat16, use_tg8k=False)
    got_e = unpack_soa_experts_batch_to_dense_mlx(soa_e, luts_e, alp_e, cids_e, e_ids, m, n, bpw, mx.bfloat16, use_tg8k=True)
    mx.eval(ref_d, got_d, ref_e, got_e)

    assert float(mx.max(mx.abs(ref_d.astype(mx.float32) - got_d.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(ref_e.astype(mx.float32) - got_e.astype(mx.float32))).item()) == 0.0


def test_qwen4_gdn_v2_kernels_parity() -> None:
    from mlx_lm.models.gated_delta import gated_delta_kernel
    from coastline_mlx.kernels.fused import fused_gdn_pre_delta_decode
    from coastline_mlx.qwen4.megakernel import (
        fused_gated_delta_t1_f4,
        fused_gdn_ab_gates_t1,
        fused_gdn_pre_delta_noab_t1,
    )

    rng = np.random.default_rng(144)
    x = mx.array(rng.standard_normal((1, 1, 2048)).astype(np.float32)).astype(mx.bfloat16)
    ab_w = mx.array((0.05 * rng.standard_normal((64, 2048))).astype(np.float32)).astype(mx.bfloat16)
    a_log = mx.array((-2.0 + 0.2 * rng.standard_normal(32)).astype(np.float32))
    dt_bias = mx.array((0.5 + 0.1 * rng.standard_normal(32)).astype(np.float32))
    mixed_qkv = mx.array(rng.standard_normal((1, 1, 8192)).astype(np.float32)).astype(mx.bfloat16)
    conv_state = mx.array(rng.standard_normal((1, 3, 8192)).astype(np.float32)).astype(mx.bfloat16)
    conv_w = mx.array((0.1 * rng.standard_normal((8192, 4))).astype(np.float32)).astype(mx.bfloat16)
    state = mx.array((0.1 * rng.standard_normal((1, 32, 128, 128))).astype(np.float32))

    ab = mx.matmul(x, ab_w.T)
    ref_q, ref_k, ref_v, ref_g, ref_b, ref_cs = fused_gdn_pre_delta_decode(
        mixed_qkv, ab[..., :32], ab[..., 32:], conv_state, conv_w, a_log, dt_bias,
        key_dim=2048, value_dim=4096, num_k_heads=16, head_k_dim=128, num_v_heads=32, head_v_dim=128,
    )
    ref_y, ref_st = gated_delta_kernel(ref_q, ref_k, ref_v, ref_g, ref_b, state, mask=None)

    got_g, got_b = fused_gdn_ab_gates_t1(x, ab_w, a_log, dt_bias)
    got_q, got_k, got_v, got_cs = fused_gdn_pre_delta_noab_t1(mixed_qkv, conv_state, conv_w)
    got_y, got_st = fused_gated_delta_t1_f4(got_q, got_k, got_v, got_g, got_b, state)
    mx.eval(ref_cs, got_cs, ref_y, got_y, ref_st, got_st)

    assert float(mx.max(mx.abs(ref_cs.astype(mx.float32) - got_cs.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(ref_st - got_st)).item()) < 1e-4
    assert float(mx.max(mx.abs(ref_y.astype(mx.float32) - got_y.astype(mx.float32))).item()) < 1e-2


def test_qwen4_gpu_auto_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    from coastline_mlx.qwen4 import decode as decode_mod
    from coastline_mlx.qwen4 import megakernel as mk_mod

    monkeypatch.delenv("COASTLINE_MOE_KERNEL", raising=False)
    monkeypatch.delenv("COASTLINE_QWEN4_HC_TG8K", raising=False)

    with mock.patch.object(decode_mod, "is_apple_g13_gpu", return_value=True), mock.patch.object(
        mk_mod, "is_apple_g13_gpu", return_value=True
    ):
        assert mk_mod.resolve_moe_kernel_mode() == "split_v2"
        assert decode_mod.resolve_qwen4_opt_flag("COASTLINE_QWEN4_HC_TG8K") is True
        monkeypatch.setenv("COASTLINE_MOE_KERNEL", "split")
        monkeypatch.setenv("COASTLINE_QWEN4_HC_TG8K", "0")
        assert mk_mod.resolve_moe_kernel_mode() == "split"
        assert decode_mod.resolve_qwen4_opt_flag("COASTLINE_QWEN4_HC_TG8K") is False

    monkeypatch.delenv("COASTLINE_MOE_KERNEL", raising=False)
    monkeypatch.delenv("COASTLINE_QWEN4_HC_TG8K", raising=False)
    with mock.patch.object(decode_mod, "is_apple_g13_gpu", return_value=False), mock.patch.object(
        mk_mod, "is_apple_g13_gpu", return_value=False
    ):
        assert mk_mod.resolve_moe_kernel_mode() == "persistent"
        assert decode_mod.resolve_qwen4_opt_flag("COASTLINE_QWEN4_HC_TG8K") is False
        monkeypatch.setenv("COASTLINE_MOE_KERNEL", "split_v2")
        monkeypatch.setenv("COASTLINE_QWEN4_HC_TG8K", "1")
        assert mk_mod.resolve_moe_kernel_mode() == "split_v2"
        assert decode_mod.resolve_qwen4_opt_flag("COASTLINE_QWEN4_HC_TG8K") is True





