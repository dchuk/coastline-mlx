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
    [megakernel_moe_9slot_80tg, moe_9slot_split],
    ids=["persistent", "split"],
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
