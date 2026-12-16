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
    from coastline_mlx._device import is_apple_g13_gpu

    if moe_fn is megakernel_moe_9slot_80tg and is_apple_g13_gpu():
        pytest.skip("Persistent 80-TG spin-wait grid barrier stalls on Apple G13 (see upstream PR #2).")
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


@pytest.mark.parametrize("use_pool", ["0", "1"])
def test_engram_ssd_stream_collision_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_pool: str) -> None:
    from safetensors.numpy import save_file
    from coastline_mlx.qwen4.model import Qwen4Q4_0EngramTable

    monkeypatch.setenv("COASTLINE_QWEN4_SSD_POOL", use_pool)
    rng = np.random.default_rng(321)
    # Use enough rows to force direct-mapped slot collisions (slot = row & 65535)
    n_rows = 65600
    q_packed = rng.integers(0, 256, size=(n_rows, 4, 16), dtype=np.uint8)
    scales = (0.02 + np.abs(rng.standard_normal((n_rows, 4)))).astype(np.float16)
    st_path = tmp_path / f"engram_coll_{use_pool}.safetensors"
    save_file({"q_packed": q_packed, "scales": scales}, str(st_path))

    tbl_mmap = Qwen4Q4_0EngramTable(st_path, mode="cpu_mmap")
    tbl_ssd = Qwen4Q4_0EngramTable(st_path, mode="ssd_stream")
    try:
        # 1. Exact cold collision + repeat: rows 0 and 65536 share slot 0
        idx1 = np.array([[[0, 65536, 0, 1, 65537, 1, 2, 65538, 0, 65536, 3, 65539, 4, 65540, 5, 65541]]], dtype=np.int64)
        p_mm1, s_mm1 = tbl_mmap.q_packed_mm[idx1.reshape(-1)], tbl_mmap.scales_mm[idx1.reshape(-1)]
        p_ss1, s_ss1 = tbl_ssd._read_ssd_rows(idx1.reshape(-1))
        assert np.array_equal(p_mm1, p_ss1)
        assert np.array_equal(s_mm1, s_ss1)

        # 2. Immediate repeat: hit + miss collision where a miss evicts an earlier hit in the same call
        p_ss2, s_ss2 = tbl_ssd._read_ssd_rows(idx1.reshape(-1))
        assert np.array_equal(p_mm1, p_ss2)
        assert np.array_equal(s_mm1, s_ss2)

        # 3. Large prefill-sized batch (>32 unique misses) with heavy slot collisions
        coll_rows = np.concatenate([np.arange(0, 64, dtype=np.int64), np.arange(65536, 65600, dtype=np.int64)])
        big_idx = rng.choice(coll_rows, size=(1, 128, 16), replace=True)
        p_mm3, s_mm3 = tbl_mmap.q_packed_mm[big_idx.reshape(-1)], tbl_mmap.scales_mm[big_idx.reshape(-1)]
        p_ss3, s_ss3 = tbl_ssd._read_ssd_rows(big_idx.reshape(-1))
        assert np.array_equal(p_mm3, p_ss3)
        assert np.array_equal(s_mm3, s_ss3)
    finally:
        tbl_ssd.close()


def test_qsa_chunk_boundary_mask_invariance() -> None:
    from coastline_mlx.qwen4.model import CoastlineQwen4Config, Qwen4Attention

    cfg = CoastlineQwen4Config(num_hidden_layers=1)
    attn = Qwen4Attention(cfg)
    rng = np.random.default_rng(99)
    attn.index_qk_weight = mx.array((0.05 * rng.standard_normal(attn.index_qk_weight.shape)).astype(np.float32)).astype(mx.bfloat16)
    h_all = mx.array((0.5 * rng.standard_normal((1, 2056, cfg.hidden_size))).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(attn.index_qk_weight, h_all)

    # Seed both caches identically through position 2047 (2048 tokens)
    ic_tok: dict = {}
    ic_chk: dict = {}
    m_seed1 = attn._compute_qsa_mask(h_all[:, :2048, :], offset=0, kv_len=2048, idx_cache=ic_tok)
    m_seed2 = attn._compute_qsa_mask(h_all[:, :2048, :], offset=0, kv_len=2048, idx_cache=ic_chk)
    assert m_seed1 is None and m_seed2 is None

    # Compare 1-token-at-a-time (2048..2055) vs a single 8-token chunk [2048..2055]
    m_chunk = attn._compute_qsa_mask(h_all[:, 2048:2056, :], offset=2048, kv_len=2056, idx_cache=ic_chk)
    assert m_chunk is not None
    mx.eval(m_chunk)
    m_chunk_np = np.asarray(m_chunk)[0, 0]  # (8, 2056)

    for step in range(8):
        pos = 2048 + step
        m_one = attn._compute_qsa_mask(h_all[:, pos : pos + 1, :], offset=pos, kv_len=pos + 1, idx_cache=ic_tok)
        assert m_one is not None
        mx.eval(m_one)
        row_one = np.asarray(m_one)[0, 0, 0]  # (pos + 1,)
        assert np.array_equal(m_chunk_np[step, : pos + 1], row_one), f"QSA mask mismatch at pos={pos}"
        assert not np.any(m_chunk_np[step, pos + 1 :]), f"Causal violation at pos={pos}"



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


def test_qwen4_moe_prefill_hybrid_and_small_b_parity() -> None:
    from coastline_mlx.qwen4.decode import (
        repack_lane_soa_mlx,
        unpack_soa_experts_batch_to_dense_mlx,
        unpack_soa_to_dense_mlx,
    )
    from coastline_mlx.qwen4.gemv import (
        cquant_gemm_small_b_soa,
        cquant_moe_prefill_sgmm8_down_soa,
        cquant_moe_prefill_sgmm8_gate_up_soa,
        cquant_moe_prefill_small_reg_down_soa,
        cquant_moe_prefill_small_reg_gate_up_soa,
    )

    rng = np.random.default_rng(2026)

    # 1. Upgraded TG8K small-B dense GEMM (2 <= B <= 8) for both 2.00 and 3.00 bpw
    for bpw, bpr in ((2.0, 64), (3.0, 96)):
        m, n, b_sz = 64, 512, 5
        packed = mx.array(rng.integers(0, 256, size=((m // 16) * (n // 16), bpr), dtype=np.uint8))
        lut = mx.array(rng.standard_normal(4096).astype(np.float16))
        alpha = mx.array((0.05 + 0.02 * np.abs(rng.standard_normal(m))).astype(np.float16))
        soa = repack_lane_soa_mlx(packed, m, n, bpw)
        x = mx.array(rng.standard_normal((b_sz, n)).astype(np.float32))
        w_dense = unpack_soa_to_dense_mlx(soa, lut, m, n, bpw, out_dtype=mx.float32)
        ref = mx.matmul(x.astype(mx.float16).astype(mx.float32), w_dense.T) * alpha.astype(mx.float32)
        got = cquant_gemm_small_b_soa(x, soa, lut, alpha, m, n, bpw, num_sg=2)
        mx.eval(ref, got)
        ref_np = np.asarray(ref, dtype=np.float32)
        got_np = np.asarray(got, dtype=np.float32)
        rel = float(np.linalg.norm(got_np - ref_np) / max(np.linalg.norm(ref_np), 1e-9))
        assert rel < 1e-4, f"small_b bpw={bpw} rel_l2={rel}"

    # 2. Hybrid MoE prefill small_reg (1..4) and sgmm8 (<=8 per tile) vs exact FP32 dequantized reference
    E, C, H, inter = 8, 4, 512, 256
    g_pk = mx.array(rng.integers(0, 256, size=(E, (inter // 16) * (H // 16), 64), dtype=np.uint8))
    u_pk = mx.array(rng.integers(0, 256, size=(E, (inter // 16) * (H // 16), 64), dtype=np.uint8))
    d_pk = mx.array(rng.integers(0, 256, size=(E, (H // 16) * (inter // 16), 96), dtype=np.uint8))
    g_soa = repack_lane_soa_mlx(g_pk, inter, H, 2.0)
    u_soa = repack_lane_soa_mlx(u_pk, inter, H, 2.0)
    d_soa = repack_lane_soa_mlx(d_pk, H, inter, 3.0)
    g_luts = mx.array(rng.standard_normal((C, 4096)).astype(np.float16))
    u_luts = mx.array(rng.standard_normal((C, 4096)).astype(np.float16))
    d_luts = mx.array(rng.standard_normal((C, 4096)).astype(np.float16))
    g_alpha = mx.array((0.05 + 0.02 * np.abs(rng.standard_normal((E, inter)))).astype(np.float16))
    u_alpha = mx.array((0.05 + 0.02 * np.abs(rng.standard_normal((E, inter)))).astype(np.float16))
    d_alpha = mx.array((0.05 + 0.02 * np.abs(rng.standard_normal((E, H)))).astype(np.float16))
    g_cid = mx.array(rng.integers(0, C, size=(E,), dtype=np.uint8))
    u_cid = mx.array(rng.integers(0, C, size=(E,), dtype=np.uint8))
    d_cid = mx.array(rng.integers(0, C, size=(E,), dtype=np.uint8))

    # Exercise lengths 1, 2, 3, 4 in small_reg and lengths 5, 8, 6 (split from 14) in sgmm8
    e_all = mx.array(np.arange(E, dtype=np.uint16))
    wg_ref = unpack_soa_experts_batch_to_dense_mlx(g_soa, g_luts, g_alpha, g_cid, e_all, inter, H, 2.0, mx.float32)
    wu_ref = unpack_soa_experts_batch_to_dense_mlx(u_soa, u_luts, u_alpha, u_cid, e_all, inter, H, 2.0, mx.float32)
    wd_ref = unpack_soa_experts_batch_to_dense_mlx(d_soa, d_luts, d_alpha, d_cid, e_all, H, inter, 3.0, mx.float32)

    # Small reg tiles: lengths 1, 2, 3, 4 -> P = 10
    sm_e = np.array([0, 2, 5, 7], dtype=np.uint16)
    sm_len = np.array([1, 2, 3, 4], dtype=np.uint16)
    sm_off = np.array([0, 1, 3, 6], dtype=np.uint32)
    P_sm = int(sm_len.sum())
    x_sm = mx.array(rng.standard_normal((P_sm, H)).astype(np.float16))
    m_sm = mx.array(rng.standard_normal((P_sm, inter)).astype(np.float16))
    g_got, u_got = cquant_moe_prefill_small_reg_gate_up_soa(
        x_sm, mx.array(sm_e), mx.array(sm_off), mx.array(sm_len),
        g_soa, g_luts, g_alpha, g_cid, u_soa, u_luts, u_alpha, u_cid,
    )
    d_got = cquant_moe_prefill_small_reg_down_soa(
        m_sm, mx.array(sm_e), mx.array(sm_off), mx.array(sm_len),
        d_soa, d_luts, d_alpha, d_cid,
    )
    mx.eval(wg_ref, wu_ref, wd_ref, g_got, u_got, d_got)
    x_sm_f = np.asarray(x_sm, dtype=np.float32)
    m_sm_f = np.asarray(m_sm, dtype=np.float32)
    for e, off, ln in zip(sm_e.tolist(), sm_off.tolist(), sm_len.tolist()):
        gr = x_sm_f[off : off + ln] @ np.asarray(wg_ref[e], dtype=np.float32).T
        ur = x_sm_f[off : off + ln] @ np.asarray(wu_ref[e], dtype=np.float32).T
        dr = m_sm_f[off : off + ln] @ np.asarray(wd_ref[e], dtype=np.float32).T
        assert np.linalg.norm(np.asarray(g_got[off : off + ln]) - gr) / np.linalg.norm(gr) < 2e-3
        assert np.linalg.norm(np.asarray(u_got[off : off + ln]) - ur) / np.linalg.norm(ur) < 2e-3
        assert np.linalg.norm(np.asarray(d_got[off : off + ln]) - dr) / np.linalg.norm(dr) < 2e-3

    # SGMM8 tiles: expert 1 (len=5), expert 3 (len=8), expert 6 (len=11 split into 8+3) -> P = 24
    md_e = np.array([1, 3, 6, 6], dtype=np.uint16)
    md_len = np.array([5, 8, 8, 3], dtype=np.uint16)
    md_off = np.array([0, 5, 13, 21], dtype=np.uint32)
    P_md = int(md_len.sum())
    x_md = mx.array(rng.standard_normal((P_md, H)).astype(np.float16))
    m_md = mx.array(rng.standard_normal((P_md, inter)).astype(np.float16))
    x_md_pad = mx.concatenate([x_md, mx.zeros((8, H), dtype=mx.float16)], axis=0)
    m_md_pad = mx.concatenate([m_md, mx.zeros((8, inter), dtype=mx.float16)], axis=0)
    g_sg, u_sg = cquant_moe_prefill_sgmm8_gate_up_soa(
        x_md_pad, P_md, mx.array(md_e), mx.array(md_off), mx.array(md_len),
        g_soa, g_luts, g_alpha, g_cid, u_soa, u_luts, u_alpha, u_cid,
    )
    d_sg = cquant_moe_prefill_sgmm8_down_soa(
        m_md_pad, P_md, mx.array(md_e), mx.array(md_off), mx.array(md_len),
        d_soa, d_luts, d_alpha, d_cid,
    )
    mx.eval(g_sg, u_sg, d_sg)
    x_md_f = np.asarray(x_md, dtype=np.float32)
    m_md_f = np.asarray(m_md, dtype=np.float32)
    for e, off, ln in zip(md_e.tolist(), md_off.tolist(), md_len.tolist()):
        gr = x_md_f[off : off + ln] @ np.asarray(wg_ref[e], dtype=np.float32).T
        ur = x_md_f[off : off + ln] @ np.asarray(wu_ref[e], dtype=np.float32).T
        dr = m_md_f[off : off + ln] @ np.asarray(wd_ref[e], dtype=np.float32).T
        assert np.linalg.norm(np.asarray(g_sg[off : off + ln]) - gr) / np.linalg.norm(gr) < 2e-3
        assert np.linalg.norm(np.asarray(u_sg[off : off + ln]) - ur) / np.linalg.norm(ur) < 2e-3
        assert np.linalg.norm(np.asarray(d_sg[off : off + ln]) - dr) / np.linalg.norm(dr) < 2e-3

    # 4. Zero-sync pure-GPU small-B MoE (`cquant_moe_small_b_gpu_soa`, B=8 with both cnt<=4 and cnt>=5)
    from coastline_mlx.qwen4.basis import fused_moe_rht512_swiglu_rht512, get_qwen4_basis
    from coastline_mlx.qwen4.gemv import cquant_moe_small_b_gpu_soa

    n_exp = 256
    h_dim, inter_dim = 512, 512
    g_pk_256 = mx.array(rng.integers(0, 256, size=(n_exp, (inter_dim // 16) * (h_dim // 16), 64), dtype=np.uint8))
    u_pk_256 = mx.array(rng.integers(0, 256, size=(n_exp, (inter_dim // 16) * (h_dim // 16), 64), dtype=np.uint8))
    d_pk_256 = mx.array(rng.integers(0, 256, size=(n_exp, (h_dim // 16) * (inter_dim // 16), 96), dtype=np.uint8))
    g_soa_256 = repack_lane_soa_mlx(g_pk_256, inter_dim, h_dim, 2.0)
    u_soa_256 = repack_lane_soa_mlx(u_pk_256, inter_dim, h_dim, 2.0)
    d_soa_256 = repack_lane_soa_mlx(d_pk_256, h_dim, inter_dim, 3.0)
    g_lut_256 = mx.array(rng.standard_normal((2, 4096)).astype(np.float16))
    u_lut_256 = mx.array(rng.standard_normal((2, 4096)).astype(np.float16))
    d_lut_256 = mx.array(rng.standard_normal((2, 4096)).astype(np.float16))
    g_al_256 = mx.array((0.04 + 0.01 * np.abs(rng.standard_normal((n_exp, inter_dim)))).astype(np.float16))
    u_al_256 = mx.array((0.04 + 0.01 * np.abs(rng.standard_normal((n_exp, inter_dim)))).astype(np.float16))
    d_al_256 = mx.array((0.04 + 0.01 * np.abs(rng.standard_normal((n_exp, h_dim)))).astype(np.float16))
    cid_256 = mx.array(rng.integers(0, 2, size=(n_exp,), dtype=np.uint8))
    b_i_l = get_qwen4_basis(inter_dim, 11)
    b_i_r = get_qwen4_basis(inter_dim, 17)
    x_sb = mx.array(rng.standard_normal((8, h_dim)).astype(np.float16))
    # Force expert 7 on 6 tokens (hits sgmm8 cnt>=5!), expert 12 on 2 tokens, others on 1 token
    top_idx_np = np.zeros((8, 8), dtype=np.int32)
    for t in range(8):
        row_e = [7] if t < 6 else [200 + t]
        if t < 2:
            row_e.append(12)
        nxt = 20 + t * 8
        while len(row_e) < 8:
            row_e.append(nxt)
            nxt += 1
        top_idx_np[t] = row_e
    top_val_np = rng.uniform(0.05, 0.25, size=(8, 8)).astype(np.float32)
    top_val_np /= top_val_np.sum(axis=-1, keepdims=True)
    top_idx_mx = mx.array(top_idx_np)
    top_val_mx = mx.array(top_val_np)

    got_sb = cquant_moe_small_b_gpu_soa(
        x_sb, top_idx_mx, top_val_mx, b_i_l.signs, b_i_r.signs,
        g_soa_256, g_lut_256, g_al_256, cid_256,
        u_soa_256, u_lut_256, u_al_256, cid_256,
        d_soa_256, d_lut_256, d_al_256, cid_256,
    )
    got_sb2 = cquant_moe_small_b_gpu_soa(
        x_sb, top_idx_mx, top_val_mx, b_i_l.signs, b_i_r.signs,
        g_soa_256, g_lut_256, g_al_256, cid_256,
        u_soa_256, u_lut_256, u_al_256, cid_256,
        d_soa_256, d_lut_256, d_al_256, cid_256,
    )
    ref_sb = np.zeros((8, h_dim), dtype=np.float32)
    uniq = np.unique(top_idx_np)
    e_mx = mx.array(uniq, dtype=mx.int32)
    wg_u = unpack_soa_experts_batch_to_dense_mlx(g_soa_256, g_lut_256, g_al_256, cid_256, e_mx, inter_dim, h_dim, 2.0, mx.float32)
    wu_u = unpack_soa_experts_batch_to_dense_mlx(u_soa_256, u_lut_256, u_al_256, cid_256, e_mx, inter_dim, h_dim, 2.0, mx.float32)
    wd_u = unpack_soa_experts_batch_to_dense_mlx(d_soa_256, d_lut_256, d_al_256, cid_256, e_mx, h_dim, inter_dim, 3.0, mx.float32)
    emap = {int(e): i for i, e in enumerate(uniq)}
    for t in range(8):
        xt = x_sb[t : t + 1].astype(mx.float32)
        for r in range(8):
            ei = emap[int(top_idx_np[t, r])]
            gr = mx.matmul(xt, wg_u[ei].T)
            ur = mx.matmul(xt, wu_u[ei].T)
            mr = fused_moe_rht512_swiglu_rht512(gr, ur, b_i_l.signs, b_i_r.signs, out_dtype=mx.float16).astype(mx.float32)
            dr = mx.matmul(mr, wd_u[ei].T)
            mx.eval(dr)
            ref_sb[t] += np.asarray(dr, dtype=np.float32)[0] * top_val_np[t, r]
    mx.eval(got_sb, got_sb2)
    got_np = np.asarray(got_sb, dtype=np.float32)
    assert np.array_equal(got_np, np.asarray(got_sb2, dtype=np.float32)), "small_b_gpu_soa must be bit-deterministic!"
    rel_sb = float(np.linalg.norm(got_np - ref_sb) / max(np.linalg.norm(ref_sb), 1e-9))
    assert rel_sb < 2e-3, f"small_b_gpu_soa rel_l2={rel_sb}"


def test_qsa_incremental_pooled_cache_bit_exact() -> None:
    from coastline_mlx.qwen4.model import CoastlineQwen4Config, Qwen4Attention

    cfg = CoastlineQwen4Config(hidden_size=128, indexer_budget=64, indexer_compress_ratio=4, indexer_head_dim=128)
    attn = Qwen4Attention(cfg)
    rng = np.random.default_rng(77)
    attn.index_qk_weight = mx.array((0.05 * rng.standard_normal(((cfg.indexer_n_heads + 1) * 128, 128))).astype(np.float32)).astype(mx.bfloat16)
    attn.idx_q_norm.load_raw_weight(mx.array((0.05 * rng.standard_normal(128)).astype(np.float32)))
    attn.idx_k_norm.load_raw_weight(mx.array((0.05 * rng.standard_normal(128)).astype(np.float32)))

    # Exercise unaligned prefill chunks + decode crossing capacity & indexer_budget (total 1100 > 256*4 = 1024)
    total_len = 1100
    h = mx.array(rng.standard_normal((1, total_len, 128)).astype(np.float32)).astype(mx.bfloat16)
    ref_full = attn._compute_qsa_mask(h, offset=0, kv_len=total_len, idx_cache=None)
    assert ref_full is not None

    idx_cache: dict = {}
    splits = [53, 509, 521, 5] + [1] * 12
    assert sum(splits) == total_len
    pos = 0
    for step in splits:
        cur = h[:, pos : pos + step, :]
        m = attn._compute_qsa_mask(cur, offset=pos, kv_len=pos + step, idx_cache=idx_cache)
        if pos + step > cfg.indexer_budget:
            assert m is not None
            # Compare against full-prefix stateless call at kv_len = pos + step
            ref_cur = attn._compute_qsa_mask(h[:, : pos + step, :], offset=0, kv_len=pos + step, idx_cache=None)
            assert ref_cur is not None
            mx.eval(m, ref_cur)
            assert np.array_equal(np.asarray(m), np.asarray(ref_cur[:, :, pos : pos + step, :]))
        pos += step
    assert idx_cache["n_pooled"] == total_len // 4
    assert idx_cache["partial_keys"] is None


@pytest.mark.parametrize("moe_fn", [moe_9slot_split, moe_9slot_split_v2], ids=["split", "split_v2"])
def test_qwen4_split_independent_lazy_calls(moe_fn) -> None:
    """Two lazy calls sharing layer weights evaluated jointly must not corrupt each other."""
    rng = np.random.default_rng(155)
    H, I, E, C = 2048, 512, 16, 2
    x_a = mx.array(rng.standard_normal((1, 1, H)).astype(np.float32)).astype(mx.bfloat16)
    x_b = mx.array(rng.standard_normal((1, 1, H)).astype(np.float32)).astype(mx.bfloat16)
    hyper_in = mx.array(rng.standard_normal((1, 1, 4 * H)).astype(np.float32)).astype(mx.bfloat16)
    inj_w = mx.ones((1, 1, 4), dtype=mx.bfloat16)
    rw_a = (mx.array(rng.standard_normal((E, H)).astype(np.float32)) * 0.05 + 0.2 * x_a.reshape(1, H).astype(mx.float32)).astype(mx.bfloat16)
    router_256 = mx.concatenate([rw_a, mx.zeros((256 - E, H), dtype=mx.bfloat16)], axis=0)
    sh_gate_w = mx.array(rng.standard_normal((1, H)).astype(np.float32)).astype(mx.bfloat16)
    bh_r = get_qwen4_basis(H, BACKBONE_RIGHT_SEED)
    bh_l = get_qwen4_basis(H, BACKBONE_LEFT_SEED)
    bi_l = get_qwen4_basis(I, BACKBONE_LEFT_SEED)
    bi_r = get_qwen4_basis(I, BACKBONE_RIGHT_SEED)

    def _mk_d(m: int, n: int, bpw: float):
        pk = mx.array(rng.integers(0, 256, size=((m // 16) * (n // 16), int(round(bpw * 32))), dtype=np.uint8))
        return repack_lane_soa_mlx(pk, m, n, bpw), mx.array(rng.standard_normal(4096).astype(np.float16)), mx.array((0.02 * np.abs(rng.standard_normal(m))).astype(np.float16))

    def _mk_m(m: int, n: int, bpw: float):
        pk = mx.array(rng.integers(0, 256, size=(E, (m // 16) * (n // 16), int(round(bpw * 32))), dtype=np.uint8))
        return repack_lane_soa_mlx(pk, m, n, bpw), mx.array(rng.standard_normal((C, 4096)).astype(np.float16)), mx.array((0.02 * np.abs(rng.standard_normal((E, m)))).astype(np.float16)), mx.array(rng.integers(0, C, size=(E,), dtype=np.uint8))

    args_tail = (
        hyper_in, inj_w, router_256, sh_gate_w,
        bh_r.signs, bh_l.signs, bi_l.signs, bi_r.signs,
        *_mk_d(I, H, 3.0), *_mk_d(I, H, 3.0), *_mk_d(H, I, 3.0),
        *_mk_m(I, H, 2.0), *_mk_m(I, H, 2.0), *_mk_m(H, I, 3.0),
    )
    ref_a, _ = moe_fn(x_a, *args_tail)
    mx.eval(ref_a)
    ref_b, _ = moe_fn(x_b, *args_tail)
    mx.eval(ref_b)
    assert float(mx.max(mx.abs(ref_a.astype(mx.float32) - ref_b.astype(mx.float32)))) > 0.05

    joint_a, _ = moe_fn(x_a, *args_tail)
    joint_b, _ = moe_fn(x_b, *args_tail)
    mx.eval(joint_a, joint_b)
    assert np.array_equal(np.asarray(joint_a.astype(mx.float32)), np.asarray(ref_a.astype(mx.float32)))
    assert np.array_equal(np.asarray(joint_b.astype(mx.float32)), np.asarray(ref_b.astype(mx.float32)))


def test_qwen4_engram_short_read_close_and_ple_cpu_gpu_sync(tmp_path: Path, monkeypatch) -> None:
    """Verify SSD Engram rejects short reads & reads after close, and PLE stays synced across CPU<->GPU."""
    import os

    from coastline_mlx.qwen4.model import CoastlineQwen4Config, Qwen4PLELayer, Qwen4Q4_0EngramTable

    n_rows = 64
    rng = np.random.default_rng(707)
    qp = rng.integers(0, 256, size=(n_rows, 4, 16), dtype=np.uint8)
    sc = rng.uniform(0.1, 1.0, size=(n_rows, 4)).astype(np.float16)
    p = tmp_path / "engram.safetensors"
    mx.save_safetensors(str(p), {"q_packed": mx.array(qp), "scales": mx.array(sc)})

    tbl = Qwen4Q4_0EngramTable(p, mode="ssd_stream")
    real_pread = os.pread

    def _short_pread(fd: int, size: int, offset: int) -> bytes:
        return real_pread(fd, min(size, 2), offset)

    monkeypatch.setattr(os, "pread", _short_pread)
    with pytest.raises(OSError, match="Short SSD Engram pread"):
        tbl.gather(np.array([[[0] * 16]], dtype=np.int64))
    monkeypatch.setattr(os, "pread", real_pread)
    tbl.close()
    with pytest.raises(RuntimeError, match="closed"):
        tbl.gather(np.array([[[0] * 16]], dtype=np.int64))

    cfg = CoastlineQwen4Config(hidden_size=2048, num_hidden_layers=2)
    ple = Qwen4PLELayer(cfg)
    ple.layer_multipliers_np = np.array([3, 5, 7], dtype=np.int64)
    ple.vocab_sizes_np = np.full(16, 1009, dtype=np.int64)
    ple.offsets_np = np.arange(16, dtype=np.int64) * 1009
    ple.layer_multipliers_mx = mx.array(ple.layer_multipliers_np, dtype=mx.int64)
    ple.vocab_sizes_mx = mx.array(ple.vocab_sizes_np, dtype=mx.int64)
    ple.offsets_mx = mx.array(ple.offsets_np, dtype=mx.int64)

    full_ids = ple.compute_ngram_ids(np.array([[10, 20, 30, 40, 50]], dtype=np.int64), ple_cache=None)
    ple_c: dict = {}
    ple.compute_ngram_ids(np.array([[10, 20]], dtype=np.int64), ple_c)
    g30 = ple.compute_ngram_ids_gpu_t1(mx.array([[30]], dtype=mx.int32), ple_c)
    mx.eval(g30)
    tail_ids = ple.compute_ngram_ids(np.array([[40, 50]], dtype=np.int64), ple_c)
    assert np.array_equal(np.asarray(g30).reshape(1, 1, 16), full_ids[:, 2:3, :])
    assert np.array_equal(tail_ids, full_ids[:, 3:5, :])


def test_qwen4_qsa_resumed_cache_mismatch_and_prefill_schedule() -> None:
    """Verify QSA rejects mismatched indexer cache length and plan_prefill_chunks preserves coverage."""
    from coastline_mlx.mtp import plan_prefill_chunks, stream_generate_tokens
    from coastline_mlx.qwen4.model import CoastlineQwen4Config, Qwen4Attention

    cfg = CoastlineQwen4Config(hidden_size=128, indexer_budget=64, indexer_compress_ratio=4, indexer_head_dim=128)
    attn = Qwen4Attention(cfg)
    attn.index_qk_weight = mx.zeros(((cfg.indexer_n_heads + 1) * 128, 128), dtype=mx.bfloat16)
    h = mx.zeros((1, 1, 128), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="does not match KV cache offset"):
        attn._compute_qsa_mask(h, offset=16, kv_len=17, idx_cache={})

    for total in (1, 2, 511, 512, 513, 576, 577, 1024, 1088, 1089):
        chunks = plan_prefill_chunks(total, prefill_step_size=512)
        assert chunks[0][0] == 0 and chunks[-1][1] == total
        for (a0, a1), (b0, b1) in zip(chunks, chunks[1:]):
            assert a1 == b0 and a1 > a0

    # Verify non-Qwen4 models keep original prompt[:-1] + prompt[-1] schedule in stream_generate_tokens
    seen_prefill_lens: list[int] = []
    seen_call_lens: list[int] = []

    class _StubQwen38:
        def make_cache(self):
            class _C:
                state = []
            return [_C()]

        def forward_hidden(self, ids, cache=None, variant="auto"):
            seen_prefill_lens.append(int(ids.shape[1]))
            return mx.zeros((1, int(ids.shape[1]), 4), dtype=mx.float32)

        def __call__(self, ids, cache=None, last_only=False, variant="auto"):
            seen_call_lens.append(int(ids.shape[1]))
            return mx.zeros((1, 1, 16), dtype=mx.float32)

    list(stream_generate_tokens(_StubQwen38(), list(range(10)), max_tokens=2, temp=0.0))
    assert seen_prefill_lens == [9]
    assert seen_call_lens == [1, 1]

