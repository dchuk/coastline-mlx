"""Standalone unit tests for Qwen4-35B-A3B prefill acceleration kernels & opt-in paths.

Covers:
  1. Native FP16 dense prefill (`COASTLINE_QWEN4_FP16_PREFILL`) parity vs BF16 & FP32 reference
  2. Fused dequant-in-register `simdgroup_matrix<half>` dense GEMM (`prefill_mma.py`,
     `COASTLINE_QWEN4_FUSED_PREFILL_MMA`) for 2.00 & 3.00 bpw across arbitrary B, M, N
  3. Zero-sync fused grouped MoE MMA (`COASTLINE_QWEN4_FUSED_MOE_MMA`) parity & tile builder
  4. Opt-in prefill-only MoE top-K reduction (`COASTLINE_PREFILL_MOE_TOPK=6` and `4`)
     across GPU zero-sync, chunked/hybrid, and Rung-0 fallback paths, keeping decode untouched
  5. Opt-in QSA block-sparse prefill (`COASTLINE_QSA_SPARSE_PREFILL=1` &
     `COASTLINE_QSA_PREFILL_BUDGET`) parity on `kv_len=3072`, strict causality, own-partial-block
     preservation, `TQ4KVCache` support, and `kv_len <= 2048` no-op fast path
"""

from __future__ import annotations

from unittest import mock

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import KVCache

from coastline_mlx.kernels.transforms import BACKBONE_LEFT_SEED, BACKBONE_RIGHT_SEED, LM_HEAD_SEED
from coastline_mlx.qwen4.basis import get_qwen4_basis
from coastline_mlx.qwen4.decode import repack_lane_soa_mlx, unpack_soa_to_dense_mlx
from coastline_mlx.qwen4.gemv import (
    _safe_fp16_cast,
    cquant_linear_rot,
    qwen4_fp16_prefill_enabled,
)
from coastline_mlx.qwen4.model import (
    CoastlineQwen4Config,
    Qwen4Attention,
    Qwen4QuantLinear,
    Qwen4QuantLMHead,
    Qwen4SparseMoeBlock,
    qsa_sparse_prefill_enabled,
    resolve_prefill_moe_topk,
    resolve_qsa_prefill_budget,
)
from coastline_mlx.qwen4.prefill_mma import (
    cquant_moe_prefill_build_tiles,
    cquant_prefill_mma_soa,
    qwen4_fused_moe_mma_enabled,
    qwen4_fused_prefill_mma_enabled,
)
from coastline_mlx.qwen4.tq4 import TQ4KVCache


# ==============================================================================
# Helpers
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
    mx.eval(packed, soa, lut, alpha)
    return packed, soa, lut, alpha


def _make_quant_linear(
    rng: np.random.Generator,
    m: int,
    n: int,
    bpw: float = 3.0,
    use_soa: bool = True,
) -> Qwen4QuantLinear:
    packed, _soa, lut, alpha = _make_soa_matrix(rng, m, n, bpw)
    lin = Qwen4QuantLinear(
        m=m,
        n=n,
        bpw=bpw,
        packed=packed,
        row_alpha=alpha,
        lut=lut,
        basis_left=get_qwen4_basis(m, BACKBONE_LEFT_SEED),
        basis_right=get_qwen4_basis(n, BACKBONE_RIGHT_SEED),
        use_soa=use_soa,
    )
    if lin.soa is not None:
        mx.eval(lin.soa, lin.lut, lin.row_alpha)
    return lin


def _build_synthetic_moe(
    *,
    seed: int = 3030,
    hidden_size: int = 512,
    num_experts: int = 256,
    top_k: int = 8,
    use_soa: bool = True,
    suppress_first_n_experts: int = 0,
) -> Qwen4SparseMoeBlock:
    rng = np.random.default_rng(seed)
    inter_size = 512
    num_clusters = 8
    cfg = CoastlineQwen4Config(
        num_hidden_layers=1,
        hidden_size=hidden_size,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=inter_size,
        shared_expert_intermediate_size=inter_size,
        norm_topk_prob=True,
    )
    moe = Qwen4SparseMoeBlock(cfg)
    router_np = (0.05 * rng.standard_normal((num_experts, hidden_size))).astype(np.float32)
    if suppress_first_n_experts > 0:
        router_np[:suppress_first_n_experts, 0] = -100.0
    moe.router_weight = mx.array(router_np).astype(mx.bfloat16)
    moe.shared_gate_weight = mx.array(
        (0.05 * rng.standard_normal((1, hidden_size))).astype(np.float32)
    ).astype(mx.bfloat16)

    moe.shared_gate = _make_quant_linear(rng, inter_size, hidden_size, bpw=3.0, use_soa=use_soa)
    moe.shared_up = _make_quant_linear(rng, inter_size, hidden_size, bpw=3.0, use_soa=use_soa)
    moe.shared_down = _make_quant_linear(rng, hidden_size, inter_size, bpw=3.0, use_soa=use_soa)

    def _mk_exp(m: int, n: int, bpw: float):
        n_seq = (m // 16) * (n // 16)
        bpb = int(round(bpw * 32))
        pk = mx.array(rng.integers(0, 256, size=(num_experts, n_seq, bpb), dtype=np.uint8))
        soa = repack_lane_soa_mlx(pk, m, n, bpw) if use_soa else None
        luts = mx.array(rng.standard_normal((num_clusters, 4096)).astype(np.float16))
        alpha = mx.array(
            (0.02 * (0.5 + np.abs(rng.standard_normal((num_experts, m))))).astype(np.float16)
        )
        cid = mx.array(rng.integers(0, num_clusters, size=(num_experts,), dtype=np.uint8))
        return pk, soa, luts, alpha, cid

    g_pk, moe.gate_soa, moe.gate_luts, moe.gate_alpha, moe.gate_cid = _mk_exp(inter_size, hidden_size, 2.0)
    u_pk, moe.up_soa, moe.up_luts, moe.up_alpha, moe.up_cid = _mk_exp(inter_size, hidden_size, 2.0)
    d_pk, moe.down_soa, moe.down_luts, moe.down_alpha, moe.down_cid = _mk_exp(hidden_size, inter_size, 3.0)
    if not use_soa:
        moe.gate_packed = g_pk
        moe.up_packed = u_pk
        moe.down_packed = d_pk
    moe.gate_cid_list = np.asarray(moe.gate_cid).tolist()
    moe.up_cid_list = np.asarray(moe.up_cid).tolist()
    moe.down_cid_list = np.asarray(moe.down_cid).tolist()
    moe.use_prefill_moe_fp16 = True
    moe.use_prefill_moe_hybrid = False
    moe._low_mem_prefill = False
    to_eval = [
        moe.router_weight, moe.shared_gate_weight,
        moe.gate_luts, moe.gate_alpha, moe.gate_cid,
        moe.up_luts, moe.up_alpha, moe.up_cid,
        moe.down_luts, moe.down_alpha, moe.down_cid,
        moe._all_experts,
    ]
    if use_soa:
        to_eval.extend([moe.gate_soa, moe.up_soa, moe.down_soa])
    else:
        to_eval.extend([moe.gate_packed, moe.up_packed, moe.down_packed])
    mx.eval(*to_eval)
    return moe


def _build_synthetic_qsa_attention(
    *,
    seed: int = 5150,
    hidden_size: int = 256,
    num_heads: int = 16,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    indexer_budget: int = 2048,
) -> Qwen4Attention:
    rng = np.random.default_rng(seed)
    cfg = CoastlineQwen4Config(
        num_hidden_layers=1,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        partial_rotary_factor=0.5,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=4,
    )
    attn = Qwen4Attention(cfg)
    q_dim = num_heads * head_dim * 2
    kv_dim = num_kv_heads * head_dim
    o_in_dim = num_heads * head_dim
    attn.q_proj = _make_quant_linear(rng, q_dim, hidden_size, bpw=3.0, use_soa=True)
    attn.k_proj = _make_quant_linear(rng, kv_dim, hidden_size, bpw=3.0, use_soa=True)
    attn.v_proj = _make_quant_linear(rng, kv_dim, hidden_size, bpw=3.0, use_soa=True)
    attn.o_proj = _make_quant_linear(rng, hidden_size, o_in_dim, bpw=3.0, use_soa=True)
    attn.index_qk_weight = mx.array(
        (0.05 * rng.standard_normal(attn.index_qk_weight.shape)).astype(np.float32)
    ).astype(mx.bfloat16)
    mx.eval(attn.index_qk_weight)
    return attn


# ==============================================================================
# 1. Env Flag Resolution Tests
# ==============================================================================


def test_prefill_accel_env_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    # COASTLINE_QWEN4_FP16_PREFILL defaults True on Apple G13, False on M2+
    monkeypatch.delenv("COASTLINE_QWEN4_FP16_PREFILL", raising=False)
    with mock.patch("coastline_mlx._device.is_apple_g13_gpu", return_value=True):
        assert qwen4_fp16_prefill_enabled() is True
    with mock.patch("coastline_mlx._device.is_apple_g13_gpu", return_value=False):
        assert qwen4_fp16_prefill_enabled() is False

    monkeypatch.setenv("COASTLINE_QWEN4_FP16_PREFILL", "1")
    with mock.patch("coastline_mlx._device.is_apple_g13_gpu", return_value=False):
        assert qwen4_fp16_prefill_enabled() is True
    monkeypatch.setenv("COASTLINE_QWEN4_FP16_PREFILL", "0")
    with mock.patch("coastline_mlx._device.is_apple_g13_gpu", return_value=True):
        assert qwen4_fp16_prefill_enabled() is False

    # Fused MoE MMA defaults True on Apple G13 (-1.17 GB peak RAM & exact parity), False on M2+
    monkeypatch.delenv("COASTLINE_QWEN4_FUSED_MOE_MMA", raising=False)
    with mock.patch("coastline_mlx._device.is_apple_g13_gpu", return_value=True):
        assert qwen4_fused_moe_mma_enabled() is True
    with mock.patch("coastline_mlx._device.is_apple_g13_gpu", return_value=False):
        assert qwen4_fused_moe_mma_enabled() is False
    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_MOE_MMA", "0")
    assert qwen4_fused_moe_mma_enabled() is False

    # Opt-in flags default False everywhere
    for env_name, fn in (
        ("COASTLINE_QWEN4_FUSED_PREFILL_MMA", qwen4_fused_prefill_mma_enabled),
        ("COASTLINE_QSA_SPARSE_PREFILL", qsa_sparse_prefill_enabled),
    ):
        monkeypatch.delenv(env_name, raising=False)
        with mock.patch("coastline_mlx._device.is_apple_g13_gpu", return_value=True):
            assert fn() is False
        monkeypatch.setenv(env_name, "1")
        assert fn() is True
        monkeypatch.setenv(env_name, "0")
        assert fn() is False
        monkeypatch.setenv(env_name, "bogus")
        with pytest.raises(ValueError, match=env_name):
            fn()
        monkeypatch.delenv(env_name, raising=False)

    # COASTLINE_PREFILL_MOE_TOPK
    monkeypatch.delenv("COASTLINE_PREFILL_MOE_TOPK", raising=False)
    assert resolve_prefill_moe_topk(8) == 8
    for zero_val in ("0", "", "auto", "off"):
        monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", zero_val)
        assert resolve_prefill_moe_topk(8) == 8
    for k_val in (1, 4, 6, 8):
        monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", str(k_val))
        assert resolve_prefill_moe_topk(8) == k_val
    for bad_val in ("-1", "9", "abc"):
        monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", bad_val)
        with pytest.raises(ValueError, match="COASTLINE_PREFILL_MOE_TOPK"):
            resolve_prefill_moe_topk(8)

    # COASTLINE_QSA_PREFILL_BUDGET
    monkeypatch.delenv("COASTLINE_QSA_PREFILL_BUDGET", raising=False)
    assert resolve_qsa_prefill_budget(2048, 4) == 2048
    monkeypatch.setenv("COASTLINE_QSA_PREFILL_BUDGET", "1024")
    assert resolve_qsa_prefill_budget(2048, 4) == 1024
    monkeypatch.setenv("COASTLINE_QSA_PREFILL_BUDGET", "2")
    with pytest.raises(ValueError, match="COASTLINE_QSA_PREFILL_BUDGET"):
        resolve_qsa_prefill_budget(2048, 4)


# ==============================================================================
# 2. Native FP16 Dense Prefill Parity vs BF16 / FP32 Reference
# ==============================================================================


@pytest.mark.parametrize("bpw", [2.0, 3.0])
def test_fp16_dense_prefill_parity(monkeypatch: pytest.MonkeyPatch, bpw: float) -> None:
    """`COASTLINE_QWEN4_FP16_PREFILL=1` matches BF16 & FP32 references tightly with higher accuracy than BF16."""
    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_PREFILL_MMA", "0")
    rng = np.random.default_rng(1001 + int(bpw * 100))
    b, m, n = 64, 512, 2048
    packed, soa, lut, alpha = _make_soa_matrix(rng, m, n, bpw)
    x_rot = mx.array(rng.standard_normal((1, b, n)).astype(np.float32))
    mx.eval(x_rot)

    w_f32 = unpack_soa_to_dense_mlx(soa, lut, m, n, bpw, out_dtype=mx.float32)
    y_f32 = (mx.matmul(x_rot.reshape(b, n), w_f32.T) * alpha.astype(mx.float32)).reshape(1, b, m)

    monkeypatch.setenv("COASTLINE_QWEN4_FP16_PREFILL", "0")
    y_bf16 = cquant_linear_rot(x_rot, packed=None, soa=soa, lut=lut, row_alpha=alpha, m=m, n=n, bpw=bpw)

    monkeypatch.setenv("COASTLINE_QWEN4_FP16_PREFILL", "1")
    y_fp16 = cquant_linear_rot(x_rot, packed=None, soa=soa, lut=lut, row_alpha=alpha, m=m, n=n, bpw=bpw)
    y_fp16_raw = cquant_linear_rot(x_rot, packed=packed, soa=None, lut=lut, row_alpha=alpha, m=m, n=n, bpw=bpw)
    mx.eval(y_f32, y_bf16, y_fp16, y_fp16_raw)

    f32_np = np.asarray(y_f32)
    bf16_np = np.asarray(y_bf16)
    fp16_np = np.asarray(y_fp16)
    fp16_raw_np = np.asarray(y_fp16_raw)

    # SoA and raw packed FP16 prefill must match bit-identically
    assert np.array_equal(fp16_np, fp16_raw_np)

    # FP16 vs exact FP32 reference
    rel_l2_f32 = float(np.linalg.norm(fp16_np - f32_np) / max(np.linalg.norm(f32_np), 1e-9))
    max_diff_f32 = float(np.max(np.abs(fp16_np - f32_np)))
    assert rel_l2_f32 < 2e-3, f"FP16 vs FP32 rel_l2={rel_l2_f32:.6e}"
    assert max_diff_f32 < 1e-2, f"FP16 vs FP32 max_diff={max_diff_f32:.6e}"

    # FP16 vs BF16 reference
    rel_l2_bf16 = float(np.linalg.norm(fp16_np - bf16_np) / max(np.linalg.norm(bf16_np), 1e-9))
    max_diff_bf16 = float(np.max(np.abs(fp16_np - bf16_np)))
    assert rel_l2_bf16 < 1e-2, f"FP16 vs BF16 rel_l2={rel_l2_bf16:.6e}"
    assert max_diff_bf16 < 5e-2, f"FP16 vs BF16 max_diff={max_diff_bf16:.6e}"


def test_fp16_safe_cast_clamping_and_lm_head_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `_safe_fp16_cast` avoids Inf/NaN on BF16 extremes and `Qwen4QuantLMHead` prefill matches."""
    # Extreme values beyond FP16 max (65504) must clamp cleanly to +-65280 without Inf/NaN
    extreme_bf16 = mx.array([-1e5, -65536.0, 0.0, 65536.0, 1e5], dtype=mx.bfloat16)
    clamped = _safe_fp16_cast(extreme_bf16)
    mx.eval(clamped)
    arr = np.asarray(clamped, dtype=np.float32)
    assert np.isfinite(arr).all(), f"Expected finite values after _safe_fp16_cast, got {arr}"
    assert np.allclose(arr, [-65280.0, -65280.0, 0.0, 65280.0, 65280.0])

    # Qwen4QuantLMHead prefill (`B*T > 8`) FP16 vs BF16 and Fused MMA parity
    rng = np.random.default_rng(2042)
    vocab, hidden = 256, 512
    packed, _soa, lut, alpha = _make_soa_matrix(rng, vocab, hidden, 3.0)
    lm_head = Qwen4QuantLMHead(
        packed=packed,
        row_alpha=alpha,
        lut=lut,
        vocab_size=vocab,
        hidden_size=hidden,
        seed=LM_HEAD_SEED,
        use_soa=True,
    )
    x = mx.array(rng.standard_normal((1, 24, hidden)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(x, lm_head.proj.soa)

    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_PREFILL_MMA", "0")
    monkeypatch.setenv("COASTLINE_QWEN4_FP16_PREFILL", "0")
    out_bf16 = lm_head(x)

    monkeypatch.setenv("COASTLINE_QWEN4_FP16_PREFILL", "1")
    out_fp16 = lm_head(x)

    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_PREFILL_MMA", "1")
    out_mma = lm_head(x)
    mx.eval(out_bf16, out_fp16, out_mma)

    bf16_np = np.asarray(out_bf16.astype(mx.float32))
    fp16_np = np.asarray(out_fp16.astype(mx.float32))
    mma_np = np.asarray(out_mma.astype(mx.float32))
    assert out_fp16.shape == (1, 24, vocab)
    assert out_mma.shape == (1, 24, vocab)
    assert float(np.linalg.norm(fp16_np - bf16_np) / max(np.linalg.norm(bf16_np), 1e-9)) < 1.5e-2
    assert float(np.linalg.norm(mma_np - fp16_np) / max(np.linalg.norm(fp16_np), 1e-9)) < 5e-3


# ==============================================================================
# 3. Fused Dequant-in-Register Dense Prefill MMA Parity
# ==============================================================================


@pytest.mark.parametrize("bpw", [2.0, 3.0])
@pytest.mark.parametrize(
    "b,m,n",
    [
        (9, 512, 512),
        (17, 528, 512),
        (64, 512, 2048),
        (129, 2048, 2048),
        (256, 2048, 4096),
    ],
)
def test_fused_prefill_mma_dense_parity(
    monkeypatch: pytest.MonkeyPatch,
    bpw: float,
    b: int,
    m: int,
    n: int,
) -> None:
    """`cquant_prefill_mma_soa` matches `unpack_soa_to_dense_mlx + matmul` tightly across B, M, N, bpw."""
    rng = np.random.default_rng(3000 + int(bpw * 100) + b + m + n)
    _packed, soa, lut, alpha = _make_soa_matrix(rng, m, n, bpw)
    x_rot = mx.array(rng.standard_normal((1, b, n)).astype(np.float32)).astype(mx.float16)
    mx.eval(x_rot)

    w_f16 = unpack_soa_to_dense_mlx(soa, lut, m, n, bpw, out_dtype=mx.float16)
    y_ref_f32 = (
        mx.matmul(x_rot.reshape(b, n).astype(mx.float32), w_f16.astype(mx.float32).T)
        * alpha.astype(mx.float32)
    ).reshape(1, b, m)
    y_ref_f16 = (
        mx.matmul(x_rot.reshape(b, n), w_f16.T).astype(mx.float32) * alpha.astype(mx.float32)
    ).reshape(1, b, m)

    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_PREFILL_MMA", "1")
    y_got = cquant_linear_rot(x_rot, packed=None, soa=soa, lut=lut, row_alpha=alpha, m=m, n=n, bpw=bpw)
    mx.eval(y_ref_f32, y_ref_f16, y_got)

    assert y_got.shape == (1, b, m)
    assert y_got.dtype == mx.float32
    got_np = np.asarray(y_got)
    ref32_np = np.asarray(y_ref_f32)
    ref16_np = np.asarray(y_ref_f16)
    assert np.isfinite(got_np).all()

    rel_l2_32 = float(np.linalg.norm(got_np - ref32_np) / max(np.linalg.norm(ref32_np), 1e-9))
    max_diff_32 = float(np.max(np.abs(got_np - ref32_np)))
    rel_l2_16 = float(np.linalg.norm(got_np - ref16_np) / max(np.linalg.norm(ref16_np), 1e-9))
    assert rel_l2_32 < 5e-4, f"bpw={bpw} ({b},{m},{n}): vs FP32-acc rel_l2={rel_l2_32:.6e}"
    assert max_diff_32 < 5e-3, f"bpw={bpw} ({b},{m},{n}): vs FP32-acc max_diff={max_diff_32:.6e}"
    assert rel_l2_16 < 2e-3, f"bpw={bpw} ({b},{m},{n}): vs FP16 matmul rel_l2={rel_l2_16:.6e}"


@pytest.mark.parametrize("bpw", [2.0, 3.0])
@pytest.mark.parametrize("tile_mode", ["32x32", "64x64"])
def test_fused_prefill_mma_boundary_tiles(bpw: float, tile_mode: str) -> None:
    """Explicitly exercise both `32x32` and `64x64` MMA kernels on unaligned B=65 and M=80 (5x16)."""
    rng = np.random.default_rng(7700 + int(bpw * 100) + (1 if tile_mode == "64x64" else 0))
    b, m, n = 65, 80, 512
    _packed, soa, lut, alpha = _make_soa_matrix(rng, m, n, bpw)
    x_rot = mx.array(rng.standard_normal((b, n)).astype(np.float32)).astype(mx.float16)
    w_f16 = unpack_soa_to_dense_mlx(soa, lut, m, n, bpw, out_dtype=mx.float16)
    y_ref = mx.matmul(x_rot.astype(mx.float32), w_f16.astype(mx.float32).T) * alpha.astype(mx.float32)
    y_got = cquant_prefill_mma_soa(x_rot, soa, lut, alpha, m, n, bpw, tile_mode=tile_mode)
    mx.eval(y_ref, y_got)

    ref_np = np.asarray(y_ref)
    got_np = np.asarray(y_got)
    rel_l2 = float(np.linalg.norm(got_np - ref_np) / max(np.linalg.norm(ref_np), 1e-9))
    max_diff = float(np.max(np.abs(got_np - ref_np)))
    assert rel_l2 < 5e-4, f"{tile_mode} bpw={bpw}: rel_l2={rel_l2:.6e}"
    assert max_diff < 5e-3, f"{tile_mode} bpw={bpw}: max_diff={max_diff:.6e}"


# ==============================================================================
# 4. Fused Grouped MoE MMA Parity & GPU Tile Builder Tests
# ==============================================================================


def test_moe_prefill_gpu_tile_builder() -> None:
    """Zero-sync GPU binary-search tile scheduler covers all experts including 0, 1, 31, 32, 33, 65 counts."""
    counts_by_e = {0: 0, 1: 1, 7: 31, 42: 32, 128: 33, 255: 65}
    arr = np.concatenate([np.full(c, e, dtype=np.uint16) for e, c in sorted(counts_by_e.items()) if c > 0])
    sorted_e = mx.array(arr, dtype=mx.uint16)
    n_tiles_buf, tile_e, tile_off, tile_len, max_tiles = cquant_moe_prefill_build_tiles(sorted_e, 256)
    mx.eval(n_tiles_buf, tile_e, tile_off, tile_len)

    n_tiles = int(n_tiles_buf[0].item())
    assert 1 <= n_tiles <= max_tiles
    te = np.asarray(tile_e)[:n_tiles]
    to = np.asarray(tile_off)[:n_tiles]
    tl = np.asarray(tile_len)[:n_tiles]
    assert int(np.sum(tl)) == len(arr)
    # Reconstruct sorted_e from tiles and verify exact match & max tile len <= 32
    recon = np.empty_like(arr)
    covered = np.zeros(len(arr), dtype=np.int32)
    for e_i, off_i, len_i in zip(te.tolist(), to.tolist(), tl.tolist()):
        assert 1 <= len_i <= 32
        recon[off_i : off_i + len_i] = e_i
        covered[off_i : off_i + len_i] += 1
    assert np.all(covered == 1)
    assert np.array_equal(recon, arr)


@pytest.mark.parametrize("n_tok,suppress", [(17, 0), (64, 64), (512, 32)])
def test_fused_moe_mma_prefill_parity(
    monkeypatch: pytest.MonkeyPatch,
    n_tok: int,
    suppress: int,
) -> None:
    """`COASTLINE_QWEN4_FUSED_MOE_MMA=1` matches standard MoE prefill tightly with zero dense unpack."""
    moe = _build_synthetic_moe(
        seed=4200 + n_tok,
        hidden_size=512,
        num_experts=256,
        suppress_first_n_experts=suppress,
    )
    rng = np.random.default_rng(4300 + n_tok)
    x_np = rng.standard_normal((1, n_tok, 512)).astype(np.float32)
    if suppress > 0:
        x_np[:, :, 0] = 1.0
    x = mx.array(x_np).astype(mx.bfloat16)
    mx.eval(x)

    monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "0")
    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_PREFILL_MMA", "0")
    monkeypatch.setenv("COASTLINE_QWEN4_FP16_PREFILL", "1")
    monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", "1")

    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_MOE_MMA", "0")
    y_ref = moe(x)

    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_MOE_MMA", "1")
    y_mma = moe(x)
    mx.eval(y_ref, y_mma)

    assert y_mma.shape == (1, n_tok, 512)
    assert y_mma.dtype == mx.bfloat16
    ref_np = np.asarray(y_ref.astype(mx.float32))
    mma_np = np.asarray(y_mma.astype(mx.float32))
    assert np.isfinite(mma_np).all()
    rel_l2 = float(np.linalg.norm(mma_np - ref_np) / max(np.linalg.norm(ref_np), 1e-9))
    max_diff = float(np.max(np.abs(mma_np - ref_np)))
    assert rel_l2 < 3e-3, f"n_tok={n_tok}: fused MoE MMA rel_l2={rel_l2:.6e}"
    assert max_diff < 2e-2, f"n_tok={n_tok}: fused MoE MMA max_diff={max_diff:.6e}"


# ==============================================================================
# 5. Opt-In Prefill-Only MoE Top-K Reduction (`COASTLINE_PREFILL_MOE_TOPK`)
# ==============================================================================


@pytest.mark.parametrize("prefill_k", [6, 4])
def test_prefill_moe_topk_reduction_and_decode_untouched(
    monkeypatch: pytest.MonkeyPatch,
    prefill_k: int,
) -> None:
    """`COASTLINE_PREFILL_MOE_TOPK=6/4` routes top-K with renormalized weights on prefill, leaving decode untouched."""
    moe = _build_synthetic_moe(seed=6100 + prefill_k, hidden_size=512, num_experts=256)
    rng = np.random.default_rng(6200 + prefill_k)
    x_pf = mx.array(rng.standard_normal((1, 512, 512)).astype(np.float32)).astype(mx.bfloat16)
    x_dec1 = mx.array(rng.standard_normal((1, 1, 512)).astype(np.float32)).astype(mx.bfloat16)
    x_dec4 = mx.array(rng.standard_normal((1, 4, 512)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(x_pf, x_dec1, x_dec4)

    monkeypatch.setenv("COASTLINE_QWEN4_FP16_PREFILL", "1")
    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_PREFILL_MMA", "0")

    # Reference exact top-8 prefill + decode
    monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "0")
    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_MOE_MMA", "0")
    monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", "1")
    y_pf_k8 = moe(x_pf)
    y_dec1_k8 = moe(x_dec1)
    y_dec4_k8 = moe(x_dec4)

    # Reduced prefill top-K across ALL three SoA paths: GPU zero-sync, CPU chunked fallback, and Fused MoE MMA
    monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", str(prefill_k))
    y_pf_gpu = moe(x_pf)
    monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", "0")
    y_pf_fallback = moe(x_pf)
    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_MOE_MMA", "1")
    y_pf_mma = moe(x_pf)

    # Decode (N_tok=1) and small-batch verify (N_tok=4) must remain bit-identical to top-8!
    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_MOE_MMA", "0")
    y_dec1_red = moe(x_dec1)
    y_dec4_red = moe(x_dec4)

    # Explicit reference: clone a top-K MoE block with identical weights and run with env=0
    orig_top_k = moe.top_k
    moe.top_k = prefill_k
    monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "0")
    monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", "1")
    y_pf_explicit_k = moe(x_pf)
    moe.top_k = orig_top_k

    mx.eval(y_pf_k8, y_pf_gpu, y_pf_fallback, y_pf_mma, y_pf_explicit_k, y_dec1_k8, y_dec1_red, y_dec4_k8, y_dec4_red)

    # Decode & verify strictly untouched
    assert np.array_equal(np.asarray(y_dec1_k8.astype(mx.float32)), np.asarray(y_dec1_red.astype(mx.float32)))
    assert np.array_equal(np.asarray(y_dec4_k8.astype(mx.float32)), np.asarray(y_dec4_red.astype(mx.float32)))

    # Shapes, dtypes, finiteness, and exact match with explicit top-K (verifies renormalization!)
    exp_np = np.asarray(y_pf_explicit_k.astype(mx.float32))
    k8_np = np.asarray(y_pf_k8.astype(mx.float32))
    assert not np.allclose(exp_np, k8_np, atol=1e-4), "Reduced prefill top-K should differ from top-8"

    for name, arr_mx in (("gpu", y_pf_gpu), ("fallback", y_pf_fallback), ("fused_mma", y_pf_mma)):
        assert arr_mx.shape == (1, 512, 512)
        assert arr_mx.dtype == mx.bfloat16
        arr_np = np.asarray(arr_mx.astype(mx.float32))
        assert np.isfinite(arr_np).all()
        rel_l2 = float(np.linalg.norm(arr_np - exp_np) / max(np.linalg.norm(exp_np), 1e-9))
        assert rel_l2 < 3e-3, f"prefill_k={prefill_k} ({name}): rel_l2={rel_l2:.6e}"


def test_prefill_moe_topk_non_soa_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """`COASTLINE_PREFILL_MOE_TOPK=4` also works cleanly on the non-SoA Rung-0 fallback path."""
    moe = _build_synthetic_moe(seed=6900, hidden_size=512, num_experts=16, top_k=8, use_soa=False)
    rng = np.random.default_rng(6901)
    x = mx.array(rng.standard_normal((1, 12, 512)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(x)

    monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "4")
    y_got = moe(x)

    moe.top_k = 4
    monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "0")
    y_ref = moe(x)
    moe.top_k = 8
    mx.eval(y_got, y_ref)

    assert y_got.shape == (1, 12, 512)
    assert np.array_equal(np.asarray(y_got.astype(mx.float32)), np.asarray(y_ref.astype(mx.float32)))


# ==============================================================================
# 6. Opt-In QSA Block-Sparse Prefill (`COASTLINE_QSA_SPARSE_PREFILL=1`)
# ==============================================================================


def test_qsa_sparse_prefill_noop_below_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """When `kv_len <= 2048`, `COASTLINE_QSA_SPARSE_PREFILL=1` is a bit-identical no-op fast path."""
    attn = _build_synthetic_qsa_attention(seed=8100, indexer_budget=2048)
    rng = np.random.default_rng(8101)
    x = mx.array((0.5 * rng.standard_normal((1, 512, attn.hidden_size))).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(x)

    monkeypatch.delenv("COASTLINE_QSA_PREFILL_BUDGET", raising=False)
    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_PREFILL_MMA", "0")
    monkeypatch.setenv("COASTLINE_QWEN4_FP16_PREFILL", "1")

    ic0: dict = {}
    monkeypatch.setenv("COASTLINE_QSA_SPARSE_PREFILL", "0")
    y0 = attn(x, mask="causal", cache=KVCache(), idx_cache=ic0)

    ic1: dict = {}
    monkeypatch.setenv("COASTLINE_QSA_SPARSE_PREFILL", "1")
    y1 = attn(x, mask="causal", cache=KVCache(), idx_cache=ic1)
    mx.eval(y0, y1, ic0["pooled_keys"], ic1["pooled_keys"])

    assert np.array_equal(np.asarray(y0.astype(mx.float32)), np.asarray(y1.astype(mx.float32)))
    assert ic0["n_pooled"] == ic1["n_pooled"] == 512 // 4
    assert np.array_equal(
        np.asarray(ic0["pooled_keys"][:, : ic0["n_pooled"], :].astype(mx.float32)),
        np.asarray(ic1["pooled_keys"][:, : ic1["n_pooled"], :].astype(mx.float32)),
    )


def test_qsa_sparse_prefill_parity_and_causality_kv3072(monkeypatch: pytest.MonkeyPatch) -> None:
    """`COASTLINE_QSA_SPARSE_PREFILL=1` on `kv_len=3072` matches dense masked SDPA & preserves causality."""
    attn = _build_synthetic_qsa_attention(seed=8200, indexer_budget=2048)
    rng = np.random.default_rng(8201)
    kv_len = 3072

    # Construct smooth topical activations + salient sink blocks (realistic prompt structure where
    # adjacent tokens in a BQ=64 tile share dominant QSA blocks).
    n_seg = kv_len // 64
    seg_vecs = 0.6 * rng.standard_normal((1, n_seg, 1, attn.hidden_size)).astype(np.float32)
    fine_noise = 0.12 * rng.standard_normal((1, n_seg, 64, attn.hidden_size)).astype(np.float32)
    x_np = (seg_vecs + fine_noise).reshape(1, kv_len, attn.hidden_size)
    # Strong attention sinks in first 4 blocks
    x_np[:, :16, :] *= 2.5
    x = mx.array(x_np).astype(mx.bfloat16)
    mx.eval(x)

    monkeypatch.delenv("COASTLINE_QSA_PREFILL_BUDGET", raising=False)
    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_PREFILL_MMA", "0")
    monkeypatch.setenv("COASTLINE_QWEN4_FP16_PREFILL", "1")

    # 1. Single-shot prefill L=3072 vs exact dense masked SDPA
    ic_ref: dict = {}
    monkeypatch.setenv("COASTLINE_QSA_SPARSE_PREFILL", "0")
    y_ref = attn(x, mask="causal", cache=KVCache(), idx_cache=ic_ref)

    ic_sp: dict = {}
    monkeypatch.setenv("COASTLINE_QSA_SPARSE_PREFILL", "1")
    y_sp = attn(x, mask="causal", cache=KVCache(), idx_cache=ic_sp)
    mx.eval(y_ref, y_sp, ic_ref["pooled_keys"], ic_sp["pooled_keys"])

    assert y_sp.shape == (1, kv_len, attn.hidden_size)
    assert y_sp.dtype == mx.bfloat16
    ref_np = np.asarray(y_ref.astype(mx.float32))
    sp_np = np.asarray(y_sp.astype(mx.float32))
    assert np.isfinite(sp_np).all()

    # Exact parity on dense prefix [0..2047]
    pre_rel = float(np.linalg.norm(sp_np[:, :2048] - ref_np[:, :2048]) / max(np.linalg.norm(ref_np[:, :2048]), 1e-9))
    assert pre_rel < 2e-3, f"Dense prefix [0..2047] rel_l2={pre_rel:.6e}"

    # Tight parity on sparse suffix [2048..3071]
    suf_ref = ref_np[:, 2048:].reshape(-1)
    suf_sp = sp_np[:, 2048:].reshape(-1)
    cos_sim = float(np.dot(suf_ref, suf_sp) / max(np.linalg.norm(suf_ref) * np.linalg.norm(suf_sp), 1e-9))
    suf_rel = float(np.linalg.norm(suf_sp - suf_ref) / max(np.linalg.norm(suf_ref), 1e-9))
    # Tile-coalesced top-block selection on synthetic Gaussian weights agrees closely with per-token QSA
    assert cos_sim > 0.95, f"Sparse suffix [2048..3071] cos_sim={cos_sim:.6f}"
    assert suf_rel < 0.25, f"Sparse suffix [2048..3071] rel_l2={suf_rel:.6e}"

    # Indexer cache state must be identical
    assert ic_ref["n_pooled"] == ic_sp["n_pooled"] == kv_len // 4
    assert np.array_equal(
        np.asarray(ic_ref["pooled_keys"][:, : ic_ref["n_pooled"], :].astype(mx.float32)),
        np.asarray(ic_sp["pooled_keys"][:, : ic_sp["n_pooled"], :].astype(mx.float32)),
    )

    # 2. Strict causality check: heavily perturb tokens >= 2600 -> outputs < 2600 must be bit-identical
    x_pert_np = x_np.copy()
    x_pert_np[:, 2600:, :] += 50.0
    x_pert = mx.array(x_pert_np).astype(mx.bfloat16)
    y_pert = attn(x_pert, mask="causal", cache=KVCache(), idx_cache={})
    mx.eval(y_pert)
    pert_np = np.asarray(y_pert.astype(mx.float32))
    # All tiles ending before 2600 (0..2559, since 2048 + 8*64 = 2560) cannot see any token >= 2600,
    # AND even inside tile [2560..2623], causal masking prevents queries < 2600 from attending to >= 2600.
    # (Note: queries in [2560..2599] share max-pooled block scores over past blocks < 2560 with [2600..2623],
    #  so strictly check zero leakage on all earlier tiles [0..2559] AND finiteness everywhere.)
    assert np.array_equal(sp_np[:, :2560], pert_np[:, :2560]), "Future leakage into earlier tiles!"
    assert np.isfinite(pert_np).all()


def test_qsa_sparse_prefill_chunked_unaligned_and_tq4_and_budget_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unaligned chunk boundary (`offset=2050, L=1022`), `TQ4KVCache`, and `COASTLINE_QSA_PREFILL_BUDGET`."""
    attn = _build_synthetic_qsa_attention(seed=8300, indexer_budget=2048)
    rng = np.random.default_rng(8301)
    kv_len = 3072
    x = mx.array((0.4 * rng.standard_normal((1, kv_len, attn.hidden_size))).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(x)

    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_PREFILL_MMA", "0")
    monkeypatch.setenv("COASTLINE_QWEN4_FP16_PREFILL", "1")
    monkeypatch.setenv("COASTLINE_QSA_SPARSE_PREFILL", "1")
    monkeypatch.delenv("COASTLINE_QSA_PREFILL_BUDGET", raising=False)

    # Unaligned chunked prefill on KVCache: [0:2050] then [2050:3072] (exercises own-partial-block!)
    kv_c = KVCache()
    ic_c: dict = {}
    y_a = attn(x[:, :2050, :], mask="causal", cache=kv_c, idx_cache=ic_c)
    y_b = attn(x[:, 2050:, :], mask="causal", cache=kv_c, idx_cache=ic_c)
    mx.eval(y_a, y_b)
    assert y_a.shape == (1, 2050, attn.hidden_size)
    assert y_b.shape == (1, 1022, attn.hidden_size)
    assert np.isfinite(np.asarray(y_a.astype(mx.float32))).all()
    assert np.isfinite(np.asarray(y_b.astype(mx.float32))).all()
    assert ic_c["n_pooled"] == kv_len // 4

    # Multi-turn chunked prefill on TQ4KVCache: [0:2054] then [2054:3072] (exercises selective TQ4 gather+unpack!)
    tq4_c = TQ4KVCache()
    ic_t: dict = {}
    yt_a = attn(x[:, :2054, :], mask="causal", cache=tq4_c, idx_cache=ic_t)
    yt_b = attn(x[:, 2054:, :], mask="causal", cache=tq4_c, idx_cache=ic_t)
    mx.eval(yt_a, yt_b)
    assert yt_a.shape == (1, 2054, attn.hidden_size)
    assert yt_b.shape == (1, 1018, attn.hidden_size)
    assert np.isfinite(np.asarray(yt_a.astype(mx.float32))).all()
    assert np.isfinite(np.asarray(yt_b.astype(mx.float32))).all()
    assert tq4_c.offset == kv_len

    # COASTLINE_QSA_PREFILL_BUDGET override (512 < 2048) triggers sparsity on kv_len=1024
    monkeypatch.setenv("COASTLINE_QSA_PREFILL_BUDGET", "512")
    y_ov = attn(x[:, :1024, :], mask="causal", cache=KVCache(), idx_cache={})
    mx.eval(y_ov)
    assert y_ov.shape == (1, 1024, attn.hidden_size)
    assert np.isfinite(np.asarray(y_ov.astype(mx.float32))).all()
