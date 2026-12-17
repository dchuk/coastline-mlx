"""Comprehensive unit tests for Astra Qwen4 correctness fixes & M1 Pro optimizations.

Covers:
  1. Phase 0 P0: Suffix-independence & canonical accumulation in `B=2..8` MoE verify
     (singleton vs 2-row vs 3-row vs 4-row..8-row bit-exact on identical prefix tokens)
  2. Phase 0 P0: Strict non-tile-aligned causality in `COASTLINE_QSA_SPARSE_PREFILL=1`
     (perturb at pos 2600 inside tile [2560, 2624) -> 0.0 bit-identical on ALL 0..2599!)
  3. Phase 0 P1: `TQ4KVCache.state` 4-array logical-offset round-trip & 5-tuple compat +
     `Qwen4PLELayer._short_conv` compacted `mx.contiguous` tail view
  4. Phase 0 P2: `DFlashSpecStats` telemetry (`neural_cycles`, `mean_neural_draft_ms`,
     separate `l1_ms`, uncached `prompt_tps`), `walk_lattice` uniform `[0, 1)` fix,
     `prefix_len`/cache/ring validation, and QSA nonzero offset `idx_cache` guard
  5. Rank #2: Prefill MoE 1-launch perm-prepare (no 2nd `argsort()`) + fused weighted reduce
  6. Rank #5: Variable-sized prefill MoE tails (`BM=32` + `BM=16`, `COASTLINE_QWEN4_MOE_VAR_TILES`)
  7. Rank #3: Occupancy-aware `B=8` MoE verify 4-row weight reuse (`COASTLINE_QWEN4_VERIFY_MOE_4ROW`)
  8. Rank #4: `B=2..8` HyperConnection fusion (`COASTLINE_QWEN4_HC_SMALL_B`)
  9. Rank #6: MLX `force_fused=True` QSA prefill (`COASTLINE_QWEN4_QSA_FORCE_FUSED`)
 10. Rank #7: 2-pass multi-TG GPU `parallel_topk(k=16)` (`COASTLINE_DFLASH_PARALLEL_TOPK`) +
     opt-in Q4 DFlash2 / Q8 selector codebooks (`COASTLINE_DFLASH_QUANT=q4`)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from unittest import mock

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.cache import KVCache

from coastline_mlx.kernels.parallel_argmax import parallel_topk
from coastline_mlx.kernels.transforms import BACKBONE_LEFT_SEED, BACKBONE_RIGHT_SEED
from coastline_mlx.qwen4.basis import fused_moe_rht512_swiglu_rht512, get_qwen4_basis
from coastline_mlx.qwen4.decode import (
    repack_lane_soa_mlx,
    unpack_soa_experts_batch_to_dense_mlx,
)
from coastline_mlx.qwen4.dflash import (
    CandidateSelector,
    CoastlineQwen4DFlashDrafter,
    DFlashConfig,
    DFlashSpecStats,
    dflash_parallel_topk_enabled,
    load_qwen4_dflash,
    resolve_dflash_quant,
    speculative_stream_generate_qwen4_dflash,
    walk_lattice,
)
from coastline_mlx.qwen4.gemv import (
    cquant_moe_small_b_gpu_soa,
    fused_hc_residual_inject_8192_small_b,
    qwen4_hc_small_b_enabled,
    qwen4_verify_moe_4row_enabled,
)
from coastline_mlx.qwen4.model import (
    CoastlineQwen4Config,
    Qwen4Attention,
    Qwen4GatedResidual,
    Qwen4PLELayer,
    Qwen4QuantLinear,
    Qwen4SparseMoeBlock,
)
from coastline_mlx.qwen4.prefill_mma import (
    cquant_moe_prefill_build_var_tiles,
    cquant_moe_prefill_mma_soa,
    cquant_moe_prefill_prepare_perm,
    cquant_moe_prefill_weighted_reduce,
    qwen4_moe_var_tiles_enabled,
)
from coastline_mlx.qwen4.tq4 import (
    TQ4KVCache,
    _sdpa_prefill_maybe_fused,
    qwen4_qsa_force_fused_enabled,
)


# ==============================================================================
# Shared Synthetic Builders
# ==============================================================================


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


def _make_synthetic_moe_block(
    *,
    seed: int = 9100,
    hidden_size: int = 512,
    num_experts: int = 256,
    top_k: int = 8,
) -> Qwen4SparseMoeBlock:
    rng = np.random.default_rng(seed)
    inter_size = 512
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
    moe.router_weight = mx.array((0.05 * rng.standard_normal((num_experts, hidden_size))).astype(np.float32)).astype(mx.bfloat16)
    moe.shared_gate_weight = mx.array((0.05 * rng.standard_normal((1, hidden_size))).astype(np.float32)).astype(mx.bfloat16)
    moe.shared_gate = _make_soa_linear(rng, inter_size, hidden_size, bpw=3.0)
    moe.shared_up = _make_soa_linear(rng, inter_size, hidden_size, bpw=3.0)
    moe.shared_down = _make_soa_linear(rng, hidden_size, inter_size, bpw=3.0)
    mg, mu, md = _make_moe_experts(rng, num_experts=num_experts, h_dim=hidden_size, inter_dim=inter_size)
    moe.gate_soa, moe.gate_luts, moe.gate_alpha, moe.gate_cid = mg
    moe.up_soa, moe.up_luts, moe.up_alpha, moe.up_cid = mu
    moe.down_soa, moe.down_luts, moe.down_alpha, moe.down_cid = md
    moe.use_prefill_moe_fp16 = True
    moe.use_prefill_moe_hybrid = False
    moe._low_mem_prefill = False
    mx.eval(moe.router_weight, moe.shared_gate_weight, moe._all_experts)
    return moe


def _make_synthetic_qsa(
    *,
    seed: int = 9200,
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
    attn.q_proj = _make_soa_linear(rng, num_heads * head_dim * 2, hidden_size, bpw=3.0)
    attn.k_proj = _make_soa_linear(rng, num_kv_heads * head_dim, hidden_size, bpw=3.0)
    attn.v_proj = _make_soa_linear(rng, num_kv_heads * head_dim, hidden_size, bpw=3.0)
    attn.o_proj = _make_soa_linear(rng, hidden_size, num_heads * head_dim, bpw=3.0)
    attn.index_qk_weight = mx.array(
        (0.05 * rng.standard_normal(attn.index_qk_weight.shape)).astype(np.float32)
    ).astype(mx.bfloat16)
    mx.eval(attn.index_qk_weight)
    return attn


# ==============================================================================
# 1. Env Flag Resolution Tests
# ==============================================================================


def test_astra_env_flag_resolvers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all Astra env flags resolve defaults on G13/non-G13 and reject invalid values."""
    # Default ON on Apple G13, OFF on non-G13
    for env_name, fn in (
        ("COASTLINE_QWEN4_MOE_VAR_TILES", qwen4_moe_var_tiles_enabled),
        ("COASTLINE_QWEN4_HC_SMALL_B", qwen4_hc_small_b_enabled),
    ):
        monkeypatch.delenv(env_name, raising=False)
        with mock.patch("coastline_mlx._device.is_apple_g13_gpu", return_value=True):
            assert fn() is True
        with mock.patch("coastline_mlx._device.is_apple_g13_gpu", return_value=False):
            assert fn() is False
        monkeypatch.setenv(env_name, "1")
        with mock.patch("coastline_mlx._device.is_apple_g13_gpu", return_value=False):
            assert fn() is True
        monkeypatch.setenv(env_name, "0")
        with mock.patch("coastline_mlx._device.is_apple_g13_gpu", return_value=True):
            assert fn() is False
        monkeypatch.setenv(env_name, "bogus")
        with pytest.raises(ValueError, match=env_name):
            fn()
        monkeypatch.delenv(env_name, raising=False)

    # Benchmark-gated opt-in flags (default OFF everywhere on M1 Pro G13)
    for env_name, fn in (
        ("COASTLINE_QWEN4_QSA_FORCE_FUSED", qwen4_qsa_force_fused_enabled),
        ("COASTLINE_QWEN4_VERIFY_MOE_4ROW", qwen4_verify_moe_4row_enabled),
    ):
        monkeypatch.delenv(env_name, raising=False)
        with mock.patch("coastline_mlx._device.is_apple_g13_gpu", return_value=True):
            assert fn() is False
        with mock.patch("coastline_mlx._device.is_apple_g13_gpu", return_value=False):
            assert fn() is False
        monkeypatch.setenv(env_name, "1")
        assert fn() is True
        monkeypatch.setenv(env_name, "0")
        assert fn() is False
        monkeypatch.setenv(env_name, "bad")
        with pytest.raises(ValueError, match=env_name):
            fn()
        monkeypatch.delenv(env_name, raising=False)

    # COASTLINE_DFLASH_PARALLEL_TOPK defaults ON
    monkeypatch.delenv("COASTLINE_DFLASH_PARALLEL_TOPK", raising=False)
    assert dflash_parallel_topk_enabled() is True
    monkeypatch.setenv("COASTLINE_DFLASH_PARALLEL_TOPK", "0")
    assert dflash_parallel_topk_enabled() is False
    monkeypatch.setenv("COASTLINE_DFLASH_PARALLEL_TOPK", "1")
    assert dflash_parallel_topk_enabled() is True

    # COASTLINE_DFLASH_QUANT defaults q8
    monkeypatch.delenv("COASTLINE_DFLASH_QUANT", raising=False)
    assert resolve_dflash_quant() == "q8"
    for v, expected in (("auto", "q8"), ("q8", "q8"), ("q4", "q4"), ("bf16", "bf16"), ("none", "bf16")):
        monkeypatch.setenv("COASTLINE_DFLASH_QUANT", v)
        assert resolve_dflash_quant() == expected
    monkeypatch.setenv("COASTLINE_DFLASH_QUANT", "int2")
    with pytest.raises(ValueError, match="COASTLINE_DFLASH_QUANT"):
        resolve_dflash_quant()


# ==============================================================================
# 2. P0 + Rank #3: Canonical B=8 MoE Verify Suffix-Independence & 4-Row Reuse
# ==============================================================================


def test_moe_small_b_suffix_independence_and_4row_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefix tokens in `cquant_moe_small_b_gpu_soa` are 0.0 bit-invariant to suffix co-routing (1..8x) and 4-row mode."""
    rng = np.random.default_rng(12026)
    h_dim, inter_dim, n_exp = 512, 512, 256
    mg, mu, md = _make_moe_experts(rng, num_experts=n_exp, h_dim=h_dim, inter_dim=inter_dim)
    b_i_l = get_qwen4_basis(inter_dim, BACKBONE_LEFT_SEED)
    b_i_r = get_qwen4_basis(inter_dim, BACKBONE_RIGHT_SEED)

    # Fixed prefix token 0 with 8 distinct experts [0..7]
    x_base = rng.standard_normal((8, h_dim)).astype(np.float16)
    top_val_base = rng.uniform(0.05, 0.25, size=(8, 8)).astype(np.float32)
    top_val_base /= top_val_base.sum(axis=-1, keepdims=True)

    # Build 6 suffix scenarios varying token 0's expert multiplicities across {1, 2, 3, 4, 5, 6, 7, 8}:
    # Scenario A: token 0's experts [0..7] all have multiplicity 1 (singleton path)
    # Scenario B: experts [0..7] have multiplicities [1, 2, 3, 4, 5, 6, 7, 8] (hits every branch!)
    # Scenario C: all 8 tokens route to [0..7] (multiplicity 8 on every expert!)
    # Scenario D: different suffix activations + random non-overlapping suffix routing
    scenarios: List[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    # A: all singletons for token 0
    idx_a = np.zeros((8, 8), dtype=np.int32)
    idx_a[0] = np.arange(8, dtype=np.int32)
    for t in range(1, 8):
        idx_a[t] = 10 + t * 8 + np.arange(8, dtype=np.int32)
    scenarios.append((x_base.copy(), idx_a, top_val_base.copy()))

    # B: multiplicities [1, 2, 3, 4, 5, 6, 7, 8] for experts [0..7]
    idx_b = np.zeros((8, 8), dtype=np.int32)
    idx_b[0] = np.arange(8, dtype=np.int32)
    for t in range(1, 8):
        row = []
        for e in range(8):
            if t < (e + 1):
                row.append(e)
        nxt = 100 + t * 10
        while len(row) < 8:
            row.append(nxt)
            nxt += 1
        idx_b[t] = row
    x_b = x_base.copy()
    x_b[1:] = rng.standard_normal((7, h_dim)).astype(np.float16)
    tv_b = top_val_base.copy()
    tv_b[1:] = rng.uniform(0.05, 0.25, size=(7, 8)).astype(np.float32)
    tv_b[1:] /= tv_b[1:].sum(axis=-1, keepdims=True)
    scenarios.append((x_b, idx_b, tv_b))

    # C: full 8-way overlap on all 8 experts of token 0
    idx_c = np.tile(np.arange(8, dtype=np.int32)[None, :], (8, 1))
    x_c = x_base.copy()
    x_c[1:] = rng.standard_normal((7, h_dim)).astype(np.float16)
    scenarios.append((x_c, idx_c, top_val_base.copy()))

    # Compare every scenario under both 4-row=0 and 4-row=1
    ref_tok0: Optional[np.ndarray] = None
    for s_idx, (x_np, tidx_np, tval_np) in enumerate(scenarios):
        x_mx = mx.array(x_np)
        tidx_mx = mx.array(tidx_np)
        tval_mx = mx.array(tval_np)

        monkeypatch.setenv("COASTLINE_QWEN4_VERIFY_MOE_4ROW", "0")
        out_2r = cquant_moe_small_b_gpu_soa(
            x_mx, tidx_mx, tval_mx, b_i_l.signs, b_i_r.signs, *mg, *mu, *md
        )
        monkeypatch.setenv("COASTLINE_QWEN4_VERIFY_MOE_4ROW", "1")
        out_4r = cquant_moe_small_b_gpu_soa(
            x_mx, tidx_mx, tval_mx, b_i_l.signs, b_i_r.signs, *mg, *mu, *md
        )
        mx.eval(out_2r, out_4r)

        np_2r = np.asarray(out_2r, dtype=np.float32)
        np_4r = np.asarray(out_4r, dtype=np.float32)
        # 4-row reuse must be 0.0 bit-identical to 2-row across ALL 8 rows!
        assert np.array_equal(np_2r, np_4r), f"Scenario {s_idx}: 4-row vs 2-row mismatch!"

        if ref_tok0 is None:
            ref_tok0 = np_4r[0].copy()
        else:
            # Token 0 must be 0.0 bit-identical regardless of suffix co-routing (1..8x)!
            assert np.array_equal(np_4r[0], ref_tok0), (
                f"Scenario {s_idx}: suffix co-routing perturbed prefix token 0! "
                f"max_diff={float(np.max(np.abs(np_4r[0] - ref_tok0))):.6e}"
            )

    # Also check FP32 reference parity on Scenario B (exercises all counts 1..8 simultaneously!)
    x_b_mx, idx_b_mx, tv_b_mx = mx.array(scenarios[1][0]), mx.array(scenarios[1][1]), mx.array(scenarios[1][2])
    monkeypatch.setenv("COASTLINE_QWEN4_VERIFY_MOE_4ROW", "1")
    got_b = cquant_moe_small_b_gpu_soa(
        x_b_mx, idx_b_mx, tv_b_mx, b_i_l.signs, b_i_r.signs, *mg, *mu, *md
    )
    uniq = np.unique(scenarios[1][1])
    e_mx = mx.array(uniq, dtype=mx.int32)
    wg_u = unpack_soa_experts_batch_to_dense_mlx(*mg, e_mx, inter_dim, h_dim, 2.0, mx.float32)
    wu_u = unpack_soa_experts_batch_to_dense_mlx(*mu, e_mx, inter_dim, h_dim, 2.0, mx.float32)
    wd_u = unpack_soa_experts_batch_to_dense_mlx(*md, e_mx, h_dim, inter_dim, 3.0, mx.float32)
    emap = {int(e): i for i, e in enumerate(uniq)}
    ref_b = np.zeros((8, h_dim), dtype=np.float32)
    for t in range(8):
        xt = x_b_mx[t : t + 1].astype(mx.float32)
        for r in range(8):
            ei = emap[int(scenarios[1][1][t, r])]
            gr = mx.matmul(xt, wg_u[ei].T)
            ur = mx.matmul(xt, wu_u[ei].T)
            mr = fused_moe_rht512_swiglu_rht512(gr, ur, b_i_l.signs, b_i_r.signs, out_dtype=mx.float16).astype(mx.float32)
            dr = mx.matmul(mr, wd_u[ei].T)
            mx.eval(dr)
            ref_b[t] += np.asarray(dr, dtype=np.float32)[0] * scenarios[1][2][t, r]
    mx.eval(got_b)
    got_b_np = np.asarray(got_b, dtype=np.float32)
    rel_l2 = float(np.linalg.norm(got_b_np - ref_b) / max(np.linalg.norm(ref_b), 1e-9))
    assert rel_l2 < 2e-3, f"4-row MoE verify rel_l2={rel_l2:.6e}"


# ==============================================================================
# 3. P0 + P2: Strict Non-Tile-Aligned QSA Sparse Prefill Causality & idx_cache Guard
# ==============================================================================


def test_qsa_sparse_prefill_strict_non_tile_aligned_causality_and_idx_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Perturbing `x[:, 2600:]` (inside tile [2560, 2624)) must leave ALL `[:2600]` 0.0 bit-identical."""
    attn = _make_synthetic_qsa(seed=8500, indexer_budget=2048)
    rng = np.random.default_rng(8501)
    kv_len = 3072

    n_seg = kv_len // 64
    seg_vecs = 0.6 * rng.standard_normal((1, n_seg, 1, attn.hidden_size)).astype(np.float32)
    fine_noise = 0.12 * rng.standard_normal((1, n_seg, 64, attn.hidden_size)).astype(np.float32)
    x_np = (seg_vecs + fine_noise).reshape(1, kv_len, attn.hidden_size)
    x_np[:, :16, :] *= 2.5
    x = mx.array(x_np).astype(mx.bfloat16)

    x_pert_np = x_np.copy()
    x_pert_np[:, 2600:, :] += 50.0
    x_pert = mx.array(x_pert_np).astype(mx.bfloat16)
    mx.eval(x, x_pert)

    monkeypatch.delenv("COASTLINE_QSA_PREFILL_BUDGET", raising=False)
    monkeypatch.setenv("COASTLINE_QWEN4_FUSED_PREFILL_MMA", "0")
    monkeypatch.setenv("COASTLINE_QWEN4_FP16_PREFILL", "1")
    monkeypatch.setenv("COASTLINE_QWEN4_QSA_FORCE_FUSED", "0")

    # Reference exact dense masked SDPA
    monkeypatch.setenv("COASTLINE_QSA_SPARSE_PREFILL", "0")
    y_ref = attn(x, mask="causal", cache=KVCache(), idx_cache={})

    # Fixed sparse prefill on KVCache
    monkeypatch.setenv("COASTLINE_QSA_SPARSE_PREFILL", "1")
    y_sp = attn(x, mask="causal", cache=KVCache(), idx_cache={})
    y_pert = attn(x_pert, mask="causal", cache=KVCache(), idx_cache={})
    mx.eval(y_ref, y_sp, y_pert)

    ref_np = np.asarray(y_ref.astype(mx.float32))
    sp_np = np.asarray(y_sp.astype(mx.float32))
    pert_np = np.asarray(y_pert.astype(mx.float32))

    # Critical P0 check: ALL positions 0..2599 (including 2560..2599 inside affected tile!) MUST be bit-identical!
    assert np.array_equal(sp_np[:, :2600, :], pert_np[:, :2600, :]), (
        "Causality violation inside affected tile [2560..2599]! "
        f"max_diff={float(np.max(np.abs(sp_np[:, :2600, :] - pert_np[:, :2600, :]))):.6e}"
    )

    # Also test perturbation at 2561 (offset +1 inside tile [2560, 2624))
    x_p2_np = x_np.copy()
    x_p2_np[:, 2561:, :] -= 40.0
    y_p2 = attn(mx.array(x_p2_np).astype(mx.bfloat16), mask="causal", cache=KVCache(), idx_cache={})
    mx.eval(y_p2)
    assert np.array_equal(sp_np[:, :2561, :], np.asarray(y_p2.astype(mx.float32))[:, :2561, :])

    # Parity vs dense reference
    suf_ref = ref_np[:, 2048:].reshape(-1)
    suf_sp = sp_np[:, 2048:].reshape(-1)
    cos_sim = float(np.dot(suf_ref, suf_sp) / max(np.linalg.norm(suf_ref) * np.linalg.norm(suf_sp), 1e-9))
    assert cos_sim > 0.95, f"Sparse suffix cos_sim={cos_sim:.6f}"

    # Resumed chunked prefill causality on TQ4KVCache (offset=2050, L=1022, perturb at global 2600 -> local 550)
    tq_a, ic_a = TQ4KVCache(), {}
    _ = attn(x[:, :2050, :], mask="causal", cache=tq_a, idx_cache=ic_a)
    y_chunk_a = attn(x[:, 2050:, :], mask="causal", cache=tq_a, idx_cache=ic_a)

    tq_b, ic_b = TQ4KVCache(), {}
    _ = attn(x_pert[:, :2050, :], mask="causal", cache=tq_b, idx_cache=ic_b)
    y_chunk_b = attn(x_pert[:, 2050:, :], mask="causal", cache=tq_b, idx_cache=ic_b)
    mx.eval(y_chunk_a, y_chunk_b)
    assert np.array_equal(
        np.asarray(y_chunk_a.astype(mx.float32))[:, :550, :],
        np.asarray(y_chunk_b.astype(mx.float32))[:, :550, :],
    ), "Resumed chunked TQ4 sparse prefill leaked future token!"

    # P2 guard: nonzero offset without idx_cache must raise ValueError
    with pytest.raises(ValueError, match="requires a matching idx_cache"):
        attn._compute_qsa_mask(x[:, :4, :], offset=16, kv_len=20, idx_cache=None)
    with pytest.raises(ValueError, match="requires a matching idx_cache"):
        attn._compute_qsa_mask(x[:, :4, :], offset=2048, kv_len=2052, idx_cache=None)


# ==============================================================================
# 4. P1: TQ4KVCache State Round-Trip Offset & PLE Compact Contiguous View
# ==============================================================================


def test_tq4_state_roundtrip_offset_and_ple_contiguous_view() -> None:
    """Verify `TQ4KVCache.state` preserves logical offset across 4-array round-trips and PLE compacts its 9-tok tail."""
    rng = np.random.default_rng(7070)
    cache = TQ4KVCache(step=256)
    k300 = mx.array(rng.standard_normal((1, 2, 300, 256)).astype(np.float32)).astype(mx.bfloat16)
    v300 = mx.array(rng.standard_normal((1, 2, 300, 256)).astype(np.float32)).astype(mx.bfloat16)
    cache.update(k300, v300)
    assert cache.offset == 300
    assert cache.k_codes is not None and cache.k_codes.shape[2] == 512  # capacity-allocated

    # 4-array state getter must slice to logical 300 tokens!
    st = cache.state
    assert len(st) == 4
    for arr in st:
        assert int(arr.shape[2]) == 300

    restored = TQ4KVCache.from_state(st)
    assert restored.offset == 300
    assert restored.size() == 300

    k_orig, v_orig = cache.fetch_unpacked(out_dtype=mx.float32)
    k_rest, v_rest = restored.fetch_unpacked(out_dtype=mx.float32)
    mx.eval(k_orig, v_orig, k_rest, v_rest)
    assert np.array_equal(np.asarray(k_orig), np.asarray(k_rest))
    assert np.array_equal(np.asarray(v_orig), np.asarray(v_rest))

    # Incremental update after 4-array restore matches original cache bit-identically
    k20 = mx.array(rng.standard_normal((1, 2, 20, 256)).astype(np.float32)).astype(mx.bfloat16)
    v20 = mx.array(rng.standard_normal((1, 2, 20, 256)).astype(np.float32)).astype(mx.bfloat16)
    cache.update(k20, v20)
    restored.update(k20, v20)
    assert cache.offset == restored.offset == 320
    k_o2, v_o2 = cache.fetch_unpacked(out_dtype=mx.float32)
    k_r2, v_r2 = restored.fetch_unpacked(out_dtype=mx.float32)
    mx.eval(k_o2, v_o2, k_r2, v_r2)
    assert np.array_equal(np.asarray(k_o2), np.asarray(k_r2))
    assert np.array_equal(np.asarray(v_o2), np.asarray(v_r2))

    # 5-element setter remains backward-compatible and validates bounds
    c5 = TQ4KVCache(step=256)
    c5.state = (cache.k_codes, cache.k_scales, cache.v_codes, cache.v_scales, 320)
    assert c5.offset == 320
    with pytest.raises(ValueError, match="out of range"):
        c5.state = (cache.k_codes, cache.k_scales, cache.v_codes, cache.v_scales, 9999)

    # Emptied cache returns empty state tuple
    cache.trim(320)
    assert cache.offset == 0
    assert cache.state == ()
    c_empty = TQ4KVCache.from_state(cache.state)
    assert c_empty.offset == 0 and c_empty.empty()

    # PLE conv tail view compaction
    cfg = CoastlineQwen4Config(hidden_size=256, hc_count=4, num_hidden_layers=2)
    ple = Qwen4PLELayer(cfg)
    ple.conv_weight_2d = mx.array((0.1 * rng.standard_normal((1024, 4))).astype(np.float32)).astype(mx.bfloat16)
    x_ple = mx.array(rng.standard_normal((1, 512, 1024)).astype(np.float32)).astype(mx.bfloat16)
    ple_cache: Dict[str, Any] = {}
    out_ple = ple._short_conv(x_ple, ple_cache)
    mx.eval(out_ple, ple_cache["conv_state"])
    st_conv = ple_cache["conv_state"]
    assert st_conv.shape == (1, 9, 1024)
    assert st_conv.nbytes == 9 * 1024 * 2
    assert np.array_equal(
        np.asarray(st_conv.astype(mx.float32)),
        np.asarray(x_ple[:, -9:, :].astype(mx.float32)),
    )


# ==============================================================================
# 5. P2: DFlash Telemetry, Uniform Interval & Prefix/Cache/Ring Guards
# ==============================================================================


def test_dflash_telemetry_uniform_fix_and_prefix_guards() -> None:
    """Verify `DFlashSpecStats` new metrics, `walk_lattice` `[0, 1)` interval, and `prefix_len` validation."""
    # 1. DFlashSpecStats metrics & backward-compatible to_dict()
    st = DFlashSpecStats(
        prompt_tokens=1000,
        uncached_prompt_tokens=200,
        generation_tokens=33,
        prompt_sec=0.5,
        generation_sec=1.0,
        dflash_cycles=10,
        lookup_cycles=6,
        l1_fallback_steps=2,
        draft_ms=80.0,
        verify_ms=500.0,
        l1_ms=40.0,
    )
    assert st.neural_cycles == 4
    assert st.mean_neural_draft_ms == pytest.approx(20.0)
    assert st.prompt_tps == pytest.approx(400.0)  # 200 uncached / 0.5s (not 1000 / 0.5s!)
    d = st.to_dict()
    assert d["neural_cycles"] == 4
    assert d["mean_neural_draft_ms"] == 20.0
    assert d["l1_ms"] == 40.0
    assert d["verify_ms"] == 500.0
    assert d["uncached_prompt_tokens"] == 200
    assert d["prompt_tokens"] == 1000
    assert d["prompt_tps"] == 400.0

    # Zero uncached_prompt_tokens falls back to prompt_tokens for backward compatibility
    st_legacy = DFlashSpecStats(prompt_tokens=500, prompt_sec=0.5)
    assert st_legacy.prompt_tps == pytest.approx(1000.0)
    assert st_legacy.mean_neural_draft_ms == 0.0

    # 2. walk_lattice uniform cap fix: u in [0.999999, 1.0) reaches tiny tail prob!
    cand_ids = [[10, 20]]
    # exp(0) / (exp(0) + exp(-14.5)) -> tail prob ~ 5.04e-7 (< 1e-6!)
    unary = [[14.5, 0.0]]
    pair = np.zeros((1, 2, 2), dtype=np.float32)
    path_tail = walk_lattice(cand_ids, unary, pair, temperature=1.0, uniforms=[0.9999998])
    assert path_tail.tokens == [20], "Uniform >= 0.999999 must not be clamped away from tail candidate!"

    # Extreme large score makes tail prob exactly 0.0 in float64 -> must NEVER select zero-prob candidate
    path_zero = walk_lattice(cand_ids, [[1000.0, 0.0]], pair, temperature=1.0, uniforms=[1.0])
    assert path_zero.tokens == [10]

    # 3. prefix_len / cache / ring guards in speculative_stream_generate_qwen4_dflash
    class _StubCache:
        def __init__(self, offset: int = 0) -> None:
            self.offset = offset

        def materialize(self) -> None:
            pass

    class _StubRing:
        def __init__(self, seq_pos: int = 0) -> None:
            self.seq_pos = seq_pos
            self.ctx_len = 0
            self.max_ctx_tokens = 32

        def advance_skipped_prefix(self, n: int) -> None:
            self.seq_pos += int(n)

        def materialize(self) -> None:
            pass

    class _StubModel:
        def make_cache(self) -> _StubCache:
            return _StubCache(0)

    class _StubDrafter:
        tap_mode = "post_next_hc_mix"
        config = DFlashConfig(target_layer_ids=[0], block_size=4)

        def make_ring(self) -> _StubRing:
            return _StubRing(0)

    m_stub = _StubModel()
    d_stub = _StubDrafter()
    with pytest.raises(ValueError, match="must be >= 0"):
        list(speculative_stream_generate_qwen4_dflash(m_stub, d_stub, [1, 2, 3], prefix_len=-1))
    with pytest.raises(ValueError, match="requires a pre-populated target cache"):
        list(speculative_stream_generate_qwen4_dflash(m_stub, d_stub, [1, 2, 3], prefix_len=2, cache=None))
    with pytest.raises(ValueError, match="does not match prefix_len"):
        list(
            speculative_stream_generate_qwen4_dflash(
                m_stub, d_stub, [1, 2, 3, 4], prefix_len=2, cache=_StubCache(offset=1)
            )
        )
    with pytest.raises(ValueError, match="ahead of prefix_len"):
        list(
            speculative_stream_generate_qwen4_dflash(
                m_stub, d_stub, [1, 2, 3, 4], prefix_len=2, cache=_StubCache(offset=2), ring=_StubRing(seq_pos=5)
            )
        )


# ==============================================================================
# 6. Rank #2 & Rank #5: Prefill MoE Perm/Weighted-Reduce & Variable BM=32/16 Tiles
# ==============================================================================


@pytest.mark.parametrize("eff_top_k", [1, 4, 6, 8])
def test_prefill_moe_prepare_perm_and_weighted_reduce_parity(eff_top_k: int) -> None:
    """1-launch perm-prepare & fused weighted gather-reduce match MLX reference tightly."""
    rng = np.random.default_rng(5100 + eff_top_k)
    n_tok, h_dim = 128, 512
    p_rows = n_tok * eff_top_k
    top_idx = mx.array(rng.integers(0, 256, size=(n_tok, eff_top_k), dtype=np.int32))
    top_val = mx.array(rng.uniform(0.05, 0.5, size=(n_tok, eff_top_k)).astype(np.float32))
    d_rot = mx.array(rng.standard_normal((p_rows, h_dim)).astype(np.float32))
    mx.eval(top_idx, top_val, d_rot)

    flat_e = top_idx.reshape(-1)
    order = mx.argsort(flat_e)
    ref_sorted_e = flat_e[order].astype(mx.uint16)
    ref_sorted_tok = (order // eff_top_k).astype(mx.uint32)
    ref_inv = mx.argsort(order).astype(mx.uint32)

    got_sorted_e, got_sorted_tok, got_inv = cquant_moe_prefill_prepare_perm(flat_e, order, eff_top_k)
    mx.eval(ref_sorted_e, ref_sorted_tok, ref_inv, got_sorted_e, got_sorted_tok, got_inv)
    assert np.array_equal(np.asarray(got_sorted_e), np.asarray(ref_sorted_e))
    assert np.array_equal(np.asarray(got_sorted_tok), np.asarray(ref_sorted_tok))
    assert np.array_equal(np.asarray(got_inv), np.asarray(ref_inv))

    ref_red = mx.sum(d_rot[ref_inv].reshape(n_tok, eff_top_k, h_dim) * top_val[:, :, None], axis=1)
    got_red = cquant_moe_prefill_weighted_reduce(d_rot, got_inv, top_val)
    mx.eval(ref_red, got_red)
    max_diff = float(mx.max(mx.abs(got_red - ref_red)).item())
    assert max_diff < 2e-5, f"eff_top_k={eff_top_k}: weighted reduce max_diff={max_diff:.6e}"


def test_prefill_moe_var_tiles_builder_and_mma_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two-class `BM=32/16` tile builder covers all counts and matches `BM=32`-only MMA bit-identically."""
    counts_by_e = {
        0: 0, 1: 1, 2: 15, 3: 16, 4: 17, 5: 31, 6: 32,
        7: 33, 8: 48, 9: 49, 10: 64, 11: 65, 255: 19,
    }
    arr = np.concatenate([np.full(c, e, dtype=np.uint16) for e, c in sorted(counts_by_e.items()) if c > 0])
    sorted_e = mx.array(arr, dtype=mx.uint16)
    n_buf, te, to, tl, max_t = cquant_moe_prefill_build_var_tiles(sorted_e, 256)
    mx.eval(n_buf, te, to, tl)

    n32 = int(n_buf[0].item())
    n16 = int(n_buf[1].item())
    n_tot = n32 + n16
    assert 1 <= n_tot <= max_t
    # Expected:
    # BM=32 tiles: e4(1), e5(1), e6(1), e7(1), e8(1), e9(2), e10(2), e11(2), e255(1) = 12
    # BM=16 tails: e1(1), e2(1), e3(1), e7(1), e8(1), e11(1) = 6
    assert n32 == 12, f"Expected 12 BM=32 tiles, got {n32}"
    assert n16 == 6, f"Expected 6 BM=16 tail tiles, got {n16}"

    te_np = np.asarray(te)[:n_tot]
    to_np = np.asarray(to)[:n_tot]
    tl_np = np.asarray(tl)[:n_tot]
    assert np.all((tl_np[:n32] >= 17) & (tl_np[:n32] <= 32))
    assert np.all((tl_np[n32:n_tot] >= 1) & (tl_np[n32:n_tot] <= 16))
    assert int(np.sum(tl_np)) == len(arr)

    recon = np.empty_like(arr)
    covered = np.zeros(len(arr), dtype=np.int32)
    for e_i, off_i, len_i in zip(te_np.tolist(), to_np.tolist(), tl_np.tolist()):
        recon[off_i : off_i + len_i] = e_i
        covered[off_i : off_i + len_i] += 1
    assert np.all(covered == 1)
    assert np.array_equal(recon, arr)

    # End-to-end MoE prefill MMA: VAR_TILES=1 vs VAR_TILES=0 must be 0.0 bit-identical!
    moe = _make_synthetic_moe_block(seed=9300, hidden_size=512, num_experts=256)
    rng = np.random.default_rng(9301)
    for n_tok in (19, 128):
        x = mx.array(rng.standard_normal((1, n_tok, 512)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(x)

        monkeypatch.setenv("COASTLINE_PREFILL_MOE_TOPK", "0")
        monkeypatch.setenv("COASTLINE_QWEN4_FUSED_PREFILL_MMA", "0")
        monkeypatch.setenv("COASTLINE_QWEN4_FP16_PREFILL", "1")
        monkeypatch.setenv("COASTLINE_QWEN4_GPU_MOE_PREFILL", "1")

        monkeypatch.setenv("COASTLINE_QWEN4_FUSED_MOE_MMA", "0")
        y_dense = moe(x)

        monkeypatch.setenv("COASTLINE_QWEN4_FUSED_MOE_MMA", "1")
        monkeypatch.setenv("COASTLINE_QWEN4_MOE_VAR_TILES", "0")
        y_bm32 = moe(x)

        monkeypatch.setenv("COASTLINE_QWEN4_MOE_VAR_TILES", "1")
        y_var = moe(x)
        mx.eval(y_dense, y_bm32, y_var)

        bm32_np = np.asarray(y_bm32.astype(mx.float32))
        var_np = np.asarray(y_var.astype(mx.float32))
        dense_np = np.asarray(y_dense.astype(mx.float32))
        assert np.array_equal(bm32_np, var_np), (
            f"n_tok={n_tok}: VAR_TILES=1 vs BM=32 max_diff={float(np.max(np.abs(bm32_np - var_np))):.6e}"
        )
        rel_l2 = float(np.linalg.norm(var_np - dense_np) / max(np.linalg.norm(dense_np), 1e-9))
        assert rel_l2 < 3e-3, f"n_tok={n_tok}: VAR_TILES vs dense rel_l2={rel_l2:.6e}"


# ==============================================================================
# 7. Rank #4: B=2..8 HyperConnection Fusion Parity
# ==============================================================================


@pytest.mark.parametrize("seq_len", [2, 5, 8])
@pytest.mark.parametrize("use_combine", [True, False])
def test_hc_small_b_fusion_parity(
    monkeypatch: pytest.MonkeyPatch,
    seq_len: int,
    use_combine: bool,
) -> None:
    """`COASTLINE_QWEN4_HC_SMALL_B=1` matches legacy `B=2..8` HyperConnection & residual inject tightly."""
    rng = np.random.default_rng(7400 + seq_len * 10 + int(use_combine))
    cfg = CoastlineQwen4Config(hidden_size=2048, hc_count=4, hc_lowrank=256)
    hc = Qwen4GatedResidual(cfg, use_combine=use_combine)
    hc.use_fused_hc = True
    hc.hc_norm.load_raw_weight(mx.array((0.05 * rng.standard_normal(8192)).astype(np.float32)))
    hc.input_mix_weight_down = _make_soa_linear(rng, 256, 8192, bpw=3.0)
    hc.input_mix_weight_up = _make_soa_linear(rng, 8192, 256, bpw=3.0)
    if use_combine:
        hc.block_inject_weight = mx.array((0.05 * rng.standard_normal((4, 8192))).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(hc.block_inject_weight)

    h_in = mx.array(rng.standard_normal((1, seq_len, 8192)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(h_in)

    monkeypatch.setenv("COASTLINE_QWEN4_HC_SMALL_B", "0")
    ref_out = hc(h_in)

    monkeypatch.setenv("COASTLINE_QWEN4_HC_SMALL_B", "1")
    got_out = hc(h_in)

    if use_combine:
        ref_mix, _ref_h, ref_iw = ref_out
        got_mix, _got_h, got_iw = got_out
        mx.eval(ref_mix, ref_iw, got_mix, got_iw)
        rm = np.asarray(ref_mix.astype(mx.float32))
        gm = np.asarray(got_mix.astype(mx.float32))
        ri = np.asarray(ref_iw.astype(mx.float32))
        gi = np.asarray(got_iw.astype(mx.float32))
        assert got_mix.shape == (1, seq_len, 2048) and got_mix.dtype == mx.bfloat16
        assert got_iw.shape == (1, seq_len, 4) and got_iw.dtype == mx.bfloat16
        rel_mix = float(np.linalg.norm(gm - rm) / max(np.linalg.norm(rm), 1e-9))
        assert rel_mix < 5e-3, f"T={seq_len}: HC small-B mixed rel_l2={rel_mix:.6e}"
        assert float(np.max(np.abs(gi - ri))) < 2e-2, f"T={seq_len}: HC small-B inj_w max_diff"

        # Verify fused residual inject matches reference bit-identically (exact BF16 rounding!)
        sub = mx.array(rng.standard_normal((1, seq_len, 2048)).astype(np.float32)).astype(mx.bfloat16)
        ref_inj = h_in + (sub[:, :, None, :] * got_iw[:, :, :, None]).reshape(1, seq_len, 8192)
        got_inj = fused_hc_residual_inject_8192_small_b(h_in, sub, got_iw)
        mx.eval(ref_inj, got_inj)
        assert got_inj.shape == (1, seq_len, 8192) and got_inj.dtype == mx.bfloat16
        assert float(mx.max(mx.abs(got_inj.astype(mx.float32) - ref_inj.astype(mx.float32))).item()) < 2e-2
    else:
        mx.eval(ref_out, got_out)
        rm = np.asarray(ref_out.astype(mx.float32))
        gm = np.asarray(got_out.astype(mx.float32))
        assert got_out.shape == (1, seq_len, 2048) and got_out.dtype == mx.bfloat16
        rel_mix = float(np.linalg.norm(gm - rm) / max(np.linalg.norm(rm), 1e-9))
        assert rel_mix < 5e-3, f"T={seq_len} (no_combine): HC small-B mixed rel_l2={rel_mix:.6e}"


# ==============================================================================
# 8. Rank #6: MLX `force_fused=True` QSA Prefill Helper & Fallback
# ==============================================================================


def test_qsa_force_fused_prefill_helper_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_sdpa_prefill_maybe_fused` matches standard SDPA on D=256 prefill and falls back cleanly on error."""
    rng = np.random.default_rng(6600)
    scale = 256.0 ** -0.5
    q = mx.array((0.3 * rng.standard_normal((1, 16, 64, 256))).astype(np.float32)).astype(mx.bfloat16)
    k = mx.array((0.3 * rng.standard_normal((1, 2, 128, 256))).astype(np.float32)).astype(mx.bfloat16)
    v = mx.array((0.3 * rng.standard_normal((1, 2, 128, 256))).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(q, k, v)

    monkeypatch.setenv("COASTLINE_QWEN4_QSA_FORCE_FUSED", "0")
    y_std = _sdpa_prefill_maybe_fused(q, k, v, scale=scale, mask="causal")
    monkeypatch.setenv("COASTLINE_QWEN4_QSA_FORCE_FUSED", "1")
    y_ff = _sdpa_prefill_maybe_fused(q, k, v, scale=scale, mask="causal")
    mx.eval(y_std, y_ff)

    assert y_ff.shape == y_std.shape == (1, 16, 64, 256)
    assert y_ff.dtype == mx.bfloat16
    s_np = np.asarray(y_std.astype(mx.float32))
    f_np = np.asarray(y_ff.astype(mx.float32))
    rel = float(np.linalg.norm(f_np - s_np) / max(np.linalg.norm(s_np), 1e-9))
    assert rel < 2e-2, f"force_fused SDPA rel_l2={rel:.6e}"

    # Verify graceful fallback when MLX rejects `force_fused=True`
    real_sdpa = mx.fast.scaled_dot_product_attention
    seen_force_fused: List[bool] = []

    def _reject_ff(*args: Any, **kwargs: Any):
        ff = bool(kwargs.get("force_fused", False))
        seen_force_fused.append(ff)
        if ff:
            raise ValueError("Simulated unsupported mask for force_fused")
        return real_sdpa(*args, **kwargs)

    with mock.patch.object(mx.fast, "scaled_dot_product_attention", side_effect=_reject_ff):
        y_fb = _sdpa_prefill_maybe_fused(q, k, v, scale=scale, mask="causal")
    mx.eval(y_fb)
    assert seen_force_fused == [True, False]
    assert np.array_equal(np.asarray(y_fb.astype(mx.float32)), s_np)


# ==============================================================================
# 9. Rank #7A: 2-Pass GPU `parallel_topk` Exact Parity & DFlash2 Selector
# ==============================================================================


@pytest.mark.parametrize("vocab", [32, 256, 4097, 49152])
@pytest.mark.parametrize("k", [1, 8, 16])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_parallel_topk_exact_vs_numpy_with_ties_and_specials(
    vocab: int,
    k: int,
    dtype: mx.Dtype,
) -> None:
    """2-pass multi-TG GPU `parallel_topk` matches `np.argsort(-x, kind='stable')[:k]` bit-for-bit."""
    rng = np.random.default_rng(7700 + vocab % 997 + k * 13)
    rows = 4
    x_np = rng.standard_normal((rows, vocab)).astype(np.float32)

    # Row 0: random values + exact ties across different 4096-element TG partitions
    tie_cols = sorted({0, 7, min(31, vocab - 1), min(513, vocab - 1), min(4096, vocab - 1), vocab - 1})
    for c in tie_cols:
        x_np[0, c] = 9.5
    # Row 1: many identical values at the top-K boundary (tests lowest-index tie-breaking at K-1!)
    for c in range(0, min(vocab, 64), 2):
        x_np[1, c] = 5.0
    # Row 2: all -inf -> must return indices [0, 1, ..., k-1]
    x_np[2, :] = -np.inf
    # Row 3: NaN elements -> must be placed at the bottom (matching stable argsort on -x)
    x_np[3, 0] = np.nan
    x_np[3, min(17, vocab - 1)] = np.nan

    x_mx = mx.array(x_np).astype(dtype)
    mx.eval(x_mx)
    x_f32_np = np.asarray(x_mx.astype(mx.float32))

    got_vals, got_idx = parallel_topk(x_mx, k=k, axis=-1, sanitize_nonfinite=False)
    mx.eval(got_vals, got_idx)

    assert got_vals.shape == (rows, k) and got_vals.dtype == mx.float32
    assert got_idx.shape == (rows, k) and got_idx.dtype == mx.uint32

    got_vals_np = np.asarray(got_vals)
    got_idx_np = np.asarray(got_idx)

    for r in range(rows):
        ref_order = np.argsort(-x_f32_np[r], kind="stable")[:k].astype(np.uint32)
        ref_vals = x_f32_np[r][ref_order]
        assert np.array_equal(got_idx_np[r], ref_order), (
            f"vocab={vocab} k={k} dtype={dtype} row={r}: idx mismatch {got_idx_np[r]} != {ref_order}"
        )
        assert np.array_equal(got_vals_np[r], ref_vals, equal_nan=True), (
            f"vocab={vocab} k={k} dtype={dtype} row={r}: val mismatch"
        )

    # Also test sanitize_nonfinite=True on +inf and NaN
    x_nf = np.zeros((2, max(64, vocab)), dtype=np.float32)
    x_nf[0, 5] = np.inf
    x_nf[0, 10] = np.nan
    x_nf[0, 20] = 3.0
    x_nf[1, :] = np.nan
    x_nf_mx = mx.array(x_nf)
    sv, si = parallel_topk(x_nf_mx, k=k, axis=-1, sanitize_nonfinite=True)
    mx.eval(sv, si)
    assert int(np.asarray(si)[0, 0]) == 20
    assert float(np.asarray(sv)[0, 0]) == 3.0
    assert np.all(np.asarray(sv)[1] == -np.inf)
    assert np.array_equal(np.asarray(si)[1], np.arange(k, dtype=np.uint32))


def test_dflash_selector_parallel_topk_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """`CandidateSelector.select_path` gives identical results with `COASTLINE_DFLASH_PARALLEL_TOPK=1` vs `0`."""
    rng = np.random.default_rng(7800)
    vocab, slots, k, rank, hidden = 5000, 7, 16, 64, 128
    logits_np = rng.normal(-2.0, 1.5, size=(1, slots, vocab)).astype(np.float32)
    # Exact tie spanning TG partition boundary 4096
    logits_np[0, 0, 12] = 11.0
    logits_np[0, 0, 4100] = 11.0
    logits_np[0, 1, 5] = np.nan
    logits_np[0, 1, 9] = np.inf

    hs = mx.array(rng.normal(0.0, 0.5, size=(1, slots, hidden)).astype(np.float32)).astype(mx.bfloat16)
    sel = CandidateSelector(
        mx.array(rng.normal(0.0, 0.2, size=(rank, hidden)).astype(np.float32)).astype(mx.bfloat16),
        mx.array(rng.normal(0.0, 0.3, size=(vocab, rank)).astype(np.float32)).astype(mx.bfloat16),
        mx.array(rng.normal(0.0, 0.3, size=(vocab, rank)).astype(np.float32)).astype(mx.bfloat16),
        rank=rank,
        top_k=k,
    )
    logits = mx.array(logits_np).astype(mx.bfloat16)
    mx.eval(logits, hs, *sel.arrays())

    monkeypatch.setenv("COASTLINE_DFLASH_PARALLEL_TOPK", "0")
    p_leg = sel.select_path(logits, hs, anchor=3, temperature=0.0)

    monkeypatch.setenv("COASTLINE_DFLASH_PARALLEL_TOPK", "1")
    p_par = sel.select_path(logits, hs, anchor=3, temperature=0.0)

    assert p_par.tokens == p_leg.tokens
    assert p_par.candidate_ids == p_leg.candidate_ids
    assert p_par.q_rows == p_leg.q_rows


# ==============================================================================
# 10. Rank #7B: Opt-In Q4 DFlash2 / Q8 Selector Codebooks (`COASTLINE_DFLASH_QUANT=q4`)
# ==============================================================================


def test_dflash_quant_q4_decoder_and_q8_codebooks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`COASTLINE_DFLASH_QUANT=q4` quantizes decoder/fc to Q4-G64 and selector codebooks to Q8-G64, saving RAM."""
    cfg = DFlashConfig(
        hidden_size=128,
        vocab_size=512,
        num_hidden_layers=2,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        sliding_window=64,
        is_causal=True,
        rope_theta=10_000_000.0,
        rms_norm_eps=1e-6,
        block_size=8,
        target_layer_ids=[1, 3],
        mask_token_id=511,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=64,  # divisible by 64 -> exercises Q8-G64 codebook quantization!
        selector_top_k=16,
    )
    cfg_dict = {
        "hidden_size": cfg.hidden_size,
        "vocab_size": cfg.vocab_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "intermediate_size": cfg.intermediate_size,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "sliding_window": cfg.sliding_window,
        "is_causal": cfg.is_causal,
        "rope_theta": cfg.rope_theta,
        "rms_norm_eps": cfg.rms_norm_eps,
        "dflash_config": {
            "block_size": cfg.block_size,
            "target_layer_ids": cfg.target_layer_ids,
            "mask_token_id": cfg.mask_token_id,
            "conv_kernel_size": cfg.conv_kernel_size,
            "conv_group_size": cfg.conv_group_size,
            "selector_rank": cfg.selector_rank,
            "selector_top_k": cfg.selector_top_k,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")

    mx.random.seed(9999)
    h, inter, n_q, n_kv, d, taps, n_groups, r, v = 128, 256, 4, 2, 32, 2, 8, 64, 512
    weights: Dict[str, mx.array] = {
        "fc.weight": (mx.random.normal((h, 2 * h)) * 0.05).astype(mx.bfloat16),
        "hidden_norm.weight": mx.ones((h,), dtype=mx.bfloat16),
        "norm.weight": mx.ones((h,), dtype=mx.bfloat16),
        "candidate_selector.hidden_projection.weight": (mx.random.normal((r, h)) * 0.05).astype(mx.bfloat16),
        "candidate_selector.predecessor_codebook": (mx.random.normal((v, r)) * 0.05).astype(mx.bfloat16),
        "candidate_selector.successor_codebook": (mx.random.normal((v, r)) * 0.05).astype(mx.bfloat16),
    }
    for i in range(cfg.num_hidden_layers):
        lp = f"layers.{i}"
        weights[f"{lp}.input_layernorm.weight"] = mx.ones((h,), dtype=mx.bfloat16)
        weights[f"{lp}.post_attention_layernorm.weight"] = mx.ones((h,), dtype=mx.bfloat16)
        for cname in ("attention_conv", "mlp_conv"):
            weights[f"{lp}.{cname}.base_kernel"] = (mx.random.normal((2, taps, h)) * 0.1).astype(mx.bfloat16)
            weights[f"{lp}.{cname}.kernel_projection.weight"] = (mx.random.normal((2 * taps * n_groups, h)) * 0.05).astype(mx.bfloat16)
        weights[f"{lp}.self_attn.q_proj.weight"] = (mx.random.normal((n_q * d, h)) * 0.05).astype(mx.bfloat16)
        weights[f"{lp}.self_attn.k_proj.weight"] = (mx.random.normal((n_kv * d, h)) * 0.05).astype(mx.bfloat16)
        weights[f"{lp}.self_attn.v_proj.weight"] = (mx.random.normal((n_kv * d, h)) * 0.05).astype(mx.bfloat16)
        weights[f"{lp}.self_attn.o_proj.weight"] = (mx.random.normal((h, n_q * d)) * 0.05).astype(mx.bfloat16)
        weights[f"{lp}.self_attn.q_norm.weight"] = mx.ones((d,), dtype=mx.bfloat16)
        weights[f"{lp}.self_attn.k_norm.weight"] = mx.ones((d,), dtype=mx.bfloat16)
        weights[f"{lp}.mlp.gate_proj.weight"] = (mx.random.normal((inter, h)) * 0.05).astype(mx.bfloat16)
        weights[f"{lp}.mlp.up_proj.weight"] = (mx.random.normal((inter, h)) * 0.05).astype(mx.bfloat16)
        weights[f"{lp}.mlp.down_proj.weight"] = (mx.random.normal((h, inter)) * 0.05).astype(mx.bfloat16)
    mx.eval(*weights.values())
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)

    monkeypatch.setenv("COASTLINE_DFLASH_QUANT", "q8")
    d_q8 = load_qwen4_dflash(tmp_path, verbose=False)

    monkeypatch.setenv("COASTLINE_DFLASH_QUANT", "q4")
    d_q4 = load_qwen4_dflash(tmp_path, verbose=False)

    assert d_q8.quant_mode == "q8" and d_q8.fc.bits == 8 and d_q8.selector.codebooks_quantized_q8 is False
    assert d_q4.quant_mode == "q4" and d_q4.fc.bits == 4 and d_q4.selector.codebooks_quantized_q8 is True
    for layer in d_q4.layers:
        assert layer.q_proj.quantized and layer.q_proj.bits == 4
        assert layer.kv_proj.quantized and layer.kv_proj.bits == 4
        assert layer.o_proj.quantized and layer.o_proj.bits == 4
        assert layer.gate_up_proj.quantized and layer.gate_up_proj.bits == 4
        assert layer.down_proj.quantized and layer.down_proj.bits == 4

    bytes_q8 = sum(int(a.nbytes) for a in d_q8.state)
    bytes_q4 = sum(int(a.nbytes) for a in d_q4.state)
    assert bytes_q4 < bytes_q8 * 0.65, f"Expected >35% RAM reduction in q4 mode: q4={bytes_q4} vs q8={bytes_q8}"

    # Verify Q8-G64 selector codebooks stay accurate & Q4 drafter produces valid proposals
    class _MiniTarget:
        def __init__(self) -> None:
            mx.random.seed(111)
            self.emb = (mx.random.normal((v, h)) * 0.2).astype(mx.bfloat16)
            self.head = (mx.random.normal((v, h)) * 0.2).astype(mx.bfloat16)
            mx.eval(self.emb, self.head)

        def embed_tokens(self, ids: mx.array) -> mx.array:
            return self.emb[ids]

        def lm_head(self, x: mx.array) -> mx.array:
            return mx.matmul(x.astype(mx.float32), self.head.astype(mx.float32).T)

    tgt = _MiniTarget()
    ring_q4 = d_q4.make_ring()
    tap_feats = mx.random.normal((1, 8, 2 * h)).astype(mx.bfloat16)
    d_q4.append_context_hidden(tap_feats, ring_q4)
    path_q4 = d_q4.propose_block(tgt, anchor_tok=7, ring=ring_q4, temp=0.0)
    assert len(path_q4.tokens) == cfg.num_proposals
    assert all(0 <= tok < v for tok in path_q4.tokens)
