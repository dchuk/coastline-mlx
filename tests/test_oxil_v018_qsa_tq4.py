"""Unit tests for Wave 4 (oxil v0.1.8) QSA & TQ4 Metal Kernels and P0.1 Sparsity Fix.

Covers (synthetic tensors, zero model loads):
  1. P0.1 Sparsity Safety Fix in `TQ4KVCache.quantized_sdpa`:
     - `L_q=128, past_len=2048, kv_len=2176` with `top_blocks` honors sparsity (both
       `COASTLINE_TQ4_MMA_PREFILL=1` and `COASTLINE_TQ4_MMA_PREFILL=0`, plus non-standard
       geometry fallback), matching exact sparse reference and diverging from dense SDPA.
     - `COASTLINE_TQ4_EXACT_COLD_PARITY=1` skips unquantized `raw_kv` shortcut at `past_len=0`.
  2. K5 `tq4_qsa_attention_mma`:
     - 8-run late-peaking-logits determinism test (`past_len=4050`, `L_q=128`, catching any
       `need_rescale` WAR race across simdgroups, porting `oxil` `e291f9c`).
     - Parity for `L_q in (16, 64, 128)` (dense & sparse, with & without `gate`), split-K
       (`L_q=4`), and strict causality perturbation.
  3. P1.4 Upgraded `tq4_qsa_attention`:
     - `STAGE_BLKS=1` (1.06 KB TG SRAM, zero-loop 256T staging) vs `STAGE_BLKS=4` (4.25 KB)
       vs legacy `COASTLINE_TQ4_FAST_ATTN=0` + `constant` LUT + 4-tok block online-softmax,
       for `L_q in (1, 4, 8, 16)`, dense & sparse, with & without `gate`.
  4. K4 `qwen4_qsa_dense_gqa8_attention`:
     - `L_q in (1, 4, 8)`, dense (`<=2048`) & sparse (`>2048` with incomplete tail), with &
       without fused `sigmoid(gate)`, BF16/FP16/FP32, kill-switch, and strict causality.
  5. K6 SRAM-Aliased 2-Pass 11-Bit + 512-Elem Register-Shuffle Bitonic Top-K:
     - Bit-exact parity vs 4-pass `_ASCENDING_TOPK_SRC`, exact `-0.0`/`+0.0` tie-breaking,
       overflow path when `> 1024` blocks tie identically, and `k_sel > 512` fallback.
  6. K6 `M=1, 2` 16-Block SRAM-Cached QSA Scorer:
     - Parity vs narrow MMA scorer and exact FP32 reference + strict causality.
  7. K6 `qwen4_qsa_pool_aligned`:
     - Parity vs exact MLX `reshape -> f32 mean -> idx_k_norm -> NeoX RoPE` across
       `zero_centered in (False, True)`, `block_offset`, batch sizes, dtypes, and tail truncation.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from coastline_mlx.qwen4.qsa_kernels import (
    _get_ascending_topk_kernel,
    _get_bitonic_topk_kernel,
    _get_i32_params,
    qwen4_qsa_dense_gqa8_attention,
    qwen4_qsa_gqa8_attn_enabled,
    qwen4_qsa_indexer_select,
    qwen4_qsa_pool_aligned,
    qwen4_qsa_score_m12_enabled,
    qwen4_qsa_topk_bitonic_enabled,
)
from coastline_mlx.qwen4.tq4 import (
    TQ4KVCache,
    resolve_tq4_stage_blks,
    tq4_exact_cold_parity_enabled,
    tq4_mma_prefill_enabled,
    tq4_pack,
    tq4_qsa_attention,
    tq4_qsa_attention_mma,
    tq4_unpack,
)


# ==============================================================================
# Helpers
# ==============================================================================


def _reference_sparse_mask(
    top_blocks: mx.array,
    past_len: int,
    kv_len: int,
    compress_ratio: int = 4,
) -> mx.array:
    """Exact boolean mask `(1, 1, L_q, kv_len)` matching QSA complete blocks + causal tail."""
    tb = top_blocks[0] if top_blocks.ndim == 3 else top_blocks
    l_q = int(tb.shape[0])
    n_blocks = kv_len // compress_ratio
    tb_np = np.asarray(tb, dtype=np.int32)
    mask_np = np.zeros((1, 1, l_q, kv_len), dtype=np.bool_)
    for q_idx in range(l_q):
        q_abs = past_len + q_idx
        complete_blks = (q_abs + 1) // compress_ratio
        for blk in tb_np[q_idx]:
            b = int(blk)
            if 0 <= b < complete_blks and b < n_blocks:
                start = b * compress_ratio
                mask_np[0, 0, q_idx, start : start + compress_ratio] = True
        tail_start = complete_blks * compress_ratio
        if tail_start <= q_abs:
            mask_np[0, 0, q_idx, tail_start : min(kv_len, q_abs + 1)] = True
        mask_np[0, 0, q_idx, q_abs + 1 :] = False
    return mx.array(mask_np)


def _sample_causal_top_blocks(
    rng: np.random.Generator,
    l_q: int,
    past_len: int,
    k_sel: int,
    compress_ratio: int = 4,
) -> mx.array:
    """Sample distinct causally valid ascending block indices with `-1` sentinels when `< k_sel`."""
    tb_np = np.full((l_q, k_sel), -1, dtype=np.int32)
    for q_idx in range(l_q):
        q_abs = past_len + q_idx
        complete_blks = (q_abs + 1) // compress_ratio
        if complete_blks <= 0:
            continue
        n_pick = min(k_sel, complete_blks)
        chosen = np.sort(rng.choice(complete_blks, size=n_pick, replace=False).astype(np.int32))
        tb_np[q_idx, :n_pick] = chosen
    return mx.array(tb_np, dtype=mx.int32)


def _rel_l2_diff(a: mx.array, b: mx.array) -> float:
    af = np.asarray(a.astype(mx.float32), dtype=np.float64)
    bf = np.asarray(b.astype(mx.float32), dtype=np.float64)
    num = float(np.linalg.norm(af - bf))
    den = max(float(np.linalg.norm(bf)), 1e-12)
    return num / den


# ==============================================================================
# 1. P0.1 Safety Fix & Exact Cold Parity in TQ4KVCache.quantized_sdpa
# ==============================================================================


@pytest.mark.parametrize("mma_prefill", ["1", "0"])
@pytest.mark.parametrize("use_gate", [False, True])
def test_p01_tq4_quantized_sdpa_L128_honors_sparsity(
    monkeypatch: pytest.MonkeyPatch,
    mma_prefill: str,
    use_gate: bool,
) -> None:
    """P0.1 regression test: `L_q=128, past_len=2048, kv_len=2176` with `top_blocks` MUST
    honor sparsity (matches exact sparse BF16 reference, NOT dense!)."""
    monkeypatch.setenv("COASTLINE_TQ4_MMA_PREFILL", mma_prefill)
    monkeypatch.setenv("COASTLINE_TQ4_PACKED_PREFILL", "1")
    assert tq4_mma_prefill_enabled() is (mma_prefill == "1")

    rng = np.random.default_rng(1001 + int(mma_prefill) * 13 + int(use_gate) * 7)
    l_q = 128
    past_len = 2048
    kv_len = past_len + l_q  # 2176
    compress_ratio = 4
    scale = 1.0 / math.sqrt(256.0)

    # Select only 32 blocks per query (out of >= 512 complete blocks) and plant a strong
    # unmistakable signal in UNSELECTED blocks so dense attention diverges massively!
    k_sel = 32
    chosen_blocks = np.arange(0, k_sel, dtype=np.int32)  # blocks 0..31 only
    top_blocks = mx.array(np.broadcast_to(chosen_blocks[None, :], (l_q, k_sel)).copy(), dtype=mx.int32)

    q_np = rng.standard_normal((1, 16, l_q, 256)).astype(np.float32) * 0.4
    k_np = rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.3
    v_np = rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.3

    # Make unselected blocks [32..511] strongly aligned with Q and carry +5.0 in V.
    unselected_start = k_sel * compress_ratio  # 128
    q_mean = np.mean(q_np, axis=(1, 2), keepdims=True)  # (1, 1, 1, 256)
    k_np[:, :, unselected_start:past_len, :] = np.broadcast_to(
        q_mean * 3.0, (1, 2, past_len - unselected_start, 256)
    )
    v_np[:, :, unselected_start:past_len, :] = 5.0

    q = mx.array(q_np).astype(mx.bfloat16)
    k = mx.array(k_np).astype(mx.bfloat16)
    v = mx.array(v_np).astype(mx.bfloat16)
    gate = (
        mx.array(rng.standard_normal((1, l_q, 4096)).astype(np.float32)).astype(mx.bfloat16)
        if use_gate
        else None
    )

    cache = TQ4KVCache(step=256)
    cache.update(k[:, :, :past_len, :], v[:, :, :past_len, :])
    cache.update(k[:, :, past_len:, :], v[:, :, past_len:, :])
    assert cache.offset == kv_len

    got = cache.quantized_sdpa(
        q,
        scale=scale,
        mask="causal",
        top_blocks=top_blocks,
        compress_ratio=compress_ratio,
        past_len=past_len,
        gate=gate,
    )

    k_unp, v_unp = cache.fetch_unpacked(out_dtype=mx.bfloat16)
    sparse_mask = _reference_sparse_mask(top_blocks, past_len, kv_len, compress_ratio)
    ref_sparse = mx.fast.scaled_dot_product_attention(q, k_unp, v_unp, scale=scale, mask=sparse_mask)
    ref_dense = mx.fast.scaled_dot_product_attention(q, k_unp, v_unp, scale=scale, mask="causal")
    if use_gate:
        assert gate is not None
        g_sig = mx.sigmoid(gate.astype(mx.float32))
        ref_sparse = (ref_sparse.transpose(0, 2, 1, 3).reshape(1, l_q, 4096).astype(mx.float32) * g_sig).astype(
            mx.bfloat16
        )
        ref_dense = (ref_dense.transpose(0, 2, 1, 3).reshape(1, l_q, 4096).astype(mx.float32) * g_sig).astype(
            mx.bfloat16
        )
        assert got.shape == (1, l_q, 4096)
    else:
        assert got.shape == (1, 16, l_q, 256)

    mx.eval(got, ref_sparse, ref_dense)
    sparse_err = np.abs(np.asarray(got.astype(mx.float32)) - np.asarray(ref_sparse.astype(mx.float32)))
    dense_err = np.abs(np.asarray(got.astype(mx.float32)) - np.asarray(ref_dense.astype(mx.float32)))

    assert np.isfinite(sparse_err).all()
    assert float(sparse_err.max()) < 3e-2
    assert float(sparse_err.mean()) < 3e-3
    # Confirm dense genuinely diverges by a huge margin (proving sparsity was enforced!).
    assert float(dense_err.mean()) > 0.5


def test_p01_tq4_quantized_sdpa_nonstandard_geometry_honors_sparsity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-standard geometry (`h_q=8, h_kv=1, D=128`) with `top_blocks` must also honor sparsity."""
    monkeypatch.setenv("COASTLINE_TQ4_MMA_PREFILL", "1")
    rng = np.random.default_rng(1042)
    l_q = 16
    past_len = 128
    kv_len = past_len + l_q
    scale = 1.0 / math.sqrt(128.0)

    q_np = rng.standard_normal((1, 8, l_q, 128)).astype(np.float32) * 0.4
    k_np = rng.standard_normal((1, 1, kv_len, 128)).astype(np.float32) * 0.3
    v_np = rng.standard_normal((1, 1, kv_len, 128)).astype(np.float32) * 0.3
    # Plant strong unselected signal in blocks 8..31
    k_np[:, :, 32:past_len, :] = 2.0
    v_np[:, :, 32:past_len, :] = 6.0

    q = mx.array(q_np).astype(mx.bfloat16)
    k = mx.array(k_np).astype(mx.bfloat16)
    v = mx.array(v_np).astype(mx.bfloat16)
    top_blocks = mx.array(np.broadcast_to(np.arange(8, dtype=np.int32)[None, :], (l_q, 8)).copy())

    cache = TQ4KVCache(step=64)
    cache.update(k, v)

    got = cache.quantized_sdpa(q, scale=scale, mask="causal", top_blocks=top_blocks, past_len=past_len)
    k_unp, v_unp = cache.fetch_unpacked(out_dtype=mx.bfloat16)
    sparse_mask = _reference_sparse_mask(top_blocks, past_len, kv_len, compress_ratio=4)
    ref_sparse = mx.fast.scaled_dot_product_attention(q, k_unp, v_unp, scale=scale, mask=sparse_mask)
    ref_dense = mx.fast.scaled_dot_product_attention(q, k_unp, v_unp, scale=scale, mask="causal")
    mx.eval(got, ref_sparse, ref_dense)

    assert float(mx.max(mx.abs(got.astype(mx.float32) - ref_sparse.astype(mx.float32))).item()) < 1e-4
    assert float(mx.mean(mx.abs(got.astype(mx.float32) - ref_dense.astype(mx.float32))).item()) > 0.5


def test_tq4_exact_cold_parity_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """`COASTLINE_TQ4_EXACT_COLD_PARITY=1` skips unquantized `raw_kv` shortcut at `past_len=0`."""
    rng = np.random.default_rng(1088)
    l_q = 32
    scale = 1.0 / math.sqrt(256.0)
    q = mx.array(rng.standard_normal((1, 16, l_q, 256)).astype(np.float32) * 0.5).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((1, 2, l_q, 256)).astype(np.float32) * 0.5).astype(mx.bfloat16)
    v = mx.array(rng.standard_normal((1, 2, l_q, 256)).astype(np.float32) * 0.5).astype(mx.bfloat16)

    cache = TQ4KVCache(step=64)
    cache.update(k, v)
    k_unp, v_unp = cache.fetch_unpacked(out_dtype=mx.bfloat16)
    ref_raw = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
    ref_tq4 = mx.fast.scaled_dot_product_attention(q, k_unp, v_unp, scale=scale, mask="causal")

    monkeypatch.setenv("COASTLINE_TQ4_EXACT_COLD_PARITY", "0")
    assert not tq4_exact_cold_parity_enabled()
    out_raw = cache.quantized_sdpa(q, scale=scale, mask="causal", raw_kv=(k, v), past_len=0)

    monkeypatch.setenv("COASTLINE_TQ4_EXACT_COLD_PARITY", "1")
    assert tq4_exact_cold_parity_enabled()
    out_exact = cache.quantized_sdpa(q, scale=scale, mask="causal", raw_kv=(k, v), past_len=0)

    mx.eval(out_raw, out_exact, ref_raw, ref_tq4)
    assert np.array_equal(np.asarray(out_raw.astype(mx.float32)), np.asarray(ref_raw.astype(mx.float32)))
    assert np.array_equal(np.asarray(out_exact.astype(mx.float32)), np.asarray(ref_tq4.astype(mx.float32)))
    assert not np.array_equal(np.asarray(out_raw.astype(mx.float32)), np.asarray(out_exact.astype(mx.float32)))


# ==============================================================================
# 2. K5 `tq4_qsa_attention_mma`: Determinism (WAR Race) & Parity Tests
# ==============================================================================


def test_tq4_mma_8run_late_peaking_logits_determinism() -> None:
    """8-run determinism & parity test with late-peaking logits (porting `oxil` `e291f9c`).

    Crafts Q and ramping K so later sparse tiles and the non-aligned incomplete tail
    (`past_len=4050`, `4050 % 4 == 2`) produce strictly higher logits, forcing `new_m > old_m`
    (`need_rescale = 1`) right before the tail tile. Any threadgroup WAR race across the 4
    simdgroups manifests as nondeterministic drift across repeated runs.
    """
    rng = np.random.default_rng(2001)
    h_q, h_kv, d = 16, 2, 256
    scale = 1.0 / math.sqrt(float(d))
    past_len = 4050  # non-aligned `4050 % 4 == 2` tail
    l_q = 128
    total_len = past_len + l_q  # 4178
    k_cap = 4608
    n_blk = total_len // 4

    q = mx.full((1, h_q, l_q, d), 0.5, dtype=mx.bfloat16)
    k_np = np.zeros((1, h_kv, k_cap, d), dtype=np.float32)
    pos_arr = np.arange(total_len, dtype=np.float32)[:, None]
    dim_arr = np.arange(d, dtype=np.float32)[None, :]
    ramp = (pos_arr / float(total_len)) * 1.2 - 0.2
    for h in range(h_kv):
        jitter = (((pos_arr.astype(np.int32) * 31 + dim_arr.astype(np.int32) * 17 + h * 7) % 19) - 9.0) * 0.01
        k_np[0, h, :total_len, :] = ramp + jitter.astype(np.float32)
    v_np = rng.standard_normal((1, h_kv, k_cap, d)).astype(np.float32) * 0.5

    k_c, k_s = tq4_pack(mx.array(k_np))
    v_c, v_s = tq4_pack(mx.array(v_np))
    k_unp = tq4_unpack(k_c[:, :, :total_len, :], k_s[:, :, :total_len, :], out_dtype=mx.float32)
    v_unp = tq4_unpack(v_c[:, :, :total_len, :], v_s[:, :, :total_len, :], out_dtype=mx.float32)

    # Select 512 blocks including late high-logit blocks so every tile escalates row_m.
    tb_np = np.zeros((l_q, 512), dtype=np.int32)
    for qi in range(l_q):
        complete = (past_len + qi + 1) // 4
        start_b = max(0, complete - 512)
        tb_np[qi, :] = np.arange(start_b, start_b + 512, dtype=np.int32)
    top_blocks = mx.array(tb_np, dtype=mx.int32)
    assert n_blk >= 512

    sparse_mask = _reference_sparse_mask(top_blocks, past_len, total_len, compress_ratio=4)
    ref = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32), k_unp, v_unp, scale=scale, mask=sparse_mask
    )
    first_mma = tq4_qsa_attention_mma(
        q, k_c, k_s, v_c, v_s, scale=scale, past_len=past_len, top_blocks=top_blocks
    )
    mx.eval(ref, first_mma)

    rel_vs_ref = _rel_l2_diff(first_mma, ref)
    assert math.isfinite(rel_vs_ref)
    assert rel_vs_ref < 5e-3, f"tq4 MMA late-peaking prefill diverged vs exact FP32: rel_l2={rel_vs_ref}"

    first_np = np.asarray(first_mma.astype(mx.float32))
    for run in range(8):
        again = tq4_qsa_attention_mma(
            q, k_c, k_s, v_c, v_s, scale=scale, past_len=past_len, top_blocks=top_blocks
        )
        mx.eval(again)
        again_np = np.asarray(again.astype(mx.float32))
        assert np.array_equal(again_np, first_np), (
            f"tq4 MMA nondeterminism on run {run}: max_diff={np.max(np.abs(again_np - first_np))}"
        )


@pytest.mark.parametrize("l_q", [16, 64, 128])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("use_gate", [False, True])
def test_tq4_qsa_attention_mma_parity_and_causality(
    l_q: int,
    sparse: bool,
    use_gate: bool,
) -> None:
    """Parity test for `tq4_qsa_attention_mma` across `L=16, 64, 128`, dense & sparse, with/without gate."""
    rng = np.random.default_rng(2100 + l_q * 19 + int(sparse) * 5 + int(use_gate) * 3)
    past_len = 259 if not sparse else 2051  # non-aligned tails (`% 4 == 3`)
    kv_len = past_len + l_q
    scale = 1.0 / math.sqrt(256.0)

    q = mx.array(rng.standard_normal((1, 16, l_q, 256)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    v = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    gate = (
        mx.array(rng.standard_normal((1, l_q, 4096)).astype(np.float32)).astype(mx.bfloat16)
        if use_gate
        else None
    )
    k_c, k_s = tq4_pack(k)
    v_c, v_s = tq4_pack(v)
    top_blocks = _sample_causal_top_blocks(rng, l_q, past_len, k_sel=128, compress_ratio=4) if sparse else None

    got = tq4_qsa_attention_mma(
        q, k_c, k_s, v_c, v_s, scale=scale, past_len=past_len, top_blocks=top_blocks, gate=gate
    )
    k_unp = tq4_unpack(k_c, k_s, out_dtype=mx.float32)
    v_unp = tq4_unpack(v_c, v_s, out_dtype=mx.float32)
    mask = (
        _reference_sparse_mask(top_blocks, past_len, kv_len, compress_ratio=4)
        if top_blocks is not None
        else "causal"
    )
    ref = mx.fast.scaled_dot_product_attention(q.astype(mx.float32), k_unp, v_unp, scale=scale, mask=mask)
    if use_gate:
        assert gate is not None
        ref = ref.transpose(0, 2, 1, 3).reshape(1, l_q, 4096) * mx.sigmoid(gate.astype(mx.float32))
        assert got.shape == (1, l_q, 4096)
    else:
        assert got.shape == (1, 16, l_q, 256)

    mx.eval(got, ref)
    assert got.dtype == mx.bfloat16
    diff = np.abs(np.asarray(got.astype(mx.float32)) - np.asarray(ref))
    assert np.isfinite(diff).all()
    assert float(diff.max()) < 3e-2
    assert float(diff.mean()) < 3e-3


def test_tq4_qsa_attention_mma_split_k_and_causal_guard() -> None:
    """Verify `tq4_qsa_attention_mma` split-K (`L=4, splits=4`, gated) & adversarial future block rejection."""
    rng = np.random.default_rng(2299)
    l_q = 4
    past_len = 301
    kv_len = past_len + l_q
    scale = 1.0 / math.sqrt(256.0)

    q = mx.array(rng.standard_normal((1, 16, l_q, 256)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    v = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    gate = mx.array(rng.standard_normal((1, l_q, 4096)).astype(np.float32)).astype(mx.bfloat16)
    k_c, k_s = tq4_pack(k)
    v_c, v_s = tq4_pack(v)
    tb = _sample_causal_top_blocks(rng, l_q, past_len, k_sel=64, compress_ratio=4)

    out_sp4 = tq4_qsa_attention_mma(
        q, k_c, k_s, v_c, v_s, scale=scale, past_len=past_len, top_blocks=tb, gate=gate, splits=4
    )
    out_sp1 = tq4_qsa_attention_mma(
        q, k_c, k_s, v_c, v_s, scale=scale, past_len=past_len, top_blocks=tb, gate=gate, splits=1
    )
    mx.eval(out_sp4, out_sp1)
    diff = np.abs(np.asarray(out_sp4.astype(mx.float32)) - np.asarray(out_sp1.astype(mx.float32)))
    assert float(diff.max()) < 2e-2

    # Inject an illegal future/partial block (== complete_blks, spanning tokens 300..303) into row 0
    # of top_blocks; must be ignored and match `-1` sentinel bit-for-bit!
    tb_adv = np.asarray(tb, dtype=np.int32).copy()
    tb_adv[0, -1] = (past_len + 1) // 4  # == complete_blks (75): contains future tokens 302..303 for q_idx=0!
    out_adv = tq4_qsa_attention_mma(
        q, k_c, k_s, v_c, v_s, scale=scale, past_len=past_len, top_blocks=mx.array(tb_adv), splits=1
    )
    out_clean = tq4_qsa_attention_mma(
        q, k_c, k_s, v_c, v_s, scale=scale, past_len=past_len, top_blocks=tb, splits=1
    )
    mx.eval(out_adv, out_clean)
    # Only the last slot changed from a valid block to an illegal future block, so verify instead
    # against a mask that replaces that slot with `-1` sentinel: both must match bit-for-bit!
    tb_sent = tb_adv.copy()
    tb_sent[0, -1] = -1
    out_sent = tq4_qsa_attention_mma(
        q, k_c, k_s, v_c, v_s, scale=scale, past_len=past_len, top_blocks=mx.array(tb_sent), splits=1
    )
    mx.eval(out_sent)
    assert np.array_equal(
        np.asarray(out_adv[:, :, 0, :].astype(mx.float32)),
        np.asarray(out_sent[:, :, 0, :].astype(mx.float32)),
    )


# ==============================================================================
# 3. P1.4 Upgraded `tq4_qsa_attention`: STAGE_BLKS=1 vs 4, Constant LUT, 4-Tok Softmax
# ==============================================================================


def test_resolve_tq4_stage_blks_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COASTLINE_TQ4_STAGE_BLKS", raising=False)
    assert resolve_tq4_stage_blks() == 4
    monkeypatch.setenv("COASTLINE_TQ4_STAGE_BLKS", "auto")
    assert resolve_tq4_stage_blks() == 4
    monkeypatch.setenv("COASTLINE_TQ4_STAGE_BLKS", "1")
    assert resolve_tq4_stage_blks() == 1
    monkeypatch.setenv("COASTLINE_TQ4_STAGE_BLKS", "4")
    assert resolve_tq4_stage_blks() == 4
    monkeypatch.setenv("COASTLINE_TQ4_STAGE_BLKS", "2")
    with pytest.raises(ValueError):
        resolve_tq4_stage_blks()


@pytest.mark.parametrize("l_q", [1, 4, 8, 16])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("use_gate", [False, True])
def test_tq4_stage_blks_1_vs_4_and_4tok_softmax_parity(
    monkeypatch: pytest.MonkeyPatch,
    l_q: int,
    sparse: bool,
    use_gate: bool,
) -> None:
    """Parity across `STAGE_BLKS=1` (1.06 KB), `STAGE_BLKS=4` (4.25 KB), legacy P1, and FP32 ref."""
    rng = np.random.default_rng(3000 + l_q * 29 + int(sparse) * 11 + int(use_gate) * 3)
    kv_len = 647  # 161 complete blocks + 3 tail tokens (exercises splits & 4-tok softmax + tail!)
    past_len = kv_len - l_q
    scale = 1.0 / math.sqrt(256.0)

    q = mx.array(rng.standard_normal((1, 16, l_q, 256)).astype(np.float32) * 0.45).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.45).astype(mx.bfloat16)
    v = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.45).astype(mx.bfloat16)
    gate = (
        mx.array(rng.standard_normal((1, l_q, 4096)).astype(np.float32) * 1.1).astype(mx.bfloat16)
        if use_gate
        else None
    )
    k_c, k_s = tq4_pack(k)
    v_c, v_s = tq4_pack(v)
    tb = _sample_causal_top_blocks(rng, l_q, past_len, k_sel=128, compress_ratio=4) if sparse else None

    monkeypatch.setenv("COASTLINE_TQ4_FAST_ATTN", "1")
    monkeypatch.setenv("COASTLINE_TQ4_STAGE_BLKS", "1")
    out_s1 = tq4_qsa_attention(q, k_c, k_s, v_c, v_s, scale=scale, past_len=past_len, top_blocks=tb, gate=gate)

    monkeypatch.setenv("COASTLINE_TQ4_STAGE_BLKS", "4")
    out_s4 = tq4_qsa_attention(q, k_c, k_s, v_c, v_s, scale=scale, past_len=past_len, top_blocks=tb, gate=gate)

    monkeypatch.setenv("COASTLINE_TQ4_FAST_ATTN", "0")
    out_leg = tq4_qsa_attention(q, k_c, k_s, v_c, v_s, scale=scale, past_len=past_len, top_blocks=tb, gate=gate)

    k_unp = tq4_unpack(k_c, k_s, out_dtype=mx.float32)
    v_unp = tq4_unpack(v_c, v_s, out_dtype=mx.float32)
    mask = (
        _reference_sparse_mask(tb, past_len, kv_len, compress_ratio=4)
        if tb is not None
        else ("causal" if l_q > 1 else None)
    )
    ref = mx.fast.scaled_dot_product_attention(q.astype(mx.float32), k_unp, v_unp, scale=scale, mask=mask)
    if use_gate:
        assert gate is not None
        ref = ref.transpose(0, 2, 1, 3).reshape(1, l_q, 4096) * mx.sigmoid(gate.astype(mx.float32))
        expected_shape = (1, l_q, 4096)
    else:
        expected_shape = (1, 16, l_q, 256)

    mx.eval(out_s1, out_s4, out_leg, ref)
    assert out_s1.shape == out_s4.shape == out_leg.shape == expected_shape

    s1_np = np.asarray(out_s1.astype(mx.float32))
    s4_np = np.asarray(out_s4.astype(mx.float32))
    leg_np = np.asarray(out_leg.astype(mx.float32))
    ref_np = np.asarray(ref)

    assert np.isfinite(s1_np).all() and np.isfinite(s4_np).all() and np.isfinite(leg_np).all()
    assert float(np.max(np.abs(s1_np - s4_np))) < 2e-2
    assert float(np.max(np.abs(s1_np - ref_np))) < 2e-2
    assert float(np.max(np.abs(leg_np - ref_np))) < 2e-2


# ==============================================================================
# 4. K4 Shared-KV GQA=8 BF16/FP16/FP32 Attention (`qwen4_qsa_dense_gqa8_attention`)
# ==============================================================================


@pytest.mark.parametrize("l_q", [1, 4, 8])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("use_gate", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_qwen4_qsa_dense_gqa8_attention_parity(
    monkeypatch: pytest.MonkeyPatch,
    l_q: int,
    sparse: bool,
    use_gate: bool,
    dtype: mx.Dtype,
) -> None:
    """Verify K4 shared-KV GQA=8 attention for `L=1, 4, 8`, dense (`<=2K`) & sparse (`>2K`),
    with & without fused `sigmoid(gate)`, across BF16 and FP32."""
    monkeypatch.setenv("COASTLINE_QWEN4_QSA_GQA8_ATTN", "1")
    assert qwen4_qsa_gqa8_attn_enabled()

    rng = np.random.default_rng(4000 + l_q * 37 + int(sparse) * 17 + int(use_gate) * 5)
    kv_len = 2103 if sparse else 519  # >2K sparse with incomplete tail vs <=2K dense with tail
    past_len = kv_len - l_q
    scale = 1.0 / math.sqrt(256.0)

    q = mx.array(rng.standard_normal((1, 16, l_q, 256)).astype(np.float32) * 0.4).astype(dtype)
    k = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.4).astype(dtype)
    v = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.4).astype(dtype)
    gate = (
        mx.array(rng.standard_normal((1, l_q, 4096)).astype(np.float32) * 1.2).astype(dtype)
        if use_gate
        else None
    )
    tb = _sample_causal_top_blocks(rng, l_q, past_len, k_sel=512, compress_ratio=4) if sparse else None

    got = qwen4_qsa_dense_gqa8_attention(
        q, k, v, past_len=past_len, scale=scale, top_blocks=tb, compress_ratio=4, gate=gate
    )
    mask = (
        _reference_sparse_mask(tb, past_len, kv_len, compress_ratio=4)
        if tb is not None
        else ("causal" if l_q > 1 else None)
    )
    ref = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), scale=scale, mask=mask
    )
    if use_gate:
        assert gate is not None
        ref = ref.transpose(0, 2, 1, 3).reshape(1, l_q, 4096) * mx.sigmoid(gate.astype(mx.float32))
        expected_shape = (1, l_q, 4096)
    else:
        expected_shape = (1, 16, l_q, 256)

    mx.eval(got, ref)
    assert got.shape == expected_shape
    assert got.dtype == dtype
    diff = np.abs(np.asarray(got.astype(mx.float32)) - np.asarray(ref))
    assert np.isfinite(diff).all()
    if dtype == mx.float32:
        assert float(diff.max()) < 2e-4
    else:
        assert float(diff.max()) < 2e-2
        assert float(diff.mean()) < 2e-3


def test_qwen4_qsa_dense_gqa8_kill_switch_and_causality(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify kill-switch `COASTLINE_QWEN4_QSA_GQA8_ATTN=0` and strict causality perturbation."""
    rng = np.random.default_rng(4201)
    l_q = 4
    past_len = 256
    kv_len = past_len + l_q
    scale = 1.0 / math.sqrt(256.0)

    q = mx.array(rng.standard_normal((1, 16, l_q, 256)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    v = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    tb = _sample_causal_top_blocks(rng, l_q, past_len, k_sel=32, compress_ratio=4)

    monkeypatch.setenv("COASTLINE_QWEN4_QSA_GQA8_ATTN", "0")
    assert not qwen4_qsa_gqa8_attn_enabled()
    out_fb = qwen4_qsa_dense_gqa8_attention(q, k, v, past_len=past_len, scale=scale, top_blocks=tb)

    monkeypatch.setenv("COASTLINE_QWEN4_QSA_GQA8_ATTN", "1")
    out_fast = qwen4_qsa_dense_gqa8_attention(q, k, v, past_len=past_len, scale=scale, top_blocks=tb)
    mx.eval(out_fb, out_fast)
    assert float(mx.max(mx.abs(out_fast.astype(mx.float32) - out_fb.astype(mx.float32))).item()) < 2e-2

    # Corrupt last 2 KV tokens (future for q_idx < 2) -> rows 0, 1 must be bit-identical!
    k_pert_np = np.asarray(k.astype(mx.float32)).copy()
    v_pert_np = np.asarray(v.astype(mx.float32)).copy()
    k_pert_np[:, :, kv_len - 2 :, :] *= 40.0
    v_pert_np[:, :, kv_len - 2 :, :] += 80.0
    out_pert = qwen4_qsa_dense_gqa8_attention(
        q, mx.array(k_pert_np).astype(mx.bfloat16), mx.array(v_pert_np).astype(mx.bfloat16),
        past_len=past_len, scale=scale, top_blocks=tb,
    )
    mx.eval(out_pert)
    assert np.array_equal(
        np.asarray(out_fast[:, :, :2, :].astype(mx.float32)),
        np.asarray(out_pert[:, :, :2, :].astype(mx.float32)),
    )


# ==============================================================================
# 5. K6 SRAM-Aliased 2-Pass Bitonic Top-K (Ties at 0.0 + >1024 Overflow Fallback)
# ==============================================================================


@pytest.mark.parametrize("m", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("n_blocks", [560, 1200])
def test_qsa_bitonic_topk_matches_4pass_bit_exact(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    n_blocks: int,
) -> None:
    """2-pass SRAM-aliased bitonic Top-K must match 4-pass `_ASCENDING_TOPK_SRC` bit-for-bit."""
    rng = np.random.default_rng(5000 + m * 23 + n_blocks)
    compress_ratio = 4
    top_k = 512
    offset = n_blocks * compress_ratio - m - 2

    idx_q = mx.array(rng.standard_normal((1, m, 4, 128)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    pooled_k = mx.array(rng.standard_normal((1, n_blocks, 128)).astype(np.float32) * 0.4).astype(mx.bfloat16)

    monkeypatch.setenv("COASTLINE_QWEN4_QSA_FAST_INDEXER", "1")
    monkeypatch.setenv("COASTLINE_QWEN4_QSA_TOPK_BITONIC", "1")
    assert qwen4_qsa_topk_bitonic_enabled()
    got_bitonic = qwen4_qsa_indexer_select(idx_q, pooled_k, offset, top_k=top_k, compress_ratio=compress_ratio)

    monkeypatch.setenv("COASTLINE_QWEN4_QSA_TOPK_BITONIC", "0")
    assert not qwen4_qsa_topk_bitonic_enabled()
    got_4pass = qwen4_qsa_indexer_select(idx_q, pooled_k, offset, top_k=top_k, compress_ratio=compress_ratio)

    mx.eval(got_bitonic, got_4pass)
    assert np.array_equal(np.asarray(got_bitonic, dtype=np.int32), np.asarray(got_4pass, dtype=np.int32))


def test_qsa_bitonic_topk_zero_ties_and_overflow_gt1024() -> None:
    """Direct kernel tests for `-0.0`/`+0.0` ties AND `raw_eq_cnt > 1024` overflow handling."""
    bitonic_k = _get_bitonic_topk_kernel()
    radix4_k = _get_ascending_topk_kernel()

    b, m, k_total, k_sel, comp = 1, 4, 2048, 512, 4
    offset = k_total * comp - 1  # all 2048 blocks causally complete!

    scores_np = np.zeros((b, m, k_total), dtype=np.float32)
    # Row 0: ALL 2048 blocks tied at +0.0 (raw_eq_cnt == 2048 > 1024 overflow!) -> highest 512 [1536..2047]
    scores_np[0, 0, :] = 0.0
    # Row 1: 1500 blocks tied at mixed +0.0 / -0.0, 20 blocks at +1.0, rest at -1.0 (overflow > 1024!)
    scores_np[0, 1, :] = -1.0
    scores_np[0, 1, 100:1600] = np.where((np.arange(1500) & 1) == 0, 0.0, -0.0).astype(np.float32)
    scores_np[0, 1, :20] = 1.0
    # Row 2: ~400 blocks tied at mixed +0.0 / -0.0 (normal SRAM path <= 1024) + 300 strictly greater
    scores_np[0, 2, :] = -0.5
    scores_np[0, 2, 200:600] = np.where((np.arange(400) & 1) == 0, 0.0, -0.0).astype(np.float32)
    scores_np[0, 2, 10:310] = np.linspace(0.5, 2.0, 300, dtype=np.float32)
    # Row 3: 1100 blocks share the exact same 11-bit bin [1.0, 1.0004] with distinct low bits (overflow!)
    rng = np.random.default_rng(5151)
    scores_np[0, 3, :] = 0.25
    scores_np[0, 3, 50:1150] = (1.0 + rng.uniform(0.0, 1e-4, size=1100)).astype(np.float32)

    scores = mx.array(scores_np, dtype=mx.float32)
    params = _get_i32_params(k_sel, offset, comp, m)
    got_bit = bitonic_k(
        inputs=[scores, params],
        output_shapes=[(b, m, k_sel)],
        output_dtypes=[mx.int32],
        grid=(512, b * m, 1),
        threadgroup=(512, 1, 1),
    )[0]
    got_ref = radix4_k(
        inputs=[scores, params],
        output_shapes=[(b, m, k_sel)],
        output_dtypes=[mx.int32],
        grid=(256, b * m, 1),
        threadgroup=(256, 1, 1),
    )[0]
    mx.eval(got_bit, got_ref)

    bit_np = np.asarray(got_bit, dtype=np.int32)
    ref_np = np.asarray(got_ref, dtype=np.int32)
    assert np.array_equal(bit_np, ref_np), (
        f"Bitonic Top-K diverged on ties/overflow rows: diffs={(bit_np != ref_np).sum(axis=-1)}"
    )
    # Explicitly verify Row 0 picked the 512 highest block indices in strictly ascending order!
    assert np.array_equal(bit_np[0, 0], np.arange(k_total - k_sel, k_total, dtype=np.int32))


def test_qsa_bitonic_topk_gt512_falls_back_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    """When `top_k > 512`, `qwen4_qsa_indexer_select` falls back cleanly to `_ASCENDING_TOPK_SRC`."""
    monkeypatch.setenv("COASTLINE_QWEN4_QSA_FAST_INDEXER", "1")
    monkeypatch.setenv("COASTLINE_QWEN4_QSA_TOPK_BITONIC", "1")
    rng = np.random.default_rng(5200)
    n_blocks = 700
    top_k = 600
    offset = n_blocks * 4 - 1
    idx_q = mx.array(rng.standard_normal((1, 2, 4, 128)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    pooled_k = mx.array(rng.standard_normal((1, n_blocks, 128)).astype(np.float32) * 0.4).astype(mx.bfloat16)

    got = qwen4_qsa_indexer_select(idx_q, pooled_k, offset, top_k=top_k, compress_ratio=4)
    monkeypatch.setenv("COASTLINE_QWEN4_QSA_TOPK_BITONIC", "0")
    ref = qwen4_qsa_indexer_select(idx_q, pooled_k, offset, top_k=top_k, compress_ratio=4)
    mx.eval(got, ref)
    assert got.shape == (1, 2, top_k)
    assert np.array_equal(np.asarray(got, dtype=np.int32), np.asarray(ref, dtype=np.int32))


# ==============================================================================
# 6. K6 `M=1, 2` 16-Block SRAM-Cached QSA Scorer
# ==============================================================================


@pytest.mark.parametrize("m", [1, 2])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_qsa_indexer_score_m12_parity_and_causality(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    dtype: mx.Dtype,
) -> None:
    """Verify 16-block/TG SRAM-cached scorer (`M <= 2`) vs narrow MMA scorer and exact FP32."""
    rng = np.random.default_rng(6000 + m * 41)
    n_blocks = 605  # non-multiple of 16 to test boundary guard!
    top_k = 512
    compress_ratio = 4
    offset = n_blocks * compress_ratio - m - 3

    idx_q = mx.array(rng.standard_normal((1, m, 4, 128)).astype(np.float32) * 0.45).astype(dtype)
    pooled_k = mx.array(rng.standard_normal((1, n_blocks, 128)).astype(np.float32) * 0.45).astype(dtype)

    monkeypatch.setenv("COASTLINE_QWEN4_QSA_FAST_INDEXER", "1")
    monkeypatch.setenv("COASTLINE_QWEN4_QSA_TOPK_BITONIC", "1")
    monkeypatch.setenv("COASTLINE_QWEN4_QSA_SCORE_M12", "1")
    assert qwen4_qsa_score_m12_enabled()
    got_m12 = qwen4_qsa_indexer_select(idx_q, pooled_k, offset, top_k=top_k, compress_ratio=compress_ratio)

    monkeypatch.setenv("COASTLINE_QWEN4_QSA_SCORE_M12", "0")
    assert not qwen4_qsa_score_m12_enabled()
    got_narrow = qwen4_qsa_indexer_select(idx_q, pooled_k, offset, top_k=top_k, compress_ratio=compress_ratio)

    mx.eval(got_m12, got_narrow)
    m12_np = np.asarray(got_m12, dtype=np.int32)
    nar_np = np.asarray(got_narrow, dtype=np.int32)

    # Check exact reference score optimality (allowing only FP32 vs MMA rounding ties at cutoff)
    ref_scores = mx.matmul(
        idx_q.astype(mx.float32),
        pooled_k.astype(mx.float32)[:, None, :, :].swapaxes(-1, -2),
    )
    ref_scores = mx.sum(mx.maximum(ref_scores, 0.0), axis=2) / math.sqrt(128.0)
    mx.eval(ref_scores)
    scores_np = np.asarray(ref_scores, dtype=np.float32)[0]

    for row in range(m):
        complete_blks = (offset + row + 1) // compress_ratio
        expected_valid = min(top_k, complete_blks)
        valid_got = m12_np[0, row][m12_np[0, row] >= 0]
        assert len(valid_got) == expected_valid
        assert np.all(m12_np[0, row, expected_valid:] == -1)
        assert np.all(valid_got < complete_blks)
        assert np.all(np.diff(valid_got) > 0)
        got_set = set(int(x) for x in valid_got)
        unselected = [bi for bi in range(complete_blks) if bi not in got_set]
        if unselected:
            assert float(scores_np[row, valid_got].min()) >= float(scores_np[row, unselected].max()) - 1e-4

    # Strict causality check: massive perturbation of future blocks leaves row 0 bit-identical!
    monkeypatch.setenv("COASTLINE_QWEN4_QSA_SCORE_M12", "1")
    early_off = 24  # row 0 complete_blks = 6
    out_a = qwen4_qsa_indexer_select(idx_q, pooled_k, early_off, top_k=top_k, compress_ratio=compress_ratio)
    pk_pert = np.asarray(pooled_k.astype(mx.float32)).copy()
    pk_pert[:, 6:, :] = 500.0
    out_b = qwen4_qsa_indexer_select(
        idx_q, mx.array(pk_pert).astype(dtype), early_off, top_k=top_k, compress_ratio=compress_ratio
    )
    mx.eval(out_a, out_b)
    row0_a = np.asarray(out_a, dtype=np.int32)[0, 0]
    row0_b = np.asarray(out_b, dtype=np.int32)[0, 0]
    assert np.array_equal(row0_a, row0_b)
    assert np.array_equal(row0_a[:6], np.arange(6, dtype=np.int32))
    assert np.all(row0_a[6:] == -1)


# ==============================================================================
# 7. K6 Fused Aligned QSA Block Pooling (`qwen4_qsa_pool_aligned`)
# ==============================================================================


@pytest.mark.parametrize("n_blocks", [1, 4, 17, 128])
@pytest.mark.parametrize("block_offset", [0, 513])
@pytest.mark.parametrize("zero_centered", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_qwen4_qsa_pool_aligned_parity(
    monkeypatch: pytest.MonkeyPatch,
    n_blocks: int,
    block_offset: int,
    zero_centered: bool,
    dtype: mx.Dtype,
) -> None:
    """Verify 1-launch `qwen4_qsa_pool_aligned` matches MLX `reshape -> mean -> norm -> RoPE`."""
    monkeypatch.setenv("COASTLINE_QWEN4_QSA_FAST_INDEXER", "1")
    rng = np.random.default_rng(7000 + n_blocks * 13 + block_offset + int(zero_centered) * 5)
    b = 2
    comp = 4
    extra_tail = 3  # verify unaligned trailing tokens are ignored cleanly
    n_tok = n_blocks * comp + extra_tail
    eps = 1e-6
    rope_theta = 10_000_000.0

    raw_keys = mx.array(rng.standard_normal((b, n_tok, 128)).astype(np.float32) * 0.6).astype(dtype)
    raw_w = mx.array(rng.standard_normal((128,)).astype(np.float32) * 0.15)
    w_in = raw_w if zero_centered else (1.0 + raw_w)

    got = qwen4_qsa_pool_aligned(
        raw_keys,
        w_in,
        block_offset=block_offset,
        compress_ratio=comp,
        rotary_dim=64,
        rope_theta=rope_theta,
        eps=eps,
        zero_centered=zero_centered,
    )
    # Also verify scalar `mx.array` block_offset produces bit-identical output!
    got_arr_off = qwen4_qsa_pool_aligned(
        raw_keys,
        w_in,
        block_offset=mx.array(block_offset, dtype=mx.int32),
        compress_ratio=comp,
        rotary_dim=64,
        rope_theta=rope_theta,
        eps=eps,
        zero_centered=zero_centered,
    )

    # Exact MLX reference matching `Qwen4Attention._update_qsa_pooled_keys_only`
    blk_k = raw_keys[:, : n_blocks * comp, :].reshape(b, n_blocks, comp, 128)
    mean_k = mx.mean(blk_k.astype(mx.float32), axis=2).astype(dtype)
    w_plus_1 = 1.0 + raw_w
    normed = mx.fast.rms_norm(mean_k.astype(mx.float32), w_plus_1, eps).astype(dtype)
    ref = mx.fast.rope(
        normed[:, None, :, :],
        dims=64,
        traditional=False,
        base=rope_theta,
        scale=float(comp),
        offset=block_offset,
    )[:, 0, :, :]

    mx.eval(got, got_arr_off, ref)
    assert got.shape == ref.shape == (b, n_blocks, 128)
    assert got.dtype == dtype
    assert np.array_equal(np.asarray(got.astype(mx.float32)), np.asarray(got_arr_off.astype(mx.float32)))

    diff = np.abs(np.asarray(got.astype(mx.float32)) - np.asarray(ref.astype(mx.float32)))
    assert np.isfinite(diff).all()
    if dtype == mx.float32:
        # `qwen4_qsa_pool_aligned` uses `precise::cos/sin` while `mx.fast.rope` uses hardware SFU `fast::cos/sin`
        # (~3.6e-4 max delta at pos=2052+).
        assert float(diff.max()) < 5e-4
        assert float(diff.mean()) < 5e-5
    elif dtype == mx.float16:
        assert float(diff.max()) < 5e-3
    else:
        assert float(diff.max()) < 2e-2
        assert float(diff.mean()) < 2e-3
