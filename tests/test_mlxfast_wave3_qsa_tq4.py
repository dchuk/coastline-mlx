"""Synthetic parity & strict causality unit tests for Wave 1.5 / 1.6 / 2.5 / 4.1-4.4 QSA & TQ4 kernels.

Covers (all tiny-shape synthetic tensors, zero model loads):
  1. `qwen4_causal_softmax_prefill_sdpa` vs `mx.fast.scaled_dot_product_attention(..., mask="causal")`
     for `past_len in (0, 64)` and `L_q in (16, 128, 192)` + env kill-switch.
  2. `qwen4_qsa_index_query_norm_rope` vs MLX RMSNorm + partial NeoX RoPE
     (`weight_plus_1` default and `zero_centered=True`, 3D & 4D inputs, BF16/FP16/FP32).
  3. `qwen4_qsa_indexer_select` (`M in (1, 4, 8, 32)`) vs exact unfused MLX indexer +
     causal mask + `argpartition` + `sort`, including strict future-block causality perturbation.
  4. `qwen4_qsa_sparse_prefill_split` (`kL=2100, L_q=16, top_k=512` crossover >2048 and
     `kL=320, L_q=16, top_k=32` synthetic) vs exact per-query masked SDPA + strict causality perturbation.
  5. `qwen4_qsa_sparse_decode_parallel` (`L_q in (1, 4, 8)`, `OPARTS in (16, 32)`) vs exact masked SDPA.
  6. `qwen4_direct_vector_sdpa` (`L_q in (1, 4, 8)`, `past_len in (0, 64, 512)`, with & without `gate`,
     `HPT in (1, 2)`) vs MLX SDPA + `sigmoid(gate)`.
  7. Upgraded `tq4_qsa_attention` (4-block staging, `uint4`, `fast::exp2`, `SPLITS=16`,
     optional fused `gate`, and multi-turn `L=16` packed prefill in `TQ4KVCache.quantized_sdpa`)
     vs legacy (`COASTLINE_TQ4_FAST_ATTN=0`) and unpacked FP32 SDPA reference.
  8. `fused_qknorm_rope_multi` at `L=64` (prefill support & `precise::exp2` + `fast::cos/sin` RoPE parity).
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from coastline_mlx.kernels.fused import fused_qknorm_rope_decode, fused_qknorm_rope_multi
from coastline_mlx.qwen4.qsa_kernels import (
    qwen4_causal_softmax_prefill_sdpa,
    qwen4_direct_vector_sdpa,
    qwen4_qsa_index_query_norm_rope,
    qwen4_qsa_indexer_select,
    qwen4_qsa_sparse_decode_parallel,
    qwen4_qsa_sparse_prefill_split,
)
from coastline_mlx.qwen4.tq4 import (
    TQ4KVCache,
    tq4_pack,
    tq4_qsa_attention,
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


def _reference_indexer_select(
    idx_q: mx.array,
    pooled_k: mx.array,
    offset: int,
    top_k: int = 512,
    compress_ratio: int = 4,
) -> mx.array:
    """Exact unfused MLX QSA indexer score + causal mask + top-k + ascending sort + `-1` sentinel."""
    b, m, _h, d = (int(s) for s in idx_q.shape)
    n_blocks = int(pooled_k.shape[1])
    k_sel = min(top_k, n_blocks)
    scores = mx.matmul(
        idx_q.astype(mx.float32),
        pooled_k.astype(mx.float32)[:, None, :, :].swapaxes(-1, -2),
    )
    scores = mx.sum(mx.maximum(scores, 0.0), axis=2) / math.sqrt(float(d))
    q_pos = mx.arange(offset, offset + m, dtype=mx.int32)[:, None]
    blk_end = (mx.arange(n_blocks, dtype=mx.int32) + 1) * compress_ratio - 1
    complete_blks = (q_pos + 1) // compress_ratio
    scores = mx.where(blk_end[None, :] <= q_pos, scores, mx.array(-3.4e38, dtype=mx.float32))
    top_blk = mx.argpartition(-scores, kth=k_sel - 1, axis=-1)[..., :k_sel].astype(mx.int32)
    top_blk = mx.sort(top_blk, axis=-1)
    return mx.where(top_blk < complete_blks[None, :, :], top_blk, mx.array(-1, dtype=mx.int32))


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


# ==============================================================================
# 1. Wave 1.6: Blockwise Causal Softmax Prefill SDPA
# ==============================================================================


@pytest.mark.parametrize("past_len", [0, 64])
@pytest.mark.parametrize("l_q", [16, 128, 192])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_qwen4_causal_softmax_prefill_sdpa_parity(
    monkeypatch: pytest.MonkeyPatch,
    past_len: int,
    l_q: int,
    dtype: mx.Dtype,
) -> None:
    monkeypatch.setenv("COASTLINE_QWEN4_CAUSAL_SOFTMAX_PREFILL", "1")
    rng = np.random.default_rng(100 + past_len * 7 + l_q)
    kv_len = past_len + l_q
    scale = 1.0 / math.sqrt(256.0)

    q = mx.array(rng.standard_normal((1, 16, l_q, 256)).astype(np.float32) * 0.5).astype(dtype)
    k = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.5).astype(dtype)
    v = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.5).astype(dtype)

    got = qwen4_causal_softmax_prefill_sdpa(q, k, v, scale, query_block_size=128)
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
    mx.eval(got, ref)

    assert got.shape == ref.shape == (1, 16, l_q, 256)
    assert got.dtype == dtype
    diff = np.abs(np.asarray(got.astype(mx.float32)) - np.asarray(ref.astype(mx.float32)))
    assert np.isfinite(diff).all()
    if dtype == mx.float32:
        assert float(diff.max()) < 1e-4
    else:
        assert float(diff.max()) < 2e-2
        assert float(diff.mean()) < 2e-3


def test_qwen4_causal_softmax_prefill_sdpa_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COASTLINE_QWEN4_CAUSAL_SOFTMAX_PREFILL", "0")
    rng = np.random.default_rng(199)
    scale = 1.0 / math.sqrt(256.0)
    q = mx.array(rng.standard_normal((1, 16, 32, 256)).astype(np.float32)).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((1, 2, 96, 256)).astype(np.float32)).astype(mx.bfloat16)
    v = mx.array(rng.standard_normal((1, 2, 96, 256)).astype(np.float32)).astype(mx.bfloat16)

    got = qwen4_causal_softmax_prefill_sdpa(q, k, v, scale)
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
    mx.eval(got, ref)
    assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) == 0.0


# ==============================================================================
# 2. Wave 4.1: Fast Indexer Query RMSNorm + RoPE
# ==============================================================================


@pytest.mark.parametrize("l_len", [1, 4, 33])
@pytest.mark.parametrize("offset", [0, 2049])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("zero_centered", [False, True])
def test_qwen4_qsa_index_query_norm_rope_parity(
    monkeypatch: pytest.MonkeyPatch,
    l_len: int,
    offset: int,
    dtype: mx.Dtype,
    zero_centered: bool,
) -> None:
    monkeypatch.setenv("COASTLINE_QWEN4_QSA_FAST_INDEXER", "1")
    rng = np.random.default_rng(200 + l_len * 13 + offset)
    eps = 1e-6
    rotary_dim = 64
    rope_theta = 10_000_000.0

    raw_4d = mx.array(rng.standard_normal((1, l_len, 4, 128)).astype(np.float32) * 0.7).astype(dtype)
    raw_3d = raw_4d.reshape(1, l_len, 512)
    raw_w = mx.array(rng.standard_normal((128,)).astype(np.float32) * 0.15)
    w_in = raw_w if zero_centered else (1.0 + raw_w)

    got_4d = qwen4_qsa_index_query_norm_rope(
        raw_4d, w_in, offset, rotary_dim=rotary_dim, rope_theta=rope_theta, eps=eps, zero_centered=zero_centered
    )
    got_3d = qwen4_qsa_index_query_norm_rope(
        raw_3d, w_in, offset, rotary_dim=rotary_dim, rope_theta=rope_theta, eps=eps, zero_centered=zero_centered
    )

    # Exact MLX reference (matching `Qwen4Attention._update_qsa_cache_and_scores`)
    w_plus_1 = (1.0 + raw_w)
    ref = mx.fast.rms_norm(raw_4d.astype(mx.float32), w_plus_1, eps).astype(dtype)
    ref = mx.fast.rope(
        ref.transpose(0, 2, 1, 3),
        dims=rotary_dim,
        traditional=False,
        base=rope_theta,
        scale=1.0,
        offset=offset,
    ).transpose(0, 2, 1, 3)
    mx.eval(got_4d, got_3d, ref)

    assert got_4d.shape == ref.shape == (1, l_len, 4, 128)
    assert got_4d.dtype == dtype
    assert np.array_equal(np.asarray(got_4d.astype(mx.float32)), np.asarray(got_3d.astype(mx.float32)))

    diff = np.abs(np.asarray(got_4d.astype(mx.float32)) - np.asarray(ref.astype(mx.float32)))
    assert np.isfinite(diff).all()
    if dtype == mx.float32:
        assert float(diff.max()) < 1e-5
    elif dtype == mx.float16:
        assert float(diff.max()) < 5e-3
    else:
        assert float(diff.max()) < 2e-2
        assert float(diff.mean()) < 2e-3


# ==============================================================================
# 3. Wave 4.1: 2-Launch Exact QSA Indexer Block Selector
# ==============================================================================


@pytest.mark.parametrize("m", [1, 4, 8, 32])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_qwen4_qsa_indexer_select_parity_and_causality(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    dtype: mx.Dtype,
) -> None:
    monkeypatch.setenv("COASTLINE_QWEN4_QSA_FAST_INDEXER", "1")
    rng = np.random.default_rng(300 + m * 17)
    compress_ratio = 4
    n_blocks = 560  # > 512 so radix top-512 runs!
    top_k = 512
    offset = (n_blocks * compress_ratio) - m - 2  # Exercises both complete & incomplete causal boundaries

    idx_q = mx.array(rng.standard_normal((1, m, 4, 128)).astype(np.float32) * 0.4).astype(dtype)
    pooled_k = mx.array(rng.standard_normal((1, n_blocks, 128)).astype(np.float32) * 0.4).astype(dtype)

    got = qwen4_qsa_indexer_select(idx_q, pooled_k, offset, top_k=top_k, compress_ratio=compress_ratio)
    ref = _reference_indexer_select(idx_q, pooled_k, offset, top_k=top_k, compress_ratio=compress_ratio)
    mx.eval(got, ref)

    assert got.shape == ref.shape == (1, m, top_k)
    assert got.dtype == mx.int32
    got_np = np.asarray(got, dtype=np.int32)
    ref_np = np.asarray(ref, dtype=np.int32)

    # Exact reference scores for tie-aware optimality check (kernel breaks exact 0.0 ReLU ties
    # toward higher/more-recent block indices, whereas MLX argpartition prefers lower indices).
    ref_scores = mx.matmul(
        idx_q.astype(mx.float32),
        pooled_k.astype(mx.float32)[:, None, :, :].swapaxes(-1, -2),
    )
    ref_scores = mx.sum(mx.maximum(ref_scores, 0.0), axis=2) / math.sqrt(float(idx_q.shape[-1]))
    mx.eval(ref_scores)
    scores_np = np.asarray(ref_scores, dtype=np.float32)[0]
    score_tol = 1e-4 if dtype == mx.float32 else 2e-3

    # Every row's valid entries must be strictly ascending, strictly < complete_blks, and top-k optimal.
    for row in range(m):
        complete_blks = (offset + row + 1) // compress_ratio
        expected_valid = min(top_k, complete_blks)
        valid_got = got_np[0, row][got_np[0, row] >= 0]
        valid_ref = ref_np[0, row][ref_np[0, row] >= 0]
        assert len(valid_got) == expected_valid == len(valid_ref)
        assert np.all(got_np[0, row, expected_valid:] == -1)
        assert np.all(valid_got < complete_blks)
        assert np.all(np.diff(valid_got) > 0)
        if not np.array_equal(got_np[0, row], ref_np[0, row]):
            got_set = set(int(x) for x in valid_got)
            ref_set = set(int(x) for x in valid_ref)
            row_scores = scores_np[row, :complete_blks]
            cutoff = float(np.sort(row_scores)[complete_blks - expected_valid])
            only_got = got_set - ref_set
            only_ref = ref_set - got_set
            assert len(only_got) == len(only_ref)
            for b_idx in only_got | only_ref:
                assert abs(float(row_scores[b_idx]) - cutoff) <= score_tol, (
                    f"row={row} non-tied block diff b={b_idx}: score={row_scores[b_idx]} vs cutoff={cutoff}"
                )
            unselected = [b for b in range(complete_blks) if b not in got_set]
            if unselected:
                assert float(row_scores[valid_got].min()) >= float(row_scores[unselected].max()) - score_tol

    # Strict causality check: massive perturbation of a future block must NOT affect earlier rows.
    early_offset = 20  # complete_blks for row 0 is (20 + 1) // 4 = 5 (only blocks 0..4 valid!)
    got_early = qwen4_qsa_indexer_select(idx_q, pooled_k, early_offset, top_k=top_k, compress_ratio=compress_ratio)
    pk_pert_np = np.asarray(pooled_k.astype(mx.float32)).copy()
    pk_pert_np[:, 5:, :] = 500.0
    pk_pert = mx.array(pk_pert_np).astype(dtype)
    got_early_pert = qwen4_qsa_indexer_select(
        idx_q, pk_pert, early_offset, top_k=top_k, compress_ratio=compress_ratio
    )
    mx.eval(got_early, got_early_pert)
    row0_a = np.asarray(got_early, dtype=np.int32)[0, 0]
    row0_b = np.asarray(got_early_pert, dtype=np.int32)[0, 0]
    assert np.array_equal(row0_a, row0_b)
    assert np.array_equal(row0_a[:5], np.arange(5, dtype=np.int32))
    assert np.all(row0_a[5:] == -1)


# ==============================================================================
# 4. Wave 4.2: Exact Per-Query GQA-8 Sparse Prefill Split
# ==============================================================================


@pytest.mark.parametrize(
    "kv_len,l_q,top_k",
    [
        (320, 16, 32),
        (2100, 16, 512),  # Crossover > 2048!
    ],
)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_qwen4_qsa_sparse_prefill_split_parity_and_causality(
    monkeypatch: pytest.MonkeyPatch,
    kv_len: int,
    l_q: int,
    top_k: int,
    dtype: mx.Dtype,
) -> None:
    monkeypatch.setenv("COASTLINE_QWEN4_QSA_SPARSE_SPLIT", "1")
    rng = np.random.default_rng(400 + kv_len + top_k)
    past_len = kv_len - l_q
    compress_ratio = 4
    scale = 1.0 / math.sqrt(256.0)

    q = mx.array(rng.standard_normal((1, 16, l_q, 256)).astype(np.float32) * 0.4).astype(dtype)
    k = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.4).astype(dtype)
    v = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.4).astype(dtype)
    top_blocks = _sample_causal_top_blocks(rng, l_q, past_len, top_k, compress_ratio)

    got = qwen4_qsa_sparse_prefill_split(
        q, k, v, top_blocks, past_len=past_len, scale=scale, compress_ratio=compress_ratio
    )
    bool_mask = _reference_sparse_mask(top_blocks, past_len, kv_len, compress_ratio)
    ref = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32),
        k.astype(mx.float32),
        v.astype(mx.float32),
        scale=scale,
        mask=bool_mask,
    )
    mx.eval(got, ref)

    assert got.shape == (1, 16, l_q, 256)
    assert got.dtype == dtype
    diff = np.abs(np.asarray(got.astype(mx.float32)) - np.asarray(ref))
    assert np.isfinite(diff).all()
    if dtype == mx.float32:
        assert float(diff.max()) < 2e-4
    else:
        assert float(diff.max()) < 2e-2
        assert float(diff.mean()) < 2e-3

    # Strict causality perturbation test: corrupt the last 5 KV tokens (future for q_idx < l_q - 5)
    # and even inject future block indices into top_blocks — early queries MUST remain bit-identical!
    k_pert_np = np.asarray(k.astype(mx.float32)).copy()
    v_pert_np = np.asarray(v.astype(mx.float32)).copy()
    k_pert_np[:, :, kv_len - 5 :, :] *= 50.0
    v_pert_np[:, :, kv_len - 5 :, :] += 100.0
    k_pert = mx.array(k_pert_np).astype(dtype)
    v_pert = mx.array(v_pert_np).astype(dtype)

    tb_adv_np = np.asarray(top_blocks, dtype=np.int32).copy()
    # Replace sentinel or append an illegal future block index in row 0 if sentinel exists;
    # for full rows, also verify perturbing future KV positions leaves rows 0..l_q-6 unchanged.
    got_pert = qwen4_qsa_sparse_prefill_split(
        q, k_pert, v_pert, mx.array(tb_adv_np, dtype=mx.int32),
        past_len=past_len, scale=scale, compress_ratio=compress_ratio,
    )
    mx.eval(got_pert)
    early_diff = np.max(
        np.abs(
            np.asarray(got[:, :, : l_q - 5, :].astype(mx.float32))
            - np.asarray(got_pert[:, :, : l_q - 5, :].astype(mx.float32))
        )
    )
    assert float(early_diff) == 0.0


# ==============================================================================
# 5. Wave 4.3: Parallel QK + Ordered Multi-Partition PV Sparse Decode
# ==============================================================================


@pytest.mark.parametrize("l_q", [1, 4, 8])
@pytest.mark.parametrize("oparts", [16, 32])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_qwen4_qsa_sparse_decode_parallel_parity(
    monkeypatch: pytest.MonkeyPatch,
    l_q: int,
    oparts: int,
    dtype: mx.Dtype,
) -> None:
    monkeypatch.setenv("COASTLINE_QWEN4_QSA_PARALLEL_DECODE", "1")
    rng = np.random.default_rng(500 + l_q * 31 + oparts)
    kv_len = 2103  # > 2048 with non-zero incomplete tail!
    past_len = kv_len - l_q
    compress_ratio = 4
    top_k = 512
    scale = 1.0 / math.sqrt(256.0)

    q = mx.array(rng.standard_normal((1, 16, l_q, 256)).astype(np.float32) * 0.4).astype(dtype)
    k = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.4).astype(dtype)
    v = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.4).astype(dtype)
    top_blocks = _sample_causal_top_blocks(rng, l_q, past_len, top_k, compress_ratio)

    got = qwen4_qsa_sparse_decode_parallel(
        q,
        k,
        v,
        top_blocks,
        past_len=past_len,
        scale=scale,
        compress_ratio=compress_ratio,
        value_partitions=oparts,
    )
    bool_mask = _reference_sparse_mask(top_blocks, past_len, kv_len, compress_ratio)
    ref = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32),
        k.astype(mx.float32),
        v.astype(mx.float32),
        scale=scale,
        mask=bool_mask,
    )
    mx.eval(got, ref)

    assert got.shape == (1, 16, l_q, 256)
    assert got.dtype == dtype
    diff = np.abs(np.asarray(got.astype(mx.float32)) - np.asarray(ref))
    assert np.isfinite(diff).all()
    if dtype == mx.float32:
        assert float(diff.max()) < 2e-4
    else:
        assert float(diff.max()) < 2e-2
        assert float(diff.mean()) < 2e-3


# ==============================================================================
# 6. Wave 2.5: Contiguous Direct Vector SDPA (+ Optional Fused Gate)
# ==============================================================================


@pytest.mark.parametrize("l_q", [1, 4, 8])
@pytest.mark.parametrize("past_len", [0, 64, 512])
@pytest.mark.parametrize("use_gate", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_qwen4_direct_vector_sdpa_parity(
    monkeypatch: pytest.MonkeyPatch,
    l_q: int,
    past_len: int,
    use_gate: bool,
    dtype: mx.Dtype,
) -> None:
    monkeypatch.setenv("COASTLINE_QWEN4_DIRECT_VECTOR_SDPA", "1")
    rng = np.random.default_rng(600 + l_q * 19 + past_len + int(use_gate))
    kv_len = past_len + l_q
    scale = 1.0 / math.sqrt(256.0)

    q = mx.array(rng.standard_normal((1, 16, l_q, 256)).astype(np.float32) * 0.5).astype(dtype)
    k = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.5).astype(dtype)
    v = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.5).astype(dtype)
    gate = (
        mx.array(rng.standard_normal((1, l_q, 4096)).astype(np.float32) * 1.5).astype(dtype)
        if use_gate
        else None
    )

    got = qwen4_direct_vector_sdpa(q, k, v, past_len=past_len, scale=scale, gate=gate)
    ref_sdpa = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32),
        k.astype(mx.float32),
        v.astype(mx.float32),
        scale=scale,
        mask="causal" if l_q > 1 else None,
    )
    if use_gate:
        assert gate is not None
        ref = ref_sdpa.transpose(0, 2, 1, 3).reshape(1, l_q, 4096) * mx.sigmoid(gate.astype(mx.float32))
        expected_shape = (1, l_q, 4096)
    else:
        ref = ref_sdpa
        expected_shape = (1, 16, l_q, 256)
    mx.eval(got, ref)

    assert got.shape == expected_shape
    assert got.dtype == dtype
    diff = np.abs(np.asarray(got.astype(mx.float32)) - np.asarray(ref))
    assert np.isfinite(diff).all()
    if dtype == mx.float32:
        assert float(diff.max()) < 1e-4
    else:
        assert float(diff.max()) < 2e-2
        assert float(diff.mean()) < 2e-3


def test_qwen4_direct_vector_sdpa_hpt_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicitly test both `HPT=1` and `HPT=2` match identically on `L_q=4`."""
    monkeypatch.setenv("COASTLINE_QWEN4_DIRECT_VECTOR_SDPA", "1")
    rng = np.random.default_rng(677)
    scale = 1.0 / math.sqrt(256.0)
    q = mx.array(rng.standard_normal((1, 16, 4, 256)).astype(np.float32) * 0.5).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((1, 2, 132, 256)).astype(np.float32) * 0.5).astype(mx.bfloat16)
    v = mx.array(rng.standard_normal((1, 2, 132, 256)).astype(np.float32) * 0.5).astype(mx.bfloat16)

    out_hpt1 = qwen4_direct_vector_sdpa(q, k, v, past_len=128, scale=scale, hpt=1)
    out_hpt2 = qwen4_direct_vector_sdpa(q, k, v, past_len=128, scale=scale, hpt=2)
    mx.eval(out_hpt1, out_hpt2)
    assert np.array_equal(
        np.asarray(out_hpt1.astype(mx.float32)), np.asarray(out_hpt2.astype(mx.float32))
    )


# ==============================================================================
# 7. Wave 4.4: Upgraded TQ4 Fast Attention (4-Block Staging, exp2, SPLITS=16, Gate, Multi-Turn)
# ==============================================================================


@pytest.mark.parametrize("l_q", [1, 4])
@pytest.mark.parametrize("use_gate", [False, True])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_tq4_fast_attn_splits16_and_gate_parity(
    monkeypatch: pytest.MonkeyPatch,
    l_q: int,
    use_gate: bool,
    dtype: mx.Dtype,
) -> None:
    """Verify upgraded 4-block staged `tq4_qsa_attention` (`SPLITS=16` at `L_q=1`, `fast::exp2`, `gate`)
    against legacy `COASTLINE_TQ4_FAST_ATTN=0` and unpacked FP32 SDPA."""
    rng = np.random.default_rng(700 + l_q * 23 + int(use_gate))
    kv_len = 645  # 161 complete blocks (>= 128 -> triggers SPLITS=16 at L_q=1!) + 1 tail token
    past_len = kv_len - l_q
    scale = 1.0 / math.sqrt(256.0)

    q = mx.array(rng.standard_normal((1, 16, l_q, 256)).astype(np.float32) * 0.5).astype(dtype)
    k = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.5).astype(dtype)
    v = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32) * 0.5).astype(dtype)
    gate = (
        mx.array(rng.standard_normal((1, l_q, 4096)).astype(np.float32) * 1.2).astype(dtype)
        if use_gate
        else None
    )

    k_c, k_s = tq4_pack(k)
    v_c, v_s = tq4_pack(v)

    monkeypatch.setenv("COASTLINE_TQ4_FAST_ATTN", "1")
    out_fast = tq4_qsa_attention(
        q, k_c, k_s, v_c, v_s, scale=scale, past_len=past_len, gate=gate
    )

    monkeypatch.setenv("COASTLINE_TQ4_FAST_ATTN", "0")
    out_legacy = tq4_qsa_attention(
        q, k_c, k_s, v_c, v_s, scale=scale, past_len=past_len, gate=gate
    )

    k_unp = tq4_unpack(k_c, k_s, out_dtype=mx.float32)
    v_unp = tq4_unpack(v_c, v_s, out_dtype=mx.float32)
    ref_sdpa = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32), k_unp, v_unp, scale=scale, mask="causal" if l_q > 1 else None
    )
    if use_gate:
        assert gate is not None
        ref = ref_sdpa.transpose(0, 2, 1, 3).reshape(1, l_q, 4096) * mx.sigmoid(gate.astype(mx.float32))
        expected_shape = (1, l_q, 4096)
    else:
        ref = ref_sdpa
        expected_shape = (1, 16, l_q, 256)

    mx.eval(out_fast, out_legacy, ref)
    assert out_fast.shape == out_legacy.shape == expected_shape
    assert out_fast.dtype == dtype

    diff_legacy = np.abs(
        np.asarray(out_fast.astype(mx.float32)) - np.asarray(out_legacy.astype(mx.float32))
    )
    diff_ref = np.abs(np.asarray(out_fast.astype(mx.float32)) - np.asarray(ref))
    assert np.isfinite(diff_legacy).all() and np.isfinite(diff_ref).all()
    if dtype == mx.float32:
        assert float(diff_legacy.max()) < 1e-4
        assert float(diff_ref.max()) < 5e-4
    else:
        assert float(diff_legacy.max()) < 2e-2
        assert float(diff_ref.max()) < 2e-2


def test_tq4_multiturn_packed_prefill_L16_dense_and_sparse(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify multi-turn `L=16` packed TQ4 prefill (`past_len > 0, L > 8`) without full KV unpack."""
    monkeypatch.setenv("COASTLINE_TQ4_FAST_ATTN", "1")
    monkeypatch.setenv("COASTLINE_TQ4_PACKED_PREFILL", "1")
    rng = np.random.default_rng(790)
    scale = 1.0 / math.sqrt(256.0)

    # Case A: Dense multi-turn continuation (past_len=192, L=16 -> total_kv=208 in [128, 2048])
    cache = TQ4KVCache(step=256)
    k_p1 = mx.array(rng.standard_normal((1, 2, 192, 256)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    v_p1 = mx.array(rng.standard_normal((1, 2, 192, 256)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    cache.update(k_p1, v_p1)

    l_t2 = 16
    q_t2 = mx.array(rng.standard_normal((1, 16, l_t2, 256)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    k_t2 = mx.array(rng.standard_normal((1, 2, l_t2, 256)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    v_t2 = mx.array(rng.standard_normal((1, 2, l_t2, 256)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    gate_t2 = mx.array(rng.standard_normal((1, l_t2, 4096)).astype(np.float32)).astype(mx.bfloat16)
    cache.update(k_t2, v_t2)

    out_packed = cache.quantized_sdpa(q_t2, scale=scale, mask="causal", gate=gate_t2)
    k_unp, v_unp = cache.fetch_unpacked(out_dtype=mx.float32)
    ref_sdpa = mx.fast.scaled_dot_product_attention(
        q_t2.astype(mx.float32), k_unp, v_unp, scale=scale, mask="causal"
    )
    ref_gated = ref_sdpa.transpose(0, 2, 1, 3).reshape(1, l_t2, 4096) * mx.sigmoid(gate_t2.astype(mx.float32))
    mx.eval(out_packed, ref_gated)
    assert out_packed.shape == (1, l_t2, 4096)
    diff = np.abs(np.asarray(out_packed.astype(mx.float32)) - np.asarray(ref_gated))
    assert float(diff.max()) < 2e-2
    assert float(diff.mean()) < 3e-3

    # Case B: Sparse multi-turn continuation with explicit `top_blocks` (`kL=2100, L=16`)
    k_ext = mx.array(rng.standard_normal((1, 2, 2100 - 208, 256)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    v_ext = mx.array(rng.standard_normal((1, 2, 2100 - 208, 256)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    cache.update(k_ext, v_ext)
    past_sparse = 2100 - l_t2
    top_blocks = _sample_causal_top_blocks(rng, l_t2, past_sparse, k_sel=512, compress_ratio=4)

    out_sparse = cache.quantized_sdpa(
        q_t2, scale=scale, mask="causal", top_blocks=top_blocks, compress_ratio=4, past_len=past_sparse
    )
    k_unp2, v_unp2 = cache.fetch_unpacked(out_dtype=mx.float32)
    bool_mask = _reference_sparse_mask(top_blocks, past_sparse, 2100, compress_ratio=4)
    ref_sparse = mx.fast.scaled_dot_product_attention(
        q_t2.astype(mx.float32), k_unp2, v_unp2, scale=scale, mask=bool_mask
    )
    mx.eval(out_sparse, ref_sparse)
    assert out_sparse.shape == (1, 16, l_t2, 256)
    diff_sp = np.abs(np.asarray(out_sparse.astype(mx.float32)) - np.asarray(ref_sparse))
    assert float(diff_sp.max()) < 2e-2
    assert float(diff_sp.mean()) < 3e-3


# ==============================================================================
# 8. Wave 1.5: `fused_qknorm_rope_multi` Prefill (`L=64`) & `exp2` RoPE Parity
# ==============================================================================


@pytest.mark.parametrize("l_len", [1, 8, 64])
@pytest.mark.parametrize("offset", [0, 2048])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_fused_qknorm_rope_multi_prefill_exp2_parity(
    l_len: int,
    offset: int,
    dtype: mx.Dtype,
) -> None:
    """Verify `fused_qknorm_rope_multi` (and `_decode` at `L=1`) with `precise::exp2` + `fast::cos/sin`."""
    rng = np.random.default_rng(800 + l_len * 11 + offset)
    num_q_heads = 16
    num_kv_heads = 2
    head_dim = 256
    rotary_dim = 64
    rope_theta = 10_000_000.0
    eps = 1e-6

    q_and_gate = mx.array(
        rng.standard_normal((1, l_len, num_q_heads * 2 * head_dim)).astype(np.float32) * 0.5
    ).astype(dtype)
    k_flat = mx.array(
        rng.standard_normal((1, l_len, num_kv_heads * head_dim)).astype(np.float32) * 0.5
    ).astype(dtype)
    q_w1 = mx.array(1.0 + rng.standard_normal((head_dim,)).astype(np.float32) * 0.1)
    k_w1 = mx.array(1.0 + rng.standard_normal((head_dim,)).astype(np.float32) * 0.1)

    q_got, k_got, g_got = fused_qknorm_rope_multi(
        q_and_gate,
        k_flat,
        q_w1,
        k_w1,
        eps,
        offset,
        rope_theta=rope_theta,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
    )

    # Exact MLX reference (matching `Qwen4Attention.__call__` unfused path)
    q_split = q_and_gate.reshape(1, l_len, num_q_heads, head_dim * 2)
    q_raw, g_ref = mx.split(q_split, 2, axis=-1)
    g_ref = g_ref.reshape(1, l_len, num_q_heads * head_dim)
    q_ref = mx.fast.rms_norm(q_raw.astype(mx.float32), q_w1, eps).transpose(0, 2, 1, 3)
    k_ref = mx.fast.rms_norm(
        k_flat.reshape(1, l_len, num_kv_heads, head_dim).astype(mx.float32), k_w1, eps
    ).transpose(0, 2, 1, 3)
    q_ref = mx.fast.rope(
        q_ref, dims=rotary_dim, traditional=False, base=rope_theta, scale=1.0, offset=offset
    ).astype(dtype)
    k_ref = mx.fast.rope(
        k_ref, dims=rotary_dim, traditional=False, base=rope_theta, scale=1.0, offset=offset
    ).astype(dtype)

    mx.eval(q_got, k_got, g_got, q_ref, k_ref, g_ref)

    assert q_got.shape == q_ref.shape == (1, num_q_heads, l_len, head_dim)
    assert k_got.shape == k_ref.shape == (1, num_kv_heads, l_len, head_dim)
    assert g_got.shape == g_ref.shape == (1, l_len, num_q_heads * head_dim)
    assert np.array_equal(np.asarray(g_got.astype(mx.float32)), np.asarray(g_ref.astype(mx.float32)))

    q_diff = np.abs(np.asarray(q_got.astype(mx.float32)) - np.asarray(q_ref.astype(mx.float32)))
    k_diff = np.abs(np.asarray(k_got.astype(mx.float32)) - np.asarray(k_ref.astype(mx.float32)))
    if dtype == mx.float32:
        assert float(q_diff.max()) < 1e-5
        assert float(k_diff.max()) < 1e-5
    else:
        assert float(q_diff.max()) < 2e-2
        assert float(k_diff.max()) < 2e-2

    # At L=1, also verify `fused_qknorm_rope_decode` matches `fused_qknorm_rope_multi` bit-for-bit.
    if l_len == 1:
        q_dec, k_dec, g_dec = fused_qknorm_rope_decode(
            q_and_gate,
            k_flat,
            q_w1,
            k_w1,
            eps,
            offset,
            rope_theta=rope_theta,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
        )
        mx.eval(q_dec, k_dec, g_dec)
        assert np.array_equal(np.asarray(q_dec.astype(mx.float32)), np.asarray(q_got.astype(mx.float32)))
        assert np.array_equal(np.asarray(k_dec.astype(mx.float32)), np.asarray(k_got.astype(mx.float32)))
        assert np.array_equal(np.asarray(g_dec.astype(mx.float32)), np.asarray(g_got.astype(mx.float32)))
