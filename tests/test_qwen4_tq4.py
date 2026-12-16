"""Unit & numerical parity tests for Block-H64 TurboQuant 4-bit KV cache (`TQ4KVCache`) and Metal attention."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import KVCache

from coastline_mlx.qwen4.tq4 import (
    TQ4KVCache,
    tq4_pack,
    tq4_qsa_attention,
    tq4_unpack,
)


def _expand_qsa_bool_mask(
    top_blocks: mx.array,
    past_len: int,
    kv_len: int,
    compress_ratio: int = 4,
) -> mx.array:
    """Exact boolean QSA mask `(1, 1, L_q, kv_len)` matching `Qwen4Attention._compute_qsa_mask`."""
    tb = top_blocks[0] if top_blocks.ndim == 3 else top_blocks
    l_q = int(tb.shape[0])
    n_blocks = kv_len // compress_ratio
    tb_np = np.asarray(tb, dtype=np.int32)
    mask_np = np.zeros((1, 1, l_q, kv_len), dtype=np.bool_)
    for q_idx in range(l_q):
        q_pos = past_len + q_idx
        q_end = q_pos + 1
        for blk in tb_np[q_idx]:
            b = int(blk)
            if 0 <= b < n_blocks:
                start = b * compress_ratio
                mask_np[0, 0, q_idx, start : start + compress_ratio] = True
        if n_blocks * compress_ratio < kv_len:
            mask_np[0, 0, q_idx, n_blocks * compress_ratio : kv_len] = True
        if (q_pos % compress_ratio) != (compress_ratio - 1):
            own_start = (q_pos // compress_ratio) * compress_ratio
            mask_np[0, 0, q_idx, own_start:kv_len] = True
        mask_np[0, 0, q_idx, q_end:] = False
    return mx.array(mask_np)


def _pack_into_padded_buffer(
    k: mx.array,
    v: mx.array,
    extra_cap: int = 19,
    seed: int = 999,
):
    """Pack `(1, h_kv, kv_len, D)` KV into larger pre-allocated buffers filled with nonzero tail sentinel data."""
    k_c, k_s = tq4_pack(k)
    v_c, v_s = tq4_pack(v)
    b, h_kv, kv_len, c_dim = (int(s) for s in k_c.shape)
    s_dim = int(k_s.shape[3])
    cap = kv_len + extra_cap
    rng = np.random.default_rng(seed)

    # Fill unused tail capacity with large non-zero codes/scales to catch any OOB / future-token reads.
    tail_c = mx.array(rng.integers(0, 256, size=(b, h_kv, extra_cap, c_dim), dtype=np.uint8))
    tail_s = mx.full((b, h_kv, extra_cap, s_dim), 25.0, dtype=mx.float16)

    kc_buf = mx.concatenate([k_c, tail_c], axis=2)
    ks_buf = mx.concatenate([k_s, tail_s], axis=2)
    vc_buf = mx.concatenate([v_c, tail_c], axis=2)
    vs_buf = mx.concatenate([v_s, tail_s], axis=2)
    assert int(kc_buf.shape[2]) == cap
    return kc_buf, ks_buf, vc_buf, vs_buf


@pytest.mark.parametrize("in_dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize("block_offset", [0, 1])
def test_tq4_pack_unpack_roundtrip_snr_and_compression(
    in_dtype: mx.Dtype,
    block_offset: int,
) -> None:
    rng = np.random.default_rng(42 + block_offset)
    x_np = rng.standard_normal((1, 2, 256, 256)).astype(np.float32)
    x = mx.array(x_np).astype(in_dtype)

    codes, scales = tq4_pack(x, block_offset=block_offset)
    x_rec_f32 = tq4_unpack(codes, scales, block_offset=block_offset, out_dtype=mx.float32)
    x_rec_bf16 = tq4_unpack(codes, scales, block_offset=block_offset, out_dtype=mx.bfloat16)
    mx.eval(codes, scales, x_rec_f32, x_rec_bf16)

    assert codes.shape == (1, 2, 256, 128)
    assert codes.dtype == mx.uint8
    assert scales.shape == (1, 2, 256, 4)
    assert scales.dtype == mx.float16
    assert x_rec_f32.shape == (1, 2, 256, 256)
    assert x_rec_f32.dtype == mx.float32
    assert x_rec_bf16.shape == (1, 2, 256, 256)
    assert x_rec_bf16.dtype == mx.bfloat16

    # 4.25 bits/dim vs 16-bit BF16 => exact 64 / 17 = 3.7647x compression ratio
    bf16_bytes = x.size * 2
    tq4_bytes = codes.nbytes + scales.nbytes
    ratio = bf16_bytes / tq4_bytes
    assert abs(ratio - (64.0 / 17.0)) < 1e-6
    assert ratio > 3.76

    x_ref = np.asarray(x.astype(mx.float32))
    rec_f32 = np.asarray(x_rec_f32)
    rec_bf16 = np.asarray(x_rec_bf16.astype(mx.float32))
    sig_pow = float(np.mean(x_ref * x_ref))
    snr_f32 = 10.0 * math.log10(sig_pow / float(np.mean((x_ref - rec_f32) ** 2)))
    snr_bf16 = 10.0 * math.log10(sig_pow / float(np.mean((x_ref - rec_bf16) ** 2)))
    assert snr_f32 > 19.5
    assert snr_bf16 > 19.5


def test_tq4_pack_non_contiguous_and_zeros() -> None:
    rng = np.random.default_rng(123)
    x_raw = mx.array(rng.standard_normal((1, 64, 2, 256)).astype(np.float32)).astype(mx.bfloat16)
    x_noncontig = x_raw.transpose(0, 2, 1, 3)
    x_contig = mx.contiguous(x_noncontig)

    c1, s1 = tq4_pack(x_noncontig)
    c2, s2 = tq4_pack(x_contig)
    mx.eval(c1, s1, c2, s2)
    assert np.array_equal(np.asarray(c1), np.asarray(c2))
    assert np.array_equal(np.asarray(s1), np.asarray(s2))

    z = mx.zeros((1, 2, 8, 256), dtype=mx.bfloat16)
    zc, zs = tq4_pack(z)
    z_rec = tq4_unpack(zc, zs, out_dtype=mx.float32)
    mx.eval(z_rec)
    z_np = np.asarray(z_rec)
    assert np.isfinite(z_np).all()
    assert float(np.max(np.abs(z_np))) == 0.0


@pytest.mark.parametrize("kv_len", [37, 300, 1025])
@pytest.mark.parametrize("q_dtype", [mx.float32, mx.bfloat16])
def test_tq4_qsa_attention_dense_decode_splits(kv_len: int, q_dtype: mx.Dtype) -> None:
    """Verify `L_q = 1` dense TQ4 attention across SPLITS=1 (37), SPLITS=4 (300), and SPLITS=8 (1025)."""
    rng = np.random.default_rng(1000 + kv_len)
    scale = 1.0 / math.sqrt(256.0)
    q = mx.array(rng.standard_normal((1, 16, 1, 256)).astype(np.float32)).astype(q_dtype)
    k = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32)).astype(q_dtype)
    v = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32)).astype(q_dtype)

    kc_buf, ks_buf, vc_buf, vs_buf = _pack_into_padded_buffer(k, v, extra_cap=19, seed=kv_len)
    out = tq4_qsa_attention(
        q,
        kc_buf,
        ks_buf,
        vc_buf,
        vs_buf,
        scale=scale,
        past_len=kv_len - 1,
        top_blocks=None,
        compress_ratio=4,
    )

    k_unp_f32 = tq4_unpack(kc_buf[:, :, :kv_len, :], ks_buf[:, :, :kv_len, :], out_dtype=mx.float32)
    v_unp_f32 = tq4_unpack(vc_buf[:, :, :kv_len, :], vs_buf[:, :, :kv_len, :], out_dtype=mx.float32)
    ref_f32 = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32), k_unp_f32, v_unp_f32, scale=scale, mask=None
    )
    mx.eval(out, ref_f32)

    assert out.shape == (1, 16, 1, 256)
    assert out.dtype == q_dtype
    diff_f32 = np.abs(np.asarray(out.astype(mx.float32)) - np.asarray(ref_f32))
    assert np.isfinite(diff_f32).all()

    if q_dtype == mx.float32:
        assert float(diff_f32.max()) < 5e-4
    else:
        assert float(diff_f32.max()) < 2e-2
        assert float(diff_f32.mean()) < 3e-3
        k_unp_bf = tq4_unpack(kc_buf[:, :, :kv_len, :], ks_buf[:, :, :kv_len, :], out_dtype=mx.bfloat16)
        v_unp_bf = tq4_unpack(vc_buf[:, :, :kv_len, :], vs_buf[:, :, :kv_len, :], out_dtype=mx.bfloat16)
        ref_bf = mx.fast.scaled_dot_product_attention(q, k_unp_bf, v_unp_bf, scale=scale, mask=None)
        mx.eval(ref_bf)
        diff_bf = np.abs(np.asarray(out.astype(mx.float32)) - np.asarray(ref_bf.astype(mx.float32)))
        assert float(diff_bf.max()) < 3e-2
        assert float(diff_bf.mean()) < 5e-3


@pytest.mark.parametrize("past_len", [120, 296])
@pytest.mark.parametrize("q_dtype", [mx.float32, mx.bfloat16])
def test_tq4_qsa_attention_dense_multi_query_causal(past_len: int, q_dtype: mx.Dtype) -> None:
    """Verify `L_q = 8` causal dense TQ4 attention (`past_len=120 -> kv_len=128`, plus multi-split `296 -> 304`)."""
    l_q = 8
    kv_len = past_len + l_q
    rng = np.random.default_rng(2000 + past_len)
    scale = 1.0 / math.sqrt(256.0)
    q = mx.array(rng.standard_normal((1, 16, l_q, 256)).astype(np.float32)).astype(q_dtype)
    k = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32)).astype(q_dtype)
    v = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32)).astype(q_dtype)

    kc_buf, ks_buf, vc_buf, vs_buf = _pack_into_padded_buffer(k, v, extra_cap=13, seed=past_len)
    out = tq4_qsa_attention(
        q,
        kc_buf,
        ks_buf,
        vc_buf,
        vs_buf,
        scale=scale,
        past_len=past_len,
        top_blocks=None,
        compress_ratio=4,
    )

    k_unp = tq4_unpack(kc_buf[:, :, :kv_len, :], ks_buf[:, :, :kv_len, :], out_dtype=mx.float32)
    v_unp = tq4_unpack(vc_buf[:, :, :kv_len, :], vs_buf[:, :, :kv_len, :], out_dtype=mx.float32)
    ref = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32), k_unp, v_unp, scale=scale, mask="causal"
    )
    mx.eval(out, ref)

    assert out.shape == (1, 16, l_q, 256)
    assert out.dtype == q_dtype
    diff = np.abs(np.asarray(out.astype(mx.float32)) - np.asarray(ref))
    assert np.isfinite(diff).all()
    if q_dtype == mx.float32:
        assert float(diff.max()) < 5e-4
    else:
        assert float(diff.max()) < 2e-2
        assert float(diff.mean()) < 3e-3


@pytest.mark.parametrize("l_q", [1, 8])
@pytest.mark.parametrize("q_dtype", [mx.float32, mx.bfloat16])
def test_tq4_qsa_attention_sparse_top_blocks(l_q: int, q_dtype: mx.Dtype) -> None:
    """Verify sparse QSA `top_blocks` (`kv_len=2503`, `compress_ratio=4`) including incomplete causal tail."""
    kv_len = 2503
    past_len = kv_len - l_q
    compress_ratio = 4
    k_sel = 512
    rng = np.random.default_rng(3000 + l_q)
    scale = 1.0 / math.sqrt(256.0)

    q = mx.array(rng.standard_normal((1, 16, l_q, 256)).astype(np.float32)).astype(q_dtype)
    k = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32)).astype(q_dtype)
    v = mx.array(rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32)).astype(q_dtype)
    kc_buf, ks_buf, vc_buf, vs_buf = _pack_into_padded_buffer(k, v, extra_cap=21, seed=3000 + l_q)

    # Sample distinct causally valid blocks per query, plus exercise `-1` sentinel padding on the last slot.
    tb_np = np.full((l_q, k_sel), -1, dtype=np.int32)
    for q_idx in range(l_q):
        q_end = past_len + q_idx + 1
        complete_blks = q_end // compress_ratio
        n_pick = min(k_sel - 1, complete_blks)
        tb_np[q_idx, :n_pick] = rng.choice(complete_blks, size=n_pick, replace=False).astype(np.int32)
    top_blocks = mx.array(tb_np, dtype=mx.int32)

    out = tq4_qsa_attention(
        q,
        kc_buf,
        ks_buf,
        vc_buf,
        vs_buf,
        scale=scale,
        past_len=past_len,
        top_blocks=top_blocks,
        compress_ratio=compress_ratio,
    )
    # Also verify 3D `(1, L_q, k_sel)` top_blocks input produces bit-identical output.
    out_3d = tq4_qsa_attention(
        q,
        kc_buf,
        ks_buf,
        vc_buf,
        vs_buf,
        scale=scale,
        past_len=past_len,
        top_blocks=top_blocks[None, :, :],
        compress_ratio=compress_ratio,
    )

    bool_mask = _expand_qsa_bool_mask(top_blocks, past_len=past_len, kv_len=kv_len, compress_ratio=compress_ratio)
    k_unp = tq4_unpack(kc_buf[:, :, :kv_len, :], ks_buf[:, :, :kv_len, :], out_dtype=mx.float32)
    v_unp = tq4_unpack(vc_buf[:, :, :kv_len, :], vs_buf[:, :, :kv_len, :], out_dtype=mx.float32)
    ref = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32), k_unp, v_unp, scale=scale, mask=bool_mask
    )
    mx.eval(out, out_3d, ref)

    assert out.shape == (1, 16, l_q, 256)
    assert out.dtype == q_dtype
    assert np.array_equal(np.asarray(out.astype(mx.float32)), np.asarray(out_3d.astype(mx.float32)))

    diff = np.abs(np.asarray(out.astype(mx.float32)) - np.asarray(ref))
    assert np.isfinite(diff).all()
    if q_dtype == mx.float32:
        assert float(diff.max()) < 5e-4
    else:
        assert float(diff.max()) < 2e-2
        assert float(diff.mean()) < 3e-3


def test_tq4_qsa_attention_sparse_causal_future_and_partial_block_guard() -> None:
    """Critical causal check: when `L_q > 1` and `top_blocks` includes `complete_blks` (partial block
    containing `q_end - 1`) or future blocks `> complete_blks`, no future token leaks and tail tokens
    are never double-counted."""
    kv_len = 2052  # n_blocks = 513
    l_q = 8
    past_len = kv_len - l_q  # 2044
    compress_ratio = 4
    k_sel = 512
    rng = np.random.default_rng(4040)
    scale = 1.0 / math.sqrt(256.0)

    q = mx.array(rng.standard_normal((1, 16, l_q, 256)).astype(np.float32))
    k_np = rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32)
    v_np = rng.standard_normal((1, 2, kv_len, 256)).astype(np.float32)
    # Place large adversarial magnitudes in the last 7 tokens so any causal leak explodes error.
    k_np[:, :, 2045:, :] *= 15.0
    v_np[:, :, 2045:, :] += 25.0
    k = mx.array(k_np)
    v = mx.array(v_np)
    kc_buf, ks_buf, vc_buf, vs_buf = _pack_into_padded_buffer(k, v, extra_cap=16, seed=4040)

    tb_np = np.zeros((l_q, k_sel), dtype=np.int32)
    for q_idx in range(l_q):
        q_end = past_len + q_idx + 1
        complete_blks = q_end // compress_ratio
        if complete_blks < k_sel:
            # Mirrors `argpartition(-scores, kth=511)` picking 511 valid blocks + 1 masked block!
            tb_np[q_idx, :complete_blks] = np.arange(complete_blks, dtype=np.int32)
            # Alternate between `complete_blks` (partial block) and `complete_blks + 1` (pure future block)
            tb_np[q_idx, complete_blks] = complete_blks + (q_idx % 2)
        else:
            tb_np[q_idx, :] = rng.choice(complete_blks, size=k_sel, replace=False).astype(np.int32)
    top_blocks = mx.array(tb_np, dtype=mx.int32)

    out = tq4_qsa_attention(
        q,
        kc_buf,
        ks_buf,
        vc_buf,
        vs_buf,
        scale=scale,
        past_len=past_len,
        top_blocks=top_blocks,
        compress_ratio=compress_ratio,
    )
    bool_mask = _expand_qsa_bool_mask(top_blocks, past_len=past_len, kv_len=kv_len, compress_ratio=compress_ratio)
    k_unp = tq4_unpack(kc_buf[:, :, :kv_len, :], ks_buf[:, :, :kv_len, :], out_dtype=mx.float32)
    v_unp = tq4_unpack(vc_buf[:, :, :kv_len, :], vs_buf[:, :, :kv_len, :], out_dtype=mx.float32)
    ref = mx.fast.scaled_dot_product_attention(q, k_unp, v_unp, scale=scale, mask=bool_mask)
    mx.eval(out, ref)

    diff = np.abs(np.asarray(out) - np.asarray(ref))
    assert np.isfinite(diff).all()
    assert float(diff.max()) < 5e-4


def test_tq4_kv_cache_growth_trim_clone_and_state() -> None:
    """Verify `TQ4KVCache` incremental updates across >256 growth, `trim()`, `clone()`, `state`, and `make_mask`."""
    cache = TQ4KVCache(step=256)
    assert cache.offset == 0
    assert cache.size() == 0
    assert cache.empty() is True
    assert cache.is_trimmable() is True
    assert cache.nbytes == 0
    assert cache.state == ()
    mx.eval([cache.state])  # must succeed before init

    # Compare make_mask with mlx_lm KVCache at offset=0 (using mlx_lm's exact signature)
    kv_ref = KVCache()
    assert cache.make_mask(1, return_array=False, window_size=None) == kv_ref.make_mask(
        1, return_array=False, window_size=None
    )
    assert cache.make_mask(4, return_array=False, window_size=None) == kv_ref.make_mask(
        4, return_array=False, window_size=None
    )

    rng = np.random.default_rng(777)
    chunks = [100, 120, 60, 1, 1, 18]  # total = 300 (> 256 growth boundary!)
    total = sum(chunks)
    full_k = mx.array(rng.standard_normal((1, 2, total, 256)).astype(np.float32)).astype(mx.bfloat16)
    full_v = mx.array(rng.standard_normal((1, 2, total, 256)).astype(np.float32)).astype(mx.bfloat16)

    pos = 0
    for c_len in chunks:
        new_off = cache.update(full_k[:, :, pos : pos + c_len, :], full_v[:, :, pos : pos + c_len, :])
        pos += c_len
        assert new_off == pos
        assert cache.offset == pos

    assert cache.empty() is False
    assert cache.k_codes is not None and cache.k_codes.shape == (1, 2, 512, 128)
    assert cache.k_scales is not None and cache.k_scales.shape == (1, 2, 512, 4)
    assert len(cache.state) == 4
    mx.eval([cache.state])

    # Verify exact 3.765x compression ratio vs BF16 KV of the same 512-slot capacity
    expected_bytes = 2 * (1 * 2 * 512 * 128 * 1 + 1 * 2 * 512 * 4 * 2)
    bf16_cap_bytes = 2 * (1 * 2 * 512 * 256 * 2)
    assert cache.nbytes == expected_bytes
    assert abs((bf16_cap_bytes / cache.nbytes) - (64.0 / 17.0)) < 1e-6

    # Verify make_mask parity against KVCache at offset=300
    kv_ref.offset = 300
    assert cache.make_mask(1, return_array=False, window_size=None) == kv_ref.make_mask(
        1, return_array=False, window_size=None
    )
    assert cache.make_mask(4, return_array=False, window_size=None) == kv_ref.make_mask(
        4, return_array=False, window_size=None
    )
    m_arr_tq = cache.make_mask(4, return_array=True, window_size=None)
    m_arr_kv = kv_ref.make_mask(4, return_array=True, window_size=None)
    m_win_tq = cache.make_mask(4, return_array=False, window_size=64)
    m_win_kv = kv_ref.make_mask(4, return_array=False, window_size=64)
    mx.eval(m_arr_tq, m_arr_kv, m_win_tq, m_win_kv)
    assert np.array_equal(np.asarray(m_arr_tq), np.asarray(m_arr_kv))
    assert np.array_equal(np.asarray(m_win_tq), np.asarray(m_win_kv))

    # Verify incremental unpack matches single-shot pack/unpack exactly
    k_inc, v_inc = cache.fetch_unpacked(out_dtype=mx.float32)
    k_ref = tq4_unpack(*tq4_pack(full_k), out_dtype=mx.float32)
    v_ref = tq4_unpack(*tq4_pack(full_v), out_dtype=mx.float32)
    mx.eval(k_inc, v_inc, k_ref, v_ref)
    assert float(mx.max(mx.abs(k_inc - k_ref)).item()) == 0.0
    assert float(mx.max(mx.abs(v_inc - v_ref)).item()) == 0.0

    # Clone independence: mutate original via trim + new update, confirm clone stays bit-identical
    cloned = cache.clone()
    assert cloned.offset == total
    assert cloned.k_codes is not None and cloned.k_codes.shape == (1, 2, total, 128)
    assert cloned.k_codes is not cache.k_codes

    trimmed = cache.trim(40)
    assert trimmed == 40
    assert cache.offset == 260
    assert cloned.offset == 300

    k_repl = mx.array(rng.standard_normal((1, 2, 20, 256)).astype(np.float32)).astype(mx.bfloat16)
    v_repl = mx.array(rng.standard_normal((1, 2, 20, 256)).astype(np.float32)).astype(mx.bfloat16)
    cache.update(k_repl, v_repl)
    assert cache.offset == 280

    # Clone must still match original 300 tokens bit-for-bit
    k_cl, v_cl = cloned.fetch_unpacked(out_dtype=mx.float32)
    mx.eval(k_cl, v_cl)
    assert float(mx.max(mx.abs(k_cl - k_ref)).item()) == 0.0
    assert float(mx.max(mx.abs(v_cl - v_ref)).item()) == 0.0

    # Trim + append parity against a fresh cache built from [0:260] + [k_repl, v_repl]
    clean_cache = TQ4KVCache(step=256)
    clean_cache.update(full_k[:, :, :260, :], full_v[:, :, :260, :])
    clean_cache.update(k_repl, v_repl)

    q_probe = mx.array(rng.standard_normal((1, 16, 1, 256)).astype(np.float32)).astype(mx.bfloat16)
    scale = 1.0 / math.sqrt(256.0)
    out_trimmed = cache.quantized_sdpa(q_probe, scale=scale, mask=None)
    out_clean = clean_cache.quantized_sdpa(q_probe, scale=scale, mask=None)
    k_t, v_t = cache.fetch_unpacked(out_dtype=mx.float32)
    k_c, v_c = clean_cache.fetch_unpacked(out_dtype=mx.float32)
    mx.eval(out_trimmed, out_clean, k_t, v_t, k_c, v_c)
    assert float(mx.max(mx.abs(k_t - k_c)).item()) == 0.0
    assert float(mx.max(mx.abs(v_t - v_c)).item()) == 0.0
    assert float(mx.max(mx.abs(out_trimmed.astype(mx.float32) - out_clean.astype(mx.float32))).item()) == 0.0

    # Trim beyond offset clamps cleanly to 0
    assert cache.trim(9999) == 280
    assert cache.offset == 0
    assert cache.empty() is True


def test_tq4_kv_cache_quantized_sdpa_paths() -> None:
    """Verify cold-prefill fast-path, fused decode/verify fast-path, multi-turn fallback, and boolean-mask fallback."""
    rng = np.random.default_rng(5555)
    scale = 1.0 / math.sqrt(256.0)
    cache = TQ4KVCache(step=256)

    # 1. Cold-prefill fast-path: past_len == 0, L_q > 8, raw_kv provided -> exact unquantized SDPA!
    l_cold = 32
    q_cold = mx.array(rng.standard_normal((1, 16, l_cold, 256)).astype(np.float32)).astype(mx.bfloat16)
    k_cold = mx.array(rng.standard_normal((1, 2, l_cold, 256)).astype(np.float32)).astype(mx.bfloat16)
    v_cold = mx.array(rng.standard_normal((1, 2, l_cold, 256)).astype(np.float32)).astype(mx.bfloat16)
    cache.update(k_cold, v_cold)
    out_cold = cache.quantized_sdpa(
        q_cold, scale=scale, mask="causal", raw_kv=(k_cold, v_cold)
    )
    ref_cold = mx.fast.scaled_dot_product_attention(q_cold, k_cold, v_cold, scale=scale, mask="causal")
    mx.eval(out_cold, ref_cold)
    assert float(mx.max(mx.abs(out_cold.astype(mx.float32) - ref_cold.astype(mx.float32))).item()) == 0.0

    # 2. Fused Metal decode fast-path (L_q = 1)
    q_dec = mx.array(rng.standard_normal((1, 16, 1, 256)).astype(np.float32)).astype(mx.bfloat16)
    k_dec = mx.array(rng.standard_normal((1, 2, 1, 256)).astype(np.float32)).astype(mx.bfloat16)
    v_dec = mx.array(rng.standard_normal((1, 2, 1, 256)).astype(np.float32)).astype(mx.bfloat16)
    cache.update(k_dec, v_dec)
    out_dec = cache.quantized_sdpa(q_dec, scale=scale, mask=None)
    assert cache.k_codes is not None and cache.k_scales is not None
    assert cache.v_codes is not None and cache.v_scales is not None
    ref_dec_direct = tq4_qsa_attention(
        q_dec,
        cache.k_codes,
        cache.k_scales,
        cache.v_codes,
        cache.v_scales,
        scale=scale,
        past_len=l_cold,
        top_blocks=None,
    )
    mx.eval(out_dec, ref_dec_direct)
    assert float(mx.max(mx.abs(out_dec.astype(mx.float32) - ref_dec_direct.astype(mx.float32))).item()) == 0.0

    # 3. Fused Metal speculative-verify fast-path (L_q = 4, mask="causal")
    q_ver = mx.array(rng.standard_normal((1, 16, 4, 256)).astype(np.float32)).astype(mx.bfloat16)
    k_ver = mx.array(rng.standard_normal((1, 2, 4, 256)).astype(np.float32)).astype(mx.bfloat16)
    v_ver = mx.array(rng.standard_normal((1, 2, 4, 256)).astype(np.float32)).astype(mx.bfloat16)
    cache.update(k_ver, v_ver)
    out_ver = cache.quantized_sdpa(q_ver, scale=scale, mask="causal")
    ref_ver_direct = tq4_qsa_attention(
        q_ver,
        cache.k_codes,
        cache.k_scales,
        cache.v_codes,
        cache.v_scales,
        scale=scale,
        past_len=l_cold + 1,
        top_blocks=None,
    )
    mx.eval(out_ver, ref_ver_direct)
    assert float(mx.max(mx.abs(out_ver.astype(mx.float32) - ref_ver_direct.astype(mx.float32))).item()) == 0.0

    # 4. Explicit boolean mask array with top_blocks=None routes cleanly to fallback SDPA
    l_mask = 4
    q_msk = mx.array(rng.standard_normal((1, 16, l_mask, 256)).astype(np.float32)).astype(mx.bfloat16)
    k_msk = mx.array(rng.standard_normal((1, 2, l_mask, 256)).astype(np.float32)).astype(mx.bfloat16)
    v_msk = mx.array(rng.standard_normal((1, 2, l_mask, 256)).astype(np.float32)).astype(mx.bfloat16)
    prev_off = cache.offset
    cache.update(k_msk, v_msk)
    custom_mask = mx.zeros((1, 1, l_mask, cache.offset), dtype=mx.bool_)
    custom_mask[:, :, :, :prev_off] = True
    out_msk = cache.quantized_sdpa(q_msk, scale=scale, mask=custom_mask)
    k_unp, v_unp = cache.fetch_unpacked(out_dtype=q_msk.dtype)
    ref_msk = mx.fast.scaled_dot_product_attention(q_msk, k_unp, v_unp, scale=scale, mask=custom_mask)
    mx.eval(out_msk, ref_msk)
    assert float(mx.max(mx.abs(out_msk.astype(mx.float32) - ref_msk.astype(mx.float32))).item()) == 0.0

    # 5. Multi-turn prefill fallback: past_len > 0, L_q > 8 (bypasses cold-prefill even when raw_kv is passed)
    l_turn2 = 16
    q_t2 = mx.array(rng.standard_normal((1, 16, l_turn2, 256)).astype(np.float32)).astype(mx.bfloat16)
    k_t2 = mx.array(rng.standard_normal((1, 2, l_turn2, 256)).astype(np.float32)).astype(mx.bfloat16)
    v_t2 = mx.array(rng.standard_normal((1, 2, l_turn2, 256)).astype(np.float32)).astype(mx.bfloat16)
    cache.update(k_t2, v_t2)
    out_t2 = cache.quantized_sdpa(
        q_t2, scale=scale, mask="causal", raw_kv=(k_t2, v_t2)
    )
    k_unp2, v_unp2 = cache.fetch_unpacked(out_dtype=q_t2.dtype)
    ref_t2 = mx.fast.scaled_dot_product_attention(q_t2, k_unp2, v_unp2, scale=scale, mask="causal")
    mx.eval(out_t2, ref_t2)
    assert float(mx.max(mx.abs(out_t2.astype(mx.float32) - ref_t2.astype(mx.float32))).item()) == 0.0
