"""Unit & numerical parity tests for Inkling-2-Mini 4-bit TurboQuant KV cache (`TQ4VisitKVCache`)."""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from coastline_mlx.inkling2.fused import (
    flash_prefill_gqa_rel_sink,
    gqa_online_decode_rel,
)
from coastline_mlx.inkling2.kv_tq4 import (
    TQ4VisitKVCache,
    tq4_inkling_decode,
    tq4_pack,
    tq4_pack_k_qjl,
)
from coastline_mlx.inkling2.model import VisitKVCache


def _cos_sim_and_rel_l2(a: mx.array, b: mx.array) -> tuple[float, float]:
    af = np.asarray(a.astype(mx.float32), dtype=np.float64).reshape(-1)
    bf = np.asarray(b.astype(mx.float32), dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    assert na > 0.0 and nb > 0.0
    cos = float(np.dot(af, bf) / (na * nb))
    rel = float(np.linalg.norm(af - bf) / nb)
    return cos, rel


def _compute_rel_logits_global(
    r_raw: mx.array,
    rel_scale: mx.array,
    rel_proj_t: mx.array,
    q_start_abs: int,
) -> mx.array:
    """Exact Inkling global rel_logits: L2-clip(8.0) -> bf16 -> log_scale -> bf16 -> @ rel_proj_t.T."""
    t = int(r_raw.shape[0])
    rf = r_raw.astype(mx.float32) * rel_scale[None, :, :].astype(mx.float32)
    norm = mx.sqrt(mx.sum(rf * rf, axis=-1, keepdims=True))
    fac = mx.minimum(8.0 / (norm + 1e-6), 1.0)
    r_clip = (rf * fac).astype(mx.bfloat16)
    pos = mx.arange(q_start_abs, q_start_abs + t, dtype=mx.int32)
    tau = 1.0 + 0.1 * mx.log(mx.maximum((pos.astype(mx.float32) + 1.0) / 8192.0, 1.0))
    r_ls = (r_clip.astype(mx.float32) * tau[:, None, None]).astype(mx.bfloat16)
    return r_ls.astype(mx.float32) @ rel_proj_t.T


@pytest.mark.parametrize("use_qjl", [False, True])
def test_tq4_visit_kv_cache_compression_ratio_and_contract(use_qjl: bool) -> None:
    """Verify `TQ4VisitKVCache` contract, < 0.35x FP16 compression at T=4096, and pack/unpack SNR."""
    with pytest.raises(ValueError, match="global"):
        TQ4VisitKVCache(is_ring=True)

    tq4 = TQ4VisitKVCache(use_qjl=use_qjl)
    fp16 = VisitKVCache(is_ring=False, window=0, n_kv=8, head_dim=128)

    assert tq4.is_ring is False
    assert tq4.window == 0
    assert tq4.n_kv == 8
    assert tq4.head_dim == 128
    assert tq4.offset == 0
    assert tq4.ring_ptr == 0
    assert tq4.STEP == 256
    assert len(tq4.state) == (6 if use_qjl else 4)

    # Empty append is a clean no-op
    empty = mx.zeros((0, 8, 128), dtype=mx.float16)
    assert tq4.append(empty, empty) == (0, 0, 0, 0)

    rng = np.random.default_rng(100 + int(use_qjl))
    chunks = [500, 1000, 2596]  # total = 4096 (exact multiple of STEP=256)
    k_parts = []
    v_parts = []
    prev_off = 0
    for c_len in chunks:
        kc = mx.array(rng.standard_normal((c_len, 8, 128)).astype(np.float32)).astype(mx.float16)
        vc = mx.array(rng.standard_normal((c_len, 8, 128)).astype(np.float32)).astype(mx.float16)
        k_parts.append(kc)
        v_parts.append(vc)
        meta_tq = tq4.append(kc, vc)
        meta_fp = fp16.append(kc, vc)
        assert meta_tq == (prev_off + c_len, 0, prev_off, 0)
        assert meta_tq == meta_fp
        prev_off += c_len

    mx.eval(*tq4.state, fp16.k, fp16.v)
    assert tq4.offset == 4096
    assert fp16.offset == 4096

    fp16_bytes = int(fp16.k.nbytes + fp16.v.nbytes)
    tq4_bytes = tq4.approx_bytes
    ratio = tq4_bytes / fp16_bytes
    assert ratio < 0.35
    expected_ratio = (156.0 / 512.0) if use_qjl else (136.0 / 512.0)
    assert abs(ratio - expected_ratio) < 1e-6

    # Verify QJL pack produces bit-identical (codes, scales) to qwen4.tq4.tq4_pack
    if use_qjl:
        k_sample = k_parts[0][:32]
        c_ref, s_ref = tq4_pack(k_sample)
        c_qjl, s_qjl, _, _ = tq4_pack_k_qjl(k_sample)
        mx.eval(c_ref, s_ref, c_qjl, s_qjl)
        assert mx.array_equal(c_ref, c_qjl).item()
        assert mx.array_equal(s_ref, s_qjl).item()

    # Verify unpacked SNR > 19.5 dB
    k_all = mx.concatenate(k_parts, axis=0)
    v_all = mx.concatenate(v_parts, axis=0)
    k_unp, v_unp = tq4.fetch_unpacked(out_dtype=mx.float32)
    mx.eval(k_all, v_all, k_unp, v_unp)
    for orig, rec in ((k_all, k_unp), (v_all, v_unp)):
        o_np = np.asarray(orig.astype(mx.float32))
        r_np = np.asarray(rec)
        snr = 10.0 * math.log10(float(np.mean(o_np * o_np)) / float(np.mean((o_np - r_np) ** 2)))
        assert snr > 19.5


@pytest.mark.parametrize("seq_len", [64, 260, 300, 1500])
@pytest.mark.parametrize("use_qjl", [False, True])
def test_tq4_decode_parity_and_b1_b6_exactness(seq_len: int, use_qjl: bool) -> None:
    """Verify decode parity vs FP16 `gqa_online_decode_rel` across 256 split-K & 1024 rel-bias boundaries,
    plus exact 0.0 bit-identity between `B=1` and `B=6` (and `meta_mx` vs `meta_mx=None`)."""
    rng = np.random.default_rng(2000 + seq_len + 17 * int(use_qjl))
    b = 6
    q_start_abs = seq_len - b

    k_fp16 = mx.array((rng.standard_normal((seq_len, 8, 128)) * 0.75).astype(np.float16))
    v_fp16 = mx.array(rng.standard_normal((seq_len, 8, 128)).astype(np.float16))
    q_h = mx.array((rng.standard_normal((b, 24, 128)) * 0.75).astype(np.float32)).astype(mx.bfloat16)
    r_raw = mx.array((rng.standard_normal((b, 24, 16)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    rel_scale = mx.array((rng.standard_normal((24, 16)) * 0.5).astype(np.float32))
    rel_proj_t = mx.array((rng.standard_normal((1024, 16)) * 0.15).astype(np.float32))
    sinks = mx.array((rng.standard_normal((b, 24)) * 0.5 + 0.5).astype(np.float32))
    g_lin = mx.array(rng.standard_normal((b, 3072)).astype(np.float32)).astype(mx.bfloat16)

    cache = TQ4VisitKVCache(use_qjl=use_qjl)
    n_valid, oldest, _, k_abs = cache.append(k_fp16, v_fp16)
    assert (n_valid, oldest, k_abs) == (seq_len, 0, 0)

    out6 = cache.decode_attention(
        q_h, r_raw, rel_scale, rel_proj_t, sinks, g_lin, q_start_abs=q_start_abs
    )
    meta_mx = mx.array([seq_len, 0, q_start_abs, 0], dtype=mx.int32)
    out6_meta = cache.decode_attention(
        q_h, r_raw, rel_scale, rel_proj_t, sinks, g_lin, q_start_abs=q_start_abs, meta_mx=meta_mx
    )

    ref_fp16 = gqa_online_decode_rel(
        q_h, k_fp16, v_fp16, r_raw, rel_scale, rel_proj_t, sinks, g_lin,
        is_ring=False, n_valid=seq_len, oldest=0, q_start_abs=q_start_abs, k_start_abs=0,
    )
    mx.eval(out6, out6_meta, ref_fp16)

    assert out6.shape == (b, 3072)
    assert out6.dtype == mx.bfloat16
    assert np.isfinite(np.asarray(out6.astype(mx.float32))).all()
    assert float(mx.max(mx.abs(out6.astype(mx.float32) - out6_meta.astype(mx.float32))).item()) == 0.0

    # End-to-end FP16 attention parity
    cos6, rel6 = _cos_sim_and_rel_l2(out6, ref_fp16)
    assert cos6 > 0.975, f"S={seq_len} use_qjl={use_qjl} cos={cos6:.4f} rel={rel6:.4f}"
    assert rel6 < 0.22, f"S={seq_len} use_qjl={use_qjl} cos={cos6:.4f} rel={rel6:.4f}"

    # When use_qjl=False, verify exact kernel parity against unpacked TQ4 KV through FP16 kernel
    if not use_qjl:
        k_unp, v_unp = cache.fetch_unpacked(out_dtype=mx.float16)
        ref_unp = gqa_online_decode_rel(
            q_h, k_unp, v_unp, r_raw, rel_scale, rel_proj_t, sinks, g_lin,
            is_ring=False, n_valid=seq_len, oldest=0, q_start_abs=q_start_abs, k_start_abs=0,
        )
        mx.eval(ref_unp)
        diff_unp = np.abs(np.asarray(out6.astype(mx.float32)) - np.asarray(ref_unp.astype(mx.float32)))
        assert float(diff_unp.max()) < 2.5e-2
        assert float(diff_unp.mean()) < 2.5e-3

    # Exact B=1 == B=6 bit-exactness across all 6 rows (at S=260, j=0,1 cross the 256 1L/2L boundary!)
    for j in range(b):
        out1 = cache.decode_attention(
            q_h[j : j + 1],
            r_raw[j : j + 1],
            rel_scale,
            rel_proj_t,
            sinks[j : j + 1],
            g_lin[j : j + 1],
            q_start_abs=q_start_abs + j,
        )
        mx.eval(out1)
        assert out1.shape == (1, 3072)
        assert out1.dtype == mx.bfloat16
        assert float(mx.max(mx.abs(out6[j : j + 1].astype(mx.float32) - out1.astype(mx.float32))).item()) == 0.0

    # Also check B=1 directly against FP16 B=1 reference on last row
    ref_b1 = gqa_online_decode_rel(
        q_h[-1:], k_fp16, v_fp16, r_raw[-1:], rel_scale, rel_proj_t, sinks[-1:], g_lin[-1:],
        is_ring=False, n_valid=seq_len, oldest=0, q_start_abs=seq_len - 1, k_start_abs=0,
    )
    out_b1 = cache.decode_attention(
        q_h[-1:], r_raw[-1:], rel_scale, rel_proj_t, sinks[-1:], g_lin[-1:], q_start_abs=seq_len - 1
    )
    mx.eval(ref_b1, out_b1)
    cos1, rel1 = _cos_sim_and_rel_l2(out_b1, ref_b1)
    assert cos1 > 0.975
    assert rel1 < 0.22


@pytest.mark.parametrize("use_qjl", [False, True])
def test_tq4_decode_boundaries_rel1024_logscale_sink_and_causal(use_qjl: bool) -> None:
    """Verify exact 1024-band rel cutoff, log-scaling >= 8192, zero-value sink dominance, and causal guard."""
    rng = np.random.default_rng(3100 + int(use_qjl))

    # 1) Relative-bias cutoff at dist=1023 (included) vs dist=1024 (excluded)
    seq_len = 1100
    k_np = np.zeros((seq_len, 8, 128), dtype=np.float16)
    v_np = np.zeros((seq_len, 8, 128), dtype=np.float16)
    v_np[75] = 2.0   # dist = 1099 - 75 = 1024 -> OUTSIDE rel_extent=1024
    v_np[76] = -2.0  # dist = 1099 - 76 = 1023 -> INSIDE  rel_extent=1024
    cache_rel = TQ4VisitKVCache(use_qjl=use_qjl)
    cache_rel.append(mx.array(k_np), mx.array(v_np))

    q_zero = mx.zeros((1, 24, 128), dtype=mx.bfloat16)
    r_one = mx.ones((1, 24, 16), dtype=mx.bfloat16)
    rel_scale = mx.ones((24, 16), dtype=mx.float32)
    rel_proj_np = np.zeros((1024, 16), dtype=np.float32)
    rel_proj_np[1023, :] = 1.0  # dot16 with L2-clipped r (norm 4.0 -> 16*1.0 = 16.0) -> huge positive bias!
    rel_proj_t = mx.array(rel_proj_np)
    sinks_low = mx.full((1, 24), -20.0, dtype=mx.float32)
    gate_zero = mx.zeros((1, 3072), dtype=mx.bfloat16)  # sigmoid(0) = 0.5

    out_rel = cache_rel.decode_attention(
        q_zero, r_one, rel_scale, rel_proj_t, sinks_low, gate_zero, q_start_abs=1099
    )
    ref_rel = gqa_online_decode_rel(
        q_zero, mx.array(k_np), mx.array(v_np), r_one, rel_scale, rel_proj_t, sinks_low, gate_zero,
        is_ring=False, n_valid=seq_len, oldest=0, q_start_abs=1099, k_start_abs=0,
    )
    mx.eval(out_rel, ref_rel)
    # Token 76 (-2.0 * sigmoid(0) = -1.0) must dominate completely; token 75 (+2.0) must get zero bias!
    assert float(mx.mean(out_rel.astype(mx.float32)).item()) < -0.9
    assert float(mx.mean(ref_rel.astype(mx.float32)).item()) < -0.9

    # 2) Zero-value sink dominance: large positive sink drives output -> 0
    sinks_high = mx.full((1, 24), 40.0, dtype=mx.float32)
    out_sink = cache_rel.decode_attention(
        q_zero, r_one, rel_scale, rel_proj_t, sinks_high, gate_zero, q_start_abs=1099
    )
    mx.eval(out_sink)
    assert float(mx.max(mx.abs(out_sink.astype(mx.float32))).item()) < 1e-4

    # 3) Log-scaling of r_raw for q_abs >= 8192 (exact match to gqa_online_decode_rel on unpacked KV)
    s_ls = 64
    k_ls = mx.array((rng.standard_normal((s_ls, 8, 128)) * 0.5).astype(np.float16))
    v_ls = mx.array(rng.standard_normal((s_ls, 8, 128)).astype(np.float16))
    cache_ls = TQ4VisitKVCache(use_qjl=use_qjl)
    cache_ls.append(k_ls, v_ls)
    q_ls = mx.array((rng.standard_normal((2, 24, 128)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    r_ls = mx.array((rng.standard_normal((2, 24, 16)) * 1.2).astype(np.float32)).astype(mx.bfloat16)
    rs_ls = mx.array((rng.standard_normal((24, 16)) * 0.8).astype(np.float32))
    rp_ls = mx.array((rng.standard_normal((1024, 16)) * 0.6).astype(np.float32))
    sk_ls = mx.array((rng.standard_normal((2, 24)) * 0.5).astype(np.float32))
    gt_ls = mx.array(rng.standard_normal((2, 3072)).astype(np.float32)).astype(mx.bfloat16)

    q_abs_hi = 12000
    k_abs_hi = q_abs_hi - (s_ls - 2)
    out_ls = tq4_inkling_decode(
        q_ls,
        cache_ls.k_codes,
        cache_ls.k_scales,
        cache_ls.v_codes,
        cache_ls.v_scales,
        r_ls,
        rs_ls,
        rp_ls,
        sk_ls,
        gt_ls,
        n_valid=s_ls,
        q_start_abs=q_abs_hi,
        k_start_abs=k_abs_hi,
        k_qjl_bits=cache_ls.k_qjl_bits,
        k_qjl_norms=cache_ls.k_qjl_norms,
    )
    k_ref_ls = k_ls if use_qjl else cache_ls.fetch_unpacked(out_dtype=mx.float16)[0]
    v_ref_ls = v_ls if use_qjl else cache_ls.fetch_unpacked(out_dtype=mx.float16)[1]
    ref_ls = gqa_online_decode_rel(
        q_ls, k_ref_ls, v_ref_ls, r_ls, rs_ls, rp_ls, sk_ls, gt_ls,
        is_ring=False, n_valid=s_ls, oldest=0, q_start_abs=q_abs_hi, k_start_abs=k_abs_hi,
    )
    mx.eval(out_ls, ref_ls)
    if not use_qjl:
        assert float(mx.max(mx.abs(out_ls.astype(mx.float32) - ref_ls.astype(mx.float32))).item()) < 2.5e-2
    else:
        cos_ls, rel_ls = _cos_sim_and_rel_l2(out_ls, ref_ls)
        assert cos_ls > 0.975 and rel_ls < 0.22

    # 4) Causal future-token and unused-capacity padding guard
    k_base = mx.array((rng.standard_normal((260, 8, 128)) * 0.5).astype(np.float16))
    v_base = mx.array(rng.standard_normal((260, 8, 128)).astype(np.float16))
    k_adv = mx.array((rng.standard_normal((40, 8, 128)) * 20.0).astype(np.float16))
    v_adv = mx.array((rng.standard_normal((40, 8, 128)) * 50.0).astype(np.float16))

    c_clean = TQ4VisitKVCache(use_qjl=use_qjl)
    c_clean.append(k_base, v_base)

    c_full = TQ4VisitKVCache(use_qjl=use_qjl)
    c_full.append(k_base, v_base)
    c_full.append(k_adv, v_adv)
    # Poison unused capacity tail [300..511] to catch any OOB read
    c_full.k_scales[300:] = mx.array(50.0, dtype=mx.float16)
    c_full.v_scales[300:] = mx.array(50.0, dtype=mx.float16)

    q1 = q_ls[:1]
    r1 = r_ls[:1]
    sk1 = sk_ls[:1]
    gt1 = gt_ls[:1]
    o_clean = c_clean.decode_attention(q1, r1, rs_ls, rp_ls, sk1, gt1, q_start_abs=259)
    o_full = c_full.decode_attention(q1, r1, rs_ls, rp_ls, sk1, gt1, q_start_abs=259)
    mx.eval(o_clean, o_full)
    assert float(mx.max(mx.abs(o_clean.astype(mx.float32) - o_full.astype(mx.float32))).item()) == 0.0


@pytest.mark.parametrize("use_qjl", [False, True])
def test_tq4_prefill_parity_cold_and_warm_suffix(use_qjl: bool) -> None:
    """Verify prefill parity vs FP16 `flash_prefill_gqa_rel_sink` across cold prefill (T=64),
    warm-suffix prefill (S_prev=1100, T=128 crossing rel_extent=1024), non-32-aligned T=45,
    and decode consistency."""
    rng = np.random.default_rng(4200 + int(use_qjl))

    # 1) Cold prefill: T=64, q_start_abs=0
    t_cold = 64
    q_cold = mx.array((rng.standard_normal((t_cold, 24, 128)) * 0.75).astype(np.float32)).astype(mx.bfloat16)
    k_cold = mx.array((rng.standard_normal((t_cold, 8, 128)) * 0.75).astype(np.float16))
    v_cold = mx.array(rng.standard_normal((t_cold, 8, 128)).astype(np.float16))
    rel_cold = mx.array((rng.standard_normal((t_cold, 24, 1024)) * 0.25).astype(np.float32))
    sinks_cold = mx.array((rng.standard_normal((t_cold, 24)) * 0.5 + 0.5).astype(np.float32))

    c_cold = TQ4VisitKVCache(use_qjl=use_qjl)
    c_cold.append(k_cold, v_cold)
    got_cold = c_cold.prefill_attention(q_cold, rel_cold, sinks_cold, q_start_abs=0, rel_extent=1024)
    ref_cold = flash_prefill_gqa_rel_sink(
        q_cold, k_cold, v_cold, rel_cold, sinks_cold, 0, 0, False, 0, 1024
    )
    mx.eval(got_cold, ref_cold)

    assert got_cold.shape == (t_cold, 3072)
    assert got_cold.dtype == mx.bfloat16
    assert np.isfinite(np.asarray(got_cold.astype(mx.float32))).all()
    cos_c, rel_c = _cos_sim_and_rel_l2(got_cold, ref_cold)
    assert cos_c > 0.975, f"cold use_qjl={use_qjl} cos={cos_c:.4f} rel={rel_c:.4f}"
    assert rel_c < 0.22, f"cold use_qjl={use_qjl} cos={cos_c:.4f} rel={rel_c:.4f}"

    if not use_qjl:
        ku_c, vu_c = c_cold.fetch_unpacked(out_dtype=mx.float16)
        ref_cold_unp = flash_prefill_gqa_rel_sink(
            q_cold, ku_c, vu_c, rel_cold, sinks_cold, 0, 0, False, 0, 1024
        )
        mx.eval(ref_cold_unp)
        diff_c = np.abs(np.asarray(got_cold.astype(mx.float32)) - np.asarray(ref_cold_unp.astype(mx.float32)))
        assert float(diff_c.max()) < 3e-2
        assert float(diff_c.mean()) < 3e-3

    # 2) Warm-suffix prefill: S_prev=1100, T=128 (crossing rel_extent=1024!)
    s_prev, t_suf = 1100, 128
    k_prev = mx.array((rng.standard_normal((s_prev, 8, 128)) * 0.75).astype(np.float16))
    v_prev = mx.array(rng.standard_normal((s_prev, 8, 128)).astype(np.float16))
    q_suf = mx.array((rng.standard_normal((t_suf, 24, 128)) * 0.75).astype(np.float32)).astype(mx.bfloat16)
    k_suf = mx.array((rng.standard_normal((t_suf, 8, 128)) * 0.75).astype(np.float16))
    v_suf = mx.array(rng.standard_normal((t_suf, 8, 128)).astype(np.float16))
    rel_suf = mx.array((rng.standard_normal((t_suf, 24, 1024)) * 0.25).astype(np.float32))
    sinks_suf = mx.array((rng.standard_normal((t_suf, 24)) * 0.5 + 0.5).astype(np.float32))

    c_warm = TQ4VisitKVCache(use_qjl=use_qjl)
    c_warm.append(k_prev, v_prev)
    c_warm.append(k_suf, v_suf)
    assert c_warm.offset == s_prev + t_suf

    got_warm = c_warm.prefill_attention(
        q_suf, rel_suf, sinks_suf, q_start_abs=s_prev, rel_extent=1024
    )
    k_all = mx.concatenate([k_prev, k_suf], axis=0)
    v_all = mx.concatenate([v_prev, v_suf], axis=0)
    ref_warm = flash_prefill_gqa_rel_sink(
        q_suf, k_all, v_all, rel_suf, sinks_suf, s_prev, 0, False, 0, 1024
    )
    mx.eval(got_warm, ref_warm)

    assert got_warm.shape == (t_suf, 3072)
    assert got_warm.dtype == mx.bfloat16
    assert np.isfinite(np.asarray(got_warm.astype(mx.float32))).all()
    cos_w, rel_w = _cos_sim_and_rel_l2(got_warm, ref_warm)
    assert cos_w > 0.975, f"warm use_qjl={use_qjl} cos={cos_w:.4f} rel={rel_w:.4f}"
    assert rel_w < 0.22, f"warm use_qjl={use_qjl} cos={cos_w:.4f} rel={rel_w:.4f}"

    if not use_qjl:
        ku_w, vu_w = c_warm.fetch_unpacked(out_dtype=mx.float16)
        ref_warm_unp = flash_prefill_gqa_rel_sink(
            q_suf, ku_w, vu_w, rel_suf, sinks_suf, s_prev, 0, False, 0, 1024
        )
        mx.eval(ref_warm_unp)
        diff_w = np.abs(np.asarray(got_warm.astype(mx.float32)) - np.asarray(ref_warm_unp.astype(mx.float32)))
        assert float(diff_w.max()) < 3e-2
        assert float(diff_w.mean()) < 3e-3

    # 3) Non-32-aligned suffix (T=45 -> exercises partial BQ=32 threadgroup and inactive SGs)
    t_odd = 45
    q_odd = mx.array((rng.standard_normal((t_odd, 24, 128)) * 0.75).astype(np.float32)).astype(mx.bfloat16)
    k_odd = mx.array((rng.standard_normal((t_odd, 8, 128)) * 0.75).astype(np.float16))
    v_odd = mx.array(rng.standard_normal((t_odd, 8, 128)).astype(np.float16))
    r_odd = mx.array((rng.standard_normal((t_odd, 24, 16)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    rel_scale = mx.array((rng.standard_normal((24, 16)) * 0.5).astype(np.float32))
    rel_proj_t = mx.array((rng.standard_normal((1024, 16)) * 0.15).astype(np.float32))
    sinks_odd = mx.array((rng.standard_normal((t_odd, 24)) * 0.5 + 0.5).astype(np.float32))
    g_odd = mx.array(rng.standard_normal((t_odd, 3072)).astype(np.float32)).astype(mx.bfloat16)

    q_start_odd = c_warm.offset
    c_warm.append(k_odd, v_odd)
    rel_odd = _compute_rel_logits_global(r_odd, rel_scale, rel_proj_t, q_start_odd)
    got_odd = c_warm.prefill_attention(
        q_odd, rel_odd, sinks_odd, q_start_abs=q_start_odd, rel_extent=1024
    )
    # Cross-check prefill + sigmoid(gate) directly against decode_attention on last 6 tokens
    prefill_gated_last6 = (
        got_odd[-6:].astype(mx.float32) * mx.sigmoid(g_odd[-6:].astype(mx.float32))
    ).astype(mx.bfloat16)
    dec_last6 = c_warm.decode_attention(
        q_odd[-6:], r_odd[-6:], rel_scale, rel_proj_t, sinks_odd[-6:], g_odd[-6:],
        q_start_abs=q_start_odd + t_odd - 6,
    )
    mx.eval(prefill_gated_last6, dec_last6)
    diff_pd = np.abs(
        np.asarray(prefill_gated_last6.astype(mx.float32)) - np.asarray(dec_last6.astype(mx.float32))
    )
    assert float(diff_pd.max()) < 3e-2
    assert float(diff_pd.mean()) < 3e-3


@pytest.mark.parametrize("use_qjl", [False, True])
def test_tq4_o1_rollback_and_reappend(use_qjl: bool) -> None:
    """Verify O(1) rollback via `offset` rewind + re-append is 0.0 bit-exact vs a clean cache."""
    rng = np.random.default_rng(5300 + int(use_qjl))
    k_pre = mx.array((rng.standard_normal((320, 8, 128)) * 0.7).astype(np.float16))
    v_pre = mx.array(rng.standard_normal((320, 8, 128)).astype(np.float16))
    k_draft = mx.array((rng.standard_normal((6, 8, 128)) * 0.7).astype(np.float16))
    v_draft = mx.array(rng.standard_normal((6, 8, 128)).astype(np.float16))
    k_new = mx.array((rng.standard_normal((10, 8, 128)) * 0.7).astype(np.float16))
    v_new = mx.array(rng.standard_normal((10, 8, 128)).astype(np.float16))

    cache = TQ4VisitKVCache(use_qjl=use_qjl)
    cache.append(k_pre, v_pre)
    cache.append(k_draft, v_draft)
    assert cache.offset == 326
    bytes_before = cache.approx_bytes
    assert int(cache.k_codes.shape[0]) == 512

    # O(1) rollback: accept first 2 of 6 draft tokens, drop last 4 via direct offset assignment
    cache.offset = 322
    meta = cache.append(k_new, v_new)
    assert meta == (332, 0, 322, 0)
    assert cache.offset == 332
    # Stayed within existing 512 capacity (no reallocation)
    assert cache.approx_bytes == bytes_before

    # Clean reference built without rejected draft tokens
    clean = TQ4VisitKVCache(use_qjl=use_qjl)
    clean.append(k_pre, v_pre)
    clean.append(k_draft[:2], v_draft[:2])
    clean.append(k_new, v_new)

    q6 = mx.array((rng.standard_normal((6, 24, 128)) * 0.7).astype(np.float32)).astype(mx.bfloat16)
    r6 = mx.array((rng.standard_normal((6, 24, 16)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    rs = mx.array((rng.standard_normal((24, 16)) * 0.5).astype(np.float32))
    rp = mx.array((rng.standard_normal((1024, 16)) * 0.15).astype(np.float32))
    sk6 = mx.array((rng.standard_normal((6, 24)) * 0.5).astype(np.float32))
    gt6 = mx.array(rng.standard_normal((6, 3072)).astype(np.float32)).astype(mx.bfloat16)
    rl6 = _compute_rel_logits_global(r6, rs, rp, 326)

    dec_rb = cache.decode_attention(q6, r6, rs, rp, sk6, gt6, q_start_abs=326)
    dec_cl = clean.decode_attention(q6, r6, rs, rp, sk6, gt6, q_start_abs=326)
    pre_rb = cache.prefill_attention(q6, rl6, sk6, q_start_abs=326, rel_extent=1024)
    pre_cl = clean.prefill_attention(q6, rl6, sk6, q_start_abs=326, rel_extent=1024)
    ku_rb, vu_rb = cache.fetch_unpacked(out_dtype=mx.float32)
    ku_cl, vu_cl = clean.fetch_unpacked(out_dtype=mx.float32)
    mx.eval(dec_rb, dec_cl, pre_rb, pre_cl, ku_rb, vu_rb, ku_cl, vu_cl)

    assert float(mx.max(mx.abs(ku_rb - ku_cl)).item()) == 0.0
    assert float(mx.max(mx.abs(vu_rb - vu_cl)).item()) == 0.0
    assert float(mx.max(mx.abs(dec_rb.astype(mx.float32) - dec_cl.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(pre_rb.astype(mx.float32) - pre_cl.astype(mx.float32))).item()) == 0.0

    # Rollback + append crossing STEP capacity growth (512 -> 768)
    assert cache.trim(32) == 32
    assert clean.trim(32) == 32
    assert cache.offset == 300
    k_grow = mx.array((rng.standard_normal((300, 8, 128)) * 0.7).astype(np.float16))
    v_grow = mx.array(rng.standard_normal((300, 8, 128)).astype(np.float16))
    cache.append(k_grow, v_grow)
    clean.append(k_grow, v_grow)
    assert cache.offset == 600 and int(cache.k_codes.shape[0]) == 768

    dec_rb2 = cache.decode_attention(q6[:1], r6[:1], rs, rp, sk6[:1], gt6[:1], q_start_abs=599)
    dec_cl2 = clean.decode_attention(q6[:1], r6[:1], rs, rp, sk6[:1], gt6[:1], q_start_abs=599)
    mx.eval(dec_rb2, dec_cl2)
    assert float(mx.max(mx.abs(dec_rb2.astype(mx.float32) - dec_cl2.astype(mx.float32))).item()) == 0.0

    # Trim past 0 clamps cleanly
    assert cache.trim(99999) == 600
    assert cache.offset == 0


@pytest.mark.parametrize("use_qjl", [False, True])
def test_tq4_disk_arrays_roundtrip_and_fail_closed(use_qjl: bool, tmp_path: Path) -> None:
    """Verify `to_disk_arrays` slices strictly `[:offset]`, safetensors roundtrip is 0.0 bit-exact,
    and `from_disk_arrays` fails closed on schema/shape/QJL mismatches."""
    rng = np.random.default_rng(6400 + int(use_qjl))
    seq_len = 317  # non-multiple of STEP=256 -> backing cap is 512
    k_all = mx.array((rng.standard_normal((seq_len, 8, 128)) * 0.7).astype(np.float16))
    v_all = mx.array(rng.standard_normal((seq_len, 8, 128)).astype(np.float16))

    orig = TQ4VisitKVCache(use_qjl=use_qjl)
    orig.append(k_all, v_all)
    mx.eval(*orig.state)
    assert orig.offset == seq_len
    assert int(orig.k_codes.shape[0]) == 512

    disk = orig.to_disk_arrays()
    expected_keys = {"k_codes", "k_scales", "v_codes", "v_scales"}
    if use_qjl:
        expected_keys |= {"k_qjl_bits", "k_qjl_norms"}
    assert set(disk.keys()) == expected_keys
    for name, arr in disk.items():
        assert int(arr.shape[0]) == seq_len, f"{name} must slice strictly to offset={seq_len}, got {arr.shape}"

    # Real safetensors SSD roundtrip (matching WarmDiskCache)
    st_path = tmp_path / f"tq4_qjl{int(use_qjl)}.safetensors"
    mx.save_safetensors(str(st_path), disk)
    loaded = mx.load(str(st_path))
    assert isinstance(loaded, dict)

    restored = TQ4VisitKVCache(use_qjl=use_qjl)
    restored.from_disk_arrays(loaded, offset=seq_len)
    mx.eval(*restored.state)
    assert restored.offset == seq_len
    assert int(restored.k_codes.shape[0]) == 512
    assert restored.approx_bytes == orig.approx_bytes

    q6 = mx.array((rng.standard_normal((6, 24, 128)) * 0.7).astype(np.float32)).astype(mx.bfloat16)
    r6 = mx.array((rng.standard_normal((6, 24, 16)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    rs = mx.array((rng.standard_normal((24, 16)) * 0.5).astype(np.float32))
    rp = mx.array((rng.standard_normal((1024, 16)) * 0.15).astype(np.float32))
    sk6 = mx.array((rng.standard_normal((6, 24)) * 0.5).astype(np.float32))
    gt6 = mx.array(rng.standard_normal((6, 3072)).astype(np.float32)).astype(mx.bfloat16)
    rl6 = _compute_rel_logits_global(r6, rs, rp, seq_len - 6)

    dec_o = orig.decode_attention(q6, r6, rs, rp, sk6, gt6, q_start_abs=seq_len - 6)
    dec_r = restored.decode_attention(q6, r6, rs, rp, sk6, gt6, q_start_abs=seq_len - 6)
    pre_o = orig.prefill_attention(q6, rl6, sk6, q_start_abs=seq_len - 6, rel_extent=1024)
    pre_r = restored.prefill_attention(q6, rl6, sk6, q_start_abs=seq_len - 6, rel_extent=1024)
    mx.eval(dec_o, dec_r, pre_o, pre_r)
    assert float(mx.max(mx.abs(dec_o.astype(mx.float32) - dec_r.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(pre_o.astype(mx.float32) - pre_r.astype(mx.float32))).item()) == 0.0

    # Appending more tokens after restore remains 0.0 bit-exact with original
    k_more = mx.array((rng.standard_normal((20, 8, 128)) * 0.7).astype(np.float16))
    v_more = mx.array(rng.standard_normal((20, 8, 128)).astype(np.float16))
    orig.append(k_more, v_more)
    restored.append(k_more, v_more)
    dec_o2 = orig.decode_attention(q6[:1], r6[:1], rs, rp, sk6[:1], gt6[:1], q_start_abs=seq_len + 19)
    dec_r2 = restored.decode_attention(q6[:1], r6[:1], rs, rp, sk6[:1], gt6[:1], q_start_abs=seq_len + 19)
    mx.eval(dec_o2, dec_r2)
    assert float(mx.max(mx.abs(dec_o2.astype(mx.float32) - dec_r2.astype(mx.float32))).item()) == 0.0

    # Earlier snapshot slice (offset < current offset) roundtrip
    snap_disk = orig.to_disk_arrays(offset=200)
    assert all(int(a.shape[0]) == 200 for a in snap_disk.values())
    snap_restored = TQ4VisitKVCache(use_qjl=use_qjl)
    snap_restored.from_disk_arrays(snap_disk, offset=200)
    clean_200 = TQ4VisitKVCache(use_qjl=use_qjl)
    clean_200.append(k_all[:200], v_all[:200])
    dec_s = snap_restored.decode_attention(q6[:1], r6[:1], rs, rp, sk6[:1], gt6[:1], q_start_abs=199)
    dec_c = clean_200.decode_attention(q6[:1], r6[:1], rs, rp, sk6[:1], gt6[:1], q_start_abs=199)
    mx.eval(dec_s, dec_c)
    assert float(mx.max(mx.abs(dec_s.astype(mx.float32) - dec_c.astype(mx.float32))).item()) == 0.0

    # Empty offset=0 roundtrip
    empty_cache = TQ4VisitKVCache(use_qjl=use_qjl)
    assert empty_cache.to_disk_arrays() == {}
    restored.from_disk_arrays({}, offset=0)
    assert restored.offset == 0

    # Fail-closed validation checks
    with pytest.raises(ValueError, match="Invalid k_codes"):
        TQ4VisitKVCache(use_qjl=use_qjl).from_disk_arrays(loaded, offset=seq_len - 1)
    bad_missing = {k: v for k, v in loaded.items() if k != "v_scales"}
    with pytest.raises(ValueError, match="Missing"):
        TQ4VisitKVCache(use_qjl=use_qjl).from_disk_arrays(bad_missing, offset=seq_len)
    with pytest.raises(ValueError):
        TQ4VisitKVCache(use_qjl=not use_qjl).from_disk_arrays(loaded, offset=seq_len)


def test_inkling2_cache_tq4_session_and_warm_disk_roundtrip(tmp_path) -> None:
    """Verify CoastlineInkling2Cache(kv_quant='tq4') wires 8 TQ4 global visits + 40 FP16 rings,
    supports zero-COW snapshot/rewind, and roundtrips cleanly through WarmDiskCache."""
    from coastline_mlx.inkling2.model import CoastlineInkling2Cache, CoastlineInkling2Config
    from coastline_mlx.qwen4.session import rewind_qwen4_cache, snapshot_qwen4_cache
    from coastline_mlx.warm_cache import (
        deserialize_tensors_into_cache,
        serialize_cache_to_tensors,
        serialize_snapshot_to_tensors,
    )

    cfg = CoastlineInkling2Config()
    cache = CoastlineInkling2Cache(cfg, kv_quant="tq4")
    tq4_visits = [i for i, kv in enumerate(cache.kv) if isinstance(kv, TQ4VisitKVCache)]
    ring_visits = [i for i, kv in enumerate(cache.kv) if kv.is_ring]
    assert len(tq4_visits) == 8 and len(ring_visits) == 40

    rng = np.random.default_rng(9191)
    k1 = mx.array((rng.standard_normal((16, 8, 128)) * 0.5).astype(np.float16))
    v1 = mx.array((rng.standard_normal((16, 8, 128)) * 0.5).astype(np.float16))
    for kv in cache.kv:
        kv.append(k1, v1)
    snap16 = snapshot_qwen4_cache(cache)
    assert snap16.offset == 16

    # Append 8 more tokens then verify snapshot serialization at offset=16 AND rewind to 16
    k2 = mx.array((rng.standard_normal((8, 8, 128)) * 0.5).astype(np.float16))
    v2 = mx.array((rng.standard_normal((8, 8, 128)) * 0.5).astype(np.float16))
    for kv in cache.kv:
        kv.append(k2, v2)
    assert cache.offset == 24

    kind_s, meta_s, tens_s = serialize_snapshot_to_tensors(cache, snap16)
    assert kind_s == "inkling2" and meta_s["offset"] == 16
    assert meta_s["visits"][tq4_visits[0]]["kv_fmt"] == "tq4"

    restored_tq4 = CoastlineInkling2Cache(cfg, kv_quant="tq4")
    deserialize_tensors_into_cache(restored_tq4, kind_s, meta_s, tens_s)
    assert restored_tq4.offset == 16
    v0 = tq4_visits[0]
    mx.eval(cache.kv[v0].k_codes, restored_tq4.kv[v0].k_codes)
    assert mx.array_equal(cache.kv[v0].k_codes[:16], restored_tq4.kv[v0].k_codes[:16]).item()

    # Fail-closed when attempting to load TQ4 disk state into an FP16 cache
    restored_fp16 = CoastlineInkling2Cache(cfg, kv_quant="fp16")
    with pytest.raises(ValueError, match="KV format mismatch"):
        deserialize_tensors_into_cache(restored_fp16, kind_s, meta_s, tens_s)

    # Full cache serialize & O(1) rewind check
    kind_f, meta_f, tens_f = serialize_cache_to_tensors(cache)
    assert kind_f == "inkling2" and meta_f["offset"] == 24
    rewind_qwen4_cache(cache, snap16)
    assert cache.offset == 16
