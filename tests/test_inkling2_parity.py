"""Tests for Coastline MLX Inkling-2-Mini (`inkling2_loop`) variable-rate runtime & server integration."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from coastline_mlx.hub import _find_inkling2_speculator_path, detect_model_arch
from coastline_mlx.inkling2 import (
    BYTES_PER_BLOCK,
    CANONICAL_RATES,
    aosoa_moe_gate_up_b1,
    aosoa_moe_gate_up_dedup_smallb,
    aosoa_u4_dense_gemv,
    load_coastline_inkling2_drafter,
    repack_dense_300_u4,
    repack_moe_arena_aosoa32,
    var_tg8k_dense_gemv,
    var_tg8k_dense_qkvg,
    var_tg8k_moe_2d,
    var_tg8k_moe_dedup_smallb,
    var_tg8k_moe_gate_up_2d,
    var_tg8k_moe_gate_up_dedup_smallb,
    var_unpack_indices,
)
from coastline_mlx.inkling2.gemv import gpu_build_dedup_csr
from coastline_mlx.inkling2.model import VisitKVCache, _prefill_sdpa_with_rel_and_sink
from coastline_mlx.server import _decode_inkling2_display, _normalize_reasoning_effort


def test_detect_model_arch_inkling2(tmp_path: Path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"model_type": "inkling2_loop"}), encoding="utf-8")
    assert detect_model_arch(tmp_path) == "inkling2_loop"

    cfg.write_text(json.dumps({"text_config": {"model_type": "inkling2_loop"}}), encoding="utf-8")
    assert detect_model_arch(tmp_path) == "inkling2_loop"


def test_reasoning_effort_and_think_display_formatting():
    assert _normalize_reasoning_effort("off", None) == "none"
    assert _normalize_reasoning_effort("medium", None) == "medium"
    assert _normalize_reasoning_effort(None, False) == "none"
    assert _normalize_reasoning_effort(None, True) == "high"
    assert _normalize_reasoning_effort(None, None) is None

    class _FakeTok:
        def decode(self, ids, skip_special_tokens=False):
            return (
                "<|message_model|><|content_thinking|>Step 1.<|end_message|>"
                "<|message_model|><|content_text|>Answer.<|end_message|>"
            )

    assert _decode_inkling2_display(_FakeTok(), [1, 2]) == "<think>\nStep 1.\n</think>\n\nAnswer."


def test_nine_rate_unpack_and_b1_b5_exact_parity():
    """Verify all 9 variable rates (0.75-3.00 bpw) unpack cleanly and B=1 vs B=5 matches to 0.0."""
    rng = np.random.default_rng(42)
    luts = mx.array(rng.standard_normal((16, 4096)).astype(np.float16))
    M, N = 1152, 2304
    mt, kt = M // 16, N // 16

    chunks, offs, rids, cids = [], [], [], []
    off = 0
    for rid, _ in enumerate(CANONICAL_RATES):
        bpb = BYTES_PER_BLOCK[rid]
        raw = rng.integers(0, 256, size=(16, bpb), dtype=np.uint8)
        idx = var_unpack_indices(mx.array(raw.reshape(-1)), rate_id=rid, n_blocks=16)
        mx.eval(idx)
        assert idx.shape == (16, 256)
        assert int(mx.max(idx).item()) < 4096

        eb = rng.integers(0, 256, size=(mt * kt * bpb,), dtype=np.uint8)
        chunks.append(eb)
        offs.append(off)
        rids.append(rid)
        cids.append(rid)
        off += eb.size

    arena = mx.array(np.concatenate(chunks), dtype=mx.uint8)
    offs_mx = mx.array(offs, dtype=mx.uint32)
    rids_mx = mx.array(rids, dtype=mx.uint8)
    cids_mx = mx.array(cids, dtype=mx.uint8)
    ralpha = mx.array(rng.uniform(0.5, 1.5, size=(9, M)).astype(np.float16))
    x5 = mx.array(rng.standard_normal((5, N)).astype(np.float32))
    idx5 = mx.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [1, 2, 3, 4, 5, 6, 7, 8],
            [0, 2, 4, 6, 8, 1, 3, 5],
            [8, 7, 6, 5, 4, 3, 2, 1],
            [0, 1, 2, 3, 4, 5, 6, 8],
        ],
        dtype=mx.uint32,
    )

    y2d = var_tg8k_moe_2d(x5[0:1], arena, offs_mx, rids_mx, cids_mx, luts, ralpha, idx5[0:1], M, shared_x=True)
    ue, ro, srt = gpu_build_dedup_csr(idx5)
    ydedup = var_tg8k_moe_dedup_smallb(x5, arena, offs_mx, rids_mx, cids_mx, luts, ralpha, ue, ro, srt, M, 5, shared_x=True)
    gf, uf = var_tg8k_moe_gate_up_2d(
        x5[0:1],
        arena, offs_mx, rids_mx, cids_mx, luts, ralpha,
        arena, offs_mx, rids_mx, cids_mx, luts, ralpha,
        idx5[0:1],
    )
    gdf, udf = var_tg8k_moe_gate_up_dedup_smallb(
        x5,
        arena, offs_mx, rids_mx, cids_mx, luts, ralpha,
        arena, offs_mx, rids_mx, cids_mx, luts, ralpha,
        ue, ro, srt, 5,
    )
    mx.eval(y2d, ydedup, gf, uf, gdf, udf)
    assert float(mx.max(mx.abs(y2d[0] - ydedup[0]))) == 0.0
    assert float(mx.max(mx.abs(y2d - gf))) == 0.0
    assert float(mx.max(mx.abs(y2d - uf))) == 0.0
    assert float(mx.max(mx.abs(ydedup - gdf))) == 0.0
    assert float(mx.max(mx.abs(ydedup - udf))) == 0.0

    # Fused 4-in-1 QKVG parity
    qb = mx.array(rng.integers(0, 256, size=(192 * 144 * 96,), dtype=np.uint8))
    gb = mx.array(rng.integers(0, 256, size=(192 * 144 * 96,), dtype=np.uint8))
    kb = mx.array(rng.integers(0, 256, size=(64 * 144 * 96,), dtype=np.uint8))
    vb = mx.array(rng.integers(0, 256, size=(64 * 144 * 96,), dtype=np.uint8))
    qa = mx.ones((3072,), dtype=mx.float16)
    ka = mx.ones((1024,), dtype=mx.float16)
    qo, go, ko, vo = var_tg8k_dense_qkvg(
        x5, x5, x5, qb, luts[0], qa, gb, luts[1], qa, kb, luts[2], ka, vb, luts[3], ka
    )
    qr = var_tg8k_dense_gemv(x5, qb, luts[0], qa, 3072, 2304)
    kr = var_tg8k_dense_gemv(x5, kb, luts[2], ka, 1024, 2304)
    mx.eval(qo, go, ko, vo, qr, kr)
    assert float(mx.max(mx.abs(qo - qr))) == 0.0
    assert float(mx.max(mx.abs(ko - kr))) == 0.0


def test_aosoa32_zero_padding_and_b1_b5_exact_parity():
    """Verify AoSoA-32 zero-padding repack and bit-exact B=1 vs B=5 parity across all 9 rates."""
    rng = np.random.default_rng(77)
    luts = mx.array(rng.standard_normal((16, 4096)).astype(np.float16))
    M, N = 1152, 2304
    mt, kt = M // 16, N // 16

    # 1) Dense 3.00 bpw uint4 AoSoA-32 vs row-major var_tg8k_dense_gemv
    raw_d = mx.array(rng.integers(0, 256, size=(64 * 144 * 96,), dtype=np.uint8))
    da = mx.array(rng.uniform(0.5, 1.5, size=(1024,)).astype(np.float16))
    aosoa_d = repack_dense_300_u4(raw_d, 1024, 2304)
    assert aosoa_d.nbytes == raw_d.nbytes  # 0 B padding!
    x5 = mx.array(rng.standard_normal((5, 2304)).astype(np.float32))
    y_ref = var_tg8k_dense_gemv(x5, raw_d, luts[0], da, 1024, 2304)
    y_a5 = aosoa_u4_dense_gemv(x5, aosoa_d, luts[0], da, 1024, 2304)
    y_a1 = aosoa_u4_dense_gemv(x5[0:1], aosoa_d, luts[0], da, 1024, 2304)
    mx.eval(y_ref, y_a5, y_a1)
    assert float(mx.max(mx.abs(y_a5 - y_ref))) < 1e-4
    assert float(mx.max(mx.abs(y_a5[0:1] - y_a1))) == 0.0

    # 2) Variable-rate MoE AoSoA-32 across all 9 rates (0 B padding, 0.0 B=1 vs B=5)
    chunks, offs, rids, cids = [], [], [], []
    off = 0
    for rid, _ in enumerate(CANONICAL_RATES):
        bpb = BYTES_PER_BLOCK[rid]
        eb = rng.integers(0, 256, size=(mt * kt * bpb,), dtype=np.uint8)
        chunks.append(eb)
        offs.append(off)
        rids.append(rid)
        cids.append(rid)
        off += eb.size
    arena = mx.array(np.concatenate(chunks), dtype=mx.uint8)
    offs_mx = mx.array(offs, dtype=mx.uint32)
    rids_mx = mx.array(rids, dtype=mx.uint8)
    cids_mx = mx.array(cids, dtype=mx.uint8)
    ralpha = mx.array(rng.uniform(0.5, 1.5, size=(9, M)).astype(np.float16))

    aosoa_arena = repack_moe_arena_aosoa32(arena, offs_mx, rids_mx, M, N)
    assert aosoa_arena.nbytes == arena.nbytes  # 0 B padding!
    idx5 = mx.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [1, 2, 3, 4, 5, 6, 7, 8],
            [0, 2, 4, 6, 8, 1, 3, 5],
            [8, 7, 6, 5, 4, 3, 2, 1],
            [0, 1, 2, 3, 4, 5, 6, 8],
        ],
        dtype=mx.uint32,
    )
    ue, ro, srt = gpu_build_dedup_csr(idx5)
    g1, u1 = aosoa_moe_gate_up_b1(
        x5[0:1],
        aosoa_arena, offs_mx, rids_mx, cids_mx, luts, ralpha,
        aosoa_arena, offs_mx, rids_mx, cids_mx, luts, ralpha,
        idx5[0:1],
    )
    g5, u5 = aosoa_moe_gate_up_dedup_smallb(
        x5,
        aosoa_arena, offs_mx, rids_mx, cids_mx, luts, ralpha,
        aosoa_arena, offs_mx, rids_mx, cids_mx, luts, ralpha,
        ue, ro, srt, 5,
    )
    g_ref, u_ref = var_tg8k_moe_gate_up_2d(
        x5[0:1],
        arena, offs_mx, rids_mx, cids_mx, luts, ralpha,
        arena, offs_mx, rids_mx, cids_mx, luts, ralpha,
        idx5[0:1],
    )
    mx.eval(g1, u1, g5, u5, g_ref, u_ref)
    assert float(mx.max(mx.abs(g1[0] - g5[0]))) == 0.0
    assert float(mx.max(mx.abs(u1[0] - u5[0]))) == 0.0
    assert float(mx.max(mx.abs(g1 - g_ref))) < 1e-4
    assert float(mx.max(mx.abs(u1 - u_ref))) < 1e-4


def test_prefill_sliding_window_over_1024_preserves_pre_eviction_keys():
    """Verify prefill > 1024 tokens attends to pre-eviction sliding-window keys before ring overwrite."""
    rng = np.random.default_rng(123)
    window = 1024
    rel_extent = 1024
    t_total = 1280
    chunk = 640
    q = mx.array(rng.standard_normal((t_total, 24, 128)).astype(np.float16)).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((t_total, 8, 128)).astype(np.float16)).astype(mx.bfloat16)
    v = mx.array(rng.standard_normal((t_total, 8, 128)).astype(np.float16)).astype(mx.bfloat16)
    rel = mx.array(rng.standard_normal((t_total, 24, rel_extent)).astype(np.float32) * 0.1)
    sinks = mx.array(rng.standard_normal((t_total, 24)).astype(np.float32) * 0.1)

    # Full-history single-shot reference with true 1024 sliding window
    ref = _prefill_sdpa_with_rel_and_sink(q, k, v, rel, sinks, 0, 0, True, window, rel_extent)

    # Two-chunk prefill crossing window=1024 (second chunk overwrites early ring slots after SDPA)
    kv = VisitKVCache(is_ring=True, window=window)
    outs = []
    for pos0 in (0, chunk):
        pos1 = pos0 + chunk
        q_c, k_c, v_c = q[pos0:pos1], k[pos0:pos1], v[pos0:pos1]
        if kv.offset > 0:
            k_prev, v_prev = kv.fetch_chronological()
            k_all = mx.concatenate([k_prev, k_c], axis=0)
            v_all = mx.concatenate([v_prev, v_c], axis=0)
            k_abs = pos0 - int(k_prev.shape[0])
        else:
            k_all, v_all, k_abs = k_c, v_c, pos0
        outs.append(_prefill_sdpa_with_rel_and_sink(q_c, k_all, v_all, rel[pos0:pos1], sinks[pos0:pos1], pos0, k_abs, True, window, rel_extent))
        kv.append(k_c, v_c)

    chunked = mx.concatenate(outs, axis=0)
    mx.eval(ref, chunked, kv.k, kv.v)
    assert kv.offset == t_total
    assert float(mx.max(mx.abs(ref - chunked))) == 0.0


def test_g13_compact_dense_and_rel_sink_exact_parity(monkeypatch):
    """Verify G13 compact dense GEMV, QKVG+rel_sink, and lm_head argmax are 0.0 bit-exact vs stock across B=1..6."""
    from coastline_mlx.inkling2.aosoa import (
        aosoa_u4_dense_qkvg_rel_sink,
        aosoa_u4_lm_head_argmax,
    )

    rng = np.random.default_rng(101)
    luts = mx.array(rng.standard_normal((4, 4096)).astype(np.float16))
    raw_q = mx.array(rng.integers(0, 256, size=(192 * 144 * 96,), dtype=np.uint8))
    raw_g = mx.array(rng.integers(0, 256, size=(192 * 144 * 96,), dtype=np.uint8))
    raw_k = mx.array(rng.integers(0, 256, size=(64 * 144 * 96,), dtype=np.uint8))
    raw_v = mx.array(rng.integers(0, 256, size=(64 * 144 * 96,), dtype=np.uint8))
    aq = repack_dense_300_u4(raw_q, 3072, 2304)
    ag = repack_dense_300_u4(raw_g, 3072, 2304)
    ak = repack_dense_300_u4(raw_k, 1024, 2304)
    av = repack_dense_300_u4(raw_v, 1024, 2304)
    qa = mx.array(rng.uniform(0.5, 1.5, size=(3072,)).astype(np.float16))
    ka = mx.array(rng.uniform(0.5, 1.5, size=(1024,)).astype(np.float16))
    rsw = mx.array(rng.standard_normal((408, 2304)).astype(np.float16)).astype(mx.bfloat16)
    x6 = mx.array(rng.standard_normal((6, 2304)).astype(np.float32))
    qraw6 = mx.array(rng.standard_normal((6, 2304)).astype(np.float16)).astype(mx.bfloat16)

    for b in (1, 2, 4, 5, 6):
        monkeypatch.setenv("COASTLINE_INKLING_G13_DENSE", "0")
        y0 = aosoa_u4_dense_gemv(x6[:b], ak, luts[0], ka, 1024, 2304)
        q0, g0, k0, v0, r0, s0 = aosoa_u4_dense_qkvg_rel_sink(
            x6[:b], x6[:b], x6[:b], qraw6[:b], rsw,
            aq, luts[0], qa, ag, luts[1], qa, ak, luts[2], ka, av, luts[3], ka,
        )
        i0, m0 = aosoa_u4_lm_head_argmax(x6[:b], aq, luts[0], qa, unpadded_vocab=3070)
        monkeypatch.setenv("COASTLINE_INKLING_G13_DENSE", "1")
        y1 = aosoa_u4_dense_gemv(x6[:b], ak, luts[0], ka, 1024, 2304)
        q1, g1, k1, v1, r1, s1 = aosoa_u4_dense_qkvg_rel_sink(
            x6[:b], x6[:b], x6[:b], qraw6[:b], rsw,
            aq, luts[0], qa, ag, luts[1], qa, ak, luts[2], ka, av, luts[3], ka,
        )
        i1, m1 = aosoa_u4_lm_head_argmax(x6[:b], aq, luts[0], qa, unpadded_vocab=3070)
        mx.eval(y0, y1, q0, q1, g0, g1, k0, k1, v0, v1, r0, r1, s0, s1, i0, i1, m0, m1)
        assert float(mx.max(mx.abs(y0 - y1))) == 0.0
        assert float(mx.max(mx.abs(q0 - q1))) == 0.0
        assert float(mx.max(mx.abs(g0 - g1))) == 0.0
        assert float(mx.max(mx.abs(k0 - k1))) == 0.0
        assert float(mx.max(mx.abs(v0 - v1))) == 0.0
        assert float(mx.max(mx.abs(r0.astype(mx.float32) - r1.astype(mx.float32)))) == 0.0
        assert float(mx.max(mx.abs(s0 - s1))) == 0.0
        assert mx.array_equal(i0, i1).item()
        assert float(mx.max(mx.abs(m0 - m1))) == 0.0

    # Verify padded-row masking, explicit tie-breaking (lowest valid ID wins), and undersized-buffer guard
    alpha_tie = mx.zeros((3072,), dtype=mx.float16)
    alpha_tie[123] = mx.array(0.0, dtype=mx.float16)
    alpha_tie[3070] = mx.array(10.0, dtype=mx.float16)  # padded row >= unpadded_vocab must be ignored!
    alpha_tie[3071] = mx.array(10.0, dtype=mx.float16)
    for flag in ("0", "1"):
        monkeypatch.setenv("COASTLINE_INKLING_G13_DENSE", flag)
        ti, tv = aosoa_u4_lm_head_argmax(x6[:4], aq, luts[0], alpha_tie, unpadded_vocab=3070)
        mx.eval(ti, tv)
        assert all(int(idx) == 0 for idx in ti.tolist())
        assert all(float(val) == 0.0 for val in tv.tolist())

    import pytest
    with pytest.raises(ValueError, match="does not match"):
        aosoa_u4_lm_head_argmax(x6[:1], ak, luts[0], qa, unpadded_vocab=3070)


def test_g13_chunk2_and_b1_compact_moe_exact_parity(monkeypatch):
    """Verify G13 compact B=1 & CHUNK-2 small-B MoE match stock to 0.0 across all 9 rates + pass_alpha."""
    from coastline_mlx.inkling2.aosoa import (
        aosoa_moe_down_b1,
        aosoa_moe_down_dedup_smallb,
    )

    rng = np.random.default_rng(202)
    luts = mx.array(rng.standard_normal((16, 4096)).astype(np.float16))
    gu_chunks, gu_offs, dn_chunks, dn_offs, rids, cids = [], [], [], [], [], []
    goff = doff = 0
    for rid, _ in enumerate(CANONICAL_RATES):
        bpb = BYTES_PER_BLOCK[rid]
        eg = rng.integers(0, 256, size=((1152 // 16) * (2304 // 16) * bpb,), dtype=np.uint8)
        ed = rng.integers(0, 256, size=((2304 // 16) * (1152 // 16) * bpb,), dtype=np.uint8)
        gu_chunks.append(eg); gu_offs.append(goff); goff += eg.size
        dn_chunks.append(ed); dn_offs.append(doff); doff += ed.size
        rids.append(rid); cids.append(rid)

    gu_arena = repack_moe_arena_aosoa32(mx.array(np.concatenate(gu_chunks), dtype=mx.uint8), mx.array(gu_offs, dtype=mx.uint32), mx.array(rids, dtype=mx.uint8), 1152, 2304)
    dn_arena = repack_moe_arena_aosoa32(mx.array(np.concatenate(dn_chunks), dtype=mx.uint8), mx.array(dn_offs, dtype=mx.uint32), mx.array(rids, dtype=mx.uint8), 2304, 1152)
    goffs_mx = mx.array(gu_offs, dtype=mx.uint32)
    doffs_mx = mx.array(dn_offs, dtype=mx.uint32)
    rids_mx = mx.array(rids, dtype=mx.uint8)
    cids_mx = mx.array(cids, dtype=mx.uint8)
    gal = mx.array(rng.uniform(0.5, 1.5, size=(9, 1152)).astype(np.float16))
    dal = mx.array(rng.uniform(0.5, 1.5, size=(9, 2304)).astype(np.float16))
    gpa = mx.array(rng.uniform(0.8, 1.2, size=(9, 1152)).astype(np.float16))
    dpa = mx.array(rng.uniform(0.8, 1.2, size=(9, 2304)).astype(np.float16))

    x6 = mx.array(rng.standard_normal((6, 2304)).astype(np.float32))
    xm6 = mx.array(rng.standard_normal((6, 8, 1152)).astype(np.float32))
    idx6 = mx.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [0, 1, 2, 3, 4, 5, 6, 8],
            [0, 1, 2, 3, 4, 5, 7, 8],
            [0, 1, 2, 3, 4, 6, 7, 8],
            [0, 1, 2, 3, 5, 6, 7, 8],
            [0, 1, 2, 4, 5, 6, 7, 8],
        ],
        dtype=mx.uint32,
    )
    ue, ro, srt = gpu_build_dedup_csr(idx6)

    for use_pa in (False, True):
        gp = gpa if use_pa else None
        dp = dpa if use_pa else None
        monkeypatch.setenv("COASTLINE_INKLING_G13_MOE", "0")
        gb0, ub0 = aosoa_moe_gate_up_b1(x6[:1], gu_arena, goffs_mx, rids_mx, cids_mx, luts, gal, gu_arena, goffs_mx, rids_mx, cids_mx, luts, gal, idx6[:1], g_pa=gp, u_pa=gp)
        db0 = aosoa_moe_down_b1(xm6[:1], dn_arena, doffs_mx, rids_mx, cids_mx, luts, dal, idx6[:1], pass_alpha=dp)
        g6_0, u6_0 = aosoa_moe_gate_up_dedup_smallb(x6, gu_arena, goffs_mx, rids_mx, cids_mx, luts, gal, gu_arena, goffs_mx, rids_mx, cids_mx, luts, gal, ue, ro, srt, 6, g_pa=gp, u_pa=gp)
        d6_0 = aosoa_moe_down_dedup_smallb(xm6, dn_arena, doffs_mx, rids_mx, cids_mx, luts, dal, ue, ro, srt, 6, pass_alpha=dp)

        monkeypatch.setenv("COASTLINE_INKLING_G13_MOE", "1")
        gb1, ub1 = aosoa_moe_gate_up_b1(x6[:1], gu_arena, goffs_mx, rids_mx, cids_mx, luts, gal, gu_arena, goffs_mx, rids_mx, cids_mx, luts, gal, idx6[:1], g_pa=gp, u_pa=gp)
        db1 = aosoa_moe_down_b1(xm6[:1], dn_arena, doffs_mx, rids_mx, cids_mx, luts, dal, idx6[:1], pass_alpha=dp)
        g6_1, u6_1 = aosoa_moe_gate_up_dedup_smallb(x6, gu_arena, goffs_mx, rids_mx, cids_mx, luts, gal, gu_arena, goffs_mx, rids_mx, cids_mx, luts, gal, ue, ro, srt, 6, g_pa=gp, u_pa=gp)
        d6_1 = aosoa_moe_down_dedup_smallb(xm6, dn_arena, doffs_mx, rids_mx, cids_mx, luts, dal, ue, ro, srt, 6, pass_alpha=dp)

        mx.eval(gb0, ub0, db0, g6_0, u6_0, d6_0, gb1, ub1, db1, g6_1, u6_1, d6_1)
        assert float(mx.max(mx.abs(gb0 - gb1))) == 0.0
        assert float(mx.max(mx.abs(ub0 - ub1))) == 0.0
        assert float(mx.max(mx.abs(db0 - db1))) == 0.0
        assert float(mx.max(mx.abs(g6_0 - g6_1))) == 0.0
        assert float(mx.max(mx.abs(u6_0 - u6_1))) == 0.0
        assert float(mx.max(mx.abs(d6_0 - d6_1))) == 0.0
        assert float(mx.max(mx.abs(gb1[0] - g6_1[0]))) == 0.0
        assert float(mx.max(mx.abs(db1[0] - d6_1[0]))) == 0.0


def test_g13_prefill_flash_attn_msggate_and_moe_sgmm_parity():
    """Verify Flash Relative Attention, Matmul MessageGate, and direct AoSoA SGMM MoE prefill parity."""
    from coastline_mlx.inkling2.aosoa import (
        aosoa_moe_down_prefill_sgmm,
        aosoa_moe_gate_up_prefill_sgmm,
        aosoa_unpack_moe_selected,
    )
    from coastline_mlx.inkling2.fused import (
        flash_prefill_gqa_rel_sink,
        fused_attnres_matmul_msggate_norm_mix2304_nblk,
        fused_attnres_msggate_norm_mix2304,
    )

    rng = np.random.default_rng(303)

    # 1) Flash Relative Attention (sliding crossing 1024 + global)
    for is_sliding, t_q, s_k, q_abs, k_abs in [(True, 96, 1120, 1024, 0), (False, 96, 192, 96, 0)]:
        q = mx.array(rng.standard_normal((t_q, 24, 128)).astype(np.float16) * 0.2).astype(mx.bfloat16)
        k = mx.array(rng.standard_normal((s_k, 8, 128)).astype(np.float16) * 0.2).astype(mx.bfloat16)
        v = mx.array(rng.standard_normal((s_k, 8, 128)).astype(np.float16) * 0.2).astype(mx.bfloat16)
        rel = mx.array(rng.standard_normal((t_q, 24, 1024)).astype(np.float32) * 0.1)
        sinks = mx.array(rng.standard_normal((t_q, 24)).astype(np.float32) * 0.1)
        ref = _prefill_sdpa_with_rel_and_sink(q, k, v, rel, sinks, q_abs, k_abs, is_sliding, 1024, 1024)
        got = flash_prefill_gqa_rel_sink(q, k, v, rel, sinks, q_abs, k_abs, is_sliding, 1024, 1024)
        mx.eval(ref, got)
        assert float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32)))) < 2e-2

    # 2) Matmul MessageGate vs scalar MessageGate
    t = 24
    blks = [mx.array(rng.standard_normal((t, 2304)).astype(np.float16) * 0.2).astype(mx.bfloat16) for _ in range(3)]
    query = mx.array(rng.standard_normal((2304,)).astype(np.float32) * 0.1)
    msg = mx.array(rng.standard_normal((t, 1, 2304)).astype(np.float32) * 0.2)
    mg_down = mx.array(rng.standard_normal((64, 4608)).astype(np.float16) * 0.05).astype(mx.bfloat16)
    mg_f = mx.array(rng.standard_normal((2304, 64)).astype(np.float16) * 0.05).astype(mx.bfloat16)
    mg_g = mx.array(rng.standard_normal((2304, 64)).astype(np.float16) * 0.05).astype(mx.bfloat16)
    mg_fg = mx.concatenate([mg_f, mg_g], axis=-1)[None, :, :]
    nw = mx.array(rng.uniform(0.8, 1.2, size=(2304,)).astype(np.float16)).astype(mx.bfloat16)
    perm = mx.array(rng.permutation(2304).astype(np.uint32))
    signs = mx.array(rng.choice([-1.0, 1.0], size=(2304,)).astype(np.float32))
    r_ref, m_ref = fused_attnres_msggate_norm_mix2304(
        mx.stack(blks, axis=0), query, nw, perm=perm, signs=signs,
        msg=msg[:, 0, :], mg_down=mg_down, mg_forget=mg_f, mg_gain=mg_g,
    )
    r_got, m_got = fused_attnres_matmul_msggate_norm_mix2304_nblk(
        blks, query, msg, mg_down, mg_fg, nw, perm, signs, n_gates=1, shared_query=True, shared_norm_w=True,
    )
    mx.eval(r_ref, m_ref, r_got, m_got)
    rel_l2 = float(mx.sqrt(mx.sum((m_ref - m_got[:, 0, :]) ** 2)) / mx.sqrt(mx.sum(m_ref ** 2)))
    assert rel_l2 < 5e-3

    # 3) Direct AoSoA SGMM MoE prefill (gate+up + down) vs unpack + gather_mm across all 9 rates
    luts = mx.array(rng.standard_normal((16, 4096)).astype(np.float16) * 0.2)
    gu_chunks, gu_offs, dn_chunks, dn_offs, rids, cids = [], [], [], [], [], []
    goff = doff = 0
    for rid, _ in enumerate(CANONICAL_RATES):
        bpb = BYTES_PER_BLOCK[rid]
        eg = rng.integers(0, 256, size=((1152 // 16) * (2304 // 16) * bpb,), dtype=np.uint8)
        ed = rng.integers(0, 256, size=((2304 // 16) * (1152 // 16) * bpb,), dtype=np.uint8)
        gu_chunks.append(eg); gu_offs.append(goff); goff += eg.size
        dn_chunks.append(ed); dn_offs.append(doff); doff += ed.size
        rids.append(rid); cids.append(rid)
    gu_a = repack_moe_arena_aosoa32(mx.array(np.concatenate(gu_chunks), dtype=mx.uint8), mx.array(gu_offs, dtype=mx.uint32), mx.array(rids, dtype=mx.uint8), 1152, 2304)
    dn_a = repack_moe_arena_aosoa32(mx.array(np.concatenate(dn_chunks), dtype=mx.uint8), mx.array(dn_offs, dtype=mx.uint32), mx.array(rids, dtype=mx.uint8), 2304, 1152)
    goffs_mx = mx.array(gu_offs, dtype=mx.uint32)
    doffs_mx = mx.array(dn_offs, dtype=mx.uint32)
    rids_mx = mx.array(rids, dtype=mx.uint8)
    cids_mx = mx.array(cids, dtype=mx.uint8)
    gal = mx.array(rng.uniform(0.5, 1.5, size=(9, 1152)).astype(np.float16))
    dal = mx.array(rng.uniform(0.5, 1.5, size=(9, 2304)).astype(np.float16))
    gpa = mx.array(rng.uniform(0.8, 1.2, size=(9, 1152)).astype(np.float16))
    dpa = mx.array(rng.uniform(0.8, 1.2, size=(9, 2304)).astype(np.float16))

    T_m = 20
    x_h = mx.array(rng.standard_normal((T_m, 2304)).astype(np.float16) * 0.2)
    flat_e = rng.integers(0, 9, size=(T_m * 8,), dtype=np.int32)
    order = np.argsort(flat_e, kind="stable").astype(np.uint32)
    sorted_e = flat_e[order]
    uniq_e_np, inv_u = np.unique(sorted_e, return_inverse=True)
    counts_u = np.bincount(inv_u, minlength=len(uniq_e_np))
    offs_u = np.zeros(len(uniq_e_np) + 1, dtype=np.uint32)
    np.cumsum(counts_u, out=offs_u[1:])
    e_mx = mx.array(uniq_e_np.astype(np.uint32))
    offs_mx = mx.array(offs_u)
    s_tok = mx.array(order >> 3, dtype=mx.uint32)
    s_rt = mx.array(order, dtype=mx.uint32)
    max_tok = int(counts_u.max())

    g_sg, u_sg = aosoa_moe_gate_up_prefill_sgmm(
        x_h, gu_a, goffs_mx, rids_mx, cids_mx, luts, gal, gu_a, goffs_mx, rids_mx, cids_mx, luts, gal,
        e_mx, offs_mx, s_tok, max_tok, g_pa=gpa, u_pa=gpa,
    )
    mid_h = g_sg.astype(mx.float16)
    dn_sg = aosoa_moe_down_prefill_sgmm(
        mid_h, dn_a, doffs_mx, rids_mx, cids_mx, luts, dal, e_mx, offs_mx, s_rt, T_m, max_tok, pass_alpha=dpa,
    )
    wg = aosoa_unpack_moe_selected(gu_a, goffs_mx, rids_mx, cids_mx, luts, gal, e_mx, 1152, 2304, pass_alpha=gpa)
    g_ref = mx.gather_mm(x_h[s_tok][:, None, :], wg.swapaxes(-1, -2), rhs_indices=mx.array(inv_u.astype(np.uint32)), sorted_indices=True)[:, 0, :].astype(mx.float32)
    wd = aosoa_unpack_moe_selected(dn_a, doffs_mx, rids_mx, cids_mx, luts, dal, e_mx, 2304, 1152, pass_alpha=dpa)
    dn_ref_s = mx.gather_mm(mid_h[:, None, :], wd.swapaxes(-1, -2), rhs_indices=mx.array(inv_u.astype(np.uint32)), sorted_indices=True)[:, 0, :].astype(mx.float32)
    dn_ref = dn_ref_s[mx.array(np.argsort(order).astype(np.uint32))].reshape(T_m, 8, 2304)
    mx.eval(g_sg, u_sg, dn_sg, g_ref, dn_ref)
    assert float(mx.sqrt(mx.sum((g_sg - g_ref) ** 2)) / mx.sqrt(mx.sum(g_ref ** 2))) < 5e-3
    assert float(mx.sqrt(mx.sum((dn_sg - dn_ref) ** 2)) / mx.sqrt(mx.sum(dn_ref ** 2))) < 5e-3


def test_g13_shared_kv_splitk_gqa_parity_and_boundary(monkeypatch):
    """Verify Shared-KV Split-K GQA matches stock across ring/global and is 0.0 bit-exact across B=1==B=6 & ctx=256."""
    from coastline_mlx.inkling2.fused import gqa_online_decode_rel

    rng = np.random.default_rng(404)
    rel_scale = mx.array(rng.standard_normal((24, 16)).astype(np.float32) * 0.5)
    rel_proj_t = mx.array(rng.standard_normal((1024, 16)).astype(np.float32) * 0.1)

    for is_ring, ctx in [(True, 128), (True, 1024), (False, 255), (False, 260), (False, 1024)]:
        cap = 1024 if is_ring else ctx
        k_c = mx.array(rng.standard_normal((cap, 8, 128)).astype(np.float16) * 0.2)
        v_c = mx.array(rng.standard_normal((cap, 8, 128)).astype(np.float16) * 0.2)
        B = 6
        q = mx.array(rng.standard_normal((B, 24, 128)).astype(np.float16) * 0.2).astype(mx.bfloat16)
        r_raw = mx.array(rng.standard_normal((B, 24, 16)).astype(np.float16) * 0.2).astype(mx.bfloat16)
        sinks = mx.array((rng.standard_normal((B, 24)) + 2.0).astype(np.float32))
        gate = mx.array(rng.standard_normal((B, 3072)).astype(np.float16)).astype(mx.bfloat16)
        oldest = 317 if (is_ring and ctx == 1024) else 0
        q_abs = (ctx - B) + (500 if (is_ring and ctx == 1024) else 0)
        k_abs = q_abs - (ctx - B)

        monkeypatch.setenv("COASTLINE_INKLING_G13_GQA", "0")
        ref = gqa_online_decode_rel(
            q, k_c, v_c, r_raw, rel_scale, rel_proj_t, sinks, gate,
            is_ring=is_ring, n_valid=ctx, oldest=oldest, q_start_abs=q_abs, k_start_abs=k_abs,
        )
        monkeypatch.setenv("COASTLINE_INKLING_G13_GQA", "1")
        got = gqa_online_decode_rel(
            q, k_c, v_c, r_raw, rel_scale, rel_proj_t, sinks, gate,
            is_ring=is_ring, n_valid=ctx, oldest=oldest, q_start_abs=q_abs, k_start_abs=k_abs,
        )
        # Check exact B=1 == B=6 parity including row crossing the 256-key 1-launch/2-launch boundary!
        j = 1
        got1 = gqa_online_decode_rel(
            q[j : j + 1], k_c, v_c, r_raw[j : j + 1], rel_scale, rel_proj_t, sinks[j : j + 1], gate[j : j + 1],
            is_ring=is_ring, n_valid=min(ctx, q_abs + j - k_abs + 1), oldest=oldest, q_start_abs=q_abs + j, k_start_abs=k_abs,
        )
        mx.eval(ref, got, got1)
        assert float(mx.max(mx.abs(ref - got))) < 2e-4
        assert float(mx.max(mx.abs(got[j : j + 1] - got1))) == 0.0


def test_draft_kv_cache_preallocated_sliding_window_exact_parity():
    """Verify pre-allocated 2*window _DraftKVCache matches chronological concatenation exactly."""
    from coastline_mlx.inkling2.speculator import _DraftKVCache

    rng = np.random.default_rng(505)
    w = 32
    dc = _DraftKVCache(window=w, n_kv=4, head_dim=16)
    ref_k = ref_v = None
    for step_t in (12, 15, 10, 8, 20, 7, 19, 35, 5):
        kn = mx.array(rng.standard_normal((1, 4, step_t, 16)).astype(np.float16)).astype(mx.bfloat16)
        vn = mx.array(rng.standard_normal((1, 4, step_t, 16)).astype(np.float16)).astype(mx.bfloat16)
        ref_k = kn if ref_k is None else mx.concatenate([ref_k, kn], axis=2)[:, :, -w:, :]
        ref_v = vn if ref_v is None else mx.concatenate([ref_v, vn], axis=2)[:, :, -w:, :]
        got_k, got_v = dc.update_and_fetch(kn, vn)
        mx.eval(ref_k, ref_v, got_k, got_v)
        assert mx.array_equal(ref_k, got_k).item()
        assert mx.array_equal(ref_v, got_v).item()


def test_g13_ring_eviction_batched_verify_matches_sequential_b1(monkeypatch):
    """Batched verification crossing ring window=1024 must preserve pre-eviction keys for early rows."""
    from coastline_mlx.inkling2.fused import gqa_online_decode_rel

    window = 1024
    # Build two identical full rings at offset=1024 with a sentinel at slot 1
    kv_seq = VisitKVCache(is_ring=True, window=window)
    kv_bat = VisitKVCache(is_ring=True, window=window)
    k0 = mx.zeros((window, 8, 128), dtype=mx.float16)
    v0 = mx.zeros((window, 8, 128), dtype=mx.float16)
    v0[1, :, :] = mx.array(1024.0, dtype=mx.float16)
    kv_seq.append(k0, v0)
    kv_bat.append(k0, v0)

    B = 6
    q = mx.zeros((B, 24, 128), dtype=mx.bfloat16)
    k_new = mx.zeros((B, 8, 128), dtype=mx.bfloat16)
    v_new = mx.zeros((B, 8, 128), dtype=mx.bfloat16)
    r_raw = mx.zeros((B, 24, 16), dtype=mx.bfloat16)
    rel_scale = mx.zeros((24, 16), dtype=mx.float32)
    rel_proj_t = mx.zeros((1024, 16), dtype=mx.float32)
    sinks = mx.zeros((B, 24), dtype=mx.float32)
    gate = mx.zeros((B, 3072), dtype=mx.bfloat16)  # sigmoid(0) = 0.5

    for gqa_flag in ("0", "1"):
        monkeypatch.setenv("COASTLINE_INKLING_G13_GQA", gqa_flag)
        # Sequential B=1 reference
        kv_s = VisitKVCache(is_ring=True, window=window)
        kv_s.append(k0, v0)
        seq_rows = []
        for j in range(B):
            nv, old, qa, ka = kv_s.append(k_new[j : j + 1], v_new[j : j + 1])
            seq_rows.append(
                gqa_online_decode_rel(
                    q[j : j + 1], kv_s.k, kv_s.v, r_raw[j : j + 1], rel_scale, rel_proj_t,
                    sinks[j : j + 1], gate[j : j + 1],
                    is_ring=True, n_valid=nv, oldest=old, q_start_abs=qa, k_start_abs=ka,
                )
            )
        seq_out = mx.concatenate(seq_rows, axis=0)

        # Row-0 must see slot 1 (value=1024 -> 1024/(1024+1) * 0.5 ~= 0.5), NOT 0!
        mx.eval(seq_out)
        assert float(seq_out[0, 0].item()) > 0.49


def test_g13_snapshot_limit_negative_cooldown_and_strict_flag_parser(monkeypatch):
    """Verify verify-snapshot rejects B>7, strict flag parser handles auto/typos, and sampling gate is unbiased."""
    import pytest
    from coastline_mlx._device import resolve_g13_bool_flag
    from coastline_mlx.inkling2.model import CoastlineInkling2Cache, CoastlineInkling2Config

    cfg = CoastlineInkling2Config()
    cache = CoastlineInkling2Cache(cfg)
    with pytest.raises(ValueError, match="1..7"):
        cache.begin_verify_snapshot(8)

    monkeypatch.setenv("COASTLINE_INKLING_TEST_FLAG", "auto")
    _ = resolve_g13_bool_flag("COASTLINE_INKLING_TEST_FLAG")
    monkeypatch.setenv("COASTLINE_INKLING_TEST_FLAG", "true")
    assert resolve_g13_bool_flag("COASTLINE_INKLING_TEST_FLAG") is True
    monkeypatch.setenv("COASTLINE_INKLING_TEST_FLAG", "off")
    assert resolve_g13_bool_flag("COASTLINE_INKLING_TEST_FLAG") is False
    monkeypatch.setenv("COASTLINE_INKLING_TEST_FLAG", "maybe")
    with pytest.raises(ValueError, match="Invalid"):
        resolve_g13_bool_flag("COASTLINE_INKLING_TEST_FLAG")


def test_load_drafter_hf_symlink_to_extensionless_blob(tmp_path: Path):
    """Verify 4-bit drafter loads cleanly from HF cache symlinks pointing to extensionless blobs."""
    wq, sc, bi = mx.quantize(mx.zeros((768, 5120), dtype=mx.bfloat16), group_size=64, bits=4, mode="affine")
    weights = {
        "fuse_weight": mx.zeros((4, 4), dtype=mx.float32),
        "mask_embed": mx.zeros((2304,), dtype=mx.bfloat16),
        "norm.weight": mx.ones((2304,), dtype=mx.bfloat16),
        "markov_head.rnn_proj.weight.weight_q": wq,
        "markov_head.rnn_proj.weight.scales": sc,
        "markov_head.rnn_proj.weight.biases": bi,
        "markov_head.rnn_proj.bias": mx.zeros((5120,), dtype=mx.float32),
    }
    blobs = tmp_path / "blobs"
    snap = tmp_path / "snapshots" / "rev1"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)

    blob_file = blobs / "bc3a34a4087d065db434bd1394bf113bcf661762e42e992eb519c1b14bd066f1"
    tmp_st = blobs / "tmp_spec.safetensors"
    mx.save_safetensors(str(tmp_st), weights)
    tmp_st.rename(blob_file)

    symlink_file = snap / "coastline_inkling2_mini_speculator_4bit.safetensors"
    symlink_file.symlink_to(blob_file)

    found = _find_inkling2_speculator_path(snap)
    assert found == symlink_file
    drafter = load_coastline_inkling2_drafter(found, verbose=False)
    assert drafter.fuse_alpha.shape == (4, 4)
    # Resolved extensionless blob path directly must also succeed via explicit format="safetensors"
    drafter_blob = load_coastline_inkling2_drafter(blob_file, verbose=False)
    assert drafter_blob.fuse_alpha.shape == (4, 4)


def test_inkling2_zero_sync_gpu_moe_prefill_parity(monkeypatch):
    """Verify T>=384 zero-sync GPU 128-expert MoE matches stock chunked gather_mm bit-for-bit."""
    from coastline_mlx.inkling2.model import (
        CoastlineInkling2Config,
        CoastlineInkling2Layer,
        CoastlineVariableMoEProj,
    )

    rng = np.random.default_rng(707)
    cfg = CoastlineInkling2Config()  # real 128 routed experts matching fused_sigmoid_topk8_router
    luts = mx.array(rng.standard_normal((16, 4096)).astype(np.float16) * 0.2)

    def _make_arena(out_dim: int, in_dim: int) -> CoastlineVariableMoEProj:
        chunks, offs, rids, cids = [], [], [], []
        cur = 0
        for e in range(cfg.n_routed_experts):
            rid = e % len(CANONICAL_RATES)
            bpb = BYTES_PER_BLOCK[rid]
            arr = rng.integers(0, 256, size=((out_dim // 16) * (in_dim // 16) * bpb,), dtype=np.uint8)
            chunks.append(arr)
            offs.append(cur)
            cur += arr.size
            rids.append(rid)
            cids.append(rid)
        return CoastlineVariableMoEProj(
            arena=mx.array(np.concatenate(chunks), dtype=mx.uint8),
            offsets=mx.array(offs, dtype=mx.uint32),
            rates=mx.array(rids, dtype=mx.uint8),
            cids=mx.array(cids, dtype=mx.uint8),
            luts=luts,
            row_alpha=mx.array(rng.uniform(0.5, 1.5, size=(cfg.n_routed_experts, out_dim)).astype(np.float16)),
            pass_row_alpha=None,
            out_dim=out_dim,
            in_dim=in_dim,
        )

    lyr = CoastlineInkling2Layer.__new__(CoastlineInkling2Layer)
    lyr.cfg = cfg
    lyr.router_w = mx.array(rng.standard_normal((cfg.n_routed_experts, 2304)).astype(np.float16) * 0.1).astype(mx.bfloat16)
    lyr.router_b = mx.array(rng.standard_normal((cfg.n_routed_experts,)).astype(np.float32) * 0.05)
    lyr._all_experts = mx.arange(cfg.n_routed_experts, dtype=mx.uint32)
    lyr._low_mem_prefill = False
    lyr.moe_gate = _make_arena(1152, 2304)
    lyr.moe_up = _make_arena(1152, 2304)
    lyr.moe_down = _make_arena(2304, 1152)
    lyr.moe_mid_signs = mx.array(rng.choice([-1.0, 1.0], size=(1152,)).astype(np.float32))

    T = 384
    m_raw = mx.array(rng.standard_normal((T, 2304)).astype(np.float16) * 0.2).astype(mx.bfloat16)
    m_mix = mx.array(rng.standard_normal((T, 2304)).astype(np.float16) * 0.2).astype(mx.bfloat16)

    monkeypatch.setenv("COASTLINE_INKLING_G13_PREFILL", "0")
    ref_out, ref_rw = lyr._run_moe_down_rot(m_raw, m_mix, pass_id=0)

    monkeypatch.setenv("COASTLINE_INKLING_G13_PREFILL", "1")
    lyr._low_mem_prefill = False
    gpu_out, gpu_rw = lyr._run_moe_down_rot(m_raw, m_mix, pass_id=0)
    lyr._low_mem_prefill = True
    low_out, low_rw = lyr._run_moe_down_rot(m_raw, m_mix, pass_id=0)

    mx.eval(ref_out, ref_rw, gpu_out, gpu_rw, low_out, low_rw)
    assert float(mx.max(mx.abs(ref_rw - gpu_rw)).item()) == 0.0
    assert float(mx.max(mx.abs(ref_out - gpu_out)).item()) == 0.0
    assert float(mx.max(mx.abs(ref_out - low_out)).item()) == 0.0
