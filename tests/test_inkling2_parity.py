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
