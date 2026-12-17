"""Unit & parity tests for Astra Inkling-2-Mini decode & speculative scheduler upgrades:

1. Astra Rank #6 (Sections 3.3 & 3.4):
   - `tq4_prepare_queries` (single-launch L2-clip + log-scale + Rademacher + 2x FWHT-64)
   - `TQ4 V2` (`COASTLINE_INKLING_TQ4_V2`): pre-rotated Q + historical-only fast loop +
     multi-query `B=2..7` shared KV scan parity vs legacy `tq4_inkling_decode` & `B=1` exactness
   - `TQ4VisitKVCache.reserve()` capacity pre-allocation & geometric decode growth
2. Astra Rank #5 (Section 4.3):
   - `EmpiricalSpecController` fixed+marginal draft cost `D(k) = D_fixed + k * D_marginal`,
     `record_discarded_draft`, `record_rollback`, and pre-draft `k_opt == 0` skip before `draft_round()`
   - Excluding `yield` consumer suspension time from GPU plain-step latency accounting
3. Astra Phase 0 Correctness Fixes (Sections 1.7, 1.8, 1.9, 1.10):
   - Early generator closure mid-plain-burst flushes ALL completed taps exactly once (zero drops)
   - Unbounded `_DraftKVCache(window=None)` after `advance_skipped()` never attends zero KV slots
   - `prefix_len > 0` guard when `cache is None` or `cache.offset != prefix_len`
   - `persist_prefix_fn` immediate interior-checkpoint persistence + bounded `extra_checkpoints`
   - `Inkling2SpecStats` uncached `prompt_tps` / post-prefill `generation_tps`, deterministic `seed`,
     and dense/sparse top-k tie & top-p boundary parity.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

import mlx.core as mx
import numpy as np
import pytest

from coastline_mlx.inkling2.kv_tq4 import (
    TQ4VisitKVCache,
    tq4_inkling_decode,
    tq4_prepare_queries,
)
from coastline_mlx.inkling2.model import CoastlineInkling2Cache, CoastlineInkling2Config
from coastline_mlx.inkling2.speculator import (
    Inkling2DraftCacheHandle,
    Inkling2SpecStats,
    _DraftKVCache,
    _filtered_probs,
    speculative_stream_generate_inkling2,
    stream_generate_inkling2,
)
from coastline_mlx.rad1 import (
    EmpiricalSpecController,
    extract_sparse_topk_rows,
    sparse_dist_from_topk_row,
)


def _cos_sim(a: mx.array, b: mx.array) -> float:
    af = np.asarray(a.astype(mx.float32), dtype=np.float64).reshape(-1)
    bf = np.asarray(b.astype(mx.float32), dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    assert na > 0.0 and nb > 0.0
    return float(np.dot(af, bf) / (na * nb))


# ==============================================================================
# 1. Astra Rank #6: TQ4 V2 Pre-Rotated Queries + Historical Fast Loop + Multi-Query Shared KV
# ==============================================================================


@pytest.mark.parametrize("b", [1, 4, 6])
@pytest.mark.parametrize("q_start_abs", [64, 12000])
@pytest.mark.parametrize("use_qjl", [False, True])
def test_tq4_prepare_queries_matches_reference(b: int, q_start_abs: int, use_qjl: bool) -> None:
    """Verify `tq4_prepare_queries` produces exact L2-clipped/log-scaled `q_rel` and orthonormal `q_rot`/`q_qjl`."""
    rng = np.random.default_rng(1100 + b * 13 + q_start_abs + int(use_qjl))
    q_h = mx.array((rng.standard_normal((b, 24, 128)) * 0.8).astype(np.float32)).astype(mx.bfloat16)
    r_raw = mx.array((rng.standard_normal((b, 24, 16)) * 1.4).astype(np.float32)).astype(mx.bfloat16)
    rel_scale = mx.array((rng.standard_normal((24, 16)) * 0.9).astype(np.float32))

    q_rot, q_rel, q_qjl = tq4_prepare_queries(
        q_h, r_raw, rel_scale, q_start_abs=q_start_abs, use_qjl=use_qjl
    )
    meta_mx = mx.array([0, 0, q_start_abs, 0], dtype=mx.int32)
    q_rot_m, q_rel_m, q_qjl_m = tq4_prepare_queries(
        q_h, r_raw, rel_scale, q_start_abs=0, meta_mx=meta_mx, use_qjl=use_qjl
    )

    # Exact reference for q_rel: L2-clip(8.0) -> bf16 -> log_scale(>=8192) -> bf16 -> fp32
    rf = r_raw.astype(mx.float32) * rel_scale[None, :, :]
    norm = mx.sqrt(mx.sum(rf * rf, axis=-1, keepdims=True))
    fac = mx.minimum(8.0 / (norm + 1e-6), 1.0)
    r_clip = (rf * fac).astype(mx.bfloat16)
    pos = mx.arange(q_start_abs, q_start_abs + b, dtype=mx.int32)
    tau = 1.0 + 0.1 * mx.log(mx.maximum((pos.astype(mx.float32) + 1.0) / 8192.0, 1.0))
    ref_rel = (r_clip.astype(mx.float32) * tau[:, None, None]).astype(mx.bfloat16).astype(mx.float32)

    evals = [q_rot, q_rel, q_rot_m, q_rel_m, ref_rel]
    if use_qjl:
        assert q_qjl is not None and q_qjl_m is not None
        evals.extend([q_qjl, q_qjl_m])
    else:
        assert q_qjl is None and q_qjl_m is None
    mx.eval(*evals)

    assert q_rot.shape == (b, 24, 128) and q_rot.dtype == mx.float32
    assert q_rel.shape == (b, 24, 16) and q_rel.dtype == mx.float32
    assert float(mx.max(mx.abs(q_rot - q_rot_m)).item()) == 0.0
    assert float(mx.max(mx.abs(q_rel - q_rel_m)).item()) == 0.0
    assert float(mx.max(mx.abs(q_rel - ref_rel)).item()) < 1e-5

    # Orthonormal Block-H64 transform preserves per-head L2 norm of `q / sqrt(128)`
    q_scaled_norms = mx.sqrt(mx.sum((q_h.astype(mx.float32) * (128.0 ** -0.5)) ** 2, axis=-1))
    rot_norms = mx.sqrt(mx.sum(q_rot * q_rot, axis=-1))
    mx.eval(q_scaled_norms, rot_norms)
    assert float(mx.max(mx.abs(rot_norms - q_scaled_norms)).item()) < 1e-4

    if use_qjl:
        assert q_qjl is not None and q_qjl_m is not None
        assert q_qjl.shape == (b, 24, 128) and q_qjl.dtype == mx.float32
        assert float(mx.max(mx.abs(q_qjl - q_qjl_m)).item()) == 0.0
        qjl_norms = mx.sqrt(mx.sum(q_qjl * q_qjl, axis=-1))
        mx.eval(qjl_norms)
        assert float(mx.max(mx.abs(qjl_norms - rot_norms)).item()) < 1e-4


@pytest.mark.parametrize("seq_len", [64, 1500, 3072])
@pytest.mark.parametrize("b", [1, 2, 4, 6])
@pytest.mark.parametrize("use_qjl", [False, True])
def test_tq4_v2_decode_parity_vs_legacy_and_b1_exactness(
    seq_len: int,
    b: int,
    use_qjl: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `TQ4 V2` matches legacy `tq4_inkling_decode` tightly across B=1,2,4,6 & S=64,1500,3072 (with/without QJL)."""
    rng = np.random.default_rng(2200 + seq_len + b * 29 + 7 * int(use_qjl))
    q_start_abs = seq_len - b

    k_fp16 = mx.array((rng.standard_normal((seq_len, 8, 128)) * 0.7).astype(np.float16))
    v_fp16 = mx.array(rng.standard_normal((seq_len, 8, 128)).astype(np.float16))
    q_h = mx.array((rng.standard_normal((b, 24, 128)) * 0.7).astype(np.float32)).astype(mx.bfloat16)
    r_raw = mx.array((rng.standard_normal((b, 24, 16)) * 0.6).astype(np.float32)).astype(mx.bfloat16)
    rel_scale = mx.array((rng.standard_normal((24, 16)) * 0.5).astype(np.float32))
    rel_proj_t = mx.array((rng.standard_normal((1024, 16)) * 0.2).astype(np.float32))
    sinks = mx.array((rng.standard_normal((b, 24)) * 0.5 + 0.5).astype(np.float32))
    g_lin = mx.array(rng.standard_normal((b, 3072)).astype(np.float32)).astype(mx.bfloat16)

    cache = TQ4VisitKVCache(use_qjl=use_qjl)
    cache.reserve(seq_len)
    cache.append(k_fp16, v_fp16)

    monkeypatch.setenv("COASTLINE_TQ4_FAST", "0")
    monkeypatch.setenv("COASTLINE_INKLING_TQ4_V2", "0")
    out_legacy = cache.decode_attention(
        q_h, r_raw, rel_scale, rel_proj_t, sinks, g_lin, q_start_abs=q_start_abs
    )

    monkeypatch.setenv("COASTLINE_INKLING_TQ4_V2", "1")
    out_v2 = cache.decode_attention(
        q_h, r_raw, rel_scale, rel_proj_t, sinks, g_lin, q_start_abs=q_start_abs
    )
    meta_mx = mx.array([seq_len, 0, q_start_abs, 0], dtype=mx.int32)
    out_v2_meta = cache.decode_attention(
        q_h, r_raw, rel_scale, rel_proj_t, sinks, g_lin, q_start_abs=q_start_abs, meta_mx=meta_mx
    )

    # Check B=1 vs B=b row exactness inside V2
    out_v2_b1_last = cache.decode_attention(
        q_h[-1:], r_raw[-1:], rel_scale, rel_proj_t, sinks[-1:], g_lin[-1:], q_start_abs=seq_len - 1
    )
    mx.eval(out_legacy, out_v2, out_v2_meta, out_v2_b1_last)

    assert out_v2.shape == (b, 3072) and out_v2.dtype == mx.bfloat16
    assert np.isfinite(np.asarray(out_v2.astype(mx.float32))).all()
    assert float(mx.max(mx.abs(out_v2.astype(mx.float32) - out_v2_meta.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(out_v2[-1:].astype(mx.float32) - out_v2_b1_last.astype(mx.float32))).item()) == 0.0

    # Bit-exact / near-zero diff vs legacy kernel across historical + relative-band regions
    max_diff = float(mx.max(mx.abs(out_v2.astype(mx.float32) - out_legacy.astype(mx.float32))).item())
    assert _cos_sim(out_v2, out_legacy) > 0.99999
    assert max_diff <= 1e-3, f"S={seq_len} B={b} qjl={use_qjl} max_diff={max_diff}"


@pytest.mark.parametrize("b", [3, 5, 7])
def test_tq4_v2_partial_tiles_and_splitk_rel_boundaries(
    b: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify odd/partial multi-query tiles (B=3, 5, 7) across 256 Split-K & 1024 rel-band boundaries."""
    rng = np.random.default_rng(3300 + b)
    for seq_len in (260, 1030):
        q_start_abs = seq_len - b
        k_fp16 = mx.array((rng.standard_normal((seq_len, 8, 128)) * 0.6).astype(np.float16))
        v_fp16 = mx.array(rng.standard_normal((seq_len, 8, 128)).astype(np.float16))
        q_h = mx.array((rng.standard_normal((b, 24, 128)) * 0.6).astype(np.float32)).astype(mx.bfloat16)
        r_raw = mx.array((rng.standard_normal((b, 24, 16)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
        rel_scale = mx.array((rng.standard_normal((24, 16)) * 0.5).astype(np.float32))
        rel_proj_t = mx.array((rng.standard_normal((1024, 16)) * 0.2).astype(np.float32))
        sinks = mx.array((rng.standard_normal((b, 24)) * 0.5).astype(np.float32))
        g_lin = mx.array(rng.standard_normal((b, 3072)).astype(np.float32)).astype(mx.bfloat16)

        cache = TQ4VisitKVCache(use_qjl=False)
        cache.append(k_fp16, v_fp16)

        monkeypatch.setenv("COASTLINE_TQ4_FAST", "0")
        monkeypatch.setenv("COASTLINE_INKLING_TQ4_V2", "0")
        out_leg = cache.decode_attention(
            q_h, r_raw, rel_scale, rel_proj_t, sinks, g_lin, q_start_abs=q_start_abs
        )
        monkeypatch.setenv("COASTLINE_INKLING_TQ4_V2", "1")
        out_v2 = cache.decode_attention(
            q_h, r_raw, rel_scale, rel_proj_t, sinks, g_lin, q_start_abs=q_start_abs
        )
        mx.eval(out_leg, out_v2)
        assert float(mx.max(mx.abs(out_v2.astype(mx.float32) - out_leg.astype(mx.float32))).item()) <= 1e-3

        # Verify every row j in 0..b-1 matches B=1 bit-for-bit!
        for j in range(b):
            o1 = cache.decode_attention(
                q_h[j : j + 1], r_raw[j : j + 1], rel_scale, rel_proj_t,
                sinks[j : j + 1], g_lin[j : j + 1], q_start_abs=q_start_abs + j,
            )
            mx.eval(o1)
            assert float(mx.max(mx.abs(out_v2[j : j + 1].astype(mx.float32) - o1.astype(mx.float32))).item()) == 0.0

    # Fail-closed invalid env value
    monkeypatch.setenv("COASTLINE_INKLING_TQ4_V2", "invalid_flag")
    with pytest.raises(ValueError, match="COASTLINE_INKLING_TQ4_V2"):
        tq4_inkling_decode(
            q_h[:1], cache.k_codes, cache.k_scales, cache.v_codes, cache.v_scales,
            r_raw[:1], rel_scale, rel_proj_t, sinks[:1], g_lin[:1],
            n_valid=1, q_start_abs=0,
        )


@pytest.mark.parametrize("use_qjl", [False, True])
def test_tq4_visit_kv_cache_reserve_and_geometric_growth(use_qjl: bool) -> None:
    """Verify `TQ4VisitKVCache.reserve()` prevents concat copies and decode growth avoids 256-tok thrashing."""
    rng = np.random.default_rng(4400 + int(use_qjl))
    cache = TQ4VisitKVCache(use_qjl=use_qjl)

    # 1) Pre-reserving on an empty cache directly allocates capacity with ZERO mx.concatenate calls!
    with mock.patch("coastline_mlx.inkling2.kv_tq4.mx.concatenate", wraps=mx.concatenate) as spy_cat:
        cap = cache.reserve(3000)
        assert cap == 3072
        assert int(cache.k_codes.shape[0]) == 3072
        assert int(cache.v_codes.shape[0]) == 3072
        if use_qjl:
            assert cache.k_qjl_bits is not None and int(cache.k_qjl_bits.shape[0]) == 3072
            assert cache.k_qjl_norms is not None and int(cache.k_qjl_norms.shape[0]) == 3072

        # Reserving <= current capacity is a clean no-op
        assert cache.reserve(2048) == 3072

        # Appending 3000 tokens in multiple chunks triggers ZERO reallocations!
        for c_len in (512, 1024, 1024, 440):
            kc = mx.array(rng.standard_normal((c_len, 8, 128)).astype(np.float16))
            vc = mx.array(rng.standard_normal((c_len, 8, 128)).astype(np.float16))
            cache.append(kc, vc)
        assert spy_cat.call_count == 0
    assert cache.offset == 3000

    # 2) Reserving higher after offset > 0 preserves existing quantized entries bit-for-bit
    k_before, v_before = cache.fetch_unpacked(out_dtype=mx.float32)
    mx.eval(k_before, v_before)
    assert cache.reserve(4096) == 4096
    assert int(cache.k_codes.shape[0]) == 4096
    k_after, v_after = cache.fetch_unpacked(out_dtype=mx.float32)
    mx.eval(k_after, v_after)
    assert float(mx.max(mx.abs(k_before - k_after)).item()) == 0.0
    assert float(mx.max(mx.abs(v_before - v_after)).item()) == 0.0

    # 3) Geometric decode growth: filling to 4096 then appending 512 single tokens grows ONCE (4096 -> 6144)!
    k_fill = mx.array(rng.standard_normal((1096, 8, 128)).astype(np.float16))
    v_fill = mx.array(rng.standard_normal((1096, 8, 128)).astype(np.float16))
    cache.append(k_fill, v_fill)
    assert cache.offset == 4096 and int(cache.k_codes.shape[0]) == 4096

    k1 = mx.array(rng.standard_normal((1, 8, 128)).astype(np.float16))
    v1 = mx.array(rng.standard_normal((1, 8, 128)).astype(np.float16))
    arrays_per_grow = 6 if use_qjl else 4
    with mock.patch("coastline_mlx.inkling2.kv_tq4.mx.concatenate", wraps=mx.concatenate) as spy_grow:
        for _ in range(512):
            cache.append(k1, v1)
        # Exactly 1 expansion event (4096 -> 6144) instead of 2+ expansions every 256 tokens!
        assert spy_grow.call_count == arrays_per_grow
    assert cache.offset == 4608
    assert int(cache.k_codes.shape[0]) == 6144


# ==============================================================================
# 2. Astra Rank #5: Fixed+Marginal Draft Cost, Discarded Accounting & Pre-Draft Skip
# ==============================================================================


def test_empirical_spec_controller_fixed_marginal_discarded_and_rollback() -> None:
    """Verify `D(k) = D_fixed + k * D_marginal`, `record_discarded_draft`, `record_rollback`, and reprobe."""
    ctrl = EmpiricalSpecController(
        prior_width_ratios={2: 1.35, 3: 1.55, 4: 1.75, 5: 1.95, 6: 2.15},
        prior_neural_draft_fixed_ratio=0.20,
        prior_neural_draft_marginal_ratio=0.025,
        neural_prior_accept=0.72,
        max_pause_steps=4,
        min_gain_margin=1.02,
    )

    # 1) Prior fixed + marginal linear scaling
    assert ctrl.neural_draft_cost_ratio(1) == pytest.approx(0.225, abs=1e-6)
    assert ctrl.neural_draft_cost_ratio(5) == pytest.approx(0.325, abs=1e-6)

    # Establish warm plain baseline = 50 ms
    ctrl.record_plain_step(0.060)
    for _ in range(12):
        ctrl.record_plain_step(0.050)
    assert ctrl._plain_sec == pytest.approx(0.050, abs=0.002)

    # 2) Calibrate empirical D(k) = 10 ms fixed + 2 ms * k across k=2 (14 ms) and k=5 (20 ms)
    for _ in range(12):
        ctrl.record_verify_step(
            width=3, verify_sec=0.0775, source="neural", drafted=2, accepted=2, draft_sec=0.014, draft_k=2
        )
        ctrl.record_verify_step(
            width=6, verify_sec=0.1075, source="neural", drafted=5, accepted=4, draft_sec=0.020, draft_k=5
        )
    assert ctrl._neural_draft_fixed_sec == pytest.approx(0.010, abs=0.002)
    assert ctrl._neural_draft_marginal_sec == pytest.approx(0.002, abs=0.0005)
    assert ctrl.neural_draft_cost_ratio(5) > ctrl.neural_draft_cost_ratio(1)
    assert ctrl.neural_draft_cost_ratio(5) == pytest.approx(0.020 / 0.050, abs=0.04)

    # 3) Rollback latency lowers expected throughput gain
    gain_before_rb = ctrl.expected_throughput_gain("neural", 4)
    for _ in range(6):
        ctrl.record_rollback(0.015)  # 30% of plain step
    assert ctrl.rollback_cost_ratio() == pytest.approx(0.30, abs=0.03)
    assert ctrl.expected_throughput_gain("neural", 4) < gain_before_rb

    # 4) Repeated discarded low-confidence drafts raise draft cost tax and drive k_opt -> 0!
    ctrl_disc = EmpiricalSpecController(
        prior_width_ratios={2: 1.45, 3: 1.75, 4: 2.05, 5: 2.35, 6: 2.65},
        prior_neural_draft_fixed_ratio=0.25,
        prior_neural_draft_marginal_ratio=0.03,
        neural_prior_accept=0.78,
        max_pause_steps=4,
        min_gain_margin=1.02,
    )
    ctrl_disc.record_plain_step(0.040)
    ctrl_disc.record_plain_step(0.040)
    k_init, _ = ctrl_disc.choose_optimal_k("neural", max_k=5, allow_pause=True)
    assert k_init >= 1

    for _ in range(6):
        ctrl_disc.record_discarded_draft(0.018, source="neural", drafted=5)
    assert ctrl_disc.discarded_draft_rounds == 6
    assert ctrl_disc.discarded_draft_sec == pytest.approx(0.108, abs=1e-6)
    k_after, _ = ctrl_disc.choose_optimal_k("neural", max_k=5, allow_pause=True)
    assert k_after == 0

    # 5) Pause expiry arms a one-shot reprobe via `consume_reprobe()`
    ctrl_disc.trigger_neural_pause()
    assert ctrl_disc.should_pause_neural() is True
    assert ctrl_disc.should_pause_neural() is False
    assert ctrl_disc.consume_reprobe() is True
    assert ctrl_disc.consume_reprobe() is False


# ==============================================================================
# Shared Lightweight Mock Model & Drafter for Speculator Control-Flow Tests
# ==============================================================================


class _RecordingCache:
    """Minimal cache tracking exact `offset`, `reserve()` calls, and O(1) verify rollback."""

    def __init__(self, initial_offset: int = 0) -> None:
        self.offset = int(initial_offset)
        self._snap_off = self.offset
        self.reserved_targets: List[int] = []

        class _DummyKV:
            is_ring = False
            window = 0
            ring_ptr = 0
            k = None
            v = None

            def __init__(self, parent: "_RecordingCache") -> None:
                self._p = parent

            @property
            def offset(self) -> int:
                return self._p.offset

            @offset.setter
            def offset(self, val: int) -> None:
                self._p.offset = int(val)

            def reserve(self, target_len: int) -> int:
                self._p.reserved_targets.append(int(target_len))
                return int(target_len)

        self.kv = [_DummyKV(self)]
        self.k_conv: List[mx.array] = []
        self.v_conv: List[mx.array] = []
        self.attn_conv: List[mx.array] = []
        self.mlp_conv: List[mx.array] = []

    @property
    def state(self) -> List[mx.array]:
        return []

    def begin_verify_snapshot(self, batch_size: int) -> None:
        self._snap_off = self.offset

    def commit_verify(self, n_keep: int) -> None:
        self.offset = self._snap_off + int(n_keep)


class _DeterministicRampModel:
    """Deterministic target where next token is `(tok + 1) % 50` and every tap carries its unique step ID."""

    def __init__(self, *, vocab: int = 64, eos_token_id: int = 63) -> None:
        self.vocab = vocab
        self.config = SimpleNamespace(eos_token_id=eos_token_id)
        self.emitted_tap_ids: List[int] = []
        self._next_tap_id = 1

    def make_cache(self) -> _RecordingCache:
        return _RecordingCache(0)

    def _make_taps(self, n: int) -> mx.array:
        ids = list(range(self._next_tap_id, self._next_tap_id + n))
        self._next_tap_id += n
        self.emitted_tap_ids.extend(ids)
        arr = np.zeros((4, n, 8), dtype=np.float32)
        for j, tid in enumerate(ids):
            arr[:, j, 0] = float(tid)
        return mx.array(arr).astype(mx.bfloat16)

    def _logits_row(self, tok_id: int) -> np.ndarray:
        nxt = (int(tok_id) + 1) % 50
        row = np.full((self.vocab,), -4.0, dtype=np.float32)
        row[nxt] = 5.0
        row[(nxt + 1) % 50] = 3.5
        row[(nxt + 2) % 50] = 2.5
        return row

    def __call__(
        self,
        input_ids: mx.array,
        cache: Optional[Any] = None,
        *,
        last_only: bool = True,
        capture_taps: bool = False,
        prefill_progress_cb: Any = None,
        tap_cb: Any = None,
    ):
        ids = [int(x) for x in input_ids[0].tolist()]
        t_len = len(ids)
        if cache is not None:
            if hasattr(cache, "kv") and hasattr(cache.kv[0], "offset"):
                for kv in cache.kv:
                    kv.offset += t_len
            else:
                cache.offset += t_len
        if last_only:
            logits = mx.array(self._logits_row(ids[-1])).reshape(1, 1, self.vocab)
        else:
            logits = mx.array(np.stack([self._logits_row(t) for t in ids], axis=0))[None, :, :]
        taps = self._make_taps(t_len) if capture_taps else None
        return (logits, taps) if capture_taps else logits

    def forward_hidden(
        self,
        input_ids: mx.array,
        cache: Optional[Any] = None,
        *,
        capture_taps: bool = False,
        last_only: bool = False,
        prefill_progress_cb: Any = None,
        tap_cb: Any = None,
    ):
        ids = [int(x) for x in input_ids[0].tolist()]
        t_len = len(ids)
        if cache is not None:
            if hasattr(cache, "kv") and hasattr(cache.kv[0], "offset"):
                for kv in cache.kv:
                    kv.offset += t_len
            else:
                cache.offset += t_len
        nexts = [(t + 1) % 50 for t in ids]
        h = mx.array(nexts[-1:] if last_only else nexts, dtype=mx.int32)
        taps = self._make_taps(t_len) if capture_taps else None
        return h, taps

    def compute_greedy_argmax(self, h: mx.array):
        return h.astype(mx.int32), mx.ones(h.shape, dtype=mx.float32)


class _SpyDraftLayer:
    def __init__(self) -> None:
        self.offset = 0
        self.buf_len = 0
        self._epoch = 0
        self.k = None
        self.v = None

    def advance_skipped(self, n: int) -> None:
        self.offset += int(n)
        self.buf_len = 0
        self._epoch += 1


class _SpyDrafter:
    BLOCK_SIZE = 8
    VOCAB_VALID = 64

    def __init__(self, *, first_conf: float = 0.95, vocab: int = 64) -> None:
        self.first_conf = float(first_conf)
        self.vocab = vocab
        self.draft_calls = 0
        self.ingested_tap_ids: List[int] = []

    def bind(self, target: Any) -> "_SpyDrafter":
        return self

    def make_cache(self) -> List[_SpyDraftLayer]:
        return [_SpyDraftLayer()]

    def _record_taps(self, taps: Optional[mx.array], cache: List[_SpyDraftLayer]) -> None:
        if taps is None or int(taps.shape[1]) == 0:
            return
        mx.eval(taps)
        ids = [int(round(float(x))) for x in np.asarray(taps[0, :, 0].astype(mx.float32))]
        self.ingested_tap_ids.extend(ids)
        cache[0].offset += len(ids)

    def ingest_context_taps(self, taps: mx.array, cache: List[_SpyDraftLayer]) -> mx.array:
        self._record_taps(taps, cache)
        return mx.contiguous(taps[:, -1:, :])

    def draft_round(
        self,
        anchor_tok: int,
        context_taps: Optional[mx.array],
        cache: List[_SpyDraftLayer],
        *,
        last_tap: Optional[mx.array] = None,
        k_draft: int = 4,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
    ):
        self.draft_calls += 1
        self._record_taps(context_taps, cache)
        toks = [(int(anchor_tok) + j + 1) % 50 for j in range(k_draft)]
        confs = [self.first_conf] + [0.90] * max(0, k_draft - 1)
        if temp <= 0.0:
            return toks, confs, None
        q_dists = [{t: 0.65, (t + 1) % 50: 0.25, (t + 2) % 50: 0.10} for t in toks]
        return toks, confs, q_dists


def test_speculator_predraft_skips_draft_round_and_excludes_yield_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `EmpiricalSpecController` predicts `k_opt == 0`, skip `draft_round()` and exclude `yield` sleep."""
    monkeypatch.setenv("COASTLINE_INKLING_G13_SPEC", "1")
    model = _DeterministicRampModel()
    drafter = _SpyDrafter(first_conf=0.95)
    prompt = [1, 2, 3, 4, 5]

    # Configure a controller whose measured acceptance is so low that k_opt == 0 immediately!
    unprofitable_ctrl = EmpiricalSpecController(
        prior_width_ratios={2: 2.0, 3: 2.8, 4: 3.6, 5: 4.4, 6: 5.2},
        prior_neural_draft_fixed_ratio=0.45,
        prior_neural_draft_marginal_ratio=0.08,
        neural_prior_accept=0.10,
        max_pause_steps=6,
        min_gain_margin=1.02,
    )
    assert unprofitable_ctrl.choose_optimal_k("neural", max_k=5, allow_pause=True)[0] == 0

    stats = Inkling2SpecStats()
    cache = model.make_cache()
    emitted: List[int] = []
    for step in speculative_stream_generate_inkling2(
        model,
        drafter,
        prompt,
        max_tokens=7,
        k_draft=5,
        temp=0.0,
        adaptive_gate=True,
        plain_cooldown_steps=4,
        enable_rad1=True,
        cache=cache,
        stats_out=stats,
        rad1_controller=unprofitable_ctrl,
    ):
        emitted.append(step.token)
        # Sleep inside consumer `yield`: must NOT pollute `unprofitable_ctrl._plain_sec`!
        time.sleep(0.03)

    expected = [(5 + i + 1) % 50 for i in range(7)]
    assert emitted == expected
    assert drafter.draft_calls == 0, "Controller predicted k_opt==0; draft_round() must be skipped completely!"
    assert stats.pre_draft_skips >= 1
    assert stats.plain_steps == 6
    assert cache.reserved_targets == [5 + 7]
    # GPU plain step time must reflect fast mock compute (~<20 ms), NOT the 30 ms consumer sleep!
    assert unprofitable_ctrl._plain_sec is not None
    assert unprofitable_ctrl._plain_sec < 0.02

    # Low-confidence draft round records discarded draft accounting into both stats & controller
    model2 = _DeterministicRampModel()
    drafter_lo = _SpyDrafter(first_conf=0.05)
    ctrl2 = EmpiricalSpecController(
        prior_width_ratios={2: 1.35, 3: 1.55, 4: 1.75, 5: 1.95, 6: 2.15},
        prior_neural_draft_fixed_ratio=0.20,
        prior_neural_draft_marginal_ratio=0.025,
        neural_prior_accept=0.80,
    )
    stats2 = Inkling2SpecStats()
    out2 = [
        s.token
        for s in speculative_stream_generate_inkling2(
            model2,
            drafter_lo,
            prompt,
            max_tokens=6,
            k_draft=4,
            temp=0.0,
            adaptive_gate=True,
            plain_cooldown_steps=3,
            enable_rad1=True,
            stats_out=stats2,
            rad1_controller=ctrl2,
        )
    ]
    assert out2 == expected[:6]
    assert stats2.discarded_draft_rounds >= 1
    assert ctrl2.discarded_draft_rounds >= 1
    assert ctrl2.discarded_draft_sec > 0.0


# ==============================================================================
# 3. Phase 0 Fixes (Sections 1.7, 1.8, 1.9, 1.10)
# ==============================================================================


@pytest.mark.parametrize("g13_flag", ["1", "0"])
@pytest.mark.parametrize("stop_after_burst_tok", [1, 2, 3, 4])
def test_early_generator_closure_mid_plain_burst_flushes_all_taps(
    g13_flag: str,
    stop_after_burst_tok: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing the generator at ANY step of a double-buffered or sequential plain burst drops ZERO taps."""
    monkeypatch.setenv("COASTLINE_INKLING_G13_SPEC", g13_flag)
    prompt = [10, 11, 12, 13, 14]
    model = _DeterministicRampModel()
    drafter = _SpyDrafter(first_conf=0.95)
    cache = model.make_cache()
    dhandle = Inkling2DraftCacheHandle(drafter.make_cache())
    state_out: Dict[str, Any] = {}

    # Force a 4-step plain burst immediately after the first prefill token via pre-draft skip
    ctrl = EmpiricalSpecController(
        prior_width_ratios={2: 2.5, 3: 3.5},
        prior_neural_draft_fixed_ratio=0.5,
        neural_prior_accept=0.05,
    )

    gen = speculative_stream_generate_inkling2(
        model,
        drafter,
        prompt,
        max_tokens=10,
        k_draft=4,
        temp=0.0,
        adaptive_gate=True,
        plain_cooldown_steps=4,
        enable_rad1=True,
        cache=cache,
        draft_handle=dhandle,
        cache_state_out=state_out,
        rad1_controller=ctrl,
    )

    # Consume 1 prefill token + `stop_after_burst_tok` burst tokens, then close immediately!
    emitted: List[int] = []
    for _ in range(1 + stop_after_burst_tok):
        emitted.append(next(gen).token)
    gen.close()

    # Exact chronological tap integrity: EVERY tap produced by `model` was ingested into `drafter`
    # once and only once, with zero missing or reordered taps!
    assert drafter.ingested_tap_ids == model.emitted_tap_ids
    assert dhandle.seq_pos == cache.offset
    assert cache.offset == len(prompt) + len(state_out["ingested_gen_tokens"])
    assert len(emitted) == 1 + stop_after_burst_tok


def test_unbounded_draft_kv_cache_advance_skipped_never_attends_zeros() -> None:
    """Unbounded `_DraftKVCache(window=None)` tracks `buf_len` separately from RoPE `offset`."""
    dc = _DraftKVCache(window=None, n_kv=4, head_dim=8)
    dc.advance_skipped(500)
    assert dc.offset == 500
    assert dc.buf_len == 0
    assert dc.fetch() == (None, None)

    k4 = mx.full((1, 4, 4, 8), 3.5, dtype=mx.bfloat16)
    v4 = mx.full((1, 4, 4, 8), -2.5, dtype=mx.bfloat16)
    k_out, v_out = dc.update_and_fetch(k4, v4)
    mx.eval(k_out, v_out)

    assert dc.offset == 504
    assert dc.buf_len == 4
    # Must return strictly the 4 real tokens — NEVER 504 tokens with 500 artificial zero slots!
    assert tuple(int(s) for s in k_out.shape) == (1, 4, 4, 8)
    assert tuple(int(s) for s in v_out.shape) == (1, 4, 4, 8)
    assert float(mx.min(k_out.astype(mx.float32)).item()) == 3.5
    assert float(mx.max(v_out.astype(mx.float32)).item()) == -2.5

    fk, fv = dc.fetch()
    assert fk is not None and fv is not None
    mx.eval(fk, fv)
    assert tuple(int(s) for s in fk.shape) == (1, 4, 4, 8)
    assert mx.array_equal(fk, k4).item()
    assert mx.array_equal(fv, v4).item()

    # Zero-COW snapshot & rewind on unbounded layer after `advance_skipped`
    handle = Inkling2DraftCacheHandle([dc])
    snap = handle.snapshot()
    k6 = mx.full((1, 4, 6, 8), 9.0, dtype=mx.bfloat16)
    dc.update_and_fetch(k6, k6)
    assert dc.offset == 510 and dc.buf_len == 10

    handle.rewind(snap)
    assert dc.offset == 504 and dc.buf_len == 4
    fk_rw, fv_rw = dc.fetch()
    assert fk_rw is not None and fv_rw is not None
    mx.eval(fk_rw, fv_rw)
    assert tuple(int(s) for s in fk_rw.shape) == (1, 4, 4, 8)
    assert mx.array_equal(fk_rw, k4).item()


def test_prefix_len_guards_and_uncached_prompt_stats() -> None:
    """`prefix_len > 0` with `cache=None` or mismatched `cache.offset` raises `ValueError`; stats use uncached count."""
    model = _DeterministicRampModel()
    drafter = _SpyDrafter()
    prompt = list(range(1, 21))

    # 1) Plain generator guards
    with pytest.raises(ValueError, match="requires a populated cache"):
        list(stream_generate_inkling2(model, prompt, max_tokens=2, prefix_len=5, cache=None))
    with pytest.raises(ValueError, match="does not match cache.offset"):
        list(stream_generate_inkling2(model, prompt, max_tokens=2, prefix_len=5, cache=_RecordingCache(0)))
    with pytest.raises(ValueError, match="does not match cache.offset"):
        list(stream_generate_inkling2(model, prompt, max_tokens=2, prefix_len=5, cache=_RecordingCache(8)))
    with pytest.raises(ValueError, match="must be >= 0"):
        list(stream_generate_inkling2(model, prompt, max_tokens=2, prefix_len=-1))

    # 2) Speculative generator guards
    with pytest.raises(ValueError, match="requires a populated cache"):
        list(speculative_stream_generate_inkling2(model, drafter, prompt, max_tokens=2, prefix_len=5, cache=None))
    with pytest.raises(ValueError, match="does not match cache.offset"):
        list(
            speculative_stream_generate_inkling2(
                model, drafter, prompt, max_tokens=2, prefix_len=5, cache=_RecordingCache(2)
            )
        )
    with pytest.raises(ValueError, match="must be >= 0"):
        list(speculative_stream_generate_inkling2(model, drafter, prompt, max_tokens=2, prefix_len=-1))

    # 3) Matching cache.offset == prefix_len succeeds and reports uncached prompt_tps + post-prefill generation_tps
    warm_cache = _RecordingCache(12)
    stats = Inkling2SpecStats()
    steps = list(
        speculative_stream_generate_inkling2(
            model,
            drafter,
            prompt,
            max_tokens=5,
            temp=0.0,
            cache=warm_cache,
            prefix_len=12,
            stats_out=stats,
        )
    )
    assert len(steps) == 5
    assert stats.prompt_tokens == 20
    assert stats.cached_prompt_tokens == 12
    assert stats.uncached_prompt_tokens == 8
    assert stats.prompt_tps == pytest.approx(8.0 / stats.prompt_sec, rel=1e-6)
    assert stats.generation_tps == pytest.approx(4.0 / stats.generation_sec, rel=1e-6)


def test_persist_prefix_fn_wiring_and_bounded_interior_checkpoints() -> None:
    """Interior checkpoints invoke `persist_prefix_fn` immediately and keep only root + latest in RAM."""
    cfg = CoastlineInkling2Config(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        sliding_window_size=16,
        core_start=0,
        core_end=2,
        num_passes=1,
        local_layer_ids=(0,),
        eos_token_id=63,
    )
    prompt = list(range(1, 51))
    cps = [10, 20, 30, 40]

    # Plain path
    model_p = _DeterministicRampModel()
    cache_p = CoastlineInkling2Cache(cfg)
    persisted_p: List[Tuple[List[int], int]] = []
    state_p: Dict[str, Any] = {}
    list(
        stream_generate_inkling2(
            model_p,
            prompt,
            max_tokens=1,
            temp=0.0,
            cache=cache_p,
            cache_state_out=state_p,
            checkpoint_offsets=cps,
            persist_prefix_fn=lambda toks, snap: persisted_p.append((list(toks), int(snap.offset))),
        )
    )
    assert [(len(t), off) for t, off in persisted_p] == [(10, 10), (20, 20), (30, 30), (40, 40)]
    assert persisted_p[0][0] == prompt[:10] and persisted_p[-1][0] == prompt[:40]
    assert [cp_snap.offset for cp_snap, _ in state_p["extra_checkpoints"]] == [10, 40]

    # Speculative path
    model_s = _DeterministicRampModel()
    drafter_s = _SpyDrafter()
    cache_s = CoastlineInkling2Cache(cfg)
    persisted_s: List[Tuple[List[int], int]] = []
    state_s: Dict[str, Any] = {}
    list(
        speculative_stream_generate_inkling2(
            model_s,
            drafter_s,
            prompt,
            max_tokens=1,
            temp=0.0,
            cache=cache_s,
            cache_state_out=state_s,
            checkpoint_offsets=cps,
            persist_prefix_fn=lambda toks, snap: persisted_s.append((list(toks), int(snap.offset))),
        )
    )
    assert [(len(t), off) for t, off in persisted_s] == [(10, 10), (20, 20), (30, 30), (40, 40)]
    assert [cp_snap.offset for cp_snap, _ in state_s["extra_checkpoints"]] == [10, 40]


def test_deterministic_seed_and_topk_tie_top_p_boundary_parity() -> None:
    """Verify seeded reproducibility in `speculative_stream_generate_inkling2` and tied top-k / top-p parity."""
    # 1) Seeded stochastic runs produce bit-identical token sequences
    prompt = [2, 3, 4, 5, 6]
    run_a = [
        s.token
        for s in speculative_stream_generate_inkling2(
            _DeterministicRampModel(),
            _SpyDrafter(),
            prompt,
            max_tokens=12,
            k_draft=4,
            temp=0.8,
            top_p=0.9,
            top_k=10,
            seed=202612,
        )
    ]
    run_b = [
        s.token
        for s in speculative_stream_generate_inkling2(
            _DeterministicRampModel(),
            _SpyDrafter(),
            prompt,
            max_tokens=12,
            k_draft=4,
            temp=0.8,
            top_p=0.9,
            top_k=10,
            seed=202612,
        )
    ]
    assert run_a == run_b and len(run_a) == 12

    # 2) Top-k tie handling: strictly `top_k=3` non-zero entries even when 10 tokens tie at the threshold
    tied_logits = mx.array([5.0, 2.0] + [1.0] * 10 + [-5.0] * 4, dtype=mx.float32)
    dense_p = _filtered_probs(tied_logits, temp=1.0, top_p=1.0, top_k=3)
    tk_idx, tk_p = extract_sparse_topk_rows(tied_logits[None, :], temp=1.0, top_k=3)
    mx.eval(dense_p, tk_idx, tk_p)
    sparse_ids, sparse_ps = sparse_dist_from_topk_row(tk_idx[0].tolist(), tk_p[0].tolist(), top_p=1.0)
    dense_np = np.asarray(dense_p, dtype=np.float64)
    assert int(np.count_nonzero(dense_np > 0.0)) == 3
    assert len(sparse_ids) == 3
    sparse_vec = np.zeros_like(dense_np)
    for tid, p in zip(sparse_ids, sparse_ps):
        sparse_vec[tid] = p
    assert float(np.max(np.abs(dense_np - sparse_vec))) < 1e-6

    # 3) Exact top-p boundary (dyadic 4-way equal `[0.25, 0.25, 0.25, 0.25]` at `top_p=0.5` -> strictly 2 tokens)
    boundary_logits = mx.array([0.0, 0.0, 0.0, 0.0, -100.0], dtype=mx.float32)
    dense_bp = _filtered_probs(boundary_logits, temp=1.0, top_p=0.5, top_k=4)
    tk_bi, tk_bp = extract_sparse_topk_rows(boundary_logits[None, :], temp=1.0, top_k=4)
    mx.eval(dense_bp, tk_bi, tk_bp)
    sp_bi, sp_bp = sparse_dist_from_topk_row(tk_bi[0].tolist(), tk_bp[0].tolist(), top_p=0.5)
    assert len(sp_bi) == 2 and sum(sp_bp) == pytest.approx(1.0, abs=1e-6)
    assert int(np.count_nonzero(np.asarray(dense_bp) > 0.0)) == 2
