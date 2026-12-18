"""Synthetic unit tests for mlxfast Wave 3 sampling, runtime QoS, RAD-1 & DFlash optimizations.

Covers:
  1. Vectorized 16B-load `parallel_argmax`, `parallel_argmax_top2`, and `parallel_topk`
     (aligned & unaligned views, bf16/fp16/fp32, shortlist `CHUNK=1024`, zero-copy
     `valid_vocab` / `qwen4_valid_vocab`, ties, `-inf`, signed zeros, NaNs).
  2. `MacOSWorkInterval` and `CPUPreramp` lifecycle, env toggles, bounded spin, shutdown,
     and FastAPI `server.py` wiring.
  3. `EmpiricalSpecController` top-2 margin cap, cold-outlier rejection, `<0.5x` snap-down,
     and `1/64` prior relaxation on plain steps.
  4. `StatefulPromptLookup` 32-hit 3-gram longest backward match (up to 64 tokens),
     neural-agreement gating (`short`, `tiny`, `±8` post-edit `realigned`), and separate
     long vs short cooldown counters.
  5. Multi-TG online log-sum-exp `cquant_shortlist_argmax_conf` / `shortlist_argmax_and_confidence`
     parity vs FP32 numpy across dtypes, multi-TG shortlist widths, ties, and unaligned views.
  6. DFlash `DFlashStaticPrefixShortlist`, `compute_conf_truncated_props`, `GapReorderBuffer`,
     and end-to-end tiny-shape `speculative_stream_generate_qwen4_dflash` parity (`GapReorder=1`
     vs `0`, mid-block `gen.close()` rollback).
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np
import pytest

from coastline_mlx.kernels.gemv import (
    cquant_shortlist_argmax_conf,
    shortlist_argmax_and_confidence,
)
from coastline_mlx.kernels.parallel_argmax import (
    QWEN4_VALID_VOCAB,
    QWEN4_VOCAB_SIZE,
    _resolve_argmax_chunk,
    parallel_argmax,
    parallel_argmax_top2,
    parallel_argmax_vector_enabled,
    parallel_topk,
    qwen4_mask_reserved_enabled,
    qwen4_valid_vocab,
)
from coastline_mlx.mtp import build_draft_shortlist_tiles, shortlist_tiles_to_row_ids
from coastline_mlx.qwen4.dflash import (
    CoastlineQwen4DFlashDrafter,
    DFlashAdaptiveController,
    DFlashConfig,
    DFlashSpecStats,
    DFlashStaticPrefixShortlist,
    GapReorderBuffer,
    SelectedDraftPath,
    compute_conf_truncated_props,
    dflash_conf_trunc_enabled,
    dflash_gap_reorder_enabled,
    dflash_static_prefix_shortlist_enabled,
    speculative_stream_generate_qwen4_dflash,
    walk_lattice,
)
from coastline_mlx.rad1 import (
    EmpiricalSpecController,
    StatefulPromptLookup,
    propose_chain_suffix,
    rad1_margin_cap_enabled,
    rad1_multi_hit_enabled,
)
from coastline_mlx.runtime_qos import (
    CPUPreramp,
    MacOSWorkInterval,
    cpu_preramp_enabled,
    get_shared_cpu_preramp,
    shutdown_shared_cpu_preramp,
    work_interval_enabled,
)


# ==============================================================================
# 1. Vectorized parallel_argmax, parallel_argmax_top2, parallel_topk
# ==============================================================================


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("shape", [(1, 1027), (3, 9001), (1, 49152)])
def test_parallel_argmax_vectorized_parity_and_shortlist_chunk(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
    shape: Tuple[int, int],
) -> None:
    monkeypatch.setenv("COASTLINE_PARALLEL_ARGMAX", "1")
    monkeypatch.setenv("COASTLINE_PARALLEL_ARGMAX_VECTOR", "1")
    assert parallel_argmax_vector_enabled() is True

    rows, vocab = shape
    if rows == 1 and 16384 <= vocab <= 65536:
        assert _resolve_argmax_chunk(rows, vocab) == 1024
    else:
        assert _resolve_argmax_chunk(rows, vocab) == 8192

    rng = np.random.default_rng(700 + rows * 17 + vocab)
    x_np = rng.standard_normal((rows, vocab)).astype(np.float32)
    for r in range(rows):
        x_np[r, (r * 1031 + vocab - 3) % vocab] = 11.25
    x = mx.array(x_np).astype(dtype)
    mx.eval(x)

    ref = mx.argmax(x, axis=-1)
    got_vec = parallel_argmax(x, axis=-1)

    monkeypatch.setenv("COASTLINE_PARALLEL_ARGMAX_VECTOR", "0")
    got_scl = parallel_argmax(x, axis=-1)
    mx.eval(ref, got_vec, got_scl)

    assert np.array_equal(np.asarray(got_vec), np.asarray(ref))
    assert np.array_equal(np.asarray(got_scl), np.asarray(ref))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_parallel_argmax_unaligned_views_valid_vocab_and_specials(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
) -> None:
    monkeypatch.setenv("COASTLINE_PARALLEL_ARGMAX", "1")
    monkeypatch.setenv("COASTLINE_PARALLEL_ARGMAX_VECTOR", "1")

    # 1. Unaligned 1D slice (`base[1:]` has byte offset 2 or 4 -> triggers scalar fallback)
    rng = np.random.default_rng(1234)
    base_np = rng.standard_normal((16400,)).astype(np.float32)
    base_np[16395] = 9.5
    base = mx.array(base_np).astype(dtype)
    unaligned_1d = base[1:]
    mx.eval(unaligned_1d)

    got_u1 = parallel_argmax(unaligned_1d, axis=-1)
    ref_u1 = mx.argmax(unaligned_1d, axis=-1)
    mx.eval(got_u1, ref_u1)
    assert int(got_u1.item()) == int(ref_u1.item()) == 16394

    # 2. Zero-copy `valid_vocab` ignores larger/NaN values in masked tail `[valid_vocab..V)`
    rows, vocab, valid_v = 4, 16500, 16397
    y_np = rng.standard_normal((rows, vocab)).astype(np.float32)
    y_np[0, 123] = 6.0
    y_np[0, 16410] = 50.0  # must be masked out!
    y_np[1, 16396] = 8.0   # last valid column!
    y_np[1, 16397] = np.nan  # NaN in masked tail must be ignored!
    y_np[2, :] = -np.inf   # all -inf -> lowest index 0
    y_np[2, 16450] = 100.0  # masked out
    y_np[3, :] = 1.0
    y_np[3, [500, 9000]] = 7.5  # exact tie -> lowest index 500
    y_np[3, 16400] = 99.0  # masked out
    y = mx.array(y_np).astype(dtype)
    mx.eval(y)

    got_vv = parallel_argmax(y, axis=-1, valid_vocab=valid_v)
    ref_vv = mx.argmax(y[:, :valid_v], axis=-1)
    mx.eval(got_vv, ref_vv)
    assert np.array_equal(np.asarray(got_vv), np.asarray(ref_vv))
    assert np.asarray(got_vv).tolist() == [123, 16396, 0, 500]

    # 3. NaN inside valid region -> lowest NaN index wins (matching mx.argmax)
    z_np = np.full((2, 17000), 2.0, dtype=np.float32)
    z_np[0, [8500, 17, 16900]] = np.nan
    z_np[1, :] = 0.0
    z_np[1, 3] = -0.0
    z_np[1, 4] = 0.0
    z = mx.array(z_np).astype(dtype)
    mx.eval(z)
    got_z = parallel_argmax(z, axis=-1)
    ref_z = mx.argmax(z, axis=-1)
    mx.eval(got_z, ref_z)
    assert np.array_equal(np.asarray(got_z), np.asarray(ref_z))
    assert np.asarray(got_z).tolist() == [17, 0]


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_parallel_argmax_top2_exact_margin_ties_and_valid_vocab(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
) -> None:
    monkeypatch.setenv("COASTLINE_PARALLEL_ARGMAX", "1")
    monkeypatch.setenv("COASTLINE_PARALLEL_ARGMAX_VECTOR", "1")

    vocab = 16450
    valid_v = 16395
    x_np = np.full((5, vocab), -4.0, dtype=np.float32)
    # Row 0: clear distinct top1 (9.0 @ 8195) and top2 (5.5 @ 12); masked tail has 99.0
    x_np[0, 8195] = 9.0
    x_np[0, 12] = 5.5
    x_np[0, 16420] = 99.0
    # Row 1: exact tie at top1/top2 (7.5 @ 40 and 7.5 @ 12000) -> margin == 0.0, top1_idx == 40
    x_np[1, 40] = 7.5
    x_np[1, 12000] = 7.5
    # Row 2: top1 and top2 adjacent in the same 8-elem uint4 vector
    x_np[2, 1024] = 6.25
    x_np[2, 1025] = 4.75
    # Row 3: all -inf
    x_np[3, :] = -np.inf
    # Row 4: NaN at index 77 -> top1_idx == 77, top1_val is NaN, top2_val == 3.0
    x_np[4, 77] = np.nan
    x_np[4, 5000] = 3.0

    x = mx.array(x_np).astype(dtype)
    mx.eval(x)

    idx, v1, v2 = parallel_argmax_top2(x, axis=-1, valid_vocab=valid_v)
    idx_via_flag, v1_flag, v2_flag = parallel_argmax(
        x, axis=-1, valid_vocab=valid_v, return_top2=True
    )
    mx.eval(idx, v1, v2, idx_via_flag, v1_flag, v2_flag)

    assert idx.dtype == mx.uint32
    assert v1.dtype == mx.float32 and v2.dtype == mx.float32
    assert np.array_equal(np.asarray(idx), np.asarray(idx_via_flag))
    assert np.asarray(idx).tolist() == [8195, 40, 1024, 0, 77]

    v1_np = np.asarray(v1)
    v2_np = np.asarray(v2)
    assert v1_np[0] == pytest.approx(9.0) and v2_np[0] == pytest.approx(5.5)
    assert (v1_np[0] - v2_np[0]) == pytest.approx(3.5)
    assert v1_np[1] == pytest.approx(7.5) and v2_np[1] == pytest.approx(7.5)
    assert (v1_np[1] - v2_np[1]) == pytest.approx(0.0)
    assert v1_np[2] == pytest.approx(6.25) and v2_np[2] == pytest.approx(4.75)
    assert math.isinf(v1_np[3]) and v1_np[3] < 0 and math.isinf(v2_np[3]) and v2_np[3] < 0
    assert math.isnan(v1_np[4]) and v2_np[4] == pytest.approx(3.0)

    # Single-element valid_vocab == 1 -> top2_val == -inf
    i_one, v1_one, v2_one = parallel_argmax_top2(x[0], axis=-1, valid_vocab=1)
    mx.eval(i_one, v1_one, v2_one)
    assert int(i_one.item()) == 0
    assert float(v1_one.item()) == pytest.approx(-4.0)
    assert math.isinf(float(v2_one.item())) and float(v2_one.item()) < 0


def test_qwen4_valid_vocab_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COASTLINE_QWEN4_MASK_RESERVED", "1")
    assert qwen4_mask_reserved_enabled() is True
    assert qwen4_valid_vocab(QWEN4_VOCAB_SIZE) == QWEN4_VALID_VOCAB == 248077
    assert qwen4_valid_vocab(151936) is None

    monkeypatch.setenv("COASTLINE_QWEN4_MASK_RESERVED", "0")
    assert qwen4_mask_reserved_enabled() is False
    assert qwen4_valid_vocab(QWEN4_VOCAB_SIZE) is None


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_parallel_topk_vectorized_aligned_unaligned_and_valid_vocab(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
) -> None:
    monkeypatch.setenv("COASTLINE_PARALLEL_ARGMAX_VECTOR", "1")
    rng = np.random.default_rng(2027)
    x_np = rng.standard_normal((3, 8500)).astype(np.float32)
    x_np[0, [11, 4100, 8200]] = 9.0  # exact tie across partitions
    x_np[1, 8450] = 50.0  # outside valid_vocab=8300
    x_np[2, 50] = np.nan

    x = mx.array(x_np).astype(dtype)
    mx.eval(x)

    vals, idxs = parallel_topk(x, k=8, axis=-1, sanitize_nonfinite=True, valid_vocab=8300)
    mx.eval(vals, idxs)

    x_ref_np = np.asarray(x[:, :8300].astype(mx.float32))
    x_ref_np = np.where(np.isfinite(x_ref_np), x_ref_np, -np.inf)
    for r in range(3):
        order = np.argsort(-x_ref_np[r], kind="stable")[:8]
        assert np.asarray(idxs[r]).tolist() == order.tolist()
        assert np.allclose(np.asarray(vals[r]), x_ref_np[r, order], atol=0.0, rtol=0.0)

    # Unaligned 1D view
    u1 = x[0, 1:]
    v_u, i_u = parallel_topk(u1, k=5, axis=-1)
    mx.eval(v_u, i_u)
    u1_np = np.asarray(u1.astype(mx.float32))
    exp_u = np.argsort(-u1_np, kind="stable")[:5]
    assert np.asarray(i_u).tolist() == exp_u.tolist()


# ==============================================================================
# 2. Runtime QoS: MacOSWorkInterval & CPUPreramp
# ==============================================================================


def test_macos_work_interval_lifecycle_and_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COASTLINE_WORK_INTERVAL", "1")
    with MacOSWorkInterval(name="com.coastline.test", deadline_ms=4.0) as wi:
        wi.restart_period()
        wi.restart_period()
    assert wi.active is False
    # Idempotent extra exit / restart after exit
    wi.exit()
    assert wi.restart_period() is False

    monkeypatch.setenv("COASTLINE_WORK_INTERVAL", "0")
    assert work_interval_enabled() is False
    with MacOSWorkInterval(name="com.coastline.test.off") as wi_off:
        assert wi_off.enabled is False
        assert wi_off.active is False
        assert wi_off.restart_period() is False


def test_cpu_preramp_lifecycle_idle_trigger_and_env_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Disabled via env -> never spawns thread or triggers spin
    monkeypatch.setenv("COASTLINE_CPU_PRERAMP", "0")
    assert cpu_preramp_enabled() is False
    pr_off = CPUPreramp(idle_threshold_ms=5.0, max_spin_ms=10.0)
    pr_off.last_active_monotonic = 0.0
    assert pr_off.notify_work_start() is False
    assert pr_off.stats()["spins"] == 0
    pr_off.shutdown()

    # Enabled: immediate work (< idle_threshold) does NOT spin; post-idle DOES spin boundedly
    monkeypatch.setenv("COASTLINE_CPU_PRERAMP", "1")
    pr = CPUPreramp(enabled=True, idle_threshold_ms=50.0, max_spin_ms=15.0)
    try:
        assert pr.notify_work_start() is False
        pr.notify_work_done()

        # Simulate >= 100 ms idle without sleeping
        pr.last_active_monotonic = max(0.0, time.monotonic() - 0.25)
        triggered = pr.notify_work_start()
        assert triggered is True
        time.sleep(0.025)
        pr.notify_work_done()
        st = pr.stats()
        assert st["spins"] >= 1
        assert st["spun_ms"] <= 100.0
    finally:
        pr.shutdown()
    assert pr.stopped is True
    assert pr.notify_work_start() is False

    # Shared singleton recreates cleanly after shutdown
    s1 = get_shared_cpu_preramp()
    shutdown_shared_cpu_preramp()
    assert s1.stopped is True
    s2 = get_shared_cpu_preramp()
    assert s2 is not s1 and s2.stopped is False
    shutdown_shared_cpu_preramp()


# ==============================================================================
# 3. EmpiricalSpecController (Margin Cap, Cold Outliers, <0.5x Snap-Down, Prior Relax)
# ==============================================================================


def test_empirical_spec_controller_margin_cap_outliers_snapdown_and_relax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COASTLINE_RAD1_MARGIN_CAP", "1")
    assert rad1_margin_cap_enabled() is True

    ctrl = EmpiricalSpecController(
        prior_width_ratios={2: 1.40, 3: 1.65, 4: 1.85, 8: 2.40},
        prior_neural_draft_ratio=0.10,
        neural_prior_accept=0.90,
        min_gain_margin=1.02,
    )

    # 1. Top-2 margin cap reduces slot-0 & slot-1 predicted acceptance:
    #    at margin=0.0, sigmoid(0/2)=0.5 and sigmoid(0/3)=0.5 -> E[emit(2)] = 1 + 0.5 + 0.25 = 1.75
    e_uncapped = ctrl.reach["neural"].expected_emit(2, last_top2_margin=None)
    e_zero_margin = ctrl.reach["neural"].expected_emit(2, last_top2_margin=0.0)
    assert e_uncapped == pytest.approx(1.0 + 0.90 + 0.81, abs=1e-4)
    assert e_zero_margin == pytest.approx(1.0 + 0.50 + 0.25, abs=1e-4)

    # Passing margin to choose_plan / record_step stores `_last_top2_margin` and lowers gain
    g_hi = ctrl.expected_throughput_gain("neural", 2, last_top2_margin=10.0)
    g_lo = ctrl.expected_throughput_gain("neural", 2, last_top2_margin=0.0)
    assert g_lo < g_hi
    k_lo, _ = ctrl.choose_plan("neural", max_k=4, allow_pause=False, last_top2_margin=0.0)
    assert ctrl._last_top2_margin == pytest.approx(0.0)
    assert k_lo >= 1

    # Disabling COASTLINE_RAD1_MARGIN_CAP removes the cap
    monkeypatch.setenv("COASTLINE_RAD1_MARGIN_CAP", "0")
    assert ctrl.reach["neural"].expected_emit(2, last_top2_margin=0.0) == pytest.approx(
        e_uncapped, abs=1e-6
    )
    monkeypatch.setenv("COASTLINE_RAD1_MARGIN_CAP", "1")

    # 2. Cold-outlier rejection + `< 0.5x` immediate snap-down
    ctrl.record_plain_step(0.010)  # warmup B=1
    ctrl.record_plain_step(0.010)  # steady B=1 = 10 ms
    ctrl.record_verify_step(width=4, verify_sec=0.020, source="neural", drafted=3, accepted=2)  # warmup w=4
    ctrl.record_verify_step(width=4, verify_sec=0.020, source="neural", drafted=3, accepted=2)  # steady ratio = 2.0
    assert ctrl.width_cost_ratio(4) == pytest.approx(2.0, abs=1e-6)

    # Cold compile spike: 5.0x > 1.5 * 2.0 = 3.0 -> MUST be rejected!
    ctrl.record_verify_step(width=4, verify_sec=0.050, source="neural", drafted=3, accepted=2)
    assert ctrl.width_cost_ratio(4) == pytest.approx(2.0, abs=1e-6)

    # First post-warmup sample at width=2 violating sublinear >= 1.5*2 = 3.0 -> rejected!
    ctrl.record_verify_step(width=2, verify_sec=0.014, source="neural", drafted=1, accepted=1)  # warmup w=2
    assert ctrl.is_cold_outlier(2, 3.5) is True
    ctrl.record_verify_step(width=2, verify_sec=0.035, source="neural", drafted=1, accepted=1)
    assert 2 not in ctrl._ratios

    # `< 0.5x` snap-down: seed width=8 high (5.0), then warm sample 2.0 (< 0.5 * 5.0) snaps immediately!
    ctrl.record_verify_step(width=8, verify_sec=0.050, source="neural", drafted=7, accepted=5)  # warmup w=8
    ctrl.record_verify_step(width=8, verify_sec=0.050, source="neural", drafted=7, accepted=5)  # ratio = 5.0
    assert ctrl.width_cost_ratio(8) == pytest.approx(5.0, abs=1e-6)
    ctrl.record_verify_step(width=8, verify_sec=0.020, source="neural", drafted=7, accepted=5)  # 2.0 < 2.5 -> snap!
    assert ctrl.width_cost_ratio(8) == pytest.approx(2.0, abs=1e-6)

    # 3. Prior relaxation (`1/64` per plain step) recovers stalled acceptance estimates
    for _ in range(15):
        ctrl.record_verify_step(width=2, verify_sec=0.014, source="neural", drafted=1, accepted=0)
    p0_stalled = ctrl.reach["neural"].probs[0][0]
    assert p0_stalled < 0.25
    for _ in range(64):
        ctrl.record_step(width=1, step_sec=0.010, last_top2_margin=4.0)
    p0_relaxed = ctrl.reach["neural"].probs[0][0]
    assert p0_relaxed > p0_stalled + 0.35
    assert ctrl._last_top2_margin == pytest.approx(4.0)


# ==============================================================================
# 4. StatefulPromptLookup (32-Hit 3-Gram Longest Match + Neural Gate + Cooldowns)
# ==============================================================================


def test_stateful_prompt_lookup_multi_hit_longest_backward_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COASTLINE_RAD1_MULTI_HIT", "1")
    assert rad1_multi_hit_enabled() is True

    lk = StatefulPromptLookup(min_ngram=2, max_ngram=4)
    # Build context with:
    #   - Earlier 14-token span ending in `(100, 101, 102)` followed by `[777, 778, 779]`
    #   - 20 later short occurrences of `(100, 101, 102)` followed by `[999, 998, 997]`
    long_span = list(range(89, 103))  # 14 tokens ending with [100, 101, 102]
    ctx: List[int] = list(long_span) + [777, 778, 779]
    for i in range(20):
        ctx.extend([500 + i, 100, 101, 102, 999, 998, 997])

    # Query ends with the 14-token `long_span`: multi-hit 3-gram scores ALL 21 hits
    # and picks the 14-token backward match (`[777, 778, 779]`) over the newer 3-token hit!
    query_ctx = ctx + list(long_span)
    draft, cont = lk.propose(query_ctx, limit=3, fresh_min_ngram=3)
    assert draft == [777, 778, 779]
    assert cont is False

    # Bounded to 32 newest hits per 3-gram
    hits = lk._tables[3][(100, 101, 102)]
    assert len(hits) <= 32

    # Read-only `propose_chain_suffix` works seamlessly with deque entries without mutating `lk`
    snap_end = lk._indexed_end
    extra, src = propose_chain_suffix(ctx + [519, 100], [101, 102], prompt_lookup=lk, max_extra=2)
    assert src == "prompt" and extra == [999, 998]
    assert lk._indexed_end == snap_end


def test_stateful_prompt_lookup_neural_gate_realign_and_separate_cooldowns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COASTLINE_RAD1_MULTI_HIT", "1")
    lk = StatefulPromptLookup(min_ngram=2, max_ngram=4)

    # 1. Long (>= 12) match proposes without neural confirmation
    long_block = list(range(10, 26))  # 16 tokens
    base = list(long_block) + [801, 802, 803, 804]
    d_long, kind_long = lk.propose_with_neural_gate(base + list(long_block), limit=3)
    assert kind_long == "long" and d_long == [801, 802, 803]

    # 2. Short (6..11) match requires neural slot-0 agreement
    short_ctx = base + [999] + list(range(19, 26))  # 7-token match ending at 25 -> next is 801
    d_rej, k_rej = lk.propose_with_neural_gate(
        short_ctx, limit=3, neural_first_token=555, neural_prob=0.9
    )
    assert d_rej == [] and k_rej == ""
    d_ok, k_ok = lk.propose_with_neural_gate(
        short_ctx, limit=3, neural_first_token=801, neural_prob=0.2
    )
    assert k_ok == "short" and d_ok == [801, 802, 803]

    # 3. Tiny (3..5) match requires BOTH neural agreement AND `neural_prob >= 0.5`
    tiny_ctx = base + [998] + [23, 24, 25]  # 3-token match -> next is 801
    d_lowp, k_lowp = lk.propose_with_neural_gate(
        tiny_ctx, limit=3, neural_first_token=801, neural_prob=0.45
    )
    assert d_lowp == [] and k_lowp == ""
    d_tiny, k_tiny = lk.propose_with_neural_gate(
        tiny_ctx, limit=3, neural_first_token=801, neural_prob=0.65
    )
    assert k_tiny == "tiny" and d_tiny == [801, 802, 803]

    # 4. Separate cooldowns: 2 short misses pause short matches, NEVER long matches!
    lk.observe_gated_outcome(0, "short")
    lk.observe_gated_outcome(0, "short")
    assert lk.short_paused is True
    assert lk.long_paused is False

    # Short match is now paused, while long match STILL fires!
    d_short_paused, k_sp = lk.propose_with_neural_gate(
        short_ctx, limit=3, neural_first_token=801, neural_prob=0.95
    )
    assert d_short_paused == [] and k_sp == ""
    d_long_still, k_ls = lk.propose_with_neural_gate(base + list(long_block), limit=3)
    assert k_ls == "long" and d_long_still == [801, 802, 803]

    # 5. Post-edit ±8 realignment: long_block copied, 1 token edited (801 -> 950),
    #    neural slot-0 predicts 802 -> realigns right onto [802, 803, 804]!
    lk2 = StatefulPromptLookup(min_ngram=2, max_ngram=4)
    edited_ctx = list(long_block) + [801, 802, 803, 804, 805] + [700] + list(long_block) + [950]
    d_re, k_re = lk2.propose_with_neural_gate(
        edited_ctx, limit=3, neural_first_token=802, neural_prob=0.75
    )
    assert k_re == "realigned"
    assert d_re == [802, 803, 804]


# ==============================================================================
# 5. Multi-TG Online-LSE cquant_shortlist_argmax_conf Parity
# ==============================================================================


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("n_tiles", [2, 256, 2048, 3072])
def test_multi_tg_shortlist_argmax_conf_parity(
    dtype: mx.Dtype,
    n_tiles: int,
) -> None:
    rng = np.random.default_rng(500 + n_tiles)
    n_elems = n_tiles * 16
    lg_np = (rng.standard_normal((n_elems,)) * 2.5).astype(np.float32)
    # Plant distinct top1 and top2 across different TGs
    lg_np[min(19, n_elems - 1)] = 11.5
    lg_np[n_elems - 3] = 9.25

    tids_list = [i * 2 + 1 for i in range(n_tiles)]
    lg_mx = mx.array(lg_np).astype(dtype)
    tids_mx = mx.array(tids_list, dtype=mx.uint32)
    mx.eval(lg_mx, tids_mx)

    vid, conf = cquant_shortlist_argmax_conf(lg_mx, tids_mx, compute_conf=True)
    vid_nc, conf_nc = shortlist_argmax_and_confidence(lg_mx, tids_mx, compute_conf=False)
    mx.eval(vid, conf, vid_nc, conf_nc)

    ref_np = np.asarray(lg_mx.astype(mx.float32)).reshape(-1)
    best_slot = int(np.argmax(ref_np))
    exp_gid = tids_list[best_slot >> 4] * 16 + (best_slot & 15)
    sorted_v = np.sort(ref_np)
    exp_p1 = float(1.0 / np.sum(np.exp(ref_np.astype(np.float64) - float(sorted_v[-1]))))

    assert int(vid[0].item()) == exp_gid
    assert int(vid_nc[0].item()) == exp_gid
    assert float(conf[0].item()) == pytest.approx(float(sorted_v[-1]), abs=1e-5)
    assert float(conf[1].item()) == pytest.approx(float(sorted_v[-2]), abs=1e-5)
    assert float(conf[2].item()) == pytest.approx(exp_p1, abs=1e-4)
    assert float(conf_nc[2].item()) == pytest.approx(1.0, abs=1e-6)


def test_multi_tg_shortlist_argmax_conf_ties_and_neginf() -> None:
    n_tiles = 128  # 2048 elems -> 2 TGs
    lg_np = np.full((n_tiles * 16,), -5.0, dtype=np.float32)
    # Exact tie across TG 0 and TG 1: lowest index (slot 37) must win and top2 == top1
    lg_np[37] = 8.0
    lg_np[1500] = 8.0
    lg_np[0] = -np.inf

    tids_mx = mx.array(list(range(n_tiles)), dtype=mx.uint32)
    lg_mx = mx.array(lg_np, dtype=mx.float32)
    mx.eval(lg_mx, tids_mx)

    vid, conf = cquant_shortlist_argmax_conf(lg_mx, tids_mx, compute_conf=True)
    mx.eval(vid, conf)

    assert int(vid[0].item()) == 37
    assert float(conf[0].item()) == pytest.approx(8.0)
    assert float(conf[1].item()) == pytest.approx(8.0)
    expected_p1 = float(1.0 / np.sum(np.exp(lg_np.astype(np.float64) - 8.0)))
    assert float(conf[2].item()) == pytest.approx(expected_p1, abs=1e-5)

    # Unaligned slice fallback (`base[1 : 1 + N]` has 4-byte misalignment)
    padded = mx.concatenate([mx.array([-99.0], dtype=mx.float32), lg_mx], axis=0)
    unaligned = padded[1:]
    mx.eval(unaligned)
    vid_u, conf_u = cquant_shortlist_argmax_conf(unaligned, tids_mx, compute_conf=True)
    mx.eval(vid_u, conf_u)
    assert int(vid_u[0].item()) == 37
    assert float(conf_u[0].item()) == pytest.approx(8.0)
    assert float(conf_u[2].item()) == pytest.approx(expected_p1, abs=1e-5)


# ==============================================================================
# 6. DFlash Static-Prefix Shortlist, Conf Truncation & GapReorder Parity
# ==============================================================================


def test_dflash_static_prefix_shortlist_exact_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COASTLINE_DFLASH_STATIC_PREFIX_SHORTLIST", "1")
    assert dflash_static_prefix_shortlist_enabled() is True

    vocab_size = 248320
    base_size = 49152
    init_toks = [10, 500, 49151, 50000, 120000]
    specials = {248044, 248069}

    sl = DFlashStaticPrefixShortlist(
        init_toks, vocab_size, base_size=base_size, extra_special_ids=specials
    )
    ref_tiles = build_draft_shortlist_tiles(
        init_toks, vocab_size, base_size=base_size, extra_special_ids=specials
    )
    ref_rows = shortlist_tiles_to_row_ids(ref_tiles).astype(mx.int32)
    mx.eval(sl.tiles, sl.row_ids, ref_tiles, ref_rows)
    assert np.array_equal(np.asarray(sl.tiles), np.asarray(ref_tiles))
    assert np.array_equal(np.asarray(sl.row_ids), np.asarray(ref_rows))

    # Extending with base tokens `< 49152` is a zero-work no-op
    prev_tiles_obj = sl.tiles
    assert sl.extend([0, 42, 49151, 50005]) is False  # 50005 shares tile 50000 // 16 = 3125
    assert sl.tiles is prev_tiles_obj

    # Extending with a new rare token `>= 49152` updates ONLY the tiny tail
    assert sl.extend([200001, 60000]) is True
    ref_tiles2 = build_draft_shortlist_tiles(
        init_toks + [200001, 60000], vocab_size, base_size=base_size, extra_special_ids=specials
    )
    ref_rows2 = shortlist_tiles_to_row_ids(ref_tiles2).astype(mx.int32)
    mx.eval(sl.tiles, sl.row_ids, ref_tiles2, ref_rows2)
    assert np.array_equal(np.asarray(sl.tiles), np.asarray(ref_tiles2))
    assert np.array_equal(np.asarray(sl.row_ids), np.asarray(ref_rows2))


def test_dflash_conf_truncation_and_walk_lattice_slot0_prob(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # walk_lattice populates `slot0_prob` in both greedy and stochastic modes
    p_sharp = walk_lattice([[10, 11]], [[10.0, 0.0]], np.zeros((1, 2, 2)), temperature=0.0)
    p_flat = walk_lattice([[10, 11]], [[1.0, 1.0]], np.zeros((1, 2, 2)), temperature=0.0)
    assert p_sharp.slot0_prob is not None and p_sharp.slot0_prob > 0.99
    assert p_flat.slot0_prob is not None and p_flat.slot0_prob == pytest.approx(0.5, abs=1e-6)

    monkeypatch.setenv("COASTLINE_DFLASH_CONF_TRUNC", "1")
    assert dflash_conf_trunc_enabled() is True

    ctrl_on = DFlashAdaptiveController(first_token=1, enabled=True)
    ctrl_off = DFlashAdaptiveController(first_token=1, enabled=False)
    rad1 = EmpiricalSpecController(
        prior_width_ratios={2: 2.0, 3: 2.1, 4: 2.2, 5: 2.3, 6: 2.4, 7: 2.5, 8: 2.6},
        prior_neural_draft_ratio=0.30,
        neural_prior_accept=0.50,
    )

    # Low slot0_prob + narrow top-2 margin truncates 7 -> <= 4
    t_low = compute_conf_truncated_props(
        7, slot0_prob=0.20, last_top2_margin=0.4, rad1_ctrl=rad1, controller=ctrl_on
    )
    assert 2 <= t_low <= 4

    # High confidence keeps full width
    t_hi = compute_conf_truncated_props(
        7, slot0_prob=0.95, last_top2_margin=8.0, rad1_ctrl=rad1, controller=ctrl_on
    )
    assert t_hi == 7

    # Adaptive controller disabled -> no truncation
    assert (
        compute_conf_truncated_props(
            7, slot0_prob=0.10, last_top2_margin=0.1, rad1_ctrl=rad1, controller=ctrl_off
        )
        == 7
    )

    # Env toggle off -> no truncation
    monkeypatch.setenv("COASTLINE_DFLASH_CONF_TRUNC", "0")
    assert (
        compute_conf_truncated_props(
            7, slot0_prob=0.10, last_top2_margin=0.1, rad1_ctrl=rad1, controller=ctrl_on
        )
        == 7
    )


def test_gap_reorder_buffer_and_dflash_generator_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buf = GapReorderBuffer()
    a = mx.zeros((4,), dtype=mx.float32)
    b = mx.ones((4,), dtype=mx.float32)
    buf.hold(a, b, None)
    assert len(buf) == 2
    assert buf.release() == 2
    assert len(buf) == 0

    # End-to-end tiny-shape greedy parity with GapReorder=1 vs GapReorder=0 + mid-block gen.close()
    vocab = 64
    hidden = 64

    class _TinyCache:
        def __init__(self) -> None:
            self.offset = 0
            self.tokens: List[int] = []
            self.has_snapshot = False

        def rollback(self, keep: int, verify_len: int) -> None:
            trim = verify_len - keep
            if trim > 0:
                self.tokens = self.tokens[:-trim]
                self.offset -= trim
            self.has_snapshot = False

    class _TinyTarget:
        def __init__(self) -> None:
            self.vocab_size = vocab
            rng = np.random.default_rng(919)
            self._emb = mx.array((rng.standard_normal((vocab, hidden)) * 0.2).astype(np.float32))
            self._head = mx.array((rng.standard_normal((vocab, hidden)) * 0.2).astype(np.float32))
            mx.eval(self._emb, self._head)

        def make_cache(self) -> _TinyCache:
            return _TinyCache()

        def embed_tokens(self, ids: mx.array) -> mx.array:
            return self._emb[ids]

        def forward_hidden(
            self,
            ids: mx.array,
            *,
            cache: _TinyCache,
            tap_layers: Optional[Sequence[int]] = None,
            tap_mode: str = "post_next_hc_mix",
            capture_snapshots: bool = False,
        ) -> Tuple[mx.array, Optional[mx.array]]:
            tok_list = [int(x) for x in ids[0].tolist()]
            cache.tokens.extend(tok_list)
            cache.offset += len(tok_list)
            cache.has_snapshot = bool(capture_snapshots)
            h = self._emb[ids]
            # Position-dependent deterministic hidden shift
            pos_idx = mx.arange(cache.offset - len(tok_list), cache.offset, dtype=mx.float32)
            h = h + 0.05 * mx.sin(pos_idx[None, :, None])
            taps = h if tap_layers is not None else None
            return h, taps

        def lm_head(self, h: mx.array) -> mx.array:
            return mx.matmul(h, self._head.T)

    cfg = DFlashConfig(
        hidden_size=hidden,
        vocab_size=vocab,
        num_hidden_layers=1,
        intermediate_size=128,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        sliding_window=32,
        block_size=4,
        target_layer_ids=[0],
        mask_token_id=vocab - 1,
        conv_kernel_size=0,
        selector_rank=32,
        selector_top_k=8,
    )
    rng = np.random.default_rng(77)
    w = {
        "fc.weight": mx.array((rng.standard_normal((hidden, hidden)) * 0.1).astype(np.float32)),
        "hidden_norm.weight": mx.ones((hidden,), dtype=mx.float32),
        "norm.weight": mx.ones((hidden,), dtype=mx.float32),
        "candidate_selector.hidden_projection.weight": mx.array(
            (rng.standard_normal((32, hidden)) * 0.1).astype(np.float32)
        ),
        "candidate_selector.predecessor_codebook": mx.array(
            (rng.standard_normal((vocab, 32)) * 0.1).astype(np.float32)
        ),
        "candidate_selector.successor_codebook": mx.array(
            (rng.standard_normal((vocab, 32)) * 0.1).astype(np.float32)
        ),
        "layers.0.input_layernorm.weight": mx.ones((hidden,), dtype=mx.float32),
        "layers.0.post_attention_layernorm.weight": mx.ones((hidden,), dtype=mx.float32),
        "layers.0.self_attn.q_proj.weight": mx.array(
            (rng.standard_normal((hidden, hidden)) * 0.1).astype(np.float32)
        ),
        "layers.0.self_attn.k_proj.weight": mx.array(
            (rng.standard_normal((hidden, hidden)) * 0.1).astype(np.float32)
        ),
        "layers.0.self_attn.v_proj.weight": mx.array(
            (rng.standard_normal((hidden, hidden)) * 0.1).astype(np.float32)
        ),
        "layers.0.self_attn.o_proj.weight": mx.array(
            (rng.standard_normal((hidden, hidden)) * 0.1).astype(np.float32)
        ),
        "layers.0.self_attn.q_norm.weight": mx.ones((32,), dtype=mx.float32),
        "layers.0.self_attn.k_norm.weight": mx.ones((32,), dtype=mx.float32),
        "layers.0.mlp.gate_proj.weight": mx.array(
            (rng.standard_normal((128, hidden)) * 0.1).astype(np.float32)
        ),
        "layers.0.mlp.up_proj.weight": mx.array(
            (rng.standard_normal((128, hidden)) * 0.1).astype(np.float32)
        ),
        "layers.0.mlp.down_proj.weight": mx.array(
            (rng.standard_normal((hidden, 128)) * 0.1).astype(np.float32)
        ),
    }
    drafter = CoastlineQwen4DFlashDrafter.from_weights(cfg, w, quantize_q8=False)
    mx.eval(drafter.state)
    target = _TinyTarget()
    prompt = [1, 2, 3, 4, 5]

    monkeypatch.setenv("COASTLINE_WORK_INTERVAL", "0")
    monkeypatch.setenv("COASTLINE_CPU_PRERAMP", "0")

    monkeypatch.setenv("COASTLINE_DFLASH_GAP_REORDER", "0")
    assert dflash_gap_reorder_enabled() is False
    st0: Dict[str, Any] = {}
    toks_off = [
        s.token
        for s in speculative_stream_generate_qwen4_dflash(
            target, drafter, prompt, max_tokens=10, temp=0.0, adaptive_l1=False, cache_state_out=st0
        )
    ]

    monkeypatch.setenv("COASTLINE_DFLASH_GAP_REORDER", "1")
    assert dflash_gap_reorder_enabled() is True
    st1: Dict[str, Any] = {}
    toks_on = [
        s.token
        for s in speculative_stream_generate_qwen4_dflash(
            target, drafter, prompt, max_tokens=10, temp=0.0, adaptive_l1=False, cache_state_out=st1
        )
    ]

    assert toks_on == toks_off
    assert st1["cache_offset"] == st0["cache_offset"]
    assert st1["ring_seq_pos"] == st0["ring_seq_pos"]
    assert st1["ingested_gen_tokens"] == st0["ingested_gen_tokens"]
    assert st1["cache"].has_snapshot is False

    # Mid-block gen.close() with GapReorder=1 must rewind eager ring append and commit exact keep count
    class _AlwaysAcceptDrafter:
        def __init__(self, inner: CoastlineQwen4DFlashDrafter, ref_seq: Sequence[int]) -> None:
            self._inner = inner
            self.config = inner.config
            self.tap_mode = inner.tap_mode
            self._ref = list(ref_seq)

        def make_ring(self):
            return self._inner.make_ring()

        def append_context_hidden(self, target_hidden: mx.array, ring: Any, *, lazy: bool = False) -> None:
            self._inner.append_context_hidden(target_hidden, ring, lazy=lazy)

        def propose_block(self, target_model: Any, anchor_tok: int, ring: Any, **kwargs: Any) -> SelectedDraftPath:
            drafts = self._ref[1:4]
            return SelectedDraftPath(
                tokens=list(drafts),
                candidate_ids=[[t] for t in drafts],
                q_rows=[[1.0] for _ in drafts],
                slot0_prob=0.95,
            )

    close_st: Dict[str, Any] = {}
    gen = speculative_stream_generate_qwen4_dflash(
        target,
        _AlwaysAcceptDrafter(drafter, toks_off),  # type: ignore[arg-type]
        prompt,
        max_tokens=10,
        temp=0.0,
        adaptive_l1=False,
        enable_rad1=False,
        cache_state_out=close_st,
    )
    got_early: List[int] = []
    for step in gen:
        got_early.append(step.token)
        if len(got_early) == 3:  # first_tok + draft[0] + draft[1] -> break mid-block!
            break
    gen.close()

    assert got_early == toks_off[:3]
    assert close_st["ingested_gen_tokens"] == toks_off[:2]
    assert close_st["cache_offset"] == len(prompt) + 2
    assert close_st["ring_seq_pos"] == len(prompt) + 2
    assert close_st["cache"].has_snapshot is False


def test_server_wires_cpu_preramp_lifespan(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from coastline_mlx.server import create_app

    monkeypatch.setenv("COASTLINE_CPU_PRERAMP", "0")
    dummy_engine = SimpleNamespace(
        model_id="test-model",
        created_ts=0,
        active_engine=lambda: None,
        close=lambda: None,
    )
    app = create_app(dummy_engine)  # type: ignore[arg-type]
    assert hasattr(app.state, "cpu_preramp")
    pr = app.state.cpu_preramp
    assert isinstance(pr, CPUPreramp)
    with TestClient(app):
        assert pr.stopped is False
    assert pr.stopped is True
    shutdown_shared_cpu_preramp()

