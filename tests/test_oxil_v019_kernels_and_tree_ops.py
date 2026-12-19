"""Unit and bit-exact Metal parity tests for Wave 5 Track A (P0.1, P0.2, P0.3, P2.2).

Covers:
  - P0.1: `_BITONIC_TOPK_SRC` cross-SG WAR race fix (`N=3072, K=256`, 12-iteration stress + overflow ties)
  - P0.2: `logits_tail_pruned` `top_k=0` pure cutoff overflow detection + large `|rmax|` ULP eps
  - P0.3: NaN / non-finite router logits distinct-expert fallback across all 3 MoE router kernels
  - P2.2: G13-safe Metal 3 speculative tree kernels & compaction helpers vs naive per-branch sequential ref:
      * `fused_gdn_prefill_prework_slide4_tree`
      * `fused_gdn_verify_tree_s1` (4.4 KB SRAM register fork slot)
      * `fused_gdn_verify_tree_s3` (<= 16 KB SRAM 3-slot tree verify)
      * `qwen4_gdn_step_or_deferred(..., tree_meta=...)` & `qwen4_gdn_rollback_layer(..., commit_indices=...)`
      * `fused_qknorm_rope_multi(..., depths=...)`
      * `qwen4_direct_vector_sdpa(..., tree_mask=...)`
      * `qwen4_qsa_dense_gqa8_attention(..., tree_mask=...)`
      * `qwen4_qsa_compact_kv_rows`
      * `tq4_qsa_attention(..., tree_mask=...)`, `TQ4KVCache.quantized_sdpa(..., tree_mask=...)`,
        & `TQ4KVCache.compact_commit`
      * `fused_ple_conv_tree` & `reconstruct_ple_conv_state_tree`
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from coastline_mlx.kernels.fused import fused_qknorm_rope_multi
from coastline_mlx.kernels.gdn_prefill_opt import (
    fused_gdn_commit_4row,
    fused_gdn_prefill_prework_slide4,
    fused_gdn_prefill_prework_slide4_tree,
    fused_gdn_verify_4row,
    fused_gdn_verify_tree_s1,
    fused_gdn_verify_tree_s3,
)
from coastline_mlx.kernels.parallel_argmax import logits_tail_pruned
from coastline_mlx.qwen4.fused import (
    flush_qwen4_gdn_layer,
    qwen4_gdn_rollback_layer,
    qwen4_gdn_step_or_deferred,
)
from coastline_mlx.qwen4.gemv import fused_moe_router_topk8
from coastline_mlx.qwen4.moe_opt_kernels import (
    qwen4_moe_prefill_softmax_topk,
    qwen4_moe_smallb_route_and_bucket,
)
from coastline_mlx.qwen4.ple_kernels import (
    fused_ple_conv_all_t,
    fused_ple_conv_tree,
    reconstruct_ple_conv_state_tree,
)
from coastline_mlx.qwen4.qsa_kernels import (
    _get_bitonic_topk_kernel,
    _get_i32_params,
    qwen4_direct_vector_sdpa,
    qwen4_qsa_compact_kv_rows,
    qwen4_qsa_dense_gqa8_attention,
)
from coastline_mlx.qwen4.tq4 import TQ4KVCache, tq4_qsa_attention


# ==============================================================================
# Tree Topology Metadata & Sequential Reference Helpers
# ==============================================================================


def _build_tree_meta(parents: Sequence[int]) -> Dict[str, object]:
    """Exact Python mirror of `oxil`'s `build_qwen4_tree_meta` fork-slot & ancestor-mask builder."""
    p_list = [int(p) for p in parents]
    L = len(p_list)
    assert 1 <= L <= 16 and p_list[0] == -1
    depths = [0] * L
    masks = [0] * L
    rem_ch = [0] * L
    load_slots = [-1] * L
    save_slots = [-1] * L
    slot_of = [-1] * L
    slot_busy = [False] * 4
    is_tree = False

    masks[0] = 1
    for i in range(1, L):
        pu = p_list[i]
        assert 0 <= pu < i
        if pu != i - 1:
            is_tree = True
        depths[i] = depths[pu] + 1
        masks[i] = masks[pu] | (1 << i)
        rem_ch[pu] += 1

    max_fork_slots = 0
    for i in range(L):
        if i > 0:
            pu = p_list[i]
            if pu != i - 1:
                assert slot_of[pu] >= 0
                load_slots[i] = slot_of[pu]
            rem_ch[pu] -= 1
            if rem_ch[pu] == 0 and slot_of[pu] >= 0:
                slot_busy[slot_of[pu]] = False
                slot_of[pu] = -1
        need_save = (rem_ch[i] >= 2) or (
            rem_ch[i] == 1 and (i + 1 >= L or p_list[i + 1] != i)
        )
        if need_save:
            chosen = next(s for s in range(4) if not slot_busy[s])
            slot_busy[chosen] = True
            slot_of[i] = chosen
            save_slots[i] = chosen
            max_fork_slots = max(max_fork_slots, chosen + 1)

    paths: List[List[int]] = []
    for i in range(L):
        path = []
        cur = i
        while cur >= 0:
            path.append(cur)
            cur = p_list[cur]
        path.reverse()
        paths.append(path)

    return {
        "parents": p_list,
        "depths": depths,
        "tree_mask": masks,
        "load_slots": load_slots,
        "save_slots": save_slots,
        "max_fork_slots": max_fork_slots,
        "is_tree": is_tree,
        "paths": paths,
    }


def _leaf_paths(parents: Sequence[int]) -> List[List[int]]:
    """Return root-to-leaf index lists covering every node in `parents`."""
    meta = _build_tree_meta(parents)
    parent_set = set(p for p in parents if p >= 0)
    leaves = [i for i in range(len(parents)) if i not in parent_set]
    paths: List[List[int]] = meta["paths"]  # type: ignore[assignment]
    return [paths[lf] for lf in leaves]


class _DummyGDNLayerCache:
    """Minimal GDN layer cache duck-type for `qwen4_gdn_step_or_deferred` / `qwen4_gdn_rollback_layer`."""

    def __init__(self, ssm_state: Optional[mx.array] = None) -> None:
        self._slots: List[Optional[mx.array]] = [None, ssm_state]
        self._pending_replay: Optional[Tuple[mx.array, mx.array, mx.array, mx.array]] = None

    def __getitem__(self, idx: int) -> Optional[mx.array]:
        return self._slots[idx]

    def __setitem__(self, idx: int, val: Optional[mx.array]) -> None:
        self._slots[idx] = val


# ==============================================================================
# P0.1: `_BITONIC_TOPK_SRC` Cross-SG WAR Data Race Stress Test
# ==============================================================================


def _ref_bitonic_topk_ascending(scores_np: np.ndarray, k_sel: int) -> np.ndarray:
    """Exact reference matching `_BITONIC_TOPK_SRC`: higher score wins, higher index breaks ties, sorted asc."""
    rows, n_items = scores_np.shape
    out = np.full((rows, k_sel), -1, dtype=np.int32)
    for r in range(rows):
        row = scores_np[r]
        # Higher float value wins; ties broken by higher index (`ej > my_e` in kernel).
        order = sorted(range(n_items), key=lambda i: (float(row[i]), i), reverse=True)
        picked = sorted(order[:k_sel])
        out[r, : len(picked)] = picked
    return out


def test_p0_1_bitonic_topk_war_race_stress() -> None:
    """12-iteration stress test of `_BITONIC_TOPK_SRC` (`N=3072, K=256`) covering 2-pass SRAM & 3-pass overflow."""
    kernel = _get_bitonic_topk_kernel()
    n_items = 3072
    k_sel = 256
    comp = 4
    rows = 4
    offset = n_items * comp  # all n_items blocks strictly active

    for it in range(12):
        rng = np.random.default_rng(19000 + it)
        scores_np = rng.uniform(0.0, 4.0, size=(rows, n_items)).astype(np.float32)
        # Row 1: dense near-threshold values sharing top 11 bits (stresses 2-pass in-SRAM radix refinement).
        scores_np[1, :600] = 2.0 + rng.uniform(0.0, 1e-3, size=600).astype(np.float32)
        # Row 2: >1024 items tied at exact 0.0 (stresses 3-pass global overflow path).
        scores_np[2, :2800] = 0.0
        scores_np[2, 2800:2900] = rng.uniform(0.1, 2.0, size=100).astype(np.float32)
        # Row 3: >1500 items clustered inside the same top-11-bit bin with distinct low bits (3-pass overflow).
        scores_np[3, :1500] = 1.5 + rng.uniform(0.0, 1e-4, size=1500).astype(np.float32)
        scores_np[3, 1500:] = rng.uniform(0.0, 1.0, size=n_items - 1500).astype(np.float32)

        scores_mx = mx.array(scores_np[None, :, :], dtype=mx.float32)
        got = kernel(
            inputs=[scores_mx, _get_i32_params(k_sel, offset, comp, rows)],
            output_shapes=[(1, rows, k_sel)],
            output_dtypes=[mx.int32],
            grid=(512, rows, 1),
            threadgroup=(512, 1, 1),
        )[0]
        mx.eval(got)
        got_np = np.asarray(got[0], dtype=np.int32)
        ref_np = _ref_bitonic_topk_ascending(scores_np, k_sel)
        assert np.array_equal(got_np, ref_np), (
            f"Bitonic top-k mismatch at iter={it}: "
            f"first differing rows={[r for r in range(rows) if not np.array_equal(got_np[r], ref_np[r])]}"
        )


# ==============================================================================
# P0.2: `logits_tail_pruned` Pure `top_k=0` Overflow & Large `|rmax|` ULP Eps
# ==============================================================================


def test_p0_2_logits_tail_pruned_topk0_overflow_and_large_rmax_ulp() -> None:
    """Verify `eff_k == 0` never silently truncates across bins and large `|rmax|` scales `eps` safely."""
    vocab = 4096
    max_cands = 128

    # A. Multi-bin overflow under `top_k=0` (`eff_k=0`):
    #    Bin 0 has 60 tokens (< max_cands=128), bin 1 has 120 tokens -> total 180 > 128.
    #    Old code tightened threshold to bin 0 and silently truncated (overflow=False, cnt=60)!
    row_a = np.full((1, vocab), -50.0, dtype=np.float32)
    row_a[0, :60] = 10.0  # bin 0
    row_a[0, 60:180] = 9.5  # bin 1..2 (well within cutoff = 14.0 * 1.0 = 14.0)
    _, _, cnts_a, ovf_a = logits_tail_pruned(
        mx.array(row_a, dtype=mx.float32), top_k=0, temp=1.0, max_cands=max_cands
    )
    mx.eval(cnts_a, ovf_a)
    assert bool(ovf_a.item()) is True
    assert int(cnts_a[0].item()) > max_cands

    # Verify CPU fallback agrees on multi-bin overflow
    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        _, _, cnts_cpu, ovf_cpu = logits_tail_pruned(
            mx.array(row_a, dtype=mx.float32), top_k=0, temp=1.0, max_cands=max_cands
        )
        mx.eval(cnts_cpu, ovf_cpu)
    finally:
        mx.set_default_device(prev_dev)
    assert bool(ovf_cpu.item()) is True
    assert int(cnts_cpu[0].item()) > max_cands

    # B. Non-overflowing `top_k=0` with exact <= max_cands within cutoff gathers ALL of them cleanly.
    row_ok = np.full((1, vocab), -50.0, dtype=np.float32)
    row_ok[0, :40] = 10.0
    row_ok[0, 40:100] = 5.0  # within 14.0 cutoff, total = 100 <= 128
    ids_ok, _, cnts_ok, ovf_ok = logits_tail_pruned(
        mx.array(row_ok, dtype=mx.float32), top_k=0, temp=1.0, max_cands=max_cands
    )
    mx.eval(ids_ok, cnts_ok, ovf_ok)
    assert bool(ovf_ok.item()) is False
    assert int(cnts_ok[0].item()) == 100
    assert set(ids_ok[0].tolist()[:100]) == set(range(100))

    # C. Large `|rmax|` ULP precision test (`rmax = 1e5`, where 1e-4 < 1 ULP of FP32 `1e5`!).
    #    Places 16 top tokens right at the bin-0/bin-1 boundary (`rmax - bw`) to verify scaled `eps`.
    temp = 1.0
    cutoff = 14.0 * temp
    bw = cutoff / 64.0
    for rmax_val in (1e5, -1e5):
        row_big = np.full((1, vocab), np.float32(rmax_val - 100.0), dtype=np.float32)
        row_big[0, 0] = np.float32(rmax_val)
        for j in range(1, 16):
            row_big[0, j] = np.float32(rmax_val - bw)
        ids_b, _, cnts_b, ovf_b = logits_tail_pruned(
            mx.array(row_big, dtype=mx.float32), top_k=16, temp=temp, max_cands=256
        )
        mx.eval(ids_b, cnts_b, ovf_b)
        assert bool(ovf_b.item()) is False
        cnt_b = int(cnts_b[0].item())
        assert cnt_b >= 16
        gathered = set(ids_b[0].tolist()[:cnt_b])
        assert set(range(16)).issubset(gathered), f"Missing top-16 at rmax={rmax_val}"


# ==============================================================================
# P0.3: NaN / Non-Finite Router Fallback Across All 3 MoE Router Kernels
# ==============================================================================


def test_p0_3_moe_router_nan_distinct_experts_all_3_kernels() -> None:
    """All 3 MoE router kernels must emit strictly distinct expert IDs & finite weights on NaN/Inf logits."""
    rng = np.random.default_rng(2029)

    # Construct 4 test rows: [0] normal, [1] all-NaN, [2] single-NaN poison, [3] +Inf/-Inf
    logits_np = rng.normal(0.0, 1.0, size=(4, 256)).astype(np.float32)
    logits_np[1, :] = np.nan
    logits_np[2, 137] = np.nan
    logits_np[3, 5] = np.inf
    logits_np[3, 99] = -np.inf
    logits_mx = mx.array(logits_np, dtype=mx.float32)

    # 1. `qwen4_moe_prefill_softmax_topk` (top_k=8 and top_k=4)
    for top_k in (8, 4):
        top_idx, top_val = qwen4_moe_prefill_softmax_topk(logits_mx, top_k=top_k, norm_topk_prob=True)
        mx.eval(top_idx, top_val)
        idx_np = np.asarray(top_idx, dtype=np.int32)
        val_np = np.asarray(top_val, dtype=np.float32)
        assert np.all(np.isfinite(val_np))
        for r in range(4):
            row_ids = idx_np[r].tolist()
            assert len(set(row_ids)) == top_k, f"prefill duplicate experts on row {r}: {row_ids}"
            assert all(0 <= e < 256 for e in row_ids)
        # Bad rows [1, 2, 3] must pick 0..top_k-1 with weight 0.0
        for r in (1, 2, 3):
            assert idx_np[r].tolist() == list(range(top_k))
            assert np.all(val_np[r] == 0.0)
        # Normal row [0] sums to 1.0
        assert float(np.sum(val_np[0])) == pytest.approx(1.0, abs=1e-5)

    # 2. `qwen4_moe_smallb_route_and_bucket`
    top_val_sb, n_active, slot_e, slot_off, slot_cnt, sorted_tok, tok_row_map = (
        qwen4_moe_smallb_route_and_bucket(logits_mx, norm_topk_prob=True)
    )
    mx.eval(top_val_sb, n_active, slot_e, slot_off, slot_cnt, sorted_tok, tok_row_map)
    tv_np = np.asarray(top_val_sb, dtype=np.float32)
    assert np.all(np.isfinite(tv_np))
    assert np.all(tv_np[1:] == 0.0)
    assert float(np.sum(tv_np[0])) == pytest.approx(1.0, abs=1e-5)

    n_act = int(n_active[0].item())
    se_np = np.asarray(slot_e, dtype=np.int32)[:n_act]
    so_np = np.asarray(slot_off, dtype=np.int32)[:n_act]
    sc_np = np.asarray(slot_cnt, dtype=np.int32)[:n_act]
    st_np = np.asarray(sorted_tok, dtype=np.int32)
    # Reconstruct the 8 experts assigned to each token from buckets
    tok_experts: List[List[int]] = [[] for _ in range(4)]
    for s in range(n_act):
        e = int(se_np[s])
        off = int(so_np[s])
        cnt = int(sc_np[s])
        for k in range(cnt):
            tok_experts[int(st_np[off + k])].append(e)
    for r in range(4):
        assert len(tok_experts[r]) == 8
        assert len(set(tok_experts[r])) == 8, f"smallb duplicate experts on row {r}: {tok_experts[r]}"
    for r in (1, 2, 3):
        assert sorted(tok_experts[r]) == list(range(8))

    # 3. `fused_moe_router_topk8` (B=1 router GEMV + softmax + top-8)
    x_nan = mx.full((1, 2048), float("nan"), dtype=mx.bfloat16)
    w_ok = mx.array(rng.normal(0.0, 0.05, size=(256, 2048)).astype(np.float32)).astype(mx.bfloat16)
    e_ids, e_wts = fused_moe_router_topk8(x_nan, w_ok)
    mx.eval(e_ids, e_wts)
    ids_list = e_ids.tolist()
    wts_np = np.asarray(e_wts, dtype=np.float32)
    assert ids_list == list(range(8)), f"fused_moe_router_topk8 bad fallback IDs: {ids_list}"
    assert np.all(np.isfinite(wts_np)) and np.all(wts_np == 0.0)


# ==============================================================================
# P2.2: GDN Tree Prework, Verify (`s1` & `s3`), Dispatch & Rollback Parity
# ==============================================================================


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("fp32_silu", [True, False])
@pytest.mark.parametrize(
    "parents",
    [
        [-1, 0, 1, 2, 1, 4, 5, 6],                          # L=8, 1 fork
        [-1, 0, 1, 2, 3, 2, 5, 6, 1, 8, 9, 0, 11, 12],      # L=14, 3 nested forks
    ],
)
def test_p2_2_gdn_prefill_prework_slide4_tree_parity(
    dtype: mx.Dtype,
    fp32_silu: bool,
    parents: List[int],
) -> None:
    """Bit-exact Metal parity of `fused_gdn_prefill_prework_slide4_tree` vs sequential per-branch prework."""
    rng = np.random.default_rng(3101 + len(parents))
    L = len(parents)
    hk, hv, d = 16, 32, 128
    C = (2 * hk + hv) * d

    qkv = mx.array(rng.normal(0.0, 0.5, size=(1, L, C)).astype(np.float32)).astype(dtype)
    conv_state = mx.array(rng.normal(0.0, 0.5, size=(1, 3, C)).astype(np.float32)).astype(dtype)
    conv_w = mx.array(rng.normal(0.0, 0.25, size=(C, 4)).astype(np.float32)).astype(dtype)
    a = mx.array(rng.normal(0.0, 0.5, size=(1, L, hv)).astype(np.float32)).astype(dtype)
    b = mx.array(rng.normal(0.0, 0.5, size=(1, L, hv)).astype(np.float32)).astype(dtype)
    A_log = mx.array(rng.normal(-1.0, 0.3, size=(hv,)).astype(np.float32), dtype=mx.float32)
    dt_bias = mx.array(rng.normal(0.0, 0.2, size=(hv,)).astype(np.float32), dtype=mx.float32)

    q_t, k_t, v_t, g_t, b_t = fused_gdn_prefill_prework_slide4_tree(
        qkv, conv_state, conv_w, a, b, A_log, dt_bias, mx.array(parents, dtype=mx.int32),
        num_k_heads=hk, num_v_heads=hv, head_k_dim=d, head_v_dim=d, fp32_silu=fp32_silu,
    )
    mx.eval(q_t, k_t, v_t, g_t, b_t)

    tol = 0.0 if dtype in (mx.bfloat16, mx.float16) else 1e-6
    for path in _leaf_paths(parents):
        idx = mx.array(path, dtype=mx.int32)
        q_r, k_r, v_r, g_r, b_r, _ = fused_gdn_prefill_prework_slide4(
            mx.take(qkv, idx, axis=1),
            conv_state,
            conv_w,
            mx.take(a, idx, axis=1),
            mx.take(b, idx, axis=1),
            A_log,
            dt_bias,
            num_k_heads=hk,
            num_v_heads=hv,
            head_k_dim=d,
            head_v_dim=d,
            fp32_silu=fp32_silu,
            write_conv_state=False,
        )
        mx.eval(q_r, k_r, v_r, g_r, b_r)
        for pos, node in enumerate(path):
            assert np.max(np.abs(np.asarray(q_t[0, node].astype(mx.float32)) - np.asarray(q_r[0, pos].astype(mx.float32)))) <= tol
            assert np.max(np.abs(np.asarray(k_t[0, node].astype(mx.float32)) - np.asarray(k_r[0, pos].astype(mx.float32)))) <= tol
            assert np.max(np.abs(np.asarray(v_t[0, node].astype(mx.float32)) - np.asarray(v_r[0, pos].astype(mx.float32)))) <= tol
            assert np.max(np.abs(np.asarray(g_t[0, node]) - np.asarray(g_r[0, pos]))) <= 1e-6
            assert np.max(np.abs(np.asarray(b_t[0, node]) - np.asarray(b_r[0, pos]))) <= 1e-6


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("has_state", [True, False])
@pytest.mark.parametrize("write_state", [False, True])
@pytest.mark.parametrize(
    "parents,mode",
    [
        ([-1, 0, 1, 2, 1, 4, 5, 6], "s1"),                        # L=8, max_fork_slots=1
        ([-1, 0, 1, 2, 3, 4, 2, 6, 7, 8, 9, 10], "s1"),           # L=12 (>8 chunked), max_fork_slots=1
        ([-1, 0, 1, 2, 2, 1, 0, 6], "s3"),                        # L=8 (10.5 KB), max_fork_slots=3
        ([-1, 0, 1, 2, 3, 2, 5, 6, 1, 8, 9, 0, 11, 12], "s3"),    # L=14 (14.9 KB / FP32 direct), max_fork_slots=3
    ],
)
def test_p2_2_gdn_verify_tree_s1_and_s3_parity(
    dtype: mx.Dtype,
    has_state: bool,
    write_state: bool,
    parents: List[int],
    mode: str,
) -> None:
    """Bit-exact Metal parity of `fused_gdn_verify_tree_s1` & `fused_gdn_verify_tree_s3` vs linear verify."""
    rng = np.random.default_rng(4201 + len(parents) + (100 if mode == "s3" else 0))
    meta = _build_tree_meta(parents)
    L = len(parents)
    hk, hv, d = 16, 32, 128

    q = mx.array(rng.normal(0.0, 0.25, size=(1, L, hk, d)).astype(np.float32)).astype(dtype)
    k = mx.array(rng.normal(0.0, 0.25, size=(1, L, hk, d)).astype(np.float32)).astype(dtype)
    v = mx.array(rng.normal(0.0, 0.5, size=(1, L, hv, d)).astype(np.float32)).astype(dtype)
    g = mx.array(rng.uniform(0.7, 0.99, size=(1, L, hv)).astype(np.float32), dtype=mx.float32)
    beta = mx.array(rng.uniform(0.05, 0.4, size=(1, L, hv)).astype(np.float32), dtype=mx.float32)
    state_in = (
        mx.array(rng.normal(0.0, 0.2, size=(1, hv, d, d)).astype(np.float32), dtype=mx.float32)
        if has_state
        else None
    )

    ls_mx = mx.array(meta["load_slots"], dtype=mx.int32)
    ss_mx = mx.array(meta["save_slots"], dtype=mx.int32)
    fn = fused_gdn_verify_tree_s1 if mode == "s1" else fused_gdn_verify_tree_s3
    y_tree, st_tree = fn(q, k, v, g, beta, state_in, ls_mx, ss_mx, write_state=write_state)
    if write_state:
        assert st_tree is not None
        mx.eval(y_tree, st_tree)
    else:
        assert st_tree is None
        mx.eval(y_tree)

    y_tree_f = np.asarray(y_tree.astype(mx.float32), dtype=np.float32)
    paths = _leaf_paths(parents)
    for path in paths:
        idx = mx.array(path, dtype=mx.int32)
        y_ref, st_ref = fused_gdn_verify_4row(
            mx.take(q, idx, axis=1),
            mx.take(k, idx, axis=1),
            mx.take(v, idx, axis=1),
            mx.take(g, idx, axis=1),
            mx.take(beta, idx, axis=1),
            state_in,
            write_state=write_state,
        )
        mx.eval(y_ref)
        y_ref_f = np.asarray(y_ref.astype(mx.float32), dtype=np.float32)
        for pos, node in enumerate(path):
            diff = float(np.max(np.abs(y_tree_f[0, node] - y_ref_f[0, pos])))
            assert diff == 0.0, f"mode={mode} dtype={dtype} node={node} diff={diff}"
        if write_state and path[-1] == L - 1:
            assert st_tree is not None and st_ref is not None
            mx.eval(st_ref)
            assert np.max(np.abs(np.asarray(st_tree) - np.asarray(st_ref))) == 0.0


@pytest.mark.parametrize("with_pending", [False, True])
@pytest.mark.parametrize(
    "parents,commit_path",
    [
        ([-1, 0, 1, 2, 1, 4, 5, 6], [0, 1, 4, 5]),                   # s1 tree, alt branch commit
        ([-1, 0, 1, 2, 3, 2, 5, 6, 1, 8, 9, 0, 11, 12], [0, 1, 8, 9, 10]),  # s3 tree, mid branch commit
    ],
)
def test_p2_2_gdn_step_or_deferred_tree_and_rollback_commit_indices(
    with_pending: bool,
    parents: List[int],
    commit_path: List[int],
) -> None:
    """Verify `qwen4_gdn_step_or_deferred(tree_meta=...)` (with pending flush) and `qwen4_gdn_rollback_layer(commit_indices=...)`."""
    rng = np.random.default_rng(5301 + len(parents) + (10 if with_pending else 0))
    meta = _build_tree_meta(parents)
    L = len(parents)
    hk, hv, d = 16, 32, 128

    base_state = mx.array(rng.normal(0.0, 0.2, size=(1, hv, d, d)).astype(np.float32), dtype=mx.float32)
    layer_cache = _DummyGDNLayerCache(base_state)

    if with_pending:
        kp = mx.array(rng.normal(0.0, 0.25, size=(1, 2, hk, d)).astype(np.float32)).astype(mx.bfloat16)
        vp = mx.array(rng.normal(0.0, 0.5, size=(1, 2, hv, d)).astype(np.float32)).astype(mx.bfloat16)
        gp = mx.array(rng.uniform(0.75, 0.98, size=(1, 2, hv)).astype(np.float32), dtype=mx.float32)
        bp = mx.array(rng.uniform(0.05, 0.35, size=(1, 2, hv)).astype(np.float32), dtype=mx.float32)
        layer_cache._pending_replay = (kp, vp, gp, bp)
        expected_pre_tree_state = fused_gdn_commit_4row(kp, vp, gp, bp, state_in=base_state)
    else:
        expected_pre_tree_state = base_state

    q = mx.array(rng.normal(0.0, 0.25, size=(1, L, hk, d)).astype(np.float32)).astype(mx.bfloat16)
    k = mx.array(rng.normal(0.0, 0.25, size=(1, L, hk, d)).astype(np.float32)).astype(mx.bfloat16)
    v = mx.array(rng.normal(0.0, 0.5, size=(1, L, hv, d)).astype(np.float32)).astype(mx.bfloat16)
    g = mx.array(rng.uniform(0.75, 0.98, size=(1, L, hv)).astype(np.float32), dtype=mx.float32)
    beta = mx.array(rng.uniform(0.05, 0.35, size=(1, L, hv)).astype(np.float32), dtype=mx.float32)

    out, new_state, pre_ssm, pending_prefix = qwen4_gdn_step_or_deferred(
        q, k, v, g, beta, layer_cache, write_state=False, tree_meta=meta
    )
    assert new_state is None
    assert pending_prefix is None
    mx.eval(out, pre_ssm, expected_pre_tree_state)
    assert np.max(np.abs(np.asarray(pre_ssm) - np.asarray(expected_pre_tree_state))) == 0.0

    # Roll back along arbitrary ascending `commit_path` and flush to materialize committed SSM state.
    snap = {
        "pre_ssm": pre_ssm,
        "pending_prefix": pending_prefix,
        "replay_args": (k, v, g, beta),
        "state_written": False,
    }
    qwen4_gdn_rollback_layer(
        layer_cache, snap, keep=len(commit_path), verify_len=L, commit_indices=commit_path
    )
    flush_qwen4_gdn_layer(layer_cache)
    committed_ssm = layer_cache[1]
    assert committed_ssm is not None
    mx.eval(committed_ssm)

    idx = mx.array(commit_path, dtype=mx.int32)
    y_ref, st_ref = fused_gdn_verify_4row(
        mx.take(q, idx, axis=1),
        mx.take(k, idx, axis=1),
        mx.take(v, idx, axis=1),
        mx.take(g, idx, axis=1),
        mx.take(beta, idx, axis=1),
        expected_pre_tree_state,
        write_state=True,
    )
    assert st_ref is not None
    mx.eval(y_ref, st_ref)
    for pos, node in enumerate(commit_path):
        assert np.max(np.abs(np.asarray(out[0, node].astype(mx.float32)) - np.asarray(y_ref[0, pos].astype(mx.float32)))) == 0.0
    assert np.max(np.abs(np.asarray(committed_ssm) - np.asarray(st_ref))) == 0.0


# ==============================================================================
# P2.2: `fused_qknorm_rope_multi(depths=...)` Parity
# ==============================================================================


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("rotary_dim", [64, 32])
def test_p2_2_fused_qknorm_rope_multi_depths_parity(dtype: mx.Dtype, rotary_dim: int) -> None:
    """`fused_qknorm_rope_multi(depths=...)` matches per-token RoPE at `offset + depths[tok]` bit-for-bit."""
    rng = np.random.default_rng(6401 + rotary_dim)
    parents = [-1, 0, 1, 2, 1, 4, 5, 0, 7, 8]
    meta = _build_tree_meta(parents)
    depths_list: List[int] = meta["depths"]  # type: ignore[assignment]
    L = len(parents)
    hq, hkv, d = 16, 2, 256
    offset = 517

    q_and_gate = mx.array(rng.normal(0.0, 0.6, size=(1, L, hq * 2 * d)).astype(np.float32)).astype(dtype)
    k_in = mx.array(rng.normal(0.0, 0.6, size=(1, L, hkv * d)).astype(np.float32)).astype(dtype)
    qw = mx.array(1.0 + rng.normal(0.0, 0.1, size=(d,)).astype(np.float32), dtype=mx.float32)
    kw = mx.array(1.0 + rng.normal(0.0, 0.1, size=(d,)).astype(np.float32), dtype=mx.float32)

    q_tree, k_tree, g_tree = fused_qknorm_rope_multi(
        q_and_gate,
        k_in,
        qw,
        kw,
        eps=1e-6,
        offset=offset,
        rope_theta=10_000_000.0,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=d,
        rotary_dim=rotary_dim,
        depths=mx.array(depths_list, dtype=mx.int32),
    )
    mx.eval(q_tree, k_tree, g_tree)

    for tok in range(L):
        q_s, k_s, g_s = fused_qknorm_rope_multi(
            q_and_gate[:, tok : tok + 1, :],
            k_in[:, tok : tok + 1, :],
            qw,
            kw,
            eps=1e-6,
            offset=offset + depths_list[tok],
            rope_theta=10_000_000.0,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=d,
            rotary_dim=rotary_dim,
            depths=None,
        )
        mx.eval(q_s, k_s, g_s)
        assert np.array_equal(
            np.asarray(q_tree[:, :, tok : tok + 1, :].astype(mx.float32)),
            np.asarray(q_s.astype(mx.float32)),
        )
        assert np.array_equal(
            np.asarray(k_tree[:, :, tok : tok + 1, :].astype(mx.float32)),
            np.asarray(k_s.astype(mx.float32)),
        )
        assert np.array_equal(
            np.asarray(g_tree[:, tok : tok + 1, :].astype(mx.float32)),
            np.asarray(g_s.astype(mx.float32)),
        )


# ==============================================================================
# P2.2: `qwen4_direct_vector_sdpa`, `qwen4_qsa_dense_gqa8_attention`, & KV Compaction
# ==============================================================================


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
@pytest.mark.parametrize("with_gate", [False, True])
@pytest.mark.parametrize("past_len", [0, 37])
def test_p2_2_direct_vector_sdpa_and_dense_gqa8_tree_mask_parity(
    dtype: mx.Dtype,
    with_gate: bool,
    past_len: int,
) -> None:
    """Tree-masked `qwen4_direct_vector_sdpa` & `qwen4_qsa_dense_gqa8_attention` match sequential per-branch SDPA."""
    rng = np.random.default_rng(7501 + past_len + (50 if with_gate else 0))
    parents = [-1, 0, 1, 2, 1, 4, 5, 0, 7, 8]  # L=10, 3 branches
    meta = _build_tree_meta(parents)
    L = len(parents)
    hq, hkv, d = 16, 2, 256
    cap = past_len + L + 8
    scale = 1.0 / math.sqrt(float(d))

    q = mx.array(rng.normal(0.0, 0.5, size=(1, hq, L, d)).astype(np.float32)).astype(dtype)
    k = mx.array(rng.normal(0.0, 0.5, size=(1, hkv, cap, d)).astype(np.float32)).astype(dtype)
    v = mx.array(rng.normal(0.0, 0.5, size=(1, hkv, cap, d)).astype(np.float32)).astype(dtype)
    gate = (
        mx.array(rng.normal(0.0, 1.0, size=(1, L, hq * d)).astype(np.float32)).astype(dtype)
        if with_gate
        else None
    )
    tm = mx.array(meta["tree_mask"], dtype=mx.uint32)

    out_vec = qwen4_direct_vector_sdpa(q, k, v, past_len, scale, gate=gate, tree_mask=tm)
    out_gqa8 = qwen4_qsa_dense_gqa8_attention(q, k, v, past_len, scale, gate=gate, tree_mask=tm)
    out_gqa8_sp4 = qwen4_qsa_dense_gqa8_attention(
        q, k, v, past_len, scale, gate=gate, splits=4, tree_mask=tm
    )
    mx.eval(out_vec, out_gqa8, out_gqa8_sp4)

    tol = 2e-2 if dtype == mx.bfloat16 else 2e-4
    for path in _leaf_paths(parents):
        idx = mx.array(path, dtype=mx.int32)
        q_b = mx.take(q, idx, axis=2)
        k_past = k[:, :, :past_len, :]
        v_past = v[:, :, :past_len, :]
        k_br = mx.take(k[:, :, past_len : past_len + L, :], idx, axis=2)
        v_br = mx.take(v[:, :, past_len : past_len + L, :], idx, axis=2)
        k_seq = mx.concatenate([k_past, k_br], axis=2)
        v_seq = mx.concatenate([v_past, v_br], axis=2)
        g_b = mx.take(gate, idx, axis=1) if gate is not None else None

        ref = qwen4_qsa_dense_gqa8_attention(
            q_b, k_seq, v_seq, past_len, scale, gate=g_b, splits=1, tree_mask=None
        )
        mx.eval(ref)
        for pos, node in enumerate(path):
            if with_gate:
                v_got = np.asarray(out_vec[0, node].astype(mx.float32))
                g_got = np.asarray(out_gqa8[0, node].astype(mx.float32))
                s_got = np.asarray(out_gqa8_sp4[0, node].astype(mx.float32))
                r_val = np.asarray(ref[0, pos].astype(mx.float32))
            else:
                v_got = np.asarray(out_vec[0, :, node, :].astype(mx.float32))
                g_got = np.asarray(out_gqa8[0, :, node, :].astype(mx.float32))
                s_got = np.asarray(out_gqa8_sp4[0, :, node, :].astype(mx.float32))
                r_val = np.asarray(ref[0, :, pos, :].astype(mx.float32))
            assert np.max(np.abs(v_got - r_val)) < tol
            assert np.max(np.abs(g_got - r_val)) < tol
            assert np.max(np.abs(s_got - r_val)) < tol

    # Also verify sparse QSA (`top_blocks`) + `tree_mask` when `past_len >= 16`
    if past_len >= 16:
        n_past_blks = past_len // 4
        tb_list = [0, 2, n_past_blks - 1]
        tb = mx.array([tb_list] * L, dtype=mx.int32)
        out_sp = qwen4_qsa_dense_gqa8_attention(
            q, k, v, past_len, scale, top_blocks=tb, compress_ratio=4, gate=gate, splits=1, tree_mask=tm
        )
        mx.eval(out_sp)
        for path in _leaf_paths(parents):
            idx = mx.array(path, dtype=mx.int32)
            q_b = mx.take(q, idx, axis=2)
            k_seq = mx.concatenate([k[:, :, :past_len, :], mx.take(k[:, :, past_len : past_len + L, :], idx, axis=2)], axis=2)
            v_seq = mx.concatenate([v[:, :, :past_len, :], mx.take(v[:, :, past_len : past_len + L, :], idx, axis=2)], axis=2)
            # In sequential branch, active blocks include selected past blocks + any new complete blocks formed in branch
            blks_br = sorted(set(tb_list + list(range(n_past_blks, (past_len + len(path)) // 4))))
            tb_b = mx.array([blks_br] * len(path), dtype=mx.int32)
            g_b = mx.take(gate, idx, axis=1) if gate is not None else None
            ref_sp = qwen4_qsa_dense_gqa8_attention(
                q_b, k_seq, v_seq, past_len, scale, top_blocks=tb_b, compress_ratio=4, gate=g_b, splits=1
            )
            mx.eval(ref_sp)
            for pos, node in enumerate(path):
                got_v = np.asarray((out_sp[0, node] if with_gate else out_sp[0, :, node, :]).astype(mx.float32))
                ref_v = np.asarray((ref_sp[0, pos] if with_gate else ref_sp[0, :, pos, :]).astype(mx.float32))
                assert np.max(np.abs(got_v - ref_v)) < tol


def test_p2_2_qwen4_qsa_compact_kv_rows() -> None:
    """`qwen4_qsa_compact_kv_rows` compacts arbitrary ascending paths and fast-no-ops on identity prefix."""
    rng = np.random.default_rng(7711)
    past_len = 12
    verify_len = 8
    cap = 32
    k_orig = mx.array(rng.normal(0.0, 1.0, size=(1, 2, cap, 256)).astype(np.float32)).astype(mx.bfloat16)
    v_orig = mx.array(rng.normal(0.0, 1.0, size=(1, 2, cap, 256)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(k_orig, v_orig)

    # Identity prefix fast no-op
    k_id, v_id = qwen4_qsa_compact_kv_rows(k_orig, v_orig, past_len, [0, 1, 2])
    assert k_id is k_orig and v_id is v_orig

    # Arbitrary strictly-ascending branch path `[0, 1, 4, 6]`
    commit_indices = [0, 1, 4, 6]
    k_ref_rows = [np.asarray(k_orig[:, :, past_len + i, :].astype(mx.float32)) for i in commit_indices]
    v_ref_rows = [np.asarray(v_orig[:, :, past_len + i, :].astype(mx.float32)) for i in commit_indices]
    k_past_ref = np.asarray(k_orig[:, :, :past_len, :].astype(mx.float32))
    v_past_ref = np.asarray(v_orig[:, :, :past_len, :].astype(mx.float32))

    k_cmp, v_cmp = qwen4_qsa_compact_kv_rows(
        mx.array(k_orig), mx.array(v_orig), past_len, commit_indices
    )
    mx.eval(k_cmp, v_cmp)
    assert np.array_equal(np.asarray(k_cmp[:, :, :past_len, :].astype(mx.float32)), k_past_ref)
    assert np.array_equal(np.asarray(v_cmp[:, :, :past_len, :].astype(mx.float32)), v_past_ref)
    for out_i in range(len(commit_indices)):
        assert np.array_equal(
            np.asarray(k_cmp[:, :, past_len + out_i, :].astype(mx.float32)), k_ref_rows[out_i]
        )
        assert np.array_equal(
            np.asarray(v_cmp[:, :, past_len + out_i, :].astype(mx.float32)), v_ref_rows[out_i]
        )


# ==============================================================================
# P2.2: `tq4_qsa_attention(tree_mask=...)`, `TQ4KVCache.quantized_sdpa` & `compact_commit`
# ==============================================================================


@pytest.mark.parametrize("fast_attn", ["1", "0"])
@pytest.mark.parametrize("stage_blks", ["1", "4"])
@pytest.mark.parametrize("with_gate", [False, True])
def test_p2_2_tq4_qsa_attention_tree_mask_and_compact_commit(
    monkeypatch: pytest.MonkeyPatch,
    fast_attn: str,
    stage_blks: str,
    with_gate: bool,
) -> None:
    """Tree-masked `tq4_qsa_attention` + `TQ4KVCache.quantized_sdpa` + `compact_commit` vs sequential per-branch."""
    monkeypatch.setenv("COASTLINE_TQ4_FAST_ATTN", fast_attn)
    monkeypatch.setenv("COASTLINE_TQ4_STAGE_BLKS", stage_blks)

    rng = np.random.default_rng(8601 + (10 if with_gate else 0))
    parents = [-1, 0, 1, 2, 1, 4, 5, 6, 0, 8, 9]  # L=11 (> 8, tests >1 block inside tree!)
    meta = _build_tree_meta(parents)
    L = len(parents)
    past_len = 29  # non-multiple of 4 to stress straddling past/tree block!
    hq, hkv, d = 16, 2, 256
    scale = 1.0 / math.sqrt(float(d))

    k_past = mx.array(rng.normal(0.0, 0.5, size=(1, hkv, past_len, d)).astype(np.float32)).astype(mx.bfloat16)
    v_past = mx.array(rng.normal(0.0, 0.5, size=(1, hkv, past_len, d)).astype(np.float32)).astype(mx.bfloat16)
    k_tree = mx.array(rng.normal(0.0, 0.5, size=(1, hkv, L, d)).astype(np.float32)).astype(mx.bfloat16)
    v_tree = mx.array(rng.normal(0.0, 0.5, size=(1, hkv, L, d)).astype(np.float32)).astype(mx.bfloat16)
    q = mx.array(rng.normal(0.0, 0.5, size=(1, hq, L, d)).astype(np.float32)).astype(mx.bfloat16)
    gate = (
        mx.array(rng.normal(0.0, 1.0, size=(1, L, hq * d)).astype(np.float32)).astype(mx.bfloat16)
        if with_gate
        else None
    )
    tm = mx.array(meta["tree_mask"], dtype=mx.uint32)

    cache = TQ4KVCache(step=64)
    cache.update(k_past, v_past)
    cache.update(k_tree, v_tree)
    assert cache.offset == past_len + L
    assert cache.k_codes is not None and cache.k_scales is not None
    assert cache.v_codes is not None and cache.v_scales is not None

    # Dense tree attention via `TQ4KVCache.quantized_sdpa` -> `tq4_qsa_attention`
    out_dense = cache.quantized_sdpa(
        q, scale=scale, past_len=past_len, gate=gate, tree_mask=tm
    )
    # Sparse tree attention (`top_blocks` selecting subset of past blocks)
    n_past_blks = past_len // 4
    sel_past = [0, 2, 5, n_past_blks - 1]
    tb = mx.array([sel_past] * L, dtype=mx.int32)
    out_sparse = tq4_qsa_attention(
        q,
        cache.k_codes,
        cache.k_scales,
        cache.v_codes,
        cache.v_scales,
        scale=scale,
        past_len=past_len,
        top_blocks=tb,
        compress_ratio=4,
        gate=gate,
        tree_mask=tm,
    )
    mx.eval(out_dense, out_sparse)

    tol = 2e-2
    for path in _leaf_paths(parents):
        idx = mx.array(path, dtype=mx.int32)
        q_b = mx.take(q, idx, axis=2)
        g_b = mx.take(gate, idx, axis=1) if gate is not None else None
        br_cache = TQ4KVCache(step=64)
        br_cache.update(k_past, v_past)
        br_cache.update(mx.take(k_tree, idx, axis=2), mx.take(v_tree, idx, axis=2))
        assert br_cache.k_codes is not None and br_cache.k_scales is not None
        assert br_cache.v_codes is not None and br_cache.v_scales is not None

        ref_dense = tq4_qsa_attention(
            q_b,
            br_cache.k_codes,
            br_cache.k_scales,
            br_cache.v_codes,
            br_cache.v_scales,
            scale=scale,
            past_len=past_len,
            gate=g_b,
        )
        blks_br = sorted(set(sel_past + list(range(n_past_blks, (past_len + len(path)) // 4))))
        tb_b = mx.array([blks_br] * len(path), dtype=mx.int32)
        ref_sparse = tq4_qsa_attention(
            q_b,
            br_cache.k_codes,
            br_cache.k_scales,
            br_cache.v_codes,
            br_cache.v_scales,
            scale=scale,
            past_len=past_len,
            top_blocks=tb_b,
            compress_ratio=4,
            gate=g_b,
        )
        mx.eval(ref_dense, ref_sparse)
        for pos, node in enumerate(path):
            d_got = np.asarray((out_dense[0, node] if with_gate else out_dense[0, :, node, :]).astype(mx.float32))
            d_ref = np.asarray((ref_dense[0, pos] if with_gate else ref_dense[0, :, pos, :]).astype(mx.float32))
            s_got = np.asarray((out_sparse[0, node] if with_gate else out_sparse[0, :, node, :]).astype(mx.float32))
            s_ref = np.asarray((ref_sparse[0, pos] if with_gate else ref_sparse[0, :, pos, :]).astype(mx.float32))
            assert np.max(np.abs(d_got - d_ref)) < tol
            assert np.max(np.abs(s_got - s_ref)) < tol

    # Compact commit along non-contiguous branch `[0, 1, 4, 5, 6]`
    win_path = [0, 1, 4, 5, 6]
    cache.compact_commit(past_len=past_len, commit_indices=win_path, verify_len=L)
    assert cache.offset == past_len + len(win_path)
    k_unp, v_unp = cache.fetch_unpacked(out_dtype=mx.bfloat16)

    ref_cache = TQ4KVCache(step=64)
    ref_cache.update(k_past, v_past)
    win_idx = mx.array(win_path, dtype=mx.int32)
    ref_cache.update(mx.take(k_tree, win_idx, axis=2), mx.take(v_tree, win_idx, axis=2))
    k_ref_u, v_ref_u = ref_cache.fetch_unpacked(out_dtype=mx.bfloat16)
    mx.eval(k_unp, v_unp, k_ref_u, v_ref_u)
    assert np.array_equal(np.asarray(k_unp.astype(mx.float32)), np.asarray(k_ref_u.astype(mx.float32)))
    assert np.array_equal(np.asarray(v_unp.astype(mx.float32)), np.asarray(v_ref_u.astype(mx.float32)))


# ==============================================================================
# P2.2: `fused_ple_conv_tree` & `reconstruct_ple_conv_state_tree` Parity
# ==============================================================================


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("with_hidden", [False, True])
def test_p2_2_ple_conv_tree_and_reconstruct_state_tree_parity(
    dtype: mx.Dtype,
    with_hidden: bool,
) -> None:
    """Bit-exact parity of `fused_ple_conv_tree` & `reconstruct_ple_conv_state_tree` across depths 0..10."""
    rng = np.random.default_rng(9801 + (10 if with_hidden else 0))
    # 16-node tree with:
    #   Branch 1: 0->1->2->3->4->5->6->7->8->9->10 (depth 10 -> tests d<3, d<6, d<9, AND d>=9!)
    #   Branch 2: 0->1->2->11->12->13 (forks at depth 2 -> hops cross both branch & conv_state!)
    #   Branch 3: 0->1->2->3->4->5->14->15 (forks at depth 5 -> a3 inside branch, a6 in shared stem, a9 in conv_state!)
    parents = [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 11, 12, 5, 14]
    L = len(parents)
    C = 1024  # multiple of 256 for coalesced Metal launch

    gated = mx.array(rng.normal(0.0, 0.5, size=(1, L, C)).astype(np.float32)).astype(dtype)
    normed = mx.array(rng.normal(0.0, 0.5, size=(1, L, C)).astype(np.float32)).astype(dtype)
    conv_state = mx.array(rng.normal(0.0, 0.5, size=(1, 9, C)).astype(np.float32)).astype(dtype)
    conv_w = mx.array(rng.normal(0.0, 0.25, size=(C, 4)).astype(np.float32)).astype(dtype)
    hidden_in = (
        mx.array(rng.normal(0.0, 0.5, size=(1, L, C)).astype(np.float32)).astype(dtype)
        if with_hidden
        else None
    )

    out_tree = fused_ple_conv_tree(
        gated, normed, conv_state, conv_w, mx.array(parents, dtype=mx.int32), hidden_in=hidden_in
    )
    mx.eval(out_tree)

    for path in _leaf_paths(parents):
        idx = mx.array(path, dtype=mx.int32)
        g_b = mx.take(gated, idx, axis=1)
        n_b = mx.take(normed, idx, axis=1)
        h_b = mx.take(hidden_in, idx, axis=1) if hidden_in is not None else None

        out_ref, new_st_ref = fused_ple_conv_all_t(g_b, n_b, conv_state, conv_w, hidden_in=h_b)
        st_tree = reconstruct_ple_conv_state_tree(conv_state, normed, path)
        mx.eval(out_ref, new_st_ref, st_tree)

        for pos, node in enumerate(path):
            assert np.array_equal(
                np.asarray(out_tree[0, node].astype(mx.float32)),
                np.asarray(out_ref[0, pos].astype(mx.float32)),
            ), f"PLE conv tree mismatch at node={node} (pos={pos}, path={path})"
        assert np.array_equal(
            np.asarray(st_tree.astype(mx.float32)),
            np.asarray(new_st_ref.astype(mx.float32)),
        ), f"PLE conv state tree mismatch for path={path}"

    # Also test `keep == 0` and partial prefix `keep == 4` on Branch 2
    st_zero = reconstruct_ple_conv_state_tree(conv_state, normed, [])
    mx.eval(st_zero)
    assert np.array_equal(
        np.asarray(st_zero.astype(mx.float32)),
        np.asarray(conv_state.astype(mx.float32)),
    )
    partial_path = [0, 1, 2, 11]
    _, ref_partial_st = fused_ple_conv_all_t(
        mx.take(gated, mx.array(partial_path, dtype=mx.int32), axis=1),
        mx.take(normed, mx.array(partial_path, dtype=mx.int32), axis=1),
        conv_state,
        conv_w,
    )
    got_partial_st = reconstruct_ple_conv_state_tree(conv_state, normed, partial_path)
    mx.eval(ref_partial_st, got_partial_st)
    assert np.array_equal(
        np.asarray(got_partial_st.astype(mx.float32)),
        np.asarray(ref_partial_st.astype(mx.float32)),
    )


# ==============================================================================
# P0 / P1 / P2.2: Embed OOB Guard, CPU RNE BF16 Pack & End-to-End Mini-Qwen4 Tree
# ==============================================================================


def test_p0_embed_lookup_200_oob_guard() -> None:
    """`embed_lookup_cquant_200_mlx` zeroes out-of-bounds/negative token IDs without crashing."""
    from coastline_mlx.qwen4.decode import embed_lookup_cquant_200_mlx

    rng = np.random.default_rng(19001)
    vocab = 16
    hidden = 512  # 2 blocks of 256 per row
    blocks_per_row = hidden // 256
    packed = mx.array(rng.integers(0, 256, size=(vocab * blocks_per_row * 64,), dtype=np.uint8))
    lut = mx.array(rng.normal(0.0, 0.5, size=(4096,)).astype(np.float32)).astype(mx.float16)
    row_alpha = mx.array(rng.uniform(0.5, 1.5, size=(vocab,)).astype(np.float32)).astype(mx.float16)
    mx.eval(packed, lut, row_alpha)

    valid_ids = mx.array([[0, 5, 15]], dtype=mx.int32)
    ref_valid = embed_lookup_cquant_200_mlx(packed, lut, row_alpha, valid_ids, hidden_size=hidden)

    mixed_ids = mx.array([[0, vocab, 5, vocab + 999, -1, 15]], dtype=mx.int32)
    out = embed_lookup_cquant_200_mlx(packed, lut, row_alpha, mixed_ids, hidden_size=hidden)
    mx.eval(ref_valid, out)

    out_np = np.asarray(out, dtype=np.float32)
    ref_np = np.asarray(ref_valid, dtype=np.float32)
    assert np.all(np.isfinite(out_np))
    assert np.array_equal(out_np[0, 0], ref_np[0, 0])
    assert np.array_equal(out_np[0, 2], ref_np[0, 1])
    assert np.array_equal(out_np[0, 5], ref_np[0, 2])
    # OOB positive and negative IDs must produce exact zeros
    assert np.all(out_np[0, 1] == 0.0)
    assert np.all(out_np[0, 3] == 0.0)
    assert np.all(out_np[0, 4] == 0.0)


def test_p1_engram_cpu_rne_bf16_pack_bit_exact() -> None:
    """`_f32_to_bf16_u16_rne` matches `mx.array(x).astype(mx.bfloat16)` bit-for-bit."""
    from coastline_mlx.qwen4.model import _f32_to_bf16_u16_rne

    rng = np.random.default_rng(19002)
    edge = np.array(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            1.0 + 2**-8,
            1.0 + 3 * 2**-9,
            1.0 + 2**-8 + 2**-9,
            65504.0,
            -65504.0,
            1e-38,
            -1e-38,
            np.inf,
            -np.inf,
            np.nan,
        ],
        dtype=np.float32,
    )
    vals = np.concatenate([edge, rng.standard_normal(4096).astype(np.float32)])
    packed = mx.array(_f32_to_bf16_u16_rne(vals)).view(mx.bfloat16)
    ref = mx.array(vals).astype(mx.bfloat16)
    mx.eval(packed, ref)

    non_nan = ~np.isnan(vals)
    assert np.array_equal(
        np.asarray(packed.view(mx.uint16))[non_nan],
        np.asarray(ref.view(mx.uint16))[non_nan],
    )
    assert np.all(np.isnan(np.asarray(packed.astype(mx.float32))[~non_nan]))


@pytest.mark.parametrize("kv_quant", ["bf16", "tq4"])
@pytest.mark.parametrize("scenario", ["linear_prefix", "non_linear_branch", "sparse_branch"])
def test_p2_2_end_to_end_mini_qwen4_model_tree_verify_and_rollback(
    monkeypatch: pytest.MonkeyPatch,
    kv_quant: str,
    scenario: str,
) -> None:
    """Full 4-layer `CoastlineQwen4Model` tree verify (PLE + GDN s3 + QSA BF16/TQ4 dense/sparse) + rollback + follow-up decode parity."""
    from coastline_mlx.qwen4.model import (
        CoastlineQwen4Config,
        CoastlineQwen4Model,
        _f32_to_bf16_u16_rne,
    )
    from coastline_mlx.qwen4.spec_tree import SpecTreePlan, build_tree_schedule

    monkeypatch.setenv("COASTLINE_GDN_VERIFY_NO_STATE_WRITE", "1")
    rng = np.random.default_rng(19200 + (100 if kv_quant == "tq4" else 0))

    # Production GDN (16K/32V, D=128) + QSA (16Q/2KV, D=256) + PLE (layer 2) geometries
    # with lightweight stub projections so every Metal tree kernel fires end-to-end in <1s!
    sparse_mode = scenario == "sparse_branch"
    cfg = CoastlineQwen4Config(
        vocab_size=64,
        hidden_size=256,
        hc_count=4,
        hc_lowrank=32,
        num_hidden_layers=4,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        ple_layer_ids=(2,),
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=32,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=16 if sparse_mode else 2048,
        indexer_compress_ratio=4,
        ngram_size=3,
        heads_per_ngram=8,
        ple_conv_kernel_size=4,
        eos_token_id=63,
    )

    class _StubLinear:
        def __init__(self, out_dim: int, in_dim: int, scale: float = 0.04) -> None:
            self.w = mx.array(
                (scale * rng.standard_normal((out_dim, in_dim))).astype(np.float32)
            ).astype(mx.bfloat16)
            self.basis_right = None
            self.basis_left = None
            self.soa = None

        def __call__(
            self,
            x: mx.array,
            *,
            apply_right: bool = True,
            apply_left: bool = True,
            out_dtype: Optional[mx.Dtype] = None,
        ) -> mx.array:
            del apply_right, apply_left
            y = mx.matmul(x.astype(mx.bfloat16), self.w.T)
            return y.astype(out_dtype) if out_dtype is not None else y

    class _StubEmbed:
        def __init__(self, vocab: int, dim: int) -> None:
            self.table = mx.array(
                (0.15 * rng.standard_normal((vocab, dim))).astype(np.float32)
            ).astype(mx.bfloat16)

        def __call__(self, ids: mx.array) -> mx.array:
            return self.table[ids]

    class _StubEngramTable:
        mode = "cpu_mmap"

        def __init__(self, n_rows: int, dim: int) -> None:
            self.table_f32 = (0.1 * rng.standard_normal((n_rows, dim))).astype(np.float32)

        def has_ngram_spec(self) -> bool:
            return True

        def bind_ple_layer(self, ple: Any) -> None:
            pass

        def gather_np(self, indices_np: np.ndarray) -> np.ndarray:
            # Map (B, T, 16) -> (B, T, hidden_size) deterministically from hashed rows
            B, T, _ = indices_np.shape
            row_idx = (np.sum(indices_np, axis=-1) % self.table_f32.shape[0]).astype(np.int64)
            return np.ascontiguousarray(self.table_f32[row_idx].reshape(B, T, -1))

        def _gather_bf16_u16_np(self, indices_np: np.ndarray) -> np.ndarray:
            return _f32_to_bf16_u16_rne(self.gather_np(indices_np))

        def gather(self, indices_np: np.ndarray) -> mx.array:
            return mx.array(self._gather_bf16_u16_np(indices_np)).view(mx.bfloat16)

        def close(self) -> None:
            pass

    class _StubHC:
        use_hc_fuse = False
        use_fused_hc = False
        use_combine = True

        def __init__(self, dim: int, hc_count: int, combine: bool = True) -> None:
            self.dim = dim
            self.hc_count = hc_count
            self.use_combine = combine
            self.w_mix = mx.array(
                (0.05 * rng.standard_normal((hc_count, hc_count))).astype(np.float32)
            ).astype(mx.bfloat16)
            self.w_in = mx.array(
                np.full((hc_count,), 1.0 / hc_count, dtype=np.float32)
            ).astype(mx.bfloat16)
            self.w_inj = mx.array(
                np.full((hc_count,), 0.25, dtype=np.float32)
            ).astype(mx.bfloat16)

        def supports_hc_v2(self) -> bool:
            return False

        def supports_hc_multi_fused(self, x: mx.array) -> bool:
            del x
            return False

        def __call__(self, h: mx.array):
            B, T, _ = h.shape
            streams = h.reshape(B, T, self.hc_count, self.dim)
            mixed = mx.sum(streams * self.w_in[None, None, :, None], axis=2)
            if not self.use_combine:
                return mixed.astype(h.dtype)
            inj = mx.broadcast_to(self.w_inj[None, None, :], (B, T, self.hc_count))
            return mixed.astype(h.dtype), h, inj

    class _StubMLP:
        def __init__(self, dim: int) -> None:
            self.lin = _StubLinear(dim, dim, scale=0.05)
            self.shared_gate = None

        def supports_small_b_fused_hc_inject(self, x: mx.array, h: mx.array) -> bool:
            del x, h
            return False

        def __call__(self, x: mx.array) -> mx.array:
            return nn.silu(self.lin(x).astype(mx.float32)).astype(x.dtype)

    engram = _StubEngramTable(n_rows=512, dim=cfg.hidden_size)
    model = CoastlineQwen4Model(cfg, engram_table=engram, kv_quant=kv_quant)
    model.embed_tokens = _StubEmbed(cfg.vocab_size, cfg.hidden_size)
    model.hyper_connection_mixer = _StubHC(cfg.hidden_size, cfg.hc_count, combine=False)

    for idx, lyr in enumerate(model.layers):
        lyr.attn_hyper_connection = _StubHC(cfg.hidden_size, cfg.hc_count, combine=True)
        lyr.mlp_hyper_connection = _StubHC(cfg.hidden_size, cfg.hc_count, combine=True)
        lyr.mlp = _StubMLP(cfg.hidden_size)
        if lyr.ple is not None:
            lyr.ple.key_proj = _StubLinear(cfg.hidden_size * cfg.hc_count, cfg.hidden_size)
            lyr.ple.value_proj = _StubLinear(cfg.hidden_size, cfg.hidden_size)
            lyr.ple.conv_weight_2d = mx.array(
                (0.08 * rng.standard_normal((cfg.hidden_size * cfg.hc_count, 4))).astype(np.float32)
            ).astype(mx.bfloat16)
            lyr.ple.layer_multipliers_np = np.array([3, 7, 13], dtype=np.int64)
            lyr.ple.vocab_sizes_np = np.array([61] * 16, dtype=np.int64)
            lyr.ple.offsets_np = np.arange(16, dtype=np.int64) * 32
        if lyr.is_linear:
            assert lyr.linear_attn is not None
            gdn = lyr.linear_attn
            gdn.in_proj_qkv = _StubLinear(gdn.conv_dim, cfg.hidden_size, scale=0.03)
            gdn.in_proj_z = _StubLinear(gdn.value_dim, cfg.hidden_size, scale=0.03)
            gdn.out_proj = _StubLinear(cfg.hidden_size, gdn.value_dim, scale=0.03)
            gdn.in_proj_a_weight = mx.array(
                (0.05 * rng.standard_normal((gdn.num_v_heads, cfg.hidden_size))).astype(np.float32)
            ).astype(mx.bfloat16)
            gdn.in_proj_b_weight = mx.array(
                (0.05 * rng.standard_normal((gdn.num_v_heads, cfg.hidden_size))).astype(np.float32)
            ).astype(mx.bfloat16)
            gdn.set_conv_weight(
                mx.array((0.08 * rng.standard_normal((gdn.conv_dim, 4, 1))).astype(np.float32))
            )
            gdn.A_log = mx.array(rng.uniform(-1.5, -0.3, size=(gdn.num_v_heads,)).astype(np.float32))
            gdn.dt_bias = mx.array(rng.uniform(-0.5, 0.5, size=(gdn.num_v_heads,)).astype(np.float32))
        else:
            assert lyr.self_attn is not None
            sa = lyr.self_attn
            sa.q_proj = _StubLinear(sa.num_heads * sa.head_dim * 2, cfg.hidden_size, scale=0.025)
            sa.k_proj = _StubLinear(sa.num_kv_heads * sa.head_dim, cfg.hidden_size, scale=0.025)
            sa.v_proj = _StubLinear(sa.num_kv_heads * sa.head_dim, cfg.hidden_size, scale=0.025)
            sa.o_proj = _StubLinear(cfg.hidden_size, sa.num_heads * sa.head_dim, scale=0.025)
            sa.index_qk_weight = mx.array(
                (
                    0.04
                    * rng.standard_normal(
                        ((sa.idx_n_heads + sa.idx_kv_heads) * sa.idx_head_dim, cfg.hidden_size)
                    )
                ).astype(np.float32)
            ).astype(mx.bfloat16)

    assert getattr(model, "_supports_spec_tree", False) is True

    # Prefill prompt (29 tokens in sparse mode so n_pooled=7 > idx_block_topk=4; 11 tokens in dense mode)
    prompt_len = 29 if sparse_mode else 11
    prompt_toks = rng.integers(1, 60, size=(1, prompt_len), dtype=np.int64)
    prompt_mx = mx.array(prompt_toks, dtype=mx.int32)

    # 8-node branching tree with 3 branches & max_fork_slots = 2 (exercises GDN tree_s3!)
    #   Branch A (linear prefix): 0 -> 1 -> 2 -> 3
    #   Branch B (fork at 1):     0 -> 1 -> 4 -> 5
    #   Branch C (fork at 0):     0 -> 6 -> 7
    parents = [-1, 0, 1, 2, 1, 4, 0, 6]
    tree_toks = [12, 23, 34, 45, 19, 28, 7, 51]
    depths, masks, load_slots, save_slots, max_slots = build_tree_schedule(parents)
    assert max_slots == 2
    plan = SpecTreePlan(
        tokens=tree_toks,
        parents=parents,
        depths=depths,
        ancestor_masks=masks,
        load_slots=load_slots,
        save_slots=save_slots,
        max_fork_slots=max_slots,
        is_tree=True,
    )

    # 1. Run prefill + branching tree verify on `tree_cache`
    tree_cache = model.make_cache(kv_quant=kv_quant)
    h_pre = model.forward_hidden(prompt_mx, cache=tree_cache, input_ids_np=prompt_toks)
    mx.eval(h_pre)

    tree_ids_np = np.array([tree_toks], dtype=np.int64)
    tree_ids_mx = mx.array(tree_ids_np, dtype=mx.int32)
    h_tree = model.forward_hidden(
        tree_ids_mx,
        cache=tree_cache,
        input_ids_np=tree_ids_np,
        capture_snapshots=True,
        tree_plan=plan,
    )
    mx.eval(h_tree)

    # 2. Compare EVERY branch against fresh sequential execution (same prompt + linear branch)
    win_path = [0, 1, 2] if scenario == "linear_prefix" else [0, 1, 4, 5]
    ref_win_cache = None
    tol = 3.5e-2 if kv_quant == "tq4" else 2.5e-2
    for branch_path in ([0, 1, 2, 3], [0, 1, 4, 5], [0, 6, 7]):
        br_cache = model.make_cache(kv_quant=kv_quant)
        _ = model.forward_hidden(prompt_mx, cache=br_cache, input_ids_np=prompt_toks)
        br_toks_np = np.array([[tree_toks[i] for i in branch_path]], dtype=np.int64)
        br_toks_mx = mx.array(br_toks_np, dtype=mx.int32)
        if not sparse_mode:
            h_br = model.forward_hidden(br_toks_mx, cache=br_cache, input_ids_np=br_toks_np)
            mx.eval(h_br)
            for pos, node in enumerate(branch_path):
                diff = float(
                    mx.max(
                        mx.abs(h_tree[0, node].astype(mx.float32) - h_br[0, pos].astype(mx.float32))
                    ).item()
                )
                assert diff < tol, (
                    f"Tree verify mismatch ({kv_quant}/{scenario}) at node={node} path={branch_path}: "
                    f"max_abs={diff:.5f}"
                )

    # 3. Commit winning branch on `tree_cache` and compare against exact linear reference cache
    if scenario == "linear_prefix":
        # Verify 2-arg rollback compatibility (as called by `dflash._rollback_target_cache`!)
        tree_cache.rollback(len(win_path), len(tree_toks))
    else:
        tree_cache.rollback(len(win_path), len(tree_toks), commit_indices=win_path)
    assert tree_cache.offset == prompt_len + len(win_path)

    ref_win_cache = model.make_cache(kv_quant=kv_quant)
    _ = model.forward_hidden(prompt_mx, cache=ref_win_cache, input_ids_np=prompt_toks)
    win_toks_np = np.array([[tree_toks[i] for i in win_path]], dtype=np.int64)
    _ = model.forward_hidden(
        mx.array(win_toks_np, dtype=mx.int32), cache=ref_win_cache, input_ids_np=win_toks_np
    )
    assert ref_win_cache.offset == tree_cache.offset

    # 4. Two follow-up decode/verify rounds proving ALL 4 state domains (PLE, GDN, QSA KV/TQ4, idx_cache) stayed exact!
    for step_toks in ([31], [17, 42, 5]):
        st_np = np.array([step_toks], dtype=np.int64)
        st_mx = mx.array(st_np, dtype=mx.int32)
        h_got = model.forward_hidden(st_mx, cache=tree_cache, input_ids_np=st_np)
        h_ref = model.forward_hidden(st_mx, cache=ref_win_cache, input_ids_np=st_np)
        mx.eval(h_got, h_ref)
        diff = float(mx.max(mx.abs(h_got.astype(mx.float32) - h_ref.astype(mx.float32))).item())
        assert diff < tol, (
            f"Post-tree-rollback follow-up mismatch ({kv_quant}/{scenario}, toks={step_toks}): "
            f"max_abs={diff:.5f}"
        )
    assert tree_cache.offset == ref_win_cache.offset == prompt_len + len(win_path) + 4
    model.close()
