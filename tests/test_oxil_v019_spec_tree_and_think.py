"""Unit tests for Wave 5 Track B (`oxil v0.1.9` Adaptive Speculative Trees & `<think>` Protection).

Covers:
  1. `StatefulPromptLookup.peek_continuation`: read-only suffix peek (`match_len >= 3`),
     longest-backward / newest-hit selection, and zero mutation of cooldown, attempts,
     EWMA, cursor, and match-gate state.
  2. `VerifyBudget`: 5-param damped-Newton logistic refit convergence, 5x5 Cholesky SPD
     guard, NaN/Inf filtering, and 4-bucket SAM Beta exponential forgetting (`0.95` above 40).
  3. `StepCosts`: 256-expert unique-expert monotonicity, fast-GPU cold-start guard,
     growing-KV monotonicity guard, and `EmpiricalSpecController` measured-ratio delegation.
  4. `reorder_light_first_dfs` + `build_tree_schedule`: proves `max_fork_slots <= 3` on
     complete binary `L=16` + 200 deterministic random trees, verifies exact GDN register-file
     schedule execution, and checks `draft_rank` preservation.
  5. `build_adaptive_spec_tree`: unified `DFlash2 + SAM` boost/append/depth-continuation,
     `NARROW_SHRINK_HYSTERESIS = 1.03` & `WIDE_SWITCH_HYSTERESIS = 1.02`, and env resolvers.
  6. `verify_greedy_tree_observed`: exact path walk & reached-edge Bernoulli `EdgeObs`.
  7. `build_stochastic_tree_unbiased` + `verify_stochastic_tree`: exact `KL = 0` statistical
     TVD < 0.015 parity across 20,000 Monte Carlo trials (multi-branch + end-to-end),
     `draft_rank` ordering invariance, and Rao-Blackwellized `EdgeObs` gating.
  8. Tree-scoped `presence_penalty` (`penalize_tree_logits_rows`): proves sibling branches
     NEVER leak presence penalty tokens into each other.
  9. `DFlashAdaptiveController` `<think>` protection (`THINK_OPEN_ID`, `seed_prompt_context`,
     10-step x 2-streak greedy hysteresis, 12-step fast re-probe, `</think>` recovery) +
     lattice exposure & P0.5 prefill hook helpers.
"""

from __future__ import annotations

import inspect
import math
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from coastline_mlx.qwen4.dflash import (
    DFLASH_CODE_REPROBE_INTERVAL,
    DFLASH_REPROBE_MIN_INTERVAL,
    DFLASH_STOCHASTIC_EVAL_WINDOW,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOOL_CALL_OPEN_ID,
    DFlashAdaptiveController,
    _prune_extra_checkpoints,
    speculative_stream_generate_qwen4_dflash,
    walk_lattice,
)
from coastline_mlx.qwen4.spec_tree import (
    NARROW_SHRINK_HYSTERESIS,
    WIDE_SWITCH_HYSTERESIS,
    EdgeObs,
    EdgeSource,
    SparseDist,
    SpecTreePlan,
    StepCosts,
    TreeNodeMeta,
    VerifyBudget,
    _GrowNode,
    _select_optimal_tree_size,
    build_adaptive_spec_tree,
    build_stochastic_tree_unbiased,
    build_tree_schedule,
    penalize_tree_logits_rows,
    prob_to_logit,
    reorder_light_first_dfs,
    resolve_spec_tree_max_nodes,
    sigmoid_f64,
    solve_spd_5x5,
    spec_tree_enabled,
    tree_row_seen_sets,
    unique_experts,
    verify_greedy_tree_observed,
    verify_stochastic_tree,
)
from coastline_mlx.rad1 import EmpiricalSpecController, StatefulPromptLookup


# ==============================================================================
# 1. `StatefulPromptLookup.peek_continuation` (P1.2)
# ==============================================================================


def test_peek_continuation_read_only_and_zero_mutation() -> None:
    lk = StatefulPromptLookup(min_ngram=2, max_ngram=4)

    # Context with two 3-gram occurrences `[10, 20, 30]`: newer one should win on tie.
    ctx = [
        99, 10, 20, 30, 100, 101, 102, 103,
        88, 87, 10, 20, 30, 200, 201, 202, 203,
        77, 76, 10, 20, 30,
    ]
    # Prime index and deliberately dirty cooldown / attempts / EWMA / cursor / match-gate state.
    lk.propose_with_match_len_gate(ctx, limit=4, stochastic=False)
    lk.observe_match_gate_outcome(0, stochastic=False)  # sets _gate_cooldown = 2
    lk._copy = (10, 3)
    lk._copy_misses = 2
    lk._last_match_len = 7
    lk._long_misses = 1
    lk._long_quiet = 3
    lk._short_misses = 1
    lk._short_quiet = 5
    lk._last_proposal_kind = "short"

    snap = (
        lk._gate_cooldown,
        lk._gate_attempts,
        lk._gate_ewma_accept,
        lk._last_match_len,
        lk._copy,
        lk._copy_misses,
        lk._long_misses,
        lk._long_quiet,
        lk._short_misses,
        lk._short_quiet,
        lk._last_proposal_kind,
    )

    # Read-only peek works even while cooldown > 0 and returns newest 3-gram continuation.
    res = lk.peek_continuation(ctx, max_len=3, min_match=3)
    assert res == (3, [200, 201, 202])

    # Higher min_match returns None cleanly; max_len <= 0 returns None cleanly.
    assert lk.peek_continuation(ctx, max_len=3, min_match=4) is None
    assert lk.peek_continuation(ctx, max_len=0, min_match=3) is None

    after = (
        lk._gate_cooldown,
        lk._gate_attempts,
        lk._gate_ewma_accept,
        lk._last_match_len,
        lk._copy,
        lk._copy_misses,
        lk._long_misses,
        lk._long_quiet,
        lk._short_misses,
        lk._short_quiet,
        lk._last_proposal_kind,
    )
    assert after == snap

    # Longest backward match (len 5) beats newer shorter match (len 3).
    lk2 = StatefulPromptLookup(min_ngram=2, max_ngram=4)
    ctx_long = [
        1, 2, 3, 4, 5, 500, 501, 502,
        99, 3, 4, 5, 600, 601,
        98, 1, 2, 3, 4, 5,
    ]
    res_long = lk2.peek_continuation(ctx_long, max_len=4, min_match=3)
    assert res_long == (5, [500, 501, 502, 99])
    assert lk2._gate_cooldown == 0
    assert lk2._gate_attempts == 0
    assert lk2._copy is None


# ==============================================================================
# 2. `VerifyBudget`: 5-Param Newton Logistic + Cholesky SPD + SAM Beta Forgetting
# ==============================================================================


def test_verify_budget_newton_convergence_cholesky_nan_and_sam_forgetting() -> None:
    # 1. Damped-Newton logistic calibrator converges on strongly overconfident drafter.
    budget = VerifyBudget(is_stochastic=False)
    rng = random.Random(77)
    for _ in range(20):
        batch = []
        for _ in range(8):
            raw_p = 0.05 + 0.90 * rng.random()
            x = prob_to_logit(raw_p)
            true_p = sigmoid_f64(0.5 * x - 1.2)
            batch.append(EdgeObs(source=EdgeSource.dflash(0, x), prob_y=true_p))
        budget.observe_step(batch)

    pred_mid = budget.predict_dflash(0, 0.5)
    true_mid = sigmoid_f64(-1.2)
    assert abs(pred_mid - true_mid) < 0.08, f"expected ~{true_mid:.3f}, got {pred_mid:.3f}"
    assert 0.20 <= budget.weights[0] <= 2.50

    # 2. 5x5 Cholesky SPD solver: exact on SPD, returns None on singular/indefinite/tiny-pivot/NaN.
    eye = [[1.0 if i == j else 0.0 for j in range(5)] for i in range(5)]
    sol_eye = solve_spd_5x5(eye, [1.0, 2.0, 3.0, 4.0, 5.0])
    assert sol_eye is not None
    assert all(abs(a - b) < 1e-12 for a, b in zip(sol_eye, [1.0, 2.0, 3.0, 4.0, 5.0]))

    diag = [[float((i + 2) ** 2) if i == j else 0.0 for j in range(5)] for i in range(5)]
    sol_diag = solve_spd_5x5(diag, [4.0, 9.0, 16.0, 25.0, 36.0])
    assert sol_diag is not None
    assert all(abs(v - 1.0) < 1e-12 for v in sol_diag)

    zeros_mat = [[0.0] * 5 for _ in range(5)]
    assert solve_spd_5x5(zeros_mat, [1.0] * 5) is None
    neg_mat = [[-1.0 if (i == 0 and j == 0) else (1.0 if i == j else 0.0) for j in range(5)] for i in range(5)]
    assert solve_spd_5x5(neg_mat, [1.0] * 5) is None
    tiny_mat = [[1e-13 if (i == 0 and j == 0) else (1.0 if i == j else 0.0) for j in range(5)] for i in range(5)]
    assert solve_spd_5x5(tiny_mat, [1.0] * 5) is None
    nan_mat = [[float("nan") if (i == 2 and j == 2) else (1.0 if i == j else 0.0) for j in range(5)] for i in range(5)]
    assert solve_spd_5x5(nan_mat, [1.0] * 5) is None

    # 3. NaN/Inf filtering & extreme logit clamping.
    extreme = VerifyBudget(is_stochastic=True)
    extreme.observe_step(
        [
            EdgeObs(EdgeSource.dflash(0, float("nan")), float("nan")),
            EdgeObs(EdgeSource.dflash(1, float("inf")), 1.0),
            EdgeObs(EdgeSource.sam(1), float("nan")),
        ]
    )
    assert extreme.weights == extreme.prior
    extreme_zeros = [EdgeObs(EdgeSource.dflash(3, 1e6), 0.0) for _ in range(20)]
    for _ in range(10):
        extreme.observe_step(extreme_zeros)
    p_ext = extreme.predict_dflash(3, 0.9999)
    assert math.isfinite(p_ext) and 0.005 <= p_ext <= 0.995
    assert math.isfinite(extreme.predict_dflash(0, float("nan")))
    assert math.isfinite(extreme.predict_sam(1))

    # 4. SAM 4-bucket conjugate Beta exponential forgetting (`0.95` when `alpha + beta > 40.0`).
    sam_b = VerifyBudget(is_stochastic=False)
    for _ in range(50):
        sam_b.observe_step([EdgeObs(EdgeSource.sam(2), 1.0)])
    assert sam_b.sam_alpha[2] + sam_b.sam_beta[2] <= 42.0
    assert sam_b.predict_sam(2) == pytest.approx(0.97)
    # Regime shift to misses adapts quickly because effective sample size is capped via forgetting.
    for _ in range(60):
        sam_b.observe_step([EdgeObs(EdgeSource.sam(2), 0.0)])
    assert 0.05 <= sam_b.predict_sam(2) < 0.35


# ==============================================================================
# 3. `StepCosts`: MoE Latency, Fast-GPU / Growing-KV Guards & RAD-1 Delegation
# ==============================================================================


def test_step_costs_monotonicity_guards_and_rad1_delegation() -> None:
    assert unique_experts(8) == pytest.approx(256.0 * (1.0 - (248.0 / 256.0) ** 8))

    costs = StepCosts()
    # Strictly monotonic within narrow 1..8 and wide 9..16, and wide > narrow at boundary.
    narrow_vals = [costs.cost_ms(t) for t in range(1, 9)]
    wide_vals = [costs.cost_ms(t) for t in range(9, 17)]
    assert all(narrow_vals[i] < narrow_vals[i + 1] for i in range(len(narrow_vals) - 1))
    assert all(wide_vals[i] < wide_vals[i + 1] for i in range(len(wide_vals) - 1))
    assert wide_vals[0] > narrow_vals[-1]

    # Fast-GPU cold-start guard: wide L=12 first at 18ms scales narrow immediately below wide.
    fast_costs = StepCosts()
    fast_costs.observe_verify(12, 18.0)
    assert fast_costs.cost_ms(8) < fast_costs.cost_ms(12)

    # Growing-KV monotonicity guard: narrow rising to 28ms keeps wide > narrow.
    for _ in range(10):
        fast_costs.observe_verify(8, 28.0)
    assert fast_costs.cost_ms(12) > fast_costs.cost_ms(8)

    # NaN / non-positive immunity.
    before_c8 = fast_costs.cost_ms(8)
    fast_costs.observe_draft(float("nan"))
    fast_costs.observe_draft(-5.0)
    fast_costs.observe_verify(8, float("nan"))
    fast_costs.observe_verify(0, 10.0)
    assert fast_costs.cost_ms(8) == pytest.approx(before_c8)

    # `EmpiricalSpecController` delegation: falls back before warm ratios, prefers measured once warm.
    rad1_ctrl = EmpiricalSpecController(
        prior_width_ratios={2: 2.0, 4: 2.18, 8: 2.45},
        prior_slope=0.08,
        prior_neural_draft_ratio=0.31,
    )
    assert fast_costs.cost_for_width(8, rad1_ctrl=rad1_ctrl) == pytest.approx(fast_costs.cost_ms(8))

    # Record plain baseline (10ms) and warm ratios for width 4 (16ms -> 1.6x) and width 8 (30ms -> 3.0x).
    rad1_ctrl.record_plain_step(0.010)
    rad1_ctrl.record_plain_step(0.010)
    for _ in range(2):
        rad1_ctrl.record_verify_step(
            width=4, verify_sec=0.016, source="neural", drafted=3, accepted=2, draft_sec=0.002
        )
    for _ in range(2):
        rad1_ctrl.record_verify_step(
            width=8, verify_sec=0.030, source="neural", drafted=7, accepted=5, draft_sec=0.002
        )
    c4 = fast_costs.cost_for_width(4, rad1_ctrl=rad1_ctrl)
    c8 = fast_costs.cost_for_width(8, rad1_ctrl=rad1_ctrl)
    c12 = fast_costs.cost_for_width(12, rad1_ctrl=rad1_ctrl)
    assert c4 == pytest.approx(18.0, abs=0.5)
    assert c8 == pytest.approx(32.0, abs=0.5)
    assert c12 > c8 > c4


# ==============================================================================
# 4. `reorder_light_first_dfs` + `build_tree_schedule` (`max_fork_slots <= 3`)
# ==============================================================================


def _simulate_gdn_schedule(plan: SpecTreePlan) -> None:
    """Verify every node receives its exact parent's post-update state under `load_slots`/`save_slots`."""
    reg: Any = "INIT"
    slots: List[Any] = [None] * 4
    n = len(plan.tokens)
    for i in range(n):
        if i > 0:
            ls = plan.load_slots[i]
            if ls >= 0:
                assert 0 <= ls < plan.max_fork_slots
                reg = slots[ls]
            assert reg == f"STATE_{plan.parents[i]}", (
                f"node {i} expected parent {plan.parents[i]} state, got {reg!r}"
            )
        reg = f"STATE_{i}"
        ss = plan.save_slots[i]
        if ss >= 0:
            assert 0 <= ss < plan.max_fork_slots
            slots[ss] = reg


def test_light_first_dfs_and_schedule_guarantee_at_most_3_fork_slots() -> None:
    # 1. Complete binary tree L=16: BFS order exceeds 4 slots, light-first DFS needs <= 3!
    bin16_parents = [-1] + [(i - 1) // 2 for i in range(1, 16)]
    bin16_tokens = [100 + i for i in range(16)]
    with pytest.raises(ValueError, match="exceeds 4"):
        build_tree_schedule(bin16_parents)

    bin16_plan = reorder_light_first_dfs(bin16_tokens, bin16_parents)
    assert bin16_plan.is_tree is True
    assert bin16_plan.max_fork_slots <= 3
    assert bin16_plan.max_depth() == 4
    _simulate_gdn_schedule(bin16_plan)

    # 2. Linear chain helper checks.
    lin = SpecTreePlan.from_linear([10, 20, 30, 40])
    assert lin.is_tree is False
    assert lin.max_fork_slots == 0
    assert lin.depths == [0, 1, 2, 3]
    assert lin.ancestor_masks == [0b1, 0b11, 0b111, 0b1111]
    assert lin.load_slots == [-1, -1, -1, -1]
    assert lin.save_slots == [-1, -1, -1, -1]
    assert lin.is_linear_prefix([0, 1, 2]) is True
    assert lin.is_linear_prefix([0, 2]) is False

    # 3. 200 deterministic random trees of size 2..16: ALL have `max_fork_slots <= 3`, exact
    #    GDN state transitions, exact ancestor_masks/depths, and preserved sibling `draft_rank`!
    rng = random.Random(0xDEAD_BEEF_1234_5678)
    for _ in range(200):
        n = rng.randint(2, 16)
        parents = [-1] + [rng.randrange(0, i) for i in range(1, n)]
        tokens = [1000 + i for i in range(n)]
        rank_by_parent: Dict[int, int] = {}
        meta: List[TreeNodeMeta] = [TreeNodeMeta(draft_rank=0)]
        expected_children: Dict[int, set[Tuple[int, int]]] = {tok: set() for tok in tokens}
        for i in range(1, n):
            p = parents[i]
            rk = rank_by_parent.get(p, 0)
            rank_by_parent[p] = rk + 1
            meta.append(TreeNodeMeta(draft_rank=rk, source=EdgeSource.dflash(0, 0.5)))
            expected_children[tokens[p]].add((tokens[i], rk))

        plan = reorder_light_first_dfs(tokens, parents, meta)
        assert len(plan.tokens) == n
        assert plan.max_fork_slots <= 3
        _simulate_gdn_schedule(plan)

        # Verify depths, ancestor masks, and preserved sibling draft_rank pairs.
        actual_children: Dict[int, set[Tuple[int, int]]] = {tok: set() for tok in plan.tokens}
        for i in range(n):
            path = plan.ancestor_path(i)
            assert plan.depths[i] == len(path) - 1
            expected_mask = 0
            for anc in path:
                expected_mask |= 1 << anc
            assert plan.ancestor_masks[i] == expected_mask
            if i > 0:
                p_tok = plan.tokens[plan.parents[i]]
                actual_children[p_tok].add((plan.tokens[i], plan.meta[i].draft_rank))
        assert actual_children == expected_children


# ==============================================================================
# 5. `build_adaptive_spec_tree`: DFlash2 + SAM, Hysteresis & Env Resolvers
# ==============================================================================


def test_build_adaptive_spec_tree_dflash_sam_hysteresis_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    k = 4
    slots = 7
    cand_ids = [[100 + s * 10 + c for c in range(k)] for s in range(slots)]
    pair = np.zeros((slots, k, k), dtype=np.float32)
    budget = VerifyBudget(is_stochastic=False)
    costs = StepCosts()

    # 1. Confident linear lattice stays pure linear L=8.
    confident_u = [[6.0, 0.0, -2.0, -4.0] for _ in range(slots)]
    plan_conf = build_adaptive_spec_tree(
        1, confident_u, cand_ids, pair, budget, costs, max_nodes=16, depth_cap=15, temp=0.0
    )
    assert plan_conf.is_tree is False
    assert len(plan_conf.tokens) == 8

    # 2. Uncertain root split with strong continuations branches & expands past L=8.
    split_u = [[5.5, 0.0, -2.0, -4.0] for _ in range(slots)]
    split_u[0] = [2.2, 2.1, 0.2, -3.0]
    plan_split = build_adaptive_spec_tree(
        1, split_u, cand_ids, pair, budget, costs, max_nodes=16, depth_cap=15, temp=0.0
    )
    assert plan_split.is_tree is True
    assert len(plan_split.tokens) > 8
    assert plan_split.max_fork_slots <= 3

    # 3. Agreeing SAM continuation boosts & chains past DFlash2 depth 7 up to L<=16.
    sam_chain = [100 + s * 10 for s in range(slots)] + [500 + i for i in range(8)]
    plan_sam = build_adaptive_spec_tree(
        1,
        confident_u,
        cand_ids,
        pair,
        budget,
        costs,
        sam_peek=(12, sam_chain),
        max_nodes=16,
        depth_cap=15,
        temp=0.0,
    )
    assert len(plan_sam.tokens) >= 12
    assert 500 in plan_sam.tokens

    # 4. Disagreeing SAM sibling merges with strictly distinct root sibling IDs.
    sam_alt = list(range(700, 710))
    plan_alt = build_adaptive_spec_tree(
        1,
        split_u,
        cand_ids,
        pair,
        budget,
        costs,
        sam_peek=(10, sam_alt),
        max_nodes=16,
        depth_cap=15,
        temp=0.0,
    )
    root_children = [
        plan_alt.tokens[i] for i in range(1, len(plan_alt.tokens)) if plan_alt.parents[i] == 0
    ]
    assert len(root_children) == len(set(root_children))
    assert 700 in root_children

    # 5. Narrow shrink (`1.03`) and wide switch (`1.02`) hysteresis checks.
    class _FixedCost(StepCosts):
        def __init__(self, table: Dict[int, float]) -> None:
            super().__init__()
            self._table = table

        def cost_for_width(self, t: int, rad1_ctrl: Optional[Any] = None) -> float:
            return self._table[t]

    # Build 10 synthetic nodes with known reach_probs: E[t] = 1 + 0.5*(t-1) for t=1..10.
    syn_nodes = [
        _GrowNode(token=i, parent=(None if i == 0 else i - 1), depth=i, reach_prob=(1.0 if i == 0 else 0.5),
                  draft_rank=0, draft_dist=None, source=None)
        for i in range(10)
    ]
    # Narrow t=4 has E=2.5, narrow t=8 has E=4.5.
    # Make rate(4) = 1.02 * rate(8) (<= 1.03 hysteresis -> must stay at 8!) and rate(10) = 1.01 * rate(8) (<= 1.02 -> stays narrow!).
    c_stay = _FixedCost({
        2: 100.0, 3: 100.0, 4: 2.5 / 1.02, 5: 100.0, 6: 100.0, 7: 100.0,
        8: 4.5, 9: 100.0, 10: 5.5 / 1.01,
    })
    assert _select_optimal_tree_size(syn_nodes, c_stay) == 8

    # Crossing WIDE_SWITCH_HYSTERESIS (rate(10) = 1.04 * rate(8) > 1.02) expands to 10!
    c_wide = _FixedCost({
        2: 100.0, 3: 100.0, 4: 2.5 / 1.02, 5: 100.0, 6: 100.0, 7: 100.0,
        8: 4.5, 9: 100.0, 10: 5.5 / (WIDE_SWITCH_HYSTERESIS + 0.02),
    })
    assert _select_optimal_tree_size(syn_nodes, c_wide) == 10

    # Crossing NARROW_SHRINK_HYSTERESIS (rate(4) = 1.05 * rate(8) > 1.03) shrinks to 4!
    c_shrink = _FixedCost({
        2: 100.0, 3: 100.0, 4: 2.5 / (NARROW_SHRINK_HYSTERESIS + 0.02),
        5: 100.0, 6: 100.0, 7: 100.0, 8: 4.5, 9: 100.0, 10: 100.0,
    })
    assert _select_optimal_tree_size(syn_nodes, c_shrink) == 4

    # 6. NaN / -Inf logits immunity.
    bad_u = [[-float("inf"), float("nan")] for _ in range(2)]
    bad_cands = [[10, 20], [30, 40]]
    bad_pair = np.zeros((2, 2, 2), dtype=np.float32)
    plan_bad = build_adaptive_spec_tree(
        1, bad_u, bad_cands, bad_pair, budget, costs, max_nodes=8, depth_cap=4, temp=0.0
    )
    assert plan_bad.tokens[0] == 1

    # 7. Env toggle & max_nodes clamping.
    monkeypatch.setenv("COASTLINE_SPEC_TREE", "0")
    assert spec_tree_enabled() is False
    monkeypatch.setenv("COASTLINE_SPEC_TREE", "1")
    assert spec_tree_enabled() is True
    monkeypatch.setenv("COASTLINE_SPEC_TREE_MAX_NODES", "1")
    assert resolve_spec_tree_max_nodes() == 2
    monkeypatch.setenv("COASTLINE_SPEC_TREE_MAX_NODES", "64")
    assert resolve_spec_tree_max_nodes() == 16
    monkeypatch.setenv("COASTLINE_SPEC_TREE_MAX_NODES", "12")
    assert resolve_spec_tree_max_nodes() == 12


# ==============================================================================
# 6. `verify_greedy_tree_observed`
# ==============================================================================


def test_verify_greedy_tree_observed_path_walk_and_edge_obs() -> None:
    # Tree: 0 (tok=1) -> 1 (tok=10) -> 2 (tok=12); and 0 -> 3 (tok=11) -> 4 (tok=20).
    meta = [
        TreeNodeMeta(draft_rank=0, source=None),
        TreeNodeMeta(draft_rank=0, source=EdgeSource.dflash(0, 1.0)),
        TreeNodeMeta(draft_rank=0, source=EdgeSource.dflash(1, 0.8)),
        TreeNodeMeta(draft_rank=1, source=EdgeSource.sam(2)),
        TreeNodeMeta(draft_rank=0, source=EdgeSource.sam(2)),
    ]
    plan = SpecTreePlan.from_tree([1, 10, 12, 11, 20], [-1, 0, 1, 0, 3], meta)

    # Case 1: alt branch (0 -> 3 -> 4) accepted, bonus = 99; unreached node 2 NOT observed!
    commit_alt, bonus_alt, obs_alt = verify_greedy_tree_observed(plan, [11, 0, 0, 20, 99])
    assert commit_alt == [0, 3, 4]
    assert bonus_alt == 99
    assert plan.is_linear_prefix(commit_alt) is False
    assert [(o.source.kind, o.prob_y) for o in obs_alt] == [
        ("dflash", 0.0),
        ("sam", 1.0),
        ("sam", 1.0),
    ]

    # Case 2: trunk accepts node 1 then diverges to 77; node 4 unreached!
    commit_tr, bonus_tr, obs_tr = verify_greedy_tree_observed(plan, [10, 77, 0, 0, 0])
    assert commit_tr == [0, 1]
    assert bonus_tr == 77
    assert plan.is_linear_prefix(commit_tr) is True
    assert [(o.source.kind, o.prob_y) for o in obs_tr] == [
        ("dflash", 1.0),
        ("sam", 0.0),
        ("dflash", 0.0),
    ]


# ==============================================================================
# 7. `build_stochastic_tree_unbiased` + `verify_stochastic_tree` (Exact KL = 0)
# ==============================================================================


def test_sparse_dist_and_stochastic_tree_exact_kl0_parity_and_draft_rank_invariance() -> None:
    # 1. SparseDist duplicate summing, residual_against, excluding_token, zero-residual guard.
    sd = SparseDist.from_f64_pairs([5, 5, 7, 8], [0.2, 0.3, 0.5, -1.0])
    assert sd is not None
    assert sd.prob_of(5) == pytest.approx(0.5)
    assert sd.prob_of(7) == pytest.approx(0.5)
    assert sd.prob_of(8) == 0.0
    assert sd.residual_against(sd) is None
    ex = sd.excluding_token(5)
    assert ex is not None and ex.prob_of(7) == pytest.approx(1.0)
    assert ex.excluding_token(7) is None

    # 2. Multi-branch tree (3 without-replacement DFlash2 + 1 SAM) with REVERSED sibling positions
    #    proving `draft_rank` invariance, KL=0 TVD < 0.015, acceptance boost, & EdgeObs gating!
    ids = [0, 1, 2, 3, 4, 5]
    target_p = [0.28, 0.22, 0.19, 0.14, 0.10, 0.07]
    draft_q = [0.12, 0.36, 0.08, 0.26, 0.12, 0.06]
    target_dist = SparseDist.from_pairs(ids, target_p)
    leaf_dist = SparseDist.from_pairs([99], [1.0])
    target_dists = [target_dist, leaf_dist, leaf_dist, leaf_dist, leaf_dist]

    rng = random.Random(20_261_218)
    trials = 20_000
    counts = [0] * 6
    accepted_any = 0
    accepted_rank0 = 0
    checked_obs_gating = False

    for _ in range(trials):
        rem = list(draft_q)
        seen = [False] * 6
        tree_tokens = [999]
        tree_parents = [-1]
        tree_meta = [TreeNodeMeta(draft_rank=0)]

        for rank in range(3):
            q_dist = SparseDist.from_f64_pairs(ids, rem)
            assert q_dist is not None
            drawn = q_dist.sample(rng)
            seen[drawn] = True
            rem[drawn] = 0.0
            tree_tokens.append(drawn)
            tree_parents.append(0)
            tree_meta.append(
                TreeNodeMeta(
                    draft_rank=rank,
                    draft_dist=q_dist,
                    source=EdgeSource.dflash(0, prob_to_logit(draft_q[drawn])),
                )
            )
        sam_c = next(c for c in range(6) if not seen[c])
        tree_tokens.append(ids[sam_c])
        tree_parents.append(0)
        tree_meta.append(
            TreeNodeMeta(draft_rank=3, draft_dist=None, source=EdgeSource.sam(1))
        )

        # Reverse sibling positions in the flat tree (simulating light-first DFS reordering).
        tree_tokens[1:5] = list(reversed(tree_tokens[1:5]))
        tree_meta[1:5] = list(reversed(tree_meta[1:5]))

        plan = SpecTreePlan.from_tree(tree_tokens, tree_parents, tree_meta)
        commit_idx, bonus_or_fix, edge_obs = verify_stochastic_tree(plan, target_dists, rng=rng)
        if not checked_obs_gating and len(commit_idx) == 1:
            # Rejected all 4 siblings -> obs MUST contain ONLY step_j==0 (dflash) + SAM, never rank 1/2!
            assert [o.source.kind for o in edge_obs] == ["dflash", "sam"]
            checked_obs_gating = True

        if len(commit_idx) > 1:
            accepted_any += 1
            win_idx = commit_idx[1]
            if plan.meta[win_idx].draft_rank == 0:
                accepted_rank0 += 1
            emitted = plan.tokens[win_idx]
        else:
            emitted = bonus_or_fix
        counts[emitted] += 1

    assert checked_obs_gating is True
    tvd_multi = 0.5 * sum(abs(counts[i] / float(trials) - target_p[i]) for i in range(6))
    assert tvd_multi < 0.015, f"Multi-branch stochastic tree biased! TVD={tvd_multi:.5f}, counts={counts}"
    assert (accepted_any / float(trials)) > (accepted_rank0 / float(trials)) + 0.15

    # 3. End-to-end `build_stochastic_tree_unbiased` + `verify_stochastic_tree` (20,000 trials).
    k = 4
    slots = 3
    cand_ids = [[0, 1, 2, 3] for _ in range(slots)]
    unary = [
        [math.log(0.55), math.log(0.25), math.log(0.15), math.log(0.05)],
        [math.log(0.40), math.log(0.30), math.log(0.20), math.log(0.10)],
        [math.log(0.50), math.log(0.25), math.log(0.15), math.log(0.10)],
    ]
    pair = np.zeros((slots, k, k), dtype=np.float32)
    pair[1, 0, 0] = 3.0
    pair[1, 1, 1] = -2.0

    target_p0 = [0.20, 0.45, 0.25, 0.10]
    dist0 = SparseDist.from_pairs([0, 1, 2, 3], target_p0)
    dist_leaf = SparseDist.from_pairs([77], [1.0])
    sam_peek = (6, [2, 1, 0])
    budget = VerifyBudget(is_stochastic=True)
    costs = StepCosts()

    rng2 = random.Random(98_765_432)
    counts2 = [0] * 4
    for _ in range(trials):
        plan = build_stochastic_tree_unbiased(
            99,
            unary,
            cand_ids,
            pair,
            budget,
            costs,
            rng=rng2,
            sam_peek=sam_peek,
            max_nodes=10,
            depth_cap=3,
            temp=1.0,
        )
        t_dists = [dist0] + [dist_leaf] * (len(plan.tokens) - 1)
        c_idx, fix, _ = verify_stochastic_tree(plan, t_dists, rng=rng2)
        tok0 = plan.tokens[c_idx[1]] if len(c_idx) > 1 else fix
        counts2[tok0] += 1

    tvd_e2e = 0.5 * sum(abs(counts2[i] / float(trials) - target_p0[i]) for i in range(4))
    assert tvd_e2e < 0.015, f"End-to-end stochastic tree biased! TVD={tvd_e2e:.5f}, counts={counts2}"


# ==============================================================================
# 8. Tree-Scoped `presence_penalty` (Zero Cross-Sibling Leakage)
# ==============================================================================


def test_tree_scoped_presence_penalty_never_leaks_across_siblings() -> None:
    # Tree: 0 (anchor=10) -> 1 (tok=2) -> 2 (tok=3); sibling 3 (tok=4, parent=0).
    plan = SpecTreePlan.from_tree([10, 2, 3, 4], [-1, 0, 1, 0])
    seens = tree_row_seen_sets(plan, base_seen={10})
    assert seens == [{10}, {10, 2}, {10, 2, 3}, {10, 4}]

    logits = np.zeros((4, 8), dtype=np.float32)
    logits[:, 2] = 10.0
    logits[:, 5] = 9.0

    pen_2d = penalize_tree_logits_rows(logits, plan, base_seen={10}, presence_penalty=2.0)
    assert int(np.argmax(pen_2d[0])) == 2  # root: tok 2 unpenalized (10 > 9)
    assert int(np.argmax(pen_2d[1])) == 5  # branch 1: ancestor tok 2 penalized (8 < 9)
    assert int(np.argmax(pen_2d[2])) == 5  # branch 1 child: ancestor tok 2 penalized (8 < 9)
    assert int(np.argmax(pen_2d[3])) == 2  # sibling branch 3: tok 2 NOT penalized (10 > 9)!

    # Also preserves 3D `[1, L, V]` shape.
    pen_3d = penalize_tree_logits_rows(logits[None, :, :], plan, base_seen={10}, presence_penalty=2.0)
    assert pen_3d.shape == (1, 4, 8)
    assert np.allclose(pen_3d[0], pen_2d)


# ==============================================================================
# 9. `DFlashAdaptiveController` `<think>` Protection (P1.1) & Hooks (P1.2/P0.5)
# ==============================================================================


def test_dflash_adaptive_controller_think_protection_and_hooks() -> None:
    assert THINK_OPEN_ID == 248_068

    # 1. `seed_prompt_context` detects unclosed `<think>` at prompt end.
    ctrl = DFlashAdaptiveController(first_token=42, enabled=True, stochastic=False)
    ctrl.seed_prompt_context([10, THINK_OPEN_ID, 20], first_tok=42)
    assert ctrl.in_think is True

    # Even in GREEDY mode, a single low 10-step window inside `<think>` must NOT eject DFlash2!
    for _ in range(DFLASH_STOCHASTIC_EVAL_WINDOW):
        assert ctrl.observe_dflash([1], 0.055) is False
    assert ctrl.use_dflash is True
    assert ctrl.df_low_streak == 1

    # Passing 10-step window resets streak and sets fast 12-step re-probe interval.
    for _ in range(DFLASH_STOCHASTIC_EVAL_WINDOW):
        assert ctrl.observe_dflash([1, 2, 3, 4, 5, 6], 0.055) is False
    assert ctrl.df_low_streak == 0
    assert ctrl.reprobe_interval == DFLASH_CODE_REPROBE_INTERVAL == 12

    # Two consecutive low 10-step windows (20 steps) drop to L=1 with 12-step re-probe.
    for _ in range(DFLASH_STOCHASTIC_EVAL_WINDOW):
        assert ctrl.observe_dflash([1], 0.055) is False
    assert ctrl.df_low_streak == 1
    assert ctrl.use_dflash is True
    for _ in range(DFLASH_STOCHASTIC_EVAL_WINDOW - 1):
        assert ctrl.observe_dflash([1], 0.055) is False
    assert ctrl.observe_dflash([1], 0.055) is True
    assert ctrl.use_dflash is False
    assert ctrl.reprobe_interval == DFLASH_CODE_REPROBE_INTERVAL == 12

    # Closing `</think>` in L=1 immediately restores DFlash2 and clears `in_think`.
    assert ctrl.observe_l1([THINK_CLOSE_ID], 0.020) is True
    assert ctrl.use_dflash is True
    assert ctrl.in_think is False
    assert ctrl.reprobe_interval == DFLASH_REPROBE_MIN_INTERVAL == 24

    # Closed `<think>...</think>` in prompt leaves `in_think=False`.
    ctrl.seed_prompt_context([THINK_OPEN_ID, 5, THINK_CLOSE_ID], first_tok=42)
    assert ctrl.in_think is False

    # `observe_lookup` tracks `<think>` / `</think>` without blaming DFlash2 window.
    assert ctrl.observe_lookup([THINK_OPEN_ID, 77]) is False
    assert ctrl.in_think is True
    assert ctrl.df_win_steps == 0
    assert ctrl.observe_lookup([THINK_CLOSE_ID]) is False
    assert ctrl.in_think is False

    # `<tool_call>` inside `<think>` still switches immediately to L=1.
    ctrl.seed_prompt_context([THINK_OPEN_ID], first_tok=42)
    assert ctrl.observe_dflash([TOOL_CALL_OPEN_ID], 0.040) is True
    assert ctrl.in_tool_call is True
    assert ctrl.use_dflash is False

    # 2. P1.2 `walk_lattice(..., return_lattice=True)` lattice exposure.
    cand_ids = [[10, 20], [30, 40]]
    unary = [[5.0, 4.0], [5.0, 4.5]]
    pair = np.array([[[0.0, 2.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 3.0]]], dtype=np.float32)
    p_no_lat = walk_lattice(cand_ids, unary, pair, temperature=0.0, return_lattice=False)
    assert p_no_lat.unary_logits is None and p_no_lat.pair_scores is None
    p_lat = walk_lattice(cand_ids, unary, pair, temperature=0.0, return_lattice=True)
    assert p_lat.tokens == [20, 40]
    assert p_lat.unary_logits == [[5.0, 4.0], [5.0, 4.5]]
    assert p_lat.pair_scores is not None and len(p_lat.pair_scores) == 8

    # 3. P0.5 `_prune_extra_checkpoints` & generator hook signature check.
    class _FakeSnap:
        def __init__(self, offset: int) -> None:
            self.offset = offset

    snaps = [(_FakeSnap(off), off) for off in (100, 200, 300, 400)]
    pruned = _prune_extra_checkpoints(snaps, 2)
    assert [s.offset for s, _ in pruned] == [100, 400]
    assert [s.offset for s, _ in _prune_extra_checkpoints(snaps, 1)] == [400]
    assert _prune_extra_checkpoints(snaps, 0) == []

    sig_params = inspect.signature(speculative_stream_generate_qwen4_dflash).parameters
    assert "mid_prefill_check_cb" in sig_params
    assert "max_extra_checkpoints" in sig_params
    assert "cancel_event" in sig_params
