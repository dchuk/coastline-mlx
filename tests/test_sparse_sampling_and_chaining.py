"""Unit & integration tests for Sparse Top-K Stochastic Verification and Neural + N-Gram Tail Chaining."""

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np
import pytest

from coastline_mlx.inkling2.speculator import (
    Inkling2SpecStats,
    _filtered_probs,
    sample_inkling2_token,
    speculative_stream_generate_inkling2,
)
from coastline_mlx.mtp import (
    DraftResult,
    SpeculativeStats,
    _compute_filtered_probs,
    sample_next_token,
    speculative_stream_generate,
    stream_generate_tokens,
)
from coastline_mlx.rad1 import (
    SPARSE_TOPK_MAX,
    CrossRequestSessionIndex,
    StatefulPromptLookup,
    can_use_sparse_topk,
    extract_sparse_topk_rows,
    propose_chain_suffix,
    rad1_chain_enabled,
    sample_sparse_dist,
    sparse_dist_from_topk_row,
    sparse_sample_enabled,
    verify_draft_dists_sampled_sparse,
    verify_draft_rows_sampled_sparse,
    verify_point_mass_drafts_sampled,
    verify_point_mass_drafts_sampled_sparse,
)


# ==============================================================================
# 1. Feature Flags & Sparse Top-K Distribution Equivalence
# ==============================================================================


def test_env_feature_flags(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("COASTLINE_SPARSE_SAMPLE", raising=False)
    monkeypatch.delenv("COASTLINE_RAD1_CHAIN", raising=False)
    assert sparse_sample_enabled() is True
    assert rad1_chain_enabled() is True
    assert can_use_sparse_topk(20, 248320) is True
    assert can_use_sparse_topk(1, 248320) is True
    assert can_use_sparse_topk(SPARSE_TOPK_MAX, 248320) is True
    assert can_use_sparse_topk(0, 248320) is False
    assert can_use_sparse_topk(-5, 248320) is False
    assert can_use_sparse_topk(SPARSE_TOPK_MAX + 1, 248320) is False

    for off_val in ("0", "false", "FALSE", "no", "off"):
        monkeypatch.setenv("COASTLINE_SPARSE_SAMPLE", off_val)
        monkeypatch.setenv("COASTLINE_RAD1_CHAIN", off_val)
        assert sparse_sample_enabled() is False
        assert rad1_chain_enabled() is False
        assert can_use_sparse_topk(20, 248320) is False

    monkeypatch.setenv("COASTLINE_SPARSE_SAMPLE", "1")
    monkeypatch.setenv("COASTLINE_RAD1_CHAIN", "1")
    assert sparse_sample_enabled() is True
    assert rad1_chain_enabled() is True
    assert can_use_sparse_topk(20, 248320) is True


@pytest.mark.parametrize("temp", [0.6, 1.0])
@pytest.mark.parametrize("top_k", [1, 20, 50])
@pytest.mark.parametrize("top_p", [0.8, 0.95, 1.0])
def test_sparse_topk_matches_dense_filtered_probs_exact(temp: float, top_k: int, top_p: float):
    """Sparse top-k `(idx, prob)` must match dense `_compute_filtered_probs` & `_filtered_probs` (< 1e-6)."""
    rng = np.random.default_rng(202604)
    n_rows, vocab = 6, 1024
    logits_np = (rng.standard_normal((n_rows, vocab)) * 2.5).astype(np.float32)
    logits_mx = mx.array(logits_np)

    tk_idx, tk_probs = extract_sparse_topk_rows(logits_mx, temp=temp, top_k=top_k)
    mx.eval(tk_idx, tk_probs)
    idx_rows = tk_idx.tolist()
    prob_rows = tk_probs.tolist()

    for r in range(n_rows):
        ids, probs = sparse_dist_from_topk_row(idx_rows[r], prob_rows[r], top_p=top_p)
        assert 1 <= len(ids) <= top_k
        assert abs(sum(probs) - 1.0) < 1e-6
        assert probs == sorted(probs, reverse=True)

        sparse_vec = np.zeros(vocab, dtype=np.float64)
        for tid, p in zip(ids, probs):
            sparse_vec[tid] = p

        dense_mtp = _compute_filtered_probs(logits_mx[r], temp=temp, top_p=top_p, top_k=top_k)
        dense_ink = _filtered_probs(logits_mx[r], temp=temp, top_p=top_p, top_k=top_k)
        mx.eval(dense_mtp, dense_ink)

        diff_mtp = float(np.max(np.abs(sparse_vec - np.asarray(dense_mtp, dtype=np.float64))))
        diff_ink = float(np.max(np.abs(sparse_vec - np.asarray(dense_ink, dtype=np.float64))))
        assert diff_mtp < 1e-6, f"MTP mismatch (temp={temp}, top_k={top_k}, top_p={top_p}): {diff_mtp}"
        assert diff_ink < 1e-6, f"Inkling mismatch (temp={temp}, top_k={top_k}, top_p={top_p}): {diff_ink}"


# ==============================================================================
# 2. Seed-Aligned & Exact Marginal Equivalence for Sparse Verification
# ==============================================================================


def test_verify_point_mass_sparse_seed_aligned_and_marginal_vs_dense():
    """`verify_point_mass_drafts_sampled_sparse` matches dense seed-for-seed AND exact marginal."""
    np_rng = np.random.default_rng(777)
    vocab = 256
    rows_np = (np_rng.standard_normal((5, vocab)) * 2.0).astype(np.float32)
    rows_mx = mx.array(rows_np)
    temp, top_p, top_k = 0.8, 0.95, 20

    dense_p_rows = [
        _compute_filtered_probs(rows_mx[r], temp=temp, top_p=top_p, top_k=top_k)
        for r in range(5)
    ]
    mx.eval(*dense_p_rows)

    # Mix top-1 drafts (high accept) and low-prob drafts (guaranteed reject)
    drafts = [
        int(np.argmax(rows_np[0])),
        int(np.argmax(rows_np[1])),
        42,
        7,
    ]

    # 1. Seed-aligned equivalence across 50 seeds (identical uniform draws & ascending-tid CDF!)
    for seed in range(50):
        res_dense = verify_point_mass_drafts_sampled(
            drafts, dense_p_rows, rng=random.Random(seed)
        )
        res_sparse = verify_point_mass_drafts_sampled_sparse(
            rows_mx, drafts, temp=temp, top_p=top_p, top_k=top_k, rng=random.Random(seed)
        )
        assert res_sparse == res_dense, f"Seed {seed}: sparse={res_sparse} != dense={res_dense}"

    # 2. Monte Carlo marginal check on 1-draft chain
    p0_np = np.asarray(dense_p_rows[0], dtype=np.float64)
    p1_np = np.asarray(dense_p_rows[1], dtype=np.float64)
    d0 = int(np.argmax(rows_np[0]))
    tk_idx, tk_probs = extract_sparse_topk_rows(rows_mx[:2], temp=temp, top_k=top_k)
    mx.eval(tk_idx, tk_probs)
    t_dists = [
        sparse_dist_from_topk_row(tk_idx[r].tolist(), tk_probs[r].tolist(), top_p=top_p)
        for r in range(2)
    ]

    rng = random.Random(12345)
    n_trials = 15_000
    c0 = np.zeros(vocab, dtype=np.float64)
    c1 = np.zeros(vocab, dtype=np.float64)
    for _ in range(n_trials):
        n_acc, bonus = verify_draft_dists_sampled_sparse(
            [d0], t_dists, draft_dists=None, rng=rng
        )
        if n_acc == 1:
            c0[d0] += 1.0
            c1[bonus] += 1.0
        else:
            assert bonus != d0
            c0[bonus] += 1.0

    assert float(np.max(np.abs(c0 / n_trials - p0_np))) < 0.02
    assert float(np.max(np.abs(c1 / max(c1.sum(), 1.0) - p1_np))) < 0.025


def test_mixed_neural_and_point_mass_tail_preserves_exact_marginal():
    """Mixed `[neural_q0, neural_q1, point_mass_None]` chain preserves exact target marginals."""
    # Sparse target distributions over token IDs (intentionally partial overlap with q to test
    # out-of-shortlist / out-of-support tokens!).
    p0 = ([10, 20, 30, 40], [0.45, 0.25, 0.20, 0.10])
    p1 = ([11, 21, 31, 41], [0.50, 0.20, 0.20, 0.10])
    p2 = ([12, 22, 32, 42], [0.60, 0.20, 0.15, 0.05])
    p3 = ([13, 23, 33, 43], [0.35, 0.30, 0.20, 0.15])

    # Neural proposals q0, q1 (note: token 40 missing from q0, extra token 99 in q0 not in p0!)
    q0_map: Dict[int, float] = {10: 0.55, 20: 0.20, 30: 0.15, 99: 0.10}
    q1_map: Dict[int, float] = {11: 0.40, 21: 0.35, 31: 0.15, 88: 0.10}
    q0_ids, q0_ps = list(q0_map.keys()), list(q0_map.values())
    q1_ids, q1_ps = list(q1_map.keys()), list(q1_map.values())

    # Deterministic chained N-gram tail draft at position 2
    d2_chain = 12  # p2[12] = 0.60

    rng = random.Random(2026)
    n_trials = 25_000
    c0: Dict[int, float] = {}
    c1: Dict[int, float] = {}
    c2: Dict[int, float] = {}
    c3: Dict[int, float] = {}

    for _ in range(n_trials):
        d0 = sample_sparse_dist(q0_ids, q0_ps, rng)
        d1 = sample_sparse_dist(q1_ids, q1_ps, rng)
        drafts = [d0, d1, d2_chain]
        n_acc, bonus = verify_draft_dists_sampled_sparse(
            drafts,
            [p0, p1, p2, p3],
            draft_dists=[q0_map, q1_map, None],
            rng=rng,
        )
        emitted = drafts[:n_acc] + [bonus]
        c0[emitted[0]] = c0.get(emitted[0], 0.0) + 1.0
        if len(emitted) >= 2:
            c1[emitted[1]] = c1.get(emitted[1], 0.0) + 1.0
        if len(emitted) >= 3:
            c2[emitted[2]] = c2.get(emitted[2], 0.0) + 1.0
        if len(emitted) >= 4:
            c3[emitted[3]] = c3.get(emitted[3], 0.0) + 1.0

    def _assert_close(counts: Dict[int, float], target: Tuple[List[int], List[float]], tol: float) -> None:
        tot = sum(counts.values())
        assert tot > 1000
        t_map = dict(zip(target[0], target[1]))
        all_keys = set(counts.keys()) | set(t_map.keys())
        max_err = max(abs(counts.get(k, 0.0) / tot - t_map.get(k, 0.0)) for k in all_keys)
        assert max_err < tol, f"max_err={max_err:.4f} >= {tol}"

    _assert_close(c0, p0, 0.015)
    _assert_close(c1, p1, 0.020)
    _assert_close(c2, p2, 0.025)
    _assert_close(c3, p3, 0.030)

    # Also verify `verify_draft_rows_sampled_sparse` runs end-to-end on [4, 128] logits with mixed tail
    np_rng = np.random.default_rng(99)
    rows = mx.array((np_rng.standard_normal((4, 128)) * 2.0).astype(np.float32))
    n_a, b_t = verify_draft_rows_sampled_sparse(
        rows,
        [10, 11, 12],
        draft_dists=[q0_map, q1_map, None],
        temp=0.7,
        top_p=0.95,
        top_k=20,
        rng=random.Random(7),
    )
    assert 0 <= n_a <= 3
    assert 0 <= b_t < 128


# ==============================================================================
# 3. `propose_chain_suffix` Unit Tests (Read-Only, Precision, Multi-Source)
# ==============================================================================


def test_propose_chain_suffix_non_mutating_longest_match_and_session_fallback():
    lk = StatefulPromptLookup(min_ngram=2, max_ngram=4)
    # Build context with BOTH a 4-gram match `(6, 10, 11, 12) -> [77, 76, 75, 74]`
    # and a LATER 3-gram match `(5, 10, 11, 12) -> [99, 98, 97, 96]`,
    # plus a 2-gram-only pattern `[20, 21, 22, 23, 24]`.
    prompt = [
        6, 10, 11, 12, 77, 76, 75, 74,
        5, 10, 11, 12, 99, 98, 97, 96,
        20, 21, 22, 23, 24,
        1, 2, 3,
    ]
    # Prime lookup index + active copy cursor
    ctx = prompt + [6, 10, 11, 12]
    d0, cont0 = lk.propose(ctx, limit=3, fresh_min_ngram=3)
    assert d0 == [77, 76, 75] and cont0 is False
    assert lk._copy is not None

    # Snapshot ALL mutable fields of StatefulPromptLookup
    snap_copy = lk._copy
    snap_misses = lk._copy_misses
    snap_end = lk._indexed_end
    snap_tables = {g: dict(tbl) for g, tbl in lk._tables.items()}

    # 1. Prefers 4-gram `(6, 10, 11, 12)` over newer 3-gram `(10, 11, 12)`!
    ctx_for_4g = prompt + [6, 10]
    extra_4g, src_4g = propose_chain_suffix(
        ctx_for_4g,
        [11, 12],
        prompt_lookup=lk,
        session_index=None,
        max_extra=3,
        min_ngram=3,
    )
    assert src_4g == "prompt"
    assert extra_4g == [77, 76, 75]

    # 2. Respects `max_extra` truncation
    extra_cap, src_cap = propose_chain_suffix(
        ctx_for_4g,
        [11, 12],
        prompt_lookup=lk,
        session_index=None,
        max_extra=2,
        min_ngram=3,
    )
    assert src_cap == "prompt" and extra_cap == [77, 76]

    # 3. Falls back to 3-gram `(10, 11, 12)` when 4th token differs
    ctx_for_3g = prompt + [999, 10]
    extra_3g, src_3g = propose_chain_suffix(
        ctx_for_3g,
        [11, 12],
        prompt_lookup=lk,
        session_index=None,
        max_extra=3,
        min_ngram=3,
    )
    assert src_3g == "prompt"
    assert extra_3g == [99, 98, 97]

    # 4. Respects `min_ngram=3`: rejects 2-gram-only `(21, 22)` match!
    ctx_for_2g = prompt + [888, 21]
    extra_2g_blocked, src_2g_blocked = propose_chain_suffix(
        ctx_for_2g,
        [22],
        prompt_lookup=lk,
        session_index=None,
        max_extra=3,
        min_ngram=3,
    )
    assert extra_2g_blocked == [] and src_2g_blocked == ""

    extra_2g_allowed, src_2g_allowed = propose_chain_suffix(
        ctx_for_2g,
        [22],
        prompt_lookup=lk,
        session_index=None,
        max_extra=3,
        min_ngram=2,
    )
    assert src_2g_allowed == "prompt" and extra_2g_allowed == [23, 24, 1]

    # 5. Edge cases: empty drafts / max_extra <= 0
    assert propose_chain_suffix(ctx_for_4g, [], prompt_lookup=lk, max_extra=4) == ([], "")
    assert propose_chain_suffix(ctx_for_4g, [11, 12], prompt_lookup=lk, max_extra=0) == ([], "")

    # 6. Verify StatefulPromptLookup was NOT mutated in any way!
    assert lk._copy == snap_copy
    assert lk._copy_misses == snap_misses
    assert lk._indexed_end == snap_end
    assert {g: dict(tbl) for g, tbl in lk._tables.items()} == snap_tables

    # 7. Falls back cleanly to CrossRequestSessionIndex
    sess = CrossRequestSessionIndex(max_tokens=1024, min_ngram=3, max_ngram=4)
    sess.ingest([300, 301, 302, 303, 304, 305, 306])
    extra_sess, src_sess = propose_chain_suffix(
        [1, 2, 3, 300, 301],
        [302],
        prompt_lookup=lk,
        session_index=sess,
        max_extra=3,
        min_ngram=3,
    )
    assert src_sess == "session"
    assert extra_sess == [303, 304, 305]

    # Also works with `prompt_lookup=None`
    extra_sess_only, src_sess_only = propose_chain_suffix(
        [300, 301],
        [302],
        prompt_lookup=None,
        session_index=sess,
        max_extra=2,
        min_ngram=3,
    )
    assert src_sess_only == "session"
    assert extra_sess_only == [303, 304]

    # Still zero mutation on `lk`
    assert lk._copy == snap_copy
    assert lk._copy_misses == snap_misses
    assert lk._indexed_end == snap_end
    assert {g: dict(tbl) for g, tbl in lk._tables.items()} == snap_tables


# ==============================================================================
# 4. End-to-End Mini Hybrid Model (MTP) & Inkling-2 Tests
# ==============================================================================


def test_mini_model_greedy_chaining_parity_and_stochastic_sparse_decode(
    monkeypatch: pytest.MonkeyPatch,
):
    """End-to-end MTP test: greedy parity (`CHAIN=1 == 0`) + valid `temp=0.7` sparse decode."""
    from test_mtp_and_server import _build_mini_drafter, _build_mini_hybrid_model

    model = _build_mini_hybrid_model(seed=5051)
    drafter = _build_mini_drafter(seed=5052)
    pids = [5, 17, 42, 99, 128, 250, 310, 17, 42, 99]

    # Baseline plain greedy tokens (10 tokens match exactly across full vs split prefill on synthetic BF16)
    ref_ids = [st.token for st in stream_generate_tokens(model, pids, max_tokens=10, temp=0.0)]

    # Pre-populate a session index with the reference trajectory so tail chaining activates!
    sess = CrossRequestSessionIndex(max_tokens=1024, min_ngram=3, max_ngram=4)
    sess.ingest(pids + ref_ids)

    # 1. Greedy parity: COASTLINE_RAD1_CHAIN=0 vs COASTLINE_RAD1_CHAIN=1
    monkeypatch.setenv("COASTLINE_RAD1_CHAIN", "0")
    st_off = SpeculativeStats()
    ids_off = [
        st.token
        for st in speculative_stream_generate(
            model,
            drafter,
            pids,
            max_tokens=10,
            num_draft_tokens=3,
            temp=0.0,
            shortlist_size=128,
            enable_rad1=True,
            session_index=sess,
            stats_out=st_off,
        )
    ]
    assert ids_off == ref_ids
    assert st_off.chained_rounds == 0

    monkeypatch.setenv("COASTLINE_RAD1_CHAIN", "1")
    st_on = SpeculativeStats()
    ids_on = [
        st.token
        for st in speculative_stream_generate(
            model,
            drafter,
            pids,
            max_tokens=10,
            num_draft_tokens=3,
            temp=0.0,
            shortlist_size=128,
            enable_rad1=True,
            session_index=sess,
            stats_out=st_on,
        )
    ]
    assert ids_on == ref_ids

    # 2. Force-guaranteed tail chaining acceptance (oracle 2-token neural drafter + session tail!)
    class _OracleShortDrafter:
        def __init__(self, base: Any, oracle_seq: List[int]) -> None:
            self.base = base
            self.oracle_seq = oracle_seq
            self.pos = 0

        def make_cache(self):
            return self.base.make_cache()

        def prefill(self, target_model, prompt_ids_1d, target_hidden, cache):
            self.base.prefill(target_model, prompt_ids_1d, target_hidden, cache)

        def step_hidden(self, emb, hidden, cache):
            return self.base.step_hidden(emb, hidden, cache)

        def sync_accepted(self, target_model, accepted_draft_tokens, accepted_target_hiddens, cache):
            self.base.sync_accepted(target_model, accepted_draft_tokens, accepted_target_hiddens, cache)

        def draft(self, target_model, last_hidden, last_token, cache, *, num_draft_tokens=2, **kw):
            # Advance MTP cache by 1 exact entry (matches CoastlineMTPDrafter contract)
            cur_tok_arr = mx.array([[int(last_token)]], dtype=mx.int32)
            _ = self.base.step_hidden(target_model.embed_tokens(cur_tok_arr), last_hidden, cache)
            # Find `last_token` in oracle_seq to draft next `num_draft_tokens` accurately
            k = min(int(num_draft_tokens), 2)
            # Locate current generation position from MTP cache offset
            gen_idx = max(0, int(cache[0].offset) - (len(pids) - 1))
            toks = [
                self.oracle_seq[gen_idx + j] if (gen_idx + j) < len(self.oracle_seq) else 1
                for j in range(k)
            ]
            return DraftResult(tokens=toks, actual_k=len(toks))

    # Build a session index with ONLY a 3-gram suffix (so fresh 4-gram lookup won't bypass neural,
    # while 3-gram tail chaining after the 2-token neural draft DOES fire and gets accepted!).
    sess_chain = CrossRequestSessionIndex(max_tokens=1024, min_ngram=3, max_ngram=4)
    # Ingest ref_ids[0..12] so once token 0 is emitted and oracle drafts [ref_ids[1], ref_ids[2]],
    # the 3-gram `(ref_ids[0], ref_ids[1], ref_ids[2])` chains `ref_ids[3..7]`!
    sess_chain.ingest(ref_ids[:10])

    st_forced = SpeculativeStats()
    ids_forced = [
        st.token
        for st in speculative_stream_generate(
            model,
            _OracleShortDrafter(drafter, ref_ids),
            pids,
            max_tokens=10,
            num_draft_tokens=2,
            temp=0.0,
            shortlist_size=0,
            enable_rad1=True,
            session_index=sess_chain,
            stats_out=st_forced,
        )
    ]
    assert ids_forced == ref_ids[:10]
    assert st_forced.chained_rounds >= 1
    assert st_forced.chained_drafted >= 1
    assert st_forced.chained_accepted >= 1

    # 3. Stochastic decode (`temp=0.7`) with SPARSE=1 & CHAIN=1 (shortlist + full vocab + dense fallback)
    vocab_size = int(model.config.vocab_size)
    for sparse_flag in ("1", "0"):
        monkeypatch.setenv("COASTLINE_SPARSE_SAMPLE", sparse_flag)
        monkeypatch.setenv("COASTLINE_RAD1_CHAIN", "1")
        for sl_size in (128, 0):
            st_stoch = SpeculativeStats()
            out_toks = [
                st.token
                for st in speculative_stream_generate(
                    model,
                    drafter,
                    pids,
                    max_tokens=14,
                    num_draft_tokens=3,
                    temp=0.7,
                    top_p=0.95,
                    top_k=20,
                    shortlist_size=sl_size,
                    enable_rad1=True,
                    session_index=sess,
                    stats_out=st_stoch,
                )
            ]
            assert len(out_toks) == 14
            assert all(0 <= t < vocab_size for t in out_toks)
            assert st_stoch.generation_tokens == 14
            assert st_stoch.cycles >= 1

    # 4. Stochastic decode with non-zero presence_penalty cleanly falls back without error
    monkeypatch.setenv("COASTLINE_SPARSE_SAMPLE", "1")
    out_pp = [
        st.token
        for st in speculative_stream_generate(
            model,
            drafter,
            pids,
            max_tokens=10,
            num_draft_tokens=3,
            temp=0.7,
            top_p=0.95,
            top_k=20,
            presence_penalty=0.5,
            shortlist_size=128,
            enable_rad1=True,
            session_index=sess,
        )
    ]
    assert len(out_pp) == 10
    assert all(0 <= t < vocab_size for t in out_pp)

    # 5. Single-token sparse helpers (`sample_next_token`, `sample_inkling2_token`)
    monkeypatch.setenv("COASTLINE_SPARSE_SAMPLE", "1")
    lg = mx.array(np.random.default_rng(12).standard_normal((1, 512)).astype(np.float32))
    t_mtp = int(sample_next_token(lg, temp=0.7, top_p=0.95, top_k=20).item())
    t_ink = sample_inkling2_token(lg[0], temp=0.7, top_p=0.95, top_k=20)
    assert 0 <= t_mtp < 512
    assert 0 <= t_ink < 512


def test_inkling2_speculator_tail_chaining_and_sparse_verification(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify Inkling-2 DSpark tail chaining (B <= 7) and sparse stochastic verification."""
    vocab = 64

    class _TinyInklingCache:
        def __init__(self) -> None:
            self.offset = 0
            self._snap_off = 0
            self.seen_batch_sizes: List[int] = []

        @property
        def state(self) -> List[mx.array]:
            return []

        def begin_verify_snapshot(self, batch_size: int) -> None:
            assert 1 <= int(batch_size) <= 7
            self.seen_batch_sizes.append(int(batch_size))
            self._snap_off = self.offset

        def commit_verify(self, n_keep: int) -> None:
            self.offset = self._snap_off + int(n_keep)

    class _TinyInklingModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(eos_token_id=63)

        def make_cache(self) -> _TinyInklingCache:
            return _TinyInklingCache()

        def _logits_for_token(self, tok_id: int) -> mx.array:
            # Deterministic next token = (tok_id + 1) % 60 with strong peak + small spread
            nxt = (int(tok_id) + 1) % 60
            row = np.full((vocab,), -4.0, dtype=np.float32)
            row[nxt] = 6.0
            row[(nxt + 1) % 60] = 3.0
            row[(nxt + 2) % 60] = 2.0
            return mx.array(row)

        def __call__(
            self,
            input_ids: mx.array,
            cache: Optional[_TinyInklingCache] = None,
            *,
            last_only: bool = True,
            capture_taps: bool = False,
            prefill_progress_cb: Any = None,
            tap_cb: Any = None,
        ):
            ids = [int(x) for x in input_ids[0].tolist()]
            t_len = len(ids)
            if cache is not None:
                cache.offset += t_len
            if last_only:
                logits = self._logits_for_token(ids[-1]).reshape(1, 1, vocab)
            else:
                logits = mx.stack([self._logits_for_token(t) for t in ids], axis=0)[None, :, :]
            taps = mx.zeros((4, t_len, 8), dtype=mx.bfloat16) if capture_taps else None
            return (logits, taps) if capture_taps else logits

        def forward_hidden(
            self,
            input_ids: mx.array,
            cache: Optional[_TinyInklingCache] = None,
            *,
            capture_taps: bool = False,
            last_only: bool = False,
            prefill_progress_cb: Any = None,
            tap_cb: Any = None,
        ):
            ids = [int(x) for x in input_ids[0].tolist()]
            t_len = len(ids)
            if cache is not None:
                cache.offset += t_len
            nexts = [(t + 1) % 60 for t in ids]
            h = mx.array(nexts[-1:] if last_only else nexts, dtype=mx.int32)
            taps = mx.zeros((4, t_len, 8), dtype=mx.bfloat16) if capture_taps else None
            return h, taps

        def compute_greedy_argmax(self, h: mx.array):
            return h.astype(mx.int32), mx.ones(h.shape, dtype=mx.float32)

    class _TinyDraftLayer:
        def __init__(self) -> None:
            self.offset = 0
            self.k = None
            self.v = None

        @property
        def state(self) -> List[mx.array]:
            return []

        def snapshot(self):
            return (self.offset,)

    class _TinyInklingDrafter:
        BLOCK_SIZE = 8
        VOCAB_VALID = vocab

        def bind(self, target: Any) -> None:
            self._target = target

        def make_cache(self) -> List[_TinyDraftLayer]:
            return [_TinyDraftLayer()]

        def ingest_context_taps(self, taps: mx.array, layers: List[_TinyDraftLayer]) -> mx.array:
            layers[0].offset += int(taps.shape[1])
            return taps[:, -1:, :]

        def draft_round(
            self,
            anchor_tok: int,
            context_taps: Optional[mx.array],
            cache: List[_TinyDraftLayer],
            *,
            last_tap: Optional[mx.array] = None,
            k_draft: int = 5,
            temp: float = 0.0,
            top_p: float = 1.0,
            top_k: int = 0,
        ):
            # Confidence-gating will shorten this draft to length 2 (confs = [0.95, 0.90, 0.10, ...])
            # so tail chaining can extend it up to k_cap = 6!
            toks = [(int(anchor_tok) + j + 1) % 60 for j in range(k_draft)]
            confs = [0.95 if j == 0 else (0.90 if j == 1 else 0.10) for j in range(k_draft)]
            if temp <= 0.0:
                return toks, confs, None
            if can_use_sparse_topk(top_k, vocab):
                q_dists = [{t: 0.70, (t + 1) % 60: 0.20, (t + 2) % 60: 0.10} for t in toks]
                return toks, confs, q_dists
            dense_qs = []
            for t in toks:
                arr = np.zeros((vocab,), dtype=np.float32)
                arr[t] = 0.70
                arr[(t + 1) % 60] = 0.20
                arr[(t + 2) % 60] = 0.10
                dense_qs.append(mx.array(arr))
            return toks, confs, dense_qs

    model = _TinyInklingModel()
    drafter = _TinyInklingDrafter()
    # Prompt starts at 5..9; next tokens deterministically follow 10, 11, 12, ...
    prompt = [5, 6, 7, 8, 9]
    expected_greedy = [(9 + i + 1) % 60 for i in range(18)]

    # Session index holds the 10..29 ramp (3-gram match right after shortened 2-token DSpark draft!)
    sess = CrossRequestSessionIndex(max_tokens=1024, min_ngram=3, max_ngram=4)
    sess.ingest(list(range(10, 32)))

    # 1. Greedy parity with chaining ON vs OFF
    monkeypatch.setenv("COASTLINE_RAD1_CHAIN", "0")
    st_off = Inkling2SpecStats()
    out_off = [
        s.token
        for s in speculative_stream_generate_inkling2(
            model,
            drafter,
            prompt,
            max_tokens=18,
            k_draft=5,
            temp=0.0,
            adaptive_gate=True,
            enable_rad1=True,
            session_index=sess,
            stats_out=st_off,
        )
    ]
    assert out_off == expected_greedy
    assert st_off.chained_rounds == 0

    monkeypatch.setenv("COASTLINE_RAD1_CHAIN", "1")
    cache_on = model.make_cache()
    st_on = Inkling2SpecStats()
    out_on = [
        s.token
        for s in speculative_stream_generate_inkling2(
            model,
            drafter,
            prompt,
            max_tokens=18,
            k_draft=5,
            temp=0.0,
            adaptive_gate=True,
            enable_rad1=True,
            session_index=sess,
            cache=cache_on,
            stats_out=st_on,
        )
    ]
    assert out_on == expected_greedy
    assert st_on.chained_rounds >= 1
    assert st_on.chained_accepted >= 1
    assert all(1 <= b <= 7 for b in cache_on.seen_batch_sizes)

    # 2. Stochastic Inkling-2 decode (`temp=0.7`) with SPARSE=1 and SPARSE=0 + CHAIN=1
    for sparse_flag in ("1", "0"):
        monkeypatch.setenv("COASTLINE_SPARSE_SAMPLE", sparse_flag)
        monkeypatch.setenv("COASTLINE_RAD1_CHAIN", "1")
        cache_s = model.make_cache()
        st_s = Inkling2SpecStats()
        out_s = [
            s.token
            for s in speculative_stream_generate_inkling2(
                model,
                drafter,
                prompt,
                max_tokens=16,
                k_draft=5,
                temp=0.7,
                top_p=0.95,
                top_k=20,
                adaptive_gate=True,
                enable_rad1=True,
                session_index=sess,
                cache=cache_s,
                stats_out=st_s,
            )
        ]
        assert len(out_s) == 16
        assert all(0 <= t < vocab for t in out_s)
        assert all(1 <= b <= 7 for b in cache_s.seen_batch_sizes)
